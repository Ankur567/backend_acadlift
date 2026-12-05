"""Bedrock model registry and Converse helpers for AcadLift V3."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Literal

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

REGION = "ap-south-1"
PROFILE = "bsm-cognito"

BEDROCK_CONNECT_TIMEOUT_SEC = 30
BEDROCK_READ_TIMEOUT_SEC = 600
BEDROCK_MAX_ATTEMPTS = 2

Routing = Literal["india", "global", "regional"]
StageEffort = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class ModelProfile:
    key: str
    model_id: str
    provider: str  # nova | claude
    routing: Routing
    supports_vision: bool = True
    supports_adaptive_thinking: bool = False
    # Newer Claude families reject explicit temperature/top_p/top_k.
    rejects_sampling_params: bool = False
    description: str = ""


MODEL_CATALOG: dict[str, ModelProfile] = {
    # India data-residency default for identifiable student work.
    "claude-sonnet-5-in": ModelProfile(
        key="claude-sonnet-5-in",
        model_id="in.anthropic.claude-sonnet-5",
        provider="claude",
        routing="india",
        supports_adaptive_thinking=True,
        rejects_sampling_params=True,
        description="Claude Sonnet 5 India geographic profile",
    ),
    "claude-sonnet-5-5-global": ModelProfile(
        key="claude-sonnet-5-5-global",
        model_id="global.anthropic.claude-sonnet-5-5",
        provider="claude",
        routing="global",
        supports_adaptive_thinking=True,
        rejects_sampling_params=True,
        description="Claude Sonnet 5.5 global inference profile",
    ),
    "claude-opus-5-5-global": ModelProfile(
        key="claude-opus-5-5-global",
        model_id="global.anthropic.claude-opus-5-5",
        provider="claude",
        routing="global",
        supports_adaptive_thinking=True,
        rejects_sampling_params=True,
        description="Claude Opus 5.5 global inference profile",
    ),
    "nova-pro": ModelProfile(
        key="nova-pro",
        model_id="apac.amazon.nova-pro-v1:0",
        provider="nova",
        routing="regional",
        supports_adaptive_thinking=False,
        rejects_sampling_params=False,
        description="Amazon Nova Pro (existing working model)",
    ),
    "nova-pro-base": ModelProfile(
        key="nova-pro-base",
        model_id="amazon.nova-pro-v1:0",
        provider="nova",
        routing="regional",
        supports_adaptive_thinking=False,
        rejects_sampling_params=False,
        description="Amazon Nova Pro base model id",
    ),
}

# Approximate USD per 1M tokens for cost estimates in debug (optional).
PRICE_PER_MTTOK: dict[str, tuple[float, float]] = {
    "nova": (0.80, 3.20),
    "claude": (3.00, 15.00),  # conservative Sonnet-class estimate
}


class BedrockConfigError(RuntimeError):
    """Invalid or unavailable model / routing configuration."""


def resolve_model_key(
    cli_model: str | None = None,
    *,
    allow_global: bool | None = None,
) -> str:
    """Resolve model key from CLI / env.

    Default is nova-pro (proven on this account). Claude India/global profiles
    remain available when explicitly selected and enabled in Bedrock.
    """
    env_model = (os.environ.get("ACADLIFT_BEDROCK_MODEL") or "").strip()
    key = (cli_model or env_model or "nova-pro").strip()
    # Accept raw model ids as aliases.
    aliases = {
        "global.anthropic.claude-sonnet-5-5": "claude-sonnet-5-5-global",
        "global.anthropic.claude-opus-5-5": "claude-opus-5-5-global",
        "in.anthropic.claude-sonnet-5": "claude-sonnet-5-in",
        "apac.amazon.nova-pro-v1:0": "nova-pro",
        "amazon.nova-pro-v1:0": "nova-pro-base",
        "nova": "nova-pro",
        "sonnet": "claude-sonnet-5-in",
        "sonnet-5.5": "claude-sonnet-5-5-global",
        "opus": "claude-opus-5-5-global",
    }
    key = aliases.get(key, key)
    if key not in MODEL_CATALOG:
        raise BedrockConfigError(
            f"Unknown model '{key}'. Choose one of: {', '.join(MODEL_CATALOG)}"
        )
    profile = MODEL_CATALOG[key]
    if allow_global is None:
        allow_global = (os.environ.get("ACADLIFT_ALLOW_GLOBAL_INFERENCE") or "").lower() in {
            "1",
            "true",
            "yes",
        }
    if profile.routing == "global" and not allow_global:
        raise BedrockConfigError(
            f"Model '{key}' uses global inference routing. "
            "Pass --allow-global or set ACADLIFT_ALLOW_GLOBAL_INFERENCE=1 "
            "to process identifiable student data outside India routing. "
            "Default safe choice: claude-sonnet-5-in or nova-pro."
        )
    return key


def get_profile(key: str) -> ModelProfile:
    if key not in MODEL_CATALOG:
        raise BedrockConfigError(f"Unknown model key: {key}")
    return MODEL_CATALOG[key]


def session(profile: str = PROFILE, region: str = REGION):
    return boto3.Session(profile_name=profile, region_name=region)


def runtime_client(sess=None):
    sess = sess or session()
    return sess.client(
        "bedrock-runtime",
        config=Config(
            connect_timeout=BEDROCK_CONNECT_TIMEOUT_SEC,
            read_timeout=BEDROCK_READ_TIMEOUT_SEC,
            retries={"max_attempts": BEDROCK_MAX_ATTEMPTS, "mode": "standard"},
        ),
    )


def ensure_model_usable(sess, profile: ModelProfile) -> None:
    """Best-effort access check; do not invent availability."""
    bedrock = sess.client("bedrock")
    available: set[str] = set()
    try:
        listed = bedrock.list_foundation_models(
            byOutputModality="TEXT",
            byInferenceType="ON_DEMAND",
        )
        available |= {
            m["modelId"] for m in listed.get("modelSummaries", []) if m.get("modelId")
        }
    except ClientError:
        # Listing may be denied; invocation will fail later with a clear error.
        return
    try:
        profiles = bedrock.list_inference_profiles(typeEquals="SYSTEM_DEFINED")
        for item in profiles.get("inferenceProfileSummaries", []):
            pid = item.get("inferenceProfileId")
            if pid:
                available.add(pid)
    except ClientError:
        pass
    # Inference profile ids (in./global./apac.) often appear only in profile list.
    if available and profile.model_id not in available:
        # Soft warning path: still allow attempt; raise only if clearly a nova base missing.
        if profile.provider == "nova" and profile.model_id not in available:
            # Try alternate nova id.
            alts = [p.model_id for p in MODEL_CATALOG.values() if p.provider == "nova"]
            if not any(a in available for a in alts):
                raise BedrockConfigError(
                    f"No Nova Pro model ids found enabled in {REGION}."
                )


def stage_effort(stage: str) -> StageEffort:
    if stage.startswith("evaluate") or stage.startswith("visual") or "diagram" in stage:
        return "high"
    if stage.startswith("extract") or stage.startswith("ocr_verify"):
        return "medium"
    return "low"


def build_converse_kwargs(
    profile: ModelProfile,
    *,
    messages: list[dict[str, Any]],
    max_tokens: int,
    stage: str,
    json_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build Converse kwargs without inventing unsupported parameters blindly."""
    kwargs: dict[str, Any] = {
        "modelId": profile.model_id,
        "messages": messages,
    }
    if profile.rejects_sampling_params:
        # Claude 5.x: omit temperature/top_p/top_k entirely.
        kwargs["inferenceConfig"] = {"maxTokens": max_tokens}
        # Adaptive thinking / effort via additionalModelRequestFields when Claude.
        effort = stage_effort(stage)
        amrf: dict[str, Any] = {}
        if profile.supports_adaptive_thinking:
            amrf["thinking"] = {"type": "adaptive"}
            # Effort controls depth for adaptive thinking on newer Claude.
            amrf["output_config"] = {"effort": effort}
        if amrf:
            kwargs["additionalModelRequestFields"] = amrf
    else:
        kwargs["inferenceConfig"] = {
            "maxTokens": max_tokens,
            "temperature": 0,
        }

    # Structured output when a schema is provided (Bedrock Converse outputConfig).
    if json_schema is not None:
        kwargs["outputConfig"] = {
            "textFormat": {
                "type": "json_schema",
                "structure": {
                    "jsonSchema": {
                        "schema": json.dumps(json_schema),
                        "name": f"acadlift_{stage}",
                        "description": f"AcadLift {stage} structured JSON",
                    }
                },
            }
        }
    return kwargs


def converse(
    client,
    profile: ModelProfile,
    *,
    prompt: str,
    images: list[tuple[str, bytes, str]],
    max_tokens: int,
    stage: str,
    json_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"text": prompt}]
    for name, data, fmt in images:
        content.append({"text": f"Attached image file: {name}"})
        content.append({"image": {"format": fmt, "source": {"bytes": data}}})
    messages = [{"role": "user", "content": content}]
    kwargs = build_converse_kwargs(
        profile,
        messages=messages,
        max_tokens=max_tokens,
        stage=stage,
        json_schema=json_schema,
    )
    try:
        response = client.converse(**kwargs)
    except ClientError as exc:
        # If structured output / thinking fields unsupported, retry stripped.
        code = exc.response.get("Error", {}).get("Code", "")
        message = exc.response.get("Error", {}).get("Message", str(exc))
        if code in {"ValidationException", "InvalidRequestException"} and (
            "outputConfig" in message
            or "thinking" in message
            or "temperature" in message
            or "output_config" in message
            or "effort" in message
        ):
            kwargs.pop("outputConfig", None)
            amrf = kwargs.get("additionalModelRequestFields") or {}
            amrf.pop("thinking", None)
            amrf.pop("output_config", None)
            if amrf:
                kwargs["additionalModelRequestFields"] = amrf
            else:
                kwargs.pop("additionalModelRequestFields", None)
            response = client.converse(**kwargs)
        else:
            raise
    blocks = response["output"]["message"]["content"]
    text_parts = []
    for block in blocks:
        if "text" in block:
            text_parts.append(block["text"])
    return {
        "text": "\n".join(text_parts),
        "stopReason": response.get("stopReason"),
        "usage": response.get("usage") or {},
        "model_id": profile.model_id,
        "model_key": profile.key,
        "routing": profile.routing,
        "stage": stage,
    }


def estimate_cost_usd(provider: str, usage: dict[str, Any]) -> float | None:
    prices = PRICE_PER_MTTOK.get(provider)
    if not prices:
        return None
    inn, out = prices
    try:
        return (int(usage.get("inputTokens") or 0) / 1e6) * inn + (
            int(usage.get("outputTokens") or 0) / 1e6
        ) * out
    except (TypeError, ValueError):
        return None
