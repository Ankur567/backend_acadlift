"""Async Azure OpenAI REST client for Chat Completions and optional Embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from app.core.config import (
    azure_openai_api_key,
    azure_openai_api_version,
    azure_openai_chat_deployment,
    azure_openai_embedding_deployment,
    azure_openai_endpoint,
)
from app.core.logging import get_logger

logger = get_logger("acadlift.rag.azure_openai")


class AzureOpenAIError(RuntimeError):
    """Raised when an Azure OpenAI API call fails or is misconfigured."""


@dataclass(frozen=True)
class AzureOpenAIConfig:
    endpoint: str
    api_key: str
    chat_deployment: str
    api_version: str
    embedding_deployment: str = ""

    @classmethod
    def from_env(cls) -> "AzureOpenAIConfig":
        return cls(
            endpoint=azure_openai_endpoint(),
            api_key=azure_openai_api_key(),
            chat_deployment=azure_openai_chat_deployment(),
            api_version=azure_openai_api_version(),
            embedding_deployment=azure_openai_embedding_deployment(),
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.endpoint and self.api_key and self.chat_deployment)

    @property
    def has_embeddings(self) -> bool:
        return bool(self.endpoint and self.api_key and self.embedding_deployment)


def _is_reasoning_model(deployment: str) -> bool:
    lower = deployment.lower()
    return (
        lower.startswith(("gpt-5", "o1", "o3", "o4"))
        or "gpt-5" in lower
        or "o3-" in lower
        or "o4-" in lower
    )


class AzureOpenAIClient:
    """Lightweight async HTTP client for Azure OpenAI deployments."""

    def __init__(self, config: AzureOpenAIConfig | None = None, timeout: float = 30.0) -> None:
        self.config = config or AzureOpenAIConfig.from_env()
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return self.config.is_configured

    @property
    def has_embeddings(self) -> bool:
        return self.config.has_embeddings

    def _headers(self) -> dict[str, str]:
        return {
            "api-key": self.config.api_key,
            "Content-Type": "application/json",
        }

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 900,
        json_mode: bool = False,
        reasoning_effort: str = "minimal",
        temperature: float = 0.2,
    ) -> str:
        if not self.config.is_configured:
            raise AzureOpenAIError(
                "Azure OpenAI is not configured. Set AZURE_OPENAI_API_KEY, "
                "AZURE_OPENAI_ENDPOINT, and AZURE_OPENAI_CHAT_DEPLOYMENT."
            )

        url = (
            f"{self.config.endpoint}/openai/deployments/"
            f"{self.config.chat_deployment}/chat/completions"
            f"?api-version={self.config.api_version}"
        )

        body: dict[str, Any] = {"messages": messages}
        if _is_reasoning_model(self.config.chat_deployment):
            body["max_completion_tokens"] = max_tokens
            body["reasoning_effort"] = reasoning_effort
        else:
            body["max_tokens"] = max_tokens
            body["temperature"] = temperature

        if json_mode:
            body["response_format"] = {"type": "json_object"}

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, headers=self._headers(), json=body)
        except httpx.TimeoutException as exc:
            raise AzureOpenAIError("Azure OpenAI request timed out.") from exc
        except httpx.HTTPError as exc:
            raise AzureOpenAIError(f"Could not reach Azure OpenAI: {exc}") from exc

        if response.status_code >= 400:
            # Retry once without reasoning_effort if a custom deployment rejects that parameter
            if response.status_code == 400 and "reasoning_effort" in response.text and "reasoning_effort" in body:
                body.pop("reasoning_effort", None)
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(url, headers=self._headers(), json=body)

        if response.status_code >= 400:
            detail = response.text[:400]
            logger.warning("azure_openai_error status=%s detail=%s", response.status_code, detail)
            raise AzureOpenAIError(f"Azure OpenAI returned HTTP {response.status_code}: {detail}")

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise AzureOpenAIError("Azure OpenAI returned no completion choices.")
        content = (choices[0].get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise AzureOpenAIError("Azure OpenAI returned an empty response.")
        return content.strip()

    async def create_embeddings(self, texts: list[str]) -> list[list[float]]:
        if not self.config.has_embeddings:
            raise AzureOpenAIError("AZURE_OPENAI_EMBEDDING_DEPLOYMENT is not configured.")
        if not texts:
            return []

        url = (
            f"{self.config.endpoint}/openai/deployments/"
            f"{self.config.embedding_deployment}/embeddings"
            f"?api-version={self.config.api_version}"
        )

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, headers=self._headers(), json={"input": texts})
        except httpx.HTTPError as exc:
            raise AzureOpenAIError(f"Embedding request failed: {exc}") from exc

        if response.status_code >= 400:
            raise AzureOpenAIError(f"Azure OpenAI embeddings HTTP {response.status_code}: {response.text[:300]}")

        data = response.json()
        rows = sorted(data.get("data") or [], key=lambda item: item.get("index", 0))
        return [row["embedding"] for row in rows]
