"""Cognito JWT verification for FastAPI dependencies."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Annotated, Any

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWKClient

from app.core.config import load_env

_bearer = HTTPBearer(auto_error=False)
_jwks_client: PyJWKClient | None = None
_jwks_url: str | None = None


@dataclass(frozen=True)
class CognitoClaims:
    sub: str
    email: str | None = None
    phone: str | None = None
    name: str | None = None
    username: str | None = None
    token_use: str | None = None
    raw: dict[str, Any] | None = None


def cognito_region() -> str:
    load_env()
    return (
        os.environ.get("COGNITO_REGION")
        or os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or "ap-south-1"
    ).strip()


def cognito_user_pool_id() -> str:
    load_env()
    value = (os.environ.get("COGNITO_USER_POOL_ID") or "").strip()
    if not value:
        raise RuntimeError("COGNITO_USER_POOL_ID is not set")
    return value


def cognito_app_client_id() -> str:
    load_env()
    value = (os.environ.get("COGNITO_APP_CLIENT_ID") or "").strip()
    if not value:
        raise RuntimeError("COGNITO_APP_CLIENT_ID is not set")
    return value


def cognito_issuer() -> str:
    return f"https://cognito-idp.{cognito_region()}.amazonaws.com/{cognito_user_pool_id()}"


def _get_jwks_client() -> PyJWKClient:
    global _jwks_client, _jwks_url
    url = f"{cognito_issuer()}/.well-known/jwks.json"
    if _jwks_client is None or _jwks_url != url:
        _jwks_client = PyJWKClient(url, cache_keys=True, lifespan=3600)
        _jwks_url = url
    return _jwks_client


def decode_cognito_token(token: str) -> CognitoClaims:
    try:
        signing_key = _get_jwks_client().get_signing_key_from_jwt(token)
        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            audience=cognito_app_client_id(),
            issuer=cognito_issuer(),
            options={"require": ["exp", "iss", "sub", "token_use"]},
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    token_use = payload.get("token_use")
    if token_use not in {"id", "access"}:
        raise HTTPException(status_code=401, detail="Unsupported token type")
    # Prefer ID tokens for profile claims; access tokens still identify the subject.
    if token_use == "id" and payload.get("aud") != cognito_app_client_id():
        raise HTTPException(status_code=401, detail="Token audience mismatch")
    if token_use == "access" and payload.get("client_id") != cognito_app_client_id():
        raise HTTPException(status_code=401, detail="Token client mismatch")

    exp = payload.get("exp")
    if isinstance(exp, (int, float)) and exp < time.time():
        raise HTTPException(status_code=401, detail="Token expired")

    return CognitoClaims(
        sub=str(payload["sub"]),
        email=payload.get("email"),
        phone=payload.get("phone_number"),
        name=payload.get("name"),
        username=payload.get("cognito:username") or payload.get("username"),
        token_use=token_use,
        raw=payload,
    )


async def get_current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> CognitoClaims:
    token: str | None = None
    if credentials is not None and credentials.scheme.lower() == "bearer":
        token = credentials.credentials
    if not token:
        # Allow ?token= for <img>/<iframe> asset loads that cannot send Authorization.
        token = request.query_params.get("token") or request.query_params.get("access_token")
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return decode_cognito_token(token)


CurrentUser = Annotated[CognitoClaims, Depends(get_current_user)]
