"""API key authentication, request-size guard, rate limiting, and sanitized error handling."""

from collections import deque
import hmac
import logging
import os
import threading
import time
from typing import Callable, Deque, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, Security, status
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from starlette.middleware.base import BaseHTTPMiddleware

from config.settings import (
    API_MAX_REQUEST_BYTES,
    API_RATE_LIMIT_REQUESTS,
    API_RATE_LIMIT_WINDOW_SECONDS,
)
from core.language_detector import UnsupportedLanguageError

logger = logging.getLogger("swapdel.api")

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)


def load_api_keys_from_env() -> List[str]:
    """Read API keys from SWAPDEL_API_KEYS or SWAPDEL_API_KEY environment variables."""
    keys: List[str] = []
    for var_name in ("SWAPDEL_API_KEYS", "SWAPDEL_API_KEY"):
        raw = os.getenv(var_name, "")
        for part in raw.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in keys:
                keys.append(cleaned)
    return keys


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client sliding-window rate limiter.

    Limitation: counts live inside each worker process only. When running multiple Uvicorn
    workers or distributed replicas, replace this limiter with a shared store (e.g. Redis).
    """

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self._hits: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for the given client bucket."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    """Reject oversized request bodies before JSON deserialization."""

    def __init__(self, app, max_bytes: int = API_MAX_REQUEST_BYTES) -> None:
        super().__init__(app)
        self.max_bytes = int(max_bytes)

    async def dispatch(self, request: Request, call_next: Callable):
        content_len = request.headers.get("content-length")
        if content_len:
            try:
                if int(content_len) > self.max_bytes:
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content={"detail": f"Request body exceeds {self.max_bytes} byte limit."},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "Invalid Content-Length header."},
                )

        body = await request.body()
        if len(body) > self.max_bytes:
            return JSONResponse(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                content={"detail": f"Request body exceeds {self.max_bytes} byte limit."},
            )
        return await call_next(request)


def build_auth_and_rate_limit_dependency(
    explicit_keys: Optional[List[str]] = None,
    rate_limiter: Optional[SlidingWindowRateLimiter] = None,
):
    """Create a FastAPI dependency enforcing API-key auth and sliding-window rate limits."""

    def _verify(
        request: Request,
        x_api_key: Optional[str] = Security(_api_key_header),
        bearer: Optional[HTTPAuthorizationCredentials] = Security(_bearer_scheme),
    ) -> str:
        configured = explicit_keys if explicit_keys is not None else load_api_keys_from_env()
        if not configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="API authentication is not configured. Set SWAPDEL_API_KEY or SWAPDEL_API_KEYS.",
            )

        candidate = (x_api_key or (bearer.credentials if bearer else "") or "").strip()
        if not candidate:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing API key. Provide X-API-Key header or Authorization: Bearer token.",
            )

        matched = any(hmac.compare_digest(candidate, valid) for valid in configured)
        if not matched:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid API key.",
            )

        if rate_limiter is not None:
            client_host = request.client.host if request.client else "unknown"
            bucket_id = f"{client_host}:{candidate[:8]}"
            allowed, retry_after = rate_limiter.allow(bucket_id)
            if not allowed:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Retry later.",
                    headers={"Retry-After": str(retry_after)},
                )
        return candidate

    return _verify


def register_exception_handlers(app: FastAPI) -> None:
    """Attach sanitized error handlers so internal tracebacks never leak to clients."""

    @app.exception_handler(UnsupportedLanguageError)
    async def _unsupported_lang_handler(_req: Request, exc: UnsupportedLanguageError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": str(exc)},
        )

    @app.exception_handler(ValueError)
    async def _value_error_handler(_req: Request, exc: ValueError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": str(exc)},
        )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_req: Request, exc: Exception):
        logger.exception("Unhandled error during API request: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error."},
        )
