"""Configurable outgoing webhook dispatcher with bounded retries and SQLite logging."""

import hashlib
import hmac
import json
import logging
import os
import time
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlparse

import httpx

from config.settings import (
    WEBHOOK_BACKOFF_SECONDS,
    WEBHOOK_EVENT_TYPES,
    WEBHOOK_MAX_RETRIES,
    WEBHOOK_TIMEOUT_SECONDS,
)
from database.sqlite_store import SQLiteStore

logger = logging.getLogger("swapdel.webhooks")


def parse_webhook_urls_from_env(raw: Optional[str] = None) -> List[str]:
    """Parse and validate comma-separated webhook URLs from SWAPDEL_WEBHOOK_URLS."""
    value = raw if raw is not None else os.getenv("SWAPDEL_WEBHOOK_URLS", "")
    urls: List[str] = []
    for item in value.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        parsed = urlparse(cleaned)
        if parsed.scheme in ("http", "https") and parsed.netloc:
            urls.append(cleaned)
        else:
            logger.warning("Ignoring invalid webhook URL configured in environment.")
    return urls


class WebhookDispatcher:
    """Delivers JSON webhook events with bounded retries, optional HMAC signing, and SQLite logs."""

    def __init__(
        self,
        store: SQLiteStore,
        target_urls: Optional[List[str]] = None,
        signing_secret: Optional[str] = None,
        allowed_events: Optional[Iterable[str]] = None,
        max_retries: int = WEBHOOK_MAX_RETRIES,
        timeout_seconds: float = WEBHOOK_TIMEOUT_SECONDS,
        backoff_seconds: float = WEBHOOK_BACKOFF_SECONDS,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._store = store
        self._explicit_urls = target_urls
        self._explicit_secret = signing_secret
        self._allowed_events = set(allowed_events or WEBHOOK_EVENT_TYPES)
        self._max_retries = max(1, int(max_retries))
        self._timeout_seconds = float(timeout_seconds)
        self._backoff_seconds = max(0.0, float(backoff_seconds))
        self._http_client = http_client

    def _active_urls(self) -> List[str]:
        if self._explicit_urls is not None:
            return [
                u.strip()
                for u in self._explicit_urls
                if u.strip() and urlparse(u.strip()).scheme in ("http", "https") and urlparse(u.strip()).netloc
            ]
        return parse_webhook_urls_from_env()

    def _secret(self) -> str:
        if self._explicit_secret is not None:
            return self._explicit_secret
        return os.getenv("SWAPDEL_WEBHOOK_SECRET", "").strip()

    def _build_headers(self, event_type: str, body_bytes: bytes) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "X-Swapdel-Event": event_type,
        }
        secret = self._secret()
        if secret:
            sig = hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).hexdigest()
            headers["X-Swapdel-Signature"] = f"sha256={sig}"
        return headers

    def dispatch_event(
        self,
        event_type: str,
        ticket_id: Optional[int],
        data: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Send an event payload to all configured webhook URLs with bounded retries."""
        if event_type not in self._allowed_events:
            return []
        urls = self._active_urls()
        if not urls:
            return []

        envelope = {
            "event": event_type,
            "ticket_id": ticket_id,
            "data": data,
        }
        body_bytes = json.dumps(envelope, default=str).encode("utf-8")
        headers = self._build_headers(event_type, body_bytes)

        results: List[Dict[str, Any]] = []
        client_to_close: Optional[httpx.Client] = None
        client = self._http_client
        if client is None:
            client_to_close = httpx.Client(timeout=self._timeout_seconds)
            client = client_to_close

        try:
            for url in urls:
                res = self._send_with_retries(
                    client=client,
                    url=url,
                    event_type=event_type,
                    ticket_id=ticket_id,
                    envelope=envelope,
                    body_bytes=body_bytes,
                    headers=headers,
                )
                results.append(res)
        finally:
            if client_to_close is not None:
                client_to_close.close()
        return results

    def _send_with_retries(
        self,
        client: httpx.Client,
        url: str,
        event_type: str,
        ticket_id: Optional[int],
        envelope: Dict[str, Any],
        body_bytes: bytes,
        headers: Dict[str, str],
    ) -> Dict[str, Any]:
        last_http_status: Optional[int] = None
        last_error = ""
        attempts = 0
        status = "FAILED"

        for attempt in range(1, self._max_retries + 1):
            attempts = attempt
            try:
                resp = client.post(url, content=body_bytes, headers=headers)
                last_http_status = int(resp.status_code)
                if 200 <= last_http_status < 300:
                    status = "SUCCESS"
                    last_error = ""
                    break

                last_error = f"HTTP {last_http_status}"
                # Do not retry permanent 4xx errors except HTTP 429 rate limits
                if 400 <= last_http_status < 500 and last_http_status != 429:
                    break
            except Exception as exc:
                last_error = str(exc)[:300]

            if attempt < self._max_retries and self._backoff_seconds > 0:
                time.sleep(self._backoff_seconds * attempt)

        if status != "SUCCESS":
            logger.warning(
                "Webhook delivery failed event=%s ticket_id=%s target=%s attempts=%d error=%s",
                event_type,
                ticket_id,
                url,
                attempts,
                last_error,
            )

        self._store.log_webhook_delivery(
            ticket_id=ticket_id,
            event_type=event_type,
            target_url=url,
            attempt_count=attempts,
            status=status,
            http_status=last_http_status,
            error_message=last_error,
            payload=envelope,
        )
        return {
            "event_type": event_type,
            "target_url": url,
            "attempt_count": attempts,
            "status": status,
            "http_status": last_http_status,
            "error_message": last_error,
        }
