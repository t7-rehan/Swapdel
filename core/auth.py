"""Environment-backed access control helpers for Knowledge Base mutations."""

import hmac
import os
from typing import List, Optional


def load_kb_admin_keys() -> List[str]:
    """Load KB admin keys from SWAPDEL_KB_ADMIN_KEYS or SWAPDEL_KB_ADMIN_KEY."""
    keys: List[str] = []
    for var_name in ("SWAPDEL_KB_ADMIN_KEYS", "SWAPDEL_KB_ADMIN_KEY"):
        raw = os.getenv(var_name, "")
        for part in raw.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in keys:
                keys.append(cleaned)
    return keys


def is_kb_auth_configured() -> bool:
    """Return True when at least one KB admin credential is configured in environment."""
    return bool(load_kb_admin_keys())


def is_public_deployment() -> bool:
    """Detect hosted/public deployment flags where unauthenticated KB mutations must fail closed."""
    env_mode = os.getenv("SWAPDEL_DEPLOYMENT_ENV", "").strip().lower()
    if env_mode in ("production", "prod", "public", "cloud", "hosted"):
        return True
    if os.getenv("SWAPDEL_KB_LOCAL_ONLY", "").strip().lower() in ("0", "false", "no"):
        return True
    if os.getenv("STREAMLIT_SHARING_MODE", "").strip():
        return True
    return False


def verify_kb_admin_token(token: Optional[str]) -> bool:
    """Verify a candidate KB admin credential against env keys using constant-time comparison."""
    configured = load_kb_admin_keys()
    candidate = (token or "").strip()
    if not configured or not candidate:
        return False
    return any(hmac.compare_digest(candidate, valid) for valid in configured)


def require_kb_write_access(
    is_authorized: bool = True, auth_token: Optional[str] = None
) -> None:
    """Enforce KB mutation authorization, failing closed when env auth is configured or hosted."""
    if not is_authorized:
        raise PermissionError("Knowledge Base write rejected: caller not authorized.")

    if is_kb_auth_configured():
        if not verify_kb_admin_token(auth_token):
            raise PermissionError(
                "Valid KB admin credential required (SWAPDEL_KB_ADMIN_KEY is configured)."
            )
        return

    if is_public_deployment():
        raise PermissionError(
            "Knowledge Base modifications are disabled in hosted/public mode until "
            "SWAPDEL_KB_ADMIN_KEY is configured."
        )
