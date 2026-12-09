"""Deployment access checks for the ShieldBot Gradio interface.

The coursework application is local-only by default. Any network binding or
Gradio share tunnel must use Gradio authentication. Network deployments should
also sit behind an HTTPS reverse proxy; Gradio's application password is not a
replacement for transport encryption.
"""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Mapping


_USERNAME_ENV = "SHIELDBOT_UI_AUTH_USERNAME"
_PASSWORD_ENV = "SHIELDBOT_UI_AUTH_PASSWORD"
_PLACEHOLDER_PASSWORDS = {
    "password",
    "changeme",
    "change-me",
    "replace-me",
    "replace_with_a_secure_password",
    "your_password_here",
}


def is_loopback_host(host: str) -> bool:
    """Return True only for localhost or an IP address marked loopback."""
    if not isinstance(host, str) or not host.strip():
        raise ValueError("UI host must be a non-empty hostname or IP address.")

    normalized = host.strip().casefold()
    if normalized in {"localhost", "localhost."}:
        return True
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        # A DNS name other than localhost may resolve to a network interface.
        # Treat it as externally reachable rather than guessing its DNS result.
        return False


def resolve_launch_auth(
    host: str,
    share: bool,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str] | None:
    """Validate deployment exposure and return the Gradio auth tuple.

    Local loopback launches may remain unauthenticated for coursework use.
    Non-loopback binds and temporary public share links require credentials.
    Credentials, when supplied, are validated even on a local launch.
    """
    env = environ if environ is not None else os.environ
    username = str(env.get(_USERNAME_ENV, "")).strip()
    password = str(env.get(_PASSWORD_ENV, ""))

    if bool(username) != bool(password):
        raise ValueError(
            f"Set both {_USERNAME_ENV} and {_PASSWORD_ENV}, or leave both unset."
        )

    auth: tuple[str, str] | None = None
    if username and password:
        if len(username) > 128:
            raise ValueError("ShieldBot UI auth username cannot exceed 128 characters.")
        if len(password) < 16 or len(password) > 1024:
            raise ValueError("ShieldBot UI auth password must be between 16 and 1024 characters.")
        if password != password.strip():
            raise ValueError("ShieldBot UI auth password cannot start or end with whitespace.")
        if password.casefold() in _PLACEHOLDER_PASSWORDS or password.casefold().startswith("replace_"):
            raise ValueError("Replace the placeholder ShieldBot UI auth password with a strong secret.")
        auth = (username, password)

    externally_reachable = bool(share) or not is_loopback_host(host)
    if externally_reachable and auth is None:
        raise RuntimeError(
            "ShieldBot refuses unauthenticated network access. Set both "
            f"{_USERNAME_ENV} and {_PASSWORD_ENV} in .env before using a non-loopback "
            "host or --share. For network deployment, also use an HTTPS reverse proxy."
        )

    return auth
