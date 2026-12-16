# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""OAuth 2.0 consent flow, token storage, and secret-free token health checks.

Credentials live strictly behind the ``TokenStore`` protocol and are never
placed in ADK session state, Firestore, logs, or tool return dicts.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx

from app.config import (
    OAUTH_AUTHORIZE_URL,
    OAUTH_TOKEN_URL,
    REAUTH_COMMAND,
    SCOPES,
    Settings,
    load_settings,
)

logger = logging.getLogger(__name__)

_USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_EXPIRY_SKEW = timedelta(seconds=60)
_PERMANENT_OAUTH_ERRORS = frozenset(
    {"invalid_grant", "invalid_client", "unauthorized_client", "access_denied"}
)


class AuthRequiredError(RuntimeError):
    """Raised when OAuth credentials are missing, revoked, or cannot be refreshed."""


class TokenRefreshTransientError(RuntimeError):
    """Raised on transient network/5xx errors during OAuth token refresh."""


def validate_user_id(user_id: str) -> str:
    """Validate a Google Health user ID so it cannot traverse Firestore paths."""
    if (
        not isinstance(user_id, str)
        or not _USER_ID_RE.fullmatch(user_id)
        or (user_id.startswith("__") and user_id.endswith("__"))
    ):
        raise ValueError("Invalid health user ID format.")
    return user_id


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_utc(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


@dataclass(frozen=True)
class StoredToken:
    """Persisted OAuth 2.0 credential bundle with redacted ``repr``."""

    access_token: str | None
    refresh_token: str | None
    token_uri: str = OAUTH_TOKEN_URL
    client_id: str | None = None
    client_secret: str | None = None
    scopes: tuple[str, ...] = ()
    expiry: str | None = None
    health_user_id: str | None = None
    updated_at: str | None = None
    revoked: bool = False

    def __repr__(self) -> str:
        return (
            "StoredToken("
            f"has_access_token={bool(self.access_token)}, "
            f"has_refresh_token={bool(self.refresh_token)}, "
            f"scopes={list(self.scopes)!r}, "
            f"expiry={self.expiry!r}, "
            f"health_user_id_set={bool(self.health_user_id)}, "
            f"revoked={self.revoked})"
        )

    def to_storage_dict(self) -> dict[str, Any]:
        return {
            "access_token": self.access_token,
            "refresh_token": self.refresh_token,
            "token_uri": self.token_uri,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "scopes": list(self.scopes),
            "expiry": self.expiry,
            "health_user_id": self.health_user_id,
            "updated_at": self.updated_at,
            "revoked": self.revoked,
        }

    @classmethod
    def from_storage_dict(cls, data: dict[str, Any]) -> StoredToken:
        raw_scopes = data.get("scopes") or []
        if not isinstance(raw_scopes, list):
            raw_scopes = []
        scopes = tuple(s for s in raw_scopes if isinstance(s, str) and s in SCOPES)
        raw_uid = data.get("health_user_id")
        uid = validate_user_id(raw_uid) if isinstance(raw_uid, str) and raw_uid else None
        token_uri = data.get("token_uri") or OAUTH_TOKEN_URL
        if not isinstance(token_uri, str) or token_uri != OAUTH_TOKEN_URL:
            # Pin refresh destination to Google's official HTTPS token endpoint.
            token_uri = OAUTH_TOKEN_URL
        return cls(
            access_token=data.get("access_token")
            if isinstance(data.get("access_token"), str)
            else None,
            refresh_token=data.get("refresh_token")
            if isinstance(data.get("refresh_token"), str)
            else None,
            token_uri=token_uri,
            client_id=data.get("client_id")
            if isinstance(data.get("client_id"), str)
            else None,
            client_secret=data.get("client_secret")
            if isinstance(data.get("client_secret"), str)
            else None,
            scopes=scopes,
            expiry=data.get("expiry") if isinstance(data.get("expiry"), str) else None,
            health_user_id=uid,
            updated_at=data.get("updated_at")
            if isinstance(data.get("updated_at"), str)
            else None,
            revoked=bool(data.get("revoked", False)),
        )


@runtime_checkable
class TokenStore(Protocol):
    """Abstract storage for the user's offline OAuth 2.0 token."""

    def load(self) -> StoredToken | None: ...
    def save(self, token: StoredToken) -> None: ...
    def clear(self) -> None: ...


class LocalFileTokenStore:
    """Stores the OAuth token in a ``0600`` JSON file inside a ``0700`` directory.

    Intended strictly for local Phase 1 prototyping.
    """

    # TODO(security): For Phase 3 Cloud Run deployment, implement a
    # SecretManagerTokenStore backed by Google Cloud Secret Manager instead of
    # storing OAuth tokens on local disk.

    def __init__(self, path: Path) -> None:
        self._path = Path(path).expanduser()

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> StoredToken | None:
        if self._path.is_symlink():
            raise AuthRequiredError(
                f"Refusing to read symlinked token file. Remove it and run {REAUTH_COMMAND}."
            )
        if not self._path.exists():
            return None
        try:
            raw = self._path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("Token payload must be a JSON object.")
            return StoredToken.from_storage_dict(parsed)
        except (OSError, ValueError) as exc:
            logger.warning("Stored OAuth token file could not be read (%s).", type(exc).__name__)
            raise AuthRequiredError(
                f"Stored OAuth token is unreadable. Re-run {REAUTH_COMMAND}."
            ) from exc

    def save(self, token: StoredToken) -> None:
        if self._path.is_symlink():
            raise AuthRequiredError(
                "Refusing to overwrite symlinked token file."
            )
        parent = self._path.parent
        parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(parent, 0o700)
        except OSError:
            logger.debug("Could not tighten permissions on token parent directory.")

        payload = json.dumps(token.to_storage_dict(), indent=2).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=".token-", suffix=".tmp", dir=str(parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                os.fchmod(handle.fileno(), 0o600)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self._path)
            os.chmod(self._path, 0o600)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise

    def clear(self) -> None:
        if self._path.is_symlink():
            raise AuthRequiredError("Refusing to remove symlinked token file.")
        try:
            self._path.unlink()
        except FileNotFoundError:
            pass


class InMemoryTokenStore:
    """Zero-dependency token store for unit tests and local evals."""

    def __init__(self, initial: StoredToken | None = None) -> None:
        self._token = initial

    def load(self) -> StoredToken | None:
        return self._token

    def save(self, token: StoredToken) -> None:
        self._token = token

    def clear(self) -> None:
        self._token = None


_TOKEN_STORE: TokenStore | None = None


def get_token_store(settings: Settings | None = None) -> TokenStore:
    """Return the active ``TokenStore`` (env-selected, overridable in tests)."""
    global _TOKEN_STORE
    if _TOKEN_STORE is not None:
        return _TOKEN_STORE
    cfg = settings or load_settings()
    if cfg.token_backend == "memory":
        _TOKEN_STORE = InMemoryTokenStore()
    else:
        _TOKEN_STORE = LocalFileTokenStore(cfg.token_path)
    return _TOKEN_STORE


def set_token_store(store: TokenStore | None) -> None:
    global _TOKEN_STORE
    _TOKEN_STORE = store


def reset_token_store() -> None:
    global _TOKEN_STORE
    _TOKEN_STORE = None


def get_token_health(
    store: TokenStore, *, now: datetime | None = None
) -> dict[str, Any]:
    """Return non-secret metadata describing OAuth token readiness."""
    current = now or _utc_now()
    try:
        token = store.load()
    except AuthRequiredError:
        return {
            "state": "invalid",
            "has_refresh_token": False,
            "access_token_expires_at": None,
            "granted_scopes": [],
            "missing_scopes": sorted(SCOPES.keys()),
            "health_user_id_linked": False,
            "updated_at": None,
            "reauth_command": REAUTH_COMMAND,
        }

    if token is None:
        return {
            "state": "missing",
            "has_refresh_token": False,
            "access_token_expires_at": None,
            "granted_scopes": [],
            "missing_scopes": sorted(SCOPES.keys()),
            "health_user_id_linked": False,
            "updated_at": None,
            "reauth_command": REAUTH_COMMAND,
        }

    granted = sorted(token.scopes)
    missing = sorted(set(SCOPES.keys()) - set(token.scopes))
    expiry_dt = _parse_utc(token.expiry)
    has_refresh = bool(token.refresh_token)

    if token.revoked or (not token.access_token and not has_refresh):
        state = "auth_required"
    elif token.access_token and expiry_dt is not None and expiry_dt > current + _EXPIRY_SKEW:
        state = "valid"
    elif has_refresh:
        state = "expired_refreshable"
    else:
        state = "auth_required"

    return {
        "state": state,
        "has_refresh_token": has_refresh,
        "access_token_expires_at": token.expiry,
        "granted_scopes": granted,
        "missing_scopes": missing,
        "health_user_id_linked": bool(token.health_user_id),
        "updated_at": token.updated_at,
        "reauth_command": REAUTH_COMMAND if state in ("auth_required", "missing") else None,
    }


def resolve_health_user_id(
    settings: Settings, store: TokenStore
) -> str | None:
    """Return the validated ``healthUserId`` without making network calls."""
    if settings.health_user_id:
        return validate_user_id(settings.health_user_id)
    try:
        token = store.load()
    except AuthRequiredError:
        return None
    if token and token.health_user_id:
        return validate_user_id(token.health_user_id)
    return None


def get_valid_access_token(
    store: TokenStore,
    *,
    settings: Settings | None = None,
    http_client: httpx.Client | None = None,
    force_refresh: bool = False,
    now: datetime | None = None,
) -> tuple[str, StoredToken]:
    """Return a valid OAuth access token, refreshing with the refresh token if needed.

    Marks the stored token as ``revoked=True`` on permanent OAuth errors such as
    ``invalid_grant`` (e.g., 7-day Testing-mode refresh token expiration) so
    subsequent scheduled ticks do not hammer Google's token endpoint until the
    user re-authenticates.
    """
    current = now or _utc_now()
    cfg = settings or load_settings()
    token = store.load()
    if token is None:
        raise AuthRequiredError(
            f"No Google Health OAuth token found. Run {REAUTH_COMMAND}."
        )
    if token.revoked:
        raise AuthRequiredError(
            f"Google Health OAuth token was revoked or expired. Run {REAUTH_COMMAND}."
        )

    expiry_dt = _parse_utc(token.expiry)
    if (
        not force_refresh
        and token.access_token
        and expiry_dt is not None
        and expiry_dt > current + _EXPIRY_SKEW
    ):
        return token.access_token, token

    if not token.refresh_token:
        raise AuthRequiredError(
            f"Google Health access token expired and no refresh token is stored. "
            f"Run {REAUTH_COMMAND}."
        )

    client_id = cfg.oauth_client_id or token.client_id
    client_secret = cfg.oauth_client_secret or token.client_secret
    if not client_id:
        raise AuthRequiredError(
            f"Missing OAuth client ID for token refresh. Run {REAUTH_COMMAND}."
        )

    form_data: dict[str, str] = {
        "grant_type": "refresh_token",
        "refresh_token": token.refresh_token,
        "client_id": client_id,
    }
    if client_secret:
        form_data["client_secret"] = client_secret

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=20.0)
    try:
        response = client.post(
            OAUTH_TOKEN_URL,
            data=form_data,
            headers={"Accept": "application/json"},
        )
    except httpx.TransportError as exc:
        raise TokenRefreshTransientError(
            f"Network error refreshing OAuth token ({type(exc).__name__})."
        ) from exc
    finally:
        if owns_client:
            client.close()

    if response.status_code >= 500 or response.status_code == 429:
        raise TokenRefreshTransientError(
            f"OAuth token endpoint temporarily unavailable (HTTP {response.status_code})."
        )

    if response.status_code != 200:
        error_code = "unknown_error"
        try:
            body = response.json()
            if isinstance(body, dict) and isinstance(body.get("error"), str):
                error_code = " ".join(body["error"].split())[:64] or "unknown_error"
        except ValueError:
            pass
        if error_code in _PERMANENT_OAUTH_ERRORS or response.status_code in (400, 401):
            store.save(replace(token, access_token=None, revoked=True, updated_at=_format_utc(current)))
            raise AuthRequiredError(
                f"Google Health OAuth refresh failed ({error_code}). "
                f"Re-authenticate with: {REAUTH_COMMAND}"
            )
        raise TokenRefreshTransientError(
            f"Unexpected OAuth token refresh status HTTP {response.status_code}."
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise TokenRefreshTransientError("OAuth token endpoint returned invalid JSON.") from exc

    new_access = payload.get("access_token")
    if not isinstance(new_access, str) or not new_access:
        raise TokenRefreshTransientError("OAuth token response omitted access_token.")

    expires_in = payload.get("expires_in", 3600)
    try:
        expires_seconds = max(60, int(expires_in))
    except (TypeError, ValueError):
        expires_seconds = 3600

    new_refresh = payload.get("refresh_token")
    refresh_token = (
        new_refresh if isinstance(new_refresh, str) and new_refresh else token.refresh_token
    )
    raw_scope = payload.get("scope")
    if isinstance(raw_scope, str) and raw_scope.strip():
        scopes = tuple(sorted(s for s in raw_scope.split() if s in SCOPES))
    else:
        scopes = token.scopes

    updated = replace(
        token,
        access_token=new_access,
        refresh_token=refresh_token,
        scopes=scopes,
        expiry=_format_utc(current + timedelta(seconds=expires_seconds)),
        updated_at=_format_utc(current),
        revoked=False,
    )
    store.save(updated)
    return new_access, updated


def _build_installed_app_flow(settings: Settings) -> Any:
    from google_auth_oauthlib.flow import InstalledAppFlow

    requested_scopes = list(SCOPES.keys())
    if settings.oauth_client_secrets_file is not None:
        secrets_path = settings.oauth_client_secrets_file
        if not secrets_path.is_file():
            raise AuthRequiredError(
                f"OAuth client secrets file not found at {secrets_path}."
            )
        return InstalledAppFlow.from_client_secrets_file(
            str(secrets_path),
            scopes=requested_scopes,
            autogenerate_code_verifier=True,
        )

    if settings.oauth_client_id and settings.oauth_client_secret:
        client_config = {
            "installed": {
                "client_id": settings.oauth_client_id,
                "client_secret": settings.oauth_client_secret,
                "auth_uri": OAUTH_AUTHORIZE_URL,
                "token_uri": OAUTH_TOKEN_URL,
                "redirect_uris": ["http://127.0.0.1"],
            }
        }
        return InstalledAppFlow.from_client_config(
            client_config,
            scopes=requested_scopes,
            autogenerate_code_verifier=True,
        )

    raise AuthRequiredError(
        "Configure GOOGLE_HEALTH_CLIENT_SECRETS_FILE (recommended) or both "
        "GOOGLE_HEALTH_OAUTH_CLIENT_ID and GOOGLE_HEALTH_OAUTH_CLIENT_SECRET in .env "
        "before running auth."
    )


def run_local_oauth_flow(
    settings: Settings,
    store: TokenStore,
    *,
    port: int = 0,
    open_browser: bool = True,
    timeout_seconds: int = 300,
) -> StoredToken:
    """Run an interactive loopback (127.0.0.1) PKCE OAuth 2.0 flow and save the token."""
    from app.health_client import HealthApiClient

    if not (0 <= port <= 65535):
        raise ValueError("OAuth loopback port must be between 0 and 65535.")

    flow = _build_installed_app_flow(settings)
    # Allow Google's granular consent screen to return a subset of requested scopes
    # without oauthlib raising a scope-mismatch exception; we validate below.
    previous_relax = os.environ.get("OAUTHLIB_RELAX_TOKEN_SCOPE")
    os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"
    try:
        creds = flow.run_local_server(
            host="127.0.0.1",
            bind_addr="127.0.0.1",
            port=port,
            open_browser=open_browser,
            timeout_seconds=timeout_seconds,
            access_type="offline",
            prompt="consent",
        )
    finally:
        if previous_relax is None:
            os.environ.pop("OAUTHLIB_RELAX_TOKEN_SCOPE", None)
        else:
            os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = previous_relax

    raw_scopes = set(creds.scopes or ())
    granted = tuple(sorted(s for s in raw_scopes if s in SCOPES))
    if not granted:
        raise AuthRequiredError(
            "No Google Health read-only scopes were granted during consent."
        )
    if any(s.endswith(".writeonly") for s in raw_scopes):
        raise AuthRequiredError(
            "Refusing token with unexpected write-only Google Health scope."
        )

    now = _utc_now()
    expiry_iso: str | None = None
    if creds.expiry is not None:
        exp = creds.expiry if creds.expiry.tzinfo else creds.expiry.replace(tzinfo=UTC)
        expiry_iso = _format_utc(exp)

    health_user_id: str | None = None
    if creds.token:
        with HealthApiClient(access_token=creds.token) as client:
            identity = client.get_identity()
            raw_uid = identity.get("healthUserId")
            if isinstance(raw_uid, str) and raw_uid:
                health_user_id = validate_user_id(raw_uid)

    if not health_user_id and settings.health_user_id:
        health_user_id = validate_user_id(settings.health_user_id)

    token = StoredToken(
        access_token=creds.token,
        refresh_token=creds.refresh_token,
        token_uri=OAUTH_TOKEN_URL,
        client_id=creds.client_id,
        client_secret=creds.client_secret,
        scopes=granted,
        expiry=expiry_iso,
        health_user_id=health_user_id,
        updated_at=_format_utc(now),
        revoked=False,
    )
    store.save(token)
    return token
