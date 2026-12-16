from __future__ import annotations

import json
import os
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.auth import (
    AuthRequiredError,
    InMemoryTokenStore,
    LocalFileTokenStore,
    StoredToken,
    TokenRefreshTransientError,
    get_token_health,
    get_valid_access_token,
    run_local_oauth_flow,
    validate_user_id,
)
from app.config import OAUTH_TOKEN_URL, SCOPE_ACTIVITY, SCOPE_SLEEP, load_settings

ACCESS = "ya29.secret-access-token-value"
REFRESH = "1//secret-refresh-token-value"
CLIENT_SECRET = "GOCSPX-secret-client-value"


def _make_token(*, expiry: str, revoked: bool = False) -> StoredToken:
    return StoredToken(
        access_token=ACCESS,
        refresh_token=REFRESH,
        client_id="client-123.apps.googleusercontent.com",
        client_secret=CLIENT_SECRET,
        scopes=(SCOPE_ACTIVITY, SCOPE_SLEEP),
        expiry=expiry,
        health_user_id="1234567890",
        updated_at="2026-12-15T00:00:00Z",
        revoked=revoked,
    )


def test_stored_token_repr_redacts_secrets() -> None:
    tok = _make_token(expiry="2026-12-16T00:00:00Z")
    text = repr(tok)
    assert ACCESS not in text
    assert REFRESH not in text
    assert CLIENT_SECRET not in text


def test_local_file_token_store_permissions_and_pinning(tmp_path: Path) -> None:
    token_dir = tmp_path / "secure_dir"
    token_path = token_dir / "token.json"
    store = LocalFileTokenStore(token_path)
    assert store.load() is None

    tok = _make_token(expiry="2026-12-16T00:00:00Z")
    store.save(tok)

    assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(token_dir.stat().st_mode) == 0o700

    # Tampered token_uri is pinned back to Google's official endpoint, unknown scopes dropped.
    raw = json.loads(token_path.read_text(encoding="utf-8"))
    raw["token_uri"] = "https://evil.example.com/token"
    raw["scopes"].append("https://www.googleapis.com/auth/cloud-platform")
    token_path.write_text(json.dumps(raw), encoding="utf-8")

    loaded = store.load()
    assert loaded is not None
    assert loaded.token_uri == OAUTH_TOKEN_URL
    assert "https://www.googleapis.com/auth/cloud-platform" not in loaded.scopes

    store.clear()
    assert not token_path.exists()


def test_local_file_token_store_rejects_symlink_and_corrupt_json(tmp_path: Path) -> None:
    target = tmp_path / "real.json"
    target.write_text("{}", encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    store = LocalFileTokenStore(link)

    with pytest.raises(AuthRequiredError, match="symlink"):
        store.load()
    with pytest.raises(AuthRequiredError, match="symlink"):
        store.save(_make_token(expiry="2026-12-16T00:00:00Z"))
    with pytest.raises(AuthRequiredError, match="symlink"):
        store.clear()

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text(f"{{not-json {ACCESS}", encoding="utf-8")
    with pytest.raises(AuthRequiredError) as exc_info:
        LocalFileTokenStore(corrupt).load()
    assert ACCESS not in str(exc_info.value)


def test_get_token_health_never_leaks_secrets() -> None:
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    assert get_token_health(InMemoryTokenStore(), now=now)["state"] == "missing"

    valid_store = InMemoryTokenStore(_make_token(expiry="2026-12-15T13:00:00Z"))
    health = get_token_health(valid_store, now=now)
    assert health["state"] == "valid"
    assert len(health["missing_scopes"]) == 1
    serialized = json.dumps(health)
    for secret in (ACCESS, REFRESH, CLIENT_SECRET):
        assert secret not in serialized

    exp_store = InMemoryTokenStore(_make_token(expiry="2026-12-15T11:00:00Z"))
    assert get_token_health(exp_store, now=now)["state"] == "expired_refreshable"

    rev_store = InMemoryTokenStore(_make_token(expiry="2026-12-15T13:00:00Z", revoked=True))
    assert get_token_health(rev_store, now=now)["state"] == "auth_required"


def test_refresh_success_and_invalid_grant_marks_revoked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GOOGLE_HEALTH_OAUTH_CLIENT_ID", raising=False)
    monkeypatch.delenv("GOOGLE_HEALTH_OAUTH_CLIENT_SECRET", raising=False)
    cfg = load_settings()
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)

    # Cached valid token does not hit network.
    store = InMemoryTokenStore(_make_token(expiry="2026-12-15T13:00:00Z"))
    tok, _ = get_valid_access_token(store, settings=cfg, now=now)
    assert tok == ACCESS

    # Expired token refreshes cleanly.
    exp_store = InMemoryTokenStore(_make_token(expiry="2026-12-15T11:00:00Z"))

    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == OAUTH_TOKEN_URL
        return httpx.Response(
            200,
            json={"access_token": "ya29.refreshed-token", "expires_in": 3600},
        )

    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as http:
        new_tok, saved = get_valid_access_token(
            exp_store, settings=cfg, http_client=http, now=now
        )
    assert new_tok == "ya29.refreshed-token"
    assert saved.expiry == "2026-12-15T13:00:00Z"
    assert saved.refresh_token == REFRESH

    # Transient 503 does NOT revoke token.
    exp_store2 = InMemoryTokenStore(_make_token(expiry="2026-12-15T11:00:00Z"))
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(503))) as http:
        with pytest.raises(TokenRefreshTransientError):
            get_valid_access_token(exp_store2, settings=cfg, http_client=http, now=now)
    assert exp_store2.load() is not None and not exp_store2.load().revoked

    # invalid_grant marks token revoked and prevents subsequent calls to Google.
    calls = 0

    def invalid_grant(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": "invalid_grant"})

    with httpx.Client(transport=httpx.MockTransport(invalid_grant)) as http:
        with pytest.raises(AuthRequiredError, match="invalid_grant"):
            get_valid_access_token(exp_store2, settings=cfg, http_client=http, now=now)
        with pytest.raises(AuthRequiredError, match="revoked"):
            get_valid_access_token(
                exp_store2, settings=cfg, http_client=http, now=now + timedelta(minutes=30)
            )
    assert calls == 1
    assert exp_store2.load() is not None and exp_store2.load().revoked is True


@pytest.mark.parametrize("bad_uid", ["", "../admin", "a/b", "user id", "__name__", "x" * 129])
def test_validate_user_id_rejects_unsafe(bad_uid: str) -> None:
    with pytest.raises(ValueError):
        validate_user_id(bad_uid)


def test_run_local_oauth_flow_loopback_pkce_and_partial_consent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_HEALTH_OAUTH_CLIENT_ID", "cid")
    monkeypatch.setenv("GOOGLE_HEALTH_OAUTH_CLIENT_SECRET", "csec")
    monkeypatch.delenv("GOOGLE_HEALTH_CLIENT_SECRETS_FILE", raising=False)
    monkeypatch.delenv("OAUTHLIB_RELAX_TOKEN_SCOPE", raising=False)
    cfg = load_settings()
    store = InMemoryTokenStore()

    fake_creds = SimpleNamespace(
        token=ACCESS,
        refresh_token=REFRESH,
        client_id="cid",
        client_secret="csec",
        scopes=[SCOPE_ACTIVITY],  # Partial consent: only 1 of 3 scopes granted.
        expiry=datetime(2026, 12, 16, 1, 0, 0),
    )
    fake_flow = MagicMock()
    fake_flow.run_local_server.return_value = fake_creds

    fake_client = MagicMock()
    fake_client.__enter__.return_value = fake_client
    fake_client.get_identity.return_value = {"healthUserId": "998877"}

    with (
        patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_config", return_value=fake_flow) as from_cfg,
        patch("app.health_client.HealthApiClient", return_value=fake_client),
    ):
        saved = run_local_oauth_flow(cfg, store, port=0, open_browser=False)

    assert from_cfg.call_args.kwargs["autogenerate_code_verifier"] is True
    run_kwargs = fake_flow.run_local_server.call_args.kwargs
    assert run_kwargs["host"] == "127.0.0.1"
    assert run_kwargs["bind_addr"] == "127.0.0.1"
    assert run_kwargs["access_type"] == "offline"
    assert run_kwargs["prompt"] == "consent"
    assert "OAUTHLIB_RELAX_TOKEN_SCOPE" not in os.environ
    assert saved.scopes == (SCOPE_ACTIVITY,)
    assert saved.health_user_id == "998877"

    # Reject unexpected write-only scope.
    fake_creds.scopes = [
        SCOPE_ACTIVITY,
        "https://www.googleapis.com/auth/googlehealth.sleep.writeonly",
    ]
    with patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_config", return_value=fake_flow):
        with pytest.raises(AuthRequiredError, match="write-only"):
            run_local_oauth_flow(cfg, store, open_browser=False)
