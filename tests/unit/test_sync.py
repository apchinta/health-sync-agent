from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.auth import InMemoryTokenStore, StoredToken
from app.config import SCOPES, load_settings
from app.health_client import HealthApiClient
from app.store import InMemoryHealthStore
from app.sync import (
    main,
    parse_daily_rollup_point,
    parse_daily_summary_point,
    parse_intraday_point,
    parse_respiratory_summary_point,
    parse_sleep_point,
    run_daemon,
    run_sync,
)

ACCESS = "ya29.sync-test-secret-access"
REFRESH = "1//sync-test-secret-refresh"
TZ = ZoneInfo("America/Los_Angeles")


def _token(*, expiry: str = "2026-12-16T00:00:00Z", uid: str | None = "u42") -> StoredToken:
    return StoredToken(
        access_token=ACCESS,
        refresh_token=REFRESH,
        client_id="cid",
        client_secret="GOCSPX-sync-secret",
        scopes=tuple(SCOPES.keys()),
        expiry=expiry,
        health_user_id=uid,
    )


def _settings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HEALTH_STORE_BACKEND", "memory")
    monkeypatch.setenv("HEALTH_TOKEN_BACKEND", "memory")
    monkeypatch.setenv("HEALTH_TIMEZONE", "America/Los_Angeles")
    monkeypatch.delenv("HEALTH_USER_ID", raising=False)
    return load_settings()


def test_parsers_handle_string_int64_and_malformed() -> None:
    civil = {"date": {"year": 2026, "month": 12, "day": 15}}
    assert parse_daily_rollup_point("steps", {"civilStartTime": civil, "steps": {"countSum": "9421"}}) == (
        "2026-12-15",
        {"steps_count": 9421},
    )
    assert parse_daily_rollup_point("steps", {"civilStartTime": civil, "steps": {"countSum": "bad"}}) is None
    assert parse_daily_rollup_point(
        "active-minutes",
        {
            "civilStartTime": civil,
            "activeMinutes": {
                "activeMinutesRollupByActivityLevel": [
                    {"activityLevel": "LIGHT", "activeMinutesSum": "120"},
                    {"activityLevel": "VIGOROUS", "activeMinutesSum": "15"},
                ]
            },
        },
    ) == ("2026-12-15", {"active_minutes_by_level": {"LIGHT": 120, "VIGOROUS": 15}})
    assert parse_daily_rollup_point(
        "active-zone-minutes",
        {
            "civilStartTime": civil,
            "activeZoneMinutes": {
                "sumInFatBurnHeartZone": "20",
                "sumInCardioHeartZone": "10",
                "sumInPeakHeartZone": "4",
            },
        },
    ) == ("2026-12-15", {"active_zone_minutes": {"fat_burn": 20, "cardio": 10, "peak": 4}})

    assert parse_daily_summary_point(
        "daily-resting-heart-rate",
        {"dailyRestingHeartRate": {"date": civil["date"], "beatsPerMinute": "58"}},
    ) == ("2026-12-15", {"resting_heart_rate_bpm": 58})
    assert parse_daily_summary_point(
        "daily-heart-rate-variability",
        {
            "dailyHeartRateVariability": {
                "date": civil["date"],
                "averageHeartRateVariabilityMilliseconds": 54.321,
                "nonRemHeartRateBeatsPerMinute": "52",
            }
        },
    ) == ("2026-12-15", {"hrv_avg_ms": 54.32, "non_rem_hr_bpm": 52})

    assert parse_intraday_point(
        "heart-rate",
        {"heartRate": {"sampleTime": {"physicalTime": "2026-12-15T14:05:00Z"}, "beatsPerMinute": "72"}},
    ) == ("2026-12-15T14", "2026-12-15T14:05:00Z", 72)
    assert parse_intraday_point(
        "heart-rate",
        {"heartRate": {"sampleTime": {"physicalTime": "not-a-time"}, "beatsPerMinute": "72"}},
    ) is None

    sleep_doc = parse_sleep_point(
        {
            "dataPointName": "users/u42/dataTypes/sleep/dataPoints/slp_1",
            "sleep": {
                "type": "STAGES",
                "interval": {
                    "startTime": "2026-12-15T07:00:00Z",
                    "endTime": "2026-12-15T14:30:00Z",
                    "civilEndTime": civil,
                },
                "summary": {
                    "minutesAsleep": "420",
                    "minutesAwake": "30",
                    "minutesInSleepPeriod": "450",
                    "stagesSummary": [{"type": "DEEP", "minutes": "70", "count": "4"}],
                },
            },
        },
        tz=TZ,
        updated_at="2026-12-15T15:00:00Z",
    )
    assert sleep_doc is not None
    assert sleep_doc["session_id"] == "slp_1"
    assert sleep_doc["end_date"] == "2026-12-15"
    assert sleep_doc["summary"]["minutes_asleep"] == 420
    assert sleep_doc["summary"]["stages_summary"] == [{"type": "DEEP", "minutes": 70, "count": 4}]

    resp_doc = parse_respiratory_summary_point(
        {
            "respiratoryRateSleepSummary": {
                "sampleTime": {"physicalTime": "2026-12-15T14:30:00Z", "civilTime": civil},
                "fullSleepStats": {"breathsPerMinute": 14.25, "standardDeviation": 0.9},
            }
        },
        tz=TZ,
        updated_at="2026-12-15T15:00:00Z",
    )
    assert resp_doc is not None and resp_doc["date"] == "2026-12-15"
    assert resp_doc["full_sleep_stats"]["breaths_per_minute"] == 14.25


def test_run_sync_idempotent_and_flags_then_clears_anomaly(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = _settings(monkeypatch)
    t_store = InMemoryTokenStore(_token(uid=None))  # Forces getIdentity lookup.
    h_store = InMemoryHealthStore()
    now = datetime(2026, 12, 15, 20, 0, tzinfo=UTC)  # 12:00 PST on 2026-12-15.
    rhr_today = {"bpm": "70"}
    seen_sleep_filters: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/identity"):
            return httpx.Response(200, json={"healthUserId": "u42"})
        if path.endswith("/steps/dataPoints:dailyRollUp"):
            return httpx.Response(
                200,
                json={
                    "rollupDataPoints": [
                        {"civilStartTime": {"date": {"year": 2026, "month": 12, "day": 15}}, "steps": {"countSum": "5000"}}
                    ]
                },
            )
        if path.endswith("/heart-rate/dataPoints:reconcile"):
            return httpx.Response(
                200,
                json={
                    "dataPoints": [
                        {"heartRate": {"sampleTime": {"physicalTime": "2026-12-15T18:00:00Z"}, "beatsPerMinute": "65"}},
                        {"heartRate": {"sampleTime": {"physicalTime": "2026-12-15T18:30:00Z"}, "beatsPerMinute": "75"}},
                    ]
                },
            )
        if path.endswith("/daily-resting-heart-rate/dataPoints:reconcile"):
            pts = [
                {"dailyRestingHeartRate": {"date": {"year": 2026, "month": 12, "day": d}, "beatsPerMinute": str(58 + (d % 2))}}
                for d in range(9, 15)
            ]
            pts.append(
                {"dailyRestingHeartRate": {"date": {"year": 2026, "month": 12, "day": 15}, "beatsPerMinute": rhr_today["bpm"]}}
            )
            return httpx.Response(200, json={"dataPoints": pts})
        if path.endswith("/sleep/dataPoints:reconcile"):
            seen_sleep_filters.append(request.url.params["filter"])
            return httpx.Response(
                200,
                json={
                    "dataPoints": [
                        {
                            "dataPointName": "users/u42/dataTypes/sleep/dataPoints/main1",
                            "sleep": {
                                "type": "STAGES",
                                "interval": {
                                    "startTime": "2026-12-15T07:00:00Z",
                                    "endTime": "2026-12-15T14:00:00Z",
                                    "civilEndTime": {"date": {"year": 2026, "month": 12, "day": 15}},
                                },
                                "summary": {"minutesAsleep": "400", "minutesAwake": "20", "minutesInSleepPeriod": "420"},
                            },
                        }
                    ]
                },
            )
        if path.endswith(":dailyRollUp"):
            return httpx.Response(200, json={"rollupDataPoints": []})
        return httpx.Response(200, json={"dataPoints": []})

    def factory(tok: str) -> HealthApiClient:
        return HealthApiClient(
            access_token=tok,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleep_fn=lambda _s: None,
        )

    # Pre-seed an earlier nap on 2026-12-15 outside the returned batch to verify recomputation.
    h_store.upsert_sleep_sessions(
        "u42",
        [
            {
                "session_id": "nap0",
                "end_date": "2026-12-15",
                "start_time": "2026-12-15T01:00:00Z",
                "end_time": "2026-12-15T01:30:00Z",
                "summary": {"minutes_asleep": 30, "minutes_awake": 0, "minutes_in_sleep_period": 30},
            }
        ],
    )

    with caplog.at_level(logging.INFO):
        r1 = run_sync(
            trigger="scheduled",
            settings=cfg,
            token_store=t_store,
            health_store=h_store,
            client_factory=factory,
            now=now,
        )
    assert r1["status"] == "success"
    assert t_store.load().health_user_id == "u42"
    assert "sleep.interval.end_time" in seen_sleep_filters[0]
    assert r1["anomalies_flagged"] == 1
    assert r1["anomalies"][0]["metric"] == "resting_heart_rate_bpm"

    # Sleep total includes both pre-existing nap0 (30) and main1 (400).
    day15 = h_store.get_daily_summaries("u42", "2026-12-15", "2026-12-15")[0]
    assert day15["sleep_minutes_asleep"] == 430
    assert day15["sleep_session_count"] == 2

    # Run overlapping sync 30 minutes later: no duplicate samples, same stats.
    r2 = run_sync(
        trigger="scheduled",
        settings=cfg,
        token_store=t_store,
        health_store=h_store,
        client_factory=factory,
        now=now + timedelta(minutes=30),
    )
    assert r2["status"] == "success"
    buckets = h_store.get_intraday_buckets("u42", "heart-rate", "2026-12-15T18", "2026-12-15T18")
    assert len(buckets) == 1
    assert buckets[0]["count"] == 2
    assert buckets[0]["avg"] == 70.0
    assert len(h_store.get_sleep_sessions("u42", "2026-12-15", "2026-12-15")) == 2

    # Correct RHR back to baseline -> stale anomaly is deleted.
    rhr_today["bpm"] = "59"
    r3 = run_sync(
        trigger="scheduled",
        settings=cfg,
        token_store=t_store,
        health_store=h_store,
        client_factory=factory,
        now=now + timedelta(minutes=60),
    )
    assert r3["status"] == "success"
    assert h_store.get_anomalies("u42", "2026-12-15", "2026-12-15") == []

    # No secrets in results, logs, or stored sync runs.
    blob = json.dumps(r1) + caplog.text + json.dumps(h_store.get_latest_sync_run("u42"))
    assert ACCESS not in blob and REFRESH not in blob and "GOCSPX-" not in blob


def test_partial_consent_403_isolates_stream_and_keeps_watermark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _settings(monkeypatch)
    t_store = InMemoryTokenStore(_token())
    h_store = InMemoryHealthStore()
    h_store.upsert_sync_state(
        "u42", "session__sleep", {"last_synced_end": "2026-12-10T00:00:00Z", "last_status": "ok"}
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if "/sleep/" in request.url.path:
            return httpx.Response(403, json={"error": {"status": "PERMISSION_DENIED", "message": "insufficient scope"}})
        return httpx.Response(200, json={"dataPoints": []})

    res = run_sync(
        categories=["sleep"],
        settings=cfg,
        token_store=t_store,
        health_store=h_store,
        client_factory=lambda tok: HealthApiClient(
            access_token=tok,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleep_fn=lambda _s: None,
        ),
        now=datetime(2026, 12, 15, 20, 0, tzinfo=UTC),
    )
    assert res["status"] == "partial"
    assert res["streams"]["session__sleep"]["status"] == "scope_missing"
    assert res["streams"]["daily__daily-respiratory-rate"]["status"] == "ok"
    # Watermark must NOT advance on scope_missing.
    assert h_store.get_sync_states("u42")["session__sleep"]["last_synced_end"] == "2026-12-10T00:00:00Z"


def test_401_refreshes_once_and_invalid_grant_aborts(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _settings(monkeypatch)
    now = datetime(2026, 12, 15, 20, 0, tzinfo=UTC)

    # Case 1: 401 -> refresh succeeds -> retry succeeds.
    t_store = InMemoryTokenStore(_token())
    h_store = InMemoryHealthStore()

    def api_handler(request: httpx.Request) -> httpx.Response:
        if request.headers["Authorization"] == f"Bearer {ACCESS}":
            return httpx.Response(401, json={"error": {"status": "UNAUTHENTICATED"}})
        return httpx.Response(200, json={"dataPoints": []})

    def tok_ok(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"access_token": "ya29.new-tok", "expires_in": 3600})

    with httpx.Client(transport=httpx.MockTransport(tok_ok)) as tok_http:
        res = run_sync(
            categories=["sleep"],
            settings=cfg,
            token_store=t_store,
            health_store=h_store,
            token_http_client=tok_http,
            client_factory=lambda tok: HealthApiClient(
                access_token=tok,
                http_client=httpx.Client(transport=httpx.MockTransport(api_handler)),
                sleep_fn=lambda _s: None,
            ),
            now=now,
        )
    assert res["status"] == "success"

    # Case 2: 401 -> invalid_grant -> aborts remaining streams immediately.
    t_store2 = InMemoryTokenStore(_token())
    h_store2 = InMemoryHealthStore()
    api_calls = 0

    def always_401(_request: httpx.Request) -> httpx.Response:
        nonlocal api_calls
        api_calls += 1
        return httpx.Response(401, json={"error": {"status": "UNAUTHENTICATED"}})

    def tok_revoked(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "invalid_grant"})

    with httpx.Client(transport=httpx.MockTransport(tok_revoked)) as tok_http:
        res2 = run_sync(
            categories=["sleep"],
            settings=cfg,
            token_store=t_store2,
            health_store=h_store2,
            token_http_client=tok_http,
            client_factory=lambda tok: HealthApiClient(
                access_token=tok,
                http_client=httpx.Client(transport=httpx.MockTransport(always_401)),
                sleep_fn=lambda _s: None,
            ),
            now=now,
        )
    assert res2["status"] == "auth_required"
    assert api_calls == 1  # Did not keep calling remaining streams!
    assert len(res2["streams"]) == 1


def test_sync_lock_contention_returns_skipped_locked(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _settings(monkeypatch)
    t_store = InMemoryTokenStore(_token())
    h_store = InMemoryHealthStore()
    now = datetime(2026, 12, 15, 20, 0, tzinfo=UTC)
    assert h_store.acquire_sync_lock("u42", "other-run", ttl_seconds=600, now=now)

    res = run_sync(
        settings=cfg,
        token_store=t_store,
        health_store=h_store,
        client_factory=lambda tok: HealthApiClient(
            access_token=tok,
            http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))),
        ),
        now=now + timedelta(seconds=10),
    )
    assert res["status"] == "skipped_locked"


def test_daemon_and_cli_exit_codes(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _settings(monkeypatch)
    calls: list[str] = []
    stop = threading.Event()

    def fake_sync(*, trigger: str) -> dict:
        calls.append(trigger)
        stop.set()
        return {"status": "auth_required", "message": "reauth"}

    assert run_daemon(interval_minutes=30, stop_event=stop, sync_fn=fake_sync) == 0
    assert calls == ["scheduled"]

    # CLI `once` with empty memory token store returns exit code 2 (auth_required).
    from app.auth import reset_token_store
    from app.store import reset_health_store

    reset_token_store()
    reset_health_store()
    try:
        code = main(["once"])
        assert code == 2
        out = json.loads(capsys.readouterr().out)
        assert out["status"] == "auth_required"

        status_code = main(["status"])
        assert status_code == 0
    finally:
        reset_token_store()
        reset_health_store()
