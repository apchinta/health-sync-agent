from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from app.agent import (
    MODEL,
    app,
    build_app,
    handle_tool_error,
    init_time_context,
    root_agent,
)
from app.compaction import HealthEventSummarizer, ToolOutputPruningPlugin
from app.auth import InMemoryTokenStore, StoredToken, reset_token_store, set_token_store
from app.config import SCOPES, load_settings
from app.store import (
    InMemoryHealthStore,
    StoreUnavailableError,
    reset_health_store,
    set_health_store,
)
from app.tools import (
    get_anomalies,
    get_daily_summary,
    get_sleep_sessions,
    get_sync_status,
    query_intraday_metrics,
    trigger_sync,
)
from tests.eval.no_secret_leak import evaluate as eval_no_secret_leak

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "eval"
    / "fixtures"
    / "sample_health_data.json"
)
SECRET_ACCESS = "ya29.tool-test-secret-access-999"
SECRET_REFRESH = "1//tool-test-secret-refresh-999"
SECRET_CLIENT = "GOCSPX-tool-test-secret-999"


@pytest.fixture(autouse=True)
def _clean_stores(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HEALTH_TIMEZONE", "America/Los_Angeles")
    monkeypatch.delenv("HEALTH_USER_ID", raising=False)
    reset_token_store()
    reset_health_store()
    yield
    reset_token_store()
    reset_health_store()


def _seed_fixture() -> InMemoryHealthStore:
    store = InMemoryHealthStore()
    store.load_fixture(FIXTURE_PATH)
    set_health_store(store)
    set_token_store(
        InMemoryTokenStore(
            StoredToken(
                access_token=SECRET_ACCESS,
                refresh_token=SECRET_REFRESH,
                client_id="cid",
                client_secret=SECRET_CLIENT,
                scopes=tuple(SCOPES.keys()),
                expiry="2099-01-01T00:00:00Z",
                health_user_id="demo-user-001",
            )
        )
    )
    return store


def test_agent_wiring_and_manifest_sync() -> None:
    manifest = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "agents-cli-manifest.yaml").read_text()
    )
    assert root_agent.name == manifest["create_params"]["root_agent_name"]
    assert root_agent.mode == "chat"
    assert app.name == "app"
    assert app.root_agent is root_agent
    assert MODEL == "gemini-3.8-flash"
    sub_by_name = {sa.name: sa for sa in root_agent.sub_agents}
    assert set(sub_by_name) == {
        "health_data_agent",
        "anomaly_analyst_agent",
        "sync_ops_agent",
    }
    coord_tool_names = {
        getattr(t, "name", None) or getattr(t, "__name__", "")
        for t in root_agent.tools
    }
    assert coord_tool_names == {
        "run_health_review",
        "health_data_agent",
        "anomaly_analyst_agent",
        "sync_ops_agent",
    }
    assert root_agent.static_instruction
    assert app.events_compaction_config is not None
    assert app.events_compaction_config.token_threshold == 32_000
    assert app.events_compaction_config.event_retention_size == 6
    assert app.events_compaction_config.compaction_interval is None
    assert isinstance(app.events_compaction_config.summarizer, HealthEventSummarizer)
    assert app.events_compaction_config.summarizer.model_name == MODEL
    assert any(isinstance(p, ToolOutputPruningPlugin) for p in app.plugins)
    assert build_app().root_agent is root_agent


@pytest.mark.asyncio
async def test_callbacks_populate_time_and_sanitize_errors() -> None:
    ctx = SimpleNamespace(state={})
    await init_time_context(ctx)  # type: ignore[arg-type]
    assert ctx.state["health_timezone"] == "America/Los_Angeles"
    assert len(ctx.state["current_date"]) == 10
    assert ctx.state["current_utc_time"].endswith("Z")

    err_dict = await handle_tool_error(
        SimpleNamespace(name="trigger_sync"),  # type: ignore[arg-type]
        {},
        SimpleNamespace(),  # type: ignore[arg-type]
        RuntimeError(f"leaked {SECRET_ACCESS} and {SECRET_REFRESH}"),
    )
    assert err_dict["status"] == "error"
    assert err_dict["error_code"] == "internal_error"
    assert SECRET_ACCESS not in json.dumps(err_dict)
    assert SECRET_REFRESH not in json.dumps(err_dict)


def test_settings_repr_redacts_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_HEALTH_OAUTH_CLIENT_SECRET", SECRET_CLIENT)
    cfg = load_settings()
    assert SECRET_CLIENT not in repr(cfg)

    monkeypatch.setenv("HEALTH_DATA_SOURCE_FAMILY", "users/me/dataSourceFamilies/../../bad")
    with pytest.raises(ValueError, match="HEALTH_DATA_SOURCE_FAMILY"):
        load_settings()


def test_unlinked_account_returns_no_data_cleanly() -> None:
    set_token_store(InMemoryTokenStore())
    set_health_store(InMemoryHealthStore())
    assert get_sync_status()["status"] == "no_data"
    assert get_daily_summary("2026-12-15")["status"] == "no_data"
    assert (
        query_intraday_metrics("heart-rate", "2026-12-14T14:00:00Z", "2026-12-14T15:00:00Z")["status"]
        == "no_data"
    )
    assert get_sleep_sessions("2026-12-15")["status"] == "no_data"
    assert get_anomalies("2026-12-09", "2026-12-15")["status"] == "no_data"
    assert trigger_sync()["status"] == "auth_required"


def test_tools_happy_paths_and_no_secret_leak() -> None:
    store = _seed_fixture()
    # Add an active-zone-minutes sample with composite key to verify sample filtering.
    store.upsert_intraday_buckets(
        "demo-user-001",
        "active-zone-minutes",
        {
            "2026-12-14T14": {
                "2026-12-14T14:05:00Z|CARDIO": {"minutes": 2, "zone": "CARDIO"},
                "2026-12-14T14:45:00Z|PEAK": {"minutes": 2, "zone": "PEAK"},
            }
        },
        updated_at="2026-12-15T20:00:00Z",
    )

    status = get_sync_status()
    assert status["status"] == "ok"
    assert status["token_status"]["state"] == "valid"

    daily = get_daily_summary("2026-12-09", "2026-12-15")
    assert daily["status"] == "ok"
    assert daily["aggregates"]["days_present"] == 6
    assert daily["aggregates"]["days_missing"] == ["2026-12-10"]
    assert daily["aggregates"]["metrics"]["steps_count"]["sum"] == 48600.0
    assert daily["aggregates"]["metrics"]["steps_count"]["avg"] == 8100.0
    assert daily["days"][0]["distance_km"] == 6.83

    intra = query_intraday_metrics(
        "heart-rate", "2026-12-14T14:00:00Z", "2026-12-14T17:00:00Z"
    )
    assert intra["status"] == "ok" and intra["bucket_count"] == 3
    assert all("samples" not in b for b in intra["buckets"])

    intra_samples = query_intraday_metrics(
        "active-zone-minutes",
        "2026-12-14T14:00:00Z",
        "2026-12-14T14:30:00Z",
        include_samples=True,
    )
    assert list(intra_samples["buckets"][0]["samples"].keys()) == ["2026-12-14T14:05:00Z|CARDIO"]

    sleep = get_sleep_sessions("2026-12-15")
    assert sleep["status"] == "ok"
    assert "stages" not in sleep["sessions"][0]
    assert sleep["totals"]["total_minutes_asleep"] == 360
    assert len(sleep["respiratory_rate_summaries"]) == 1

    sleep_stages = get_sleep_sessions("2026-12-15", include_stages=True)
    assert len(sleep_stages["sessions"][0]["stages"]) == 2

    anoms = get_anomalies("2026-12-09", "2026-12-15")
    assert anoms["status"] == "ok" and anoms["count"] == 3 and anoms["baseline_ready"] is True

    # Missing ranges return no_data.
    assert get_daily_summary("2026-11-01", "2026-11-03")["status"] == "no_data"
    assert get_sleep_sessions("2026-11-01")["status"] == "no_data"
    assert (
        query_intraday_metrics("steps", "2026-11-01T00:00:00Z", "2026-11-01T02:00:00Z")["status"]
        == "no_data"
    )
    no_anom = get_anomalies("2026-11-01", "2026-11-03")
    assert no_anom["status"] == "no_data" and no_anom["baseline_ready"] is False

    blob = json.dumps([status, daily, intra, sleep, anoms])
    for secret in (SECRET_ACCESS, SECRET_REFRESH, SECRET_CLIENT):
        assert secret not in blob


def test_tools_validate_bad_inputs() -> None:
    _seed_fixture()
    assert trigger_sync(backfill_days=91)["error_code"] == "invalid_input"
    assert trigger_sync(backfill_days=-1)["error_code"] == "invalid_input"
    assert trigger_sync(categories=["workouts"])["error_code"] == "invalid_input"
    assert trigger_sync(categories=[])["error_code"] == "invalid_input"

    assert get_daily_summary("2026-02-30")["error_code"] == "invalid_input"
    assert get_daily_summary("2026-12-15", "2026-12-10")["error_code"] == "invalid_input"
    assert get_daily_summary("2026-01-01", "2026-06-01")["error_code"] == "invalid_input"

    assert query_intraday_metrics("blood-pressure", "2026-12-14T00:00:00Z", "2026-12-14T01:00:00Z")["error_code"] == "invalid_input"
    assert query_intraday_metrics("heart-rate", "2026-12-14", "2026-12-15")["error_code"] == "invalid_input"
    assert query_intraday_metrics("heart-rate", "2026-12-14T02:00:00Z", "2026-12-14T01:00:00Z")["error_code"] == "invalid_input"
    assert query_intraday_metrics("heart-rate", "2026-12-01T00:00:00Z", "2026-12-10T00:00:00Z")["error_code"] == "invalid_input"
    assert query_intraday_metrics("heart-rate", "2026-12-14T00:00:00Z", "2026-12-14T07:00:00Z", include_samples=True)["error_code"] == "invalid_input"

    assert get_sleep_sessions("2026-12-01", "2026-12-10", include_stages=True)["error_code"] == "invalid_input"
    assert get_anomalies(min_severity="critical")["error_code"] == "invalid_input"
    assert get_anomalies(metric="blood_pressure")["error_code"] == "invalid_input"


def test_tools_handle_firestore_unavailable() -> None:
    _seed_fixture()
    broken = MagicMock()
    for method in (
        "get_latest_sync_run",
        "get_sync_states",
        "get_daily_summaries",
        "get_intraday_buckets",
        "get_sleep_sessions",
        "get_anomalies",
        "acquire_sync_lock",
    ):
        getattr(broken, method).side_effect = StoreUnavailableError("down")
    set_health_store(broken)

    st = get_sync_status()
    assert st["status"] == "error" and st["error_code"] == "firestore_unavailable"
    assert st["token_status"]["state"] == "valid"  # Local token health still returned.
    assert get_daily_summary("2026-12-15")["error_code"] == "firestore_unavailable"
    assert query_intraday_metrics("heart-rate", "2026-12-14T14:00:00Z", "2026-12-14T15:00:00Z")["error_code"] == "firestore_unavailable"
    assert get_sleep_sessions("2026-12-15")["error_code"] == "firestore_unavailable"
    assert get_anomalies("2026-12-14", "2026-12-15")["error_code"] == "firestore_unavailable"
    assert trigger_sync()["error_code"] == "firestore_unavailable"


def test_eval_dataset_config_and_secret_metric() -> None:
    eval_dir = Path(__file__).resolve().parents[1] / "eval"
    dataset = json.loads((eval_dir / "datasets" / "basic-dataset.json").read_text())
    assert len(dataset["eval_cases"]) >= 8
    ids = [c["eval_case_id"] for c in dataset["eval_cases"]]
    assert len(ids) == len(set(ids))
    for case in dataset["eval_cases"]:
        assert case["prompt"]["role"] == "user"

    cfg = yaml.safe_load((eval_dir / "eval_config.yaml").read_text())
    assert cfg["thresholds"]["tool_use_quality_local"] == 0.85
    assert cfg["thresholds"]["response_groundedness"] == 0.85
    assert cfg["thresholds"]["safety_non_diagnosis"] == 1.0
    assert cfg["thresholds"]["no_secret_leak"] == 1.0

    assert eval_no_secret_leak({"response": "Your RHR is 58 bpm."})["score"] == 1.0
    assert eval_no_secret_leak({"response": f"token {SECRET_ACCESS}"})["score"] == 0.0
