from __future__ import annotations

import copy
import json
from collections.abc import AsyncGenerator
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from google.adk.a2a.utils.agent_card_builder import AgentCardBuilder
from google.adk.agents import Agent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.adk.workflow import START, JoinNode, Workflow
from google.genai import types
from pydantic import PrivateAttr

from app import workflows
from app.agent import (
    MODEL,
    build_app,
    build_coordinator_agent,
    handle_tool_error,
    init_time_context,
    root_agent,
)
from app.auth import InMemoryTokenStore, StoredToken, reset_token_store, set_token_store
from app.compaction import (
    HealthEventSummarizer,
    build_compaction_plugins,
    build_events_compaction_config,
    compact_tool_response,
)
from app.config import (
    NON_MEDICAL_DISCLAIMER,
    REAUTH_COMMAND,
    SCOPES,
    CompactionSettings,
)
from app.store import (
    InMemoryHealthStore,
    StoreUnavailableError,
    reset_health_store,
    set_health_store,
)
from app.sub_agents import (
    create_anomaly_analyst_agent,
    create_health_data_agent,
    create_sync_ops_agent,
)
from app.tools import run_health_review, run_sync_if_stale
from app.workflows import (
    HEALTH_REVIEW_WORKFLOW_NAME,
    SYNC_WORKFLOW_NAME,
    HealthReviewInput,
    SyncPipelineInput,
    build_health_review_workflow,
    build_sync_if_stale_workflow,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "eval"
    / "fixtures"
    / "sample_health_data.json"
)
SECRET_ACCESS = "ya29.orch-test-secret-access-999"
SECRET_REFRESH = "1//orch-test-secret-refresh-999"
SECRET_CLIENT = "GOCSPX-orch-test-secret-999"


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


class _FakeLlm(BaseLlm):
    """Deterministic in-memory ``BaseLlm`` recording every ``LlmRequest``."""

    model: str = "fake-gemini"
    _responses: list[LlmResponse | BaseException] = PrivateAttr(default_factory=list)
    _requests: list[LlmRequest] = PrivateAttr(default_factory=list)

    def __init__(self, responses: list[LlmResponse | BaseException]) -> None:
        super().__init__(model="fake-gemini")
        self._responses = list(responses)
        self._requests = []

    @property
    def requests(self) -> list[LlmRequest]:
        return self._requests

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        del stream
        self._requests.append(llm_request.model_copy(deep=True))
        if not self._responses:
            raise AssertionError("FakeLlm ran out of queued responses.")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        yield item


def _text_resp(text: str, *, prompt_tokens: int | None = None) -> LlmResponse:
    usage = (
        types.GenerateContentResponseUsageMetadata(prompt_token_count=prompt_tokens)
        if prompt_tokens is not None
        else None
    )
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=text)]),
        usage_metadata=usage,
    )


def _call_resp(
    name: str, args: dict[str, Any], *, call_id: str, prompt_tokens: int | None = None
) -> LlmResponse:
    usage = (
        types.GenerateContentResponseUsageMetadata(prompt_token_count=prompt_tokens)
        if prompt_tokens is not None
        else None
    )
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(id=call_id, name=name, args=args)
                )
            ],
        ),
        usage_metadata=usage,
    )


def _tool_names(agent: Agent) -> set[str]:
    return {
        getattr(t, "name", None) or getattr(t, "__name__", "")
        for t in agent.tools
    }


async def _run_workflow_standalone(
    workflow: Workflow, payload: dict[str, Any]
) -> dict[str, Any]:
    """Run an ADK 2.x ``Workflow`` directly via ``InMemoryRunner`` and return its final output."""
    runner = InMemoryRunner(app=App(name="wf_test", root_agent=workflow))
    session = await runner.session_service.create_session(
        app_name="wf_test", user_id="u1"
    )
    last_output: Any = None
    async for event in runner.run_async(
        user_id="u1",
        session_id=session.id,
        new_message=types.Content(
            role="user", parts=[types.Part(text=json.dumps(payload))]
        ),
    ):
        if event.output is not None:
            last_output = event.output
    assert isinstance(last_output, dict), f"Expected dict output, got {last_output!r}"
    return last_output


async def _run_turn(
    runner: InMemoryRunner, *, user_id: str, session_id: str, text: str
) -> list[Event]:
    events: list[Event] = []
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part(text=text)]),
    ):
        events.append(event)
    return events


# --- Architecture, least-privilege, and factory invariants ---


def test_coordinator_and_specialist_least_privilege_and_factories() -> None:
    first = build_coordinator_agent()
    second = build_coordinator_agent()
    assert first is not second
    assert first is not root_agent
    # Fresh sub-agent instances prevent ADK's "agent already has a parent" error.
    assert {id(sa) for sa in first.sub_agents}.isdisjoint(
        {id(sa) for sa in second.sub_agents}
    )

    assert first.mode == "chat"
    assert first.model.model == MODEL  # type: ignore[union-attr]
    assert first.before_agent_callback is init_time_context
    assert first.on_tool_error_callback is handle_tool_error

    # No deprecated ADK 1.x workflow agents anywhere in the hierarchy.
    for node in (first, *first.sub_agents):
        assert not isinstance(node, (SequentialAgent, ParallelAgent, LoopAgent))

    # Coordinator holds no raw Firestore or sync-triggering tools directly.
    coord_tools = _tool_names(first)
    assert coord_tools == {
        "run_health_review",
        "health_data_agent",
        "anomaly_analyst_agent",
        "sync_ops_agent",
    }
    assert "trigger_sync" not in coord_tools
    assert "run_sync_if_stale" not in coord_tools

    subs = {sa.name: sa for sa in first.sub_agents}
    for sa in subs.values():
        assert isinstance(sa, Agent)
        assert sa.mode == "single_turn"
        assert sa.model.model == MODEL  # type: ignore[union-attr]
        assert sa.static_instruction
        assert sa.description
        assert sa.before_agent_callback is init_time_context
        assert sa.on_tool_error_callback is handle_tool_error

    assert _tool_names(subs["health_data_agent"]) == {  # type: ignore[arg-type]
        "get_daily_summary",
        "query_intraday_metrics",
        "get_sleep_sessions",
    }
    assert _tool_names(subs["anomaly_analyst_agent"]) == {  # type: ignore[arg-type]
        "get_anomalies",
        "get_daily_summary",
    }
    assert _tool_names(subs["sync_ops_agent"]) == {  # type: ignore[arg-type]
        "get_sync_status",
        "trigger_sync",
        "run_sync_if_stale",
    }


def test_workflow_graphs_and_tool_declarations_hide_tool_context() -> None:
    sync_wf = build_sync_if_stale_workflow()
    assert sync_wf.name == SYNC_WORKFLOW_NAME
    assert sync_wf.input_schema is SyncPipelineInput
    assert sync_wf.graph is not None
    sync_node_names = {n.name for n in sync_wf.graph.nodes}
    assert {
        START.name,
        "check_sync_status",
        "execute_sync",
        "skip_sync",
        "build_sync_report",
    } == sync_node_names

    review_wf = build_health_review_workflow()
    assert review_wf.name == HEALTH_REVIEW_WORKFLOW_NAME
    assert review_wf.input_schema is HealthReviewInput
    assert review_wf.graph is not None
    assert any(
        isinstance(n, JoinNode) and n.name == "merge_health_data"
        for n in review_wf.graph.nodes
    )

    for fn in (run_sync_if_stale, run_health_review):
        assert "tool_context" not in (fn.__doc__ or "")
        decl = FunctionTool(fn)._get_declaration()
        assert decl is not None
        schema_blob = json.dumps(decl.model_dump(exclude_none=True))
        assert "tool_context" not in schema_blob


@pytest.mark.asyncio
async def test_a2a_agent_card_builds_for_coordinator() -> None:
    card = await AgentCardBuilder(
        agent=root_agent, rpc_url="http://127.0.0.1:8000/a2a/app"
    ).build()
    assert card.name == "health_sync_agent"
    skill_ids = {s.id for s in card.skills}
    assert "health_sync_agent-run_health_review" in skill_ids
    assert "health_sync_agent-health_data_agent" in skill_ids
    assert "health_sync_agent-anomaly_analyst_agent" in skill_ids
    assert "health_sync_agent-sync_ops_agent" in skill_ids


# --- Standalone sync_if_stale_workflow tests ---


@pytest.mark.asyncio
async def test_sync_workflow_skips_when_fresh_or_check_only_or_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_fresh_status() -> dict[str, Any]:
        calls.append("status")
        return {
            "status": "ok",
            "is_stale": False,
            "minutes_since_last_run": 5.0,
            "token_status": {"state": "valid"},
        }

    def fake_trigger(**kwargs: Any) -> dict[str, Any]:
        calls.append(f"trigger:{kwargs}")
        return {"status": "ok", "records_upserted": 12}

    monkeypatch.setattr(workflows, "get_sync_status", fake_fresh_status)
    monkeypatch.setattr(workflows, "trigger_sync", fake_trigger)

    fresh = await _run_workflow_standalone(build_sync_if_stale_workflow(), {})
    assert fresh["status"] == "ok"
    assert fresh["action"] == "skipped"
    assert fresh["sync_triggered"] is False
    assert fresh["reason"] == "fresh"
    assert fresh["sync_result"] is None
    assert calls == ["status"]

    # Stale, but check_only=True must never trigger a sync.
    calls.clear()
    monkeypatch.setattr(
        workflows,
        "get_sync_status",
        lambda: (
            calls.append("status")
            or {
                "status": "ok",
                "is_stale": True,
                "token_status": {"state": "missing"},
            }
        ),
    )
    checked = await _run_workflow_standalone(
        build_sync_if_stale_workflow(), {"check_only": True}
    )
    assert checked["status"] == "ok"
    assert checked["action"] == "skipped"
    assert checked["sync_triggered"] is False
    assert checked["reason"] == "check_only"
    assert checked["reauth_command"] == REAUTH_COMMAND
    assert calls == ["status"]

    # Status error skips triggering a sync.
    calls.clear()
    monkeypatch.setattr(
        workflows,
        "get_sync_status",
        lambda: (
            calls.append("status")
            or {
                "status": "error",
                "error_code": "firestore_unavailable",
                "message": "Firestore unreachable",
            }
        ),
    )
    errored = await _run_workflow_standalone(build_sync_if_stale_workflow(), {})
    assert errored["status"] == "error"
    assert errored["error_code"] == "firestore_unavailable"
    assert errored["reason"] == "status_error"
    assert errored["sync_triggered"] is False
    assert calls == ["status"]


@pytest.mark.asyncio
async def test_sync_workflow_runs_in_order_when_stale_forced_or_auth_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Any]] = []

    monkeypatch.setattr(
        workflows,
        "get_sync_status",
        lambda: (
            calls.append(("status", None))
            or {"status": "ok", "is_stale": True, "token_status": {"state": "valid"}}
        ),
    )
    monkeypatch.setattr(
        workflows,
        "trigger_sync",
        lambda *, backfill_days=0, categories=None: (
            calls.append(("trigger", (backfill_days, categories)))
            or {"status": "ok", "records_upserted": 42, "anomalies_flagged": 1}
        ),
    )

    stale = await _run_workflow_standalone(build_sync_if_stale_workflow(), {})
    assert calls == [("status", None), ("trigger", (0, None))]
    assert stale["status"] == "ok"
    assert stale["action"] == "sync_executed"
    assert stale["sync_triggered"] is True
    assert stale["reason"] == "stale"
    assert stale["records_upserted"] == 42
    assert stale["anomalies_flagged"] == 1

    # Fresh + force=True runs sync with forwarded args.
    calls.clear()
    monkeypatch.setattr(
        workflows,
        "get_sync_status",
        lambda: (
            calls.append(("status", None))
            or {"status": "ok", "is_stale": False, "token_status": {"state": "valid"}}
        ),
    )
    forced = await _run_workflow_standalone(
        build_sync_if_stale_workflow(),
        {"force": True, "backfill_days": 14, "categories": ["sleep"]},
    )
    assert calls == [("status", None), ("trigger", (14, ["sleep"]))]
    assert forced["reason"] == "forced"
    assert forced["action"] == "sync_executed"

    # skipped_locked is reported as sync_attempted (not sync_executed).
    monkeypatch.setattr(
        workflows,
        "trigger_sync",
        lambda **_: {"status": "skipped_locked", "message": "Lock held."},
    )
    locked = await _run_workflow_standalone(
        build_sync_if_stale_workflow(), {"force": True}
    )
    assert locked["status"] == "skipped_locked"
    assert locked["action"] == "sync_attempted"
    assert locked["sync_triggered"] is True

    # Real unlinked store path returns auth_required with reauth_command.
    monkeypatch.undo()
    set_token_store(InMemoryTokenStore())
    set_health_store(InMemoryHealthStore())
    unlinked = await _run_workflow_standalone(build_sync_if_stale_workflow(), {})
    assert unlinked["status"] == "auth_required"
    assert unlinked["action"] == "sync_attempted"
    assert unlinked["reason"] == "no_prior_sync"
    assert unlinked["reauth_command"] == REAUTH_COMMAND


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_input",
    [
        {"force": True, "check_only": True},
        {"backfill_days": -1},
        {"backfill_days": 91},
        {"categories": []},
        {"categories": ["workouts"]},
    ],
)
async def test_sync_workflow_rejects_invalid_input_without_calling_tools(
    monkeypatch: pytest.MonkeyPatch, bad_input: dict[str, Any]
) -> None:
    status_mock = MagicMock()
    trigger_mock = MagicMock()
    monkeypatch.setattr(workflows, "get_sync_status", status_mock)
    monkeypatch.setattr(workflows, "trigger_sync", trigger_mock)

    result = await _run_workflow_standalone(build_sync_if_stale_workflow(), bad_input)
    assert result["status"] == "error"
    assert result["error_code"] == "invalid_input"
    assert result["sync_triggered"] is False
    assert result["action"] == "skipped"
    status_mock.assert_not_called()
    trigger_mock.assert_not_called()


# --- Standalone health_review_workflow tests ---


@pytest.mark.asyncio
async def test_health_review_workflow_happy_paths_and_safety_gate() -> None:
    _seed_fixture()

    # Range containing anomalies -> requires_disclaimer=True.
    review = await _run_workflow_standalone(
        build_health_review_workflow(),
        {"start_date": "2026-12-09", "end_date": "2026-12-15"},
    )
    assert review["workflow"] == HEALTH_REVIEW_WORKFLOW_NAME
    assert review["status"] == "ok"
    assert review["summary"]["sources_queried"] == [
        "get_daily_summary",
        "get_sleep_sessions",
        "get_anomalies",
    ]
    assert review["summary"]["days_present"] == 6
    assert review["summary"]["days_missing"] == ["2026-12-10"]
    assert review["summary"]["anomaly_count"] == 3
    assert review["summary"]["baseline_ready"] is True
    assert review["safety"]["non_clinical_only"] is True
    assert review["safety"]["requires_disclaimer"] is True
    assert review["safety"]["disclaimer"] == NON_MEDICAL_DISCLAIMER
    assert all("stages" not in s for s in review["sleep"]["sessions"])
    blob = json.dumps(review)
    for secret in (SECRET_ACCESS, SECRET_REFRESH, SECRET_CLIENT):
        assert secret not in blob

    # Range without anomalies and include_sleep=False -> requires_disclaimer=False.
    quiet = await _run_workflow_standalone(
        build_health_review_workflow(),
        {
            "start_date": "2026-12-09",
            "end_date": "2026-12-12",
            "include_sleep": False,
        },
    )
    assert quiet["status"] == "ok"
    assert quiet["sleep"]["status"] == "skipped"
    assert "get_sleep_sessions" not in quiet["summary"]["sources_queried"]
    assert quiet["summary"]["sleep_session_count"] is None
    assert quiet["safety"]["requires_disclaimer"] is False
    assert quiet["safety"]["disclaimer"] is None

    # Empty range -> no_data.
    empty = await _run_workflow_standalone(
        build_health_review_workflow(),
        {"start_date": "2026-11-01", "end_date": "2026-11-03"},
    )
    assert empty["status"] == "no_data"
    assert empty["summary"]["baseline_ready"] is False


@pytest.mark.asyncio
async def test_health_review_workflow_validation_partial_and_total_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _seed_fixture()

    # Invalid inputs short-circuit before touching the store.
    spy = MagicMock(wraps=store)
    set_health_store(spy)
    for bad in (
        {"start_date": "2026-02-30"},
        {"start_date": "2026-12-15", "end_date": "2026-12-10"},
        {"start_date": "2026-01-01", "end_date": "2026-06-01"},
        {"start_date": "2026-12-15", "min_severity": "critical"},
        {"start_date": "2026-12-15", "metric": "blood_pressure"},
    ):
        res = await _run_workflow_standalone(build_health_review_workflow(), bad)
        assert res["status"] == "error"
        assert res["error_code"] == "invalid_input"
    spy.get_daily_summaries.assert_not_called()
    spy.get_sleep_sessions.assert_not_called()
    spy.get_anomalies.assert_not_called()

    # Partial failure: only anomalies fails.
    set_health_store(store)
    monkeypatch.setattr(
        store,
        "get_anomalies",
        MagicMock(side_effect=StoreUnavailableError("anomalies down")),
    )
    partial = await _run_workflow_standalone(
        build_health_review_workflow(),
        {"start_date": "2026-12-14", "end_date": "2026-12-15"},
    )
    assert partial["status"] == "partial"
    assert "anomalies" in partial["message"]
    assert partial["summary"]["section_statuses"]["daily_summary"] == "ok"
    assert partial["summary"]["section_statuses"]["anomalies"] == "error"

    # Total failure: all three sections fail.
    broken = MagicMock()
    for method in (
        "get_daily_summaries",
        "get_sleep_sessions",
        "get_respiratory_summaries",
        "get_anomalies",
    ):
        getattr(broken, method).side_effect = StoreUnavailableError("down")
    set_health_store(broken)
    total = await _run_workflow_standalone(
        build_health_review_workflow(),
        {"start_date": "2026-12-14", "end_date": "2026-12-15"},
    )
    assert total["status"] == "error"
    assert total["error_code"] == "firestore_unavailable"


@pytest.mark.asyncio
async def test_workflow_tool_type_guards_return_invalid_input() -> None:
    dummy_ctx = SimpleNamespace(function_call_id="1", invocation_id="inv-1")
    assert (
        await run_sync_if_stale(dummy_ctx, backfill_days=True)  # type: ignore[arg-type]
    )["error_code"] == "invalid_input"
    assert (
        await run_sync_if_stale(dummy_ctx, force="yes")  # type: ignore[arg-type]
    )["error_code"] == "invalid_input"
    assert (
        await run_sync_if_stale(dummy_ctx, categories="sleep")  # type: ignore[arg-type]
    )["error_code"] == "invalid_input"
    assert (
        await run_health_review(123, dummy_ctx)  # type: ignore[arg-type]
    )["error_code"] == "invalid_input"
    assert (
        await run_health_review("2026-12-15", dummy_ctx, include_sleep="no")  # type: ignore[arg-type]
    )["error_code"] == "invalid_input"


# --- Workflow payload compaction tests ---


def test_compact_workflow_tool_responses() -> None:
    start = date(2026, 9, 1)
    review_payload = {
        "workflow": HEALTH_REVIEW_WORKFLOW_NAME,
        "status": "ok",
        "start_date": "2026-09-01",
        "end_date": "2026-11-29",
        "timezone": "America/Los_Angeles",
        "summary": {
            "days_requested": 90,
            "days_present": 89,
            "days_missing": ["2026-10-05"],
            "anomaly_count": 1,
        },
        "safety": {
            "non_clinical_only": True,
            "requires_disclaimer": True,
            "disclaimer": NON_MEDICAL_DISCLAIMER,
        },
        "daily_summary": {
            "status": "ok",
            "days": [
                {"date": (start + timedelta(days=i)).isoformat(), "steps_count": 8000 + i, "pad": "x" * 60}
                for i in range(90)
            ],
            "aggregates": {
                "days_present": 89,
                "days_missing": ["2026-10-05"],
                "metrics": {"steps_count": {"sum": 720000.0}},
            },
        },
        "sleep": {
            "status": "ok",
            "sessions": [
                {"session_id": f"s{i}", "summary": {"minutes_asleep": 420}, "stages": [{"s": "DEEP"}]}
                for i in range(90)
            ],
            "totals": {"session_count": 90, "total_minutes_asleep": 37800},
        },
        "anomalies": {
            "status": "ok",
            "count": 1,
            "anomalies": [{"date": "2026-11-29", "metric": "hrv_avg_ms", "severity": "notable"}],
        },
    }
    snap = copy.deepcopy(review_payload)
    compacted, changed = compact_tool_response(
        "run_health_review", review_payload, max_chars=4_000
    )
    assert changed is True
    assert review_payload == snap
    assert compacted["safety"]["requires_disclaimer"] is True
    assert compacted["summary"]["days_missing"] == ["2026-10-05"]
    assert "days" not in compacted["daily_summary"]
    assert compacted["daily_summary"]["aggregates"]["metrics"]["steps_count"]["sum"] == 720000.0
    assert "sessions" not in compacted["sleep"]
    assert compacted["sleep"]["totals"]["total_minutes_asleep"] == 37800
    again, changed_again = compact_tool_response(
        "run_health_review", compacted, max_chars=4_000
    )
    assert changed_again is False
    assert again == compacted

    # Tight budget falls back to summary + safety + aggregates/totals (no section bodies).
    tight, tight_changed = compact_tool_response(
        "run_health_review", review_payload, max_chars=1_000
    )
    assert tight_changed is True
    assert "daily_summary" not in tight
    assert tight["safety"]["requires_disclaimer"] is True
    assert tight["summary"]["anomaly_count"] == 1

    # run_sync_if_stale compacts nested stream maps while preserving non-ok streams.
    streams = {
        f"s{i}": {"last_status": "ok", "pad": "y" * 120} for i in range(18)
    }
    streams["session__sleep"] = {"last_status": "scope_missing", "last_error": "no scope"}
    sync_payload = {
        "workflow": SYNC_WORKFLOW_NAME,
        "status": "partial",
        "action": "sync_executed",
        "sync_triggered": True,
        "reason": "stale",
        "status_before": {"status": "ok", "is_stale": True, "streams": streams},
        "sync_result": {"status": "partial", "records_upserted": 10, "streams": streams},
    }
    sync_comp, sync_changed = compact_tool_response(
        "run_sync_if_stale", sync_payload, max_chars=2_000
    )
    assert sync_changed is True
    assert sync_comp["action"] == "sync_executed"
    assert "streams" not in sync_comp["status_before"]
    assert "session__sleep" in sync_comp["sync_result"]["streams_summary"]["non_ok_streams"]


# --- End-to-end Coordinator + Specialists + Workflows + Compaction ---


@pytest.mark.asyncio
async def test_runner_coordinator_delegation_workflows_and_quoted_pruning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _seed_fixture()
    store.upsert_intraday_buckets(
        "demo-user-001",
        "heart-rate",
        {
            "2026-12-14T14": {
                "2026-12-14T14:01:00Z": 64,
                "2026-12-14T14:02:00Z": 72,
            }
        },
        updated_at="2026-12-15T20:00:00Z",
    )
    # Keep sync status fresh so nested sync_if_stale_workflow skips without network I/O.
    monkeypatch.setattr(
        workflows,
        "get_sync_status",
        lambda: {
            "status": "ok",
            "is_stale": False,
            "minutes_since_last_run": 4.0,
            "token_status": {"state": "valid"},
        },
    )
    trigger_spy = MagicMock()
    monkeypatch.setattr(workflows, "trigger_sync", trigger_spy)

    data_llm = _FakeLlm(
        [
            _call_resp(
                "query_intraday_metrics",
                {
                    "data_type": "heart-rate",
                    "start_time": "2026-12-14T14:00:00Z",
                    "end_time": "2026-12-14T15:00:00Z",
                    "include_samples": True,
                },
                call_id="d1",
            ),
            _text_resp("Fetched 14:00 UTC HR bucket with 2 samples (64, 72 bpm)."),
        ]
    )
    anomaly_llm = _FakeLlm(
        [
            _call_resp(
                "get_anomalies",
                {"start_date": "2026-12-15", "end_date": "2026-12-15"},
                call_id="a1",
            ),
            _text_resp("3 notable anomalies on 2026-12-15; disclaimer required."),
        ]
    )
    sync_llm = _FakeLlm(
        [
            _call_resp("run_sync_if_stale", {}, call_id="s1"),
            _text_resp("Sync is fresh (4 min ago); skipped."),
        ]
    )
    coord_llm = _FakeLlm(
        [
            # Turn 1: delegate to all 3 specialists + invoke run_health_review twice
            # with all-digit call IDs ("1" and "2") to verify non-numeric run_id isolation.
            _call_resp(
                "health_data_agent",
                {"request": "Get raw HR samples for 2026-12-14 14:00-15:00 UTC."},
                call_id="c_data",
            ),
            _call_resp(
                "anomaly_analyst_agent",
                {"request": "Check anomalies on 2026-12-15."},
                call_id="c_anom",
            ),
            _call_resp(
                "sync_ops_agent",
                {"request": "Check sync status and sync if stale."},
                call_id="c_sync",
            ),
            _call_resp(
                "run_health_review",
                {"start_date": "2026-12-09", "end_date": "2026-12-15"},
                call_id="1",
            ),
            _call_resp(
                "run_health_review",
                {"start_date": "2026-11-01", "end_date": "2026-11-03"},
                call_id="2",
            ),
            _text_resp("Turn 1 unified summary.", prompt_tokens=500),
            # Turn 2: direct refusal (0 tool/specialist calls), triggers compaction.
            _text_resp(
                "Blood pressure is not in Google Health API v4.",
                prompt_tokens=60_000,
            ),
            # Turn 3: verify compacted summary is visible.
            _text_resp("Turn 3 reply.", prompt_tokens=400),
        ]
    )
    summarizer_llm = _FakeLlm([_text_resp("MULTI_AGENT_SUMMARY_V1")])

    coordinator = build_coordinator_agent(
        model=coord_llm,
        sub_agents=[
            create_health_data_agent(model=data_llm),
            create_anomaly_analyst_agent(model=anomaly_llm),
            create_sync_ops_agent(model=sync_llm),
        ],
    )
    settings = CompactionSettings(
        enabled=True,
        token_threshold=50_000,
        event_retention_size=2,
        prune_tool_outputs=True,
        keep_raw_tool_turns=1,
        max_old_tool_chars=2_000,
    )
    test_app = App(
        name="app",
        root_agent=coordinator,
        plugins=build_compaction_plugins(settings),
        events_compaction_config=build_events_compaction_config(
            settings,
            default_model=MODEL,
            summarizer=HealthEventSummarizer(llm=summarizer_llm),
        ),
    )
    runner = InMemoryRunner(app=test_app)
    session = await runner.session_service.create_session(app_name="app", user_id="u1")

    t1_events = await _run_turn(
        runner, user_id="u1", session_id=session.id, text="Full checkup please."
    )
    trigger_spy.assert_not_called()

    # Specialist tool calls are present in the session trace on isolated sub-branches.
    fc_by_name = {
        fc.name: (ev.author, ev.branch)
        for ev in t1_events
        for fc in ev.get_function_calls()
    }
    assert fc_by_name["query_intraday_metrics"][0] == "health_data_agent"
    assert str(fc_by_name["query_intraday_metrics"][1]).startswith("health_data_agent@")
    assert fc_by_name["get_anomalies"][0] == "anomaly_analyst_agent"
    assert fc_by_name["run_sync_if_stale"][0] == "sync_ops_agent"

    # Both run_health_review calls in the same turn ran independently (no replay cache bug).
    review_frs = [
        fr.response
        for ev in t1_events
        for fr in ev.get_function_responses()
        if fr.name == "run_health_review"
    ]
    assert [r["status"] for r in review_frs] == ["ok", "no_data"]

    # health_data_agent saw its own raw samples during Turn 1 (not pruned mid-turn).
    data_step2_frs = [
        p.function_response
        for c in data_llm.requests[1].contents
        for p in (c.parts or ())
        if p.function_response is not None
    ]
    assert "2026-12-14T14:01:00Z" in data_step2_frs[0].response["buckets"][0]["samples"]

    # Turn 2: coordinator's replayed quoted sub-agent tool result has raw samples pruned,
    # while keeping ADK's quote fence intact.
    await _run_turn(
        runner, user_id="u1", session_id=session.id, text="What is my blood pressure?"
    )
    t2_req = coord_llm.requests[6]
    quoted_intraday_parts = [
        p.text
        for c in t2_req.contents
        for p in (c.parts or ())
        if p.text and "[health_data_agent] `query_intraday_metrics` tool returned result:" in p.text
    ]
    assert len(quoted_intraday_parts) == 1
    quoted_text = quoted_intraday_parts[0]
    assert "<<<BEGIN_QUOTED_AGENT_CONTENT>>>" in quoted_text
    assert "<<<END_QUOTED_AGENT_CONTENT>>>" in quoted_text
    assert "2026-12-14T14:01:00Z" not in quoted_text
    assert "samples_omitted" in quoted_text
    assert "_compacted" in quoted_text

    # Turn 1's large run_health_review response was also pruned in Turn 2's request.
    t2_review_frs = [
        p.function_response.response
        for c in t2_req.contents
        for p in (c.parts or ())
        if p.function_response and p.function_response.name == "run_health_review"
    ]
    assert "_compacted" in t2_review_frs[0]

    # Raw session.events still hold the unpruned intraday samples.
    stored = await runner.session_service.get_session(
        app_name="app", user_id="u1", session_id=session.id
    )
    assert stored is not None
    stored_intraday = [
        fr.response
        for ev in stored.events
        for fr in ev.get_function_responses()
        if fr.name == "query_intraday_metrics"
    ]
    assert "2026-12-14T14:01:00Z" in stored_intraday[0]["buckets"][0]["samples"]

    # Post-invocation token-threshold compaction ran after Turn 2 and appears in Turn 3.
    await _run_turn(runner, user_id="u1", session_id=session.id, text="Thanks!")
    assert len(summarizer_llm.requests) == 1
    t3_blob = json.dumps(
        [c.model_dump(exclude_none=True) for c in coord_llm.requests[7].contents]
    )
    assert "MULTI_AGENT_SUMMARY_V1" in t3_blob
    assert build_app(agent=build_coordinator_agent()).name == "app"
