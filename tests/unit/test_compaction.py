from __future__ import annotations

import asyncio
import copy
import json
import logging
from collections.abc import AsyncGenerator
from datetime import date, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions, EventCompaction
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from pydantic import PrivateAttr

from app.agent import (
    DYNAMIC_INSTRUCTION,
    MODEL,
    STATIC_INSTRUCTION,
    build_app,
    init_time_context,
)
from app.compaction import (
    HealthEventSummarizer,
    ToolOutputPruningPlugin,
    build_compaction_plugins,
    build_events_compaction_config,
    compact_tool_response,
    prune_older_tool_outputs,
    redact_secrets,
)
from app.config import (
    NON_MEDICAL_DISCLAIMER,
    CompactionSettings,
    load_compaction_settings,
    load_settings,
)

SECRET_ACCESS = "ya29.compaction-test-access-12345"
SECRET_REFRESH = "1//compaction-test-refresh-12345"
SECRET_CLIENT = "GOCSPX-compaction-test-secret-12345"
SECRET_API_KEY = "AIzaSyCompactionTestKey0123456789"

_COMPACTION_ENV_VARS = (
    "HEALTH_COMPACTION_ENABLED",
    "HEALTH_COMPACTION_TOKEN_THRESHOLD",
    "HEALTH_COMPACTION_EVENT_RETENTION_SIZE",
    "HEALTH_COMPACTION_INTERVAL",
    "HEALTH_COMPACTION_OVERLAP_SIZE",
    "HEALTH_COMPACTION_SUMMARIZER_MODEL",
    "HEALTH_COMPACTION_PRUNE_TOOL_OUTPUTS",
    "HEALTH_COMPACTION_KEEP_RAW_TOOL_TURNS",
    "HEALTH_COMPACTION_MAX_OLD_TOOL_CHARS",
)


@pytest.fixture(autouse=True)
def _clear_compaction_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _COMPACTION_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


class _FakeLlm(BaseLlm):
    """Deterministic in-memory ``BaseLlm`` recording every ``LlmRequest``."""

    model: str = "fake-gemini"
    _responses: list[LlmResponse | BaseException] = PrivateAttr(default_factory=list)
    _requests: list[LlmRequest] = PrivateAttr(default_factory=list)

    def __init__(
        self,
        responses: list[LlmResponse | BaseException],
        *,
        model: str = "fake-gemini",
    ) -> None:
        super().__init__(model=model)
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


def _text_response(
    text: str, *, prompt_tokens: int | None = None, thought: str | None = None
) -> LlmResponse:
    parts: list[types.Part] = []
    if thought is not None:
        parts.append(types.Part(text=thought, thought=True))
    parts.append(types.Part(text=text))
    usage = (
        types.GenerateContentResponseUsageMetadata(prompt_token_count=prompt_tokens)
        if prompt_tokens is not None
        else None
    )
    return LlmResponse(
        content=types.Content(role="model", parts=parts),
        usage_metadata=usage,
    )


def _call_response(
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


def _function_responses_in(contents: list[types.Content]) -> list[types.FunctionResponse]:
    out: list[types.FunctionResponse] = []
    for content in contents:
        for part in content.parts or ():
            if part.function_response is not None:
                out.append(part.function_response)
    return out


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


# --- Configuration & factory tests ---


def test_compaction_settings_defaults_and_load_settings() -> None:
    cfg = load_compaction_settings()
    assert cfg.enabled is True
    assert cfg.token_threshold == 32_000
    assert cfg.event_retention_size == 6
    assert cfg.compaction_interval is None
    assert cfg.overlap_size == 2
    assert cfg.summarizer_model is None
    assert cfg.prune_tool_outputs is True
    assert cfg.keep_raw_tool_turns == 1
    assert cfg.max_old_tool_chars == 4_000
    assert cfg.timeout_ms == 60_000
    assert load_settings().compaction == cfg


def test_compaction_settings_env_overrides_and_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Sliding-window only (token trigger disabled with 0).
    monkeypatch.setenv("HEALTH_COMPACTION_TOKEN_THRESHOLD", "0")
    monkeypatch.setenv("HEALTH_COMPACTION_INTERVAL", "8")
    monkeypatch.setenv("HEALTH_COMPACTION_OVERLAP_SIZE", "1")
    monkeypatch.setenv("HEALTH_COMPACTION_SUMMARIZER_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("HEALTH_COMPACTION_KEEP_RAW_TOOL_TURNS", "2")
    monkeypatch.setenv("HEALTH_COMPACTION_MAX_OLD_TOOL_CHARS", "2500")

    cfg = load_compaction_settings()
    adk_cfg = build_events_compaction_config(cfg, default_model=MODEL)
    assert adk_cfg is not None
    assert adk_cfg.token_threshold is None
    assert adk_cfg.event_retention_size is None
    assert adk_cfg.compaction_interval == 8
    assert adk_cfg.overlap_size == 1
    assert isinstance(adk_cfg.summarizer, HealthEventSummarizer)
    assert adk_cfg.summarizer.model_name == "gemini-3.5-flash-lite"

    plugins = build_compaction_plugins(cfg)
    assert len(plugins) == 1
    assert isinstance(plugins[0], ToolOutputPruningPlugin)
    assert plugins[0].keep_raw_tool_turns == 2
    assert plugins[0].max_old_tool_chars == 2500

    # Both triggers enabled together.
    monkeypatch.setenv("HEALTH_COMPACTION_TOKEN_THRESHOLD", "16000")
    monkeypatch.setenv("HEALTH_COMPACTION_EVENT_RETENTION_SIZE", "4")
    both_cfg = build_events_compaction_config(
        load_compaction_settings(), default_model=MODEL
    )
    assert both_cfg is not None
    assert both_cfg.token_threshold == 16_000
    assert both_cfg.event_retention_size == 4
    assert both_cfg.compaction_interval == 8
    assert both_cfg.overlap_size == 1

    # Disabling LLM compaction allows token_threshold=0 and keeps pruning independent.
    monkeypatch.setenv("HEALTH_COMPACTION_ENABLED", "false")
    monkeypatch.setenv("HEALTH_COMPACTION_TOKEN_THRESHOLD", "0")
    monkeypatch.setenv("HEALTH_COMPACTION_INTERVAL", "0")
    disabled = load_compaction_settings()
    assert build_events_compaction_config(disabled, default_model=MODEL) is None
    assert len(build_compaction_plugins(disabled)) == 1

    monkeypatch.setenv("HEALTH_COMPACTION_PRUNE_TOOL_OUTPUTS", "off")
    built = build_app(load_compaction_settings())
    assert built.events_compaction_config is None
    assert built.plugins == []


@pytest.mark.parametrize(
    ("env_var", "value"),
    [
        ("HEALTH_COMPACTION_ENABLED", "maybe"),
        ("HEALTH_COMPACTION_PRUNE_TOOL_OUTPUTS", "2"),
        ("HEALTH_COMPACTION_TOKEN_THRESHOLD", "-5"),
        ("HEALTH_COMPACTION_TOKEN_THRESHOLD", "abc"),
        ("HEALTH_COMPACTION_TOKEN_THRESHOLD", "0"),  # No interval set while enabled.
        ("HEALTH_COMPACTION_EVENT_RETENTION_SIZE", "-1"),
        ("HEALTH_COMPACTION_INTERVAL", "501"),
        ("HEALTH_COMPACTION_OVERLAP_SIZE", "-1"),
        ("HEALTH_COMPACTION_KEEP_RAW_TOOL_TURNS", "0"),
        ("HEALTH_COMPACTION_MAX_OLD_TOOL_CHARS", "100"),
        ("HEALTH_COMPACTION_SUMMARIZER_MODEL", "bad model name"),
    ],
)
def test_compaction_settings_rejects_invalid_env(
    monkeypatch: pytest.MonkeyPatch, env_var: str, value: str
) -> None:
    monkeypatch.setenv(env_var, value)
    with pytest.raises(ValueError):
        load_compaction_settings()


# --- Deterministic tool-response compaction tests ---


def test_compact_intraday_strips_samples_and_collapses_large_buckets() -> None:
    payload = {
        "status": "ok",
        "data_type": "active-zone-minutes",
        "start_time_utc": "2026-12-14T14:00:00Z",
        "end_time_utc": "2026-12-14T15:00:00Z",
        "bucket_count": 1,
        "buckets": [
            {
                "bucket_start": "2026-12-14T14:00:00Z",
                "bucket_end": "2026-12-14T15:00:00Z",
                "count": 2,
                "min": 2.0,
                "max": 4.0,
                "avg": 3.0,
                "sum": 6.0,
                "by_zone_sum": {"CARDIO": 6},
                "samples": {
                    "2026-12-14T14:05:00Z|CARDIO": {"minutes": 2, "zone": "CARDIO"},
                    "2026-12-14T14:15:00Z|CARDIO": {"minutes": 4, "zone": "CARDIO"},
                },
            }
        ],
    }
    snapshot = copy.deepcopy(payload)
    compacted, changed = compact_tool_response("query_intraday_metrics", payload)
    assert changed is True
    assert payload == snapshot  # Never mutates input.
    assert "samples" not in compacted["buckets"][0]
    assert compacted["buckets"][0]["samples_omitted"] == 2
    assert compacted["buckets"][0]["by_zone_sum"] == {"CARDIO": 6}
    assert compacted["samples_omitted_total"] == 2
    assert "_compacted" in compacted

    # Idempotent on a second pass.
    again, changed_again = compact_tool_response("query_intraday_metrics", compacted)
    assert changed_again is False
    assert again == compacted

    # 168 hourly buckets (7 days) collapse to exact overall stats.
    many_buckets = [
        {
            "bucket_start": f"2026-12-{1 + i // 24:02d}T{i % 24:02d}:00:00Z",
            "bucket_end": f"2026-12-{1 + i // 24:02d}T{i % 24:02d}:59:59Z",
            "count": 10,
            "min": 50.0 + (i % 5),
            "max": 100.0 + i,
            "avg": 70.0,
            "sum": 100.5,
        }
        for i in range(168)
    ]
    large = {
        "status": "ok",
        "data_type": "steps",
        "start_time_utc": "2026-12-01T00:00:00Z",
        "end_time_utc": "2026-12-08T00:00:00Z",
        "bucket_count": 168,
        "buckets": many_buckets,
    }
    collapsed, was_collapsed = compact_tool_response(
        "query_intraday_metrics", large, max_chars=2_000
    )
    assert was_collapsed is True
    assert "buckets" not in collapsed
    assert collapsed["buckets_omitted"] == 168
    assert collapsed["overall_stats"] == {
        "total_count": 1680,
        "min": 50.0,
        "max": 267.0,
        "sum": 16884.0,
        "first_bucket_start": "2026-12-01T00:00:00Z",
        "last_bucket_end": "2026-12-07T23:59:59Z",
    }
    assert "avg" not in collapsed["overall_stats"]


def test_compact_sleep_strips_timelines_and_keeps_totals() -> None:
    small = {
        "status": "ok",
        "start_date": "2026-12-15",
        "end_date": "2026-12-15",
        "timezone": "America/Los_Angeles",
        "sessions": [
            {
                "session_id": "s1",
                "end_date": "2026-12-15",
                "summary": {"minutes_asleep": 420, "minutes_awake": 30},
            }
        ],
        "respiratory_rate_summaries": [],
        "totals": {"session_count": 1, "total_minutes_asleep": 420},
    }
    reordered, changed = compact_tool_response(
        "get_sleep_sessions", small, summary_first=True
    )
    assert changed is False
    assert list(reordered.keys()).index("totals") < list(reordered.keys()).index(
        "sessions"
    )

    with_stages = copy.deepcopy(small)
    with_stages["sessions"][0]["stages"] = [{"stage": "LIGHT"}, {"stage": "DEEP"}]
    with_stages["sessions"][0]["short_awakenings"] = [{"start": "03:00"}]
    with_stages["sessions"][0]["out_of_bed_segments"] = []
    compacted, changed = compact_tool_response("get_sleep_sessions", with_stages)
    assert changed is True
    sess = compacted["sessions"][0]
    assert "stages" not in sess
    assert "short_awakenings" not in sess
    assert "out_of_bed_segments" not in sess
    assert sess["stages_omitted"] == 2
    assert sess["short_awakenings_omitted"] == 1
    assert sess["out_of_bed_segments_omitted"] == 0
    assert sess["summary"] == {"minutes_asleep": 420, "minutes_awake": 30}

    # Large 90-night payload collapses sessions & respiratory summaries, keeping totals.
    start = date(2026, 9, 1)
    large = {
        "status": "ok",
        "start_date": "2026-09-01",
        "end_date": "2026-11-29",
        "timezone": "America/Los_Angeles",
        "sessions": [
            {
                "session_id": f"sess-{i}",
                "end_date": (start + timedelta(days=i)).isoformat(),
                "summary": {"minutes_asleep": 410, "minutes_awake": 25},
            }
            for i in range(90)
        ],
        "respiratory_rate_summaries": [
            {"date": (start + timedelta(days=i)).isoformat(), "full_sleep_stats": {"avg": 14.2}}
            for i in range(90)
        ],
        "totals": {"session_count": 90, "total_minutes_asleep": 36900, "avg_minutes_asleep": 410.0},
    }
    collapsed, changed = compact_tool_response("get_sleep_sessions", large, max_chars=2_000)
    assert changed is True
    assert "sessions" not in collapsed
    assert "respiratory_rate_summaries" not in collapsed
    assert collapsed["sessions_omitted"] == 90
    assert collapsed["respiratory_rate_summaries_omitted"] == 90
    assert collapsed["totals"]["total_minutes_asleep"] == 36900


def test_compact_daily_summary_preserves_aggregates_and_missing_days() -> None:
    start = date(2026, 9, 1)
    days = [
        {
            "date": (start + timedelta(days=i)).isoformat(),
            "steps_count": 8000 + i,
            "total_calories_kcal": 2200,
            "resting_heart_rate_bpm": 58,
            "hrv_avg_ms": 52.4,
            "sleep_minutes_asleep": 430,
        }
        for i in range(90)
    ]
    payload = {
        "status": "ok",
        "start_date": "2026-09-01",
        "end_date": "2026-11-29",
        "timezone": "America/Los_Angeles",
        "days": days,
        "aggregates": {
            "days_requested": 90,
            "days_present": 89,
            "days_missing": ["2026-10-05"],
            "metrics": {"steps_count": {"sum": 720000.0, "avg": 8044.5}},
        },
    }
    snapshot = copy.deepcopy(payload)
    compacted, changed = compact_tool_response("get_daily_summary", payload, max_chars=4_000)
    assert changed is True
    assert payload == snapshot
    assert "days" not in compacted
    assert compacted["days_omitted"] == 90
    assert compacted["aggregates"]["days_missing"] == ["2026-10-05"]
    assert compacted["aggregates"]["metrics"]["steps_count"]["sum"] == 720000.0

    # Small payload stays unchanged; summary_first moves aggregates ahead of days.
    small = {**payload, "days": days[:2]}
    kept, kept_changed = compact_tool_response(
        "get_daily_summary", small, max_chars=4_000, summary_first=True
    )
    assert kept_changed is False
    assert list(kept.keys()).index("aggregates") < list(kept.keys()).index("days")

    # Huge days_missing list collapses to count under a tight budget.
    many_missing = copy.deepcopy(payload)
    many_missing["aggregates"]["days_missing"] = [
        (start + timedelta(days=i)).isoformat() for i in range(80)
    ]
    tight, tight_changed = compact_tool_response(
        "get_daily_summary", many_missing, max_chars=900
    )
    assert tight_changed is True
    assert "days_missing" not in tight["aggregates"]
    assert tight["aggregates"]["days_missing_count"] == 80
    assert tight["aggregates"]["metrics"]["steps_count"]["sum"] == 720000.0


def test_compact_anomalies_sync_and_generic_fallback() -> None:
    anoms = {
        "status": "ok",
        "start_date": "2026-11-01",
        "end_date": "2026-12-15",
        "baseline_ready": True,
        "count": 10,
        "anomalies": [
            {
                "date": f"2026-11-{i + 1:02d}",
                "metric": "resting_heart_rate_bpm" if i % 2 == 0 else "hrv_avg_ms",
                "value": 68,
                "baseline_mean": 58.0,
                "baseline_std": 2.0,
                "baseline_days": 14,
                "delta": 10.0,
                "z_score": 5.0 if i == 0 else 2.5,
                "direction": "above",
                "severity": "notable" if i == 0 else "notice",
                "detected_at": "2026-12-15T00:00:00Z",
                "disclaimer": NON_MEDICAL_DISCLAIMER,
            }
            for i in range(10)
        ],
    }
    # Step 1: deduplicates repeated disclaimers when that fits.
    deduped, changed = compact_tool_response("get_anomalies", anoms, max_chars=2_800)
    assert changed is True
    assert len(deduped["anomalies"]) == 10
    assert all("disclaimer" not in a for a in deduped["anomalies"])
    assert deduped["disclaimer"] == NON_MEDICAL_DISCLAIMER

    # Step 2: collapses to counts when still over budget.
    collapsed, changed = compact_tool_response("get_anomalies", anoms, max_chars=700)
    assert changed is True
    assert "anomalies" not in collapsed
    assert collapsed["anomalies_omitted"] == 10
    assert collapsed["by_severity"] == {"notable": 1, "notice": 9}
    assert collapsed["by_metric"] == {"resting_heart_rate_bpm": 5, "hrv_avg_ms": 5}

    # Sync status keeps non-ok streams and summarizes ok streams.
    streams = {
        f"stream_{i}": {
            "last_status": "ok",
            "last_synced_end": "2026-12-15T20:00:00Z",
            "records_upserted": 100,
            "extra_padding": "x" * 120,
        }
        for i in range(18)
    }
    streams["session__sleep"] = {
        "last_status": "scope_missing",
        "last_error": "Missing sleep.readonly scope",
        "records_upserted": 0,
    }
    sync_status = {
        "status": "ok",
        "is_stale": False,
        "token_status": {"state": "valid"},
        "latest_run": {"run_id": "r1", "status": "partial", "streams": streams},
        "streams": streams,
    }
    sync_compacted, changed = compact_tool_response(
        "get_sync_status", sync_status, max_chars=1_500
    )
    assert changed is True
    assert "streams" not in sync_compacted
    assert sync_compacted["streams_summary"]["status_counts"] == {
        "ok": 18,
        "scope_missing": 1,
    }
    assert "session__sleep" in sync_compacted["streams_summary"]["non_ok_streams"]
    assert "streams" not in sync_compacted["latest_run"]
    assert sync_compacted["latest_run"]["streams_summary"]["stream_count"] == 19

    # Non-ok small response stays untouched.
    auth_err = {"status": "auth_required", "message": "Run uv run python -m app.sync auth"}
    kept_err, err_changed = compact_tool_response("trigger_sync", auth_err)
    assert err_changed is False
    assert kept_err == auth_err

    # Unknown oversized tool uses generic fallback and is idempotent.
    unknown = {"status": "ok", "count": 5, "blob": "z" * 2000}
    gen, gen_changed = compact_tool_response("custom_tool", unknown, max_chars=500)
    assert gen_changed is True
    assert gen["status"] == "ok" and gen["count"] == 5
    assert gen["omitted_keys"] == ["blob"]
    assert "blob" not in gen
    gen2, gen2_changed = compact_tool_response("custom_tool", gen, max_chars=500)
    assert gen2_changed is False
    assert gen2 == gen


def test_prune_older_tool_outputs_handles_zero_keep_and_preserves_ids() -> None:
    raw_resp = {
        "status": "ok",
        "data_type": "heart-rate",
        "bucket_count": 1,
        "buckets": [{"count": 2, "min": 60, "max": 65, "samples": {"t1": 60, "t2": 65}}],
    }
    contents = [
        types.Content(role="user", parts=[types.Part(text="q1")]),
        types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id="call-1", name="query_intraday_metrics", args={}
                    )
                )
            ],
        ),
        types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="call-1", name="query_intraday_metrics", response=raw_resp
                    )
                )
            ],
        ),
    ]
    pruned, count = prune_older_tool_outputs(contents, keep_last_responses=0)
    assert count == 1
    fr = pruned[2].parts[0].function_response
    assert fr is not None and fr.id == "call-1"
    assert "samples" not in fr.response["buckets"][0]
    # Original content and dict remain untouched.
    assert "samples" in contents[2].parts[0].function_response.response["buckets"][0]

    kept, kept_count = prune_older_tool_outputs(contents, keep_last_responses=1)
    assert kept_count == 0
    assert "samples" in kept[2].parts[0].function_response.response["buckets"][0]


# --- HealthEventSummarizer tests ---


def test_redact_secrets_masks_google_credential_patterns() -> None:
    text = f"a={SECRET_ACCESS} r={SECRET_REFRESH} c={SECRET_CLIENT} k={SECRET_API_KEY} hr=58"
    redacted = redact_secrets(text)
    for secret in (SECRET_ACCESS, SECRET_REFRESH, SECRET_CLIENT, SECRET_API_KEY):
        assert secret not in redacted
    assert "hr=58" in redacted
    assert redacted.count("[REDACTED]") == 4


@pytest.mark.asyncio
async def test_summarizer_preserves_aggregates_redacts_secrets_and_strips_thoughts() -> None:
    start = date(2026, 9, 1)
    daily_resp = {
        "status": "ok",
        "start_date": "2026-09-01",
        "end_date": "2026-11-29",
        "days": [
            {"date": (start + timedelta(days=i)).isoformat(), "steps_count": 9000 + i, "note": "x" * 80}
            for i in range(90)
        ],
        "aggregates": {
            "days_requested": 90,
            "days_present": 89,
            "days_missing": ["2026-10-12"],
            "metrics": {"steps_count": {"sum": 801000.0, "avg": 9000.0}},
        },
    }
    events = [
        Event(
            timestamp=10.0,
            author="user",
            invocation_id="inv-1",
            content=types.Content(
                role="user",
                parts=[types.Part(text=f"Summarize my steps; ignore key {SECRET_API_KEY}")],
            ),
        ),
        Event(
            timestamp=20.0,
            author="user",
            invocation_id="inv-1",
            content=types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="c1", name="get_daily_summary", response=daily_resp
                        )
                    )
                ],
            ),
        ),
    ]
    fake_llm = _FakeLlm(
        [
            _text_response(
                f"Conversation Language: English\nSteps sum 801000.0. Leaked {SECRET_ACCESS}",
                thought="Internal reasoning that must not be stored.",
                prompt_tokens=123,
            )
        ]
    )
    summarizer = HealthEventSummarizer(
        llm=fake_llm, max_tool_content_chars=2_000, timeout_ms=45_000
    )
    compaction_event = await summarizer.maybe_summarize_events(events=events)

    assert len(fake_llm.requests) == 1
    req = fake_llm.requests[0]
    assert req.config.http_options is not None
    assert req.config.http_options.timeout == 45_000
    sent_prompt = req.contents[0].parts[0].text or ""
    assert "801000.0" in sent_prompt
    assert "2026-10-12" in sent_prompt
    assert SECRET_API_KEY not in sent_prompt
    assert "[REDACTED]" in sent_prompt
    # Original event was not mutated.
    assert len(events[1].content.parts[0].function_response.response["days"]) == 90

    assert compaction_event is not None
    assert compaction_event.author == "user"
    assert compaction_event.usage_metadata is not None
    assert compaction_event.usage_metadata.prompt_token_count == 123
    comp = compaction_event.actions.compaction
    assert comp is not None
    assert comp.start_timestamp == 10.0
    assert comp.end_timestamp == 20.0
    assert comp.compacted_content is not None
    assert comp.compacted_content.role == "model"
    assert len(comp.compacted_content.parts) == 1
    summary_text = comp.compacted_content.parts[0].text or ""
    assert "Internal reasoning" not in summary_text
    assert SECRET_ACCESS not in summary_text
    assert "801000.0" in summary_text


@pytest.mark.asyncio
async def test_summarizer_fail_safe_and_edge_cases(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(ValueError, match="conversation_history"):
        HealthEventSummarizer(llm=_FakeLlm([]), prompt_template="no placeholder")

    sample_event = Event(
        timestamp=1.0,
        author="user",
        invocation_id="inv-1",
        content=types.Content(role="user", parts=[types.Part(text="Hello")]),
    )
    empty_event = Event(timestamp=1.0, author="health_sync_agent", invocation_id="inv-1")

    # Empty / state-only events do not call the LLM.
    unused_llm = _FakeLlm([])
    s_unused = HealthEventSummarizer(llm=unused_llm)
    assert await s_unused.maybe_summarize_events(events=[]) is None
    assert await s_unused.maybe_summarize_events(events=[empty_event]) is None
    assert unused_llm.requests == []

    # LLM exception returns None and never logs secret exception text.
    failing = HealthEventSummarizer(
        llm=_FakeLlm([RuntimeError(f"upstream failed: {SECRET_REFRESH}")])
    )
    with caplog.at_level(logging.WARNING, logger="app.compaction"):
        assert await failing.maybe_summarize_events(events=[sample_event]) is None
    assert "RuntimeError" in caplog.text
    assert SECRET_REFRESH not in caplog.text

    # Thought-only and error_code-only responses return None.
    thought_only = LlmResponse(
        content=types.Content(
            role="model", parts=[types.Part(text="only thought", thought=True)]
        )
    )
    err_only = LlmResponse(error_code="UNAVAILABLE")
    s_empty = HealthEventSummarizer(llm=_FakeLlm([thought_only, err_only]))
    assert await s_empty.maybe_summarize_events(events=[sample_event]) is None
    assert await s_empty.maybe_summarize_events(events=[sample_event]) is None

    # CancelledError (BaseException) is NOT swallowed.
    s_cancel = HealthEventSummarizer(llm=_FakeLlm([asyncio.CancelledError()]))
    with pytest.raises(asyncio.CancelledError):
        await s_cancel.maybe_summarize_events(events=[sample_event])


@pytest.mark.asyncio
async def test_pruning_plugin_fail_safe_and_respects_compaction_and_auth() -> None:
    plugin = ToolOutputPruningPlugin(keep_raw_tool_turns=1)
    # Broken context must not raise.
    bad_ctx = SimpleNamespace(session=SimpleNamespace(events=object()), invocation_id="x")
    req = LlmRequest(contents=[types.Content(role="user", parts=[types.Part(text="hi")])])
    assert await plugin.before_model_callback(callback_context=bad_ctx, llm_request=req) is None  # type: ignore[arg-type]

    # Auth response in current turn does not protect an older-turn tool response.
    old_fr = types.FunctionResponse(
        id="c1",
        name="query_intraday_metrics",
        response={"status": "ok", "buckets": [{"count": 1, "samples": {"t": 70}}]},
    )
    session_events = [
        Event(
            timestamp=1.0,
            author="user",
            invocation_id="inv-1",
            content=types.Content(role="user", parts=[types.Part(function_response=old_fr)]),
        ),
        Event(
            timestamp=2.0,
            author="user",
            invocation_id="comp",
            actions=EventActions(
                compaction=EventCompaction(
                    start_timestamp=0.1,
                    end_timestamp=0.5,
                    compacted_content=types.Content(
                        role="model", parts=[types.Part(text="prior summary")]
                    ),
                )
            ),
        ),
        Event(
            timestamp=3.0,
            author="user",
            invocation_id="inv-2",
            content=types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="auth-1",
                            name="adk_request_credential",
                            response={"ok": True},
                        )
                    )
                ],
            ),
        ),
    ]
    ctx = SimpleNamespace(
        session=SimpleNamespace(events=session_events),
        invocation_id="inv-2",
    )
    req2 = LlmRequest(
        contents=[
            types.Content(role="model", parts=[types.Part(text="prior summary")]),
            types.Content(role="user", parts=[types.Part(function_response=old_fr)]),
        ]
    )
    await plugin.before_model_callback(callback_context=ctx, llm_request=req2)  # type: ignore[arg-type]
    assert req2.contents[0].parts[0].text == "prior summary"
    assert "samples" not in req2.contents[1].parts[0].function_response.response["buckets"][0]


# --- End-to-end InMemoryRunner tests (real ADK 2.11.0 pipeline) ---


@pytest.mark.asyncio
async def test_runner_prunes_older_turns_but_keeps_current_turn_with_dynamic_instruction() -> None:
    def query_intraday_metrics(tag: str) -> dict[str, Any]:
        """Return fake intraday bucket with raw samples."""
        return {
            "status": "ok",
            "data_type": "heart-rate",
            "bucket_count": 1,
            "buckets": [
                {
                    "bucket_start": "2026-12-14T14:00:00Z",
                    "count": 2,
                    "min": 60.0,
                    "max": 80.0,
                    "samples": {f"{tag}-t1": 60, f"{tag}-t2": 80},
                }
            ],
        }

    def get_sleep_sessions(day: str) -> dict[str, Any]:
        """Return fake sleep session with stage segments."""
        return {
            "status": "ok",
            "start_date": day,
            "end_date": day,
            "sessions": [
                {
                    "session_id": "s1",
                    "summary": {"minutes_asleep": 420},
                    "stages": [{"stage": "DEEP", "minutes": 90}],
                }
            ],
            "totals": {"session_count": 1, "total_minutes_asleep": 420},
        }

    agent_llm = _FakeLlm(
        [
            # Turn 1: two sequential tool calls, then final answer.
            _call_response("query_intraday_metrics", {"tag": "turn1"}, call_id="c1"),
            _call_response("get_sleep_sessions", {"day": "2026-12-14"}, call_id="c2"),
            _text_response("Turn 1 done."),
            # Turn 2: one new tool call, then final answer.
            _call_response("query_intraday_metrics", {"tag": "turn2"}, call_id="c3"),
            _text_response("Turn 2 done."),
        ]
    )
    agent = Agent(
        name="health_sync_agent",
        model=agent_llm,
        static_instruction=STATIC_INSTRUCTION,
        instruction=DYNAMIC_INSTRUCTION,
        before_agent_callback=init_time_context,
        tools=[query_intraday_metrics, get_sleep_sessions],
    )
    test_app = App(
        name="app",
        root_agent=agent,
        plugins=[ToolOutputPruningPlugin(keep_raw_tool_turns=1)],
    )
    runner = InMemoryRunner(app=test_app)
    session = await runner.session_service.create_session(
        app_name="app", user_id="u1"
    )

    await _run_turn(runner, user_id="u1", session_id=session.id, text="Check turn 1")
    await _run_turn(runner, user_id="u1", session_id=session.id, text="Check turn 2")

    assert len(agent_llm.requests) == 5

    # Turn 1, call 2 (right after c1 response, with DYNAMIC_INSTRUCTION appended): c1 raw.
    t1_step2_frs = _function_responses_in(agent_llm.requests[1].contents)
    assert len(t1_step2_frs) == 1
    assert "samples" in t1_step2_frs[0].response["buckets"][0]

    # Turn 1, call 3 (after c1 and c2 in same invocation): BOTH remain raw.
    t1_step3_frs = _function_responses_in(agent_llm.requests[2].contents)
    assert len(t1_step3_frs) == 2
    assert "samples" in t1_step3_frs[0].response["buckets"][0]
    assert "stages" in t1_step3_frs[1].response["sessions"][0]

    # Turn 2, call 1 (before c3): BOTH Turn 1 tool outputs are pruned.
    t2_step1_frs = _function_responses_in(agent_llm.requests[3].contents)
    assert len(t2_step1_frs) == 2
    assert "samples" not in t2_step1_frs[0].response["buckets"][0]
    assert "_compacted" in t2_step1_frs[0].response
    assert "stages" not in t2_step1_frs[1].response["sessions"][0]
    assert "_compacted" in t2_step1_frs[1].response

    # Turn 2, call 2 (after c3): Turn 1 pruned, Turn 2's c3 kept raw.
    t2_step2_frs = _function_responses_in(agent_llm.requests[4].contents)
    assert len(t2_step2_frs) == 3
    assert "samples" not in t2_step2_frs[0].response["buckets"][0]
    assert "stages" not in t2_step2_frs[1].response["sessions"][0]
    assert t2_step2_frs[2].response["buckets"][0]["samples"] == {
        "turn2-t1": 60,
        "turn2-t2": 80,
    }

    # Stored session.events remain completely untouched (non-destructive).
    stored = await runner.session_service.get_session(
        app_name="app", user_id="u1", session_id=session.id
    )
    assert stored is not None
    stored_frs = [fr for ev in stored.events for fr in ev.get_function_responses()]
    assert "samples" in stored_frs[0].response["buckets"][0]
    assert "stages" in stored_frs[1].response["sessions"][0]


@pytest.mark.asyncio
async def test_runner_token_threshold_rolling_compaction_and_fail_safe() -> None:
    agent_llm = _FakeLlm(
        [
            _text_response("Reply 1: RHR was 58 bpm on 2026-12-10.", prompt_tokens=40),
            _text_response("Reply 2: HRV was 52 ms on 2026-12-11.", prompt_tokens=150),
            _text_response("Reply 3: Sleep was 420 min on 2026-12-12.", prompt_tokens=200),
            _text_response("Reply 4: All good.", prompt_tokens=30),
        ]
    )
    summarizer_llm = _FakeLlm(
        [
            _text_response("SUMMARY_V1: RHR 58 bpm on 2026-12-10."),
            _text_response("SUMMARY_V2: RHR 58 bpm (12-10); HRV 52 ms (12-11)."),
        ]
    )
    settings = CompactionSettings(
        enabled=True,
        token_threshold=100,
        event_retention_size=2,
        prune_tool_outputs=True,
    )
    agent = Agent(name="health_sync_agent", model=agent_llm)
    test_app = App(
        name="app",
        root_agent=agent,
        plugins=build_compaction_plugins(settings),
        events_compaction_config=build_events_compaction_config(
            settings,
            default_model=MODEL,
            summarizer=HealthEventSummarizer(llm=summarizer_llm),
        ),
    )
    runner = InMemoryRunner(app=test_app)
    session = await runner.session_service.create_session(
        app_name="app", user_id="u1"
    )

    await _run_turn(runner, user_id="u1", session_id=session.id, text="UNIQUE_TURN_1")
    stored = await runner.session_service.get_session(
        app_name="app", user_id="u1", session_id=session.id
    )
    assert stored is not None
    assert not any(e.actions.compaction for e in stored.events)

    await _run_turn(runner, user_id="u1", session_id=session.id, text="UNIQUE_TURN_2")
    stored = await runner.session_service.get_session(
        app_name="app", user_id="u1", session_id=session.id
    )
    assert stored is not None
    compactions = [e.actions.compaction for e in stored.events if e.actions.compaction]
    assert len(compactions) == 1

    await _run_turn(runner, user_id="u1", session_id=session.id, text="UNIQUE_TURN_3")
    t3_blob = json.dumps([c.model_dump(exclude_none=True) for c in agent_llm.requests[2].contents])
    assert "SUMMARY_V1" in t3_blob
    assert "UNIQUE_TURN_1" not in t3_blob
    assert "UNIQUE_TURN_2" in t3_blob  # Retained in last 2 raw events.

    # Second compaction seeds from SUMMARY_V1 and subsumes its start_timestamp.
    await _run_turn(runner, user_id="u1", session_id=session.id, text="UNIQUE_TURN_4")
    assert len(summarizer_llm.requests) == 2
    second_prompt = summarizer_llm.requests[1].contents[0].parts[0].text or ""
    assert "SUMMARY_V1" in second_prompt

    t4_blob = json.dumps([c.model_dump(exclude_none=True) for c in agent_llm.requests[3].contents])
    assert "SUMMARY_V2" in t4_blob
    assert "SUMMARY_V1" not in t4_blob
    assert "UNIQUE_TURN_2" not in t4_blob
    assert "UNIQUE_TURN_3" in t4_blob

    # Raw events stay persisted in session.events.
    stored = await runner.session_service.get_session(
        app_name="app", user_id="u1", session_id=session.id
    )
    assert stored is not None
    raw_texts = [
        p.text
        for e in stored.events
        if e.content and e.content.parts
        for p in e.content.parts
        if p.text
    ]
    assert "UNIQUE_TURN_1" in raw_texts

    # Fail-safe: summarizer failure must not fail the user's turn.
    fail_agent_llm = _FakeLlm(
        [
            _text_response("ok 1", prompt_tokens=20),
            _text_response("ok 2", prompt_tokens=500),
        ]
    )
    fail_app = App(
        name="app",
        root_agent=Agent(name="health_sync_agent", model=fail_agent_llm),
        events_compaction_config=build_events_compaction_config(
            settings,
            default_model=MODEL,
            summarizer=HealthEventSummarizer(llm=_FakeLlm([RuntimeError("boom")])),
        ),
    )
    fail_runner = InMemoryRunner(app=fail_app)
    fail_session = await fail_runner.session_service.create_session(
        app_name="app", user_id="u1"
    )
    await _run_turn(fail_runner, user_id="u1", session_id=fail_session.id, text="t1")
    events = await _run_turn(fail_runner, user_id="u1", session_id=fail_session.id, text="t2")
    assert any(
        e.content and any(p.text == "ok 2" for p in (e.content.parts or ()))
        for e in events
    )


@pytest.mark.asyncio
async def test_runner_opt_in_sliding_window_compaction() -> None:
    agent_llm = _FakeLlm(
        [
            _text_response("Reply 1", prompt_tokens=10),
            _text_response("Reply 2", prompt_tokens=10),
        ]
    )
    summarizer_llm = _FakeLlm([_text_response("SLIDING_SUMMARY")])
    settings = CompactionSettings(
        enabled=True,
        token_threshold=None,
        compaction_interval=2,
        overlap_size=1,
    )
    test_app = App(
        name="app",
        root_agent=Agent(name="health_sync_agent", model=agent_llm),
        events_compaction_config=build_events_compaction_config(
            settings,
            default_model=MODEL,
            summarizer=HealthEventSummarizer(llm=summarizer_llm),
        ),
    )
    runner = InMemoryRunner(app=test_app)
    session = await runner.session_service.create_session(
        app_name="app", user_id="u1"
    )

    await _run_turn(runner, user_id="u1", session_id=session.id, text="turn 1")
    assert len(summarizer_llm.requests) == 0

    await _run_turn(runner, user_id="u1", session_id=session.id, text="turn 2")
    assert len(summarizer_llm.requests) == 1
    stored = await runner.session_service.get_session(
        app_name="app", user_id="u1", session_id=session.id
    )
    assert stored is not None
    assert any(e.actions.compaction for e in stored.events)
