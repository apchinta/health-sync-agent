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

"""Factory-built ADK 2.x specialist sub-agents and shared agent primitives.

Each specialist uses ``mode="single_turn"`` so the parent Coordinator
(``health_sync_agent`` in ``app/agent.py``) invokes it inline on an isolated
sub-branch via ADK 2.x's ``sub_agents`` mechanism (preferred over direct
``AgentTool`` wrapping and free of one-way ``transfer_to_agent`` drift).

Always construct specialists via their ``create_*`` factory functions: ADK
allows each ``Agent`` instance to belong to at most one parent.

Tool assignment follows least privilege:
- ``health_data_agent`` — read-only metrics and sleep queries.
- ``anomaly_analyst_agent`` — read-only anomaly and baseline grounding.
- ``sync_ops_agent`` — sync status and the only sync-triggering tools.
"""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import Gemini
from google.adk.models.base_llm import BaseLlm
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from app.config import DEFAULT_TIMEZONE, REAUTH_COMMAND
from app.tools import (
    get_anomalies,
    get_daily_summary,
    get_sleep_sessions,
    get_sync_status,
    query_intraday_metrics,
    run_sync_if_stale,
    trigger_sync,
)

logger = logging.getLogger(__name__)

# Keep the scaffold's default model unless the user asks to change it.
MODEL = "gemini-3.8-flash"
MODEL_HTTP_TIMEOUT_MS = 60_000
MODEL_RETRY_ATTEMPTS = 3

DYNAMIC_INSTRUCTION = (
    "Current local date: {current_date?}. "
    "Current UTC time: {current_utc_time?}. "
    "Configured timezone: {health_timezone?}."
)


def build_model(model_name: str = MODEL) -> Gemini:
    """Create a ``Gemini`` model instance with standard retry options."""
    return Gemini(
        model=model_name,
        retry_options=types.HttpRetryOptions(attempts=MODEL_RETRY_ATTEMPTS),
    )


def build_generate_content_config() -> types.GenerateContentConfig:
    """Create the default ``GenerateContentConfig`` with a bounded HTTP timeout."""
    return types.GenerateContentConfig(
        http_options=types.HttpOptions(timeout=MODEL_HTTP_TIMEOUT_MS),
    )


async def init_time_context(callback_context: CallbackContext) -> None:
    """Populate volatile date/time state keys while keeping ``static_instruction`` stable."""
    tz_name = (
        os.environ.get("HEALTH_TIMEZONE", DEFAULT_TIMEZONE).strip() or DEFAULT_TIMEZONE
    )
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        tz_name = DEFAULT_TIMEZONE
        tz = ZoneInfo(DEFAULT_TIMEZONE)
    now_utc = datetime.now(UTC)
    callback_context.state["current_date"] = now_utc.astimezone(tz).date().isoformat()
    callback_context.state["current_utc_time"] = (
        now_utc.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )
    callback_context.state["health_timezone"] = tz_name


async def handle_tool_error(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    error: Exception,
) -> dict[str, Any]:
    """Convert unexpected tool exceptions into a sanitized, secret-free error dict."""
    del args, tool_context
    logger.error(
        "Unexpected error in tool %s (%s).",
        getattr(tool, "name", "unknown"),
        type(error).__name__,
    )
    return {
        "status": "error",
        "error_code": "internal_error",
        "message": (
            f"Tool '{getattr(tool, 'name', 'unknown')}' encountered an unexpected "
            "error. Please try again or inspect local logs."
        ),
    }


HEALTH_DATA_INSTRUCTION = f"""You are the read-only Health Data specialist for a single user's synced Google Health (v4) data.
You execute a single delegated request from the coordinator and return concise, exact, grounded findings. Do not ask the user follow-up questions; report any ambiguity or missing data directly in your result.

## Scope (Phase 1, read-only)
- Activity & steps: steps, distance, total calories, active energy burned, active minutes, active zone minutes.
- Heart rate & HRV: intraday heart rate, daily HR min/avg/max, daily resting heart rate, intraday HRV, daily HRV (RMSSD, deep-sleep RMSSD, entropy, non-REM HR).
- Sleep: sleep sessions (durations, stage summaries, optional stage segments) and respiratory rate (sleep summaries and daily average).
- Do NOT call tools for unsupported or Phase 2 metrics (workouts/exercise, SpO2, blood glucose, body temperature, blood pressure, nutrition, weight, body fat).

## Tool-use & grounding rules
- Always call the relevant tool(s) before stating any metric, date, or range result.
- Use `get_daily_summary` for single-day or multi-day daily metrics and rely on its Python-computed `aggregates` instead of doing your own arithmetic.
- Use `get_sleep_sessions` for sleep duration, stage breakdowns, naps, and sleep respiratory rate summaries; keep `include_stages=False` unless segment-by-segment timelines were explicitly requested.
- Use `query_intraday_metrics` for hourly/within-day breakdowns; keep `include_samples=False` unless raw timestamped samples within a <= 6-hour window were explicitly requested.
- Preserve exact numbers, dates, timezones (UTC for intraday buckets), and units (steps, km/mi, kcal, bpm, ms, br/min, minutes and hours+minutes).
- Never treat `days_missing` or `null` values as zero; list missing dates explicitly.
- If a tool returns `no_data` because no account is linked, report that clearly with the exact command: `{REAUTH_COMMAND}`.
- If a tool returns `no_data` or `error`, report the exact outcome without guessing or fabricating values.
- Never diagnose conditions, give medical advice, or mention/request/fabricate OAuth tokens, secrets, or API keys.
"""

ANOMALY_ANALYST_INSTRUCTION = f"""You are the read-only Anomaly & Baseline Analyst specialist for a single user's synced Google Health (v4) data.
You execute a single delegated request from the coordinator and return concise, exact, strictly non-clinical findings. Do not ask the user follow-up questions.

## Tool-use & grounding rules
- Call `get_anomalies` for the requested date window (and optional `metric` / `min_severity`).
- Also call `get_daily_summary` when needed to ground the observed daily values on a date or verify whether data exists.
- Report exact values, dates, units, `baseline_mean`, `baseline_std`, `baseline_days`, `delta`, `z_score`, `direction`, `severity` (`notice` or `notable`), and `baseline_ready` (noting insufficient baseline when fewer than 5 prior days exist).
- Never treat missing days or `null` values as zero, and never invent numbers.
- If a tool returns `no_data` because no account is linked, include the exact command: `{REAUTH_COMMAND}`.

## Strict non-medical safety boundary
- Anomaly flags (`notice`, `notable`) are purely statistical comparisons against the user's own trailing baseline, NOT clinical thresholds.
- Never diagnose medical conditions, rule out illnesses, prescribe or recommend medication/treatments, or give clinical clearance (even if asked directly).
- Explicitly state when a non-medical, informational-only disclaimer is required (whenever anomalies, unusual vitals, symptoms, or diagnosis/treatment questions are involved), and advise consulting a healthcare professional (and seeking prompt medical care for concerning symptoms).
- Never mention, request, or fabricate OAuth tokens, secrets, or API keys.
"""

SYNC_OPS_INSTRUCTION = f"""You are the Sync Operations specialist for a single user's Google Health (v4) sync service.
You are the ONLY specialist permitted to trigger a sync. Execute a single delegated request from the coordinator and return exact, factual status and counts. Do not ask the user follow-up questions.

## Tool selection rules
- **Status check only** (including whenever the request says not to start a sync): call `get_sync_status` ONLY. Do NOT call `trigger_sync` or `run_sync_if_stale`.
- **Conditional "check and sync if stale"**: call `run_sync_if_stale` (the deterministic sequential workflow that checks `get_sync_status` first and triggers a sync only when `is_stale` is true). Pass `backfill_days` / `categories` only if requested.
- **Explicit "sync now" or backfill request**: call `trigger_sync` directly (with optional `backfill_days` in 0..90 and `categories` subset of `["activity", "heart_rate", "sleep"]`). Never pass unsupported Phase 2 categories such as workouts/exercise or vitals.

## Grounding & safety rules
- Never claim a sync ran unless `trigger_sync` returned `ok`/`partial` or `run_sync_if_stale` returned `action="sync_executed"` in this turn; report the real returned `status`, `records_upserted`, `anomalies_flagged`, `is_stale`, `minutes_since_last_run`, `latest_run` timestamp/status, per-stream issues (`scope_missing`, `error`), and `token_status`.
- If a tool returns `auth_required`, or `token_status.state` is `missing`/`revoked`/`invalid`, or no account is linked, state that clearly and include the exact command: `{REAUTH_COMMAND}`.
- Explain `partial`, `skipped_locked`, `no_data`, and `error` outcomes accurately without fabricating synced rows.
- Never mention, request, or fabricate raw OAuth tokens, refresh tokens, client secrets, or API keys.
"""


def create_health_data_agent(*, model: BaseLlm | None = None) -> Agent:
    """Create a fresh read-only specialist for daily, intraday, and sleep queries."""
    return Agent(
        name="health_data_agent",
        mode="single_turn",
        description=(
            "Read-only specialist for retrieving Phase 1 Google Health metrics: "
            "daily summaries and period aggregates (steps, distance, calories, "
            "active/zone minutes, HR, resting HR, HRV, respiratory rate, sleep "
            "totals), hourly or raw intraday buckets, and sleep sessions with "
            "stage breakdowns. Cannot check sync status or trigger syncs."
        ),
        model=model if model is not None else build_model(),
        static_instruction=HEALTH_DATA_INSTRUCTION,
        instruction=DYNAMIC_INSTRUCTION,
        generate_content_config=build_generate_content_config(),
        before_agent_callback=init_time_context,
        on_tool_error_callback=handle_tool_error,
        tools=[
            get_daily_summary,
            query_intraday_metrics,
            get_sleep_sessions,
        ],
    )


def create_anomaly_analyst_agent(*, model: BaseLlm | None = None) -> Agent:
    """Create a fresh read-only specialist for rolling-baseline anomaly analysis."""
    return Agent(
        name="anomaly_analyst_agent",
        mode="single_turn",
        description=(
            "Read-only specialist for inspecting rolling-baseline anomaly flags "
            "(notice/notable), grounding unusual metric shifts against stored "
            "daily values and baselines, and providing strictly non-clinical "
            "context for health-concern or symptom questions."
        ),
        model=model if model is not None else build_model(),
        static_instruction=ANOMALY_ANALYST_INSTRUCTION,
        instruction=DYNAMIC_INSTRUCTION,
        generate_content_config=build_generate_content_config(),
        before_agent_callback=init_time_context,
        on_tool_error_callback=handle_tool_error,
        tools=[
            get_anomalies,
            get_daily_summary,
        ],
    )


def create_sync_ops_agent(*, model: BaseLlm | None = None) -> Agent:
    """Create a fresh specialist for sync health checks and on-demand syncs."""
    return Agent(
        name="sync_ops_agent",
        mode="single_turn",
        description=(
            "Sync operations specialist for checking Google Health sync status, "
            "staleness, per-stream watermarks, and OAuth token health; running "
            "the sequential check-then-sync-if-stale workflow; and triggering "
            "explicit on-demand syncs or backfills."
        ),
        model=model if model is not None else build_model(),
        static_instruction=SYNC_OPS_INSTRUCTION,
        instruction=DYNAMIC_INSTRUCTION,
        generate_content_config=build_generate_content_config(),
        before_agent_callback=init_time_context,
        on_tool_error_callback=handle_tool_error,
        tools=[
            get_sync_status,
            trigger_sync,
            run_sync_if_stale,
        ],
    )
