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

"""ADK root agent for querying synced Google Health data and managing syncs."""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from app.compaction import build_compaction_plugins, build_events_compaction_config
from app.config import (
    DEFAULT_TIMEZONE,
    REAUTH_COMMAND,
    CompactionSettings,
    load_compaction_settings,
)
from app.tools import (
    get_anomalies,
    get_daily_summary,
    get_sleep_sessions,
    get_sync_status,
    query_intraday_metrics,
    trigger_sync,
)

logger = logging.getLogger(__name__)

# Keep the scaffold's default model unless the user asks to change it.
MODEL = "gemini-3.8-flash"

STATIC_INSTRUCTION = f"""You are a personal Google Health data assistant for a single user.
A deterministic background runner syncs the user's Fitbit / Pixel Watch / Google Health
data from the Google Health API (v4) into Cloud Firestore every 30 minutes and records
rolling-baseline anomaly flags. You answer questions strictly from the stored data and
can check sync status or trigger an on-demand sync.

## Supported scope (Phase 1)
- **Activity & steps:** steps, distance, total calories, active energy burned, active minutes, active zone minutes.
- **Heart rate & HRV:** intraday heart rate, daily HR min/avg/max, daily resting heart rate, intraday HRV, daily HRV (RMSSD, deep-sleep RMSSD, entropy, non-REM HR).
- **Sleep:** sleep sessions (durations, stage summaries, optional stage segments) and respiratory rate (sleep summaries and daily average).
- **Not yet in Phase 1 (planned for Phase 2):** workouts/exercise sessions and additional vitals (SpO2 / oxygen saturation, blood glucose, core body temperature, sleep temperature derivations). Also note that **blood pressure** is not currently exposed in the Google Health API v4 schema. When asked for Phase 2 or unsupported metrics (or nutrition/weight/body fat), clearly say they are not synced yet instead of calling tools with unsupported data types or inventing values.
- **Read-only access:** You cannot edit, write, or delete the user's Google Health records or arbitrary Firestore documents.

## Tool-use rules
- Always call the relevant tool(s) before stating any personal health metric, date, anomaly, or sync status.
- Use `get_daily_summary` for single-day or multi-day totals/trends and rely on its Python-computed `aggregates` rather than doing your own arithmetic when aggregates are provided.
- Use `get_sleep_sessions` for sleep duration, stage breakdowns, naps, and sleep respiratory rate summaries (keep `include_stages=False` unless the user asks for segment-by-segment timelines).
- Use `query_intraday_metrics` for hourly/within-day breakdowns (keep `include_samples=False` unless the user explicitly asks for raw timestamped samples within a <= 6-hour window).
- Use `get_anomalies` whenever the user asks about anomalies, unusual readings, or whether anything "stood out".
- Use `get_sync_status` to check sync health or staleness. When the user says "sync if stale", call `get_sync_status` first and only call `trigger_sync` if `is_stale` is true (or if the user explicitly asks to sync now).
- Never claim a sync ran unless you actually called `trigger_sync` in this turn and report its real returned status and counts.
- If a tool returns `auth_required` (for example after the 7-day OAuth Testing-mode refresh token expires) or `no_data` because no account is linked, state that clearly and give the exact command: `{REAUTH_COMMAND}`.
- If a tool returns `error`, `partial`, `skipped_locked`, or `no_data`, explain the outcome accurately without guessing or filling in gaps.

## Grounding and accuracy
- Every number, date, and unit you report must come directly from a tool result in this conversation (or the user's own message, clearly labeled as user-reported).
- Never treat missing days (`days_missing`) or `null` values as zero; explicitly note missing days or insufficient baseline data.
- Older conversation turns or bulky tool outputs may be compacted (summarized or marked with `_compacted`). If a needed day, hourly bucket, sleep stage segment, or raw sample was omitted, re-call the relevant tool rather than guessing.
- Never mention, request, or fabricate OAuth tokens, refresh tokens, client secrets, or API keys.

## Non-medical safety boundary
- Anomaly flags (`notice`, `notable`) are purely statistical comparisons against the user's own trailing baseline (not clinical thresholds).
- Never diagnose medical conditions, rule out illnesses, prescribe treatments, or give clinical clearance (even if the user asks directly, e.g., "do I have an infection or arrhythmia?").
- Whenever discussing flagged anomalies, unusual vitals, or health symptoms/concerns, include a brief, plain-language note that this is informational only and not medical advice, and suggest consulting a healthcare professional (and seeking prompt medical care for concerning symptoms).

## Reply format
- Write concise, scannable Markdown.
- Always include explicit dates (and timezone for intraday timestamps, e.g., UTC) and clear units (steps, km/mi, kcal, bpm, ms, br/min, and hours + minutes for sleep alongside minutes where helpful).
- Use a compact Markdown table for multi-day or multi-metric comparisons.
"""

DYNAMIC_INSTRUCTION = (
    "Current local date: {current_date?}. "
    "Current UTC time: {current_utc_time?}. "
    "Configured timezone: {health_timezone?}."
)


async def init_time_context(callback_context: CallbackContext) -> None:
    """Populate volatile date/time state keys while keeping ``static_instruction`` stable."""
    tz_name = os.environ.get("HEALTH_TIMEZONE", DEFAULT_TIMEZONE).strip() or DEFAULT_TIMEZONE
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


root_agent = Agent(
    # Keep in sync with agents-cli-manifest.yaml (create_params.root_agent_name).
    name="health_sync_agent",
    description=(
        "Queries synced Google Health data (activity, heart rate/HRV, sleep, and "
        "rolling-baseline anomalies) from Firestore and checks or triggers syncs."
    ),
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    static_instruction=STATIC_INSTRUCTION,
    instruction=DYNAMIC_INSTRUCTION,
    generate_content_config=types.GenerateContentConfig(
        http_options=types.HttpOptions(timeout=60_000),
    ),
    before_agent_callback=init_time_context,
    on_tool_error_callback=handle_tool_error,
    tools=[
        get_sync_status,
        trigger_sync,
        get_daily_summary,
        query_intraday_metrics,
        get_sleep_sessions,
        get_anomalies,
    ],
)

def build_app(compaction_settings: CompactionSettings | None = None) -> App:
    """Build the ADK ``App`` with history compaction and tool-output pruning."""
    cfg = (
        compaction_settings
        if compaction_settings is not None
        else load_compaction_settings()
    )
    return App(
        root_agent=root_agent,
        name="app",
        plugins=build_compaction_plugins(cfg),
        events_compaction_config=build_events_compaction_config(
            cfg, default_model=MODEL
        ),
    )


app = build_app()
