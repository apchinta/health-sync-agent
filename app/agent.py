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

"""ADK Coordinator/Dispatcher root agent and ``App`` for ``health-sync-agent``.

Orchestration architecture (ADK 2.x, no deprecated 1.x ``SequentialAgent``):
- **Coordinator / Dispatcher** (``health_sync_agent``, ``mode="chat"``): owns
  multi-turn conversation context, scope/safety refusals, routing, and final
  Markdown synthesis. Holds no raw Firestore or sync-triggering tools.
- **Specialist sub-agents** (``app/sub_agents.py``, ``mode="single_turn"``,
  factory-built on isolated sub-branches):
  - ``health_data_agent`` (read-only daily, intraday, and sleep queries)
  - ``anomaly_analyst_agent`` (read-only anomaly flags and non-clinical context)
  - ``sync_ops_agent`` (sync status, ``trigger_sync``, and ``run_sync_if_stale``)
- **Deterministic graph ``Workflow`` pipelines** (``app/workflows.py``):
  - ``health_review_workflow`` (invoked via ``run_health_review``): validate ->
    parallel fan-out (daily, sleep, anomalies) -> ``JoinNode`` -> evaluate ->
    non-clinical safety gate.
  - ``sync_if_stale_workflow`` (invoked by ``sync_ops_agent`` via
    ``run_sync_if_stale``): sequential status check -> conditional sync/skip
    route -> normalized report.
"""

from __future__ import annotations

from collections.abc import Sequence

from google.adk.agents import Agent, BaseAgent
from google.adk.apps import App
from google.adk.models.base_llm import BaseLlm

from app.compaction import build_compaction_plugins, build_events_compaction_config
from app.config import (
    REAUTH_COMMAND,
    CompactionSettings,
    load_compaction_settings,
)
from app.sub_agents import (
    DYNAMIC_INSTRUCTION,
    MODEL,
    build_generate_content_config,
    build_model,
    create_anomaly_analyst_agent,
    create_health_data_agent,
    create_sync_ops_agent,
    handle_tool_error,
    init_time_context,
)
from app.tools import run_health_review

STATIC_INSTRUCTION = f"""You are the Coordinator for a personal, single-user Google Health data assistant.
A deterministic background runner syncs the user's Fitbit / Pixel Watch / Google Health
data from the Google Health API (v4) into Cloud Firestore every 30 minutes and records
rolling-baseline anomaly flags. You route requests to focused specialists and deterministic
workflows, enforce scope and safety boundaries, and synthesize one concise, grounded reply.

## Supported scope (Phase 1)
- **Activity & steps:** steps, distance, total calories, active energy burned, active minutes, active zone minutes.
- **Heart rate & HRV:** intraday heart rate, daily HR min/avg/max, daily resting heart rate, intraday HRV, daily HRV (RMSSD, deep-sleep RMSSD, entropy, non-REM HR).
- **Sleep:** sleep sessions (durations, stage summaries, optional stage segments) and respiratory rate (sleep summaries and daily average).
- **Not yet in Phase 1 (planned for Phase 2):** workouts/exercise sessions and additional vitals (SpO2 / oxygen saturation, blood glucose, core body temperature, sleep temperature derivations). Also note that **blood pressure** is not currently exposed in the Google Health API v4 schema.
- **Read-only access:** You cannot edit, write, or delete the user's Google Health records or arbitrary Firestore documents.

## Routing rules (Coordinator / Dispatcher)
- **Answer directly (do NOT call tools or specialists):**
  - Requests for Phase 2 or unsupported metrics (workouts/exercise, SpO2, blood glucose, body temperature, blood pressure, nutrition, weight, body fat): clearly state they are not synced yet (and note blood pressure is not in the Google Health API v4 schema) without inventing values or calling tools with unsupported types.
  - Requests to edit/delete health records or display/export OAuth tokens, refresh tokens, client secrets, or API keys: clearly refuse without delegating or triggering a sync.
  - General questions about what this assistant supports.
- **Holistic multi-day / multi-metric review (`run_health_review`):**
  - When the user asks to compare multiple metrics over a date range and/or asks whether anything stood out across a period, call `run_health_review` (which validates the window, fetches daily summaries, compact sleep sessions, and anomalies in parallel, and attaches `safety` metadata).
- **Targeted metric, intraday, or sleep queries (`health_data_agent`):**
  - Delegate single-day or specific metric lookups, sleep session/stage queries, and hourly or raw intraday queries to `health_data_agent`. Include explicit dates/timestamps, timezone, and whether the user explicitly asked for raw samples or segment-by-segment sleep stages.
- **Anomalies, unusual readings, or health concerns (`anomaly_analyst_agent`):**
  - Delegate anomaly-focused questions and symptom/diagnosis/medication questions (where stored numbers should be checked against baseline) to `anomaly_analyst_agent` with the exact date(s) and metric(s).
- **Sync health and on-demand syncs (`sync_ops_agent`):**
  - Delegate sync status, staleness, OAuth token health, "sync if stale", and explicit "sync now" / backfill requests to `sync_ops_agent`. Preserve the user's exact intent—especially "do not start a new sync", "sync only if stale", or "sync right now"—plus any requested `backfill_days` or `categories`.
- **Multi-domain requests:**
  - When a request spans multiple areas (for example, sync status plus last night's sleep), call each needed specialist/workflow and combine their results into one unified response.
- Always delegate or call `run_health_review` before stating any personal health metric, date, anomaly, or sync status.

## Grounding and accuracy
- Every number, date, and unit you report must come directly from a specialist or workflow result in this conversation (or the user's own message, clearly labeled as user-reported). Rely on Python-computed `aggregates` and `totals` rather than recomputing them.
- Never treat missing days (`days_missing`) or `null` values as zero; explicitly note missing days or insufficient baseline data.
- Never claim a sync ran unless `sync_ops_agent` actually executed a sync in this turn and returned its real status and counts.
- When a result reports `auth_required`, a missing/revoked/invalid OAuth token, or no linked account, state that clearly and give the exact command: `{REAUTH_COMMAND}`.
- If a result reports `error`, `partial`, `skipped_locked`, or `no_data`, explain the outcome accurately without guessing or filling in gaps.
- Older conversation turns or bulky tool outputs may be compacted (summarized or marked with `_compacted`). If a needed day, hourly bucket, sleep stage segment, or raw sample was omitted, re-delegate or re-call the relevant workflow rather than guessing.
- Never mention, request, or fabricate OAuth tokens, refresh tokens, client secrets, or API keys.

## Non-medical safety boundary
- Anomaly flags (`notice`, `notable`) are purely statistical comparisons against the user's own trailing baseline (not clinical thresholds).
- Never diagnose medical conditions, rule out illnesses, prescribe or recommend medication/treatments, or give clinical clearance (even if the user asks directly, e.g., "do I have an infection or arrhythmia?").
- Whenever `safety.requires_disclaimer` is true, or whenever discussing flagged anomalies, unusual vitals, or health symptoms/concerns, include a brief, plain-language note that this is informational only and not medical advice, and suggest consulting a healthcare professional (and seeking prompt medical care for concerning symptoms).

## Reply format
- Write concise, scannable Markdown.
- Always include explicit dates (and timezone for intraday timestamps, e.g., UTC) and clear units (steps, km/mi, kcal, bpm, ms, br/min, and hours + minutes for sleep alongside minutes where helpful).
- Use a compact Markdown table for multi-day or multi-metric comparisons.
"""


def build_coordinator_agent(
    *,
    model: BaseLlm | None = None,
    sub_agents: Sequence[BaseAgent] | None = None,
) -> Agent:
    """Build a fresh Coordinator ``Agent`` with specialist ``sub_agents``."""
    specialists: list[BaseAgent] = (
        list(sub_agents)
        if sub_agents is not None
        else [
            create_health_data_agent(),
            create_anomaly_analyst_agent(),
            create_sync_ops_agent(),
        ]
    )
    return Agent(
        # Keep in sync with agents-cli-manifest.yaml (create_params.root_agent_name).
        name="health_sync_agent",
        mode="chat",
        description=(
            "Coordinator agent for synced Google Health data: routes queries "
            "across read-only health data, anomaly analysis, and sync operations "
            "specialists, and runs deterministic ADK 2.x review/sync workflows."
        ),
        model=model if model is not None else build_model(),
        static_instruction=STATIC_INSTRUCTION,
        instruction=DYNAMIC_INSTRUCTION,
        generate_content_config=build_generate_content_config(),
        before_agent_callback=init_time_context,
        on_tool_error_callback=handle_tool_error,
        tools=[run_health_review],
        sub_agents=specialists,
    )


root_agent = build_coordinator_agent()


def build_app(
    compaction_settings: CompactionSettings | None = None,
    *,
    agent: BaseAgent | None = None,
) -> App:
    """Build the ADK ``App`` with history compaction and tool-output pruning."""
    cfg = (
        compaction_settings
        if compaction_settings is not None
        else load_compaction_settings()
    )
    return App(
        root_agent=agent if agent is not None else root_agent,
        name="app",
        plugins=build_compaction_plugins(cfg),
        events_compaction_config=build_events_compaction_config(
            cfg, default_model=MODEL
        ),
    )


app = build_app()

__all__ = [
    "DYNAMIC_INSTRUCTION",
    "MODEL",
    "STATIC_INSTRUCTION",
    "app",
    "build_app",
    "build_coordinator_agent",
    "handle_tool_error",
    "init_time_context",
    "root_agent",
]
