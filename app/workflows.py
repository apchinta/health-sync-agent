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

"""Deterministic ADK 2.x graph ``Workflow`` pipelines for ``health-sync-agent``.

Uses ``google.adk.workflow.Workflow`` (replacing the deprecated ADK 1.x
``SequentialAgent`` and ``ParallelAgent`` classes) for multi-step operations
whose ordering, branching, and safety metadata belong in code rather than LLM
prompting:

1. ``build_sync_if_stale_workflow`` — **Sequential + Conditional Routing**:
   ``START -> check_sync_status -> {"sync": execute_sync, "skip": skip_sync} -> build_sync_report``.
   Guarantees ``get_sync_status`` runs before ``trigger_sync`` and that a sync
   runs only when stale (or ``force=True``) and never when ``check_only=True``.
2. ``build_health_review_workflow`` — **Sequential + Conditional Routing +
   Parallel Fan-Out/Join + Safety Gate**:
   ``START -> validate_review_window -> {"valid": (fetch_daily_summary,
   fetch_sleep_sessions, fetch_anomalies), "invalid": format_invalid_review}``,
   converging on ``JoinNode("merge_health_data") -> evaluate_review_bundle ->
   apply_safety_policy``.

Every node is deterministic (zero LLM calls), returns JSON-serializable dicts,
and never exposes OAuth tokens or client secrets.
"""

from __future__ import annotations

import asyncio
from typing import Any

from google.adk.events.event import Event
from google.adk.workflow import DEFAULT_ROUTE, START, JoinNode, Workflow
from pydantic import BaseModel, ConfigDict

from app.config import (
    ANOMALY_METRICS,
    ANOMALY_SEVERITIES,
    CATEGORIES,
    MAX_BACKFILL_DAYS,
    MAX_DAILY_QUERY_DAYS,
    NON_MEDICAL_DISCLAIMER,
    REAUTH_COMMAND,
)
from app.tools import (
    get_anomalies,
    get_daily_summary,
    get_sleep_sessions,
    get_sync_status,
    trigger_sync,
    validate_date_range,
)

SYNC_WORKFLOW_NAME = "sync_if_stale_workflow"
HEALTH_REVIEW_WORKFLOW_NAME = "health_review_workflow"


class SyncPipelineInput(BaseModel):
    """Input schema for ``sync_if_stale_workflow``."""

    model_config = ConfigDict(extra="forbid")

    force: bool = False
    check_only: bool = False
    backfill_days: int = 0
    categories: list[str] | None = None


class HealthReviewInput(BaseModel):
    """Input schema for ``health_review_workflow``."""

    model_config = ConfigDict(extra="forbid")

    start_date: str
    end_date: str | None = None
    include_sleep: bool = True
    min_severity: str = "notice"
    metric: str | None = None


def _validate_sync_input(req: SyncPipelineInput) -> str | None:
    if req.force and req.check_only:
        return "force and check_only cannot both be True."
    if not (0 <= req.backfill_days <= MAX_BACKFILL_DAYS):
        return f"backfill_days must be an integer between 0 and {MAX_BACKFILL_DAYS}."
    if req.categories is not None:
        if not req.categories:
            return f"categories must be a non-empty subset of {list(CATEGORIES)}."
        invalid = [c for c in req.categories if c not in CATEGORIES]
        if invalid:
            return (
                f"Unsupported categories {invalid!r}. "
                f"Valid Phase 1 categories: {list(CATEGORIES)}."
            )
    return None


# --- Pipeline 1: Sequential + Conditional Routing (sync_if_stale_workflow) ---


async def check_sync_status(node_input: SyncPipelineInput) -> Event:
    """Validate sync arguments, check current sync status, and route sync vs skip."""
    validation_error = _validate_sync_input(node_input)
    if validation_error is not None:
        return Event(
            output={
                "request": node_input.model_dump(),
                "status_before": None,
                "reason": "invalid_input",
                "error_code": "invalid_input",
                "message": validation_error,
            },
            route="skip",
        )

    status_before = await asyncio.to_thread(get_sync_status)
    payload: dict[str, Any] = {
        "request": node_input.model_dump(),
        "status_before": status_before,
    }

    if node_input.check_only:
        payload["reason"] = "check_only"
        return Event(output=payload, route="skip")

    if status_before.get("status") == "error":
        payload["reason"] = "status_error"
        payload["error_code"] = status_before.get("error_code", "firestore_unavailable")
        if status_before.get("message"):
            payload["message"] = status_before["message"]
        return Event(output=payload, route="skip")

    if node_input.force:
        payload["reason"] = "forced"
        return Event(output=payload, route="sync")

    if status_before.get("is_stale") is True:
        payload["reason"] = (
            "no_prior_sync" if status_before.get("status") == "no_data" else "stale"
        )
        return Event(output=payload, route="sync")

    payload["reason"] = "fresh"
    return Event(output=payload, route="skip")


async def execute_sync(node_input: dict[str, Any]) -> dict[str, Any]:
    """Run ``trigger_sync`` after ``check_sync_status`` routed to ``sync``."""
    req = node_input.get("request") or {}
    sync_result = await asyncio.to_thread(
        trigger_sync,
        backfill_days=int(req.get("backfill_days", 0)),
        categories=req.get("categories"),
    )
    return {
        **node_input,
        "sync_triggered": True,
        "sync_result": sync_result,
    }


def skip_sync(node_input: dict[str, Any]) -> dict[str, Any]:
    """Record that no sync was triggered and carry the check result forward."""
    return {
        **node_input,
        "sync_triggered": False,
        "sync_result": None,
    }


def build_sync_report(node_input: dict[str, Any]) -> dict[str, Any]:
    """Normalize the outcome of ``sync_if_stale_workflow`` into a tool-safe dict."""
    reason = str(node_input.get("reason", "unknown"))
    sync_triggered = bool(node_input.get("sync_triggered", False))
    status_before = node_input.get("status_before")
    sync_result = node_input.get("sync_result")

    report: dict[str, Any] = {
        "workflow": SYNC_WORKFLOW_NAME,
        "sync_triggered": sync_triggered,
        "reason": reason,
        "status_before": status_before,
        "sync_result": sync_result,
    }

    if reason == "invalid_input":
        report["status"] = "error"
        report["action"] = "skipped"
        report["error_code"] = "invalid_input"
        report["message"] = node_input.get("message", "Invalid sync arguments.")
        return report

    if sync_triggered and isinstance(sync_result, dict):
        sync_status = str(sync_result.get("status", "error"))
        report["status"] = sync_status
        report["action"] = (
            "sync_executed" if sync_status in ("ok", "partial") else "sync_attempted"
        )
        for key in ("error_code", "message", "records_upserted", "anomalies_flagged"):
            if key in sync_result:
                report[key] = sync_result[key]
        if sync_status == "auth_required":
            report["reauth_command"] = sync_result.get("reauth_command", REAUTH_COMMAND)
        return report

    report["action"] = "skipped"
    if isinstance(status_before, dict):
        report["status"] = str(status_before.get("status", "error"))
        if status_before.get("error_code"):
            report["error_code"] = status_before["error_code"]
        if reason == "fresh":
            report["message"] = (
                "Sync is recent and not stale; skipped triggering a new sync."
            )
        elif reason == "check_only":
            report["message"] = "Checked sync status only; no sync was triggered."
        elif status_before.get("message"):
            report["message"] = status_before["message"]
        token_status = status_before.get("token_status")
        if isinstance(token_status, dict) and token_status.get("state") in (
            "missing",
            "revoked",
            "invalid",
        ):
            report["reauth_command"] = REAUTH_COMMAND
    else:
        report["status"] = "error"
        report["error_code"] = "internal_error"
        report["message"] = "Sync status check did not return a valid result."
    return report


def build_sync_if_stale_workflow() -> Workflow:
    """Construct the sequential, conditionally routed sync-if-stale ``Workflow``."""
    return Workflow(
        name=SYNC_WORKFLOW_NAME,
        description=(
            "Sequential workflow that checks Google Health sync status first and "
            "triggers a sync only when stale (or explicitly forced)."
        ),
        input_schema=SyncPipelineInput,
        edges=[
            (START, check_sync_status),
            (
                check_sync_status,
                {
                    "sync": execute_sync,
                    "skip": skip_sync,
                    DEFAULT_ROUTE: skip_sync,
                },
            ),
            (execute_sync, build_sync_report),
            (skip_sync, build_sync_report),
        ],
    )


# --- Pipeline 2: Sequential + Parallel Fan-Out/Join + Safety Gate ---


def validate_review_window(node_input: HealthReviewInput) -> Event:
    """Validate date range and anomaly filters before fanning out reads."""
    validated = validate_date_range(
        node_input.start_date,
        node_input.end_date,
        max_days=MAX_DAILY_QUERY_DAYS,
    )
    if isinstance(validated, dict):
        return Event(output=validated, route="invalid")

    if node_input.min_severity not in ANOMALY_SEVERITIES:
        return Event(
            output={
                "status": "error",
                "error_code": "invalid_input",
                "message": (
                    f"Invalid min_severity {node_input.min_severity!r}. "
                    f"Allowed values: {list(ANOMALY_SEVERITIES)}."
                ),
            },
            route="invalid",
        )
    if node_input.metric is not None and node_input.metric not in ANOMALY_METRICS:
        return Event(
            output={
                "status": "error",
                "error_code": "invalid_input",
                "message": (
                    f"Unsupported anomaly metric {node_input.metric!r}. "
                    f"Allowed values: {sorted(ANOMALY_METRICS.keys())}."
                ),
            },
            route="invalid",
        )

    start_s, end_s = validated
    return Event(
        output={
            "start_date": start_s,
            "end_date": end_s,
            "include_sleep": node_input.include_sleep,
            "min_severity": node_input.min_severity,
            "metric": node_input.metric,
        },
        route="valid",
    )


def format_invalid_review(node_input: dict[str, Any]) -> dict[str, Any]:
    """Return a normalized ``invalid_input`` error without touching Firestore."""
    return {
        "workflow": HEALTH_REVIEW_WORKFLOW_NAME,
        "status": "error",
        "error_code": node_input.get("error_code", "invalid_input"),
        "message": node_input.get("message", "Invalid health review request."),
    }


async def fetch_daily_summary(node_input: dict[str, Any]) -> dict[str, Any]:
    """Fetch daily summaries and Python-computed aggregates for the review window."""
    result = await asyncio.to_thread(
        get_daily_summary,
        node_input["start_date"],
        node_input["end_date"],
    )
    return {"window": node_input, "result": result}


async def fetch_sleep_sessions(node_input: dict[str, Any]) -> dict[str, Any]:
    """Fetch compact sleep session summaries (no raw stage timelines) when requested."""
    if not node_input.get("include_sleep", True):
        return {
            "included": False,
            "result": {
                "status": "skipped",
                "message": "Sleep sessions excluded (include_sleep=False).",
            },
        }
    result = await asyncio.to_thread(
        get_sleep_sessions,
        node_input["start_date"],
        node_input["end_date"],
        False,
    )
    return {"included": True, "result": result}


async def fetch_anomalies(node_input: dict[str, Any]) -> dict[str, Any]:
    """Fetch stored rolling-baseline anomaly flags for the review window."""
    result = await asyncio.to_thread(
        get_anomalies,
        node_input["start_date"],
        node_input["end_date"],
        node_input.get("metric"),
        node_input.get("min_severity", "notice"),
    )
    return {"result": result}


def evaluate_review_bundle(node_input: dict[str, Any]) -> dict[str, Any]:
    """Combine parallel ``JoinNode`` outputs and compute overall status & counts."""
    daily_branch = node_input.get("fetch_daily_summary") or {}
    sleep_branch = node_input.get("fetch_sleep_sessions") or {}
    anomaly_branch = node_input.get("fetch_anomalies") or {}

    window = daily_branch.get("window") or {}
    daily = daily_branch.get("result") or {"status": "error", "error_code": "internal_error"}
    sleep_included = bool(sleep_branch.get("included", True))
    sleep = sleep_branch.get("result") or {"status": "error", "error_code": "internal_error"}
    anomalies = anomaly_branch.get("result") or {
        "status": "error",
        "error_code": "internal_error",
    }

    active_sections: list[tuple[str, dict[str, Any]]] = [("daily_summary", daily)]
    sources_queried = ["get_daily_summary"]
    if sleep_included:
        active_sections.append(("sleep", sleep))
        sources_queried.append("get_sleep_sessions")
    active_sections.append(("anomalies", anomalies))
    sources_queried.append("get_anomalies")

    section_statuses = {
        name: str(section.get("status", "error")) for name, section in active_sections
    }
    statuses = list(section_statuses.values())
    error_sections = [
        section for _, section in active_sections if section.get("status") == "error"
    ]

    if len(error_sections) == len(active_sections):
        overall_status = "error"
    elif error_sections:
        overall_status = "partial"
    elif all(s == "no_data" for s in statuses):
        overall_status = "no_data"
    else:
        overall_status = "ok"

    aggregates = daily.get("aggregates") if isinstance(daily.get("aggregates"), dict) else {}
    sleep_totals = sleep.get("totals") if isinstance(sleep.get("totals"), dict) else {}
    anomaly_items = (
        anomalies.get("anomalies") if isinstance(anomalies.get("anomalies"), list) else []
    )
    by_severity: dict[str, int] = {}
    for item in anomaly_items:
        if isinstance(item, dict):
            sev = str(item.get("severity", "unknown"))
            by_severity[sev] = by_severity.get(sev, 0) + 1

    summary: dict[str, Any] = {
        "sources_queried": sources_queried,
        "section_statuses": section_statuses,
        "days_requested": aggregates.get("days_requested"),
        "days_present": aggregates.get("days_present"),
        "days_missing": list(aggregates.get("days_missing") or []),
        "sleep_session_count": (
            sleep_totals.get("session_count", 0) if sleep_included else None
        ),
        "anomaly_count": len(anomaly_items),
        "anomalies_by_severity": by_severity,
        "baseline_ready": anomalies.get("baseline_ready"),
    }

    bundle: dict[str, Any] = {
        "workflow": HEALTH_REVIEW_WORKFLOW_NAME,
        "status": overall_status,
        "start_date": window.get("start_date"),
        "end_date": window.get("end_date"),
        "timezone": daily.get("timezone") or sleep.get("timezone"),
        "summary": summary,
        "daily_summary": daily,
        "sleep": sleep,
        "anomalies": anomalies,
    }
    if overall_status == "error" and error_sections:
        bundle["error_code"] = error_sections[0].get("error_code", "internal_error")
        if error_sections[0].get("message"):
            bundle["message"] = error_sections[0]["message"]
    elif overall_status == "partial":
        failed = [name for name, st in section_statuses.items() if st == "error"]
        bundle["message"] = (
            f"Some review sections could not be loaded: {', '.join(failed)}."
        )
    elif overall_status == "no_data":
        bundle["message"] = (
            daily.get("message")
            or f"No health data stored for {window.get('start_date')} to {window.get('end_date')}."
        )
    return bundle


def apply_safety_policy(node_input: dict[str, Any]) -> dict[str, Any]:
    """Attach deterministic non-clinical safety metadata based on anomaly flags."""
    summary = node_input.get("summary") if isinstance(node_input.get("summary"), dict) else {}
    anomaly_count = int(summary.get("anomaly_count") or 0)
    by_severity = (
        summary.get("anomalies_by_severity")
        if isinstance(summary.get("anomalies_by_severity"), dict)
        else {}
    )
    notable_count = int(by_severity.get("notable") or 0)
    requires_disclaimer = anomaly_count > 0

    safety: dict[str, Any] = {
        "non_clinical_only": True,
        "requires_disclaimer": requires_disclaimer,
        "anomaly_count": anomaly_count,
        "notable_count": notable_count,
        "disclaimer": NON_MEDICAL_DISCLAIMER if requires_disclaimer else None,
        "guidance": (
            "Present anomaly flags strictly as statistical comparisons against the "
            "user's own trailing baseline (never clinical thresholds). Do not "
            "diagnose, prescribe, or give clinical clearance, and include the "
            "informational-only disclaimer."
            if requires_disclaimer
            else "No anomalies were flagged in this window. If the user describes "
            "symptoms or asks for a diagnosis or treatment, still decline to "
            "diagnose and include a brief non-medical disclaimer."
        ),
    }
    return {**node_input, "safety": safety}


def build_health_review_workflow() -> Workflow:
    """Construct the parallel fan-out/join + sequential safety-gate ``Workflow``."""
    merge = JoinNode(
        name="merge_health_data",
        description="Waits for daily summary, sleep, and anomaly reads to finish.",
    )
    return Workflow(
        name=HEALTH_REVIEW_WORKFLOW_NAME,
        description=(
            "Validates a date window, fetches daily summaries, sleep sessions, "
            "and rolling-baseline anomalies in parallel via JoinNode, then "
            "sequentially evaluates completeness and attaches non-clinical safety "
            "metadata."
        ),
        input_schema=HealthReviewInput,
        edges=[
            (START, validate_review_window),
            (
                validate_review_window,
                {
                    "valid": (
                        fetch_daily_summary,
                        fetch_sleep_sessions,
                        fetch_anomalies,
                    ),
                    "invalid": format_invalid_review,
                    DEFAULT_ROUTE: format_invalid_review,
                },
            ),
            ((fetch_daily_summary, fetch_sleep_sessions, fetch_anomalies), merge),
            (merge, evaluate_review_bundle, apply_safety_policy),
        ],
    )
