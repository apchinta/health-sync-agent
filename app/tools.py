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

"""ADK function tools for querying synced Google Health data and triggering syncs.

Every tool returns a structured ``dict`` with ``status`` in
``{"ok", "no_data", "partial", "auth_required", "skipped_locked", "error"}`` and
never raises uncaught exceptions for expected failures or exposes OAuth tokens,
client secrets, or raw stack traces.
"""

from __future__ import annotations

import re
import uuid
from datetime import UTC, date, datetime, timedelta
from typing import Any

from google.adk.tools import ToolContext

from app.auth import get_token_health, get_token_store, resolve_health_user_id
from app.config import (
    ANOMALY_METRICS,
    ANOMALY_SEVERITIES,
    CATEGORIES,
    DEFAULT_ANOMALY_LOOKBACK_DAYS,
    INTRADAY_DATA_TYPES,
    MAX_BACKFILL_DAYS,
    MAX_DAILY_QUERY_DAYS,
    MAX_INTRADAY_SAMPLES_HOURS,
    MAX_INTRADAY_STATS_DAYS,
    MAX_SLEEP_STAGES_DAYS,
    REAUTH_COMMAND,
    load_settings,
)
from app.health_client import parse_rfc3339
from app.store import (
    StoreConfigError,
    StoreUnavailableError,
    compute_daily_aggregates,
    compute_sleep_totals,
    get_health_store,
)

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SAFE_RUN_ID_RE = re.compile(r"[^A-Za-z0-9_-]")
_UNLINKED_MESSAGE = f"No Google Health account linked yet. Run {REAUTH_COMMAND}."


def _parse_iso_date(value: str, field_name: str) -> tuple[date | None, str | None]:
    if not isinstance(value, str) or not _DATE_RE.fullmatch(value.strip()):
        return None, f"{field_name} must be in YYYY-MM-DD format."
    try:
        return date.fromisoformat(value.strip()), None
    except ValueError:
        return None, f"{field_name} is not a valid calendar date: {value!r}."


def validate_date_range(
    start_date: str, end_date: str | None, *, max_days: int
) -> tuple[str, str] | dict[str, Any]:
    """Validate an inclusive ``YYYY-MM-DD`` date range against ``max_days``."""
    start_d, err = _parse_iso_date(start_date, "start_date")
    if err or start_d is None:
        return {"status": "error", "error_code": "invalid_input", "message": err}

    if end_date is None or (isinstance(end_date, str) and not end_date.strip()):
        end_d = start_d
    else:
        end_d, err = _parse_iso_date(end_date, "end_date")
        if err or end_d is None:
            return {"status": "error", "error_code": "invalid_input", "message": err}

    if end_d < start_d:
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": "end_date must be on or after start_date.",
        }
    span = (end_d - start_d).days + 1
    if span > max_days:
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": f"Date range covers {span} days, exceeding the {max_days}-day limit.",
        }
    return start_d.isoformat(), end_d.isoformat()


_validate_date_range = validate_date_range


def _enrich_daily_doc(doc: dict[str, Any]) -> dict[str, Any]:
    out = dict(doc)
    dist_mm = out.get("distance_mm")
    if isinstance(dist_mm, (int, float)) and not isinstance(dist_mm, bool):
        out["distance_km"] = round(float(dist_mm) / 1_000_000.0, 2)
        out["distance_miles"] = round(float(dist_mm) / 1_609_344.0, 2)
    return out


def get_sync_status() -> dict[str, Any]:
    """Return the latest Google Health sync run, per-stream watermarks, and OAuth token health.

    Call this to check whether the 30-minute sync is working, when data was last
    synced, whether any stream is missing an OAuth scope, or whether the user
    needs to re-authenticate. Never returns raw OAuth tokens or secrets.

    Returns:
        A dict with ``status`` (``ok``, ``no_data``, or ``error``),
        ``token_status``, ``latest_run``, ``streams``, and ``is_stale``.
    """
    try:
        cfg = load_settings()
    except ValueError as exc:
        return {"status": "error", "error_code": "config_error", "message": str(exc)}

    t_store = get_token_store(cfg)
    now_utc = datetime.now(UTC)
    token_status = get_token_health(t_store, now=now_utc)

    try:
        user_id = resolve_health_user_id(cfg, t_store)
    except ValueError as exc:
        return {
            "status": "error",
            "error_code": "config_error",
            "message": str(exc),
            "token_status": token_status,
        }

    if not user_id:
        return {
            "status": "no_data",
            "message": _UNLINKED_MESSAGE,
            "token_status": token_status,
            "latest_run": None,
            "streams": {},
            "is_stale": True,
        }

    try:
        h_store = get_health_store(cfg)
        latest_run = h_store.get_latest_sync_run(user_id)
        streams = h_store.get_sync_states(user_id)
    except (StoreConfigError, StoreUnavailableError) as exc:
        return {
            "status": "error",
            "error_code": "firestore_unavailable",
            "message": str(exc),
            "token_status": token_status,
        }

    if latest_run is None and not streams:
        return {
            "status": "no_data",
            "message": "No sync has run yet.",
            "token_status": token_status,
            "latest_run": None,
            "streams": {},
            "is_stale": True,
        }

    is_stale = True
    minutes_since_last_run: float | None = None
    if latest_run and isinstance(latest_run.get("started_at"), str):
        try:
            last_dt = parse_rfc3339(latest_run["started_at"])
            minutes_since_last_run = round(
                (now_utc - last_dt).total_seconds() / 60.0, 1
            )
            is_stale = (
                latest_run.get("status") not in ("success", "partial")
                or minutes_since_last_run >= cfg.sync_interval_minutes
            )
        except ValueError:
            is_stale = True

    return {
        "status": "ok",
        "timezone": cfg.timezone_name,
        "sync_interval_minutes": cfg.sync_interval_minutes,
        "is_stale": is_stale,
        "minutes_since_last_run": minutes_since_last_run,
        "token_status": token_status,
        "latest_run": latest_run,
        "streams": streams,
    }


def trigger_sync(
    backfill_days: int = 0,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """Run an on-demand Google Health API v4 sync into Firestore and check anomalies.

    Args:
        backfill_days: Number of days to pull (0 to 90). Use 0 for a normal
            incremental sync (defaults to 7 days on the very first run).
        categories: Optional subset of Phase 1 categories to sync. Allowed
            values are ``"activity"``, ``"heart_rate"``, and ``"sleep"``.
            Omit to sync all Phase 1 categories.

    Returns:
        A dict with ``status`` (``ok``, ``partial``, ``auth_required``,
        ``skipped_locked``, or ``error``), ``records_upserted``,
        ``anomalies_flagged``, and per-stream results.
    """
    if isinstance(backfill_days, bool) or not isinstance(backfill_days, int) or not (
        0 <= backfill_days <= MAX_BACKFILL_DAYS
    ):
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": f"backfill_days must be an integer between 0 and {MAX_BACKFILL_DAYS}.",
        }
    if categories is not None:
        if not isinstance(categories, list) or not categories:
            return {
                "status": "error",
                "error_code": "invalid_input",
                "message": f"categories must be a non-empty subset of {list(CATEGORIES)}.",
            }
        invalid = [c for c in categories if c not in CATEGORIES]
        if invalid:
            return {
                "status": "error",
                "error_code": "invalid_input",
                "message": (
                    f"Unsupported categories {invalid!r}. "
                    f"Valid Phase 1 categories: {list(CATEGORIES)}."
                ),
            }

    from app.sync import run_sync

    result = run_sync(
        trigger="manual",
        backfill_days=backfill_days,
        categories=categories,
    )
    if result.get("status") == "success":
        result = {**result, "status": "ok"}
        if result.get("records_upserted", 0) == 0:
            result["message"] = "Sync completed; no new data points in window."
    return result


def get_daily_summary(
    start_date: str,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Read stored daily health summaries and Python-computed period aggregates.

    Covers Phase 1 metrics: steps, distance (mm/km/miles), total and active
    calories, active minutes, active zone minutes, daily heart rate min/avg/max,
    resting heart rate, HRV, respiratory rate, and total sleep duration.

    Args:
        start_date: Inclusive start date in ``YYYY-MM-DD`` format (civil date).
        end_date: Optional inclusive end date in ``YYYY-MM-DD`` format.
            Defaults to ``start_date``. Maximum span is 90 days.

    Returns:
        A dict with ``status`` (``ok``, ``no_data``, or ``error``), ``days``,
        and ``aggregates`` (including ``days_present``, ``days_missing``, and
        per-metric sums/averages/min/max).
    """
    validated = _validate_date_range(
        start_date, end_date, max_days=MAX_DAILY_QUERY_DAYS
    )
    if isinstance(validated, dict):
        return validated
    start_s, end_s = validated

    try:
        cfg = load_settings()
        user_id = resolve_health_user_id(cfg, get_token_store(cfg))
    except ValueError as exc:
        return {"status": "error", "error_code": "config_error", "message": str(exc)}

    if not user_id:
        return {"status": "no_data", "days": [], "message": _UNLINKED_MESSAGE}

    try:
        h_store = get_health_store(cfg)
        raw_days = h_store.get_daily_summaries(user_id, start_s, end_s)
    except (StoreConfigError, StoreUnavailableError) as exc:
        return {
            "status": "error",
            "error_code": "firestore_unavailable",
            "message": str(exc),
        }

    if not raw_days:
        return {
            "status": "no_data",
            "start_date": start_s,
            "end_date": end_s,
            "days": [],
            "message": f"No daily summaries stored for {start_s} to {end_s}.",
        }

    enriched = [_enrich_daily_doc(d) for d in raw_days]
    aggregates = compute_daily_aggregates(raw_days, start_s, end_s)
    return {
        "status": "ok",
        "start_date": start_s,
        "end_date": end_s,
        "timezone": cfg.timezone_name,
        "days": enriched,
        "aggregates": aggregates,
    }


def query_intraday_metrics(
    data_type: str,
    start_time: str,
    end_time: str,
    include_samples: bool = False,
) -> dict[str, Any]:
    """Read hourly-bucketed intraday health metrics stored in Firestore (UTC).

    Args:
        data_type: One of ``"steps"``, ``"distance"``,
            ``"active-energy-burned"``, ``"active-minutes"``,
            ``"active-zone-minutes"``, ``"heart-rate"``, or
            ``"heart-rate-variability"``.
        start_time: Inclusive RFC-3339 timestamp with timezone (e.g.,
            ``"2026-12-14T14:00:00Z"``).
        end_time: Exclusive RFC-3339 timestamp with timezone. Must be after
            ``start_time``. Max span is 7 days (or 6 hours when
            ``include_samples`` is True).
        include_samples: When True, include individual timestamped samples
            within ``[start_time, end_time)`` (max 6-hour window). Keep False
            for summaries and hourly comparisons.

    Returns:
        A dict with ``status`` (``ok``, ``no_data``, or ``error``) and
        ``buckets`` containing hourly ``count``, ``min``, ``max``, ``avg``, and
        ``sum`` (for additive metrics).
    """
    if not isinstance(data_type, str) or data_type not in INTRADAY_DATA_TYPES:
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": (
                f"Unsupported intraday data_type {data_type!r}. "
                f"Allowed Phase 1 values: {sorted(INTRADAY_DATA_TYPES)}."
            ),
        }

    try:
        start_dt = parse_rfc3339(start_time)
        end_dt = parse_rfc3339(end_time)
    except ValueError as exc:
        return {"status": "error", "error_code": "invalid_input", "message": str(exc)}

    if end_dt <= start_dt:
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": "end_time must be strictly after start_time.",
        }

    span = end_dt - start_dt
    if include_samples and span > timedelta(hours=MAX_INTRADAY_SAMPLES_HOURS):
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": (
                f"When include_samples=True, the window cannot exceed "
                f"{MAX_INTRADAY_SAMPLES_HOURS} hours."
            ),
        }
    if span > timedelta(days=MAX_INTRADAY_STATS_DAYS):
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": (
                f"Intraday query window cannot exceed {MAX_INTRADAY_STATS_DAYS} days."
            ),
        }

    try:
        cfg = load_settings()
        user_id = resolve_health_user_id(cfg, get_token_store(cfg))
    except ValueError as exc:
        return {"status": "error", "error_code": "config_error", "message": str(exc)}

    if not user_id:
        return {"status": "no_data", "buckets": [], "message": _UNLINKED_MESSAGE}

    start_bucket = start_dt.strftime("%Y-%m-%dT%H")
    # Subtract 1 microsecond so an exact hour boundary like 20:00:00Z is exclusive.
    end_bucket_inc = (end_dt - timedelta(microseconds=1)).strftime("%Y-%m-%dT%H")

    try:
        h_store = get_health_store(cfg)
        raw_buckets = h_store.get_intraday_buckets(
            user_id, data_type, start_bucket, end_bucket_inc
        )
    except (StoreConfigError, StoreUnavailableError) as exc:
        return {
            "status": "error",
            "error_code": "firestore_unavailable",
            "message": str(exc),
        }

    if not raw_buckets:
        return {
            "status": "no_data",
            "data_type": data_type,
            "buckets": [],
            "message": (
                f"No intraday {data_type} data stored for {start_time} to {end_time}."
            ),
        }

    buckets: list[dict[str, Any]] = []
    for bucket in raw_buckets:
        entry = {k: v for k, v in bucket.items() if k != "samples"}
        if include_samples:
            raw_samples = bucket.get("samples") or {}
            filtered_samples: dict[str, Any] = {}
            if isinstance(raw_samples, dict):
                for key, val in sorted(raw_samples.items()):
                    ts_part = str(key).split("|", 1)[0]
                    try:
                        ts = parse_rfc3339(ts_part)
                    except ValueError:
                        continue
                    if start_dt <= ts < end_dt:
                        filtered_samples[str(key)] = val
            entry["samples"] = filtered_samples
        buckets.append(entry)

    return {
        "status": "ok",
        "data_type": data_type,
        "start_time_utc": start_dt.isoformat().replace("+00:00", "Z"),
        "end_time_utc": end_dt.isoformat().replace("+00:00", "Z"),
        "bucket_count": len(buckets),
        "buckets": buckets,
    }


def get_sleep_sessions(
    start_date: str,
    end_date: str | None = None,
    include_stages: bool = False,
) -> dict[str, Any]:
    """Read stored sleep sessions (matched by wake/end civil date) and respiratory summaries.

    Args:
        start_date: Inclusive start date in ``YYYY-MM-DD`` format.
        end_date: Optional inclusive end date in ``YYYY-MM-DD`` format.
            Defaults to ``start_date``. Max span is 90 days (or 7 days when
            ``include_stages`` is True).
        include_stages: When True, include segment-by-segment sleep stage
            timelines. Keep False to receive compact stage-duration summaries.

    Returns:
        A dict with ``status`` (``ok``, ``no_data``, or ``error``),
        ``sessions``, ``respiratory_rate_summaries``, and ``totals``.
    """
    max_days = MAX_SLEEP_STAGES_DAYS if include_stages else MAX_DAILY_QUERY_DAYS
    validated = _validate_date_range(start_date, end_date, max_days=max_days)
    if isinstance(validated, dict):
        return validated
    start_s, end_s = validated

    try:
        cfg = load_settings()
        user_id = resolve_health_user_id(cfg, get_token_store(cfg))
    except ValueError as exc:
        return {"status": "error", "error_code": "config_error", "message": str(exc)}

    if not user_id:
        return {"status": "no_data", "sessions": [], "message": _UNLINKED_MESSAGE}

    try:
        h_store = get_health_store(cfg)
        raw_sessions = h_store.get_sleep_sessions(user_id, start_s, end_s)
        resp_summaries = h_store.get_respiratory_summaries(user_id, start_s, end_s)
    except (StoreConfigError, StoreUnavailableError) as exc:
        return {
            "status": "error",
            "error_code": "firestore_unavailable",
            "message": str(exc),
        }

    if not raw_sessions:
        return {
            "status": "no_data",
            "start_date": start_s,
            "end_date": end_s,
            "sessions": [],
            "respiratory_rate_summaries": resp_summaries,
            "message": f"No sleep sessions stored for {start_s} to {end_s}.",
        }

    sessions: list[dict[str, Any]] = []
    for sess in raw_sessions:
        if include_stages:
            sessions.append(sess)
        else:
            sessions.append(
                {
                    k: v
                    for k, v in sess.items()
                    if k not in ("stages", "short_awakenings", "out_of_bed_segments")
                }
            )

    return {
        "status": "ok",
        "start_date": start_s,
        "end_date": end_s,
        "timezone": cfg.timezone_name,
        "sessions": sessions,
        "respiratory_rate_summaries": resp_summaries,
        "totals": compute_sleep_totals(raw_sessions),
    }


def get_anomalies(
    start_date: str | None = None,
    end_date: str | None = None,
    metric: str | None = None,
    min_severity: str = "notice",
) -> dict[str, Any]:
    """Read stored deterministic rolling-baseline anomaly flags (non-clinical).

    Args:
        start_date: Optional inclusive ``YYYY-MM-DD`` start date. Defaults to
            14 days before ``end_date``.
        end_date: Optional inclusive ``YYYY-MM-DD`` end date. Defaults to today
            in the configured timezone. Max span is 90 days.
        metric: Optional filter; one of ``"steps_count"``,
            ``"total_calories_kcal"``, ``"resting_heart_rate_bpm"``,
            ``"hrv_avg_ms"``, ``"respiratory_rate_bpm"``, or
            ``"sleep_minutes_asleep"``.
        min_severity: Minimum severity to include: ``"notice"`` (default) or
            ``"notable"``.

    Returns:
        A dict with ``status`` (``ok``, ``no_data``, or ``error``),
        ``anomalies``, and ``baseline_ready``.
    """
    if min_severity not in ANOMALY_SEVERITIES:
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": (
                f"Invalid min_severity {min_severity!r}. "
                f"Allowed values: {list(ANOMALY_SEVERITIES)}."
            ),
        }
    if metric is not None and metric not in ANOMALY_METRICS:
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": (
                f"Unsupported anomaly metric {metric!r}. "
                f"Allowed values: {sorted(ANOMALY_METRICS.keys())}."
            ),
        }

    try:
        cfg = load_settings()
    except ValueError as exc:
        return {"status": "error", "error_code": "config_error", "message": str(exc)}

    today_local = datetime.now(UTC).astimezone(cfg.timezone).date()
    effective_end = end_date.strip() if isinstance(end_date, str) and end_date.strip() else today_local.isoformat()
    if start_date is None or (isinstance(start_date, str) and not start_date.strip()):
        end_parsed, err = _parse_iso_date(effective_end, "end_date")
        if err or end_parsed is None:
            return {"status": "error", "error_code": "invalid_input", "message": err}
        effective_start = (
            end_parsed - timedelta(days=DEFAULT_ANOMALY_LOOKBACK_DAYS - 1)
        ).isoformat()
    else:
        effective_start = start_date

    validated = _validate_date_range(
        effective_start, effective_end, max_days=MAX_DAILY_QUERY_DAYS
    )
    if isinstance(validated, dict):
        return validated
    start_s, end_s = validated

    try:
        user_id = resolve_health_user_id(cfg, get_token_store(cfg))
    except ValueError as exc:
        return {"status": "error", "error_code": "config_error", "message": str(exc)}

    if not user_id:
        return {
            "status": "no_data",
            "anomalies": [],
            "baseline_ready": False,
            "message": _UNLINKED_MESSAGE,
        }

    try:
        h_store = get_health_store(cfg)
        anomalies = h_store.get_anomalies(
            user_id, start_s, end_s, metric=metric, min_severity=min_severity
        )
        end_d = date.fromisoformat(end_s)
        prior_start = (end_d - timedelta(days=cfg.baseline_days)).isoformat()
        prior_end = (end_d - timedelta(days=1)).isoformat()
        prior_days = h_store.get_daily_summaries(user_id, prior_start, prior_end)
    except (StoreConfigError, StoreUnavailableError) as exc:
        return {
            "status": "error",
            "error_code": "firestore_unavailable",
            "message": str(exc),
        }

    baseline_ready = len(prior_days) >= cfg.min_baseline_days
    if not anomalies:
        msg = "No anomalies flagged for the requested filters."
        if not baseline_ready:
            msg += (
                f" Note: only {len(prior_days)} prior day(s) of data are stored "
                f"(at least {cfg.min_baseline_days} are required to compute a baseline)."
            )
        return {
            "status": "no_data",
            "start_date": start_s,
            "end_date": end_s,
            "baseline_ready": baseline_ready,
            "prior_days_available": len(prior_days),
            "anomalies": [],
            "message": msg,
        }

    return {
        "status": "ok",
        "start_date": start_s,
        "end_date": end_s,
        "baseline_ready": baseline_ready,
        "count": len(anomalies),
        "anomalies": anomalies,
    }


def _workflow_run_id(tool_context: ToolContext) -> str:
    """Build a unique, non-numeric, branch-safe ``run_id`` for ``run_node``.

    ADK's dynamic node scheduler rejects all-digit explicit ``run_id`` values
    and replays cached outputs when a ``Workflow`` is invoked twice without a
    distinct ``run_id``.
    """
    fc_id = getattr(tool_context, "function_call_id", None)
    inv_id = getattr(tool_context, "invocation_id", None)
    if isinstance(fc_id, str) and fc_id.strip():
        raw = (
            f"{inv_id}-{fc_id}"
            if isinstance(inv_id, str) and inv_id.strip()
            else fc_id
        )
        safe = _SAFE_RUN_ID_RE.sub("_", raw).strip("_")[:120]
        if safe:
            return f"fc-{safe}"
    return f"wf-{uuid.uuid4().hex[:16]}"


async def run_sync_if_stale(
    tool_context: ToolContext,
    force: bool = False,
    check_only: bool = False,
    backfill_days: int = 0,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """Check Google Health sync status and trigger a sync only if stale (or forced).

    Executes the deterministic sequential ``sync_if_stale_workflow`` ADK graph:
    it always calls ``get_sync_status`` first and runs ``trigger_sync`` only when
    the last sync is stale (or ``force=True``). Never triggers a sync when
    ``check_only=True`` or when the status check returns an error.

    Args:
        force: When True, trigger a sync even if the latest run is recent.
            Cannot be combined with ``check_only=True``.
        check_only: When True, inspect sync status and skip triggering a sync.
        backfill_days: Optional backfill window (0 to 90) if a sync runs.
            Use 0 for a normal incremental sync.
        categories: Optional non-empty subset of ``"activity"``,
            ``"heart_rate"``, and ``"sleep"`` if a sync runs.

    Returns:
        A dict with ``status``, ``workflow``, ``action`` (``sync_executed``,
        ``sync_attempted``, or ``skipped``), ``sync_triggered``, ``reason``,
        ``status_before``, and ``sync_result``.
    """
    if not isinstance(force, bool) or not isinstance(check_only, bool):
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": "force and check_only must be booleans.",
        }
    if isinstance(backfill_days, bool) or not isinstance(backfill_days, int):
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": f"backfill_days must be an integer between 0 and {MAX_BACKFILL_DAYS}.",
        }
    if categories is not None and (
        not isinstance(categories, list)
        or not all(isinstance(c, str) for c in categories)
    ):
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": f"categories must be a non-empty subset of {list(CATEGORIES)}.",
        }

    from app.workflows import SyncPipelineInput, build_sync_if_stale_workflow

    workflow = build_sync_if_stale_workflow()
    result = await tool_context.run_node(
        workflow,
        node_input=SyncPipelineInput(
            force=force,
            check_only=check_only,
            backfill_days=backfill_days,
            categories=categories,
        ),
        run_id=_workflow_run_id(tool_context),
        use_sub_branch=True,
    )
    if isinstance(result, dict):
        return result
    return {
        "status": "error",
        "error_code": "internal_error",
        "message": "sync_if_stale_workflow did not return a structured result.",
    }


async def run_health_review(
    start_date: str,
    tool_context: ToolContext,
    end_date: str | None = None,
    include_sleep: bool = True,
    min_severity: str = "notice",
    metric: str | None = None,
) -> dict[str, Any]:
    """Run a holistic multi-metric health review over a date range (max 90 days).

    Executes the deterministic ``health_review_workflow`` ADK graph: validates
    the window, fetches daily summaries (with Python-computed aggregates),
    compact sleep sessions, and rolling-baseline anomalies in parallel, then
    evaluates completeness and attaches non-clinical safety metadata.

    Args:
        start_date: Inclusive start date in ``YYYY-MM-DD`` format (civil date).
        end_date: Optional inclusive end date in ``YYYY-MM-DD`` format.
            Defaults to ``start_date``. Maximum span is 90 days.
        include_sleep: Whether to include compact sleep session and respiratory
            rate summaries (raw stage timelines are never fetched here).
        min_severity: Minimum anomaly severity to include: ``"notice"``
            (default) or ``"notable"``.
        metric: Optional anomaly metric filter (one of ``"steps_count"``,
            ``"total_calories_kcal"``, ``"resting_heart_rate_bpm"``,
            ``"hrv_avg_ms"``, ``"respiratory_rate_bpm"``, or
            ``"sleep_minutes_asleep"``).

    Returns:
        A dict with ``status``, ``workflow``, ``start_date``, ``end_date``,
        ``summary``, ``safety`` (including ``requires_disclaimer`` and
        ``disclaimer``), ``daily_summary``, ``sleep``, and ``anomalies``.
    """
    if not isinstance(start_date, str) or (
        end_date is not None and not isinstance(end_date, str)
    ):
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": "start_date and end_date must be YYYY-MM-DD strings.",
        }
    if not isinstance(include_sleep, bool):
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": "include_sleep must be a boolean.",
        }
    if not isinstance(min_severity, str) or (
        metric is not None and not isinstance(metric, str)
    ):
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": "min_severity and metric must be strings.",
        }

    from app.workflows import HealthReviewInput, build_health_review_workflow

    workflow = build_health_review_workflow()
    result = await tool_context.run_node(
        workflow,
        node_input=HealthReviewInput(
            start_date=start_date,
            end_date=end_date,
            include_sleep=include_sleep,
            min_severity=min_severity,
            metric=metric,
        ),
        run_id=_workflow_run_id(tool_context),
        use_sub_branch=True,
    )
    if isinstance(result, dict):
        return result
    return {
        "status": "error",
        "error_code": "internal_error",
        "message": "health_review_workflow did not return a structured result.",
    }
