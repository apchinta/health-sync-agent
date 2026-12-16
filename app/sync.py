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

"""Deterministic Google Health API v4 -> Firestore sync runner and CLI.

Usage:
    uv run python -m app.sync auth
    uv run python -m app.sync once [--backfill-days 7] [--category activity ...]
    uv run python -m app.sync daemon [--interval-minutes 30] [--skip-initial]
    uv run python -m app.sync status
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import signal
import sys
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from dotenv import load_dotenv

from app.anomalies import evaluate_daily_anomalies
from app.auth import (
    AuthRequiredError,
    TokenRefreshTransientError,
    TokenStore,
    get_token_health,
    get_token_store,
    get_valid_access_token,
    resolve_health_user_id,
    run_local_oauth_flow,
    validate_user_id,
)
from app.config import (
    CATEGORIES,
    MAX_BACKFILL_DAYS,
    PHASE1_STREAMS,
    REAUTH_COMMAND,
    SYNC_LOCK_TTL_SECONDS,
    Settings,
    StreamSpec,
    load_settings,
)
from app.health_client import (
    HealthApiClient,
    HealthApiError,
    HealthAuthError,
    HealthScopeError,
    build_date_filter,
    build_time_filter,
    chunk_date_range,
    chunk_datetime_range,
    format_rfc3339_utc,
    parse_rfc3339,
)
from app.store import (
    DocumentTooLargeError,
    HealthStore,
    StoreConfigError,
    StoreUnavailableError,
    compute_sleep_totals,
    get_health_store,
    sanitize_doc_id,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Wire-format parsers (Google Health API v4 encodes int64 as JSON strings)
# ---------------------------------------------------------------------------


def _parse_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            return None
    return None


def _parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            num = float(text)
            return num if math.isfinite(num) else None
        except ValueError:
            return None
    return None


def _parse_proto_date(obj: Any) -> str | None:
    if not isinstance(obj, dict):
        return None
    year = _parse_int(obj.get("year"))
    month = _parse_int(obj.get("month"))
    day = _parse_int(obj.get("day"))
    if year is None or month is None or day is None:
        return None
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _parse_civil_date(civil_dt: Any) -> str | None:
    if not isinstance(civil_dt, dict):
        return None
    return _parse_proto_date(civil_dt.get("date"))


def _trailing_resource_id(name: Any) -> str | None:
    if not isinstance(name, str) or not name.strip():
        return None
    segment = name.strip().rsplit("/", 1)[-1]
    return segment or None


def parse_daily_rollup_point(
    data_type: str, point: dict[str, Any]
) -> tuple[str, dict[str, Any]] | None:
    """Parse one ``DailyRollupDataPoint`` into ``(YYYY-MM-DD, daily_fields)``."""
    day_str = _parse_civil_date(point.get("civilStartTime"))
    if not day_str:
        return None

    if data_type == "steps":
        val = _parse_int((point.get("steps") or {}).get("countSum"))
        return (day_str, {"steps_count": val}) if val is not None else None

    if data_type == "distance":
        val = _parse_int((point.get("distance") or {}).get("millimetersSum"))
        return (day_str, {"distance_mm": val}) if val is not None else None

    if data_type == "total-calories":
        val = _parse_float((point.get("totalCalories") or {}).get("kcalSum"))
        return (day_str, {"total_calories_kcal": round(val, 2)}) if val is not None else None

    if data_type == "active-energy-burned":
        val = _parse_float((point.get("activeEnergyBurned") or {}).get("kcalSum"))
        return (day_str, {"active_energy_kcal": round(val, 2)}) if val is not None else None

    if data_type == "active-minutes":
        items = (point.get("activeMinutes") or {}).get(
            "activeMinutesRollupByActivityLevel"
        )
        if not isinstance(items, list):
            return None
        by_level: dict[str, int] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            level = item.get("activityLevel")
            mins = _parse_int(item.get("activeMinutesSum"))
            if isinstance(level, str) and 0 < len(level) <= 64 and mins is not None and mins >= 0 and len(by_level) < 16:
                by_level[level] = mins
        return (day_str, {"active_minutes_by_level": by_level}) if by_level else None

    if data_type == "active-zone-minutes":
        azm = point.get("activeZoneMinutes")
        if not isinstance(azm, dict):
            return None
        zones: dict[str, int] = {}
        for src, dst in (
            ("sumInFatBurnHeartZone", "fat_burn"),
            ("sumInCardioHeartZone", "cardio"),
            ("sumInPeakHeartZone", "peak"),
        ):
            parsed = _parse_int(azm.get(src))
            if parsed is not None:
                zones[dst] = parsed
        return (day_str, {"active_zone_minutes": zones}) if zones else None

    if data_type == "heart-rate":
        hr = point.get("heartRate")
        if not isinstance(hr, dict):
            return None
        fields: dict[str, Any] = {}
        for src, dst in (
            ("beatsPerMinuteMin", "heart_rate_min_bpm"),
            ("beatsPerMinuteAvg", "heart_rate_avg_bpm"),
            ("beatsPerMinuteMax", "heart_rate_max_bpm"),
        ):
            parsed = _parse_float(hr.get(src))
            if parsed is not None:
                fields[dst] = round(parsed, 2)
        return (day_str, fields) if fields else None

    return None


def parse_daily_summary_point(
    data_type: str, point: dict[str, Any]
) -> tuple[str, dict[str, Any]] | None:
    """Parse a daily ``ReconciledDataPoint`` into ``(YYYY-MM-DD, daily_fields)``."""
    if data_type == "daily-resting-heart-rate":
        body = point.get("dailyRestingHeartRate")
        if not isinstance(body, dict):
            return None
        day_str = _parse_proto_date(body.get("date"))
        bpm = _parse_int(body.get("beatsPerMinute"))
        if not day_str or bpm is None:
            return None
        return day_str, {"resting_heart_rate_bpm": bpm}

    if data_type == "daily-heart-rate-variability":
        body = point.get("dailyHeartRateVariability")
        if not isinstance(body, dict):
            return None
        day_str = _parse_proto_date(body.get("date"))
        if not day_str:
            return None
        fields: dict[str, Any] = {}
        avg_hrv = _parse_float(body.get("averageHeartRateVariabilityMilliseconds"))
        deep_hrv = _parse_float(
            body.get("deepSleepRootMeanSquareOfSuccessiveDifferencesMilliseconds")
        )
        entropy = _parse_float(body.get("entropy"))
        non_rem_hr = _parse_int(body.get("nonRemHeartRateBeatsPerMinute"))
        if avg_hrv is not None:
            fields["hrv_avg_ms"] = round(avg_hrv, 2)
        if deep_hrv is not None:
            fields["hrv_deep_sleep_rmssd_ms"] = round(deep_hrv, 2)
        if entropy is not None:
            fields["hrv_entropy"] = round(entropy, 4)
        if non_rem_hr is not None:
            fields["non_rem_hr_bpm"] = non_rem_hr
        return (day_str, fields) if fields else None

    if data_type == "daily-respiratory-rate":
        body = point.get("dailyRespiratoryRate")
        if not isinstance(body, dict):
            return None
        day_str = _parse_proto_date(body.get("date"))
        rate = _parse_float(body.get("breathsPerMinute"))
        if not day_str or rate is None:
            return None
        return day_str, {"respiratory_rate_bpm": round(rate, 2)}

    return None


def parse_intraday_point(
    data_type: str, point: dict[str, Any]
) -> tuple[str, str, Any] | None:
    """Parse an intraday point into ``(utc_hour_bucket, sample_key, value)``."""
    try:
        if data_type == "steps":
            body = point.get("steps") or {}
            ts = parse_rfc3339((body.get("interval") or {}).get("startTime", ""))
            val = _parse_int(body.get("count"))
            if val is None:
                return None
            return ts.strftime("%Y-%m-%dT%H"), format_rfc3339_utc(ts), val

        if data_type == "distance":
            body = point.get("distance") or {}
            ts = parse_rfc3339((body.get("interval") or {}).get("startTime", ""))
            val = _parse_int(body.get("millimeters"))
            if val is None:
                return None
            return ts.strftime("%Y-%m-%dT%H"), format_rfc3339_utc(ts), val

        if data_type == "active-energy-burned":
            body = point.get("activeEnergyBurned") or {}
            ts = parse_rfc3339((body.get("interval") or {}).get("startTime", ""))
            val = _parse_float(body.get("kcal"))
            if val is None:
                return None
            return ts.strftime("%Y-%m-%dT%H"), format_rfc3339_utc(ts), round(val, 3)

        if data_type == "active-minutes":
            body = point.get("activeMinutes") or {}
            ts = parse_rfc3339((body.get("interval") or {}).get("startTime", ""))
            items = body.get("activeMinutesByActivityLevel")
            if not isinstance(items, list):
                return None
            by_level: dict[str, int] = {}
            for item in items:
                if not isinstance(item, dict):
                    continue
                level = item.get("activityLevel")
                mins = _parse_int(item.get("activeMinutes"))
                if isinstance(level, str) and 0 < len(level) <= 64 and mins is not None and mins >= 0 and len(by_level) < 16:
                    by_level[level] = mins
            if not by_level:
                return None
            return (
                ts.strftime("%Y-%m-%dT%H"),
                format_rfc3339_utc(ts),
                {"total": sum(by_level.values()), "by_level": by_level},
            )

        if data_type == "active-zone-minutes":
            body = point.get("activeZoneMinutes") or {}
            ts = parse_rfc3339((body.get("interval") or {}).get("startTime", ""))
            mins = _parse_int(body.get("activeZoneMinutes"))
            zone = body.get("heartRateZone")
            if mins is None or mins < 0 or not isinstance(zone, str) or not (0 < len(zone) <= 64):
                return None
            ts_iso = format_rfc3339_utc(ts)
            return (
                ts.strftime("%Y-%m-%dT%H"),
                f"{ts_iso}|{zone}",
                {"minutes": mins, "zone": zone},
            )

        if data_type == "heart-rate":
            body = point.get("heartRate") or {}
            ts = parse_rfc3339((body.get("sampleTime") or {}).get("physicalTime", ""))
            bpm = _parse_int(body.get("beatsPerMinute"))
            if bpm is None:
                return None
            return ts.strftime("%Y-%m-%dT%H"), format_rfc3339_utc(ts), bpm

        if data_type == "heart-rate-variability":
            body = point.get("heartRateVariability") or {}
            ts = parse_rfc3339((body.get("sampleTime") or {}).get("physicalTime", ""))
            rmssd = _parse_float(
                body.get("rootMeanSquareOfSuccessiveDifferencesMilliseconds")
            )
            sdnn = _parse_float(body.get("standardDeviationMilliseconds"))
            if rmssd is None and sdnn is None:
                return None
            sample: dict[str, Any] = {}
            if rmssd is not None:
                sample["rmssd_ms"] = round(rmssd, 2)
            if sdnn is not None:
                sample["sdnn_ms"] = round(sdnn, 2)
            return ts.strftime("%Y-%m-%dT%H"), format_rfc3339_utc(ts), sample
    except (ValueError, TypeError, AttributeError):
        return None

    return None


def parse_sleep_point(
    point: dict[str, Any], *, tz: ZoneInfo, updated_at: str
) -> dict[str, Any] | None:
    """Parse a ``sleep`` ``ReconciledDataPoint`` into a ``sleep_sessions`` doc."""
    sleep = point.get("sleep")
    if not isinstance(sleep, dict):
        return None
    interval = sleep.get("interval")
    if not isinstance(interval, dict):
        return None
    raw_start = interval.get("startTime")
    raw_end = interval.get("endTime")
    if not isinstance(raw_start, str) or not isinstance(raw_end, str):
        return None
    try:
        start_dt = parse_rfc3339(raw_start)
        end_dt = parse_rfc3339(raw_end)
    except ValueError:
        return None

    start_iso = format_rfc3339_utc(start_dt)
    end_iso = format_rfc3339_utc(end_dt)
    end_date = _parse_civil_date(interval.get("civilEndTime")) or (
        end_dt.astimezone(tz).date().isoformat()
    )

    trailing = _trailing_resource_id(point.get("dataPointName") or point.get("name"))
    fallback_seed = f"{start_iso}|{end_iso}"
    session_id = (
        sanitize_doc_id(trailing, fallback_seed=fallback_seed)
        if trailing
        else hashlib.sha256(fallback_seed.encode("utf-8")).hexdigest()[:24]
    )

    raw_summary = sleep.get("summary") if isinstance(sleep.get("summary"), dict) else {}
    stages_summary: list[dict[str, Any]] = []
    raw_stages_summary = raw_summary.get("stagesSummary")
    for item in raw_stages_summary if isinstance(raw_stages_summary, list) else []:
        if not isinstance(item, dict):
            continue
        stage_type = item.get("type")
        stages_summary.append(
            {
                "type": stage_type[:64] if isinstance(stage_type, str) else None,
                "minutes": _parse_int(item.get("minutes")),
                "count": _parse_int(item.get("count")),
            }
        )

    summary = {
        "minutes_asleep": _parse_int(raw_summary.get("minutesAsleep")),
        "minutes_awake": _parse_int(raw_summary.get("minutesAwake")),
        "minutes_to_fall_asleep": _parse_int(raw_summary.get("minutesToFallAsleep")),
        "minutes_after_wake_up": _parse_int(raw_summary.get("minutesAfterWakeUp")),
        "minutes_in_sleep_period": _parse_int(raw_summary.get("minutesInSleepPeriod")),
        "stages_summary": stages_summary,
    }

    stages: list[dict[str, Any]] = []
    raw_stages = sleep.get("stages")
    for st in raw_stages if isinstance(raw_stages, list) else []:
        if not isinstance(st, dict):
            continue
        st_start = st.get("startTime")
        st_end = st.get("endTime")
        st_type = st.get("type")
        try:
            norm_start = format_rfc3339_utc(parse_rfc3339(st_start)) if isinstance(st_start, str) else None
            norm_end = format_rfc3339_utc(parse_rfc3339(st_end)) if isinstance(st_end, str) else None
        except ValueError:
            continue
        stages.append(
            {
                "type": st_type[:64] if isinstance(st_type, str) else None,
                "start_time": norm_start,
                "end_time": norm_end,
            }
        )

    raw_awakenings = sleep.get("shortAwakenings")
    raw_oob = sleep.get("outOfBedSegments")
    meta = sleep.get("metadata") if isinstance(sleep.get("metadata"), dict) else {}
    return {
        "session_id": session_id,
        "end_date": end_date,
        "start_time": start_iso,
        "end_time": end_iso,
        "start_utc_offset": (
            interval.get("startUtcOffset")
            if isinstance(interval.get("startUtcOffset"), str)
            else None
        ),
        "end_utc_offset": (
            interval.get("endUtcOffset")
            if isinstance(interval.get("endUtcOffset"), str)
            else None
        ),
        "type": sleep.get("type")[:64] if isinstance(sleep.get("type"), str) else None,
        "main_sleep": meta.get("mainSleep") if isinstance(meta.get("mainSleep"), bool) else None,
        "nap": meta.get("nap") if isinstance(meta.get("nap"), bool) else None,
        "processed": meta.get("processed") if isinstance(meta.get("processed"), bool) else None,
        "summary": summary,
        "stages": stages,
        "short_awakenings": [
            x for x in (raw_awakenings if isinstance(raw_awakenings, list) else [])
            if isinstance(x, dict)
        ],
        "out_of_bed_segments": [
            x for x in (raw_oob if isinstance(raw_oob, list) else [])
            if isinstance(x, dict)
        ],
        "updated_at": updated_at,
    }


def _parse_resp_stats(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    bpm = _parse_float(obj.get("breathsPerMinute"))
    std = _parse_float(obj.get("standardDeviation"))
    snr = _parse_float(obj.get("signalToNoise"))
    if bpm is None and std is None and snr is None:
        return None
    return {
        "breaths_per_minute": round(bpm, 2) if bpm is not None else None,
        "standard_deviation": round(std, 3) if std is not None else None,
        "signal_to_noise": round(snr, 3) if snr is not None else None,
    }


def parse_respiratory_summary_point(
    point: dict[str, Any], *, tz: ZoneInfo, updated_at: str
) -> dict[str, Any] | None:
    """Parse a ``respiratory-rate-sleep-summary`` point."""
    body = point.get("respiratoryRateSleepSummary")
    if not isinstance(body, dict):
        return None
    sample_time = body.get("sampleTime")
    if not isinstance(sample_time, dict):
        return None
    raw_ts = sample_time.get("physicalTime")
    if not isinstance(raw_ts, str):
        return None
    try:
        ts = parse_rfc3339(raw_ts)
    except ValueError:
        return None
    ts_iso = format_rfc3339_utc(ts)
    day_str = _parse_civil_date(sample_time.get("civilTime")) or (
        ts.astimezone(tz).date().isoformat()
    )
    trailing = _trailing_resource_id(point.get("dataPointName") or point.get("name"))
    summary_id = sanitize_doc_id(trailing or ts_iso, fallback_seed=ts_iso)
    return {
        "summary_id": summary_id,
        "sample_time": ts_iso,
        "date": day_str,
        "full_sleep_stats": _parse_resp_stats(body.get("fullSleepStats")),
        "deep_sleep_stats": _parse_resp_stats(body.get("deepSleepStats")),
        "light_sleep_stats": _parse_resp_stats(body.get("lightSleepStats")),
        "rem_sleep_stats": _parse_resp_stats(body.get("remSleepStats")),
        "updated_at": updated_at,
    }


# ---------------------------------------------------------------------------
# Window computation & stream execution
# ---------------------------------------------------------------------------


def _compute_date_window(
    spec: StreamSpec,
    prior_state: dict[str, Any] | None,
    *,
    today: date,
    backfill_days: int,
    default_backfill_days: int,
) -> tuple[date, date]:
    end_exclusive = today + timedelta(days=1)
    earliest = today - timedelta(days=MAX_BACKFILL_DAYS)
    if backfill_days > 0:
        return max(earliest, today - timedelta(days=backfill_days)), end_exclusive

    last_end_raw = (prior_state or {}).get("last_synced_end")
    if isinstance(last_end_raw, str) and last_end_raw:
        try:
            last_date = date.fromisoformat(last_end_raw[:10])
            overlap_start = today - timedelta(days=max(1, spec.overlap_days - 1))
            catchup_start = last_date - timedelta(days=max(1, spec.overlap_days - 1))
            return max(earliest, min(overlap_start, catchup_start)), end_exclusive
        except ValueError:
            pass

    return max(earliest, today - timedelta(days=default_backfill_days)), end_exclusive


def _compute_time_window(
    spec: StreamSpec,
    prior_state: dict[str, Any] | None,
    *,
    now_utc: datetime,
    backfill_days: int,
    default_backfill_days: int,
) -> tuple[datetime, datetime]:
    earliest = now_utc - timedelta(days=MAX_BACKFILL_DAYS)
    if backfill_days > 0:
        return max(earliest, now_utc - timedelta(days=backfill_days)), now_utc

    last_end_raw = (prior_state or {}).get("last_synced_end")
    if isinstance(last_end_raw, str) and last_end_raw:
        try:
            last_dt = parse_rfc3339(last_end_raw)
            start = last_dt - timedelta(hours=spec.overlap_hours)
            return max(earliest, min(start, now_utc - timedelta(minutes=1))), now_utc
        except ValueError:
            pass

    return max(earliest, now_utc - timedelta(days=default_backfill_days)), now_utc


def _sync_one_stream(
    spec: StreamSpec,
    *,
    client: HealthApiClient,
    store: HealthStore,
    user_id: str,
    prior_state: dict[str, Any] | None,
    settings: Settings,
    now_utc: datetime,
    now_iso: str,
    today_local: date,
    backfill_days: int,
    touched_dates: set[str],
    touched_sleep_dates: set[str],
) -> tuple[int, int, str]:
    """Sync one stream; returns ``(records_upserted, skipped_malformed, new_watermark)``."""
    tz = settings.timezone
    skipped = 0

    if spec.kind in ("daily_rollup", "daily_summary"):
        start_d, end_d = _compute_date_window(
            spec,
            prior_state,
            today=today_local,
            backfill_days=backfill_days,
            default_backfill_days=settings.default_backfill_days,
        )
        updates_by_date: dict[str, dict[str, Any]] = {}
        for chunk_start, chunk_end in chunk_date_range(
            start_d, end_d, spec.max_chunk_days
        ):
            if spec.kind == "daily_rollup":
                points = client.daily_roll_up(
                    spec.data_type,
                    start_date=chunk_start,
                    end_date_exclusive=chunk_end,
                    page_size=spec.page_size,
                    data_source_family=settings.data_source_family,
                )
                for pt in points:
                    parsed = parse_daily_rollup_point(spec.data_type, pt)
                    if parsed is None:
                        skipped += 1
                        continue
                    day_str, fields = parsed
                    updates_by_date.setdefault(day_str, {}).update(fields)
            else:
                assert spec.filter_field is not None
                flt = build_date_filter(spec.filter_field, chunk_start, chunk_end)
                points = client.reconcile_data_points(
                    spec.data_type,
                    filter_expr=flt,
                    page_size=spec.page_size,
                    data_source_family=settings.data_source_family,
                )
                for pt in points:
                    parsed = parse_daily_summary_point(spec.data_type, pt)
                    if parsed is None:
                        skipped += 1
                        continue
                    day_str, fields = parsed
                    updates_by_date.setdefault(day_str, {}).update(fields)

        for fields in updates_by_date.values():
            fields["updated_at"] = now_iso
        upserted = store.upsert_daily_summaries(user_id, updates_by_date)
        touched_dates.update(updates_by_date.keys())
        return upserted, skipped, today_local.isoformat()

    assert spec.filter_field is not None
    start_dt, end_dt = _compute_time_window(
        spec,
        prior_state,
        now_utc=now_utc,
        backfill_days=backfill_days,
        default_backfill_days=settings.default_backfill_days,
    )

    if spec.kind in ("intraday_interval", "intraday_sample"):
        total_samples = 0
        for chunk_start, chunk_end in chunk_datetime_range(
            start_dt, end_dt, spec.max_chunk_hours
        ):
            flt = build_time_filter(spec.filter_field, chunk_start, chunk_end)
            points = client.reconcile_data_points(
                spec.data_type,
                filter_expr=flt,
                page_size=spec.page_size,
                data_source_family=settings.data_source_family,
            )
            by_bucket: dict[str, dict[str, Any]] = {}
            for pt in points:
                parsed_pt = parse_intraday_point(spec.data_type, pt)
                if parsed_pt is None:
                    skipped += 1
                    continue
                bucket_key, sample_key, sample_val = parsed_pt
                by_bucket.setdefault(bucket_key, {})[sample_key] = sample_val
                total_samples += 1
            if by_bucket:
                store.upsert_intraday_buckets(
                    user_id, spec.data_type, by_bucket, updated_at=now_iso
                )
        return total_samples, skipped, format_rfc3339_utc(end_dt)

    if spec.kind == "sleep_session":
        sessions: dict[str, dict[str, Any]] = {}
        for chunk_start, chunk_end in chunk_datetime_range(
            start_dt, end_dt, spec.max_chunk_hours
        ):
            flt = build_time_filter(spec.filter_field, chunk_start, chunk_end)
            points = client.reconcile_data_points(
                spec.data_type,
                filter_expr=flt,
                page_size=spec.page_size,
                data_source_family=settings.data_source_family,
            )
            for pt in points:
                doc = parse_sleep_point(pt, tz=tz, updated_at=now_iso)
                if doc is None:
                    skipped += 1
                    continue
                sessions[doc["session_id"]] = doc
        upserted = store.upsert_sleep_sessions(user_id, list(sessions.values()))
        for doc in sessions.values():
            touched_sleep_dates.add(doc["end_date"])
        return upserted, skipped, format_rfc3339_utc(end_dt)

    # respiratory_summary
    summaries: dict[str, dict[str, Any]] = {}
    for chunk_start, chunk_end in chunk_datetime_range(
        start_dt, end_dt, spec.max_chunk_hours
    ):
        flt = build_time_filter(spec.filter_field, chunk_start, chunk_end)
        points = client.reconcile_data_points(
            spec.data_type,
            filter_expr=flt,
            page_size=spec.page_size,
            data_source_family=settings.data_source_family,
        )
        for pt in points:
            doc = parse_respiratory_summary_point(pt, tz=tz, updated_at=now_iso)
            if doc is None:
                skipped += 1
                continue
            summaries[doc["summary_id"]] = doc
    upserted = store.upsert_respiratory_summaries(user_id, list(summaries.values()))
    return upserted, skipped, format_rfc3339_utc(end_dt)


def _recompute_sleep_daily_totals(
    store: HealthStore, user_id: str, sleep_dates: set[str], *, now_iso: str
) -> None:
    """Recompute daily sleep totals from ALL stored sessions on each affected date."""
    if not sleep_dates:
        return
    updates: dict[str, dict[str, Any]] = {}
    for day_str in sorted(sleep_dates):
        all_sessions = store.get_sleep_sessions(user_id, day_str, day_str)
        totals = compute_sleep_totals(all_sessions)
        updates[day_str] = {
            "sleep_minutes_asleep": totals["total_minutes_asleep"],
            "sleep_minutes_awake": totals["total_minutes_awake"],
            "sleep_minutes_in_period": totals["total_minutes_in_period"],
            "sleep_session_count": totals["session_count"],
            "updated_at": now_iso,
        }
    store.upsert_daily_summaries(user_id, updates)


def _log_structured(level: int, event: str, **fields: Any) -> None:
    """Emit a structured JSON log line (no tokens/secrets) for Cloud Logging."""
    logger.log(level, json.dumps({"event": event, **fields}, sort_keys=True))


def run_sync(
    *,
    trigger: str = "manual",
    backfill_days: int = 0,
    categories: Sequence[str] | None = None,
    settings: Settings | None = None,
    token_store: TokenStore | None = None,
    health_store: HealthStore | None = None,
    client_factory: Callable[[str], HealthApiClient] | None = None,
    token_http_client: httpx.Client | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run one deterministic sync + anomaly evaluation pass.

    Returns a secret-free summary dictionary with ``status`` in
    ``{"success", "partial", "auth_required", "skipped_locked", "error"}``.
    """
    if trigger not in ("scheduled", "manual"):
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": "trigger must be 'scheduled' or 'manual'.",
        }
    if isinstance(backfill_days, bool) or not isinstance(backfill_days, int):
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": f"backfill_days must be an integer between 0 and {MAX_BACKFILL_DAYS}.",
        }
    if not (0 <= backfill_days <= MAX_BACKFILL_DAYS):
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": f"backfill_days must be between 0 and {MAX_BACKFILL_DAYS}.",
        }

    selected_categories: set[str]
    if categories is None:
        selected_categories = set(CATEGORIES)
    else:
        invalid = [c for c in categories if c not in CATEGORIES]
        if invalid or not categories:
            return {
                "status": "error",
                "error_code": "invalid_input",
                "message": (
                    f"Invalid categories {invalid!r}. "
                    f"Valid Phase 1 categories: {list(CATEGORIES)}."
                ),
            }
        selected_categories = set(categories)

    try:
        cfg = settings or load_settings()
    except ValueError as exc:
        return {"status": "error", "error_code": "config_error", "message": str(exc)}

    t_store = token_store or get_token_store(cfg)
    now_utc = (now or datetime.now(UTC)).astimezone(UTC)
    # Fixed-precision UTC timestamp keeps lexicographic order_by("started_at") exact.
    started_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    today_local = now_utc.astimezone(cfg.timezone).date()
    run_id = f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

    try:
        h_store = health_store or get_health_store(cfg)
    except (StoreConfigError, StoreUnavailableError) as exc:
        return {
            "status": "error",
            "error_code": "firestore_unavailable",
            "message": str(exc),
        }

    # Resolve OAuth access token (refreshing offline token if needed).
    try:
        access_token, stored_token = get_valid_access_token(
            t_store, settings=cfg, http_client=token_http_client, now=now_utc
        )
    except AuthRequiredError as exc:
        msg = str(exc)
        _log_structured(
            logging.WARNING,
            "sync_auth_required",
            alert_type="auth_required",
            run_id=run_id,
            trigger=trigger,
        )
        known_uid = resolve_health_user_id(cfg, t_store)
        if known_uid:
            try:
                h_store.record_sync_run(
                    known_uid,
                    {
                        "run_id": run_id,
                        "trigger": trigger,
                        "started_at": started_iso,
                        "finished_at": format_rfc3339_utc(datetime.now(UTC)),
                        "status": "auth_required",
                        "streams": {},
                        "records_upserted": 0,
                        "anomalies_flagged": 0,
                        "error_summary": msg,
                    },
                )
            except StoreUnavailableError:
                logger.warning("Could not persist auth_required sync_run record.")
        return {
            "status": "auth_required",
            "run_id": run_id,
            "message": msg,
            "reauth_command": REAUTH_COMMAND,
        }
    except TokenRefreshTransientError as exc:
        return {
            "status": "error",
            "error_code": "upstream_unavailable",
            "run_id": run_id,
            "message": str(exc),
        }

    make_client = client_factory or (lambda tok: HealthApiClient(access_token=tok))
    client = make_client(access_token)
    try:
        # Resolve canonical healthUserId.
        user_id = cfg.health_user_id or stored_token.health_user_id
        if not user_id:
            try:
                identity = client.get_identity()
                raw_uid = identity.get("healthUserId")
                if not isinstance(raw_uid, str) or not raw_uid:
                    return {
                        "status": "error",
                        "error_code": "upstream_unavailable",
                        "run_id": run_id,
                        "message": "Google Health getIdentity did not return healthUserId.",
                    }
                user_id = validate_user_id(raw_uid)
                t_store.save(replace(stored_token, health_user_id=user_id))
            except HealthAuthError:
                return {
                    "status": "auth_required",
                    "run_id": run_id,
                    "message": f"Google Health rejected the OAuth token. Run {REAUTH_COMMAND}.",
                    "reauth_command": REAUTH_COMMAND,
                }
            except HealthApiError as exc:
                return {
                    "status": "error",
                    "error_code": "upstream_unavailable",
                    "run_id": run_id,
                    "message": str(exc),
                }
        else:
            try:
                user_id = validate_user_id(user_id)
            except ValueError as exc:
                return {
                    "status": "error",
                    "error_code": "config_error",
                    "run_id": run_id,
                    "message": str(exc),
                }

        # Acquire transactional lease lock to prevent overlapping sync runs.
        try:
            acquired = h_store.acquire_sync_lock(
                user_id, run_id, ttl_seconds=SYNC_LOCK_TTL_SECONDS, now=now_utc
            )
        except StoreUnavailableError as exc:
            return {
                "status": "error",
                "error_code": "firestore_unavailable",
                "run_id": run_id,
                "message": str(exc),
            }

        if not acquired:
            finished_iso = format_rfc3339_utc(datetime.now(UTC))
            try:
                h_store.record_sync_run(
                    user_id,
                    {
                        "run_id": run_id,
                        "trigger": trigger,
                        "started_at": started_iso,
                        "finished_at": finished_iso,
                        "status": "skipped_locked",
                        "streams": {},
                        "records_upserted": 0,
                        "anomalies_flagged": 0,
                        "error_summary": "Another sync run currently holds the lock.",
                    },
                )
            except StoreUnavailableError:
                pass
            return {
                "status": "skipped_locked",
                "run_id": run_id,
                "message": "Another sync is already in progress; skipped this run.",
            }

        try:
            prior_states = h_store.get_sync_states(user_id)
            streams = [s for s in PHASE1_STREAMS if s.category in selected_categories]
            stream_results: dict[str, dict[str, Any]] = {}
            touched_dates: set[str] = set()
            touched_sleep_dates: set[str] = set()
            total_upserted = 0
            auth_aborted = False
            auth_error_msg: str | None = None
            refreshed_once = False

            for spec in streams:
                prior = prior_states.get(spec.key)
                attempt = 0
                while True:
                    try:
                        upserted, skipped, new_watermark = _sync_one_stream(
                            spec,
                            client=client,
                            store=h_store,
                            user_id=user_id,
                            prior_state=prior,
                            settings=cfg,
                            now_utc=now_utc,
                            now_iso=started_iso,
                            today_local=today_local,
                            backfill_days=backfill_days,
                            touched_dates=touched_dates,
                            touched_sleep_dates=touched_sleep_dates,
                        )
                        if skipped:
                            logger.warning(
                                "Skipped %d malformed %s record(s).", skipped, spec.key
                            )
                        total_upserted += upserted
                        h_store.upsert_sync_state(
                            user_id,
                            spec.key,
                            {
                                "stream_key": spec.key,
                                "category": spec.category,
                                "last_synced_end": new_watermark,
                                "last_success_at": started_iso,
                                "last_attempt_at": started_iso,
                                "last_status": "ok",
                                "last_error": None,
                                "records_upserted": upserted,
                            },
                        )
                        stream_results[spec.key] = {
                            "status": "ok",
                            "records_upserted": upserted,
                            "skipped_malformed": skipped,
                        }
                        break
                    except HealthAuthError:
                        if not refreshed_once and attempt == 0:
                            refreshed_once = True
                            attempt += 1
                            try:
                                new_tok, _ = get_valid_access_token(
                                    t_store,
                                    settings=cfg,
                                    http_client=token_http_client,
                                    force_refresh=True,
                                    now=now_utc,
                                )
                                client.set_access_token(new_tok)
                                continue
                            except AuthRequiredError as auth_exc:
                                auth_error_msg = str(auth_exc)
                            except TokenRefreshTransientError as tr_exc:
                                err_msg = str(tr_exc)
                                h_store.upsert_sync_state(
                                    user_id,
                                    spec.key,
                                    {
                                        "stream_key": spec.key,
                                        "category": spec.category,
                                        "last_attempt_at": started_iso,
                                        "last_status": "error",
                                        "last_error": err_msg,
                                    },
                                )
                                stream_results[spec.key] = {
                                    "status": "error",
                                    "error": err_msg,
                                }
                                break
                        else:
                            auth_error_msg = (
                                f"Google Health rejected credentials (HTTP 401). "
                                f"Run {REAUTH_COMMAND}."
                            )
                        h_store.upsert_sync_state(
                            user_id,
                            spec.key,
                            {
                                "stream_key": spec.key,
                                "category": spec.category,
                                "last_attempt_at": started_iso,
                                "last_status": "auth_required",
                                "last_error": auth_error_msg,
                            },
                        )
                        stream_results[spec.key] = {
                            "status": "auth_required",
                            "error": auth_error_msg,
                        }
                        auth_aborted = True
                        break
                    except HealthScopeError as exc:
                        err_msg = (
                            f"Missing OAuth scope or permission for {spec.data_type} "
                            f"({exc.error_code})."
                        )
                        h_store.upsert_sync_state(
                            user_id,
                            spec.key,
                            {
                                "stream_key": spec.key,
                                "category": spec.category,
                                "last_attempt_at": started_iso,
                                "last_status": "scope_missing",
                                "last_error": err_msg,
                            },
                        )
                        stream_results[spec.key] = {
                            "status": "scope_missing",
                            "error": err_msg,
                        }
                        break
                    except (HealthApiError, DocumentTooLargeError) as exc:
                        err_msg = str(exc)
                        h_store.upsert_sync_state(
                            user_id,
                            spec.key,
                            {
                                "stream_key": spec.key,
                                "category": spec.category,
                                "last_attempt_at": started_iso,
                                "last_status": "error",
                                "last_error": err_msg,
                            },
                        )
                        stream_results[spec.key] = {
                            "status": "error",
                            "error": err_msg,
                        }
                        break

                if auth_aborted:
                    break

            # Recompute daily sleep totals from all stored sessions on touched dates.
            if touched_sleep_dates:
                _recompute_sleep_daily_totals(
                    h_store, user_id, touched_sleep_dates, now_iso=started_iso
                )
                touched_dates.update(touched_sleep_dates)

            # Evaluate deterministic rolling-baseline anomalies on touched dates.
            flagged_anomalies: list[dict[str, Any]] = []
            if touched_dates:
                min_target = date.fromisoformat(min(touched_dates))
                max_target = min(today_local, date.fromisoformat(max(touched_dates)))
            else:
                min_target = today_local
                max_target = today_local - timedelta(days=1)
            if touched_dates and min_target <= max_target:
                window_start = (
                    min_target - timedelta(days=cfg.baseline_days)
                ).isoformat()
                docs = h_store.get_daily_summaries(
                    user_id, window_start, max_target.isoformat()
                )
                docs_by_date = {str(d["date"]): d for d in docs if "date" in d}
                evaluation = evaluate_daily_anomalies(
                    docs_by_date,
                    target_dates=touched_dates,
                    today_str=today_local.isoformat(),
                    now_iso=started_iso,
                    baseline_days=cfg.baseline_days,
                    min_baseline_days=cfg.min_baseline_days,
                    z_notice=cfg.anomaly_z_notice,
                    z_notable=cfg.anomaly_z_notable,
                    rules=cfg.anomaly_rules,
                )
                if evaluation.flagged:
                    h_store.upsert_anomalies(user_id, evaluation.flagged)
                    flagged_anomalies = evaluation.flagged
                    for item in flagged_anomalies:
                        _log_structured(
                            logging.INFO,
                            "anomaly_detected",
                            alert_type="anomaly_detected",
                            date=item["date"],
                            metric=item["metric"],
                            severity=item["severity"],
                            direction=item["direction"],
                        )
                if evaluation.cleared_ids:
                    h_store.delete_anomalies(user_id, evaluation.cleared_ids)

            statuses = [r["status"] for r in stream_results.values()]
            ok_count = statuses.count("ok")
            err_count = statuses.count("error")
            scope_count = statuses.count("scope_missing")

            if auth_aborted:
                run_status = "auth_required"
                error_summary = auth_error_msg
                _log_structured(
                    logging.WARNING,
                    "sync_auth_required",
                    alert_type="auth_required",
                    run_id=run_id,
                    trigger=trigger,
                )
            elif err_count == len(statuses) and statuses:
                run_status = "error"
                error_summary = f"All {err_count} stream(s) failed."
            elif err_count > 0 or scope_count > 0:
                run_status = "partial"
                error_summary = (
                    f"{ok_count} ok, {scope_count} scope_missing, {err_count} error."
                )
            else:
                run_status = "success"
                error_summary = None

            finished_iso = format_rfc3339_utc(datetime.now(UTC))
            run_doc = {
                "run_id": run_id,
                "trigger": trigger,
                "started_at": started_iso,
                "finished_at": finished_iso,
                "status": run_status,
                "streams": stream_results,
                "records_upserted": total_upserted,
                "anomalies_flagged": len(flagged_anomalies),
                "error_summary": error_summary,
            }
            h_store.record_sync_run(user_id, run_doc)
            _log_structured(
                logging.INFO,
                "sync_completed",
                run_id=run_id,
                trigger=trigger,
                status=run_status,
                records_upserted=total_upserted,
                anomalies_flagged=len(flagged_anomalies),
            )

            result: dict[str, Any] = {
                "status": run_status,
                "run_id": run_id,
                "started_at": started_iso,
                "finished_at": finished_iso,
                "records_upserted": total_upserted,
                "anomalies_flagged": len(flagged_anomalies),
                "anomalies": flagged_anomalies,
                "streams": stream_results,
            }
            if error_summary:
                result["message"] = error_summary
            if run_status == "auth_required":
                result["reauth_command"] = REAUTH_COMMAND
            elif run_status == "error":
                result["error_code"] = "upstream_unavailable"
            return result
        except StoreUnavailableError as exc:
            return {
                "status": "error",
                "error_code": "firestore_unavailable",
                "run_id": run_id,
                "message": str(exc),
            }
        finally:
            h_store.release_sync_lock(user_id, run_id)
    finally:
        client.close()


def run_daemon(
    *,
    interval_minutes: int | None = None,
    skip_initial: bool = False,
    stop_event: threading.Event | None = None,
    max_runs: int | None = None,
    sync_fn: Callable[..., dict[str, Any]] = run_sync,
) -> int:
    """Run ``run_sync`` every ``interval_minutes`` until stopped by SIGINT/SIGTERM."""
    cfg = load_settings()
    interval = interval_minutes if interval_minutes is not None else cfg.sync_interval_minutes
    if interval < 1:
        raise ValueError("interval_minutes must be at least 1.")
    interval_seconds = interval * 60
    event = stop_event or threading.Event()

    installed_handlers = False
    prev_sigint = None
    prev_sigterm = None
    if stop_event is None and threading.current_thread() is threading.main_thread():
        def _handle_signal(signum: int, _frame: Any) -> None:
            logger.info("Received signal %d; stopping sync daemon.", signum)
            event.set()

        prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)
        installed_handlers = True

    runs = 0
    try:
        logger.info("Starting health sync daemon (interval=%d min).", interval)
        if skip_initial and event.wait(interval_seconds):
            return 0
        while not event.is_set():
            result = sync_fn(trigger="scheduled")
            runs += 1
            status = result.get("status")
            if status == "auth_required":
                logger.warning(
                    "Sync requires re-authentication. Run `%s`. "
                    "Will re-check on the next tick in %d minutes.",
                    REAUTH_COMMAND,
                    interval,
                )
            elif status == "error":
                logger.error("Sync failed: %s", result.get("message", "unknown error"))
            if max_runs is not None and runs >= max_runs:
                break
            event.wait(interval_seconds)
        return 0
    finally:
        if installed_handlers:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.sync",
        description="Google Health API v4 -> Firestore sync runner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    auth_p = sub.add_parser("auth", help="Run local loopback OAuth 2.0 consent flow.")
    auth_p.add_argument(
        "--port",
        type=int,
        default=0,
        help="Loopback port on 127.0.0.1 (0 picks a free ephemeral port).",
    )
    auth_p.add_argument(
        "--no-browser",
        action="store_true",
        help="Print the authorization URL without opening a browser.",
    )

    once_p = sub.add_parser("once", help="Run a single sync pass and exit.")
    once_p.add_argument(
        "--backfill-days",
        type=int,
        default=0,
        help="Override lookback window (1..90). 0 uses incremental (or 7 on first run).",
    )
    once_p.add_argument(
        "--category",
        action="append",
        choices=list(CATEGORIES),
        dest="categories",
        help="Restrict sync to one or more categories (repeatable).",
    )

    daemon_p = sub.add_parser("daemon", help="Sync repeatedly on a fixed interval.")
    daemon_p.add_argument(
        "--interval-minutes",
        type=int,
        default=None,
        help="Minutes between syncs (default: HEALTH_SYNC_INTERVAL_MINUTES or 30).",
    )
    daemon_p.add_argument(
        "--skip-initial",
        action="store_true",
        help="Wait one full interval before the first sync.",
    )

    sub.add_parser("status", help="Print secret-free token and sync status as JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    args = _build_arg_parser().parse_args(argv)

    if args.command == "auth":
        try:
            cfg = load_settings()
            store = get_token_store(cfg)
            token = run_local_oauth_flow(
                cfg, store, port=args.port, open_browser=not args.no_browser
            )
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "health_user_id_linked": bool(token.health_user_id),
                        "granted_scopes": list(token.scopes),
                        "has_refresh_token": bool(token.refresh_token),
                    },
                    indent=2,
                )
            )
            return 0
        except (AuthRequiredError, HealthApiError, ValueError) as exc:
            print(json.dumps({"status": "error", "message": str(exc)}), file=sys.stderr)
            return 1

    if args.command == "once":
        result = run_sync(
            trigger="manual",
            backfill_days=args.backfill_days,
            categories=args.categories,
        )
        print(json.dumps(result, indent=2))
        status = result.get("status")
        if status in ("success", "partial", "skipped_locked"):
            return 0
        if status == "auth_required":
            return 2
        return 1

    if args.command == "daemon":
        try:
            return run_daemon(
                interval_minutes=args.interval_minutes,
                skip_initial=args.skip_initial,
            )
        except ValueError as exc:
            print(json.dumps({"status": "error", "message": str(exc)}), file=sys.stderr)
            return 1

    if args.command == "status":
        from app.tools import get_sync_status

        try:
            status_doc = get_sync_status()
        except Exception as exc:
            cfg = load_settings()
            status_doc = {
                "status": "error",
                "message": f"Unable to load sync status ({type(exc).__name__}).",
                "token_status": get_token_health(get_token_store(cfg)),
            }
        print(json.dumps(status_doc, indent=2))
        return 0 if status_doc.get("status") != "error" else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
