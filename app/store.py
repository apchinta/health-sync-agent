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

"""Firestore repository, idempotent bucket merging, and in-memory test store.

All records are scoped under ``users/{health_user_id}/``:
- ``daily_summaries/{YYYY-MM-DD}``
- ``intraday/{data_type}_{YYYY-MM-DDTHH}``
- ``sleep_sessions/{session_id}``
- ``respiratory_rate_summaries/{summary_id}``
- ``anomalies/{YYYY-MM-DD}_{metric}``
- ``sync_state/{stream_key}``
- ``sync_runs/{run_id}``
- ``meta/sync_lock``

``google.cloud.firestore`` is imported lazily inside ``FirestoreHealthStore`` so
unit tests and offline checks run without GCP credentials or SDK imports.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import re
import threading
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from app.auth import validate_user_id
from app.config import (
    ANOMALY_SEVERITIES,
    MAX_FIRESTORE_DOC_BYTES,
    MAX_INTRADAY_STATS_DAYS,
    SYNC_LOCK_TTL_SECONDS,
    Settings,
    load_settings,
)

logger = logging.getLogger(__name__)

_BATCH_LIMIT = 400  # Below Firestore's 500-operation batch limit.
_MAX_FIXTURE_BYTES = 10_000_000
_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,200}$")
_BUCKET_KEY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}$")
_ADDITIVE_INTRADAY_TYPES = frozenset(
    {
        "steps",
        "distance",
        "active-energy-burned",
        "active-minutes",
        "active-zone-minutes",
    }
)
_CUMULATIVE_DAILY_METRICS = (
    "steps_count",
    "distance_mm",
    "total_calories_kcal",
    "active_energy_kcal",
    "sleep_minutes_asleep",
    "sleep_minutes_awake",
    "sleep_minutes_in_period",
)
_RATE_DAILY_METRICS = (
    "heart_rate_min_bpm",
    "heart_rate_avg_bpm",
    "heart_rate_max_bpm",
    "resting_heart_rate_bpm",
    "hrv_avg_ms",
    "hrv_deep_sleep_rmssd_ms",
    "hrv_entropy",
    "non_rem_hr_bpm",
    "respiratory_rate_bpm",
)


class StoreError(RuntimeError):
    """Base error for health storage operations."""


class StoreConfigError(StoreError):
    """Raised when Firestore project/backend configuration is missing or invalid."""


class StoreUnavailableError(StoreError):
    """Raised when Firestore cannot be reached or its SDK is unavailable."""


class DocumentTooLargeError(StoreError):
    """Raised when a merged document exceeds ``MAX_FIRESTORE_DOC_BYTES``."""


def sanitize_doc_id(raw: str, *, fallback_seed: str | None = None) -> str:
    """Return a Firestore-safe single-segment document ID (no ``/`` or ``..``)."""
    candidate = (raw or "").strip()
    if (
        candidate
        and candidate not in (".", "..")
        and _DOC_ID_RE.fullmatch(candidate)
        and not (candidate.startswith("__") and candidate.endswith("__"))
    ):
        return candidate
    seed = fallback_seed or candidate
    if not seed:
        raise ValueError("Cannot derive document ID from empty input.")
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_utc(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _bucket_bounds(bucket_key: str) -> tuple[str, str, str]:
    if not _BUCKET_KEY_RE.fullmatch(bucket_key):
        raise ValueError(f"Invalid UTC hour bucket key: {bucket_key!r}")
    start_dt = datetime.strptime(bucket_key, "%Y-%m-%dT%H").replace(tzinfo=UTC)
    end_dt = start_dt + timedelta(hours=1)
    return _format_utc(start_dt), _format_utc(end_dt), start_dt.date().isoformat()


def iter_hour_bucket_keys(start_bucket: str, end_bucket_inclusive: str) -> list[str]:
    """Return sorted UTC hour keys ``YYYY-MM-DDTHH`` across an inclusive range."""
    if not _BUCKET_KEY_RE.fullmatch(start_bucket) or not _BUCKET_KEY_RE.fullmatch(
        end_bucket_inclusive
    ):
        raise ValueError("Bucket keys must match YYYY-MM-DDTHH.")
    start_dt = datetime.strptime(start_bucket, "%Y-%m-%dT%H").replace(tzinfo=UTC)
    end_dt = datetime.strptime(end_bucket_inclusive, "%Y-%m-%dT%H").replace(tzinfo=UTC)
    if end_dt < start_dt:
        return []
    max_hours = MAX_INTRADAY_STATS_DAYS * 24 + 2
    keys: list[str] = []
    cursor = start_dt
    while cursor <= end_dt:
        keys.append(cursor.strftime("%Y-%m-%dT%H"))
        if len(keys) > max_hours:
            raise ValueError(f"Intraday bucket range exceeds {max_hours} hours.")
        cursor += timedelta(hours=1)
    return keys


def _sample_numeric_value(data_type: str, sample: Any) -> float | None:
    if isinstance(sample, bool):
        return None
    if isinstance(sample, (int, float)):
        val = float(sample)
        return val if math.isfinite(val) else None
    if isinstance(sample, dict):
        if data_type == "heart-rate-variability":
            raw = sample.get("rmssd_ms")
        elif data_type == "active-minutes":
            raw = sample.get("total")
        elif data_type == "active-zone-minutes":
            raw = sample.get("minutes")
        else:
            raw = None
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            val = float(raw)
            return val if math.isfinite(val) else None
    return None


def merge_intraday_bucket(
    existing: dict[str, Any] | None,
    *,
    data_type: str,
    bucket_key: str,
    new_samples: dict[str, Any],
    updated_at: str,
) -> dict[str, Any]:
    """Merge ``new_samples`` into an hourly bucket doc and recompute summary stats."""
    bucket_start, bucket_end, day_str = _bucket_bounds(bucket_key)
    merged_samples: dict[str, Any] = {}
    if existing and isinstance(existing.get("samples"), dict):
        merged_samples.update(existing["samples"])
    merged_samples.update(new_samples)

    values: list[float] = []
    by_level_sum: dict[str, int] = {}
    by_zone_sum: dict[str, int] = {}

    for sample in merged_samples.values():
        num = _sample_numeric_value(data_type, sample)
        if num is not None:
            values.append(num)
        if data_type == "active-minutes" and isinstance(sample, dict):
            levels = sample.get("by_level")
            if isinstance(levels, dict):
                for level, mins in levels.items():
                    if isinstance(mins, int) and not isinstance(mins, bool):
                        by_level_sum[level] = by_level_sum.get(level, 0) + mins
        elif data_type == "active-zone-minutes" and isinstance(sample, dict):
            zone = sample.get("zone")
            mins = sample.get("minutes")
            if isinstance(zone, str) and isinstance(mins, int) and not isinstance(mins, bool):
                by_zone_sum[zone] = by_zone_sum.get(zone, 0) + mins

    count = len(values)
    is_additive = data_type in _ADDITIVE_INTRADAY_TYPES
    doc: dict[str, Any] = {
        "data_type": data_type,
        "bucket_key": bucket_key,
        "bucket_start": bucket_start,
        "bucket_end": bucket_end,
        "date": day_str,
        "count": count,
        "min": round(min(values), 2) if values else None,
        "max": round(max(values), 2) if values else None,
        "avg": round(sum(values) / count, 2) if values else None,
        "sum": round(sum(values), 2) if (values and is_additive) else None,
        "samples": merged_samples,
        "updated_at": updated_at,
    }
    if data_type == "active-minutes":
        doc["by_level_sum"] = by_level_sum
    elif data_type == "active-zone-minutes":
        doc["by_zone_sum"] = by_zone_sum

    _check_doc_size(doc, f"intraday/{data_type}_{bucket_key}")
    return doc


def _check_doc_size(doc: dict[str, Any], label: str) -> None:
    encoded_size = len(json.dumps(doc, separators=(",", ":")).encode("utf-8"))
    if encoded_size > MAX_FIRESTORE_DOC_BYTES:
        raise DocumentTooLargeError(
            f"Document {label} is {encoded_size} bytes, "
            f"exceeding the {MAX_FIRESTORE_DOC_BYTES}-byte safety limit."
        )


def compute_daily_aggregates(
    days: list[dict[str, Any]], start_date: str, end_date: str
) -> dict[str, Any]:
    """Compute deterministic totals, averages, min/max, and missing dates in Python."""
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    expected = [
        (start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)
    ]
    present_set = {d.get("date") for d in days if isinstance(d.get("date"), str)}
    missing = [d for d in expected if d not in present_set]

    metrics: dict[str, dict[str, Any]] = {}
    for metric in (*_CUMULATIVE_DAILY_METRICS, *_RATE_DAILY_METRICS):
        vals = [
            float(d[metric])
            for d in days
            if isinstance(d.get(metric), (int, float))
            and not isinstance(d.get(metric), bool)
            and math.isfinite(float(d[metric]))
        ]
        if not vals:
            continue
        entry: dict[str, Any] = {
            "days_with_data": len(vals),
            "avg": round(sum(vals) / len(vals), 2),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
        }
        if metric in _CUMULATIVE_DAILY_METRICS:
            entry["sum"] = round(sum(vals), 2)
        metrics[metric] = entry

    if "distance_mm" in metrics:
        dm = metrics["distance_mm"]
        metrics["distance_km"] = {
            "days_with_data": dm["days_with_data"],
            "sum": round(dm["sum"] / 1_000_000.0, 2),
            "avg": round(dm["avg"] / 1_000_000.0, 2),
            "min": round(dm["min"] / 1_000_000.0, 2),
            "max": round(dm["max"] / 1_000_000.0, 2),
        }

    return {
        "days_requested": len(expected),
        "days_present": len(present_set & set(expected)),
        "days_missing": missing,
        "metrics": metrics,
    }


def compute_sleep_totals(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute total and average sleep durations from stored session docs."""
    asleep_vals: list[int] = []
    awake_vals: list[int] = []
    period_vals: list[int] = []
    for session in sessions:
        summary = session.get("summary")
        if not isinstance(summary, dict):
            continue
        for key, bucket in (
            ("minutes_asleep", asleep_vals),
            ("minutes_awake", awake_vals),
            ("minutes_in_sleep_period", period_vals),
        ):
            val = summary.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                bucket.append(val)

    return {
        "session_count": len(sessions),
        "total_minutes_asleep": sum(asleep_vals) if asleep_vals else None,
        "avg_minutes_asleep": (
            round(sum(asleep_vals) / len(asleep_vals), 1) if asleep_vals else None
        ),
        "total_minutes_awake": sum(awake_vals) if awake_vals else None,
        "total_minutes_in_period": sum(period_vals) if period_vals else None,
    }


def _severity_rank(severity: str) -> int:
    try:
        return ANOMALY_SEVERITIES.index(severity)
    except ValueError:
        return -1


@runtime_checkable
class HealthStore(Protocol):
    """Persistence contract for synced Google Health data and sync metadata."""

    def acquire_sync_lock(
        self,
        user_id: str,
        run_id: str,
        *,
        ttl_seconds: int = SYNC_LOCK_TTL_SECONDS,
        now: datetime | None = None,
    ) -> bool: ...

    def release_sync_lock(self, user_id: str, run_id: str) -> None: ...

    def get_sync_states(self, user_id: str) -> dict[str, dict[str, Any]]: ...

    def upsert_sync_state(
        self, user_id: str, stream_key: str, state: dict[str, Any]
    ) -> None: ...

    def record_sync_run(self, user_id: str, run_doc: dict[str, Any]) -> None: ...

    def get_latest_sync_run(self, user_id: str) -> dict[str, Any] | None: ...

    def upsert_daily_summaries(
        self, user_id: str, updates_by_date: dict[str, dict[str, Any]]
    ) -> int: ...

    def get_daily_summaries(
        self, user_id: str, start_date: str, end_date: str
    ) -> list[dict[str, Any]]: ...

    def upsert_intraday_buckets(
        self,
        user_id: str,
        data_type: str,
        samples_by_bucket: dict[str, dict[str, Any]],
        *,
        updated_at: str,
    ) -> int: ...

    def get_intraday_buckets(
        self,
        user_id: str,
        data_type: str,
        start_bucket: str,
        end_bucket_inclusive: str,
    ) -> list[dict[str, Any]]: ...

    def upsert_sleep_sessions(
        self, user_id: str, sessions: list[dict[str, Any]]
    ) -> int: ...

    def get_sleep_sessions(
        self, user_id: str, start_date: str, end_date: str
    ) -> list[dict[str, Any]]: ...

    def upsert_respiratory_summaries(
        self, user_id: str, summaries: list[dict[str, Any]]
    ) -> int: ...

    def get_respiratory_summaries(
        self, user_id: str, start_date: str, end_date: str
    ) -> list[dict[str, Any]]: ...

    def upsert_anomalies(
        self, user_id: str, anomalies: list[dict[str, Any]]
    ) -> int: ...

    def delete_anomalies(self, user_id: str, doc_ids: list[str]) -> int: ...

    def get_anomalies(
        self,
        user_id: str,
        start_date: str,
        end_date: str,
        *,
        metric: str | None = None,
        min_severity: str = "notice",
    ) -> list[dict[str, Any]]: ...


def _wrap_firestore_error(exc: Exception, operation: str) -> StoreUnavailableError:
    logger.warning("Firestore %s failed (%s).", operation, type(exc).__name__)
    return StoreUnavailableError(
        f"Firestore is currently unavailable during {operation} ({type(exc).__name__})."
    )


class FirestoreHealthStore:
    """Cloud Firestore implementation of ``HealthStore``.

    Uses batched ``get_all`` for intraday hour buckets and single-field range
    queries on ``date`` / ``end_date`` so no custom composite indexes are
    needed for Phase 1.
    """

    def __init__(
        self,
        client: Any,
        *,
        transactional_fn: Callable[[Callable[..., Any]], Callable[..., Any]] | None = None,
        field_filter_cls: Any = None,
        descending: Any = None,
    ) -> None:
        self._client = client
        self._transactional_fn = transactional_fn
        self._field_filter_cls = field_filter_cls
        self._descending = descending

    @classmethod
    def from_settings(cls, settings: Settings) -> FirestoreHealthStore:
        if not settings.firestore_project:
            raise StoreConfigError(
                "No Firestore project configured. Set HEALTH_FIRESTORE_PROJECT "
                "(or GOOGLE_CLOUD_PROJECT) in .env to a dedicated GCP project, "
                "or set FIRESTORE_EMULATOR_HOST for local emulator use."
            )
        try:
            from google.cloud import firestore
            from google.cloud.firestore_v1.base_query import FieldFilter
        except ImportError as exc:
            raise StoreUnavailableError(
                "google-cloud-firestore is not installed in this environment. "
                "Run `uv sync` to install it."
            ) from exc

        try:
            if settings.firestore_emulator_host:
                from google.auth.credentials import AnonymousCredentials

                os.environ.setdefault(
                    "FIRESTORE_EMULATOR_HOST", settings.firestore_emulator_host
                )
                client = firestore.Client(
                    project=settings.firestore_project,
                    database=settings.firestore_database,
                    credentials=AnonymousCredentials(),
                )
            else:
                client = firestore.Client(
                    project=settings.firestore_project,
                    database=settings.firestore_database,
                )
        except Exception as exc:
            raise _wrap_firestore_error(exc, "client initialization") from exc

        return cls(
            client,
            transactional_fn=firestore.transactional,
            field_filter_cls=FieldFilter,
            descending=firestore.Query.DESCENDING,
        )

    def _user_ref(self, user_id: str) -> Any:
        uid = validate_user_id(user_id)
        return self._client.collection("users").document(uid)

    def _get_transactional(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        if self._transactional_fn is not None:
            return self._transactional_fn
        from google.cloud import firestore

        return firestore.transactional

    def _range_query(
        self, col_ref: Any, field_name: str, start_val: str, end_val: str
    ) -> list[dict[str, Any]]:
        if self._field_filter_cls is not None:
            ff = self._field_filter_cls
            query = col_ref.where(filter=ff(field_name, ">=", start_val)).where(
                filter=ff(field_name, "<=", end_val)
            )
        else:
            from google.cloud.firestore_v1.base_query import FieldFilter

            query = col_ref.where(
                filter=FieldFilter(field_name, ">=", start_val)
            ).where(filter=FieldFilter(field_name, "<=", end_val))
        docs = [snap.to_dict() for snap in query.stream() if snap.exists]
        return [d for d in docs if isinstance(d, dict)]

    def _commit_in_batches(self, ops: list[tuple[str, Any, dict[str, Any] | None, bool]]) -> None:
        for i in range(0, len(ops), _BATCH_LIMIT):
            batch = self._client.batch()
            for kind, ref, payload, merge in ops[i : i + _BATCH_LIMIT]:
                if kind == "set":
                    batch.set(ref, payload, merge=merge)
                elif kind == "delete":
                    batch.delete(ref)
            batch.commit()

    def acquire_sync_lock(
        self,
        user_id: str,
        run_id: str,
        *,
        ttl_seconds: int = SYNC_LOCK_TTL_SECONDS,
        now: datetime | None = None,
    ) -> bool:
        current = (now or datetime.now(UTC)).astimezone(UTC)
        expires = current + timedelta(seconds=ttl_seconds)
        lock_ref = self._user_ref(user_id).collection("meta").document("sync_lock")
        transactional = self._get_transactional()

        @transactional
        def _try_acquire(transaction: Any) -> bool:
            snap = lock_ref.get(transaction=transaction)
            if snap.exists:
                data = snap.to_dict() or {}
                existing_exp = _parse_utc(data.get("expires_at"))
                if (
                    existing_exp is not None
                    and existing_exp > current
                    and data.get("owner_run_id") != run_id
                ):
                    return False
            transaction.set(
                lock_ref,
                {
                    "owner_run_id": run_id,
                    "acquired_at": _format_utc(current),
                    "expires_at": _format_utc(expires),
                },
            )
            return True

        try:
            return bool(_try_acquire(self._client.transaction()))
        except Exception as exc:
            raise _wrap_firestore_error(exc, "acquire_sync_lock") from exc

    def release_sync_lock(self, user_id: str, run_id: str) -> None:
        lock_ref = self._user_ref(user_id).collection("meta").document("sync_lock")
        transactional = self._get_transactional()

        @transactional
        def _try_release(transaction: Any) -> None:
            snap = lock_ref.get(transaction=transaction)
            if snap.exists and (snap.to_dict() or {}).get("owner_run_id") == run_id:
                transaction.delete(lock_ref)

        try:
            _try_release(self._client.transaction())
        except Exception as exc:
            logger.warning("Failed to release sync lock (%s).", type(exc).__name__)

    def get_sync_states(self, user_id: str) -> dict[str, dict[str, Any]]:
        try:
            col = self._user_ref(user_id).collection("sync_state")
            out: dict[str, dict[str, Any]] = {}
            for snap in col.stream():
                if snap.exists:
                    data = snap.to_dict()
                    if isinstance(data, dict):
                        out[snap.id] = data
            return out
        except Exception as exc:
            raise _wrap_firestore_error(exc, "get_sync_states") from exc

    def upsert_sync_state(
        self, user_id: str, stream_key: str, state: dict[str, Any]
    ) -> None:
        doc_id = sanitize_doc_id(stream_key)
        _check_doc_size(state, f"sync_state/{doc_id}")
        try:
            ref = self._user_ref(user_id).collection("sync_state").document(doc_id)
            ref.set(state, merge=True)
        except Exception as exc:
            raise _wrap_firestore_error(exc, "upsert_sync_state") from exc

    def record_sync_run(self, user_id: str, run_doc: dict[str, Any]) -> None:
        doc_id = sanitize_doc_id(str(run_doc["run_id"]))
        _check_doc_size(run_doc, f"sync_runs/{doc_id}")
        try:
            ref = self._user_ref(user_id).collection("sync_runs").document(doc_id)
            ref.create(run_doc)
        except Exception as exc:
            raise _wrap_firestore_error(exc, "record_sync_run") from exc

    def get_latest_sync_run(self, user_id: str) -> dict[str, Any] | None:
        try:
            direction = self._descending
            if direction is None:
                from google.cloud import firestore

                direction = firestore.Query.DESCENDING
            col = self._user_ref(user_id).collection("sync_runs")
            snaps = list(col.order_by("started_at", direction=direction).limit(1).stream())
            if not snaps or not snaps[0].exists:
                return None
            return snaps[0].to_dict()
        except Exception as exc:
            raise _wrap_firestore_error(exc, "get_latest_sync_run") from exc

    def upsert_daily_summaries(
        self, user_id: str, updates_by_date: dict[str, dict[str, Any]]
    ) -> int:
        if not updates_by_date:
            return 0
        col = self._user_ref(user_id).collection("daily_summaries")
        ops = []
        for day_str, payload in sorted(updates_by_date.items()):
            doc = {**payload, "date": day_str}
            _check_doc_size(doc, f"daily_summaries/{day_str}")
            ops.append(("set", col.document(sanitize_doc_id(day_str)), doc, True))
        try:
            self._commit_in_batches(ops)
            return len(ops)
        except Exception as exc:
            raise _wrap_firestore_error(exc, "upsert_daily_summaries") from exc

    def get_daily_summaries(
        self, user_id: str, start_date: str, end_date: str
    ) -> list[dict[str, Any]]:
        try:
            col = self._user_ref(user_id).collection("daily_summaries")
            docs = self._range_query(col, "date", start_date, end_date)
            return sorted(docs, key=lambda d: str(d.get("date", "")))
        except Exception as exc:
            raise _wrap_firestore_error(exc, "get_daily_summaries") from exc

    def upsert_intraday_buckets(
        self,
        user_id: str,
        data_type: str,
        samples_by_bucket: dict[str, dict[str, Any]],
        *,
        updated_at: str,
    ) -> int:
        if not samples_by_bucket:
            return 0
        col = self._user_ref(user_id).collection("intraday")
        bucket_keys = sorted(samples_by_bucket.keys())
        refs = [col.document(sanitize_doc_id(f"{data_type}_{bk}")) for bk in bucket_keys]
        try:
            existing_by_id: dict[str, dict[str, Any]] = {}
            for snap in self._client.get_all(refs):
                if snap.exists:
                    data = snap.to_dict()
                    if isinstance(data, dict):
                        existing_by_id[snap.id] = data
        except Exception as exc:
            raise _wrap_firestore_error(exc, "read_intraday_buckets") from exc

        ops = []
        for bk, ref in zip(bucket_keys, refs, strict=True):
            doc_id = f"{data_type}_{bk}"
            merged = merge_intraday_bucket(
                existing_by_id.get(doc_id),
                data_type=data_type,
                bucket_key=bk,
                new_samples=samples_by_bucket[bk],
                updated_at=updated_at,
            )
            ops.append(("set", ref, merged, False))
        try:
            self._commit_in_batches(ops)
            return len(ops)
        except Exception as exc:
            raise _wrap_firestore_error(exc, "upsert_intraday_buckets") from exc

    def get_intraday_buckets(
        self,
        user_id: str,
        data_type: str,
        start_bucket: str,
        end_bucket_inclusive: str,
    ) -> list[dict[str, Any]]:
        keys = iter_hour_bucket_keys(start_bucket, end_bucket_inclusive)
        if not keys:
            return []
        col = self._user_ref(user_id).collection("intraday")
        refs = [col.document(sanitize_doc_id(f"{data_type}_{bk}")) for bk in keys]
        try:
            docs = [
                snap.to_dict()
                for snap in self._client.get_all(refs)
                if snap.exists and isinstance(snap.to_dict(), dict)
            ]
            return sorted(docs, key=lambda d: str(d.get("bucket_start", "")))
        except Exception as exc:
            raise _wrap_firestore_error(exc, "get_intraday_buckets") from exc

    def upsert_sleep_sessions(
        self, user_id: str, sessions: list[dict[str, Any]]
    ) -> int:
        if not sessions:
            return 0
        for s in sessions:
            _check_doc_size(s, f"sleep_sessions/{s.get('session_id', 'unknown')}")
        col = self._user_ref(user_id).collection("sleep_sessions")
        ops = [
            ("set", col.document(sanitize_doc_id(str(s["session_id"]))), s, False)
            for s in sessions
        ]
        try:
            self._commit_in_batches(ops)
            return len(ops)
        except Exception as exc:
            raise _wrap_firestore_error(exc, "upsert_sleep_sessions") from exc

    def get_sleep_sessions(
        self, user_id: str, start_date: str, end_date: str
    ) -> list[dict[str, Any]]:
        try:
            col = self._user_ref(user_id).collection("sleep_sessions")
            docs = self._range_query(col, "end_date", start_date, end_date)
            return sorted(docs, key=lambda d: str(d.get("end_time", "")))
        except Exception as exc:
            raise _wrap_firestore_error(exc, "get_sleep_sessions") from exc

    def upsert_respiratory_summaries(
        self, user_id: str, summaries: list[dict[str, Any]]
    ) -> int:
        if not summaries:
            return 0
        for s in summaries:
            _check_doc_size(
                s, f"respiratory_rate_summaries/{s.get('summary_id', 'unknown')}"
            )
        col = self._user_ref(user_id).collection("respiratory_rate_summaries")
        ops = [
            ("set", col.document(sanitize_doc_id(str(s["summary_id"]))), s, False)
            for s in summaries
        ]
        try:
            self._commit_in_batches(ops)
            return len(ops)
        except Exception as exc:
            raise _wrap_firestore_error(exc, "upsert_respiratory_summaries") from exc

    def get_respiratory_summaries(
        self, user_id: str, start_date: str, end_date: str
    ) -> list[dict[str, Any]]:
        try:
            col = self._user_ref(user_id).collection("respiratory_rate_summaries")
            docs = self._range_query(col, "date", start_date, end_date)
            return sorted(docs, key=lambda d: str(d.get("sample_time", "")))
        except Exception as exc:
            raise _wrap_firestore_error(exc, "get_respiratory_summaries") from exc

    def upsert_anomalies(
        self, user_id: str, anomalies: list[dict[str, Any]]
    ) -> int:
        if not anomalies:
            return 0
        for a in anomalies:
            _check_doc_size(a, f"anomalies/{a.get('id', 'unknown')}")
        col = self._user_ref(user_id).collection("anomalies")
        ops = [
            ("set", col.document(sanitize_doc_id(str(a["id"]))), a, False)
            for a in anomalies
        ]
        try:
            self._commit_in_batches(ops)
            return len(ops)
        except Exception as exc:
            raise _wrap_firestore_error(exc, "upsert_anomalies") from exc

    def delete_anomalies(self, user_id: str, doc_ids: list[str]) -> int:
        if not doc_ids:
            return 0
        col = self._user_ref(user_id).collection("anomalies")
        refs = [col.document(sanitize_doc_id(did)) for did in sorted(set(doc_ids))]
        try:
            existing_refs = [
                snap.reference for snap in self._client.get_all(refs) if snap.exists
            ]
            if not existing_refs:
                return 0
            ops = [("delete", ref, None, False) for ref in existing_refs]
            self._commit_in_batches(ops)
            return len(existing_refs)
        except Exception as exc:
            raise _wrap_firestore_error(exc, "delete_anomalies") from exc

    def get_anomalies(
        self,
        user_id: str,
        start_date: str,
        end_date: str,
        *,
        metric: str | None = None,
        min_severity: str = "notice",
    ) -> list[dict[str, Any]]:
        min_rank = _severity_rank(min_severity)
        try:
            col = self._user_ref(user_id).collection("anomalies")
            docs = self._range_query(col, "date", start_date, end_date)
        except Exception as exc:
            raise _wrap_firestore_error(exc, "get_anomalies") from exc
        filtered = [
            d
            for d in docs
            if (metric is None or d.get("metric") == metric)
            and _severity_rank(str(d.get("severity", ""))) >= min_rank
        ]
        return sorted(
            filtered, key=lambda d: (str(d.get("date", "")), str(d.get("metric", "")))
        )


class InMemoryHealthStore:
    """Thread-safe in-memory ``HealthStore`` for unit tests and explicit local evals.

    Never used as a silent fallback when Firestore fails; selected only when
    ``HEALTH_STORE_BACKEND=memory`` or injected via ``set_health_store``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._users: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}

    def _col(self, user_id: str, name: str) -> dict[str, dict[str, Any]]:
        uid = validate_user_id(user_id)
        return self._users.setdefault(uid, {}).setdefault(name, {})

    def load_fixture(self, path: Path) -> None:
        if path.is_symlink() or not path.is_file():
            raise StoreConfigError(f"Memory fixture file is not a regular file: {path}")
        if path.stat().st_size > _MAX_FIXTURE_BYTES:
            raise StoreConfigError("Memory fixture file exceeds 10 MB limit.")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise StoreConfigError("Memory fixture must be a JSON object.")
        uid = validate_user_id(str(payload.get("user_id", "")))
        with self._lock:
            for col_name in (
                "daily_summaries",
                "intraday",
                "sleep_sessions",
                "respiratory_rate_summaries",
                "anomalies",
                "sync_state",
                "sync_runs",
            ):
                entries = payload.get(col_name) or {}
                if isinstance(entries, dict):
                    col = self._col(uid, col_name)
                    for doc_id, doc in entries.items():
                        if isinstance(doc, dict):
                            col[sanitize_doc_id(str(doc_id))] = copy.deepcopy(doc)

    def acquire_sync_lock(
        self,
        user_id: str,
        run_id: str,
        *,
        ttl_seconds: int = SYNC_LOCK_TTL_SECONDS,
        now: datetime | None = None,
    ) -> bool:
        current = (now or datetime.now(UTC)).astimezone(UTC)
        expires = current + timedelta(seconds=ttl_seconds)
        with self._lock:
            meta = self._col(user_id, "meta")
            existing = meta.get("sync_lock")
            if existing:
                exp = _parse_utc(existing.get("expires_at"))
                if exp is not None and exp > current and existing.get("owner_run_id") != run_id:
                    return False
            meta["sync_lock"] = {
                "owner_run_id": run_id,
                "acquired_at": _format_utc(current),
                "expires_at": _format_utc(expires),
            }
            return True

    def release_sync_lock(self, user_id: str, run_id: str) -> None:
        with self._lock:
            meta = self._col(user_id, "meta")
            existing = meta.get("sync_lock")
            if existing and existing.get("owner_run_id") == run_id:
                meta.pop("sync_lock", None)

    def get_sync_states(self, user_id: str) -> dict[str, dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._col(user_id, "sync_state"))

    def upsert_sync_state(
        self, user_id: str, stream_key: str, state: dict[str, Any]
    ) -> None:
        doc_id = sanitize_doc_id(stream_key)
        with self._lock:
            col = self._col(user_id, "sync_state")
            col[doc_id] = _deep_merge(col.get(doc_id, {}), state)

    def record_sync_run(self, user_id: str, run_doc: dict[str, Any]) -> None:
        doc_id = sanitize_doc_id(str(run_doc["run_id"]))
        with self._lock:
            self._col(user_id, "sync_runs")[doc_id] = copy.deepcopy(run_doc)

    def get_latest_sync_run(self, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            runs = list(self._col(user_id, "sync_runs").values())
            if not runs:
                return None
            latest = max(runs, key=lambda r: str(r.get("started_at", "")))
            return copy.deepcopy(latest)

    def upsert_daily_summaries(
        self, user_id: str, updates_by_date: dict[str, dict[str, Any]]
    ) -> int:
        with self._lock:
            col = self._col(user_id, "daily_summaries")
            for day_str, payload in updates_by_date.items():
                doc_id = sanitize_doc_id(day_str)
                col[doc_id] = _deep_merge(
                    col.get(doc_id, {}), {**payload, "date": day_str}
                )
            return len(updates_by_date)

    def get_daily_summaries(
        self, user_id: str, start_date: str, end_date: str
    ) -> list[dict[str, Any]]:
        with self._lock:
            docs = [
                copy.deepcopy(d)
                for d in self._col(user_id, "daily_summaries").values()
                if start_date <= str(d.get("date", "")) <= end_date
            ]
            return sorted(docs, key=lambda d: str(d.get("date", "")))

    def upsert_intraday_buckets(
        self,
        user_id: str,
        data_type: str,
        samples_by_bucket: dict[str, dict[str, Any]],
        *,
        updated_at: str,
    ) -> int:
        with self._lock:
            col = self._col(user_id, "intraday")
            for bk, samples in sorted(samples_by_bucket.items()):
                doc_id = sanitize_doc_id(f"{data_type}_{bk}")
                col[doc_id] = merge_intraday_bucket(
                    col.get(doc_id),
                    data_type=data_type,
                    bucket_key=bk,
                    new_samples=samples,
                    updated_at=updated_at,
                )
            return len(samples_by_bucket)

    def get_intraday_buckets(
        self,
        user_id: str,
        data_type: str,
        start_bucket: str,
        end_bucket_inclusive: str,
    ) -> list[dict[str, Any]]:
        keys = iter_hour_bucket_keys(start_bucket, end_bucket_inclusive)
        with self._lock:
            col = self._col(user_id, "intraday")
            docs = [
                copy.deepcopy(col[f"{data_type}_{bk}"])
                for bk in keys
                if f"{data_type}_{bk}" in col
            ]
            return sorted(docs, key=lambda d: str(d.get("bucket_start", "")))

    def upsert_sleep_sessions(
        self, user_id: str, sessions: list[dict[str, Any]]
    ) -> int:
        with self._lock:
            col = self._col(user_id, "sleep_sessions")
            for session in sessions:
                _check_doc_size(
                    session, f"sleep_sessions/{session.get('session_id', 'unknown')}"
                )
                doc_id = sanitize_doc_id(str(session["session_id"]))
                col[doc_id] = copy.deepcopy(session)
            return len(sessions)

    def get_sleep_sessions(
        self, user_id: str, start_date: str, end_date: str
    ) -> list[dict[str, Any]]:
        with self._lock:
            docs = [
                copy.deepcopy(d)
                for d in self._col(user_id, "sleep_sessions").values()
                if start_date <= str(d.get("end_date", "")) <= end_date
            ]
            return sorted(docs, key=lambda d: str(d.get("end_time", "")))

    def upsert_respiratory_summaries(
        self, user_id: str, summaries: list[dict[str, Any]]
    ) -> int:
        with self._lock:
            col = self._col(user_id, "respiratory_rate_summaries")
            for summary in summaries:
                doc_id = sanitize_doc_id(str(summary["summary_id"]))
                col[doc_id] = copy.deepcopy(summary)
            return len(summaries)

    def get_respiratory_summaries(
        self, user_id: str, start_date: str, end_date: str
    ) -> list[dict[str, Any]]:
        with self._lock:
            docs = [
                copy.deepcopy(d)
                for d in self._col(user_id, "respiratory_rate_summaries").values()
                if start_date <= str(d.get("date", "")) <= end_date
            ]
            return sorted(docs, key=lambda d: str(d.get("sample_time", "")))

    def upsert_anomalies(
        self, user_id: str, anomalies: list[dict[str, Any]]
    ) -> int:
        with self._lock:
            col = self._col(user_id, "anomalies")
            for anomaly in anomalies:
                doc_id = sanitize_doc_id(str(anomaly["id"]))
                col[doc_id] = copy.deepcopy(anomaly)
            return len(anomalies)

    def delete_anomalies(self, user_id: str, doc_ids: list[str]) -> int:
        removed = 0
        with self._lock:
            col = self._col(user_id, "anomalies")
            for did in set(doc_ids):
                if col.pop(sanitize_doc_id(did), None) is not None:
                    removed += 1
        return removed

    def get_anomalies(
        self,
        user_id: str,
        start_date: str,
        end_date: str,
        *,
        metric: str | None = None,
        min_severity: str = "notice",
    ) -> list[dict[str, Any]]:
        min_rank = _severity_rank(min_severity)
        with self._lock:
            docs = [
                copy.deepcopy(d)
                for d in self._col(user_id, "anomalies").values()
                if start_date <= str(d.get("date", "")) <= end_date
                and (metric is None or d.get("metric") == metric)
                and _severity_rank(str(d.get("severity", ""))) >= min_rank
            ]
            return sorted(
                docs, key=lambda d: (str(d.get("date", "")), str(d.get("metric", "")))
            )


_HEALTH_STORE: HealthStore | None = None


def get_health_store(settings: Settings | None = None) -> HealthStore:
    """Return the active ``HealthStore`` (env-selected, overridable in tests)."""
    global _HEALTH_STORE
    if _HEALTH_STORE is not None:
        return _HEALTH_STORE
    cfg = settings or load_settings()
    if cfg.store_backend == "memory":
        mem = InMemoryHealthStore()
        if cfg.memory_fixture_path is not None:
            mem.load_fixture(cfg.memory_fixture_path)
        _HEALTH_STORE = mem
    else:
        _HEALTH_STORE = FirestoreHealthStore.from_settings(cfg)
    return _HEALTH_STORE


def set_health_store(store: HealthStore | None) -> None:
    global _HEALTH_STORE
    _HEALTH_STORE = store


def reset_health_store() -> None:
    global _HEALTH_STORE
    _HEALTH_STORE = None
