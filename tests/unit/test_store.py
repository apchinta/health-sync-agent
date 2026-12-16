from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from app.config import load_settings
from app.store import (
    DocumentTooLargeError,
    FirestoreHealthStore,
    InMemoryHealthStore,
    StoreConfigError,
    compute_daily_aggregates,
    merge_intraday_bucket,
    sanitize_doc_id,
)


# --- Minimal fake Firestore client matching google-cloud-firestore API ---


class _FakeFieldFilter:
    def __init__(self, field_path: str, op_string: str, value: Any) -> None:
        self.field_path = field_path
        self.op_string = op_string
        self.value = value


class _FakeSnap:
    def __init__(self, ref: _FakeDocRef, data: dict[str, Any] | None) -> None:
        self.reference = ref
        self.id = ref.id
        self._data = copy.deepcopy(data) if data is not None else None
        self.exists = data is not None

    def to_dict(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._data)


class _FakeDocRef:
    def __init__(self, db: dict[str, dict[str, Any]], path: str) -> None:
        self._db = db
        self.path = path
        self.id = path.rsplit("/", 1)[-1]

    def collection(self, name: str) -> _FakeColRef:
        return _FakeColRef(self._db, f"{self.path}/{name}")

    def get(self, transaction: Any = None) -> _FakeSnap:
        del transaction
        return _FakeSnap(self, self._db.get(self.path))

    def set(self, data: dict[str, Any], merge: bool = False) -> None:
        if merge and self.path in self._db:
            cur = copy.deepcopy(self._db[self.path])
            cur.update(copy.deepcopy(data))
            self._db[self.path] = cur
        else:
            self._db[self.path] = copy.deepcopy(data)

    def create(self, data: dict[str, Any]) -> None:
        if self.path in self._db:
            raise ValueError(f"Document already exists: {self.path}")
        self._db[self.path] = copy.deepcopy(data)

    def delete(self) -> None:
        self._db.pop(self.path, None)


class _FakeQuery:
    def __init__(
        self,
        db: dict[str, dict[str, Any]],
        prefix: str,
        filters: list[_FakeFieldFilter] | None = None,
        order: tuple[str, str] | None = None,
        limit_n: int | None = None,
    ) -> None:
        self._db = db
        self._prefix = prefix
        self._filters = list(filters or [])
        self._order = order
        self._limit = limit_n

    def where(self, *, filter: _FakeFieldFilter) -> _FakeQuery:
        return _FakeQuery(
            self._db, self._prefix, [*self._filters, filter], self._order, self._limit
        )

    def order_by(self, field: str, direction: str = "ASCENDING") -> _FakeQuery:
        return _FakeQuery(
            self._db, self._prefix, self._filters, (field, direction), self._limit
        )

    def limit(self, n: int) -> _FakeQuery:
        return _FakeQuery(self._db, self._prefix, self._filters, self._order, n)

    def stream(self) -> list[_FakeSnap]:
        depth = self._prefix.count("/") + 1
        snaps = []
        for path, data in self._db.items():
            if not path.startswith(self._prefix + "/") or path.count("/") != depth:
                continue
            ok = True
            for flt in self._filters:
                val = data.get(flt.field_path)
                if val is None:
                    ok = False
                elif flt.op_string == ">=" and not (val >= flt.value):
                    ok = False
                elif flt.op_string == "<=" and not (val <= flt.value):
                    ok = False
            if ok:
                snaps.append(_FakeSnap(_FakeDocRef(self._db, path), data))
        if self._order:
            field, direction = self._order
            snaps.sort(
                key=lambda s: (s.to_dict() or {}).get(field, ""),
                reverse=(direction == "DESCENDING"),
            )
        if self._limit is not None:
            snaps = snaps[: self._limit]
        return snaps


class _FakeColRef(_FakeQuery):
    def document(self, doc_id: str) -> _FakeDocRef:
        return _FakeDocRef(self._db, f"{self._prefix}/{doc_id}")


class _FakeBatch:
    def __init__(self, client: _FakeFirestoreClient) -> None:
        self._client = client
        self._ops: list[tuple] = []

    def set(self, ref: _FakeDocRef, data: dict[str, Any], merge: bool = False) -> None:
        self._ops.append(("set", ref, data, merge))

    def delete(self, ref: _FakeDocRef) -> None:
        self._ops.append(("delete", ref))

    def commit(self) -> None:
        for op in self._ops:
            if op[0] == "set":
                op[1].set(op[2], merge=op[3])
            else:
                self._client.deletes += 1
                op[1].delete()


class _FakeTransaction:
    def set(self, ref: _FakeDocRef, data: dict[str, Any]) -> None:
        ref.set(data)

    def delete(self, ref: _FakeDocRef) -> None:
        ref.delete()


class _FakeFirestoreClient:
    def __init__(self) -> None:
        self.db: dict[str, dict[str, Any]] = {}
        self.deletes = 0

    def collection(self, name: str) -> _FakeColRef:
        return _FakeColRef(self.db, name)

    def batch(self) -> _FakeBatch:
        return _FakeBatch(self)

    def transaction(self) -> _FakeTransaction:
        return _FakeTransaction()

    def get_all(self, refs: list[_FakeDocRef]) -> list[_FakeSnap]:
        return [r.get() for r in refs]


def _make_firestore_store() -> tuple[FirestoreHealthStore, _FakeFirestoreClient]:
    client = _FakeFirestoreClient()
    store = FirestoreHealthStore(
        client,
        transactional_fn=lambda fn: fn,
        field_filter_cls=_FakeFieldFilter,
        descending="DESCENDING",
    )
    return store, client


@pytest.fixture(params=["memory", "firestore"])
def store(request: pytest.FixtureRequest):
    if request.param == "memory":
        return InMemoryHealthStore()
    return _make_firestore_store()[0]


def test_sanitize_doc_id_blocks_traversal() -> None:
    assert sanitize_doc_id("sleep-123") == "sleep-123"
    for unsafe in ("..", ".", "a/b", "__name__", "x" * 250):
        cleaned = sanitize_doc_id(unsafe)
        assert "/" not in cleaned and cleaned not in (".", "..") and len(cleaned) == 24


def test_merge_intraday_bucket_idempotent_and_stats() -> None:
    b1 = merge_intraday_bucket(
        None,
        data_type="heart-rate",
        bucket_key="2026-12-14T14",
        new_samples={"2026-12-14T14:00:00Z": 60, "2026-12-14T14:10:00Z": 80},
        updated_at="2026-12-14T15:00:00Z",
    )
    b2 = merge_intraday_bucket(
        b1,
        data_type="heart-rate",
        bucket_key="2026-12-14T14",
        new_samples={"2026-12-14T14:10:00Z": 80, "2026-12-14T14:20:00Z": 70},
        updated_at="2026-12-14T15:30:00Z",
    )
    assert b2["count"] == 3
    assert b2["min"] == 60.0
    assert b2["max"] == 80.0
    assert b2["avg"] == 70.0
    assert b2["sum"] is None  # Rate metric should not be summed.

    steps = merge_intraday_bucket(
        None,
        data_type="steps",
        bucket_key="2026-12-14T14",
        new_samples={"2026-12-14T14:00:00Z": 120, "2026-12-14T14:01:00Z": 80},
        updated_at="2026-12-14T15:00:00Z",
    )
    assert steps["sum"] == 200.0

    am = merge_intraday_bucket(
        None,
        data_type="active-minutes",
        bucket_key="2026-12-14T14",
        new_samples={
            "2026-12-14T14:00:00Z": {"total": 10, "by_level": {"LIGHT": 6, "MODERATE": 4}},
            "2026-12-14T14:15:00Z": {"total": 5, "by_level": {"MODERATE": 5}},
        },
        updated_at="2026-12-14T15:00:00Z",
    )
    assert am["sum"] == 15.0
    assert am["by_level_sum"] == {"LIGHT": 6, "MODERATE": 9}

    azm = merge_intraday_bucket(
        None,
        data_type="active-zone-minutes",
        bucket_key="2026-12-14T14",
        new_samples={
            "2026-12-14T14:00:00Z|FAT_BURN": {"minutes": 1, "zone": "FAT_BURN"},
            "2026-12-14T14:00:00Z|CARDIO": {"minutes": 2, "zone": "CARDIO"},
        },
        updated_at="2026-12-14T15:00:00Z",
    )
    assert azm["sum"] == 3.0
    assert azm["by_zone_sum"] == {"FAT_BURN": 1, "CARDIO": 2}


def test_merge_intraday_bucket_enforces_size_limit() -> None:
    huge = {f"2026-12-14T14:00:00.{i:06d}Z": "x" * 100 for i in range(10_000)}
    with pytest.raises(DocumentTooLargeError):
        merge_intraday_bucket(
            None,
            data_type="heart-rate",
            bucket_key="2026-12-14T14",
            new_samples=huge,
            updated_at="2026-12-14T15:00:00Z",
        )

    mem = InMemoryHealthStore()
    with pytest.raises(DocumentTooLargeError):
        mem.upsert_sleep_sessions(
            "u1", [{"session_id": "big", "end_date": "2026-12-14", "stages": ["x" * 950_000]}]
        )


def test_compute_daily_aggregates_ignores_missing_days() -> None:
    days = [
        {"date": "2026-12-01", "steps_count": 6000, "distance_mm": 4_500_000, "resting_heart_rate_bpm": 60},
        {"date": "2026-12-03", "steps_count": 10000, "distance_mm": 7_500_000, "resting_heart_rate_bpm": 58},
    ]
    agg = compute_daily_aggregates(days, "2026-12-01", "2026-12-03")
    assert agg["days_requested"] == 3
    assert agg["days_present"] == 2
    assert agg["days_missing"] == ["2026-12-02"]
    assert agg["metrics"]["steps_count"]["sum"] == 16000.0
    assert agg["metrics"]["steps_count"]["avg"] == 8000.0
    assert agg["metrics"]["distance_km"]["sum"] == 12.0
    assert "sum" not in agg["metrics"]["resting_heart_rate_bpm"]


def test_store_lock_contention_owner_release_and_expiry(store) -> None:
    t0 = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    assert store.acquire_sync_lock("u1", "run-a", ttl_seconds=600, now=t0) is True
    assert store.acquire_sync_lock("u1", "run-b", ttl_seconds=600, now=t0 + timedelta(seconds=30)) is False
    # Non-owner cannot release.
    store.release_sync_lock("u1", "run-b")
    assert store.acquire_sync_lock("u1", "run-b", ttl_seconds=600, now=t0 + timedelta(seconds=60)) is False
    # Expired lock can be taken over.
    assert store.acquire_sync_lock("u1", "run-b", ttl_seconds=600, now=t0 + timedelta(seconds=601)) is True
    # Owner releases cleanly.
    store.release_sync_lock("u1", "run-b")
    assert store.acquire_sync_lock("u1", "run-c", ttl_seconds=600, now=t0 + timedelta(seconds=602)) is True


def test_store_crud_and_anomaly_filtering(store) -> None:
    store.upsert_daily_summaries("u1", {"2026-12-14": {"steps_count": 5000}})
    store.upsert_daily_summaries("u1", {"2026-12-14": {"resting_heart_rate_bpm": 59}})
    days = store.get_daily_summaries("u1", "2026-12-14", "2026-12-14")
    assert days[0]["steps_count"] == 5000
    assert days[0]["resting_heart_rate_bpm"] == 59

    store.upsert_intraday_buckets(
        "u1", "steps", {"2026-12-14T10": {"2026-12-14T10:00:00Z": 100}}, updated_at="t1"
    )
    store.upsert_intraday_buckets(
        "u1", "steps", {"2026-12-14T10": {"2026-12-14T10:05:00Z": 50}}, updated_at="t2"
    )
    buckets = store.get_intraday_buckets("u1", "steps", "2026-12-14T09", "2026-12-14T11")
    assert len(buckets) == 1 and buckets[0]["sum"] == 150.0

    store.upsert_anomalies(
        "u1",
        [
            {"id": "2026-12-14_steps_count", "date": "2026-12-14", "metric": "steps_count", "severity": "notice"},
            {"id": "2026-12-14_hrv_avg_ms", "date": "2026-12-14", "metric": "hrv_avg_ms", "severity": "notable"},
        ],
    )
    assert len(store.get_anomalies("u1", "2026-12-14", "2026-12-14", min_severity="notable")) == 1
    assert len(store.get_anomalies("u1", "2026-12-14", "2026-12-14", metric="steps_count")) == 1
    assert store.delete_anomalies("u1", ["2026-12-14_steps_count", "nonexistent"]) == 1
    assert len(store.get_anomalies("u1", "2026-12-14", "2026-12-14")) == 1

    store.record_sync_run("u1", {"run_id": "r1", "started_at": "2026-12-14T10:00:00Z", "status": "success"})
    store.record_sync_run("u1", {"run_id": "r2", "started_at": "2026-12-14T10:30:00Z", "status": "partial"})
    assert store.get_latest_sync_run("u1")["run_id"] == "r2"


def test_firestore_delete_anomalies_skips_missing_writes() -> None:
    fs_store, client = _make_firestore_store()
    assert fs_store.delete_anomalies("u1", ["missing-1", "missing-2"]) == 0
    assert client.deletes == 0


def test_firestore_from_settings_rejects_placeholder_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "your-gcp-project-id")
    monkeypatch.delenv("HEALTH_FIRESTORE_PROJECT", raising=False)
    monkeypatch.delenv("FIRESTORE_EMULATOR_HOST", raising=False)
    cfg = load_settings()
    assert cfg.firestore_project is None
    with pytest.raises(StoreConfigError, match="No Firestore project configured"):
        FirestoreHealthStore.from_settings(cfg)
