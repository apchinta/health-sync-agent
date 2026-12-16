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

"""Seed the local Firestore emulator with synthetic sample health data.

Refuses to run unless ``FIRESTORE_EMULATOR_HOST`` is set, preventing accidental
writes to a live Firestore database.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from app.config import load_settings
from app.store import FirestoreHealthStore

DEFAULT_FIXTURE = (
    Path(__file__).resolve().parent.parent
    / "tests"
    / "eval"
    / "fixtures"
    / "sample_health_data.json"
)


def main() -> int:
    load_dotenv()
    emulator_host = os.environ.get("FIRESTORE_EMULATOR_HOST", "").strip()
    if not emulator_host:
        print(
            "Refusing to seed: FIRESTORE_EMULATOR_HOST is not set. "
            "Start the Firestore emulator on 127.0.0.1 and set FIRESTORE_EMULATOR_HOST.",
            file=sys.stderr,
        )
        return 1

    fixture_path = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else DEFAULT_FIXTURE
    if fixture_path.is_symlink() or not fixture_path.is_file():
        print(f"Refusing to seed: fixture is not a regular file: {fixture_path}", file=sys.stderr)
        return 1
    if fixture_path.stat().st_size > 10_000_000:
        print("Refusing to seed: fixture exceeds 10 MB limit.", file=sys.stderr)
        return 1
    payload = json.loads(fixture_path.resolve().read_text(encoding="utf-8"))
    user_id = str(payload["user_id"])

    cfg = load_settings()
    store = FirestoreHealthStore.from_settings(cfg)

    daily = payload.get("daily_summaries") or {}
    if daily:
        store.upsert_daily_summaries(user_id, daily)

    for bucket in (payload.get("intraday") or {}).values():
        store.upsert_intraday_buckets(
            user_id,
            bucket["data_type"],
            {bucket["bucket_key"]: bucket.get("samples") or {}},
            updated_at=bucket.get("updated_at", "2026-12-15T20:00:00Z"),
        )

    sessions = list((payload.get("sleep_sessions") or {}).values())
    if sessions:
        store.upsert_sleep_sessions(user_id, sessions)

    resp = list((payload.get("respiratory_rate_summaries") or {}).values())
    if resp:
        store.upsert_respiratory_summaries(user_id, resp)

    anomalies = list((payload.get("anomalies") or {}).values())
    if anomalies:
        store.upsert_anomalies(user_id, anomalies)

    for key, state in (payload.get("sync_state") or {}).items():
        store.upsert_sync_state(user_id, key, state)

    for run_doc in (payload.get("sync_runs") or {}).values():
        store.record_sync_run(user_id, run_doc)

    print(
        f"Seeded Firestore emulator ({emulator_host}, project={cfg.firestore_project}) "
        f"for user_id={user_id}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
