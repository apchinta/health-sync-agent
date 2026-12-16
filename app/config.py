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

"""Configuration, OAuth scopes, Phase 1 stream registry, and anomaly rules."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# --- Google Health API v4 & OAuth 2.0 endpoints ---
HEALTH_API_BASE_URL = "https://health.googleapis.com/v4"
OAUTH_AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"  # noqa: S105
AUTH_ID = "google-health-auth"
REAUTH_COMMAND = "uv run python -m app.sync auth"

# Single source of truth for Phase 1 read-only scopes (never .writeonly).
SCOPE_ACTIVITY = (
    "https://www.googleapis.com/auth/googlehealth.activity_and_fitness.readonly"
)
SCOPE_METRICS = (
    "https://www.googleapis.com/auth/googlehealth."
    "health_metrics_and_measurements.readonly"
)
SCOPE_SLEEP = "https://www.googleapis.com/auth/googlehealth.sleep.readonly"

SCOPES: dict[str, str] = {
    SCOPE_ACTIVITY: "Google Health activity and fitness data (read-only)",
    SCOPE_METRICS: "Google Health metrics and measurements (read-only)",
    SCOPE_SLEEP: "Google Health sleep data (read-only)",
}

DEFAULT_DATA_SOURCE_FAMILY = "users/me/dataSourceFamilies/all-sources"
_DATA_SOURCE_FAMILY_RE = re.compile(
    r"^users/(?:me|[A-Za-z0-9_-]{1,128})/dataSourceFamilies/"
    r"(?:all-sources|google-wearables|google-sources|self-sources)$"
)
DEFAULT_TIMEZONE = "America/Los_Angeles"
DEFAULT_BACKFILL_DAYS = 7
MAX_BACKFILL_DAYS = 90
DEFAULT_SYNC_INTERVAL_MINUTES = 30
SYNC_LOCK_TTL_SECONDS = 600
MAX_DAILY_QUERY_DAYS = 90
MAX_INTRADAY_STATS_DAYS = 7
MAX_INTRADAY_SAMPLES_HOURS = 6
MAX_SLEEP_STAGES_DAYS = 7
DEFAULT_ANOMALY_LOOKBACK_DAYS = 14
DEFAULT_BASELINE_DAYS = 14
DEFAULT_MIN_BASELINE_DAYS = 5
MAX_FIRESTORE_DOC_BYTES = 900_000  # Safety margin below Firestore's 1 MiB limit.

# --- Conversation history compaction defaults ---
DEFAULT_COMPACTION_ENABLED = True
DEFAULT_COMPACTION_TOKEN_THRESHOLD = 32_000
DEFAULT_COMPACTION_EVENT_RETENTION_SIZE = 6
DEFAULT_COMPACTION_OVERLAP_SIZE = 2
DEFAULT_COMPACTION_PRUNE_TOOL_OUTPUTS = True
DEFAULT_COMPACTION_KEEP_RAW_TOOL_TURNS = 1
DEFAULT_COMPACTION_MAX_OLD_TOOL_CHARS = 4_000
DEFAULT_COMPACTION_TIMEOUT_MS = 60_000
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,200}$")
PLACEHOLDER_PROJECT_IDS = frozenset({"", "your-gcp-project-id"})
EMULATOR_DEFAULT_PROJECT = "demo-health-sync"

NON_MEDICAL_DISCLAIMER = (
    "Informational only: this compares your readings against your own recent "
    "baseline and is not medical advice or a diagnosis. Consult a healthcare "
    "professional for any health concerns."
)

Category = Literal["activity", "heart_rate", "sleep"]
CATEGORIES: tuple[Category, ...] = ("activity", "heart_rate", "sleep")

StreamKind = Literal[
    "daily_rollup",
    "daily_summary",
    "intraday_interval",
    "intraday_sample",
    "sleep_session",
    "respiratory_summary",
]


@dataclass(frozen=True)
class StreamSpec:
    """Definition of one Google Health API v4 sync stream."""

    key: str
    data_type: str
    category: Category
    kind: StreamKind
    scope: str
    payload_field: str
    filter_field: str | None = None
    page_size: int = 1440
    max_chunk_days: int = 14
    max_chunk_hours: int = 14 * 24
    overlap_hours: int = 6
    overlap_days: int = 2


# Verified against https://health.googleapis.com/$discovery/rest?version=v4
PHASE1_STREAMS: tuple[StreamSpec, ...] = (
    # --- Activity & steps ---
    StreamSpec(
        key="rollup__steps",
        data_type="steps",
        category="activity",
        kind="daily_rollup",
        scope=SCOPE_ACTIVITY,
        payload_field="steps",
        page_size=100,
        max_chunk_days=14,
        overlap_days=2,
    ),
    StreamSpec(
        key="intraday__steps",
        data_type="steps",
        category="activity",
        kind="intraday_interval",
        scope=SCOPE_ACTIVITY,
        payload_field="steps",
        filter_field="steps.interval.start_time",
        page_size=1440,
        max_chunk_hours=14 * 24,
        overlap_hours=6,
    ),
    StreamSpec(
        key="rollup__distance",
        data_type="distance",
        category="activity",
        kind="daily_rollup",
        scope=SCOPE_ACTIVITY,
        payload_field="distance",
        page_size=100,
        max_chunk_days=14,
        overlap_days=2,
    ),
    StreamSpec(
        key="intraday__distance",
        data_type="distance",
        category="activity",
        kind="intraday_interval",
        scope=SCOPE_ACTIVITY,
        payload_field="distance",
        filter_field="distance.interval.start_time",
        page_size=1440,
        max_chunk_hours=14 * 24,
        overlap_hours=6,
    ),
    StreamSpec(
        key="rollup__total-calories",
        data_type="total-calories",
        category="activity",
        kind="daily_rollup",
        scope=SCOPE_ACTIVITY,
        payload_field="totalCalories",
        page_size=100,
        max_chunk_days=14,
        overlap_days=2,
    ),
    StreamSpec(
        key="rollup__active-energy-burned",
        data_type="active-energy-burned",
        category="activity",
        kind="daily_rollup",
        scope=SCOPE_ACTIVITY,
        payload_field="activeEnergyBurned",
        page_size=100,
        max_chunk_days=14,
        overlap_days=2,
    ),
    StreamSpec(
        key="intraday__active-energy-burned",
        data_type="active-energy-burned",
        category="activity",
        kind="intraday_interval",
        scope=SCOPE_ACTIVITY,
        payload_field="activeEnergyBurned",
        filter_field="active_energy_burned.interval.start_time",
        page_size=1440,
        max_chunk_hours=14 * 24,
        overlap_hours=6,
    ),
    StreamSpec(
        key="rollup__active-minutes",
        data_type="active-minutes",
        category="activity",
        kind="daily_rollup",
        scope=SCOPE_ACTIVITY,
        payload_field="activeMinutes",
        page_size=100,
        max_chunk_days=14,
        overlap_days=2,
    ),
    StreamSpec(
        key="intraday__active-minutes",
        data_type="active-minutes",
        category="activity",
        kind="intraday_interval",
        scope=SCOPE_ACTIVITY,
        payload_field="activeMinutes",
        filter_field="active_minutes.interval.start_time",
        page_size=1440,
        max_chunk_hours=14 * 24,
        overlap_hours=6,
    ),
    StreamSpec(
        key="rollup__active-zone-minutes",
        data_type="active-zone-minutes",
        category="activity",
        kind="daily_rollup",
        scope=SCOPE_ACTIVITY,
        payload_field="activeZoneMinutes",
        page_size=100,
        max_chunk_days=14,
        overlap_days=2,
    ),
    StreamSpec(
        key="intraday__active-zone-minutes",
        data_type="active-zone-minutes",
        category="activity",
        kind="intraday_interval",
        scope=SCOPE_ACTIVITY,
        payload_field="activeZoneMinutes",
        filter_field="active_zone_minutes.interval.start_time",
        page_size=1440,
        max_chunk_hours=14 * 24,
        overlap_hours=6,
    ),
    # --- Heart rate & HRV ---
    StreamSpec(
        key="rollup__heart-rate",
        data_type="heart-rate",
        category="heart_rate",
        kind="daily_rollup",
        scope=SCOPE_METRICS,
        payload_field="heartRate",
        page_size=100,
        max_chunk_days=14,
        overlap_days=2,
    ),
    StreamSpec(
        key="intraday__heart-rate",
        data_type="heart-rate",
        category="heart_rate",
        kind="intraday_sample",
        scope=SCOPE_METRICS,
        payload_field="heartRate",
        filter_field="heart_rate.sample_time.physical_time",
        page_size=5000,
        max_chunk_hours=24,
        overlap_hours=6,
    ),
    StreamSpec(
        key="daily__daily-resting-heart-rate",
        data_type="daily-resting-heart-rate",
        category="heart_rate",
        kind="daily_summary",
        scope=SCOPE_METRICS,
        payload_field="dailyRestingHeartRate",
        filter_field="daily_resting_heart_rate.date",
        page_size=100,
        max_chunk_days=14,
        overlap_days=2,
    ),
    StreamSpec(
        key="intraday__heart-rate-variability",
        data_type="heart-rate-variability",
        category="heart_rate",
        kind="intraday_sample",
        scope=SCOPE_METRICS,
        payload_field="heartRateVariability",
        filter_field="heart_rate_variability.sample_time.physical_time",
        page_size=1440,
        max_chunk_hours=14 * 24,
        overlap_hours=6,
    ),
    StreamSpec(
        key="daily__daily-heart-rate-variability",
        data_type="daily-heart-rate-variability",
        category="heart_rate",
        kind="daily_summary",
        scope=SCOPE_METRICS,
        payload_field="dailyHeartRateVariability",
        filter_field="daily_heart_rate_variability.date",
        page_size=100,
        max_chunk_days=14,
        overlap_days=2,
    ),
    # --- Sleep & respiratory rate ---
    StreamSpec(
        key="session__sleep",
        data_type="sleep",
        category="sleep",
        kind="sleep_session",
        scope=SCOPE_SLEEP,
        payload_field="sleep",
        filter_field="sleep.interval.end_time",
        page_size=25,  # Google Health API v4 max pageSize for sleep.
        max_chunk_hours=14 * 24,
        overlap_hours=36,
    ),
    StreamSpec(
        key="summary__respiratory-rate-sleep-summary",
        data_type="respiratory-rate-sleep-summary",
        category="sleep",
        kind="respiratory_summary",
        scope=SCOPE_METRICS,
        payload_field="respiratoryRateSleepSummary",
        filter_field="respiratory_rate_sleep_summary.sample_time.physical_time",
        page_size=100,
        max_chunk_hours=14 * 24,
        overlap_hours=36,
    ),
    StreamSpec(
        key="daily__daily-respiratory-rate",
        data_type="daily-respiratory-rate",
        category="sleep",
        kind="daily_summary",
        scope=SCOPE_METRICS,
        payload_field="dailyRespiratoryRate",
        filter_field="daily_respiratory_rate.date",
        page_size=100,
        max_chunk_days=14,
        overlap_days=2,
    ),
)

ALLOWED_DATA_TYPES: frozenset[str] = frozenset(s.data_type for s in PHASE1_STREAMS)
INTRADAY_DATA_TYPES: frozenset[str] = frozenset(
    s.data_type
    for s in PHASE1_STREAMS
    if s.kind in ("intraday_interval", "intraday_sample")
)
ROLLUP_DATA_TYPES: frozenset[str] = frozenset(
    s.data_type for s in PHASE1_STREAMS if s.kind == "daily_rollup"
)
RECONCILE_DATA_TYPES: frozenset[str] = frozenset(
    s.data_type for s in PHASE1_STREAMS if s.kind != "daily_rollup"
)


@dataclass(frozen=True)
class AnomalyRule:
    """Non-clinical statistical jitter floor for rolling-baseline checks."""

    metric: str
    unit: str
    evaluate_today: bool
    min_abs_delta: float = 0.0
    min_rel_delta: float = 0.0


ANOMALY_METRICS: dict[str, AnomalyRule] = {
    "steps_count": AnomalyRule(
        metric="steps_count",
        unit="steps",
        evaluate_today=False,
        min_rel_delta=0.30,
    ),
    "total_calories_kcal": AnomalyRule(
        metric="total_calories_kcal",
        unit="kcal",
        evaluate_today=False,
        min_rel_delta=0.30,
    ),
    "resting_heart_rate_bpm": AnomalyRule(
        metric="resting_heart_rate_bpm",
        unit="bpm",
        evaluate_today=True,
        min_abs_delta=5.0,
    ),
    "hrv_avg_ms": AnomalyRule(
        metric="hrv_avg_ms",
        unit="ms",
        evaluate_today=True,
        min_abs_delta=10.0,
    ),
    "respiratory_rate_bpm": AnomalyRule(
        metric="respiratory_rate_bpm",
        unit="br/min",
        evaluate_today=True,
        min_abs_delta=2.0,
    ),
    "sleep_minutes_asleep": AnomalyRule(
        metric="sleep_minutes_asleep",
        unit="min",
        evaluate_today=True,
        min_abs_delta=60.0,
    ),
}

ANOMALY_SEVERITIES: tuple[str, ...] = ("notice", "notable")


def _default_token_path() -> Path:
    return Path.home() / ".config" / "health-sync-agent" / "token.json"


def _clean_project_id(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if cleaned in PLACEHOLDER_PROJECT_IDS:
        return None
    return cleaned


def _parse_int_env(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if not (minimum <= value <= maximum):
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value


def _parse_float_env(name: str, default: float, *, minimum: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("true", "1", "yes", "on"):
        return True
    if raw in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean (true/false), got {raw!r}")


def _parse_optional_int_env(
    name: str, default: int | None, *, minimum: int, maximum: int
) -> int | None:
    """Parse an integer env var where ``0`` disables the setting (returns ``None``)."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value == 0:
        return None
    if not (minimum <= value <= maximum):
        raise ValueError(
            f"{name} must be 0 (disabled) or between {minimum} and {maximum}, got {value}"
        )
    return value


@dataclass(frozen=True)
class CompactionSettings:
    """Validated settings for ADK session compaction and tool-output pruning."""

    enabled: bool = DEFAULT_COMPACTION_ENABLED
    token_threshold: int | None = DEFAULT_COMPACTION_TOKEN_THRESHOLD
    event_retention_size: int = DEFAULT_COMPACTION_EVENT_RETENTION_SIZE
    compaction_interval: int | None = None
    overlap_size: int = DEFAULT_COMPACTION_OVERLAP_SIZE
    summarizer_model: str | None = None
    prune_tool_outputs: bool = DEFAULT_COMPACTION_PRUNE_TOOL_OUTPUTS
    keep_raw_tool_turns: int = DEFAULT_COMPACTION_KEEP_RAW_TOOL_TURNS
    max_old_tool_chars: int = DEFAULT_COMPACTION_MAX_OLD_TOOL_CHARS
    timeout_ms: int = DEFAULT_COMPACTION_TIMEOUT_MS

    def __post_init__(self) -> None:
        if self.enabled and self.token_threshold is None and self.compaction_interval is None:
            raise ValueError(
                "At least one compaction trigger must be enabled "
                "(HEALTH_COMPACTION_TOKEN_THRESHOLD or HEALTH_COMPACTION_INTERVAL), "
                "or set HEALTH_COMPACTION_ENABLED=false."
            )
        if self.token_threshold is not None and self.token_threshold < 1:
            raise ValueError("token_threshold must be >= 1 when set.")
        if self.event_retention_size < 0:
            raise ValueError("event_retention_size must be >= 0.")
        if self.compaction_interval is not None and self.compaction_interval < 1:
            raise ValueError("compaction_interval must be >= 1 when set.")
        if self.overlap_size < 0:
            raise ValueError("overlap_size must be >= 0.")
        if self.keep_raw_tool_turns < 1:
            raise ValueError("keep_raw_tool_turns must be >= 1.")
        if self.max_old_tool_chars < 1:
            raise ValueError("max_old_tool_chars must be >= 1.")
        if self.timeout_ms < 1:
            raise ValueError("timeout_ms must be >= 1.")
        if self.summarizer_model is not None and not _MODEL_NAME_RE.fullmatch(
            self.summarizer_model
        ):
            raise ValueError(
                f"Invalid HEALTH_COMPACTION_SUMMARIZER_MODEL: {self.summarizer_model!r}"
            )


def load_compaction_settings() -> CompactionSettings:
    """Read and validate history compaction settings from the environment.

    Kept independent of ``load_settings()`` so importing ``app.agent`` reads only
    compaction variables and never performs network I/O or ADC lookups.
    """
    summarizer_model = (
        os.environ.get("HEALTH_COMPACTION_SUMMARIZER_MODEL", "").strip() or None
    )
    return CompactionSettings(
        enabled=_parse_bool_env(
            "HEALTH_COMPACTION_ENABLED", DEFAULT_COMPACTION_ENABLED
        ),
        token_threshold=_parse_optional_int_env(
            "HEALTH_COMPACTION_TOKEN_THRESHOLD",
            DEFAULT_COMPACTION_TOKEN_THRESHOLD,
            minimum=1,
            maximum=2_000_000,
        ),
        event_retention_size=_parse_int_env(
            "HEALTH_COMPACTION_EVENT_RETENTION_SIZE",
            DEFAULT_COMPACTION_EVENT_RETENTION_SIZE,
            minimum=0,
            maximum=200,
        ),
        compaction_interval=_parse_optional_int_env(
            "HEALTH_COMPACTION_INTERVAL",
            None,
            minimum=1,
            maximum=500,
        ),
        overlap_size=_parse_int_env(
            "HEALTH_COMPACTION_OVERLAP_SIZE",
            DEFAULT_COMPACTION_OVERLAP_SIZE,
            minimum=0,
            maximum=100,
        ),
        summarizer_model=summarizer_model,
        prune_tool_outputs=_parse_bool_env(
            "HEALTH_COMPACTION_PRUNE_TOOL_OUTPUTS",
            DEFAULT_COMPACTION_PRUNE_TOOL_OUTPUTS,
        ),
        keep_raw_tool_turns=_parse_int_env(
            "HEALTH_COMPACTION_KEEP_RAW_TOOL_TURNS",
            DEFAULT_COMPACTION_KEEP_RAW_TOOL_TURNS,
            minimum=1,
            maximum=50,
        ),
        max_old_tool_chars=_parse_int_env(
            "HEALTH_COMPACTION_MAX_OLD_TOOL_CHARS",
            DEFAULT_COMPACTION_MAX_OLD_TOOL_CHARS,
            minimum=500,
            maximum=200_000,
        ),
    )


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables (no secrets logged)."""

    firestore_project: str | None
    firestore_database: str
    firestore_emulator_host: str | None
    store_backend: Literal["firestore", "memory"]
    memory_fixture_path: Path | None
    token_backend: Literal["file", "memory"]
    token_path: Path
    oauth_client_secrets_file: Path | None
    oauth_client_id: str | None
    oauth_client_secret: str | None
    health_user_id: str | None
    data_source_family: str
    timezone_name: str
    default_backfill_days: int
    sync_interval_minutes: int
    baseline_days: int
    min_baseline_days: int
    anomaly_z_notice: float
    anomaly_z_notable: float
    anomaly_rules: dict[str, AnomalyRule]
    compaction: CompactionSettings = field(default_factory=CompactionSettings)

    def __repr__(self) -> str:
        return (
            f"Settings(firestore_project={self.firestore_project!r}, "
            f"firestore_database={self.firestore_database!r}, "
            f"store_backend={self.store_backend!r}, "
            f"token_backend={self.token_backend!r}, "
            f"timezone_name={self.timezone_name!r}, "
            f"oauth_client_configured={bool(self.oauth_client_secrets_file or self.oauth_client_id)})"
        )

    @property
    def timezone(self) -> ZoneInfo:
        return ZoneInfo(self.timezone_name)


def load_anomaly_rules() -> dict[str, AnomalyRule]:
    """Load anomaly rules with optional environment-variable overrides."""
    return {
        "steps_count": AnomalyRule(
            metric="steps_count",
            unit="steps",
            evaluate_today=False,
            min_rel_delta=_parse_float_env(
                "HEALTH_ANOMALY_STEPS_MIN_REL", 0.30, minimum=0.0
            ),
        ),
        "total_calories_kcal": AnomalyRule(
            metric="total_calories_kcal",
            unit="kcal",
            evaluate_today=False,
            min_rel_delta=_parse_float_env(
                "HEALTH_ANOMALY_CALORIES_MIN_REL", 0.30, minimum=0.0
            ),
        ),
        "resting_heart_rate_bpm": AnomalyRule(
            metric="resting_heart_rate_bpm",
            unit="bpm",
            evaluate_today=True,
            min_abs_delta=_parse_float_env(
                "HEALTH_ANOMALY_RHR_MIN_DELTA", 5.0, minimum=0.0
            ),
        ),
        "hrv_avg_ms": AnomalyRule(
            metric="hrv_avg_ms",
            unit="ms",
            evaluate_today=True,
            min_abs_delta=_parse_float_env(
                "HEALTH_ANOMALY_HRV_MIN_DELTA", 10.0, minimum=0.0
            ),
        ),
        "respiratory_rate_bpm": AnomalyRule(
            metric="respiratory_rate_bpm",
            unit="br/min",
            evaluate_today=True,
            min_abs_delta=_parse_float_env(
                "HEALTH_ANOMALY_RESP_MIN_DELTA", 2.0, minimum=0.0
            ),
        ),
        "sleep_minutes_asleep": AnomalyRule(
            metric="sleep_minutes_asleep",
            unit="min",
            evaluate_today=True,
            min_abs_delta=_parse_float_env(
                "HEALTH_ANOMALY_SLEEP_MIN_DELTA", 60.0, minimum=0.0
            ),
        ),
    }


def load_settings() -> Settings:
    """Read and validate settings from the current process environment.

    Never calls ``google.auth.default()`` or performs network I/O, so importing
    the package stays fast and never silently inherits an unrelated gcloud
    project.
    """
    emulator_host = os.environ.get("FIRESTORE_EMULATOR_HOST", "").strip() or None
    explicit_project = _clean_project_id(
        os.environ.get("HEALTH_FIRESTORE_PROJECT")
    ) or _clean_project_id(os.environ.get("GOOGLE_CLOUD_PROJECT"))
    if explicit_project is None and emulator_host is not None:
        explicit_project = EMULATOR_DEFAULT_PROJECT

    store_backend_raw = os.environ.get("HEALTH_STORE_BACKEND", "firestore").strip().lower()
    if store_backend_raw not in ("firestore", "memory"):
        raise ValueError(
            f"HEALTH_STORE_BACKEND must be 'firestore' or 'memory', got {store_backend_raw!r}"
        )
    store_backend: Literal["firestore", "memory"] = (
        "memory" if store_backend_raw == "memory" else "firestore"
    )

    fixture_raw = os.environ.get("HEALTH_MEMORY_FIXTURE", "").strip()
    memory_fixture_path = Path(fixture_raw).expanduser() if fixture_raw else None

    token_backend_raw = os.environ.get("HEALTH_TOKEN_BACKEND", "file").strip().lower()
    if token_backend_raw not in ("file", "memory"):
        raise ValueError(
            f"HEALTH_TOKEN_BACKEND must be 'file' or 'memory', got {token_backend_raw!r}"
        )
    token_backend: Literal["file", "memory"] = (
        "memory" if token_backend_raw == "memory" else "file"
    )

    token_path_raw = os.environ.get("HEALTH_TOKEN_PATH", "").strip()
    token_path = (
        Path(token_path_raw).expanduser() if token_path_raw else _default_token_path()
    )

    secrets_file_raw = os.environ.get("GOOGLE_HEALTH_CLIENT_SECRETS_FILE", "").strip()
    secrets_file = Path(secrets_file_raw).expanduser() if secrets_file_raw else None

    tz_name = os.environ.get("HEALTH_TIMEZONE", DEFAULT_TIMEZONE).strip() or DEFAULT_TIMEZONE
    try:
        ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown IANA timezone in HEALTH_TIMEZONE: {tz_name!r}") from exc

    data_source_family = (
        os.environ.get("HEALTH_DATA_SOURCE_FAMILY", DEFAULT_DATA_SOURCE_FAMILY).strip()
        or DEFAULT_DATA_SOURCE_FAMILY
    )
    if not _DATA_SOURCE_FAMILY_RE.fullmatch(data_source_family):
        raise ValueError(
            "HEALTH_DATA_SOURCE_FAMILY must match "
            "users/<me|id>/dataSourceFamilies/<all-sources|google-wearables|google-sources|self-sources>."
        )

    z_notice = _parse_float_env("HEALTH_ANOMALY_Z_NOTICE", 2.0, minimum=0.5)
    z_notable = _parse_float_env("HEALTH_ANOMALY_Z_NOTABLE", 3.0, minimum=z_notice)
    baseline_days = _parse_int_env(
        "HEALTH_ANOMALY_BASELINE_DAYS", DEFAULT_BASELINE_DAYS, minimum=2, maximum=90
    )
    min_baseline_days = _parse_int_env(
        "HEALTH_ANOMALY_MIN_BASELINE_DAYS",
        DEFAULT_MIN_BASELINE_DAYS,
        minimum=2,
        maximum=baseline_days,
    )

    return Settings(
        firestore_project=explicit_project,
        firestore_database=os.environ.get("FIRESTORE_DATABASE", "(default)").strip()
        or "(default)",
        firestore_emulator_host=emulator_host,
        store_backend=store_backend,
        memory_fixture_path=memory_fixture_path,
        token_backend=token_backend,
        token_path=token_path,
        oauth_client_secrets_file=secrets_file,
        oauth_client_id=os.environ.get("GOOGLE_HEALTH_OAUTH_CLIENT_ID", "").strip() or None,
        oauth_client_secret=os.environ.get("GOOGLE_HEALTH_OAUTH_CLIENT_SECRET", "").strip()
        or None,
        health_user_id=os.environ.get("HEALTH_USER_ID", "").strip() or None,
        data_source_family=data_source_family,
        timezone_name=tz_name,
        default_backfill_days=_parse_int_env(
            "HEALTH_DEFAULT_BACKFILL_DAYS",
            DEFAULT_BACKFILL_DAYS,
            minimum=1,
            maximum=MAX_BACKFILL_DAYS,
        ),
        sync_interval_minutes=_parse_int_env(
            "HEALTH_SYNC_INTERVAL_MINUTES",
            DEFAULT_SYNC_INTERVAL_MINUTES,
            minimum=5,
            maximum=1440,
        ),
        baseline_days=baseline_days,
        min_baseline_days=min_baseline_days,
        anomaly_z_notice=z_notice,
        anomaly_z_notable=z_notable,
        anomaly_rules=load_anomaly_rules(),
        compaction=load_compaction_settings(),
    )
