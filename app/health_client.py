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

"""Read-only REST client for the Google Health API v4 (``health.googleapis.com``).

Only exposes ``get_identity``, ``reconcile_data_points``, and ``daily_roll_up``.
Never implements ``create``, ``patch``, or ``batchDelete``.
"""

from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx

from app.config import (
    DEFAULT_DATA_SOURCE_FAMILY,
    HEALTH_API_BASE_URL,
    RECONCILE_DATA_TYPES,
    ROLLUP_DATA_TYPES,
)

logger = logging.getLogger(__name__)

_FILTER_FIELD_RE = re.compile(r"^[a-z0-9_]+(?:\.[a-z0-9_]+)+$")
_RETRYABLE_STATUS_CODES = frozenset({429, 503, 504})
_MAX_RETRY_AFTER_SECONDS = 60.0
_MAX_ERROR_MSG_LEN = 300


class HealthApiError(RuntimeError):
    """Base error for Google Health API v4 failures (never includes tokens)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str = "api_error",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


class HealthAuthError(HealthApiError):
    """HTTP 401 — access token expired or invalid."""


class HealthScopeError(HealthApiError):
    """HTTP 403 — missing OAuth scope (partial consent) or permission denied."""


class HealthRateLimitError(HealthApiError):
    """HTTP 429 — rate limit exhausted after retries."""


class HealthUnavailableError(HealthApiError):
    """HTTP 5xx or transport failure after retries."""


class HealthBadRequestError(HealthApiError):
    """HTTP 400/404 or other non-retryable client error."""


def format_rfc3339_utc(dt: datetime) -> str:
    """Format a timezone-aware datetime as an RFC-3339 UTC string ending in ``Z``."""
    if dt.tzinfo is None:
        raise ValueError("Datetime must be timezone-aware.")
    utc_dt = dt.astimezone(UTC)
    if utc_dt.microsecond:
        return utc_dt.isoformat().replace("+00:00", "Z")
    return utc_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_rfc3339(value: str) -> datetime:
    """Parse a strict RFC-3339 timestamp with explicit timezone into UTC."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Timestamp must be a non-empty RFC-3339 string.")
    text = value.strip()
    if "T" not in text and "t" not in text:
        raise ValueError(f"Timestamp must include a time component (RFC-3339): {value!r}")
    normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError(
            f"Timestamp must include a timezone offset or 'Z': {value!r}"
        )
    return parsed.astimezone(UTC)


def _validate_filter_field(filter_field: str) -> str:
    if not _FILTER_FIELD_RE.fullmatch(filter_field):
        raise ValueError(f"Invalid AIP-160 filter field: {filter_field!r}")
    return filter_field


def build_time_filter(filter_field: str, start: datetime, end: datetime) -> str:
    """Build a half-open ``[start, end)`` AIP-160 physical-time filter."""
    field = _validate_filter_field(filter_field)
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("Filter start and end datetimes must be timezone-aware.")
    if end <= start:
        raise ValueError("Filter end time must be strictly greater than start time.")
    start_s = format_rfc3339_utc(start)
    end_s = format_rfc3339_utc(end)
    return f'{field} >= "{start_s}" AND {field} < "{end_s}"'


def build_date_filter(
    filter_field: str, start_date: date, end_date_exclusive: date
) -> str:
    """Build a half-open ``[start_date, end_date_exclusive)`` AIP-160 date filter."""
    field = _validate_filter_field(filter_field)
    if end_date_exclusive <= start_date:
        raise ValueError("Filter end date must be strictly greater than start date.")
    return (
        f'{field} >= "{start_date.isoformat()}" '
        f'AND {field} < "{end_date_exclusive.isoformat()}"'
    )


def build_civil_time_interval(
    start_date: date, end_date_exclusive: date
) -> dict[str, Any]:
    """Build a ``CivilTimeInterval`` request object for ``dailyRollUp``."""
    if end_date_exclusive <= start_date:
        raise ValueError("CivilTimeInterval end date must be after start date.")
    return {
        "start": {
            "date": {
                "year": start_date.year,
                "month": start_date.month,
                "day": start_date.day,
            }
        },
        "end": {
            "date": {
                "year": end_date_exclusive.year,
                "month": end_date_exclusive.month,
                "day": end_date_exclusive.day,
            }
        },
    }


def chunk_datetime_range(
    start: datetime, end: datetime, max_hours: int
) -> list[tuple[datetime, datetime]]:
    """Split ``[start, end)`` into contiguous chunks of at most ``max_hours``."""
    if max_hours <= 0:
        raise ValueError("max_hours must be positive.")
    if end <= start:
        return []
    step = timedelta(hours=max_hours)
    chunks: list[tuple[datetime, datetime]] = []
    cursor = start
    while cursor < end:
        nxt = min(cursor + step, end)
        chunks.append((cursor, nxt))
        cursor = nxt
    return chunks


def chunk_date_range(
    start_date: date, end_date_exclusive: date, max_days: int
) -> list[tuple[date, date]]:
    """Split ``[start_date, end_date_exclusive)`` into chunks of at most ``max_days``."""
    if max_days <= 0:
        raise ValueError("max_days must be positive.")
    if end_date_exclusive <= start_date:
        return []
    step = timedelta(days=max_days)
    chunks: list[tuple[date, date]] = []
    cursor = start_date
    while cursor < end_date_exclusive:
        nxt = min(cursor + step, end_date_exclusive)
        chunks.append((cursor, nxt))
        cursor = nxt
    return chunks


def _extract_error_detail(response: httpx.Response) -> tuple[str, str]:
    """Extract sanitized ``(status, message)`` from a Google API JSON error body."""
    status = f"HTTP_{response.status_code}"
    message = f"Google Health API returned HTTP {response.status_code}."
    try:
        payload = response.json()
    except ValueError:
        return status, message
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            raw_status = err.get("status")
            raw_msg = err.get("message")
            if isinstance(raw_status, str) and raw_status:
                status = raw_status[:64]
            if isinstance(raw_msg, str) and raw_msg:
                cleaned = " ".join(raw_msg.split())
                message = cleaned[:_MAX_ERROR_MSG_LEN]
    return status, message


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
    except ValueError:
        return None
    if seconds < 0:
        return None
    return min(seconds, _MAX_RETRY_AFTER_SECONDS)


class HealthApiClient:
    """Synchronous, read-only client for Google Health API v4."""

    def __init__(
        self,
        *,
        access_token: str,
        base_url: str = HEALTH_API_BASE_URL,
        http_client: httpx.Client | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 4,
        base_delay_seconds: float = 1.0,
        max_delay_seconds: float = 30.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if not base_url.startswith("https://"):
            raise ValueError("Google Health API base_url must use HTTPS.")
        if not access_token:
            raise ValueError("access_token must be non-empty.")
        self._access_token = access_token
        self._base_url = base_url.rstrip("/")
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout_seconds)
        self._max_retries = max(0, max_retries)
        self._base_delay = base_delay_seconds
        self._max_delay = max_delay_seconds
        self._sleep = sleep_fn
        self._jitter = jitter_fn

    def __enter__(self) -> HealthApiClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def set_access_token(self, access_token: str) -> None:
        if not access_token:
            raise ValueError("access_token must be non-empty.")
        self._access_token = access_token

    def _compute_delay(self, attempt: int, retry_after: float | None = None) -> float:
        if retry_after is not None:
            return retry_after
        cap = min(self._max_delay, self._base_delay * (2**attempt))
        return self._jitter(0.0, cap)

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if method not in ("GET", "POST"):
            raise ValueError(f"Disallowed HTTP method: {method}")
        url = f"{self._base_url}/{path.lstrip('/')}"
        headers = {
            "Authorization": f"Bearer {self._access_token}",
            "Accept": "application/json",
        }
        if json_body is not None:
            headers["Content-Type"] = "application/json"

        last_transport_err: str | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.request(
                    method,
                    url,
                    headers=headers,
                    params=params,
                    json=json_body,
                )
            except httpx.TransportError as exc:
                last_transport_err = type(exc).__name__
                if attempt < self._max_retries:
                    delay = self._compute_delay(attempt)
                    logger.warning(
                        "Health API transport error (%s) on %s; retrying in %.2fs",
                        last_transport_err,
                        path,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise HealthUnavailableError(
                    f"Google Health API unreachable after retries ({last_transport_err}).",
                    error_code="transport_error",
                ) from exc

            code = response.status_code
            if 200 <= code < 300:
                try:
                    data = response.json()
                except ValueError as exc:
                    raise HealthUnavailableError(
                        "Google Health API returned invalid JSON.",
                        status_code=code,
                        error_code="invalid_json",
                    ) from exc
                if not isinstance(data, dict):
                    raise HealthUnavailableError(
                        "Google Health API returned an unexpected JSON shape.",
                        status_code=code,
                        error_code="invalid_json",
                    )
                return data

            if code in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                delay = self._compute_delay(attempt, retry_after)
                logger.warning(
                    "Health API HTTP %d on %s; retrying in %.2fs (attempt %d/%d)",
                    code,
                    path,
                    delay,
                    attempt + 1,
                    self._max_retries,
                )
                self._sleep(delay)
                continue

            err_status, err_msg = _extract_error_detail(response)
            if code == 401:
                raise HealthAuthError(err_msg, status_code=code, error_code=err_status)
            if code == 403:
                raise HealthScopeError(err_msg, status_code=code, error_code=err_status)
            if code == 429:
                raise HealthRateLimitError(
                    err_msg, status_code=code, error_code=err_status
                )
            if code >= 500:
                raise HealthUnavailableError(
                    err_msg, status_code=code, error_code=err_status
                )
            raise HealthBadRequestError(
                err_msg, status_code=code, error_code=err_status
            )

        raise HealthUnavailableError(
            "Google Health API request exhausted retries.",
            error_code="retries_exhausted",
        )

    def get_identity(self) -> dict[str, Any]:
        """Fetch ``GET v4/users/me/identity``."""
        return self._request_json("GET", "users/me/identity")

    def reconcile_data_points(
        self,
        data_type: str,
        *,
        filter_expr: str,
        page_size: int = 1440,
        data_source_family: str = DEFAULT_DATA_SOURCE_FAMILY,
        max_pages: int = 200,
    ) -> list[dict[str, Any]]:
        """Fetch all pages of reconciled data points for an allow-listed type."""
        if data_type not in RECONCILE_DATA_TYPES:
            raise ValueError(f"Unsupported reconcile data type: {data_type!r}")
        if not (1 <= page_size <= 10_000):
            raise ValueError("page_size must be between 1 and 10000.")
        if data_type == "sleep" and page_size > 25:
            page_size = 25

        path = f"users/me/dataTypes/{data_type}/dataPoints:reconcile"
        collected: list[dict[str, Any]] = []
        seen_tokens: set[str] = set()
        page_token: str | None = None

        for _ in range(max_pages):
            params: dict[str, Any] = {
                "filter": filter_expr,
                "pageSize": page_size,
                "dataSourceFamily": data_source_family,
            }
            if page_token:
                params["pageToken"] = page_token
            payload = self._request_json("GET", path, params=params)
            points = payload.get("dataPoints") or []
            if isinstance(points, list):
                collected.extend(p for p in points if isinstance(p, dict))
            next_token = payload.get("nextPageToken")
            if not isinstance(next_token, str) or not next_token:
                return collected
            if next_token in seen_tokens:
                raise HealthUnavailableError(
                    f"Pagination loop detected for {data_type}.",
                    error_code="pagination_loop",
                )
            seen_tokens.add(next_token)
            page_token = next_token

        raise HealthUnavailableError(
            f"Exceeded max_pages ({max_pages}) while reading {data_type}.",
            error_code="pagination_limit",
        )

    def daily_roll_up(
        self,
        data_type: str,
        *,
        start_date: date,
        end_date_exclusive: date,
        window_size_days: int = 1,
        page_size: int = 100,
        data_source_family: str = DEFAULT_DATA_SOURCE_FAMILY,
        max_pages: int = 50,
    ) -> list[dict[str, Any]]:
        """Fetch all pages of ``dataPoints:dailyRollUp`` for an allow-listed type."""
        if data_type not in ROLLUP_DATA_TYPES:
            raise ValueError(f"Unsupported dailyRollUp data type: {data_type!r}")
        if (end_date_exclusive - start_date).days > 14:
            raise ValueError(
                f"dailyRollUp range for {data_type} exceeds the 14-day chunk limit."
            )

        path = f"users/me/dataTypes/{data_type}/dataPoints:dailyRollUp"
        interval = build_civil_time_interval(start_date, end_date_exclusive)
        collected: list[dict[str, Any]] = []
        seen_tokens: set[str] = set()
        page_token: str | None = None

        for _ in range(max_pages):
            body: dict[str, Any] = {
                "range": interval,
                "windowSizeDays": window_size_days,
                "pageSize": page_size,
                "dataSourceFamily": data_source_family,
            }
            if page_token:
                body["pageToken"] = page_token
            payload = self._request_json("POST", path, json_body=body)
            points = payload.get("rollupDataPoints") or []
            if isinstance(points, list):
                collected.extend(p for p in points if isinstance(p, dict))
            next_token = payload.get("nextPageToken")
            if not isinstance(next_token, str) or not next_token:
                return collected
            if next_token in seen_tokens:
                raise HealthUnavailableError(
                    f"Pagination loop detected for dailyRollUp {data_type}.",
                    error_code="pagination_loop",
                )
            seen_tokens.add(next_token)
            page_token = next_token

        raise HealthUnavailableError(
            f"Exceeded max_pages ({max_pages}) while rolling up {data_type}.",
            error_code="pagination_limit",
        )
