from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime

import httpx
import pytest

from app.health_client import (
    HealthApiClient,
    HealthAuthError,
    HealthBadRequestError,
    HealthRateLimitError,
    HealthScopeError,
    HealthUnavailableError,
    build_civil_time_interval,
    build_date_filter,
    build_time_filter,
    chunk_date_range,
    chunk_datetime_range,
    format_rfc3339_utc,
    parse_rfc3339,
)

SECRET_TOKEN = "ya29.super-secret-test-access-token-12345"


def test_read_only_client_surface() -> None:
    for forbidden in ("create", "patch", "update", "delete", "batch_delete", "batchDelete"):
        assert not hasattr(HealthApiClient, forbidden)


def test_requires_https_base_url_and_nonempty_token() -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        HealthApiClient(access_token=SECRET_TOKEN, base_url="http://health.googleapis.com/v4")
    with pytest.raises(ValueError, match="access_token"):
        HealthApiClient(access_token="")


def test_aip160_filters_all_four_shapes() -> None:
    start = datetime(2026, 12, 14, 10, 0, 0, tzinfo=UTC)
    end = datetime(2026, 12, 14, 16, 0, 0, tzinfo=UTC)

    assert (
        build_time_filter("steps.interval.start_time", start, end)
        == 'steps.interval.start_time >= "2026-12-14T10:00:00Z" '
        'AND steps.interval.start_time < "2026-12-14T16:00:00Z"'
    )
    assert (
        build_time_filter("heart_rate.sample_time.physical_time", start, end)
        == 'heart_rate.sample_time.physical_time >= "2026-12-14T10:00:00Z" '
        'AND heart_rate.sample_time.physical_time < "2026-12-14T16:00:00Z"'
    )
    assert (
        build_time_filter("sleep.interval.end_time", start, end)
        == 'sleep.interval.end_time >= "2026-12-14T10:00:00Z" '
        'AND sleep.interval.end_time < "2026-12-14T16:00:00Z"'
    )
    assert (
        build_date_filter(
            "daily_resting_heart_rate.date", date(2026, 12, 14), date(2026, 12, 16)
        )
        == 'daily_resting_heart_rate.date >= "2026-12-14" '
        'AND daily_resting_heart_rate.date < "2026-12-16"'
    )


def test_filter_validation_rejects_injection_and_bad_ranges() -> None:
    start = datetime(2026, 12, 14, 10, 0, 0, tzinfo=UTC)
    end = datetime(2026, 12, 14, 11, 0, 0, tzinfo=UTC)
    with pytest.raises(ValueError):
        build_time_filter('steps.interval.start_time OR 1=1', start, end)
    with pytest.raises(ValueError):
        build_time_filter("steps.interval.start_time", end, start)
    with pytest.raises(ValueError):
        build_time_filter("steps.interval.start_time", start, start)
    with pytest.raises(ValueError):
        build_time_filter("steps.interval.start_time", datetime(2026, 12, 14), end)
    with pytest.raises(ValueError):
        build_date_filter("daily_respiratory_rate.date", date(2026, 12, 15), date(2026, 12, 15))


def test_rfc3339_parse_and_format() -> None:
    dt = parse_rfc3339("2026-12-15T10:30:00-08:00")
    assert format_rfc3339_utc(dt) == "2026-12-15T18:30:00Z"
    with pytest.raises(ValueError):
        parse_rfc3339("2026-12-15")
    with pytest.raises(ValueError):
        parse_rfc3339("2026-12-15T10:30:00")


def test_chunking_respects_14d_and_24h_limits() -> None:
    d_chunks = chunk_date_range(date(2026, 11, 1), date(2026, 12, 1), 14)
    assert len(d_chunks) == 3
    assert all((e - s).days <= 14 for s, e in d_chunks)
    assert d_chunks[0][0] == date(2026, 11, 1)
    assert d_chunks[-1][1] == date(2026, 12, 1)
    assert d_chunks[0][1] == d_chunks[1][0]

    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    t1 = datetime(2026, 12, 3, 6, 0, tzinfo=UTC)
    t_chunks = chunk_datetime_range(t0, t1, 24)
    assert len(t_chunks) == 3
    assert all((e - s).total_seconds() <= 24 * 3600 for s, e in t_chunks)
    assert t_chunks[-1][1] == t1

    interval = build_civil_time_interval(date(2026, 12, 14), date(2026, 12, 16))
    assert interval == {
        "start": {"date": {"year": 2026, "month": 12, "day": 14}},
        "end": {"date": {"year": 2026, "month": 12, "day": 16}},
    }


def test_data_type_allowlist_and_sleep_page_size_cap() -> None:
    seen_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {SECRET_TOKEN}"
        assert SECRET_TOKEN not in str(request.url)
        seen_params.append(dict(request.url.params))
        return httpx.Response(200, json={"dataPoints": []})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = HealthApiClient(access_token=SECRET_TOKEN, http_client=http)
        with pytest.raises(ValueError):
            client.reconcile_data_points("../secret", filter_expr="x")
        with pytest.raises(ValueError):
            client.reconcile_data_points("total-calories", filter_expr="x")
        with pytest.raises(ValueError):
            client.daily_roll_up(
                "blood-pressure",
                start_date=date(2026, 12, 1),
                end_date_exclusive=date(2026, 12, 2),
            )
        with pytest.raises(ValueError, match="14-day"):
            client.daily_roll_up(
                "steps",
                start_date=date(2026, 12, 1),
                end_date_exclusive=date(2026, 12, 20),
            )

        client.reconcile_data_points("sleep", filter_expr="f", page_size=500)
        assert seen_params[0]["pageSize"] == "25"


def test_pagination_and_loop_detection() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        token = request.url.params.get("pageToken")
        if token is None:
            return httpx.Response(
                200, json={"dataPoints": [{"id": 1}], "nextPageToken": "p2"}
            )
        return httpx.Response(200, json={"dataPoints": [{"id": 2}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = HealthApiClient(access_token=SECRET_TOKEN, http_client=http)
        pts = client.reconcile_data_points("steps", filter_expr="f")
        assert pts == [{"id": 1}, {"id": 2}]
        assert calls == 2

    def looping(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"dataPoints": [], "nextPageToken": "same"})

    with httpx.Client(transport=httpx.MockTransport(looping)) as http:
        client = HealthApiClient(access_token=SECRET_TOKEN, http_client=http)
        with pytest.raises(HealthUnavailableError, match="Pagination loop"):
            client.reconcile_data_points("steps", filter_expr="f")


def test_daily_rollup_posts_expected_body() -> None:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path.endswith("/users/me/dataTypes/total-calories/dataPoints:dailyRollUp")
        bodies.append(json.loads(request.content.decode()))
        return httpx.Response(200, json={"rollupDataPoints": [{"totalCalories": {"kcalSum": 2100}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = HealthApiClient(access_token=SECRET_TOKEN, http_client=http)
        res = client.daily_roll_up(
            "total-calories",
            start_date=date(2026, 12, 14),
            end_date_exclusive=date(2026, 12, 16),
        )
        assert len(res) == 1
        assert bodies[0]["windowSizeDays"] == 1
        assert bodies[0]["range"]["start"]["date"] == {"year": 2026, "month": 12, "day": 14}


def test_retries_on_429_503_and_respects_retry_after(caplog: pytest.LogCaptureFixture) -> None:
    sleeps: list[float] = []
    responses = [
        httpx.Response(429, headers={"Retry-After": "120"}, json={"error": {"status": "RESOURCE_EXHAUSTED"}}),
        httpx.Response(503, json={"error": {"status": "UNAVAILABLE"}}),
        httpx.Response(200, json={"healthUserId": "u123"}),
    ]

    def handler(_request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    with caplog.at_level(logging.WARNING), httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = HealthApiClient(
            access_token=SECRET_TOKEN,
            http_client=http,
            max_retries=3,
            sleep_fn=sleeps.append,
            jitter_fn=lambda _a, b: b,
        )
        ident = client.get_identity()
        assert ident == {"healthUserId": "u123"}

    assert sleeps == [60.0, 2.0]  # Retry-After capped at 60s; attempt 1 backoff = 2s.
    assert SECRET_TOKEN not in caplog.text


@pytest.mark.parametrize(
    ("code", "exc_cls"),
    [
        (400, HealthBadRequestError),
        (401, HealthAuthError),
        (403, HealthScopeError),
        (404, HealthBadRequestError),
    ],
)
def test_no_retry_on_non_retryable_status(code: int, exc_cls: type[Exception]) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(code, json={"error": {"status": "ERR", "message": "boom"}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = HealthApiClient(
            access_token=SECRET_TOKEN, http_client=http, max_retries=4, sleep_fn=lambda _s: None
        )
        with pytest.raises(exc_cls):
            client.get_identity()
    assert calls == 1


def test_exhausted_429_and_transport_error() -> None:
    calls = 0

    def always_429(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "slow down"}})

    with httpx.Client(transport=httpx.MockTransport(always_429)) as http:
        client = HealthApiClient(
            access_token=SECRET_TOKEN, http_client=http, max_retries=2, sleep_fn=lambda _s: None
        )
        with pytest.raises(HealthRateLimitError):
            client.get_identity()
    assert calls == 3

    def always_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network down", request=request)

    with httpx.Client(transport=httpx.MockTransport(always_fail)) as http:
        client = HealthApiClient(
            access_token=SECRET_TOKEN, http_client=http, max_retries=1, sleep_fn=lambda _s: None
        )
        with pytest.raises(HealthUnavailableError):
            client.get_identity()
