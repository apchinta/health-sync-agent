from __future__ import annotations

import json
from pathlib import Path

from app.anomalies import evaluate_daily_anomalies
from app.config import NON_MEDICAL_DISCLAIMER


def _baseline_docs(values: list[int], metric: str = "resting_heart_rate_bpm") -> dict[str, dict]:
    return {
        f"2026-12-{day:02d}": {"date": f"2026-12-{day:02d}", metric: val}
        for day, val in enumerate(values, start=1)
    }


def test_skips_when_fewer_than_five_baseline_days() -> None:
    docs = _baseline_docs([58, 59, 57, 58])
    docs["2026-12-05"] = {"date": "2026-12-05", "resting_heart_rate_bpm": 80}
    res = evaluate_daily_anomalies(
        docs,
        target_dates=["2026-12-05"],
        today_str="2026-12-05",
        now_iso="2026-12-05T12:00:00Z",
    )
    assert res.flagged == []
    assert "2026-12-05_resting_heart_rate_bpm" in res.insufficient_baseline


def test_notice_vs_notable_and_jitter_floor() -> None:
    # Mean = 60.0, stdev = 2.0 (values: 58, 58, 60, 62, 62 -> stdev = 2.0)
    docs = _baseline_docs([58, 58, 60, 62, 62])
    # +5 bpm -> z = 2.5 (notice)
    docs["2026-12-06"] = {"date": "2026-12-06", "resting_heart_rate_bpm": 65}
    res_notice = evaluate_daily_anomalies(
        docs,
        target_dates=["2026-12-06"],
        today_str="2026-12-06",
        now_iso="2026-12-06T12:00:00Z",
    )
    assert len(res_notice.flagged) == 1
    assert res_notice.flagged[0]["severity"] == "notice"
    assert res_notice.flagged[0]["z_score"] == 2.5
    assert res_notice.flagged[0]["direction"] == "above"
    assert res_notice.flagged[0]["disclaimer"] == NON_MEDICAL_DISCLAIMER

    # +8 bpm -> z = 4.0 (notable)
    docs["2026-12-06"]["resting_heart_rate_bpm"] = 68
    res_notable = evaluate_daily_anomalies(
        docs,
        target_dates=["2026-12-06"],
        today_str="2026-12-06",
        now_iso="2026-12-06T12:00:00Z",
    )
    assert res_notable.flagged[0]["severity"] == "notable"

    # Tight variance (mean ~60.0, stdev ~0.71), +3 bpm -> |z| > 4 but below 5 bpm min_delta.
    tight = _baseline_docs([59, 60, 60, 60, 61])
    tight["2026-12-06"] = {"date": "2026-12-06", "resting_heart_rate_bpm": 63}
    res_floor = evaluate_daily_anomalies(
        tight,
        target_dates=["2026-12-06"],
        today_str="2026-12-06",
        now_iso="2026-12-06T12:00:00Z",
    )
    assert res_floor.flagged == []
    assert "2026-12-06_resting_heart_rate_bpm" in res_floor.cleared_ids


def test_zero_std_flags_only_above_min_delta() -> None:
    docs = _baseline_docs([60, 60, 60, 60, 60])
    docs["2026-12-06"] = {"date": "2026-12-06", "resting_heart_rate_bpm": 65}
    res = evaluate_daily_anomalies(
        docs,
        target_dates=["2026-12-06"],
        today_str="2026-12-06",
        now_iso="2026-12-06T12:00:00Z",
    )
    assert len(res.flagged) == 1
    assert res.flagged[0]["z_score"] is None
    assert res.flagged[0]["severity"] == "notice"

    docs["2026-12-06"]["resting_heart_rate_bpm"] = 62
    res2 = evaluate_daily_anomalies(
        docs,
        target_dates=["2026-12-06"],
        today_str="2026-12-06",
        now_iso="2026-12-06T12:00:00Z",
    )
    assert res2.flagged == []


def test_today_partial_steps_not_flagged_but_yesterday_is() -> None:
    docs = {
        f"2026-12-{d:02d}": {
            "date": f"2026-12-{d:02d}",
            "steps_count": 9000 + (d % 2) * 200,
            "total_calories_kcal": 2300 + (d % 2) * 50,
            "resting_heart_rate_bpm": 58,
        }
        for d in range(1, 6)
    }
    docs["2026-12-06"] = {
        "date": "2026-12-06",
        "steps_count": 500,
        "total_calories_kcal": 400,
        "resting_heart_rate_bpm": 68,
    }
    docs["2026-12-07"] = {
        "date": "2026-12-07",
        "steps_count": 100,
        "resting_heart_rate_bpm": 90,
    }

    res_today = evaluate_daily_anomalies(
        docs,
        target_dates=["2026-12-06", "2026-12-07"],
        today_str="2026-12-06",
        now_iso="2026-12-06T09:00:00Z",
    )
    flagged_metrics = {f["metric"] for f in res_today.flagged}
    assert flagged_metrics == {"resting_heart_rate_bpm"}

    res_yesterday = evaluate_daily_anomalies(
        docs,
        target_dates=["2026-12-06"],
        today_str="2026-12-07",
        now_iso="2026-12-07T09:00:00Z",
    )
    assert {f["metric"] for f in res_yesterday.flagged} == {
        "steps_count",
        "total_calories_kcal",
        "resting_heart_rate_bpm",
    }


def test_eval_fixture_anomalies_match_detector() -> None:
    fixture_path = (
        Path(__file__).resolve().parents[1]
        / "eval"
        / "fixtures"
        / "sample_health_data.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    res = evaluate_daily_anomalies(
        fixture["daily_summaries"],
        target_dates=["2026-12-15"],
        today_str="2026-12-15",
        now_iso="2026-12-15T20:00:00Z",
    )
    actual = {item["id"]: item for item in res.flagged}
    assert actual == fixture["anomalies"]
