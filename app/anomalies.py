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

"""Deterministic, non-clinical rolling-baseline anomaly detection."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from app.config import (
    ANOMALY_METRICS,
    DEFAULT_BASELINE_DAYS,
    DEFAULT_MIN_BASELINE_DAYS,
    NON_MEDICAL_DISCLAIMER,
    AnomalyRule,
)


@dataclass
class AnomalyEvaluation:
    """Result of evaluating one or more civil dates against trailing baselines."""

    flagged: list[dict[str, Any]] = field(default_factory=list)
    cleared_ids: list[str] = field(default_factory=list)
    insufficient_baseline: list[str] = field(default_factory=list)


def anomaly_doc_id(day_str: str, metric: str) -> str:
    return f"{day_str}_{metric}"


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def evaluate_daily_anomalies(
    daily_docs_by_date: Mapping[str, Mapping[str, Any]],
    *,
    target_dates: Iterable[str],
    today_str: str,
    now_iso: str,
    baseline_days: int = DEFAULT_BASELINE_DAYS,
    min_baseline_days: int = DEFAULT_MIN_BASELINE_DAYS,
    z_notice: float = 2.0,
    z_notable: float = 3.0,
    rules: Mapping[str, AnomalyRule] = ANOMALY_METRICS,
) -> AnomalyEvaluation:
    """Compare daily summary metrics against each metric's prior trailing window.

    - Never evaluates future dates (``target_date > today_str``).
    - Never evaluates incomplete cumulative metrics (``evaluate_today=False``)
      for ``today_str``.
    - Requires at least ``min_baseline_days`` prior non-null observations in
      ``[target_date - baseline_days, target_date - 1]``.
    - Returns ``cleared_ids`` for evaluated ``{date}_{metric}`` pairs whose
      value is within baseline (so previously stored stale flags are deleted).
    """
    result = AnomalyEvaluation()
    today = date.fromisoformat(today_str)

    for day_str in sorted(set(target_dates)):
        target = date.fromisoformat(day_str)
        if target > today:
            continue
        doc = daily_docs_by_date.get(day_str)
        if not doc:
            continue

        is_today = target == today
        prior_dates = [
            (target - timedelta(days=offset)).isoformat()
            for offset in range(1, baseline_days + 1)
        ]

        for metric, rule in rules.items():
            if is_today and not rule.evaluate_today:
                continue

            value = _as_finite_float(doc.get(metric))
            if value is None:
                continue

            baseline_values: list[float] = []
            for prior_str in prior_dates:
                prior_doc = daily_docs_by_date.get(prior_str)
                if not prior_doc:
                    continue
                prior_val = _as_finite_float(prior_doc.get(metric))
                if prior_val is not None:
                    baseline_values.append(prior_val)

            doc_id = anomaly_doc_id(day_str, metric)
            if len(baseline_values) < min_baseline_days:
                result.insufficient_baseline.append(doc_id)
                continue

            mean = statistics.fmean(baseline_values)
            std = statistics.stdev(baseline_values)
            delta = value - mean
            abs_delta = abs(delta)
            min_delta = max(rule.min_abs_delta, abs(mean) * rule.min_rel_delta)

            severity: str | None = None
            z_score: float | None = None

            if std == 0.0:
                if min_delta > 0.0 and abs_delta >= min_delta:
                    severity = "notice"
            else:
                z_score = delta / std
                if abs(z_score) > z_notice and abs_delta >= min_delta:
                    severity = "notable" if abs(z_score) > z_notable else "notice"

            if severity is None:
                result.cleared_ids.append(doc_id)
                continue

            result.flagged.append(
                {
                    "id": doc_id,
                    "date": day_str,
                    "metric": metric,
                    "unit": rule.unit,
                    "value": round(value, 2),
                    "baseline_mean": round(mean, 2),
                    "baseline_std": round(std, 2),
                    "baseline_days": len(baseline_values),
                    "delta": round(delta, 2),
                    "z_score": round(z_score, 2) if z_score is not None else None,
                    "direction": "above" if delta > 0 else "below",
                    "severity": severity,
                    "detected_at": now_iso,
                    "disclaimer": NON_MEDICAL_DISCLAIMER,
                }
            )

    return result
