"""Backward minimax audit planning for cumulative admitted envelope increments.

One client, permanent exclusion on a detected deviation, fixed public schedule.
An attacker can wait or choose one detectable segment before each fresh challenge.
The value is an audit-risk objective, never a DP certificate.
"""

import numpy as np
from .audit_policy import plan_audit


def cumulative_plan(weights, budget=1.5, overhead=0.0, coverage_floor=0.5):
    w = np.asarray(weights, dtype=float)
    if w.ndim != 2 or not w.size or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("positive finite T by H weights required")
    future = 0.0
    rows = []
    for t in range(len(w) - 1, -1, -1):
        spec = plan_audit(w[t] + future, budget, overhead, coverage_floor, "fee_balanced")[
            "selected"
        ]
        attack_value = spec["objective"]
        value = max(future, attack_value)
        rows.append(
            dict(
                t=t,
                p=spec["p"],
                k=spec["k"],
                probabilities=spec["probabilities"][0],
                effective_weights=(w[t] + future).tolist(),
                future_value=future,
                attack_value=attack_value,
                value=value,
                expected_segments=spec["expected_segments"],
            )
        )
        future = value
    return dict(
        rows=list(reversed(rows)),
        value=future,
        budget=budget,
        overhead=overhead,
        coverage_floor=coverage_floor,
        allow_wait=True,
        scope="cumulative admitted accounting-envelope increment before permanent exclusion",
    )


def schedule_value(weights, probabilities, allow_wait=True):
    w = np.asarray(weights, dtype=float)
    d = np.asarray(probabilities, dtype=float)
    if w.shape != d.shape or np.any(d < 0) or np.any(d > 1):
        raise ValueError("invalid schedule")
    value = 0.0
    values = []
    for row, prob in zip(w[::-1], d[::-1]):
        attack = float(np.max((row + value) * (1 - prob)))
        value = max(value, attack) if allow_wait else attack
        values.append(value)
    return list(reversed(values))


def persistent_profile(weights, probabilities, start, segment):
    w = np.asarray(weights)
    d = np.asarray(probabilities)
    survival = np.cumprod(1 - d[start:, segment])
    return dict(
        expected_admitted=float(survival.sum()),
        expected_increment=float((survival * w[start:, segment]).sum()),
        escape_probability=float(survival[-1]),
    )
