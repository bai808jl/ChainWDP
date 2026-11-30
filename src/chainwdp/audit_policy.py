"""Fixed-size, fee-balanced replay with a uniform coverage floor.

Weights measure the frozen accounting schedule, not actual privacy leakage.
The minimax objective includes the probability of selecting the client.
"""

import hashlib
import json
import math

import numpy as np

from . import accountant as ac


def certifying_order(costs, caps, M, delta, requested=None):
    """Freeze an order certifying the most expensive M rounds before training."""
    table = np.asarray(costs)
    if (
        table.ndim != 2
        or table.shape[1] != len(ac.LEDGER_ORDERS)
        or len(caps) != table.shape[1]
        or not 1 <= M <= table.shape[0]
        or not 0 < delta < 1
    ):
        raise ValueError("invalid frozen accounting table")
    total = [sum(int(row[k]) for row in table[-M:]) for k in range(table.shape[1])]
    valid = [k for k, cap in enumerate(caps) if cap > 0 and total[k] <= cap]
    if requested is not None:
        if requested not in ac.LEDGER_ORDERS or ac.LEDGER_ORDERS.index(requested) not in valid:
            raise ValueError(
                "requested audit order does not certify the frozen participation budget"
            )
        return requested
    if not valid:
        raise ValueError("no certifying audit order")
    best = min(
        valid, key=lambda k: total[k] / ac.SCALE + math.log(1 / delta) / (ac.LEDGER_ORDERS[k] - 1)
    )
    return ac.LEDGER_ORDERS[best]


def segment_costs(z, kappa, t, T, R, q, seg, order=8.0):
    """Split the SAME bucketed round fee among replay segments (before rounding)."""
    if order not in ac.LEDGER_ORDERS or not isinstance(seg, int) or seg <= 0:
        raise ValueError("invalid audit order or segment length")
    ac.round_rdp(z, kappa, t, T, R, q)  # validate identical accounting inputs
    column = ac.LEDGER_ORDERS.index(order)
    weights = np.zeros(math.ceil(R / seg), dtype=np.float64)
    buckets = 1 if kappa == 0 or t == 0 else min(R, 20)
    for b in range(buckets):
        start, end = b * R // buckets, (b + 1) * R // buckets
        multiplier = z * math.exp(-kappa * t * (end - 1) / (T * R))
        fee = float(ac._step_rdp(multiplier, q)[column])
        for j in range(start // seg, (end - 1) // seg + 1):
            overlap = min(end, (j + 1) * seg) - max(start, j * seg)
            weights[j] += overlap * fee
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("audit weights must be finite and positive")
    return weights


def balanced_marginals(weights, sample_count, client_probability=1.0, coverage_floor=0.5):
    """Minimize max_j w_j(1-p*pi_j), sum(pi)=s, gamma*s/J <= pi <= 1.

    Bisection solves the feasibility threshold. Any numerical remaining mass
    is filled without decreasing probabilities, preserving feasibility.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or np.any(~np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("positive finite one-dimensional weights required")
    n = len(w)
    if (
        not isinstance(sample_count, (int, np.integer))
        or not 0 <= sample_count <= n
        or not math.isfinite(client_probability)
        or not 0 <= client_probability <= 1
        or not math.isfinite(coverage_floor)
        or not 0 <= coverage_floor <= 1
    ):
        raise ValueError("invalid audit constraints")
    if n == 0:
        return np.zeros(0)
    s, p = int(sample_count), float(client_probability)
    if s == 0 or s == n or p == 0 or coverage_floor == 1:
        return np.full(n, s / n)
    # Scale invariance prevents bisection accuracy depending on fee magnitude.
    w = w / w.max()
    lower = coverage_floor * s / n
    lo, hi = max(w) * (1 - p), max(w)
    for _ in range(80):
        tau = (lo + hi) / 2
        required = np.maximum(lower, (1 - tau / w) / p)
        if np.any(required > 1) or required.sum() > s:
            lo = tau
        else:
            hi = tau
    probs = np.clip(np.maximum(lower, (1 - hi / w) / p), 0, 1)
    remaining = s - probs.sum()
    for i in np.argsort(-w, kind="stable"):
        added = min(max(remaining, 0), 1 - probs[i])
        probs[i] += added
        remaining -= added
    if not math.isclose(float(probs.sum()), s, rel_tol=0, abs_tol=1e-10):
        raise ArithmeticError("marginals do not sum to the requested sample size")
    return probs


def pivotal_sample(probabilities, rng):
    """Standard pairwise dependent rounding: exact size, prescribed marginals.

    This is a sampling primitive, not a novel ChainWDP algorithm.
    """
    x = np.asarray(probabilities, dtype=np.float64).copy()
    if x.ndim != 1 or np.any(~np.isfinite(x)) or np.any((x < 0) | (x > 1)):
        raise ValueError("invalid marginal probabilities")
    count = round(float(x.sum()))
    if not math.isclose(float(x.sum()), count, abs_tol=1e-9, rel_tol=0):
        raise ValueError("marginals must have an integer sum")
    order = list(map(int, rng.permutation(len(x))))
    fractional = [i for i in order if 1e-12 < x[i] < 1 - 1e-12]
    while len(fractional) >= 2:
        a, b = fractional.pop(), fractional.pop()
        u, v = x[a], x[b]
        total = u + v
        if total <= 1:
            x[a], x[b] = (total, 0.0) if rng.random() < u / total else (0.0, total)
        else:
            x[a], x[b] = (
                (1.0, total - 1.0) if rng.random() < (1 - v) / (2 - total) else (total - 1.0, 1.0)
            )
        fractional.extend(i for i in (a, b) if 1e-12 < x[i] < 1 - 1e-12)
    chosen = np.flatnonzero(x > 0.5)
    if len(chosen) != count:
        raise ArithmeticError("dependent rounding failed exact sample size")
    return list(map(int, chosen))


def select_fee_balanced(
    audit_seed,
    client,
    weights,
    replay_k,
    client_probability,
    coverage_floor=0.5,
    policy="fee_balanced",
):
    """Last segment compulsory; weighted fixed-size sample from early segments."""
    if replay_k < 1 or len(weights) < 1:
        raise ValueError("positive segment and replay counts required")
    early = len(weights) - 1
    count = min(replay_k - 1, early)
    probs = policy_marginals(weights[:-1], count, client_probability, coverage_floor, policy)
    domain = (
        b"ChainWDP:fee-balanced:v1\0"
        if policy == "fee_balanced"
        else b"ChainWDP:fee-proportional:v1\0"
    )
    seed = hashlib.sha256(domain + audit_seed + client).digest()
    rng = np.random.default_rng(int.from_bytes(seed, "big"))
    selected = [early, *pivotal_sample(probs, rng)]
    return selected, np.r_[probs, 1.0]


def policy_digest(configuration):
    encoded = json.dumps(
        configuration, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(b"ChainWDP:execution-policy:v1\0" + encoded).digest()


def proportional_marginals(weights, sample_count, coverage_floor=0.5):
    """Capped fee-proportional comparator with the same floor and exact size."""
    w = np.asarray(weights, dtype=float)
    # Reuse input validation and all boundary cases.
    base = balanced_marginals(w, sample_count, 0.0, coverage_floor)
    n = len(w)
    if n == 0 or sample_count in (0, n) or coverage_floor == 1:
        return base
    w = w / w.max()
    lower = coverage_floor * sample_count / n
    lo, hi = 0.0, 1.0 / w.min()
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.clip(mid * w, lower, 1.0).sum() > sample_count:
            hi = mid
        else:
            lo = mid
    pi = np.clip(lo * w, lower, 1.0)
    remaining = sample_count - float(pi.sum())
    for j in np.argsort(-w, kind="stable"):
        added = min(max(remaining, 0.0), 1.0 - pi[j])
        pi[j] += added
        remaining -= added
    return pi


def policy_marginals(weights, count, p, gamma, policy):
    if policy == "fee_balanced":
        return balanced_marginals(weights, count, p, gamma)
    if policy == "fee_proportional":
        return proportional_marginals(weights, count, gamma)
    if policy == "uniform":
        return balanced_marginals(weights, count, p, 1.0)
    raise ValueError("unknown audit policy")


def plan_audit(
    weights,
    budget,
    overhead=0.0,
    coverage_floor=0.5,
    policy="fee_balanced",
    probability_scale=1_000_000,
    min_k=2,
):
    """Choose one (p,k) for all supplied rounds under p*(overhead+k)<=budget.

    All segments cost one replay unit. Overhead uses those same units. This is
    an EXPECTED per-submission workload, not a per-round hard cap or seconds.
    Quantizing p downward matches the contract without exceeding the budget.
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim == 1:
        w = w[None, :]
    if (
        w.ndim != 2
        or min(w.shape) < 1
        or np.any(~np.isfinite(w))
        or np.any(w <= 0)
        or not math.isfinite(budget)
        or budget < 0
        or not math.isfinite(overhead)
        or overhead < 0
        or not isinstance(probability_scale, int)
        or probability_scale < 1
        or not isinstance(min_k, int)
        or min_k < 1
    ):
        raise ValueError("invalid cost-planning inputs")
    H = w.shape[1]
    rows = []
    for k in range(min(min_k, H), H + 1):
        p = math.floor(min(1.0, budget / (overhead + k)) * probability_scale) / probability_scale
        probabilities = [
            np.r_[policy_marginals(row[:-1], k - 1, p, coverage_floor, policy), 1.0] for row in w
        ]
        joint = p * np.asarray(probabilities)
        objective = float(np.max(w * (1 - joint)))
        rows.append(
            dict(
                p=p,
                k=k,
                expected_cost=p * (overhead + k),
                expected_segments=p * k,
                objective=objective,
                min_joint_early=float(joint[:, :-1].min()) if H > 1 else p,
                probabilities=[x.tolist() for x in probabilities],
            )
        )
    # Among numerically tied optima prefer wider client coverage, then smaller k.
    best_value = min(row["objective"] for row in rows)
    tied = [row for row in rows if row["objective"] <= best_value + 1e-12 * float(w.max())]
    best = min(tied, key=lambda row: (-row["p"], row["k"]))
    return dict(
        policy=policy,
        budget=float(budget),
        overhead=float(overhead),
        coverage_floor=float(coverage_floor),
        probability_scale=probability_scale,
        min_k=min(min_k, H),
        selected=best,
        candidates=rows,
    )
