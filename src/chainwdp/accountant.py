"""Ledger accounting under the Opacus Poisson-sampling model."""

import math
from functools import lru_cache

import numpy as np
from opacus.accountants.analysis.rdp import compute_rdp

LEDGER_ORDERS = [1.5, 2, 3, 4, 6, 8, 12, 16, 32, 64]
SCALE = 10**9


@lru_cache(maxsize=2048)
def _step_rdp(z, q):
    return compute_rdp(q=q, noise_multiplier=z, steps=1, orders=LEDGER_ORDERS)


def round_rdp(z, kappa, t, T, R, q):
    """Sum up to 20 buckets, using each bucket's *smallest* noise multiplier.

    RDP increases as noise decreases. The largest alpha would undercharge.
    """
    if not (
        math.isfinite(z)
        and z > 0
        and math.isfinite(kappa)
        and kappa >= 0
        and 0 <= t < T
        and R > 0
        and 0 < q <= 1
    ):
        raise ValueError("invalid RDP schedule")
    buckets = 1 if kappa == 0 or t == 0 else min(R, 20)
    out = np.zeros(len(LEDGER_ORDERS))
    for b in range(buckets):
        start, end = b * R // buckets, (b + 1) * R // buckets
        multiplier = z * math.exp(-kappa * t * (end - 1) / (T * R))
        if multiplier == 0:
            return np.full(len(LEDGER_ORDERS), np.inf)
        out += (end - start) * _step_rdp(multiplier, q)
    return out


def _penalty(delta):
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    return -math.log(delta) / (np.asarray(LEDGER_ORDERS) - 1)


def caps(eps_max, delta):
    return np.maximum(eps_max - _penalty(delta), 0)


def eps_from_rdp(vec, delta):
    return float(np.min(np.asarray(vec) + _penalty(delta)))


def to_fixed(x):
    return int(round(x * SCALE))


def ledger_caps(eps_max, delta):
    return [math.floor(x * SCALE) for x in caps(eps_max, delta)]


def ledger_costs(vec):
    return [math.ceil(x * SCALE) for x in vec]


def calibrate_z(eps_max, delta, kappa, T, R, q, M):
    """Bisect for the last M rounds, which cost the most at every order.

    Round ledger costs up and caps down so quantization cannot undercharge.
    Match the contract by skipping zero caps.
    """
    if not (1 <= M <= T and math.isfinite(eps_max)):
        raise ValueError("require finite epsilon and 1 <= M <= T")
    cap = ledger_caps(eps_max, delta)
    if not any(cap):
        raise ValueError("epsilon too small for the ledger orders and delta")

    def fits(z):
        total = [0] * len(cap)
        for t in range(T - M, T):
            vec = round_rdp(z, kappa, t, T, R, q)
            for k, cost in enumerate(vec):
                total[k] += math.ceil(cost * SCALE) if math.isfinite(cost) else math.inf
        return any(c > 0 and total[k] <= c for k, c in enumerate(cap))

    lo, hi = 0.0, 1.0
    while not fits(hi):
        hi *= 2
        if hi > 1e9:
            raise ValueError("no practical multiplier fits the fixed-point budget")
    for _ in range(34):
        mid = (lo + hi) / 2
        if fits(mid):
            hi = mid
        else:
            lo = mid
    return hi
