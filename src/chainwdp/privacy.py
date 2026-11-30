"""Poisson RDP accounting, replacement conversion and audit-risk weights."""

import math

import numpy as np
from scipy.special import gammaln, logsumexp

from . import accountant as ac
from .audit_policy import certifying_order, plan_audit
from .risk import cumulative_plan


def accounting_target(epsilon, delta):
    if not math.isfinite(epsilon) or epsilon <= 0 or not 0 < delta < 1:
        raise ValueError("Require positive epsilon and delta in (0, 1)")
    return epsilon / 2, delta / (1 + math.exp(epsilon / 2))


def step_fees(z, kappa, t, T, R, q):
    return np.stack([ac._step_rdp(z * math.exp(-kappa * t * s / (T * R)), q) for s in range(R)])


def replacement_certificate(total, delta, target_epsilon):
    _, add_remove_delta = accounting_target(target_epsilon, delta)
    epsilon = ac.eps_from_rdp(total, add_remove_delta)
    return dict(
        epsilon=2 * epsilon,
        delta=(1 + math.exp(epsilon)) * add_remove_delta,
        add_remove_epsilon=epsilon,
        add_remove_delta=add_remove_delta,
    )


def calibrate(epsilon, delta, kappa, T, R, q):
    """Find a noise multiplier whose rounded costs fit a certifying order."""
    if not (T > 0 and R > 0 and 0 < q <= 1 and kappa >= 0):
        raise ValueError("Invalid public sampling schedule")
    target, target_delta = accounting_target(epsilon, delta)
    caps = ac.ledger_caps(target, target_delta)
    if not any(caps):
        raise ValueError("No ledger order can certify this privacy target")
    factors = np.array([[math.exp(-kappa * t * s / (T * R)) for s in range(R)] for t in range(T)])
    terms = []
    for order, cap in zip(ac.LEDGER_ORDERS, caps, strict=True):
        if cap <= 0:
            continue
        if float(order).is_integer() and q < 1:
            j = np.arange(int(order) + 1, dtype=float)
            base = (
                gammaln(order + 1)
                - gammaln(j + 1)
                - gammaln(order - j + 1)
                + j * math.log(q)
                + (order - j) * math.log1p(-q)
            )
            terms.append((order, cap, base, j * j - j))
        else:
            terms.append((order, cap, None, None))

    def fits(z):
        inverse = 1 / (2 * (z * factors) ** 2)
        for order, cap, base, quadratic in terms:
            if base is None:
                column = ac.LEDGER_ORDERS.index(order)
                per_step = np.array(
                    [[ac._step_rdp(z * factor, q)[column] for factor in row] for row in factors]
                )
            else:
                per_step = logsumexp(base + inverse[:, :, None] * quadratic, axis=-1) / (order - 1)
            if np.ceil(per_step.sum(axis=1) * ac.SCALE).sum() <= cap:
                return True
        return False

    lo, hi = 0.0, 1.0
    while not fits(hi):
        hi *= 2
        if hi > 1e6:
            raise ValueError("Unusable noise target")
    for _ in range(36):
        mid = (lo + hi) / 2
        if fits(mid):
            hi = mid
        else:
            lo = mid
    return hi


def segment_weights(
    z, kappa, t, T, R, q, E, seg, order, route="poisson_replace", min_noise_ratio=0.5
):
    """Increase in the selected-order RDP envelope under reduced noise."""
    if route != "poisson_replace" or order not in ac.LEDGER_ORDERS:
        raise ValueError("Invalid accountant or order")
    if not 0 < min_noise_ratio < 1 or seg < 1:
        raise ValueError("Invalid risk-weight parameters")
    column = ac.LEDGER_ORDERS.index(order)
    increase = (
        step_fees(z * min_noise_ratio, kappa, t, T, R, q)[:, column]
        - step_fees(z, kappa, t, T, R, q)[:, column]
    )
    return np.array([increase[a : min(a + seg, R)].sum() for a in range(0, R, seg)])


def schedule(weights, method, budget, coverage_floor=0.5):
    if method == "chainwdp":
        plan = cumulative_plan(weights, budget, coverage_floor=coverage_floor)
        return [dict(row, policy="fee_balanced") for row in plan["rows"]]
    result = []
    for t, row in enumerate(weights):
        if method == "full_replay":
            spec = dict(
                p=1.0, k=len(row), probabilities=np.ones(len(row)).tolist(), policy="uniform"
            )
        elif method == "pol_lite":
            k = min(2, len(row))
            spec = dict(p=min(1.0, budget / k), k=k, probabilities=None, policy="pol_top")
        elif method == "uniform":
            spec = plan_audit(row, budget, coverage_floor=coverage_floor, policy="uniform")[
                "selected"
            ].copy()
            spec["probabilities"] = spec["probabilities"][0]
            spec["policy"] = "uniform"
        else:
            raise ValueError(f"Unknown audit method: {method}")
        result.append(dict(spec, t=t, effective_weights=row.tolist()))
    return result


def build_account(config, client_sizes, method="chainwdp"):
    T, R, B = config["rounds"], config["local_steps"], config["batch_size"]
    eps, delta, kappa = config["epsilon"], config["delta"], config["kappa"]
    if min(client_sizes) < B:
        raise ValueError("Each institution must hold at least batch_size records")
    z = calibrate(eps, delta, kappa, T, R, B / min(client_sizes))
    ea, da = accounting_target(eps, delta)
    caps = ac.ledger_caps(ea, da)
    clients, order = {}, None
    for n in sorted(set(client_sizes)):
        q = B / n
        fees = np.array([step_fees(z, kappa, t, T, R, q).sum(0) for t in range(T)])
        costs = np.array([ac.ledger_costs(row) for row in fees])
        if order is None:
            order = certifying_order(costs, caps, T, da)
        weights = np.array(
            [
                segment_weights(
                    z, kappa, t, T, R, q, 1, 1, order, min_noise_ratio=config["min_noise_ratio"]
                )
                for t in range(T)
            ]
        )
        certificate = replacement_certificate(fees.sum(0), delta, eps)
        if certificate["epsilon"] > eps + 1e-7 or certificate["delta"] > delta * (1 + 1e-7):
            raise ArithmeticError("Noise calibration does not certify the requested budget")
        clients[str(n)] = dict(
            n=n,
            q=q,
            fees=fees.tolist(),
            actual_costs=costs.tolist(),
            weights=weights.tolist(),
            certificate=certificate,
            schedule=schedule(weights, method, config["audit_budget"], config["coverage_floor"]),
        )
    main = clients[str(min(client_sizes))]
    for client in clients.values():
        client["costs"] = main["actual_costs"]
    return dict(
        z=z,
        caps=caps,
        order=order,
        clients=clients,
        client_sizes=client_sizes,
        certificate=main["certificate"],
        costs=main["actual_costs"],
        adjacency="record replacement",
        ledger_scale=ac.SCALE,
    )
