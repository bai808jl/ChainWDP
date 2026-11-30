import numpy as np
import pytest
from scipy.optimize import linprog

from chainwdp import accountant as ac
from chainwdp.audit_policy import (
    balanced_marginals,
    pivotal_sample,
    segment_costs,
    select_fee_balanced,
    policy_digest,
    certifying_order,
)


@pytest.mark.parametrize("p", [0.0, 0.1, 0.5, 1.0])
@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
def test_minimax_against_independent_linear_program(p, gamma):
    rng = np.random.default_rng(19)
    for n, s in [(1, 0), (1, 1), (5, 1), (5, 3), (9, 4), (5, 5)]:
        w = np.exp(rng.uniform(-2, 2, n))
        pi = balanced_marginals(w, s, p, gamma)
        # Independent LP: -p*w_j*pi_j - tau <= -w_j.
        A = np.c_[-p * np.diag(w), -np.ones(n)]
        fit = linprog(
            np.r_[np.zeros(n), 1.0],
            A_ub=A,
            b_ub=-w,
            A_eq=[np.r_[np.ones(n), 0.0]],
            b_eq=[s],
            bounds=[(gamma * s / n, 1)] * n + [(0, None)],
            method="highs",
        )
        assert fit.success
        assert np.all(pi >= gamma * s / n - 1e-12) and np.all(pi <= 1)
        assert abs(pi.sum() - s) < 1e-10
        assert abs(max(w * (1 - p * pi)) - fit.fun) < 1e-8


def test_fixed_size_empirical_marginals():
    pi = np.array([0.05, 0.2, 0.45, 0.6, 0.7])
    counts = np.zeros(5)
    rng = np.random.default_rng(7)
    for _ in range(12000):
        chosen = pivotal_sample(pi, rng)
        assert len(chosen) == 2 and len(set(chosen)) == 2
        counts[chosen] += 1
    assert np.max(abs(counts / 12000 - pi)) < 0.018


@pytest.mark.parametrize("R,seg,t,kappa", [(101, 11, 9, 0.5), (100, 10, 0, 0.5), (81, 7, 4, 0.0)])
def test_weights_sum_to_unchanged_round_accountant(R, seg, t, kappa):
    for order in [2, 8, 32]:
        weights = segment_costs(1.7, kappa, t, 10, R, 0.05, seg, order)
        cost = ac.round_rdp(1.7, kappa, t, 10, R, 0.05)[ac.LEDGER_ORDERS.index(order)]
        assert np.isclose(weights.sum(), cost, rtol=1e-12, atol=1e-12)


def test_equal_weights_uniform_and_selection_boundary():
    assert np.allclose(balanced_marginals([3.0] * 9, 2, 0.3, 0.5), 2 / 9)
    a, pi = select_fee_balanced(b"a" * 32, b"b" * 20, [1.0, 2.0, 3.0], 2, 0.5, 0.5)
    assert a == select_fee_balanced(b"a" * 32, b"b" * 20, [1.0, 2.0, 3.0], 2, 0.5, 0.5)[0]
    assert a[0] == 2 and len(a) == 2 and pi[-1] == 1
    assert select_fee_balanced(b"a", b"b", [1.0], 9, 0.5)[0] == [0]
    assert select_fee_balanced(b"a", b"b", [1.0, 2.0], 1, 0.5)[0] == [1]


@pytest.mark.parametrize(
    "weights,s,p,gamma",
    [
        ([0.0, 1.0], 1, 1, 0.5),
        ([np.nan], 1, 1, 0.5),
        ([1.0], 2, 1, 0.5),
        ([1.0], 1, -0.1, 0.5),
        ([1.0], 1, 1, 1.1),
    ],
)
def test_invalid_inputs(weights, s, p, gamma):
    with pytest.raises(ValueError):
        balanced_marginals(weights, s, p, gamma)


def test_policy_hash_binds_configuration_not_json_order():
    assert policy_digest(dict(k=2, gamma=0.5)) == policy_digest(dict(gamma=0.5, k=2))
    assert policy_digest(dict(k=2, gamma=0.5)) != policy_digest(dict(k=3, gamma=0.5))


def test_audit_order_must_certify_budget_not_just_have_positive_cap():
    caps = [0, 0, 100, 10, 10, 10, 10, 10, 10, 10]
    table = [[1, 1, 25, 11, 11, 11, 11, 11, 11, 11]] * 3
    assert certifying_order(table, caps, 3, 1e-5) == 3
    assert certifying_order(table, caps, 3, 1e-5, 3) == 3
    with pytest.raises(ValueError):
        certifying_order(table, caps, 3, 1e-5, 8)
    with pytest.raises(ValueError):
        certifying_order(table, [0] * 10, 3, 1e-5)
