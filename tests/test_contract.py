from ast import literal_eval
from collections.abc import Callable

import pytest
from eth_tester.exceptions import TransactionFailed
from web3 import Web3
from web3.logs import DISCARD

from chainwdp.chain.client import ChainEnv

BEACON = Web3.keccak(text="beacon")
AUDIT = Web3.keccak(text="audit")
H = Web3.keccak(text="artifact")
URI = "ipfs://artifact"


def reverts(error: str, call: Callable, *args, **kwargs) -> None:
    with pytest.raises(TransactionFailed) as failure:
        call(*args, **kwargs)
    raw = str(failure.value).removeprefix("execution reverted: ")
    assert literal_eval(raw) == Web3.keccak(text=f"{error}()")[:4]


def setup(
    n: int = 2,
    table: tuple[int, ...] = (100, 100),
    caps: tuple[int, ...] = (200,),
    ppm: int = 1_000_000,
) -> ChainEnv:
    env = ChainEnv(n)
    env.set_coordinator(env.coordinator)
    for v in env.validators:
        env.add_validator(v)
    for c in env.clients:
        env.register_client(Web3.keccak(text=c), H, sender=c)
        env.approve_client(c)
    env.set_budget(len(table) // len(caps), len(caps), ppm, 1, caps, table)
    env.set_audit_policy(Web3.keccak(text="test-policy"))
    return env


def start(env: ChainEnv, t: int, submit_blocks: int = 5) -> None:
    env.commit_randomness(t, Web3.keccak(BEACON), Web3.keccak(AUDIT))
    env.start_round(t, H, submit_blocks)


def reach(env: ChainEnv, t: int, field: str) -> None:
    env.mine(max(0, env.round_info(t)[field] - env.w3.eth.block_number))


def test_roles_and_enrollment():
    env = ChainEnv(1)
    c = env.clients[0]
    assert env.contract.functions.regulator().call() == env.regulator
    reverts("Unauthorized", env.set_coordinator, c, sender=c)
    reverts("Unauthorized", env.add_validator, c, sender=c)
    reverts("Unauthorized", env.set_budget, 1, 1, 0, 1, [100], [100], sender=c)
    reverts("InvalidParameters", env.approve_client, c)
    env.register_client(H, AUDIT, sender=c)
    assert env.contract.functions.vrfPkHashes(c).call() == H
    reverts("AlreadySet", env.register_client, BEACON, H, sender=c)
    reverts("Unauthorized", env.approve_client, c, sender=c)
    reverts("Unauthorized", env.submit_noisy, 0, H, H, URI, sender=c)
    env.set_coordinator(env.coordinator)
    env.set_budget(1, 1, 0, 1, [100], [100])
    reverts("Unauthorized", env.commit_randomness, 0, H, H, sender=c)
    reverts("Unauthorized", env.start_round, 0, H, 4, sender=env.regulator)
    reverts("Unauthorized", env.submit_aggregate, 0, H, URI, 4, [], sender=c)
    reverts("Unauthorized", env.reveal_beacon, 0, BEACON, sender=c)
    reverts("Unauthorized", env.reveal_audit, 0, AUDIT, sender=c)
    reverts("Unauthorized", env.report_audit, 0, c, True, sender=c)
    reverts("Unauthorized", env.challenge_aggregate, 0, H, sender=c)


def test_budget_freezes():
    env = ChainEnv(1)
    reverts("InvalidParameters", env.set_budget, 2, 1, 0, 1, [100], [50])
    reverts("InvalidParameters", env.set_budget, 1, 1, 1_000_001, 1, [100], [50])
    reverts("InvalidParameters", env.set_budget, 1, 13, 0, 1, [100] * 13, [50] * 13)
    reverts("InvalidParameters", env.set_budget, 2, 1, 0, 1, [100], [2**256 - 1, 1])
    env.set_budget(2, 1, 100_000, 1, [100], [50, 60])
    reverts("AlreadySet", env.set_budget, 2, 1, 0, 1, [999], [1, 2])
    assert env.eps_slack(env.clients[0]) == 100
    assert env.spent_vector(env.clients[0]) == [0]
    assert [env.contract.functions.rdpTable(i).call() for i in range(2)] == [50, 60]


def test_all_over_budget_submissions_revert():
    env = setup(3, (100, 200, 30) * 100, caps=(6_000, 8_000, 0))
    for t in range(100):
        start(env, t, 5)
        env.reveal_beacon(t, BEACON)
        for c in env.clients:
            if t < 60:
                env.submit_noisy(t, H, AUDIT, URI, sender=c)
            else:
                reverts("BudgetExceeded", env.submit_noisy, t, H, AUDIT, URI, sender=c)
            accepted = min(t + 1, 60)
            assert env.spent_vector(c) == [100 * accepted, 200 * accepted, 30 * accepted]
            assert env.eps_slack(c) == max(6_000 - 100 * accepted, 8_000 - 200 * accepted)
        assert env.participants(t) == (env.clients if t < 60 else [])


def test_zero_cap_never_certifies_budget():
    env = setup(1, (0, 101), caps=(0, 100))
    c = env.clients[0]
    start(env, 0)
    env.reveal_beacon(0, BEACON)
    reverts("BudgetExceeded", env.submit_noisy, 0, H, AUDIT, URI, sender=c)
    assert env.spent_vector(c) == [0, 0]


def test_round_order_and_reveal_requires_start():
    env = setup()
    reverts("WrongPhase", env.start_round, 0, H, 3)
    env.commit_randomness(1, H, H)
    reverts("WrongPhase", env.reveal_beacon, 1, BEACON)
    reverts("WrongPhase", env.start_round, 1, H, 3)
    start(env, 0)
    reverts("AlreadySet", env.commit_randomness, 0, H, H)
    reverts("WrongPhase", env.start_round, 0, H, 3)


def test_reveals_and_submission_deadline():
    env = setup()
    c, other = env.clients
    start(env, 0, 3)
    reverts("WrongPhase", env.submit_noisy, 0, H, AUDIT, URI, sender=c)
    reverts("InvalidReveal", env.reveal_beacon, 0, AUDIT)
    env.reveal_beacon(0, BEACON)
    reverts("AlreadySet", env.reveal_beacon, 0, BEACON)
    reverts("WrongPhase", env.reveal_audit, 0, AUDIT)
    reverts("WrongPhase", env.submit_aggregate, 0, H, URI, 4, [])
    receipt, gas, ms = env.submit_noisy(0, H, AUDIT, URI, sender=c)
    assert receipt["blockNumber"] == env.round_info(0)["submitDeadline"] - 1
    assert gas == receipt["gasUsed"] and ms >= 0
    assert env.gas_log[-1]["calldata_bytes"] == 196
    reverts("WrongPhase", env.submit_noisy, 0, H, AUDIT, URI, sender=other)
    reach(env, 0, "submitDeadline")
    assert not env.is_audited(0, c)
    reverts("InvalidReveal", env.reveal_audit, 0, BEACON)
    env.reveal_audit(0, AUDIT)
    assert env.is_audited(0, c)
    start(env, 1, 1)
    reverts("WrongPhase", env.reveal_beacon, 1, BEACON)


def test_submission_charges_once_and_stores_trace():
    env = setup()
    c = env.clients[0]
    start(env, 0)
    env.reveal_beacon(0, BEACON)
    env.submit_noisy(0, H, AUDIT, URI, sender=c)
    reverts("AlreadySet", env.submit_noisy, 0, H, BEACON, URI, sender=c)
    assert env.contract.functions.dataRoots(c).call() == H
    assert env.contract.functions.submissions(0, c).call()[1:] == [H, AUDIT, URI]
    assert env.participants(0) == [c]
    assert env.spent_vector(c) == [100]


def test_audit_sample_over_200_clients():
    env = ChainEnv(200)
    env.set_coordinator(env.coordinator)
    env.set_budget(2, 1, 100_000, 1, (100,), (100, 100))
    env.set_audit_policy(Web3.keccak(text="test-policy"))
    # Round 1 exercises nonzero uint32 encoding. Selection is independent of enrollment.
    start(env, 0)
    start(env, 1)
    reach(env, 1, "submitDeadline")
    env.reveal_audit(1, AUDIT)
    selected = [c for c in env.clients if env.is_audited(1, c)]
    assert selected == [
        c
        for c in env.clients
        if int.from_bytes(Web3.keccak(AUDIT + (1).to_bytes(4, "big") + bytes.fromhex(c[2:])), "big")
        % 1_000_000
        < 100_000
    ]
    assert 10 <= len(selected) <= 32


def test_failed_audit_invalidates_and_suspends():
    env = setup()
    c, other = env.clients
    start(env, 0)
    env.reveal_beacon(0, BEACON)
    env.submit_noisy(0, H, AUDIT, URI, sender=c)
    reverts("NotAudited", env.report_audit, 0, c, False)
    reach(env, 0, "submitDeadline")
    env.reveal_audit(0, AUDIT)
    reverts("WrongPhase", env.report_audit, 0, other, False)
    env.report_audit(0, c, False)
    reverts("WrongPhase", env.report_audit, 0, c, True)
    assert env.contract.functions.suspended(c).call()
    assert env.contract.functions.submissions(0, c).call()[0] == 3
    assert env.participants(0) == [c]
    assert env.spent_vector(c) == [100]
    start(env, 1)
    env.reveal_beacon(1, BEACON)
    reverts("Unauthorized", env.submit_noisy, 1, H, AUDIT, URI, sender=c)
    env.submit_noisy(1, H, AUDIT, URI, sender=other)


def test_challenge_quorum_and_validator_snapshot():
    env = setup()
    c, other = env.clients
    v0, v1, v2, v3 = env.validators
    start(env, 0)
    reach(env, 0, "submitDeadline")
    env.reveal_audit(0, AUDIT)
    env.submit_aggregate(0, H, URI, 6, [])
    assert env.round_info(0)["quorum"] == 3
    reverts("WrongPhase", env.vote_challenge, 0, True, sender=v0)
    env.challenge_aggregate(0, AUDIT, sender=c)
    reverts("AlreadySet", env.challenge_aggregate, 0, BEACON, sender=other)
    reverts("Unauthorized", env.vote_challenge, 0, True, sender=c)
    env.add_validator(other)
    reverts("Unauthorized", env.vote_challenge, 0, True, sender=other)
    env.vote_challenge(0, False, sender=v3)
    env.vote_challenge(0, True, sender=v0)
    reverts("AlreadySet", env.vote_challenge, 0, True, sender=v0)
    env.vote_challenge(0, True, sender=v1)
    assert not env.round_info(0)["aggregateInvalid"]
    receipt, _, _ = env.vote_challenge(0, True, sender=v2)
    info = env.round_info(0)
    assert receipt["blockNumber"] == info["challengeDeadline"]
    assert info["invalidVotes"] == 3 and info["aggregateInvalid"]
    assert (
        env.contract.events.AggregateInvalidated().process_receipt(receipt, errors=DISCARD)[0][
            "args"
        ]["t"]
        == 0
    )
    reverts("WrongPhase", env.vote_challenge, 0, True, sender=v3)


def test_late_challenge_rejected():
    env = setup()
    start(env, 0)
    reach(env, 0, "submitDeadline")
    env.reveal_audit(0, AUDIT)
    env.submit_aggregate(0, H, URI, 1, [])
    reach(env, 0, "challengeDeadline")
    reverts("WrongPhase", env.challenge_aggregate, 0, AUDIT, sender=env.validators[0])


def test_aggregate_audit_gate_and_exact_inclusion():
    env = setup(3)
    start(env, 0, 8)
    env.reveal_beacon(0, BEACON)
    for c in env.clients:
        env.submit_noisy(0, H, AUDIT, URI, sender=c)
    reach(env, 0, "submitDeadline")
    reverts("WrongPhase", env.submit_aggregate, 0, H, URI, 10, env.clients)
    env.reveal_audit(0, AUDIT)
    reverts("AuditPending", env.submit_aggregate, 0, H, URI, 10, env.clients)
    env.report_audit(0, env.clients[0], False)
    env.report_audit(0, env.clients[1], True)
    reverts("AuditPending", env.submit_aggregate, 0, H, URI, 10, env.clients[1:])
    env.report_audit(0, env.clients[2], True)
    included = env.clients[1:]
    for wrong in (env.clients, included[:1], included[::-1], included + included[:1], []):
        reverts("InvalidParameters", env.submit_aggregate, 0, H, URI, 10, wrong)
    receipt, _, _ = env.submit_aggregate(0, H, URI, 10, included)
    # Solidity packed address[] elements are each padded to 32 bytes.
    digest = Web3.keccak(b"".join(bytes.fromhex(c[2:]).rjust(32, b"\x00") for c in included))
    assert env.round_info(0)["hIncluded"] == digest
    event = env.contract.events.AggregateSubmitted().process_receipt(receipt, errors=DISCARD)[0]
    assert event["args"]["hIncluded"] == digest


def test_aggregate_unaudited_submitted_clients_still_required():
    env = setup(ppm=0)
    start(env, 0)
    env.reveal_beacon(0, BEACON)
    for c in env.clients:
        env.submit_noisy(0, H, AUDIT, URI, sender=c)
    reach(env, 0, "submitDeadline")
    env.reveal_audit(0, AUDIT)
    reverts("InvalidParameters", env.submit_aggregate, 0, H, URI, 10, env.clients[:1])
    env.submit_aggregate(0, H, URI, 10, env.clients)
