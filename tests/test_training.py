import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from chainwdp.cli import read_config
from chainwdp.data import partition
from chainwdp.privacy import build_account, step_fees
from chainwdp.risk import cumulative_plan, schedule_value
from chainwdp.runner import attack_segment, chosen
from chainwdp.smoke import check
from chainwdp.storage import checkpoint_read, checkpoint_write
from chainwdp.training import normal_draws, uniforms


def test_private_draws_and_empty_poisson_support():
    seed = b"test" * 8
    draws = normal_draws(seed, 10000)
    assert np.array_equal(draws, normal_draws(seed, 10000))
    assert abs(draws.mean()) < 0.04 and abs(draws.var() - 1) < 0.06
    assert np.all((uniforms(seed, 1000) > 0) & (uniforms(seed, 1000) < 1))


def test_partition_uses_each_record_once():
    labels = np.arange(103) % 8
    rows = partition(labels, users=10)
    assert np.array_equal(np.sort(np.concatenate(rows)), np.arange(103))
    assert max(map(len, rows)) - min(map(len, rows)) == 1
    assert all(torch.equal(a, b) for a, b in zip(rows, partition(labels), strict=True))


def test_cumulative_policy_matches_independent_value_recursion():
    weights = np.exp(np.random.default_rng(7).normal(size=(8, 5)))
    plan = cumulative_plan(weights)
    joint = np.array([row["p"] * np.array(row["probabilities"]) for row in plan["rows"]])
    assert np.allclose(schedule_value(weights, joint), [row["value"] for row in plan["rows"]])
    assert all(row["p"] * row["k"] <= 1.5 for row in plan["rows"])
    assert schedule_value(weights, np.ones_like(weights)) == [0.0] * len(weights)


def test_replacement_account_and_conservative_ledger():
    config = read_config(Path(__file__).parents[1] / "configs/bloodmnist.json")
    config.update(rounds=3, batch_size=4)
    account = build_account(config, [20, 21])
    assert account["certificate"]["epsilon"] <= config["epsilon"] + 1e-7
    assert account["certificate"]["delta"] <= config["delta"] * (1 + 1e-7)
    for client in account["clients"].values():
        assert np.all(np.array(client["costs"]) >= client["actual_costs"])
        assert np.all(np.array(client["costs"]) / 1e9 >= np.array(client["fees"]))


def test_fixed_and_rotating_attack_positions():
    assert attack_segment("fixed", 99, 100, 5) is None
    assert [attack_segment("fixed", t, 100, 5) for t in range(100, 105)] == [3] * 5
    assert [attack_segment("rotating", t, 100, 5) for t in range(100, 105)] == [3, 4, 0, 1, 2]
    assert attack_segment("none", 150, 100, 5) is None
    assert chosen(b"x", 0, 1) and not chosen(b"x", 0, 0)


def test_training_replay_and_reduced_noise_detection():
    assert check()["reduced_noise"] == "detected"


def test_checkpoint_rejects_another_configuration(tmp_path):
    path = tmp_path / "state.npz"
    model = np.arange(5, dtype=np.float32)
    checkpoint_write(path, model, np.zeros(5), {"next_round": 3}, "config-a")
    loaded, _, state = checkpoint_read(path, "config-a")
    assert np.array_equal(loaded, model) and state["next_round"] == 3
    with pytest.raises(AssertionError):
        checkpoint_read(path, "config-b")


@pytest.mark.skipif(os.name != "nt", reason="Persistent keys use Windows DPAPI")
def test_commitment_survives_restart_and_prevents_replacement(tmp_path):
    from chainwdp.crypto import noise
    from chainwdp.material import Material
    from chainwdp.merkle import Tree
    from chainwdp.protocol import Upload, model_hash

    start = np.zeros(2, dtype=np.float32)
    q = np.zeros(2, dtype=np.int64)
    upload = Upload(
        [start, start], Tree([model_hash(start), model_hash(start)]), q, noise.digest(q)
    )
    first = Material("test", "context", tmp_path)
    with pytest.raises(RuntimeError):
        first.audit_key(1, 0)
    first.commit(0, 0, upload, start)
    challenge = first.audit_key(1, 0)
    key = first.key(1, 0)
    first.close()
    reopened = Material("test", "context", tmp_path)
    try:
        assert reopened.audit_key(1, 0) == challenge
        assert reopened.key(1, 0) == key
        upload.q = np.ones(2, dtype=np.int64)
        with pytest.raises(ValueError):
            reopened.commit(0, 0, upload, start)
    finally:
        reopened.close()


@pytest.mark.skipif(os.name != "nt", reason="Persistent keys use Windows DPAPI")
def test_federated_run_exclusion_and_exact_restart(tmp_path, monkeypatch):
    from chainwdp import runner, material

    config = read_config(Path(__file__).parents[1] / "configs/bloodmnist.json")
    config.update(rounds=2, batch_size=4, institutions=2, monitor_every=1, checkpoint_every=1)
    torch.manual_seed(19)
    X, Y = torch.randn(32, 3, 28, 28), torch.arange(32) % 8
    monkeypatch.setattr(runner, "load_data", lambda *args: (X, Y, X[:8], Y[:8], X[-8:], Y[-8:]))
    monkeypatch.setattr(material, "private_directory", lambda: tmp_path / "private")
    original = runner.run(
        config, tmp_path, tmp_path / "complete", method="full_replay", attack="rotating"
    )
    assert original["rows"][0]["invalid"] == []
    assert original["rows"][1]["invalid"] == [0]
    assert 0 not in original["rows"][1]["included"]
    assert original["excluded"] == [0]
    save = runner.checkpoint_write

    def interrupt(*args):
        save(*args)
        raise InterruptedError("test interruption after durable checkpoint")

    monkeypatch.setattr(runner, "checkpoint_write", interrupt)
    with pytest.raises(InterruptedError):
        runner.run(config, tmp_path, tmp_path / "resumed", method="full_replay", attack="rotating")
    monkeypatch.setattr(runner, "checkpoint_write", save)
    resumed = runner.run(
        config, tmp_path, tmp_path / "resumed", method="full_replay", attack="rotating", resume=True
    )
    assert original["rows"] == resumed["rows"]
    assert original["spent"] == resumed["spent"]
    assert original["test_metrics"] == resumed["test_metrics"]
