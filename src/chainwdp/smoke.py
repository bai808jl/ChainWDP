"""Small synthetic training and replay check without downloaded data."""

from secrets import token_bytes

import numpy as np
import torch

from .crypto import ecvrf
from .protocol import Cheat, data_tree, vrf_input
from .runner import MedicalRunner, audit_upload, configure_torch


def check(device="cpu"):
    configure_torch()
    torch.manual_seed(42)
    X = torch.randn(16, 3, 28, 28)
    Y = torch.arange(16) % 8
    ids = torch.arange(16)
    c = dict(
        dataset="bloodmnist",
        seed=42,
        rounds=2,
        local_steps=5,
        batch_size=4,
        learning_rate=0.0125,
        learning_rate_floor=0.1,
        clip=8.0,
        wasserstein=0.1,
        kappa=0.5,
        coverage_floor=0.5,
    )
    a = dict(z=2.0, client_sizes=[16])
    runner = MedicalRunner(c, a, (X, Y), (X[:8], Y[:8]), device)
    weights = {k: v.detach().clone() for k, v in runner.model.named_parameters()}
    start = runner.flatten(weights)
    sk, pk = ecvrf.keygen()
    beacon = token_bytes(32)
    proof = ecvrf.prove(sk, vrf_input(0, beacon))
    key = pk, beacon, proof, ecvrf.proof_to_hash(proof)
    salts = [token_bytes(32) for _ in ids]
    tree = data_tree(X.numpy(), Y.numpy(), ids.numpy(), salts)
    spec = dict(p=1.0, k=5, policy="uniform")
    for cheat, expected in [(Cheat(), True), (Cheat(noise_scale=0.5, segments=(3,)), False)]:
        upload = runner.local_train(weights, X, Y, [ids], 0, [key[-1]], [cheat])[0][0]
        passed, reasons, stats = audit_upload(
            runner, upload, start, X, Y, ids, 0, 0, key, tree, salts, token_bytes(32), spec, 8.0
        )
        if passed != expected:
            raise AssertionError(f"Unexpected audit decision: {reasons}")
        if len(stats["selected_segments"]) != 5 or not np.isfinite(upload.checkpoints[-1]).all():
            raise AssertionError("Incomplete replay")
    return dict(honest_replay="passed", reduced_noise="detected", device=str(device))
