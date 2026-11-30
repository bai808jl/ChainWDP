"""Federated training with admission accounting and confidential replay."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import functional_call, grad, vmap

from . import resident
from .data import INFO, load_data, partition
from .material import Material
from .metrics import metrics
from .models import SmallCNN
from .privacy import build_account
from .protocol import Cheat, aggregate, audit_client, budget_allows, model_hash
from .storage import checkpoint_read, checkpoint_write, save_npz, write_state
from .training import PoissonRunner


def configure_torch(threads=2):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


class MedicalRunner(PoissonRunner):
    _noise = resident.resident_noise
    _train = resident.resident_train
    replay = resident.resident_replay

    def __init__(self, config, account, train, validation, device):
        torch.manual_seed(config["seed"])
        classes = INFO[config["dataset"]]["classes"]
        super().__init__(
            SmallCNN(classes).to(device),
            config["learning_rate"],
            config["clip"],
            config["batch_size"],
            1,
            config["wasserstein"],
            account["z"],
            config["kappa"],
            config["rounds"],
            seg=1,
            public_n=min(account["client_sizes"]),
            local_steps=config["local_steps"],
            reg="w2",
            mu_w2=0.0,
            reg_outside=False,
        )
        self.config, self.account = config, account
        self._resident_xy = tuple(t.to(device) for t in train)
        self._resident_validation = tuple(t.to(device) for t in validation)
        self._noise_key, self._noise_batch = None, None
        labels = validation[1].numpy()
        prior = np.bincount(labels, minlength=classes) / len(labels)
        if np.any(prior <= 0):
            raise ValueError("Public validation split must contain every class")
        self.public_prior = prior.tolist()
        log_prior = torch.as_tensor(prior, device=device, dtype=torch.float32).log()

        def loss(params, x, y):
            logits = functional_call(self.model, params, (x.unsqueeze(0),)) + log_prior
            return torch.nn.functional.cross_entropy(logits, y.unsqueeze(0), reduction="sum")

        self.single_grad = vmap(grad(loss), in_dims=(None, 0, 0))

    def _variable_step(self, p, wg, xb, yb, beta, t, s, R, *args, **kwargs):
        floor = self.config["learning_rate_floor"]
        factor = floor + (1 - floor) * (1 + math.cos(math.pi * t / max(1, self.T - 1))) / 2
        self.lr = self.config["learning_rate"] * factor
        return super()._variable_step(p, wg, xb, yb, beta, t, s, R, *args, **kwargs)

    def audit_weights(self, t, R, order):
        return np.asarray(
            self.account["clients"][str(self.public_n)]["schedule"][t]["effective_weights"]
        )


def chosen(challenge, client, probability):
    identity = int(client).to_bytes(8, "big")
    value = int.from_bytes(sha256(b"client" + challenge + identity).digest(), "big")
    return value / 2**256 < probability


def attack_segment(profile, t, start, local_steps):
    if profile == "none" or t < start:
        return None
    first = min(3, local_steps - 1)
    if profile == "fixed":
        return first
    if profile == "rotating":
        return (first + t - start) % local_steps
    raise ValueError(f"Unknown attack profile: {profile}")


def audit_upload(
    runner, upload, start, X, Y, ids, t, identity, key, tree, salts, challenge, spec, order
):
    pk, beacon, proof, beta = key
    return audit_client(
        runner,
        start=start,
        checkpoints=upload.checkpoints,
        trace_root=upload.trace.root,
        trace_proof=upload.trace.proof,
        beta=beta,
        pi=proof,
        pk=pk,
        t=t,
        beacon=beacon,
        q=upload.q,
        h_noisy=upload.h_noisy,
        X=X,
        Y=Y,
        indices=ids.numpy(),
        data_root=tree.root,
        data_proof=tree.proof,
        salts=salts,
        audit_seed=challenge,
        client=int(identity).to_bytes(8, "big"),
        replay_k=spec["k"],
        audit_policy=spec["policy"],
        audit_p=spec["p"],
        coverage_floor=runner.config["coverage_floor"],
        audit_order=order,
    )


def source_digest():
    root = Path(__file__).resolve().parent
    h = sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(path.relative_to(root).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def run(
    config, data_dir, output_dir, *, method="chainwdp", attack="none", device="cpu", resume=False
):
    """Run one independent training job; store only public output and checkpoints."""
    configure_torch()
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError("Output directory is not empty; use a new directory or --resume")
    output.mkdir(parents=True, exist_ok=True)
    X, Y, Xv, Yv, Xt, Yt = load_data(config["dataset"], data_dir)
    ids = partition(
        Y.numpy(), config["institutions"], config["partition_seed"], config["partition_alpha"]
    )
    account = build_account(config, list(map(len, ids)), method)
    runner = MedicalRunner(config, account, (X, Y), (Xv, Yv), device)
    identity = dict(
        config=config,
        method=method,
        attack=attack,
        device=str(device),
        source=source_digest(),
        data=INFO[config["dataset"]]["sha256"],
    )
    fingerprint = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    suite = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    material = Material(suite, context=str(output.resolve()))
    started = time.perf_counter()
    checkpoint = output / "checkpoint.npz"
    result_file = output / "run.json"
    try:
        if result_file.exists():
            previous = json.loads(result_file.read_text(encoding="utf-8"))
            if previous["fingerprint"] != fingerprint:
                raise ValueError("Output belongs to another configuration")
            return previous
        trees, salts = material.trees_for(X, Y, ids, config["seed"])
        weights = {k: v.detach().clone() for k, v in runner.model.named_parameters()}
        final = runner.flatten(weights)
        momentum = np.zeros(runner.dim)
        state = dict(
            rows=[],
            curve=[],
            spent=np.zeros((len(ids), len(account["caps"])), dtype=np.int64).tolist(),
            excluded=[],
            initial_hash=model_hash(final).hex(),
        )
        if resume and checkpoint.exists():
            final, momentum, state = checkpoint_read(checkpoint, fingerprint)
            weights = runner.unflatten(final)
        spent = np.asarray(state["spent"], dtype=np.int64)
        caps = np.asarray(account["caps"])
        excluded = set(state["excluded"])
        for t in range(len(state["rows"]), config["rounds"]):
            start = runner.flatten(weights)
            active = [
                i
                for i in range(len(ids))
                if i not in excluded
                and budget_allows(
                    spent[i], np.asarray(account["clients"][str(len(ids[i]))]["costs"][t]), caps
                )
            ]
            segment = attack_segment(attack, t, config["rounds"] // 2, config["local_steps"])
            uploads, keys, commitments = {}, {}, []
            for i in active:
                runner.public_n = len(ids[i])
                keys[i] = material.key(config["seed"], t, i)
                cheat = (
                    Cheat(noise_scale=config["min_noise_ratio"], segments=(segment,))
                    if i == 0 and segment is not None
                    else Cheat()
                )
                uploads[i] = runner.local_train(weights, X, Y, [ids[i]], t, [keys[i][-1]], [cheat])[
                    0
                ][0]
            for i, upload in uploads.items():
                commitments.append(dict(client=i, digest=material.commit(t, i, upload, start)))
                spent[i] += np.asarray(account["clients"][str(len(ids[i]))]["costs"][t])
            checked, invalid = [], []
            for i in active:
                runner.public_n = len(ids[i])
                spec = account["clients"][str(len(ids[i]))]["schedule"][t]
                challenge = material.audit_key(config["seed"], t, i)
                if not chosen(challenge, i, spec["p"]):
                    continue
                passed, reasons, stats = audit_upload(
                    runner,
                    uploads[i],
                    start,
                    X,
                    Y,
                    ids[i],
                    t,
                    i,
                    keys[i],
                    trees[i],
                    salts[i],
                    challenge,
                    spec,
                    account["order"],
                )
                checked.append(
                    dict(
                        client=i,
                        passed=bool(passed),
                        reasons=reasons,
                        segments=stats["selected_segments"],
                    )
                )
                if not passed:
                    invalid.append(i)
                    excluded.add(i)
            included = [i for i in active if i not in invalid]
            final, momentum = aggregate(start, [uploads[i].q for i in included], momentum)
            weights = runner.unflatten(final)
            state["rows"].append(
                dict(
                    t=t,
                    active=active,
                    included=included,
                    invalid=invalid,
                    checked=checked,
                    commitments=commitments,
                    attack_segment=segment,
                    model_hash=model_hash(final).hex(),
                )
            )
            if (t + 1) % config["monitor_every"] == 0 or t + 1 == config["rounds"]:
                validation = metrics(
                    runner,
                    weights,
                    *runner._resident_validation,
                    INFO[config["dataset"]]["classes"],
                )
                state["curve"].append(dict(round=t + 1, **validation))
                print(
                    f"round={t + 1} accuracy={validation['accuracy']:.3f} macro_f1={validation['macro_f1']:.3f}",
                    flush=True,
                )
            if (t + 1) % config["checkpoint_every"] == 0 or t + 1 == config["rounds"]:
                state["spent"], state["excluded"] = spent.tolist(), sorted(excluded)
                checkpoint_write(checkpoint, final, momentum, state, fingerprint)
        result = dict(
            fingerprint=fingerprint,
            config=config,
            method=method,
            attack=attack,
            accounting=account,
            randomness=material.public(),
            public_prior=runner.public_prior,
            **state,
            test_metrics=metrics(runner, weights, Xt, Yt, INFO[config["dataset"]]["classes"]),
            wall_seconds=time.perf_counter() - started,
        )
        save_npz(output / "model.npz", model=final)
        write_state(result_file, result)
        return result
    finally:
        material.close()
