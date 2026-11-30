"""Seeded DP-SGD and checkpoint replay for a trusted prototype auditor."""

import math
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from .crypto import ecvrf, noise
from . import merkle
from .regularizer import RegularizedModel
from .audit_policy import segment_costs, select_fee_balanced


def vrf_input(t, beacon):
    return b"ChainWDP" + t.to_bytes(8, "big") + beacon


def _seed(beta, domain, i):
    return sha256(beta + domain + i.to_bytes(8, "big")).digest()


def _rng(seed):
    return np.random.Generator(np.random.PCG64(noise.seed_from_beta(seed)))


def model_hash(flat):
    return sha256(flat.astype("<f4", copy=False).tobytes()).digest()


def quantized_delta(final, start):
    return noise.quantize(final.astype(np.float64) - start.astype(np.float64))


def aggregate(start, updates, momentum, smom=0, slr=1):
    """Sum integer uploads before dequantizing. Skip empty rounds."""
    if not updates:
        return start.copy(), momentum
    total = np.zeros(start.shape, dtype=np.int64)
    for q in updates:
        added = total + q
        if np.any(((total ^ added) & (q ^ added)) < 0):
            raise OverflowError("aggregate exceeds int64 range")
        total = added
    momentum = smom * momentum + noise.dequantize(total) / len(updates)
    return (start + slr * momentum).astype(np.float32), momentum


def data_tree(X, Y, indices, salts):
    return merkle.Tree(
        merkle.record_leaf(i, X[i], Y[i], salt) for i, salt in zip(indices, salts, strict=True)
    )


@dataclass(frozen=True)
class Cheat:
    segments: tuple[int, ...] | None = None
    noise_scale: float = 1.0
    noclip: bool = False
    own_batches: bool = False
    swap_final: bool = False
    frac_steps: float = 1.0
    seg_count: int = 0
    noise_shape: float = 1.0
    update_scale: float = 1.0

    def __post_init__(self):
        if not math.isfinite(self.update_scale) or self.update_scale <= 0:
            raise ValueError("invalid update scale")
        if (
            not isinstance(self.seg_count, int)
            or self.seg_count < 0
            or not 0 <= self.noise_shape <= math.sqrt(2)
            or not 0 <= self.frac_steps <= 1
            or not math.isfinite(self.noise_scale)
            or self.noise_scale < 0
        ):
            raise ValueError("invalid cheating parameters")


def cheated_segments(cheat, beta, t, R, seg):
    H = math.ceil(R / seg)
    if cheat.segments is not None:
        if any(type(j) is not int or not 0 <= j < H for j in cheat.segments):
            raise ValueError("invalid attack segment")
        return sorted(set(cheat.segments))
    if cheat.seg_count:
        if cheat.seg_count > H - 1:
            raise ValueError("seg_count exceeds early segments")
        return sorted(
            map(
                int,
                _rng(_seed(beta, b"cheat-seg", t)).choice(H - 1, cheat.seg_count, replace=False),
            )
        )
    if cheat.noise_shape != 1 or cheat.noclip or cheat.own_batches:
        return list(range(H))
    if cheat.swap_final:
        return [H - 1]
    if cheat.noise_scale != 1:
        steps = _rng(_seed(beta, b"cheat", t)).choice(
            R, math.ceil(cheat.frac_steps * R), replace=False
        )
        return sorted({int(i) // seg for i in steps})
    return []


def select_segments(audit_seed, client, segments, replay_k):
    if segments < 1 or replay_k < 1:
        raise ValueError("positive segment and replay counts required")
    rng = _rng(sha256(audit_seed + client).digest())
    sampled = rng.choice(segments - 1, min(max(replay_k - 1, 0), segments - 1), replace=False)
    return [segments - 1, *map(int, sampled)]


def variance_ratio(q, *, lr, z, clip, B, kappa, t, T, R):
    predicted = sum((lr * z * clip / B * math.exp(-kappa * t * s / (T * R))) ** 2 for s in range(R))
    return float(np.var(noise.dequantize(q).astype(np.float64)) / predicted)


def budget_allows(spent, cost, cap):
    return bool(np.any((cap > 0) & (spent + cost <= cap)))


@dataclass
class Upload:
    checkpoints: list[np.ndarray]
    trace: merkle.Tree
    q: np.ndarray
    h_noisy: bytes


class TraceRunner(RegularizedModel):
    def __init__(
        self,
        model,
        lr,
        clip,
        B,
        E,
        lam,
        z,
        kappa,
        T,
        *,
        reg_outside=False,
        seg=10,
        prg="torch",
        reg="l2",
        mu_w2=0.0,
        lr_decay=1.0,
    ):
        if reg not in ("l2", "w2", "mix"):
            raise ValueError("TraceRunner supports l2, w2, or mix")
        super().__init__(
            model,
            lr,
            clip,
            B,
            E,
            lam,
            reg,
            True,
            z,
            kappa,
            T,
            mu_w2=mu_w2,
            reg_outside=reg_outside,
            lr_decay=lr_decay,
        )
        if seg < 1 or prg not in ("torch", "numpy"):
            raise ValueError("require positive seg and a supported PRG")
        self.seg, self.prg = seg, prg
        self.device = next(model.parameters()).device
        self.shapes = [p.shape for p in model.parameters()]
        self.sizes = [p.numel() for p in model.parameters()]
        self.dim = sum(self.sizes)

        def sample_loss(p, x, y):
            return F.cross_entropy(functional_call(model, p, (x.unsqueeze(0),)), y.unsqueeze(0))

        # Vectorize samples during replay without an outer client vmap.
        self.single_grad = vmap(grad(sample_loss), in_dims=(None, 0, 0))

    def flatten(self, p):
        return (
            torch.cat([p[k].detach().reshape(-1) for k in self.names])
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    def unflatten(self, flat):
        """Copy a flat model (or batch of models) into named tensors."""
        x = torch.tensor(flat, dtype=torch.float32, device=self.device)
        return {
            k: piece.reshape((*x.shape[:-1], *shape))
            for k, piece, shape in zip(
                self.names, x.split(self.sizes, dim=-1), self.shapes, strict=True
            )
        }

    @torch.no_grad()
    def local_train(self, wg, X, Y, cidx, t, betas, cheats=None):
        """Train selected clients and commit their checkpoints and quantized updates."""
        start = self.flatten(wg)
        cheats = [Cheat()] * len(betas) if cheats is None else cheats
        begun = perf_counter()
        trace_cheats = [Cheat() if c.swap_final else c for c in cheats]
        checkpoints = self._train(start, X, Y, cidx, betas, t, trace_cheats, True)
        swap = [j for j, c in enumerate(cheats) if c.swap_final]
        if swap:
            final = self._train(
                start,
                X,
                Y,
                cidx[swap],
                [betas[j] for j in swap],
                t,
                [Cheat(noise_scale=0)] * len(swap),
                False,
            )[-1]
            checkpoints[-1][swap] = final
        train_s = perf_counter() - begun
        begun = perf_counter()
        uploads = []
        for j in range(len(betas)):
            ckpts = [ckpt[j] for ckpt in checkpoints]
            trace = merkle.Tree(map(model_hash, ckpts))
            if cheats[j].update_scale != 1:
                ckpts[-1] = (start + cheats[j].update_scale * (ckpts[-1] - start)).astype(
                    np.float32
                )
                trace = merkle.Tree(map(model_hash, ckpts))
            q = quantized_delta(ckpts[-1], start)
            uploads.append(Upload(ckpts, trace, q, noise.digest(q)))
        return uploads, {"train": train_s, "trace_hashing": perf_counter() - begun}


def audit_client(
    runner,
    *,
    start,
    checkpoints,
    trace_root,
    trace_proof,
    beta,
    pi,
    pk,
    t,
    beacon,
    q,
    h_noisy,
    X,
    Y,
    indices,
    data_root,
    data_proof,
    salts,
    audit_seed,
    client,
    replay_k=2,
    tol=1e-4,
    diag_all_segments=False,
    audit_policy="uniform",
    audit_p=1.0,
    coverage_floor=0.5,
    audit_order=8.0,
):
    """Replay the last and sampled earlier segments using committed records.

    The auditor has trusted client identity, enrollment key and dataset layout.
    pi/beta, records and salts arrive over a private client-to-auditor channel.
    They must never be published in result JSON or logs.
    Proofs are supplied by position. X/Y are the actual tensors used for replay.
    """
    stats = {"max_diff": {}, "time": dict(vrf=0.0, merkle=0.0, replay=0.0)}
    reasons = []
    begun = perf_counter()
    ok, derived = ecvrf.verify(pk, pi, vrf_input(t, beacon))
    stats["time"]["vrf"] = perf_counter() - begun
    if not ok or derived != beta:
        return False, ["VRF proof or beta mismatch"], stats
    R = (
        runner.step_count(len(indices))
        if hasattr(runner, "step_count")
        else runner.E * (len(indices) // runner.B)
    )
    segments = math.ceil(R / runner.seg)
    if (
        segments < 1
        or len(checkpoints) != segments + 1
        or any(
            c.shape != start.shape or c.dtype != np.float32 or not np.isfinite(c).all()
            for c in checkpoints
        )
    ):
        return False, ["invalid checkpoints"], stats
    try:
        upload_ok = (
            q.dtype == np.int64
            and noise.digest(q) == h_noisy
            and np.array_equal(q, quantized_delta(checkpoints[-1], start))
        )
    except OverflowError:
        upload_ok = False
    if not upload_ok:
        reasons.append("upload commitment mismatch")
    if model_hash(checkpoints[0]) != model_hash(start):
        reasons.append("starting model mismatch")
    begun = perf_counter()
    if not merkle.verify(trace_root, model_hash(start), 0, trace_proof(0)):
        reasons.append("starting model proof invalid")
    stats["time"]["merkle"] += perf_counter() - begun
    if reasons:
        return False, reasons, stats

    if audit_policy == "uniform":
        selected = select_segments(audit_seed, client, segments, replay_k)
        marginal = min(replay_k - 1, segments - 1) / (segments - 1) if segments > 1 else 0.0
        probabilities = [marginal] * (segments - 1) + [1.0]
    elif audit_policy in ("fee_balanced", "fee_proportional"):
        weights = (
            runner.audit_weights(t, R, audit_order)
            if hasattr(runner, "audit_weights")
            else segment_costs(
                runner.z,
                runner.kappa,
                t,
                runner.T,
                R,
                runner.B / len(indices),
                runner.seg,
                audit_order,
            )
        )
        selected, probabilities = select_fee_balanced(
            audit_seed, client, weights, replay_k, audit_p, coverage_floor, policy=audit_policy
        )
        stats["segment_fees"] = weights.tolist()
        probabilities = probabilities.tolist()
    elif audit_policy == "pol_top":
        # PoL-style checkpoint-distance ranking, with no mandatory-last adaptation.
        # This reproduces the selection rule, not the entire PoL protocol.
        distances = [
            float(np.linalg.norm(checkpoints[j + 1] - checkpoints[j])) for j in range(segments)
        ]
        selected = list(map(int, np.argsort(-np.asarray(distances), kind="stable")[:replay_k]))
        probabilities = [float(j in selected) for j in range(segments)]
        stats["segment_distances"] = distances
    else:
        raise ValueError("unknown replay policy")
    stats["audit_policy"] = audit_policy
    stats["selected_segments"] = selected
    stats["segment_probabilities"] = probabilities
    batches = runner.batch_positions(beta, len(indices))
    indices = np.asarray(indices)
    verified = set()
    for j in selected:
        first, end = j * runner.seg, min((j + 1) * runner.seg, R)
        segment = batches[first:end]
        begun = perf_counter()
        trace_ok = all(
            merkle.verify(trace_root, model_hash(checkpoints[i]), i, trace_proof(i))
            for i in (j, j + 1)
        )
        positions = sorted({int(x) for batch in segment for x in batch} - verified)
        ids = indices[positions]
        xs, ys = X[ids].cpu().numpy(), Y[ids].cpu().numpy()
        data_ok = all(
            merkle.verify(data_root, merkle.record_leaf(i, x, y, salts[pos]), pos, data_proof(pos))
            for pos, i, x, y in zip(positions, ids, xs, ys, strict=True)
        )
        stats["time"]["merkle"] += perf_counter() - begun
        if not trace_ok or not data_ok:
            reasons.append(f"segment {j}: {'checkpoint' if not trace_ok else 'data'} proof invalid")
            continue
        verified.update(positions)
        begun = perf_counter()
        actual = runner.replay(
            start, checkpoints[j], X, Y, [indices[batch] for batch in segment], beta, t, first, R
        )
        diff = float(np.max(np.abs(actual - checkpoints[j + 1])))
        stats["time"]["replay"] += perf_counter() - begun
        stats["max_diff"][j] = diff if math.isfinite(diff) else None
        if not math.isfinite(diff) or diff > tol:
            reasons.append(f"segment {j}: replay mismatch")
    stats["records_verified"] = len(verified)
    if diag_all_segments:
        stats["diag"] = []
        stats["checkpoint_bytes"] = runner.dim * 4
        stats["record_bytes"] = int(X[0].numel() * X.element_size() + Y.element_size() + 8 + 32)
        stats["H"] = segments
        for j in range(segments):
            first, end = j * runner.seg, min((j + 1) * runner.seg, R)
            positions = sorted({int(x) for batch in batches[first:end] for x in batch})
            begun = perf_counter()
            actual = runner.replay(
                start,
                checkpoints[j],
                X,
                Y,
                [indices[batch] for batch in batches[first:end]],
                beta,
                t,
                first,
                R,
            )
            diff = float(np.max(np.abs(actual - checkpoints[j + 1])))
            stats["diag"].append(
                dict(
                    max_diff=diff if math.isfinite(diff) else None,
                    replay_seconds=perf_counter() - begun,
                    n_records=len(positions),
                    record_positions=positions,
                    step_norm=float(np.linalg.norm(checkpoints[j + 1] - checkpoints[j])),
                )
            )
    return not reasons, reasons, stats
