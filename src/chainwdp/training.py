"""Poisson sampling, clipped FedWDP steps and deterministic private replay."""

import math
from hashlib import shake_256
import numpy as np
import torch
from .protocol import TraceRunner, Cheat, _seed, cheated_segments
from .privacy import segment_weights


def uniforms(seed, n, domain=b"uniform"):
    raw = np.frombuffer(shake_256(domain + seed).digest(8 * n), dtype="<u8")
    return np.minimum(((raw >> 11).astype(np.float64) + 0.5) / 2**53, np.nextafter(1.0, 0.0))


def normal_draws(seed, n):
    m = (n + 1) // 2
    u = uniforms(seed, 2 * m, b"gaussian").reshape(2, m)
    radius = np.sqrt(-2 * np.log(u[0]))
    return np.r_[radius * np.cos(2 * np.pi * u[1]), radius * np.sin(2 * np.pi * u[1])][:n]


class PoissonRunner(TraceRunner):
    def __init__(
        self,
        *args,
        public_n,
        privacy_mode="poisson_replace",
        min_noise_ratio=0.5,
        local_steps=None,
        **kwargs,
    ):
        if privacy_mode != "poisson_replace" or public_n < 1:
            raise ValueError("invalid matched sampling mode")
        super().__init__(*args, **kwargs)
        if public_n < self.B:
            raise ValueError("public population must permit a training step")
        self.privacy_mode = privacy_mode
        self.public_n = public_n
        self.min_noise_ratio = min_noise_ratio
        if local_steps is not None and (
            privacy_mode != "poisson_replace" or type(local_steps) is not int or local_steps < 1
        ):
            raise ValueError("explicit local steps require Poisson sampling and a positive integer")
        self.local_steps = local_steps

    def step_count(self, n):
        if n != self.public_n:
            raise ValueError("public slot count cannot change during a run")
        return self.local_steps if self.local_steps is not None else self.E * (n // self.B)

    def batch_positions(self, beta, n, own=False):
        if n != self.public_n:
            raise ValueError("public slot count cannot change during a run")
        R = self.step_count(n)
        domain = b"own-batch" if own else b"private-batch"
        q = self.B / self.public_n
        return [np.flatnonzero(uniforms(_seed(beta, domain, s), n) < q) for s in range(R)]

    def _noise(self, beta, s):
        values = normal_draws(_seed(beta, b"private-noise", s), self.dim)
        return torch.as_tensor(values.astype(np.float32), device=self.device)

    def audit_weights(self, t, R, order):
        return segment_weights(
            self.z,
            self.kappa,
            t,
            self.T,
            R,
            self.B / self.public_n,
            self.E,
            self.seg,
            order,
            self.privacy_mode,
            self.min_noise_ratio,
        )

    def _variable_step(self, p, wg, xb, yb, beta, t, s, R, scale=1.0, noclip=False, shape=1.0):
        n = len(yb)
        rg = self.reg_grad(p, wg) if self.lam > 0 else None
        if n:
            g = self.single_grad(
                {k: p[k][0] for k in self.names}, xb.to(self.device), yb.to(self.device)
            )
            if rg is not None and not self.reg_outside:
                g = {k: g[k] + rg[k][0] for k in self.names}
            sq = sum(g[k].reshape(n, -1).square().sum(1) for k in self.names)
            fac = (
                torch.ones_like(sq) if noclip else 1.0 / torch.clamp(sq.sqrt() / self.clip, min=1.0)
            )
        std = self.z * self.clip / self.B * math.exp(-self.kappa * t * s / (self.T * R))
        draw = self._noise(beta, s)
        if shape != 1:
            draw[: self.dim // 2] *= shape
            draw[self.dim // 2 :] *= math.sqrt(2 - shape**2)
        for k, part in zip(self.names, draw.split(self.sizes), strict=True):
            # Public expected-size denominator, including an empty Poisson draw.
            total = (
                (g[k] * fac.reshape(n, *([1] * (g[k].ndim - 1)))).sum(0) / self.B
                if n
                else torch.zeros_like(p[k][0])
            )
            value = total + scale * std * part.reshape_as(total)
            if rg is not None and self.reg_outside:
                value = value + rg[k][0]
            # Match the parent FedRunner's per-round decay. Replay uses the same
            # public round index t, so the replayed transition remains identical.
            p[k].sub_(self.lr * (self.lr_decay**t) * value[None])

    def _train(self, start, X, Y, cidx, betas, t, cheats, keep_trace):
        all_traces = []
        for ids, beta, cheat in zip(cidx, betas, cheats, strict=True):
            order = self.batch_positions(beta, len(ids), cheat.own_batches)
            R = len(order)
            bad = set(cheated_segments(cheat, beta, t, R, self.seg))
            wg = self.unflatten(start)
            p = self.unflatten(start[None])
            trace = [start.copy()]
            for s, positions in enumerate(order):
                idx = ids[torch.as_tensor(positions, device=ids.device)].to(X.device)
                scale = cheat.noise_scale if s // self.seg in bad else 1.0
                self._variable_step(
                    p, wg, X[idx], Y[idx], beta, t, s, R, scale, cheat.noclip, cheat.noise_shape
                )
                if s + 1 == R or (keep_trace and (s + 1) % self.seg == 0):
                    trace.append(self.flatten(p))
            all_traces.append(trace)
        return [np.stack([x[j] for x in all_traces]) for j in range(len(all_traces[0]))]

    @torch.no_grad()
    def replay(self, start, checkpoint, X, Y, batches, beta, t, first, R):
        wg, p = self.unflatten(start), self.unflatten(checkpoint[None])
        for s, batch in enumerate(batches, first):
            ids = torch.as_tensor(batch, device=X.device, dtype=torch.long)
            self._variable_step(p, wg, X[ids], Y[ids], beta, t, s, R)
        return self.flatten(p)
