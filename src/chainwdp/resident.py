"""Device-resident data and batched transfers for training and replay."""

import numpy as np
import torch
from . import training


def resident_noise(self, beta, s):
    if self._noise_key != beta:
        draws = np.stack(
            [
                training.normal_draws(training._seed(beta, b"private-noise", j), self.dim).astype(
                    np.float32
                )
                for j in range(self.local_steps)
            ]
        )
        self._noise_batch = torch.as_tensor(draws, device=self.device)
        self._noise_key = beta
    # The shape-attack path modifies the returned draw in place.
    return self._noise_batch[s].clone()


def resident_train(self, start, X, Y, cidx, betas, t, cheats, keep_trace):
    X, Y = self._resident_xy
    all_traces = []
    for ids, beta, cheat in zip(cidx, betas, cheats, strict=True):
        order = self.batch_positions(beta, len(ids), cheat.own_batches)
        R = len(order)
        bad = set(training.cheated_segments(cheat, beta, t, R, self.seg))
        wg = self.unflatten(start)
        p = self.unflatten(start[None])
        batches = [ids[torch.as_tensor(pos, device=ids.device)] for pos in order]
        lengths = [len(b) for b in batches]
        packed = torch.cat(batches).to(self.device)
        traces = [torch.as_tensor(start, device=self.device).clone()]
        for s, idx in enumerate(packed.split(lengths)):
            scale = cheat.noise_scale if s // self.seg in bad else 1.0
            self._variable_step(
                p, wg, X[idx], Y[idx], beta, t, s, R, scale, cheat.noclip, cheat.noise_shape
            )
            if s + 1 == R or (keep_trace and (s + 1) % self.seg == 0):
                traces.append(torch.cat([p[k].detach().reshape(-1) for k in self.names]).clone())
        all_traces.append(torch.stack(traces).cpu().numpy())
    return [np.stack([v[j] for v in all_traces]) for j in range(len(all_traces[0]))]


@torch.no_grad()
def resident_replay(self, start, checkpoint, X, Y, batches, beta, t, first, R):
    # Raw CPU copies remain available to the unmodified Merkle verifier.
    X, Y = self._resident_xy
    wg, p = self.unflatten(start), self.unflatten(checkpoint[None])
    lengths = [len(b) for b in batches]
    packed = torch.as_tensor(np.concatenate(batches), device=self.device, dtype=torch.long)
    for s, idx in enumerate(packed.split(lengths), first):
        self._variable_step(p, wg, X[idx], Y[idx], beta, t, s, R)
    return self.flatten(p)
