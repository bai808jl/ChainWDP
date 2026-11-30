"""Per-record loss gradients and parameter-distribution regularization."""

import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap


class RegularizedModel:
    def __init__(
        self,
        model,
        lr,
        clip,
        B,
        E,
        lam,
        reg,
        dp,
        z,
        kappa,
        T,
        mu_w2=0.0,
        lr_decay=1.0,
        reg_outside=False,
    ):
        self.model, self.lr, self.clip, self.B, self.E = model, lr, clip, B, E
        self.mu_w2, self.lr_decay, self.reg_outside = mu_w2, lr_decay, reg_outside
        self.lam, self.reg, self.dp, self.z, self.kappa, self.T = lam, reg, dp, z, kappa, T
        self.names = [n for n, _ in model.named_parameters()]

        def sample_loss(p, x, y):
            return F.cross_entropy(functional_call(model, p, (x.unsqueeze(0),)), y.unsqueeze(0))

        def batch_loss(p, x, y):
            return F.cross_entropy(functional_call(model, p, (x,)), y)

        self.ps_grad = vmap(vmap(grad(sample_loss), in_dims=(None, 0, 0)), in_dims=(0, 0, 0))
        self.b_grad = vmap(grad(batch_loss), in_dims=(0, 0, 0))

    # ---------------------------------------------------------------- regulariser D(w, w_g)
    def reg_grad(self, p, wg):
        """∇_w λ D(w, w_g). 'l2': D = ||w-w_g||².
        'w2': D = Σ_layers d_layer W2²(P_layer, Q_layer) (one-dimensional transport
        between the parameter-value distributions, solved exactly by sorting)."""
        out = {}
        for n in self.names:
            if self.reg == "l2":
                out[n] = 2 * self.lam * (p[n] - wg[n])
            elif self.reg == "mix":
                # identity-coupling transport cost (upper bound of W2^2) + mu * exact 1-D W2^2 per layer
                K = p[n].shape[0]
                w = p[n].reshape(K, -1)
                s, idx = torch.sort(w, dim=1, stable=True)
                tgt = torch.sort(wg[n].reshape(1, -1), dim=1, stable=True)[0]
                g = torch.zeros_like(w).scatter_(1, idx, 2 * self.mu_w2 * (s - tgt))
                out[n] = 2 * self.lam * (p[n] - wg[n]) + g.view_as(p[n])
            else:
                K = p[n].shape[0]
                w = p[n].reshape(K, -1)
                s, idx = torch.sort(w, dim=1, stable=True)
                tgt = torch.sort(wg[n].reshape(1, -1), dim=1, stable=True)[0]
                g = torch.zeros_like(w).scatter_(1, idx, 2 * self.lam * (s - tgt))
                out[n] = g.view_as(p[n])
        return out

    # ---------------------------------------------------------------- one round of local training
