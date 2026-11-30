# Method and parameters

## Local training

At each local step, institution $i$ includes each of its $n_i$ records independently with probability $q_i=B/n_i$. The denominator of the clipped gradient sum is the public expected batch size $B$, including when a Poisson sample is empty. Noise is added to every step.

The regularizer is the sum of sorted squared parameter differences:

$$
D(w,w_g)=\sum_{\ell}d_{\ell}W_2^2(P_{\ell},Q_{\ell}).
$$

Its gradient is added to each record gradient before clipping. The selected configuration uses $\lambda=0.1$, clipping norm $C=8$, initial learning rate $0.0125$, cosine decay with a floor of $0.1$, and noise schedule

$$
\sigma_{t,s}=z\frac{C}{B}\exp\left(-\frac{\kappa ts}{TR}\right),\qquad\kappa=0.5.
$$

The model has two convolutional blocks with GroupNorm and SiLU, followed by a linear classifier. Institution updates are quantized and averaged with equal institution weights. Validation labels provide the balanced-softmax prior as public auxiliary information.

## Privacy accounting

Opacus evaluates the Poisson sampled Gaussian RDP upper bound at orders $1.5,2,3,4,6,8,12,16,32,64$. For a replacement-adjacency target $(\epsilon,\delta)$, the add/remove target is

$$
\epsilon_a=\epsilon/2,\qquad
\delta_a=\frac{\delta}{1+\exp(\epsilon/2)}.
$$

Composition of the two add/remove inequalities gives $(2\epsilon_a,(1+\exp(\epsilon_a))\delta_a)$ for record replacement. Noise calibration uses the largest institution sampling rate. Per-institution fees and audit weights retain the actual sampling rate; the admission ledger charges the conservative largest-rate table.

Ledger costs are rounded upward and caps downward in units of $10^{-9}$. A submission is admitted to the budget ledger only if at least one positive-cap order can still certify it. Submitted updates consume budget even if an audit later rejects them.

The certificate applies to a compliant run with ideal independent Gaussian noise. The implementation derives finite-precision draws from secret SHAKE streams. Private audit views and joint releases of several runs require their own privacy analysis.

## Cumulative audit planning

Let $w_{t,j}$ be the increase in the selected-order RDP accounting envelope when the noise in segment $j$ is reduced to the declared minimum ratio, $0.5$. These weights describe the accounting schedule. They are distinct from measured privacy loss.

For permanent exclusion after detection, backward planning uses

$$
V_T=0,\qquad
V_t=\min_{p_t,k_t,\pi_t}
\max\left\{V_{t+1},\max_j(1-p_t\pi_{t,j})(w_{t,j}+V_{t+1})\right\}.
$$

The first term permits an attacker to wait. The planner enumerates the segment count, chooses a client probability within the expected replay budget, and solves a minimax allocation of segment marginals. The final segment is included whenever the client is inspected. Earlier segments use dependent rounding to preserve the prescribed marginals and exact sample count, with coverage floor $0.5$. The budget is 1.5 expected segment replays per submission.

## Commitments and audit

Each institution commits a salted record Merkle root. Each upload binds the starting model, checkpoint root and quantized update. A durable SQLite record is committed before the auditor derives the upload-bound challenge. Separate OS-generated roots supply client identities, auditor challenges and replay material. Windows DPAPI protects stored roots under the current OS account.

The authorized auditor verifies VRF and Merkle proofs, reconstructs Poisson batches, and replays the selected transitions. A detected deviation prevents that update from entering the aggregate and permanently excludes the client from subsequent rounds. This implementation runs the roles within one OS account; deployment requires a confidential audit channel and appropriate role separation.

## Data and controls

BloodMNIST has 8 classes and 11,959 / 1,712 / 3,421 training / validation / test images. PathMNIST has 9 classes and 89,996 / 10,004 / 7,180 images. Both use the official MedMNIST 3.0.2 28-pixel RGB archives, verified by SHA-256.

All training records are partitioned among 10 institutions using class-specific Dirichlet preferences with $\alpha=0.5$, seed 600 and exact capacities differing by at most one record. These are simulated institutions; the archives do not provide patient identities for constructing patient-level privacy units.

The audit controls share the same local trainer: Uniform uses uniform early-segment marginals; Full replay checks every segment of every active upload; PoL_Lite ranks checkpoint distances and selects the two largest at probability 0.75. PoL_Lite is a checkpoint-selection adapter based on Proof-of-Learning. An attack-free run supplies the Honest reference. FedAvg, FedProx and external proof-system implementations are outside this source package.

## Determinism and restart

The public seed initializes the model. Replay randomness is generated privately and stored separately. New private roots produce a fresh run; preserving those roots and the checkpoint enables deterministic restart on the same software and device. Checkpoint fingerprints bind source code, configuration, dataset, method, attack profile and device.
