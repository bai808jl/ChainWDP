# ChainWDP

ChainWDP combines privacy-budgeted federated training with selective replay auditing for collaboration between medical institutions. Clients train a FedWDP model with Poisson sampling; an auditor checks committed training segments; a smart contract records budget consumption, audit decisions and the accepted aggregate.

The audit policy jointly chooses the client inspection probability and the number of replayed segments. Backward planning minimizes the worst expected cumulative accounting-envelope increment before a deviating client is excluded.

[中文说明](README.zh-CN.md) · [Method](docs/method.md) · [Contract interface](docs/chain.md) · [Sources](THIRD_PARTY.md)

## Contents

| Path | Purpose |
| --- | --- |
| `src/chainwdp/` | Training, privacy accounting, audit planning, commitments and replay |
| `src/chainwdp/chain/` | Solidity contract, local EVM harness and signed RPC adapter |
| `configs/` | BloodMNIST and PathMNIST training settings |
| `tests/` | Cryptographic vectors, accounting, replay and contract checks |
| `docs/` | Method, data assumptions and execution instructions |

Datasets, model weights, experiment results and working notes are generated or stored outside the tracked source tree.

## Install

Use Python 3.12. CPU execution is sufficient for the component checks. CUDA is recommended for the 200-round training configurations.

```sh
git clone https://github.com/bai808jl/ChainWDP.git
cd ChainWDP
python -m venv .venv
# PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import solcx; solcx.install_solc('0.8.29')"
```

For CUDA, install the appropriate PyTorch 2.7.1 build from [PyTorch](https://pytorch.org/get-started/previous-versions/) before installing the requirements. The training kernel and smoke check run on Windows and Linux. Persistent training uses Windows DPAPI to protect replay material under the current OS account.

## Check the implementation

```sh
python -m pytest -q
python -m chainwdp smoke
python -m chainwdp smoke --device cuda
```

The smoke command uses synthetic images to check a compliant upload and detect a reduced-noise segment. It downloads no data and produces no experiment files. The CUDA command requires a CUDA-enabled installation.

## Train

Download the official 28 × 28 RGB archives:

```sh
python -m chainwdp download --dataset bloodmnist --data-dir data
python -m chainwdp download --dataset pathmnist --data-dir data
```

On Windows, run one job per output directory:

```sh
python -m chainwdp train --config configs/bloodmnist.json --data-dir data --device cuda --out outputs/blood
python -m chainwdp train --config configs/pathmnist.json --data-dir data --device cuda --out outputs/path
```

Each configuration uses 10 institutions, 200 communication rounds, 5 local steps, expected batch size 128 and record-replacement privacy target ε = 10, δ = 10⁻⁵. The local objective includes Wasserstein regularization with coefficient 0.1 before per-record clipping. Validation class frequencies supply the public prior for balanced softmax; evaluation uses raw logits.

`--attack fixed` reduces client 0's noise by half in segment 3 from communication round 101. `--attack rotating` cycles through segments 3, 4, 0, 1, 2. `--method uniform`, `--method pol_lite` and `--method full_replay` select the corresponding replay controls. Omitting `--attack` gives a compliant run.

Use the same command with `--resume` to continue from a checkpoint. The configuration, source digest, device and dataset must match. Output contains `run.json`, `model.npz` and `checkpoint.npz`; all are ignored by Git. Private roots and commitment databases reside under `%LOCALAPPDATA%/ChainWDP/private/release`.

## Execution model

The training command runs the institutions, coordinator and confidential auditor in one process. The contract is exercised separately through the local EVM tests or the RPC adapter. See [the chain interface](docs/chain.md) for the deployment boundary and transaction order.

The accountant covers one compliant run under the ideal Gaussian mechanism. Replay records, VRF proofs and noise seeds stay within the confidential audit boundary. Each new installation creates its own private randomness, so a fresh run need not match an earlier run bit for bit.
