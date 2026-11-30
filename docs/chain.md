# Chain interface

`FLBudget.sol` records role assignments, client enrollment, record roots, the public budget table, policy commitments, update commitments, audit outcomes and aggregate membership. The Solidity source targets compiler 0.8.29 with the Paris EVM target and optimizer setting 200.

## On-chain and off-chain work

| On-chain | Off-chain |
| --- | --- |
| Enrollment key hashes and salted data roots | Medical records and record salts |
| Integer privacy-budget caps and costs | RDP calculation and noise calibration |
| Policy and randomness commitments | Cumulative policy planning and private random material |
| Update and checkpoint-root commitments | Poisson sampling, gradients, noise and model checkpoints |
| Audit decisions and client suspension | VRF verification, Merkle verification and numerical replay |
| Aggregate commitment, exact membership and challenge votes | Quantized aggregation and independent aggregate recomputation |

The contract accepts audit decisions from the designated regulator role. It does not execute neural-network replay. The public chain beacon and audit-selection fields are separate from the confidential VRF output and noise stream.

## Local EVM

Install the `chain` dependencies and compiler, then run:

```sh
python -m pytest tests/test_contract.py -q
```

`chainwdp.chain.client.ChainEnv` creates a PyEVM chain and ephemeral funded role accounts. Calls return the receipt, gas used and elapsed time. Tests exercise enrollment, privacy-budget exhaustion, commitment order, audit failure, exact aggregate membership and challenge voting.

## RPC adapter

`chainwdp.chain.rpc.RpcChainEnv` connects to an EVM-compatible RPC endpoint, including the Web3 interface of a suitably configured FISCO BCOS deployment. Supply already funded role addresses and a signing callback:

```python
from chainwdp.chain.rpc import RpcChainEnv

# sign_transaction(sender, tx) returns signed raw transaction bytes.
# The signer keeps private keys outside this checkout.
env = RpcChainEnv(
    rpc_url="http://127.0.0.1:8545",
    regulator=regulator_address,
    coordinator=coordinator_address,
    clients=client_addresses,
    validators=validator_addresses,
    sign_transaction=sign_transaction,
    gas_price=0,
)
```

Construction deploys a new contract. The caller then enrolls roles and clients, configures the budget and freezes the policy. Account provisioning, chain administration and confidential messaging belong to the deployment environment. The adapter never embeds a node path, administrator key or wallet in the repository.

## Transaction order

1. Assign the coordinator and validators, register clients and approve enrollment.
2. Set the integer RDP budget table and public audit-policy hash before training.
3. Commit round randomness, start the round and reveal the public beacon.
4. Submit each client's noisy-update and trace commitments before the deadline.
5. Reveal the chain audit selector and record authorized audit outcomes.
6. Submit the aggregate with the exact eligible membership list.
7. Accept challenges and validator votes within the challenge window.

The command `chainwdp train` runs the local federated/audit pipeline and writes no blockchain transactions. A deployment connects its off-chain outputs and auditor decisions to the interface above. The contract's probability field is global; the cumulative planner supplies per-client, per-round policies off-chain. Policy hashes bind those settings, and the regulator reports the corresponding audit decisions. The contract tests cover its state machine independently of the training benchmark.
