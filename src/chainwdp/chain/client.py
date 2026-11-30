"""Local PyEVM harness for FLBudget. All RDP costs and caps are integers scaled by 1e9."""

from collections.abc import Sequence
from functools import cache
from pathlib import Path
from time import perf_counter
from typing import Any

from eth_tester import EthereumTester, PyEVMBackend
from solcx import compile_standard
from web3 import EthereumTesterProvider, Web3
from web3.contract.contract import ContractConstructor, ContractFunction
from web3.types import TxReceipt

SOLC_VERSION = "0.8.29"
EVM_VERSION = "paris"
ROOT = Path(__file__).resolve().parent
TxResult = tuple[TxReceipt, int, float]


@cache
def _compile() -> tuple[list[dict[str, Any]], str]:
    name = "contracts/FLBudget.sol"
    output = compile_standard(
        {
            "language": "Solidity",
            "sources": {name: {"content": (ROOT / name).read_text(encoding="utf-8")}},
            "settings": {
                "evmVersion": EVM_VERSION,
                "optimizer": {"enabled": True, "runs": 200},
                "outputSelection": {"*": {"*": ["abi", "evm.bytecode.object"]}},
            },
        },
        solc_version=SOLC_VERSION,
    )
    artifact = output["contracts"][name]["FLBudget"]
    return artifact["abi"], artifact["evm"]["bytecode"]["object"]


class ChainEnv:
    """Provision funded role accounts. Enrollment and budget setup are explicit calls.

    Mutating wrappers return (receipt, gas_used, elapsed_ms). Views return decoded
    values. Pass sender= to override a role default or to bind a client/validator.
    """

    def __init__(self, n_clients: int, n_validators: int = 4) -> None:
        if n_clients < 0 or n_validators < 0:
            raise ValueError("account counts must be nonnegative")
        count = 2 + n_clients + n_validators
        backend = PyEVMBackend(
            genesis_state=PyEVMBackend.generate_genesis_state(num_accounts=count)
        )
        self.tester = EthereumTester(backend=backend)
        self.w3 = Web3(EthereumTesterProvider(self.tester))
        self.accounts = self.w3.eth.accounts
        self.regulator, self.coordinator = self.accounts[:2]
        self.clients = self.accounts[2 : 2 + n_clients]
        self.validators = self.accounts[2 + n_clients :]
        self.gas_log: list[dict[str, Any]] = []

        abi, bytecode = _compile()
        factory = self.w3.eth.contract(abi=abi, bytecode=bytecode)
        self.deployment = self._send(factory.constructor(), self.regulator, "constructor")
        self.contract = self.w3.eth.contract(address=self.deployment[0]["contractAddress"], abi=abi)
        self._round_fields = next(
            entry["outputs"][0]["components"] for entry in abi if entry.get("name") == "roundInfo"
        )

    def _send(self, fn: ContractFunction | ContractConstructor, sender: str, name: str) -> TxResult:
        start = perf_counter()
        # Keep Web3 gas estimation so rejected calls surface their Solidity revert data.
        tx_hash = fn.transact({"from": sender})
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        elapsed_ms = (perf_counter() - start) * 1_000
        gas_used = receipt["gasUsed"]
        tx = self.w3.eth.get_transaction(tx_hash)
        data = tx["input"] if "input" in tx else tx["data"]
        if isinstance(data, str):
            data = Web3.to_bytes(hexstr=data)
        self.gas_log.append(
            {
                "function": name,
                "gas_used": gas_used,
                "elapsed_ms": elapsed_ms,
                "calldata_bytes": len(data),
                "block_number": receipt["blockNumber"],
                "status": receipt["status"],
            }
        )
        if receipt["status"] != 1:
            raise RuntimeError(f"{name} reverted in transaction {tx_hash.hex()}")
        return receipt, gas_used, elapsed_ms

    def _tx(self, name: str, sender: str, *args: Any) -> TxResult:
        return self._send(getattr(self.contract.functions, name)(*args), sender, name)

    def set_audit_policy(self, policy_hash: bytes, *, sender: str | None = None) -> TxResult:
        return self._tx("setAuditPolicy", sender or self.regulator, policy_hash)

    def set_recovery_policy(self, enabled: bool, *, sender: str | None = None) -> TxResult:
        return self._tx("setRecoveryPolicy", sender or self.regulator, enabled)

    def report_audit_coverage(self, t, client, passed, full_replay, *, sender=None):
        return self._tx(
            "reportAuditCoverage", sender or self.regulator, t, client, passed, full_replay
        )

    def report_audits_batch(self, t, clients, passes, full_replays, *, sender=None):
        return self._tx(
            "reportAuditsBatch",
            sender or self.regulator,
            t,
            list(clients),
            list(passes),
            list(full_replays),
        )

    def mine(self, k: int) -> None:
        if k < 0:
            raise ValueError("block count must be nonnegative")
        if k:
            self.tester.mine_blocks(k)

    def set_coordinator(self, account: str, *, sender: str | None = None) -> TxResult:
        return self._tx("setCoordinator", sender or self.regulator, account)

    def add_validator(self, account: str, *, sender: str | None = None) -> TxResult:
        return self._tx("addValidator", sender or self.regulator, account)

    def register_client(self, vrf_pk_hash: bytes, data_root: bytes, *, sender: str) -> TxResult:
        return self._tx("registerClient", sender, vrf_pk_hash, data_root)

    def approve_client(self, client: str, *, sender: str | None = None) -> TxResult:
        return self._tx("approveClient", sender or self.regulator, client)

    def set_budget(
        self,
        T: int,
        K: int,
        audit_prob_ppm: int,
        clip: int,
        caps: Sequence[int],
        rdp_table: Sequence[int],
        *,
        sender: str | None = None,
    ) -> TxResult:
        return self._tx(
            "setBudget",
            sender or self.regulator,
            T,
            K,
            audit_prob_ppm,
            clip,
            list(caps),
            list(rdp_table),
        )

    def commit_randomness(
        self, t: int, h_beacon: bytes, h_audit: bytes, *, sender: str | None = None
    ) -> TxResult:
        return self._tx("commitRandomness", sender or self.regulator, t, h_beacon, h_audit)

    def start_round(
        self, t: int, h_model: bytes, submit_blocks: int, *, sender: str | None = None
    ) -> TxResult:
        return self._tx("startRound", sender or self.coordinator, t, h_model, submit_blocks)

    def reveal_beacon(self, t: int, s: bytes, *, sender: str | None = None) -> TxResult:
        return self._tx("revealBeacon", sender or self.regulator, t, s)

    def submit_noisy(
        self, t: int, h_noisy: bytes, trace_root: bytes, uri: str, *, sender: str
    ) -> TxResult:
        return self._tx("submitNoisy", sender, t, h_noisy, trace_root, uri)

    def submit_aggregate(
        self,
        t: int,
        h_agg: bytes,
        uri: str,
        challenge_blocks: int,
        included: Sequence[str],
        *,
        sender: str | None = None,
    ) -> TxResult:
        return self._tx(
            "submitAggregate",
            sender or self.coordinator,
            t,
            h_agg,
            uri,
            challenge_blocks,
            list(included),
        )

    def reveal_audit(self, t: int, a: bytes, *, sender: str | None = None) -> TxResult:
        return self._tx("revealAudit", sender or self.regulator, t, a)

    def is_audited(self, t: int, client: str) -> bool:
        return self.contract.functions.isAudited(t, client).call()

    def report_audit(
        self, t: int, client: str, passed: bool, *, sender: str | None = None
    ) -> TxResult:
        return self._tx("reportAudit", sender or self.regulator, t, client, passed)

    def challenge_aggregate(self, t: int, h_recomputed: bytes, *, sender: str) -> TxResult:
        return self._tx("challengeAggregate", sender, t, h_recomputed)

    def vote_challenge(self, t: int, aggregate_invalid: bool, *, sender: str) -> TxResult:
        return self._tx("voteChallenge", sender, t, aggregate_invalid)

    def spent_vector(self, client: str) -> list[int]:
        return self.contract.functions.spentVector(client).call()

    def eps_slack(self, client: str) -> int:
        return self.contract.functions.epsSlack(client).call()

    def participants(self, t: int) -> list[str]:
        return self.contract.functions.participants(t).call()

    def round_info(self, t: int) -> dict[str, Any]:
        values = self.contract.functions.roundInfo(t).call()
        return dict(zip((field["name"] for field in self._round_fields), values, strict=True))
