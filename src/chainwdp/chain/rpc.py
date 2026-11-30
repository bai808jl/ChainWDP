"""Signed RPC transport for an EVM-compatible permissioned deployment."""

from time import perf_counter
from web3 import Web3
from eth_tester.exceptions import TransactionFailed
from .client import ChainEnv, _compile


class RpcChainEnv(ChainEnv):
    def __init__(
        self,
        *,
        rpc_url,
        regulator,
        coordinator,
        clients,
        validators,
        sign_transaction,
        receipt_timeout=30,
        gas_price=0,
    ):
        self.w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": receipt_timeout}))
        if not self.w3.is_connected():
            raise ConnectionError("RPC unavailable")
        self.receipt_timeout = receipt_timeout
        self.regulator, self.coordinator = regulator, coordinator
        self.clients, self.validators = list(clients), list(validators)
        self.accounts = [regulator, coordinator, *self.clients, *self.validators]
        if len(set(self.accounts)) != len(self.accounts):
            raise ValueError("Roles require distinct addresses")
        self._sign_transaction = sign_transaction
        self.gas_price = gas_price
        self.gas_log, self._nonce = [], {}
        abi, bytecode = _compile()
        factory = self.w3.eth.contract(abi=abi, bytecode=bytecode)
        self.deployment = self._send(factory.constructor(), self.regulator, "constructor")
        self.contract = self.w3.eth.contract(address=self.deployment[0]["contractAddress"], abi=abi)
        self._round_fields = next(
            e["outputs"][0]["components"] for e in abi if e.get("name") == "roundInfo"
        )

    def _raw_send(self, data, sender, name, to=None):
        # Reconcile committed, pending and locally submitted transactions,
        # including administrator activity from an earlier deployment.
        latest = self.w3.eth.get_transaction_count(sender, "latest")
        pending = self.w3.eth.get_transaction_count(sender, "pending")
        tx = {
            "chainId": self.w3.eth.chain_id,
            "nonce": max(self._nonce.get(sender, 0), latest, pending),
            "gasPrice": self.gas_price,
            "gas": 20_000_000,
            "value": 0,
            "data": data,
        }
        if to is not None:
            tx["to"] = to
        raw = self._sign_transaction(sender, tx)
        started = perf_counter()
        duplicate_response = False
        try:
            tx_hash = self.w3.eth.send_raw_transaction(raw)
        except ValueError as exc:
            error = exc.args[0] if exc.args else None
            if not isinstance(error, dict) or error.get("message") != "AlreadyInTxPool":
                raise
            # A node can report a duplicate after it has accepted this exact
            # signed transaction. Resolve its hash and wait for its receipt;
            # never send the operation again with a different nonce.
            tx_hash = Web3.keccak(raw)
            duplicate_response = True
        self._nonce[sender] = tx["nonce"] + 1
        receipt = self.w3.eth.wait_for_transaction_receipt(
            tx_hash, timeout=self.receipt_timeout, poll_latency=0.2
        )
        elapsed = (perf_counter() - started) * 1000
        self.gas_log.append(
            dict(
                function=name,
                gas_used=receipt["gasUsed"],
                elapsed_ms=elapsed,
                calldata_bytes=len(Web3.to_bytes(hexstr=data)),
                block_number=receipt["blockNumber"],
                status=receipt["status"],
                tx_hash=tx_hash.hex(),
                duplicate_response=duplicate_response,
            )
        )
        if receipt["status"] != 1:
            raise TransactionFailed(f"{name} reverted: transaction {tx_hash.hex()}")
        return receipt, receipt["gasUsed"], elapsed

    def _send(self, fn, sender, name):
        # Explicit fields avoid eth_estimateGas and eth_sendTransaction stubs.
        tx = fn.build_transaction(
            {
                "from": sender,
                "gas": 20_000_000,
                "gasPrice": self.gas_price,
                "nonce": 0,
                "chainId": self.w3.eth.chain_id,
            }
        )
        if name != "constructor":
            # Preserve custom-error data without committing a known-reverting call.
            try:
                fn.call({"from": sender})
            except Exception as exc:
                data = getattr(exc, "data", None)
                if isinstance(data, str) and data.startswith("0x"):
                    raise TransactionFailed(
                        "execution reverted: " + repr(bytes.fromhex(data[2:]))
                    ) from exc
                raise
        return self._raw_send(tx["data"], sender, name, tx.get("to") or None)

    def mine(self, k):
        """Advance using real signed no-op transactions, not an evm_* method.

        These transactions are measured separately as advanceBlock and consume
        consensus/storage resources. No snapshot/time-jump support is provided.
        """
        if k < 0:
            raise ValueError("block count must be nonnegative")
        target = self.w3.eth.block_number + k
        while self.w3.eth.block_number < target:
            self._raw_send("0x", self.regulator, "advanceBlock", self.regulator)
