"""Private randomness and durable commit-before-challenge storage."""

import ctypes
from ctypes import wintypes
from functools import lru_cache
from hashlib import sha256
import hmac
import os
from pathlib import Path
import secrets
import sqlite3
import time
from .crypto import ecvrf
from .protocol import vrf_input, data_tree


class Blob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _dpapi(value, decrypt=False):
    if os.name != "nt":
        raise RuntimeError("This private store requires Windows DPAPI; no plaintext fallback")
    buffer = ctypes.create_string_buffer(value)
    src = Blob(len(value), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    dst = Blob()
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    fn = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    fn.argtypes = [
        ctypes.POINTER(Blob),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(Blob),
    ]
    fn.restype = wintypes.BOOL
    if not fn(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(dst)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(dst.pbData, dst.cbData)
    finally:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.LocalFree.argtypes = [ctypes.c_void_p]
        kernel.LocalFree.restype = ctypes.c_void_p
        kernel.LocalFree(dst.pbData)


def load_root(suite, directory=None):
    folder = Path(directory) if directory else private_directory()
    folder.mkdir(parents=True, exist_ok=True)
    key = sha256(suite.encode()).hexdigest()
    path = folder / (key + ".dpapi")
    lock = folder / (key + ".lock")
    for _ in range(200):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if path.exists():
                return _dpapi(path.read_bytes(), True)
            time.sleep(0.05)
    else:
        raise RuntimeError("Private material creation lock needs inspection")
    os.close(fd)
    try:
        if not path.exists():
            payload = _dpapi(secrets.token_bytes(64))
            tmp = path.with_suffix(".tmp")
            with tmp.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, path)
        root = _dpapi(path.read_bytes(), True)
        if len(root) != 64:
            raise ValueError("Invalid private material")
        return root
    finally:
        lock.unlink(missing_ok=True)


def private_directory():
    if os.name != "nt":
        raise RuntimeError("Persistent training material requires Windows DPAPI")
    return Path(os.environ["LOCALAPPDATA"]) / "ChainWDP" / "private" / "release"


class _RootMaterial:
    def __init__(self, suite, directory=None):
        self.suite = suite
        self._root = load_root(suite, directory)
        self._commits = {}

    def derive(self, domain, *indices):
        message = (
            b"ChainWDP-material-v1\0"
            + domain
            + b"\0"
            + b"".join(int(i).to_bytes(8, "big") for i in indices)
        )
        return hmac.digest(self._root[:32], message, "sha256")

    @lru_cache(maxsize=16)
    def client_key(self, client):
        return ecvrf.keygen(self.derive(b"client-vrf", client))

    def key(self, public_seed, t, client=0):
        sk, pk = self.client_key(client)
        beacon = self.derive(b"round-beacon", t)
        proof = ecvrf.prove(sk, vrf_input(t, beacon))
        return pk, beacon, proof, ecvrf.proof_to_hash(proof)

    def commit(self, t, client, upload, start):
        digest = sha256(
            b"upload-v1"
            + start.astype("<f4").tobytes()
            + upload.trace.root
            + upload.h_noisy
            + upload.q.astype("<i8").tobytes()
        ).digest()
        key = (t, client)
        if key in self._commits and self._commits[key] != digest:
            raise ValueError("Upload replacement after commitment")
        self._commits[key] = digest
        return digest.hex()

    def audit_key(self, public_seed, t, client=0):
        if (t, client) not in self._commits:
            raise RuntimeError("Audit challenge requested before upload commitment")
        # Secret until commitment; binding prevents choosing another upload after seeing it.
        payload = (
            b"audit-v1"
            + int(t).to_bytes(8, "big")
            + int(client).to_bytes(8, "big")
            + self._commits[t, client]
        )
        return hmac.digest(self._root[32:], payload, "sha256")

    def trees_for(self, X, Y, ids, public_seed):
        salts = [[self.derive(b"record-salt", i, int(j)) for j in row] for i, row in enumerate(ids)]
        trees = [
            data_tree(X.numpy(), Y.numpy(), row.numpy(), salt) for row, salt in zip(ids, salts)
        ]
        return trees, salts

    def public(self):
        return dict(
            suite=self.suite,
            material_commitment=sha256(b"material-v1" + self._root).hexdigest(),
            source="OS CSPRNG; domain-separated private client and auditor roots",
            storage="Windows current-user DPAPI",
            challenge_order="upload commitment before challenge access; challenge bound to commitment",
            proof_visibility="VRF proof, beta, salts and records restricted to confidential auditor",
            pairing="Methods in one seed suite share confidential material; no joint-release DP certificate",
            implementation_scope="Secret PRG with finite-precision Gaussian draws; accountant proves the ideal Gaussian mechanism",
        )


class Material(_RootMaterial):
    def __init__(self, suite, context=None, directory=None):
        folder = Path(directory) if directory else private_directory()
        super().__init__("chainwdp:" + suite, folder)
        self._folder = folder
        self._auditor = load_root("chainwdp-auditor:" + suite, folder)
        self.context = context or suite
        path = folder / (sha256(("commitments:" + self.context).encode()).hexdigest() + ".sqlite")
        self._db = sqlite3.connect(path, timeout=30)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS commits (round INTEGER, client INTEGER, digest BLOB NOT NULL, PRIMARY KEY(round,client))"
        )
        self._db.commit()

    @lru_cache(maxsize=16)
    def client_key(self, client):
        root = load_root(self.suite + ":client:" + str(client), self._folder)
        return ecvrf.keygen(root[:32])

    def commit(self, t, client, upload, start):
        digest = sha256(
            b"upload-v1"
            + start.astype("<f4").tobytes()
            + upload.trace.root
            + upload.h_noisy
            + upload.q.astype("<i8").tobytes()
        ).digest()
        with self._db:
            previous = self._db.execute(
                "SELECT digest FROM commits WHERE round=? AND client=?", (t, client)
            ).fetchone()
            if previous is not None and previous[0] != digest:
                raise ValueError("Upload replacement after durable commitment")
            self._db.execute("INSERT OR IGNORE INTO commits VALUES (?,?,?)", (t, client, digest))
        return digest.hex()

    def audit_key(self, public_seed, t, client=0):
        row = self._db.execute(
            "SELECT digest FROM commits WHERE round=? AND client=?", (t, client)
        ).fetchone()
        if row is None:
            raise RuntimeError("Audit challenge requested before durable upload commitment")
        message = b"audit-v1" + int(t).to_bytes(8, "big") + int(client).to_bytes(8, "big") + row[0]
        return hmac.digest(self._auditor[:32], message, "sha256")

    def public(self):
        result = super().public()
        result.update(
            material_commitment=sha256(b"chainwdp-v1" + self._root + self._auditor).hexdigest(),
            source="Separate OS CSPRNG roots for client VRF identities, audit challenge and record/beacon material",
            commitment_store="Transactional durable SQLite; restored state refuses another upload at the same round/client",
            isolation="Confidential single-host prototype under one OS account; not a distributed key-isolation claim",
        )
        return result

    def close(self):
        self._db.close()
