"""Known-answer, fixed-point, and audit tests for ChainWDP."""

import hmac
import math
from hashlib import sha256

import numpy as np
import pytest

from chainwdp.crypto.ecvrf import keygen, proof_to_hash, prove, verify
from chainwdp.crypto.noise import (
    commit_key,
    dequantize,
    digest,
    gaussian,
    hmac_seed,
    make_noisy,
    quantize,
    seed_from_beta,
)

# RFC 9381 Appendix B.3, Examples 16–18. Fields are SK, PK, alpha, pi, beta.
RFC_VECTORS = (
    (
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        "",
        "8657106690b5526245a92b003bb079ccd1a92130477671f6fc01ad16f26f7"
        "23f26f8a57ccaed74ee1b190bed1f479d9727d2d0f9b005a6e456a35d4fb0daab1"
        "268a1b0db10836d9826a528ca76567805",
        "90cf1df3b703cce59e2a35b925d411164068269d7b2d29f3301c03dd757"
        "876ff66b71dda49d2de59d03450451af026798e8f81cd2e333de5cdf4f3e140fdd"
        "8ae",
    ),
    (
        "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        "72",
        "f3141cd382dc42909d19ec5110469e4feae18300e94f304590abdced48aed"
        "5933bf0864a62558b3ed7f2fea45c92a465301b3bbf5e3e54ddf2d935be3b67926"
        "da3ef39226bbc355bdc9850112c8f4b02",
        "eb4440665d3891d668e7e0fcaf587f1b4bd7fbfe99d0eb2211ccec90496"
        "310eb5e33821bc613efb94db5e5b54c70a848a0bef4553a41befc57663b56373a5"
        "031",
    ),
    (
        "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
        "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
        "af82",
        "9bc0f79119cc5604bf02d23b4caede71393cedfbb191434dd016d30177ccb"
        "f8096bb474e53895c362d8628ee9f9ea3c0e52c7a5c691b6c18c9979866568add7"
        "a2d41b00b05081ed0f58ee5e31b3a970e",
        "645427e5d00c62a23fb703732fa5d892940935942101e456ecca7bb217c"
        "61c452118fec1219202a0edcf038bb6373241578be7217ba85a2687f7a0310b2df"
        "19f",
    ),
)


@pytest.mark.parametrize("vector", RFC_VECTORS, ids=["example-16", "example-17", "example-18"])
def test_rfc_vectors(vector):
    sk, pk, alpha, pi, beta = map(bytes.fromhex, vector)
    assert keygen(sk) == (sk, pk)
    assert prove(sk, alpha) == pi
    assert proof_to_hash(pi) == beta
    assert verify(pk, pi, alpha) == (True, beta)


def test_vrf_roundtrip():
    sk, pk = keygen()
    alpha = b"ChainWDP\x00round-42"
    pi = prove(sk, alpha)
    assert len(sk) == len(pk) == 32
    assert len(pi) == 80
    assert prove(sk, alpha) == pi
    assert verify(pk, pi, alpha) == (True, proof_to_hash(pi))
    assert verify(pk, pi, alpha + b"!") == (False, None)


def test_tampered_and_malformed_proofs():
    _, pk, alpha, pi, _ = map(bytes.fromhex, RFC_VECTORS[0])
    tampered = pi[:32] + bytes([pi[32] ^ 1]) + pi[33:]
    assert verify(pk, tampered, alpha) == (False, None)
    for malformed in (pi[:-1], pi + b"\x00", pi[:48] + b"\xff" * 32):
        assert verify(pk, malformed, alpha) == (False, None)
        with pytest.raises(ValueError):
            proof_to_hash(malformed)


def test_rejects_invalid_public_keys():
    _, _, alpha, pi, _ = map(bytes.fromhex, RFC_VECTORS[0])
    p = 2**255 - 19
    y2 = 2707385501144840649318225287225658788936804267575313519463743609750303402022
    for y in (0, 1, y2, p - y2, p - 1, p, p + 1):
        for sign in (0, 1):
            assert verify((y | (sign << 255)).to_bytes(32, "little"), pi, alpha) == (False, None)
    # Identity key and canonical identity Gamma allow arbitrary proofs if key validation is omitted.
    identity = (1).to_bytes(32, "little")
    _, pk, alpha, pi, _ = map(bytes.fromhex, RFC_VECTORS[0])
    assert verify(pk[:-1], pi, alpha) == (False, None)
    assert verify(identity, identity + pi[32:], alpha) == (False, None)


def test_noise_determinism():
    beta = bytes(range(64))
    seed = seed_from_beta(beta)
    assert seed == int.from_bytes(bytes(range(32)), "big")
    noise = gaussian(seed, 1000, 0.5)
    assert noise.dtype == np.float64
    assert noise.tobytes() == gaussian(seed, 1000, 0.5).tobytes()
    assert noise.tobytes() != gaussian(seed + 1, 1000, 0.5).tobytes()


def test_fixed_point_and_canonical_digest():
    q = quantize(np.array([-0.75, -0.25, 0.25, 0.75]), 1)
    assert q.dtype == np.int64
    np.testing.assert_array_equal(q, [-2, 0, 0, 2])
    np.testing.assert_array_equal(dequantize(q, 1), [-1, 0, 0, 1])
    expected = sha256(b"".join(int(x).to_bytes(8, "little", signed=True) for x in q)).digest()
    assert digest(q.astype(">i8")) == digest(q) == expected
    assert quantize(np.array([-(2.0**63)]), 0)[0] == -(2**63)
    for invalid in (2.0**63, -(2.0**64), np.inf, np.nan):
        with pytest.raises(OverflowError):
            quantize(np.array([invalid]), 0)


def test_hmac_fallback():
    key, beacon = b"test key", b"consortium beacon"
    assert hmac_seed(key, 0x123, beacon) == hmac.digest(
        key, b"\0" * 6 + b"\x01\x23" + beacon, "sha512"
    )
    assert commit_key(key) == sha256(key).digest()


def test_salted_record_commitments():
    from chainwdp.merkle import record_leaf

    a = record_leaf(1, [0.0, 1.0], 2, b"a" * 32)
    assert a == record_leaf(1, [0.0, 1.0], 2, b"a" * 32)
    assert a != record_leaf(1, [0.0, 1.0], 2, b"b" * 32)
    assert a != record_leaf(2, [0.0, 1.0], 2, b"a" * 32)
    with pytest.raises(ValueError):
        record_leaf(1, [0.0], 2, b"short")
