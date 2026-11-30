"""Pure-Python RFC 9381 ECVRF-EDWARDS25519-SHA512-TAI.

Arithmetic is variable-time and intended for research use.
"""

from hashlib import sha512
from secrets import token_bytes

_P = 2**255 - 19
_Q = 2**252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, -1, _P) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)
_SUITE = b"\x03"
_IDENTITY = (0, 1, 1, 0)
type _Point = tuple[int, int, int, int]


def _add(p: _Point, q: _Point) -> _Point:
    """Add extended Edwards points (X, Y, Z, T) with XY = ZT."""
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = (y1 - x1) * (y2 - x2) % _P
    b = (y1 + x1) * (y2 + x2) % _P
    c = 2 * _D * t1 * t2 % _P
    d = 2 * z1 * z2 % _P
    e, f, g, h = b - a, d - c, d + c, b + a
    return e * f % _P, g * h % _P, f * g % _P, e * h % _P


def _double(p: _Point) -> _Point:
    x, y, z, _ = p
    a, b, c = x * x % _P, y * y % _P, 2 * z * z % _P
    e = (x + y) ** 2 % _P - a - b
    g, h = b - a, -a - b
    f = g - c
    return e * f % _P, g * h % _P, f * g % _P, e * h % _P


def _mul(k: int, p: _Point) -> _Point:
    result = _IDENTITY
    while k:
        if k & 1:
            result = _add(result, p)
        p = _double(p)
        k >>= 1
    return result


def _negate(p: _Point) -> _Point:
    x, y, z, t = p
    return -x % _P, y, z, -t % _P


def _is_identity(p: _Point) -> bool:
    x, y, z, _ = p
    return x == 0 and y == z


def _encode(p: _Point) -> bytes:
    x, y, z, _ = p
    inv_z = pow(z, -1, _P)
    affine_x, affine_y = x * inv_z % _P, y * inv_z % _P
    return (affine_y | ((affine_x & 1) << 255)).to_bytes(32, "little")


def _decode(encoded: bytes) -> _Point:
    """Decode a canonical RFC 8032 compressed point."""
    if len(encoded) != 32:
        raise ValueError("invalid point length")
    bits = int.from_bytes(encoded, "little")
    sign = bits >> 255
    y = bits & (2**255 - 1)
    if y >= _P:
        raise ValueError("noncanonical point")
    y2 = y * y % _P
    u, v = (y2 - 1) % _P, (_D * y2 + 1) % _P
    # Recover sqrt(u/v) with the combined exponentiation from RFC 8032.
    v3 = pow(v, 3, _P)
    x = u * v3 * pow(u * v3 * v3 * v % _P, (_P - 5) // 8, _P) % _P
    check = v * x * x % _P
    if check == -u % _P:
        x = x * _SQRT_M1 % _P
    elif check != u:
        raise ValueError("point is not on Edwards25519")
    if x == 0 and sign:
        raise ValueError("noncanonical sign for zero")
    if (x & 1) != sign:
        x = _P - x
    return x, y, 1, x * y % _P


_BASE = _decode(bytes.fromhex("58" + "66" * 31))


def _secret_scalar(seed: bytes) -> tuple[int, bytes]:
    if len(seed) != 32:
        raise ValueError("secret seed must be 32 bytes")
    hashed = sha512(seed).digest()
    scalar = int.from_bytes(hashed[:32], "little")
    scalar = (scalar & (2**254 - 8)) | 2**254
    return scalar, hashed[32:]


def _encode_to_curve(pk: bytes, alpha: bytes) -> _Point:
    """Hash to the prime-order subgroup using RFC 9381 §5.4.1.1."""
    prefix = sha512(_SUITE + b"\x01" + pk)
    prefix.update(alpha)
    for counter in range(256):
        hasher = prefix.copy()
        hasher.update(bytes((counter, 0)))
        try:
            point = _decode(hasher.digest()[:32])
        except ValueError:
            continue
        point = _mul(8, point)
        if not _is_identity(point):
            return point
    raise ValueError("encode-to-curve exhausted all 256 counters")


def _challenge(y: _Point, h: _Point, gamma: _Point, u: _Point, v: _Point) -> bytes:
    """Return the 16 little-endian challenge bytes from RFC 9381 §5.4.3."""
    points = b"".join(_encode(p) for p in (y, h, gamma, u, v))
    return sha512(_SUITE + b"\x02" + points + b"\x00").digest()[:16]


def _decode_proof(pi: bytes) -> tuple[_Point, int, int]:
    if len(pi) != 80:
        raise ValueError("proof must be 80 bytes")
    gamma = _decode(pi[:32])
    c = int.from_bytes(pi[32:48], "little")
    s = int.from_bytes(pi[48:], "little")
    if s >= _Q:
        raise ValueError("noncanonical proof scalar")
    return gamma, c, s


def _hash_gamma(gamma: _Point) -> bytes:
    return sha512(_SUITE + b"\x03" + _encode(_mul(8, gamma)) + b"\x00").digest()


def keygen(seed32: bytes | None = None) -> tuple[bytes, bytes]:
    """Return the 32-byte secret seed and 32-byte public key."""
    sk = token_bytes(32) if seed32 is None else seed32
    x, _ = _secret_scalar(sk)
    return sk, _encode(_mul(x, _BASE))


def prove(sk: bytes, alpha: bytes) -> bytes:
    """Generate the deterministic 80-byte proof for alpha."""
    x, nonce_prefix = _secret_scalar(sk)
    y = _mul(x, _BASE)
    h = _encode_to_curve(_encode(y), alpha)
    gamma = _mul(x, h)
    # RFC 9381 §5.4.2.2 uses the second half of SHA-512(SK) and encoded H.
    k = int.from_bytes(sha512(nonce_prefix + _encode(h)).digest(), "little") % _Q
    c_bytes = _challenge(y, h, gamma, _mul(k, _BASE), _mul(k, h))
    s = (k + int.from_bytes(c_bytes, "little") * x) % _Q
    return _encode(gamma) + c_bytes + s.to_bytes(32, "little")


def proof_to_hash(pi: bytes) -> bytes:
    """Derive the 64-byte output from a locally made or verified proof.

    Raise ValueError on malformed encoding. This function does not verify pi.
    """
    gamma, _, _ = _decode_proof(pi)
    return _hash_gamma(gamma)


def verify(pk: bytes, pi: bytes, alpha: bytes) -> tuple[bool, bytes | None]:
    """Validate the public key and verify the proof for alpha."""
    try:
        y = _decode(pk)
        if _is_identity(_mul(8, y)):  # RFC 9381 §5.4.5
            return False, None
        gamma, c, s = _decode_proof(pi)
        h = _encode_to_curve(pk, alpha)
    except ValueError:
        return False, None
    u = _add(_mul(s, _BASE), _negate(_mul(c, y)))
    v = _add(_mul(s, h), _negate(_mul(c, gamma)))
    if _challenge(y, h, gamma, u, v) != pi[32:48]:
        return False, None
    return True, _hash_gamma(gamma)
