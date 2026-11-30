"""Deterministic Gaussian sampling and fixed-point encoding for audits."""

import hmac
import math
import operator
from hashlib import sha256

import numpy as np


def seed_from_beta(beta: bytes) -> int:
    """Read the first 32 bytes of beta as an unsigned big-endian seed."""
    if len(beta) < 32:
        raise ValueError("beta must contain at least 32 bytes")
    return int.from_bytes(beta[:32], "big")


def gaussian(seed: int, n: int, sigma: float) -> np.ndarray:
    """Draw n float64 samples with standard deviation sigma."""
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    return np.random.Generator(np.random.PCG64(seed)).standard_normal(n, dtype=np.float64) * sigma


def _fraction_bits(frac_bits: int) -> int:
    bits = operator.index(frac_bits)
    if not 0 <= bits <= 1023:
        raise ValueError("frac_bits must be between 0 and 1023 for float64 scaling")
    return bits


def quantize(x: np.ndarray, frac_bits: int = 16) -> np.ndarray:
    """Round to signed fixed point, ties to even, rejecting invalid values."""
    scale = math.ldexp(1.0, _fraction_bits(frac_bits))
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = np.rint(np.asarray(x, dtype=np.float64) * scale)
    # The upper bound is exclusive because float64 rounds 2**63 - 1 to 2**63.
    if not np.all((rounded >= -(2.0**63)) & (rounded < 2.0**63)):
        raise OverflowError("quantized values must be finite and fit in int64")
    return rounded.astype(np.int64)


def dequantize(q: np.ndarray, frac_bits: int = 16) -> np.ndarray:
    """Convert signed fixed-point values to float64."""
    return np.asarray(q, dtype=np.float64) * math.ldexp(1.0, -_fraction_bits(frac_bits))


def digest(q: np.ndarray) -> bytes:
    """Hash canonical little-endian int64 data in C order."""
    return sha256(q.astype("<i8", copy=False).tobytes()).digest()


def _add_noise(q_delta: np.ndarray, sigma: float, beta: bytes, frac_bits: int) -> np.ndarray:
    q_noise = quantize(gaussian(seed_from_beta(beta), q_delta.size, sigma), frac_bits)
    q_noise = q_noise.reshape(q_delta.shape)
    q_noisy = q_delta + q_noise
    # Wrapped sums with two operands of the same sign reverse sign.
    if np.any(((q_delta ^ q_noisy) & (q_noise ^ q_noisy)) < 0):
        raise OverflowError("noisy fixed-point sum exceeds int64 range")
    return q_noisy


def make_noisy(
    delta_float: np.ndarray, sigma: float, beta: bytes, frac_bits: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize the delta and its noise independently, then add in int64."""
    q_delta = quantize(delta_float, frac_bits)
    return q_delta, _add_noise(q_delta, sigma, beta, frac_bits)


def hmac_seed(key: bytes, t: int, beacon: bytes) -> bytes:
    """Derive 64 bytes using HMAC-SHA512 over uint64 big-endian t and beacon."""
    return hmac.digest(key, t.to_bytes(8, "big") + beacon, "sha512")


def commit_key(key: bytes) -> bytes:
    """Return the SHA-256 commitment to the fallback key."""
    return sha256(key).digest()
