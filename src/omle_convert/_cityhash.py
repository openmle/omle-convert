"""CatBoost's categorical-feature hash, in pure Python.

CatBoost never stores category strings in a model. A one-hot split stores the
hash of the category it tests, and a CTR table is keyed by hashes. To map a
category string onto those, the converter has to compute the same hash:
CityHash64 of the value's UTF-8 string, truncated to its low 32 bits and read
as a signed int32.

CatBoost bundles CityHash 1.0.0. Up to 64 bytes it agrees with later releases;
above 64 bytes 1.0.1 changed the mixing, and CatBoost keeps the original. The
implementation below was checked against hashes CatBoost itself reports
(through its Python model export) for strings of every length class from 0 to
200 bytes, including multibyte UTF-8; see tests/test_catboost.py.

Conversion-time only, so speed is not a concern.
"""
from __future__ import annotations

import struct

_M = (1 << 64) - 1
_K0 = 0xC3A5C85C97CB3127
_K1 = 0xB492B66FBE98F273
_K2 = 0x9AE16A3B2F90404F
_K3 = 0xC949D7C7509E6557
_KMUL = 0x9DDFEA08EB382D69


def _f64(s: bytes, i: int) -> int:
    return struct.unpack_from("<Q", s, i)[0]


def _f32(s: bytes, i: int) -> int:
    return struct.unpack_from("<I", s, i)[0]


def _rot(v: int, n: int) -> int:
    return v if n == 0 else ((v >> n) | (v << (64 - n))) & _M


def _shift_mix(v: int) -> int:
    return v ^ (v >> 47)


def _hash16(u: int, v: int) -> int:
    a = ((u ^ v) * _KMUL) & _M
    a ^= a >> 47
    b = ((v ^ a) * _KMUL) & _M
    b ^= b >> 47
    return (b * _KMUL) & _M


def _len0to16(s: bytes) -> int:
    n = len(s)
    if n > 8:
        a, b = _f64(s, 0), _f64(s, n - 8)
        return _hash16(a, _rot((b + n) & _M, n)) ^ b
    if n >= 4:
        return _hash16((n + (_f32(s, 0) << 3)) & _M, _f32(s, n - 4))
    if n > 0:
        a, b, c = s[0], s[n >> 1], s[n - 1]
        y = (a + (b << 8)) & 0xFFFFFFFF
        z = (n + (c << 2)) & 0xFFFFFFFF
        return (_shift_mix(((y * _K2) ^ (z * _K3)) & _M) * _K2) & _M
    return _K2


def _len17to32(s: bytes) -> int:
    n = len(s)
    a = (_f64(s, 0) * _K1) & _M
    b = _f64(s, 8)
    c = (_f64(s, n - 8) * _K2) & _M
    d = (_f64(s, n - 16) * _K0) & _M
    return _hash16((_rot((a - b) & _M, 43) + _rot(c, 30) + d) & _M,
                   (a + _rot(b ^ _K3, 20) - c + n) & _M)


def _len33to64(s: bytes) -> int:
    n = len(s)
    z = _f64(s, 24)
    a = (_f64(s, 0) + (n + _f64(s, n - 16)) * _K0) & _M
    b = _rot((a + z) & _M, 52)
    c = _rot(a, 37)
    a = (a + _f64(s, 8)) & _M
    c = (c + _rot(a, 7)) & _M
    a = (a + _f64(s, 16)) & _M
    vf = (a + z) & _M
    vs = (b + _rot(a, 31) + c) & _M
    a = (_f64(s, 16) + _f64(s, n - 32)) & _M
    z = _f64(s, n - 8)
    b = _rot((a + z) & _M, 52)
    c = _rot(a, 37)
    a = (a + _f64(s, n - 24)) & _M
    c = (c + _rot(a, 7)) & _M
    a = (a + _f64(s, n - 16)) & _M
    wf = (a + z) & _M
    ws = (b + _rot(a, 31) + c) & _M
    r = _shift_mix(((vf + ws) * _K2 + (wf + vs) * _K0) & _M)
    return (_shift_mix((r * _K0 + vs) & _M) * _K2) & _M


def _weak32(s: bytes, i: int, a: int, b: int) -> tuple[int, int]:
    w, x, y, z = _f64(s, i), _f64(s, i + 8), _f64(s, i + 16), _f64(s, i + 24)
    a = (a + w) & _M
    b = _rot((b + a + z) & _M, 21)
    c = a
    a = (a + x + y) & _M
    b = (b + _rot(a, 44)) & _M
    return (a + z) & _M, (b + c) & _M


def _over64(s: bytes) -> int:
    """CityHash 1.0.0's path for strings over 64 bytes."""
    n = len(s)
    x = _f64(s, 0)
    y = _f64(s, n - 16) ^ _K1
    z = _f64(s, n - 56) ^ _K0
    v = _weak32(s, n - 64, n, y)
    w = _weak32(s, n - 32, (n * _K1) & _M, _K0)
    z = (z + _shift_mix(v[1]) * _K1) & _M
    x = (_rot((z + x) & _M, 39) * _K1) & _M
    y = (_rot(y, 33) * _K1) & _M
    left = (n - 1) & ~63
    i = 0
    while True:
        x = (_rot((x + y + v[0] + _f64(s, i + 16)) & _M, 37) * _K1) & _M
        y = (_rot((y + v[1] + _f64(s, i + 48)) & _M, 42) * _K1) & _M
        x ^= w[1]
        y ^= v[0]
        z = _rot(z ^ w[0], 33)
        v = _weak32(s, i, (v[1] * _K1) & _M, (x + w[0]) & _M)
        w = _weak32(s, i + 32, (z + w[1]) & _M, y)
        z, x = x, z
        i += 64
        left -= 64
        if left == 0:
            break
    return _hash16((_hash16(v[0], w[0]) + _shift_mix(y) * _K1 + z) & _M,
                   (_hash16(v[1], w[1]) + x) & _M)


def city_hash64(s: bytes) -> int:
    """CityHash64 as CatBoost computes it (release 1.0.0)."""
    n = len(s)
    if n <= 16:
        return _len0to16(s)
    if n <= 32:
        return _len17to32(s)
    if n <= 64:
        return _len33to64(s)
    return _over64(s)


def catboost_cat_hash(value) -> int:
    """Hash of one categorical value, as CatBoost stores it (signed int32).

    CatBoost hashes the value's string form, so an integer category 5 and the
    string "5" are the same category.
    """
    h = city_hash64(str(value).encode("utf-8")) & 0xFFFFFFFF
    return h - (1 << 32) if h >= 1 << 31 else h


_MAGIC_MULT = 0x4906BA494954CB65


def catboost_combine_hash(a: int, b: int) -> int:
    """CatBoost's hash combiner, used to key CTR tables.

    A single-feature CTR is keyed by ``catboost_combine_hash(0, h)`` for the
    category's hash ``h``. Python's unbounded ints make the masking explicit;
    a negative ``h`` is taken as its 64-bit two's complement, as in CatBoost.
    """
    return (_MAGIC_MULT * ((a + _MAGIC_MULT * b) & _M)) & _M
