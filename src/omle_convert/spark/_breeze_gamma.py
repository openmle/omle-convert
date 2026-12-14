"""Breeze's Gamma sampler on a commons-math3 Mersenne Twister, in Python.

Spark's LDA starts each document's inference from K draws of
breeze.stats.distributions.Gamma(gammaShape, 1/gammaShape) on a
org.apache.commons.math3.random.MersenneTwister seeded with the model's
inference seed. Reproducing those draws is what lets a converted LDA model
match Spark rather than land near it. Each step mirrors the Java/Scala one it is
named after: MT19937 seeded through init_by_array with the long split into two
ints, BitsStreamGenerator.nextDouble (two 26-bit draws) and nextGaussian
(Box-Muller, caching the second value), and Breeze's Gamma.draw (Marsaglia and
Tsang for shape > 1).
"""
import math

_N, _M = 624, 397


class _MersenneTwister:
    """org.apache.commons.math3.random.MersenneTwister."""

    def __init__(self, seed, as_long=True):
        if as_long:
            s = seed & 0xFFFFFFFFFFFFFFFF
            self._init_by_array([(s >> 32) & 0xFFFFFFFF, s & 0xFFFFFFFF])
        else:
            self._init_genrand(seed & 0xFFFFFFFF)
        self._gauss = None

    def _init_genrand(self, s):
        mt = [0] * _N
        mt[0] = s
        for i in range(1, _N):
            mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & 0xFFFFFFFF
        self._mt, self._i = mt, _N

    def _init_by_array(self, key):
        self._init_genrand(19650218)
        mt = self._mt
        i, j = 1, 0
        for _ in range(max(_N, len(key))):
            mt[i] = ((mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525)) + key[j] + j) & 0xFFFFFFFF
            i += 1
            j += 1
            if i >= _N:
                mt[0] = mt[_N - 1]
                i = 1
            if j >= len(key):
                j = 0
        for _ in range(_N - 1):
            mt[i] = ((mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941)) - i) & 0xFFFFFFFF
            i += 1
            if i >= _N:
                mt[0] = mt[_N - 1]
                i = 1
        mt[0] = 0x80000000

    def _next32(self):
        mt = self._mt
        if self._i >= _N:
            for k in range(_N):
                y = (mt[k] & 0x80000000) | (mt[(k + 1) % _N] & 0x7FFFFFFF)
                mt[k] = mt[(k + _M) % _N] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            self._i = 0
        y = mt[self._i]
        self._i += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y

    def next_double(self):
        high = (self._next32() >> 6) << 26
        low = self._next32() >> 6
        return (high | low) * 2.0 ** -52

    def next_gaussian(self):
        if self._gauss is not None:
            g, self._gauss = self._gauss, None
            return g
        x = self.next_double()
        y = self.next_double()
        alpha = 2 * math.pi * x
        r = math.sqrt(-2 * math.log(y))
        self._gauss = r * math.sin(alpha)
        return r * math.cos(alpha)


def gamma_draws(shape, scale, n, seed, as_long=True):
    """n draws of breeze.stats.distributions.Gamma(shape, scale) seeded as Spark seeds it."""
    rng = _MersenneTwister(seed, as_long)
    return [_draw(rng, shape, scale) for _ in range(n)]


def _draw(rng, shape, scale):
    if shape == 1.0:
        return scale * -math.log(rng.next_double())
    if shape < 1.0:
        while True:
            u = rng.next_double()
            e = -math.log(rng.next_double())
            if u <= 1.0 - shape:
                x = u ** (1.0 / shape)
                if x <= e:
                    return scale * x
            else:
                y = -math.log((1.0 - u) / shape)
                x = (1.0 - shape + shape * y) ** (1.0 / shape)
                if x <= e + y:
                    return scale * x
    d = shape - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        while True:
            x = rng.next_gaussian()
            v = 1.0 + c * x
            if v > 0:
                break
        v = v * v * v
        x2 = x * x
        u = rng.next_double()
        if u < 1.0 - 0.0331 * (x2 * x2) or math.log(u) < 0.5 * x2 + d * (1.0 - v + math.log(v)):
            return scale * d * v
