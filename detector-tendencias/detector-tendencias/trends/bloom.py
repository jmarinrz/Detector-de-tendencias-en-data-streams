"""Filtro de Bloom (Bloom, 1970) con doble hashing (Kirsch y Mitzenmacher, 2006).

Las k posiciones se obtienen como g_i(x) = h1(x) + i·h2(x) (mod m); con solo dos
hashes se conserva la misma tasa asintótica de falsos positivos

    p ≈ (1 − e^{−kn/m})^k,   óptimo k* = (m/n)·ln 2,   m = −n·ln p / (ln 2)^2.
"""
from __future__ import annotations

import math

import numpy as np

from .hashing import MASK64, fingerprint64, mix64, mix64_vec


class BloomFilter:
    def __init__(self, m: int, k: int, seed: int = 0):
        self.m, self.k, self.seed = int(m), int(k), seed
        self.bits = np.zeros((self.m + 7) // 8, dtype=np.uint8)
        self.n = 0                                 # inserciones realizadas

    @staticmethod
    def params(n: int, p: float) -> tuple[int, int]:
        m = math.ceil(-n * math.log(p) / math.log(2) ** 2)
        k = max(1, round(m / n * math.log(2)))
        return m, k

    @classmethod
    def for_capacity(cls, n: int, p: float, seed: int = 0) -> "BloomFilter":
        m, k = cls.params(n, p)
        return cls(m, k, seed)

    def fp_rate_theory(self, n: int | None = None) -> float:
        n = self.n if n is None else n
        return (1 - math.exp(-self.k * n / self.m)) ** self.k

    def memory_bytes(self) -> int:
        return self.bits.nbytes

    # ------------------------------------------------------------------ flujo
    def _positions(self, fp: int):
        h1 = mix64(fp, 2 * self.seed)
        h2 = mix64(fp, 2 * self.seed + 1) | 1
        return [((h1 + i * h2) & MASK64) % self.m for i in range(self.k)]

    def add_fp(self, fp: int) -> None:
        for p in self._positions(fp):
            self.bits[p >> 3] |= 1 << (p & 7)
        self.n += 1

    def contains_fp(self, fp: int) -> bool:
        return all(self.bits[p >> 3] & (1 << (p & 7)) for p in self._positions(fp))

    def add(self, clave: str) -> None:
        self.add_fp(fingerprint64(clave))

    def __contains__(self, clave: str) -> bool:
        return self.contains_fp(fingerprint64(clave))

    # -------------------------------------------------------------- vectorizado
    def _positions_vec(self, fps: np.ndarray) -> np.ndarray:
        h1 = mix64_vec(fps, 2 * self.seed)
        h2 = mix64_vec(fps, 2 * self.seed + 1) | np.uint64(1)
        i = np.arange(self.k, dtype=np.uint64)[:, None]
        with np.errstate(over="ignore"):
            return ((h1[None, :] + i * h2[None, :]) % np.uint64(self.m)).astype(np.int64)

    def add_many(self, fps: np.ndarray) -> "BloomFilter":
        pos = self._positions_vec(fps).ravel()
        np.bitwise_or.at(self.bits, pos >> 3, (1 << (pos & 7)).astype(np.uint8))
        self.n += len(fps)
        return self

    def contains_many(self, fps: np.ndarray) -> np.ndarray:
        pos = self._positions_vec(fps)
        return np.all((self.bits[pos >> 3] >> (pos & 7)) & 1, axis=0).astype(bool)
