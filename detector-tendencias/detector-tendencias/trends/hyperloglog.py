"""HyperLogLog (Flajolet, Fusy, Gandouet y Meunier, 2007) con hash de 64 bits.

m = 2^b registros. Los primeros b bits del hash eligen el registro; en él se guarda
el máximo ρ = (posición del primer 1 en los 64 − b bits restantes). Error estándar
relativo ≈ 1,04/√m. Con hash de 64 bits ρ ≤ 64 − b + 1, así que cada registro cabe
en 6 bits y no hace falta la corrección de rango grande del artículo original
(pensada para hashes de 32 bits). Sí se aplica la de rango pequeño (linear counting).
"""
from __future__ import annotations

import math

import numpy as np

from .hashing import bit_length_vec, fingerprint64, mix64, mix64_vec


def alpha(m: int) -> float:
    return {16: 0.673, 32: 0.697, 64: 0.709}.get(m, 0.7213 / (1 + 1.079 / m))


class HyperLogLog:
    def __init__(self, b: int = 11, seed: int = 0):
        if not 4 <= b <= 18:
            raise ValueError("b debe estar entre 4 y 18")
        self.b, self.m, self.seed = b, 1 << b, seed
        self.L = 64 - b                          # bits que quedan tras el índice
        self.reg = np.zeros(self.m, dtype=np.uint8)

    @staticmethod
    def std_error(b: int) -> float:
        return 1.04 / math.sqrt(1 << b)

    def memory_bytes(self, teorica: bool = True) -> float:
        """Teórica: 6 bits por registro. La implementación usa 1 byte por registro."""
        return self.m * 6 / 8 if teorica else self.reg.nbytes

    # ------------------------------------------------------------------ flujo
    def add_fp(self, fp: int) -> None:
        h = mix64(fp, self.seed)
        idx = h >> self.L
        resto = h & ((1 << self.L) - 1)
        rho = self.L - resto.bit_length() + 1
        if rho > self.reg[idx]:
            self.reg[idx] = rho

    def add(self, clave: str) -> None:
        self.add_fp(fingerprint64(clave))

    # -------------------------------------------------------------- vectorizado
    def add_many(self, fps: np.ndarray) -> "HyperLogLog":
        h = mix64_vec(fps, self.seed)
        idx = (h >> np.uint64(self.L)).astype(np.int64)
        resto = h & np.uint64((1 << self.L) - 1)
        rho = (self.L - bit_length_vec(resto) + 1).astype(np.uint8)
        np.maximum.at(self.reg, idx, rho)
        return self

    # ------------------------------------------------------------ estimación
    def raw_estimate(self) -> float:
        z = np.sum(np.ldexp(1.0, -self.reg.astype(np.int64)))
        return alpha(self.m) * self.m * self.m / z

    def estimate(self) -> float:
        e = self.raw_estimate()
        ceros = int(np.count_nonzero(self.reg == 0))
        if e <= 2.5 * self.m and ceros > 0:     # rango pequeño: linear counting
            return self.m * math.log(self.m / ceros)
        return e
