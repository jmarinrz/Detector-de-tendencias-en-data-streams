"""Estimador AMS del segundo momento F2 = Σ f_i² (Alon, Matias y Szegedy, 1996).

Cada acumulador guarda Z = Σ_t s(a_t) = Σ_i f_i·s(i), con s una función de signo ±1
tomada de una familia 4-independiente. E[Z²] = F2 y Var(Z²) = 2(F2² − F4) ≤ 2F2².

* Media de s copias  → Chebyshev: P(|Ȳ − F2| ≥ εF2) ≤ 2/(sε²); con s = ⌈8/ε²⌉ ≤ 1/4.
* Mediana de t medias → la mediana falla solo si al menos t/2 medias fallan; por
  Chernoff P ≤ (4·¼·¾)^{t/2} = (3/4)^{t/2}, así que t = ⌈2·ln(1/δ)/ln(4/3)⌉.
"""
from __future__ import annotations

import math

import numpy as np

from .hashing import fingerprint64, four_wise_coeffs, four_wise_sign, four_wise_sign_matrix


class AMSSketch:
    def __init__(self, s: int, t: int, seed: int = 0):
        self.s, self.t, self.seed = int(s), int(t), seed
        self.coef = four_wise_coeffs(self.s * self.t, np.random.default_rng(seed))
        self.Z = np.zeros(self.s * self.t, dtype=np.int64)

    @staticmethod
    def params(eps: float, delta: float) -> tuple[int, int]:
        return math.ceil(8 / eps ** 2), math.ceil(2 * math.log(1 / delta) / math.log(4 / 3))

    @classmethod
    def from_eps_delta(cls, eps: float, delta: float, seed: int = 0) -> "AMSSketch":
        s, t = cls.params(eps, delta)
        return cls(s, t, seed)

    def memory_bytes(self, incluir_hash: bool = True) -> int:
        """Acumuladores de 8 B; cada uno necesita además 4 coeficientes de 4 B."""
        return self.Z.nbytes + (self.s * self.t * 16 if incluir_hash else 0)

    # ------------------------------------------------------------------ flujo
    def add_fp(self, fp: int, c: int = 1) -> None:
        self.Z += c * four_wise_sign(self.coef, fp)

    def add(self, clave: str, c: int = 1) -> None:
        self.add_fp(fingerprint64(clave), c)

    # -------------------------------------------------------------- vectorizado
    def add_counts(self, fps: np.ndarray, counts: np.ndarray) -> "AMSSketch":
        f = np.asarray(counts, dtype=np.float64)
        bloque = max(8, int(3e6 // max(1, len(f))))      # limita la matriz de signos a ~3M celdas
        for i in range(0, len(self.Z), bloque):
            S = four_wise_sign_matrix(self.coef[i:i + bloque], fps)
            self.Z[i:i + bloque] += np.rint(S.astype(np.float64) @ f).astype(np.int64)
        return self

    # ------------------------------------------------------------ estimación
    def estimate(self, s: int | None = None, t: int | None = None) -> float:
        """Mediana de t medias de s copias. Con s, t menores que los del sketch se usa
        un subconjunto de acumuladores (útil para barrer tamaños en un solo cálculo)."""
        s = self.s if s is None else s
        t = self.t if t is None else t
        Y = (self.Z.astype(np.float64) ** 2).reshape(self.t, self.s)[:t, :s].mean(axis=1)
        return float(np.median(Y))
