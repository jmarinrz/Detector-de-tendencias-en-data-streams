"""Count-Min Sketch (Cormode y Muthukrishnan, 2005) y detector de heavy hitters.

Garantía: con w = ⌈e/ε⌉ columnas y d = ⌈ln(1/δ)⌉ filas, para cada elemento x

    f(x) ≤ f̂(x)                          (siempre)
    P[ f̂(x) − f(x) ≥ ε·N ] ≤ δ            (por elemento)

donde N es el número de eventos procesados.
"""
from __future__ import annotations

import math
import random

import numpy as np

from .hashing import CarterWegman, fingerprint64


class CountMinSketch:
    def __init__(self, w: int, d: int, seed: int = 0):
        self.w, self.d, self.seed = int(w), int(d), seed
        rng = random.Random(seed)
        self.hashes = [CarterWegman(self.w, rng) for _ in range(self.d)]
        self.table = np.zeros((self.d, self.w), dtype=np.uint32)   # contadores de 32 bits
        self.N = 0

    # --------------------------------------------------------------- parámetros
    @staticmethod
    def params(eps: float, delta: float) -> tuple[int, int]:
        """(w, d) que garantizan error ≤ εN con probabilidad ≥ 1 − δ."""
        return math.ceil(math.e / eps), math.ceil(math.log(1 / delta))

    @classmethod
    def from_eps_delta(cls, eps: float, delta: float, seed: int = 0) -> "CountMinSketch":
        w, d = cls.params(eps, delta)
        return cls(w, d, seed)

    @property
    def eps(self) -> float:
        return math.e / self.w

    @property
    def delta(self) -> float:
        return math.exp(-self.d)

    def memory_bytes(self) -> int:
        return self.table.nbytes

    # ------------------------------------------------------- flujo (evento a evento)
    def add_fp(self, fp: int, c: int = 1) -> None:
        t = self.table
        for j, h in enumerate(self.hashes):
            t[j, h(fp)] += c
        self.N += c

    def query_fp(self, fp: int) -> int:
        t = self.table
        return int(min(t[j, h(fp)] for j, h in enumerate(self.hashes)))

    def add(self, clave: str, c: int = 1) -> None:
        self.add_fp(fingerprint64(clave), c)

    def query(self, clave: str) -> int:
        return self.query_fp(fingerprint64(clave))

    # -------------------------------------------- vectorizado (para experimentos)
    def add_counts(self, fps: np.ndarray, counts: np.ndarray) -> "CountMinSketch":
        """Suma un vector de frecuencias completo. Como el sketch es lineal, el estado
        resultante es idéntico al de procesar los eventos uno a uno (ver pruebas)."""
        counts = np.asarray(counts, dtype=np.int64)
        for j, h in enumerate(self.hashes):
            self.table[j] += np.bincount(h.vec(fps), weights=counts, minlength=self.w).astype(np.uint32)
        self.N += int(counts.sum())
        return self

    def query_many(self, fps: np.ndarray) -> np.ndarray:
        est = None
        for j, h in enumerate(self.hashes):
            row = self.table[j, h.vec(fps)].astype(np.int64)
            est = row if est is None else np.minimum(est, row)
        return est


class HeavyHitters:
    """Tendencias = elementos con f(x) ≥ φ·N, sobre un Count-Min Sketch.

    Al llegar x se consulta f̂(x); si f̂(x) ≥ φ·N(t) se guarda como candidato. Como
    f̂ nunca subestima, todo elemento con f(x) ≥ φ·N queda entre los candidatos
    (exhaustividad determinista). Un reportado tiene f(x) ≥ (φ − ε)·N con
    probabilidad ≥ 1 − δ.
    """

    def __init__(self, cms: CountMinSketch, phi: float):
        self.cms, self.phi = cms, phi
        self.cand: dict[str, int] = {}
        self._fp: dict[str, int] = {}
        self._min_prune = max(64, math.ceil(2 / phi))   # tras podar quedan ≲ 1/(φ−ε) candidatos
        self._next_prune = self._min_prune
        self.max_cand = 0                                 # máximo de candidatos simultáneos

    def add(self, clave: str, fp: int | None = None) -> None:
        fp = fingerprint64(clave) if fp is None else fp
        self.cms.add_fp(fp)
        est = self.cms.query_fp(fp)
        if est >= self.phi * self.cms.N:
            self.cand[clave] = est
            self._fp[clave] = fp
            if len(self.cand) > self.max_cand:
                self.max_cand = len(self.cand)
        if len(self.cand) >= self._next_prune:
            self._prune()

    def _prune(self) -> None:
        umbral = self.phi * self.cms.N
        for k in [k for k, v in self.cand.items() if v < umbral]:
            del self.cand[k], self._fp[k]
        self._next_prune = max(self._min_prune, 2 * len(self.cand))

    def report(self) -> list[tuple[str, int]]:
        """Heavy hitters al cierre de la ventana, ordenados por frecuencia estimada."""
        umbral = self.phi * self.cms.N
        out = [(k, self.cms.query_fp(self._fp[k])) for k in self.cand]
        return sorted([(k, e) for k, e in out if e >= umbral], key=lambda t: -t[1])

    def memory_bytes(self, pico: bool = True) -> int:
        # tabla + candidatos (huella de 8 B + contador de 4 B por candidato)
        return self.cms.memory_bytes() + 12 * (self.max_cand if pico else len(self.cand))
