"""Funciones hash usadas por todas las estructuras.

Se separan dos niveles:

1. ``fingerprint64(clave)``: convierte una cadena (p. ej. ``"eswiki:Medellín"``) en un
   entero de 64 bits con BLAKE2b. Dos claves distintas coinciden con probabilidad
   ~2^-64, despreciable.

2. Familias con semilla sobre esa huella:

   * ``CarterWegman``: h(x) = ((a·x + b) mod p) mod w con p = 2^31 - 1 (primo de
     Mersenne). Es una familia 2-universal (independencia por pares), que es lo que
     exige la cota de Count-Min Sketch.
   * ``FourWiseSign``: polinomio de grado 3 con coeficientes aleatorios en Z_p; su bit
     de paridad da un signo ±1 4-independiente, que es lo que exige la cota de
     varianza de AMS.
   * ``mix64``: mezclador SplitMix64 con semilla. Lo usan Bloom y HyperLogLog, cuyo
     análisis supone hashes "completamente aleatorios" (heurística estándar).

Todas tienen versión escalar (para procesar el flujo evento a evento) y versión
vectorizada con NumPy (para barrer muchos parámetros y semillas en los experimentos).
Las pruebas unitarias verifican que ambas versiones den exactamente lo mismo.
"""
from __future__ import annotations

import hashlib
import random

import numpy as np

P31 = (1 << 31) - 1          # primo de Mersenne 2^31 - 1
MASK64 = (1 << 64) - 1

# Constantes de SplitMix64 (Steele, Lea y Flood, 2014)
_GOLDEN = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB


def fingerprint64(clave: str) -> int:
    """Huella de 64 bits de una cadena (BLAKE2b)."""
    return int.from_bytes(hashlib.blake2b(clave.encode("utf-8"), digest_size=8).digest(), "little")


def fingerprints(claves) -> np.ndarray:
    """Huellas de muchas claves como arreglo uint64."""
    return np.fromiter((fingerprint64(c) for c in claves), dtype=np.uint64)


# ----------------------------------------------------------------------------- mix64
def mix64(x: int, seed: int) -> int:
    """SplitMix64 de (x XOR semilla): 64 bits bien mezclados."""
    z = (x ^ ((seed * _GOLDEN) & MASK64)) & MASK64
    z = (z + _GOLDEN) & MASK64
    z = ((z ^ (z >> 30)) * _M1) & MASK64
    z = ((z ^ (z >> 27)) * _M2) & MASK64
    return z ^ (z >> 31)


def mix64_vec(x: np.ndarray, seed: int) -> np.ndarray:
    """Versión vectorizada de :func:`mix64` (aritmética uint64 con desborde módulo 2^64)."""
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = x ^ np.uint64((seed * _GOLDEN) & MASK64)
        z = z + np.uint64(_GOLDEN)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(_M1)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(_M2)
        return z ^ (z >> np.uint64(31))


def bit_length_vec(x: np.ndarray) -> np.ndarray:
    """``int.bit_length`` elemento a elemento para uint64 (sin pasar por flotantes)."""
    y = np.asarray(x, dtype=np.uint64).copy()
    n = np.zeros(y.shape, dtype=np.int64)
    for s in (32, 16, 8, 4, 2, 1):
        m = (y >> np.uint64(s)) > 0
        n[m] += s
        y[m] >>= np.uint64(s)
    n += (y > 0)
    return n


# ------------------------------------------------------------------- Carter-Wegman
class CarterWegman:
    """Familia 2-universal h(x) = ((a·x + b) mod p) mod w, p = 2^31 - 1.

    Para x ≠ y (tras reducir módulo p), P[h(x) = h(y)] ≤ 1/w + 1/p.
    """

    def __init__(self, w: int, rng: random.Random, a: int | None = None, b: int | None = None):
        self.w = int(w)
        self.a = rng.randrange(1, P31) if a is None else a
        self.b = rng.randrange(0, P31) if b is None else b

    def __call__(self, x: int) -> int:
        return ((self.a * (x % P31) + self.b) % P31) % self.w

    def vec(self, x: np.ndarray) -> np.ndarray:
        xr = (np.asarray(x, dtype=np.uint64) % np.uint64(P31)).astype(np.int64)
        return ((self.a * xr + self.b) % P31) % self.w   # a·x < 2^62: cabe en int64


# --------------------------------------------------------------------- 4-wise sign
def four_wise_coeffs(n: int, rng: np.random.Generator) -> np.ndarray:
    """Coeficientes (c3, c2, c1, c0) para n funciones de signo independientes."""
    return rng.integers(0, P31, size=(n, 4), dtype=np.int64)


def four_wise_poly(coef: np.ndarray, x: int) -> np.ndarray:
    """Evalúa los n polinomios c3·x³ + c2·x² + c1·x + c0 (mod p) en un solo x (Horner)."""
    xr = int(x) % P31
    acc = coef[:, 0].copy()
    for j in (1, 2, 3):
        acc = (acc * xr + coef[:, j]) % P31        # acc < p, x < p  ⇒ producto < 2^62
    return acc


def four_wise_sign(coef: np.ndarray, x: int) -> np.ndarray:
    """Signos ±1 (int64) de las n funciones para el elemento x."""
    return 1 - 2 * (four_wise_poly(coef, x) & 1)


def four_wise_sign_matrix(coef: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Matriz de signos (n_funciones × n_elementos) como int8."""
    xr = (np.asarray(xs, dtype=np.uint64) % np.uint64(P31)).astype(np.int64)[None, :]
    acc = np.repeat(coef[:, 0:1], xr.shape[1], axis=1)
    for j in (1, 2, 3):
        acc = (acc * xr + coef[:, j:j + 1]) % P31
    return (1 - 2 * (acc & 1)).astype(np.int8)
