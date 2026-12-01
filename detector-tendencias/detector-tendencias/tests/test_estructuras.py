"""Pruebas unitarias: casos calculables a mano, propiedades deterministas y equivalencia
entre el procesamiento evento a evento y la construcción vectorizada.

Ejecutar con:  python -m pytest -q
"""
import math
import random
from collections import Counter
from itertools import product

import numpy as np
import pytest

from trends import AMSSketch, BloomFilter, CountMinSketch, HeavyHitters, HyperLogLog, ReservoirSampler
from trends.hashing import (P31, CarterWegman, bit_length_vec, fingerprint64, fingerprints,
                            four_wise_coeffs, four_wise_sign, four_wise_sign_matrix, mix64, mix64_vec)


def flujo_zipf(n, u, s=1.1, seed=0):
    rng = np.random.default_rng(seed)
    p = 1 / np.arange(1, u + 1) ** s
    return [f"item{int(i)}" for i in rng.choice(u, size=n, p=p / p.sum())]


# --------------------------------------------------------------- caso manual CMS
class TablaHash:
    """Hash dado por una tabla explícita (para el ejemplo calculado a mano)."""
    def __init__(self, tabla):
        self.tabla = tabla

    def __call__(self, x):
        return self.tabla[x]


def test_count_min_caso_manual():
    # Flujo A A B C A B D, w = 4, d = 2, con hashes fijados a mano:
    #   h1: A→0 B→1 C→0 D→3        h2: A→2 B→2 C→1 D→0
    # Fila 1 = [A+C, B, 0, D] = [4, 2, 0, 1];  Fila 2 = [D, C, A+B, 0] = [1, 1, 5, 0]
    cms = CountMinSketch(w=4, d=2)
    cms.hashes = [TablaHash({"A": 0, "B": 1, "C": 0, "D": 3}), TablaHash({"A": 2, "B": 2, "C": 1, "D": 0})]
    for x in "AABCABD":
        cms.add_fp(x)
    assert cms.table.tolist() == [[4, 2, 0, 1], [1, 1, 5, 0]]
    est = {x: cms.query_fp(x) for x in "ABCD"}
    assert est == {"A": 4, "B": 2, "C": 1, "D": 1}       # real: A=3, B=2, C=1, D=1
    assert cms.N == 7


def test_count_min_nunca_subestima_y_lineal():
    flujo = flujo_zipf(20_000, 3_000, seed=1)
    a = CountMinSketch(w=50, d=3, seed=7)
    for x in flujo:
        a.add(x)
    c = Counter(flujo)
    claves = list(c)
    fps = fingerprints(claves)
    f = np.array([c[k] for k in claves])
    b = CountMinSketch(w=50, d=3, seed=7).add_counts(fps, f)
    assert np.array_equal(a.table, b.table)                 # mismo estado por linealidad
    est = b.query_many(fps)
    assert np.all(est >= f)                                 # f̂ ≥ f siempre
    assert all(a.query(k) == e for k, e in zip(claves[:200], est[:200]))


def test_parametros_count_min():
    assert CountMinSketch.params(0.01, 0.01) == (272, 5)    # ejemplo de la propuesta


def test_carter_wegman_vectorizado():
    h = CarterWegman(997, random.Random(3))
    xs = np.array([fingerprint64(f"k{i}") for i in range(500)], dtype=np.uint64)
    assert [h(int(x)) for x in xs] == h.vec(xs).tolist()


def test_heavy_hitters_exhaustividad():
    flujo = flujo_zipf(30_000, 5_000, s=1.2, seed=2)
    phi = 0.01
    hh = HeavyHitters(CountMinSketch(w=30, d=2, seed=1), phi)  # sketch pequeño: muchas colisiones
    for x in flujo:
        hh.add(x)
    reales = {k for k, v in Counter(flujo).items() if v >= phi * len(flujo)}
    reportados = {k for k, _ in hh.report()}
    assert reales <= reportados                             # ningún heavy hitter se pierde


# ------------------------------------------------------------------- Bloom
def test_bloom_parametros_ejemplo_propuesta():
    m, k = BloomFilter.params(1_000_000, 0.01)
    assert (m, k) == (9_585_059, 7)
    assert abs(BloomFilter(m, k).fp_rate_theory(1_000_000) - 0.01) < 2e-4


def test_bloom_sin_falsos_negativos_y_vectorizado():
    claves = [f"usuario{i}" for i in range(5_000)]
    a = BloomFilter.for_capacity(5_000, 0.02, seed=4)
    for c in claves:
        a.add(c)
    assert all(c in a for c in claves)
    b = BloomFilter.for_capacity(5_000, 0.02, seed=4).add_many(fingerprints(claves))
    assert np.array_equal(a.bits, b.bits)
    otros = fingerprints([f"otro{i}" for i in range(2_000)])
    assert b.contains_many(otros).tolist() == [a.contains_fp(int(x)) for x in otros]


# ------------------------------------------------------------- HyperLogLog
def test_hll_caso_manual():
    h = HyperLogLog(b=4)                                    # m = 16 registros
    h.reg[:] = 1                                            # Σ 2^{-1} = 8
    assert math.isclose(h.raw_estimate(), 0.673 * 16 * 16 / 8)   # = 21,536
    h = HyperLogLog(b=4)
    for _ in range(100):
        h.add("mismo")                                      # un solo distinto
    assert np.count_nonzero(h.reg) == 1
    assert math.isclose(h.estimate(), 16 * math.log(16 / 15))    # linear counting ≈ 1,03


def test_hll_vectorizado_y_precision():
    fps = fingerprints([f"art{i}" for i in range(50_000)])
    a = HyperLogLog(b=11, seed=5)
    for x in fps[:3000]:
        a.add_fp(int(x))
    b = HyperLogLog(b=11, seed=5).add_many(fps[:3000])
    assert np.array_equal(a.reg, b.reg)
    est = HyperLogLog(b=11, seed=5).add_many(fps).estimate()
    assert abs(est / 50_000 - 1) < 4 * HyperLogLog.std_error(11)


def test_bit_length_vec():
    xs = np.array([0, 1, 2, 3, 255, 256, 2 ** 40 - 1, 2 ** 63, 2 ** 64 - 1], dtype=np.uint64)
    assert bit_length_vec(xs).tolist() == [int(x).bit_length() for x in xs]
    ys = np.array([fingerprint64(str(i)) for i in range(100)], dtype=np.uint64)
    assert mix64_vec(ys, 9).tolist() == [mix64(int(y), 9) for y in ys]


# --------------------------------------------------------------------- AMS
def test_ams_caso_manual_insesgado():
    # Flujo a, a, b: F2 = 2² + 1² = 5. Z = 2·s(a) + s(b). Las 4 asignaciones de signo
    # dan Z² ∈ {9, 1, 1, 9}; su promedio es exactamente F2 = 5.
    valores = [(2 * sa + sb) ** 2 for sa, sb in product((1, -1), repeat=2)]
    assert sorted(valores) == [1, 1, 9, 9] and sum(valores) / 4 == 5


def test_ams_parametros_corregidos():
    assert AMSSketch.params(0.1, 0.05) == (800, 21)         # t = ⌈2 ln 20 / ln(4/3)⌉ = 21


def test_signo_4_independiente():
    coef = four_wise_coeffs(40_000, np.random.default_rng(0))
    S = four_wise_sign_matrix(coef, np.array([11, 22, 33, 44], dtype=np.uint64))
    patrones = Counter(map(tuple, S.tolist()))              # una fila = signos de una función
    # 16 patrones de 4 signos, cada uno con frecuencia ≈ 1/16
    frec = np.array([patrones[p] for p in product((1, -1), repeat=4)]) / S.shape[0]
    assert np.all(np.abs(frec - 1 / 16) < 0.01)
    assert four_wise_sign(coef[:50], 33).tolist() == S[:50, 2].tolist()


def test_ams_streaming_igual_a_vectorizado_y_preciso():
    flujo = flujo_zipf(5_000, 800, seed=3)
    a = AMSSketch(s=64, t=5, seed=2)
    for x in flujo:
        a.add(x)
    c = Counter(flujo)
    claves = list(c)
    b = AMSSketch(s=64, t=5, seed=2).add_counts(fingerprints(claves), np.array([c[k] for k in claves]))
    assert np.array_equal(a.Z, b.Z)
    F2 = sum(v * v for v in c.values())
    assert abs(b.estimate() / F2 - 1) < 0.5


# --------------------------------------------------------------- Reservorio
def test_reservorio_primeros_k_y_uniformidad():
    r = ReservoirSampler(5, seed=0)
    for i in range(5):
        r.add(i)
    assert r.sample == [0, 1, 2, 3, 4]
    n, k, R = 20, 5, 20_000
    inclusion = Counter()
    for s in range(R):
        r = ReservoirSampler(k, seed=s)
        for i in range(n):
            r.add(i)
        inclusion.update(r.sample)
    frec = np.array([inclusion[i] for i in range(n)]) / R
    assert np.all(np.abs(frec - k / n) < 0.02)              # P(i ∈ muestra) = k/n = 0,25


def test_fingerprint_estable():
    assert fingerprint64("eswiki:Medellín") == fingerprint64("eswiki:Medellín")
    assert fingerprint64("a") != fingerprint64("b")
    assert P31 == 2_147_483_647
