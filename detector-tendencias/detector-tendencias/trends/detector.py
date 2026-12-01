"""Detector de tendencias: procesa el flujo en una sola pasada con memoria fija.

Por cada ventana de tiempo (por defecto 1 hora) mantiene:
  * Count-Min Sketch + candidatos  → tendencias (heavy hitters, f ≥ φ·N_ventana)
  * HyperLogLog                     → F0, artículos distintos editados
  * AMS                             → F2, concentración de las ediciones
Y durante toda la sesión:
  * Filtro de Bloom                 → ¿el artículo ya había sido editado antes?
  * Reservorio                      → muestra uniforme de eventos para auditoría

Con validar=True guarda además los conteos exactos (solo para medir el error; esa
parte sí crece con el flujo y no forma parte de la solución).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from .ams import AMSSketch
from .bloom import BloomFilter
from .countmin import CountMinSketch, HeavyHitters
from .exact import ExactCounter
from .hashing import fingerprint64
from .hyperloglog import HyperLogLog
from .reservoir import ReservoirSampler


@dataclass
class Config:
    ventana_seg: int = 3600      # ventanas consecutivas de 1 h
    phi: float = 0.005           # tendencia: ≥ 0,5 % de las ediciones de la ventana
    eps: float = 0.001           # error aditivo máximo ε·N del Count-Min
    delta: float = 0.01          # probabilidad de fallo por elemento
    hll_b: int = 11              # 2^11 registros → error estándar ≈ 2,3 %
    ams_eps: float = 0.2
    ams_delta: float = 0.05
    bloom_n: int = 2_000_000     # artículos distintos esperados en la sesión
    bloom_p: float = 0.01
    reservoir_k: int = 1000
    seed: int = 0
    validar: bool = True


class DetectorTendencias:
    def __init__(self, cfg: Config = Config()):
        self.cfg = cfg
        self.bloom = BloomFilter.for_capacity(cfg.bloom_n, cfg.bloom_p, seed=cfg.seed)
        self.muestra = ReservoirSampler(cfg.reservoir_k, seed=cfg.seed)
        self.vistos_exacto: set[str] = set()
        self.reportes: list[dict] = []
        self._previas: set[str] = set()
        self._ventana: int | None = None
        self._nueva_ventana()

    def _nueva_ventana(self) -> None:
        c, s = self.cfg, self.cfg.seed + len(self.reportes)
        self.hh = HeavyHitters(CountMinSketch.from_eps_delta(c.eps, c.delta, seed=s), c.phi)
        self.hll = HyperLogLog(c.hll_b, seed=s)
        self.ams = AMSSketch.from_eps_delta(c.ams_eps, c.ams_delta, seed=s)
        self.exacto = ExactCounter() if c.validar else None
        self.nuevos_bloom = self.nuevos_exacto = 0
        self.t0 = time.perf_counter()

    def memoria_sketches(self) -> int:
        return (self.hh.memory_bytes() + int(self.hll.memory_bytes())
                + self.ams.memory_bytes() + self.bloom.memory_bytes() + 40 * self.cfg.reservoir_k)

    # ------------------------------------------------------------------ flujo
    def add(self, ts: float, clave: str, wiki: str) -> None:
        w = int(ts // self.cfg.ventana_seg)
        if self._ventana is None:
            self._ventana = w
        elif w > self._ventana:
            self._cerrar_ventana()
            self._ventana = w

        fp = fingerprint64(clave)              # se calcula una sola vez por evento
        self.hh.add(clave, fp)
        self.hll.add_fp(fp)
        self.ams.add_fp(fp)
        if not self.bloom.contains_fp(fp):     # "nunca visto" es siempre correcto
            self.bloom.add_fp(fp)
            self.nuevos_bloom += 1
        self.muestra.add((ts, clave, wiki))

        if self.exacto is not None:
            self.exacto.add(clave)
            if clave not in self.vistos_exacto:
                self.vistos_exacto.add(clave)
                self.nuevos_exacto += 1

    def procesar(self, eventos) -> list[dict]:
        for ts, clave, wiki in eventos:
            self.add(ts, clave, wiki)
        if self.hh.cms.N:
            self._cerrar_ventana()
        return self.reportes

    # ------------------------------------------------------- cierre de ventana
    def _cerrar_ventana(self) -> None:
        N = self.hh.cms.N
        tendencias = self.hh.report()
        claves = {k for k, _ in tendencias}
        r = {
            "inicio": self._ventana * self.cfg.ventana_seg,
            "N": N,
            "seg_proceso": time.perf_counter() - self.t0,
            "F0_est": self.hll.estimate(),
            "F2_est": self.ams.estimate(),
            "nuevos_bloom": self.nuevos_bloom,
            "tendencias": tendencias,
            "emergentes": sorted(claves - self._previas),
            "candidatos": self.hh.max_cand,
            "memoria_tendencias": self.hh.memory_bytes(),
            "memoria_sketches": self.memoria_sketches(),
        }
        if self.exacto is not None:
            ex = self.exacto
            reales = ex.heavy_hitters(self.cfg.phi)
            errores = [e - ex.counts[k] for k, e in tendencias]
            r.update({
                "F0": ex.F0,
                "F2": ex.F2,
                "nuevos_exacto": self.nuevos_exacto,
                "hh_reales": len(reales),
                "hh_reportados": len(tendencias),
                "hh_correctos": len(claves & reales.keys()),
                "recall": len(claves & reales.keys()) / len(reales) if reales else 1.0,
                "precision": len(claves & reales.keys()) / len(claves) if claves else 1.0,
                "max_error_hh": max(errores) if errores else 0,
                "cota_eps_N": self.cfg.eps * N,
                "min_f_reportado": min((ex.counts[k] for k in claves), default=0),
                "cota_phi_menos_eps": (self.cfg.phi - self.cfg.eps) * N,
                "memoria_exacta": ex.memory_bytes(),
                "top_exacto": ex.counts.most_common(10),
            })
        self.reportes.append(r)
        self._previas = claves
        self._nueva_ventana()

    def config(self) -> dict:
        return asdict(self.cfg)
