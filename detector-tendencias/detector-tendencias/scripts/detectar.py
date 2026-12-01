#!/usr/bin/env python3
"""Ejecuta el detector de tendencias sobre un flujo grabado (real o simulado).

    python scripts/detectar.py data/recentchange.jsonl.gz --ventana-min 10
    python scripts/detectar.py data/simulado.jsonl.gz

Imprime las tendencias de cada ventana y guarda results/ventanas.json con las
estimaciones y, si --validar está activo (por defecto), su comparación con el conteo exacto.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trends import Config, DetectorTendencias  # noqa: E402
from trends.stream import leer_eventos  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("archivo")
    ap.add_argument("--ventana-min", type=float, default=60)
    ap.add_argument("--phi", type=float, default=0.005)
    ap.add_argument("--eps", type=float, default=0.001)
    ap.add_argument("--delta", type=float, default=0.01)
    ap.add_argument("--incluir-bots", action="store_true")
    ap.add_argument("--sin-validar", action="store_true")
    ap.add_argument("--salida", default=os.path.join("results", "ventanas.json"))
    a = ap.parse_args()

    cfg = Config(ventana_seg=int(a.ventana_min * 60), phi=a.phi, eps=a.eps, delta=a.delta,
                 validar=not a.sin_validar)
    det = DetectorTendencias(cfg)
    t0 = time.perf_counter()
    n = 0
    for ts, clave, wiki in leer_eventos(a.archivo, incluir_bots=a.incluir_bots):
        nv = len(det.reportes)
        det.add(ts, clave, wiki)
        n += 1
        if len(det.reportes) > nv:
            imprimir(det.reportes[-1])
    det.procesar([])          # cierra la última ventana
    seg = time.perf_counter() - t0

    # Igual que en experimentos.py: una última ventana con menos de la mitad de eventos que la
    # mediana es el corte de la captura, no una ventana real. Con N tan pequeño, φ·N son unas
    # pocas ediciones y cualquier página parecería tendencia, así que no se reporta.
    ult = det.reportes[-1]
    med = statistics.median(r["N"] for r in det.reportes[:-1]) if len(det.reportes) > 1 else 0
    if ult["N"] < 0.5 * med:
        ult["incompleta"] = True
        hora = time.strftime("%Y-%m-%d %H:%M", time.gmtime(ult["inicio"]))
        print(f"\n[{hora} UTC] N={ult['N']:,}  ventana incompleta (fin de la captura): se omite")
    else:
        imprimir(ult)

    p, ic = det.muestra.proportion(lambda e: e[2] == "enwiki")
    completos = n - ult["N"] if ult.get("incompleta") else n
    print(f"\n{completos:,} eventos en ventanas completas; {n:,} leídos en {seg:.1f} s "
          f"({n / seg:,.0f} eventos/s, lectura incluida)")
    print(f"Muestra de reservorio (k={cfg.reservoir_k}): {100 * p:.1f} % ± {100 * ic:.1f} % de eventos en enwiki")
    os.makedirs(os.path.dirname(a.salida) or ".", exist_ok=True)
    with open(a.salida, "w", encoding="utf-8") as f:
        json.dump({"config": det.config(), "eventos": n, "segundos": seg,
                   "reservorio_enwiki": [p, ic], "ventanas": det.reportes}, f, ensure_ascii=False, indent=1)
    print(f"Resultados en {a.salida}")


def imprimir(r: dict) -> None:
    hora = time.strftime("%Y-%m-%d %H:%M", time.gmtime(r["inicio"]))
    linea = f"\n[{hora} UTC] N={r['N']:,}  distintos≈{r['F0_est']:,.0f}  F2≈{r['F2_est']:.3g}"
    if "F0" in r:
        linea += f"  (exacto {r['F0']:,} / {r['F2']:.3g}; recall={r['recall']:.2f}, precisión={r['precision']:.2f})"
    print(linea)
    for clave, est in r["tendencias"][:10]:
        marca = " (nueva)" if clave in r["emergentes"] else ""
        print(f"   {est:>7,}  {clave}{marca}")


if __name__ == "__main__":
    main()
