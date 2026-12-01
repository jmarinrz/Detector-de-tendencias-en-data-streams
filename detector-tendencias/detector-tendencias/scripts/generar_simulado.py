#!/usr/bin/env python3
"""Genera un flujo simulado con el mismo formato que la captura real de Wikimedia.

Modelo (todo con semilla fija, así que el archivo es reproducible):
  * Popularidad de fondo: Zipf(s) sobre U artículos, como la cola larga de ediciones.
  * Noticias: artículos que "explotan" durante unas horas y luego se apagan; una
    fracción `--frac-noticias` de las ediciones humanas va a las noticias activas.
  * Ritmo diario: la tasa de llegada sigue un ciclo de 24 h (±30 %).
  * Bots: una fracción `--frac-bots` de los eventos son de bots sobre artículos al azar.

Uso:
    python scripts/generar_simulado.py --eventos 1200000 --horas 24 --salida data/simulado.jsonl.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import os

import numpy as np

WIKIS = ["enwiki", "wikidatawiki", "commonswiki", "dewiki", "frwiki", "eswiki", "jawiki", "ruwiki", "itwiki", "ptwiki"]
PESOS = np.array([30, 25, 12, 7, 6, 6, 5, 4, 3, 2], dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eventos", type=int, default=1_200_000)
    ap.add_argument("--horas", type=float, default=24)
    ap.add_argument("--articulos", type=int, default=1_000_000)
    ap.add_argument("--zipf", type=float, default=1.0)
    ap.add_argument("--frac-noticias", type=float, default=0.15)
    ap.add_argument("--noticias", type=int, default=40)
    ap.add_argument("--frac-bots", type=float, default=0.25)
    ap.add_argument("--semilla", type=int, default=2026)
    ap.add_argument("--salida", default=os.path.join("data", "simulado.jsonl.gz"))
    a = ap.parse_args()
    rng = np.random.default_rng(a.semilla)
    N, U, T = a.eventos, a.articulos, a.horas * 3600
    t_inicio = 1_764_374_400  # 2025-11-29 00:00 UTC (marca de tiempo arbitraria)

    # Tiempos de llegada con ciclo diario: muestreo por rechazo de λ(t) ∝ 1 + 0,3·sen(2πt/24h)
    ts = np.empty(0)
    while len(ts) < N:
        c = rng.uniform(0, T, size=2 * N)
        acept = rng.uniform(0, 1.3, size=c.size) < 1 + 0.3 * np.sin(2 * np.pi * c / 86400 - np.pi / 2)
        ts = np.concatenate([ts, c[acept]])
    ts = np.sort(ts[:N])

    # Artículos: wiki asignada al azar y popularidad Zipf con rangos permutados
    wiki_de = rng.choice(len(WIKIS), size=U, p=PESOS / PESOS.sum())
    p_zipf = 1.0 / np.arange(1, U + 1) ** a.zipf
    p_zipf /= p_zipf.sum()
    rango_a_art = rng.permutation(U)

    art = rango_a_art[rng.choice(U, size=N, p=p_zipf)]

    # Noticias: inicio uniforme, duración 1–6 h, intensidad relativa log-normal
    noticias = rng.choice(U, size=a.noticias, replace=False)
    ini = rng.uniform(0, T - 3600, size=a.noticias)
    dur = rng.uniform(1, 6, size=a.noticias) * 3600
    peso = rng.lognormal(0, 0.8, size=a.noticias)
    es_noticia = rng.uniform(size=N) < a.frac_noticias
    for i in np.flatnonzero(es_noticia):
        activas = np.flatnonzero((ini <= ts[i]) & (ts[i] < ini + dur))
        if activas.size:
            pa = peso[activas] / peso[activas].sum()
            art[i] = noticias[rng.choice(activas, p=pa)]

    # Bots: artículos uniformes (mantenimiento masivo)
    bot = rng.uniform(size=N) < a.frac_bots
    art[bot] = rng.integers(0, U, size=int(bot.sum()))
    usuarios = rng.zipf(1.6, size=N) % 50_000
    nuevo = rng.uniform(size=N) < 0.05

    os.makedirs(os.path.dirname(a.salida) or ".", exist_ok=True)
    with gzip.open(a.salida, "wt", encoding="utf-8") as f:
        for i in range(N):
            j = int(art[i])
            f.write(json.dumps({
                "dt": None, "ts": round(t_inicio + float(ts[i]), 3), "wiki": WIKIS[wiki_de[j]],
                "title": f"Artículo {j:07d}", "user": f"Usuario{usuarios[i]}", "bot": bool(bot[i]),
                "type": "new" if nuevo[i] else "edit", "ns": 0, "len_old": None, "len_new": None,
            }, ensure_ascii=False) + "\n")
    print(f"{N:,} eventos en {a.horas:g} h -> {a.salida}")
    with open(a.salida + ".noticias.json", "w", encoding="utf-8") as f:
        json.dump([{"clave": f"{WIKIS[wiki_de[n]]}:Artículo {n:07d}", "inicio": t_inicio + float(s),
                    "fin": t_inicio + float(s + d), "peso": float(p)} for n, s, d, p in zip(noticias, ini, dur, peso)],
                  f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
