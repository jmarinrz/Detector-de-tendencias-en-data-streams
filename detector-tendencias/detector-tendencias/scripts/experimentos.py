#!/usr/bin/env python3
"""Experimentos de validación: compara cada estructura contra el cálculo exacto.

    python scripts/experimentos.py data/simulado.jsonl.gz
    python scripts/experimentos.py data/recentchange.jsonl.gz --ventana-min 10

Genera:
  results/metricas.json        todas las cifras
  results/figuras/*.pdf|png    gráficas del informe y del pitch
  informe/macros.tex           cifras como macros de LaTeX (el informe las lee de aquí)

Por linealidad, el estado de Count-Min y AMS tras procesar el flujo es igual al que se
obtiene sumando el vector de frecuencias; HyperLogLog y Bloom solo dependen del conjunto
de elementos. Eso permite barrer muchos tamaños y semillas rápido. Las pruebas unitarias
verifican que ambos caminos producen exactamente el mismo estado.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from trends import (AMSSketch, BloomFilter, Config, CountMinSketch, DetectorTendencias,  # noqa: E402
                    ExactCounter, HyperLogLog, ReservoirSampler)
from trends.hashing import fingerprints  # noqa: E402
from trends.stream import leer_eventos, vector_frecuencias, ventanas  # noqa: E402

FIG = os.path.join("results", "figuras")
AZUL, NARANJA, GRIS, VERDE, ROJO = "#2B6CB0", "#DD6B20", "#718096", "#2F855A", "#C53030"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8.5, "axes.titleweight": "bold", "legend.fontsize": 7,
                     "legend.frameon": False, "figure.dpi": 150})


def kb(x):
    return x / 1024


def guardar(fig, nombre):
    fig.savefig(os.path.join(FIG, nombre + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, nombre + ".png"), bbox_inches="tight", dpi=450)
    plt.close(fig)


# ============================================================ E0 caracterización
def caracterizar(ev, wins):
    c = Counter(e[1] for e in ev)
    f = np.sort(np.fromiter(c.values(), dtype=np.int64))[::-1]
    N, D = int(f.sum()), len(f)
    dur = ev[-1][0] - ev[0][0]
    r = np.arange(1, D + 1)
    sel = (r >= 10) & (r <= min(D, 10_000)) & (f >= 5)     # fuera de la cola discreta (f = 1, 2, …)
    pend, inter = np.polyfit(np.log(r[sel]), np.log(f[sel]), 1)
    Nw = np.array([len(w) for _, w in wins])
    Dw = np.array([len({e[1] for e in w}) for _, w in wins])
    unicos = int(np.sum(f == 1))
    out = {
        "N": N, "D": D, "horas": dur / 3600, "tasa_media": N / dur,
        "ventanas": len(wins), "Nw_min": int(Nw.min()), "Nw_max": int(Nw.max()),
        "Dw_min": int(Dw.min()), "Dw_max": int(Dw.max()),
        "zipf_s": -pend, "top1_pct": 100 * f[0] / N, "top10_pct": 100 * f[:10].sum() / N,
        "unicos_pct": 100 * unicos / D, "F2": float((f.astype(float) ** 2).sum()),
        "wikis": Counter(e[2] for e in ev).most_common(5),
    }
    idx = np.unique(np.round(np.logspace(0, np.log10(D), 400)).astype(int)) - 1
    out.update({"rf_r": (idx + 1).tolist(), "rf_f": f[idx].tolist(), "zipf_inter": float(inter),
                "zipf_rango": [10, int(r[sel].max())]})
    return out


def caracterizar_captura(ruta, ev):
    """Totales del archivo grabado antes de filtrar (todos los tipos, con bots)."""
    import gzip
    abrir = gzip.open if ruta.endswith(".gz") else open
    total = bots = 0
    with abrir(ruta, "rt", encoding="utf-8") as f:
        for linea in f:
            try:
                e = json.loads(linea)
            except json.JSONDecodeError:
                continue
            total += 1
            bots += bool(e.get("bot"))
    return {"total": total, "bots_pct": 100 * bots / max(total, 1), "wikis": len({e[2] for e in ev}),
            "inicio": ev[0][0], "fin": ev[-1][0]}


def exp_editores(ruta, cfg, n_eventos):
    """Editores distintos de cada tendencia real (conteo exacto por ventana). Mide si una
    tendencia refleja a muchas personas o a un solo usuario editando en ráfaga."""
    import gzip
    from trends.stream import _tiempo
    abrir = gzip.open if ruta.endswith(".gz") else open
    ventanas_u, cuenta = {}, 0
    with abrir(ruta, "rt", encoding="utf-8") as f:
        for linea in f:
            try:
                e = json.loads(linea)
            except json.JSONDecodeError:
                continue
            if e.get("type") not in ("edit", "new") or e.get("bot") or e.get("wiki") is None or e.get("title") is None:
                continue
            t = _tiempo(e)
            if t is None:
                continue
            cuenta += 1
            if cuenta > n_eventos:                       # mismo recorte que el resto de experimentos
                break
            w = int(t // cfg.ventana_seg)
            ventanas_u.setdefault(w, []).append((f"{e['wiki']}:{e['title']}", e.get("user")))
    filas = []
    for w, lst in ventanas_u.items():
        c = Counter(k for k, _ in lst)
        n = len(lst)
        for k, v in c.items():
            if v >= cfg.phi * n:
                filas.append({"clave": k, "ediciones": v, "editores": len({u for kk, u in lst if kk == k})})
    if not filas:
        return {"tendencias": 0, "un_editor": 0, "editores_mediana": 0}
    return {"tendencias": len(filas), "un_editor": sum(f["editores"] == 1 for f in filas),
            "editores_mediana": float(np.median([f["editores"] for f in filas])), "detalle": filas}


# ============================================================ E1 Count-Min
def exp_countmin(wins, semillas, eps_lista, delta):
    d = math.ceil(math.log(1 / delta))
    filas = []
    for eps in eps_lista:
        w = math.ceil(math.e / eps)
        fallos = consultas = 0
        rel_p99, rel_max, rel_med = [], [], []
        for t, evs in wins:
            claves, fps, f = vector_frecuencias(evs)
            N = int(f.sum())
            for s in range(semillas):
                cms = CountMinSketch(w, d, seed=1000 * s + t % 997).add_counts(fps, f)
                err = cms.query_many(fps) - f
                assert err.min() >= 0
                fallos += int(np.sum(err >= eps * N))
                consultas += len(err)
                rel = err / N
                rel_p99.append(np.quantile(rel, 0.99))
                rel_max.append(rel.max())
                rel_med.append(rel.mean())
        filas.append({"eps": eps, "w": w, "d": d, "mem_kb": kb(w * d * 4),
                      "fallo_obs": fallos / consultas, "consultas": consultas,
                      "err_medio": float(np.mean(rel_med)), "err_p99": float(np.mean(rel_p99)),
                      "err_max": float(np.max(rel_max))})
    return filas


def exp_countmin_filas(wins, semillas, eps_lista, dmax=5):
    """Fracción de consultas con error ≥ εN usando las primeras d filas, d = 1..dmax."""
    res = {}
    for eps in eps_lista:
        w = math.ceil(math.e / eps)
        fallos, total = np.zeros(dmax), 0
        for t, evs in wins:
            claves, fps, f = vector_frecuencias(evs)
            N = int(f.sum())
            for s in range(semillas):
                cms = CountMinSketch(w, dmax, seed=5000 + 1000 * s + t % 991).add_counts(fps, f)
                X = np.stack([cms.table[j, h.vec(fps)].astype(np.int64) - f for j, h in enumerate(cms.hashes)])
                minimos = np.minimum.accumulate(X, axis=0)
                fallos += (minimos >= eps * N).sum(axis=1)
                total += len(f)
        res[eps] = (fallos / total).tolist()
    return res


# ============================================================ E3 memoria vs N
def exp_memoria(ev, cfg):
    exacto = ExactCounter()
    vistos = set()
    marcas, mem_ex, mem_comp, mem_set = [], [], [], []
    paso = max(1, len(ev) // 24)
    for i, (_, clave, _) in enumerate(ev, 1):
        exacto.add(clave)
        if i % paso == 0 or i == len(ev):
            marcas.append(i)
            mem_ex.append(exacto.memory_bytes())
            mem_comp.append(exacto.memory_bytes_compacta())
    cms = CountMinSketch.from_eps_delta(cfg.eps, cfg.delta)
    hll = HyperLogLog(cfg.hll_b)
    ams = AMSSketch.from_eps_delta(cfg.ams_eps, cfg.ams_delta)
    fijos = {"Count-Min": cms.memory_bytes(), "HyperLogLog": hll.memory_bytes(), "AMS": ams.memory_bytes()}
    return {"N": marcas, "exacto": mem_ex, "exacto_compacto": mem_comp, "fijos": fijos}


# ============================================================ E4 HyperLogLog
def exp_hll(wins, semillas, bs):
    conjuntos = [fingerprints(list({e[1] for e in w})) for _, w in wins]
    filas = []
    for b in bs:
        rel = []
        for i, fps in enumerate(conjuntos):
            for s in range(semillas):
                rel.append(HyperLogLog(b, seed=7919 * s + i).add_many(fps).estimate() / len(fps) - 1)
        rel = np.array(rel)
        se = HyperLogLog.std_error(b)
        filas.append({"b": b, "m": 1 << b, "mem_kb": kb((1 << b) * 6 / 8), "se_teo": se,
                      "se_obs": float(rel.std()), "sesgo": float(rel.mean()),
                      "dentro_2se": float(np.mean(np.abs(rel) <= 2 * se)), "corridas": len(rel)})
    return filas


# ============================================================ E5 AMS
def exp_ams(wins, semillas, s_lista, t, n_ventanas=3):
    smax = max(s_lista)
    elegidas = [wins[i] for i in np.linspace(0, len(wins) - 1, n_ventanas).astype(int)]
    resultados = {s: {"medias": [], "medianas": []} for s in s_lista}
    for vi, (_, evs) in enumerate(elegidas):
        _, fps, f = vector_frecuencias(evs)
        F2 = float((f.astype(float) ** 2).sum())
        for sem in range(semillas):
            a = AMSSketch(smax, t, seed=104729 * sem + vi).add_counts(fps, f)
            Z2 = (a.Z.astype(float) ** 2).reshape(t, smax)
            for s in s_lista:
                Y = Z2[:, :s].mean(axis=1) / F2 - 1        # error relativo de cada media
                resultados[s]["medias"].extend(Y.tolist())
                resultados[s]["medianas"].append(float(np.median(Z2[:, :s].mean(axis=1)) / F2 - 1))
    delta = (3 / 4) ** (t / 2)
    filas = []
    for s in s_lista:
        eps_s = math.sqrt(8 / s)                            # ε para el que s = 8/ε²
        Y, M = np.array(resultados[s]["medias"]), np.array(resultados[s]["medianas"])
        filas.append({"s": s, "t": t, "eps_s": eps_s, "mem_kb": kb(s * t * 24),
                      "std_media_obs": float(Y.std()), "std_media_teo": math.sqrt(2 / s),
                      "fallo_media_obs": float(np.mean(np.abs(Y) >= eps_s)), "fallo_media_teo": 0.25,
                      "fallo_mediana_obs": float(np.mean(np.abs(M) >= eps_s)), "fallo_mediana_teo": delta,
                      "err_mediana_p95": float(np.quantile(np.abs(M), 0.95)), "corridas": len(M)})
    return filas


# ============================================================ E6 Bloom
def exp_bloom(ev, n, p_lista, semillas, n_consultas=200_000):
    claves = list(dict.fromkeys(e[1] for e in ev))
    insertar = fingerprints(claves[:n])
    ajenas = fingerprints([f"ajena:{i}" for i in range(n_consultas)])
    filas = []
    for p in p_lista:
        obs = []
        for s in range(semillas):
            bf = BloomFilter.for_capacity(n, p, seed=s).add_many(insertar)
            assert bf.contains_many(insertar).all()            # sin falsos negativos
            obs.append(float(bf.contains_many(ajenas).mean()))
        filas.append({"p_objetivo": p, "m": bf.m, "k": bf.k, "mem_kb": kb(bf.memory_bytes()),
                      "fp_teo": bf.fp_rate_theory(n), "fp_obs": float(np.mean(obs)),
                      "fp_obs_std": float(np.std(obs))})
    return {"n": n, "filas": filas}


# ============================================================ E7 Reservorio
def exp_reservorio(ev, n=1000, k=100, R=10_000, k_ic=500, R_ic=300, n_ic=50_000):
    cuenta = np.zeros(n)
    for s in range(R):
        r = ReservoirSampler(k, seed=s)
        for i in range(n):
            r.add(i)
        cuenta[r.sample] += 1
    esperado = R * k / n
    chi2 = float(((cuenta - esperado) ** 2 / esperado).sum())
    gl = n - 1
    z = (chi2 - gl) / math.sqrt(2 * gl)                   # aproximación normal de χ²
    p_valor = 0.5 * math.erfc(z / math.sqrt(2))
    # Cobertura del IC del 95 % para la proporción de eventos de enwiki
    sub = ev[:n_ic]
    real = np.mean([e[2] == "enwiki" for e in sub])
    cubre = 0
    for s in range(R_ic):
        r = ReservoirSampler(k_ic, seed=10_000 + s)
        for e in sub:
            r.add(e)
        p, ic = r.proportion(lambda x: x[2] == "enwiki")
        cubre += abs(p - real) <= ic
    return {"n": n, "k": k, "corridas": R, "prob_teo": k / n, "prob_min": float(cuenta.min() / R),
            "prob_max": float(cuenta.max() / R), "chi2": chi2, "gl": gl, "p_valor": p_valor,
            "ic_k": k_ic, "ic_corridas": R_ic, "ic_cobertura": cubre / R_ic, "prop_real": float(real)}


# ============================================================ E8 detector completo
def exp_detector(ev, cfg):
    det = DetectorTendencias(cfg)
    t0 = time.perf_counter()
    det.procesar(ev)
    seg_val = time.perf_counter() - t0
    cfg2 = Config(**{**det.config(), "validar": False})
    det2 = DetectorTendencias(cfg2)
    t0 = time.perf_counter()
    det2.procesar(ev)
    seg = time.perf_counter() - t0
    V = det.reportes
    fp_bloom = sum(r["nuevos_exacto"] - r["nuevos_bloom"] for r in V)
    cms = det.hh.cms
    return {
        "eventos": len(ev), "seg_sin_validar": seg, "ev_por_seg": len(ev) / seg, "seg_con_validar": seg_val,
        "ventanas": len(V),
        "recall_min": min(r["recall"] for r in V), "precision_media": float(np.mean([r["precision"] for r in V])),
        "precision_min": min(r["precision"] for r in V),
        "hh_reales_total": sum(r["hh_reales"] for r in V), "hh_reportados_total": sum(r["hh_reportados"] for r in V),
        "falsos_pos_total": sum(r["hh_reportados"] - r["hh_correctos"] for r in V),
        "fp_en_banda": all(r["min_f_reportado"] >= r["cota_phi_menos_eps"] for r in V),
        "max_err_sobre_cota": max(r["max_error_hh"] / r["cota_eps_N"] for r in V),
        "hh_por_ventana": [r["hh_reales"] for r in V],
        "emergentes_total": sum(len(r["emergentes"]) for r in V[1:]),
        "candidatos_max": max(r["candidatos"] for r in V),
        "mem_tendencias_kb_max": kb(max(r["memoria_tendencias"] for r in V)),
        "F0_err_max": max(abs(r["F0_est"] / r["F0"] - 1) for r in V),
        "F2_err_max": max(abs(r["F2_est"] / r["F2"] - 1) for r in V),
        "bloom_falsos_nuevos": fp_bloom, "bloom_teo_final": det.bloom.fp_rate_theory(),
        "mem_cms_kb": kb(cms.memory_bytes()), "w": cms.w, "d": cms.d,
        "mem_exacta_ventana_kb_max": kb(max(r["memoria_exacta"] for r in V)),
        "mem_exacta_ventana_kb_min": kb(min(r["memoria_exacta"] for r in V)),
        "reservorio_enwiki": det.muestra.proportion(lambda e: e[2] == "enwiki"),
        "ejemplo": max(V, key=lambda r: (r["hh_reales"], r["N"])),
        "por_ventana": [{k: r[k] for k in ("inicio", "N", "hh_reales", "hh_reportados", "recall", "precision",
                                          "max_error_hh", "cota_eps_N")} for r in V],
    }


# ============================================================ figuras
def coma(x, dec=2):
    return f"{x:.{dec}f}".replace(".", ",")


def eje_porcentaje(eje):
    from matplotlib.ticker import FuncFormatter, NullFormatter
    eje.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g} %".replace(".", ",")))
    eje.set_minor_formatter(NullFormatter())


def dibujar(M):
    c, cm, filas_d = M["caracterizacion"], M["countmin"], M["countmin_filas"]

    # (a) rango-frecuencia
    fig, ax = plt.subplots(figsize=(2.6, 1.8))
    r, f = np.array(c["rf_r"]), np.array(c["rf_f"])
    ax.loglog(r, f, ".", ms=2, color=AZUL, label="observado")
    rr = np.logspace(np.log10(c["zipf_rango"][0]), np.log10(c["zipf_rango"][1]), 50)
    ax.loglog(rr, np.exp(c["zipf_inter"]) * rr ** (-c["zipf_s"]), "-", color=NARANJA, lw=1.2,
              label=f"ajuste Zipf, s = {coma(c['zipf_s'])}")
    ax.set_xlabel("rango del artículo")
    ax.set_ylabel("ediciones en el flujo")
    ax.set_title("(a) Distribución del flujo")
    ax.legend(loc="lower left")
    guardar(fig, "a_rango_frecuencia")

    # (b) error vs memoria
    fig, ax = plt.subplots(figsize=(2.6, 1.8))
    mem = [x["mem_kb"] for x in cm]
    ax.loglog(mem, [x["eps"] for x in cm], "k--", lw=1, label="cota ε (garantía)")
    for clave, mk, col, lab in (("err_max", "o-", ROJO, "error máximo"), ("err_p99", "s-", NARANJA, "percentil 99"),
                                ("err_medio", "^-", AZUL, "error medio")):
        pts = [(m_, x[clave]) for m_, x in zip(mem, cm) if x[clave] > 0]      # un 0 no existe en escala log
        ax.loglog([p_[0] for p_ in pts], [p_[1] for p_ in pts], mk, color=col, ms=3, lw=1, label=lab)
    ax.set_xlabel("memoria del sketch (KB)")
    ax.set_ylabel("error / N")
    ax.set_title(f"(b) Count-Min: error vs. memoria (d = {cm[0]['d']})")
    ax.legend(loc="lower left", fontsize=6)
    guardar(fig, "b_countmin_error")

    # (c) fallo vs filas
    fig, ax = plt.subplots(figsize=(2.6, 1.8))
    ds = np.arange(1, 6)
    ax.semilogy(ds, np.exp(-ds), "k--", lw=1, label="cota (1/e)$^d$")
    total = cm[0]["consultas"]
    for (eps, fr), col, mk in zip(filas_d.items(), (AZUL, NARANJA), "os"):
        fr = np.array(fr)
        ax.semilogy(ds[fr > 0], fr[fr > 0], mk + "-", color=col, ms=3, lw=1,
                    label=f"obs., ε = {coma(float(eps), 3)}")
        ceros = ds[fr == 0]
        if len(ceros) and (fr > 0).any():
            ult = int(ds[fr > 0][-1])
            txt = "0 fallos con d " + ("= 5" if int(ceros[0]) == 5 else f"≥ {int(ceros[0])}")
            y_txt = fr[ult - 1] * (0.12 if col == AZUL else 1.0)          # la azul, debajo de su punto
            ax.annotate(txt, (ult + 0.12, y_txt), color=col, ha="left", va="center", fontsize=5.8)
    ax.set_ylim(1e-8, 1)
    ax.set_xlabel("filas d")
    ax.set_ylabel("fracción con error ≥ εN")
    ax.set_xticks(ds)
    ax.set_title("(c) Count-Min: probabilidad de fallo")
    ax.legend(loc="lower left", fontsize=6)
    guardar(fig, "c_countmin_fallo")

    # (d) memoria vs N, con etiquetas directas
    me = M["memoria"]
    fig, ax = plt.subplots(figsize=(2.6, 1.8))
    x = np.array(me["N"])
    ax.loglog(x, np.array(me["exacto"]) / 1024, "-", color=ROJO, lw=1.5, label="exacto (dict de Python)")
    ax.loglog(x, np.array(me["exacto_compacto"]) / 1024, "--", color=ROJO, lw=1, label="exacto, cota inferior")
    fijos = sorted(me["fijos"].items(), key=lambda t: -t[1])
    colores = {"Count-Min": AZUL, "HyperLogLog": VERDE, "AMS": NARANJA}
    for i, (nom, m) in enumerate(fijos):
        ax.loglog(x, [m / 1024] * len(x), "-", color=colores[nom], lw=1.3)
        arriba = i == 0 or m / 1024 < 10
        ax.text(x[-1], m / 1024 * (1.35 if arriba else 0.42), f"{nom}: {coma(m / 1024, 1)} KB",
                color=colores[nom], fontsize=6.5, ha="right")
    from matplotlib.ticker import LogLocator, NullFormatter
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0.5, 1e6)
    ax.legend(loc="upper left", fontsize=6.5)
    ax.set_xlabel("eventos procesados N")
    ax.set_ylabel("memoria (KB)")
    ax.set_title("(d) Memoria vs. tamaño del flujo")
    guardar(fig, "d_memoria")

    # (e) complementos
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    hll, ams, bloom = M["hll"], M["ams"], M["bloom"]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.95))
    ax = axs[0]
    m = [x["m"] for x in hll]
    ax.loglog(m, [x["se_teo"] for x in hll], "k--", lw=1, label="teórico 1,04/√m")
    ax.loglog(m, [x["se_obs"] for x in hll], "o", color=AZUL, ms=3.5, label="observado")
    eje_porcentaje(ax.yaxis)
    ax.set_xlabel("registros m")
    ax.set_ylabel("error relativo (desv. est.)")
    ax.set_title("HyperLogLog (F0)")
    ax.legend()
    ax = axs[1]
    sv = [x["s"] for x in ams]
    ax.loglog(sv, [x["std_media_teo"] for x in ams], "k--", lw=1, label="cota √(2/s)")
    ax.loglog(sv, [x["std_media_obs"] for x in ams], "o", color=NARANJA, ms=3.5, label="media de s (desv. est.)")
    ax.loglog(sv, [x["err_mediana_p95"] for x in ams], "s", color=VERDE, ms=3.5,
              label=f"mediana de t = {ams[0]['t']} (p95)")
    ax.xaxis.set_major_locator(FixedLocator(sv))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    eje_porcentaje(ax.yaxis)
    ax.set_xlabel("copias por grupo s")
    ax.set_ylabel("error relativo")
    ax.set_title("AMS (F2)")
    ax.legend(fontsize=5.8, loc="lower left")
    ax = axs[2]
    fl = bloom["filas"]
    teo = [x["fp_teo"] for x in fl]
    ax.loglog(teo, teo, "k--", lw=1, label="y = x")
    ax.loglog(teo, [x["fp_obs"] for x in fl], "o", color=VERDE, ms=3.5, label="observado")
    eje_porcentaje(ax.xaxis)
    eje_porcentaje(ax.yaxis)
    ax.set_xlabel("falsos positivos teóricos")
    ax.set_ylabel("observados")
    ax.set_title(f"Bloom (n = {bloom['n']:,})".replace(",", "."))
    ax.legend()
    fig.tight_layout(w_pad=1.2)
    guardar(fig, "e_complementos")


# ============================================================ macros LaTeX
def fmt(x, dec=1):
    s = f"{x:,.{dec}f}"
    return s.replace(",", "X").replace(".", "{,}").replace("X", ".")


def escribir_macros(M, ruta):
    c, det, cm = M["caracterizacion"], M["detector"], M["countmin"]
    cfg = M["config"]
    cm_main = next(r for r in cm if math.isclose(r["eps"], cfg["eps"]))
    hll11 = next(r for r in M["hll"] if r["b"] == cfg["hll_b"])
    ams = M["ams"]
    bl = M["bloom"]["filas"]
    bl1 = next(r for r in bl if math.isclose(r["p_objetivo"], 0.01))
    res = M["reservorio"]
    peor_fallo = max(r["fallo_obs"] for r in cm)
    filas_d = M["countmin_filas"]
    ej = det["ejemplo"]
    m = {
        "DatosN": fmt(c["N"], 0), "DatosD": fmt(c["D"], 0), "DatosHoras": fmt(c["horas"], 0),
        "DatosTasa": fmt(c["tasa_media"], 1), "DatosVentanas": str(c["ventanas"]),
        "DatosNwMin": fmt(c["Nw_min"], 0), "DatosNwMax": fmt(c["Nw_max"], 0),
        "DatosDwMin": fmt(c["Dw_min"], 0), "DatosDwMax": fmt(c["Dw_max"], 0),
        "DatosZipf": fmt(c["zipf_s"], 2), "DatosTopUno": fmt(c["top1_pct"], 1),
        "DatosTopDiez": fmt(c["top10_pct"], 1), "DatosUnicos": fmt(c["unicos_pct"], 0),
        "ParPhi": fmt(100 * cfg["phi"], 1), "ParEps": fmt(cfg["eps"], 3), "ParDelta": fmt(cfg["delta"], 2),
        "CmsW": fmt(det["w"], 0), "CmsD": str(det["d"]), "CmsMem": fmt(det["mem_cms_kb"], 1),
        "MemExMin": fmt(det["mem_exacta_ventana_kb_min"] / 1024, 1),
        "MemExMax": fmt(det["mem_exacta_ventana_kb_max"] / 1024, 1),
        "RatioMem": fmt(det["mem_exacta_ventana_kb_min"] / det["mem_cms_kb"], 0),
        "CmsFallo": fmt(100 * cm_main["fallo_obs"], 3), "CmsFalloPeor": fmt(100 * peor_fallo, 2),
        "CmsConsultas": fmt(sum(r["consultas"] for r in cm), 0),
        "CmsErrMax": fmt(cm_main["err_max"] / cm_main["eps"], 2),
        "CmsErrMedio": fmt(cm_main["err_medio"] * 1e4, 2),
        "CmsFalloUnaFila": fmt(100 * filas_d[str(cfg["eps"])][0], 2),
        "CmsFalloDosFilas": fmt(100 * filas_d[str(cfg["eps"])][1], 3),
        "Recall": fmt(det["recall_min"], 2), "PrecMedia": fmt(100 * det["precision_media"], 1),
        "PrecMin": fmt(100 * det["precision_min"], 0), "HHReales": fmt(det["hh_reales_total"], 0),
        "HHReportados": fmt(det["hh_reportados_total"], 0), "FalsosPos": str(det["falsos_pos_total"]),
        "ErrSobreCota": fmt(100 * det["max_err_sobre_cota"], 0), "Candidatos": str(det["candidatos_max"]),
        "Velocidad": fmt(det["ev_por_seg"], 0),
        "VelRatio": fmt(det["ev_por_seg"] / c["tasa_media"], 0),
        "MemTend": fmt(det["mem_tendencias_kb_max"], 1), "FCeroErr": fmt(100 * det["F0_err_max"], 1),
        "FDosErr": fmt(100 * det["F2_err_max"], 1),
        "HllSeTeo": fmt(100 * hll11["se_teo"], 2), "HllSeObs": fmt(100 * hll11["se_obs"], 2),
        "HllDentro": fmt(100 * hll11["dentro_2se"], 1), "HllCorridas": fmt(hll11["corridas"], 0),
        "AmsS": str(ams[-1]["s"]), "AmsT": str(ams[-1]["t"]),
        "AmsFalloMedia": fmt(100 * max(r["fallo_media_obs"] for r in ams), 1),
        "AmsFalloMediana": fmt(100 * max(r["fallo_mediana_obs"] for r in ams), 1),
        "AmsRatioStd": fmt(np.mean([r["std_media_obs"] / r["std_media_teo"] for r in ams]), 2),
        "BloomN": fmt(M["bloom"]["n"], 0), "BloomTeo": fmt(100 * bl1["fp_teo"], 2),
        "BloomObs": fmt(100 * bl1["fp_obs"], 2), "BloomMem": fmt(bl1["mem_kb"], 0), "BloomK": str(bl1["k"]),
        "ResChi": fmt(res["chi2"], 0), "ResGl": str(res["gl"]), "ResP": fmt(res["p_valor"], 2),
        "ResCob": fmt(100 * res["ic_cobertura"], 1), "ResCorridas": fmt(res["corridas"], 0),
        "ResPmin": fmt(res["prob_min"], 3), "ResPmax": fmt(res["prob_max"], 3),
        "EjN": fmt(ej["N"], 0), "EjHH": str(ej["hh_reales"]),
        "EjCota": fmt(cfg["eps"] * ej["N"], 0),
        "EjErrMax": str(max((e - dict(ej["top_exacto"]).get(k, e) for k, e in ej["tendencias"]), default=0)),
        "VentanaMin": fmt(cfg["ventana_seg"] / 60, 0),
        "MemExTotal": fmt(M["memoria"]["exacto"][-1] / 2 ** 20, 1),
        "CapturaTotal": fmt(M["captura"]["total"], 0), "CapturaBots": fmt(M["captura"]["bots_pct"], 0),
        "CapturaWikis": str(M["captura"]["wikis"]),
        "CapturaInicio": time.strftime("%H:%M", time.gmtime(M["captura"]["inicio"])),
        "CapturaFin": time.strftime("%H:%M", time.gmtime(M["captura"]["fin"])),
        "CapturaFecha": time.strftime("%d/%m/%Y", time.gmtime(M["captura"]["inicio"])),
        "HllB": str(cfg["hll_b"]),
        "EditoresUno": str(M.get("editores", {}).get("un_editor", 0)),
        "EditoresTotal": str(M.get("editores", {}).get("tendencias", 0)),
        "HllRatioMin": fmt(c["Dw_min"] / 2 ** cfg["hll_b"], 1), "HllRatioMax": fmt(c["Dw_max"] / 2 ** cfg["hll_b"], 1),
        "HllSeObsDiez": fmt(100 * next(r["se_obs"] for r in M["hll"] if r["b"] == 10), 2),
        "HllSeTeoDiez": fmt(100 * next(r["se_teo"] for r in M["hll"] if r["b"] == 10), 2),
        "HllSeObsDoce": fmt(100 * next(r["se_obs"] for r in M["hll"] if r["b"] == 12), 2),
        "HllSeTeoDoce": fmt(100 * next(r["se_teo"] for r in M["hll"] if r["b"] == 12), 2),
    }
    por_eps = cm[0]["consultas"]
    fallos_d5 = sum(round(r["fallo_obs"] * r["consultas"]) for r in cm) + sum(
        round(v[4] * por_eps) for v in filas_d.values())
    total_d5 = sum(r["consultas"] for r in cm) + por_eps * len(filas_d)
    m.update({"CmsFallosDCinco": str(fallos_d5), "CmsConsultasDCinco": fmt(total_d5 / 1e6, 1),
              "CmsFrecDCinco": f"{fallos_d5 / total_d5:.1e}".replace(".", "{,}").replace("e-0", "\\cdot10^{-") + "}"
              if fallos_d5 else "0"})
    escribir_tabla_ejemplo(det["ejemplo"], M["config"], os.path.join(os.path.dirname(ruta), "tabla_ejemplo.tex"))
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("% Generado por scripts/experimentos.py; no editar a mano.\n")
        for k, v in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def tex(t):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        t = t.replace(a, b)
    return t


def escribir_tabla_ejemplo(r, cfg, ruta, filas=6):
    """Tabla LaTeX con las primeras tendencias de una ventana: estimado vs. exacto."""
    exacto = dict(r["top_exacto"])
    hora = time.strftime("%H:%M", time.gmtime(r["inicio"]))
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("% Generado por scripts/experimentos.py\n")
        f.write("\\begin{tabular}{@{}r l r r r@{}}\n\\toprule\n")
        f.write("\\# & Artículo (wiki:título) & $\\hat f$ & $f$ exacto & error \\\\\n\\midrule\n")
        for i, (k, est) in enumerate(r["tendencias"][:filas], 1):
            real = exacto.get(k)
            f.write(f"{i} & \\texttt{{{tex(k)}}} & {fmt(est, 0)} & "
                    f"{fmt(real, 0) if real is not None else '--'} & "
                    f"{fmt(est - real, 0) if real is not None else '--'} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    return hora


# ============================================================ principal
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("archivo")
    ap.add_argument("--ventana-min", type=float, default=60)
    ap.add_argument("--semillas", type=int, default=10)
    ap.add_argument("--rapido", action="store_true", help="menos semillas (para probar)")
    ap.add_argument("--solo-figuras", action="store_true", help="redibujar desde results/metricas.json")
    ap.add_argument("--rehacer", nargs="*", default=None,
                    help="recalcular solo estos pasos (p. ej. detector) y conservar el resto de metricas.json")
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    os.makedirs("informe", exist_ok=True)
    if a.solo_figuras:
        with open(os.path.join("results", "metricas.json"), encoding="utf-8") as f:
            M = json.load(f)
        dibujar(M)
        escribir_macros(M, os.path.join("informe", "macros.tex"))
        return
    R = 3 if a.rapido else a.semillas
    cfg = Config(ventana_seg=int(a.ventana_min * 60))

    t0 = time.perf_counter()
    ev = list(leer_eventos(a.archivo))
    wins = list(ventanas(ev, cfg.ventana_seg))
    # Una ventana final con menos de la mitad de eventos que la mediana es un corte de la
    # captura, no una ventana real: se descarta (y sus eventos) para no sesgar las métricas.
    med = float(np.median([len(w) for _, w in wins]))
    while len(wins) > 1 and len(wins[-1][1]) < 0.5 * med:
        ev = ev[:len(ev) - len(wins.pop()[1])]
    print(f"{len(ev):,} eventos, {len(wins)} ventanas")
    M = {"archivo": os.path.basename(a.archivo), "config": cfg.__dict__}
    previo = {}
    if a.rehacer is not None:
        with open(os.path.join("results", "metricas.json"), encoding="utf-8") as f:
            previo = json.load(f)

    def paso(nombre, fn, *args):
        if a.rehacer is not None and nombre not in a.rehacer and nombre in previo:
            M[nombre] = previo[nombre]
            return
        t = time.perf_counter()
        M[nombre] = fn(*args)
        print(f"  {nombre:<16} {time.perf_counter() - t:6.1f} s")

    paso("caracterizacion", caracterizar, ev, wins)
    paso("captura", caracterizar_captura, a.archivo, ev)
    eps_lista = [0.008, 0.004, 0.002, 0.001, 0.0005, 0.00025]
    paso("countmin", exp_countmin, wins, R, eps_lista, cfg.delta)
    M["countmin_filas"] = {}
    paso("countmin_filas", exp_countmin_filas, wins, R, [0.004, cfg.eps])
    M["countmin_filas"] = {str(k): v for k, v in M["countmin_filas"].items()}
    paso("hll", exp_hll, wins, 3 * R, [6, 8, 10, 11, 12, 14])
    paso("ams", exp_ams, wins, R, [25, 50, 100, 200, 400, 800], 21)
    paso("bloom", exp_bloom, ev, min(100_000, len({e[1] for e in ev}) // 2),
         [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001], max(2, R // 2))
    paso("reservorio", exp_reservorio, ev, 1000, 100, 1000 if a.rapido else 10_000)
    paso("memoria", exp_memoria, ev, cfg)
    paso("detector", exp_detector, ev, cfg)
    paso("editores", exp_editores, a.archivo, cfg, len(ev))

    with open(os.path.join("results", "metricas.json"), "w", encoding="utf-8") as f:
        json.dump(M, f, ensure_ascii=False, indent=1, default=float)
    escribir_macros(M, os.path.join("informe", "macros.tex"))
    dibujar(M)
    print(f"Listo en {time.perf_counter() - t0:.0f} s: results/metricas.json, results/figuras/, informe/macros.tex")


if __name__ == "__main__":
    main()
