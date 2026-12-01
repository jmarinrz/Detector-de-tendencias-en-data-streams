"""Lectura del flujo grabado (JSON Lines, opcionalmente .gz).

Cada evento se entrega como una tupla (ts, clave, wiki) en el orden de llegada, con
clave = "wiki:título". El flujo real (capturado con scripts/capturar_stream.py) y el
simulado (scripts/generar_simulado.py) tienen el mismo formato y pasan por el mismo
lector, así que el detector no distingue entre ellos.
"""
from __future__ import annotations

import gzip
import json
from collections import Counter
from datetime import datetime
from typing import Iterable, Iterator

import numpy as np

from .hashing import fingerprints

Evento = tuple  # (ts: float, clave: str, wiki: str)


def _abrir(ruta: str):
    return gzip.open(ruta, "rt", encoding="utf-8") if ruta.endswith(".gz") else open(ruta, encoding="utf-8")


def leer_eventos(ruta: str, tipos=("edit", "new"), incluir_bots: bool = False,
                 solo_articulos: bool = False) -> Iterator[Evento]:
    """Recorre el archivo una sola vez, filtrando por tipo de cambio y bots.

    solo_articulos=True conserva únicamente el espacio de nombres 0 (artículos).
    """
    with _abrir(ruta) as f:
        for linea in f:
            try:
                e = json.loads(linea)
            except json.JSONDecodeError:
                continue
            if tipos and e.get("type") not in tipos:
                continue
            if not incluir_bots and e.get("bot"):
                continue
            if solo_articulos and e.get("ns") != 0:
                continue
            ts, wiki, titulo = _tiempo(e), e.get("wiki"), e.get("title")
            if ts is None or wiki is None or titulo is None:
                continue
            yield ts, f"{wiki}:{titulo}", wiki


def _tiempo(e: dict) -> float | None:
    """Hora de llegada del evento al flujo: `dt` (emisión en EventStreams) si existe;
    si no, `ts` (hora del cambio). `ts` puede venir atrasado o desordenado en el flujo real."""
    dt = e.get("dt")
    if dt:
        try:
            return datetime.fromisoformat(dt.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    ts = e.get("ts")
    return float(ts) if ts is not None else None


def ventanas(eventos: Iterable[Evento], seg: int) -> Iterator[tuple[int, list[Evento]]]:
    """Agrupa en ventanas consecutivas (tumbling) de `seg` segundos según el tiempo del evento.

    Solo se usa en los experimentos; el detector procesa evento a evento.
    """
    actual, buf = None, []
    for ev in eventos:
        w = int(ev[0] // seg)
        if actual is None:
            actual = w
        if w > actual:                 # eventos atrasados se quedan en la ventana abierta
            yield actual * seg, buf
            actual, buf = w, []
        buf.append(ev)
    if buf:
        yield actual * seg, buf


def vector_frecuencias(eventos: Iterable[Evento]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(claves, huellas uint64, frecuencias) exactas de una lista de eventos."""
    c = Counter(ev[1] for ev in eventos)
    claves = list(c.keys())
    return claves, fingerprints(claves), np.fromiter(c.values(), dtype=np.int64, count=len(c))
