#!/usr/bin/env python3
"""Graba el flujo `recentchange` de Wikimedia EventStreams en un archivo JSON Lines comprimido.

Cada evento se reduce a los campos que usa el detector (fecha, wiki, título, usuario,
bot, tipo, espacio de nombres), de modo que una hora de captura ocupe pocos MB y los
experimentos se puedan repetir sobre exactamente los mismos datos.

Uso (Windows, macOS o Linux, Python 3.8+, sin librerías externas):

    python scripts/capturar_stream.py --minutos 60 --salida data/recentchange.jsonl.gz

Se puede detener en cualquier momento con Ctrl+C: lo ya grabado queda guardado.
Si la conexión se cae, el script se reconecta solo y continúa desde el último evento.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request

URL = "https://stream.wikimedia.org/v2/stream/recentchange"
# Wikimedia exige un User-Agent descriptivo; sin él puede responder 403.
USER_AGENT = (
    "UdeA-LR3-DetectorTendencias/1.0 "
    "(proyecto academico, Universidad de Antioquia; python-urllib)"
)


def resumir(ev: dict) -> dict | None:
    """Reduce un evento completo a los campos necesarios. Devuelve None si se descarta."""
    meta = ev.get("meta") or {}
    if meta.get("domain") == "canary":  # eventos de prueba internos de Wikimedia
        return None
    length = ev.get("length") or {}
    return {
        "dt": meta.get("dt"),            # fecha ISO 8601 (UTC)
        "ts": ev.get("timestamp"),       # segundos Unix
        "wiki": ev.get("wiki"),          # p. ej. enwiki, eswiki, wikidatawiki
        "title": ev.get("title"),
        "user": ev.get("user"),
        "bot": bool(ev.get("bot", False)),
        "type": ev.get("type"),          # edit, new, log, categorize, ...
        "ns": ev.get("namespace"),
        "len_old": length.get("old"),
        "len_new": length.get("new"),
    }


def eventos_sse(last_event_id: str | None):
    """Generador de (id, objeto JSON) leídos del stream Server-Sent Events."""
    headers = {"User-Agent": USER_AGENT, "Accept": "text/event-stream"}
    if last_event_id:
        headers["Last-Event-ID"] = last_event_id
    req = urllib.request.Request(URL, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        ev_id, datos = None, []
        for raw in resp:
            linea = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not linea:  # línea en blanco = fin de un evento
                if datos:
                    try:
                        yield ev_id, json.loads("\n".join(datos))
                    except json.JSONDecodeError:
                        pass
                ev_id, datos = None, []
            elif linea.startswith("data:"):
                datos.append(linea[5:].lstrip())
            elif linea.startswith("id:"):
                ev_id = linea[3:].strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutos", type=float, default=60.0, help="duración de la captura (por defecto 60)")
    ap.add_argument("--salida", default=os.path.join("data", "recentchange.jsonl.gz"))
    ap.add_argument("--max-eventos", type=int, default=0, help="detener al llegar a este número (0 = sin límite)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
    fin = time.time() + args.minutos * 60
    n, descartados, last_id, reintentos = 0, 0, None, 0
    inicio = time.time()
    print(f"Grabando {URL}\n  -> {args.salida} durante {args.minutos:g} min (Ctrl+C para parar)")

    with gzip.open(args.salida, "at", encoding="utf-8") as f:
        try:
            while time.time() < fin:
                try:
                    for ev_id, ev in eventos_sse(last_id):
                        last_id = ev_id or last_id
                        reintentos = 0
                        r = resumir(ev)
                        if r is None:
                            descartados += 1
                            continue
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        n += 1
                        if n % 2000 == 0:
                            seg = time.time() - inicio
                            print(f"  {n:>9,} eventos | {n / seg:6.1f} ev/s | {seg / 60:5.1f} min", flush=True)
                        if time.time() >= fin or (args.max_eventos and n >= args.max_eventos):
                            fin = 0
                            break
                except (urllib.error.URLError, socket.timeout, ConnectionError, OSError) as e:
                    reintentos += 1
                    espera = min(60, 2 ** reintentos)
                    print(f"  conexión interrumpida ({e}); reintento en {espera}s", file=sys.stderr)
                    time.sleep(espera)
        except KeyboardInterrupt:
            print("\nDetenido por el usuario.")

    seg = time.time() - inicio
    print(f"Listo: {n:,} eventos en {seg / 60:.1f} min ({n / max(seg, 1):.1f} ev/s); "
          f"{descartados} eventos de prueba descartados. Archivo: {args.salida}")


if __name__ == "__main__":
    main()
