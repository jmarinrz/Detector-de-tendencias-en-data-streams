# Detector de tendencias en data streams

Proyecto final de Lógica y Representación III (Universidad de Antioquia), temática **Data Streams**.

Repositorio: https://github.com/jmarinrz/Detector-de-tendencias-en-data-streams

Integrantes: Juan Esteban Marin, Diddier Javier Muñoz, Juan Sebastian Iriarte, Jeronimo Zapata.

Detecta, en una sola pasada y con memoria fija, los artículos de Wikipedia que concentran las
ediciones en cada ventana de tiempo (*heavy hitters*), usando **Count-Min Sketch**. Lo
complementan cuatro estructuras probabilísticas implementadas desde cero:

| Estructura | Pregunta que responde | Archivo |
|---|---|---|
| Count-Min Sketch + candidatos | ¿Qué artículos son tendencia (≥ φ de las ediciones)? | `trends/countmin.py` |
| HyperLogLog | ¿Cuántos artículos distintos se editaron? (F0) | `trends/hyperloglog.py` |
| AMS | ¿Qué tan concentradas están las ediciones? (F2) | `trends/ams.py` |
| Filtro de Bloom | ¿Este artículo ya había sido editado? | `trends/bloom.py` |
| Reservorio | Muestra uniforme de eventos para auditoría | `trends/reservoir.py` |

Las funciones hash están en `trends/hashing.py`: Carter–Wegman (2-universal) para Count-Min,
polinomios de grado 3 (4-independientes) para AMS y SplitMix64 sobre una huella BLAKE2b para
Bloom y HyperLogLog.

## Requisitos

Python 3.9 o superior.

```bash
pip install -r requirements.txt
```

## Reproducir todo

El repositorio incluye los dos flujos usados:

- `data/recentchange.jsonl.gz`: **captura real** de Wikimedia EventStreams, 29/11/2026 desde las
  19:00 UTC (146.369 eventos; 40.276 ediciones humanas). Es la base de todos los resultados del informe.
- `data/simulado.jsonl.gz`: flujo simulado de 24 h (semilla fija), usado para estudiar la escala.
  Sus resultados están archivados en `results/simulado/`.

```bash
# 1. (Opcional) grabar una captura nueva, sin dependencias; Ctrl+C para parar
python scripts/capturar_stream.py --minutos 60 --salida data/recentchange.jsonl.gz
#    o regenerar el flujo simulado
python scripts/generar_simulado.py

# 2. Pruebas unitarias (incluye el caso calculado a mano del informe)
python -m pytest -q

# 3. Detector en acción: imprime las tendencias de cada ventana
python scripts/detectar.py data/recentchange.jsonl.gz --ventana-min 10

# 4. Experimentos de validación con la captura real (~1,5 min): figuras, métricas y cifras del informe
python scripts/experimentos.py data/recentchange.jsonl.gz --ventana-min 10
#    El mismo análisis sobre el flujo simulado de 24 h (~8 min):
#    python scripts/experimentos.py data/simulado.jsonl.gz

# 5. Demo visual para la exposición: abrir en cualquier navegador (sin servidor ni internet)
#    demo/demo.html  → flujo simulado en bucle de 50 s sobre un Count-Min de 4 × 64

# 6. Informe (XeLaTeX); las cifras se leen de informe/macros.tex
cd informe && xelatex informe.tex
```

Salidas:

- `results/metricas.json`: todas las cifras de los experimentos.
- `results/figuras/`: gráficas en PDF y PNG.
- `results/ventanas.json`: tendencias y métricas de cada ventana (lo genera `detectar.py`).
- `informe/macros.tex`: las cifras como macros de LaTeX.

## Estructura

```
trends/            paquete con las estructuras y el detector
scripts/           captura, simulación, detector y experimentos
tests/             pruebas unitarias (pytest)
data/              flujos grabados (.jsonl.gz)
results/           métricas y figuras generadas
informe/           informe en LaTeX
```

## Formato de los datos

Cada línea de `data/*.jsonl.gz` es un evento:

```json
{"dt": "2026-11-29T18:00:01Z", "ts": 1764439201, "wiki": "eswiki", "title": "Medellín",
 "user": "...", "bot": false, "type": "edit", "ns": 0, "len_old": 1200, "len_new": 1250}
```

Por defecto el detector usa solo ediciones humanas (`type` en `edit`/`new`, `bot = false`), y la
clave de cada artículo es `wiki:título`.

## Fuentes y librerías

- Wikimedia EventStreams, canal `recentchange`: https://wikitech.wikimedia.org/wiki/Event_Platform/EventStreams
- NumPy, Matplotlib, pytest; `hashlib.blake2b` de la librería estándar.
- Referencias de los algoritmos: ver la sección de referencias del informe.
