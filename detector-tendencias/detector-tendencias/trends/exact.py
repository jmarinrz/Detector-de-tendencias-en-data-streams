"""Línea base exacta: diccionario de contadores (memoria proporcional a los distintos)."""
from __future__ import annotations

import sys
from collections import Counter


class ExactCounter:
    def __init__(self):
        self.counts: Counter = Counter()
        self.N = 0

    def add(self, clave: str, c: int = 1) -> None:
        self.counts[clave] += c
        self.N += c

    @property
    def F0(self) -> int:
        return len(self.counts)

    @property
    def F2(self) -> int:
        return sum(v * v for v in self.counts.values())

    def heavy_hitters(self, phi: float) -> dict[str, int]:
        umbral = phi * self.N
        return {k: v for k, v in self.counts.items() if v >= umbral}

    def memory_bytes(self) -> int:
        """Memoria real en Python: tabla hash + objetos clave + objetos contador."""
        d = self.counts
        return sys.getsizeof(d) + sum(sys.getsizeof(k) for k in d) + sum(sys.getsizeof(v) for v in d.values())

    def memory_bytes_compacta(self) -> int:
        """Cota inferior para cualquier implementación exacta: bytes UTF-8 de cada clave
        más un contador de 4 B."""
        return sum(len(k.encode("utf-8")) + 4 for k in self.counts)
