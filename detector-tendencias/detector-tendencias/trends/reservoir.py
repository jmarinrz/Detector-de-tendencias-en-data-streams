"""Muestreo de reservorio, algoritmo R (Vitter, 1985).

Tras ver n elementos, cada uno está en la muestra con probabilidad exacta k/n.
"""
from __future__ import annotations

import math
import random


class ReservoirSampler:
    def __init__(self, k: int, seed: int = 0):
        self.k = int(k)
        self.rng = random.Random(seed)
        self.sample: list = []
        self.n = 0

    def add(self, item) -> None:
        self.n += 1
        if len(self.sample) < self.k:
            self.sample.append(item)
        else:
            j = self.rng.randrange(self.n)       # uniforme en {0, …, n−1}
            if j < self.k:                       # ocurre con probabilidad k/n
                self.sample[j] = item            # posición reemplazada uniforme

    def proportion(self, pred) -> tuple[float, float]:
        """Proporción de la muestra que cumple `pred` y semiancho del IC del 95 %."""
        k = len(self.sample)
        p = sum(1 for x in self.sample if pred(x)) / k
        corr = math.sqrt((self.n - k) / (self.n - 1)) if self.n > 1 else 0.0   # población finita
        return p, 1.96 * math.sqrt(p * (1 - p) / k) * corr
