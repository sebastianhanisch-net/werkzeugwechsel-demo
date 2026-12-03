"""Zufall: SplitMix64 als Zählerstrom in numpy, mit festen Zufalls-Seeds auf jeder Plattform dieselben Gleichverteilten.

Herkunft: Zustandsfortschritt und Mischfunktion aus tools/templates/rng_splitmix64_exact.py des Portfolios (dort als Klasse mit Schritt für Schritt).
Hier zusätzlich als Zählerstrom: der Wert an Position i ist die i-te Ausgabe des Stroms zum Start-Seed, unabhängig davon, wie viele Werte man anfordert.
Dadurch hängt ein simuliertes Werkzeug nicht davon ab, wie viele Werkzeuge simuliert werden.
Normalzahlen entstehen per Box-Muller mit np.log und np.cos; diese können zwischen Plattformen im letzten Bit abweichen, deshalb vergleichen die Tests
alle simulierten Größen mit Toleranz."""

import numpy as np

MASKE = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB


class SplitMix64:
    """Referenz Schritt für Schritt (nur Standardbibliothek); der Zählerstrom unten muss dieselbe Folge liefern."""

    def __init__(self, seed: int):
        self.state = seed & MASKE

    def next_u64(self) -> int:
        self.state = (self.state + GOLDEN) & MASKE
        z = self.state
        z = ((z ^ (z >> 30)) * _M1) & MASKE
        z = ((z ^ (z >> 27)) * _M2) & MASKE
        return z ^ (z >> 31)

    def random(self) -> float:
        return (self.next_u64() >> 11) / float(1 << 53)


def unterseed(seed: int, *marken: int) -> int:
    """Eigener Start-Seed je Zweck (Abstimmen, Bewerten, Zuwachs, Messfehler ...), aus Seed und Marken gemischt."""
    z = seed & MASKE
    for marke in marken:
        z = SplitMix64(z ^ ((marke + 1) * 0xD1B54A32D192ED03 & MASKE)).next_u64()
    return z


def u64_an(seed: int, positionen: np.ndarray) -> np.ndarray:
    """Die Ausgaben des SplitMix64-Stroms zum Seed an den Positionen (ab 0 gezählt), in beliebiger Form."""
    z = (positionen.astype(np.uint64) + np.uint64(1)) * np.uint64(GOLDEN) + np.uint64(seed & MASKE)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(_M1)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(_M2)
    return z ^ (z >> np.uint64(31))


def gleichverteilt_an(seed: int, positionen: np.ndarray) -> np.ndarray:
    """Gleichverteilt in [0, 1) mit 53 Bit."""
    return (u64_an(seed, positionen) >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def gleichverteilt(seed: int, anzahl: int, start: int = 0) -> np.ndarray:
    return gleichverteilt_an(seed, np.arange(start, start + anzahl, dtype=np.int64))


def normalverteilt_an(seed: int, positionen: np.ndarray) -> np.ndarray:
    """Standardnormalverteilt (Box-Muller, nur der Kosinuszweig): Position i benutzt die Gleichverteilten 2i und 2i + 1."""
    u1 = np.maximum(gleichverteilt_an(seed, 2 * positionen), 1e-12)
    u2 = gleichverteilt_an(seed, 2 * positionen + 1)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def normalverteilt(seed: int, anzahl: int, start: int = 0) -> np.ndarray:
    return normalverteilt_an(seed, np.arange(start, start + anzahl, dtype=np.int64))
