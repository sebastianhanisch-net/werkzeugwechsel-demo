"""Anderes, einfacheres Modell für die erste Frage: stetige Lebensdauer, Weibull-verteilt (Skala 1, Form beta), ohne Verschleißverlauf.

Altersersatz (age replacement): wechsle im Alter T, bei Bruch früher. Blockersatz (block replacement): wechsle alle T Zeiteinheiten ohne Blick auf das
Alter, nach einem Bruch sofort ein neues Werkzeug. Geplanter Wechsel kostet 1, Bruch k; Kosten je Zeiteinheit. „Nie vorbeugen“ gehört immer zum Suchraum."""

import math

import numpy as np
from scipy import optimize, special

CP = 1.0
BLOCK_TMAX, BLOCK_SCHRITT = 40.0, 0.004
GLEICH = 1e-9               # relativer Abstand zu „nie“, unter dem ein endliches Ersatzalter nicht als Gewinn zählt


def ueberlebt(T, beta: float):
    return np.exp(-np.asarray(T, dtype=float) ** beta)


def mittlere_dauer(beta: float) -> float:
    return math.gamma(1.0 + 1.0 / beta)


def variationskoeffizient(beta: float) -> float:
    mu = mittlere_dauer(beta)
    return math.sqrt(math.gamma(1.0 + 2.0 / beta) / mu**2 - 1.0)


def integral_ueberleben(T, beta: float):
    """Integral von 0 bis T der Überlebensfunktion: mu × regularisierte unvollständige Gammafunktion."""
    return mittlere_dauer(beta) * special.gammainc(1.0 / beta, np.asarray(T, dtype=float) ** beta)


def kosten_alter(T, beta: float, k: float):
    R = ueberlebt(T, beta)
    return (CP * R + k * (1.0 - R)) / integral_ueberleben(T, beta)


def kosten_nur_bruch(beta: float, k: float) -> float:
    return k / mittlere_dauer(beta)


def bester_altersplan(beta: float, k: float) -> tuple[float | None, float]:
    """(T*, Kosten je Zeit); (None, Kosten nur bei Bruch), wenn kein endliches Alter billiger ist."""
    nie = kosten_nur_bruch(beta, k)
    gitter = np.geomspace(0.01, 40.0, 4000)
    werte = kosten_alter(gitter, beta, k)
    i = int(np.argmin(werte))
    if werte[i] >= nie * (1.0 - GLEICH):
        return None, nie
    erg = optimize.minimize_scalar(lambda T: float(kosten_alter(T, beta, k)), bounds=(gitter[max(i - 1, 0)], gitter[min(i + 1, len(gitter) - 1)]),
                                   method="bounded", options={"xatol": 1e-10})
    return float(erg.x), float(min(erg.fun, werte[i]))


def erneuerungsfunktion(beta: float, tmax: float = BLOCK_TMAX, h: float = BLOCK_SCHRITT) -> tuple[np.ndarray, np.ndarray]:
    """M(t) = erwartete Zahl Brüche eines Erneuerungsstroms bis t, aus M = F + M * dF (Mittelpunktregel im Stieltjes-Integral)."""
    n = int(round(tmax / h))
    t = np.arange(n + 1) * h
    with np.errstate(under="ignore"):
        F = -np.expm1(-(t**beta))
    dF = np.diff(F)
    reichweite = int(np.max(np.flatnonzero(dF > 0))) + 1      # dahinter ist dF in doppelter Genauigkeit 0
    M = np.zeros(n + 1)
    for i in range(1, n + 1):
        j = min(i, reichweite)
        rest = 0.5 * np.dot(M[i - j:i][::-1], dF[:j])
        if j > 1:
            rest += 0.5 * np.dot(M[i - 1:i - j:-1], dF[1:j])
        M[i] = (F[i] + rest) / (1.0 - 0.5 * dF[0])
    return t, M


def kosten_block(t: np.ndarray, M: np.ndarray, k: float) -> np.ndarray:
    """Kosten je Zeit für Blockabstand t (t > 0)."""
    return (CP + k * M) / t


def bester_blockplan(beta: float, k: float, t: np.ndarray, M: np.ndarray) -> tuple[float | None, float]:
    """(bester Blockabstand, Kosten je Zeit); (None, nur bei Bruch), wenn kein Abstand bis BLOCK_TMAX billiger ist."""
    wahl = t >= 0.05
    werte = kosten_block(t[wahl], M[wahl], k)
    i = int(np.argmin(werte))
    nie = kosten_nur_bruch(beta, k)
    if werte[i] >= nie * (1.0 - 1e-6):
        return None, nie
    return float(t[wahl][i]), float(werte[i])
