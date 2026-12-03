"""Simulation: Verläufe vieler Werkzeuge (Verschleiß, Bruchtakt) und die verrauschten Messwerte dazu.

Jedes Werkzeug hat eigene Positionen in den Zufallsströmen (Werkzeug i, Takt t -> Position i * tmax + t - 1), die Ergebnisse hängen also nicht davon ab,
wie viele Werkzeuge gezogen werden. Messfehler und Zuwächse kommen aus getrennten Strömen: dasselbe Werkzeug sieht bei jeder Rauschstufe denselben
standardisierten Messfehler."""

import numpy as np

import wzw_constants as C
from wzw_model import Modell
from wzw_rng import gleichverteilt, normalverteilt_an, unterseed

ZWECK_KLASSE, ZWECK_ZUWACHS, ZWECK_MESSUNG = 11, 12, 13
ZWECK_ABSTIMMEN, ZWECK_BEWERTEN = 1, 2


def zyklen(modell: Modell, n: int, seed: int, tmax: int = C.TMAX_SIM) -> dict:
    """n Werkzeuge. X[i, t - 1] = Verschleiß nach Takt t, tau[i] = erster Takt mit X >= L (tmax + 1, falls keiner), klasse[i]."""
    if modell.Z > 1:
        u = gleichverteilt(unterseed(seed, ZWECK_KLASSE), n)
        klasse = np.searchsorted(np.cumsum(modell.gewichte)[:-1], u, side="right")
    else:
        klasse = np.zeros(n, dtype=np.int64)
    u = gleichverteilt(unterseed(seed, ZWECK_ZUWACHS), n * tmax).reshape(n, tmax)
    zuwachs = np.empty((n, tmax), dtype=np.int32)
    for z in range(modell.Z):
        zeilen = klasse == z
        verteilung = np.cumsum(modell.pmfs[z])
        zuwachs[zeilen] = np.searchsorted(verteilung, u[zeilen], side="right")   # Index L = Zuwachs >= L (Bruch)
    X = np.cumsum(zuwachs, axis=1, dtype=np.int32)
    tot = X >= modell.L
    tau = np.where(tot.any(axis=1), tot.argmax(axis=1) + 1, tmax + 1)
    breite = int(min(tau.max(), tmax))
    return {"X": X[:, :breite], "tau": tau, "klasse": klasse, "seed": seed, "tmax": tmax}


def lebt(tau: np.ndarray, breite: int) -> np.ndarray:
    """lebt[i, t - 1]: Werkzeug i hat Takt t überlebt (dann gibt es einen Messwert und eine Entscheidung)."""
    return np.arange(1, breite + 1)[None, :] < tau[:, None]


def messfehler(welt: dict) -> np.ndarray:
    """Standardnormale Messfehler passend zu den Verläufen (je Werkzeug und Takt)."""
    n, breite = welt["X"].shape
    positionen = np.arange(n, dtype=np.int64)[:, None] * welt["tmax"] + np.arange(breite, dtype=np.int64)[None, :]
    return normalverteilt_an(unterseed(welt["seed"], ZWECK_MESSUNG), positionen)


def messwerte(welt: dict, sigma: float, eps: np.ndarray | None = None) -> np.ndarray:
    """y[i, t - 1] = X + sigma * eps, NaN für Takte, die das Werkzeug nicht überlebt."""
    eps = messfehler(welt) if eps is None else eps
    breite = welt["X"].shape[1]
    return np.where(lebt(welt["tau"], breite), welt["X"] + sigma * eps, np.nan)


def abstimm_und_bewert_welt(modell: Modell, seed: int, n_abstimm: int, n_bewert: int) -> tuple[dict, dict]:
    """Zwei unabhängige Welten mit verschiedenen Zufalls-Seeds: auf der ersten wird abgestimmt, auf der zweiten bewertet."""
    return (zyklen(modell, n_abstimm, unterseed(seed, ZWECK_ABSTIMMEN)), zyklen(modell, n_bewert, unterseed(seed, ZWECK_BEWERTEN)))
