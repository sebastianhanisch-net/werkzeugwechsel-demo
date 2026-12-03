"""Bayes-Filter über Verschleiß und Klasse (Vorwärtsfilter eines Hidden-Markov-Modells mit monoton wachsendem, bei L endendem Zustand).

Je Takt: (1) Vorhersage mit dem Zuwachskern, Verschleiß >= L fällt weg (das Werkzeug lebt ja noch); (2) Gewichtung mit der Wahrscheinlichkeit des
Messwerts; (3) Normieren. Daraus der erwartete Verschleiß und die Wahrscheinlichkeit eines Bruchs im nächsten Takt. Kein neues Filterverfahren:
neu ist hier nur die Entscheidung dahinter (siehe wzw_rules.py).

Viele Werkzeuge zugleich rechnet `filtere` in einfacher Genauigkeit (schneller, für Schwellenvergleiche genau genug); `ein_werkzeug` rechnet in doppelter."""

import numpy as np

from wzw_model import Modell
from wzw_sim import messwerte

UNTERLAUF = 1e-30
WINZIG = 1e-30              # kleinere Posterior-Werte werden in einfacher Genauigkeit auf 0 gesetzt (sonst rechnet die CPU sehr langsam)


def gauss_likelihood(y: np.ndarray, L: int, sigma: float) -> np.ndarray:
    """lik[i, x] proportional zur Dichte von y[i] bei Verschleiß x; sigma = 0: Punktmaske auf den gerundeten Messwert.

    Skaliert so, dass der nächstgelegene zulässige Verschleiß den Wert 1 bekommt (verhindert Unterlauf bei weit entfernten Messwerten).
    Der Exponent ist als lineare Funktion von y ausgeschrieben: (x * y - x²/2 - (a * y - a²/2)) / sigma² mit a = y auf [0, L - 1] begrenzt."""
    typ = y.dtype
    if sigma <= 0:
        idx = np.rint(y).astype(np.int64)
        lik = np.zeros((y.size, L), dtype=typ)
        ok = (idx >= 0) & (idx < L)
        lik[np.flatnonzero(ok), idx[ok]] = 1.0
        return lik
    xs = np.arange(L, dtype=typ)
    inv = typ.type(1.0 / (sigma * sigma))
    nah = np.clip(y, 0, L - 1)
    arg = y[:, None] * (xs * inv)[None, :]
    arg -= (typ.type(0.5) * xs * xs * inv)[None, :]
    arg -= (nah * (y - typ.type(0.5) * nah) * inv)[:, None]
    return np.exp(arg, out=arg)


def filterschritt(b: np.ndarray, kerne: list, lik: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ein Takt für m Werkzeuge: b[i, z, x] -> neuer Posterior (m, Z, L). Zweiter Wert: Maske der Unterlauf-Fälle (dann nur Vorhersage)."""
    vor = np.empty_like(b)
    for z, kern in enumerate(kerne):
        vor[:, z, :] = b[:, z, :] @ kern
    nach = vor * lik[:, None, :]
    summe = nach.sum(axis=(1, 2))
    schlecht = ~(summe > UNTERLAUF)
    if schlecht.any():
        nach[schlecht] = vor[schlecht]
        summe[schlecht] = vor[schlecht].sum(axis=(1, 2))
    nach /= summe[:, None, None]
    return nach, schlecht


def anfang(modell: Modell, m: int, dtype=np.float64) -> np.ndarray:
    """Posterior vor dem ersten Takt: Verschleiß 0, Klassen nach ihren Gewichten."""
    b = np.zeros((m, modell.Z, modell.L), dtype=dtype)
    b[:, :, 0] = np.asarray(modell.gewichte, dtype=dtype)[None, :]
    return b


def mittel_und_risiko(b: np.ndarray, bruch: list) -> tuple[np.ndarray, np.ndarray]:
    """(erwarteter Verschleiß, Wahrscheinlichkeit eines Bruchs im nächsten Takt) je Werkzeug."""
    L = b.shape[2]
    mittel = b.sum(axis=1) @ np.arange(L, dtype=b.dtype)
    risiko = sum(b[:, z, :] @ vektor for z, vektor in enumerate(bruch))
    return mittel, risiko


def filtere(modell: Modell, welt: dict, sigma: float, sigma_angenommen: float | None = None, y: np.ndarray | None = None) -> dict:
    """Filter über alle Werkzeuge einer Welt. `modell` ist das angenommene Modell, `sigma` das wahre Rauschen der Messwerte.

    Liefert Matrizen (Werkzeug, Takt - 1) für Mittel und Risiko, NaN wo es keinen Messwert gibt, und die Zahl der Unterlauf-Fälle."""
    y = messwerte(welt, sigma) if y is None else y
    s_filter = sigma if sigma_angenommen is None else sigma_angenommen
    tau = welt["tau"]
    n, breite = welt["X"].shape
    typ = np.float32
    kerne = [k.astype(typ) for k in modell.kerne]
    bruch = [v.astype(typ) for v in modell.bruch]
    yk = y.astype(typ)
    mittel = np.full((n, breite), np.nan, dtype=typ)
    risiko = np.full((n, breite), np.nan, dtype=typ)
    b = anfang(modell, n, typ)
    lebend = np.arange(n)
    unterlauf = 0
    for t in range(1, breite + 1):
        weiter = tau[lebend] > t
        if not weiter.all():
            b = b[weiter]
            lebend = lebend[weiter]
        if lebend.size == 0:
            break
        lik = gauss_likelihood(yk[lebend, t - 1], modell.L, s_filter)
        b, schlecht = filterschritt(b, kerne, lik)
        b[b < WINZIG] = 0.0
        unterlauf += int(schlecht.sum())
        m, r = mittel_und_risiko(b, bruch)
        mittel[lebend, t - 1] = m
        risiko[lebend, t - 1] = r
    return {"mittel": mittel, "risiko": risiko, "unterlauf": unterlauf}


def ein_werkzeug(modell: Modell, y, sigma: float) -> dict:
    """Posterior eines einzelnen Werkzeugs Takt für Takt: p[t - 1, x] über den Verschleiß (über die Klassen summiert), Mittel und Risiko."""
    b = anfang(modell, 1)
    p = np.zeros((len(y), modell.L))
    mittel = np.zeros(len(y))
    risiko = np.zeros(len(y))
    for t, wert in enumerate(y):
        b, _ = filterschritt(b, modell.kerne, gauss_likelihood(np.array([wert], dtype=np.float64), modell.L, sigma))
        p[t] = b[0].sum(axis=0)
        m, r = mittel_und_risiko(b, modell.bruch)
        mittel[t], risiko[t] = m[0], r[0]
    return {"p": p, "mittel": mittel, "risiko": risiko}
