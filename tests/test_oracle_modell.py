"""Orakel: dieselben Größen aus den Annahmen neu bestimmt, ohne die Rechenwege der App.

(a) Überlebensfunktion: die Summe von t unabhängigen NB(r; p)-Zuwächsen ist NB(t r; p), also S(t) = P(X_t <= 59) aus scipy.
(b) Beste Regel bei sichtbarem Verschleiß: auf kleinen Instanzen alle Regeln (Takt, Verschleiß) aufgezählt und jede über alle Zuwachsfolgen ausgewertet."""

from itertools import product

import numpy as np
import pytest
from scipy import stats

import wzw_constants as C
from wzw_model import Modell, lebensdauer, orakel, setup_modell, ueberleben, werte_regel_aus


@pytest.mark.parametrize("setup", list(C.SETUPS))
def test_ueberleben_gegen_die_summenverteilung(setup):
    s = C.SETUPS[setup]
    t = np.arange(1, 121)
    soll = sum(g * stats.nbinom.cdf(C.SCHWELLE_BRUCH - 1, t * s["r"], s["r"] / (s["r"] + m)) for m, g in zip(s["mittel"], s["gewichte"]))
    ist = ueberleben(setup_modell(setup), 120)[1:]
    assert ist == pytest.approx(soll, abs=1e-10)


@pytest.mark.parametrize("setup", list(C.SETUPS))
def test_mittlere_lebensdauer_gegen_die_summenverteilung(setup):
    s = C.SETUPS[setup]
    t = np.arange(0, 600)
    S = sum(g * np.where(t == 0, 1.0, stats.nbinom.cdf(59, np.maximum(t, 1) * s["r"], s["r"] / (s["r"] + m))) for m, g in zip(s["mittel"], s["gewichte"]))
    assert lebensdauer(setup_modell(setup))[0] == pytest.approx(S.sum(), rel=1e-9)


def _instanz(rng, klassen: int):
    """Kleine Instanz mit Zuwächsen 1 bis 3. Bei zwei Klassen die Form c_z * h(d) * theta_z^d: dann sagt (Takt, Verschleiß) alles über die Klasse,
    was die ganze Vorgeschichte sagt (wie bei den negativ binomialen Zuwächsen mit gemeinsamem r)."""
    L = int(rng.integers(4, 6))
    h = rng.uniform(0.2, 1.0, 3)
    pmfs = []
    for _ in range(klassen):
        theta = rng.uniform(0.3, 3.0)
        p = h * theta ** np.arange(1, 4)
        pmfs.append(p / p.sum())
    w = rng.uniform(0.2, 1.0, klassen)
    return L, pmfs, w / w.sum()


def _zustaende(L):
    return [(t, x) for t in range(1, L) for x in range(t, min(3 * t + 1, L))]


def _auswerten(L, pmfs, w, wechsel, cp, cf):
    """Kosten je Takt einer Regel (Menge der Zustände mit Wechsel) über alle Zuwachsfolgen."""
    kosten = takte = 0.0
    for pmf, gewicht in zip(pmfs, w):
        stapel = [(0, 0, gewicht)]
        while stapel:
            t, x, p = stapel.pop()
            for d, q in zip((1, 2, 3), pmf):
                neu = x + d
                if neu >= L:
                    kosten, takte = kosten + p * q * cf, takte + p * q * (t + 1)
                elif (t + 1, neu) in wechsel:
                    kosten, takte = kosten + p * q * cp, takte + p * q * (t + 1)
                else:
                    stapel.append((t + 1, neu, p * q))
    return kosten / takte


def _modell(L, pmfs, w):
    voll = []
    for pmf in pmfs:
        v = np.zeros(L)
        v[1:4] = pmf[: max(0, min(3, L - 1))]
        voll.append(v)
    return Modell(L, tuple(voll), tuple(float(g) for g in w))


@pytest.mark.parametrize("klassen, anzahl", [(1, 80), (2, 80)])
def test_beste_regel_gegen_aufzaehlung_aller_regeln(klassen, anzahl):
    rng = np.random.default_rng(20 + klassen)
    unterschiede = 0
    for _ in range(anzahl):
        L, pmfs, w = _instanz(rng, klassen)
        cp, cf = 1.0, float(rng.uniform(1.2, 20.0))
        zust = _zustaende(L)
        best = min(_auswerten(L, pmfs, w, {z for z, b in zip(zust, bits) if b}, cp, cf) for bits in product((0, 1), repeat=len(zust)))
        erg = orakel(_modell(L, pmfs, w), cp, cf, tmax=L + 2)
        assert erg["g"] == pytest.approx(best, rel=1e-10)
        # die Regel der App, unabhängig nachgerechnet, erreicht diesen Wert
        wechsel = {(t, x) for t, x in zust if erg["rep"][t, x]}
        assert _auswerten(L, pmfs, w, wechsel, cp, cf) == pytest.approx(best, rel=1e-10)
        unterschiede += best < _auswerten(L, pmfs, w, set(), cp, cf) - 1e-9
    assert unterschiede > 10   # die Instanzen sind nicht alle trivial


@pytest.mark.parametrize("setup", list(C.SETUPS))
def test_beste_regel_gegen_langen_verlauf(setup):
    """Kosten je Takt als Zeitmittel eines langen Verlaufs mit eigenem Zufallsgenerator (kein Erneuerungssatz in der Rechnung)."""
    s = C.SETUPS[setup]
    erg = orakel(setup_modell(setup), 1.0, 10.0)
    rng = np.random.default_rng(5)
    n = 40000
    klasse = rng.choice(len(s["mittel"]), size=n, p=s["gewichte"])
    mittel = np.asarray(s["mittel"])[klasse]
    zuwachs = rng.negative_binomial(s["r"], s["r"] / (s["r"] + mittel[:, None]), size=(n, 100))
    X = np.cumsum(zuwachs, axis=1)
    kosten = takte = 0.0
    rep = erg["rep"]
    for zeile in X:
        for t, x in enumerate(zeile, start=1):
            if x >= 60:
                kosten, takte = kosten + 10.0, takte + t
                break
            if rep[t, x]:
                kosten, takte = kosten + 1.0, takte + t
                break
    assert kosten / takte == pytest.approx(erg["g"], rel=0.03)


def test_vorwaertsrechnung_gegen_aufzaehlung():
    rng = np.random.default_rng(9)
    for _ in range(50):
        L, pmfs, w = _instanz(rng, 1)
        rep = np.zeros((L + 3, L), dtype=bool)
        rep[1:] = rng.random((L + 2, L)) < 0.4
        wechsel = {(t, x) for t, x in _zustaende(L) if rep[t, x]}
        assert werte_regel_aus(_modell(L, pmfs, w), rep, 1.0, 6.0)["g"] == pytest.approx(_auswerten(L, pmfs, w, wechsel, 1.0, 6.0), rel=1e-10)
