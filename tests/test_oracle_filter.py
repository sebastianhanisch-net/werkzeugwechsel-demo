"""Orakel für Filter, Likelihood und die Regel mit Messung: Aufzählung aller Zuwachsfolgen aus den Annahmen."""

import math
from itertools import product

import numpy as np
import pytest
from scipy import stats

import wzw_mini as M
from wzw_filter import ein_werkzeug, filtere
from wzw_model import Modell
from wzw_schaetzung import log_likelihood


def _dichte(y, x, sigma):
    return math.exp(-0.5 * ((y - x) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def _instanz(rng, klassen):
    L = int(rng.integers(4, 7))
    pmfs = []
    for _ in range(klassen):
        p = rng.uniform(0.05, 1.0, 4)
        p /= p.sum() * rng.uniform(1.0, 1.4)                      # der Rest bis 1 ist ein Zuwachs >= L (sicherer Bruch)
        voll = np.zeros(L)
        voll[: len(p)] = p
        pmfs.append(voll)
    w = rng.uniform(0.2, 1.0, klassen)
    return Modell(L, tuple(pmfs), tuple(w / w.sum()))


def _pfade(modell, takte):
    """Alle (Klasse, Verschleißfolge, Wahrscheinlichkeit) für Werkzeuge, die `takte` Takte überleben."""
    for z, (pmf, w) in enumerate(zip(modell.pmfs, modell.gewichte)):
        for zuwaechse in product(range(modell.L), repeat=takte):
            x = np.cumsum(zuwaechse)
            if x[-1] >= modell.L:
                continue
            yield z, x, w * float(np.prod(pmf[list(zuwaechse)]))


@pytest.mark.parametrize("klassen", [1, 2])
def test_filter_gegen_aufzaehlung_aller_verlaeufe(klassen):
    rng = np.random.default_rng(100 + klassen)
    for _ in range(100):
        modell = _instanz(rng, klassen)
        takte = int(rng.integers(1, 4))
        sigma = float(rng.uniform(0.3, 4.0))
        y = rng.uniform(-3.0, modell.L + 2.0, takte)
        erg = ein_werkzeug(modell, y, sigma)
        for t in range(1, takte + 1):
            post = np.zeros(modell.L)
            risiko = 0.0
            for z, x, p in _pfade(modell, t):
                gewicht = p * math.prod(_dichte(y[i], x[i], sigma) for i in range(t))
                post[x[-1]] += gewicht
                risiko += gewicht * (1.0 - modell.pmfs[z][: modell.L - x[-1]].sum())
            summe = post.sum()
            assert erg["p"][t - 1] == pytest.approx(post / summe, abs=1e-10)
            assert erg["risiko"][t - 1] == pytest.approx(risiko / summe, abs=1e-10)
            assert erg["mittel"][t - 1] == pytest.approx(float(np.arange(modell.L) @ post / summe), abs=1e-9)


def test_matrix_filter_gegen_aufzaehlung():
    rng = np.random.default_rng(7)
    for _ in range(20):
        modell = _instanz(rng, 2)
        sigma = float(rng.uniform(0.5, 3.0))
        y = rng.uniform(0.0, modell.L, (3, 2))
        welt = {"X": np.zeros((3, 2)), "tau": np.array([3, 3, 3])}
        erg = filtere(modell, welt, sigma, y=y)
        for i in range(3):
            ref = 0.0
            summe = 0.0
            for z, x, p in _pfade(modell, 2):
                gewicht = p * _dichte(y[i, 0], x[0], sigma) * _dichte(y[i, 1], x[1], sigma)
                summe += gewicht
                ref += gewicht * (1.0 - modell.pmfs[z][: modell.L - x[-1]].sum())
            assert float(erg["risiko"][i, 1]) == pytest.approx(ref / summe, rel=1e-4, abs=1e-6)


@pytest.mark.parametrize("seed", range(12))
def test_likelihood_gegen_aufzaehlung(seed):
    rng = np.random.default_rng(300 + seed)
    L = 5
    mu, vm, sigma = float(rng.uniform(0.5, 2.0)), float(rng.uniform(1.2, 4.0)), float(rng.uniform(0.5, 3.0))
    r, p = mu / (vm - 1.0), 1.0 / vm
    pmf = stats.nbinom.pmf(np.arange(L), r, p)
    tau = np.array([1, 2, 3, 4])
    Y = rng.uniform(-1.0, 6.0, (len(tau), 3))
    soll = 0.0
    for i, bruchtakt in enumerate(tau):
        summe = 0.0
        for zuwaechse in product(range(L), repeat=int(bruchtakt) - 1):
            x = np.cumsum(zuwaechse)
            if len(x) and x[-1] >= L:
                continue
            letzter = int(x[-1]) if len(x) else 0
            gewicht = float(np.prod([pmf[d] for d in zuwaechse])) * math.prod(_dichte(Y[i, t], x[t], sigma) for t in range(len(x)))
            summe += gewicht * float(stats.nbinom.sf(L - letzter - 1, r, p))          # Zuwachs >= L - letzter: Bruch
        soll += math.log(summe)
    assert log_likelihood(Y, tau, mu, vm, sigma, L) == pytest.approx(soll, rel=1e-9)


def test_filterschwelle_erreicht_die_beste_regel_ueber_alle_messfolgen():
    """Mini-Werkzeug, eigener Baum in Gleitkomma: die beste Regel über alle Messfolgen (Rückwärtsrechnung, Kosten je Takt per Dinkelbach)
    kostet so viel wie die beste Schwelle auf dem Bruchrisiko."""
    def kinder(gemeinsam):
        vor, bruch = {}, 0.0
        for x, p in gemeinsam.items():
            for d in (1, 2):
                if x + d >= 5:
                    bruch += 0.5 * p
                else:
                    vor[x + d] = vor.get(x + d, 0.0) + 0.5 * p
        je_y = {}
        for x, p in vor.items():
            for e, q in ((-1, 0.25), (0, 0.5), (1, 0.25)):
                je_y.setdefault(x + e, {}).setdefault(x, 0.0)
                je_y[x + e][x] += p * q
        return bruch, list(je_y.values())

    def wert(gemeinsam, t, g):
        """(Wert, Kosten, Takte) bei vorgegebenen Kosten je Takt g; Wechsel kostet 1, Bruch 4."""
        p = sum(gemeinsam.values())
        bruch, naechste = kinder(gemeinsam)
        w, kosten, takte = 4 * bruch - g * p, 4 * bruch, p      # jeder Knoten, der weiterläuft, verbraucht einen Takt
        for kind in naechste:
            wk, kk, tk = wert(kind, t + 1, g)
            w, kosten, takte = w + wk, kosten + kk, takte + tk
        if t > 0 and p <= w:
            return p, p, 0.0
        return w, kosten, takte

    g = 4.0
    for _ in range(30):
        _, kosten, takte = wert({0: 1.0}, 0, g)
        g = kosten / takte
    assert g == pytest.approx(16 / 33, rel=1e-12)
    assert float(M.bester_filter()[0]) == pytest.approx(g, rel=1e-12)
    assert float(M.optimal_mit_messung()) == pytest.approx(g, rel=1e-12)
