"""Orakel für den Weibull-Teil (Quadratur statt unvollständiger Gammafunktion, Simulation statt Erneuerungsgleichung) und für die Regeln auf
simulierten Werkzeugen (Schleife je Werkzeug statt Zählung)."""

import math

import numpy as np
import pytest
from scipy import integrate

import wzw_constants as C
import wzw_rules as R
import wzw_sim as Sim
import wzw_weibull as W
from wzw_model import setup_modell


@pytest.mark.parametrize("beta", [0.5, 0.8, 1.0, 1.5, 2.0, 4.0])
@pytest.mark.parametrize("k", [2, 10, 50])
def test_altersersatz_gegen_quadratur(beta, k):
    for T in (0.1, 0.5, 1.3, 3.0):
        dauer, _ = integrate.quad(lambda t: math.exp(-(t**beta)), 0, T, epsabs=1e-12, epsrel=1e-12, limit=200)
        R_T = math.exp(-(T**beta))
        assert float(W.kosten_alter(T, beta, k)) == pytest.approx((R_T + k * (1 - R_T)) / dauer, rel=1e-8)


@pytest.mark.parametrize("beta, k", [(1.2, 5), (2.0, 5), (3.0, 10), (4.0, 50)])
def test_bester_altersplan_gegen_feines_gitter_mit_quadratur(beta, k):
    h = 0.0005
    t = np.arange(0, int(6 / h) + 1) * h
    S = np.exp(-(t**beta))
    dauer = np.concatenate([[0.0], np.cumsum((S[1:] + S[:-1]) * h / 2)])
    g = (S[1:] + k * (1 - S[1:])) / dauer[1:]
    T, wert = W.bester_altersplan(beta, k)
    assert wert == pytest.approx(g.min(), rel=1e-5)
    assert T == pytest.approx(t[1:][np.argmin(g)], abs=0.01)


@pytest.mark.parametrize("beta", [0.5, 0.8, 1.0])
def test_ohne_steigende_ausfallrate_ist_jedes_alter_teurer(beta):
    T = np.geomspace(0.02, 30.0, 600)
    for k in (2, 5, 20, 50):
        assert np.all(W.kosten_alter(T, beta, k) >= W.kosten_nur_bruch(beta, k) * (1 - 1e-12))
        assert W.bester_altersplan(beta, k)[0] is None


def test_erneuerungsfunktion_bei_konstanter_ausfallrate_ist_t():
    t, M = W.erneuerungsfunktion(1.0, tmax=10.0)
    assert M == pytest.approx(t, abs=1e-4)


@pytest.mark.parametrize("beta", [0.7, 2.0, 3.5])
def test_erneuerungsfunktion_gegen_simulation(beta):
    t, M = W.erneuerungsfunktion(beta, tmax=5.0)
    rng = np.random.default_rng(11)
    n = 100_000
    ankunft = np.zeros(n)
    zahlen = np.zeros((3, n))
    stellen = (0.8, 2.0, 5.0)
    while True:
        ankunft += rng.weibull(beta, n)
        if ankunft.min() > stellen[-1]:
            break
        for i, T in enumerate(stellen):
            zahlen[i] += ankunft <= T
    for i, T in enumerate(stellen):
        assert M[int(round(T / (t[1] - t[0])))] == pytest.approx(zahlen[i].mean(), abs=4 * zahlen[i].std() / math.sqrt(n) + 0.002)


@pytest.mark.parametrize("beta", [1.5, 3.0])
def test_erneuerungsfunktion_asymptote(beta):
    t, M = W.erneuerungsfunktion(beta, tmax=20.0)
    mu, vk = W.mittlere_dauer(beta), W.variationskoeffizient(beta)
    assert M[-1] == pytest.approx(t[-1] / mu + (vk**2 - 1) / 2, abs=0.01)


def _regel_je_werkzeug(merkmal, tau, schwelle, kappe):
    plan = bruch = takte = 0
    for zeile, bruchtakt in zip(merkmal, tau):
        for t in range(1, 10_000):
            if t >= bruchtakt:
                bruch, takte = bruch + 1, takte + t
                break
            if zeile[t - 1] >= schwelle or (kappe is not None and t >= kappe):
                plan, takte = plan + 1, takte + t
                break
    return plan, bruch, takte


def test_regeln_und_zaehlung_gegen_schleife_je_werkzeug():
    welt = Sim.zyklen(setup_modell("S3"), 150, 77)
    y = Sim.messwerte(welt, 20.0)
    gitter = R.schwellen_gitter("wert", 20.0)
    z = R.zaehle(y, welt["tau"], gitter)
    for i in range(0, len(gitter), 9):
        for kappe in (1, 7, 13, 30, None):
            j = z["breite"] if kappe is None else kappe - 1
            plan, bruch, takte = _regel_je_werkzeug(y, welt["tau"], gitter[i], kappe)
            assert (z["n_plan"][i, j], z["n_bruch"][i, j], z["laenge"][i, j]) == (plan, bruch, takte)
            geplant, t = R.wende_an(y, welt["tau"], gitter[i], kappe)
            assert (geplant.sum(), t.sum()) == (plan, takte)


def test_beste_regel_ist_das_minimum_ueber_alle_paare():
    welt = Sim.zyklen(setup_modell("S1"), 300, 8)
    y = Sim.messwerte(welt, 14.0)
    gitter = R.schwellen_gitter("wert", 14.0)
    z = R.zaehle(y, welt["tau"], gitter)
    schwelle, kappe, g = R.beste_regel(z, 1.0, 10.0, True)
    alle = min((1.0 * p + 10.0 * b) / t for s in gitter for k in list(range(1, z["breite"] + 1)) + [None]
               for p, b, t in [_zaehlung_vektor(y, welt["tau"], s, k)])
    assert g == pytest.approx(alle, rel=1e-12)
    p, b, t = _zaehlung_vektor(y, welt["tau"], schwelle, kappe)
    assert (p + 10.0 * b) / t == pytest.approx(g, rel=1e-12)


def _zaehlung_vektor(y, tau, schwelle, kappe):
    ueber = np.nan_to_num(y, nan=-np.inf) >= schwelle
    erster = np.where(ueber.any(axis=1), ueber.argmax(axis=1) + 1, 10_000)
    if kappe is not None:
        erster = np.minimum(erster, kappe)
    plan = erster < tau
    return int(plan.sum()), int((~plan).sum()), int(np.where(plan, erster, tau).sum())


def test_kosten_je_takt_ist_das_zeitmittel_eines_langen_verlaufs_nicht_das_mittel_der_quotienten():
    welt = Sim.zyklen(setup_modell("S2"), 20000, 4)
    geplant, takte = R.altersplan_anwenden(welt["tau"], 11)
    kosten = np.where(geplant, C.CP, 10 * C.CP)
    g = R.kosten_je_takt(geplant, takte, C.CP, 10 * C.CP)
    verlauf = np.concatenate([np.concatenate([np.zeros(t - 1), [c]]) for t, c in zip(takte, kosten)])
    assert verlauf.mean() == pytest.approx(g, rel=1e-12)
    assert abs((kosten / takte).mean() / g - 1) > 0.01
