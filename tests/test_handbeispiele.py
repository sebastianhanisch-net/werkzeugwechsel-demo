"""Das Mini-Werkzeug in exakten Brüchen (alle Messfolgen) und dieselben Größen über die Rechenkerne der App."""

from fractions import Fraction as F
from itertools import product
from math import exp, log

import numpy as np
import pytest

import wzw_filter as Fi
import wzw_mini as M
import wzw_model as Mo
import wzw_weibull as W


def test_ueberleben_und_nur_bruch():
    assert M.S[:6] == (1, 1, 1, F(1, 2), F(1, 16), 0)
    assert M.MITTLERE_DAUER == F(57, 16)
    assert M.G_NUR_BRUCH == F(64, 57)


def test_altersplan_und_blockersatz():
    assert [M.kosten_alter(T) for T in range(1, 6)] == [1, F(1, 2), F(5, 6), F(61, 56), F(64, 57)]
    u = M.uebersicht()
    assert u["T_alter"] == 2 and u["alter"] == F(1, 2) and u["alter"] < u["nur_bruch"]
    assert [M.kosten_block(T) for T in (2, 3, 4)] == [F(1, 2), 1, F(19, 16)]
    assert M.kosten_block(4) > M.G_NUR_BRUCH                                   # Blockabstand 4: teurer als gar nicht vorbeugen
    assert all(M.kosten_block(T) >= u["alter"] for T in range(1, 40))          # mit allen Abständen nie unter dem Altersplan


def test_sichtbarer_verschleiss_und_die_falsche_definition():
    regel = lambda t, x: x >= 3                                                # noqa: E731
    kosten, takte = M.sichtbar(regel)
    assert (kosten, takte) == (1, F(9, 4))
    assert M.orakel() == F(4, 9) == kosten / takte
    assert 1 - M.orakel() / F(1, 2) == F(1, 9)
    assert M.mittel_der_quotienten(regel) == F(11, 24) != M.orakel()
    assert M.S[1] == M.S[2] == 1


def kette_je_takt(stop):
    """Zweite Definition der Kosten je Takt: stationäre Verteilung der Kette (Takt, Verschleiß) in Brüchen, ohne Erneuerungssatz."""
    idx, offen, zeilen = {(0, 0): 0}, [(0, 0)], []
    while offen:
        t, x = offen.pop()
        zeile, kosten = {}, F(0)
        for z, q in M.ZUWACHS.items():
            neu = x + z
            if neu >= M.L:
                ziel, kosten = (0, 0), kosten + q * M.CF
            elif stop(t + 1, neu):
                ziel, kosten = (0, 0), kosten + q * M.CP
            else:
                ziel = (t + 1, neu)
                if ziel not in idx:
                    idx[ziel] = len(idx)
                    offen.append(ziel)
            zeile[ziel] = zeile.get(ziel, F(0)) + q
        zeilen.append(((t, x), zeile, kosten))
    n = len(idx)
    A = [[F(0)] * (n + 1) for _ in range(n)]
    for s, zeile, _ in zeilen:
        A[idx[s]][idx[s]] -= 1
        for ziel, q in zeile.items():
            A[idx[ziel]][idx[s]] += q
    A[0] = [F(1)] * (n + 1)
    for c in range(n):
        piv = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[piv] = A[piv], A[c]
        A[c] = [v / A[c][c] for v in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                A[r] = [u - A[r][c] * v for u, v in zip(A[r], A[c])]
    return sum(A[idx[s]][n] * kosten for s, _, kosten in zeilen)


def test_kosten_je_takt_als_stationaere_kette():
    assert kette_je_takt(lambda t, x: x >= 3) == F(4, 9)
    for T in range(1, 6):
        assert kette_je_takt(lambda t, x, T=T: t >= T) == M.kosten_alter(T)


def test_rohwert_alter_und_filter():
    assert M.bester_rohwert() == (F(307, 562), 3)
    assert M.bester_rohwert()[0] > M.kosten_alter(2)
    assert M.bester_rohwert_mit_alter() == M.kosten_alter(2) == F(1, 2)
    assert M.bester_filter()[0] == F(16, 33)
    assert M.messregel(lambda n: n.t >= 3 or (n.t == 2 and n.ys[-1] != 1)) == (1, F(33, 16))
    assert M.handregel() == F(16, 33)
    assert sorted({n.ys[-1] for n in M.alle_knoten() if n.t > 0}) == [0, 1, 2, 3, 4, 5]


def test_rohwert_plus_alter_braucht_kein_modell():
    # „y + 2 t >= 6“ wechselt nach Takt 1 nie, nach Takt 2 bei jedem Messwert außer 1, nach Takt 3 immer: dieselbe Regel wie die Handregel
    assert M.messregel(lambda n: n.t > 0 and n.ys[-1] + 2 * n.t >= 6) == (1, F(33, 16))
    g, c, s = M.bester_rohwert_plus_alter()
    assert g == F(16, 33) == M.bester_filter()[0] and M.messregel(lambda n: n.t > 0 and n.ys[-1] + c * n.t >= s) == (1, F(33, 16))
    u = M.uebersicht()
    assert (u["roh_plus"], u["plus_c"], u["plus_s"]) == (g, c, s)


def test_messwert_eins_nach_takt_zwei_beweist_verschleiss_zwei():
    knoten = [n for n in M.alle_knoten() if n.t == 2 and n.ys[-1] == 1]
    assert knoten and all(set(n.gemeinsam) == {2} for n in knoten)
    assert sum(n.p for n in knoten) == F(1, 16)


def test_optimale_regel_mit_messung_und_rangfolge():
    u = M.uebersicht()
    assert u["optimal"] == F(16, 33)
    assert u["orakel"] < u["filter"] < u["roh_alter"] < u["roh"]
    assert u["phi_filter"] == F(3, 11)
    assert 1 - u["filter"] / u["alter"] == F(1, 33)


def test_posterior_nach_zwei_messungen():
    t = {z["messfolge"]: z for z in M.posterior_tabelle()}
    assert t[(1, 2)]["posterior"] == {2: F(4, 7), 3: F(3, 7)} and t[(1, 2)]["risiko"] == F(3, 14)
    assert [t[(1, y)]["risiko"] for y in (3, 4, 5)] == [F(4, 9), F(7, 10), 1]


def test_optimale_entscheidungen_im_mini_modell():
    tabelle = {z["messfolge"]: z for z in M.optimale_tabelle()}
    # nach Takt 1 nie wechseln, nach Takt 2 genau dann weiter, wenn der Messwert 1 ist
    assert not any(z["wechsel"] for y, z in tabelle.items() if len(y) == 1)
    for y, z in tabelle.items():
        if len(y) == 2:
            assert z["wechsel"] == (y[1] != 1)


def test_gegenfall_sensor_ohne_fehler_und_ohne_information():
    assert min(M.g_sichtbar(lambda t, x, s=s: x >= s) for s in range(1, 6)) == M.orakel()
    ausfallrate = [(M.S[t] - M.S[t + 1]) / M.S[t] for t in range(5) if M.S[t] > 0]
    assert ausfallrate == [0, 0, F(1, 2), F(7, 8), 1]
    assert min(M.kosten_alter(T) for T in range(1, 6)) == M.kosten_alter(2) < M.G_NUR_BRUCH


@pytest.mark.parametrize("k", [2, 5, 20])
def test_gegenfall_weibull_beta_eins(k):
    T = log(2.0)
    R = exp(-T)
    assert (R + k * (1 - R)) / (1 - R) == pytest.approx(k + 1, rel=1e-12)
    assert float(W.kosten_alter(T, 1.0, k)) == pytest.approx(k + 1, rel=1e-12)
    for T in (0.1, 1.0, 5.0):
        assert float(W.kosten_alter(T, 1.0, k)) > k
        assert (1 + k * T) / T > k


# --- dieselben Zahlen aus den Rechenkernen der App ----------------------------------------------------------------------------------------


def test_app_kern_rechnet_die_brueche(mini_modell):
    S = Mo.ueberleben(mini_modell, 10)
    assert S[:6].tolist() == pytest.approx([float(x) for x in M.S[:6]])
    assert Mo.bester_altersplan(S, 1, 4) == (2, pytest.approx(0.5))
    orak = Mo.orakel(mini_modell, 1.0, 4.0, tmax=12)
    assert orak["g"] == pytest.approx(4 / 9, rel=1e-12)
    assert orak["wechselgrenze"][2] == 3


def test_app_filter_rechnet_die_posterior_tabelle(mini_modell):
    fehler = {-1: 0.25, 0: 0.5, 1: 0.25}
    lik = lambda y: np.array([[fehler.get(y - x, 0.0) for x in range(5)]])  # noqa: E731
    for folge in product(range(6), repeat=2):
        knoten = next((n for n in M.alle_knoten() if n.ys == folge), None)
        if knoten is None:
            continue
        b = Fi.anfang(mini_modell, 1)
        for y in folge:
            b, _ = Fi.filterschritt(b, mini_modell.kerne, lik(y))
        post = {x: float(p) for x, p in knoten.posterior().items()}
        assert b[0, 0].tolist() == pytest.approx([post.get(x, 0.0) for x in range(5)])
        assert Fi.mittel_und_risiko(b, mini_modell.bruch)[1][0] == pytest.approx(float(knoten.risiko))
