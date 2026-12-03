"""Einheiten des Kerns an von Hand gerechneten Mini-Instanzen (DEMO-PLAYBOOK §1b)."""

import numpy as np
import pytest

import wzw_constants as C
import wzw_filter as Fi
import wzw_model as Mo
import wzw_rules as R
import wzw_sim as Sim
from wzw_rng import SplitMix64, gleichverteilt, normalverteilt, u64_an, unterseed

NAN = np.nan


def test_zaehlerstrom_ist_der_schrittweise_splitmix64():
    seed = 123456789
    ref = SplitMix64(seed)
    folge = [ref.next_u64() for _ in range(50)]
    assert [int(v) for v in u64_an(seed, np.arange(50))] == folge
    assert gleichverteilt(seed, 3, start=10).tolist() == [(x >> 11) / (1 << 53) for x in folge[10:13]]


def test_erste_ausgaben_zum_seed_null_sind_die_bekannten_werte():
    # veröffentlichte Referenzfolge von SplitMix64 zum Seed 0
    assert [int(v) for v in u64_an(0, np.arange(3))] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_unterseeds_sind_verschieden_je_zweck():
    werte = {unterseed(1, z) for z in range(1, 6)} | {unterseed(2, 1), unterseed(1, 1, 1)}
    assert len(werte) == 7


def test_normalzahlen_haben_mittel_null_und_streuung_eins():
    z = normalverteilt(7, 200_000)
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1) < 0.01


def test_nb_pmf_von_hand():
    # r = 1: geometrisch, P(d) = p (1 - p)^d
    assert Mo.nb_pmf(1.0, 0.25, 4).tolist() == pytest.approx([0.25, 0.1875, 0.140625, 0.10546875])
    # r = 3, p = 1/2: P(0) = 1/8, P(1) = 3/16, P(2) = 3/16
    assert Mo.nb_pmf(3.0, 0.5, 3).tolist() == pytest.approx([0.125, 0.1875, 0.1875])


@pytest.mark.parametrize("setup, mittel, var_durch_mittel", [("S1", 3.0, 2.0), ("S2", 3.0, 4.0), ("S3", 3.0, 8.0)])
def test_setups_haben_die_angegebenen_momente(setup, mittel, var_durch_mittel):
    pmf = Mo.nb_pmf(C.SETUPS[setup]["r"], C.SETUPS[setup]["r"] / (C.SETUPS[setup]["r"] + mittel), 2000)
    d = np.arange(2000)
    m = (d * pmf).sum()
    assert m == pytest.approx(mittel, rel=1e-9)
    assert ((d - m) ** 2 * pmf).sum() / m == pytest.approx(var_durch_mittel, rel=1e-9)


def test_kern_und_bruchvektor_des_mini_werkzeugs(mini_modell):
    k, b = mini_modell.kerne[0], mini_modell.bruch[0]
    assert k[0].tolist() == [0, 0.5, 0.5, 0, 0]
    assert k[3].tolist() == [0, 0, 0, 0, 0.5]
    assert b.tolist() == [0, 0, 0, 0.5, 1.0]


def test_ueberleben_und_altersplan_von_hand(mini_modell):
    S = Mo.ueberleben(mini_modell, 6)
    assert S.tolist() == pytest.approx([1, 1, 1, 0.5, 0.0625, 0, 0])
    assert Mo.kosten_alter(S, 1, 4)[:5].tolist() == pytest.approx([1, 0.5, 5 / 6, 61 / 56, 64 / 57])
    assert Mo.bester_altersplan(S, 1, 4) == (2, pytest.approx(0.5))
    assert Mo.kosten_nur_bruch(S, 4) == pytest.approx(64 / 57)
    assert Mo.kosten_block(S, 1, 4, 4)[1:].tolist() == pytest.approx([0.5, 1.0, 19 / 16])


def test_altersplan_waehlt_nie_wenn_kein_alter_billiger_ist():
    # konstante Bruchwahrscheinlichkeit je Takt: jeder Ersatz ist teurer als nur bei Bruch
    S = 0.9 ** np.arange(400)
    assert Mo.bester_altersplan(S, 1.0, 5.0)[0] is None


def test_zustandsdichte_summiert_zum_ueberleben(mini_modell):
    f = Mo.zustandsdichte(mini_modell, 3)
    assert f[2, 0].tolist() == pytest.approx([0, 0, 0.25, 0.5, 0.25])


def test_zyklen_haengen_nicht_von_der_anzahl_ab():
    m = Mo.setup_modell("S4")
    a, b = Sim.zyklen(m, 50, 5), Sim.zyklen(m, 200, 5)
    breite = min(a["X"].shape[1], b["X"].shape[1])
    assert np.array_equal(a["X"][:, :breite], b["X"][:50, :breite]) and np.array_equal(a["tau"], b["tau"][:50])
    assert np.array_equal(Sim.messfehler(a)[:, :breite], Sim.messfehler(b)[:50, :breite])


def test_tau_ist_der_erste_takt_an_der_schwelle():
    w = Sim.zyklen(Mo.setup_modell("S2"), 300, 3)
    for x, tau in zip(w["X"], w["tau"]):
        assert tau == int(np.argmax(x >= C.SCHWELLE_BRUCH)) + 1
        assert np.all(np.diff(x) >= 0)


def test_abstimmen_und_bewerten_haben_verschiedene_zufalls_seeds():
    ab, bew = Sim.abstimm_und_bewert_welt(Mo.setup_modell("S2"), 1, 100, 100)
    assert ab["seed"] != bew["seed"] and not np.array_equal(ab["tau"], bew["tau"])


def test_messwerte_sind_nan_ab_dem_bruch_und_ohne_rauschen_der_verschleiss():
    w = Sim.zyklen(Mo.setup_modell("S2"), 20, 3)
    y = Sim.messwerte(w, 0.0)
    leben = Sim.lebt(w["tau"], w["X"].shape[1])
    assert np.array_equal(y[leben], w["X"][leben]) and np.all(np.isnan(y[~leben]))


def test_merkmale_von_hand():
    y = np.array([[3.0, 9.0, 3.0, 9.0, NAN]])
    assert R.merkmal_mittel3(y)[0, :4].tolist() == pytest.approx([3, 6, 5, 7])
    # Gerade durch den Ursprung: t * Summe(s y_s) / Summe(s^2); t = 2: 2 * (3 + 18) / 5 = 8,4
    assert R.merkmal_trend(y)[0, :3].tolist() == pytest.approx([3, 8.4, 3 * 30 / 14])
    assert np.isnan(R.merkmal_mittel3(y)[0, 4]) and np.isnan(R.merkmal_trend(y)[0, 4])


MERKMAL = np.array([[1.0, 5.0, 2.0, NAN], [4.0, 4.0, 8.0, 9.0], [0.0, 1.0, NAN, NAN]])
TAU = np.array([4, 5, 3])


def test_treffer_takte_von_hand():
    th = R.treffer_takte(MERKMAL, np.array([4.0, 5.0, np.inf]))
    assert th.tolist() == [[2, 2, 5], [1, 3, 5], [5, 5, 5]]


def test_wende_an_von_hand():
    geplant, takte = R.wende_an(MERKMAL, TAU, 5.0, None)
    assert geplant.tolist() == [True, True, False] and takte.tolist() == [2, 3, 3]
    geplant, takte = R.wende_an(MERKMAL, TAU, 5.0, 1)
    assert geplant.tolist() == [True, True, True] and takte.tolist() == [1, 1, 1]
    # Alterskappe in Höhe des Bruchtakts greift nicht: das Werkzeug ist dann schon gebrochen
    geplant, takte = R.wende_an(MERKMAL, TAU, np.inf, 4)
    assert geplant.tolist() == [False, True, False] and takte.tolist() == [4, 4, 3]


def test_zaehlung_ist_wie_das_einzelne_anwenden():
    gitter = np.array([-1.0, 1.0, 4.0, 5.0, 8.5, np.inf])
    z = R.zaehle(MERKMAL, TAU, gitter)
    for i, s in enumerate(gitter):
        for j, kappe in enumerate(list(range(1, MERKMAL.shape[1] + 1)) + [None]):
            geplant, takte = R.wende_an(MERKMAL, TAU, s, kappe)
            assert (z["n_plan"][i, j], z["n_bruch"][i, j], z["laenge"][i, j]) == (geplant.sum(), (~geplant).sum(), takte.sum()), (s, kappe)


def test_gleichstand_nimmt_die_groesste_schwelle_und_die_groesste_kappe():
    # Merkmal überall 0: jede Schwelle > 0 verhält sich wie "nie"
    merk = np.zeros((4, 3))
    tau = np.array([4, 4, 4, 4])
    z = R.zaehle(merk, tau, np.array([1.0, 2.0, np.inf]))
    schwelle, kappe, g = R.beste_regel(z, 1.0, 4.0, True)
    assert schwelle == np.inf and kappe == 3 and g == pytest.approx(1 / 3)


def test_ohne_kappe_ist_die_letzte_spalte():
    z = R.zaehle(MERKMAL, TAU, np.array([4.0, np.inf]))
    schwelle, kappe, _ = R.beste_regel(z, 1.0, 10.0, False)
    assert kappe is None and schwelle in (4.0, np.inf)


def test_gitter_enthaelt_nie_und_reicht_bei_grossem_rauschen_weit():
    for art in ("wert", "mittel", "risiko"):
        g = R.schwellen_gitter(art, 70)
        assert g[-1] == np.inf and np.all(np.diff(g) > 0)
    assert R.schwellen_gitter("wert", 70)[-2] > C.SCHWELLE_BRUCH + 5 * 70
    assert R.enges_gitter()[-2] == C.SCHWELLE_BRUCH + 12


def test_glaettung_und_alterszuschlag_von_hand():
    y = np.array([[4.0, 8.0, 0.0, NAN]])
    # Start bei 0, Faktor 1/2: 2, dann (2 + 8) / 2 = 5, dann (5 + 0) / 2 = 2,5
    g = R.merkmal_glatt(y, 0.5)
    assert g[0, :3].tolist() == pytest.approx([2, 5, 2.5]) and np.isnan(g[0, 3])
    a = R.mit_alter(y, 2.0)
    assert a[0, :3].tolist() == pytest.approx([6, 12, 6]) and np.isnan(a[0, 3])


@pytest.mark.parametrize("c", [0.0, 0.5, 3.0, -1.0])
def test_plus_zaehler_ist_wie_das_einzelne_anwenden(c):
    z = R.PlusZaehler(MERKMAL, TAU, stufen=9).zaehle(c)
    assert z["gitter"][-1] == np.inf and z["breite"] == MERKMAL.shape[1]
    zuschlag = R.mit_alter(MERKMAL, c)
    for i, s in enumerate(z["gitter"]):
        for j, kappe in enumerate(list(range(1, MERKMAL.shape[1] + 1)) + [None]):
            geplant, takte = R.wende_an(zuschlag, TAU, s, kappe)
            assert (z["n_plan"][i, j], z["n_bruch"][i, j], z["laenge"][i, j]) == (geplant.sum(), (~geplant).sum(), takte.sum()), (s, kappe)


def test_suche_plus_bei_gleichstand_bleibt_c_null():
    # Merkmal überall 0, Bruch in Takt 4: der Wechsel nach Takt 3 kostet 1/3 je Takt, mit und ohne Alterszuschlag; c = 0 wird zuerst gerechnet
    wahl = R.suche_plus({None: np.zeros((4, 3))}, np.array([4, 4, 4, 4]), {"k": (1.0, 4.0)})["k"]
    assert wahl["g"] == pytest.approx(1 / 3) and wahl["c"] == 0 and wahl["kappe"] == 3


def _g_von_hand(y, tau, c, s, kappe, cp, cf):
    """Eigene Schleife: Kosten je Takt der Regel „y + c * t >= s oder t >= T“."""
    kosten = takte = 0.0
    for zeile, ende in zip(y, tau):
        for t in range(1, int(ende)):
            if zeile[t - 1] + c * t >= s or (kappe is not None and t >= kappe):
                kosten, takte = kosten + cp, takte + t
                break
        else:
            kosten, takte = kosten + cf, takte + ende
    return kosten / takte


@pytest.mark.parametrize("seed", range(5))
def test_suche_plus_gegen_vollstaendiges_durchsuchen(seed):
    rng = np.random.default_rng(seed)
    n, breite = 25, 8
    tau = rng.integers(2, breite + 2, size=n)
    y = rng.integers(0, 10, size=(n, breite)).astype(float)
    y[np.arange(1, breite + 1)[None, :] >= tau[:, None]] = np.nan
    cp, cf = 1.0, 6.0
    wahl = R.suche_plus({None: y}, tau, {"k": (cp, cf)})["k"]
    assert _g_von_hand(y, tau, wahl["c"], wahl["schwelle"], wahl["kappe"], cp, cf) == pytest.approx(wahl["g"], rel=1e-12)
    # Gewichte, bei denen die 400 Schwellenstufen jeden Abstand zwischen zwei Werten (>= 0,25) auflösen: alle Schwellen und Kappen durchprobiert
    beste = min(_g_von_hand(y, tau, c, s, kappe, cp, cf)
                for c in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
                for s in sorted({v + c * t for zeile in y for t, v in enumerate(zeile, 1) if not np.isnan(v)}) + [np.inf]
                for kappe in list(range(1, breite + 1)) + [None])
    assert wahl["g"] <= beste + 1e-12


def test_phi_von_hand():
    assert R.anteil_phi(0.5, 0.5, 0.4) == 0
    assert R.anteil_phi(0.4, 0.5, 0.4) == 1
    assert R.anteil_phi(0.55, 0.5, 0.4) == pytest.approx(-0.5)


def test_filterschritt_von_hand(mini_modell):
    # Takt 1 ohne Information: je 1/2 Verschleiß 1 oder 2
    lik = np.ones((1, 5))
    b, schlecht = Fi.filterschritt(Fi.anfang(mini_modell, 1), mini_modell.kerne, lik)
    assert b[0, 0].tolist() == pytest.approx([0, 0.5, 0.5, 0, 0]) and not schlecht.any()
    # Takt 2 mit Likelihood nur für Verschleiß 2 und 3 (3 : 1): Vorhersage 2: 1/4, 3: 1/2 -> 3/5, 2/5
    b, _ = Fi.filterschritt(b, mini_modell.kerne, np.array([[0, 0, 3.0, 1.0, 0]]))
    assert b[0, 0].tolist() == pytest.approx([0, 0, 0.6, 0.4, 0])
    m, r = Fi.mittel_und_risiko(b, mini_modell.bruch)
    assert m[0] == pytest.approx(2.4) and r[0] == pytest.approx(0.4 * 0.5)


def test_likelihood_ist_proportional_zur_gauss_dichte():
    y = np.array([-20.0, 3.3, 80.0])
    lik = Fi.gauss_likelihood(y, 60, 4.0)
    xs = np.arange(60)
    for i, wert in enumerate(y):
        dichte = np.exp(-0.5 * ((wert - xs) / 4.0) ** 2)
        assert lik[i] / lik[i].max() == pytest.approx(dichte / dichte.max(), rel=1e-9)
    assert lik.max(axis=1)[0] == pytest.approx(1.0) and lik.max(axis=1)[2] == pytest.approx(1.0)


def test_filter_in_einfacher_genauigkeit_wie_der_einzelne_in_doppelter():
    m = Mo.setup_modell("S2")
    w = Sim.zyklen(m, 40, 9)
    y = Sim.messwerte(w, 12.0)
    f = Fi.filtere(m, w, 12.0, y=y)
    for i in range(10):
        n = w["tau"][i] - 1
        einzeln = Fi.ein_werkzeug(m, y[i, :n], 12.0)
        assert f["risiko"][i, :n] == pytest.approx(einzeln["risiko"], rel=1e-3, abs=1e-6)
        assert f["mittel"][i, :n] == pytest.approx(einzeln["mittel"], rel=1e-3)


def test_wearschwelle_ueber_gleichungssystem_von_hand(mini_modell):
    assert Mo.kosten_wearschwelle(mini_modell, 3, 1, 4) == pytest.approx(4 / 9)
