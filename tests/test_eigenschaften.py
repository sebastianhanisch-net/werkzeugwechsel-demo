"""Eigenschaften, Zweige und Randfälle: was für jede Instanz gelten muss, wo sich die Regeln unterscheiden und was am Rand passiert."""

import numpy as np
import pytest

import wzw_constants as C
import wzw_filter as Fi
import wzw_model as Mo
import wzw_presets as P
import wzw_rules as R
import wzw_schaetzung as Sch
import wzw_sim as Sim
import wzw_weibull as W
from wzw_fehlmodell import zelle
from wzw_messung import bezug, messlauf, posterior_beispiel


@pytest.fixture(scope="module")
def lauf_s2():
    return {sg: messlauf("S2", sg, 3, 4000, 4000) for sg in (0, 20, 600)}


@pytest.mark.parametrize("setup", list(C.SETUPS))
@pytest.mark.parametrize("k", list(C.K_WERTE))
def test_rangfolge_orakel_alter_nur_bruch(setup, k):
    ref = bezug(setup, k)
    assert ref["g_orakel"] <= ref["g_alter"] <= ref["g_nur_bruch"]


def test_orakel_kosten_steigen_mit_den_bruchkosten():
    for setup in C.SETUPS:
        g = [bezug(setup, k)["g_orakel"] for k in C.K_WERTE]
        assert g[0] < g[1] < g[2]


@pytest.mark.parametrize("sigma", [0, 20])
@pytest.mark.parametrize("merkmal", ["roh", "ma3", "trend"])
def test_plus_alter_ist_beim_abstimmen_nicht_schlechter_als_die_alterskappe(lauf_s2, merkmal, sigma):
    # c = 0 mit Kappe gehört zum Suchraum „plus Alter“; nur das Schwellengitter ist ein anderes (bis 0,2 % Abstand erlaubt)
    for k in C.K_WERTE:
        regeln = lauf_s2[sigma]["je_k"][k]["regeln"]
        assert regeln[f"{merkmal}_plus"]["g_abstimmung"] <= regeln[f"{merkmal}_alter"]["g_abstimmung"] * 1.002


def test_beide_kosten_mal_drei_aendert_nur_den_massstab():
    m = Mo.setup_modell("S2")
    a, b = Mo.orakel(m, 1.0, 10.0), Mo.orakel(m, 3.0, 30.0)
    assert b["g"] == pytest.approx(3 * a["g"], rel=1e-12) and np.array_equal(a["rep"], b["rep"])
    S = Mo.ueberleben(m)
    assert Mo.bester_altersplan(S, 3.0, 30.0)[0] == Mo.bester_altersplan(S, 1.0, 10.0)[0]


@pytest.mark.parametrize("setup", list(C.SETUPS))
def test_orakel_ist_eine_schwelle_im_verschleiss(setup):
    o = bezug(setup, 10)["orakel"]
    for t in range(1, o["rep"].shape[0]):
        w = o["rep"][t][o["erreichbar"][t]]
        assert np.all(w[1:] >= w[:-1]), t


def test_bei_zwei_klassen_haengt_die_grenze_vom_takt_ab():
    grenze = bezug("S4", 10)["orakel"]["wechselgrenze"]
    assert len({v for v in grenze[3:20] if np.isfinite(v)}) > 2


def test_posterior_summiert_zu_eins_und_ohne_rauschen_ist_er_ein_punkt(lauf_s2):
    for sg in (0, 20):
        p = posterior_beispiel(lauf_s2[sg], 10)
        assert p["p"].sum(axis=1) == pytest.approx(np.ones(len(p["y"])))
    p = posterior_beispiel(lauf_s2[0], 10)
    for t, x in enumerate(p["x"].astype(int)):
        assert p["p"][t, x] == pytest.approx(1.0)


def test_ohne_rauschen_erreicht_der_filter_das_orakel(lauf_s2):
    for k in C.K_WERTE:
        r = lauf_s2[0]["je_k"][k]["regeln"]
        assert r["filter_risiko"]["phi"] > 0.93          # 4000 Werkzeuge; bei k = 30 sind Brüche selten, die Abstimmung streut
        assert r["roh"]["phi"] > 0.93


def test_bei_riesigem_rauschen_bleibt_vom_filter_so_viel_wie_vom_alter(lauf_s2):
    for k in C.K_WERTE:
        r = lauf_s2[600]["je_k"][k]["regeln"]
        assert abs(r["filter_risiko"]["phi"]) < 0.08
        assert r["roh_alter"]["phi"] == pytest.approx(0.0, abs=0.08)


def test_alterskappe_ist_auf_den_abstimm_werkzeugen_nie_teurer(lauf_s2):
    for lauf in lauf_s2.values():
        for k, j in lauf["je_k"].items():
            for merkmal in ("roh", "ma3", "trend"):
                assert j["regeln"][f"{merkmal}_alter"]["g_abstimmung"] <= j["regeln"][merkmal]["g_abstimmung"] + 1e-15


def test_kappe_ist_auf_den_abstimm_werkzeugen_nie_teurer_als_der_altersplan():
    welt = Sim.zyklen(Mo.setup_modell("S2"), 3000, 9)
    y = Sim.messwerte(welt, 30.0)
    z = R.zaehle(y, welt["tau"], R.schwellen_gitter("wert", 30.0))
    _, _, g = R.beste_regel(z, 1.0, 10.0, True)
    for T in (None, 5, 11, 20):
        plan = R.kosten_je_takt(*R.altersplan_anwenden(welt["tau"], T), 1.0, 10.0)
        assert g <= plan + 1e-15


def test_bei_konstanter_ausfallrate_ist_jedes_endliche_alter_teurer():
    T = np.array([0.1, 0.5, 1.0, 3.0, 10.0])
    assert np.all(W.kosten_alter(T, 1.0, 10) > W.kosten_nur_bruch(1.0, 10))


# --- Zweige: jede Regel unterscheidet sich irgendwo von ihrer Nachbarin -----------------------------------------------------------------


def test_regeln_unterscheiden_sich(lauf_s2):
    r = lauf_s2[20]["je_k"][10]["regeln"]
    for a, b in (("roh", "roh_alter"), ("roh", "ma3"), ("ma3", "trend"), ("ma3_alter", "trend_alter"), ("filter_mittel", "filter_risiko"),
                 ("roh_alter", "filter_risiko")):
        assert abs(r[a]["g"] - r[b]["g"]) > 1e-6, (a, b)


def test_abstimmung_im_angenommenen_modell_weicht_von_der_auf_der_wahren_welt_ab():
    z = zelle("S1", 20, 1.0, 0.7, 4000, 4000)
    assert z["modell"]["schwelle"] != z["wahr"]["schwelle"] and z["modell"]["phi"] < z["wahr"]["phi"]


def test_blockersatz_ist_nicht_derselbe_plan_wie_altersersatz():
    S = Mo.ueberleben(Mo.setup_modell("S2"))
    assert Mo.kosten_block(S, 1, 10, 11)[-1] > Mo.kosten_alter(S, 1, 10)[10] + 1e-6


def test_filter_mit_anderem_sigma_entscheidet_anders():
    m = Mo.setup_modell("S2")
    welt = Sim.zyklen(m, 200, 1)
    a = Fi.filtere(m, welt, 20.0)["risiko"]
    b = Fi.filtere(m, welt, 20.0, sigma_angenommen=5.0)["risiko"]
    assert np.nanmax(np.abs(a - b)) > 0.05


# --- Ränder -------------------------------------------------------------------------------------------------------------------------------


def test_messwert_ausserhalb_des_zustandsraums(mini_modell):
    for y in (-100.0, 100.0):
        erg = Fi.ein_werkzeug(mini_modell, [y], 1.0)
        assert erg["p"][0].sum() == pytest.approx(1.0) and np.isfinite(erg["risiko"][0])


def test_unmoeglicher_messwert_ohne_rauschen_zaehlt_als_unterlauf(mini_modell):
    welt = {"X": np.array([[1, 2]]), "tau": np.array([3])}
    erg = Fi.filtere(mini_modell, welt, 0.0, y=np.array([[4.0, 2.0]]))
    assert erg["unterlauf"] == 1 and np.isfinite(erg["risiko"][0, 0])


def test_bruch_im_ersten_takt():
    merkmal = np.full((2, 3), np.nan)
    tau = np.array([1, 1])
    geplant, takte = R.wende_an(merkmal, tau, 0.0, 1)
    assert not geplant.any() and takte.tolist() == [1, 1]
    z = R.zaehle(merkmal, tau, np.array([0.0, np.inf]))
    assert np.all(z["n_bruch"] == 2) and np.all(z["n_plan"] == 0)


def test_klasse_mit_gewicht_null_ist_wie_das_homogene_modell():
    zwei = Mo.nb_modell(3.0, (3.0, 7.0), (1.0, 0.0))
    eins = Mo.nb_modell(3.0, (3.0,), (1.0,))
    assert Mo.ueberleben(zwei) == pytest.approx(Mo.ueberleben(eins))
    assert Mo.orakel(zwei, 1.0, 10.0)["g"] == pytest.approx(Mo.orakel(eins, 1.0, 10.0)["g"], rel=1e-12)


def test_schaetzung_aus_einem_einzigen_werkzeug_liefert_zahlen():
    Y, tau = Sch.historie("S2", 20, 1, 1)
    mu, vm, sigma = Sch.schaetze(np.nan_to_num(Y), tau)
    assert all(np.isfinite(v) and v > 0 for v in (mu, vm, sigma)) and vm >= Sch.VM_GRENZEN[0]


def test_nie_bleibt_nie():
    assert W.bester_altersplan(1.0, 5)[0] is None and W.bester_altersplan(0.5, 50)[0] is None
    assert Sch.altersplan_empirisch(np.arange(1, 60), 1.0, 1.0) is None          # Bruch so teuer wie der Wechsel


def test_permalink_laesst_unerlaubte_bruchkosten_nicht_zu():
    for wert in ("0", "0.5", "-3", "abc", "nan"):
        assert P.pruefe("k", wert) is None
    assert P.pruefe("kw", "0") == C.KW_MIN and P.pruefe("sigma", "999") == C.SIGMA_MAX and P.pruefe("sigma", "-1") == 0
    assert P.pruefe("beta", "inf") == C.BETA_MAX and P.pruefe("abstand", "0.51") == pytest.approx(0.5)
    assert P.pruefe("setup", "S9") is None and P.pruefe("seed", "1e400") is None


def test_dynamische_programmierung_reicht_lang_genug():
    for setup in C.SETUPS:
        m = Mo.setup_modell(setup)
        assert Mo.ueberleben(m)[-1] < 1e-8
        for k in (3, 30):
            a, b = Mo.orakel(m, 1.0, k, tmax=C.TMAX_DP), Mo.orakel(m, 1.0, k, tmax=C.TMAX_DP + 60)
            assert a["g"] == pytest.approx(b["g"], rel=1e-9)


def test_in_der_simulation_lebt_kein_werkzeug_bis_zum_ende():
    for setup in C.SETUPS:
        w = Sim.zyklen(Mo.setup_modell(setup), 60000, 12)
        assert w["tau"].max() <= C.TMAX_SIM


def test_vorgerechnete_und_live_rechnung_benutzen_verschiedene_zufalls_seeds():
    assert C.DEFAULT_SEED not in C.SWEEP_SEEDS
