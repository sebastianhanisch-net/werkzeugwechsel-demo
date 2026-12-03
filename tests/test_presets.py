"""Presets und Permalink: vollständig, Werte erlaubt, Standard-Preset = Standardeinstellung, jedes Preset zeigt, was seine Erklärung sagt."""

import pytest

import wzw_constants as C
import wzw_daten as D
import wzw_evaluation as E
import wzw_presets as P
from wzw_model import streuung_sdx


@pytest.fixture(scope="module")
def messungen():
    return {name: E.analyse_messung(v["setup"], v["sigma"], C.DEFAULT_SEED) for name, v in
            ((n, P.preset_werte(n)) for n in C.PRESETS) if v["reiter"] == "messung"}


def test_jedes_preset_hat_eine_erklaerung():
    assert set(C.PRESETS) == set(C.PRESET_HELP)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_werte_sind_erlaubt(name):
    for key, wert in P.preset_werte(name).items():
        assert P.pruefe(key, wert) == wert, (name, key)
    assert set(C.PRESETS[name]) <= set(P.SETTING_SPECS)


def test_erstes_preset_ist_die_standardeinstellung():
    erstes = next(iter(C.PRESETS))
    assert P.preset_werte(erstes) == {k: s.default for k, s in P.SETTING_SPECS.items()}


def test_presets_sind_untereinander_verschieden():
    werte = [tuple(sorted(P.preset_werte(n).items())) for n in C.PRESETS]
    assert len(set(werte)) == len(werte)


def _phi(messungen, name, regel, k=10):
    return messungen[name]["je_k"][k]["regeln"][regel]["phi"]


def test_grundfall_rohwert_teurer_kappe_fast_nichts_filter_etwas(messungen):
    name = "Grundfall: Messfehler knapp 2 × Streuung"
    v = P.preset_werte(name)
    assert 1.8 < v["sigma"] / streuung_sdx(v["setup"]) < 2.0
    assert _phi(messungen, name, "roh") < -0.3
    assert -0.005 < _phi(messungen, name, "roh_alter") < 0.1
    assert 0.25 < _phi(messungen, name, "filter_risiko") < 0.45


def test_guter_sensor_einfache_schwelle_dicht_am_sichtbaren(messungen):
    assert _phi(messungen, "Guter Sensor", "roh") > 0.9
    assert _phi(messungen, "Guter Sensor", "filter_risiko") - _phi(messungen, "Guter Sensor", "roh") < 0.05


def test_mittlerer_sensor_rohwert_nutzt_noch_filter_deutlich_mehr(messungen):
    roh, f = _phi(messungen, "Mittlerer Sensor", "roh"), _phi(messungen, "Mittlerer Sensor", "filter_risiko")
    assert roh > 0.3 and f > roh + 0.1


def test_fast_blind_filter_holt_nur_wenig(messungen):
    assert 0 < _phi(messungen, "Fast blind", "filter_risiko") < 0.15
    assert _phi(messungen, "Fast blind", "roh") < -1


def test_verdeckte_klasse_filter_klar_vor_dem_rohwert(messungen):
    assert P.preset_werte("Verdeckte Klasse")["setup"] == "S4"
    assert _phi(messungen, "Verdeckte Klasse", "filter_risiko") > _phi(messungen, "Verdeckte Klasse", "roh_alter") + 0.15


def test_sensor_ueberschaetzt_zeigt_den_teureren_fall():
    v = P.preset_werte("Sensor überschätzt")
    assert (v["e6_fs"], v["e6_fm"], v["e6_abst"]) == (0.25, 1.0, "modell")
    z = D.fehl_zelle(v["e6_setup"], v["e6_sigma"], v["e6_fs"], v["e6_fm"])
    richtig = D.fehl_zelle(v["e6_setup"], v["e6_sigma"], 1.0, 1.0)["modell"]["phi"]
    assert z["modell"]["phi"] < 0 < richtig


def test_wenig_daten_zeigt_historien_unter_dem_altersplan():
    v = P.preset_werte("Wenig Daten")
    assert v["e5_n"] == 5 and v != P.preset_werte(next(iter(C.PRESETS)))
    assert D.schaetz_kennzahlen(v["e5_setup"], v["e5_sigma"], v["e5_n"])["unter_alter"]["filter"] >= 3


def test_reiter_presets_zeigen_ihre_aussage():
    assert E.alter_zeile(1.0, P.preset_werte("Zufällige Brüche (β = 1)")["kw"])["T"] is None
    steigend = P.preset_werte("Steigende Ausfallrate (β = 3)")
    assert E.alter_zeile(steigend["beta"], steigend["kw"])["ersparnis"] > 0.5
    assert P.preset_werte("Verschleiß sichtbar: unruhig")["setup"] == "S3"


# --- Permalink ------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", list(P.SETTING_SPECS))
def test_standardwert_ist_erlaubt(key):
    assert P.pruefe(key, P.SETTING_SPECS[key].default) == P.SETTING_SPECS[key].default


def test_url_namen_sind_eindeutig():
    namen = [s.url_param for s in P.SETTING_SPECS.values()]
    assert len(set(namen)) == len(namen)


@pytest.mark.parametrize("key, eingabe, soll", [
    ("sigma", "12.7", 12), ("sigma", "100000", C.SIGMA_MAX), ("beta", "1.23", 1.2), ("beta", "-5", C.BETA_MIN), ("kw", "7", 7),
    ("abstand", "99", C.ABSTAND_MAX), ("e5_n", "20", 20), ("e6_fm", "1.3", 1.3), ("e6_fm", "1.25", None), ("e5_sigma", "10", None),
    ("reiter", "sichtbar", "sichtbar"), ("reiter", "x", None), ("e6_abst", "wahr", "wahr"), ("seed", "5.9", 5),
])
def test_pruefe_begrenzt_und_rastet_ein(key, eingabe, soll):
    assert P.pruefe(key, eingabe) == soll
