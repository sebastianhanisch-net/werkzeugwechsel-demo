"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben; dazu der Aufbau mit drei Reitern:
Einstellungen bleiben erhalten, auch wenn ihr Regler in einem anderen Reiter nicht gezeichnet wird."""

import ast
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import wzw_constants as C
import wzw_presets as P

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "button_group", "toggle", "checkbox", "text_input")


def _app(**query) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in query.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _aktiv(at) -> list:
    return [n for n, typ in _typen(at).items() if typ == "primary"]


def _schluessel(at) -> set:
    out = set()
    for art in ("slider", "number_input", "select_slider", "selectbox", "radio"):
        out |= {w.key for w in getattr(at, art) if w.key}
    return out


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value.endswith("Werkzeugwechsel mit unscharfer Messung")


def test_beim_start_reiter_drei_und_das_erste_preset_hervorgehoben():
    at = _app()
    assert at.session_state["reiter"] == "messung"
    assert _aktiv(at) == [next(iter(C.PRESETS))]
    assert any(m.value.startswith("## ❓ Kernfrage 3") for m in at.markdown)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_zeigt_seinen_reiter(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert _aktiv(at) == [name]
    at.run()
    assert _aktiv(at) == [name]
    nummer = C.REITER.index(P.preset_werte(name)["reiter"]) + 1
    assert any(m.value.startswith(f"## ❓ Kernfrage {nummer}") for m in at.markdown)


@pytest.mark.parametrize("reiter, erwartet", [
    ("lohnt", {"w_beta", "w_abstand", "w_kw"}),
    ("sichtbar", {"w_setup", "w_k"}),
    ("messung", {"w_setup", "w_k", "w_sigma", "w_seed", "w_e5_setup", "w_e5_sigma", "w_e5_n", "w_e5_historie", "w_e6_setup", "w_e6_sigma",
                 "w_e6_fs", "w_e6_fm", "w_e6_abst"}),
])
def test_jeder_reiter_zeigt_nur_seine_regler(reiter, erwartet):
    at = _app(reiter=reiter)
    assert _schluessel(at) == erwartet


@pytest.mark.parametrize("art, key, name, wert", [
    ("slider", "w_sigma", "sigma", 12), ("select_slider", "w_k", "k", 30), ("selectbox", "w_setup", "setup", "S3"), ("number_input", "w_seed", "seed", 7),
    ("select_slider", "w_e5_n", "e5_n", 80), ("slider", "w_e5_historie", "e5_historie", 4), ("select_slider", "w_e6_fs", "e6_fs", 2.0),
    ("radio", "w_e6_abst", "e6_abst", "wahr"),
])
def test_aenderung_hebt_die_hervorhebung_auf_und_wird_uebernommen(art, key, name, wert):
    at = _app()
    getattr(at, art)(key=key).set_value(wert).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.session_state[name] == wert
    assert _aktiv(at) == []
    at.sidebar.button(key=f"preset_{next(iter(C.PRESETS))}").click().run()
    assert _aktiv(at) == [next(iter(C.PRESETS))]


def test_werte_bleiben_beim_reiterwechsel_erhalten():
    at = _app()
    at.slider(key="w_sigma").set_value(12).run()
    at.session_state["reiter"] = "lohnt"
    at.run()
    assert "w_sigma" not in _schluessel(at)
    at.slider(key="w_beta").set_value(3.0).run()
    at.session_state["reiter"] = "messung"
    at.run()
    assert at.slider(key="w_sigma").value == 12 and at.session_state["beta"] == 3.0


def test_permalink_wird_uebernommen_und_begrenzt():
    at = _app(reiter="messung", setup="S3", sigma="999", k="30", seed="5")
    assert at.slider(key="w_sigma").value == C.SIGMA_MAX
    assert at.selectbox(key="w_setup").value == "S3" and at.number_input(key="w_seed").value == 5
    assert at.query_params["sigma"] in (str(C.SIGMA_MAX), [str(C.SIGMA_MAX)])


def test_jeder_regler_schluessel_hat_eine_einstellung():
    for reiter in C.REITER:
        fehlt = {s[2:] for s in _schluessel(_app(reiter=reiter))} - set(P.SETTING_SPECS)
        assert not fehlt


def test_app_ruft_modul_frisch_vor_und_nach_den_hilfsimporten():
    quelle = (ROOT / "app.py").read_text(encoding="utf-8")
    knoten = ast.parse(quelle).body
    lokal = {p.stem for p in ROOT.glob("*.py")} - {"app", "modul_frisch"}
    aufrufe = [i for i, n in enumerate(knoten) if isinstance(n, ast.Expr) and "modul_frisch.aktualisieren(__file__)" in ast.unparse(n)]
    hilfsimporte = [i for i, n in enumerate(knoten)
                    if (isinstance(n, ast.Import) and any(a.name in lokal for a in n.names)) or (isinstance(n, ast.ImportFrom) and n.module in lokal)]
    assert len(aufrufe) == 2 and hilfsimporte
    assert aufrufe[0] < min(hilfsimporte) and aufrufe[1] > max(hilfsimporte)


def test_exakter_teil_hat_einen_eigenen_knopf():
    at = _app()
    assert any("noch nicht gerechnet" in c.value for c in at.caption)
    at.button(key="exakt_start").click().run()
    assert not at.exception and any(m.label == "g mit sichtbarem Verschleiß" for m in at.metric)
    at.slider(key="w_sigma").set_value(12).run()
    assert any(m.label == "g mit sichtbarem Verschleiß" for m in at.metric)       # hängt nur an Setup und k
    at.select_slider(key="w_k").set_value(3).run()
    assert not any(m.label == "g mit sichtbarem Verschleiß" for m in at.metric)


def test_alter_in_experiment_drei_und_regelauswahl():
    at = _app()
    wahl = at.button_group(key="e3_alter")
    assert list(wahl.value if isinstance(wahl.value, list) else [wahl.value]) == ["roh"]
    for name in ("roh_alter", "roh_plus"):
        at.button_group(key="e3_alter").set_value(name).run()
        assert not at.exception, [str(e) for e in at.exception]
        assert any(C.REGEL_NAMEN[name] in list(d.value["Regel"]) for d in at.dataframe if "Regel" in d.value)
    assert list(at.multiselect(key="e4_regeln").value) == list(C.EXP4_STANDARD)
    at.multiselect(key="e4_regeln").set_value([]).run()
    assert not at.exception and any("mindestens eine Regel" in i.value for i in at.info)
