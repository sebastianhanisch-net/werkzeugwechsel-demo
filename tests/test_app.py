"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# --- zusätzlich: alle Reiter, Auswahlfelder an den Rändern ------------------------------------------------------------------------------


def _auf(reiter: str) -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.query_params["reiter"] = reiter
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_regler_der_anderen_reiter_an_den_raendern():
    for reiter in ("lohnt", "sichtbar", "messung"):
        for art in ("slider", "select_slider", "selectbox", "radio"):
            for key in [w.key for w in getattr(_auf(reiter), art) if w.key]:
                for rand in (0, -1):
                    at = _auf(reiter)
                    w = getattr(at, art)(key=key)
                    if art == "slider":
                        wert = w.min if rand == 0 else w.max
                        w.set_value(int(wert) if isinstance(w.value, int) else wert)
                    else:
                        w.set_value(_wert(key, w.options[rand]))
                    at.run(timeout=TIMEOUT)
                    assert not at.exception, (reiter, key, rand, [str(e) for e in at.exception])


def _wert(key: str, anzeige: str):
    """Auswahlfelder liefern die angezeigten Texte; gesetzt wird der dahinterliegende Wert."""
    import wzw_constants as C

    werte = {
        "w_k": C.K_WERTE, "w_setup": tuple(C.SETUPS), "w_e5_setup": C.SCHAETZ_SETUPS, "w_e5_sigma": C.SCHAETZ_SIGMAS, "w_e5_n": C.SCHAETZ_N,
        "w_e6_setup": C.FEHL_SETUPS, "w_e6_sigma": C.FEHL_SIGMAS, "w_e6_fs": C.FEHL_FAKTOREN_SIGMA, "w_e6_fm": C.FEHL_FAKTOREN_ZUWACHS,
        "w_e6_abst": ("modell", "wahr"),
    }[key]
    anzeigen = {
        "w_setup": lambda v: v, "w_e5_setup": lambda v: v, "w_e6_setup": lambda v: v, "w_e6_abst": lambda v: C.ABSTIMMUNG_NAMEN[v],
        "w_e6_fs": lambda v: f"{v:.2f}".replace(".", ","), "w_e6_fm": lambda v: f"{v:.1f}".replace(".", ","),
    }.get(key, str)
    for v in werte:
        if anzeige == anzeigen(v) or anzeige.startswith(anzeigen(v) + ":"):
            return v
    raise KeyError((key, anzeige))
