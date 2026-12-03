"""Einstellungen, Permalink (Begrenzen und Einrasten), Presets und Zufalls-Seed-Knopf.

Die Einstellungen stehen unter ihrem Namen in st.session_state; die Regler selbst heißen „w_<Name>“ und werden unmittelbar vor dem Zeichnen aus der
Einstellung gefüllt. So bleibt der Wert erhalten, auch wenn ein Regler in einem anderen Reiter gar nicht gezeichnet wird."""

import random
from dataclasses import dataclass

import streamlit as st

import wzw_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    wahl: tuple = ()
    schritt: float | None = None


SETTING_SPECS = {
    "reiter": SettingSpec("reiter", str, "messung", wahl=C.REITER),
    "beta": SettingSpec("beta", float, C.DEFAULT_BETA, C.BETA_MIN, C.BETA_MAX, schritt=0.1),
    "kw": SettingSpec("kw", int, C.DEFAULT_KW, C.KW_MIN, C.KW_MAX),
    "abstand": SettingSpec("t", float, C.DEFAULT_ABSTAND, C.ABSTAND_MIN, C.ABSTAND_MAX, schritt=0.05),
    "setup": SettingSpec("setup", str, C.DEFAULT_SETUP, wahl=tuple(C.SETUPS)),
    "k": SettingSpec("k", int, C.DEFAULT_K, wahl=C.K_WERTE),
    "sigma": SettingSpec("sigma", int, C.DEFAULT_SIGMA, C.SIGMA_MIN, C.SIGMA_MAX),
    "seed": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "e5_setup": SettingSpec("e5s", str, C.DEFAULT_E5["setup"], wahl=C.SCHAETZ_SETUPS),
    "e5_sigma": SettingSpec("e5r", int, C.DEFAULT_E5["sigma"], wahl=C.SCHAETZ_SIGMAS),
    "e5_n": SettingSpec("e5n", int, C.DEFAULT_E5["n"], wahl=C.SCHAETZ_N),
    "e5_historie": SettingSpec("e5h", int, C.DEFAULT_E5["historie"], 1, C.SCHAETZ_HISTORIEN),
    "e6_setup": SettingSpec("e6s", str, C.DEFAULT_E6["setup"], wahl=C.FEHL_SETUPS),
    "e6_sigma": SettingSpec("e6r", int, C.DEFAULT_E6["sigma"], wahl=C.FEHL_SIGMAS),
    "e6_fs": SettingSpec("e6f", float, C.DEFAULT_E6["fs"], wahl=C.FEHL_FAKTOREN_SIGMA),
    "e6_fm": SettingSpec("e6m", float, C.DEFAULT_E6["fm"], wahl=C.FEHL_FAKTOREN_ZUWACHS),
    "e6_abst": SettingSpec("e6a", str, C.DEFAULT_E6["abst"], wahl=("modell", "wahr")),
}
PRESET_KEYS = {name: name for name in SETTING_SPECS}


def pruefe(name: str, wert):
    """Einen Wert auf das Erlaubte bringen: Zahlen begrenzen und einrasten; Auswahlwerte, die es nicht gibt, ergeben None."""
    spec = SETTING_SPECS[name]
    try:
        wert = spec.caster(float(wert)) if spec.caster is int else spec.caster(wert)
    except (ValueError, TypeError, OverflowError):
        return None
    if spec.wahl:
        return wert if wert in spec.wahl else None
    if isinstance(wert, float) and wert != wert:      # NaN
        return None
    wert = min(spec.hi, max(spec.lo, wert))
    if spec.schritt:
        wert = round(round(wert / spec.schritt) * spec.schritt, 10)
    return spec.caster(wert)


def init_session_state_defaults():
    for name, spec in SETTING_SPECS.items():
        if name not in st.session_state:
            st.session_state[name] = spec.default


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, begrenzt und eingerastet."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for name, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            wert = pruefe(name, qp[spec.url_param])
            if wert is not None:
                st.session_state[name] = wert
    st.session_state["permalink_loaded"] = True


def sync_query_params():
    """Die Adresszeile spiegelt die Konfiguration."""
    try:
        st.query_params.from_dict({spec.url_param: str(st.session_state[name]) for name, spec in SETTING_SPECS.items()})
    except Exception:
        pass


def _uebernehmen(name: str):
    wert = st.session_state.get(f"w_{name}")
    if wert is not None:                              # ein abgewählter Umschalter behält den alten Wert
        st.session_state[name] = wert


def regler(name: str, element, label: str, *args, **kwargs):
    """Einen Regler (`element` = st.slider, st.selectbox ...) zur Einstellung `name` zeichnen und ihren Wert zurückgeben."""
    st.session_state[f"w_{name}"] = st.session_state[name]
    element(label, *args, key=f"w_{name}", on_change=_uebernehmen, args=(name,), **kwargs)
    return st.session_state[name]


def preset_werte(preset_name: str) -> dict:
    preset = C.PRESETS[preset_name]
    return {name: preset.get(name, spec.default) for name, spec in SETTING_SPECS.items()}


def apply_preset(preset_name: str):
    for name, wert in preset_werte(preset_name).items():
        st.session_state[name] = wert


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None."""
    for preset_name in C.PRESETS:
        if all(st.session_state.get(name, SETTING_SPECS[name].default) == wert for name, wert in preset_werte(preset_name).items()):
            return preset_name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")


def randomize_seed():
    st.session_state["seed"] = random.randint(0, C.SEED_MAX)
