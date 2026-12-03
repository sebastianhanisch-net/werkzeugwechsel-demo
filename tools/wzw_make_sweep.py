"""Vorgerechnete Messreihe über die Messfehler-Stufen: data/wzw_sweep.json.

    python tools/wzw_make_sweep.py            # neu rechnen und schreiben (viele Minuten)
    python tools/wzw_make_sweep.py --check    # neu rechnen und mit der Datei vergleichen (Anteile ± 0,01)

Je Setup, Rauschstufe und Haupt-Seed: Schwellen auf eigenen Werkzeugen abgestimmt, auf anderen (anderer Zufalls-Seed) bewertet."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import wzw_constants as C  # noqa: E402
from wzw_messung import bezug, messlauf  # noqa: E402
from wzw_model import lebensdauer, setup_modell, streuung_sdx  # noqa: E402

ZIEL = ROOT / "data" / "wzw_sweep.json"
REGELN = list(C.REGELN) + ["roh_eng", "roh_alter_eng"]
TOLERANZ = 0.01


def _zahl(x):
    """Schwellen können unendlich sein („nie“): in JSON als null."""
    return None if x is None or (isinstance(x, float) and np.isinf(x)) else x


def exakte_werte() -> dict:
    out = {}
    for setup in C.SETUPS:
        mittel, vk = lebensdauer(setup_modell(setup))
        je_k = {}
        for k in C.K_WERTE:
            r = bezug(setup, k)
            je_k[str(k)] = {n: r[n] for n in ("g_nur_bruch", "T_alter", "g_alter", "g_orakel", "ersparnis_orakel", "ersparnis_alter")}
        out[setup] = {"lebensdauer": mittel, "vk": vk, "sdx": streuung_sdx(setup), "k": je_k}
    return out


def zelle(setup: str, sigma: int) -> dict:
    laeufe = [messlauf(setup, sigma, seed, C.SWEEP_N_ABSTIMM, C.SWEEP_N_BEWERT, eng=True) for seed in C.SWEEP_SEEDS]
    out = {}
    for k in C.K_WERTE:
        je = {}
        for regel in REGELN:
            erg = [lauf["je_k"][k]["regeln"][regel] for lauf in laeufe]
            je[regel] = {
                "phi": [round(e["phi"], 6) for e in erg],
                "g": [round(e["g"], 8) for e in erg],
                "schwelle": [_zahl(round(e["schwelle"], 6) if np.isfinite(e["schwelle"]) else e["schwelle"]) for e in erg],
                "kappe": [e["kappe"] for e in erg],
                "g_abstimmung": [round(e["g_abstimmung"], 8) for e in erg],
            }
            if regel.endswith("_plus"):
                je[regel]["c"] = [round(e["c"], 6) for e in erg]
                je[regel]["lam"] = [e["lam"] for e in erg]
        je["g_alter"] = [round(lauf["je_k"][k]["g_alter"], 8) for lauf in laeufe]
        je["g_orakel"] = [round(lauf["je_k"][k]["g_orakel"], 8) for lauf in laeufe]
        out[str(k)] = je
    return out


def rechne(melden: bool = True) -> dict:
    start = time.time()
    zellen = {}
    for setup in C.SETUPS:
        zellen[setup] = {}
        for sigma in C.SWEEP_SIGMAS:
            zellen[setup][str(sigma)] = zelle(setup, sigma)
        if melden:
            print(f"{setup} fertig nach {time.time() - start:.0f} s", flush=True)
    return {
        "meta": {"sigmas": list(C.SWEEP_SIGMAS), "seeds": list(C.SWEEP_SEEDS), "n_abstimm": C.SWEEP_N_ABSTIMM, "n_bewert": C.SWEEP_N_BEWERT,
                 "regeln": REGELN, "plus_gewichte": list(C.PLUS_GEWICHTE), "glatt_faktoren": list(C.GLATT_FAKTOREN), "plus_stufen": C.PLUS_STUFEN},
        "exakt": exakte_werte(),
        "zellen": zellen,
    }


def vergleiche(neu: dict, alt: dict) -> list[str]:
    fehler = []
    for setup, je_sigma in neu["zellen"].items():
        for sigma, je_k in je_sigma.items():
            for k, je in je_k.items():
                for regel in REGELN:
                    a = np.array(alt["zellen"][setup][sigma][k][regel]["phi"])
                    b = np.array(je[regel]["phi"])
                    if np.max(np.abs(a - b)) > TOLERANZ:
                        fehler.append(f"{setup} sigma={sigma} k={k} {regel}: {a} gegen {b}")
    return fehler


def main() -> int:
    neu = rechne()
    if "--check" in sys.argv:
        fehler = vergleiche(neu, json.loads(ZIEL.read_text(encoding="utf-8")))
        print("\n".join(fehler) if fehler else f"{ZIEL.name}: stimmt (Anteile ± {TOLERANZ})")
        return 1 if fehler else 0
    ZIEL.write_text(json.dumps(neu, separators=(",", ":"), allow_nan=False), encoding="utf-8", newline="\n")
    print(f"geschrieben: {ZIEL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
