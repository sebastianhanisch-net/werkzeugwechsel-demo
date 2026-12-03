"""Vorgerechnet: Filter mit geschätzten Parametern gegen Regeln aus denselben Daten: data/wzw_schaetzung.json.

    python tools/wzw_make_schaetzung.py            # neu rechnen und schreiben (viele Minuten)
    python tools/wzw_make_schaetzung.py --check    # neu rechnen und mit der Datei vergleichen"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import wzw_constants as C  # noqa: E402
import wzw_schaetzung as E  # noqa: E402

ZIEL = ROOT / "data" / "wzw_schaetzung.json"
TOLERANZ_MEDIAN = 0.03


def rechne(melden: bool = True) -> dict:
    start = time.time()
    zellen = []
    for setup in C.SCHAETZ_SETUPS:
        mu, vm = E.wahre_parameter(setup)
        for sigma in C.SCHAETZ_SIGMAS:
            bezug = E.phi_wahre_parameter(setup, sigma)
            einfach_name, einfach_phi = E.einfach_wahre_parameter(setup, sigma)
            for n in C.SCHAETZ_N:
                historien = []
                for nr in range(1, C.SCHAETZ_HISTORIEN + 1):
                    w = E.werte_historie(setup, sigma, n, nr)
                    historien.append({"mu": round(w["mu"], 5), "vm": round(w["vm"], 5), "sigma": round(w["sigma"], 4),
                                      "phi": {v: round(w["phi"][v], 5) for v in E.VERFAHREN}, "einfach": w["einfach"],
                                      "einfach_phi": {r: round(x, 5) for r, x in w["einfach_phi"].items()}})
                zellen.append({"setup": setup, "sigma": sigma, "n": n, "phi_wahr": round(bezug, 5), "phi_wahr_einfach": round(einfach_phi, 5),
                               "einfach_wahr": einfach_name, "mu": mu, "vm": vm, "historien": historien})
                if melden:
                    med = {v: float(np.median([h["phi"][v] for h in historien])) for v in E.VERFAHREN}
                    print(f"{setup} sigma={sigma} n={n}: wahr {bezug:+.3f} " + " ".join(f"{v} {x:+.3f}" for v, x in med.items())
                          + f"  ({time.time() - start:.0f} s)", flush=True)
    return {"meta": {"k": C.SCHAETZ_K, "historien": C.SCHAETZ_HISTORIEN, "n_abstimm": C.SCHAETZ_N_ABSTIMM, "n_bewert": C.SCHAETZ_N_BEWERT,
                     "seed": C.SCHAETZ_SEED}, "zellen": zellen}


def vergleiche(neu: dict, alt: dict) -> list[str]:
    fehler = []
    for a, b in zip(alt["zellen"], neu["zellen"]):
        for v in E.VERFAHREN:
            ma = float(np.median([h["phi"][v] for h in a["historien"]]))
            mb = float(np.median([h["phi"][v] for h in b["historien"]]))
            if abs(ma - mb) > TOLERANZ_MEDIAN:
                fehler.append(f"{a['setup']} sigma={a['sigma']} n={a['n']} {v}: Median {ma:+.3f} gegen {mb:+.3f}")
    return fehler


def main() -> int:
    neu = rechne()
    if "--check" in sys.argv:
        fehler = vergleiche(neu, json.loads(ZIEL.read_text(encoding="utf-8")))
        print("\n".join(fehler) if fehler else f"{ZIEL.name}: stimmt (Median der Anteile ± {TOLERANZ_MEDIAN})")
        return 1 if fehler else 0
    ZIEL.write_text(json.dumps(neu, separators=(",", ":"), allow_nan=False), encoding="utf-8", newline="\n")
    print(f"geschrieben: {ZIEL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
