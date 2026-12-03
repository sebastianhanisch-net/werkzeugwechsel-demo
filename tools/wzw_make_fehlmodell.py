"""Vorgerechnet: der Filter mit falsch angenommenem Messfehler oder falscher Zuwachsrate: data/wzw_fehlmodell.json.

    python tools/wzw_make_fehlmodell.py            # neu rechnen und schreiben
    python tools/wzw_make_fehlmodell.py --check    # neu rechnen und mit der Datei vergleichen (Anteile ± 0,01)"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import wzw_constants as C  # noqa: E402
import wzw_fehlmodell as FM  # noqa: E402

ZIEL = ROOT / "data" / "wzw_fehlmodell.json"
TOLERANZ = 0.01


def rechne(melden: bool = True) -> dict:
    start = time.time()
    zellen = []
    for setup in C.FEHL_SETUPS:
        for sigma in C.FEHL_SIGMAS:
            for fs in C.FEHL_FAKTOREN_SIGMA:
                for fm in C.FEHL_FAKTOREN_ZUWACHS:
                    z = FM.zelle(setup, sigma, fs, fm)
                    zellen.append({"setup": setup, "sigma": sigma, "fs": fs, "fm": fm,
                                   **{art: {n: (None if not np.isfinite(v) else round(v, 7)) for n, v in z[art].items()} for art in FM.ABSTIMMUNGEN}})
            if melden:
                print(f"{setup} sigma={sigma} fertig ({time.time() - start:.0f} s)", flush=True)
    return {"meta": {"k": C.FEHL_K, "n_abstimm": C.FEHL_N_ABSTIMM, "n_bewert": C.FEHL_N_BEWERT, "seed": C.FEHL_SEED}, "zellen": zellen}


def vergleiche(neu: dict, alt: dict) -> list[str]:
    fehler = []
    for a, b in zip(alt["zellen"], neu["zellen"]):
        for art in FM.ABSTIMMUNGEN:
            if abs(a[art]["phi"] - b[art]["phi"]) > TOLERANZ:
                fehler.append(f"{a['setup']} sigma={a['sigma']} fs={a['fs']} fm={a['fm']} {art}: {a[art]['phi']} gegen {b[art]['phi']}")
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
