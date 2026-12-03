"""Vorgerechnete Messreihen aus data/ lesen und daraus zählen (erzeugt von tools/wzw_make_*.py)."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import wzw_constants as C

ORDNER = Path(__file__).resolve().parent / "data"


@lru_cache(maxsize=4)
def lade(name: str) -> dict:
    """data/wzw_<name>.json (name: sweep, schaetzung, fehlmodell)."""
    return json.loads((ORDNER / f"wzw_{name}.json").read_text(encoding="utf-8"))


def phi_mittel(setup: str, sigma: int, k: int, regel: str) -> float:
    """Mittel von phi über die Haupt-Seeds der Messreihe."""
    return float(np.mean(lade("sweep")["zellen"][setup][str(sigma)][str(k)][regel]["phi"]))


def phi_seeds(setup: str, sigma: int, k: int, regel: str) -> list:
    return list(lade("sweep")["zellen"][setup][str(sigma)][str(k)][regel]["phi"])


def zellen(setups=tuple(C.SETUPS), sigmas=C.ZELL_SIGMAS, ks=C.K_WERTE):
    """Alle Zellen (Setup, sigma, k)."""
    return [(s, sg, k) for s in setups for sg in sigmas for k in ks]


def sd_verhaeltnis(setup: str, sigma: float) -> float | None:
    sdx = lade("sweep")["exakt"][setup]["sdx"]
    return None if sdx is None else sigma / sdx


def zaehle_unter_null(regel: str, setups=tuple(C.SETUPS)) -> tuple[int, int, float]:
    """(Zellen mit Mittel phi < 0, Zellen gesamt, kleinstes Zellmittel) über die neun Rauschstufen."""
    werte = [phi_mittel(s, sg, k, regel) for s, sg, k in zellen(setups)]
    return sum(w < 0 for w in werte), len(werte), min(werte)


def nullpunkt(setup: str, k: int, regel: str, seed_index: int) -> float | None:
    """Erste Rauschstufe, an der phi das Vorzeichen von + nach - wechselt (linear zwischen den Gitterstufen), je Haupt-Seed."""
    sigmas = lade("sweep")["meta"]["sigmas"]
    werte = [phi_seeds(setup, sg, k, regel)[seed_index] for sg in sigmas]
    for i in range(len(sigmas) - 1):
        if werte[i] > 0 >= werte[i + 1]:
            return sigmas[i] + werte[i] / (werte[i] - werte[i + 1]) * (sigmas[i + 1] - sigmas[i])
    return None


def nullpunkte(regel: str = "roh", setups=C.HOMOGEN) -> dict:
    """(Setup, k) -> (kleinster, größter) Nullpunkt über die Haupt-Seeds, None falls kein Vorzeichenwechsel."""
    n_seeds = len(lade("sweep")["meta"]["seeds"])
    out = {}
    for s in setups:
        for k in C.K_WERTE:
            werte = [nullpunkt(s, k, regel, i) for i in range(n_seeds)]
            out[(s, k)] = None if any(w is None for w in werte) else (min(werte), max(werte))
    return out


def nullpunkt_spanne_sd(regel: str = "roh") -> tuple[float, float]:
    """Spanne der Nullpunkte in sd(X) über die homogenen Setups, alle k und Haupt-Seeds."""
    werte = []
    for (s, _), spanne in nullpunkte(regel).items():
        sdx = lade("sweep")["exakt"][s]["sdx"]
        if spanne is not None:
            werte += [spanne[0] / sdx, spanne[1] / sdx]
    return min(werte), max(werte)


BAENDER = (("0", 0.0, 0.0), ("bis 0,65", 0.0, 0.65), ("0,65 bis 1,1", 0.65, 1.1), ("1,1 bis 1,7", 1.1, 1.7), ("1,7 bis 2,1", 1.7, 2.1),
           ("über 2,1", 2.1, 1e9))


def band_von(verhaeltnis: float) -> str:
    if verhaeltnis <= 0:
        return "0"
    for name, unten, oben in BAENDER[1:]:
        if unten < verhaeltnis <= oben:
            return name
    return BAENDER[-1][0]


def baender_tabelle() -> list[dict]:
    """Je Rauschband (homogene Setups, neun Rauschstufen): Zahl der Zellen und Spanne der Zellmittel für Rohwert, Rohwert mit Alterskappe, beste
    einfache Regel, Filter und Filter minus beste einfache Regel."""
    je_band: dict = {}
    for s, sg, k in zellen(C.HOMOGEN):
        je_band.setdefault(band_von(sd_verhaeltnis(s, sg)), []).append((s, sg, k))
    out = []
    for name, _, _ in BAENDER:
        liste = je_band.get(name, [])
        if not liste:
            continue
        werte = {r: np.array([phi_mittel(s, sg, k, r) for s, sg, k in liste]) for r in ("roh", "roh_alter", "filter_risiko")}
        werte["einfach"] = np.array([beste_einfache(*z)[1] for z in liste])
        werte["vorsprung"] = np.array([vorsprung(*z) for z in liste])
        out.append({"band": name, "zellen": len(liste), **{r: (float(v.min()), float(v.max())) for r, v in werte.items()}})
    return out


def max_regel_ab(regel: str, grenze: float) -> float:
    """Größtes Zellmittel einer Regel in den homogenen Setups bei sigma/sd(X) > grenze, über ALLE vorgerechneten Rauschstufen."""
    sigmas = lade("sweep")["meta"]["sigmas"]
    werte = [phi_mittel(s, sg, k, regel) for s, sg, k in zellen(C.HOMOGEN, sigmas) if sd_verhaeltnis(s, sg) > grenze]
    return max(werte)


def beste_einfache(setup: str, sigma: int, k: int) -> tuple[str, float]:
    """(Regel, Mittel von phi) der besten Regel ohne Verschleißmodell dieser Zelle: im Nachhinein auf den Bewertungswerten gewählt, also eher
    zugunsten der einfachen Regeln."""
    werte = {r: phi_mittel(setup, sigma, k, r) for r in C.EINFACH}
    name = max(werte, key=werte.get)
    return name, werte[name]


def vorsprung(setup: str, sigma: int, k: int) -> float:
    """Filter-Risiko minus beste einfache Regel (Mittel von phi)."""
    return phi_mittel(setup, sigma, k, C.HAUPTREGEL) - beste_einfache(setup, sigma, k)[1]


def vorsprung_kennzahlen(setups=tuple(C.SETUPS), sigmas=C.ZELL_SIGMAS, grenze: float = 0.02) -> dict:
    """Zahl der Zellen, kleinster, mittlerer (Median) und größter Vorsprung des Filters, Zahl der Zellen mit Vorsprung über `grenze` bzw. unter 0."""
    werte = np.array([vorsprung(*z) for z in zellen(setups, sigmas)])
    return {"zellen": len(werte), "min": float(werte.min()), "median": float(np.median(werte)), "max": float(werte.max()),
            "ueber": int((werte > grenze).sum()), "hoechstens_gleich": int((werte <= C.GLEICHSTAND_PHI).sum()),
            "unter_null": int((werte < 0).sum())}


def kostenaufpreis(setup: str, sigma: int, k: int) -> float:
    """Um wie viel teurer je Takt die beste einfache Regel gegenüber dem Filter ist (Mittel über die Seeds der Kosten je Takt)."""
    z = lade("sweep")["zellen"][setup][str(sigma)][str(k)]
    name = beste_einfache(setup, sigma, k)[0]
    return float(np.mean(z[name]["g"]) / np.mean(z[C.HAUPTREGEL]["g"]) - 1.0)


def schaetz_zelle(setup: str, sigma: int, n: int) -> dict:
    for z in lade("schaetzung")["zellen"]:
        if z["setup"] == setup and z["sigma"] == sigma and z["n"] == n:
            return z
    raise KeyError((setup, sigma, n))


def schaetz_kennzahlen(setup: str, sigma: int, n: int) -> dict:
    """Je Verfahren: Median von phi, Zahl der Historien unter dem Altersplan (phi < -0,005); dazu, in wie vielen Historien der Filter besser ist
    (größeres phi), und Median der Differenz Filter minus Verfahren je Historie."""
    z = schaetz_zelle(setup, sigma, n)
    verfahren = list(z["historien"][0]["phi"])
    werte = {v: np.array([h["phi"][v] for h in z["historien"]]) for v in verfahren}
    return {
        "phi_wahr": z["phi_wahr"], "phi_wahr_einfach": z["phi_wahr_einfach"], "historien": len(z["historien"]),
        "median": {v: float(np.median(w)) for v, w in werte.items()},
        "unter_alter": {v: int((w < -C.GLEICHSTAND_PHI).sum()) for v, w in werte.items()},
        "filter_besser": {v: int((werte["filter"] > w).sum()) for v, w in werte.items() if v != "filter"},
        "median_vorsprung": {v: float(np.median(werte["filter"] - w)) for v, w in werte.items() if v != "filter"},
    }


def fehl_zelle(setup: str, sigma: int, fs: float, fm: float) -> dict:
    for z in lade("fehlmodell")["zellen"]:
        if z["setup"] == setup and z["sigma"] == sigma and abs(z["fs"] - fs) < 1e-12 and abs(z["fm"] - fm) < 1e-12:
            return z
    raise KeyError((setup, sigma, fs, fm))
