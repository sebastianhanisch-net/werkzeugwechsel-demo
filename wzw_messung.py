"""Ein Messlauf: Regeln auf einem Satz Werkzeuge abstimmen und auf einem anderen (anderer Zufalls-Seed) bewerten.

Der Filter kennt hier Modell und Messfehler (sigma). Abweichungen davon (falsches Modell, geschätzte Parameter) stehen in wzw_fehlmodell.py
und wzw_schaetzung.py."""

from functools import lru_cache

import numpy as np

import wzw_constants as C
import wzw_rules as R
from wzw_filter import ein_werkzeug, filtere
from wzw_model import referenz, setup_modell
from wzw_sim import abstimm_und_bewert_welt, messfehler, messwerte


@lru_cache(maxsize=64)
def bezug(setup: str, k: float) -> dict:
    """Exakte Bezugswerte (nur Bruch, Altersplan, Orakel), je Setup und k einmal gerechnet."""
    return referenz(setup, k)


def _welt_mit_merkmalen(modell, welt, sigma, eps) -> tuple[dict, int]:
    y = messwerte(welt, sigma, eps)
    f = filtere(modell, welt, sigma, y=y)
    return R.merkmale(y, f), f["unterlauf"]


def messlauf(setup: str, sigma: float, seed: int, n_abstimm: int = C.N_ABSTIMM, n_bewert: int = C.N_BEWERT, ks=C.K_WERTE, eng: bool = False) -> dict:
    """Alle Regeln aus `C.REGELN` für ein Setup, eine Rauschstufe und einen Zufalls-Seed, für alle Kostenverhältnisse in `ks`.

    Mit `eng` zusätzlich die beiden Rohwert-Regeln auf einem Schwellengitter, das knapp über der Bruchgrenze endet (zum Vergleich, wie viel
    ein zu kurzer Suchraum ausmacht)."""
    modell = setup_modell(setup)
    ab, bew = abstimm_und_bewert_welt(modell, seed, n_abstimm, n_bewert)
    merk_ab, u1 = _welt_mit_merkmalen(modell, ab, sigma, messfehler(ab))
    merk_bew, u2 = _welt_mit_merkmalen(modell, bew, sigma, messfehler(bew))
    kosten = {k: (C.CP, k * C.CP) for k in ks}
    wahlen = R.stimme_einfache_ab(merk_ab, ab["tau"], sigma, kosten, L=modell.L)
    for name in ("filter_mittel", "filter_risiko"):
        z = R.zaehle(merk_ab[name], ab["tau"], R.schwellen_gitter(R.GITTER_ART[name], sigma, modell.L))
        for k, (cp, cf) in kosten.items():
            schwelle, kappe, g = R.beste_regel(z, cp, cf, False)
            wahlen[k][name] = {"schwelle": schwelle, "kappe": kappe, "c": None, "lam": None, "g": g}
    regelliste = list(C.REGELN)
    if eng:
        z = R.zaehle(merk_ab["roh"], ab["tau"], R.enges_gitter(modell.L))
        for k, (cp, cf) in kosten.items():
            for regel, mit_kappe in (("roh_eng", False), ("roh_alter_eng", True)):
                schwelle, kappe, g = R.beste_regel(z, cp, cf, mit_kappe)
                wahlen[k][regel] = {"schwelle": schwelle, "kappe": kappe, "c": None, "lam": None, "g": g}
        regelliste += ["roh_eng", "roh_alter_eng"]
    matrizen: dict = {}

    def matrix(regel: str, wahl: dict) -> np.ndarray:
        name = "roh" if regel.endswith("_eng") else R.MERKMAL_VON[regel][0]
        schluessel = (name, wahl["lam"], wahl["c"])
        if schluessel not in matrizen:
            matrizen[schluessel] = R.merkmal_der_regel(merk_bew, wahl, name)
        return matrizen[schluessel]

    je_k = {}
    for k in ks:
        cp, cf = C.CP, k * C.CP
        ref = bezug(setup, k)
        g_alter = R.kosten_je_takt(*R.altersplan_anwenden(bew["tau"], ref["T_alter"]), cp, cf)
        g_orakel = R.kosten_je_takt(*R.orakel_anwenden(bew, ref["orakel"]["rep"]), cp, cf)
        regeln = {}
        for regel in regelliste:
            wahl = wahlen[k][regel]
            geplant, takte = R.wende_an(matrix(regel, wahl), bew["tau"], wahl["schwelle"], wahl["kappe"])
            g = R.kosten_je_takt(geplant, takte, cp, cf)
            regeln[regel] = {
                "schwelle": wahl["schwelle"], "kappe": wahl["kappe"], "c": wahl["c"], "lam": wahl["lam"], "g": g, "g_abstimmung": wahl["g"],
                "phi": R.anteil_phi(g, g_alter, g_orakel), "anteil_bruch": float((~geplant).mean()), "takte": float(takte.mean()),
            }
        je_k[k] = {"g_alter": g_alter, "g_orakel": g_orakel, "T_alter": ref["T_alter"], "regeln": regeln}
    return {"setup": setup, "sigma": sigma, "seed": seed, "n_abstimm": n_abstimm, "n_bewert": n_bewert, "unterlauf": u1 + u2,
            "je_k": je_k, "bewertung": bew, "y": merk_bew["roh"]}


def _beispiel_index(welt: dict, y: np.ndarray, schwelle: float, kappe, art: str) -> int:
    """Erstes Werkzeug der Bewertung, das die Regel auf dem Rohwert zu früh wechselt (Verschleiß < L/2) bzw. brechen lässt; sonst Nr. 0."""
    n = min(2000, len(welt["tau"]))
    geplant, takte = R.wende_an(y[:n], welt["tau"][:n], schwelle, kappe)
    if art == "zu_frueh":
        verschleiss = welt["X"][np.arange(n), np.minimum(takte, welt["X"].shape[1]) - 1]
        kandidaten = np.flatnonzero(geplant & (verschleiss < C.SCHWELLE_BRUCH / 2))
    else:
        kandidaten = np.flatnonzero(~geplant)
    return int(kandidaten[0]) if kandidaten.size else (0 if art == "zu_frueh" else 1)


def beispiele(lauf: dict, k: int, regel: str = "roh") -> list[dict]:
    """Zwei Werkzeuge der Bewertung mit Messpunkten: eines, das die Regel (eine der Rohwert-Regeln) zu früh wechselt, und eines, das sie brechen
    lässt. Gezeigt werden die rohen Messpunkte; die Regel entscheidet bei „plus Alter“ auf Messwert + c * Takt."""
    welt, y = lauf["bewertung"], lauf["y"]
    wahl = lauf["je_k"][k]["regeln"][regel]
    merkmal = y if wahl["c"] is None else R.mit_alter(y, wahl["c"])
    out = []
    for art in ("zu_frueh", "zu_spaet"):
        i = _beispiel_index(welt, merkmal, wahl["schwelle"], wahl["kappe"], art)
        tau = int(welt["tau"][i])
        n_takte = min(tau, welt["X"].shape[1])
        geplant, takte = R.wende_an(merkmal[i : i + 1], welt["tau"][i : i + 1], wahl["schwelle"], wahl["kappe"])
        alter = lauf["je_k"][k]["T_alter"]
        out.append({
            "art": art, "index": i, "tau": tau, "x": welt["X"][i, :n_takte].astype(float), "y": y[i, : tau - 1].copy(),
            "wechsel_regel": int(takte[0]) if geplant[0] else None,
            "wechsel_alter": alter if alter is not None and alter < tau else None,
        })
    return out


def posterior_beispiel(lauf: dict, k: int) -> dict:
    """Posterior eines Werkzeugs Takt für Takt mit der Filter-Risiko-Schwelle (erstes Werkzeug der Bewertung, das mindestens 12 Takte lebt)."""
    welt, y = lauf["bewertung"], lauf["y"]
    tau = welt["tau"]
    kandidaten = np.flatnonzero(tau >= 12)
    i = int(kandidaten[0]) if kandidaten.size else int(np.argmax(tau))
    werte = y[i, : tau[i] - 1]
    modell = setup_modell(lauf["setup"])
    p = ein_werkzeug(modell, werte, lauf["sigma"])
    schwelle = lauf["je_k"][k]["regeln"]["filter_risiko"]["schwelle"]
    ueber = np.flatnonzero(p["risiko"] >= schwelle)
    return {
        "index": i, "tau": int(tau[i]), "x": welt["X"][i, : len(werte)].astype(float), "y": werte.copy(), "p": p["p"], "mittel": p["mittel"],
        "risiko": p["risiko"], "schwelle": schwelle, "wechsel": int(ueber[0]) + 1 if ueber.size else None,
    }
