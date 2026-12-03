"""Falsch angenommenes Modell: der Filter rechnet mit einem falschen Messfehler oder einer falschen Zuwachsrate.

Das angenommene Modell hat dasselbe r wie das wahre, aber den mittleren Zuwachs mal `fm` und den Messfehler mal `fs`.
Zwei Arten, die Schwelle auf dem Filter-Risiko abzustimmen:
  "modell"  auf Werkzeugen des angenommenen Modells (so müsste man ohne Zugang zur wahren Welt arbeiten)
  "wahr"    auf Werkzeugen der wahren Welt, an den wahren Kosten (nur zum Vergleich; setzt viele beobachtete Brüche und Wechsel voraus)
Bewertet wird immer auf eigenen Werkzeugen der wahren Welt. k = 10 (Bruch = 10 geplante Wechsel)."""

from functools import lru_cache

import wzw_constants as C
import wzw_rules as R
from wzw_filter import filtere
from wzw_messung import bezug
from wzw_model import nb_modell, setup_modell
from wzw_rng import unterseed
from wzw_sim import zyklen

ABSTIMMUNGEN = ("modell", "wahr")


@lru_cache(maxsize=8)
def welten(setup: str, n_abstimm: int, n_bewert: int) -> tuple[dict, dict]:
    marke = list(C.SETUPS).index(setup)
    modell = setup_modell(setup)
    return (zyklen(modell, n_abstimm, unterseed(C.FEHL_SEED, marke, 1)), zyklen(modell, n_bewert, unterseed(C.FEHL_SEED, marke, 2)))


def angenommenes_modell(setup: str, fm: float):
    s = C.SETUPS[setup]
    return nb_modell(s["r"], (s["mittel"][0] * fm,), (1.0,))


def zelle(setup: str, sigma: float, fs: float, fm: float, n_abstimm: int = C.FEHL_N_ABSTIMM, n_bewert: int = C.FEHL_N_BEWERT) -> dict:
    """phi und Schwelle für beide Abstimmungen."""
    cf = C.FEHL_K * C.CP
    ref = bezug(setup, C.FEHL_K)
    wahr_ab, wahr_bew = welten(setup, n_abstimm, n_bewert)
    modell = angenommenes_modell(setup, fm)
    s_ang = sigma * fs
    gitter = R.schwellen_gitter("risiko", s_ang)
    modellwelt = zyklen(modell, n_abstimm, unterseed(C.FEHL_SEED, list(C.SETUPS).index(setup), 3))
    abstimm = {
        "modell": (modellwelt, filtere(modell, modellwelt, s_ang)),
        "wahr": (wahr_ab, filtere(modell, wahr_ab, sigma, sigma_angenommen=s_ang)),
    }
    f_bew = filtere(modell, wahr_bew, sigma, sigma_angenommen=s_ang)
    g_alter = R.kosten_je_takt(*R.altersplan_anwenden(wahr_bew["tau"], ref["T_alter"]), C.CP, cf)
    g_orakel = R.kosten_je_takt(*R.orakel_anwenden(wahr_bew, ref["orakel"]["rep"]), C.CP, cf)
    out = {}
    for art, (welt, f) in abstimm.items():
        schwelle, _, _ = R.beste_regel(R.zaehle(f["risiko"], welt["tau"], gitter), C.CP, cf, False)
        g = R.kosten_je_takt(*R.wende_an(f_bew["risiko"], wahr_bew["tau"], schwelle, None), C.CP, cf)
        out[art] = {"phi": R.anteil_phi(g, g_alter, g_orakel), "schwelle": schwelle, "g": g, "g_alter": g_alter, "g_orakel": g_orakel}
    return out
