"""Parameter aus Daten: der Filter mit geschätzten statt wahren Zahlen, im Vergleich mit Regeln aus denselben Daten.

Datenlage je Historie: n Werkzeuge, jeweils vom neuen Zustand bis zum Bruch gelaufen (nicht durch frühere Wechsel zensiert), je Takt ein verrauschter
Messwert, Bruchtakt bekannt. Vorausgesetzt wird die richtige Modellfamilie (negativ binomiale Zuwächse, Gauß-Fehler, S1 oder S2).

Aus diesen Daten:
  filter            Maximum-Likelihood-Schätzung von (mittlerer Zuwachs, Varianz/Mittel, sigma); Likelihood = Normierungen des Filters, der Bruch zählt als
                    Beobachtung. Die Schwelle auf dem Risiko wird auf SIMULIERTEN Werkzeugen des geschätzten Modells abgestimmt, nie in der wahren Welt.
  <Regel>_modell    jede Regel ohne Verschleißmodell (C.EINFACH), auf denselben simulierten Werkzeugen des geschätzten Modells abgestimmt wie der Filter
  einfach_modell    davon die Regel mit den kleinsten Kosten auf den simulierten Abstimm-Werkzeugen (so müsste man sie ohne Zugang zur Wahrheit wählen)
  alter_empirisch   bestes Ersatzalter aus der empirischen Überlebensfunktion der n Bruchzeiten
  alter_weibull     bestes Ersatzalter zu einer an die n Bruchzeiten angepassten Weibull-Verteilung (diskret: P(tau = t) = S(t-1) - S(t))
  roh_alter         Rohwert mit Alterskappe, direkt auf den n Verläufen abgestimmt
Bewertet wird in der wahren Welt; die beiden Altersregeln exakt, die anderen auf gemeinsamen Werkzeugen."""

import math
from functools import lru_cache

import numpy as np
from scipy import optimize

import wzw_constants as C
import wzw_rules as R
from wzw_filter import filtere
from wzw_messung import bezug
from wzw_model import Modell, bester_altersplan, kosten_alter, nb_modell, nb_pmf, setup_modell, ueberleben
from wzw_rng import unterseed
from wzw_sim import messwerte, zyklen

VERFAHREN = ("filter", "einfach_modell", "roh_plus_modell", "glatt_plus_modell", "roh_alter_modell", "roh_alter", "alter_weibull",
             "alter_empirisch")
VERFAHREN_NAMEN = {
    "filter": "Filter",
    "einfach_modell": "beste einfache Regel (im Modell)",
    "roh_plus_modell": "Rohwert plus Alter (im Modell)",
    "glatt_plus_modell": "Glättung plus Alter (im Modell)",
    "roh_alter_modell": "Rohwert, Alterskappe (im Modell)",
    "roh_alter": "Rohwert, Alterskappe (nur Verläufe)",
    "alter_weibull": "Altersplan (Weibull)",
    "alter_empirisch": "Altersplan (empirisch)",
}
MU_GRENZEN, VM_GRENZEN, SIGMA_GRENZEN = (0.05, 30.0), (1.05, 60.0), (0.05, 500.0)


def parameter_von(theta) -> tuple[float, float, float]:
    """theta = (log mu, log(v/mu - 1), log sigma) -> (mu, v/mu, sigma)."""
    return math.exp(theta[0]), 1.0 + math.exp(theta[1]), math.exp(theta[2])


def geschaetztes_modell(mu: float, vm: float, L: int = C.SCHWELLE_BRUCH) -> Modell:
    """Modell mit Mittel mu und Varianz/Mittel vm > 1 (negativ binomial: r = mu / (vm - 1))."""
    return nb_modell(mu / (vm - 1.0), (mu,), (1.0,), L)


def log_likelihood(Y: np.ndarray, tau: np.ndarray, mu: float, vm: float, sigma: float, L: int = C.SCHWELLE_BRUCH) -> float:
    """Log-Likelihood der Messfolgen und Bruchtakte (Y[i, t - 1] gültig für t < tau[i]): Summe der logarithmierten Normierungen des Filters."""
    pmf = nb_pmf(mu / (vm - 1.0), 1.0 / vm, L)
    abstand = np.arange(L)[None, :] - np.arange(L)[:, None]
    kern = np.where(abstand >= 0, pmf[np.clip(abstand, 0, L - 1)], 0.0)
    bruch = np.clip(1.0 - kern.sum(axis=1), 0.0, 1.0)
    xs = np.arange(L, dtype=np.float64)
    b = np.zeros((len(tau), L))
    b[:, 0] = 1.0
    ll = 0.0
    konstante = math.log(sigma * math.sqrt(2.0 * math.pi))
    for t in range(1, int(tau.max()) + 1):
        gebrochen = tau == t
        if gebrochen.any():
            ll += float(np.log(np.maximum(b[gebrochen] @ bruch, 1e-300)).sum())
        lebend = tau > t
        if not lebend.any():
            continue
        y = Y[lebend, t - 1]
        nah = np.clip(y, 0.0, L - 1.0)
        vor = b[lebend] @ kern
        vor *= np.exp(-0.5 * (((y[:, None] - xs[None, :]) / sigma) ** 2 - (((y - nah) / sigma) ** 2)[:, None]))
        summe = np.maximum(vor.sum(axis=1), 1e-300)
        ll += float(np.log(summe).sum() - 0.5 * (((y - nah) / sigma) ** 2).sum() - konstante * y.size)
        b[lebend] = vor / summe[:, None]
    return ll


def _negativ(theta, Y, tau) -> float:
    mu, vm, sigma = parameter_von(theta)
    if not (MU_GRENZEN[0] < mu < MU_GRENZEN[1] and VM_GRENZEN[0] <= vm < VM_GRENZEN[1] and SIGMA_GRENZEN[0] < sigma < SIGMA_GRENZEN[1]):
        return 1e12
    return -log_likelihood(Y, tau, mu, vm, sigma)


def schaetze(Y: np.ndarray, tau: np.ndarray) -> tuple[float, float, float]:
    """Maximum-Likelihood-Schätzung (Nelder-Mead aus zwei Startwerten für sigma); Y ohne NaN (Einträge ab tau werden nicht gelesen)."""
    mu0 = C.SCHWELLE_BRUCH / max(float(tau.mean()), 1.0)
    best = None
    for sigma0 in (5.0, 20.0):
        start = [math.log(mu0), math.log(2.0), math.log(sigma0)]
        erg = optimize.minimize(_negativ, start, args=(Y, tau), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 400})
        if best is None or erg.fun < best.fun:
            best = erg
    return parameter_von(best.x)


def altersplan_empirisch(tau: np.ndarray, cp: float, cf: float, tmax: int = C.TMAX_DP) -> int | None:
    """Bestes Ersatzalter nach der empirischen Überlebensfunktion der Bruchzeiten (None: nie)."""
    S = np.array([(tau > t).mean() for t in range(tmax + 1)])
    return bester_altersplan(S, cp, cf)[0]


def weibull_anpassung(tau: np.ndarray) -> tuple[float, float]:
    """Maximum-Likelihood (eta, beta) einer diskret beobachteten Weibull-Verteilung: P(tau = t) = S(t - 1) - S(t), beta auf [0,2; 50] begrenzt."""
    t = tau.astype(np.float64)

    def neg(theta):
        eta, beta = math.exp(theta[0]), math.exp(theta[1])
        if not (0.2 <= beta <= 50.0 and 0.1 <= eta <= 1000.0):
            return 1e12
        p = np.exp(-(((t - 1.0) / eta) ** beta)) - np.exp(-((t / eta) ** beta))
        return -float(np.log(np.maximum(p, 1e-300)).sum())

    erg = optimize.minimize(neg, [math.log(float(t.mean())), math.log(3.0)], method="Nelder-Mead",
                            options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000})
    return math.exp(erg.x[0]), math.exp(erg.x[1])


def altersplan_weibull(tau: np.ndarray, cp: float, cf: float, tmax: int = C.TMAX_DP) -> int | None:
    eta, beta = weibull_anpassung(tau)
    S = np.exp(-((np.arange(tmax + 1) / eta) ** beta))
    return bester_altersplan(S, cp, cf)[0]


def _marke(setup: str) -> int:
    return list(C.SETUPS).index(setup)


@lru_cache(maxsize=4)
def bewertungswelt(setup: str, n_bewert: int = C.SCHAETZ_N_BEWERT) -> dict:
    """Gemeinsame Werkzeuge der wahren Welt für alle Historien eines Setups."""
    return zyklen(setup_modell(setup), n_bewert, unterseed(C.SCHAETZ_SEED, _marke(setup), 999))


def historie(setup: str, sigma: float, n: int, nr: int) -> tuple[np.ndarray, np.ndarray]:
    """Historie Nr. nr (ab 1): n Werkzeuge bis zum Bruch mit Messwerten. Liefert (Y mit NaN ab dem Bruch, tau)."""
    welt = zyklen(setup_modell(setup), n, unterseed(C.SCHAETZ_SEED, _marke(setup), int(sigma), n, nr))
    return messwerte(welt, sigma), welt["tau"]


def _phi_sim(setup: str, welt: dict, geplant: np.ndarray, takte: np.ndarray) -> float:
    cf = C.SCHAETZ_K * C.CP
    ref = bezug(setup, C.SCHAETZ_K)
    g_alter = R.kosten_je_takt(*R.altersplan_anwenden(welt["tau"], ref["T_alter"]), C.CP, cf)
    g_orakel = R.kosten_je_takt(*R.orakel_anwenden(welt, ref["orakel"]["rep"]), C.CP, cf)
    return R.anteil_phi(R.kosten_je_takt(geplant, takte, C.CP, cf), g_alter, g_orakel)


def phi_alter_exakt(setup: str, T: int | None) -> float:
    """phi eines Ersatzalters T in der wahren Welt (exakt, höchstens 0)."""
    cf = C.SCHAETZ_K * C.CP
    ref = bezug(setup, C.SCHAETZ_K)
    g = ref["g_nur_bruch"] if T is None else float(kosten_alter(ueberleben(setup_modell(setup)), C.CP, cf)[T - 1])
    return R.anteil_phi(g, ref["g_alter"], ref["g_orakel"])


def filter_im_modell(setup: str, sigma: float, modell: Modell, sigma_modell: float, welt: dict, n_abstimm: int = C.SCHAETZ_N_ABSTIMM) -> float:
    """Schwelle auf Werkzeugen des angenommenen Modells abstimmen, dann in der wahren Welt (sigma wahr) anwenden; phi."""
    cf = C.SCHAETZ_K * C.CP
    simwelt = zyklen(modell, n_abstimm, unterseed(C.SCHAETZ_SEED, 555))
    f = filtere(modell, simwelt, sigma_modell)
    gitter = R.schwellen_gitter("risiko", sigma_modell)
    schwelle, _, _ = R.beste_regel(R.zaehle(f["risiko"], simwelt["tau"], gitter), C.CP, cf, False)
    f_wahr = filtere(modell, welt, sigma, sigma_angenommen=sigma_modell)
    return _phi_sim(setup, welt, *R.wende_an(f_wahr["risiko"], welt["tau"], schwelle, None))


def einfache_im_modell(setup: str, sigma: float, modell: Modell, sigma_modell: float, welt: dict, n_abstimm: int = C.SCHAETZ_N_ABSTIMM) -> dict:
    """Die Regeln ohne Verschleißmodell genauso abgestimmt wie der Filter: auf denselben Werkzeugen des angenommenen Modells (mit dessen
    Messfehler), dann auf die Messwerte der wahren Welt angewandt. Liefert {"phi": {Regel: phi}, "beste": Name der Regel mit den kleinsten
    Kosten auf den simulierten Werkzeugen}."""
    kosten = {C.SCHAETZ_K: (C.CP, C.SCHAETZ_K * C.CP)}
    simwelt = zyklen(modell, n_abstimm, unterseed(C.SCHAETZ_SEED, 555))
    merk_sim = R.einfache_merkmale(messwerte(simwelt, sigma_modell))
    wahl = R.stimme_einfache_ab(merk_sim, simwelt["tau"], sigma_modell, kosten, L=modell.L)[C.SCHAETZ_K]
    merk_welt = R.einfache_merkmale(messwerte(welt, sigma))
    phi = {}
    for regel in C.EINFACH:
        w = wahl[regel]
        matrix = R.merkmal_der_regel(merk_welt, w, R.MERKMAL_VON[regel][0])
        phi[regel] = _phi_sim(setup, welt, *R.wende_an(matrix, welt["tau"], w["schwelle"], w["kappe"]))
    return {"phi": phi, "beste": min(C.EINFACH, key=lambda r: wahl[r]["g"])}


def werte_historie(setup: str, sigma: float, n: int, nr: int, n_bewert: int = C.SCHAETZ_N_BEWERT) -> dict:
    """Alle Verfahren aus einer Historie: Schätzwerte und phi in der wahren Welt."""
    cf = C.SCHAETZ_K * C.CP
    welt = bewertungswelt(setup, n_bewert)
    Y, tau = historie(setup, sigma, n, nr)
    mu, vm, s_hat = schaetze(np.nan_to_num(Y), tau)
    modell = geschaetztes_modell(mu, vm)
    phi = {"filter": filter_im_modell(setup, sigma, modell, s_hat, welt)}
    einfach = einfache_im_modell(setup, sigma, modell, s_hat, welt)
    phi["einfach_modell"] = einfach["phi"][einfach["beste"]]
    for regel in ("roh_plus", "glatt_plus", "roh_alter"):
        phi[f"{regel}_modell"] = einfach["phi"][regel]
    phi["alter_empirisch"] = phi_alter_exakt(setup, altersplan_empirisch(tau, C.CP, cf))
    phi["alter_weibull"] = phi_alter_exakt(setup, altersplan_weibull(tau, C.CP, cf))
    gitter = R.schwellen_gitter("wert", s_hat)
    schwelle, kappe, _ = R.beste_regel(R.zaehle(Y, tau, gitter), C.CP, cf, True)
    y_welt = messwerte(welt, sigma)
    phi["roh_alter"] = _phi_sim(setup, welt, *R.wende_an(y_welt, welt["tau"], schwelle, kappe))
    return {"mu": mu, "vm": vm, "sigma": s_hat, "phi": phi, "einfach": einfach["beste"], "einfach_phi": einfach["phi"]}


def wahre_parameter(setup: str) -> tuple[float, float]:
    s = C.SETUPS[setup]
    return s["mittel"][0], 1.0 + s["mittel"][0] / s["r"]


def phi_wahre_parameter(setup: str, sigma: float, n_bewert: int = C.SCHAETZ_N_BEWERT) -> float:
    """Bezug: derselbe Ablauf mit den wahren Parametern."""
    return filter_im_modell(setup, sigma, setup_modell(setup), sigma, bewertungswelt(setup, n_bewert))


def einfach_wahre_parameter(setup: str, sigma: float, n_bewert: int = C.SCHAETZ_N_BEWERT) -> tuple[str, float]:
    """Bezug für die einfachen Regeln: (gewählte Regel, phi) mit den wahren Parametern, derselbe Ablauf wie beim Filter."""
    e = einfache_im_modell(setup, sigma, setup_modell(setup), sigma, bewertungswelt(setup, n_bewert))
    return e["beste"], e["phi"][e["beste"]]
