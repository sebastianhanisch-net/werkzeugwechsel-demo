"""Verschleißmodell: ganzzahlige Zuwächse, Bruchschwelle, Überlebensfunktion, Altersersatz und das Orakel (Verschleiß sichtbar).

Der Zustand nach t Takten ist (t, x) mit dem Verschleiß x < L. Bei mehreren Klassen (verdeckt) steckt alles, was (t, x) über die Klasse sagt, in der
bedingten Klassenverteilung; die Klasse selbst sieht niemand. Eine Regel entscheidet nach jedem Takt, den das Werkzeug überlebt hat.
Kostenmaß: Kosten je Takt = erwartete Kosten je Werkzeug / erwartete Takte je Werkzeug (Erneuerungs-Belohnungs-Satz)."""

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

import wzw_constants as C

GLEICHSTAND = 1e-12            # bei |Weiter - Wechsel| darunter wird gewechselt


def nb_pmf(r: float, p: float, n: int) -> np.ndarray:
    """Negativ binomial: P(Zuwachs = d), d = 0 ... n - 1 (Zahl der Fehlschläge vor dem r-ten Erfolg, Erfolgswahrscheinlichkeit p)."""
    out = np.empty(n)
    out[0] = math.exp(r * math.log(p))
    for d in range(1, n):
        out[d] = out[d - 1] * (d - 1 + r) / d * (1.0 - p)
    return out


@dataclass(frozen=True, eq=False)
class Modell:
    """`pmfs[z][d]` = P(Zuwachs d) für d < L der Klasse z; was bis 1 fehlt, ist ein Zuwachs >= L (sicherer Bruch)."""

    L: int
    pmfs: tuple
    gewichte: tuple

    @cached_property
    def Z(self) -> int:
        return len(self.pmfs)

    @cached_property
    def kerne(self) -> list:
        """kerne[z][x, x'] = P(Verschleiß x' im nächsten Takt und kein Bruch | Verschleiß x, Klasse z)."""
        out = []
        for pmf in self.pmfs:
            m = np.zeros((self.L, self.L))
            for x in range(self.L):
                m[x, x:] = pmf[: self.L - x]
            out.append(m)
        return out

    @cached_property
    def bruch(self) -> list:
        """bruch[z][x] = P(Bruch im nächsten Takt | Verschleiß x, Klasse z)."""
        return [np.clip(1.0 - k.sum(axis=1), 0.0, 1.0) for k in self.kerne]


def nb_modell(r: float, mittel, gewichte, L: int = C.SCHWELLE_BRUCH) -> Modell:
    """Modell mit negativ binomialen Zuwächsen: je Klasse der mittlere Zuwachs, gemeinsames r (Varianz/Mittel = 1 + Mittel/r)."""
    pmfs = tuple(nb_pmf(r, r / (r + m), L) for m in mittel)
    summe = float(sum(gewichte))
    return Modell(L, pmfs, tuple(float(g) / summe for g in gewichte))


def setup_modell(setup: str) -> Modell:
    s = C.SETUPS[setup]
    return nb_modell(s["r"], s["mittel"], s["gewichte"])


def dichte_von_dict(zuwaechse: dict, L: int) -> np.ndarray:
    """Zuwachsverteilung aus {Zuwachs: Wahrscheinlichkeit} (Zuwächse >= L zählen als Bruch)."""
    pmf = np.zeros(L)
    for d, p in zuwaechse.items():
        if d < L:
            pmf[d] += float(p)
    return pmf


# --- Lebensdauer ---------------------------------------------------------------------------------------------------------------------------


def zustandsdichte(modell: Modell, tmax: int) -> np.ndarray:
    """f[t, z, x] = P(Klasse z, Werkzeug lebt nach t Takten, Verschleiß x), t = 0 ... tmax (Faltung der Zuwächse)."""
    f = np.zeros((tmax + 1, modell.Z, modell.L))
    for z in range(modell.Z):
        f[0, z, 0] = modell.gewichte[z]
        for t in range(1, tmax + 1):
            f[t, z] = f[t - 1, z] @ modell.kerne[z]
    return f


def ueberleben(modell: Modell, tmax: int = C.TMAX_DP) -> np.ndarray:
    """S[t] = P(das Werkzeug überlebt t Takte)."""
    return zustandsdichte(modell, tmax).sum(axis=(1, 2))


def lebensdauer(modell: Modell, tmax: int = C.TMAX_DP) -> tuple[float, float]:
    """(mittlere Lebensdauer in Takten, Variationskoeffizient der Lebensdauer)."""
    S = ueberleben(modell, tmax)
    p = S[:-1] - S[1:]
    t = np.arange(1, tmax + 1)
    mittel = float((t * p).sum() + (tmax + 1) * S[-1])
    varianz = float(((t - mittel) ** 2 * p).sum())
    return mittel, math.sqrt(varianz) / mittel


def streuung_sdx(setup: str) -> float | None:
    """sd(X) = Wurzel(mittlere Lebensdauer × Varianz eines Zuwachses); nur für die homogenen Setups definiert (S4: None)."""
    if setup not in C.HOMOGEN:
        return None
    s = C.SETUPS[setup]
    m, r = s["mittel"][0], s["r"]
    return math.sqrt(lebensdauer(setup_modell(setup))[0] * (m + m * m / r))


# --- Altersersatz --------------------------------------------------------------------------------------------------------------------------


def kosten_nur_bruch(S: np.ndarray, cf: float) -> float:
    """Kosten je Takt, wenn nie vorbeugend gewechselt wird: cf / mittlere Lebensdauer."""
    return float(cf / S.sum())


def kosten_alter(S: np.ndarray, cp: float, cf: float) -> np.ndarray:
    """g[T - 1] = Kosten je Takt des Altersersatzes mit Alter T = 1, 2, ..."""
    kosten = cp * S[1:] + cf * (1.0 - S[1:])
    takte = np.cumsum(S[:-1])
    return kosten / takte


def bester_altersplan(S: np.ndarray, cp: float, cf: float) -> tuple[int | None, float]:
    """(bestes Ersatzalter, Kosten je Takt); (None, Kosten nur bei Bruch), wenn kein Alter billiger ist (Suchraum enthält „nie“)."""
    g = kosten_alter(S, cp, cf)
    nie = kosten_nur_bruch(S, cf)
    i = int(np.argmin(g))
    if g[i] >= nie * (1.0 - 1e-12):
        return None, nie
    return i + 1, float(g[i])


def kosten_block(S: np.ndarray, cp: float, cf: float, tmax: int) -> np.ndarray:
    """Blockersatz alle T Takte (T = 1 ... tmax): (cp + cf × erwartete Brüche in T Takten) / T, Brüche aus der Erneuerungsgleichung."""
    f = S[:-1] - S[1:]                                    # f[u - 1] = P(Bruch im Takt u)
    M = np.zeros(tmax + 1)
    for t in range(1, tmax + 1):
        u = min(t, len(f))
        M[t] = float(np.dot(f[:u], 1.0 + M[t - 1::-1][:u]))
    return (cp + cf * M[1:]) / np.arange(1, tmax + 1)


# --- Regel (t, x) auswerten und Orakel ---------------------------------------------------------------------------------------------------


def klassen_posterior(f: np.ndarray, gewichte) -> np.ndarray:
    """q[t, z, x] = P(Klasse z | Verschleiß x nach t Takten, lebt); nicht erreichbare Zustände bekommen die Anfangsgewichte."""
    summe = f.sum(axis=1, keepdims=True)
    w = np.asarray(gewichte)[None, :, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.where(summe > 1e-300, f / np.where(summe > 1e-300, summe, 1.0), w)
    return q


def wechsel_nach_dp(modell: Modell, g: float, cp: float, cf: float, q: np.ndarray) -> np.ndarray:
    """Rückwärtsrechnung bei vorgegebenen Kosten je Takt g: rep[t, x] = True, wenn Wechseln nicht teurer ist als Weitermachen."""
    tmax = q.shape[0] - 1
    V = np.full(modell.L, cp)                             # nach tmax Takten: Zwangswechsel
    rep = np.ones((tmax + 1, modell.L), dtype=bool)
    rep[0] = False                                        # vor dem ersten Takt wird nicht gewechselt
    weiter_je_klasse = [None] * modell.Z
    for t in range(tmax - 1, 0, -1):
        for z in range(modell.Z):
            weiter_je_klasse[z] = modell.kerne[z] @ V + modell.bruch[z] * cf
        weiter = -g + sum(q[t, z] * weiter_je_klasse[z] for z in range(modell.Z))
        rep[t] = weiter >= cp - GLEICHSTAND
        V = np.where(rep[t], cp, weiter)
    return rep


def werte_regel_aus(modell: Modell, rep: np.ndarray, cp: float, cf: float) -> dict:
    """Exakte Auswertung einer Regel über (t, x) durch Vorwärtsrechnung: Kosten je Takt und Verteilung der Takte je Werkzeug."""
    tmax = rep.shape[0] - 1
    d = np.zeros((modell.Z, modell.L))
    for z in range(modell.Z):
        d[z, 0] = modell.gewichte[z]
    p_wechsel = np.zeros(tmax + 1)
    p_bruch = np.zeros(tmax + 1)
    for t in range(1, tmax + 1):
        neu = np.empty_like(d)
        for z in range(modell.Z):
            p_bruch[t] += float(d[z] @ modell.bruch[z])
            neu[z] = d[z] @ modell.kerne[z]
        stop = rep[t] if t < tmax else np.ones(modell.L, dtype=bool)
        p_wechsel[t] = float(neu[:, stop].sum())
        neu[:, stop] = 0.0
        d = neu
    takte = np.arange(tmax + 1)
    kosten = cp * p_wechsel.sum() + cf * p_bruch.sum()
    laenge = float((takte * (p_wechsel + p_bruch)).sum())
    return {"g": float(kosten / laenge), "kosten": float(kosten), "laenge": laenge, "p_wechsel": p_wechsel, "p_bruch": p_bruch}


def orakel(modell: Modell, cp: float, cf: float, tmax: int = C.TMAX_DP) -> dict:
    """Beste Regel bei sichtbarem Verschleiß (Dinkelbach: Rückwärtsrechnung bei festem g, dann g der gefundenen Regel, bis sich nichts ändert)."""
    f = zustandsdichte(modell, tmax)
    q = klassen_posterior(f, modell.gewichte)
    S = f.sum(axis=(1, 2))
    g = bester_altersplan(S, cp, cf)[1]
    erreichbar = f.sum(axis=1) > 1e-300
    for _ in range(60):
        rep = wechsel_nach_dp(modell, g, cp, cf, q)
        aus = werte_regel_aus(modell, rep, cp, cf)
        if aus["g"] >= g - 1e-15 * max(g, 1.0):
            break
        g = aus["g"]
    return {**aus, "rep": rep, "erreichbar": erreichbar, "wechselgrenze": wechselgrenze(rep, erreichbar)}


def wechselgrenze(rep: np.ndarray, erreichbar: np.ndarray) -> np.ndarray:
    """Je Takt der kleinste erreichbare Verschleiß, bei dem gewechselt wird (NaN: in diesem Takt nie bzw. Takt 0)."""
    grenze = np.full(rep.shape[0], np.nan)
    for t in range(1, rep.shape[0]):
        xs = np.flatnonzero(rep[t] & erreichbar[t])
        if xs.size:
            grenze[t] = float(xs[0])
    return grenze


def kosten_wearschwelle(modell: Modell, schwelle: int, cp: float, cf: float) -> float:
    """Kosten je Takt der Regel „wechsle, sobald der Verschleiß >= schwelle“ (nur eine Klasse), über ein lineares Gleichungssystem
    statt über die Rückwärtsrechnung (zur Gegenprobe im Reiter „Exakt“)."""
    n = int(schwelle)
    Q = modell.kerne[0][:n, :n]
    weg_wechsel = modell.kerne[0][:n, n:].sum(axis=1)
    A = np.eye(n) - Q
    takte = np.linalg.solve(A, np.ones(n))[0]
    p_wechsel = np.linalg.solve(A, weg_wechsel)[0]
    return float((cp * p_wechsel + cf * (1.0 - p_wechsel)) / takte)


def referenz(setup: str, k: float) -> dict:
    """Exakte Bezugswerte eines Setups bei Bruchkosten k: nur Bruch, Altersplan (T*), Orakel."""
    modell = setup_modell(setup)
    S = ueberleben(modell)
    T, g_alter = bester_altersplan(S, C.CP, k * C.CP)
    orak = orakel(modell, C.CP, k * C.CP)
    return {
        "setup": setup,
        "k": k,
        "g_nur_bruch": kosten_nur_bruch(S, k * C.CP),
        "T_alter": T,
        "g_alter": g_alter,
        "g_orakel": orak["g"],
        "ersparnis_orakel": 1.0 - orak["g"] / g_alter,
        "ersparnis_alter": 1.0 - g_alter / kosten_nur_bruch(S, k * C.CP),
        "orakel": orak,
    }
