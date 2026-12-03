"""Das Mini-Werkzeug zum Nachrechnen, exakt in Brüchen: alle Messfolgen aufgezählt.

Je Takt wächst der Verschleiß um 1 oder 2 (je 1/2), Bruch ab 5. Geplanter Wechsel 1, Bruch 4. Messwert = Verschleiß + e mit e in {-1, 0, +1}
(Wahrscheinlichkeiten 1/4, 1/2, 1/4). Kosten je Takt = erwartete Kosten je Werkzeug / erwartete Takte je Werkzeug. Alle Zahlen erfunden."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import product

L = 5
ZUWACHS = {1: F(1, 2), 2: F(1, 2)}
FEHLER = {-1: F(1, 4), 0: F(1, 2), 1: F(1, 4)}
CP, CF = F(1), F(4)
UNENDLICH = 10**9


def ueberleben(t: int) -> F:
    """P(Werkzeug überlebt t Takte)."""
    verteilung = {0: F(1)}
    for _ in range(t):
        neu: dict = {}
        for x, p in verteilung.items():
            for z, q in ZUWACHS.items():
                if x + z < L:
                    neu[x + z] = neu.get(x + z, F(0)) + p * q
        verteilung = neu
    return sum(verteilung.values(), F(0))


S = tuple(ueberleben(t) for t in range(7))
MITTLERE_DAUER = sum(S)
G_NUR_BRUCH = CF / MITTLERE_DAUER


def kosten_alter(T: int) -> F:
    return (CP * S[T] + CF * (1 - S[T])) / sum(S[:T])


def kosten_block(T: int) -> F:
    """Blockersatz alle T Takte: erwartete Brüche aus der Erneuerungsgleichung."""
    m = [F(0)] * (T + 1)
    for t in range(1, T + 1):
        m[t] = sum((S[u - 1] - S[u]) * (1 + m[t - u]) for u in range(1, min(t, 6) + 1))
    return (CP + CF * m[T]) / T


def sichtbar(stop) -> tuple[F, F]:
    """Regel `stop(t, x)` bei sichtbarem Verschleiß: (erwartete Kosten, erwartete Takte) je Werkzeug."""
    kosten = takte = F(0)
    stapel = [(0, 0, F(1))]
    while stapel:
        t, x, p = stapel.pop()
        for z, q in ZUWACHS.items():
            neu = x + z
            if neu >= L:
                kosten += p * q * CF
                takte += p * q * (t + 1)
            elif stop(t + 1, neu):
                kosten += p * q * CP
                takte += p * q * (t + 1)
            else:
                stapel.append((t + 1, neu, p * q))
    return kosten, takte


def g_sichtbar(stop) -> F:
    kosten, takte = sichtbar(stop)
    return kosten / takte


def mittel_der_quotienten(stop) -> F:
    """Die falsche Definition: Mittel von (Kosten/Takte) je Werkzeug."""
    wert = F(0)
    stapel = [(0, 0, F(1))]
    while stapel:
        t, x, p = stapel.pop()
        for z, q in ZUWACHS.items():
            neu = x + z
            if neu >= L:
                wert += p * q * CF / (t + 1)
            elif stop(t + 1, neu):
                wert += p * q * CP / (t + 1)
            else:
                stapel.append((t + 1, neu, p * q))
    return wert


ZUSTAENDE = ((1, 1), (1, 2), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4), (4, 4))


@lru_cache(maxsize=1)
def orakel() -> F:
    """Bestes g über alle 256 Regeln (Takt, Verschleiß)."""
    best = None
    for bits in product((0, 1), repeat=len(ZUSTAENDE)):
        wechsel = {s for s, b in zip(ZUSTAENDE, bits) if b}
        g = g_sichtbar(lambda t, x: (t, x) in wechsel)
        best = g if best is None or g < best else best
    return best


class Knoten:
    """Eine Messfolge: `gemeinsam[x]` = P(lebt, Verschleiß x, diese Messfolge); Kinder = nächste Messwerte."""

    def __init__(self, t: int, ys: tuple, gemeinsam: dict):
        self.t, self.ys, self.gemeinsam = t, ys, gemeinsam
        self.p = sum(gemeinsam.values())
        self.bruch = F(0)
        vor: dict = {}
        for x, p in gemeinsam.items():
            for z, q in ZUWACHS.items():
                if x + z >= L:
                    self.bruch += p * q
                else:
                    vor[x + z] = vor.get(x + z, F(0)) + p * q
        kinder: dict = {}
        for x, p in vor.items():
            for e, r in FEHLER.items():
                zelle = kinder.setdefault(x + e, {})
                zelle[x] = zelle.get(x, F(0)) + p * r
        self.kinder = [Knoten(t + 1, ys + (y,), j) for y, j in sorted(kinder.items())]
        self.risiko = self.bruch / self.p

    def posterior(self) -> dict:
        return {x: p / self.p for x, p in sorted(self.gemeinsam.items())}


@lru_cache(maxsize=1)
def baum() -> Knoten:
    return Knoten(0, (), {0: F(1)})


def alle_knoten(k: Knoten | None = None):
    k = baum() if k is None else k
    yield k
    for kind in k.kinder:
        yield from alle_knoten(kind)


def messregel(stop) -> tuple[F, F]:
    """Regel `stop(knoten)` auf den Messfolgen: (erwartete Kosten, erwartete Takte) je Werkzeug."""
    kosten = takte = F(0)
    stapel = [baum()]
    while stapel:
        n = stapel.pop()
        if n.t > 0 and stop(n):
            kosten += n.p * CP
            takte += n.p * n.t
            continue
        kosten += n.bruch * CF
        takte += n.bruch * (n.t + 1)
        stapel.extend(n.kinder)
    return kosten, takte


def g_messregel(stop) -> F:
    kosten, takte = messregel(stop)
    return kosten / takte


MESSWERTE = (0, 1, 2, 3, 4, 5)


@lru_cache(maxsize=1)
def bester_rohwert() -> tuple[F, int]:
    """(g, Schwelle) der besten Schwelle auf dem letzten Messwert ohne Alter („nie“ = UNENDLICH)."""
    werte = {s: g_messregel(lambda n, s=s: n.ys[-1] >= s) for s in MESSWERTE + (UNENDLICH,)}
    s = min(werte, key=werte.get)
    return werte[s], s


@lru_cache(maxsize=1)
def bester_rohwert_mit_alter() -> F:
    return min(g_messregel(lambda n, s=s, T=T: n.ys[-1] >= s or n.t >= T) for s in MESSWERTE + (UNENDLICH,) for T in range(1, 5))


def plus_gewichte() -> list[F]:
    """Alle Gewichte c >= 0, bei denen sich die Regel „Messwert + c * Alter >= s“ im Mini-Werkzeug ändern kann: die Brüche, bei denen zwei Paare
    (Messwert, Takt) gleich viel zählen, dazu je ein Wert dazwischen und einer darüber."""
    bruchstellen = sorted({F(y1 - y2, t2 - t1) for y1 in MESSWERTE for y2 in MESSWERTE for t1 in range(1, 5) for t2 in range(1, 5)
                           if t1 != t2 and F(y1 - y2, t2 - t1) >= 0})
    return sorted(bruchstellen + [(a + b) / 2 for a, b in zip(bruchstellen, bruchstellen[1:])] + [bruchstellen[-1] + 1])


@lru_cache(maxsize=1)
def bester_rohwert_plus_alter() -> tuple[F, F, F]:
    """(g, c, s) der besten Regel „wechsle, sobald Messwert + c * Alter >= s“ ohne Verschleißmodell. Bei Gleichstand das kleinste c und s."""
    bekannt: dict = {}
    best = None
    for c in plus_gewichte():
        for s in sorted({y + c * t for y in MESSWERTE for t in range(1, 5)}) + [F(UNENDLICH)]:
            menge = frozenset((y, t) for y in MESSWERTE for t in range(1, 5) if y + c * t >= s)
            if menge not in bekannt:
                bekannt[menge] = g_messregel(lambda n, menge=menge: (n.ys[-1], n.t) in menge)
            if best is None or bekannt[menge] < best[0]:
                best = (bekannt[menge], c, s)
    return best


@lru_cache(maxsize=1)
def bester_filter() -> tuple[F, F]:
    """(g, Schwelle) der besten Schwelle auf dem Bruchrisiko im nächsten Takt."""
    risiken = sorted({n.risiko for n in alle_knoten() if n.t > 0})
    werte = {s: g_messregel(lambda n, s=s: n.risiko >= s) for s in risiken + [F(2)]}
    s = min(werte, key=werte.get)
    return werte[s], s


def handregel() -> F:
    """Nach Takt 2 wechseln, außer der Messwert ist 1."""
    return g_messregel(lambda n: n.t >= 3 or (n.t == 2 and n.ys[-1] != 1))


def wechsel_bei(g: F) -> frozenset:
    """Messfolgen, nach denen bei vorgegebenen Kosten je Takt g gewechselt wird (exakte Rückwärtsrechnung über den Baum)."""
    wechsel: set = set()

    def wert(n: Knoten) -> F:
        w = n.bruch * CF - g * n.p
        for kind in n.kinder:
            w += wert(kind)
        if n.t > 0 and CP * n.p <= w:
            wechsel.add(n.ys)
            return CP * n.p
        return w

    wert(baum())
    return frozenset(wechsel)


@lru_cache(maxsize=1)
def optimal_mit_messung() -> F:
    """Beste Regel über alle Messfolgen (Dinkelbach: wählen bei festem g, dann g der Wahl, bis sich nichts ändert)."""
    g = min(kosten_alter(T) for T in range(1, 6))
    while True:
        w = wechsel_bei(g)
        neu = g_messregel(lambda n: n.ys in w)
        if neu == g:
            return g
        g = neu


def optimale_tabelle() -> list[dict]:
    """Jede Messfolge, die unter der besten Regel erreicht wird: Wahrscheinlichkeit, Posterior, Bruchrisiko, Entscheidung."""
    wechsel = wechsel_bei(optimal_mit_messung())
    out = []
    stapel = list(baum().kinder)
    while stapel:
        n = stapel.pop(0)
        out.append({"messfolge": n.ys, "p": n.p, "posterior": n.posterior(), "risiko": n.risiko, "wechsel": n.ys in wechsel})
        if n.ys not in wechsel:
            stapel.extend(n.kinder)
    return sorted(out, key=lambda z: (len(z["messfolge"]), z["messfolge"]))


def posterior_tabelle() -> list[dict]:
    """Posterior und Bruchrisiko nach den Messfolgen (1, y2)."""
    return [{"messfolge": n.ys, "posterior": n.posterior(), "risiko": n.risiko} for n in alle_knoten() if n.t == 2 and n.ys[0] == 1]


@lru_cache(maxsize=1)
def uebersicht() -> dict:
    """Die Kennzahlen des Mini-Werkzeugs."""
    g_alter = min(kosten_alter(T) for T in range(1, 6))
    T = min(range(1, 6), key=kosten_alter)
    g_or = orakel()
    g_filter = bester_filter()[0]
    return {
        "nur_bruch": G_NUR_BRUCH, "alter": g_alter, "T_alter": T, "orakel": g_or,
        "roh": bester_rohwert()[0], "roh_schwelle": bester_rohwert()[1], "roh_alter": bester_rohwert_mit_alter(),
        "roh_plus": bester_rohwert_plus_alter()[0], "plus_c": bester_rohwert_plus_alter()[1], "plus_s": bester_rohwert_plus_alter()[2],
        "filter": g_filter, "optimal": optimal_mit_messung(), "phi_filter": (g_alter - g_filter) / (g_alter - g_or),
    }
