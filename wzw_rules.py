"""Wechselregeln auf Messwerten: Merkmale (Rohwert, Mittel aus 3, Trendgerade, Glättung, Filter), Abstimmung und Bewertung.

Eine Regel ist (Merkmal, Gewicht c, Schwelle s, Alterskappe T oder keine): nach jedem überlebten Takt t wird gewechselt, sobald
Merkmal + c * t >= s ist oder das Werkzeug T Takte alt ist. Ohne den Alterszuschlag ist c = 0. s = unendlich heißt „nie nach dem Merkmal“,
T = None heißt „kein Alterslimit“; beides zusammen ist „nie vorbeugend“. Der Suchraum enthält damit immer auch „nie“ und, mit Alterskappe,
jeden reinen Altersplan. Die Regeln „plus Alter“ suchen c, s, T (und bei der Glättung den Glättungsfaktor) gemeinsam; c = 0 ist dabei.

Abstimmung auf einem Satz von Werkzeugen (Zählung je Schwelle und Kappe), Bewertung auf einem anderen, mit anderen Zufalls-Seeds."""

import numpy as np

import wzw_constants as C

NIE = None


def merkmal_mittel3(y: np.ndarray, w: int = 3) -> np.ndarray:
    """Mittel der letzten w Messwerte (am Anfang aus allen bisherigen), NaN bleibt NaN."""
    s = np.cumsum(np.nan_to_num(y), axis=1)
    out = s.copy()
    out[:, w:] = s[:, w:] - s[:, :-w]
    out /= np.minimum(np.arange(1, y.shape[1] + 1), w)
    out[np.isnan(y)] = np.nan
    return out


def merkmal_trend(y: np.ndarray) -> np.ndarray:
    """Gerade durch den Ursprung über alle Messwerte bis Takt t (kleinste Quadrate), ausgewertet bei t: t * Summe(s*y_s) / Summe(s^2)."""
    t = np.arange(1, y.shape[1] + 1, dtype=np.float64)
    zaehler = np.cumsum(np.nan_to_num(y) * t, axis=1)
    out = t * zaehler / np.cumsum(t * t)
    out[np.isnan(y)] = np.nan
    return out


def merkmal_glatt(y: np.ndarray, lam: float) -> np.ndarray:
    """Exponentielle Glättung (exponential smoothing): e_t = (1 - lam) * e_(t-1) + lam * y_t mit e_0 = 0 (neues Werkzeug), NaN bleibt NaN."""
    out = np.empty_like(y, dtype=np.float64)
    e = np.zeros(y.shape[0])
    sauber = np.nan_to_num(y)
    for t in range(y.shape[1]):
        e = (1.0 - lam) * e + lam * sauber[:, t]
        out[:, t] = e
    out[np.isnan(y)] = np.nan
    return out


def mit_alter(merkmal: np.ndarray, c: float) -> np.ndarray:
    """Merkmal + c * Alter (Takt t ab 1)."""
    return merkmal + c * np.arange(1, merkmal.shape[1] + 1, dtype=np.float64)


class PlusZaehler:
    """Zählung für „Merkmal + c * t >= s oder t >= T“: dieselben Größen wie `zaehle`, aber schnell genug, um c fein abzusuchen.

    Die Werkzeuge werden einmal nach Bruchtakt sortiert, dann leben in Takt t genau die ersten n_t. Je c wird das laufende Maximum Takt für Takt
    fortgeschrieben und in ein gleichmäßiges Schwellengitter einsortiert, das vom kleinsten bis zum größten vorkommenden Endwert reicht."""

    def __init__(self, merkmal: np.ndarray, tau: np.ndarray, stufen: int = C.PLUS_STUFEN):
        ordnung = np.argsort(-tau, kind="stable")
        tau = tau[ordnung]
        self.n, self.breite = merkmal.shape
        self.stufen = stufen
        self.tau = tau
        self.lebende = [int(np.searchsorted(-tau, -t, side="left")) for t in range(1, self.breite + 1)]    # Zahl mit tau > t
        spalten = merkmal[ordnung].T.copy()
        self.spalten = [spalten[t, : self.lebende[t]] for t in range(self.breite)]

    def zaehle(self, c: float) -> dict:
        n, B, G = self.n, self.breite, self.stufen
        lauf = np.full(self.lebende[0], -np.inf)
        verlauf = []
        ende = np.full(n, -np.inf)                                   # laufendes Maximum am letzten überlebten Takt
        for t in range(B):
            m = self.lebende[t]
            if m == 0:
                break
            lauf = np.maximum(lauf[:m], self.spalten[t] + c * float(t + 1))
            verlauf.append(lauf)
            ende[:m] = lauf
        endlich = ende[ende > -np.inf]
        unten, oben = (float(endlich.min()), float(endlich.max())) if endlich.size else (0.0, 1.0)
        schritt = max((oben - unten) / (G - 1), 1e-9)
        gitter = unten + schritt * np.arange(G)
        gitter[-1] = max(gitter[-1], oben)
        rand = np.concatenate([[-np.inf], gitter, [np.inf]])

        def stelle(werte: np.ndarray) -> np.ndarray:
            """Zahl der Schwellen <= Wert (Wert >= gitter[j] genau dann, wenn j < Stelle)."""
            i = np.clip(((werte - unten) / schritt).astype(np.int64) + 1, 0, G)
            i -= werte < rand[i]
            i += (werte >= rand[i + 1]) & (i < G)
            return i

        h = np.zeros((B, G + 1))
        for t, werte in enumerate(verlauf):
            h[t] = np.bincount(stelle(werte), minlength=G + 1)
        unter = np.cumsum(h[:, :G], axis=1)                          # je Takt: Zahl mit laufendem Maximum < gitter[j]
        laenge_bis = n + np.cumsum(unter, axis=0)                    # Zeile t - 1: alle Takte <= t gezählt
        laenge_kappe = np.vstack([np.full((1, G), float(n)), laenge_bis[:-1]])      # Kappe T: zählt Takte <= T - 1
        kappe_ende = np.minimum(self.tau, B + 1)
        idx = np.where(ende > -np.inf, stelle(np.where(ende > -np.inf, ende, unten)), 0)
        he = np.bincount(kappe_ende * (G + 1) + idx, minlength=(B + 2) * (G + 1)).reshape(B + 2, G + 1).astype(np.float64)
        bis = np.cumsum(he, axis=0)                                  # Zeile T: Werkzeuge mit tau <= T
        anzahl_bis = bis.sum(axis=1)
        darueber = anzahl_bis[:, None] - np.cumsum(bis, axis=1)[:, :G]               # davon mit Endwert >= gitter[j]
        plan_kappe = (n - anzahl_bis[1 : B + 1])[:, None] + darueber[1 : B + 1]
        plan_ohne = darueber[-1]
        n_plan = np.concatenate([plan_kappe.T, plan_ohne[:, None]], axis=1)
        laenge = np.concatenate([laenge_kappe.T, laenge_bis[-1][:, None]], axis=1)
        # „nie nach dem Merkmal“ (s = unendlich): nur die Kappe wechselt, die Takte zählen wie oben mit allen Werten unter der Schwelle
        alle = np.cumsum(np.array([self.lebende[t] for t in range(B)], dtype=np.float64))
        nie_plan = np.append(n - anzahl_bis[1 : B + 1], 0.0)
        nie_laenge = np.append(n + np.concatenate([[0.0], alle[:-1]]), n + alle[-1])
        return {
            "gitter": np.append(gitter, np.inf), "n_plan": np.vstack([n_plan, nie_plan]), "n_bruch": n - np.vstack([n_plan, nie_plan]),
            "laenge": np.vstack([laenge, nie_laenge]), "breite": B,
        }


def verfeinerung(c: float) -> list[float]:
    """Zusätzliche Gewichte um den besten Wert des groben Gitters."""
    if c == 0:
        return [-0.1, -0.05, 0.05, 0.125]
    return [c * f for f in (2.0 ** (-2 / 3), 2.0 ** (-1 / 3), 2.0 ** (1 / 3), 2.0 ** (2 / 3))]


def suche_plus(varianten: dict, tau: np.ndarray, kosten: dict) -> dict:
    """Beste Regel „Merkmal + c * t >= s oder t >= T“ je Kostenfall.

    `varianten`: {Parameter des Merkmals (z. B. Glättungsfaktor) oder None: Matrix}; `kosten`: {Schlüssel: (cp, cf)}. Erst das grobe Gitter für
    jede Variante, dann die Verfeinerung um den besten Wert. Bei Gleichstand gewinnt der zuerst gerechnete Wert (c = 0 zuerst).
    Ergebnis je Schlüssel: {"g", "variante", "c", "schwelle", "kappe"} (g auf den Abstimm-Werkzeugen)."""
    zaehler = {p: PlusZaehler(f, tau) for p, f in varianten.items()}
    best: dict = {key: None for key in kosten}
    gerechnet = set()

    def probiere(p, c):
        if (p, c) in gerechnet:
            return
        gerechnet.add((p, c))
        z = zaehler[p].zaehle(c)
        for key, (cp, cf) in kosten.items():
            schwelle, kappe, g = beste_regel(z, cp, cf, True)
            if best[key] is None or g < best[key]["g"]:
                best[key] = {"g": g, "variante": p, "c": c, "schwelle": schwelle, "kappe": kappe}

    for p in varianten:
        for c in C.PLUS_GEWICHTE:
            probiere(p, c)
    for key in kosten:
        p, mitte = best[key]["variante"], best[key]["c"]
        for c in verfeinerung(mitte):
            probiere(p, c)
    return best


def schwellen_gitter(art: str, sigma: float, L: int = C.SCHWELLE_BRUCH) -> np.ndarray:
    """Suchgitter der Schwelle, aufsteigend, letzter Eintrag unendlich („nie“).

    Messwerte (Rohwert, Mittel, Gerade): Schritt 1 von -3 bis L + 12 und darüber, in weiteren Schritten, bis L + 6 sigma (bei großem Rauschen liegen
    brauchbare Schwellen weit über der Bruchgrenze; ein zu kurzes Gitter würde die einfache Regel benachteiligen)."""
    if art == "risiko":
        return np.append(np.geomspace(1e-4, 0.98, 90), np.inf)
    if art == "mittel":
        return np.append(np.arange(0.0, L + 1.0, 0.5), np.inf)
    unten = np.arange(-3.0, L + 13.0, 1.0)
    oben_ende = L + 6.0 * max(sigma, 1.0) + 13.0
    schritt = max(2.0, (oben_ende - (L + 13.0)) / 80.0)
    return np.concatenate([unten, np.arange(L + 13.0, oben_ende, schritt), [np.inf]])


def enges_gitter(L: int = C.SCHWELLE_BRUCH) -> np.ndarray:
    """Zum Vergleich: Schwellen nur bis L + 12 (so weit suchte eine erste Rechnung), plus „nie“."""
    return np.append(np.arange(-3.0, L + 13.0, 1.0), np.inf)


def treffer_takte(merkmal: np.ndarray, gitter: np.ndarray) -> np.ndarray:
    """th[i, j] = erster Takt, in dem Merkmal von Werkzeug i >= gitter[j] ist (Breite + 1: nie). Für aufsteigendes Gitter."""
    n, breite = merkmal.shape
    G = len(gitter)
    laufend = np.maximum.accumulate(np.where(np.isnan(merkmal), -np.inf, merkmal), axis=1)
    idx = np.searchsorted(gitter, laufend, side="right")          # Merkmal >= gitter[j] genau dann, wenn j < idx
    code = idx + (G + 1) * np.arange(n)[:, None]
    haeufig = np.bincount(code.ravel(), minlength=n * (G + 1)).reshape(n, G + 1)
    return 1 + np.cumsum(haeufig[:, :G], axis=1)


def zaehle(merkmal: np.ndarray, tau: np.ndarray, gitter: np.ndarray) -> dict:
    """Je Schwelle j und Kappe T = 1 ... Breite (Spalte T - 1) sowie „keine Kappe“ (letzte Spalte): Zahl geplanter Wechsel, Zahl Brüche, Summe Takte."""
    n, breite = merkmal.shape
    G = len(gitter)
    th = treffer_takte(merkmal, gitter)
    geplant = th < tau[:, None]
    ende = np.where(geplant, th, tau[:, None])
    E = int(max(ende.max(), breite)) + 1
    code = (np.arange(G)[None, :] * (2 * E) + ende * 2 + geplant).ravel()
    h = np.bincount(code, minlength=G * 2 * E).reshape(G, E, 2).astype(np.float64)
    h_bruch, h_plan = h[:, :, 0], h[:, :, 1]
    summe_plan = np.cumsum(h_plan, axis=1)
    summe_bruch = np.cumsum(h_bruch, axis=1)
    takte = np.cumsum((h_plan + h_bruch) * np.arange(E), axis=1)
    kappen = np.arange(1, breite + 1)
    darueber = n - summe_plan[:, kappen] - summe_bruch[:, kappen]     # Ende erst nach T: dann wird bei T gewechselt
    n_plan = np.concatenate([summe_plan[:, kappen] + darueber, summe_plan[:, -1:]], axis=1)
    n_bruch = np.concatenate([summe_bruch[:, kappen], summe_bruch[:, -1:]], axis=1)
    laenge = np.concatenate([takte[:, kappen] + kappen[None, :] * darueber, takte[:, -1:]], axis=1)
    return {"gitter": gitter, "n_plan": n_plan, "n_bruch": n_bruch, "laenge": laenge, "breite": breite}


def beste_regel(zaehlung: dict, cp: float, cf: float, mit_kappe: bool) -> tuple[float, int | None, float]:
    """(Schwelle, Kappe oder None, Kosten je Takt auf den Abstimm-Werkzeugen). Bei Gleichstand die größte Schwelle und die größte Kappe,
    also die Regel, die sich am wenigsten auf das Merkmal verlässt."""
    kosten = cp * zaehlung["n_plan"] + cf * zaehlung["n_bruch"]
    g = kosten / zaehlung["laenge"]
    if not mit_kappe:
        g = g[:, -1:]
    umgekehrt = g[::-1, ::-1]
    k = int(np.argmin(umgekehrt))
    i, j = np.unravel_index(k, g.shape)
    i, j = g.shape[0] - 1 - i, g.shape[1] - 1 - j
    kappe = NIE if (not mit_kappe or j == zaehlung["breite"]) else int(j + 1)
    return float(zaehlung["gitter"][i]), kappe, float(g[i, j])


def wende_an(merkmal: np.ndarray, tau: np.ndarray, schwelle: float, kappe: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Je Werkzeug (geplant gewechselt?, Takte im Einsatz) unter der Regel."""
    ueber = np.where(np.isnan(merkmal), False, merkmal >= schwelle)
    th = np.where(ueber.any(axis=1), ueber.argmax(axis=1) + 1, merkmal.shape[1] + 1)
    if kappe is not None:
        th = np.minimum(th, kappe)
    geplant = th < tau
    return geplant, np.where(geplant, th, tau)


def kosten_je_takt(geplant: np.ndarray, takte: np.ndarray, cp: float, cf: float) -> float:
    return float((cp * geplant.sum() + cf * (~geplant).sum()) / takte.sum())


def altersplan_anwenden(tau: np.ndarray, T: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Altersersatz auf simulierten Werkzeugen (T = None: nie vorbeugend)."""
    if T is None:
        return np.zeros(len(tau), dtype=bool), tau
    geplant = tau > T
    return geplant, np.minimum(tau, T)


def orakel_anwenden(welt: dict, rep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Die exakt beste Regel bei sichtbarem Verschleiß auf simulierten Werkzeugen."""
    X, tau = welt["X"], welt["tau"]
    breite = X.shape[1]
    t = np.arange(1, breite + 1)[None, :]
    treffer = rep[np.minimum(t, rep.shape[0] - 1), np.minimum(X, rep.shape[1] - 1)] & (t < tau[:, None])
    irgend = treffer.any(axis=1)
    return irgend, np.where(irgend, treffer.argmax(axis=1) + 1, tau)


def anteil_phi(g_regel: float, g_alter: float, g_orakel: float) -> float:
    """phi = (g_Alter - g_Regel) / (g_Alter - g_Orakel): 1 = wie sichtbarer Verschleiß, 0 = wie der Altersplan, negativ = teurer."""
    return float((g_alter - g_regel) / (g_alter - g_orakel))


def einfache_merkmale(y: np.ndarray) -> dict:
    """Die Merkmale ohne Verschleißmodell: roh, ma3, trend."""
    return {"roh": y, "ma3": merkmal_mittel3(y), "trend": merkmal_trend(y)}


def plus_varianten(merk: dict, name: str) -> dict:
    """Merkmalsvarianten einer Regel „plus Alter“: bei der Glättung eine je Glättungsfaktor, sonst die eine."""
    if name == "glatt":
        return {lam: merkmal_glatt(merk["roh"], lam) for lam in C.GLATT_FAKTOREN}
    return {None: merk[name]}


def merkmal_der_regel(merk: dict, wahl: dict, name: str) -> np.ndarray:
    """Die Matrix, auf die die gewählte Regel ihre Schwelle legt (mit Alterszuschlag, falls c gewählt ist)."""
    if wahl.get("lam") is not None:
        return mit_alter(merkmal_glatt(merk["roh"], wahl["lam"]), wahl["c"])
    if wahl.get("c") is not None:
        return mit_alter(merk[name], wahl["c"])
    return merk[name]


def stimme_einfache_ab(merk: dict, tau: np.ndarray, sigma: float, kosten: dict, regeln=C.EINFACH, L: int = C.SCHWELLE_BRUCH) -> dict:
    """Alle Regeln ohne Verschleißmodell auf denselben Abstimm-Werkzeugen abstimmen: {Kostenschlüssel: {Regel: Wahl}}.

    Wahl = {"schwelle", "kappe", "c", "lam", "g"}; c und lam sind None, wo die Regel sie nicht hat; g gilt auf den Abstimm-Werkzeugen."""
    out: dict = {key: {} for key in kosten}
    zaehlungen: dict = {}
    for regel in regeln:
        name, art = MERKMAL_VON[regel]
        if art == "plus":
            for key, w in suche_plus(plus_varianten(merk, name), tau, kosten).items():
                out[key][regel] = {"schwelle": w["schwelle"], "kappe": w["kappe"], "c": w["c"], "lam": w["variante"], "g": w["g"]}
            continue
        if name not in zaehlungen:
            zaehlungen[name] = zaehle(merk[name], tau, schwellen_gitter("wert", sigma, L))
        for key, (cp, cf) in kosten.items():
            schwelle, kappe, g = beste_regel(zaehlungen[name], cp, cf, art == "kappe")
            out[key][regel] = {"schwelle": schwelle, "kappe": kappe, "c": None, "lam": None, "g": g}
    return out


def merkmale(y: np.ndarray, filterergebnis: dict) -> dict:
    """Die Merkmale ohne Modell (roh, ma3, trend) und die beiden des Filters."""
    return {**einfache_merkmale(y), "filter_mittel": filterergebnis["mittel"], "filter_risiko": filterergebnis["risiko"]}


# Regel -> (Merkmal, Art): "ohne" = Schwelle allein, "kappe" = zusätzlich Alter >= T, "plus" = Merkmal + c * Alter (mit Kappe, falls sie hilft)
MERKMAL_VON = {
    "roh": ("roh", "ohne"), "roh_alter": ("roh", "kappe"), "roh_plus": ("roh", "plus"),
    "ma3": ("ma3", "ohne"), "ma3_alter": ("ma3", "kappe"), "ma3_plus": ("ma3", "plus"),
    "trend": ("trend", "ohne"), "trend_alter": ("trend", "kappe"), "trend_plus": ("trend", "plus"),
    "glatt_plus": ("glatt", "plus"),
    "filter_mittel": ("filter_mittel", "ohne"), "filter_risiko": ("filter_risiko", "ohne"),
}
GITTER_ART = {"roh": "wert", "ma3": "wert", "trend": "wert", "filter_mittel": "mittel", "filter_risiko": "risiko"}
