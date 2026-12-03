"""Zahlenformat (deutsches Komma) und die festen Texte der App."""

import wzw_constants as C


def de(x: float, stellen: int = 2) -> str:
    """Zahl mit Dezimalkomma; negative Werte mit Minuszeichen, -0,00 wird zu 0,00."""
    s = f"{x:.{stellen}f}"
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s.replace("-", "−").replace(".", ",")


def tausender(n: int) -> str:
    """Ganzzahl mit Tausenderpunkt; nur die Zahl wird umformatiert, nie ein ganzer Satz."""
    return f"{n:,}".replace(",", ".")


def pct(anteil: float, stellen: int = 1) -> str:
    """Anteil (0,362) als Prozentzahl (36,2 %)."""
    return f"{de(100.0 * anteil, stellen)} %"


def phi_text(phi: float) -> str:
    return f"φ = {de(phi)}"


def zahl_k(k) -> str:
    return f"{k:g}"


def sigma_text(setup: str, sigma: float, sdx: float | None) -> str:
    if sdx is None:
        return f"σ = {de(sigma, 0)}"
    return f"σ = {de(sigma, 0)} ({de(sigma / sdx, 1)} × Streuung)"


def setup_name(setup: str) -> str:
    return f"{setup}: {C.SETUPS[setup]['name']}"


EINLEITUNG = """
An **Station 3** einer erfundenen Fertigungslinie verschleißt ein Werkzeug. Wechselt man es geplant, kostet das wenig; bricht es, kostet das ein
Vielfaches. Der Verschleiß wird nach jedem Teil nur **verrauscht gemessen**. Die Demo vergleicht, was ein **Altersersatz** (age replacement), einfache
Regeln auf den Messwerten und ein **Bayes-Filter** daraus machen. Eine Schwelle nur auf dem letzten Messwert, die das Alter ignoriert, wird bei großem
Messfehler teurer als der reine Altersplan. Eine einfache Regel ohne Verschleißmodell, die die Messwerte glättet und **das Alter dazuzählt**, holt
aber in den drei Setups ohne verdeckte Klasse fast so viel wie der Filter; weiter vorn liegt der Filter erst bei zwei verdeckten Klassen. Der Filter
braucht dafür Modell und σ, die einfache Regel Werkzeuge, auf denen ihre Gewichte abgestimmt werden.

Weiter unten: je Reiter eine **Kernfrage**, die **Experimente**, danach **🔧 Wie wir das erreichen – vollständiger Methodenvergleich**,
**🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""

HINWEIS = "Anwendungsbeispiel, keine Beratung; alle Daten erfunden, keine Betriebs- oder Kundenangaben."

LINIE_BILD = "Station 1 → Station 2 → **Station 3 🔧 (Werkzeug, hier modelliert)** → Station 4 → Station 5"
LINIE_HINWEIS = ("Die anderen Stationen sind nur Bild: kein Puffer, keine Durchlaufzeit, kein Bestand in der Linie (WIP). Ein Takt = ein Teil an Station 3, "
                 "für die Anzeige 2 Minuten (erfunden).")

GRENZEN = """
- **Der Filter kennt die Modellfamilie** und (außer in den Experimenten 5 und 6) auch ihre Parameter und den Messfehler.
- **Das Beste mit verrauschter Messung ist nicht gerechnet:** Dafür wäre ein teilweise beobachtbarer Markov-Entscheidungsprozess (POMDP) zu lösen.
  Nach oben begrenzt die Messung nur der sichtbare Verschleiß (φ = 1), und diese Grenze ist bei großem σ locker. Die Filter-Anteile sind erreichte
  Werte, also untere Schranken für das Erreichbare. Im Mini-Modell zum Nachrechnen ist die Filter-Schwelle optimal; das sagt nichts über die
  Bruchschwelle 60.
- **Die Regeln ohne Modell sind eine Auswahl:** letzter Messwert, Mittel aus 3, Trendgerade und exponentielle Glättung, jeweils mit einer Schwelle.
  Andere Regeln ohne Verschleißmodell (etwa eine Glättung mit festem Trendanteil oder ein gelernter Klassifikator) sind hier nicht gemessen und
  könnten dem Filter näher kommen, vor allem bei zwei verdeckten Klassen; der Vorsprung des Filters gilt gegenüber dieser Auswahl. Ihre Gewichte und Schwellen werden auf Werkzeugen der wahren Welt abgestimmt; das setzt
  viele beobachtete Werkzeuge voraus (außer in Experiment 5, dort stammen sie aus dem geschätzten Modell).
- **Parameterschätzung** nur für k = 10, S1 und S2, Läufe bis zum Bruch. Mit Verläufen, die durch frühere Wechsel zensiert sind, und mit falscher
  Modellfamilie nicht gemessen.
- **Messfehler** nur Gauß mit festem σ und unabhängig von Takt zu Takt: keine Messabweichung (Bias), keine Ausreißer, keine Autokorrelation.
- **Nicht enthalten:** seltenere oder kostenpflichtige Inspektion, Dauer des Wechsels, Ausschuss vor dem Bruch, mehrere Werkzeuge oder Stationen,
  Ersatzteile, die übrige Linie.
- Die Faustzahl zum Nullpunkt der Rohwert-Schwelle gilt für die drei homogenen Setups, Bruchschwelle 60 und mittleren Zuwachs 3.
- Der Weibull-Teil (Reiter 1) rechnet mit stetiger Lebensdauer; er ist ein anderes, einfacheres Modell und nicht an die Verschleißverläufe angepasst.
"""

FORMEL_LESEHILFE = """
**Gegeben** ist ein Werkzeug, dessen Verschleiß je Takt zufällig wächst, die Bruchschwelle, die Kosten eines geplanten Wechsels und eines Bruchs und
ein Messwert je Takt. **Gesucht** ist eine Regel, die nach jedem Takt „weiter“ oder „wechseln“ entscheidet und die Kosten je Takt klein hält.

| Symbol | Bedeutung |
|---|---|
| X_t | Verschleiß nach t Takten, X_0 = 0 |
| Z_t | Zuwachs im Takt t, negativ binomial NB(r; p), unabhängig |
| L | Bruchschwelle (hier 60) |
| τ | erster Takt mit X_t ≥ L |
| y_t | Messwert nach Takt t |
| σ | Standardabweichung des Messfehlers |
| c_p, c_f | Kosten geplanter Wechsel bzw. Bruch, k = c_f / c_p |
| R | Takt, in dem die Regel geplant wechselt |
| g | Kosten je Takt |
| π_t(x) | Posterior des Verschleißes nach t Messwerten (Filter) |
| s, T | Schwelle und Alterskappe einer Regel |
| m_t | Merkmal einer Regel ohne Modell nach Takt t (aus den Messwerten) |
| c | Gewicht eines Takts Alter in Verschleißeinheiten (Regeln „plus Alter“) |
| λ | Glättungsfaktor der exponentiellen Glättung |
| φ | Anteil der Lücke zwischen Altersplan und sichtbarem Verschleiß |
"""

FORMEL_SKIZZE = ("Das ist die Formulierung der gerechneten Größen, keine vollständige Optimierungsaufgabe: Die Schwellen werden auf einem endlichen Gitter "
                 "und auf simulierten Werkzeugen gewählt, nicht analytisch; der beste Plan bei verrauschter Messung (POMDP) wird nicht gelöst.")
