"""Kennzahlen je Reiter und die Verdikt-Sätze der App (reine Funktionen, jeder liefert (Art, Text) für st.success / info / warning)."""

import numpy as np

import wzw_constants as C
import wzw_weibull as W
from wzw_messung import beispiele, bezug, messlauf, posterior_beispiel
from wzw_texts import de, pct, phi_text, sigma_text, zahl_k

TOL = C.GLEICHSTAND_PHI
BETA_TABELLE = (0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0)
KLEINER_GEWINN = 0.01        # unter 1 % Ersparnis: „praktisch nichts“
PRAKTISCH_ALTER = 0.02       # phi der Regel mit Alterskappe darunter: „praktisch der Altersplan“
WENIG_ALTER = 0.10           # darunter: „nur wenig“
KNAPP = 0.01                 # unter dem Altersplan um höchstens das Doppelte davon: „knapp“
GROSSER_VORSPRUNG = 0.05     # Vorsprung des Filters in phi über die beste einfache Regel, ab dem das Verdikt „success“ ist


# --- Reiter 1: Lohnt Vorbeugen? ------------------------------------------------------------------------------------------------------------


def alter_zeile(beta: float, k: float) -> dict:
    T, g = W.bester_altersplan(beta, k)
    nie = W.kosten_nur_bruch(beta, k)
    return {"beta": beta, "k": k, "T": T, "g": g, "g_nie": nie, "ersparnis": 1.0 - g / nie}


def analyse_lohnt(beta: float, k: float, abstand: float, erneuerung: tuple) -> dict:
    """Kurven und Bestwerte für Weibull-Form beta und Bruchkosten k; `erneuerung` = erneuerungsfunktion(beta)."""
    t, M = erneuerung
    a = alter_zeile(beta, k)
    block_T, block_g = W.bester_blockplan(beta, k, t, M)
    gitter = np.linspace(C.ABSTAND_MIN, C.ABSTAND_MAX, 400)
    M_gitter = np.interp(gitter, t, M)
    i = int(round(abstand / (t[1] - t[0])))
    return {
        **a, "abstand": abstand, "T_gitter": gitter, "kurve_alter": W.kosten_alter(gitter, beta, k), "kurve_block": (W.CP + k * M_gitter) / gitter,
        "block_T": block_T, "block_g": block_g, "block_aufpreis": block_g / a["g"] - 1.0,
        "alter_bei_abstand": float(W.kosten_alter(abstand, beta, k)), "block_bei_abstand": float(W.kosten_block(t[i : i + 1], M[i : i + 1], k)[0]),
        "mittlere_dauer": W.mittlere_dauer(beta), "vk": W.variationskoeffizient(beta),
    }


def verdict_vorbeugen(beta: float, k: float, ersparnis: float, T, block_T, block_aufpreis: float) -> tuple[str, str]:
    kopf = f"β = {de(beta, 1)}, k = {zahl_k(k)}: "
    if block_T is None:
        block = " Der beste Blockplan ist hier „nie“."
    elif block_aufpreis < 1e-4:
        block = " Der beste Blockplan kostet gleich viel wie der beste Altersplan."
    else:
        block = f" Der beste Blockplan kostet {pct(block_aufpreis, 2 if block_aufpreis < 0.1 else 1)} mehr als der beste Altersplan."
    if T is None:
        return "info", (kopf + "kein Ersatzalter ist messbar billiger als nur bei Bruch zu wechseln; der beste Plan ist, nicht vorbeugend zu ersetzen. "
                        "In diesem Modell spart bei β ≤ 1 (konstante oder fallende Ausfallrate) kein Ersatzalter etwas." + block)
    if ersparnis < KLEINER_GEWINN:
        return "warning", (kopf + f"der beste Altersplan spart nur {pct(ersparnis, 2)} gegenüber „nur bei Bruch“ (Ersatzalter {de(T, 2)}): "
                           "steigende Ausfallrate allein bringt hier noch fast nichts." + block)
    return "success", (kopf + f"der beste Altersplan spart {pct(ersparnis)} gegenüber „nur bei Bruch“ (Ersatzalter {de(T, 2)} Weibull-Skalen)." + block)


def verdict_beta_tabelle(zeilen: list) -> tuple[str, str]:
    """Experiment 1: dieselben Bruchkosten über mehrere Formen beta."""
    ohne = [de(z["beta"], 1) for z in zeilen if z["T"] is None]
    mit = [f"β = {de(z['beta'], 1)}: {pct(z['ersparnis'], 2 if z['ersparnis'] < 0.01 else 1)}" for z in zeilen if z["T"] is not None]
    k = zahl_k(zeilen[0]["k"])
    teil_ohne = f"Kein messbarer Gewinn bei β = {'; '.join(ohne)}" if ohne else "Jede gezeigte Form lohnt Vorbeugen"
    teil_mit = (". Ersparnis des besten Altersplans: " + ", ".join(mit)) if mit else ""
    return "info", (f"k = {k}: {teil_ohne}{teil_mit}. In diesem Modell lohnt Vorbeugen ohne steigende Ausfallrate nicht; mit ihr entscheiden ihre Stärke "
                    "und die Bruchkosten, ob und wie viel.")


# --- Reiter 2: Verschleiß sichtbar ---------------------------------------------------------------------------------------------------------


def tabelle_sichtbar() -> list[dict]:
    return [{"setup": s, "k": k, **{n: bezug(s, k)[n] for n in ("g_nur_bruch", "g_alter", "T_alter", "g_orakel", "ersparnis_orakel", "ersparnis_alter")}}
            for s in C.SETUPS for k in C.K_WERTE]


def verdict_sichtbar(setup: str, k: float, ersparnis: float, T_alter, tabelle: list) -> tuple[str, str]:
    klein = min(tabelle, key=lambda z: z["ersparnis_orakel"])
    gross = max(tabelle, key=lambda z: z["ersparnis_orakel"])
    klasse = " Bei S4 bleibt die Klasse auch dann verdeckt." if setup == "S4" else ""
    return "success", (
        f"{setup}, k = {zahl_k(k)}: sichtbarer Verschleiß spart {pct(ersparnis)} je Takt gegenüber dem besten Altersplan (Wechsel nach {T_alter} Takten). "
        "Das gilt nur, wenn der Verschleiß exakt gesehen wird: mehr kann eine Messung des Verschleißes mit unabhängigem Fehler nicht holen."
        f"{klasse} Über alle {len(tabelle)} Fälle reicht die Ersparnis von {pct(klein['ersparnis_orakel'])} ({klein['setup']}, k = {klein['k']}) "
        f"bis {pct(gross['ersparnis_orakel'])} ({gross['setup']}, k = {gross['k']})."
    )


def verdict_sichtbar_kern(setup: str, k: float, g_alter: float, g_orakel: float) -> tuple[str, str]:
    """Kernfrage 2: was wäre das genaue Wissen wert, in Kosten je 1000 Takte."""
    return "info", (
        f"{setup}, k = {zahl_k(k)}: je 1000 Takte kostet der beste Altersplan {de(1000 * g_alter, 1)} geplante-Wechsel-Einheiten, "
        f"die beste Regel mit sichtbarem Verschleiß {de(1000 * g_orakel, 1)}. Der Unterschied {de(1000 * (g_alter - g_orakel), 1)} ist die Obergrenze "
        "dessen, was ein Sensor in diesem Modell einsparen kann."
    )


# --- Reiter 3: Nur eine Messung ------------------------------------------------------------------------------------------------------------


FALLE_REGELN = {"roh": "ohne Alter", "roh_alter": "mit Alterskappe", "roh_plus": "plus Alter"}   # Auswahl in Experiment 3


def analyse_messung(setup: str, sigma: float, seed: int) -> dict:
    """Ein Messlauf für alle Bruchkosten, mit Beispielen je k; die großen Felder werden danach verworfen."""
    lauf = messlauf(setup, sigma, seed)
    out = {"setup": setup, "sigma": sigma, "seed": seed, "je_k": lauf["je_k"], "unterlauf": lauf["unterlauf"],
           "beispiele": {regel: {} for regel in FALLE_REGELN}, "posterior": {}}
    for k in lauf["je_k"]:
        for regel in FALLE_REGELN:
            out["beispiele"][regel][k] = beispiele(lauf, k, regel)
        out["posterior"][k] = posterior_beispiel(lauf, k)
    return out


def aenderung(g: float, g_alter: float) -> str:
    """„13 % billiger als der Altersplan“ bzw. „15 % teurer als der Altersplan“."""
    r = g / g_alter - 1.0
    if abs(r) < 0.0005:
        return "so teuer wie der Altersplan"
    return f"{pct(abs(r))} {'teurer' if r > 0 else 'billiger'} als der Altersplan"


def satz_mit_kappe(phi_kappe: float, kappe, verloren: bool = True) -> str:
    """Die Rohwert-Regel mit Alterskappe in einem Satz; `verloren`: ohne Alter lag sie unter dem Altersplan."""
    wie = "" if kappe is None else f" (zusätzlich spätestens nach {kappe} Takten)"
    if phi_kappe < -2 * KNAPP:
        return (f"Mit Alterskappe{wie} liegt sie auf den neuen Werkzeugen unter dem Altersplan ({phi_text(phi_kappe)}), obwohl die Regel ihn als "
                "Grenzfall enthält (gewählt auf anderen Werkzeugen).")
    if phi_kappe < -TOL:
        return (f"Mit Alterskappe{wie} liegt sie auf den neuen Werkzeugen knapp unter dem Altersplan ({phi_text(phi_kappe)}); "
                "die Regel enthält ihn als Grenzfall, der Rest ist Abstimmungsrauschen.")
    nicht_mehr = "verliert sie nicht mehr, holt aber " if verloren else "holt sie "
    if phi_kappe <= PRAKTISCH_ALTER:
        return f"Mit Alterskappe{wie} {nicht_mehr}{'auch ' if verloren else ''}fast nichts ({phi_text(phi_kappe)}): sie ist praktisch der Altersplan."
    if phi_kappe < WENIG_ALTER:
        return f"Mit Alterskappe{wie} {nicht_mehr}nur wenig ({phi_text(phi_kappe)})."
    return f"Mit Alterskappe{wie} holt sie {phi_text(phi_kappe)}."


def verdict_falle(setup: str, k, sigma: float, sdx, g_alter: float, g_roh: float, phi_roh: float, phi_kappe: float, kappe, phi_plus: float,
                  phi_filter: float):
    kopf = f"{setup}, k = {zahl_k(k)}, {sigma_text(setup, sigma, sdx)}: "
    kappensatz = satz_mit_kappe(phi_kappe, kappe, phi_roh < -TOL)
    plussatz = f" Addiert man das Alter zum Messwert (Rohwert plus Alter), holt sie {phi_text(phi_plus)}."
    filtersatz = f" Der Filter holt {phi_text(phi_filter)} (er kennt Modell und σ)."
    rest = kappensatz + plussatz + filtersatz
    if phi_roh < -TOL:
        return "warning", (kopf + f"die Schwelle auf dem letzten Messwert ohne Alter ist {aenderung(g_roh, g_alter)} ({phi_text(phi_roh)}). " + rest)
    if phi_roh > 0.9:
        unnoetig = "; Alter und Filter bringen hier kaum etwas dazu" if max(phi_kappe, phi_plus, phi_filter) - phi_roh < KNAPP * 2 else ""
        return "success", (kopf + f"die Schwelle auf dem letzten Messwert holt fast alles ({phi_text(phi_roh)}, {aenderung(g_roh, g_alter)}){unnoetig}. "
                           + rest)
    return "info", (kopf + f"die Schwelle auf dem letzten Messwert ohne Alter holt {phi_text(phi_roh)} ({aenderung(g_roh, g_alter)}). " + rest)


def beste_einfache(regeln_phi: dict) -> str:
    """Die Regel ohne Verschleißmodell mit dem größten phi (im Nachhinein gewählt, also eher zugunsten der einfachen Regeln)."""
    return max(C.EINFACH, key=lambda r: regeln_phi[r])


def vorsprung_satz(phi_filter: float, phi_einfach: float, g_filter: float, g_einfach: float) -> str:
    """Was der Filter über die beste einfache Regel hinaus holt, in Prozentpunkten der Ersparnis bei sichtbarem Verschleiß."""
    d = phi_filter - phi_einfach
    punkte = de(100 * abs(d), 1)
    if abs(d) <= TOL:
        return f"Der Unterschied zum Filter ist hier höchstens {de(100 * TOL, 1)} Prozentpunkte der Ersparnis: praktisch gleichauf."
    if d < 0:
        return f"Die einfache Regel liegt hier sogar {punkte} Prozentpunkte der Ersparnis vor dem Filter."
    return (f"Der Filter holt {punkte} Prozentpunkte der Ersparnis mehr; je Takt kostet die einfache Regel "
            f"{pct(g_einfach / g_filter - 1.0)} mehr als er.")


def verdict_gedaechtnis(setup: str, k, sigma: float, sdx, g_alter: float, g_filter: float, regeln: dict, g_einfach: float) -> tuple[str, str]:
    """regeln: {Regelname: phi}, alle Regeln aus C.EINFACH und filter_risiko; g_einfach: Kosten je Takt der besten einfachen Regel."""
    f = regeln["filter_risiko"]
    beste = beste_einfache(regeln)
    kopf = f"{setup}, k = {zahl_k(k)}, {sigma_text(setup, sigma, sdx)}: "
    if f < -TOL:
        return "warning", kopf + f"der Filter liegt hier unter dem Altersplan ({phi_text(f)})."
    text = kopf + f"der Filter holt {pct(f, 0)} der Lücke zwischen Altersplan und sichtbarem Verschleiß ({aenderung(g_filter, g_alter)}). "
    if sigma == 0 and regeln["roh"] > 0.9 and max(regeln["ma3"], regeln["trend"]) < regeln["roh"]:
        text += (f"Ohne Messfehler holt schon der Rohwert fast alles ({phi_text(regeln['roh'])}); Mittel ({phi_text(regeln['ma3'])}) und Trendgerade "
                 f"({phi_text(regeln['trend'])}) liegen ohne Alter darunter. ")
    text += (f"Die beste der {len(C.EINFACH)} Regeln ohne Modell ist „{C.REGEL_NAMEN[beste]}“ mit {phi_text(regeln[beste])}. "
             + vorsprung_satz(f, regeln[beste], g_filter, g_einfach))
    text += " Voraussetzung: der Filter kennt das Verschleißmodell und σ; die Regeln ohne Modell sind auf Werkzeugen der wahren Welt abgestimmt."
    art = "success" if f - regeln[beste] > GROSSER_VORSPRUNG else "info"
    return art, text


def verdict_kern_messung(setup: str, k, sigma: float, sdx, phi_filter: float, name_einfach: str, phi_einfach: float, phi_roh: float,
                         phi_kappe: float, g_alter: float, g_filter: float, g_einfach: float):
    """Kernfrage 3: was bleibt mit dem verrauschten Sensor, und welche Regel holt es."""
    kopf = f"{setup}, k = {zahl_k(k)}, {sigma_text(setup, sigma, sdx)}: "
    text = (kopf + f"von der Ersparnis bei sichtbarem Verschleiß holt der Filter {pct(phi_filter, 0)} ({aenderung(g_filter, g_alter)}), die beste "
            f"Regel ohne Verschleißmodell („{C.REGEL_NAMEN[name_einfach]}“) {pct(phi_einfach, 0)}, die Schwelle auf dem letzten Messwert mit "
            f"Alterskappe {pct(phi_kappe, 0)}, ohne Alter {pct(phi_roh, 0)}")
    text += " (negativ: teurer als der reine Altersplan). " if phi_roh < -TOL else ". "
    text += vorsprung_satz(phi_filter, phi_einfach, g_filter, g_einfach)
    if max(phi_filter, phi_einfach) <= 0.05:
        return "warning", text + " Mit diesem Sensor lohnt sich die Messung kaum."
    if phi_filter > 0.5:
        return "success", text
    return "info", text


def verdict_schaetzung(setup: str, sigma: int, n: int, kz: dict, kz20: dict, nr: int, phi_nr: float, phi_nr_einfach: float) -> tuple[str, str]:
    """Experiment 5: kz = Kennzahlen bei n Verläufen, kz20 = bei 20 Verläufen; nr und phi_nr(_einfach) = die gewählte Historie."""
    u = kz["unter_alter"]["filter"]
    N = kz["historien"]
    text = (f"{setup}, σ = {sigma}, {n} Bruchverläufe: in {u} von {N} Historien ist der Filter mit geschätzten Zahlen teurer als der wahre Altersplan "
            f"(Median {phi_text(kz['median']['filter'])}, mit wahren Zahlen {phi_text(kz['phi_wahr'])}). ")
    if n != 20:
        text += (f"Mit 20 Verläufen sind es {kz20['unter_alter']['filter']} von {N} (Median {phi_text(kz20['median']['filter'])}). ")
    text += (f"Genauso auf dem geschätzten Modell abgestimmt, hat die beste einfache Regel Median {phi_text(kz['median']['einfach_modell'])} "
             f"(mit wahren Zahlen {phi_text(kz['phi_wahr_einfach'])}), in {kz['unter_alter']['einfach_modell']} Historien liegt sie unter dem "
             f"Altersplan. Der Filter ist in {kz['filter_besser']['einfach_modell']} von {N} Historien besser als sie; der Median der Differenz "
             f"Filter minus einfache Regel ist {de(kz['median_vorsprung']['einfach_modell'])}. "
             f"Nur auf den {n} Verläufen: Rohwert mit Alterskappe Median {phi_text(kz['median']['roh_alter'])}, Altersplan aus angepasster "
             f"Weibull-Verteilung {phi_text(kz['median']['alter_weibull'])}, empirischer Altersplan {phi_text(kz['median']['alter_empirisch'])}. "
             f"Historie Nr. {nr}: Filter {phi_text(phi_nr)}, einfache Regel {phi_text(phi_nr_einfach)}. Voraussetzung: Läufe bis zum Bruch und die "
             "richtige Modellfamilie (auch die einfache Regel wird im geschätzten Modell abgestimmt). Bezug ist der wahre Altersplan, den man in der "
             "Praxis nicht kennt; ein geschätzter Altersplan kann ihn nicht unterbieten (φ höchstens 0).")
    return ("success" if u == 0 else "warning"), text


def satz_faktoren(fs: float, fm: float) -> str:
    teile = []
    if fs != 1:
        teile.append(f"Messfehler {de(fs, 2).rstrip('0').rstrip(',')}-fach angenommen")
    if fm != 1:
        teile.append(f"Zuwachs je Takt {de(fm, 1)}-fach angenommen")
    return " und ".join(teile) if teile else "Richtiges Modell"


def verdict_fehlmodell(setup: str, sigma: int, fs: float, fm: float, abst: str, phi_modell: float, phi_wahr: float, phi_richtig: float):
    kopf = f"{setup}, σ = {sigma}, k = {C.FEHL_K}. {satz_faktoren(fs, fm)}: "
    a = f"Schwelle im angenommenen Modell abgestimmt {phi_text(phi_modell)}" + (" (teurer als der Altersplan)" if phi_modell < -TOL else "")
    b = (f"Schwelle auf der wahren Welt nachgestimmt {phi_text(phi_wahr)}" + (" (teurer als der Altersplan)" if phi_wahr < -TOL else ""))
    erst, zweit = (a, b) if abst == "modell" else (b, a)
    text = f"{kopf}{erst}; {zweit}. Mit richtigem Modell: {phi_text(phi_richtig)}."
    if fs == 1 and fm == 1:
        return "info", text
    if (phi_modell if abst == "modell" else phi_wahr) < -TOL:
        return "warning", text
    if phi_richtig - phi_wahr <= 0.01 and phi_richtig - phi_modell > 0.05:
        text += " Wenig kostet der Fehler hier nur, weil die Schwelle auf der wahren Welt nachgestimmt wird; das setzt Erfahrung mit den echten Kosten voraus."
    return "info", text

