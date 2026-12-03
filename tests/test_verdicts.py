"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): je Zweig eine Aussage, und jede Zahl im Text stammt aus den Eingaben."""

import wzw_constants as C
import wzw_evaluation as E


def test_aenderung_in_worten():
    assert E.aenderung(1.15, 1.0) == "15,0 % teurer als der Altersplan"
    assert E.aenderung(0.9, 1.0) == "10,0 % billiger als der Altersplan"
    assert E.aenderung(1.0004, 1.0) == "so teuer wie der Altersplan"


def test_vorbeugen_ohne_gewinn_klein_und_gross():
    art, text = E.verdict_vorbeugen(1.0, 10, 0.0, None, None, 0.0)
    assert art == "info" and "kein Ersatzalter ist messbar billiger" in text and "„nie“" in text
    art, text = E.verdict_vorbeugen(1.2, 5, 0.0088, 1.59, 2.0, 0.0089)
    assert art == "warning" and "0,88 %" in text and "1,59" in text and "0,89 %" in text
    art, text = E.verdict_vorbeugen(2.0, 5, 0.276, 0.51, 0.51, 0.0)
    assert art == "success" and "27,6 %" in text and "gleich viel" in text
    assert "23,0 %" in E.verdict_vorbeugen(2.0, 5, 0.276, 0.51, 0.5, 0.23)[1]


def test_beta_tabelle_nennt_beide_gruppen():
    zeilen = [{"beta": 1.0, "k": 5, "T": None, "ersparnis": 0.0}, {"beta": 1.2, "k": 5, "T": 1.6, "ersparnis": 0.0088},
              {"beta": 3.0, "k": 5, "T": 0.5, "ersparnis": 0.5}]
    _, text = E.verdict_beta_tabelle(zeilen)
    assert "Kein messbarer Gewinn bei β = 1,0" in text and "β = 1,2: 0,88 %" in text and "β = 3,0: 50,0 %" in text
    assert "Jede gezeigte Form" in E.verdict_beta_tabelle(zeilen[1:])[1]


def test_sichtbar_nennt_spanne_und_klassenzusatz():
    tabelle = [{"setup": "S1", "k": 3, "ersparnis_orakel": 0.2}, {"setup": "S4", "k": 30, "ersparnis_orakel": 0.6}]
    _, text = E.verdict_sichtbar("S4", 30, 0.6, 8, tabelle)
    assert "60,0 %" in text and "20,0 %" in text and "Wechsel nach 8 Takten" in text and "bleibt die Klasse auch dann verdeckt" in text
    assert "Klasse" not in E.verdict_sichtbar("S1", 3, 0.2, 15, tabelle)[1]
    _, kern = E.verdict_sichtbar_kern("S2", 10, 0.109, 0.0696)
    assert "109,0" in kern and "69,6" in kern and "39,4" in kern


def test_falle_hat_drei_zweige_und_immer_alle_zusaetze():
    teuer = E.verdict_falle("S2", 10, 30, 15.87, 0.11, 0.13, -0.42, 0.05, 12, 0.31, 0.36)
    gut = E.verdict_falle("S2", 10, 3, 15.87, 0.11, 0.07, 0.95, 0.95, None, 0.955, 0.96)
    mitte = E.verdict_falle("S2", 10, 14, 15.87, 0.11, 0.09, 0.5, 0.51, 15, 0.66, 0.68)
    assert (teuer[0], gut[0], mitte[0]) == ("warning", "success", "info")
    for art, text in (teuer, gut, mitte):
        assert "Alterskappe" in text and "Rohwert plus Alter" in text and "Der Filter holt" in text and "er kennt Modell und σ" in text
    assert "teurer als der Altersplan" in teuer[1] and "nur wenig" in teuer[1] and "nach 12 Takten" in teuer[1] and "φ = 0,31" in teuer[1]
    assert "verliert sie nicht mehr" in teuer[1] and "verliert" not in mitte[1]
    assert "bringen hier kaum etwas dazu" in gut[1]
    assert "kaum etwas dazu" not in E.verdict_falle("S4", 3, 0, None, 0.1, 0.05, 0.96, 0.96, None, 1.0, 1.0)[1]


def test_satz_mit_kappe_alle_stufen():
    assert "knapp unter dem Altersplan" in E.satz_mit_kappe(-0.01, 12)
    weit = E.satz_mit_kappe(-2 * E.KNAPP - 0.001, 12)
    assert "unter dem Altersplan" in weit and "knapp" not in weit
    assert "praktisch der Altersplan" in E.satz_mit_kappe(0.0, None)
    assert "praktisch der Altersplan" in E.satz_mit_kappe(E.PRAKTISCH_ALTER, 3)
    assert "nur wenig" in E.satz_mit_kappe(0.06, 3)
    assert E.satz_mit_kappe(0.4, 3) == "Mit Alterskappe (zusätzlich spätestens nach 3 Takten) holt sie φ = 0,40."
    assert "nicht mehr" not in E.satz_mit_kappe(0.01, 3, verloren=False)


def _regeln(**kw):
    basis = {r: 0.0 for r in C.REGELN}
    basis.update(kw)
    return basis


def test_beste_einfache_ist_keine_filterregel():
    assert E.beste_einfache(_regeln(filter_risiko=0.9, filter_mittel=0.8, glatt_plus=0.3, roh_alter=0.1)) == "glatt_plus"


def test_vorsprung_in_prozentpunkten_und_kosten():
    assert "praktisch gleichauf" in E.vorsprung_satz(0.402, 0.4, 0.1, 0.1001)
    assert "sogar 3,0 Prozentpunkte" in E.vorsprung_satz(0.40, 0.43, 0.1, 0.099)
    text = E.vorsprung_satz(0.45, 0.40, 0.100, 0.102)
    assert "5,0 Prozentpunkte der Ersparnis mehr" in text and "2,0 % mehr als er" in text


def test_gedaechtnis_zweige():
    art, text = E.verdict_gedaechtnis("S2", 10, 30, 15.87, 0.11, 0.11, _regeln(filter_risiko=-0.02), 0.11)
    assert art == "warning" and "unter dem Altersplan" in text
    art, text = E.verdict_gedaechtnis("S2", 10, 0, 15.87, 0.11, 0.07, _regeln(filter_risiko=1.0, roh=0.99, ma3=0.9, trend=0.8, roh_alter=0.99), 0.0701)
    assert "Ohne Messfehler" in text
    assert "Ohne Messfehler" not in E.verdict_gedaechtnis("S2", 10, 0, 15.87, 0.11, 0.07,
                                                          _regeln(filter_risiko=1.0, roh=0.5, ma3=0.9, trend=0.8, roh_alter=0.6), 0.0701)[1]
    art, text = E.verdict_gedaechtnis("S2", 10, 30, 15.87, 0.11, 0.095, _regeln(filter_risiko=0.36, roh_alter=0.06, glatt_plus=0.29), 0.097)
    assert art == "success" and "„Glättung plus Alter“ mit φ = 0,29" in text and "36 %" in text and "7,0 Prozentpunkte" in text
    assert E.verdict_gedaechtnis("S1", 10, 70, 11.14, 0.088, 0.087, _regeln(filter_risiko=0.07, trend_plus=0.06), 0.0871)[0] == "info"
    # Gegenbeispiel der ersten Fassung: die beste einfache Regel ist nicht immer eine mit Alterskappe
    art, text = E.verdict_gedaechtnis("S3", 10, 3, 33.0, 0.11, 0.07, _regeln(filter_risiko=0.96, roh=0.958, roh_alter=0.90), 0.0701)
    assert art == "info" and "„Rohwert ohne Alter“" in text and "praktisch gleichauf" in text
    assert "Voraussetzung: der Filter kennt" in text


def test_kernfrage_drei_arten():
    gut = E.verdict_kern_messung("S2", 10, 3, 15.87, 0.96, "roh", 0.95, 0.95, 0.95, 0.11, 0.07, 0.0701)
    assert gut[0] == "success"
    art, text = E.verdict_kern_messung("S2", 10, 30, 15.87, 0.36, "trend_plus", 0.32, -0.42, 0.06, 0.11, 0.095, 0.097)
    assert art == "info" and "negativ: teurer als der reine Altersplan" in text and "36 %" in text and "6 %" in text
    assert "„Trendgerade plus Alter“) 32 %" in text and "4,0 Prozentpunkte" in text
    art, text = E.verdict_kern_messung("S1", 10, 70, 11.14, 0.04, "glatt_plus", 0.03, -2.9, 0.0, 0.088, 0.087, 0.0871)
    assert art == "warning" and "kaum" in text


def _kennzahlen(unter, median, besser):
    schluessel = ("filter", "einfach_modell", "alter_empirisch", "alter_weibull", "roh_alter")
    return {"historien": 20, "phi_wahr": 0.35, "phi_wahr_einfach": 0.33, "unter_alter": dict.fromkeys(schluessel, unter),
            "median": dict.fromkeys(schluessel, median), "filter_besser": dict.fromkeys(schluessel[1:], besser),
            "median_vorsprung": dict.fromkeys(schluessel[1:], 0.012)}


def test_schaetzung_zweige():
    art, text = E.verdict_schaetzung("S2", 30, 5, _kennzahlen(7, 0.14, 13), _kennzahlen(0, 0.36, 20), 1, -0.04, 0.11)
    assert art == "warning" and "in 7 von 20" in text and "Mit 20 Verläufen sind es 0 von 20" in text
    assert "Historie Nr. 1: Filter φ = −0,04, einfache Regel φ = 0,11" in text
    assert "in 13 von 20 Historien besser als sie" in text and "Filter minus einfache Regel ist 0,01" in text
    assert "mit wahren Zahlen φ = 0,33" in text and "den man in der Praxis nicht kennt" in text
    art, text = E.verdict_schaetzung("S2", 30, 20, _kennzahlen(0, 0.36, 12), _kennzahlen(0, 0.36, 12), 2, 0.4, 0.39)
    assert art == "success" and "Mit 20 Verläufen" not in text


def test_fehlmodell_zweige():
    art, text = E.verdict_fehlmodell("S1", 20, 1.0, 1.0, "modell", 0.42, 0.42, 0.42)
    assert art == "info" and text.count("Richtiges Modell") == 1 and "Mit richtigem Modell: φ = 0,42" in text
    art, text = E.verdict_fehlmodell("S1", 20, 1.0, 0.7, "modell", -1.68, 0.41, 0.42)
    assert art == "warning" and "Zuwachs je Takt 0,7-fach angenommen" in text and "teurer als der Altersplan" in text
    art, text = E.verdict_fehlmodell("S1", 20, 1.0, 0.7, "wahr", -1.68, 0.415, 0.42)
    assert art == "info" and text.index("nachgestimmt") < text.index("im angenommenen Modell abgestimmt")
    assert "nur, weil die Schwelle auf der wahren Welt nachgestimmt wird" in text
    art, text = E.verdict_fehlmodell("S2", 9, 0.25, 1.0, "modell", 0.74, 0.8, 0.82)
    assert art == "info" and "Messfehler 0,25-fach angenommen" in text
    assert "4-fach" in E.satz_faktoren(4.0, 1.0) and "Messfehler" not in E.satz_faktoren(1.0, 1.3)
