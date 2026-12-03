"""Jede Zahl der README-Befunde nachgerechnet. Vorgerechnete Reihen werden aus data/ gelesen (die Erzeuger in tools/ prüfen sie mit --check),
exakte Größen neu berechnet. Die README-Zeile selbst wird auf den Wortlaut der Zahl geprüft."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import wzw_constants as C
import wzw_daten as D
import wzw_evaluation as E
import wzw_mini as M
import wzw_rules as R
import wzw_weibull as W
from wzw_messung import bezug
from wzw_model import lebensdauer, setup_modell, streuung_sdx
from wzw_sim import abstimm_und_bewert_welt, messfehler, messwerte
from wzw_texts import de

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
BETAS = (1.1, 1.2, 1.5, 2.0, 3.0, 4.0)
KS = (2, 3, 5, 10, 20, 50)


def steht(*texte):
    for t in texte:
        assert t in README, t


def ph(x):
    return de(x, 2)


# --- Modelltabelle und sichtbarer Verschleiß -------------------------------------------------------------------------------------------


def test_setup_tabelle():
    for s, soll in (("S1", ("20,67", "0,177", "11,14")), ("S2", ("21,00", "0,246", "15,87")), ("S3", ("21,67", "0,336", "22,80")),
                    ("S4", ("24,48", "0,428", None))):
        mittel, vk = lebensdauer(setup_modell(s))
        assert (de(mittel), de(vk, 3)) == soll[:2]
        sdx = streuung_sdx(s)
        assert (None if sdx is None else de(sdx)) == soll[2]
        steht("| " + " | ".join([soll[0], soll[1], soll[2] or "–"]) + " |")


def test_ersparnis_bei_sichtbarem_verschleiss():
    for s in C.SETUPS:
        zeile = " | ".join(f"{de(100 * bezug(s, k)['ersparnis_orakel'], 1)} %" for k in C.K_WERTE)
        steht(f"| {s} | {zeile} |")


def test_kosten_je_takt_bei_k_zehn():
    for s in C.SETUPS:
        r = bezug(s, 10)
        steht(f"{s} {de(r['g_nur_bruch'], 5)} / {de(r['g_alter'], 5)} ({r['T_alter']}) / {de(r['g_orakel'], 5)}")


# --- Weibull -----------------------------------------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def raster():
    out = {}
    for beta in BETAS:
        t, M_ = W.erneuerungsfunktion(beta)
        for k in KS:
            a = E.alter_zeile(beta, k)
            block_T, block_g = W.bester_blockplan(beta, k, t, M_)
            kurz = (t >= 0.05) & (t <= 4.0)
            out[(beta, k)] = {"alter": a, "block_T": block_T, "aufpreis": block_g / a["g"] - 1,
                              "kurz_teurer": W.kosten_block(t[kurz], M_[kurz], k).min() > a["g_nie"] * (1 + 1e-9)}
    return out


def test_ohne_steigende_ausfallrate():
    T = np.geomspace(0.02, 30.0, 600)
    zellen = 0
    for beta in (0.5, 0.8, 1.0):
        for k in KS:
            assert np.all(W.kosten_alter(T, beta, k) >= W.kosten_nur_bruch(beta, k) * (1 - 1e-12))
            assert W.bester_altersplan(beta, k)[0] is None
            zellen += 1
    assert zellen == 18
    steht("In 18 von 18 Zellen", "600 geprüften Ersatzalter T von 0,02 bis 30 Skalen")


def test_ersparnis_bei_steigender_ausfallrate():
    assert de(100 * E.alter_zeile(1.2, 5)["ersparnis"], 2) == "0,88"
    assert sum(z["alter"]["ersparnis"] < 0.01 for z in raster().values()) == 8
    for beta, k, soll in ((2.0, 5, "27,6"), (4.0, 50, "91,6"), (3.0, 10, "64,7")):
        assert de(100 * E.alter_zeile(beta, k)["ersparnis"], 1) == soll
    steht("spart 0,88 %", "sparen 8 von 36 Zellen unter 1 %", "β = 2, k = 5: 27,6 %; β = 4, k = 50: 91,6 %; β = 3, k = 10: 64,7 %")


def test_blockersatz():
    r = raster().values()
    assert len(r) == 36
    assert sum(z["block_T"] is None for z in r) == 11
    gleich = [z for z in r if z["aufpreis"] < 1e-3]
    teurer = [z["aufpreis"] for z in r if z["aufpreis"] >= 1e-3]
    assert (len(gleich), len(teurer)) == (5, 31)
    assert (de(100 * min(teurer), 2), de(100 * max(teurer), 1)) == ("0,16", "13,7")
    steht("In 11 von 36 Zellen lohnt kein Blockabstand", "in 5 Zellen, teurer in 31 (0,16 bis 13,7 %)")


def test_kurze_blocksuche_ergab_das_artefakt():
    """Mit Blockabständen nur bis 4 Skalen und ohne „nie“ sieht der Blockersatz in 11 Zellen schlechter aus als gar nicht vorbeugen."""
    assert sum(z["kurz_teurer"] for z in raster().values()) == 11


def test_flachheit_des_optimums():
    for beta, k, soll in ((2.0, 5, ("5,7", "6,3")), (3.0, 10, ("11,3", "17,8"))):
        T, g = W.bester_altersplan(beta, k)
        assert tuple(de(100 * (float(W.kosten_alter(f * T, beta, k)) / g - 1), 1) for f in (0.7, 1.5)) == soll
    steht("30 % zu früh kostet +5,7 %, 50 % zu spät +6,3 %", "+11,3 % und +17,8 %")


# --- Messreihe ----------------------------------------------------------------------------------------------------------------------------


def test_zellen_und_einstellungen():
    meta = D.lade("sweep")["meta"]
    assert (meta["seeds"], meta["n_abstimm"], meta["n_bewert"]) == ([101, 202, 303], 20000, 60000)
    assert len(D.zellen()) == 108 and len(D.zellen(C.HOMOGEN)) == 81
    steht("Zufalls-Seeds 101, 202, 303 (je 20.000 Werkzeuge zum Abstimmen, 60.000 zum Bewerten)")


def test_rohwert_ohne_alter():
    n, N, kleinst = D.zaehle_unter_null("roh")
    assert (n, N, ph(kleinst)) == (34, 108, "−3,41")
    steht("in 34 von 108 Zellen; kleinstes Zellmittel φ = −3,41")


def test_vorzeichenwechsel():
    unten, oben = D.nullpunkt_spanne_sd("roh")
    assert (de(unten), de(oben)) == ("1,34", "1,44")
    s4 = D.nullpunkte("roh", ("S4",))
    assert 54 <= s4[("S4", 3)][0] <= s4[("S4", 3)][1] <= 55.5
    assert 29 <= s4[("S4", 10)][0] <= s4[("S4", 10)][1] <= 31 and 24 <= s4[("S4", 30)][0] <= s4[("S4", 30)][1] <= 26
    steht("σ ≈ 1,34 bis 1,44 × sd(X)", "σ = 54 bis 55 (k = 3), rund 30 (k = 10) und rund 25 (k = 30)")


def test_rohwert_mit_alterskappe():
    n, _, kleinst = D.zaehle_unter_null("roh_alter")
    assert n == 13 and -0.002 <= kleinst < 0
    assert ph(min(min(D.phi_seeds(*z, "roh_alter")) for z in D.zellen())) == "−0,01"
    alle = D.zellen(sigmas=D.lade("sweep")["meta"]["sigmas"])
    assert len(D.lade("sweep")["meta"]["sigmas"]) == 16
    assert de(min(D.phi_mittel(*z, "roh_alter") for z in alle), 3) == "−0,025"
    assert de(min(min(D.phi_seeds(*z, "roh_alter")) for z in alle), 3) == "−0,069"
    assert de(min(min(D.phi_seeds(*z, "roh_alter")) for z in D.zellen()), 3) == "−0,010"
    steht("in 13 Zellen knapp unter dem Altersplan, im Zellmittel um höchstens φ = 0,002; einzelne Zufalls-Seeds bis −0,010",
          "kleinstes Mittel −0,025, kleinster Seed −0,069")


def test_alterskappe_bei_grossem_rauschen_an_allen_stufen():
    assert (round(100 * D.max_regel_ab("roh_alter", 1.7)), round(100 * D.max_regel_ab("roh_alter", 2.1))) == (9, 4)
    steht("an den 16 vorgerechneten Stufen oberhalb 1,7 × sd(X) höchstens 9 % der Lücke, oberhalb 2,1 × sd(X) höchstens 4 %")


@pytest.mark.parametrize("sigma, soll", [(19, "10,9"), (24, "4,7")])
def test_alterskappe_zwischen_den_stufen(sigma, soll):
    """Neu gerechnet mit den Einstellungen der Messreihe (S1, k = 10): zwischen den vorgerechneten sigma liegt mehr drin."""
    modell, ref = setup_modell("S1"), bezug("S1", 10)
    phis = []
    for seed in C.SWEEP_SEEDS:
        ab, bew = abstimm_und_bewert_welt(modell, seed, C.SWEEP_N_ABSTIMM, C.SWEEP_N_BEWERT)
        z = R.zaehle(messwerte(ab, float(sigma), messfehler(ab)), ab["tau"], R.schwellen_gitter("wert", float(sigma), modell.L))
        schwelle, kappe, _ = R.beste_regel(z, 1.0, 10.0, True)
        g = R.kosten_je_takt(*R.wende_an(messwerte(bew, float(sigma), messfehler(bew)), bew["tau"], schwelle, kappe), 1.0, 10.0)
        g_alter = R.kosten_je_takt(*R.altersplan_anwenden(bew["tau"], ref["T_alter"]), 1.0, 10.0)
        g_orakel = R.kosten_je_takt(*R.orakel_anwenden(bew, ref["orakel"]["rep"]), 1.0, 10.0)
        phis.append(R.anteil_phi(g, g_alter, g_orakel))
    assert 100 * float(np.mean(phis)) == pytest.approx(float(soll.replace(",", ".")), abs=0.15)
    steht(f"{soll} % bei σ = {sigma}")


def test_plus_alter_gegen_alterskappe_und_altersplan():
    d = np.array([D.phi_mittel(*z, "roh_plus") - D.phi_mittel(*z, "roh_alter") for z in D.zellen()])
    assert ((d > 0.005).sum(), (d < -0.005).sum()) == (80, 0)
    assert (de(float(np.median(d)), 3), de(float(d.max()), 3)) == ("0,031", "0,155")
    for regel in ("roh_plus", "ma3_plus", "trend_plus", "glatt_plus"):
        assert D.zaehle_unter_null(regel)[0] == 0
    assert sum(D.beste_einfache(*z)[0] == "glatt_plus" for z in D.zellen()) == 83
    steht("in 80 von 108 Zellen um mehr als 0,005 besser, in keiner um mehr als 0,005 schlechter; Median der Differenz 0,031, höchstens 0,155",
          "in 108 von 108 Zellmitteln über dem Altersplan |", "meist Glättung plus Alter (83 von 108 Zellen)")


def test_filter_risiko_ueber_dem_altersplan_und_meist_beste_regel():
    n, N, kleinst = D.zaehle_unter_null("filter_risiko")
    assert (n, N, de(kleinst, 3)) == (0, 108, "0,044")
    assert de(D.phi_mittel("S1", 70, 30, "filter_risiko"), 3) == "0,044"
    beste = sum(D.phi_mittel(*z, "filter_risiko") >= max(D.phi_mittel(*z, r) for r in C.REGELN) - 0.005 for z in D.zellen())
    assert beste == 107 and len(C.REGELN) == 12
    steht("in 108 von 108 Zellmitteln über dem Altersplan; kleinstes Zellmittel φ = 0,044 (S1, σ = 70, k = 30)",
          "gegen die anderen elf Regeln | in 107 von 108 Zellen")


def test_vorsprung_ohne_verdeckte_klasse():
    zellen = D.zellen(C.HOMOGEN)
    v = np.array([D.vorsprung(*z) for z in zellen])
    assert (len(v), de(float(np.median(v)), 3), de(float(v.max()), 3), int((v > 0.005).sum())) == (81, "0,004", "0,022", 29)
    assert zellen[int(v.argmax())] == ("S3", 45, 30)
    assert de(100 * max(D.kostenaufpreis(*z) for z in zellen), 1) == "1,2"
    steht("Median 0,004, höchstens 0,022 in φ (S3, σ = 45, k = 30); in 29 Zellen mehr als 0,005. Je Takt kostet die einfache Regel höchstens 1,2 % mehr",
          "höchstens 0,022 in φ vor der besten einfachen Regel, je Takt kostet sie höchstens 1,2 % mehr")


def test_vorsprung_mit_verdeckter_klasse():
    zellen = D.zellen(("S4",))
    v = np.array([D.vorsprung(*z) for z in zellen])
    a = [D.kostenaufpreis(*z) for z in zellen]
    assert (len(v), de(float(np.median(v)), 3), de(float(v.max()), 3), int((v > 0.02).sum())) == (27, "0,025", "0,107", 19)
    assert zellen[int(v.argmax())] == ("S4", 30, 10)
    assert (de(100 * float(np.median(a)), 1), de(100 * max(a), 1)) == ("3,0", "8,4")
    steht("Median 0,025, höchstens 0,107 (σ = 30, k = 10); in 19 Zellen mehr als 0,02. Je Takt kostet die einfache Regel im Median 3,0 %, höchstens 8,4 % mehr",
          "im Median 0,025, höchstens 0,107 in φ (je Takt bis 8,4 % Kosten)")


def test_vorsprung_an_allen_stufen_und_gleichauf():
    sigmas = D.lade("sweep")["meta"]["sigmas"]
    homogen, s4 = D.zellen(C.HOMOGEN, sigmas), D.zellen(("S4",), sigmas)
    assert (len(homogen), de(max(D.vorsprung(*z) for z in homogen), 3)) == (144, "0,024")
    assert (len(s4), de(max(D.vorsprung(*z) for z in s4), 3)) == (48, "0,118")
    steht("S1 bis S3 (144 Zellen) höchstens 0,024; S4 (48 Zellen) höchstens 0,118")
    assert sum(D.vorsprung(*z) <= 0.005 for z in D.zellen()) == 53
    assert sum(D.vorsprung(*z) <= 0.02 for z in D.zellen(C.HOMOGEN)) == 80
    assert sum(D.vorsprung(*z) <= 0.02 for z in D.zellen(("S4",))) == 8
    steht("bis auf 0,005 in 53 von 108 Zellen; bis auf 0,02 in 80 von 81 Zellen von S1 bis S3 und in 8 von 27 Zellen von S4")


def test_mittel_und_gerade_mit_alterskappe():
    ueber = [z for z in D.zellen() if max(D.phi_mittel(*z, r) for r in ("ma3_alter", "trend_alter")) > D.phi_mittel(*z, "roh_alter") + 0.005]
    assert len(ueber) == 45
    assert all(max(D.phi_mittel(*z, r) for r in ("ma3_alter", "trend_alter")) < D.phi_mittel(*z, "filter_risiko") for z in D.zellen() if z[1] > 0)
    steht("in 45 Zellen mehr als 0,005")


def test_erste_fassung_mit_zu_schwachen_einfachen_regeln():
    """Die Regeln der ersten Fassung sind unverändert in der Messreihe; ihr Abstand zum Filter wird daraus neu bestimmt."""
    alt = ("roh", "roh_alter", "ma3", "ma3_alter", "trend", "trend_alter")
    def alte_beste(z):
        return max(alt, key=lambda r: D.phi_mittel(*z, r))
    z = ("S2", 30, 10)
    assert (alte_beste(z), ph(D.phi_mittel(*z, alte_beste(z)))) == ("ma3_alter", "0,07")
    assert D.beste_einfache(*z)[0] == "glatt_plus" and ph(D.beste_einfache(*z)[1]) == ph(D.phi_mittel(*z, "filter_risiko")) == "0,36"
    for setups, groesste, mitte_alt, mitte_neu, groesste_neu in ((C.HOMOGEN, "0,31", "0,075", "0,004", "0,022"), (("S4",), "0,35", "0,075", "0,025", "0,107")):
        vorher = np.array([D.phi_mittel(*c, "filter_risiko") - D.phi_mittel(*c, alte_beste(c)) for c in D.zellen(setups)])
        nachher = np.array([D.vorsprung(*c) for c in D.zellen(setups)])
        assert (ph(float(vorher.max())), de(float(np.median(vorher)), 3)) == (groesste, mitte_alt)
        assert (de(float(np.median(nachher)), 3), de(float(nachher.max()), 3)) == (mitte_neu, groesste_neu)
    steht("alt φ = 0,07 (Mittel aus 3 mit Alterskappe), neu 0,36 (Glättung plus Alter), Filter 0,36",
          "von 0,31 auf 0,022 und der Median von 0,075 auf 0,004; in S4 von 0,35 auf 0,107 (Median 0,075 auf 0,025)")


def test_ohne_messfehler():
    null = [(s, 0, k) for s in C.HOMOGEN for k in C.K_WERTE]
    ma3 = [D.phi_mittel(*z, "ma3") for z in null]
    trend = [D.phi_mittel(*z, "trend") for z in null]
    assert (ph(min(ma3)), ph(max(ma3)), ph(min(trend)), ph(max(trend))) == ("0,91", "0,94", "0,71", "0,86")
    assert min(D.phi_mittel(*z, r) for z in null for r in ("roh", "filter_risiko")) >= 0.9955
    steht("Mittel aus 3: φ = 0,91 bis 0,94; Trendgerade: 0,71 bis 0,86; Rohwert und Filter: mindestens 0,996")


def test_filter_mittel_gegen_risiko():
    diff = lambda z: D.phi_mittel(*z, "filter_risiko") - D.phi_mittel(*z, "filter_mittel")  # noqa: E731
    assert de(max(abs(diff(z)) for z in D.zellen(C.HOMOGEN)), 3) == "0,022"
    s4 = [diff(z) for z in D.zellen(("S4",))]
    assert (de(min(s4), 3), de(max(s4), 3)) == ("0,018", "0,109")
    steht("Unterschied höchstens 0,022", "um 0,018 bis 0,109 besser")


def test_baender():
    for z in D.baender_tabelle():
        zellen = []
        for r in ("roh", "roh_alter", "einfach", "filter_risiko", "vorsprung"):
            stellen = 3 if r == "vorsprung" else 2
            a, b = de(z[r][0], stellen), de(z[r][1], stellen)
            zellen.append(a if a == b else f"{a} bis {b}")
        steht(f"| {z['band']} | {z['zellen']} | " + " | ".join(zellen) + " |")


def test_beispiel_grundfall():
    z = D.lade("sweep")["zellen"]["S2"]["30"]["10"]
    g_alter = np.mean(z["g_alter"])
    werte = tuple(ph(D.phi_mittel("S2", 30, 10, r)) for r in ("roh", "roh_alter", "roh_plus", "glatt_plus", "filter_risiko"))
    assert werte == ("−0,42", "0,06", "0,20", "0,36", "0,36")
    assert de(100 * (np.mean(z["roh"]["g"]) / g_alter - 1), 1) == "15,2"
    assert de(100 * (1 - np.mean(z["glatt_plus"]["g"]) / g_alter), 1) == "13,0"
    assert de(100 * (1 - np.mean(z["filter_risiko"]["g"]) / g_alter), 1) == "13,2"
    assert de(30 / streuung_sdx("S2"), 1) == "1,9"
    steht("Rohwert ohne Alter φ = −0,42 (15,2 % teurer als der Altersplan), mit Alterskappe 0,06, Rohwert plus Alter 0,20, Glättung plus Alter 0,36 "
          "(13,0 % billiger), Filter-Risiko 0,36 (13,2 % billiger)")
    assert (ph(D.phi_mittel("S4", 30, 10, "glatt_plus")), ph(D.phi_mittel("S4", 30, 10, "filter_risiko"))) == ("0,34", "0,45")
    steht("S4, k = 10, σ = 30: Glättung plus Alter 0,34, Filter-Risiko 0,45")


def test_enges_gitter():
    n, _, _ = D.zaehle_unter_null("roh_eng")
    assert n == 35
    assert (ph(D.phi_mittel("S1", 70, 10, "roh_eng")), ph(D.phi_mittel("S1", 70, 10, "roh"))) == ("−4,29", "−2,90")
    assert min(D.phi_mittel(*z, "roh_eng") for z in D.zellen()) == D.phi_mittel("S1", 70, 10, "roh_eng")
    eng = [D.phi_mittel(*z, "roh_alter_eng") for z in D.zellen(C.HOMOGEN) if D.sd_verhaeltnis(z[0], z[1]) > 2.1]
    assert max(eng) <= 0.0005
    assert (ph(D.phi_mittel("S2", 30, 10, "roh_alter_eng")), ph(D.phi_mittel("S2", 30, 10, "roh_alter"))) == ("0,00", "0,06")
    assert (ph(D.phi_mittel("S4", 45, 3, "roh_eng")), ph(D.phi_mittel("S4", 45, 3, "roh"))) == ("−0,42", "0,08")
    steht("in 35 statt 34 Zellen", "in der Zelle S1, σ = 70, k = 10 läge sie bei φ = −4,29 statt −2,90", "0,00 (eng) gegen 0,06 (weit)", "ohne Alter −0,42 (eng) gegen +0,08 (weit)")


# --- Schätzung ----------------------------------------------------------------------------------------------------------------------------


def test_schaetz_tabelle():
    meta = D.lade("schaetzung")["meta"]
    assert (meta["historien"], meta["n_abstimm"]) == (20, 10000)
    for s in C.SCHAETZ_SETUPS:
        for sg in C.SCHAETZ_SIGMAS:
            z = D.schaetz_zelle(s, sg, 5)
            teile = [f"{ph(z['phi_wahr'])} / {ph(z['phi_wahr_einfach'])}"]
            for n in C.SCHAETZ_N:
                kz = D.schaetz_kennzahlen(s, sg, n)
                teile.append(" / ".join(f"{ph(kz['median'][v])} ({kz['unter_alter'][v]})" for v in ("filter", "einfach_modell")))
            steht(f"| {s}, {sg} | " + " | ".join(teile) + " |")


def _alle_schaetz_kennzahlen():
    return [D.schaetz_kennzahlen(s, sg, n) for s in C.SCHAETZ_SETUPS for sg in C.SCHAETZ_SIGMAS for n in C.SCHAETZ_N]


def test_filter_gegen_die_fair_abgestimmte_einfache_regel():
    kz = _alle_schaetz_kennzahlen()
    mitte = [k["median_vorsprung"]["einfach_modell"] for k in kz]
    assert (de(min(mitte), 3), de(max(mitte), 3)) == ("−0,019", "0,020")
    besser = [k["filter_besser"]["einfach_modell"] for k in kz]
    assert (min(besser), max(besser), sum(besser)) == (7, 19, 223)
    diff = [h["phi"]["filter"] - h["phi"]["einfach_modell"] for z in D.lade("schaetzung")["zellen"] for h in z["historien"]]
    assert len(diff) == 360 and de(float(np.median(diff)), 3) == "0,005"
    assert all(z["einfach_wahr"] == "glatt_plus" for z in D.lade("schaetzung")["zellen"])
    steht("zwischen −0,019 und +0,020; der Filter ist je Zelle in 7 bis 19 von 20 Historien besser, über alle 360 Historien in 223 "
          "(Median der Differenz +0,005)", "je Zelle in 7 bis 19 von 20 Historien")


def test_schaetzung_aus_vielen_verlaeufen_liegt_nahe_an_den_wahren_werten():
    """S2, sigma = 9, 80 Bruchverläufe: Median über die 20 Historien (wahr: Zuwachs 3, Varianz/Mittel 4, sigma 9)."""
    historien = D.schaetz_zelle("S2", 9, 80)["historien"]
    mitte = {name: sorted(h[name] for h in historien)[len(historien) // 2] for name in ("mu", "vm", "sigma")}
    assert abs(mitte["mu"] - 3.0) < 0.1
    assert abs(mitte["vm"] - 4.0) < 0.4
    assert abs(mitte["sigma"] - 9.0) < 0.4


def test_andere_verfahren_aus_denselben_daten():
    positiv = {"alter_empirisch": 0, "alter_weibull": 0, "roh_alter": 0, "roh_alter_modell": 0}
    besser = []
    for kz in _alle_schaetz_kennzahlen():
        for v in positiv:
            positiv[v] += kz["median"][v] > 1e-9
        besser += [kz["filter_besser"][v] for v in ("alter_empirisch", "alter_weibull", "roh_alter")]
    assert positiv == {"alter_empirisch": 0, "alter_weibull": 0, "roh_alter": 4, "roh_alter_modell": 13}
    assert min(besser) == 17
    assert all(h["phi"][v] <= 1e-9 for z in D.lade("schaetzung")["zellen"] for h in z["historien"] for v in ("alter_empirisch", "alter_weibull"))
    steht("(außer in vier Zellen)", "in jeder der 18 Zellen in mindestens 17 von 20 Historien besser als jedes dieser drei",
          "liegt sein Median in 13 von 18 Zellen über 0")


# --- falsches Modell ------------------------------------------------------------------------------------------------------------------------


NEUN = [(s, sg) for s in C.FEHL_SETUPS for sg in C.FEHL_SIGMAS]


def _phi(s, sg, fs, fm, art="modell"):
    return D.fehl_zelle(s, sg, fs, fm)[art]["phi"]


@pytest.mark.parametrize("fm, soll", [(0.7, ("−2,77", "0,77", 4)), (1.3, ("−0,24", "0,85", 1))])
def test_falsche_zuwachsrate_im_angenommenen_modell(fm, soll):
    werte = [_phi(s, sg, 1.0, fm) for s, sg in NEUN]
    assert (ph(min(werte)), ph(max(werte)), sum(w < 0 for w in werte)) == soll
    steht(f"φ von {soll[0]} bis +{soll[1]}; {soll[2]} von 9 Zellen")


def test_falsche_zuwachsrate_auf_der_wahren_welt():
    assert (ph(_phi("S1", 20, 1.0, 0.7)), ph(_phi("S1", 20, 1.0, 1.0))) == ("−1,58", "0,42")
    diff = {(s, sg, fm): _phi(s, sg, 1.0, fm, "wahr") - _phi(s, sg, 1.0, 1.0, "wahr") for s, sg in NEUN for fm in (0.7, 1.3)}
    assert (de(min(diff.values()), 3), de(max(diff.values()), 3)) == ("−0,015", "0,023")
    assert max(abs(v) for (s, sg, _), v in diff.items() if s in ("S1", "S2") and sg in (9, 20)) <= 0.0065
    steht("−1,58 statt 0,42", "von −0,015 bis +0,023", "höchstens 0,006")


def test_falsches_sigma():
    unter = [(s, sg) for s, sg in NEUN if _phi(s, sg, 0.25, 1.0) < 0]
    assert unter == [("S1", 20), ("S1", 30), ("S2", 30), ("S3", 30)]
    assert [ph(_phi(s, sg, 0.25, 1.0)) for s, sg in unter] == ["−0,09", "−0,60", "−0,68", "−0,62"]
    assert all(_phi(s, sg, 4.0, 1.0) > 0 for s, sg in NEUN)
    assert [(ph(_phi(s, 20, 4.0, 1.0)), ph(_phi(s, 20, 1.0, 1.0))) for s in ("S1", "S2")] == [("0,14", "0,42"), ("0,14", "0,54")]
    steht("in 4 von 9 Zellen (S1 σ = 20: −0,09; S1, S2, S3 mit σ = 30: −0,60, −0,68, −0,62)", "in 9 von 9 Zellen", "S1 σ = 20 behält 0,14 von 0,42")


# --- Mini-Werkzeug ----------------------------------------------------------------------------------------------------------------------------


def test_mini_werkzeug():
    u = M.uebersicht()
    assert [str(u[k]) for k in ("nur_bruch", "alter", "orakel", "roh", "roh_alter", "filter", "optimal", "phi_filter")] == [
        "64/57", "1/2", "4/9", "307/562", "1/2", "16/33", "16/33", "3/11"]
    assert str(u["roh_plus"]) == "16/33"
    assert str(M.kosten_block(4)) == "19/16" and u["T_alter"] == 2
    steht("64/57", "307/562", "16/33", "19/16", "φ = 3/11", "Rohwert plus Alter 16/33 (zum Beispiel y + 2 × Takt ≥ 6)")
