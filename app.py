"""Wann ersetzen? Werkzeugwechsel mit unscharfer Messung - interaktive Fall-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Drei Reiter: (1) lohnt vorbeugendes Ersetzen (Weibull-Lebensdauer), (2) was wäre der exakt sichtbare Verschleiß wert, (3) was holen Regeln und ein
Bayes-Filter aus einer verrauschten Messung. Daten erfunden; Anwendungsbeispiel, keine Beratung.

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import pandas as pd
import streamlit as st

import wzw_constants as C
import wzw_daten as D
import wzw_evaluation as E
import wzw_mini as M
import wzw_model as Mo
import wzw_pdf_export as PDF
import wzw_presets as P
import wzw_schaetzung as Sch
import wzw_texts as T
import wzw_visualization as V
import wzw_weibull as W
from wzw_layout import dunkles_design, kopf_css
from wzw_texts import de, pct, tausender

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Wann ersetzen? – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=40)
def _erneuerung(beta: float):
    return W.erneuerungsfunktion(beta)


@st.cache_data(show_spinner=False, max_entries=64)
def _lohnt(beta: float, k: int, abstand: float) -> dict:
    return E.analyse_lohnt(beta, k, abstand, _erneuerung(beta))


@st.cache_data(show_spinner=False, max_entries=64)
def _beta_tabelle(k: int) -> list:
    return [E.alter_zeile(beta, k) for beta in E.BETA_TABELLE]


@st.cache_data(show_spinner=False)
def _tabelle_sichtbar() -> list:
    return [{n: v for n, v in z.items()} for z in E.tabelle_sichtbar()]


@st.cache_data(show_spinner="Simuliere Werkzeuge, stimme die Regeln ab und bewerte sie auf neuen Werkzeugen …", max_entries=24)
def _messung(setup: str, sigma: int, seed: int) -> dict:
    return E.analyse_messung(setup, float(sigma), seed)


def _delta(g: float, g_alter: float) -> str:
    """Delta immer als „mein Wert minus Referenz“, mit ASCII-Minus (sonst erkennt Streamlit das Vorzeichen nicht)."""
    r = 100.0 * (g / g_alter - 1.0)
    return f"{r:+.1f}".replace(".", ",").replace("-0,0", "0,0").replace("+0,0", "0,0") + " % gegen Altersplan"


def _tabelle(zeilen: list):
    st.dataframe(pd.DataFrame(zeilen), hide_index=True, width="stretch")


def _pdf_knopf(name: str, daten: bytes):
    st.download_button("📄 Ergebnis als PDF", daten, file_name=f"werkzeugwechsel_{name}.pdf", mime="application/pdf", key=f"pdf_{name}")


def _verdikt(paar):
    art, text = paar
    getattr(st, art)(text)


def _schwelle_text(regel: str, wert: float) -> str:
    if wert == float("inf"):
        return "nie nach dem Merkmal"
    if regel == "filter_risiko":
        return pct(wert, 2)
    return de(wert, 1)


def _regel_zeile(regel: str, r: dict) -> dict:
    """Eine Zeile mit Ergebnis und abgestimmten Größen; c und λ gibt es nur bei den Regeln, die sie benutzen."""
    return {"Regel": C.REGEL_NAMEN[regel], "Kosten je Takt": de(r["g"], 4), "φ": de(r["phi"]), "Schwelle": _schwelle_text(regel, r["schwelle"]),
            "Alterskappe": "keine" if r["kappe"] is None else f"{r['kappe']} Takte", "c je Takt Alter": "–" if r["c"] is None else de(r["c"], 2),
            "λ": "–" if r["lam"] is None else de(r["lam"], 1)}


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in wzw_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🔧 Wann ersetzen? Werkzeugwechsel mit unscharfer Messung")
st.markdown(T.EINLEITUNG)
st.caption(f"{T.HINWEIS}  \n{T.LINIE_BILD}  \n{T.LINIE_HINWEIS}")
st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

P.load_permalink_settings()
P.init_session_state_defaults()

with st.sidebar:
    P.sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    ansicht = st.session_state["reiter"]
    st.header("Werkzeug")
    if ansicht == "lohnt":
        P.regler("beta", st.slider, "Weibull-Form β", C.BETA_MIN, C.BETA_MAX, step=0.1,
                 help="β < 1: fallende Ausfallrate (hazard rate), β = 1: konstant, β > 1: steigend (Verschleiß).")
        P.regler("abstand", st.slider, "Ersatzabstand T (Weibull-Skalen)", C.ABSTAND_MIN, C.ABSTAND_MAX, step=0.05,
                 help="Senkrechte Linie im Diagramm; die Kosten bei diesem Abstand stehen in den Kennzahlen.")
    else:
        P.regler("setup", st.selectbox, "Verschleiß-Setup", list(C.SETUPS), format_func=T.setup_name,
                 help="Mittlerer Zuwachs 3 je Takt, Bruch bei 60. S1 bis S3 unterscheiden sich in der Streuung der Zuwächse; S4 hat zwei verdeckte Klassen.")
    st.header("Kosten")
    if ansicht == "lohnt":
        P.regler("kw", st.slider, "Bruchkosten k (geplanter Wechsel = 1)", C.KW_MIN, C.KW_MAX)
    else:
        P.regler("k", st.select_slider, "Bruchkosten k (geplanter Wechsel = 1)", options=list(C.K_WERTE),
                 help="Ein Bruch kostet das k-Fache eines geplanten Wechsels (mit Ausschuss und Aufräumen als ein Betrag).")
    if ansicht == "messung":
        st.header("Messung")
        P.regler("sigma", st.slider, "Messfehler σ (Verschleißeinheiten)", C.SIGMA_MIN, C.SIGMA_MAX,
                 help="Standardabweichung des Gauß-Fehlers je Messwert; 0 = der Verschleiß ist exakt sichtbar.")
        sdx_ = Mo.streuung_sdx(st.session_state["setup"])
        if sdx_ is None:
            st.caption("S4 hat zwei Klassen; die Normierung auf die Streuung sd(X) gibt es hier nicht.")
        else:
            st.caption(f"Das sind {de(st.session_state['sigma'] / sdx_, 1)} × Streuung sd(X) = {de(sdx_, 1)} dieses Setups.")
        P.regler("seed", st.number_input, "Zufalls-Seed", 0, C.SEED_MAX, step=1)
        st.button("🎲 Neue Werkzeuge (neuer Zufalls-Seed)", width="stretch", on_click=P.randomize_seed)

P.regler("reiter", st.segmented_control, "Ansicht", list(C.REITER), format_func=C.REITER_NAMEN.get, label_visibility="collapsed")
reiter = st.session_state["reiter"]
P.sync_query_params()

s = st.session_state
setup, k = s["setup"], int(s["k"])
lauf = None

# =============================================================================================================================================
if reiter == "lohnt":
    beta, kw, abstand = float(s["beta"]), int(s["kw"]), float(s["abstand"])
    a = _lohnt(beta, kw, abstand)
    st.markdown("## 🎯 Ergebnis")
    st.caption("Anderes, einfacheres Modell als in den Reitern 2 und 3: stetige Lebensdauer, Weibull mit Skala 1 und Form β, kein Verschleißverlauf.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Nur bei Bruch wechseln", de(a["g_nie"], 3), help="Kosten je Zeit, geplanter Wechsel = 1.")
    m2.metric("Bester Altersplan", de(a["g"], 3), delta="nie vorbeugen" if a["T"] is None else f"Alter {de(a['T'], 2)}", delta_color="off")
    m3.metric(f"Altersplan mit T = {de(abstand, 2)}", de(a["alter_bei_abstand"], 3))
    m4.metric("Bester Blockplan", de(a["block_g"], 3), delta="nie vorbeugen" if a["block_T"] is None else f"Abstand {de(a['block_T'], 2)}",
              delta_color="off")
    st.plotly_chart(V.build_weibull(a), width="stretch", key="weibull_chart")
    st.caption(f"Altersersatz: wechseln im Alter T, bei Bruch früher. Blockersatz: wechseln alle T, ohne Blick auf das Alter (bei T = {de(abstand, 2)}: "
               f"{de(a['block_bei_abstand'], 3)}). Mittlere Lebensdauer {de(a['mittlere_dauer'], 3)}, Variationskoeffizient {de(a['vk'], 3)}.")
    kern = E.verdict_vorbeugen(beta, kw, a["ersparnis"], a["T"], a["block_T"], a["block_aufpreis"])
    zeilen = _beta_tabelle(kw)
    tabellenverdikt = E.verdict_beta_tabelle(zeilen)
    _pdf_knopf("lohnt", PDF.bericht(
        "Lohnt Vorbeugen?", f"Weibull-Form beta = {de(beta, 1)}, Bruchkosten k = {kw}, Ersatzabstand T = {de(abstand, 2)}",
        [("Nur bei Bruch (Kosten je Zeit)", de(a["g_nie"], 3)), ("Bester Altersplan", de(a["g"], 3)),
         ("Ersparnis", pct(a["ersparnis"], 2)), ("Bester Blockplan", de(a["block_g"], 3))],
        [kern[1], tabellenverdikt[1]]))

    st.markdown("## ❓ Kernfrage 1: Lohnt es überhaupt, vor dem Bruch zu wechseln?")
    _verdikt(kern)

    st.markdown("## 🔬 Experiment 1: Ohne steigende Ausfallrate kein Vorbeugen")
    st.markdown(f"Dieselben Bruchkosten k = {kw}, verschiedene Formen β. „Ersparnis“ heißt: bester Altersplan gegenüber „nur bei Bruch“.")
    _tabelle([{"β": de(z["beta"], 1), "bestes Ersatzalter": "nie" if z["T"] is None else de(z["T"], 2), "Kosten je Zeit": de(z["g"], 3),
               "Ersparnis": pct(z["ersparnis"], 2)} for z in zeilen])
    _verdikt(tabellenverdikt)

# =============================================================================================================================================
elif reiter == "sichtbar":
    ref = E.bezug(setup, k)
    tabelle = _tabelle_sichtbar()
    st.markdown("## 🎯 Ergebnis")
    st.caption("Zustandsbasierte Instandhaltung (condition-based maintenance) im günstigsten Fall: der Verschleiß wird nach jedem Takt exakt gesehen.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Nur bei Bruch (Kosten je Takt)", de(ref["g_nur_bruch"], 4))
    m2.metric(f"Bester Altersplan (nach {ref['T_alter']} Takten)", de(ref["g_alter"], 4))
    m3.metric("Sichtbarer Verschleiß", de(ref["g_orakel"], 4), delta=_delta(ref["g_orakel"], ref["g_alter"]), delta_color="inverse")
    takte = ref["orakel"]["laenge"]
    m4.metric("Takte je Werkzeug", de(takte, 1), help=f"Bei 2 Minuten je Takt etwa alle {de(takte * C.MINUTEN_JE_TAKT, 0)} Minuten ein Wechsel.")
    st.plotly_chart(V.build_orakel(ref), width="stretch", key="orakel_chart")
    st.caption("Links: je Takt seit dem letzten Wechsel der Verschleiß, ab dem gewechselt wird (exakt per dynamischer Programmierung). "
               f"Bei sichtbarem Verschleiß kommt es im Mittel alle {de(takte, 1)} Takte zu einem Wechsel oder Bruch.")
    kern = E.verdict_sichtbar_kern(setup, k, ref["g_alter"], ref["g_orakel"])
    verdikt = E.verdict_sichtbar(setup, k, ref["ersparnis_orakel"], ref["T_alter"], tabelle)
    _pdf_knopf("sichtbar", PDF.bericht(
        "Verschleiß sichtbar", f"Setup {T.setup_name(setup)}, Bruchkosten k = {k}",
        [("Nur bei Bruch (Kosten je Takt)", de(ref["g_nur_bruch"], 4)), ("Altersplan", de(ref["g_alter"], 4)),
         ("Sichtbarer Verschleiß", de(ref["g_orakel"], 4)), ("Ersparnis gegen Altersplan", pct(ref["ersparnis_orakel"]))],
        [kern[1], verdikt[1]]))

    st.markdown("## ❓ Kernfrage 2: Was wäre es wert, den Verschleiß genau zu sehen?")
    _verdikt(kern)

    st.markdown("## 🔬 Experiment 2: Was ist der genaue Verschleiß wert?")
    st.plotly_chart(V.build_takte(ref), width="stretch", key="takte_chart")
    _tabelle([{"Setup": z["setup"], "k": z["k"], "Altersplan nach": f"{z['T_alter']} Takten", "Altersplan gegen nur Bruch": pct(z["ersparnis_alter"]),
               "sichtbarer Verschleiß gegen Altersplan": pct(z["ersparnis_orakel"])} for z in tabelle])
    _verdikt(verdikt)

# =============================================================================================================================================
else:
    sigma, seed = int(s["sigma"]), int(s["seed"])
    lauf = _messung(setup, sigma, seed)
    j = lauf["je_k"][k]
    regeln = j["regeln"]
    sdx = Mo.streuung_sdx(setup)
    g_alter, g_orakel = j["g_alter"], j["g_orakel"]
    roh, kappe, plus, flt = regeln["roh"], regeln["roh_alter"], regeln["roh_plus"], regeln["filter_risiko"]
    alle_phi = {r: regeln[r]["phi"] for r in C.REGELN}
    beste_name = E.beste_einfache(alle_phi)
    beste = regeln[beste_name]
    st.markdown("## 🎯 Ergebnis")
    oben = st.columns(3)
    oben[0].metric("Altersplan (Kosten je Takt)", de(g_alter, 4), help=f"Wechsel nach {j['T_alter']} Takten, ohne Messung.")
    oben[1].metric("Rohwert ohne Alter", de(roh["g"], 4), delta=_delta(roh["g"], g_alter), delta_color="inverse")
    oben[2].metric("Rohwert mit Alterskappe", de(kappe["g"], 4), delta=_delta(kappe["g"], g_alter), delta_color="inverse")
    unten = st.columns(3)
    unten[0].metric("Beste Regel ohne Modell", de(beste["g"], 4), delta=_delta(beste["g"], g_alter), delta_color="inverse",
                    help=f"Hier „{C.REGEL_NAMEN[beste_name]}“: die billigste der {len(C.EINFACH)} Regeln ohne Verschleißmodell auf den "
                         "Bewertungs-Werkzeugen (im Nachhinein gewählt, also eher zugunsten dieser Regeln).")
    unten[1].metric("Filter-Risiko", de(flt["g"], 4), delta=_delta(flt["g"], g_alter), delta_color="inverse")
    unten[2].metric("Sichtbarer Verschleiß", de(g_orakel, 4), delta=_delta(g_orakel, g_alter), delta_color="inverse",
                    help="Untere Schranke: der Verschleiß wird exakt gesehen.")
    st.caption(
        f"Anteil φ (1 = wie bei sichtbarem Verschleiß, 0 = wie der Altersplan, negativ = teurer): ohne Alter {de(roh['phi'])}, "
        f"mit Alterskappe {de(kappe['phi'])}, beste Regel ohne Modell („{C.REGEL_NAMEN[beste_name]}“) {de(beste['phi'])}, "
        f"Filter-Risiko {de(flt['phi'])}. Bewertet auf {tausender(C.N_BEWERT)} neuen Werkzeugen, "
        f"abgestimmt auf {tausender(C.N_ABSTIMM)} anderen (andere Zufalls-Seeds). Mit dem Filter endet ein Werkzeug im Mittel nach "
        f"{de(flt['takte'], 1)} Takten (etwa alle {de(flt['takte'] * C.MINUTEN_JE_TAKT, 0)} Minuten), davon {pct(flt['anteil_bruch'])} durch Bruch."
    )
    live = {"roh": roh["phi"], "roh_alter": kappe["phi"], "filter_risiko": flt["phi"], "einfach": beste["phi"]}
    sweep = D.lade("sweep")
    st.plotly_chart(V.build_sweep(sweep, setup, k, sigma, live), width="stretch", key="sweep_chart")
    seeds_text = ", ".join(str(x) for x in sweep["meta"]["seeds"])
    st.caption(f"Linien: vorgerechnet (Mittel über die Zufalls-Seeds {seeds_text}, je {tausender(sweep['meta']['n_abstimm'])} Werkzeuge zum Abstimmen "
               f"und {tausender(sweep['meta']['n_bewert'])} zum Bewerten). Kreuze: diese Messung. Unter −2,5 ist die Achse abgeschnitten.")

    kern = E.verdict_kern_messung(setup, k, sigma, sdx, flt["phi"], beste_name, beste["phi"], roh["phi"], kappe["phi"], g_alter, flt["g"],
                                  beste["g"])
    falle = E.verdict_falle(setup, k, sigma, sdx, g_alter, roh["g"], roh["phi"], kappe["phi"], kappe["kappe"], plus["phi"], flt["phi"])
    gedaechtnis = E.verdict_gedaechtnis(setup, k, sigma, sdx, g_alter, flt["g"], alle_phi, beste["g"])
    _pdf_knopf("messung", PDF.bericht(
        "Nur eine Messung", f"Setup {T.setup_name(setup)}, k = {k}, sigma = {sigma}, Zufalls-Seed {seed}",
        [("Altersplan (Kosten je Takt)", de(g_alter, 4)), ("Sichtbarer Verschleiß", de(g_orakel, 4))],
        [kern[1], falle[1], gedaechtnis[1]],
        [["Regel", "Kosten je Takt", "phi"]] + [[C.REGEL_NAMEN[r], de(regeln[r]["g"], 4), de(regeln[r]["phi"])] for r in C.REGELN]))

    st.markdown("## ❓ Kernfrage 3: Was bleibt davon mit einem verrauschten Sensor, und welche Regel holt es?")
    _verdikt(kern)

    # --- Experiment 3 -------------------------------------------------------------------------------------------------------------------------
    st.markdown("## 🔬 Experiment 3: Die Falle „Mit Messung brauche ich das Alter nicht“")
    name = st.segmented_control("Wie die Schwelle auf dem letzten Messwert das Alter benutzt", list(E.FALLE_REGELN),
                                format_func=E.FALLE_REGELN.get, default="roh", key="e3_alter") or "roh"
    leer = {"Schwelle": "–", "c je Takt Alter": "–", "λ": "–"}
    _tabelle([
        {"Regel": "Altersplan", "Kosten je Takt": de(g_alter, 4), "φ": de(0.0), **leer, "Alterskappe": f"{j['T_alter']} Takte"},
        _regel_zeile(name, regeln[name]),
        {"Regel": "sichtbarer Verschleiß", "Kosten je Takt": de(g_orakel, 4), "φ": de(1.0), **leer, "Alterskappe": "–"},
    ])
    if name == "roh_plus":
        st.caption("Hier vergleicht die Regel „Messwert + c × Takt“ mit der Schwelle; die Bilder darunter zeigen die rohen Messwerte.")
    beispiele = lauf["beispiele"][name][k]
    links, rechts = st.columns(2)
    links.plotly_chart(V.build_beispiel(beispiele[0], f"Werkzeug {beispiele[0]['index'] + 1}: zu früh gewechselt?"), width="stretch",
                       key=f"beispiel_a_{name}")
    rechts.plotly_chart(V.build_beispiel(beispiele[1], f"Werkzeug {beispiele[1]['index'] + 1}: zu spät?"), width="stretch", key=f"beispiel_b_{name}")
    st.caption("Zwei ausgesuchte, nicht typische Werkzeuge, gesucht unter den ersten 2.000 der Bewertung: das erste, das die Regel bei weniger als "
               "halbem Verschleiß wechselt, und das erste, das sie brechen lässt (gibt es keines, das erste bzw. zweite Werkzeug). Strich-Punkt-Linie: "
               "der Takt, in dem es ohne Wechsel bricht.")
    _verdikt(falle)
    spanne = D.nullpunkt_spanne_sd("roh")
    st.caption(
        f"Aus der vorgerechneten Messreihe (S1 bis S3, k = 3, 10, 30, die {len(sweep['meta']['sigmas'])} vorgerechneten σ): ohne Alter wird die "
        f"Rohwert-Schwelle ab σ ≈ {de(spanne[0])} bis {de(spanne[1])} × sd(X) teurer als der Altersplan. Oberhalb von 1,7 × sd(X) liegt das größte "
        f"Zellmittel mit Alterskappe bei {pct(D.max_regel_ab('roh_alter', 1.7), 0)} der Lücke, als „Rohwert plus Alter“ bei "
        f"{pct(D.max_regel_ab('roh_plus', 1.7), 0)}; oberhalb von 2,1 × sd(X) bei {pct(D.max_regel_ab('roh_alter', 2.1), 0)} bzw. "
        f"{pct(D.max_regel_ab('roh_plus', 2.1), 0)}. Zwischen den vorgerechneten σ und mit anderen Zufalls-Seeds kommt etwas mehr vor."
    )

    # --- Experiment 4 -------------------------------------------------------------------------------------------------------------------------
    st.markdown("## 🔬 Experiment 4: Gedächtnis und Alter, mit und ohne Modell")
    st.markdown(f"Was holt der **Bayes-Filter** über die Regeln hinaus, die kein Verschleißmodell kennen? Das Verdikt am Ende dieses Experiments "
                f"vergleicht ihn mit der besten der {len(C.EINFACH)} Regeln ohne Modell.")
    auswahl = st.multiselect("Regeln im Vergleich (höchstens vier)", list(C.EXP4_OPTIONEN), default=list(C.EXP4_STANDARD),
                             max_selections=C.EXP4_MAX, format_func=C.REGEL_NAMEN.get, key="e4_regeln")
    if auswahl:
        st.plotly_chart(V.build_balken_phi(auswahl, [regeln[x]["phi"] for x in auswahl]), width="stretch", key="e4_balken")
        _tabelle([{"Regel": C.REGEL_NAMEN[x], "Was sie tut": C.REGEL_ERKLAERUNG[x]} for x in auswahl])
    else:
        st.info("Bitte mindestens eine Regel wählen.")
    p = lauf["posterior"][k]
    st.markdown(f"**Was der Filter sieht** (Werkzeug {p['index'] + 1} der Bewertung: das erste, das mindestens 12 Takte lebt).")
    st.plotly_chart(V.build_posterior(p), width="stretch", key="posterior_chart")
    if p["wechsel"] is None:
        handregel = "Bei diesem Werkzeug erreicht das Risiko die Schwelle nicht; es läuft bis zum Bruch."
    else:
        handregel = (f"Bei diesem Werkzeug wechselt die Regel nach Takt {p['wechsel']}: das Risiko ist dort {pct(p['risiko'][p['wechsel'] - 1], 2)}.")
    if flt["schwelle"] != float("inf"):
        st.caption(f"Handregel daraus: Wechsle, sobald die Wahrscheinlichkeit eines Bruchs im nächsten Takt {pct(flt['schwelle'], 2)} erreicht "
                   f"(abgestimmte Schwelle). {handregel}")
    else:
        st.caption(f"Die abgestimmte Schwelle ist „nie“: bei diesen Zahlen lohnt kein Wechsel nach dem Risiko. {handregel}")
    _verdikt(gedaechtnis)

    # --- Experiment 5 -------------------------------------------------------------------------------------------------------------------------
    st.markdown("## 🔬 Experiment 5: Woher kennt der Filter seine Zahlen?")
    st.markdown("Hier kennt der Filter die Parameter **nicht**: mittlerer Zuwachs, Streuung und σ werden per Maximum-Likelihood aus wenigen "
                "Verläufen bis zum Bruch geschätzt. Die Schwelle wird im geschätzten Modell abgestimmt und in der wahren Welt bewertet. "
                "Der Gegenspieler wird genauso behandelt: die Regeln ohne Modell werden auf Werkzeugen desselben geschätzten Modells abgestimmt, "
                "die dort billigste ist die „beste einfache Regel im geschätzten Modell“. Daneben stehen Regeln, die nur die wenigen Verläufe "
                f"benutzen. Vorgerechnet; k = {C.SCHAETZ_K}, nur S1 und S2.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        P.regler("e5_setup", st.selectbox, "Setup (Experiment 5)", list(C.SCHAETZ_SETUPS), format_func=T.setup_name)
    with c2:
        P.regler("e5_sigma", st.select_slider, "σ (Experiment 5)", options=list(C.SCHAETZ_SIGMAS))
    with c3:
        P.regler("e5_n", st.select_slider, "Bruchverläufe", options=list(C.SCHAETZ_N))
    with c4:
        P.regler("e5_historie", st.slider, "Historie Nr. (je ein eigener Zufalls-Seed)", 1, C.SCHAETZ_HISTORIEN)
    es, er, en, eh = s["e5_setup"], int(s["e5_sigma"]), int(s["e5_n"]), int(s["e5_historie"])
    zelle = D.schaetz_zelle(es, er, en)
    hist = zelle["historien"][eh - 1]
    _tabelle([
        {"Parameter": "mittlerer Zuwachs je Takt", "wahr": de(zelle["mu"]), f"geschätzt (Historie {eh})": de(hist["mu"])},
        {"Parameter": "Varianz / Mittel", "wahr": de(zelle["vm"]), f"geschätzt (Historie {eh})": de(hist["vm"])},
        {"Parameter": "σ", "wahr": de(er, 1), f"geschätzt (Historie {eh})": de(hist["sigma"], 1)},
    ])
    st.plotly_chart(V.build_schaetzung(zelle, Sch.VERFAHREN, Sch.VERFAHREN_NAMEN, eh), width="stretch", key="e5_punkte")
    st.caption(f"Je Punkt eine Historie ({C.SCHAETZ_HISTORIEN} je Verfahren), Raute: Historie {eh}. Unter −3 ist die Achse abgeschnitten. Die "
               f"Schätzer der Streuung stoßen bei wenigen Verläufen an ihre untere Grenze {de(Sch.VM_GRENZEN[0])}.")
    _verdikt(E.verdict_schaetzung(es, er, en, D.schaetz_kennzahlen(es, er, en), D.schaetz_kennzahlen(es, er, 20), eh, hist["phi"]["filter"],
                                  hist["phi"]["einfach_modell"]))
    st.caption(f"Einfache Regel in Historie {eh}: „{C.REGEL_NAMEN[hist['einfach']]}“; mit wahren Zahlen: „{C.REGEL_NAMEN[zelle['einfach_wahr']]}“.")

    # --- Experiment 6 -------------------------------------------------------------------------------------------------------------------------
    st.markdown("## 🔬 Experiment 6: Falsches Modell")
    st.markdown(f"Der Filter rechnet mit einem falschen Messfehler oder einer falschen Zuwachsrate. Vorgerechnet; k = {C.FEHL_K}, S1 bis S3.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        P.regler("e6_setup", st.selectbox, "Setup (Experiment 6)", list(C.FEHL_SETUPS), format_func=T.setup_name)
    with c2:
        P.regler("e6_sigma", st.select_slider, "wahres σ (Experiment 6)", options=list(C.FEHL_SIGMAS))
    with c3:
        P.regler("e6_fs", st.select_slider, "angenommenes σ = Faktor × wahres σ", options=list(C.FEHL_FAKTOREN_SIGMA), format_func=lambda x: de(x, 2))
    with c4:
        P.regler("e6_fm", st.select_slider, "angenommener Zuwachs = Faktor × wahrer", options=list(C.FEHL_FAKTOREN_ZUWACHS),
                 format_func=lambda x: de(x, 1))
    P.regler("e6_abst", st.radio, "Abstimmung der Schwelle", ["modell", "wahr"], format_func=C.ABSTIMMUNG_NAMEN.get, horizontal=True)
    fs_, fm_ = float(s["e6_fs"]), float(s["e6_fm"])
    z = D.fehl_zelle(s["e6_setup"], int(s["e6_sigma"]), fs_, fm_)
    richtig = D.fehl_zelle(s["e6_setup"], int(s["e6_sigma"]), 1.0, 1.0)["modell"]["phi"]
    st.plotly_chart(V.build_fehlmodell(z["modell"]["phi"], z["wahr"]["phi"], richtig), width="stretch", key="e6_balken")
    _verdikt(E.verdict_fehlmodell(s["e6_setup"], int(s["e6_sigma"]), fs_, fm_, s["e6_abst"], z["modell"]["phi"], z["wahr"]["phi"], richtig))

st.markdown("---")

# --- Methodenvergleich ---------------------------------------------------------------------------------------------------------------------

with st.expander("🔧 Wie wir das erreichen – vollständiger Methodenvergleich"):
    tab_regeln, tab_exakt, tab_mini = st.tabs(["Alle Regeln", "🧮 Exakt", "Mini-Modell"])
    with tab_regeln:
        st.markdown(f"Neben dem **Altersplan** (ohne Messung) und der Regel mit **sichtbarem Verschleiß** (Orakel) gibt es {len(C.REGELN)} Regeln "
                    f"auf den Messwerten: {len(C.EINFACH)} ohne Verschleißmodell und {len(C.REGELN) - len(C.EINFACH)} mit Bayes-Filter. Jede hat eine "
                    "Schwelle s. „Mit Alterskappe“ wechselt zusätzlich im Alter T; „plus Alter“ zählt c × Takt zum Merkmal dazu und darf außerdem ein "
                    "Alter T haben. c, λ (nur Glättung), s und T werden auf simulierten Werkzeugen gemeinsam gewählt und auf anderen (anderer "
                    "Zufalls-Seed) bewertet; „nie“ gehört zum Suchraum.")
        if lauf is None:
            _tabelle([{"Regel": C.REGEL_NAMEN[x], "Was sie tut": C.REGEL_ERKLAERUNG[x]} for x in C.REGELN])
            st.caption("Die Zahlen je Regel stehen im Reiter 3.")
        else:
            regeln = lauf["je_k"][k]["regeln"]
            _tabelle([{**_regel_zeile(x, regeln[x]), "Was sie tut": C.REGEL_ERKLAERUNG[x]} for x in C.REGELN])
    with tab_exakt:
        st.markdown("**Orakel (sichtbarer Verschleiß):** dynamische Programmierung über (Takt, Verschleiß), bei S4 mit der bedingten "
                    "Klassenverteilung; Kosten je Takt nach dem Erneuerungs-Belohnungs-Satz (renewal reward theorem), gelöst nach Dinkelbach.")
        if st.button("Exakt rechnen (dynamische Programmierung)", key="exakt_start"):
            st.session_state["exakt_fuer"] = (setup, k)
        if st.session_state.get("exakt_fuer") == (setup, k):
            with st.spinner("Rechne die Rückwärtsrechnung und die Gegenprobe …"):
                ref = Mo.referenz(setup, k)
                modell = Mo.setup_modell(setup)
                proben = None
                if setup in C.HOMOGEN:
                    proben = min((Mo.kosten_wearschwelle(modell, ell, C.CP, k * C.CP), ell) for ell in range(1, C.SCHWELLE_BRUCH + 1))
            m1, m2, m3 = st.columns(3)
            m1.metric("g mit sichtbarem Verschleiß", de(ref["g_orakel"], 6))
            m2.metric("Bester Altersplan", f"nach {ref['T_alter']} Takten")
            if proben is None:
                m3.metric("Gegenprobe", "nur für S1 bis S3")
                st.caption("Bei zwei Klassen ist die Grenze vom Takt abhängig; eine reine Verschleißschwelle ist dann nicht die beste Regel.")
            else:
                m3.metric(f"Beste Schwelle x ≥ {proben[1]} (Gleichungssystem)", de(proben[0], 6))
                st.caption(f"Zweiter Rechenweg: jede reine Verschleißschwelle über ein lineares Gleichungssystem ausgewertet; Abweichung "
                           f"{abs(proben[0] - ref['g_orakel']):.1e}.")
        else:
            st.caption(f"Für {T.setup_name(setup)}, k = {k} noch nicht gerechnet.")
    with tab_mini:
        u = M.uebersicht()
        st.markdown("Ein Werkzeug zum Nachrechnen: Zuwachs 1 oder 2 je Takt (je ½), Bruch ab Verschleiß 5, geplant 1, Bruch 4; Messwert = "
                    "Verschleiß + e mit e = −1, 0, +1 (¼, ½, ¼). Alles exakt in Brüchen, alle Messfolgen aufgezählt.")
        _tabelle([
            {"Regel": "nur bei Bruch", "Kosten je Takt": str(u["nur_bruch"])},
            {"Regel": f"Altersplan (T = {u['T_alter']})", "Kosten je Takt": str(u["alter"])},
            {"Regel": "Rohwert ohne Alter (beste Schwelle y ≥ " + str(u["roh_schwelle"]) + ")", "Kosten je Takt": str(u["roh"])},
            {"Regel": "Rohwert mit Alterskappe", "Kosten je Takt": str(u["roh_alter"])},
            {"Regel": f"Rohwert plus Alter (y + c × Takt ≥ s mit c = {u['plus_c']}, s = {u['plus_s']})", "Kosten je Takt": str(u["roh_plus"])},
            {"Regel": "Filter-Schwelle (zugleich beste Regel über alle Messfolgen)", "Kosten je Takt": str(u["filter"])},
            {"Regel": "sichtbarer Verschleiß", "Kosten je Takt": str(u["orakel"])},
        ])
        plus_gleich = ("„Rohwert plus Alter“ erreicht dieselben Kosten wie der Filter; in diesem kleinen Werkzeug braucht es dafür kein "
                       "Verschleißmodell." if u["roh_plus"] == u["filter"] else "„Rohwert plus Alter“ erreicht den Filter hier nicht.")
        st.caption(f"Der Filter erreicht hier φ = {u['phi_filter']}. Die Rohwert-Regel ohne Alter ist teurer als der Altersplan; mit Alterskappe ist sie "
                   f"bestenfalls der Altersplan. {plus_gleich}")
        _tabelle([{"Messfolge": ", ".join(str(y) for y in z["messfolge"]), "Wahrscheinlichkeit": str(z["p"]),
                   "Posterior Verschleiß": ", ".join(f"{x}: {v}" for x, v in z["posterior"].items()), "Bruchrisiko": str(z["risiko"]),
                   "beste Entscheidung": "wechseln" if z["wechsel"] else "weiter"} for z in M.optimale_tabelle()])

with st.expander("🚧 Wo die Annahmen enden"):
    st.markdown(T.GRENZEN)

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(T.FORMEL_LESEHILFE)
    st.latex(r"X_t = X_{t-1} + Z_t,\quad Z_t \sim \mathrm{NB}(r,p)\ \text{unabhängig},\quad \tau = \min\{t : X_t \ge L\}")
    st.latex(r"y_t = X_t + \sigma\,\varepsilon_t,\quad \varepsilon_t \sim \mathcal N(0,1)\ \text{unabhängig}")
    st.latex(r"g(\text{Regel}) = \frac{c_p\,P(R<\tau) + c_f\,P(R \ge \tau)}{E[\min(R,\tau)]}")
    st.markdown("**Altersersatz** mit Alter T, S(t) = P(τ > t):")
    st.latex(r"g(T) = \frac{c_p\,S(T) + c_f\,(1 - S(T))}{\sum_{t=0}^{T-1} S(t)}")
    st.markdown("**Sichtbarer Verschleiß** (g so, dass der Wert eines neuen Werkzeugs null ist; für S4 mit der Klassenverteilung gegeben (t, x)):")
    st.latex(r"V_t(x) = \min\Big\{c_p,\; -g + c_f\,P(x+Z \ge L) + \sum_{x' < L} P(Z = x'-x)\,V_{t+1}(x')\Big\}")
    st.markdown("**Bayes-Filter** (Vorhersage, Gewichtung mit dem Messwert, Normieren) und Bruchrisiko:")
    st.latex(r"\pi_t(x') \propto \varphi\!\left(\tfrac{y_t - x'}{\sigma}\right) \sum_{x \le x'} \pi_{t-1}(x)\,P(Z = x'-x),\quad x' < L")
    st.latex(r"r_t = \sum_{x < L} \pi_t(x)\,P(x + Z \ge L)")
    st.markdown("**Regeln ohne Modell, „plus Alter“:** Merkmal m_t aus den Messwerten, Gewicht c eines Takts, Schwelle s, Alter T (auch unendlich):")
    st.latex(r"R = \min\big\{t : m_t + c\,t \ge s\ \text{oder}\ t \ge T\big\}")
    st.markdown("m_t ist der letzte Messwert, das Mittel der letzten drei, der Wert der Trendgeraden oder die exponentielle Glättung:")
    st.latex(r"m^{\text{Roh}}_t = y_t,\quad m^{\text{Mittel}}_t = \tfrac{1}{3}(y_t + y_{t-1} + y_{t-2}),\quad "
             r"m^{\text{Trend}}_t = t\,\frac{\sum_{j \le t} j\,y_j}{\sum_{j \le t} j^2},\quad m^{\text{Glatt}}_t = (1-\lambda)\,m^{\text{Glatt}}_{t-1} "
             r"+ \lambda\,y_t,\ m^{\text{Glatt}}_0 = 0")
    st.markdown("**Anteil** zwischen Altersplan (0) und sichtbarem Verschleiß (1):")
    st.latex(r"\varphi = \frac{g_{\text{Alter}} - g_{\text{Regel}}}{g_{\text{Alter}} - g_{\text{sichtbar}}}")
    st.markdown(T.FORMEL_SKIZZE)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
