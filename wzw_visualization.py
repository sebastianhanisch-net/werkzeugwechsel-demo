"""Plotly-Abbildungen; alle Achsen gesperrt (kein Ziehen oder Zoomen)."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import wzw_constants as C
from wzw_texts import de


def _fest(fig: go.Figure, hoehe: int = 380) -> go.Figure:
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      separators=",.")
    return fig


def build_weibull(a: dict) -> go.Figure:
    """Kosten je Zeit über den Ersatzabstand: Altersersatz, Blockersatz, nur bei Bruch."""
    fig = go.Figure()
    x = a["T_gitter"]
    fig.add_trace(go.Scatter(x=x, y=a["kurve_alter"], name="Altersersatz", line=dict(color=C.FARBE["orakel"], width=3)))
    fig.add_trace(go.Scatter(x=x, y=a["kurve_block"], name="Blockersatz", line=dict(color=C.FARBE["block"], width=2)))
    fig.add_trace(go.Scatter(x=[x[0], x[-1]], y=[a["g_nie"]] * 2, name="nur bei Bruch", line=dict(color=C.FARBE["nur_bruch"], dash="dash")))
    if a["T"] is not None and a["T"] <= x[-1]:
        fig.add_trace(go.Scatter(x=[a["T"]], y=[a["g"]], mode="markers", name="bestes Ersatzalter", marker=dict(size=12, color=C.FARBE["orakel"])))
    fig.add_vline(x=a["abstand"], line=dict(color="gray", width=1, dash="dot"))
    oben = min(float(np.max(a["kurve_alter"][x >= 0.2])), 3.0 * a["g_nie"])
    fig.update_yaxes(range=[0, max(oben, a["g_nie"] * 1.6)], title="Kosten je Zeit (geplanter Wechsel = 1)")
    fig.update_xaxes(title="Ersatzabstand T (in Weibull-Skalen)")
    return _fest(fig)


def build_orakel(ref: dict) -> go.Figure:
    """Links die Wechselgrenze je Takt bei sichtbarem Verschleiß, rechts die drei Kosten je Takt."""
    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38], subplot_titles=("Wechsle ab diesem Verschleiß", "Kosten je Takt"))
    grenze = ref["orakel"]["wechselgrenze"]
    letzte = int(min(len(grenze) - 1, 40))
    t = np.arange(1, letzte + 1)
    fig.add_trace(go.Scatter(x=t, y=grenze[1 : letzte + 1], mode="lines+markers", name="Wechselgrenze (sichtbarer Verschleiß)",
                             line=dict(color=C.FARBE["orakel"], shape="hv")), row=1, col=1)
    fig.add_trace(go.Scatter(x=[1, letzte], y=[C.SCHWELLE_BRUCH] * 2, name="Bruch", line=dict(color=C.FARBE["nur_bruch"], dash="dash")),
                  row=1, col=1)
    namen = ["nur bei Bruch", "Altersplan", "sichtbarer Verschleiß"]
    werte = [ref["g_nur_bruch"], ref["g_alter"], ref["g_orakel"]]
    fig.add_trace(go.Bar(x=namen, y=werte, text=[de(w, 3) for w in werte], textposition="outside", showlegend=False,
                         marker_color=[C.FARBE["nur_bruch"], C.FARBE["alter"], C.FARBE["orakel"]]), row=1, col=2)
    fig.update_yaxes(range=[0, C.SCHWELLE_BRUCH + 5], title="Verschleiß", row=1, col=1)
    fig.update_yaxes(range=[0, max(werte) * 1.18], row=1, col=2)
    fig.update_xaxes(title="Takt seit dem Wechsel", row=1, col=1)
    return _fest(fig, 400)


def build_takte(ref: dict) -> go.Figure:
    """Verteilung der Takte je Werkzeug unter der Regel mit sichtbarem Verschleiß (exakt)."""
    o = ref["orakel"]
    p = o["p_wechsel"] + o["p_bruch"]
    letzte = int(np.max(np.flatnonzero(p > 1e-4))) if np.any(p > 1e-4) else len(p) - 1
    t = np.arange(letzte + 1)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=t, y=o["p_wechsel"][: letzte + 1], name="geplant gewechselt", marker_color=C.FARBE["orakel"]))
    fig.add_trace(go.Bar(x=t, y=o["p_bruch"][: letzte + 1], name="gebrochen", marker_color=C.FARBE["nur_bruch"]))
    if ref["T_alter"] is not None:
        fig.add_vline(x=ref["T_alter"], line=dict(color=C.FARBE["alter"], dash="dot"), annotation_text="Altersplan")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Takte je Werkzeug")
    fig.update_yaxes(title="Wahrscheinlichkeit")
    return _fest(fig, 320)


def build_sweep(daten: dict, setup: str, k: int, sigma: int, live: dict) -> go.Figure:
    """phi über sigma aus der vorgerechneten Messreihe (Mittel der Haupt-Seeds); die aktuelle Live-Messung als Punkte.

    „beste einfache Regel“ ist je Rauschstufe das größte Mittel über die Regeln ohne Verschleißmodell."""
    sigmas = daten["meta"]["sigmas"]
    fig = go.Figure()

    def mittel(regel: str) -> list:
        return [float(np.mean(daten["zellen"][setup][str(s)][str(k)][regel]["phi"])) for s in sigmas]

    linien = (
        ("roh", C.REGEL_NAMEN["roh"], mittel("roh"), "solid"),
        ("roh_alter", C.REGEL_NAMEN["roh_alter"], mittel("roh_alter"), "solid"),
        ("filter_risiko", C.REGEL_NAMEN["filter_risiko"], mittel("filter_risiko"), "solid"),
        ("einfach", "beste einfache Regel", [max(werte) for werte in zip(*(mittel(r) for r in C.EINFACH))], "dash"),
    )
    for schluessel, name, werte, strich in linien:
        fig.add_trace(go.Scatter(x=sigmas, y=werte, name=name, mode="lines+markers", line=dict(color=C.FARBE[schluessel], width=3, dash=strich)))
        fig.add_trace(go.Scatter(x=[sigma], y=[live[schluessel]], mode="markers", showlegend=False,
                                 marker=dict(size=13, symbol="x", color=C.FARBE[schluessel]), name=f"{name} (diese Messung)"))
    fig.add_hline(y=0, line=dict(color=C.FARBE["alter"], width=2), annotation_text="Altersplan")
    fig.add_hline(y=1, line=dict(color=C.FARBE["orakel"], width=1, dash="dash"), annotation_text="sichtbarer Verschleiß")
    unten = min(-0.5, max(-2.5, min(float(np.mean(daten["zellen"][setup][str(s)][str(k)]["roh"]["phi"])) for s in sigmas) - 0.1))
    fig.update_yaxes(range=[unten, 1.15], title="Anteil φ")
    fig.update_xaxes(title="Messfehler σ (Verschleißeinheiten)")
    return _fest(fig, 420)


def build_beispiel(b: dict, titel: str) -> go.Figure:
    """Ein Werkzeug: wahrer Verschleiß, Messpunkte, Wechsel der Regel und des Altersplans, Bruch."""
    t = np.arange(1, len(b["x"]) + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=b["x"], name="wahrer Verschleiß", line=dict(color=C.FARBE["verschleiss"], width=3)))
    fig.add_trace(go.Scatter(x=t[: len(b["y"])], y=b["y"], mode="markers", name="Messwert", marker=dict(color=C.FARBE["messung"], size=7)))
    fig.add_hline(y=C.SCHWELLE_BRUCH, line=dict(color=C.FARBE["nur_bruch"], dash="dash"), annotation_text="Bruch")
    if b["wechsel_regel"] is not None:
        fig.add_vline(x=b["wechsel_regel"], line=dict(color=C.FARBE["roh"], width=2), annotation_text="Regel wechselt")
    if b["wechsel_alter"] is not None:
        fig.add_vline(x=b["wechsel_alter"], line=dict(color=C.FARBE["alter"], width=2, dash="dot"), annotation_text="Altersplan",
                      annotation_position="bottom right")
    fig.add_vline(x=b["tau"], line=dict(color=C.FARBE["nur_bruch"], width=1, dash="dashdot"))
    fig.update_layout(title=dict(text=titel, font=dict(size=14)))
    fig.update_xaxes(title="Takt", range=[0, max(b["tau"], b["wechsel_regel"] or 0) + 1])
    fig.update_yaxes(title="Verschleiß")
    fig = _fest(fig, 340)
    fig.update_layout(margin=dict(t=70), legend=dict(orientation="h", y=-0.25, yanchor="top"))
    return fig


def build_balken_phi(regeln: list, phi: list) -> go.Figure:
    """phi je ausgewählter Regel; 0 = Altersplan, 1 = sichtbarer Verschleiß."""
    fig = go.Figure(go.Bar(x=[C.REGEL_NAMEN[r] for r in regeln], y=phi, marker_color=[C.FARBE[r] for r in regeln],
                           text=[de(v) for v in phi], textposition="outside"))
    fig.add_hline(y=0, line=dict(color=C.FARBE["alter"], width=2), annotation_text="Altersplan")
    fig.update_yaxes(range=[min(-0.2, min(phi, default=0.0) - 0.15), 1.15], title="Anteil φ")
    return _fest(fig, 340)


def build_posterior(p: dict) -> go.Figure:
    """Oben der Posterior über den Verschleiß je Takt (Farbe = Wahrscheinlichkeit), unten das Bruchrisiko mit der Schwelle der Filter-Risiko-Regel."""
    t = np.arange(1, len(p["x"]) + 1)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.08)
    fig.add_trace(go.Heatmap(x=t, y=np.arange(C.SCHWELLE_BRUCH), z=np.asarray(p["p"]).T, colorscale="Blues", showscale=False,
                             hovertemplate="Takt %{x}, Verschleiß %{y}: %{z:.3f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=p["x"], name="wahrer Verschleiß", line=dict(color=C.FARBE["verschleiss"], width=3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=p["mittel"], name="Filter-Mittel", line=dict(color=C.FARBE["filter_risiko"], dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=p["y"], mode="markers", name="Messwert", marker=dict(color=C.FARBE["messung"], size=6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=p["risiko"], name="Bruchrisiko im nächsten Takt", line=dict(color=C.FARBE["nur_bruch"])), row=2, col=1)
    if np.isfinite(p["schwelle"]):
        fig.add_trace(go.Scatter(x=[1, len(t)], y=[p["schwelle"]] * 2, name="Schwelle der Regel", line=dict(color="gray", dash="dot")), row=2, col=1)
    if p["wechsel"] is not None:
        fig.add_vline(x=p["wechsel"], line=dict(color=C.FARBE["filter_risiko"], width=2))
    fig.update_yaxes(title="Verschleiß", range=[0, C.SCHWELLE_BRUCH], row=1, col=1)
    fig.update_yaxes(title="Risiko", type="log", range=[-5, 0], row=2, col=1)
    fig.update_xaxes(title="Takt", row=2, col=1)
    fig = _fest(fig, 520)
    fig.update_layout(legend=dict(orientation="h", y=-0.14, yanchor="top"), margin=dict(t=20))
    return fig


def build_schaetzung(zelle: dict, verfahren: tuple, namen: dict, nr: int) -> go.Figure:
    """phi je Historie und Verfahren; die gewählte Historie ist hervorgehoben, die Linie bei phi_wahr gilt für wahre Parameter."""
    farben = {"filter": C.FARBE["filter_risiko"], "einfach_modell": C.FARBE["einfach"], "roh_plus_modell": C.FARBE["roh_plus"],
              "glatt_plus_modell": C.FARBE["ma3_plus"], "roh_alter_modell": C.FARBE["roh_alter"], "roh_alter": C.FARBE["roh"],
              "alter_empirisch": C.FARBE["alter"], "alter_weibull": C.FARBE["block"]}
    fig = go.Figure()
    n = len(zelle["historien"])
    for v in verfahren:
        werte = [h["phi"][v] for h in zelle["historien"]]
        fig.add_trace(go.Box(y=werte, name=namen[v], boxpoints="all", jitter=0.4, pointpos=0, marker=dict(color=farben[v], size=6),
                             line=dict(color=farben[v]), customdata=list(range(1, n + 1)), hovertemplate="Historie %{customdata}: %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[namen[v]], y=[werte[nr - 1]], mode="markers", marker=dict(size=14, symbol="diamond-open", color="black"),
                                 showlegend=False, hovertemplate=f"Historie {nr}: %{{y:.2f}}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=C.FARBE["alter"], width=2), annotation_text="wahrer Altersplan")
    fig.add_hline(y=zelle["phi_wahr"], line=dict(color=C.FARBE["filter_risiko"], dash="dash"), annotation_text="Filter mit wahren Zahlen")
    unten = min(h["phi"][v] for h in zelle["historien"] for v in verfahren)
    fig.update_yaxes(range=[max(unten, -3.0) - 0.15, 1.05], title="Anteil φ")
    fig.update_xaxes(tickangle=-35)
    fig = _fest(fig, 520)
    fig.update_layout(showlegend=False)
    return fig


def build_fehlmodell(phi_modell: float, phi_wahr: float, phi_richtig: float) -> go.Figure:
    namen = ["Schwelle im angenommenen Modell", "Schwelle auf der wahren Welt nachgestimmt", "richtiges Modell"]
    werte = [phi_modell, phi_wahr, phi_richtig]
    fig = go.Figure(go.Bar(x=namen, y=werte, text=[de(v) for v in werte], textposition="outside",
                           marker_color=[C.FARBE["filter_risiko"], C.FARBE["filter_mittel"], C.FARBE["orakel"]]))
    fig.add_hline(y=0, line=dict(color=C.FARBE["alter"], width=2), annotation_text="Altersplan")
    fig.update_yaxes(range=[min(-0.2, min(werte) - 0.25), 1.05], title="Anteil φ")
    return _fest(fig, 330)
