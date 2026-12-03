"""PDF-Export je Reiter (fpdf2, Kernschrift Helvetica): Zeichen außerhalb von Latin-1 werden ersetzt."""

from fpdf import FPDF

ERSATZ = {
    "–": "-", "—": "-", "−": "-", "„": '"', "“": '"', "”": '"', "‚": "'", "‘": "'", "’": "'", "…": "...", "→": "->", "≥": ">=", "≤": "<=",
    "φ": "phi", "σ": "sigma", "β": "beta", "τ": "tau", "π": "pi", "€": "EUR", "≈": "ca. ", "🔧": "", "✓": "ja",
}


def latin1(text: str) -> str:
    """Text so umschreiben, dass die Kernschrift ihn darstellen kann (Markdown-Fettdruck entfällt)."""
    for alt, neu in ERSATZ.items():
        text = text.replace(alt, neu)
    return text.replace("**", "").encode("latin-1", "replace").decode("latin-1")


def bericht(titel: str, einstellungen: str, kennzahlen: list, saetze: list, tabelle: list | None = None) -> bytes:
    """kennzahlen: [(Name, Wert als Text)], saetze: Verdikte, tabelle: [Kopfzeile, Zeile, ...] (alles Text)."""
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()

    def absatz(text: str, groesse: int = 11, fett: bool = False, hoehe: float = 6.0):
        pdf.set_font("Helvetica", "B" if fett else "", groesse)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, hoehe, latin1(text))

    absatz(titel, 15, True, 8)
    absatz(einstellungen, 10)
    absatz("Anwendungsbeispiel, keine Beratung; alle Daten erfunden.", 9)
    pdf.ln(3)
    absatz("Kennzahlen", 12, True, 7)
    for name, wert in kennzahlen:
        absatz(f"{name}: {wert}")
    if tabelle:
        pdf.ln(3)
        pdf.set_font("Helvetica", "", 9)
        breite = (pdf.w - pdf.l_margin - pdf.r_margin) / len(tabelle[0])
        for i, zeile in enumerate(tabelle):
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B" if i == 0 else "", 9)
            for zelle in zeile:
                pdf.cell(breite, 6, latin1(str(zelle)), border=1)
            pdf.ln(6)
    pdf.ln(3)
    absatz("Einordnung", 12, True, 7)
    for satz in saetze:
        absatz(satz)
        pdf.ln(2)
    return bytes(pdf.output())
