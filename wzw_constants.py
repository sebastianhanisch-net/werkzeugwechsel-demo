"""Konstanten: Modellannahmen (alle erfunden), Regler-Grenzen, Messeinstellungen, Namen der Regeln, Presets und Farben."""

# --- Modell (Verschleiß) -------------------------------------------------------------------------------------------------------------------
SCHWELLE_BRUCH = 60            # Bruch im ersten Takt mit Verschleiß >= 60 Einheiten
ZUWACHS_MITTEL = 3.0           # mittlerer Zuwachs je Takt in den homogenen Setups
CP = 1.0                       # Kosten eines geplanten Wechsels (Einheit)
K_WERTE = (3, 10, 30)          # Bruchkosten als Vielfaches des geplanten Wechsels
MINUTEN_JE_TAKT = 2            # erfunden, nur für die Anzeige; ändert keine Kennzahl je Takt

# Setups: Zuwachs je Takt ist negativ binomial NB(r; p) mit p = r / (r + Mittel); S4 hat zwei verdeckte Klassen zu je 50 %
SETUPS = {
    "S1": {"name": "gleichmäßig", "r": 3.0, "mittel": (3.0,), "gewichte": (1.0,)},
    "S2": {"name": "mittel (Standard)", "r": 1.0, "mittel": (3.0,), "gewichte": (1.0,)},
    "S3": {"name": "unruhig", "r": 3.0 / 7.0, "mittel": (3.0,), "gewichte": (1.0,)},
    "S4": {"name": "zwei verdeckte Klassen", "r": 3.0, "mittel": (1.8, 4.2), "gewichte": (0.5, 0.5)},
}
HOMOGEN = ("S1", "S2", "S3")

TMAX_DP = 140                  # nach so vielen Takten wird in der dynamischen Programmierung zwangsweise gewechselt
TMAX_SIM = 100                 # Länge der simulierten Zyklen (in keinem Setup überlebt ein simuliertes Werkzeug so lange)

# --- Live-Messung in der App (Reiter 3) ---------------------------------------------------------------------------------------------------
N_ABSTIMM = 10000              # Zyklen, auf denen Schwellen und Alterskappen abgestimmt werden
N_BEWERT = 20000               # Zyklen (andere Zufalls-Seeds), auf denen bewertet wird

# --- Vorgerechnete Messreihen (tools/) ----------------------------------------------------------------------------------------------------
SWEEP_SIGMAS = (0, 3, 6, 9, 12, 14, 17, 20, 23, 26, 30, 33, 36, 45, 55, 70)
ZELL_SIGMAS = (0, 3, 6, 9, 14, 20, 30, 45, 70)   # die neun Rauschstufen, über die Zellen gezählt werden
SWEEP_SEEDS = (101, 202, 303)                    # Haupt-Seeds der vorgerechneten Messreihe
SWEEP_N_ABSTIMM = 20000
SWEEP_N_BEWERT = 60000

SCHAETZ_SETUPS = ("S1", "S2")
SCHAETZ_SIGMAS = (9, 20, 30)
SCHAETZ_N = (5, 20, 80)
SCHAETZ_HISTORIEN = 20
SCHAETZ_K = 10
SCHAETZ_SEED = 7001
SCHAETZ_N_ABSTIMM = 10000
SCHAETZ_N_BEWERT = 20000

FEHL_SETUPS = ("S1", "S2", "S3")
FEHL_SIGMAS = (9, 20, 30)
FEHL_FAKTOREN_SIGMA = (0.25, 0.5, 1.0, 2.0, 4.0)
FEHL_FAKTOREN_ZUWACHS = (0.7, 1.0, 1.3)
FEHL_K = 10
FEHL_SEED = 8101
FEHL_N_ABSTIMM = 20000
FEHL_N_BEWERT = 60000

# --- Regeln --------------------------------------------------------------------------------------------------------------------------------
# Regeln ohne Verschleißmodell (die Gegner des Filters)
EINFACH = ("roh", "roh_alter", "roh_plus", "ma3", "ma3_alter", "ma3_plus", "trend", "trend_alter", "trend_plus", "glatt_plus")
REGELN = EINFACH + ("filter_mittel", "filter_risiko")
HAUPTREGEL = "filter_risiko"
REGEL_NAMEN = {
    "roh": "Rohwert ohne Alter",
    "roh_alter": "Rohwert mit Alterskappe",
    "roh_plus": "Rohwert plus Alter",
    "ma3": "Mittel aus 3 ohne Alter",
    "ma3_alter": "Mittel aus 3 mit Alterskappe",
    "ma3_plus": "Mittel aus 3 plus Alter",
    "trend": "Trendgerade ohne Alter",
    "trend_alter": "Trendgerade mit Alterskappe",
    "trend_plus": "Trendgerade plus Alter",
    "glatt_plus": "Glättung plus Alter",
    "filter_mittel": "Filter-Mittel",
    "filter_risiko": "Filter-Risiko",
}
# Suchraum der Regeln „plus Alter“: Gewicht c eines Takts Alter in Verschleißeinheiten (grobes Gitter, danach verfeinert; c = 0 zuerst),
# Glättungsfaktoren und Zahl der Schwellenstufen. Negative Gewichte sind für zwei verdeckte Klassen nötig.
PLUS_GEWICHTE = (0.0,) + tuple(0.25 * 2.0**i for i in range(13)) + (-0.2, -0.4, -0.8, -1.6, -3.2)
GLATT_FAKTOREN = (0.1, 0.2, 0.3, 0.5, 0.7)
PLUS_STUFEN = 400
REGEL_ERKLAERUNG = {
    "roh": "Wechsle, sobald der letzte Messwert eine Schwelle erreicht. Alter und frühere Messwerte werden nicht benutzt.",
    "roh_alter": "Wechsle, sobald der letzte Messwert eine Schwelle erreicht oder das Werkzeug T Takte alt ist. Enthält den reinen Altersplan als Grenzfall.",
    "roh_plus": "Wechsle, sobald „letzter Messwert + c × Alter“ eine Schwelle erreicht (oder, falls es auf den Abstimm-Werkzeugen hilft, das Alter T). "
                "c gibt an, wie viele Verschleißeinheiten ein Takt Alter zählt; c und Schwelle werden gemeinsam gewählt. Kein Verschleißmodell.",
    "ma3": "Wie die Schwelle auf dem Rohwert, aber auf dem Mittel der letzten drei Messwerte (am Anfang aus weniger). Kein Verschleißmodell.",
    "ma3_alter": "Mittel der letzten drei Messwerte mit Schwelle, zusätzlich Alterskappe.",
    "ma3_plus": "Wie „Rohwert plus Alter“, aber mit dem Mittel der letzten drei Messwerte statt des letzten.",
    "trend": "Gerade durch den Ursprung über alle Messwerte dieses Werkzeugs (kleinste Quadrate), Schwelle auf ihrem Wert beim aktuellen Takt. Kein Verschleißmodell.",
    "trend_alter": "Trendgerade mit Schwelle, zusätzlich Alterskappe.",
    "trend_plus": "Wie „Rohwert plus Alter“, aber mit dem Wert der Trendgeraden statt des letzten Messwerts.",
    "glatt_plus": "Exponentielle Glättung (exponential smoothing) aller Messwerte, beginnend bei 0 für das neue Werkzeug: geglättet = (1 − λ) × bisher "
                  "geglättet + λ × Messwert. Wechsle, sobald „geglättet + c × Alter“ eine Schwelle erreicht (oder das Alter T). λ, c, Schwelle und T "
                  "werden gemeinsam gewählt. Kein Verschleißmodell.",
    "filter_mittel": "Bayes-Filter mit Verschleißmodell und σ; Schwelle auf dem erwarteten Verschleiß bei allen bisherigen Messwerten.",
    "filter_risiko": "Bayes-Filter mit Verschleißmodell und σ; Schwelle auf der Wahrscheinlichkeit, dass das Werkzeug im nächsten Takt bricht (Hauptregel).",
}
EXP4_OPTIONEN = ("roh_alter", "roh_plus", "ma3_plus", "trend_plus", "glatt_plus", "filter_mittel", "filter_risiko")
EXP4_STANDARD = ("roh_alter", "roh_plus", "glatt_plus", "filter_risiko")
EXP4_MAX = 4
GLEICHSTAND_PHI = 0.005        # Abstand in φ, unter dem zwei Regeln als gleich gelten

# --- Regler --------------------------------------------------------------------------------------------------------------------------------
REITER = ("lohnt", "sichtbar", "messung")
REITER_NAMEN = {"lohnt": "1 · Lohnt Vorbeugen?", "sichtbar": "2 · Verschleiß sichtbar", "messung": "3 · Nur eine Messung"}
BETA_MIN, BETA_MAX, DEFAULT_BETA = 0.5, 4.0, 2.0
KW_MIN, KW_MAX, DEFAULT_KW = 2, 50, 5
ABSTAND_MIN, ABSTAND_MAX, DEFAULT_ABSTAND = 0.05, 4.0, 0.5
DEFAULT_SETUP = "S2"
DEFAULT_K = 10
SIGMA_MIN, SIGMA_MAX, DEFAULT_SIGMA = 0, 70, 30
SEED_MAX, DEFAULT_SEED = 999999, 1
DEFAULT_E5 = {"setup": "S2", "sigma": 30, "n": 20, "historie": 1}
DEFAULT_E6 = {"setup": "S1", "sigma": 20, "fs": 1.0, "fm": 0.7, "abst": "modell"}
ABSTIMMUNG_NAMEN = {"modell": "im angenommenen Modell", "wahr": "auf der wahren Welt (nur zum Vergleich)"}

# --- Farben --------------------------------------------------------------------------------------------------------------------------------
FARBE = {
    "nur_bruch": "#b0553f",
    "alter": "#7f7f7f",
    "block": "#c08a2e",
    "orakel": "#2F6B65",
    "roh": "#d62728",
    "roh_alter": "#ff9896",
    "roh_plus": "#ff7f0e",
    "ma3": "#9467bd",
    "ma3_alter": "#c5b0d5",
    "ma3_plus": "#7b4ea3",
    "trend": "#8c564b",
    "trend_alter": "#c49c94",
    "trend_plus": "#6b3f35",
    "glatt_plus": "#2ca02c",
    "einfach": "#2ca02c",
    "filter_mittel": "#9ecae1",
    "filter_risiko": "#1f77b4",
    "verschleiss": "#2F6B65",
    "messung": "#d62728",
}

# --- Presets -------------------------------------------------------------------------------------------------------------------------------
PRESETS = {
    "Grundfall: Messfehler knapp 2 × Streuung": {"reiter": "messung", "setup": "S2", "k": 10, "sigma": 30},
    "Guter Sensor": {"reiter": "messung", "setup": "S2", "k": 10, "sigma": 3},
    "Mittlerer Sensor": {"reiter": "messung", "setup": "S2", "k": 10, "sigma": 14},
    "Fast blind": {"reiter": "messung", "setup": "S1", "k": 10, "sigma": 70},
    "Verdeckte Klasse": {"reiter": "messung", "setup": "S4", "k": 10, "sigma": 20},
    "Sensor überschätzt": {"reiter": "messung", "setup": "S1", "k": 10, "sigma": 20,
                           "e6_setup": "S1", "e6_sigma": 20, "e6_fs": 0.25, "e6_fm": 1.0, "e6_abst": "modell"},
    "Wenig Daten": {"reiter": "messung", "setup": "S2", "k": 10, "sigma": 30,
                    "e5_setup": "S2", "e5_sigma": 30, "e5_n": 5, "e5_historie": 1},
    "Verschleiß sichtbar: unruhig": {"reiter": "sichtbar", "setup": "S3", "k": 10},
    "Zufällige Brüche (β = 1)": {"reiter": "lohnt", "beta": 1.0, "kw": 10, "abstand": 0.7},
    "Steigende Ausfallrate (β = 3)": {"reiter": "lohnt", "beta": 3.0, "kw": 10, "abstand": 0.4},
}
PRESET_HELP = {
    "Grundfall: Messfehler knapp 2 × Streuung": "S2, Bruch = 10 geplante Wechsel, σ = 30. Eine Schwelle auf dem letzten Messwert ohne Alter ist hier teurer als der Altersplan, mit Alterskappe holt sie nur wenig. Eine geglättete Messung oder Trendgerade plus Alter kommt ohne Modell nahe an den Filter.",
    "Guter Sensor": "S2, σ = 3: fast der wahre Verschleiß. Die einfache Schwelle liegt dicht am sichtbaren Verschleiß; Alter und Filter bringen hier kaum etwas dazu.",
    "Mittlerer Sensor": "S2, σ = 14: der letzte Messwert nutzt noch; Glättung plus Alter (ohne Modell) und der Filter holen deutlich mehr und liegen dicht beieinander.",
    "Fast blind": "S1, σ = 70: die Messung sagt fast nichts mehr; Filter und beste einfache Regel holen nur noch wenig.",
    "Verdeckte Klasse": "S4, σ = 20: je zur Hälfte langsam und schnell verschleißende Werkzeuge, die Klasse ist nicht sichtbar. Hier liegt der Filter vor der besten einfachen Regel.",
    "Sensor überschätzt": "Experiment 6: der Filter nimmt ein Viertel des wahren Messfehlers an (S1, σ = 20, Schwelle im angenommenen Modell).",
    "Wenig Daten": "Experiment 5: Parameter aus nur 5 Verläufen bis zum Bruch (S2, σ = 30).",
    "Verschleiß sichtbar: unruhig": "Reiter 2: S3, Bruch = 10 geplante Wechsel, der Verschleiß wird exakt gesehen.",
    "Zufällige Brüche (β = 1)": "Reiter 1: konstante Ausfallrate, Vorbeugen spart nichts.",
    "Steigende Ausfallrate (β = 3)": "Reiter 1: die Ausfallrate steigt, vorbeugender Ersatz lohnt.",
}
