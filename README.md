# Wann ersetzen? Werkzeugwechsel mit unscharfer Messung – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-werkzeugwechsel-demo.streamlit.app/)**

Fall-Demo für die Website „Sebastian Hanisch – Operations Research und Machine Learning“ (`demos.html`). An **Station 3** einer erfundenen Fertigungslinie verschleißt ein Werkzeug. Ein geplanter Wechsel kostet 1 Einheit, ein Bruch das k-Fache (k = 3, 10 oder 30). Nach jedem Teil liegt nur ein **verrauschter Messwert** des Verschleißes vor. Verglichen werden ein **Altersersatz** (age replacement) ohne Messung, einfache Regeln auf den Messwerten (mit und ohne Alter), ein **Bayes-Filter** mit Verschleißmodell und, als Schranke, die beste Regel bei **sichtbarem Verschleiß**.

Anwendungsbeispiel, keine Beratung; alle Daten erfunden, keine Betriebs- oder Kundenangaben.

Kurz: Eine Schwelle nur auf dem letzten Messwert, **die das Alter ignoriert**, wird bei großem Messfehler teurer als der reine Altersplan. **Mit Alterskappe** (zusätzlich spätestens nach T Takten wechseln) verliert sie so gut wie nicht mehr, holt bei sehr großem Messfehler aber nur wenig. Eine Regel ohne Verschleißmodell, die die Messwerte **glättet** (oder eine Gerade durch sie legt) und **das Alter dazuzählt**, holt in den Setups ohne verdeckte Klasse (S1 bis S3) fast so viel wie der **Bayes-Filter**: In den 81 Zellen liegt der Filter höchstens 0,022 in φ vor der besten einfachen Regel, je Takt kostet sie höchstens 1,2 % mehr. Mit zwei verdeckten Klassen (S4) liegt der Filter weiter vorn: im Median 0,025, höchstens 0,107 in φ (je Takt bis 8,4 % Kosten). Voraussetzungen: Der Filter kennt Modell und Messfehler; die einfachen Regeln werden auf 20.000 Werkzeugen der wahren Welt abgestimmt.

## Warum dieses Problem

„Mit Sensor wissen wir, wann gewechselt werden muss“ klingt selbstverständlich. Ob eine Messung hilft, hängt aber davon ab, wie stark sie rauscht, ob und wie die Regel das Alter benutzt, ob sie frühere Messwerte zusammenfasst und ob sie weiß, wie Verschleiß wächst. Die Demo stellt drei Fragen nacheinander: Lohnt es überhaupt, vor dem Bruch zu wechseln? Was wäre es wert, den Verschleiß genau zu sehen? Was bleibt davon mit einem verrauschten Sensor, und welche Regel holt es?

## Modell

**Verschleiß** (Reiter 2 und 3): X_0 = 0, X_t = X_(t−1) + Z_t mit unabhängigen, negativ binomialen Zuwächsen Z_t ~ NB(r; p), ganzzahlig. Das Werkzeug bricht im ersten Takt mit X_t ≥ 60. Entschieden wird nach jedem überlebten Takt: weiter oder wechseln. Ein Takt ist ein Teil an Station 3, für die Anzeige 2 Minuten. Vier Setups mit mittlerem Zuwachs 3 bzw. zwei Klassen:

| Setup | Zuwachs | mittlere Lebensdauer (Takte) | Variationskoeffizient | sd(X) |
|---|---|---|---|---|
| S1 gleichmäßig | NB(3; 0,5) | 20,67 | 0,177 | 11,14 |
| S2 mittel (Standard) | NB(1; 0,25) | 21,00 | 0,246 | 15,87 |
| S3 unruhig | NB(3/7; 0,125) | 21,67 | 0,336 | 22,80 |
| S4 zwei verdeckte Klassen | r = 3, Mittel 1,8 oder 4,2, je 50 % | 24,48 | 0,428 | – |

sd(X) = √(mittlere Lebensdauer × Varianz eines Zuwachses) dient als Maßstab für den Messfehler (nur S1 bis S3).

**Messung:** y_t = X_t + σ·ε_t mit unabhängigem, standardnormalem ε_t.

**Kostenmaß:** Kosten je Takt g = erwartete Kosten je Werkzeug / erwartete Takte je Werkzeug (Erneuerungs-Belohnungs-Satz, renewal reward theorem), nicht das Mittel der Quotienten je Werkzeug.

**Anteil φ** = (g_Altersplan − g_Regel) / (g_Altersplan − g_sichtbar): 1 = so gut wie bei sichtbarem Verschleiß, 0 = wie der Altersplan, negativ = teurer als der Altersplan.

**Weibull-Teil** (Reiter 1): ein anderes, einfacheres Modell mit stetiger Lebensdauer (Skala 1, Form β), Kosten je Zeit, Altersersatz und Blockersatz (block replacement: alle T ohne Blick auf das Alter wechseln). „Nie vorbeugen“ gehört in jedem Fall zum Suchraum.

## Methodik

| Regel | Was sie benutzt |
|---|---|
| Altersplan | nur das Alter; bestes Ersatzalter exakt aus der Überlebensfunktion |
| Rohwert ohne Alter / mit Alterskappe / plus Alter | letzter Messwert, kein Verschleißmodell |
| Mittel aus 3 ohne Alter / mit Alterskappe / plus Alter | Mittel der letzten drei Messwerte, kein Verschleißmodell |
| Trendgerade ohne Alter / mit Alterskappe / plus Alter | Gerade durch den Ursprung über alle Messwerte, kein Verschleißmodell |
| Glättung plus Alter | exponentielle Glättung (exponential smoothing) aller Messwerte, beginnend bei 0, kein Verschleißmodell |
| Filter-Mittel | Bayes-Filter (Vorwärtsfilter eines Hidden-Markov-Modells), Schwelle auf dem erwarteten Verschleiß |
| Filter-Risiko (Hauptregel) | derselbe Filter, Schwelle auf der Wahrscheinlichkeit eines Bruchs im nächsten Takt |
| sichtbarer Verschleiß | beste Regel mit exaktem Verschleiß (Rückwärtsrechnung über Takt und Verschleiß, Kosten je Takt nach Dinkelbach) |

Die drei Formen der Regeln ohne Modell: **ohne Alter** wechselt, sobald Merkmal ≥ s. **Mit Alterskappe** wechselt, sobald Merkmal ≥ s oder das Alter ≥ T. **Plus Alter** wechselt, sobald Merkmal + c × Takt ≥ s oder das Alter ≥ T (T darf „keine“ sein); c = 0 gehört zum Suchraum.

Der Filter ist kein neues Verfahren. Im Experimentteil der App stehen höchstens vier Regeln gleichzeitig; alle zwölf (zehn ohne Modell, zwei mit Filter) stehen unter „Alle Regeln“. „Beste einfache Regel“ heißt: die billigste der zehn Regeln ohne Modell auf den Bewertungs-Werkzeugen. Diese Wahl im Nachhinein begünstigt die einfachen Regeln etwas.

**Abstimmen und Bewerten:** Alle Größen einer Regel (Schwelle, Alterskappe, c, λ) werden gemeinsam auf simulierten Werkzeugen gewählt („nie“ gehört dazu, mit Kappe auch jeder reine Altersplan) und auf **anderen** Werkzeugen mit anderen Zufalls-Seeds bewertet. Messwert-Schwellen reichen bis rund 60 + 6 max(σ, 1) + 13, weil bei großem Rauschen brauchbare Schwellen weit über der Bruchgrenze liegen. Bei „plus Alter“ laufen c = 0, 0,25 · 2^i (i = 0 bis 12, also bis 1.024) und −0,2 bis −3,2 durch, danach wird um den besten Wert verfeinert; die Schwelle liegt auf 400 Stufen zwischen dem kleinsten und größten vorkommenden Endwert; λ ist 0,1, 0,2, 0,3, 0,5 oder 0,7. Die Filter-Regeln haben nur eine Schwelle, keine Alterskappe. Bei Gleichstand gilt für die Regeln ohne c die größte Schwelle und die größte Kappe, bei „plus Alter“ das zuerst gerechnete c (c = 0 zuerst).

**Live und vorgerechnet:** Reiter 3 rechnet je Einstellung live (10.000 Werkzeuge zum Abstimmen, 20.000 zum Bewerten). Die Kurven über σ, die Parameterschätzung und das falsche Modell sind vorgerechnet (`data/wzw_*.json`, erzeugt von `tools/wzw_make_sweep.py`, `tools/wzw_make_schaetzung.py`, `tools/wzw_make_fehlmodell.py`, jeweils mit `--check`).

**Zufall:** SplitMix64 als Zählerstrom; jedes Werkzeug hat eigene Positionen, Messfehler und Zuwächse kommen aus getrennten Strömen.

**Einordnung:** Vorbeugende Ersatzpolitiken werden spätestens seit 1960 mit der Erneuerungstheorie untersucht (Barlow und Hunter, Operations Research 8(1)); eine Übersicht über mehr als 200 Arbeiten zur Instandhaltung geben de Jonge und Scarf (European Journal of Operational Research 285(3), 2020). Der Verschleiß mit unabhängigen, nicht negativen Zuwächsen ist ein diskretes Gegenstück zum Gamma-Prozess (vgl. van Noortwijk, Reliability Engineering & System Safety 94(1), 2009). Zu Messfehlern in der zustandsbasierten Instandhaltung gibt es eigene Literatur. Neuheit wird nicht beansprucht; ein Literatur-Referenzwert für dieses Modell steht nicht zur Verfügung.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen gelten für die genannten Modelle, Parameter und Zufalls-Seeds. „Zelle“ = (Setup, σ, k).

### Lohnt Vorbeugen? (Weibull-Modell, `tests/test_claims.py`)

| Frage | Befund |
|---|---|
| konstante oder fallende Ausfallrate (β ≤ 1) | In 18 von 18 Zellen (β = 0,5; 0,8; 1; k = 2, 3, 5, 10, 20, 50) ist jedes der 600 geprüften Ersatzalter T von 0,02 bis 30 Skalen teurer als oder so teuer wie „nur bei Bruch“ |
| steigende, aber schwache Ausfallrate | β = 1,2, k = 5: Der beste Altersplan spart 0,88 %. Im Raster β = 1,1; 1,2; 1,5; 2; 3; 4 mit denselben sechs k sparen 8 von 36 Zellen unter 1 % |
| starke Ausfallrate | β = 2, k = 5: 27,6 %; β = 4, k = 50: 91,6 %; β = 3, k = 10: 64,7 % |
| Blockersatz (dasselbe Raster) | In 11 von 36 Zellen lohnt kein Blockabstand bis 40 Skalen („nie“ ist am besten). Gegen den Altersplan: gleich (Abstand unter 0,1 %) in 5 Zellen, teurer in 31 (0,16 bis 13,7 %) |
| Flachheit des Optimums | β = 2, k = 5: 30 % zu früh kostet +5,7 %, 50 % zu spät +6,3 %. β = 3, k = 10: +11,3 % und +17,8 % |

### Was wäre sichtbarer Verschleiß wert? (exakt, `tests/test_claims.py`)

Ersparnis je Takt gegenüber dem besten Altersplan:

| Setup | k = 3 | k = 10 | k = 30 |
|---|---|---|---|
| S1 | 23,7 % | 30,5 % | 34,0 % |
| S2 | 27,4 % | 36,2 % | 41,1 % |
| S3 | 29,3 % | 40,5 % | 45,9 % |
| S4 | 52,0 % | 58,1 % | 61,3 % |

Für k = 10: nur bei Bruch / Altersplan (Ersatzalter) / sichtbar je Takt: S1 0,48387 / 0,08837 (12) / 0,06145; S2 0,47619 / 0,10912 (11) / 0,06959; S3 0,46154 / 0,14386 (9) / 0,08560; S4 0,40856 / 0,12081 (9) / 0,05063.

### Nur eine verrauschte Messung (vorgerechnet, `data/wzw_sweep.json`, `tests/test_claims.py`)

108 Zellen: vier Setups × k = 3, 10, 30 × σ = 0, 3, 6, 9, 14, 20, 30, 45, 70; je Zelle Mittel von φ über die Zufalls-Seeds 101, 202, 303 (je 20.000 Werkzeuge zum Abstimmen, 60.000 zum Bewerten). Der Filter kennt Modell und σ.

| Frage | Befund |
|---|---|
| Rohwert ohne Alter | teurer als der Altersplan in 34 von 108 Zellen; kleinstes Zellmittel φ = −3,41 |
| ab welchem Rauschen (S1 bis S3) | φ wechselt das Vorzeichen bei σ ≈ 1,34 bis 1,44 × sd(X). Bei S4 bei σ = 54 bis 55 (k = 3), rund 30 (k = 10) und rund 25 (k = 30) |
| Rohwert mit Alterskappe | in 13 Zellen knapp unter dem Altersplan, im Zellmittel um höchstens φ = 0,002; einzelne Zufalls-Seeds bis −0,010. Über alle 16 vorgerechneten Rauschstufen: kleinstes Mittel −0,025, kleinster Seed −0,069 |
| Rohwert mit Alterskappe bei großem Rauschen (S1 bis S3) | an den 16 vorgerechneten Stufen oberhalb 1,7 × sd(X) höchstens 9 % der Lücke, oberhalb 2,1 × sd(X) höchstens 4 %. Dazwischen kommt mehr vor (S1, k = 10: 10,9 % bei σ = 19, 4,7 % bei σ = 24) |
| Rohwert plus Alter gegen Rohwert mit Alterskappe | in 80 von 108 Zellen um mehr als 0,005 besser, in keiner um mehr als 0,005 schlechter; Median der Differenz 0,031, höchstens 0,155 |
| Regeln plus Alter | alle vier (Rohwert, Mittel aus 3, Trendgerade, Glättung) in 108 von 108 Zellmitteln über dem Altersplan |
| beste einfache Regel | meist Glättung plus Alter (83 von 108 Zellen) |
| Filter-Risiko | in 108 von 108 Zellmitteln über dem Altersplan; kleinstes Zellmittel φ = 0,044 (S1, σ = 70, k = 30) |
| Filter-Risiko gegen die anderen elf Regeln | in 107 von 108 Zellen ist keine Regel um mehr als 0,005 besser |
| Vorsprung des Filters vor der besten einfachen Regel, S1 bis S3 (81 Zellen) | Median 0,004, höchstens 0,022 in φ (S3, σ = 45, k = 30); in 29 Zellen mehr als 0,005. Je Takt kostet die einfache Regel höchstens 1,2 % mehr |
| derselbe Vorsprung, S4 (27 Zellen) | Median 0,025, höchstens 0,107 (σ = 30, k = 10); in 19 Zellen mehr als 0,02. Je Takt kostet die einfache Regel im Median 3,0 %, höchstens 8,4 % mehr |
| derselbe Vorsprung an allen 16 Rauschstufen | S1 bis S3 (144 Zellen) höchstens 0,024; S4 (48 Zellen) höchstens 0,118 |
| einfache Regel erreicht den Filter | bis auf 0,005 in 53 von 108 Zellen; bis auf 0,02 in 80 von 81 Zellen von S1 bis S3 und in 8 von 27 Zellen von S4 |
| Mittel und Trendgerade mit Alterskappe | in 45 Zellen mehr als 0,005 über dem Rohwert mit Alterskappe, bei σ > 0 immer unter dem Filter |
| ohne Messfehler (S1 bis S3) | Mittel aus 3: φ = 0,91 bis 0,94; Trendgerade: 0,71 bis 0,86; Rohwert und Filter: mindestens 0,996 |
| Filter-Mittel oder Filter-Risiko | S1 bis S3: Unterschied höchstens 0,022. S4: das Risiko ist um 0,018 bis 0,109 besser |

Bänder für S1 bis S3 an den neun Rauschstufen (81 Zellen), Spanne der Zellmittel:

| σ / sd(X) | Zellen | Rohwert ohne Alter | Rohwert mit Alterskappe | beste einfache Regel | Filter-Risiko | Filter minus beste einfache Regel |
|---|---|---|---|---|---|---|
| 0 | 9 | 1,00 | 0,99 bis 1,00 | 1,00 | 1,00 | 0,000 |
| bis 0,65 | 27 | 0,61 bis 0,98 | 0,61 bis 0,97 | 0,72 bis 0,98 | 0,72 bis 0,98 | −0,002 bis 0,011 |
| 0,65 bis 1,1 | 9 | 0,37 bis 0,54 | 0,38 bis 0,55 | 0,60 bis 0,72 | 0,60 bis 0,72 | 0,001 bis 0,014 |
| 1,1 bis 1,7 | 9 | 0,02 bis 0,16 | 0,14 bis 0,28 | 0,43 bis 0,57 | 0,44 bis 0,57 | 0,000 bis 0,014 |
| 1,7 bis 2,1 | 9 | −0,47 bis −0,30 | 0,02 bis 0,09 | 0,25 bis 0,42 | 0,27 bis 0,42 | 0,001 bis 0,022 |
| über 2,1 | 18 | −3,41 bis −0,65 | 0,00 bis 0,02 | 0,04 bis 0,25 | 0,04 bis 0,25 | −0,004 bis 0,013 |

Beispiel S2, k = 10, σ = 30 (1,9 × sd(X)): Rohwert ohne Alter φ = −0,42 (15,2 % teurer als der Altersplan), mit Alterskappe 0,06, Rohwert plus Alter 0,20, Glättung plus Alter 0,36 (13,0 % billiger), Filter-Risiko 0,36 (13,2 % billiger). Beispiel mit verdeckter Klasse, S4, k = 10, σ = 30: Glättung plus Alter 0,34, Filter-Risiko 0,45.

### Woher kennt der Filter seine Zahlen? (vorgerechnet, `data/wzw_schaetzung.json`, `tests/test_claims.py`)

k = 10, je Zelle 20 Historien aus n Werkzeugen, die bis zum Bruch liefen; mittlerer Zuwachs, Varianz/Mittel und σ per Maximum-Likelihood geschätzt, in der wahren Welt bewertet. Beide Seiten bekommen dieselbe Information: Die Filter-Schwelle wird auf 10.000 Werkzeugen des geschätzten Modells abgestimmt, die zehn Regeln ohne Modell auf denselben 10.000; die dort billigste ist die „einfache Regel“ (meist Glättung plus Alter). Median φ, in Klammern die Zahl der Historien unter dem wahren Altersplan (φ < −0,005), je Feld Filter / einfache Regel:

| Setup, σ | wahre Zahlen | n = 5 | n = 20 | n = 80 |
|---|---|---|---|---|
| S1, 9 | 0,73 / 0,72 | 0,63 (0) / 0,59 (0) | 0,72 (0) / 0,71 (0) | 0,72 (0) / 0,71 (0) |
| S1, 20 | 0,41 / 0,41 | 0,25 (5) / 0,30 (5) | 0,38 (0) / 0,37 (1) | 0,40 (0) / 0,40 (0) |
| S1, 30 | 0,24 / 0,24 | 0,16 (5) / 0,15 (5) | 0,19 (3) / 0,20 (3) | 0,24 (0) / 0,22 (0) |
| S2, 9 | 0,81 / 0,81 | 0,75 (1) / 0,73 (1) | 0,80 (0) / 0,79 (0) | 0,81 (0) / 0,81 (0) |
| S2, 20 | 0,52 / 0,53 | 0,50 (1) / 0,50 (1) | 0,51 (0) / 0,50 (0) | 0,53 (0) / 0,53 (0) |
| S2, 30 | 0,35 / 0,38 | 0,15 (7) / 0,17 (6) | 0,36 (0) / 0,36 (0) | 0,36 (0) / 0,35 (0) |

Je Zelle liegt der Median der Differenz Filter minus einfache Regel zwischen −0,019 und +0,020; der Filter ist je Zelle in 7 bis 19 von 20 Historien besser, über alle 360 Historien in 223 (Median der Differenz +0,005). Mit geschätzten Zahlen und ohne verdeckte Klasse bleibt vom Vorsprung des Filters also wenig oder nichts. Gemessen nur für S1 und S2 und bei richtiger Modellfamilie; auch die einfache Regel braucht hier das Modell, um an künstlichen Werkzeugen abgestimmt zu werden.

Nur die wenigen Verläufe selbst benutzen: Die Mediane des Altersplans aus den Bruchzeiten (empirisch), des Altersplans aus angepasster Weibull-Verteilung und (außer in vier Zellen) des direkt auf den Verläufen abgestimmten Rohwerts mit Alterskappe liegen bei höchstens 0; der geschätzte Filter ist in jeder der 18 Zellen in mindestens 17 von 20 Historien besser als jedes dieser drei. Wird der Rohwert mit Alterskappe stattdessen auf dem geschätzten Modell abgestimmt, liegt sein Median in 13 von 18 Zellen über 0. Ein geschätzter Altersplan kann den wahren nicht unterbieten (φ höchstens 0); der wahre Altersplan ist in der Praxis unbekannt.

### Falsches Modell (vorgerechnet, `data/wzw_fehlmodell.json`, `tests/test_claims.py`)

k = 10, S1 bis S3, σ = 9, 20, 30 (neun Zellen). Der Filter rechnet mit angenommenem σ = Faktor × wahres σ oder angenommenem mittleren Zuwachs = Faktor × wahrer (bei gleichem Formparameter r, also ändert sich mit dem Mittel auch das Verhältnis Varianz / Mittel). Zwei Abstimmungen der Schwelle: **im angenommenen Modell** (so müsste man ohne Zugang zur Wahrheit arbeiten) oder **auf der wahren Welt** (nur zum Vergleich).

| Frage | Befund |
|---|---|
| Zuwachs 0,7-fach angenommen, Schwelle im angenommenen Modell | φ von −2,77 bis +0,77; 4 von 9 Zellen unter dem Altersplan. Beispiel S1, σ = 20: −1,58 statt 0,42 |
| Zuwachs 1,3-fach angenommen, Schwelle im angenommenen Modell | φ von −0,24 bis +0,85; 1 von 9 Zellen unter dem Altersplan |
| dieselben Zuwachsfehler, Schwelle auf der wahren Welt | Abstand zum richtigen Modell von −0,015 bis +0,023; für S1 und S2 mit σ = 9 und 20 höchstens 0,006 |
| σ nur zu einem Viertel angenommen | unter dem Altersplan in 4 von 9 Zellen (S1 σ = 20: −0,09; S1, S2, S3 mit σ = 30: −0,60, −0,68, −0,62) |
| σ vierfach angenommen | über dem Altersplan in 9 von 9 Zellen, aber mit Verlust: S1 σ = 20 behält 0,14 von 0,42, S2 σ = 20 behält 0,14 von 0,54 |

### Mini-Werkzeug zum Nachrechnen (exakt in Brüchen, `tests/test_handbeispiele.py`)

Zuwachs 1 oder 2 (je ½), Bruch ab 5, geplant 1, Bruch 4, Messwert = Verschleiß + e mit e = −1, 0, +1 (¼, ½, ¼). Kosten je Takt: nur bei Bruch 64/57; Altersplan (T = 2) 1/2; Blockersatz mit T = 4 19/16; sichtbarer Verschleiß 4/9; Rohwert ohne Alter bestenfalls 307/562 (teurer als der Altersplan); Rohwert mit Alterskappe 1/2; Rohwert plus Alter 16/33 (zum Beispiel y + 2 × Takt ≥ 6); Filter-Schwelle 16/33 = beste Regel über alle Messfolgen (φ = 3/11). In diesem kleinen Werkzeug braucht es für das Beste also kein Verschleißmodell.

## Befunde und Korrekturen gegenüber der ersten Rechnung

* **Die einfachen Regeln waren zu schwach angesetzt:** Eine erste Fassung verglich den Filter nur mit Schwellen auf dem Messwert ohne Alter oder mit Alterskappe (Messwert ODER Höchstalter) und folgerte daraus, bei großem Messfehler komme ohne Verschleißmodell kaum etwas heraus. Eine unabhängige Prüfung fand, dass Messwert und Alter addiert deutlich mehr holen. Mit den Regeln „plus Alter“ und der Glättung gilt: S2, k = 10, σ = 30: beste einfache Regel alt φ = 0,07 (Mittel aus 3 mit Alterskappe), neu 0,36 (Glättung plus Alter), Filter 0,36. Über die 81 Zellen von S1 bis S3 sank der größte Vorsprung des Filters von 0,31 auf 0,022 und der Median von 0,075 auf 0,004; in S4 von 0,35 auf 0,107 (Median 0,075 auf 0,025).
* **Der Gegner im Schätz-Experiment war nicht fair:** Die einfache Regel wurde nur auf den 5 bis 80 echten Verläufen abgestimmt, der Filter auf 10.000 Werkzeugen des geschätzten Modells. Alt: „der Filter ist in mindestens 17 von 20 Historien besser als jedes der Verfahren“. Neu, mit gleicher Abstimmung für die einfache Regel: je Zelle in 7 bis 19 von 20 Historien.
* **Grenzen bei großem Rauschen:** Die erste Fassung nannte für den Rohwert mit Alterskappe 9 % und 2 % der Lücke als Obergrenzen jenseits von 1,7 bzw. 2,1 × sd(X). Diese Zahlen galten nur an den neun Rauschstufen der Zellen. Über die 16 vorgerechneten Stufen sind es 9 % und 4 %, dazwischen mehr (siehe oben).
* **Blockersatz:** „In 11 von 36 Zellen schlechter als gar nicht vorbeugen“ war ein Artefakt einer Suche nur bis zu einem kurzen Blockabstand. Richtig ist: In 11 Zellen lohnt kein Blockabstand; mit „nie“ im Suchraum ist die beste Wahl nie teurer als ohne Vorsorge.
* **Suchraum der Messwert-Schwellen:** Eine erste Rechnung suchte Schwellen nur bis 72 (Bruchgrenze + 12). Auch das war eine Suchgrenze: Bei großem Rauschen liegen brauchbare Schwellen weit darüber. Mit dem engen Gitter (zum Vergleich in `data/wzw_sweep.json` mitgerechnet) wäre die Rohwert-Regel ohne Alter in 35 statt 34 Zellen teurer als der Altersplan; in der Zelle S1, σ = 70, k = 10 läge sie bei φ = −4,29 statt −2,90. Die Rohwert-Regel mit Alterskappe käme oberhalb 2,1 × sd(X) auf gar nichts; mit dem weiten Gitter sind es bis zu etwa 5 %. S2, σ = 30, k = 10: 0,00 (eng) gegen 0,06 (weit). S4, σ = 45, k = 3: ohne Alter −0,42 (eng) gegen +0,08 (weit).
* **Alterskappe:** Die rohe Messung verliert nur dann deutlich gegen den Altersplan, wenn die Regel das Alter ignoriert. Mit dieser Kappe ist sie bei sehr starkem Rauschen praktisch der Altersplan; zählt man das Alter stattdessen zum Messwert, holt dieselbe Messung mehr.
* **Falsche Zuwachsrate:** „Kostet fast nichts“ gilt nur, wenn die Schwelle danach auf der wahren Welt nachgestimmt wird. Im angenommenen Modell abgestimmt kann derselbe Fehler weit unter den Altersplan führen.

## Ehrliche Grenzen

* Der Filter kennt die Modellfamilie und (außer bei geschätzten Parametern und falschem Modell) auch Parameter und Messfehler.
* Das Beste, was mit der verrauschten Messung erreichbar ist, wird nicht gerechnet: Dafür wäre ein teilweise beobachtbarer Markov-Entscheidungsprozess (POMDP) mit 60 Verschleißstufen zu lösen. Nach oben begrenzt die Messung nur der sichtbare Verschleiß (φ = 1), und diese Schranke ist bei großem σ locker. Die Filter-Anteile sind erreichte Werte, keine Bestwerte. Im Mini-Werkzeug ist die Filter-Schwelle optimal, das sagt nichts über Bruchschwelle 60.
* Die Regeln ohne Modell sind eine Auswahl (letzter Messwert, Mittel aus 3, Trendgerade, exponentielle Glättung; je eine Schwelle). Andere Regeln ohne Verschleißmodell, etwa eine Glättung mit festem Trendanteil oder ein gelernter Klassifikator, sind hier nicht gemessen und könnten dem Filter näher kommen, vor allem in S4: Der Vorsprung des Filters gilt gegenüber dieser Auswahl. Ihre Gewichte werden auf Werkzeugen der wahren Welt abgestimmt (außer im Schätz-Experiment).
* Parameterschätzung nur für k = 10, S1 und S2, aus Läufen bis zum Bruch; mit durch Wechsel zensierten Verläufen oder falscher Modellfamilie nicht gemessen.
* Messfehler nur Gauß mit festem σ, unabhängig je Takt: keine Messabweichung, keine Ausreißer, keine Autokorrelation.
* Die Faustzahl zum Vorzeichenwechsel in sd(X) gilt für S1 bis S3 mit Bruchschwelle 60 und mittlerem Zuwachs 3.
* Der Weibull-Teil ist nicht an die Verschleißverläufe angepasst; er beantwortet nur die erste Frage in einem einfacheren Modell.
* Die Linie mit fünf Stationen ist Bild: kein Puffer, keine Durchlaufzeit, kein Bestand in der Linie.

## Bewusst nicht umgesetzt

Seltene oder kostenpflichtige Inspektion, Dauer des Wechsels, Ausschuss vor dem Bruch, mehrere Werkzeuge oder Stationen, Ersatzteile, Verfahren des maschinellen Lernens für die Restlebensdauer, Schätzung aus zensierten Daten, andere als Gauß-Messfehler und eine POMDP-Schranke. Jeder Punkt wäre ein eigenes Modell.

## Verwandte Demos

* [hazard-weibull-demo](https://github.com/sebastian-hanisch/hazard-weibull-demo): Ausfallrate und Weibull-Form, Schätzen von β (dort ohne Instandhaltungsentscheidung)
* [hmm-decode-demo](https://github.com/sebastian-hanisch/hmm-decode-demo) und [kalman-filter-demo](https://github.com/sebastian-hanisch/kalman-filter-demo): Zustand aus verrauschten Messungen filtern
* [testwert-evsi-demo](https://github.com/sebastian-hanisch/testwert-evsi-demo): was eine Information wert ist
* [verderbliche-ware-demo](https://github.com/sebastian-hanisch/verderbliche-ware-demo) und [forst-umtriebszeit-demo](https://github.com/sebastian-hanisch/forst-umtriebszeit-demo): Entscheidungen, die am Alter hängen
* [puffer-entkopplung-demo](https://github.com/sebastianhanisch-net/puffer-entkopplung-demo): Störungen zwischen Stationen, die diese Demo nicht modelliert

## Verifikation

* **Handbeispiele:** das Mini-Werkzeug in exakten Brüchen über alle Messfolgen, dieselben Größen aus den Rechenkernen der App (`tests/test_handbeispiele.py`).
* **Orakel** (aus den Annahmen neu berechnet, ohne die Funktionen der App): Überlebensfunktion gegen die Summenverteilung NB(t·r; p); beste Regel bei sichtbarem Verschleiß gegen die Aufzählung aller Regeln auf 160 kleinen Instanzen (auch zwei Klassen) und gegen einen langen simulierten Verlauf (`tests/test_oracle_modell.py`); Filter und Likelihood gegen die Aufzählung aller Zuwachsfolgen, Filter-Schwelle gegen eine eigene Rückwärtsrechnung (`tests/test_oracle_filter.py`); Altersersatz per Quadratur, Erneuerungsfunktion gegen Simulation, Zählung gegen eine Schleife je Werkzeug (`tests/test_oracle_weibull_kosten.py`).
* **Eigenschaften, Zweige, Ränder:** Rangfolge sichtbar ≤ Altersplan ≤ nur Bruch, Maßstab der Kosten, Posterior, σ = 0 und sehr großes σ, Bruch im ersten Takt, Messwert außerhalb des Zustandsraums, Klasse mit Gewicht 0 (`tests/test_eigenschaften.py`, `tests/test_algorithm.py`).
* **Regeln „plus Alter“:** Glättung und Alterszuschlag von Hand, die schnelle Zählung gegen das einzelne Anwenden, die Suche gegen ein vollständiges Durchsuchen kleiner Instanzen mit eigener Schleife (`tests/test_algorithm.py`).
* **Behauptungen:** die Zahlen der Befundtabellen gegen die Daten in `data/` bzw. gegen neu gerechnete exakte Größen, teils mit Toleranz (`tests/test_claims.py`); Verdikt-Sätze an gesetzten Werten (`tests/test_verdicts.py`).
* **Oberfläche:** AppTest über alle Presets, Reiter und Reglergrenzen (`tests/test_app.py`, `tests/test_layout.py`, `tests/test_presets.py`), Footer.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App mit drei Reitern |
| `wzw_constants.py` | Modellannahmen, Reglergrenzen, Regelnamen, Presets, Farben |
| `wzw_model.py` | Verschleißmodell, Überleben, Altersersatz, Blockersatz je Takt, beste Regel bei sichtbarem Verschleiß |
| `wzw_filter.py` | Bayes-Filter über Verschleiß und Klasse |
| `wzw_rules.py` | Merkmale, Abstimmung von Schwelle, Alterskappe und Alterszuschlag, Bewertung, φ |
| `wzw_sim.py`, `wzw_rng.py` | Werkzeugverläufe, Messwerte, SplitMix64 |
| `wzw_messung.py` | ein Messlauf mit getrennten Seeds zum Abstimmen und Bewerten |
| `wzw_schaetzung.py`, `wzw_fehlmodell.py` | geschätzte Parameter, falsches Modell |
| `wzw_weibull.py` | Weibull-Teil: Alters- und Blockersatz, Erneuerungsfunktion |
| `wzw_mini.py` | Mini-Werkzeug in Brüchen |
| `wzw_daten.py`, `data/` | vorgerechnete Messreihen lesen und zählen |
| `wzw_evaluation.py` | Kennzahlen und Verdikt-Sätze |
| `wzw_texts.py`, `wzw_visualization.py`, `wzw_pdf_export.py` | Texte, Abbildungen, PDF |
| `wzw_presets.py`, `wzw_layout.py`, `modul_frisch.py` | Presets und Permalink, fester Kopf, Neuladen nach Updates |
| `tools/` | Erzeuger der vorgerechneten Daten |
| `tests/` | siehe Verifikation |
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Lauf |

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

318 Tests. Gebaut mit Streamlit, Plotly, NumPy, SciPy, pandas und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
