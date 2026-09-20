# Vorbereitung der Masterarbeitsverteidigung

## Ziel des Vortrags

Der Vortrag soll nicht alle Experimente reproduzieren. Nach 20 Minuten sollen drei Dinge klar sein:

1. Unter *ambiguity handling* können mindestens drei verschiedene Verhaltensweisen verstanden werden.
2. Dieselben AMBIENT-Beispiele und dieselben beiden Checkpoints führen je nach Verhaltensweise zu unterschiedlichen Modellvergleichen.
3. Die belastbarste Generalisierung betrifft deshalb das Evaluationsdesign, nicht eine universelle Überlegenheit von AR- oder Diffusionsmodellen.

Kernsatz für den gesamten Vortrag:

> Ambiguity handling is not one capability: ranking supplied readings, expressing them in free generation, and maintaining a balance between their scores lead to different conclusions about the evaluated checkpoints.

Die Folien sind auf Englisch angelegt. Der Hauptteil umfasst 14 Folien; acht weitere Folien dienen nur als Backup für die Fragerunde.

## Roter Faden und Zeitplan

Der geplante Kernvortrag dauert 18 Minuten. Die verbleibenden zwei Minuten sind Puffer für Folienwechsel, kurze Pausen und spontane Erläuterungen.

| Zeit | Folie | Funktion im Argument | Unverzichtbare Aussage |
|---|---:|---|---|
| 0:00-0:20 | 1 | Thema setzen | Der scheinbare Gewinner hängt davon ab, welches Verhalten gemessen wird. |
| 0:20-1:30 | 2 | Konkreter Einstieg | Ein Satz kann zwei valide Lesarten haben; Erkennen, Generieren und Festlegen sind verschiedene Leistungen. |
| 1:30-2:50 | 3 | Forschungsfragen | Ranking, freie Abdeckung und Score-Verlauf sind die drei primären Tests. |
| 2:50-4:05 | 4 | Modelle motivieren | AR legt Tokens links-nach-rechts fest; masked diffusion rekonstruiert Masken mit bidirektionalem Kontext. |
| 4:05-5:20 | 5 | AMBIENT-Beispiel und Feldstruktur | 543 AMBIENT-Items liefern Lesarten, NLI-Konsequenzen und einen festen Distraktor. |
| 5:20-7:20 | 6 | Ranking erklären und beantworten | Der ursprüngliche LLaMA-Vorsprung verschwindet nach Anpassung der Fortsetzungszahl im gerundeten Mittel. |
| 7:20-8:50 | 7 | Ranking einordnen | Hohe Ranking-Genauigkeit kann mit stark degradierter Textqualität einhergehen. |
| 8:50-10:00 | 8 | Coverage intuitiv vorbereiten | Breite Output-Variation ist nicht dasselbe wie Abdeckung mehrerer Lesarten. |
| 10:00-11:30 | 9 | Coverage beantworten | LLaMA streut weiter; LLaDA erhält mehr NLI-Support für die am wenigsten abgedeckte Lesart. |
| 11:30-13:00 | 10 | Profile erklären | Zwei feste Lesarten werden über 21 modell-spezifische Kontextzustände erneut bewertet. |
| 13:00-14:20 | 11 | Profile beantworten | LLaDA endet für Goldlesarten seltener unter dem einseitigen Cutoff; der Vergleich bleibt deskriptiv. |
| 14:20-15:40 | 12 | Ergebnisse synthetisieren | Kein Checkpoint ist in allen drei primären Auswertungen überlegen. |
| 15:40-17:00 | 13 | Geltungsbereich begrenzen | Checkpoint-Ergebnisse sind begrenzt; die Lehre für Evaluationsdesign ist breiter. |
| 17:00-18:00 | 14 | Schluss setzen | Eine Ambiguitätsevaluation muss benennen, welches Verhalten sie misst. |

## Übergänge zwischen den Blöcken

Diese Sätze halten den roten Faden zusammen. Sie müssen nicht wortgleich auswendig gelernt werden.

**Vom Beispiel zu den Forschungsfragen**

> This example already separates three possible successes: a model may score both readings plausibly, express both in its own text, or avoid becoming strongly one-sided as context grows. My experiments test these behaviors separately.

**Von den Forschungsfragen zu den Modellen**

> The comparison is especially interesting because the two checkpoints make text available in different ways during generation.

**Von den Modellen zum Datensatz**

> To compare these behaviors on the same linguistic material, all three primary experiments reuse AMBIENT and its explicit reading annotations.

### Farblegende des durchgehenden Beispiels

Die Farben bezeichnen auf den Setup-Folien immer dieselbe Rolle im Musikschul-Beispiel:

- **Türkis:** ambige Premise bzw. der ambige Kontext
- **Grau:** ursprüngliche Hypothese, die zusammen mit den Disambiguierungen die NLI-Labels festlegt
- **Grün und Violett:** die beiden gültigen Lesarten
- **Rot:** der verwandte, aber ungültige Distraktor
- **Ocker:** erzeugte Fortsetzungen bzw. der daraus gebildete Output-Pool

Auf den Experimentfolien wird die graue Hypothese nicht erneut als Modelleingabe gezeigt: Sie legt im Datensatz die NLI-Konsequenz der Lesarten fest, wird aber in den drei dargestellten Primärexperimenten nicht als Prompt oder Rescoring-Ziel verwendet.

**Vom Setup zum Ranking**

> I will begin with the most constrained test: the model is given each candidate interpretation before its continuations are evaluated.

**Vom Ranking zur Qualitätskontrolle**

> Before treating that number as model quality, we need to inspect the text from which the ranking score was built.

**Von Ranking zu freier Generation**

> Ranking supplied readings does not show whether a model will express them when the ambiguous sentence is all it receives.

**Von Coverage zu den Score-Profilen**

> The coverage experiment evaluates completed outputs. The final primary experiment instead asks how the relative scores of two fixed readings change as more context becomes available.

**Von den Einzelresultaten zur Synthese**

> These results are easiest to interpret side by side, because each experiment changes what information the model receives and what success means.

**Von der Synthese zu den Limitationen**

> The disagreement between the evaluations is robust enough to motivate a design lesson, but the model-specific findings have a narrower scope.

## Antwortschema für die Fragerunde

Für methodische Fragen funktioniert meist diese Reihenfolge:

1. **Direkte Antwort in einem Satz.** Nicht mit der Einschränkung beginnen.
2. **Konkreter Beleg.** Eine Zahl, ein Kontrollversuch oder eine Designentscheidung.
3. **Geltungsgrenze.** Präzise sagen, was daraus nicht folgt.
4. **Nächster Test.** Nur ergänzen, wenn die Frage auf Verbesserung oder Generalisierung zielt.

Beispiel:

> The profile comparison shows a target-dependent difference in the constructed score profiles. LLaDA ends higher for two gold readings, but the point estimate reverses in the distractor control. Because the models use different scoring procedures and scales, I interpret this descriptively rather than as calibrated uncertainty.

## Erwartbare Fragen und Kurzantworten

### Beitrag und Forschungslogik

**Was ist der wichtigste Beitrag der Arbeit?**

Die Arbeit zeigt kontrolliert, dass drei häufig zusammengefasste Aspekte von Ambiguitätsverarbeitung nicht austauschbar sind. Ranking vorgegebener Lesarten, Abdeckung dieser Lesarten in freien Fortsetzungen und der Verlauf ihrer relativen Scores erzeugen unterschiedliche Modellvergleiche. Der Beitrag ist daher sowohl empirisch als auch methodisch: Evaluationsstudien müssen das gewünschte Verhalten explizit auswählen und passende Kontrollen berichten.

**Ist das nicht einfach die Aussage, dass verschiedene Metriken verschiedene Dinge messen?**

Die allgemeine Aussage wäre trivial. Relevant ist der konkrete Nachweis auf denselben 543 AMBIENT-Items und denselben Checkpoints: Die Unterschiede lassen sich auf veränderte Informationsbedingungen und Messziele zurückführen, und Qualitäts-, Robustheits- und Target-Kontrollen zeigen, warum ein einzelner Score irreführend wäre.

**Warum unterscheidest du genau diese drei Verhaltensweisen?**

Sie entsprechen drei praktisch unterschiedlichen Erwartungen an ein Modell. Es kann vorgegebene Interpretationen als kompatibel erkennen, mehrere Interpretationen ohne Vorgabe in Text ausdrücken oder bei wachsendem Kontext unterschiedlich stark eine Interpretation bevorzugen. Erfolg in einer dieser Situationen garantiert keinen Erfolg in den anderen.

**Ist das ein negatives Ergebnis?**

Nein. Es gibt kein einheitliches Modellranking, aber gerade dieses Ergebnis identifiziert ein Problem der Konstruktvalidität. Die Arbeit zeigt, welche Schlussfolgerungen die einzelnen Experimente tragen und welche zusätzlichen Kontrollen nötig sind.

**Was war das überraschendste Ergebnis?**

Am überraschendsten ist, wie stark Ranking und Textqualität auseinanderfallen können. LLaMA bei Temperatur 2.0 erreicht die höchste beobachtete Ranking-Genauigkeit, während fast die Hälfte der Outputs als Artefakte markiert wird und selbst die verbleibenden Texte extreme Referenzmodell-Perplexität haben.

### Datensatz und Modelle

**Warum AMBIENT?**

AMBIENT liefert für jedes Beispiel eine ambige Premise-Hypothesis-Konstellation, explizite Disambiguierungen mit ihren NLI-Labels und einen verwandten, aber ungültigen Distraktor. Dadurch können die drei Verhaltensweisen auf demselben sprachlichen Material untersucht werden.

**Warum gibt es 543 Items, aber an manchen Stellen 580 Records?**

Es gibt 543 ursprüngliche AMBIENT-Items. Bei 37 Items ist sowohl die Premise als auch die Hypothesis als ambig markiert. Für Analysen, die jede ambige Seite separat behandeln, entstehen deshalb 580 seiten-spezifische Records.

**Was ist der feste Distraktor? Hast du ihn generiert?**

Der Distraktor stammt aus AMBIENT. Er ist semantisch mit dem Item verbunden, stellt aber keine gültige Disambiguierung dar. In der Arbeit wird kein neuer Distraktor für jedes Experiment erzeugt.

**Warum LLaMA 3.1 8B und LLaDA 8B?**

Sie sind ähnlich groß und repräsentieren die beiden untersuchten Generationsparadigmen. Die LLaDA-Entwickler orientieren mehrere Architekturparameter an LLaMA 3 8B, wodurch das Paar geeigneter ist als Modelle völlig unterschiedlicher Größe. Dennoch unterscheiden sich Training, Daten und weitere Designentscheidungen.

**Zeigst du einen Architektur- oder einen Checkpoint-Effekt?**

Direkt gezeigt werden Unterschiede zwischen zwei Checkpoints zusammen mit ihren nativen Generations- und Scoringverfahren. Die Generationsparadigmen motivieren Hypothesen, werden aber nicht kausal isoliert. Für Architekturclaims wären mehrere Familien, Größen und kontrollierte Varianten nötig.

**Warum Base-Modelle in den Hauptstudien und Instruction-Modelle nur ergänzend?**

Die Hauptstudien untersuchen Generations- und Scoringverhalten ohne explizite Instruktion, mehrere Lesarten aufzuzählen. Das ergänzende Experiment beantwortet eine andere Frage: Was können instruction-tuned Modelle erklären, wenn sie direkt dazu aufgefordert werden?

### Reading Ranking und Rekonstruktionsschätzer

**Wie funktioniert das Ranking in einem Satz?**

Fortsetzungen werden zunächst aus jeder Goldlesart und dem Distraktor erzeugt und anschließend bei festgehaltenem Text unter dem ambigen Ausgangssatz erneut bewertet; eine Goldlesart sollte dabei einen kleineren Loss-Anstieg als der Distraktor zeigen.

**Warum hat LLaMA 100 und LLaDA nur 10 Fortsetzungen pro Kandidat?**

Jede LLaDA-Fortsetzung muss für viele Kombinationen aus Rekonstruktionsbudget (K) und Reverse-Update-Budget (T) erneut über zahlreiche Maskenmuster bewertet werden. Der vollständige Sweep war deshalb wesentlich teurer und wurde mit (N=10) durchgeführt. Die Arbeit macht diese Asymmetrie sichtbar und subsampelt LLaMA 1.000-mal auf denselben Count.

**Ist der ursprüngliche Ranking-Vergleich dann überhaupt fair?**

Nicht als alleinstehender Head-to-head-Wert. Mit den ursprünglichen Counts liegt LLaMA bei 0.761 und das beste beobachtete LLaDA-Setting bei 0.704. Bei wiederholtem LLaMA-Subsampling auf zehn Fortsetzungen liegt der Mittelwert ebenfalls bei gerundet 0.704. Die evaluierbaren Itemmengen und Unsicherheitsquellen bleiben verschieden, daher ist das keine Äquivalenzbehauptung.

**Warum wurde das beste LLaDA-Setting auf denselben Daten ausgewählt und berichtet?**

Der Sweep war explorativ und sollte zunächst die Sensitivität gegenüber (K) und (T) sichtbar machen. Deshalb heißt das Ergebnis bewusst *best observed setting*. Eine konfirmatorische Studie müsste die Konfiguration auf Development-Items wählen und auf getrennten Test-Items bewerten.

**Was ist der Unterschied zwischen (K) und (T)?**

(T) bestimmt, wie viele Reverse Updates die LLaDA-Fortsetzung erzeugen; es kann also den generierten Text ändern. (K) bestimmt, über wie viele zufällige Maskenmuster derselbe feste Text beim Scoring gemittelt wird; es beeinflusst Varianz und Kosten des Schätzers. Siehe Backup-Folien 15 und 16.

**Ist der Monte-Carlo-Schätzer bei (K=256) konvergiert?**

Die Ranking-Genauigkeit verändert sich bis zu hohen (K)-Werten deutlich; der Sweep zeigt Sensitivität, aber keinen formalen Konvergenznachweis oder Ausschluss systematischen Bias. Für die Profile wird (K=128) verwendet und dort fehlt ein eigener Konvergenzsweep vollständig. Beides ist als Limitation benannt.

**Kann man AR-NLL und LLaDA-Reconstruction-Loss vergleichen?**

Nicht als absolute Likelihoods. Die Rankingstudie vergleicht innerhalb jedes Modells, wie stark sich der Loss desselben Textes beim Wechsel vom Kandidatenkontext zum ambigen Kontext verändert. Dadurch werden Rohskalen nicht gleichgesetzt; die Verfahren bleiben dennoch unterschiedliche Estimanden.

**Warum keine Pseudo-Log-Likelihood als Hauptscore?**

Die Studie verwendet den Schätzer aus dem offiziellen LLaDA-Repository und untersucht dessen Budgetabhängigkeit. Eine Einzeltoken-Pseudo-Log-Likelihood wäre eine sinnvolle alternative Rescoring-Analyse der gespeicherten Fortsetzungen, wurde aber nicht Teil der eingefrorenen Hauptauswertung.

### Qualitätskontrolle

**Was zählt als Artefakt?**

Die primäre Heuristik markiert ungewöhnlich hohe Anteile nicht-alphanumerischer Zeichen oder extrem lange Wiederholungen desselben Zeichens. Sie erfasst sichtbare Oberflächenfehler, nicht Off-topic-Inhalt oder semantische Inkohärenz. Die Schwellenwerte werden in Robustheitsanalysen variiert.

**Warum Perplexity mit LLaMA messen, wenn LLaMA selbst ein Generator ist?**

LLaMA dient als gefrorenes Referenzmodell für beide Generatoren. Um eine mögliche Bevorzugung zu prüfen, wird die Analyse mit Pythia wiederholt. Die absoluten Werte unterscheiden sich, aber beide Referenzmodelle identifizieren dieselben extremen Konfigurationen. Perplexity bleibt ein automatischer Prädiktabilitätsindikator, kein vollständiges Qualitätsurteil.

**Warum gibt es keine abgeschlossene Human Evaluation?**

Die eingefrorene Thesis stützt sich auf automatische Metriken, alternative Evaluatoren, Schwellenwertchecks und qualitative Beispiele. Menschliche Urteile zu Lesart-Support, Relevanz und Fluency wären der wichtigste nächste Validierungsschritt und sind deshalb ausdrücklich als Limitation und zukünftige Arbeit genannt.

### Free-Continuation Coverage

**Warum reicht Diversität nicht aus?**

Outputs können sich stark in Thema oder Form unterscheiden und trotzdem dieselbe Lesart ausdrücken. Mean cosine distance misst Streuung; MTC-NLI fragt dagegen direkt, wie viel Support die am wenigsten abgedeckte Goldlesart erhält.

**Welche Metriken sind Standard und welche wurden in der Thesis definiert?**

Mean cosine distance und Silhouette sind etablierte geometrische Maße. MTC-Cos und MTC-NLI werden in der Thesis als lesartverankerte Minimum-Coverage-Maße definiert. Sie fassen jeweils den kleinsten Supportanteil über die Goldlesarten eines Items zusammen.

**Warum (k)-means mit (k) gleich der Zahl der Goldlesarten?**

Die Annotation liefert eine plausible Anzahl erwarteter Lesartgruppen. Der Silhouette-Wert beschreibt aber nur die Trennung unter dieser vorgegebenen Partition. Er zeigt weder, dass natürliche Modes existieren, noch dass ein Cluster einer bestimmten Lesart entspricht.

**Wie zuverlässig ist MTC-NLI?**

Die breite Modellordnung bleibt mit einem zweiten NLI-Modell und strengeren Entailment-Schwellen erhalten. Einzelbeispiele zeigen dennoch Fehl- und Grenzfälle. MTC-NLI ist deshalb ein automatischer Support-Proxy, der menschlich validiert werden sollte.

**Warum widersprechen MTC-Cos und MTC-NLI einander?**

MTC-Cos zwingt jede Fortsetzung zur ähnlichsten Goldlesart, auch wenn sie off-topic ist. MTC-NLI kann eine Fortsetzung keiner, einer oder mehreren Lesarten zuordnen. Die unterschiedlichen Zuordnungsregeln erklären, warum 33.3 versus 30.3 Prozent und 2.2 versus 9.7 Prozent verschiedene Ordnungen liefern.

### Reading-Score Profiles

**Was misst die Profilstudie genau?**

Sie hält zwei Goldlesarten fest und beobachtet, wie ausgeglichen ihre modellinternen relativen Scores über 21 Kontextzustände sind. Bei LLaMA wächst ein generierter Prefix; bei LLaDA sinkt der Maskierungsanteil des bekannten Targets.

**Ist das ein Verlauf der tatsächlichen Generierung?**

Nur bei LLaMA wächst ein tatsächlich generierter Prefix. Bei LLaDA werden zunehmend sichtbare Teile eines festgelegten Targets bewertet. Die gemeinsame x-Achse bezeichnet deshalb normalisierten Fortschritt innerhalb zweier modell-spezifischer Verfahren, nicht dieselbe physische Timeline.

**Sind die Entropiewerte zwischen den Modellen vergleichbar?**

Sie können als beschreibende Werte der konstruierten Profile nebeneinandergestellt werden, aber nicht als kalibrierte Unsicherheit. Die Softmax-Normalisierung macht aus den beiden Losses Gewichte, bringt AR-NLL und Reconstruction-Loss jedoch nicht auf eine gemeinsame Skala.

**Was leisten die Bootstrap-Intervalle dann?**

Sie quantifizieren, wie stark sich die konstruierten Differenzen beim Resampling von AMBIENT-Items verändern. Sie lösen keine Skalen- oder Kalibrationsfrage.

**Warum der Cutoff (H<0.05)?**

Er markiert sehr einseitige Endpunkte; bei diesem Wert trägt das größere Gewicht ungefähr 99.44 Prozent. Die Arbeit zeigt zusätzlich die kontinuierliche Endentropie und die vollständigen Kurven. Da kein Threshold-Sweep durchgeführt wurde, ist die Collapse Rate ein ergänzender deskriptiver Wert.

**Warum ist der Distraktor-Control wichtig?**

Er prüft, ob das Goldlesart-Muster davon abhängt, dass beide Targets gültige Interpretationen desselben Items sind. Wenn der Distraktor eine Goldlesart ersetzt, kehrt sich die Endpoint-Punktschätzung um und ihr Intervall umfasst null. Das zeigt Target-Abhängigkeit und begrenzt eine allgemeine Aussage über Ambiguitätserhalt.

### Probing und Supplement

**Was zeigen die linearen Probes?**

Sie zeigen, wie gut ein linearer Klassifikator das NLI-Label aus einem festen Hidden-State-Readout extrahieren kann. LLaMA ist in mittleren, LLaDA in späten Layers besser. Da derselbe Crossover bei unambigen NLI-Paaren auftritt, ist er nicht ambiguitätsspezifisch.

**Warum VNE?**

Die adaptierte von-Neumann-Entropie ergänzt den einzelnen Probe-Readout um eine Beschreibung des Spektrums aller Tokenzustände eines Satzes. Die Distraktor- und Cross-instance-Kontrollen zeigen ähnlich kleine Änderungen, sodass die beobachtete Geometrieänderung nicht spezifisch für Gold-Disambiguierungen ist.

**Beweisen die Probes, dass das Modell die Information beim Generieren verwendet?**

Nein. Sie messen lineare Zugänglichkeit des NLI-Labels. Ob und wie die Generierung diese Information kausal nutzt, wäre eine eigene Interventionsfrage.

**Warum ist der 501-zu-42-Vergleich nur supplementary?**

Er verwendet instruction-tuned Checkpoints, einen expliziten Worked-example-Prompt und einen LLaMA-70B-Judge. Außerdem fragt der historische Prompt auch bei hypothesis-only Items nach der Premise. Das Ergebnis beschreibt daher dieses konkrete Erklärungsszenario, nicht die drei Base-model-Forschungsfragen.

### Generalisierbarkeit und nächste Schritte

**Was generalisiert aus der Arbeit?**

Am stärksten generalisiert das Evaluationsprinzip: Ranking, freie Abdeckung und relative Score-Profile sollten als getrennte Verhaltensweisen berichtet werden. Die konkrete Modellordnung gilt zunächst für AMBIENT und die beiden evaluierten Checkpoints.

**Welche Studie würdest du als Nächstes durchführen?**

Eine konfirmatorische Multi-Checkpoint-Studie: Konfigurationen auf Development-Items festlegen, mehrere AR- und masked-diffusion-Familien und Größen auf einem getrennten Testset vergleichen, LLaDA-Scores mit mehreren Schätzern und (K)-Sweeps prüfen und die freien Fortsetzungen menschlich annotieren.

**Wie würdest du Architektur und andere Unterschiede besser trennen?**

Mit mehreren Checkpoints pro Paradigma und möglichst kontrollierten Modellpaaren, ergänzt durch Ablationen von Kontextsichtbarkeit und Reveal Order. Erst wiederkehrende Effekte über Familien, Größen und Trainingsläufe würden eine Architekturinterpretation stützen.

**Was ist die praktische Empfehlung für andere Forschende?**

Zuerst das gewünschte Verhalten definieren, dann eine direkt passende Messung wählen. Sampling- und Scoringbudgets, Textqualität, automatische Evaluatorabhängigkeit und Target-Kontrollen sollten zusammen mit dem Hauptwert berichtet werden.

## Aussagen, die im Vortrag vermieden werden sollten

- Nicht: “LLaDA preserves ambiguity better.”
- Besser: “For two gold readings, fewer LLaDA profiles end below the chosen one-sided cutoff.”
- Nicht: “LLaMA is better at ambiguity.”
- Besser: “LLaMA leads the original ranking run, but the rounded lead disappears after matching continuation counts.”
- Nicht: “LLaDA has more diversity.”
- Besser: “LLaMA has broader embedding dispersion; LLaDA has higher NLI support for its least-covered reading.”
- Nicht: “The entropy is the model's uncertainty.”
- Besser: “Entropy summarizes the balance between two normalized target scores.”
- Nicht: “The architecture causes the difference.”
- Besser: “The two evaluated checkpoints and their native procedures differ; architecture is one plausible contributor.”
- Nicht: “The probe shows that the model uses the information.”
- Besser: “The probe shows that the NLI label is linearly accessible at the selected readout.”
- Nicht: “The matched (N=10) result proves equivalence.”
- Besser: “The rounded means coincide, while item sets and uncertainty sources remain different.”

## Backup-Folien gezielt einsetzen

| Backup | Öffnen bei Fragen zu ... |
|---:|---|
| 15 | AR-NLL, Reconstruction-Loss, Vergleichbarkeit der Scores, (K) versus (T) |
| 16 | Sensitivität des LLaDA-Rankings gegenüber (K) und (T) |
| 17 | einzelnen Qualitätsmetriken und konkreten Konfigurationen |
| 18 | Definition und Interpretation von MCD, Silhouette, MTC-Cos und MTC-NLI |
| 19 | Probes, unambigem Control und VNE |
| 20 | fünf Profilzusammenfassungen, Collapse Rate und Target-Controls |
| 21 | prompted explanation, Judge Bias und 501-zu-42-Ergebnis |
| 22 | Repository, eingefrorenem Commit und reproduzierbaren Artefakten |

Backup-Folien nur nach einer direkten Kurzantwort öffnen. Nicht schweigend zur Folie springen und dort erst nach der Antwort suchen.

## Zahlen, die sicher sitzen sollten

- AMBIENT: 543 ursprüngliche Items, 580 seiten-spezifische Records.
- Ranking original: LLaMA 0.761; best observed LLaDA 0.704.
- LLaMA bei (N=10): Mittel 0.704; zentrale 95-Prozent-Spanne [0.676, 0.729].
- Qualitätswarnung: LLaMA Temperatur 2.0, Ranking 84.7 Prozent, Artefakte 49.4 Prozent, mediane PPL 108,848.7.
- Free generation: MCD 0.823 versus 0.645; Silhouette 0.140 versus 0.273.
- MTC-Cos 33.3 versus 30.3 Prozent; MTC-NLI 2.2 versus 9.7 Prozent.
- Gold-reading endpoint entropy: 0.243 versus 0.319.
- Profile unter (H<0.05): 53.2 versus 38.5 Prozent.
- Prompted explanation: 501 LLaMA-Präferenzen, 42 LLaDA-Präferenzen, 0 Ties im archivierten Aggregat.
- Frozen repository revision: `06565551f8998c744a500e33a2b92c19413058d5`.

Bei Zahlenpaaren im Vortrag immer dieselbe Reihenfolge verwenden: zuerst LLaMA, dann LLaDA.

## Probeplan

1. **Inhaltsprobe ohne Folien:** Die gesamte Argumentation in drei Minuten frei erklären.
2. **Erste Zeitprobe:** Vortrag ohne Unterbrechung halten; Ziel 18:00 bis 18:30 Minuten.
3. **Kürzungsprobe:** Jede Folie auf genau einen unverzichtbaren Satz reduzieren. Das ergibt eine Notfallversion von etwa zehn Minuten.
4. **Fragenprobe:** Eine andere Person unterbricht nach jeder Ergebnisfolie mit “Why?” oder “What exactly does that measure?”.
5. **Technikprobe:** PPTX und PDF auf dem Präsentationsrechner öffnen; Diagramme, Fonts, Speaker View und Seitenverhältnis prüfen.
6. **Generalprobe:** Mindestens 1.5 Arbeitstage vor dem Termin an Michaela schicken, wenn sie noch Feedback geben soll.

## Zehn-Minuten-Notfallversion

Falls Zeit verloren geht, nicht schneller sprechen. Folien 7 und 8 in jeweils einem Satz zusammenfassen, Folie 10 nur über die drei Zustände erklären und Folie 13 auf drei Limitationen reduzieren. Die unverzichtbare Reihenfolge bleibt:

1. Ambiguitätsbeispiel.
2. Drei Verhaltensweisen.
3. Modelle und Datensatz.
4. Je ein Ergebnis für Ranking, Coverage und Profile.
5. Synthese, Limitationen, Schluss.

## Technische Checkliste für den Termin

- PPTX und PDF lokal sowie auf einem USB-Stick bereithalten.
- Präsentation einmal auf dem tatsächlichen Rechner oder Beamer testen.
- Speaker Notes nicht als Teleprompter ausformulieren; pro Folie nur Einstieg, Zahl und Schlusssatz merken.
- Backup-Folien 15-22 und ihre Themen auswendig zuordnen.
- Laserpointer oder Maus nur für einen konkreten Datenpunkt verwenden.
- Bei einer unbekannten Detailfrage klar zwischen Erinnerung und gesichertem Ergebnis unterscheiden.
- Nach einer Limitation nicht stehen bleiben: erklären, welche Hauptaussage trotzdem trägt.
