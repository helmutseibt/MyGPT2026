# Versuchsprotokoll für MyGPT2026

Stand 1. Dezember 2026. Die archivierte SiLU-Baseline erreichte **1,34574
Validierungs-BPB**. Wir nutzen sie als Referenz für den GELU-Vergleich und
den FineWeb-Edu-Datenvergleich. Der große H200-Lauf soll die Modellqualität
mit mehr Rechenbudget verbessern und ändert mehrere Faktoren gemeinsam.

## Laufübersicht

| Versuch | Vergleich und Konfiguration | Infrastruktur und belegter Stand |
| --- | --- | --- |
| **SiLU-Baseline** | Kurskorpus, BPE 4.096, 27.795.968 Parameter, 30.518 Updates und 500.006.912 verarbeitete Tokens | RTX 2080 Ti, FP32. Finaler Checkpoint bei 1,345737706 BPB. Trainerzeit bis zur letzten Validierung 4 h 31 min 13 s. Lauf lokal archiviert. |
| **GELU** | Einzige geplante Modelländerung ist **SiLU → GELU** im gegateten Feedforward-Block. Derselbe Kurskorpus und dasselbe Budget wie bei der SiLU-Baseline. | RTX 2080 Ti, FP32 vorgesehen. Job `5861493` abgeschlossen (`0:0`), Slurm-Walltime 4 h 26 min 39 s. Exakte Konfiguration und End-BPB anhand der Laufartefakte nachtragen. |
| **FineWeb-Edu small** | Score ≥3, 456.968.815 Pool-Tokens, Baseline-BPE mit 4.096 Einträgen, SiLU und rund 500M Trainingstokens. | CPU-Aufbereitung `5861507` abgeschlossen. RTX-2080-Ti-Job `5861586` auf `IT010146` abgeschlossen (`0:0`), Slurm-Walltime 4 h 04 min 42 s. Gemeldeter W&B-Endpunkt **1,41539 BPB** bei rund 500M Tokens. |
| **FineWeb-Edu big** | Score ≥4, Pool bis 3B Tokens, neues BPE mit 8.192 Einträgen. Ziel sind 91.245.312 Parameter und etwa 2B verarbeitete Tokens. | CPU-Ersatzjob `5861592` erfolgreich. H200-Ersatzpilot `5868834` erreichte 250 Updates. Für Full Run `5861588` zeigt W&B etwa **1,29–1,30 BPB bei 2B Tokens**. Exakten BPB und Slurm-Endstatus aus den Laufartefakten übernehmen. |

Die Baseline liegt lokal unter `runs/gsc-a1-baseline-2026-11-29/`. Ihr
`run.json` protokolliert PyTorch `2.11.0+cu128`, Seed 0, Batchgröße 32,
Kontext 512, acht Schichten, acht Köpfe, Breite 512 und AdamW mit
Spitzenlernrate `0.001`, 500 Warmup-Updates und Weight Decay `0.1`.
Die Kursvalidierung umfasst 5.440 Dokumente, 15.733.430 UTF-8-Bytes und
4.507.187 bewertete Tokens mit der Originaltokenisierung. Der Split
verwendet Seed 0 und die konfigurierte Validierungsquote 0,01.
[Baseline-Bericht und Grafik](results/a1-baseline.md)

## GELU als Modellablation

In jedem Block berechnet der gegatete Feedforward-Teil
`down(activation(gate(h)) * up(h))`. Hier ist `h` der normalisierte
Residualstrom. GELU ändert die nichtlineare Abbildung des Gates, während
die Abmessungen und Parameterzahlen gleich sind. Der Vergleich untersucht,
ob sich dadurch die Vorhersagequalität unter demselben Budget verbessert.

Beide Läufe starten aus frisch initialisierten Gewichten. Für die
Interpretation gelten derselbe Seed, dieselben Tokenfenster und dieselbe
Lernratenschedule als Sollwerte. Beim lokalen 150-Schritte-Pilot mit
je 153.600 Trainingstokens erzielte SiLU **2,88517 BPB** und GELU
**2,88642 BPB**. Der kleine Abstand im Pilot reicht für die Funktionsprüfung.
Die aussagekräftige Messung kommt aus dem finalen Lauf.

Die erste Einreichung `5861490` nutzte den Pfad `runs/a1-baseline`.
Der Trainer verweigert bereits vorhandene Ausgabeverzeichnisse. Deshalb
vor der Ergebnisübernahme Jobstatus, tatsächlich benutzten Ausgabeordner,
`start_step: 0` im Log und `activation: gelu` in `run.json` abgleichen.
`--activation gelu` legt die Wahl auch bei wechselnden JSON-Vorgaben
explizit fest. [Kursvorgaben zur Modellablation](assignment.md#5-implement-and-train-one-modification)

## FineWeb-Edu small als Datenvergleich

Der Builder liest das gepinnte FineWeb-Edu-Repository
`HuggingFaceFW/fineweb-edu@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
per Parquet in Batches. Für small verwendeten wir `sample/10BT/`,
`--min-score 3` und `--max-tokens 456968855`. Er verwirft exakte
Textduplikate und exakte Übereinstimmungen mit dem Baseline-Validierungstext.
Er kodiert vollständige Dokumente bis zur Tokenobergrenze und setzt
Endmarker zwischen den Dokumenten.
[Hugging Face FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

GSC1-Job `5861507` brauchte **7 min 27 s**, nutzte PyArrow `26.0.1`
und schrieb `data/a1/fineweb-edu` mit **340.581 Dokumenten**,
**456.968.815 Tokens** und **1.618.673.455 Textbytes**. Der Originalpool
hatte 456.968.855 Tokens. Die Differenz von 40 Tokens entsteht an der
Obergrenze für vollständige Dokumente. Zwei `cmp`-Prüfungen auf GSC1
bestätigten identische `tokenizer.json` und `val.bin`.

Im Training dient `--activation silu --precision float32` dazu, den
Dateneffekt gegen die SiLU-Baseline zu messen. Mit demselben Tokenizer
bedeutet ein Unterschied im BPB hier einen Unterschied in der Leistung
der trainierten Modelle auf derselben Validierung. Wenn uns zusätzlich
der Einfluss der Textauswahl auf das BPE interessiert, können wir zwei
4.096er-Tokenizers auf gleich großen UTF-8-Stichproben fitten und auf
identischem Text Tokens pro Byte vergleichen.

Der H200-Job `5861525` war für diese small-Konfiguration eingereicht und
hatte eine späte Startschätzung. Bei der späteren Abfrage war er aus der
Warteschlange verschwunden. Der RTX-2080-Ti-Lauf für den Datenvergleich
ist Job `5861586` mit dem Namen `fwe-small-2080ti`. Seine Logs heißen
`logs/fwe-small-2080ti-5861586.out` und `logs/fwe-small-2080ti-5861586.err`.

### Gemeldete W&B-Messpunkte

| Verarbeitete Tokens, gerundet | SiLU-Baseline | FineWeb-Edu small | Edu minus Baseline |
| ---: | ---: | ---: | ---: |
| 250M | 1,43051 | 1,49759 | +0,06708 |
| 400M | 1,36813 | 1,43649 | +0,06836 |
| 500M | 1,34574 | 1,41539 | +0,06965 |

Beide Läufe verbessern sich auf der gemeinsamen Kursvalidierung. Der
Abstand bleibt annähernd konstant und wächst an den drei gemeldeten
Punkten leicht. Bei rund 500M Tokens liegt Edu small etwa **5,2 %** über
der Baseline. Das Ergebnis gilt für den gemeinsamen Validierungstext.
Für eine Aussage zur Spezialisierung auf Bildungstext wären die
Checkpoints auf demselben getrennten Edu-Testset zu bewerten. Die Tabelle
basiert auf gerundeten, vom Nutzer aus W&B gemeldeten Messwerten.
`metrics.jsonl` und `run.json` liefern die exakten Schritte,
Checkpoint-Auswahl und Laufkonfiguration.

## FineWeb-Edu big für die bestmögliche Modellqualität

Die große Aufbereitung streamt `sample/100BT/` derselben Revision, filtert
auf Score 4 oder 5 und schreibt maximal **3.000.000.000 Pool-Tokens**
nach `data/a1/fineweb-edu-score4-v8192-3b`. Das geplante `train.bin`
belegt bis zu 12 GB. Das neue BPE verwendet bis zu 32 MiB ausgewähltes
Trainingstextmaterial. Die 5.440 ursprünglichen Validierungsdokumente
werden mit diesem BPE neu kodiert. Der UTF-8-Text und seine Prüfsumme
bleiben die Referenz. Die tatsächlich erreichte Poolgröße, Anzahl der
Dokumente und Prüfsummen stehen nach Abschluss in `meta.json`.

Der lokale Smoke-Test aus `sample/100BT/` erzeugte **499.707 Pool-Tokens**
aus 382 Dokumenten mit einem neuen 8.192er-BPE. Dieses kleine Datenpaket
ist der Eingang des 250-Schritte-Piloten `5861573`. Das Vollmodell und
die Batchgröße des Piloten entsprechen dem geplanten großen Training.
Der kleine Pool und sein separat gefittetes BPE dienen der
Durchsatzmessung. Für die Qualitätsaussage verwenden wir den Full Run
mit dessen eigenem Tokenizer.

Der CPU-Ersatzjob `5861592` lief mit drei Stunden Walltime und endete
mit `COMPLETED` (`0:0`). Die genaue Poolgröße ist aus den Metadaten zu
übernehmen. Beim Pilot `5861573` zeigt `logs/llm-student-5861573.err`
einen `FileNotFoundError` für `assignment1/configs/h200-large.json`.
Der Abbruch erfolgte beim Einlesen der Konfiguration. Nach dem Kopieren
der JSON-Datei wurde Ersatzpilot `5868834` auf `IT010155` eingereicht.
Er nutzt den fertigen 3B-Pool und dessen Tokenizer für 250 Updates mit BF16.
Er startete am 3. Dezember um 11:24:59 Uhr und erreichte alle 250 Updates
mit 8.192.000 verarbeiteten Tokens. Das Log bestätigt 91.245.312 Parameter,
CUDA und BF16. Der Validierungs-BPB sank im kurzen Lauf von 3,39830 auf
2,60752. W&B synchronisierte den Lauf. [W&B-Pilot](https://forge.coreweave.com/wandb/helseibt-university-of-graz/MyGPT2026/runs/yts6jqdl)

Zwischen der ersten und letzten Validierung vergingen **48,31 s** für
8.192.000 Trainingstokens. Das entspricht einem effektiven Durchsatz von
rund **169.600 Tokens/s** einschließlich Schlussvalidierung. Linear
hochgerechnet ergibt der kurze Pilot rund **3 h 17 min für 2B** und
**4 h 55 min für 3B**. Slurm-Setup, Datenprüfsummen und längere
Lastschwankungen kommen zur Schätzung hinzu. Verwende den abschließenden
Slurm-Status und den Laufzeitpuffer für die Freigabeentscheidung.

Der Full Run ist für einen H200 auf `IT010155` mit
`--account=idea_stud --partition=idea_stud --gres=gpu:h200.140gb:1`
als Job `5861588` mit `--hold` und sechs Stunden Walltime eingereicht.
Ausgabeordner ist `runs/a1-h200-large`, der gleichnamige W&B-Run ist
konfiguriert. Nach der Pilotmessung meldete der Nutzer, dass der
Full Run läuft. Die Konfiguration nutzt
BF16-Autocast, SiLU, zwölf Schichten,
zwölf Köpfe, Breite 768, Kontext 512, Batchgröße 64, Seed 0 und AdamW
mit Spitzenlernrate `0.0006` sowie 1.000 Warmup-Updates. Bei 61.036
Updates ergeben sich **2.000.027.648 verarbeitete Trainingstokens**.
Den endgültigen Step-Count und die Slurm-Walltime anhand des Piloten
festlegen. Ein größerer Pool bestimmt, aus wie viel Material das Training
ziehen kann. Die Anzahl verarbeiteter Tokens ergibt sich aus
`Updates × Batchgröße × Kontext`.
[H200-Konfiguration](configs/h200-large.json) · [Jobbefehle und Laufzeitschätzung](h200-run.md)

Dieser Lauf kombiniert Datenfilter, Poolgröße, neues Vokabular,
Modellgröße, Präzision und Rechenbudget. Ein niedrigerer BPB beantwortet
die Frage, ob die Gesamtkonfiguration besser ist. Für Details zu einzelnen
Ursachen liefern GELU und der kleine Datenvergleich die kontrollierten
Messungen. Die Referenz für Vergleiche über verschiedene Tokenizer hinweg
ist **BPB auf identischem Validierungstext**, möglichst mit beiden
Checkpoints nachträglich in FP32 gemessen. Der offizielle Leaderboard-Text
ist ein separater Holdout des Kurses.

### W&B-Ergebnis vom 7. Dezember

Bei rund 500M Trainingstokens liegt der große H200-Lauf im Screenshot
ungefähr auf Höhe von Edu small und hinter der SiLU-Baseline. Nach
rund 2B Tokens liegt der H200 bei etwa **1,29–1,30 BPB**, gegenüber
**1,34574 BPB** am Ende der 500M-Baseline. Die Kurve zeigt damit
bessere Endqualität bei höherem Budget. Aus ihr lässt sich kein Vorteil
bei festem Trainingsbudget oder der isolierte Effekt des Edu-Filters
ableiten. Der Loss pro Token verwendet im großen Lauf andere
Token-Einheiten. BPB normalisiert über die Bytes des Validierungstextes.
Die H200-Werte sind aus dem Screenshot abgelesen. Für den Bericht
den besten und letzten Punkt aus `metrics.jsonl` übernehmen.

## Änderungen im Repository

| Datei oder Stand | Zweck und Herkunft |
| --- | --- |
| Git-Commit `88fef1f` | Setzte `activation` in `configs/final.json` für GELU auf `gelu`. Der lokale Arbeitsstand zum Protokolldatum enthält wieder `silu`. Historische Läufe anhand ihres gespeicherten `run.json` identifizieren. |
| `code/prepare_fineweb_edu.py` | Codex ergänzte Parquet-Streaming für `10BT` und `100BT`, Score- und Duplikatfilter, Validierungsabgleich, die Tokenobergrenze und optionales BPE-Fitting. |
| `code/model.py` | Codex schaltete SDPA auch für CUDA-BF16 frei, damit PyTorch auf der H200 einen passenden kausalen Kernel wählen kann. Der CUDA-Kernel und sein Durchsatz sind Gegenstand des Piloten. |
| `configs/h200-large.json` | Eigene Konfiguration für das große Experiment mit expliziter Modellgröße und Lernratenschedule. |
| `h200-run.md`, `experiments.md` | Befehle für die H200-Läufe und Protokoll der Entscheidungen, Jobstände und Artefakte. |

Beim Dokumentieren zeigte Git die Änderungen an `model.py` und
`final.json` sowie die neuen H200- und FineWeb-Edu-Dateien im lokalen
Arbeitsbaum. Ein Lauf archiviert die tatsächlich verwendete Python-Quelle
in `source/` und ihre Hashes in `run.json`. Das ist bei Änderungen per
`scp` aussagekräftiger als der Git-Stand allein.

## Nach Abschluss jedes Laufs festhalten

1. **Slurm:** Job-ID, Node, GPU, Partition, Start und Ende, Status,
   Exitcode, Walltime und die beiden Logs. Bei `sbatch --wrap` für die
   Datenaufbereitung landen beide Ausgaben im selben Log.
2. **Daten und Konfiguration:** `data-meta.json` und `run.json` aus dem
   jeweiligen Lauf behalten. Für FineWeb-Edu kommen Revision, Score,
   tatsächliche Pool-Tokens, Dokumentzahl, Tokenizer- und
   Validierungsprüfsummen aus `meta.json` hinzu.
3. **Metriken:** `metrics.jsonl` archivieren. Beste Validierungs-BPB mit
   Schritt und verarbeitetem Tokenstand sowie letzte Zeile festhalten.
   Trainerzeit und Slurm-Walltime sind unterschiedliche Messgrößen.
   Vor einem Vergleich prüfen, ob der Lauf sein vorgesehenes Budget erreicht hat.
4. **Reproduzierbarkeit:** `source/`, `environment.txt`, `tokenizer.json`,
   `best.pt`, `last.pt` sowie den genauen Startbefehl aufbewahren. Zusätzlich
   W&B-Run-URL und bei einem Hugging-Face-Upload die Commit-SHA festhalten.
   Der Run-Name allein kann sich wiederholen. [W&B-Projekt mygpt2026](https://wandb.ai/helseibt-university-of-graz/mygpt2026)
   Die aktuellen Checkpoints speichern Modellgewichte. Für eine exakte
   Trainingsfortsetzung wäre auch der Optimizer- und Zufallszustand nötig.

Die Jobstatus-Angaben stammen aus den vorliegenden Terminalausgaben und
Nutzerrückmeldungen. Ergebnisse, die dort noch fehlen, werden aus den
jeweiligen Laufartefakten nachgetragen. Codex unterstützte beim Code,
den lokalen Prüfungen, den Slurm-Befehlen und diesem Protokoll.

## Nächster Qualitätslauf

Zielgröße ist möglichst niedriger BPB auf dem bestehenden allgemeinen
Validierungstext. Ein eigener Edu-Holdout kann zusätzlich zeigen, ob
eine Mischung Bildungsinhalte besser modelliert. Der Kurs-Holdout
bleibt der Bewertung vorbehalten.

Die nächsten Ablationen gehen von der kleinen archivierten SiLU-Baseline
mit gebundenen Gewichten, 4.096er-BPE und 27.795.968 Parametern aus.
Jede Variante beginnt mit zufälliger Initialisierung. Einen kurzen
Kontrolllauf und seine Variante mit identischem Tokenbudget und
Lernratenplan vergleichen. Bei 1.526 Updates, Batch 32 und Kontext 512
sind das 25.001.984 Tokens. Für kurze Läufe Warmup und Evaluation vorab
festlegen (z. B. 25 Warmup-Schritte, Evaluation alle 250 Updates).
Die aussichtsreichste Variante bei 500M bestätigen. Der bestehende
500M-Lauf ist die Referenz beim vollen Budget.

Für die abschließende Skalierung auf der H200 gibt es die Konfiguration mit 91.245.312
Parametern, gemeinsamem 8.192er-BPE für alle Quellen und rund 2B
verarbeiteten Tokens. Das sind 21,9 Tokens pro Parameter. Rund 20
ist hier ein Ausgangspunkt für die Budgetwahl. Chinchilla untersuchte
ein anderes Modell- und Datenregime, und unsere bisherige Messung
bestimmt kein lokales Optimum. [Hoffmann et al.](https://arxiv.org/abs/2203.15556)

1. **Daten vorbereiten.** Allgemeines FineWeb und FineWeb-Edu mit
   demselben BPE kodieren. Val-Dokumente ausschließen und über beide
   Quellen hinweg deduplizieren, da Edu aus FineWeb stammt. Die
   Mischanteile auf verarbeitete Tokens beziehen und mit Seed,
   Dataset-Revision, Tokenizer-Hash und tatsächlichen Anteilen loggen.
2. **Kleine Proxy-Läufe vergleichen.** Allgemein/Edu-Anteile von
   100/0, 75/25, 50/50 und 0/100 testen. Pro Mischung dieselbe kleine
   Architektur und zunächst rund 25M verarbeitete Tokens verwenden.
   Für mehr Vielfalt Edu nach `int_score` 3 und 4–5 stratifizieren und
   aus mehreren Crawl-Snapshots ziehen. Als ersten Mix 75/15/10 Prozent
   allgemeine/Edu-3/Edu-4–5-Tokens gegen die kleine Kontrolle prüfen.
   Die Anteile sind Versuchswerte. Kandidaten nach allgemeinem Validierungs-BPB bewerten und Edu-BPB
   separat berichten. Bei knappem Ergebnis die beiden besten Mischungen
   mit einem zweiten Seed wiederholen. Das nutzt das Prinzip der
   RegMix-Proxy-Läufe. Eine Regression wird erst bei mehr Messpunkten
   sinnvoll. DoReMi erfordert zusätzlich ein Referenzmodell und einen
   Proxy für die Gruppen-Gewichtung. [RegMix](https://arxiv.org/abs/2407.01492)
   [DoReMi](https://arxiv.org/abs/2305.10429)
3. **Daten-Annealing prüfen.** Ein konstanter Mix mit 25 % Edu und ein
   Lauf mit 20 % Edu in den ersten 80 % und 45 % Edu in den letzten
   20 % verarbeiten insgesamt je 25 % Edu. Für den Vergleich dieselben
   Textfenster auf beide Läufe verteilen und nur ihre zeitliche Anordnung
   ändern. Den Cosine-Lernratenplan und die Verteilung der Edu-Stufen
   konstant halten. Der aktuelle Loader zieht zufällige Fenster aus
   einer Datei. Ein zeitlicher Mix braucht eine schrittabhängige Auswahl.
4. **Auf dem H200 bestätigen.** Den besten Kandidaten mit 91M Parametern
   und rund 2B Tokens trainieren. Trainingsplan, BF16, Validierung und
   Berichtsmessung wie beim großen Edu-Lauf wählen. Beide besten
   Checkpoints zusätzlich auf demselben Text in FP32 auswerten.
5. **Midtraining bei Bedarf testen.** Vom besten vorhandenen 8.192er-
   Checkpoint kann ein separater Warmstart auf einer stärker allgemeinen
   Mischung prüfen, ob der Kurs-BPB noch sinkt. Die aktuellen
   Checkpoints enthalten Modellgewichte. Ein exakt fortsetzbarer
   Trainingslauf oder ein Wechsel der Mischung innerhalb derselben
   Optimizer-Historie braucht entsprechende Unterstützung im Trainer.
   [SmolLM2 und mehrstufiges Training](https://arxiv.org/abs/2502.02737)

Für den Pflichtvergleich bleiben die archivierten SiLU- und GELU-Läufe
die Abgabekandidaten. [Berichtsentwurf](results/a1-report-draft.md)
