# Versuchsprotokoll für MyGPT2026

Stand 1. Dezember 2026. Die archivierte SiLU-Baseline erreichte **1,34574
Validierungs-BPB**. Wir nutzen sie als Referenz für den GELU-Vergleich und
den FineWeb-Edu-Datenvergleich. Der große H200-Lauf soll die Modellqualität
mit mehr Rechenbudget verbessern und ändert mehrere Faktoren gemeinsam.

## Laufübersicht

| Versuch | Vergleich und Konfiguration | Infrastruktur und belegter Stand |
| --- | --- | --- |
| **SiLU-Baseline** | Kurskorpus, BPE 4.096, 27.795.968 Parameter, 30.518 Updates und 500.006.912 verarbeitete Tokens | RTX 2080 Ti, FP32. Finaler Checkpoint bei 1,345737706 BPB. Trainerzeit bis zur letzten Validierung 4 h 31 min 13 s. Lauf lokal archiviert. |
| **GELU** | Einzige geplante Modelländerung ist **SiLU → GELU** im gegateten Feedforward-Block. Derselbe Kurskorpus und dasselbe Budget wie bei der SiLU-Baseline. | RTX 2080 Ti, FP32 vorgesehen. Für Job `5861493` liegt in diesem Protokoll die ID vor. Abschluss, exakte Konfiguration und End-BPB anhand seiner Artefakte nachtragen. |
| **FineWeb-Edu small** | Score ≥3, 456.968.815 Pool-Tokens, Baseline-BPE mit 4.096 Einträgen, SiLU und 500.006.912 Trainingstokens vorgesehen. | CPU-Aufbereitung `5861507` abgeschlossen. RTX-2080-Ti-Job `5861586` zuletzt `RUNNING` auf `IT010146` in `gpu`. `run.json` und Ergebnis nach Abschluss übernehmen. |
| **FineWeb-Edu big** | Score ≥4, Pool bis 3B Tokens, neues BPE mit 8.192 Einträgen. Ziel sind 91.245.312 Parameter und etwa 2B verarbeitete Tokens. | CPU-Aufbereitung `5861584` erreichte im vorliegenden Log 300.000.015 gepackte Tokens. H200-Pilot `5861573` zuletzt für `IT010155` vorgemerkt, Status `PENDING (Resources)`, Startschätzung 2. Dezember um 01:32 Uhr. |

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

Der Full Run ist für einen H200 auf `IT010155` mit
`--account=idea_stud --partition=idea_stud --gres=gpu:h200.140gb:1`
als Job `5861588` mit `--hold` und sechs Stunden Walltime eingereicht.
Ausgabeordner ist `runs/a1-h200-large`, der gleichnamige W&B-Run ist
konfiguriert. Freigabe nach erfolgreicher Datenaufbereitung und
Pilotmessung inklusive Laufzeitpuffer. Die Konfiguration nutzt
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
