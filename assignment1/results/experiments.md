# Versuchsprotokoll für MyGPT2026

Stand 13. Dezember 2026. Pflichtvergleich auf der RTX 2080 Ti: 8×64 mit 1,345738 BPB und 16×64 mit 1,324452 BPB. Beide Modelle verwenden SiLU und geteilte Gewichte. Der 3B-H200-Lauf ist ein separates Skalierungsexperiment.

## Quellen zu den Experimenten

| Experiment | Primärquelle | Was wir daraus übernommen oder geprüft haben |
| --- | --- | --- |
| SiLU gegen GELU | Noam Shazeer (2020), [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202) | SwiGLU verwendet SiLU im Gate, GeGLU verwendet GELU. In unserem Pflichtvergleich blieb der gegatete Feedforward-Block gleich, während sich die Aktivierungsfunktion änderte. |
| Geteilte gegen separate Ausgabegewichte | Ofir Press und Lior Wolf (2017), [*Using the Output Embedding to Improve Language Models*](https://arxiv.org/abs/1608.05859) | Fachlicher Hintergrund zum Weight Tying. Unser Gegenversuch gibt der Ausgabe eigene Parameter. Im 500M-Paket starten beide Matrizen mit identischen Werten und können sich danach unabhängig ändern. |
| Mehr Heads und breitere Attention | Ashish Vaswani et al. (2017), [*Attention Is All You Need*, §3.2](https://arxiv.org/abs/1706.03762) | Grundlage für Multi-Head Attention. Bei 16×32 ändern wir die Aufteilung bei gleicher interner Breite. Bei 16×64 wächst auch die interne Attention-Breite. Die konkreten Formate und Ergebnisse stammen aus unseren Läufen. |
| GQA und KV-Cache | Joshua Ainslie et al. (2023), [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*](https://arxiv.org/abs/2305.13245) | Hypothese für einen späteren Versuch. Bei acht Query- und zwei KV-Heads entspräche der Cache einem Viertel der bisherigen Größe bei gleicher Sequenzlänge und Präzision. GQA und KV-Cache waren Gegenstand der Planung. |
| AdamW und Warmup | Ilya Loshchilov und Frank Hutter (2019), [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101) | Quelle für AdamW und entkoppelten Weight Decay. Die getesteten Warmup-Längen und der Vergleich gegen Cosinus stammen aus unserem Versuchsplan. |
| Warmup–Stable–Decay (WSD) | Shengding Hu et al. (2024), [*MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*, §4.2](https://arxiv.org/abs/2404.06395) | Quelle für die drei Phasen aus Warmup, konstanter Lernrate und Abfall. Unser 500M-Vergleich verwendet 500 Warmup-Updates, Spitzen-LR 0,001 und einen linearen Abfall auf null im letzten Fünftel. Diese konkreten Einstellungen gehören zu unserem Rezept. |
| FineWeb, FineWeb-Edu und Datenmix | Guilherme Penedo et al. (2024), [*The FineWeb Datasets*](https://arxiv.org/abs/2406.17557), [FineWeb-Edu-Datenkarte](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [Kursdaten](https://huggingface.co/datasets/idealab-cs2/fundamentals-of-llms-training-data) | Datenherkunft und Einordnung des Bildungs-Scores. Die Mischquoten, die Auswahl aus den Kursdaten und die Vergleiche auf unserem allgemeinen Validierungssplit sind im jeweiligen Lauf dokumentiert. |
| 4K- und 8K-Tokenizer | Rico Sennrich, Barry Haddow und Alexandra Birch (2016), [*Neural Machine Translation of Rare Words with Subword Units*](https://arxiv.org/abs/1508.07909) | Hintergrund zu BPE. Unsere Byte-Level-Implementierung, die Quellen des Fits und die Ergebnisse für 4.096 beziehungsweise 8.192 Einträge sind eigene Konfigurationen und Messungen. |
| Daten-Annealing und Fortsetzung | Loubna Ben Allal et al. (2025), [*SmolLM2: When Smol Goes Big*](https://arxiv.org/abs/2502.02737) | Beispiel für mehrstufiges Training mit wechselnden Datenmischungen. Unser Fortsetzungsversuch prüft ab demselben Checkpoint den Effekt einer späten Edu-Beimischung. |
| Auswahl von Datenmischungen | Qian Liu et al. (2025), [*RegMix: Data Mixture as Regression for Language Model Pre-training*](https://arxiv.org/abs/2407.01492), Sang Michael Xie et al. (2023), [*DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining*](https://arxiv.org/abs/2305.10429) | RegMix bewertet Mischquoten mit Proxy-Läufen und Regression. DoReMi schätzt Domänengewichte mithilfe eines Referenzmodells und eines Proxy-Modells. Unsere Mix-Ablationen verglichen direkt festgelegte Quoten. |
| Skalierung und wiederholte Daten | Jordan Hoffmann et al. (2022), [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556), Niklas Muennighoff et al. (2025), [*Scaling Data-Constrained Language Models*](https://jmlr.org/papers/v26/24-1000.html) | Orientierung für die gemeinsame Wahl von Modellgröße und Tokenbudget sowie für das Wiederverwenden begrenzter Trainingsdaten. Bei uns sind Trainingstokens geteilt durch Poolgröße Durchlauf-Äquivalente, weil Fenster mit Zurücklegen gezogen werden. |

## Laufübersicht

| Versuch | Vergleich und Konfiguration | Infrastruktur und belegter Stand |
| --- | --- | --- |
| **SiLU-Baseline** | Kurskorpus, BPE 4.096, 27.795.968 Parameter, 30.518 Updates und 500.006.912 verarbeitete Tokens | RTX 2080 Ti, FP32. Finaler Checkpoint bei 1,345737706 BPB. Trainerzeit bis zur letzten Validierung 4 h 31 min 13 s. Lauf lokal archiviert. |
| **GELU** | SiLU → GELU im gegateten Feedforward-Block. Archivprüfung auf GSC1 bestätigte `runs/a1-VARIANTID`, denselben Datenhash und übereinstimmende geprüfte Trainingssettings. | Job `5861493` abgeschlossen (`0:0`), Slurm-Walltime 4 h 26 min 39 s. Bestwert 1,351402360967532 BPB bei Schritt 30.518 und 500.006.912 Tokens. SiLU lag um 0,005665 BPB niedriger. |
| **FineWeb-Edu small** | Score ≥3, 456.968.815 Pool-Tokens, Baseline-BPE mit 4.096 Einträgen, SiLU und rund 500M Trainingstokens. | CPU-Aufbereitung `5861507` abgeschlossen. RTX-2080-Ti-Job `5861586` auf `IT010146` abgeschlossen (`0:0`), Slurm-Walltime 4 h 04 min 42 s. Gemeldeter W&B-Endpunkt **1,41539 BPB** bei rund 500M Tokens. |
| **FineWeb-Edu big** | Score ≥4, Pool bis 3B Tokens, neues BPE mit 8.192 Einträgen. Ziel sind 91.245.312 Parameter und etwa 2B verarbeitete Tokens. | CPU-Ersatzjob `5861592` erfolgreich. H200-Ersatzpilot `5868834` erreichte 250 Updates. Für Full Run `5861588` zeigt W&B etwa **1,29–1,30 BPB bei 2B Tokens**. Exakten BPB und Slurm-Endstatus aus den Laufartefakten übernehmen. |

Die Baseline liegt lokal unter `runs/gsc-a1-baseline-2026-11-29/`. Ihr
`run.json` protokolliert PyTorch `2.11.0+cu128`, Seed 0, Batchgröße 32,
Kontext 512, acht Schichten, acht Köpfe, Breite 512 und AdamW mit
Spitzenlernrate `0.001`, 500 Warmup-Updates und Weight Decay `0.1`.
Die Kursvalidierung umfasst 5.440 Dokumente, 15.733.430 UTF-8-Bytes und
4.507.187 bewertete Tokens mit der Originaltokenisierung. Der Split
verwendet Seed 0 und die konfigurierte Validierungsquote 0,01.
[Baseline-Bericht und Grafik](results/2026-12-13_A1-Pretraining_Report_Baseline.md)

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
   Die Run-Historien und Konfigurationen lassen sich lokal mit
   `python assignment1/results/export_wandb.py` als CSV und JSON sichern.
   Der private Exportordner `wandb-export/` ist in Git ausgeschlossen.
   Vor einer Veröffentlichung sensible Pfade, interne Notizen und private
   Run-URLs prüfen und redigieren.
   Die aktuellen Checkpoints speichern Modellgewichte. Für eine exakte
   Trainingsfortsetzung wäre auch der Optimizer- und Zufallszustand nötig.

Die Jobstatus-Angaben stammen aus den vorliegenden Terminalausgaben und
Nutzerrückmeldungen. Ergebnisse, die dort noch fehlen, werden aus den
jeweiligen Laufartefakten nachgetragen. Codex unterstützte beim Code,
den lokalen Prüfungen, den Slurm-Befehlen und diesem Protokoll.

## Kurzvergleich mit geteilten und getrennten Gewichten (8. Dezember 2026)

Beide Jobs verwenden SiLU, den 4.096er-Kurstokenizer, `data/a1/final`,
Seed 0 und die RTX 2080 Ti auf IT010146 in FP32. Das Vergleichsbudget
beträgt 1.526 Updates mit je 32 Sequenzen à 512 Tokens. Maßgeblich ist
der finale Validierungs-BPB bei gleichem Tokenbudget.

| Variante | Slurm-Job | Parameter | Letzter bestätigter Stand | Finaler val_bpb | Bester val_bpb | Slurm-Laufzeit |
| --- | --- | ---: | --- | ---: | ---: | --- |
| Tied | 5881331 | 27.795.968 | COMPLETED, ExitCode 0:0, 25.001.984 Tokens | 1,811492 | 1,811492 bei Schritt 1.526 | 00:19:17 |
| Untied | 5881358 | 29.893.120 | Finale Evaluation bei 25.001.984 Tokens, Slurm-Endstatus offen | 1,921284 | 1,921284 bei Schritt 1.526 | offen |

Der Tiefentest `depth10-25m.uELMHg` erreichte bei gleichem Budget
1,861826 finale BPB (+0,050334 gegenüber der Kontrolle). Der folgende
Head-Test `heads16-25m.vNIKQ9` (Job 5881529, COMPLETED, ExitCode 0:0)
verwendete acht Schichten, 16 Heads à 32 Kanäle und 27.795.968 Parameter.
Bei 25.001.984 Tokens erreichte er 1,831389 BPB (+0,019897 zur Kontrolle).
Er lag bei Schritt 250 knapp vorne und ab Schritt 500 an jeder Evaluation
zurück. Slurm-Laufzeit 00:20:47 gegenüber 00:19:17 für die Kontrolle.

Der Pilot mit 16 Heads à 64 Kanälen wurde als Job `5881534`
eingereiht (W&B: `heads16-wide-25m.zm6XGI`, Metriken:
`runs/heads16-wide-25m.zm6XGI/metrics.jsonl`). Er verwendet geteilte
Ein- und Ausgabegewichte, 36.184.576 Parameter und dasselbe 25M-Budget.
Der Lauf endete mit `COMPLETED` und ExitCode `0:0` nach 00:27:36.
Finaler Validierungs-BPB: 1,872246.

Der Warmup-Pilot `5881536` (`warmup100-25m.wyJpBi`) wurde aus dem
8×64-Tied-Kontrollsnapshot mit `--warmup 100` eingereiht. Die Kontrolle
verwendete 25 Warmup-Schritte. Das Budget bleibt bei 25.001.984 Tokens.
Der Lauf endete mit `COMPLETED` und ExitCode `0:0` nach 00:18:02.
Finaler Validierungs-BPB: 1,673113, eine Verbesserung von 0,138379
gegenüber der 8×64-Kontrolle. Die vierte Kombination, 16×64 mit 100 Warmup-Schritten,
wurde als Job `5881540` eingereiht. Die Metriken liegen auf GSC1 unter
`runs/heads16x64-warmup100-25m.kpEBkS/metrics.jsonl`. Alle vier
Kombinationen endeten mit `COMPLETED` und ExitCode `0:0`.

| Attention | Warmup | Job | Finaler BPB bei 25.001.984 Tokens | Slurm-Laufzeit |
| --- | ---: | ---: | ---: | --- |
| 8×64 | 25 | 5881331 | 1,811491851 | 00:19:17 |
| 8×64 | 100 | 5881536 | 1,673112769 | 00:18:02 |
| 16×64 | 25 | 5881534 | 1,872246432 | 00:27:36 |
| 16×64 | 100 | 5881540 | 1,804670645 | 00:24:55 |

Der längere Warmup senkte den BPB um 0,138379082 bei 8×64 und um
0,067575787 bei 16×64. Der Gewinn fiel bei 16×64 um 0,070803295 BPB
kleiner aus. Bei Warmup 100 lag 8×64 um 0,131557876 BPB vorne.
Für die Diagnose der Optimierung beträgt der mittlere Trainingsloss der
Kontrolle über Schritte 1.427–1.526 genau 4,39933 Nats pro Token (gerundet).

Untied lag am Ende um 0,109792 BPB höher. Für den Datenvergleich dient
Job 5881331 als allgemeine Kontrolle. Zwei weitere Tied-Varianten
verwenden denselben 4.096er-BPE und jeweils 36.624 allgemeine sowie
12.208 Edu-Fenster à 512 Zieltoken. Beide ziehen innerhalb jeder Quelle
dieselben Fenster. Der konstante Mix verwendet acht Edu-Fenster pro
32er-Batch. Beim späten Schwerpunkt entfallen 7.814 Edu-Fenster auf die
ersten 1.221 Updates und die übrigen 4.394 auf die letzten 305 Updates.

Beide Mix-Läufe wurden am 8. Dezember 2026 eingereiht. Bei der ersten
Slurm-Abfrage standen beide auf `PENDING (Priority)`.

Alle drei Läufe endeten mit `COMPLETED` und ExitCode `0:0`. Bei
Schritt 1.526 (25.001.984 Tokens) ergaben die vom Nutzer aus den
GSC1-Logs ausgelesenen Werte auf dem allgemeinen Validierungssplit:

| Mischung | Finaler val_bpb | Δ zur Kontrolle | Slurm-Laufzeit |
| --- | ---: | ---: | ---: |
| Allgemeine Kursdaten | 1,811492 | 0 | 00:19:17 |
| Konstant 25 % Edu | 1,883320 | +0,071828 | 00:18:45 |
| Später Edu-Schwerpunkt | 1,837235 | +0,025743 | 00:19:05 |

Die spätere Gewichtung senkte den finalen BPB gegenüber dem konstanten
Mix um 0,046085. Die allgemeine Kontrolle erzielte den niedrigsten BPB.
Der Vergleich gilt für Seed 0 und dieses Kurzbudget.

| Mischung | Job-ID | W&B-Name | Logverzeichnis relativ zum GSC1-Projekt |
| --- | --- | --- | --- |
| Konstant | 5881372 | `mix25.EcQmZ4-constant` | `job-snapshots/mix25.EcQmZ4/constant/logs` |
| Später Edu-Schwerpunkt | 5881373 | `mix25.EcQmZ4-late` | `job-snapshots/mix25.EcQmZ4/late/logs` |

![W&B-Verlauf der beiden Mix-Läufe](results/mix25-wandb.png)

Die durchgezogene Kurve (später Schwerpunkt) liegt beim ersten sichtbaren
Validierungspunkt nach Trainingsbeginn bei 4,096 Mio. Tokens bereits unter
der gestrichelten Kurve (konstant), sowohl bei BPB als auch beim Loss.
Der Vorsprung bleibt bis zur letzten Evaluation sichtbar. Er entstand
bereits in der Phase mit 20 % Edu, also vor der Umstellung auf rund
45 % nach Schritt 1.221 (rund 20 Mio. Tokens). Das Ende allein zeigt
daher keinen isolierten Nutzen der Erhöhung. Beide Kurven gehören zu
Seed 0. Die reine Kursdaten-Kontrolle fehlt in dieser Abbildung.

Slurm schreibt je Job `<Jobname>-<Job-ID>.out` und `.err` in das
angegebene Snapshot-Logverzeichnis. Die numerische Zeitreihe liegt
separat unter `runs/<W&B-Name>/metrics.jsonl`, die Einstellungen in
`run.json`. Das lokale Archiv `runs/mix25-logs.tar.gz` enthält alle
zwölf Dateien. Die drei Metriklogs enthalten je 1.527 Zeilen.

![Validierungsverlauf aller drei Läufe und Abstand zur Kurskontrolle](results/mix25-vergleich.png)

Alle drei starten bei gleichem BPB (auf fünf Nachkommastellen).
An allen sieben späteren Evaluationen führt die Kontrolle vor dem
gestuften und dem konstanten Mix. Bei Schritt 1.000, der letzten
Evaluation vor dem Wechsel, beträgt der Vorsprung des gestuften Mixes
gegenüber dem konstanten 0,04872 BPB. Am Ende sind es 0,046085.
Eine Evaluation genau am Wechsel fehlt.

Die Tied-Werte stammen aus `runs/tied-25m.31C9I6/metrics.jsonl` auf GSC1,
Status und Laufzeit aus Slurm.

### W&B-Anzeigenamen

| Aktueller Anzeigename | Run-Ordner auf GSC1 oder Slurm-Job |
| --- | --- |
| `tied-out-p.-25m` | `runs/tied-25m.31C9I6` |
| `untied-out-p.-25m` | Job 5881358 |
| `mix25_fineweb&edu-constant` | `runs/mix25.EcQmZ4-constant` |
| `mix25_fineweb&edu-late-data-anneal` | `runs/mix25.EcQmZ4-late` |

Für neue Anzeigenamen zuerst die geänderte Einstellung nennen, dann
Datenbasis und Tokenbudget ergänzen. Beispiele:
`warmup100-fineweb-25m`, `heads16x64-fineweb-25m` und
`mix-edu20-to45-last20pct-25m`. Seed und weitere Einstellungen
stehen in `run.json`. GSC1-Pfade und Slurm-Job-IDs bleiben
bei einer Umbenennung in W&B gleich.

## Hypothesen und Prüfkriterien

**16×64 bei 500M.** Der vorbereitete Tied-Lauf verwendet 16 Query-,
Key- und Value-Heads à 64 Kanäle bei Modellbreite 512. Gegenüber
der 8×64-SiLU-Referenz bleiben Kursdaten, 4.096er-BPE, Seed 0,
Warmup 500 und FP32 auf der RTX 2080 Ti gleich. Die breitere
Attention erhöht die Gesamtparameterzahl von 27.795.968 auf
36.184.576. Hypothese: Die zusätzliche Attention-Kapazität könnte
bei 500.006.912 Tokens den besten BPB verbessern, obwohl 16×64 bei
25M mit Warmup 100 um 0,131558 BPB zurücklag. Verglichen werden
bester BPB, Verlauf und Slurm-Laufzeit. Das Paket
`runs/a1-heads16x64-500m.tar.gz` wurde auf GSC1 als Job `5890699`
eingereiht. Der Metadatenhash der Kursdaten stimmte beim Einreichen
mit der Baseline überein. Das Ausgabeverzeichnis ist
`runs/heads16x64-fineweb-500m.pVRtRh`. Die vollständige Kopie liegt unter `runs/heads16x64-fineweb-500m.pVRtRh-complete/`. Job 5890699 endete mit COMPLETED (0:0) nach 05:47:40. Bester und letzter Wert: 1,324452419 BPB bei Schritt 30.518 nach 500.006.912 Tokens.
Der gleiche 16×64-Stand wurde auf IT010155 mit H200 und FP32 als
Job `5890702` eingereicht. Der Metadatenhash der Kursdaten stimmte
mit der Baseline überein. Run-Ordner:
`runs/heads16x64-fineweb-500m-h200.63GND3`. Der H200-Log endet
bei 500.006.912 Tokens und 1,319685378 BPB (68,87 Minuten Trainerzeit).
16×64 liegt an allen 31 gemeinsamen Evaluationen nach Trainingsbeginn
unter der ursprünglichen 8×64-Baseline. Auch auf der RTX 2080 Ti lag 16×64 bei allen 31 Evaluationen nach dem Start vorne.
Gegen Mixed-8K mit 8×64 auf der H200 liegt 16×64 mit 4K an 25 der
31 Messpunkte vorn, kostet aber rund 15,5 Minuten mehr Trainerzeit.

![500M-Vergleich für 16×64 über Tokens und Zeit](results/a1-heads16x64-comparison.png)

Der Folgelauf kombiniert 16×64 mit dem bereits kodierten Mixed-8K-Pool
und dem Cosinusplan auf der H200 in FP32. Eine zweite Kette kodiert
dieselben Texte mit dem reinen FineWeb-8K-BPE neu und trainiert 8×64
als Kontrolle zur Mixed-8K-Variante. Der Starter
`submit-h200-tokenizer-followups.sh` bestätigte bei der Einreichung die
Prüfsummen des Mixed-8K-Manifests, des reinen FineWeb-8K-Tokenizers
und beider Originalsplits.

| Abschnitt | Job-ID | Pfad relativ zum Projekt |
| --- | ---: | --- |
| 16×64 Mixed-8K, H200 | 5890745 | `runs/heads16x64-mixed8k-500m-h200.I8UoNd` |
| FineWeb-8K, CPU-Aufbereitung | 5890746 | `data/a1/baseline-fineweb8k-500m-h200.0zy8pZ` |
| 8×64 FineWeb-8K, H200 | 5890747 | `runs/baseline-fineweb8k-500m-h200.0zy8pZ` |

Job 5890747 wartet mit `afterok:5890746` auf die Aufbereitung.
Job 5890745 ist unabhängig. Bei gleichem Tokenbudget ist die
Referenz für den Kombilauf 1,319685378 BPB (16×64, 4K). Für den
reinen FineWeb-8K-Lauf ist sie 1,325964418 BPB (8×64, Mixed-8K).
Zusätzlich ganze BPB-Kurve und Zeit bis zur Referenz vergleichen.

**GQA als Ausblick.** Mit acht Query-Heads und zwei KV-Paaren
teilen sich je vier Query-Heads ein Key/Value-Paar. Die Beiträge
aller zugeordneten Heads fließen bei jedem Optimizer-Schritt in
die gemeinsamen K/V-Gradienten ein. Hypothese: Kleinere
K/V-Projektionen können den Spitzen-VRAM im Training senken und
den Durchsatz erhöhen. Zu messen wären Validierungs-BPB,
Trainingstokens/s und Spitzen-VRAM bei gleicher Hardware und
gleichem Tokenbudget. Bei der Generierung mit KV-Cache wäre der
Speicherbedarf des Caches bei gleicher Sequenzlänge und Präzision
ein Viertel des 8-KV-Head-Referenzwerts. Der Generierungsdurchsatz
hängt vom Kernel und von der Speicherbandbreite ab. GQA und
KV-Cache wurden in diesem Versuch nicht umgesetzt.
[GQA-Paper](https://arxiv.org/abs/2305.13245)

Für einen zusätzlichen 500M-Untying-Vergleich wurde das Paket
`runs/a1-untied-500m.tar.gz` aus dem archivierten SiLU-Baseline-Code
erstellt. Der Seed bleibt 0. Die separate Ausgabematrix startet als
Kopie der zufällig initialisierten Eingabematrix. Der CPU-Test bestätigte
identische Startgewichte der gemeinsamen Schichten, identische
Startlogits und getrennten Speicher für die beiden Matrizen.
Die Variante hat 29.893.120 Parameter. Auf der H200 in FP32 ändert
sich gegenüber der 2080-Ti-Referenz zusätzlich das GPU-Modell.
Slurm nahm den Lauf als Job `5890696` an. Der Metadatenhash der
Kursdaten stimmte beim Einreichen mit der Baseline überein. Das
Ausgabeverzeichnis ist `runs/untied-fineweb-500m.bnh8ml`. Start und
Ergebnis sind noch offen. Derselbe Untied-Stand wurde auf IT010146
mit RTX 2080 Ti und FP32 als Job `5890697` eingereicht. Der Run-Ordner
ist `runs/untied-fineweb-500m-2080ti.LgXTqG`. Die erste Slurm-Abfrage
zeigte `PENDING (Priority)`. Für den direkten 500M-Vergleich dient
dieser Job als Untied-Variante zur 2080-Ti-Tied-Baseline.

Diese Übersicht hält die besprochenen Erwartungen und Prüfungen fest.
Bei abgeschlossenen Läufen wurde sie rückblickend aus dem bisherigen
Protokoll und Chat ergänzt. Die Kriterien für Job 5881545 wurden vor
Vorliegen seiner Endwerte festgehalten.

| Versuch | Erwartung | Vergleich und Ergebnis |
| --- | --- | --- |
| SiLU gegen GELU | Ein anderes Gate kann bei gleicher Parameterzahl die Vorhersage verbessern. | Bestes Validierungs-BPB bei gleichem 500M-Budget. SiLU führte um 0,005665 BPB. |
| FineWeb-Edu Small | Lehrreichere Texte könnten bei gleicher Tokenisierung und gleichem Trainingsbudget helfen. | Gemeinsamer allgemeiner Validierungstext. Edu hatte den niedrigeren Trainingsloss auf seinen eigenen Batches, aber den höheren Validierungs-BPB (1,41539 gegen 1,34574). |
| H200 Large | Mehr Kapazität und mehr Trainingstokens könnten den niedrigsten allgemeinen BPB liefern. | Gleicher Validierungstext, BPB statt Loss pro Token. Mehrere Faktoren änderten sich gemeinsam. |
| Untying | Eine eigene Ausgabematrix könnte dem Modell helfen. | CPU: Ausgabezeile ändern, Eingabe-Embedding bleibt gleich, passender Logit reagiert. GPU: BPB am gleichen 25M-Budget. Untied lag um 0,109792 BPB zurück. |
| 10 statt 8 Schichten | Zusätzliche Transformer-Blöcke könnten den BPB senken. | Gleiche Daten, 25M-Budget und Lernratenplan. Zehn Schichten lagen um 0,050334 BPB zurück. |
| 16×32 und 16×64 Heads | Mehr Heads könnten helfen. 16×32 testet die Aufteilung bei gleicher Parameterzahl, 16×64 behält die Breite pro Head und erhöht die Attention-Kapazität. | BPB-Verlauf, Endwert bei 25M und Laufzeit gegen 8×64. Beide Varianten lagen mit Warmup 25 zurück. CPU-Formtest, GPT-Forward und Backpropagation prüften die breitere Projektion. |
| Konstanter Edu-Mix und Data-Annealing | Eine Beimischung könnte helfen, und spät gezeigte Edu-Fenster könnten günstiger sein als eine gleichmäßige Verteilung. | Allgemeiner Validierungs-BPB. Reines FineWeb führte. Der gestufte Mix lag vor dem konstanten Mix, bereits vor der Erhöhung des Edu-Anteils. |
| Warmup 100 und breite Attention | Längerer Warmup könnte den frühen Loss-Verlauf verbessern. 16×64 könnte dabei stärker profitieren als 8×64. | Früher Trainingsloss, finaler BPB und BPB-Gewinn je Architektur. Beide profitierten. 8×64 gewann stärker und erzielte 1,673113 BPB. |
| 8.192er-BPE | Größeres Vokabular und gemischte Fitting-Daten könnten Texte kompakter kodieren. | Tokenzahl bei denselben Bytes. Der 80/20-BPE war auf der gemeinsamen allgemeinen Stichprobe kompakter. Der Nutzen der Edu-Beimischung für den GPT-BPB bleibt offen. |
| Exakte Fortsetzung | Neustart mit gespeichertem Zustand soll den Trainingsverlauf reproduzieren. | CPU-Test 20 Updates gegen 10 + 10: Gewichte, Optimizerzustand und Lerngrößen stimmten exakt überein. |
| Späte Edu-Phase, Job 5881545 | Nach einem gemeinsamen FineWeb-Präfix könnte ein 25-%-Edu-Anteil den allgemeinen Validierungs-BPB gegenüber reinem Weitertraining senken. | Beide Zweige müssen denselben Checkpoint und denselben Ausgangs-BPB bei Schritt 1.221 haben sowie Schritt 1.526 und 25.001.984 Tokens mit gleicher Validierung erreichen. Negatives `BPB(Edu) − BPB(Kontrolle)` spricht für Edu bei diesem Seed. Bei kleinem Abstand gilt das Ergebnis als Kandidat für eine Wiederholung. |

Beim Edu-Phasenversuch dient zusätzlich der durchgehende 8×64-Lauf mit
Warmup 100 (Job 5881536) als Plausibilitätskontrolle für die reine
FineWeb-Fortsetzung. Verglichen werden gemeinsame Evaluationsschritte
und der finale BPB. Bei einer Abweichung zuerst Laufkonfiguration,
Quellstand und Reproduzierbarkeit auf CUDA prüfen.

## Nächster Qualitätslauf

### Zwei 500M-Baseline-Varianten auf der H200

Das Paket `runs/a1-h200-baseline-ablation.tar.gz` verwendet den
hashgeprüften archivierten Tied-SiLU-Code mit 8×64 Heads und der
500M-Konfiguration. Beide geplanten GPU-Jobs verwenden IT010155,
FP32 und Seed 0. Der Starter prüft die Hashes der ursprünglichen
Trainings- und Validierungstexte sowie des Kursdatenmanifests.

- Mixed-BPE: dieselben Texte neu mit dem 8.192er-80/20-BPE kodieren.
  Der Cosinusplan bleibt erhalten. Hypothese: Der neue Tokenizer
  verbessert den allgemeinen BPB. Bei gleichem Tokenbudget können
  sich verarbeitete Textmenge und Parameterzahl unterscheiden.
- WSD: den 4.096er-Kurskorpus behalten, mit 500 Warmup-Updates und
  Spitzen-LR 0,001 wie in der Baseline. Aus dem 3B-Rezept übernehmen
  wir die konstante Lernrate nach dem Warmup und den linearen Abfall
  auf null im letzten Fünftel. Hypothese: Der Verlauf verbessert
  den BPB gegenüber Cosinus bei gleichem Tokenbudget.

Der Vergleichswert bleibt 1,345737706 BPB. Die vorhandene Baseline
lief auf der 2080 Ti. Ein identischer H200-Kontrolllauf wäre nötig,
um den Hardwarefaktor aus dem Vergleich zu entfernen.

Der gemeinsame Starter stoppte vor der Einreichung, weil
`data/a1/splits/train.txt` auf GSC1 fehlte. WSD wurde anschließend
separat als Job `5890717` eingereiht. Die Prüfsumme der Baseline-
Metadaten stimmte. Erster Status: `PENDING (Priority)`. Run-Ordner:
`runs/baseline-wsd-500m-h200.WMbfRO`.

Nach dem Upload bestätigte `sha256sum` auf GSC1 beide
Originalsplits (`train.txt` und `val.txt`). Die Mixed-BPE-Kette
wurde getrennt eingereicht:

| Abschnitt | Job-ID | Pfad relativ zum Projekt |
| --- | ---: | --- |
| CPU-Aufbereitung | 5890718 | `data/a1/baseline-mixed8k-500m-h200.34m4s1` |
| H200-Training | 5890719 | `runs/baseline-mixed8k-500m-h200.34m4s1` |

Der GPU-Job hing mit `afterok:5890718` von der CPU-Aufbereitung
ab. Die lokal geladenen Logs beider H200-Trainingsläufe bestätigen
Schritt 30.518, 500.006.912 Tokens und dieselben 15.733.430
Validierungsbytes wie bei der ursprünglichen Baseline.

| Lauf | BPB bei 393.216.000 Tokens | Finaler und bester BPB | Trainerzeit bis zur letzten Evaluation | Trainingstokens/s ohne Eval-Intervalle |
| --- | ---: | ---: | ---: | ---: |
| 4K Cosinus, RTX 2080 Ti | 1,368129 | 1,345738 | 271,21 min | 33.480 |
| 4K WSD, H200 | 1,437011 | 1,341879 | 51,30 min | 181.498 |
| Mixed 8K Cosinus, H200 | 1,347551 | 1,325964 | 53,35 min | 171.854 |

![Validierungs-BPB über Tokens und Zeit, Abstände und Lernraten](results/a1-h200-baseline-comparison.png)

Mixed 8K lag ab Schritt 2.000 bei jeder Evaluation unter der
ursprünglichen Baseline und unterschritt deren Endwert erstmals
bei Schritt 25.000 (409.600.000 Tokens, 43,73 min Trainerzeit).
WSD lag kurz vor dem Abfall der Lernrate deutlich zurück und
unterschritt den Endwert der Baseline erstmals bei der letzten
Evaluation. Bei der Validierung sank die Anzahl bewerteter Tokens
von 4.507.187 auf 3.834.871. Der Loss pro Token stieg von
3,256145 auf 3,770769, der Loss pro Byte sank. Der Mixed-BPE-Fit
enthielt etwa 80 % FineWeb- und 20 % Edu-Bytes. Das GPT-Training
verwendete dieselben allgemeinen Kursdokumente wie die Baseline.

### Separater 3B-H200-Kandidat (vor Einreichung)

Ziel: niedriger allgemeiner Validierungs-BPB bei gleichem Text und
Tokenbudget. Gegen den bisherigen H200-Edu-Lauf auch bei rund 2B
vergleichen. Mehrere Änderungen sind gebündelt. Die Anteile sind eine
Hypothese aus den kurzen Proxy-Läufen; ein Mischungsoptimum ist offen.
Tied-SiLU-Modell aus Commit `3ca7ac1`, 12×768, 12 Heads, BF16,
AdamW, Batch 64 × Kontext 512, Seed 0. 91.553 Updates = 3.000.008.704
Tokens. 1.500 Warmup-Updates (+50 % zum H200-Vorgänger), Spitzen-LR
0,0006, Plateau, linearer Abfall auf null in den letzten rund 20 %.
Bis dahin 8/64 Edu-Fenster pro Batch, danach 16/64; insgesamt rund
15 % Edu. Gemeinsamer Mixed-BPE mit 8.192 Einträgen aus CPU-Job 5881528.
Beide Pools werden aus versionsfixierten 10BT-Samples neu kodiert.
Zielgrößen: 1,5B allgemeine und 450M Edu-Tokens (Edu-Score mindestens 3).
Exakte Dokumentduplikate zwischen Pools sowie Überschneidungen mit
Kursvalidierung und gespeicherter Edu-Probe werden ausgeschlossen.
Beste Checkpoints aller drei Abschnitte vergleichen; jeder Abschnitt
führt seinen eigenen Bestwert. Zusätzliche Edu-Auswertung auf der
gespeicherten Probe separat berichten. CPU-Präparation und drei
aufeinanderfolgende GPU-Jobs über `submit-h200-mix.sh`.
Der erste Einreichversuch scheiterte am ersten `sbatch`-Aufruf, da das
gepackte Startskript sieben überzählige `+`-Argumente enthielt.
Der korrigierte Starter liegt in `runs/h200-wsd-mixed-3b-fixed.tar.gz`.

Die korrigierte Jobkette wurde aus dem Snapshot
`job-snapshots/h200-wsd-edu-3b.GlAhSV` eingereicht:

| Abschnitt | Job-ID | Abhängigkeit | Kumulative Trainingstokens am Abschnittsende | Slurm-Laufzeit |
| --- | ---: | --- | ---: | ---: |
| CPU-Datenaufbereitung | 5881576 | — | — | 00:43:20 |
| H200 bis Schritt 30.000 | 5881577 | `afterok:5881576` | 983.040.000 | 01:11:26 |
| H200 bis Schritt 60.000 | 5881578 | `afterok:5881577` | 1.966.080.000 | 01:08:43 |
| H200 bis Schritt 91.553 | 5881579 | `afterok:5881578` | 3.000.008.704 | 01:15:05 |

Die Run-Ordner heißen `runs/h200-wsd-edu-3b.GlAhSV-step{30000,60000,91553}`.
Alle vier Jobs meldeten laut GSC1-Ausgabe `COMPLETED` und ExitCode
`0:0`. Die GPU-Abschnitte summieren sich auf 03:35:14, mit
CPU-Aufbereitung auf 04:18:34, jeweils ohne Warteschlangenzeit.
Die aus den GSC1-Metrikdateien gemeldeten Endwerte bestätigen alle
drei Tokenbudgets. In jedem Abschnitt wurde der beste Validierungs-BPB
bei der letzten Evaluation erreicht.

| Globaler Schritt | Kumulative Trainingstokens | Finaler und bester Validierungs-BPB |
| ---: | ---: | ---: |
| 30.000 | 983.040.000 | 1,263790478 |
| 60.000 | 1.966.080.000 | 1,239733639 |
| 91.553 | 3.000.008.704 | 1,152737076 |

Bester Checkpoint der Kette:
`runs/h200-wsd-edu-3b.GlAhSV-step91553/best.pt`.
Zwischen dem zweiten und dritten Abschnitt sank der BPB um 0,086996563.
Dieser Abschnitt umfasst zusätzliche Trainingstokens sowie den späteren
WSD-Abfall mit höherem Edu-Anteil. Der Lauf erlaubt keine getrennte
Zuordnung des Gewinns zu diesen Faktoren.

### Erwartungen für die nächste Trainingsphase

Aufbauendes Training soll den Validierungs-BPB gegenüber dem gemeinsamen
Startcheckpoint weiter senken. Für Job `5881545` wird das separat für
beide Zweige gemessen (Schritt 1.221 gegen 1.526). Der Endvergleich mit
der FineWeb-Fortsetzung bei gleichem Zusatzbudget prüft den Nutzen des
Datenwechsels. Weitere Phasen anhand der gemessenen Verbesserung pro
GPU-Stunde entscheiden und den bisherigen besten Checkpoint behalten.

Muennighoff et al. beobachteten in ihrem datenlimitierten Regime bei
festem Compute bis zu rund vier Durchläufen geringe Loss-Unterschiede
gegenüber frischen Daten. Bei unserem Sampler ist Trainingstokens geteilt
durch Poolgröße nur eine Durchlauf-Entsprechung, da Fenster mit
Zurücklegen gezogen werden. 500.006.912 / 456.968.855 ergeben rund 1,09.
[Scaling Data-Constrained Language Models](https://jmlr.org/papers/v26/24-1000.html)

### 500M-Vergleich mit längerem Warmup

Vor der Einreichung festgehalten: Von zufälligen Gewichten mit Seed 0,
8×64 Tied, SiLU, Kursdaten, 4.096er-BPE und 2080 Ti FP32 trainieren.
Im Paket `runs/a1-warmup1000-500m.tar.gz` stammt der Trainer aus dem
hashgeprüften Baseline-Archiv. Gegenüber dessen Einstellungen ändert
sich nur der Warmup von 500 auf 1.000 Updates, mit entsprechend späterem
Cosinus-Abfall. Ziel: niedrigerer bester Validierungs-BPB als
1,345737706 bei 500.006.912 Tokens. Zusätzlich finalen BPB,
Evaluationsverlauf und Slurm-Laufzeit vergleichen. Der Metadatenhash der
Kursdaten stimmte beim Einreichen mit der Baseline überein. Slurm nahm
den Lauf als Job `5881550` an. Die Metriken liegen nach dem Start unter
`runs/warmup1000-fineweb-500m.6rZMeR/metrics.jsonl`.

### Training zwischen Jobs fortsetzen

Codex ergänzte im Trainer einen separaten Trainingscheckpoint mit
Modellgewichten, AdamW-Zustand, globalem Schritt und PyTorch-Zufallszuständen
einschließlich des Generators für Trainingsfenster. `--save-training-state`
schreibt ihn bei Evaluationen als `training-state.pt`. `--stop-at` beendet
einen Abschnitt nach dem angegebenen Schritt und speichert ebenfalls den
Zustand. `--steps` bleibt die Gesamtlänge für den Lernratenplan.

Beim nächsten Aufruf dieselben Trainingsoptionen verwenden, `--resume-from`
auf den Trainingscheckpoint setzen und einen neuen Ausgabeordner wählen.
Die globalen Schritte und Tokenzahlen laufen weiter. Das neue Verzeichnis
enthält seine eigenen Metriken und den besten Checkpoint des Abschnitts.
Der Trainer prüft Quellcode, Datenhash und Einstellungen vor der
Fortsetzung. Ältere Modellcheckpoints enthalten den AdamW-Zustand nicht.

Lokaler CPU-Test mit einem Thread (`runs/resume-cpu-05caefab`):
20 Updates am Stück und 10 + Neustart + 10 ergaben exakt dieselben
Modellgewichte, AdamW-Tensoren, CPU- und Sampler-Zufallszustände.
Lernrate, Trainingsloss und Gradientennorm stimmten in den Schritten
11–20 überein. Beide Läufe endeten bei 3,157895684 Validierungs-BPB.

Für einen Datenwechsel ergänzte Codex `--edu-data` und
`--start-edu-phase`. Vom selben allgemeinen Trainingscheckpoint startet
die Kontrolle nur mit `--resume-from`, die Edu-Variante verwendet
zusätzlich beide Optionen. Bei Batchgröße 32 stammen dann 24 Fenster aus
dem allgemeinen Pool und acht aus Edu. Der Trainer prüft identische
Tokenizer- und Validierungsdateien und übernimmt Gewichte, AdamW und
Lernratenplan. Eine spätere Fortsetzung derselben Edu-Phase benötigt
`--resume-from` und `--edu-data`; `--start-edu-phase` markiert nur
den Wechsel vom allgemeinen Checkpoint.

Der GPU-Pilot wurde als Slurm-Job `5881545` eingereiht. Die drei
Run-Ordner auf GSC1 heißen `runs/edu-phase-25m.xLAs0B-prefix`,
`runs/edu-phase-25m.xLAs0B-control` und `runs/edu-phase-25m.xLAs0B-edu`.
Der Präfix endet bei Schritt 1.221; beide Fortsetzungen enden bei
Schritt 1.526. Job `5881545` endete nach 00:41:58 mit `COMPLETED`
und ExitCode `0:0`. Beide Zweige starteten bei 1,712107987 BPB.

| Fortsetzung | BPB bei Schritt 1.526 | BPB-Gewinn ab Schritt 1.221 |
| --- | ---: | ---: |
| FineWeb | 1,678599685 | 0,033508301 |
| 25 % Edu | 1,679603254 | 0,032504733 |

Beide Fortsetzungen senkten den BPB. Edu lag am Ende um 0,001003569
BPB höher und zeigte bei diesem Seed keinen zusätzlichen Vorteil.
Die FineWeb-Fortsetzung lag um 0,005486916 BPB über dem durchgehenden
Warmup-100-Lauf (1,673112769). Der gleiche BPB beim Verzweigen bestätigt
den gemeinsamen Ausgangspunkt. Die Abweichung vom separaten
durchgehenden Lauf bleibt ungeklärt.

Dokumentgrenzen im Modellinput: Je 100.000 gleichverteilt mit Zurücklegen
gezogene Startpositionen (NumPy default_rng, Seed 0), 512 Eingabetokens,
4.096er-Kurstokenizer. Anteil mit null / einem / mindestens zwei EOT:
Kurs-Trainingspool 53,315 / 34,679 / 12,006 Prozent; lokaler Edu-Pilot
(1.998.401 Tokens) 67,722 / 28,365 / 3,913 Prozent. Der Edu-Pilot ist
eine Teilmenge; die Vollpoolmessung auf GSC1 steht aus.

### Tokenizer-Vorversuch mit 8.000 Einträgen

Für den anschließenden Versuch mit Zielgröße 8.192 wurde CPU-Job
`5881384` auf der Partition `hpc` mit vier CPUs, 8 GB und vier Stunden
Zeitlimit eingereiht. Zielordner: `data/a1/bpe8k-80-20.WfLxKC`.
Job `5881384` endete nach 00:01:10 mit `FAILED` und ExitCode `1:0`.
Der Traceback bestätigt, dass der Snapshot `8.192` an den BPE-Trainer
übergab. Der Ersatzjob `5881528` wurde mit einer Stunde Zeitlimit und
Zielordner `data/a1/bpe8k-80-20.iczIFt` eingereiht. Er endete nach
00:01:49 mit COMPLETED (0:0). Der Fit verwendete 26.829.833 allgemeine
und 6.704.189 Edu-Bytes (Seed 0). Auf 335 allgemeinen Dokumenten sank
die Tokenzahl von 298.130 auf 253.138, auf 250 Edu-Dokumenten von
304.165 auf 258.679 (4.096 gegen 8.192 Einträge, jeweils ohne EOT).
Im lokalen Skript wurde das Python-Floatliteral `8.192` durch die Ganzzahl
`8_192` ersetzt. Der lokale Kontrolllauf mit 2 MiB Fit-Budget erreichte
8.192 Einträge und benötigte auf den unten beschriebenen Stichproben
261.030 allgemeine und 258.883 Edu-Tokens (ohne EOT).

`code/fit_mix_tokenizer.py` zieht mit Seed 0 ganze Dokumente aus
den vorhandenen Trainingstoken-Dateien und dekodiert sie mit dem
gemeinsamen Kurs-BPE. Die Zielmischung von 80 % allgemeinen und
20 % Edu-Bytes gilt nur für das Tokenizertraining. Standardbudget
sind 32 MiB Text. Zwei separate Auswertungsstichproben zu je rund
1 MiB werden vor dem Fit gezogen. Exakte Textduplikate zwischen
den Stichproben und dem neuen Fit werden ausgeschlossen. Die Edu-Probe
kommt aus dem Edu-Trainingspool und ist nur für diesen neuen Fit
zurückgehalten. Für eine Modellevaluation ist ein eigener, gegenüber
den jeweiligen Modelltrainingsdaten disjunkter Edu-Split nötig.

Lokaler Funktionstest mit 2 MiB Fit-Budget und dem kleinen Edu-Pilotpool:
Der 4.096er bzw. 8.000er benötigte auf 1.047.551 allgemeinen Bytes
298.130 bzw. 262.180 Tokens und auf 1.048.335 Edu-Bytes 298.891 bzw.
260.111 Tokens, jeweils ohne EOT. Vokabulargröße und Fit-Material
unterscheiden sich. Ein gleich großer 8.000er nur auf allgemeinem
Text wäre die Kontrolle für den Einfluss der Edu-Beimischung.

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

[16×64-Abgabebericht](results/2026-12-13_A1-Pretraining_Report_Attention-8x64-16x64.pdf) · [WSD-Zusatzbericht](results/2026-12-13_A1-Pretraining_Report_Cosine-WSD.pdf) · [Abgabestand](abgabe.md)
