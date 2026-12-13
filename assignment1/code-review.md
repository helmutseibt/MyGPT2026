# Codeprüfung und Trainingsbudget für MyGPT2026

Die fünf TODOs folgen jetzt der Kursspezifikation. Kommentare mit `Codex review`
kennzeichnen die Eingriffe. Für die Laufzeitplanung gibt es unten einen kurzen
GPU-Pilotlauf mit den Dimensionen des finalen Modells.

## Änderungen an den TODOs

### TODO 1 Kausale Attention

`Attention.forward` bündelt Query, Key und Value in einer Projektion. Das
Umformen in `[B, H, T, D]` teilt die Kanäle in Heads auf. RoPE rotiert Query
und Key anhand der Tokenposition. In FP32 berechnet
`scaled_dot_product_attention(is_causal=True)` die Skalierung mit `1/√D`,
die kausale Maskierung, den Softmax und die gewichtete Summe der Values.
Damit kann Position `i` nur Positionen bis einschließlich `i` sehen. PyTorch
wählt den verfügbaren Kernel. Bei anderen Datentypen bleibt die Formel
explizit, damit der Softmax in FP32 läuft und die Gewichte vor der
Multiplikation in den Datentyp von Value zurückkehren.
[PyTorch-Dokumentation zu SDPA](https://docs.pytorch.org/docs/2.10/generated/torch.nn.functional.scaled_dot_product_attention.html)

Eine FP32-Score-Matrix der finalen Konfiguration enthält
`32 × 8 × 512 × 512` Werte und belegt **256 MiB pro Schicht**, wenn sie
vollständig angelegt wird. Ein speichereffizienter SDPA-Kernel vermeidet
diese vollständige Matrix. Die tatsächliche Einsparung hängt vom
PyTorch-Build und der GPU ab. Die RTX 2080 Ti fällt in den von PyTorch 2.10
unterstützten Hardware- und Datentypbereich für den speichereffizienten
CUDA-Kernel.
[PyTorch-Code zur CUDA-Kernelwahl](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)
[NVIDIA CUDA Compute Capability](https://developer.nvidia.com/cuda/gpus)

### TODO 2 Feedforward-Normalisierung

Die frühere Version berechnete `h = self.ffn_norm(x)` und übergab anschließend
`x` an `gate` und `up`. Dadurch beeinflussten die Gewichte von `ffn_norm`
weder die Ausgabe noch die Gradienten. Jetzt erhalten beide Projektionen
`h`. Die Aktivierung steuert, wie stark das Ergebnis von `up(h)` in den
Output eingeht. Der Block addiert `down(activation(gate(h)) * up(h))` zum
Residual `x`. SiLU ist die Basisaktivierung. GELU lässt sich als einzelne
Modelländerung über `--activation gelu` wählen.

### TODO 3 Vorhersage und Loss

`GPT.forward` prüft die Kontextlänge und die Form der Zielwerte vor der
Modellberechnung. `F.linear` verwendet dieselbe Gewichtsmatrix wie
`embedding`, sodass Eingabe und Ausgabe sich die Tokengewichte teilen.
Der Loss ist der Mittelwert der Cross-Entropy in FP32 über alle Zielpositionen
mit einem Wert ungleich `-100`. Die Umwandlung nach `int64` erlaubt auch
`int32`-Zielwerte. Besteht ein Trainingsbatch ausschließlich aus ignorierten
Zielwerten, liefert der Mittelwert einen nicht endlichen Loss und der
Trainingsschritt verwirft das Update.

### TODO 4 und 5 Trainingsupdate

`make_targets` erzeugt zwei Sichten auf denselben Tensor. Aus `[2, 4, 8]`
werden Eingaben `[2, 4]` und Ziele `[4, 8]`. Die beiden Slices teilen ihren
Speicher mit dem Eingabetensor und erhalten Reihenfolge, Typ und Gerät.

`train_step` aktiviert den Trainingsmodus und setzt alte Gradienten auf
`None`. Der Vorwärtslauf nutzt den übergebenen Präzisionskontext. Die
Funktion hält nur den Loss fest, damit die zurückgegebenen Vokabular-Logits
keine zusätzliche Referenz behalten. Nach der Prüfung auf einen endlichen
Loss berechnet `backward()` die Gradienten. `clip_grad_norm_` begrenzt
ihre gemeinsame L2-Norm auf `1.0` und bricht bei nicht endlicher Norm ab.
Erst danach aktualisiert der Optimizer die Gewichte. Die protokollierte
Norm stammt aus der Zeit vor dem Clipping.
[PyTorch-Dokumentation zu zero_grad](https://docs.pytorch.org/docs/2.10/generated/torch.optim.Optimizer.zero_grad.html)
[PyTorch-Dokumentation zu clip_grad_norm_](https://docs.pytorch.org/docs/2.10/generated/torch.nn.utils.clip_grad_norm_.html)

## Windows und Slurm

Der Tokenizer liest Dokumente aus einer temporären Spool-Datei und bricht
die Iteration am Byte-Limit ab. Vorher verwaltete `closing()` einen zweiten,
ungelesenen Iterator. Der aktive Iterator hielt die Datei offen. Das ließ
sich unter Windows als `WinError 32` reproduzieren. Jetzt läuft die Stichprobe
über den von `closing()` verwalteten Iterator, und die Datei schließt sich
auch bei einem vorzeitigen Abbruch.

`.gitattributes` erzwingt LF für die drei `.sbatch`-Dateien. Im Windows-Checkout
lagen sie mit CRLF vor, was `sbatch` beim Kopieren per `scp` auf GSC1
ablehnen würde. Die drei Skripte besitzen jetzt LF und stimmen inhaltlich
mit den Git-Blobs überein.
[Slurm-Quellcode zur Skriptprüfung](https://github.com/SchedMD/slurm/blob/master/src/sbatch/sbatch.c)

## Tests und Fehlerdemonstration

| Test in `test_student.py` | Erwartung und abgedeckter Fehler | Grenze |
| --- | --- | --- |
| `test_attention_uses_only_current_and_past_values` | Query und Key sind null. Das erste Token sieht nur `[2, 4]`, das zweite mittelt beide Values zu `[5, 8]`. Der Test erkennt fehlende oder verkehrte Maskierung. | Fehler in RoPE und Skalierung können bei Null-Scores unentdeckt bleiben. |
| `test_feedforward_uses_normalized_residual_for_both_projections` | Die Attention trägt null bei. Für `[3, 4]` rechnet der Test `h = [3, 4] / √(12,5 + 10⁻⁶)` von Hand nach und vergleicht beide Aktivierungen mit `3 + activation(h₀) · h₁` im ersten Ausgabekanal. | Fehler in der Attention oder beim Zusammenspiel mehrerer Blöcke können unentdeckt bleiben. |
| `test_next_token_targets_drive_one_clipped_update` | Aus zwei Tokenfenstern entstehen die erwarteten `int32`-Sichten. Beim skalaren Testmodell ergeben sich Loss `6`, Norm `3` vor dem Clipping und das neue Gewicht `1,5`. Der Test erkennt falsche Zielverschiebung, stehengebliebene Gradienten und fehlendes Clipping. | AdamW und Cross-Entropy können eigene Fehler haben, die beim skalaren Testmodell mit SGD unsichtbar bleiben. |

Für die Fehlerdemonstration habe ich in einer temporären Kopie den ursprünglichen
Normierungsfehler wieder eingeführt.

```diff
-        gate = self.gate(h)
+        gate = self.gate(x)
-        return x + self.down(gate * self.up(h))
+        return x + self.down(gate * self.up(x))
```

Beide Durchläufe wählten
`test_student.py::test_feedforward_uses_normalized_residual_for_both_projections`
mit `python -m pytest -q`.

| Reproduzierter Fehler | Korrigierter Code |
| --- | --- |
| `F [100%]` | `. [100%]` |
| `AssertionError: Tensor-likes are not close!` | `1 passed in 3.26s` |
| `Mismatched elements: 1 / 2 (50.0%)`, absolute Abweichung `10.758642196655273` | |
| `1 failed in 3.11s` | |

### Attention-Test für beide Projektionsbreiten

Bei Breite 2 bleibt die Value-Projektion im Basismodell die Identität.
Bei doppelter interner Breite kopiert sie beide Werte zweimal und die
Ausgabeprojektion mittelt die Kopien. Der Sollwert bleibt gleich.
Der Test prüft die kausale Maske. Er erkennt beispielsweise keine
Vertauschung identischer Kopien. Codex passte den Test an und führte
alle drei Tests lokal für die beiden archivierten Paketversionen und
den anhand der Quellcode-Hashes geprüften 16×64-Stand aus (je 3 bestanden).
Das bereits erzeugte SiLU/GELU-Paket enthält die frühere Testfassung.

## Lokale Ergebnisse

- **7 Tests bestanden.** Ein winziges GPT mit zwei festen Tokenfenstern
  senkte den Loss nach 100 AdamW-Updates von **3,487060 auf 0,156586 nats/Token**.
  In gesonderten Checks wurden Updates mit nicht endlichem Loss oder
  nicht endlichen Gradienten vor dem Optimizer-Schritt abgebrochen.
- **Attention-Übereinstimmung.** Ausgaben sowie Gradienten der Eingaben und
  Parameter stimmten mit der ursprünglichen Formel bei `T = 1, 7, 8`
  innerhalb der PyTorch-Toleranzen überein. Geprüft wurden FP32 und
  BF16-Autocast auf der CPU.
- **Pipeline.** Ein synthetischer Datensatz durchlief Split, Tokenizer,
  Kodierung und je 12 Updates mit Laptop-Dimensionen für SiLU und GELU.
  Plot, lokales Paket, Generierung und BPB-Auswertung mit dem gespeicherten
  Modellcode funktionierten. Die drei Tests bestanden auch mit dem
  gepackten Variantencode. Die synthetischen Ergebnisse dienen als
  Funktionsprüfung.

Der Mikrobenchmark misst Vorwärts- und Rückwärtslauf einer Attention-Schicht
mit identischen Gewichten auf Windows mit PyTorch 2.10.0+cpu, zwei Threads,
Breite 128 und vier Heads.

| Batch und Kontext | Bisherige Formel | SDPA | Verhältnis |
| --- | ---: | ---: | ---: |
| 8 × 128 | 7,395 ms | 7,416 ms | 1,00× |
| 2 × 512 | 18,443 ms | 13,522 ms | 1,36× |

GPU-Durchsatz, maximaler GPU-Speicherbedarf und der offizielle
Leaderboard-Wert stehen noch aus.

## GPU-Pilot und Modellvergleich

Die finale Konfiguration hat **27.795.968 Parameter** und verarbeitet
**500.006.912 Trainingstokens** in 30.518 Updates pro Modell. Die
sechsstündige Slurm-Vorgabe verlangt im Durchschnitt rund **23.149
Trainingstokens pro Sekunde**. Für die Updates allein bleiben im Schnitt
höchstens 0,708 Sekunden pro Schritt. Validierung, Checkpoints und Start
benötigen einen Teil dieser Zeit. `last.pt` enthält Modellgewichte und
Metadaten, aber keinen vollständigen Zustand zur Fortsetzung des Trainings.

Der folgende Pilot nutzt die finalen Dimensionen und Daten. Die 50 Updates
verbrauchen 819.200 Trainingstokens. Berechne die Sekunden pro Update aus
`metrics.jsonl` zwischen Schritt 10 und Schritt 49. Schritt 0 und Schritt 50
enthalten die Validierung. Rechne deren Kosten und die Checkpoint-Zeit zur
Schätzung für den vollständigen Lauf hinzu.

```bash
mkdir -p logs
sbatch --time=00:15:00 assignment1/train.sbatch data/a1/final runs/a1-pilot-2080ti \
  --steps 50 --warmup 5 --eval-every 50
```

Die Universität Graz führt H200 NVL in ihrer Infrastrukturübersicht. Die
für deinen Account buchbaren Knoten, Partitionen und GPU-Typen kannst du
auf GSC1 mit Slurm abfragen. Das Assignment gibt für die finalen Läufe
standardmäßig eine RTX 2080 Ti in FP32 vor. Falls die Lehrenden die H200 für
den finalen Vergleich zulassen, verwende sie für beide Läufe mit gleicher
Präzision.
[Infrastrukturübersicht der Universität Graz](https://forschungsinfrastruktur.bmfwf.gv.at/de/cluster/high-performance-computing-eurocc-advanced-computing-austria-aca_1?id=4031)
[Assignment 1](assignment.md#4-train-the-final-baseline)

```bash
sinfo -N -o '%N %P %G %t'
sacctmgr -n show assoc user="$USER" format=Account,Partition,QOS
```

Wenn dein Konto eine H200 buchen kann, setze `H200_ACCOUNT`, `H200_PARTITION`,
`H200_NODE` und `H200_GRES` anhand der Slurm-Anzeige. `H200_GRES` ist der
vollständige GRES-Ausdruck für **eine** GPU. Die Kommandozeilenoptionen
überschreiben die im Skript hinterlegten Werte.
[Slurm sinfo](https://slurm.schedmd.com/sinfo.html)
[Slurm sbatch](https://slurm.schedmd.com/sbatch.html)

```bash
sbatch --account="$H200_ACCOUNT" --partition="$H200_PARTITION" \
  --nodelist="$H200_NODE" --gres="$H200_GRES" --time=00:15:00 \
  assignment1/train.sbatch data/a1/final runs/a1-pilot-h200 \
  --steps 50 --warmup 5 --eval-every 50
```

Für die Modellqualität zählt die niedrigere **Bits-per-Byte-Zahl** auf
dem offiziellen Holdout. Im eigenen Vergleich verwende dieselben Splits,
denselben Tokenizer, Seed, Lernratenplan und dieselbe Tokenzahl. SiLU gegen
GELU ist ein kostengünstiger Vergleich mit identischer Parameterzahl.
Trainiere beide ab zufälliger Initialisierung und vergleiche `val_bpb`.
Zur Abgabe gehört aus jedem vollständigen Lauf der beste Validierungs-
Checkpoint. Die letzte Logzeile bestätigt jeweils `step=30518` und
`tokens=500006912`.
[Bewertungsprotokoll der Aufgabe](assignment.md#6-compare-the-results)

## Prüfung der Repository-Dateien

| Dateien | Ergebnis |
| --- | --- |
| `README.md`, `setup.md` | Einstieg um Test- und Laptop-Befehle ergänzt. `setup.md` führt durch die separate lokale und GSC1-Umgebung. In diesem Checkout ist das Repository selbst der Arbeitsordner der Befehle. |
| `.gitignore`, `.gitattributes` | Lokale Daten, Checkpoints und Umgebungen sind ignoriert. LF-Regel für Slurm ergänzt. |
| `assignment.md`, `submission.md` | Tokenbudget und Vergleichsregeln sind konsistent. Die Prüfung der letzten Logzeile gehört vor das Paketieren. |
| `gpu-check.sbatch`, `prepare.sbatch`, `train.sbatch` | GPU-Test, CPU-Aufbereitung und Training fordern getrennte Ressourcen an. Der Trainingsjob hat ein Sechs-Stunden-Limit und setzt `logs/` vor `sbatch` voraus. |
| `configs/laptop.json`, `configs/final.json` | 512.000 bzw. 500.006.912 Trainingstokens bei 4.096 Vokabulartokens gemäß Aufgabe. Die endgültige Konfiguration ist die Referenz für beide GPU-Läufe. |
| `code/model.py`, `code/train.py`, `code/components.py` | Modell und Update korrigiert. RMSNorm mittelt die quadrierten Werte in FP32. RoPE rotiert benachbarte Kanäle paarweise. |
| `code/requirements.txt`, `code/tools.py`, `helpers/__init__.py` | PyTorch wird für das Zielgerät separat installiert. `tools.py` lädt die jeweiligen Hilfsprogramme erst beim CLI-Aufruf. `__init__.py` enthält die Paketbeschreibung. |
| `helpers/bpe.py`, `helpers/tokenizer.py` | Rust-BPE mit vollständigem Byte-Alphabet. Der Wrapper prüft die verlustfreie Kodierung, einschließlich der Behandlung von Endmarkern. |
| `helpers/data.py` | Train und Validierung werden dokumentweise getrennt und auf exakte Überschneidung geprüft. Die Vorbereitung braucht Platz für Text-Splits, temporäre Spool-Dateien und Token-Binaries. Der Windows-Dateihandle ist korrigiert. |
| `helpers/infrastructure.py`, `helpers/tracking.py` | Daten- und Quell-Hashes sichern die Zuordnung der Artefakte. Checkpoints werden über temporäre Dateien ersetzt. Der Trainer benötigt `uv` im PATH für die Paketliste. W&B ist optional. |
| `helpers/evaluate.py`, `helpers/generate.py` | Evaluation und Generierung laden die gespeicherten Gewichte und den Tokenizer. Die Evaluation hält bei großen Textdateien zugleich Rohtext, Dokumente und Tokenliste im Arbeitsspeicher. |
| `helpers/plot_runs.py` | Sortierung der Metriken wird geprüft. Der Plot zeigt Loss, Bits pro Byte und Norm vor dem Clipping. |
| `helpers/submission.py` | Prüft Paket-Hashes und lädt beide Modelle mit ihrem jeweiligen gespeicherten Quellcode. Der Pakettest akzeptiert auch kurze Läufe. Die Abgabeprüfung des vollständigen Tokenbudgets erfolgt anhand der Logs. |
| `tests/test_bpe_interfaces.py`, `tests/test_interfaces.py`, `tests/test_student.py` | Die vorhandenen Schnittstellentests und die drei neuen Verhaltensprüfungen decken gemeinsam Tokenizer, Modell und Update ab. |
