# Assignment 1 abschließen

Abgabe am **13. Dezember 2026 um 23:59 Uhr Grazer Zeit**. Für den
Pflichtvergleich verwenden wir den archivierten SiLU-Lauf und den
GELU-Lauf auf dem Kursdatensatz. Die drei Tests und die Fehlerdemonstration
sind dokumentiert. Die Vergleichsgrafik, das öffentliche Modellpaket und
der finale Bericht hängen vom GELU-Archiv ab.
[Kursvorgaben](assignment.md#deliverables)
[Tests und Fehlerdemonstration](code-review.md#tests-und-fehlerdemonstration)
[Berichtsentwurf](results/a1-report-draft.md)

## Passenden GELU-Lauf auf GSC1 finden

Job `5861493` endete laut Slurm mit `COMPLETED` und `0:0`. Der
folgende Block liest die archivierten Einstellungen und überprüft das
Tokenbudget. Führe ihn im Projektordner auf GSC1 aus. Verwende den
tatsächlichen Baseline-Ordner als erstes Argument, falls er anders heißt.

```bash
.venv/bin/python - runs/a1-baseline <<'PY'
import json
from pathlib import Path
import sys

baseline = Path(sys.argv[1])
reference = json.loads((baseline / "run.json").read_text())

def summary(directory):
    rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
    best = min((row for row in rows if "val_bpb" in row), key=lambda row: row["val_bpb"])
    return {"run": str(directory), "last_step": rows[-1]["step"], "tokens": rows[-1]["tokens"],
            "best_step": best["step"], "best_val_bpb": best["val_bpb"]}

print(json.dumps(summary(baseline)))
for path in sorted(Path("runs").glob("*/run.json")):
    record = json.loads(path.read_text())
    if record["model"]["activation"] != "gelu":
        continue
    fields = ("steps", "batch_size", "context", "seed", "lr", "warmup",
              "weight_decay", "eval_every")
    differences = [key for key in fields if record["training"][key] != reference["training"][key]]
    for key in ("vocab_size", "context", "layers", "heads", "width"):
        if record["model"][key] != reference["model"][key]:
            differences.append("model." + key)
    if record["data_hash"] != reference["data_hash"]:
        differences.append("data_hash")
    if record["precision"] != reference["precision"]:
        differences.append("precision")
    metrics_path = path.parent / "metrics.jsonl"
    if not metrics_path.is_file():
        print(json.dumps({"run": str(path.parent), "metrics": "missing", "differences": differences}))
        continue
    result = summary(path.parent)
    result["differences"] = differences
    result["matched_and_complete"] = (
        not differences and (result["last_step"], result["tokens"]) == (30518, 500006912)
    )
    print(json.dumps(result))
PY
```

Übernimm den Lauf mit `matched_and_complete: true`. Falls es mehrere
gibt, gleiche den Ausgabeordner mit dem ursprünglichen Jobbefehl ab.
Verwende `sacct` für die vergleichbare vollständige Jobdauer beider
Läufe. Kopiere anschließend den gesamten GELU-Ordner inklusive
`source/` und `best.pt` ins lokale `runs/`.

## Vergleich erstellen und abgeben

1. Erzeuge die Grafik mit `tools.py plot-runs` aus den beiden
   vollständigen `metrics.jsonl`. Ergänze im Bericht den besten
   GELU-BPB, seinen Schritt, GPU und Slurm-Walltime.
2. Baue das Modellpaket aus den **archivierten** SiLU- und GELU-Läufen.
   Darin erhält jedes Modell seinen eigenen Trainingsquellcode. Prüfe
   die gepackten Tests gegen den gespeicherten Variantencode.
3. Lade das geprüfte Paket in ein öffentliches Hugging-Face-Modellrepo
   mit beiden Varianten hoch und prüfe die gepinnte Revision.
   Ergänze Modelllink, vollständige Commit-SHA und Receipt in GitHub.
   Schick danach den GitHub-Link gemäß Kursanleitung an die Lehrenden.
   [Paketier-, Upload- und Prüfbefehle](submission.md)

## Mini-Demo für die mündliche Erklärung

Aus lokalem PowerShell im Projektordner. Die Demo verwendet den
archivierten Baseline-Code und einen neuen, kleinen Zufallszustand mit
Seed 0. Sie zeigt die drei Paare `2→4`, `4→8` und `8→5`,
die Logits, den Loss sowie Gradient und Gewicht einer einzelnen
Embedding-Komponente rund um einen AdamW-Schritt.

```powershell
@'
from contextlib import nullcontext
import sys
import torch

sys.path.insert(0, "runs/gsc-a1-baseline-2026-11-29/source")
from model import Config, GPT
from train import make_targets, train_step

torch.set_num_threads(2)
torch.manual_seed(0)
model = GPT(Config(vocab_size=9, context=3, layers=1, heads=1, width=4))
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.95), weight_decay=0.1)
x, y = make_targets(torch.tensor([[2, 4, 8, 5]]))
weight = model.embedding.weight
print("Inputs:", x.tolist(), "next-token targets:", y.tolist())
with torch.no_grad():
    logits, _ = model(x)
print("Logits:", logits.squeeze(0).tolist())
print("Before update:", weight[2, 0].item(), "gradient:", weight.grad)
loss, norm = train_step(model, optimizer, x, y, nullcontext())
print("Loss:", loss, "gradient norm before clipping:", norm)
print("After update:", weight[2, 0].item(), "gradient used:", weight.grad[2, 0].item())
'@ | .\.venv\Scripts\python.exe -B -
```
