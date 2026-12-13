# Assignment 1 · Abgabe am 13. Dezember 2026 bis 23:59 Uhr Grazer Zeit

- [Kursvorgaben](assignment.md#deliverables) · [Upload und Abgabemail](submission.md) · [Testnachweise](code-review.md#tests-und-fehlerdemonstration)
- [8×64 gegen 16×64](results/2026-12-13_A1-Pretraining_Report_Attention-8x64-16x64.pdf) ist der Pflichtvergleich. Beide RTX-Läufe sind vollständig. Der H200-Lauf ist nur eine Referenz.
- [Offizielles Modellpaar](https://huggingface.co/helseibt/ObstImHausGPT-A1) · [Uploadbeleg](../submissions/a1-receipt.json). Die veröffentlichte Kopie unter `submissions/a1-public/` verwendet relative Pfade. [SlayGPT](https://huggingface.co/helseibt/SlayGPT) ist ein Zusatzmodell.
- Vor der Abgabe README, Berichte, Code und Belege auf GitHub prüfen, Zugriff sicherstellen und den Link an beide Lehrenden mailen.
- [Frühere GELU-Vorbereitung](archive/gelu-vorbereitung.md)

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
