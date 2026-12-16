import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent / "assignment1" / "code"))
from model import Config, GPT
from train import make_targets

torch.manual_seed(0)
model = GPT(Config(vocab_size=9, context=3, layers=1, heads=1, width=4))
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.95), weight_decay=0.1)

x, y = make_targets(torch.tensor([[2, 4, 8, 5]]))
print("Inputs:", x)
print("Targets:", y)

# Track one embedding weight throughout the update.
weight = model.embedding.weight
model.train()
optimizer.zero_grad(set_to_none=True)
print("Before:", weight[2, 0].item(), "Gradient:", weight.grad)

logits, loss = model(x, y)
print("Logits:", logits.detach())
print("Loss:", loss.item())

loss.backward()
print("Gradient before clipping:", weight.grad[2, 0].item())
norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
print("Global norm before clipping:", norm.item())
print("Gradient after clipping:", weight.grad[2, 0].item())

optimizer.step()
print("After:", weight[2, 0].item())
