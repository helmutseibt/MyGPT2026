"""Three assignment tests with hand-computable expectations."""
from contextlib import nullcontext
import math
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from model import Attention, Block, Config
from train import make_targets, train_step


# Codex review. Check the causal mask, both gated FFN paths and one clipped update.
def test_attention_uses_only_current_and_past_values():
    config = Config(vocab_size=16, context=2, layers=1, heads=1, width=2)
    attention = Attention(config)
    # The archived models use one or two copies of the residual width.
    inner = attention.out.in_features
    assert inner in (config.width, 2 * config.width)
    copies = inner // config.width
    identity = torch.eye(config.width)
    with torch.no_grad():
        attention.qkv.weight.zero_()
        # Duplicate the values in wide attention, then average the copies.
        attention.qkv.weight[2 * inner:].copy_(identity.repeat(copies, 1))
        attention.out.weight.copy_(identity.repeat(1, copies) / copies)

    x = torch.tensor([[[2.0, 4.0], [8.0, 12.0]]])
    cos, sin = torch.ones(2, inner // 2), torch.zeros(2, inner // 2)
    expected = torch.tensor([[[2.0, 4.0], [5.0, 8.0]]])
    torch.testing.assert_close(attention(x, cos, sin), expected)


def test_feedforward_uses_normalized_residual_for_both_projections():
    x = torch.tensor([[[3.0, 4.0]]])
    cos, sin = torch.ones(1, 1), torch.zeros(1, 1)
    rms = math.sqrt((3.0**2 + 4.0**2) / 2 + 1e-6)
    h0, h1 = 3.0 / rms, 4.0 / rms
    activation_values = {
        "silu": h0 / (1 + math.exp(-h0)),
        "gelu": h0 * (1 + math.erf(h0 / math.sqrt(2))) / 2,
    }
    for activation, active_gate in activation_values.items():
        config = Config(vocab_size=16, context=1, layers=1, heads=1, width=2, activation=activation)
        block = Block(config)
        with torch.no_grad():
            block.attn.out.weight.zero_()
            block.gate.weight.zero_()
            block.gate.weight[0, 0] = 1.0
            block.up.weight.zero_()
            block.up.weight[0, 1] = 1.0
            block.down.weight.zero_()
            block.down.weight[0, 0] = 1.0

        expected = torch.tensor([[[3.0 + active_gate * h1, 4.0]]])
        torch.testing.assert_close(block(x, cos, sin), expected)


def test_next_token_targets_drive_one_clipped_update():
    class ScalarModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(2.0))

        def forward(self, x, y):
            assert self.training
            return None, self.weight * (y - x).float().mean()

    windows = torch.tensor([[2, 4, 8], [1, 4, 7]], dtype=torch.int32)
    x, y = make_targets(windows)
    torch.testing.assert_close(x, torch.tensor([[2, 4], [1, 4]], dtype=torch.int32))
    torch.testing.assert_close(y, torch.tensor([[4, 8], [4, 7]], dtype=torch.int32))

    model = ScalarModel().eval()
    model.weight.grad = torch.tensor(50.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    loss, grad_norm = train_step(model, optimizer, x, y, nullcontext())

    assert loss == 6.0
    assert grad_norm == 3.0
    torch.testing.assert_close(model.weight, torch.tensor(1.5))
