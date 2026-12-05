"""Implement target construction and one optimizer update, then run the trainer."""
import math

import torch

from helpers.infrastructure import parse_args, run_training


def make_targets(windows):
    """TODO 4: split integer windows [B, T+1] into inputs and next-token targets.

    Return two integer tensors [B, T] on the same device, preserving the
    original token order. See assignment.md for the next-token objective.
    """
    if windows.ndim != 2 or windows.size(1) < 2:
        raise ValueError("Token windows must have shape [B, T+1] with T >= 1")
    # Codex review. These slices share storage and shift the targets by one position.
    return windows[:, :-1], windows[:, 1:]


def train_step(model, optimizer, x, y, precision_context):
    """TODO 5: perform one optimizer update; return (loss, grad_norm) as floats.

    Enter training mode and clear old gradients. Within precision_context,
    run the model and obtain its loss. Reject a nonfinite loss. Backpropagate,
    clip the total gradient norm to 1.0 (reject nonfinite gradients), then
    update the parameters. grad_norm is the value returned by clip_grad_norm_:
    the total norm before clipping. The supplied caller sets the learning rate.
    precision_context is a context manager, including on CPU.
    """
    # Codex review. Release old gradients and keep only the loss from this forward pass.
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with precision_context:
        loss = model(x, y)[1]

    loss_value = loss.item()
    if not math.isfinite(loss_value):
        raise FloatingPointError("Training loss is nonfinite")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0, error_if_nonfinite=True
    ).item()
    optimizer.step()
    return loss_value, grad_norm


if __name__ == "__main__":
    run_training(parse_args(), make_targets, train_step)
