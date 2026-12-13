# Student tests and bug demonstration

Run the three assignment tests from the repository root:

```bash
python -m pytest assignment1/tests/test_student.py -q
```

## What each test checks

| Test | Hand-checkable expectation and bug caught | What it may miss |
| --- | --- | --- |
| `test_attention_uses_only_current_and_past_values` | With zero queries and keys, attention averages the available values. For inputs `[2, 4]` and `[8, 12]`, the outputs are `[2, 4]` and `[5, 8]`. This catches a missing or reversed causal mask. | Zero scores do not meaningfully exercise RoPE, score scaling, or non-uniform attention weights. |
| `test_feedforward_uses_normalized_residual_for_both_projections` | For `x = [3, 4]`, RMS normalization gives `h = x / sqrt(12.5 + 1e-6)`. With the test projections, the first output is `3 + activation(h[0]) * h[1]`; the test checks both SiLU and GELU. This catches using the unnormalized residual `x` in either gated projection. | It does not check attention behaviour or interactions across multiple Transformer blocks. |
| `test_next_token_targets_drive_one_clipped_update` | Token windows `[2, 4, 8]` and `[1, 4, 7]` yield inputs `[[2, 4], [1, 4]]` and targets `[[4, 8], [4, 7]]`. The scalar update has loss `6`, pre-clipping gradient norm `3`, and changes the weight from `2` to `1.5`. This catches incorrect target shifting, stale gradients, or missing gradient clipping in this path. | The scalar SGD example does not validate AdamW or a language model's cross-entropy implementation. |

## Bug demonstration

For the demonstration, Codex temporarily changed the feedforward block to use the unnormalized input `x` instead of normalized `h` in both projections:

```diff
-        gate = self.gate(h)
+        gate = self.gate(x)
-        return x + self.down(gate * self.up(h))
+        return x + self.down(gate * self.up(x))
```

The focused test failed on the buggy code with `Mismatched elements: 1 / 2` and maximum absolute difference `10.758642`. After restoring the normalized projections, it passed (`1 passed`). The same three tests passed against both archived submission models and the saved 16-head model source; the tested source revisions are recorded in the accompanying experiment and code-review notes.
