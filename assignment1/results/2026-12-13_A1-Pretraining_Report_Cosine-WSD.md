---
cssclasses: [a1-paper]
---

# When does WSD catch up with cosine decay?

**Helmut Seibt** · Assignment 1 · Supplementary experiment · 13 December 2026

## Learning rate schedules

The question was whether keeping the learning rate high until the last fifth of training would improve validation bits per byte (BPB). Both runs used the same 8×64 SiLU model, 4,096-token BPE, FineWeb split, seed 0, FP32 and 500,006,912 training tokens. Both warmed up for 500 updates to 0.001.

The baseline then followed cosine decay to 0.0001. Warmup–Stable–Decay (WSD) held the peak through update 24,415, then reduced the learning rate linearly to zero at update 30,518.

![Learning rates and the difference in validation bits per byte](a1-wsd.png)

*Shading marks the WSD decay phase. Positive gaps favour cosine. Negative gaps favour WSD.*

## Results at matched updates

| Update | Training tokens | Cosine · RTX 2080 Ti | WSD · H200 | WSD − cosine (BPB) |
|---:|---:|---:|---:|---:|
| 24,000 | 393,216,000 | 1.368129 | 1.437011 | +0.068883 |
| 29,000 | 475,136,000 | 1.348244 | 1.361353 | +0.013109 |
| 30,000 | 491,520,000 | 1.346504 | 1.346387 | −0.000117 |
| 30,518 | 500,006,912 | 1.345738 | **1.341879** | **−0.003858** |

At step 24,000, shortly before decay, WSD trailed by 0.068883 BPB. By step 30,000 it had caught up with cosine at the same update. Only the final evaluation beat the best cosine score. Both runs achieved their lowest BPB at the last update.

## Interpretation and limits

Stopping at 393 million tokens would have favoured cosine. At the full budget WSD scored **0.29% lower**. The schedules differ in both the timing of decay and the final learning rate. With one seed and different GPUs, this comparison cannot establish which change caused the small final advantage.

### Sources and contributions

Hu et al. (2024), [MiniCPM, §4.2](https://arxiv.org/abs/2404.06395), describe WSD. The [experiment log](https://github.com/helmutseibt/MyGPT2026/blob/main/assignment1/experiments.md) records the local settings. I submitted the jobs and supplied the logs. Codex compared the metrics, plotted the results and drafted this supplement.
