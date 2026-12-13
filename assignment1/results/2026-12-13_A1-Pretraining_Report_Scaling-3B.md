---
cssclasses: [a1-paper]
---

# Selecting a model after 3B training tokens

**Helmut Seibt** · Assignment 1 · Supplementary model report · 13 December 2026

## Objective and expectation

My goal was to train the best model I could with the H200 resources available for this assignment. I deliberately combined promising ideas from my earlier experiments, the course and the literature. I expected a larger model trained on 3 billion tokens of more diverse text to achieve lower validation bits per byte (BPB) than the 500M baseline.

## What changed from the baseline?

| Setting | Course baseline | Selected model |
|:---|:---|:---|
| Layers · model width | 8 · 512 | 12 · 768 |
| Attention heads × channels | 8 × 64 | 12 × 64 |
| Trainable parameters | 27,795,968 | 91,245,312 |
| Training text | Course FineWeb | FineWeb and FineWeb-Edu |
| BPE vocabulary | 4,096 · course text | 8,192 · mixed text |
| Sequences per update · context | 32 × 512 | 64 × 512 |
| Updates · tokens processed | 30,518 · 500,006,912 | 91,553 · 3,000,008,704 |
| Warmup · peak learning rate | 500 · 0.001 | 1,500 · 0.0006 |
| Schedule after warmup | Cosine to 0.0001 | Plateau, then linear decay to 0 |
| Evaluation interval | 1,000 updates | 2,000 updates |
| GPU · precision | RTX 2080 Ti · FP32 | H200 · BF16 autocast |

Both models used tied embeddings, SwiGLU, rotary positions, AdamW with weight decay 0.1 and seed 0. Each started from freshly initialised weights. Only the later jobs within the 3B run resumed a checkpoint.

## Rationale for the design

**Capacity and budget.** More layers and wider representations increased capacity. Twelve heads kept 64 channels per head as the model grew to width 768. Attention spans 768 channels here, unlike the separate 16×64 experiment with 1,024 internal channels. The longer run increased training exposure from about 18 to 33 tokens per parameter.

**Throughput and optimisation.** The H200, BF16 autocast and larger batch made it practical to process 32,768 tokens per update. The reduced peak and longer warmup made the initial rise more gradual. Warmup–stable–decay (WSD) kept the rate high for most updates and reserved the last fifth for progressively smaller updates.

**Text and tokenization.** The [FineWeb-Edu dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) sparked my interest in mixing educational text into FineWeb. My smaller trials favoured general text on the course split, so it remained the majority. The 8K BPE, fitted on an 80/20 mix by bytes, allowed longer byte sequences per token and added embedding weights.

<div class="a1-break" style="break-before:page"></div>

## Training and evaluation

The course split used seed 0 and reserved 1% of documents for validation. This left 535,601 course documents for baseline training. The 5,440 held-out documents provided 15,733,430 bytes for repeated evaluation. The larger run used separate training pools with exact duplicates and validation documents excluded.

Both evaluations scored the same text. The 4K tokenizer produced 4,507,187 prediction targets and the 8K tokenizer produced 3,834,871. BPB divides total prediction loss in bits by text bytes, allowing comparison across tokenizers.

| Run or checkpoint | Training tokens | Validation BPB | GPU job time |
|:---|---:|---:|---:|
| 500M baseline | 500,006,912 | 1.345738 | 04:32:17 |
| 3B run · step 30,000 | 983,040,000 | 1.263790 | 01:11:26 |
| 3B run · step 60,000 | 1,966,080,000 | 1.239734 | 01:08:43 |
| 3B run · step 91,553 | 3,000,008,704 | **1.152737** | 01:15:05 |

*Token counts are cumulative. Times are per job. The three consecutive H200 jobs took 03:35:14 in total, excluding data preparation and queue time. Different hardware prevents a direct efficiency comparison.*

![Training and validation loss and validation BPB in the final H200 job](a1-3b.png)

*Final job only. Training loss averages 500 updates per point (last block shorter). Shading starts at the decay boundary, when FineWeb-Edu increased from 8 to 16 of 64 windows per batch.*

## Did the model meet the expectation?

The model achieved **1.152737 BPB**, my best result on this split. It scored **0.193001 BPB lower than the baseline (14.34%)**. At 1.97B tokens it had already reached 1.239734 BPB, below the approximate 1.29–1.30 recorded for the earlier Edu run near 2B tokens. That comparison is approximate because the budgets differ.

During the last job, BPB fell slowly from 1.239734 to 1.234563 by step 72,000, then more rapidly to 1.152737. Validation loss also declined through the final evaluation. Short continuations sometimes read plausibly, but longer samples drifted and repeated phrases. These observations cannot establish performance on the instructors’ held-out data.

## What remains open?

The learning rate and data mix changed together. A useful next test would resume the same pre-decay checkpoint twice, keep WSD fixed and compare 12.5% with 25% Edu. The full gain cannot be attributed to any single change. Repeating the runs with other seeds would test consistency.

*Sources: [Experiment log](https://github.com/helmutseibt/MyGPT2026/blob/main/assignment1/experiments.md), [MiniCPM §4.2](https://arxiv.org/abs/2404.06395), [FineWeb](https://arxiv.org/abs/2406.17557). I submitted the jobs and shared the results. Codex helped prepare the runs, analysed logs, plotted the data and drafted this report.*
