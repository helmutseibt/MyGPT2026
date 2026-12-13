---
cssclasses: [a1-paper]
---

# Doubling the Number of Attention Heads

**Helmut Seibt** · Assignment 1 · 13 December 2026 · **Attention ablation** · RTX 2080 Ti

## Why I revisited wider attention

In my 25M-token pilot, the model with 16 heads scored 1.80467 validation bits per byte (BPB), while the eight-head baseline scored 1.67311. Lower is better. I suspected that the wider model needed more updates to learn useful relationships between tokens. I therefore expected it to outperform the baseline at 500M tokens.

## What changed in the model?

I doubled the number of attention heads from eight to sixteen and kept each head at 64 channels. This doubled the internal attention width from 512 to 1,024. The output projection maps the combined heads back to 512 channels, so the residual stream keeps the same width.

*Table 1. Attention dimensions and parameter counts. Each projection is shown as input → output.*

| Architecture | Baseline | Wider attention |
|:---|---:|---:|
| Heads × channels per head | 8 × 64 | 16 × 64 |
| Combined query, key and value projection | 512 → 1,536 | 512 → 3,072 |
| Attention output projection | 512 → 512 | 1,024 → 512 |
| Total trainable parameters | 27,795,968 | 36,184,576 |

The query, key, value and output projections together add 1,048,576 weights per layer. Across eight layers, that adds **8,388,608 parameters (+30.2%)**. The experiment tests wider attention at a fixed token budget. It cannot isolate the effect of head count alone.

## Data and training setup

I adopted the course split of 1% for validation with seed 0. Splitting whole FineWeb documents left **535,601 training documents** and **5,440 validation documents**. This retained about 99% of the documents for training. The remaining 1% still provided about 4.5 million prediction targets while keeping repeated validation practical.

Both models used the same 4,096-token BPE tokenizer fitted on the training split, tied input and output weights, eight transformer blocks and SwiGLU. Each run started from fresh random weights with seed 0.

Each update processed 32 sequences of 512 tokens. Both runs used AdamW with weight decay 0.1 and 500 warmup steps to a peak learning rate of 0.001, followed by cosine decay. Each model completed 30,518 updates in FP32 on one RTX 2080 Ti.

## Contributions and agent use

I implemented wider attention step by step with Codex guidance and submitted the jobs on GSC1. Working through the projection sizes helped me understand how head dimensions relate to model width. Codex wrote and ran the three student tests locally, documented the bug demonstration, analysed the logs, plotted the results and helped draft and revise this report.

<div class="a1-break" style="break-before:page"></div>

## Results

![Training and validation loss on the RTX 2080 Ti and validation BPB with H200 reference](a1-wide-curves.png)

*Figure 1. Training and validation loss in nats per token. Training points average 250 updates (final block shorter). The dotted H200 run provides context only and is excluded from the runtime comparison.*

*Table 2. Validation BPB at matched token counts. The two RTX 2080 Ti columns form the main comparison.*

| Training tokens | 8×64 · RTX 2080 Ti | 16×64 · RTX 2080 Ti | 16×64 · H200 reference |
|---:|---:|---:|---:|
| 98,304,000 | 1.525533 | 1.499147 | 1.498613 |
| 196,608,000 | 1.454971 | 1.430979 | 1.428889 |
| 294,912,000 | 1.407034 | 1.384880 | 1.381180 |
| 376,832,000 | 1.373690 | 1.352012 | 1.347782 |
| 500,006,912 | 1.345738 | **1.324452** | 1.319685 |

<div class="a1-pair" style="display:grid;grid-template-columns:52% 45%;gap:3%;break-inside:avoid">
<div>Both loss curves fell sharply at first and then flattened. On the RTX 2080 Ti, the wider model achieved lower validation BPB at all 31 evaluations after initialisation. Both models reached their best score at step 30,518. The final gap was <b>0.021285 BPB</b>. The wider model took 1 h 15 min 23 s longer.</div>
<table>
<caption>Table 3. Full runs (FP32)</caption>
<thead><tr><th>Metric</th><th>8×64</th><th>16×64</th></tr></thead>
<tbody>
<tr><td>Vocabulary</td><td>4,096</td><td>4,096</td></tr>
<tr><td>Parameters</td><td>27,795,968</td><td>36,184,576</td></tr>
<tr><td>Training tokens</td><td>500,006,912</td><td>500,006,912</td></tr>
<tr><td>Best BPB</td><td>1.345738</td><td><b>1.324452</b></td></tr>
<tr><td>Device</td><td>RTX 2080 Ti</td><td>RTX 2080 Ti</td></tr>
<tr><td>Full runtime</td><td>04:32:17</td><td>05:47:40</td></tr>
</tbody>
</table>
</div>

## Discussion and conclusion

Wider attention improved prediction on this split, as I expected. I had anticipated a larger gain. The **1.58% reduction in BPB** seems modest to me given the 30.2% increase in parameters and 27.7% longer runtime. The pilot used 100 warmup steps and the full runs used 500, so I cannot attribute the reversal solely to the larger token budget.

The 31 evaluations follow one run per model. Repeating the comparison with different seeds would test consistency. To assess whether wider attention is an efficient way to scale, I would also compare the models at equal GPU time.

### Sources

[Course instructions](https://github.com/helmutseibt/MyGPT2026/blob/main/assignment1/assignment.md) · [FineWeb course data](https://huggingface.co/datasets/idealab-cs2/fundamentals-of-llms-training-data) · Vaswani et al. (2017), [Attention Is All You Need, §3.2](https://arxiv.org/abs/1706.03762) · [Experiment log](https://github.com/helmutseibt/MyGPT2026/blob/main/assignment1/experiments.md)
