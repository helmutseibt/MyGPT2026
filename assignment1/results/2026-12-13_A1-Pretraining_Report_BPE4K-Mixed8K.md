---
cssclasses: [a1-paper]
---

# Mixed-8K at 500M tokens

**Helmut Seibt** · Assignment 1 · Tokenizer comparison · 13 December 2026

Can a model score better per byte while scoring worse per token? The Mixed-8K run tests this question on the same 535,601 training and 5,440 validation documents as the 4K baseline. The source files match by SHA-256.

### What the mix means

The larger tokenizer was fitted on approximately 80% general FineWeb and 20% FineWeb-Edu text by byte count. Both language models then trained exclusively on the general course split. In contrast, the 3B-token run also sampled educational text during language model training.

Both 500M runs used eight layers, 8×64 attention, width 512, tied embeddings, SiLU, FP32, seed 0 and cosine decay. Each processed 500,006,912 tokens. The larger vocabulary added 2,097,152 embedding weights. It also changed how much text fit into each 512-token window.

![Validation loss rises per token while bits per byte improve with the mixed tokenizer](a1-mixed8k.png)

*Validation from step 6,000 onward. Lower values are better in both panels. Each tokenizer divides the same text into different prediction targets.*

| Metric | Course BPE · RTX 2080 Ti | Mixed BPE · H200 |
|:---|---:|---:|
| Vocabulary entries | 4,096 | 8,192 |
| Trainable parameters | 27,795,968 | 29,893,120 |
| Validation bytes | 15,733,430 | 15,733,430 |
| Scored validation tokens | 4,507,187 | 3,834,871 |
| Final loss (nats per token) | 3.256145 | 3.770769 |
| Best validation BPB | 1.345738 | **1.325964** |

### Interpreting the reversal

Mixed-8K used 14.9% fewer targets for the same validation text. Each target carried more loss on average, yet the total loss divided by the number of bytes fell. The final score improved by **0.019773 BPB (1.47%)** using unrounded values.

The result supports exploring Mixed-8K for longer runs. Vocabulary size, tokenizer fitting data, parameter count and GPU all changed, so the comparison cannot separate their effects. A useful control would compare two 8K tokenizers on the same GPU, varying only the text used to fit them.

*Sources: archived metrics for job 5890719, [course dataset](https://huggingface.co/datasets/idealab-cs2/fundamentals-of-llms-training-data) and [experiment log](https://github.com/helmutseibt/MyGPT2026/blob/main/assignment1/experiments.md). I submitted the jobs and provided the logs. Codex checked the archived metrics, prepared the plot and drafted this comparison.*
