---
cssclasses: [a1-paper]
---

# Pretraining a Tiny LM with SwiGLU and GeGLU

**Helmut Seibt** · Assignment 1 · 13 December 2026 · FineWeb · 500M tokens per run

## Introduction and expected effect

The goal of this experiment was to investigate how a single architectural modification affects next-token prediction performance. Specifically, the activation function in the gated feed-forward block was changed from *SiLU* (Sigmoid Linear Unit) to *GELU* (Gaussian Error Linear Unit), thereby replacing *SwiGLU* with *GeGLU*.

All other architectural and training settings were kept constant, including the parameter count, training data, tokenizer, random seed, learning rate schedule and training token budget.

Due to the similar mathematical behaviour of both activation functions, I expected comparable validation performance. However, based on the discussion of *SiLU* in the lecture and its use in modern language model architectures, I anticipated a slight advantage for the *SiLU* baseline.

## Data and experimental setup

*Table 1. Training configuration and best validation scores. Both runs used seed 0, 500 warmup steps and 30,518 updates.*

| Gate | Vocabulary | Parameters | Training tokens |    Best BPB | Full runtime | Device (FP32) |
| :--- | ---------: | ---------: | --------------: | ----------: | -----------: | :------------ |
| SiLU |      4,096 | 27,795,968 |     500,006,912 | **1.34574** |     04:32:17 | RTX 2080 Ti   |
| GELU |      4,096 | 27,795,968 |     500,006,912 |     1.35140 |     04:26:39 | RTX 2080 Ti   |

### Validation and tokenization

For the data split, I used the configuration suggested in `assignment.md`, with a validation fraction of 1% and a split seed of 0. The dataset was split at the document level to avoid overlap between training and validation data. Using a fixed seed ensures that the split can be reproduced. 

```sh
python assignment1/code/tools.py split-data --input data/raw/training-data.txt \
  --out data/a1/splits --val-fraction 0.01 --seed 0
```

Despite accounting for only 1% of the dataset, the validation set still contains **5,440 documents** (approximately 4.5 million tokens), which provides a substantial amount of data for evaluation. At the same time, about 99% of the documents (**535,601**) remain available for training.

I trained the recommended BPE tokenizer with a vocabulary size of **4,096** exclusively on the training data. For the ablation, I reused the same tokenizer and data split as for the baseline, ensuring a fair comparison between both training runs:

```sh
python assignment1/code/tools.py train-tokenizer --input data/a1/splits/train.txt \
  --out data/a1/tokenizer --vocab-size 4096
```

<div class="a1-break" style="break-before:page"></div>

## Results

![Training and validation curves for SiLU and GELU](a1-report-curves.png)

*Figure 1. Each block of 250 updates shows mean training loss and peak gradient norm (last block shorter). The dotted line marks the clipping threshold. Validation curves show every evaluation.*

<div class="a1-pair" style="display:grid;grid-template-columns:52% 45%;gap:3%;break-inside:avoid">
<div>Training and validation loss followed similar curves for both models, dropping sharply at first and then more gradually. Both models achieved their best validation scores at the final evaluation (step 30,518). SiLU scored <b>1.34574</b> bits per byte (BPB) and GELU scored <b>1.35140</b> BPB, a difference of about 0.42% in favor of SiLU.</div>
<table>
<caption>Table 2. Final evaluation</caption>
<thead><tr><th>Metric</th><th>SiLU</th><th>GELU</th></tr></thead>
<tbody>
<tr><td>Validation loss</td><td>3.25614</td><td>3.26985</td></tr>
<tr><td>Best BPB</td><td><b>1.34574</b></td><td>1.35140</td></tr>
<tr><td>Best step</td><td>30,518</td><td>30,518</td></tr>
<tr><td>Full runtime</td><td>04:32:17</td><td>04:26:39</td></tr>
</tbody>
</table>
</div>

## Discussion and Conclusion

The results are in line with my initial expectations. **SiLU achieved a slightly lower validation BPB**, although the difference was marginal. Both activation functions delivered similar results. Since **only one training run per activation function** was performed with **seed 0**, I cannot conclude that SiLU is generally the better choice.
## Agent use and sources

The [assignment](https://github.com/helmutseibt/MyGPT2026/blob/main/assignment1/assignment.md) suggested replacing SiLU with GELU. I submitted the training jobs on GSC1, shared the logs and interpreted the results. OpenAI Codex helped with implementation and Slurm commands, wrote and ran the three student tests locally, and documented the [bug demonstration](https://github.com/helmutseibt/MyGPT2026/blob/main/assignment1/code-review.md#tests-und-fehlerdemonstration). It also analysed the logs, prepared the plots and drafted and revised parts of this report.

### Sources

I followed the course instructions for the split and evaluation and used the [FineWeb course dataset](https://huggingface.co/datasets/idealab-cs2/fundamentals-of-llms-training-data). For background on SwiGLU and GeGLU, see Shazeer (2020), [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202). The [experiment log](https://github.com/helmutseibt/MyGPT2026/blob/main/assignment1/experiments.md#quellen-zu-den-experimenten) lists further references.
