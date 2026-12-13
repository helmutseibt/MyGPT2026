# Assignment 1 Report on Pretraining a Tiny LM
***Helmut Seibt** · 13 December 2026 · FineWeb · SwiGLU vs. GeGLU · 500M tokens per run · Validation BPB*
## Introduction and expected effect
The goal of this experiment was to investigate how a single architectural modification affects next-token prediction performance. Specifically, the activation function in the gated feed-forward block was changed from *SiLU* (Sigmoid Linear Unit) to *GELU* (Gaussian Error Linear Unit), thereby replacing *SwiGLU* with *GeGLU*.

All other architectural and training settings were kept constant, including the parameter count, training data, tokenizer, random seed, learning rate schedule and training token budget.

Due to the similar mathematical behaviour of both activation functions, I expected comparable validation performance. However, based on the discussion of *SiLU* in the lecture and its use in modern language model architectures, I anticipated a slight advantage for the *SiLU* baseline.

| Activation Function | Vocabulary size | Parameters | Training Steps | Training Tokens | Best Val_BPB    | Seed | Warmup Steps | Full-run runtime | Device      | Precision |
| ------------------- | --------------- | ---------- | -------------- | --------------- | --------------- | ---- | ------------ | ---------------- | ----------- | --------- |
| SiLU                | 4096            | 27795968   | 30518          | 500006912       | **1.345737706** | 0    | 500          | 04:32:17         | RTX 2080 Ti | FP32      |
| GELU                | 4096            | 27795968   | 30518          | 500006912       | 1.351402361     | 0    | 500          | 04:26:39         | RTX 2080 Ti | FP32      |
[^1]
## Data and experimental setup
### Validation
For the data split, I used the configuration suggested in `assignment.md`, with a validation fraction of 1% and a split seed of 0. The dataset was split at the document level to avoid overlap between training and validation data. Using a fixed seed ensures that the split can be reproduced. Notice the shell command below:

``` sh
python assignment1/code/tools.py split-data --input data/raw/training-data.txt \
  --out data/a1/splits --val-fraction 0.01 --seed 0
```

Despite accounting for only 1% of the dataset, the validation set still contains **5,440 documents** (approximately 4.5 million tokens), which provides a substantial amount of data for evaluation. At the same time, about 99% of the documents (**535,601**) remain available for training.

I trained the recommended BPE tokenizer with a vocabulary size of **4,096** exclusively on the training data. For the ablation, I reused the same tokenizer and data split as for the baseline, ensuring a fair comparison between both training runs:

```sh
python assignment1/code/tools.py train-tokenizer --input data/a1/splits/train.txt \
  --out data/a1/tokenizer --vocab-size 4096
```
<div style="break-before: page;"></div>
## Results
![Training and validation metrics for SiLU and GELU](../results/a1-silu-vs-gelu.png) [^2]


<div style="display: grid; grid-template-columns: 55% 40%; gap: 5%; align-items: start; break-inside: avoid;">

<div>
Training and validation loss followed similar curves
for both models, dropping sharply at first and then
more gradually. Both models achieved their best
validation scores at the final evaluation (step 30518).
SiLU scored <b>1.34574</b> bits per byte (BPB) and
GELU scored <b>1.35140</b> BPB, a difference of
about 0.42% in favor of SiLU.
</div>

<table>
<tr><th>Metric</th><th>SiLU</th><th>GELU</th></tr>
<tr><td>Final validation loss</td><td>3.25614</td><td>3.26985</td></tr>
<tr><td>Best validation BPB</td><td>1.34574</td><td>1.35140</td></tr>
<tr><td>Best checkpoint</td><td>30,518</td><td>30,518</td></tr>
<tr><td>Runtime</td><td>04:32:17</td><td>04:26:39</td></tr>
</table>


</div>
[^3]
## Discussion and Conclusion
The results are in line with my initial expectations. **SiLU achieved a slightly lower validation BPB**, although the difference was marginal. Both activation functions delivered similar results. Since **only one training run per activation function** was performed with **seed 0**, I cannot conclude that SiLU is generally the better choice.
## Agent use and sources

The [assignment](../assignment.md) suggested replacing SiLU with GELU. I submitted the training jobs on GSC1, shared the logs and interpreted the results. OpenAI Codex helped with implementation and Slurm commands, wrote and ran the three student tests locally, and documented the [bug demonstration](../code-review.md#tests-und-fehlerdemonstration). It also analysed the logs, prepared the plots and drafted and revised parts of this report.

**Sources**  
I followed the course instructions for the split and evaluation and used the [FineWeb course dataset](https://huggingface.co/datasets/idealab-cs2/fundamentals-of-llms-training-data). For background on SwiGLU and GeGLU, see Shazeer (2020), [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202). The [experiment log](../experiments.md#quellen-zu-den-experimenten) lists further references.

[^1]: Table 1: Comparison of Training configuration for the GELU ablation

[^2]: Image 1: Comparison between the baseline and the ablation

[^3]: Table 2: Corresponding Log metrics
