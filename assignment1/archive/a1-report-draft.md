# Assignment 1 report draft

## Data and experiment

The corpus was split by document with seed 0 and a validation fraction of
0.01. The split contains 535,601 training documents and 5,440 validation
documents. A 1% reservation preserves most documents for training. In this
split it still supplies about 4.5 million scored validation tokens and keeps
evaluation affordable.

The baseline uses a SiLU gate in its SwiGLU feedforward block. The variant
replaces SiLU with GELU, yielding GeGLU. The hypothesis is that changing the
gate can affect next-token prediction without adding parameters. The intended
comparison holds the tokenizer, data, initialization seed, batch size,
training-token budget, learning-rate schedule and evaluation fixed.
Both runs start from fresh weights. [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)

## Results

| Model | Vocabulary | Parameters | Training tokens | Best validation BPB | Full job runtime | Device |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SiLU baseline | 4,096 | 27,795,968 | 500,006,912 | **1.34574** at step 30,518 | Slurm elapsed to confirm | RTX 2080 Ti, FP32 |
| GELU variant | 4,096 | 27,795,968 expected from architecture | 500,006,912 | **1.35140** at step 30,518 | 4 h 26 min 39 s | FP32, GPU model to confirm |

The baseline trainer recorded 4 h 31 min 13 s through the final validation.
Use Slurm elapsed for both full job runtimes. Job `5861493` recorded the
GELU runtime in the table with status `COMPLETED` and exit code `0:0`.
The GSC1 archive check identified `runs/a1-VARIANTID` as the completed GELU run.

At 245.76 million training tokens, W&B showed 1.43051 BPB for SiLU and
1.43523 BPB for GELU. Both models reached their best validation BPB at the
final evaluation. SiLU scored 0.005665 BPB lower than GELU on this split
with seed 0.
Insert the joint training and validation figure from `plot-runs` after
the matched GELU run directory is available.

## Agent use and supporting material

Codex assisted with the code review, numerical checks, test design, baseline
plot and report draft. The course specifies the data and evaluation protocol.
The tests and reproduction of the feedforward normalization bug are
documented separately. [Course assignment](../assignment.md#deliverables)
[Test details and bug demonstration](../code-review.md#tests-und-fehlerdemonstration)
[Baseline metrics and figure](../results/2026-12-13_A1-Pretraining_Report_Baseline.md)
