# MyGPT2026 · Assignment 1

**Helmut Seibt · 13 December 2026**

## Official submission

**[Report for grading · Doubling the Number of Attention Heads (PDF, 2 pages)](assignment1/results/2026-12-13_A1-Pretraining_Report_Attention-8x64-16x64.pdf)**

[Markdown source](assignment1/results/2026-12-13_A1-Pretraining_Report_Attention-8x64-16x64.md) · [Three student tests](assignment1/tests/test_student.py) · [English test explanations and bug demonstration](assignment1/tests/README.md) · [Full code review and experiment notes](assignment1/code-review.md) · [Training configuration](assignment1/configs/final.json)

The official comparison uses two tied SwiGLU models on the same course split. Doubling the number of 64-channel heads increased the internal attention width from 512 to 1,024. The model width stayed at 512. Both runs processed 500,006,912 tokens on one RTX 2080 Ti in FP32, using the same 4,096-token BPE and seed 0.

| Model | Package directory | Heads | Parameters | Best validation BPB ↓ | Full job time |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline | `baseline/` | 8 × 64 | 27,795,968 | 1.345738 | 04:32:17 |
| **ObstImHausGPT** | `variant/` | 16 × 64 | 36,184,576 | **1.324452** | 05:47:40 |

The wider model reduced validation bits per byte by 1.58% and took 27.7% longer. Both reached their best score at update 30,518. The 31 evaluations per run after initialisation cover a single seed. The H200 run in the figure is a separate reference.

### Official Hugging Face model pair

[helseibt/ObstImHausGPT-A1](https://huggingface.co/helseibt/ObstImHausGPT-A1) · [Full revision `c782a620f249442e2b8146c50b5ed668adb0710e`](https://huggingface.co/helseibt/ObstImHausGPT-A1/tree/c782a620f249442e2b8146c50b5ed668adb0710e) · [Upload receipt](submissions/a1-receipt.json)

The public copies use relative paths in the training metadata. The metadata hashes were recomputed and the weights were verified byte for byte against both original checkpoints.

### SlayGPT · supplementary model

[helseibt/SlayGPT](https://huggingface.co/helseibt/SlayGPT) · [Full revision `bb037f90ca2fc0f887b8b1a8fca32e9fc490f336`](https://huggingface.co/helseibt/SlayGPT/tree/bb037f90ca2fc0f887b8b1a8fca32e9fc490f336) · [Upload receipt](submissions/slaygpt-receipt.json)

[SlayGPT report (PDF)](assignment1/results/2026-12-13_A1-Pretraining_Report_Scaling-3B.pdf) · [All supplementary experiments](#supplementary-experiments)

SlayGPT achieved the lowest validation BPB in this project (**1.152737**) with 91,245,312 parameters and 3,000,008,704 training tokens. It is a separate H200 experiment. The official variant for grading is ObstImHausGPT.

## Run the code

Run commands from this repository's root. Follow [Setup](setup.md) for Python 3.12, an activated virtual environment and the appropriate PyTorch build. Install the remaining dependencies and run the checkout tests:

```sh
uv pip install -r assignment1/code/requirements.txt
python -m pytest assignment1/tests -q
```

### Verify the models and run inference on CPU

The working tree includes experimental changes. Use each checkpoint's own saved source for the graded models. The [course verification command](assignment1/submission.md#4-verify-the-uploaded-models) checks the revision and hashes, then loads both models on CPU. It requires the upload receipt and a new output directory. Review the saved source before using `--trust-code`.

```sh
python assignment1/code/tools.py submission check --receipt submissions/a1-receipt.json --out submissions/a1-downloaded --trust-code
```

The following Bash commands use the verified download. For the local upload copy, set `pkg=submissions/a1-public`. Each test command starts a separate Python process so it imports the correct model.

```bash
pkg=submissions/a1-downloaded
for role in baseline variant; do
  PYTHONPATH="$pkg/$role/source" python -B -m pytest "$pkg/tests" -q -p no:cacheprovider
  python "$pkg/$role/source/tools.py" generate "$pkg/$role/best.pt" --prompt "The purpose of a library is" --tokens 40 --seed 0 --device cpu
done
```

### Reproduce the comparison

Follow the [course data instructions](assignment1/assignment.md#setup) for the pinned FineWeb download. The split assigns whole documents with seed 0 and reserves 1% for validation. Both runs reuse the tokenizer from the baseline package. Use fresh output directories.

```bash
python assignment1/code/tools.py split-data --input data/raw/training-data.txt --out data/a1/splits --val-fraction 0.01 --seed 0
python assignment1/code/tools.py prepare --input data/a1/splits/train.txt --val-input data/a1/splits/val.txt --out data/a1/final --tokenizer "$pkg/baseline/tokenizer.json"
```

To fit the tokenizer from scratch, follow [the original BPE training command](assignment1/assignment.md#1-train-the-tokenizer-and-prepare-laptop-data). For the two full runs, use an allocated CUDA GPU and the same Bash session as above. The [baseline configuration](assignment1/configs/final.json) specifies eight heads. The second command selects sixteen and uses the wider projections in the variant source.

```bash
options=(--config assignment1/configs/final.json --data data/a1/final --device cuda --precision float32 --threads 4)
python "$pkg/baseline/source/train.py" "${options[@]}" --out runs/new-baseline
python "$pkg/variant/source/train.py" "${options[@]}" --heads 16 --out runs/new-wide
python assignment1/code/tools.py plot-runs runs/new-baseline runs/new-wide --out runs/comparison.png
```

[Course requirements](assignment1/assignment.md#deliverables) · [CPU update demonstration](assignment1/abgabe.md) · [Original baseline notes](assignment1/results/2026-12-13_A1-Pretraining_Report_Baseline.md)

## Supplementary experiments

These experiments provide context for the official attention comparison. The reports below are separate from the two-page submission.

| Question | Report | Observation on the course split |
| --- | --- | --- |
| Does the gate activation matter? | [SwiGLU vs. GeGLU](assignment1/results/2026-12-13_A1-Pretraining_Report_SwiGLU-GeGLU.pdf) · [Markdown](assignment1/results/2026-12-13_A1-Pretraining_Report_SwiGLU-GeGLU.md) | SiLU finished 0.005665 BPB below GELU. |
| When does the learning rate schedule matter? | [Cosine vs. WSD](assignment1/results/2026-12-13_A1-Pretraining_Report_Cosine-WSD.pdf) · [Markdown](assignment1/results/2026-12-13_A1-Pretraining_Report_Cosine-WSD.md) | WSD closed the gap during decay and finished at 1.341879 BPB. The GPUs differed. |
| How does tokenization affect the comparison? | [Course BPE vs. Mixed-8K](assignment1/results/2026-12-13_A1-Pretraining_Report_BPE4K-Mixed8K.pdf) · [Markdown](assignment1/results/2026-12-13_A1-Pretraining_Report_BPE4K-Mixed8K.md) | Mixed-8K increased loss per token but reduced BPB to 1.325964 on the same validation text. |
| Which configuration achieved the lowest BPB? | [Scaling to 3B training tokens](assignment1/results/2026-12-13_A1-Pretraining_Report_Scaling-3B.pdf) · [Markdown](assignment1/results/2026-12-13_A1-Pretraining_Report_Scaling-3B.md) | SlayGPT achieved **1.152737 BPB**. Model size, data, tokenizer, schedule and training budget changed together. |

[Validation measurements (CSV)](assignment1/results/validation-metrics.csv) include the six 500M runs and the final SlayGPT job from step 60,000 onwards. The SlayGPT report gives the earlier job endpoints. The CSV contains metrics only. Use `val_bpb` to compare models with different tokenizers on the same validation text.

The [experiment log](assignment1/experiments.md) also covers FineWeb-Edu, data mixing, untied weights, pilot runs and sources. The [figure scripts](assignment1/results/) use the original local run directories. Checkpoints and raw data are excluded from Git.

<details>
<summary>Optional local reproduction of the activation and WSD runs</summary>

[prepare.py](assignment1/reproduce/prepare.py) copies the packaged baseline code into separate directories and applies the archived [wide attention model](assignment1/reproduce/wide_model.py) and [WSD trainer](assignment1/reproduce/wsd_infrastructure.py) to their respective copies. Use the same Bash variables and prepared data as above.

```bash
python assignment1/reproduce/prepare.py "$pkg/baseline/source" runs/repro
python -m pytest runs/repro/cosine/tests -q
python -m pytest runs/repro/wide/tests -q
python -m pytest runs/repro/wsd/tests -q
python runs/repro/cosine/code/train.py "${options[@]}" --activation gelu --out runs/new-gelu
python runs/repro/wsd/code/train.py "${options[@]}" --lr-schedule wsd --out runs/new-wsd
```

</details>
