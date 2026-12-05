# Assignment 1 baseline on GSC1

The 29 November 2026 run reached all 30,518 updates. Its validation bits per byte (BPB) fell at every logged evaluation, from 3.47888 at initialization to **1.34574** at the final checkpoint. The drop is 61.3%. The final validation loss was 3.25614 nats per token. The result establishes a baseline for the course validation split. The leaderboard uses a separate held-out set.

| Metric | Baseline |
| --- | ---: |
| Vocabulary size from the matching local data metadata | 4,096 |
| Parameters | 27,795,968 |
| Training tokens processed | 500,006,912 |
| Training tokens per parameter | 17.99 |
| Best validation BPB | 1.34574 at step 30,518 |
| Trainer elapsed through final evaluation | 4 h 31 min 13 s |
| Effective throughput over that interval | 30,727 training tokens/s |
| Device and precision | RTX 2080 Ti, FP32 |

Use Slurm's elapsed time for full job wall time. The trainer timer starts after setup and ends at the recorded final evaluation before the last checkpoint write.

![Validation BPB and training and validation loss against training tokens](a1-baseline-curves.png)

The chart uses the 32 evaluation records printed in the submitted Slurm stdout. Each orange point represents a single training batch at the corresponding evaluation step. The largest gradient norm in those records was 0.788, below the clipping threshold of 1.0 at the sampled steps. The full metrics file is needed to count clipping across all updates.

## Files for the paper

The job's output directory is the second argument passed to `assignment1/train.sbatch`. Copy the whole directory off GSC1 scratch. `best.pt` is the checkpoint to retain for evaluation. This run's best and last checkpoints are expected to contain the same weights because the final evaluation was best, and the trainer prints that row after saving both files.

| Source | What to use |
| --- | --- |
| `best.pt`, `last.pt`, `tokenizer.json` | Model weights and matching tokenizer |
| `run.json`, `data-meta.json`, `environment.txt`, `source/` | Configuration, checksums, environment and exact source |
| `metrics.jsonl` | Per-update training loss and norms, plus all validation records |
| `data/a1/splits/split.json` | Validation fraction, seed and document counts |
| Slurm stdout, stderr and `sacct` | Job record, status, exit code and elapsed wall time |

The local final dataset has 535,601 training documents, 5,440 validation documents and a configured validation fraction of 0.01 with seed 0. Its validation metadata agrees with stdout on byte count and on token count after excluding the initial context token. Confirm the remote split and vocabulary against the archived metadata before citing these values. A 1% reservation preserves most documents for training. In this split it still provides about 4.5 million scored validation tokens and keeps each evaluation affordable.

Once the variant finishes, the supplied plotter reads the complete logs.

```bash
python assignment1/code/tools.py plot-runs runs/a1-baseline runs/a1-variant --out comparison.png
```

In the paper, describe the variant hypothesis, compare best validation BPB on the same split, and report both job runtimes. Codex extracted the baseline metrics and plotted the supplied Slurm output. [Assignment report requirements](../assignment.md#files-and-report)
