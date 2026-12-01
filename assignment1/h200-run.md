# Large H200 training run

The proposed run trains a 91,245,312-parameter GPT from scratch on one H200.
It uses 12 layers, width 768, 12 heads, context 512, SiLU, an 8,192-entry
BPE vocabulary and BF16 autocast. At batch size 64 the full configuration
processes 2,000,027,648 training tokens in 61,036 updates.

## Copy the files and check access

From your local PowerShell project directory, with the same `$gsc` project path
used to copy the baseline:

```powershell
scp assignment1/code/model.py assignment1/code/prepare_fineweb_edu.py "$gsc/assignment1/code/"
scp assignment1/configs/h200-large.json "$gsc/assignment1/configs/"
scp -r data/a1/fineweb-edu-100bt-h200-smoke "$gsc/data/a1/"
```

Run the remaining commands from the GSC1 project directory. Put the H200
options in a Bash array so the pilot and full job request the same GPU.

```bash
mkdir -p logs
h200=(--account=idea_stud --partition=idea_stud --nodelist=IT010155 --gres=gpu:h200.140gb:1)
data_dir=data/a1/fineweb-edu-score4-v8192-3b
pilot_data=data/a1/fineweb-edu-100bt-h200-smoke
config=(--config assignment1/configs/h200-large.json --precision bfloat16)
sbatch --test-only "${h200[@]}" --time=00:20:00 \
  assignment1/train.sbatch "$pilot_data" runs/a1-h200-large-pilot \
  "${config[@]}" --steps 250 --warmup 50 --eval-every 250
```

## Prepare the dataset

The builder targets a 3B-token pool from FineWeb-Edu documents scored 4 or 5.
It fits BPE on eligible training text and re-encodes the original validation
documents. The training binary needs about 12 GB of scratch space. Use the
course environment with PyArrow, `data/a1/final` and `data/a1/splits/val.txt`.
[FineWeb-Edu dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

```bash
DATA_JOB=$(sbatch --parsable --account=idea_stud --partition=hpc --cpus-per-task=4 \
  --mem=12G --time=02:00:00 --job-name=llm-prepare-edu-large --output='logs/%x-%j.out' \
  --wrap='RAYON_NUM_THREADS=4 .venv/bin/python assignment1/code/prepare_fineweb_edu.py --sample 100BT --out data/a1/fineweb-edu-score4-v8192-3b --max-tokens 3000000000 --min-score 4 --vocab-size 8192')
DATA_JOB=${DATA_JOB%%;*}
echo "$DATA_JOB"
tail -F "logs/llm-prepare-edu-large-$DATA_JOB.out"
```

After the job completes, check the exact pool size and vocabulary in
`data/a1/fineweb-edu-score4-v8192-3b/meta.json`. The trainer reads the vocabulary
size from that file.

## Measure throughput on the H200

The uploaded pilot data has the same 8,192 vocabulary size and validation
documents as the proposed full run. It lets you measure throughput while the
3B-token dataset is being prepared. The pilot has a smaller training pool and
uses the tokenizer fitted during the smoke test. Use its timings for sizing.

```bash
PILOT_JOB=$(WANDB_ENTITY=helseibt-university-of-graz sbatch --parsable \
  "${h200[@]}" --time=00:20:00 \
  assignment1/train.sbatch "$pilot_data" runs/a1-h200-large-pilot \
  "${config[@]}" --steps 250 --warmup 50 --eval-every 250 \
  --wandb-project mygpt2026 --wandb-name a1-h200-large-pilot)
PILOT_JOB=${PILOT_JOB%%;*}
echo "$PILOT_JOB"
tail -F "logs/llm-student-$PILOT_JOB.out" "logs/llm-student-$PILOT_JOB.err"
```

Estimate runtime from the recorded per-step and validation times:

```bash
.venv/bin/python - <<'PY'
import json
import math
from pathlib import Path

path = Path("runs/a1-h200-large-pilot/metrics.jsonl")
rows = {r["step"]: r for line in path.read_text().splitlines() if (r := json.loads(line))}
update = (rows[249]["seconds"] - rows[50]["seconds"]) / 199
validation = max(0.0, rows[250]["seconds"] - rows[249]["seconds"] - update)
print(f"Training throughput: {32768 / update:,.0f} tokens/s")
for steps in (30518, 61036, 91553):
    estimate = rows[0]["seconds"] + steps * update + math.ceil(steps / 2000) * validation
    print(f"{steps:,} steps ({steps * 32768:,} tokens): {estimate / 3600:.2f} h before margin")
PY
```

Allow time for data checks, checkpoint writes and slower periods. Six hours
gives a theoretical floor of 92,594 tokens/s for the 2B target. Aim above
105,000 tokens/s and check the estimate including validation. Check the full
allocation with `sbatch --test-only` and `scontrol show partition idea_stud`.
[Slurm time limits and scheduling checks](https://slurm.schedmd.com/sbatch.html)

## Submit the full run

This example requests six hours for the 2B configuration. Set the wall time
to a value the pilot and allocation support. If needed, `--steps 30518` sets
a 1B-token schedule. With extra time, `--steps 91553` sets a 3B-token schedule.
Choose before starting because learning-rate decay depends on total steps.

```bash
H200_JOB=$(WANDB_ENTITY=helseibt-university-of-graz sbatch --parsable \
  "${h200[@]}" --time=06:00:00 \
  assignment1/train.sbatch "$data_dir" runs/a1-h200-large "${config[@]}" \
  --wandb-project mygpt2026 --wandb-name a1-h200-large)
H200_JOB=${H200_JOB%%;*}
echo "$H200_JOB"
squeue --start -j "$H200_JOB"
```

Use a fresh output directory. The trainer saves `best.pt` and `last.pt` for
evaluation, and exact restart would require optimizer and sampling state.
Evaluate both models on the same validation text in FP32 and compare bits per
byte. The course baseline and architecture variant use their required settings.
