#!/bin/bash
# Run from the extracted experiment snapshot.
set -euo pipefail
root=$(realpath "${1:?project root}")
tag=$(basename "$PWD")
original="$root/data/a1/final"
splits="$root/data/a1/splits"
tokenizer="$root/data/a1/bpe8k-80-20.iczIFt/tokenizer.json"
mixed="$root/data/a1/$tag-mixed8k"

test -x "$root/.venv/bin/python"
test -s "$tokenizer"
printf '%s  %s\n' \
  6a04fb16bd1fe5e49bc71d3fffb4c68f298051e4130bbe945daddf3dcf6200c5 "$original/meta.json" \
  3493823b2a99c58af3f4317010673ec1f70f856a7edd6f92224ad76c02759464 "$splits/train.txt" \
  a65fe20afee464d9781d77ad493f690afacf0976d5a957f3d58b7e4634ffe5fa "$splits/val.txt" | sha256sum -c -
mkdir -p logs "$root/runs"
ln -s "$root/.venv" .venv
export WANDB_ENTITY=helseibt-university-of-graz

h200=(--parsable --account=idea_stud --partition=idea_stud --nodelist=IT010155
      --gres=gpu:h200.140gb:1 --mem=32G --time=06:00:00)
wsd=$(sbatch "${h200[@]}" --job-name=baseline-wsd-500m \
  assignment1/train.sbatch "$original" "$root/runs/$tag-wsd" \
  --lr-schedule wsd --wandb-project mygpt2026 --wandb-name baseline-wsd-fineweb-500m-h200)
echo "WSD: ${wsd%%;*} | $root/runs/$tag-wsd"

prep=$(sbatch --parsable --account=idea_stud --partition=hpc --job-name=baseline-mixed8k-prep \
  --cpus-per-task=4 --mem=16G --time=04:00:00 --output='logs/%x-%j.out' --error='logs/%x-%j.err' \
  --wrap="RAYON_NUM_THREADS=4 .venv/bin/python assignment1/code/tools.py prepare --input '$splits/train.txt' --val-input '$splits/val.txt' --tokenizer '$tokenizer' --out '$mixed'")
prep=${prep%%;*}
echo "Mixed-BPE preparation: $prep | $mixed"

mix=$(sbatch "${h200[@]}" --dependency="afterok:$prep" --kill-on-invalid-dep=yes --job-name=baseline-mixed8k-500m \
  assignment1/train.sbatch "$mixed" "$root/runs/$tag-mixed8k" \
  --wandb-project mygpt2026 --wandb-name baseline-mixed8k-fineweb-500m-h200)
echo "Mixed-BPE training: ${mix%%;*} | $root/runs/$tag-mixed8k"
