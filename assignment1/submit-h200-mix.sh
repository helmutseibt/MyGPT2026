#!/bin/bash
# Run from an extracted recipe snapshot, with the project root as argument.
set -euo pipefail
root=$(realpath "${1:?project root}")
snap=$PWD
tag=$(basename "$snap")
pools="$root/data/a1/$tag"
tokenizer="$root/data/a1/bpe8k-80-20.iczIFt"
for f in tokenizer.json edu-eval.jsonl comparison.json; do test -s "$tokenizer/$f"; done
test -s "$root/data/a1/splits/val.txt"
mkdir -p logs "$root/runs"
ln -s "$root/.venv" .venv
export PATH="$HOME/.local/bin:$PATH"
export WANDB_ENTITY=helseibt-university-of-graz
job=$(sbatch --parsable --account=idea_stud --partition=hpc --job-name=mix3b-prep \
  --time=06:00:00 --cpus-per-task=4 --mem=16G --output='logs/%x-%j.out' --error='logs/%x-%j.err' \
  --wrap="RAYON_NUM_THREADS=4 .venv/bin/python assignment1/code/prepare_h200_mix.py --data-root '$root/data/a1' --tokenizer-dir '$tokenizer' --out '$pools'")
dep=${job%%;*}
echo "Preparation: $dep"
resume=()
for end in 30000 60000 91553; do
  run="$root/runs/$tag-step$end"
  job=$(sbatch --parsable --dependency="afterok:$dep" --kill-on-invalid-dep=yes \
  --account=idea_stud --partition=idea_stud --nodelist=IT010155 \
  --gres=gpu:h200.140gb:1 --time=06:00:00 --mem=32G --job-name="mix3b-$end" \
  assignment1/train.sbatch "$pools/general" "$run" --precision bfloat16 \
  --edu-data "$pools/edu" --wsd-mix --stop-at "$end" "${resume[@]}" \
  --wandb-project mygpt2026 --wandb-name "$tag-step$end")
  dep=${job%%;*}
  echo "Through step $end: $dep | $run"
  resume=(--resume-from "$run/training-state.pt")
done
