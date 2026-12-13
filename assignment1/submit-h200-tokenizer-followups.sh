#!/bin/bash
# Run from the course project root on GSC1.
set -euo pipefail
root=$PWD
mixed="$root/data/a1/baseline-mixed8k-500m-h200.34m4s1"
pure="$root/data/a1/bpe8192-fineweb-control.json"
splits="$root/data/a1/splits"

printf '%s  %s\n' \
  79d48141ae9ed8a5c3a5533d2b52d39ace47c84c7734c7dc6c67771e1d074d5c "$mixed/meta.json" \
  a4db6960dc405a5937ba57e55b2239cbc4545365dbf945d313c098b87478d1e6 "$pure" \
  3493823b2a99c58af3f4317010673ec1f70f856a7edd6f92224ad76c02759464 "$splits/train.txt" \
  a65fe20afee464d9781d77ad493f690afacf0976d5a957f3d58b7e4634ffe5fa "$splits/val.txt" | sha256sum -c -
test -x "$root/.venv/bin/python"
test -s a1-heads16x64-500m.tar.gz
test -s a1-h200-baseline-ablation.tar.gz
mkdir -p job-snapshots runs
export WANDB_ENTITY=helseibt-university-of-graz
h200=(--parsable --account=idea_stud --partition=idea_stud --nodelist=IT010155
      --gres=gpu:h200.140gb:1 --mem=32G --time=06:00:00)

snapshot() {
  local snap
  snap=$(mktemp -d "$root/job-snapshots/$1.XXXXXX")
  tar -xzf "$root/$2" -C "$snap"
  ln -s "$root/.venv" "$snap/.venv"
  mkdir "$snap/logs"
  printf '%s\n' "$snap"
}

snap=$(snapshot heads16x64-mixed8k-500m-h200 a1-heads16x64-500m.tar.gz)
(
  cd "$snap"
  name=${snap##*/}
  job=$(sbatch "${h200[@]}" --job-name=heads16x64-mixed8k-500m \
    assignment1/train.sbatch "$mixed" "$root/runs/$name" \
    --precision float32 --wandb-project mygpt2026 --wandb-name "$name")
  printf '16x64 Mixed-8K: %s | %s\n' "${job%%;*}" "$root/runs/$name"
)

snap=$(snapshot baseline-fineweb8k-500m-h200 a1-h200-baseline-ablation.tar.gz)
(
  cd "$snap"
  name=${snap##*/}
  data="$root/data/a1/$name"
  prep=$(sbatch --parsable --account=idea_stud --partition=hpc --job-name=fineweb8k-prep \
    --cpus-per-task=4 --mem=16G --time=04:00:00 --output='logs/%x-%j.out' --error='logs/%x-%j.err' \
    --wrap="RAYON_NUM_THREADS=4 .venv/bin/python assignment1/code/tools.py prepare --input '$splits/train.txt' --val-input '$splits/val.txt' --tokenizer '$pure' --out '$data'")
  prep=${prep%%;*}
  printf 'FineWeb-8K preparation: %s | %s\n' "$prep" "$data"
  job=$(sbatch "${h200[@]}" --dependency="afterok:$prep" --kill-on-invalid-dep=yes \
    --job-name=baseline-fineweb8k-500m assignment1/train.sbatch "$data" "$root/runs/$name" \
    --precision float32 --lr-schedule cosine --wandb-project mygpt2026 --wandb-name "$name")
  printf '8x64 FineWeb-8K: %s | %s\n' "${job%%;*}" "$root/runs/$name"
)
