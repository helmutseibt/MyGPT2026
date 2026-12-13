"""Export W&B run configuration and metric history without changing visibility."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re

import wandb

ENTITY = "helseibt-university-of-graz"
PROJECT = "mygpt2026"
OUTPUT = Path("wandb-export")


def safe_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "unnamed-run"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    api = wandb.Api()
    project = api.project(name=PROJECT, entity=ENTITY)
    if project is None:
        raise SystemExit(f"Cannot access {ENTITY}/{PROJECT}. Check W&B login and project name.")

    runs = list(api.runs(f"{ENTITY}/{PROJECT}"))
    print(f"Found {len(runs)} runs in {ENTITY}/{PROJECT}")
    index = []

    for run in runs:
        stem = safe_stem(f"{run.name}-{run.id}")
        rows = list(run.scan_history())
        columns = sorted({key for row in rows for key in row})
        history_file = OUTPUT / f"{stem}-history.csv"
        with history_file.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

        config = {key: value for key, value in run.config.items() if not key.startswith("_")}
        summary = {key: value for key, value in run.summary.items() if not key.startswith("_")}
        record = {
            "name": run.name,
            "id": run.id,
            "url": run.url,
            "state": run.state,
            "created_at": run.created_at,
            "notes": run.notes,
            "tags": list(run.tags or []),
            "config": config,
            "summary": summary,
            "history_rows": len(rows),
            "history_csv": history_file.name,
            "files": [file.name for file in run.files()],
        }
        (OUTPUT / f"{stem}-run.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        index.append({key: record[key] for key in ("name", "id", "url", "state", "history_rows", "history_csv")})
        print(f"Exported {run.name} ({run.id}), {len(rows)} history rows")

    (OUTPUT / "index.json").write_text(
        json.dumps({"entity": ENTITY, "project": PROJECT, "runs": index}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Export complete: {OUTPUT.resolve()}")
    print("Inspect and redact private paths, notes, URLs and file names before committing or sharing.")


if __name__ == "__main__":
    main()
