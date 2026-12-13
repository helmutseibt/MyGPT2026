"""Prepare disjoint FineWeb pools with the frozen GSC1 mixed tokenizer."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from helpers.data import DEFAULT_MAX_DOCUMENT_BYTES, iter_documents, sha256, staged_output, write_tokens
from helpers.tokenizer import Tokenizer
from prepare_fineweb_edu import REVISION

SOURCES = {
    "edu": ("HuggingFaceFW/fineweb-edu", REVISION, 450_000_000),
    "general": ("HuggingFaceFW/fineweb", "9bb295ddab0e05d785b879661af7260fed5140fc", 1_500_000_000),
}


def rows(repo, revision, edu):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    fs = HfFileSystem(token=False)
    paths = sorted(p for p in HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
                   if p.startswith("sample/10BT/") and p.endswith(".parquet"))
    for path in paths:
        print(path, flush=True)
        with fs.open(f"datasets/{repo}@{revision}/{path}", "rb") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(
                    batch_size=256, columns=["text", "int_score"] if edu else ["text"]):
                for row in batch.to_pylist():
                    if not edu or row["int_score"] >= 3:
                        yield row["text"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    tokpath = args.tokenizer_dir / "tokenizer.json"
    tok = Tokenizer.from_file(tokpath)
    assert tok.get_vocab_size() == 8192
    valpath = args.data_root / "splits/val.txt"
    base = json.loads((args.data_root / "final/meta.json").read_text())
    if sha256(valpath) != base["val_source"]["sha256"]:
        raise ValueError("Unexpected validation split")
    val = list(dict.fromkeys(iter_documents(valpath, separator=base["separator"])))
    seen = {hashlib.sha256(d.encode()).digest() for d in val}
    for line in (args.tokenizer_dir / "edu-eval.jsonl").read_text(encoding="utf-8").splitlines():
        seen.add(hashlib.sha256(json.loads(line).encode()).digest())
    with staged_output(args.out) as (stage, _):
        for label, (repo, rev, target) in SOURCES.items():
            folder = stage / label
            folder.mkdir()
            shutil.copyfile(tokpath, folder / "tokenizer.json")
            valid = write_tokens(folder / "val.bin", val, tok)
            tokens, docs, nbytes = 1, 0, 0
            with (folder / "train.bin").open("wb") as stream:
                stream.write(np.asarray([tok.eot_id], dtype="<u4").tobytes())
                for doc in rows(repo, rev, label == "edu"):
                    raw = doc.encode()
                    if not raw or len(raw) > DEFAULT_MAX_DOCUMENT_BYTES or base["separator"] in doc:
                        continue
                    digest = hashlib.sha256(raw).digest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    ids = tok.encode(doc).ids + [tok.eot_id]
                    stream.write(np.asarray(ids, dtype="<u4").tobytes())
                    tokens += len(ids)
                    nbytes += len(raw)
                    docs += 1
                    if tokens >= target:
                        break
            if tokens < target:
                raise ValueError(f"{label} supplied only {tokens} tokens")
            meta = dict(dtype="<u4", vocab_size=8192, eot_id=tok.eot_id, val=valid,
                        train=dict(tokens=tokens, documents=docs, bytes=nbytes),
                        source=dict(repo=repo, revision=rev, subset="sample/10BT"),
                        files={p.name: sha256(p) for p in folder.iterdir()})
            (folder / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
