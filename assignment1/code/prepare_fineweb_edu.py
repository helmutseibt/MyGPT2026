"""Build a token-capped FineWeb-Edu training split with a shared or newly fitted BPE."""
import argparse
from contextlib import closing
import hashlib
from itertools import chain
import json
from pathlib import Path
import shutil

import numpy as np

from helpers.data import DEFAULT_MAX_DOCUMENT_BYTES, iter_documents, sha256, staged_output, write_tokens
from helpers.tokenizer import Tokenizer


DATASET = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
DEFAULT_SAMPLE = "10BT"


def stream_rows(revision, sample=DEFAULT_SAMPLE):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    fs = HfFileSystem(token=False)
    prefix = f"sample/{sample}/"
    paths = sorted(path for path in HfApi().list_repo_files(
        DATASET, repo_type="dataset", revision=revision, token=False
    ) if path.startswith(prefix) and path.endswith(".parquet"))
    if not paths:
        raise ValueError(f"No {prefix} Parquet shards at revision {revision}")
    for path in paths:
        print(f"Reading {path}", flush=True)
        uri = f"datasets/{DATASET}@{revision}/{path}"
        with fs.open(uri, "rb", block_size=4 * 1024 * 1024) as stream:
            parquet = pq.ParquetFile(stream)
            for batch in parquet.iter_batches(batch_size=256, columns=["text", "int_score"]):
                yield from batch.to_pylist()


def eligible_documents(rows, validation_hashes, min_score, rejected):
    seen = set()
    for row in rows:
        text, score = row["text"], row["int_score"]
        if score is None or score < min_score or not text or not text.strip():
            continue
        raw = text.encode("utf-8")
        if len(raw) > DEFAULT_MAX_DOCUMENT_BYTES:
            continue
        digest = hashlib.sha256(raw).digest()
        if digest in validation_hashes:
            rejected["overlap"] += 1
            continue
        if digest in seen:
            rejected["duplicates"] += 1
            continue
        seen.add(digest)
        yield text, len(raw)


def fit_tokenizer(documents, vocab_size, fit_bytes):
    # Replay the fitting sample and the first document beyond its byte cap.
    sample, pending, total = [], (), 0
    for text, size in documents:
        if total + size > fit_bytes:
            pending = ((text, size),)
            break
        sample.append((text, size))
        total += size
    if not sample:
        raise ValueError("No complete training document fits the tokenizer fitting byte cap")
    tokenizer = Tokenizer.train((text for text, _ in sample), vocab_size)
    if tokenizer.get_vocab_size() != vocab_size:
        raise ValueError("Fitting sample too small for the requested vocabulary")
    fitting = {"selection": "first_eligible_training_documents",
               "documents": len(sample), "bytes": total, "max_bytes": fit_bytes}
    return tokenizer, chain(sample, pending, documents), fitting


def prepare(rows, baseline, validation, out, max_tokens, min_score, revision,
            vocab_size=None, fit_bytes=32 * 1024 * 1024, sample=DEFAULT_SAMPLE):
    meta = json.loads((baseline / "meta.json").read_text(encoding="utf-8"))
    if meta["dtype"] != "<u4":
        raise ValueError("Expected the course's uint32 token format")
    if sha256(validation) != meta["val_source"]["sha256"]:
        raise ValueError("Validation text differs from the baseline split")
    for name in ("tokenizer.json", "val.bin"):
        if sha256(baseline / name) != meta["files"][name]:
            raise ValueError(f"Baseline checksum mismatch for {name}")

    tokenizer = Tokenizer.from_file(baseline / "tokenizer.json")
    if tokenizer.get_vocab_size() != meta["vocab_size"] or tokenizer.eot_id != meta["eot_id"]:
        raise ValueError("Baseline tokenizer and metadata disagree")
    validation_hashes = {
        hashlib.sha256(text.encode("utf-8")).digest()
        for text in iter_documents(validation, separator=meta["separator"])
    }
    rejected = {"overlap": 0, "duplicates": 0}
    documents = eligible_documents(rows, validation_hashes, min_score, rejected)
    tokens, document_count, text_bytes = 1, 0, 0
    next_progress = 100_000_000
    with staged_output(out) as (stage, _):
        if vocab_size is not None:
            tokenizer, documents, fitting = fit_tokenizer(documents, vocab_size, fit_bytes)
            tokenizer.save(stage / "tokenizer.json")
            # Keep validation documents and order, and encode under the new vocabulary.
            validation_docs = dict.fromkeys(iter_documents(validation, separator=meta["separator"]))
            meta["val"] = write_tokens(stage / "val.bin", validation_docs, tokenizer)
            meta["tokenizer_training"] = fitting
        else:
            for name in ("tokenizer.json", "val.bin"):
                shutil.copyfile(baseline / name, stage / name)

        with (stage / "train.bin").open("wb") as stream:
            stream.write(np.asarray([tokenizer.eot_id], dtype="<u4").tobytes())
            for text, size in documents:
                ids = tokenizer.encode(text).ids
                ids.append(tokenizer.eot_id)
                if tokens + len(ids) > max_tokens:
                    break
                stream.write(np.asarray(ids, dtype="<u4").tobytes())
                document_count += 1
                tokens += len(ids)
                text_bytes += size
                if tokens >= next_progress:
                    print(f"Packed {tokens:,} / {max_tokens:,} training tokens", flush=True)
                    next_progress += 100_000_000
                if tokens == max_tokens:
                    break
        if not document_count:
            raise ValueError("No complete training document fits the token cap")
        meta["source"] = {
            "repo_id": DATASET, "revision": revision, "path_prefix": f"sample/{sample}/",
            "min_int_score": min_score, "max_tokens": max_tokens,
            "selection": "whole documents in sorted shard and original row order",
        }
        meta["split_method"] = "fineweb_edu_excluding_exact_baseline_validation_matches"
        meta["document_format"] = "parquet"
        meta["duplicates_removed"]["train"] = rejected["duplicates"]
        meta["validation_overlaps_removed"] = rejected["overlap"]
        meta["vocab_size"] = tokenizer.get_vocab_size()
        meta["eot_id"] = tokenizer.eot_id
        meta["train"] = {"documents": document_count, "tokens": tokens, "bytes": text_bytes}
        meta["files"] = {name: sha256(stage / name) for name in meta["files"]}
        (stage / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta["train"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-data", type=Path, default=Path("data/a1/final"))
    parser.add_argument("--validation-text", type=Path, default=Path("data/a1/splits/val.txt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--min-score", type=int, choices=(3, 4, 5), default=3)
    parser.add_argument("--vocab-size", type=int, help="fit a new BPE on eligible training text")
    parser.add_argument("--fit-bytes", type=int, default=32 * 1024 * 1024,
                        help="raw UTF-8 byte budget for fitting a new BPE")
    parser.add_argument("--sample", choices=("10BT", "100BT"), default=DEFAULT_SAMPLE)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    if args.max_tokens < 2:
        parser.error("--max-tokens must be at least 2")
    if args.vocab_size is not None and (args.vocab_size < 257 or args.fit_bytes < 1):
        parser.error("A new tokenizer needs at least 257 vocabulary entries and a positive fitting cap")
    with closing(stream_rows(args.revision, args.sample)) as rows:
        result = prepare(rows, args.baseline_data, args.validation_text, args.out,
                         args.max_tokens, args.min_score, args.revision,
                         args.vocab_size, args.fit_bytes, args.sample)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
