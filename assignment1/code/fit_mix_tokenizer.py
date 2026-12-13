"""Fit an 8k BPE on an 80/20 byte sample from two existing course-format pools."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from helpers.data import sha256, staged_output
from helpers.tokenizer import Tokenizer


def sample(pool, source, tokenizer, budget, forbidden, rng):
    ids = np.memmap(pool / source, dtype="<u4", mode="r")
    # Locate document boundaries in chunks to keep memory independent of pool size.
    ends = np.concatenate([np.flatnonzero(ids[i:i + 2**20] == tokenizer.eot_id) + i
                           for i in range(0, len(ids), 2**20)])
    if len(ends) < 2 or ends[0] != 0 or ends[-1] != len(ids) - 1:
        raise ValueError(f"Invalid document boundaries in {pool / source}")
    docs, used = [], 0
    for index in rng.permutation(len(ends) - 1):
        pieces = ids[ends[index] + 1:ends[index + 1]]
        raw = b"".join(tokenizer.vocabulary[i] for i in pieces)
        digest = hashlib.sha256(raw).digest()
        if digest in forbidden or not raw or len(raw) > budget - used:
            continue
        forbidden.add(digest)
        docs.append(raw.decode("utf-8"))
        used += len(raw)
        if used >= budget * 0.999:
            break
    if used < budget * 0.99:
        raise ValueError(f"Not enough eligible text in {pool / source}: {used}/{budget} bytes")
    return docs, used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--general", type=Path, default=Path("data/a1/final"))
    parser.add_argument("--edu", type=Path, default=Path("data/a1/fineweb-edu"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--general-only", action="store_true",
                        help="Fit on general training documents only; retain both evaluation samples")
    parser.add_argument("--fit-bytes", type=int, default=32 * 2**20)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    meta = []
    for pool in (args.general, args.edu):
        m = json.loads((pool / "meta.json").read_text(encoding="utf-8"))
        if m["dtype"] != "<u4":
            raise ValueError("Expected uint32 token files")
        for name in ("tokenizer.json", "train.bin", "val.bin"):
            if sha256(pool / name) != m["files"][name]:
                raise ValueError(f"Checksum mismatch: {pool / name}")
        meta.append(m)
    for name in ("tokenizer.json", "val.bin"):
        if meta[0]["files"][name] != meta[1]["files"][name]:
            raise ValueError(f"Pools differ in {name}")
    old = Tokenizer.from_file(args.general / "tokenizer.json")
    seen = set()
    with staged_output(args.out) as (stage, _):
        holdouts = {}
        for label, pool, source in (("general", args.general, "val.bin"),
                                    ("edu", args.edu, "train.bin")):
            holdouts[label], _ = sample(pool, source, old, 2**20, seen, rng)
        general_budget = args.fit_bytes if args.general_only else args.fit_bytes * 4 // 5
        general, gbytes = sample(args.general, "train.bin", old, general_budget, seen, rng)
        edu, ebytes = [], 0
        if not args.general_only:
            edu, ebytes = sample(args.edu, "train.bin", old, args.fit_bytes // 5, seen, rng)
        # Python uses underscores for digit grouping in integer literals.
        vocab_size = 8_192
        new = Tokenizer.train(general + edu, vocab_size)
        if new.get_vocab_size() != vocab_size:
            raise ValueError(f"Fitting sample too small for {vocab_size} entries")
        new.save(stage / "tokenizer.json")
        report = {"seed": 0, "source_meta_sha256": [sha256(p / "meta.json") for p in (args.general, args.edu)],
                  "fit_bytes": {"general": gbytes, "edu": ebytes}, "evaluation": {}}
        for label, docs in holdouts.items():
            nbytes = sum(len(doc.encode("utf-8")) for doc in docs)
            report["evaluation"][label] = {"bytes": nbytes, "documents": len(docs),
                "tokens_excluding_eot": {str(tok.get_vocab_size()): sum(len(tok.encode(d).ids) for d in docs)
                                         for tok in (old, new)}}
            (stage / f"{label}-eval.jsonl").write_text(
                "".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs), encoding="utf-8")
        output = json.dumps(report, indent=2)
        (stage / "comparison.json").write_text(output + "\n", encoding="utf-8")
        print(output)


if __name__ == "__main__":
    main()
