"""Score a geography-only predictor fitted to the training manifest."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scoring import format_answer, great_circle_km, load_manifest, score_answer, score_report, verify_manifest_digest


def fit_prior(train):
    counts = Counter(row["country"] for row in train)
    country = min(counts, key=lambda code: (-counts[code], code))
    coords = sorted((r["latitude"], r["longitude"]) for r in train if r["country"] == country)
    medoid = min(coords, key=lambda point: sum(great_circle_km(*point, *other) for other in coords))
    return format_answer(country, *medoid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train_path = args.data_root / "train.jsonl"
    eval_path = args.data_root / f"{args.split}.jsonl"
    train_hash = verify_manifest_digest(train_path)
    split_hash = verify_manifest_digest(eval_path)
    answer = fit_prior(load_manifest(train_path))
    scenes = load_manifest(eval_path)
    result = score_report(scenes, [score_answer(scene, answer) for scene in scenes])
    result.update(train_sha256=train_hash, split_sha256=split_hash, prediction=json.loads(answer))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
