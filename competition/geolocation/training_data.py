"""Build Halo's raw VLM train and validation splits from the frozen OSV5M subset."""

import argparse
import hashlib
import json
from pathlib import Path

from datasets import Dataset, DatasetDict
from scoring import PROMPT, format_answer, load_manifest, verify_manifest_digest


def sft_rows(root, rows):
    result = []
    for row in rows:
        relative = Path(row["image"])
        if relative != Path("images") / f"{row['id']}.jpg" or len(relative.parts) != 2:
            raise ValueError(f"Expected an opaque image path for {row['id']}")
        path = (root / relative).resolve()
        if path.parent != root / "images" or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Image path or contents differ from the manifest for {row['id']}")
        result.append(
            {
                "images": [str(path)],
                "prompt": [
                    {"role": "user", "content": PROMPT},
                    {"role": "assistant", "content": format_answer(row["country"], row["latitude"], row["longitude"])},
                ],
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, required=True)
    parser.add_argument("--dev-limit", type=int)
    args = parser.parse_args()
    if args.train_limit <= 0 or (args.dev_limit is not None and args.dev_limit <= 0):
        parser.error("split limits must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    root = args.data_root.resolve()
    train_path, dev_path = root / "train.jsonl", root / "dev.jsonl"
    verify_manifest_digest(train_path)
    verify_manifest_digest(dev_path)
    train, dev = load_manifest(train_path), load_manifest(dev_path)
    if {row["id"] for row in train} & {row["id"] for row in dev}:
        raise ValueError("An image ID occurs in both training and development")
    train.sort(key=lambda row: hashlib.sha256(f"halo-geo-42:{row['id']}".encode()).digest())
    train = train[: args.train_limit]
    dev = dev[: args.dev_limit]
    splits = DatasetDict(
        {
            "train": Dataset.from_list(sft_rows(root, train)),
            "validation": Dataset.from_list(sft_rows(root, dev)),
        }
    )
    splits.save_to_disk(str(args.output))
    selection = {"train": [r["id"] for r in train], "dev": [r["id"] for r in dev]}
    (args.output.parent / f"{args.output.name}-selection.json").write_text(json.dumps(selection) + "\n")


if __name__ == "__main__":
    main()
