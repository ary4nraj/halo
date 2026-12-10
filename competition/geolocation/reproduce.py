"""Score one checkpoint on the published, frozen test set in the Halo Hopper image."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download
from scoring import load_manifest, verify_manifest_digest

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="public Hugging Face dataset repository")
    parser.add_argument("--dataset-revision", required=True, help="full commit SHA of the released data")
    parser.add_argument("--model", required=True, help="base model ID or public adapter ID")
    parser.add_argument("--revision", help="full commit SHA of the adapter")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new raw prediction file outside the checkout")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.dataset_revision):
        parser.error("pin --dataset-revision to a full commit SHA")
    output = args.output.resolve()
    if output.is_relative_to(Path.cwd().resolve()) or output.exists():
        parser.error("provide a new output path outside the checkout")
    expected_freeze = (HERE / "freeze.json").read_bytes()
    with tempfile.TemporaryDirectory(prefix="halo-geo-eval-") as directory:
        root = Path(directory)
        download = {
            "repo_id": args.dataset,
            "repo_type": "dataset",
            "revision": args.dataset_revision,
            "local_dir": root,
            "token": False,
        }
        snapshot_download(**download, allow_patterns=["freeze.json", "test.jsonl"])
        if (root / "freeze.json").read_bytes() != expected_freeze:
            raise ValueError("dataset release differs from the evaluator's frozen split")
        manifest = root / "test.jsonl"
        verify_manifest_digest(manifest)
        rows = load_manifest(manifest)
        snapshot_download(**download, allow_patterns=[row["image"] for row in rows])
        # Import Halo from the checkout supplied to the rerun, including at the original base commit.
        env = dict(os.environ, PYTHONPATH=str(Path.cwd()), HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
        cmd = [
            sys.executable,
            str(HERE / "evaluate.py"),
            "--data-root",
            directory,
            "--split",
            "test",
            "--model",
            args.model,
            "--seed",
            str(args.seed),
            "--output",
            str(output),
        ]
        if args.revision:
            cmd.extend(["--revision", args.revision])
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
