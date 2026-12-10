"""Score a model with the geolocation evaluator shipped in this public dataset revision."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="public base or adapter repository")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--revision", help="full commit SHA for an adapter")
    parser.add_argument("--dataset", help="public dataset ID when running a manually copied script")
    parser.add_argument("--dataset-revision", help="full dataset commit SHA when running a manually copied script")
    args = parser.parse_args()
    dataset, revision = args.dataset, args.dataset_revision
    if dataset is None and revision is None:
        # hf download returns datasets--owner--name/snapshots/<revision>/evaluation/score.py.
        # Keep that path: resolving its symlink would discard the repository and revision.
        snapshot = Path(__file__).absolute().parents[1]
        repo = snapshot.parent.parent.name
        if snapshot.parent.name != "snapshots" or not repo.startswith("datasets--"):
            parser.error("provide --dataset and --dataset-revision when running outside the Hub snapshot")
        dataset, revision = repo.removeprefix("datasets--").replace("--", "/"), snapshot.name
    if not dataset or not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        parser.error("provide a public dataset and its full commit SHA")
    if args.revision is not None and not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("pin the adapter with a full commit SHA")
    output = Path(tempfile.mkdtemp(prefix="halo-predictions-")) / "predictions.jsonl"
    sys.stderr.write(f"Predictions: {output}\n")
    with tempfile.TemporaryDirectory(prefix="halo-evaluator-") as directory:
        files = ("reproduce.py", "evaluate.py", "scoring.py", "freeze.json")
        snapshot_download(
            dataset,
            repo_type="dataset",
            revision=revision,
            token=False,
            local_dir=directory,
            allow_patterns=[f"evaluation/{name}" for name in files],
        )
        command = [
            sys.executable,
            str(Path(directory) / "evaluation/reproduce.py"),
            "--dataset",
            dataset,
            "--dataset-revision",
            revision,
            "--model",
            args.model,
            "--seed",
            str(args.seed),
            "--output",
            str(output),
        ]
        if args.revision:
            command.extend(["--revision", args.revision])
        subprocess.run(command, check=True, env={**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})


if __name__ == "__main__":
    main()
