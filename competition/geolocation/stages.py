"""Execute one approved geolocation stage inside the pinned Halo container."""

import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from importlib import metadata
from pathlib import Path

import torch
from safetensors import safe_open
from scoring import BASE_MODEL

import halo

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
RELEASE = json.loads((HERE / "freeze.json").read_bytes())["release_version"]
DATA = Path("/mnt/halo") / f"data-v{RELEASE}"
SEEDS = (17, 29, 43)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def script(path, *arguments, stdout=None):
    command = [sys.executable, str(path), *map(str, arguments)]
    sys.stderr.write(shlex.join(command) + "\n")
    start = time.monotonic()
    result = subprocess.run(command, check=False, stdout=stdout)
    with Path("timings.jsonl").open("a") as timing:
        timing.write(
            json.dumps({"argv": command, "returncode": result.returncode, "seconds": time.monotonic() - start}) + "\n"
        )
    result.check_returncode()


def verify_environment():
    freeze = (DATA / "freeze.json").read_bytes()
    if type(RELEASE) is not int or RELEASE < 3 or freeze != (HERE / "freeze.json").read_bytes():
        raise ValueError("Mounted data release differs from the submitted freeze.json")
    if Path(halo.__file__).resolve() != SOURCE / "halo/__init__.py":
        raise RuntimeError("Python imported Halo from outside the submitted checkout")
    if not (SOURCE / "halo/kernels/gated_delta_backward.py").is_file():
        raise RuntimeError("The checkout is missing the Hopper backward kernel")
    versions = {p: metadata.version(p) for p in ("transformers", "trl", "peft", "torch", "datasets")}
    if versions["transformers"] != "5.24.1" or versions["torch"] != "2.11.0+cu130":
        raise RuntimeError(f"Image package versions do not match the base: {versions}")
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise RuntimeError("Expected an x86_64 Linux container")
    if (
        torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name(0)
        or torch.cuda.get_device_capability(0) != (9, 0)
    ):
        raise RuntimeError("This recipe requires exactly one SM90 H100")
    gpu_bytes = torch.cuda.get_device_properties(0).total_memory
    if gpu_bytes < 75 * 2**30 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected a BF16-capable 80 GB H100")
    free = {p: shutil.disk_usage(p).free for p in ("/mnt/halo", tempfile.gettempdir())}
    if free["/mnt/halo"] < 22 * 2**30 or free[tempfile.gettempdir()] < 2**30:
        raise RuntimeError(
            f"Expected 22 GiB free for weights/artifacts and 1 GiB temporary scratch; available bytes {free}"
        )
    return {
        "system": platform.system(),
        "architecture": platform.machine(),
        "gpu_memory_bytes": gpu_bytes,
        "scratch_free_bytes": free,
        "python": platform.python_version(),
        "packages": versions,
        "gpu": torch.cuda.get_device_name(0),
        "halo_source": str(halo.__file__),
        "freeze_sha256": hashlib.sha256(freeze).hexdigest(),
    }


def require_run(directory, stages, freeze_hash):
    receipt = read_json(directory / "receipt.json")
    if receipt["status"] != "complete" or receipt["stage"] not in stages:
        raise ValueError(f"Expected a completed {stages} run at {directory}")
    if read_json(directory / "runtime.json")["freeze_sha256"] != freeze_hash:
        raise ValueError(f"Dataset freeze differs from {directory}")
    return directory


def checkpoint(run):
    artifacts = list((run / "checkpoints").glob("checkpoint-*/adapter_model.safetensors"))
    if len(artifacts) != 1:
        raise ValueError(f"Expected exactly one saved adapter under {run}")
    return artifacts[0].parent


def train(stage, run):
    train_limit = {"compatibility": 2, "pilot": 512, "main": 4000}[stage]
    data_options = ["--dev-limit", "2"] if stage == "compatibility" else []
    script(
        HERE / "training_data.py",
        "--data-root",
        DATA,
        "--output",
        run / "sft-data",
        "--train-limit",
        train_limit,
        *data_options,
    )
    options = (
        ["--max_steps=1", "--gradient_accumulation_steps=1", "--warmup_steps=0"] if stage == "compatibility" else []
    )
    script(SOURCE / "scripts/training/sft.py", HERE / "train.yaml", *options)
    adapter = checkpoint(run)
    state = read_json(adapter / "trainer_state.json")
    train_ids = read_json(run / "sft-data-selection.json")["train"]
    expected_steps = 1 if stage == "compatibility" else math.ceil(len(train_ids) / 8)
    if state["global_step"] != expected_steps or state["max_steps"] != expected_steps:
        raise RuntimeError(
            f"Expected {expected_steps} optimizer steps, got {state['global_step']} of {state['max_steps']}"
        )
    norms = [row["grad_norm"] for row in state["log_history"] if "grad_norm" in row]
    if not norms or not all(math.isfinite(n) for n in norms) or max(norms) <= 0:
        raise RuntimeError("Trainer recorded no finite nonzero gradient or a nonfinite step")
    with safe_open(str(adapter / "adapter_model.safetensors"), framework="pt", device="cpu") as weights:
        updated = False
        for key in weights.keys():  # noqa: SIM118 -- safe_open exposes keys(), not __iter__.
            value = weights.get_tensor(key)
            if ".language_model.layers." not in key or ".lora_" not in key or not value.isfinite().all():
                raise RuntimeError(f"Unexpected or nonfinite adapter tensor {key}")
            if ".lora_B." in key and torch.count_nonzero(value):
                updated = True
        if not updated:
            raise RuntimeError("Saved LoRA B tensors contain no update")
    return adapter


def evaluate(model, split, seed, output, *, limit=None, shuffle=False):
    options = ["--limit", str(limit)] if limit is not None else []
    if shuffle:
        options.append("--shuffle-images")
    script(
        HERE / "evaluate.py",
        "--data-root",
        DATA,
        "--split",
        split,
        "--model",
        model,
        "--seed",
        seed,
        "--output",
        output,
        *options,
    )


def compare(split, baseline, candidate, destination):
    annotations = HERE / "text_visibility.jsonl"
    slice_args = ["--slices", annotations] if split == "test" and annotations.is_file() else []
    with destination.open("x") as output:
        script(
            HERE / "scoring.py",
            "--manifest",
            DATA / f"{split}.jsonl",
            "--baseline",
            baseline,
            "--candidate",
            candidate,
            *slice_args,
            stdout=output,
        )


def verify_predictions(reference, current):
    def predictions(path):
        with path.open() as stream:
            next(stream)
            return [{k: row[k] for k in ("id", "image_id", "image_sha256", "raw")} for row in map(json.loads, stream)]

    seen = predictions(current)
    if not seen or seen != predictions(reference)[: len(seen)]:
        raise RuntimeError(f"Reloaded predictions differ from {reference}")


def verify_source(run):
    with tempfile.TemporaryDirectory() as directory:
        clean = Path(directory)
        with tarfile.open(SOURCE / "halo-public-base.tar.gz") as archive:
            archive.extractall(clean, filter="data")
        shutil.copytree(HERE, clean / "competition/geolocation", dirs_exist_ok=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(clean)}
        commands = [
            ["ruff", "check", "."],
            ["ruff", "format", "--check", "competition/geolocation"],
            [sys.executable, "-m", "pytest", "-m", "cpu", "tests/cpu/conventions"],
            [sys.executable, "-m", "pytest", "competition/geolocation"],
        ]
        with (run / "source-checks.txt").open("x") as log:
            for command in commands:
                log.write(shlex.join(command) + "\n")
                log.flush()
                subprocess.run(command, cwd=clean, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main(run):
    job = read_json(run / "receipt.json")
    stage = job["stage"]
    runtime = verify_environment()
    write_json(run / "runtime.json", runtime)
    freeze_hash = runtime["freeze_sha256"]
    if job["baseline_run"]:
        baseline = require_run(run.parent / job["baseline_run"], {"base-dev"}, freeze_hash)
    if job["adapter_run"]:
        selected = require_run(run.parent / job["adapter_run"], {"pilot", "main"}, freeze_hash)
        adapter = checkpoint(selected)
    if stage == "base-dev":
        evaluate(BASE_MODEL, "dev", SEEDS[0], run / "dev.jsonl")
        evaluate(BASE_MODEL, "dev", SEEDS[0], run / "dev-shuffled.jsonl", shuffle=True)
    elif stage in {"compatibility", "pilot", "main"}:
        adapter = train(stage, run)
        evaluate(adapter, "dev", SEEDS[0], run / "dev.jsonl", limit=1 if stage == "compatibility" else None)
        if stage != "compatibility":
            evaluate(adapter, "dev", SEEDS[0], run / "dev-shuffled.jsonl", shuffle=True)
            compare("dev", baseline / "dev.jsonl", run / "dev.jsonl", run / "paired-dev.json")
            compare(
                "dev", baseline / "dev-shuffled.jsonl", run / "dev-shuffled.jsonl", run / "paired-dev-shuffled.json"
            )
    elif stage == "final":
        for seed in SEEDS:
            base_file, adapter_file = run / f"base-{seed}.jsonl", run / f"adapter-{seed}.jsonl"
            evaluate(BASE_MODEL, "test", seed, base_file)
            evaluate(adapter, "test", seed, adapter_file)
            compare("test", base_file, adapter_file, run / f"paired-{seed}.json")
    elif stage == "verify":
        verify_source(run)
        final = require_run(run.parent / job["final_run"], {"final"}, freeze_hash)
        if read_json(final / "receipt.json")["adapter_run"] != job["adapter_run"]:
            raise ValueError("Final comparison used a different adapter")
        for seed in SEEDS:
            report = run / f"rescored-{seed}.json"
            compare("test", final / f"base-{seed}.jsonl", final / f"adapter-{seed}.jsonl", report)
            if read_json(report) != read_json(final / f"paired-{seed}.json"):
                raise ValueError(f"Recomputed paired report differs for seed {seed}")
        limit = min(8, len((DATA / "dev.jsonl").read_text().splitlines()))
        for model, label, prior in [(BASE_MODEL, "base", baseline), (adapter, "adapter", selected)]:
            output = run / f"{label}-reload.jsonl"
            evaluate(model, "dev", SEEDS[0], output, limit=limit)
            verify_predictions(prior / "dev.jsonl", output)
            script(HERE / "visual_check.py", "--model", model, "--output", run / f"{label}-visual-check.json")
    else:
        raise ValueError(f"Unknown stage {stage}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
