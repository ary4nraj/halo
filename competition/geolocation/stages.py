"""Execute one approved geolocation stage inside the pinned Halo container."""

import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

import torch
from safetensors import safe_open
from scoring import BASE_MODEL, BASE_REVISION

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


@contextmanager
def clean_checkout(*, submitted):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        names = ["halo-public-base.tar.gz"]
        if submitted:
            names.append("halo-submission-overlay.tar.gz")
        for name in names:
            with tarfile.open(SOURCE / name) as archive:
                archive.extractall(root, filter="data")
        yield root


def verify_source(run, clean, *, hub_cache=None, cpu_checks=None):
    junit = run / "entry-tests.xml"
    commands = [
        ["ruff", "check", "."],
        ["ruff", "format", "--check", "competition/geolocation"],
        [
            sys.executable,
            "-m",
            "pytest",
            "-m",
            "cpu",
            "tests/cpu/conventions",
            "--junitxml",
            str(run / "conventions.xml"),
        ],
        [sys.executable, "-m", "pytest", "competition/geolocation", "--junitxml", str(junit)],
    ]
    with tempfile.TemporaryDirectory() as home, (run / "source-checks.txt").open("x") as log:
        if cpu_checks:
            # The upstream suite requires Linux procfs and a TCP port range unavailable on Modal's GPU workers.
            report = clean / "competition/geolocation/results" / cpu_checks["run_id"] / "conventions.xml"
            if sha256(report) != cpu_checks["conventions_sha256"]:
                raise ValueError("Upstream CPU suite evidence differs from the verified checkout")
            document = ET.parse(report)
            suites = document.findall(".//testsuite")
            if not suites or any(
                int(s.get("errors", 0)) + int(s.get("failures", 0)) + int(s.get("skipped", 0)) for s in suites
            ):
                raise ValueError("Upstream CPU convention suite did not pass")
            if not document.findall(".//testcase"):
                raise ValueError("Upstream CPU convention suite has no test cases")
            log.write(f"Full CPU convention suite passed in {cpu_checks['run_id']} at {cpu_checks['commit']}\n")
            commands = [command for command in commands if "tests/cpu/conventions" not in command]
        # Forward the image's executables and native libraries. Tests get a fresh home and no launcher credentials.
        env = {
            key: os.environ[key]
            for key in ("PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "LANG", "LC_ALL")
            if key in os.environ
        }
        env.update(
            HOME=home,
            PYTHONPATH=str(clean),
            CUDA_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            AWS_EC2_METADATA_DISABLED="true",
        )
        if hub_cache is not None:
            env["HF_HOME"] = str(hub_cache)
        failed = []
        for command in commands:
            log.write(shlex.join(command) + "\n")
            log.flush()
            status = subprocess.run(command, cwd=clean, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if status:
                failed.append({"command": command, "status": status})
        if failed:
            raise RuntimeError(f"Source checks failed: {failed}")
    cases = ET.parse(junit).findall(".//testcase")
    public = [case for case in cases if "test_public_verify" in case.get("classname", "").split(".")]
    pixels = [
        case
        for case in cases
        if case.get("classname", "").endswith("test_scoring.PixelInputTest")
        and case.get("name") == "test_generation_receives_only_pixels_and_question_and_decodes_only_new_tokens"
    ]
    if not public or not pixels or any(case.find("skipped") is not None for case in public + pixels):
        raise RuntimeError(
            "Expected the public verification and image-dependent scoring tests to run in the Halo image"
        )


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_public_output(reference, current, model, revision):
    with reference.open("rb") as original, current.open("rb") as public:
        old, new = json.loads(original.readline()), json.loads(public.readline())
        expected = {**old, "model": {**old["model"], "id": model, "revision": revision}}
        if new != expected or original.read() != public.read():
            raise ValueError(f"Public settings, checkpoint identity or prediction bytes differ from {reference}")


def public_replay(run, checkout, config, label, final):
    download = [
        "hf",
        "download",
        "-q",
        "--repo-type",
        "dataset",
        "--revision",
        config["dataset_revision"],
        config["dataset"],
        "evaluation/score.py",
    ]
    models = {"base": (BASE_MODEL, BASE_REVISION), "adapter": (config["adapter_repo"], config["adapter_revision"])}
    roles_by_model = {identity: role for role, identity in models.items()}
    commands = [f'score="$(HF_HUB_DISABLE_IMPLICIT_TOKEN=1 {shlex.join(download)})"']
    for model, revision in models.values():
        arguments = ["--model", model, "--revision", revision, "--seed", str(SEEDS[0])]
        commands.append(f'python "$score" {shlex.join(arguments)}')
    # Both clean checkouts run exactly this command, which scores both public models on the same images.
    argv = ["bash", "-ec", "; ".join(commands)]
    command = shlex.join(argv)
    log_path = run / f"public-{label}.txt"
    predictions = {}
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=run) as directory, log_path.open("x") as log:
        env = {
            **os.environ,
            "TMPDIR": directory,
            "PYTHONPATH": str(checkout),
            "HF_HOME": f"{directory}/hf",
            "HF_HUB_CACHE": f"{directory}/hub",
            "HF_ENDPOINT": "https://huggingface.co",
            "HF_HUB_OFFLINE": "0",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_TOKEN_PATH": f"{directory}/no-token",
        }
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
            env.pop(key, None)
        # Both the Hub cache and the dataset download directory start empty for each public command.
        with subprocess.Popen(
            argv,
            cwd=checkout,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as process:
            for line in process.stdout:
                # An expired public LFS transfer can put its signed query string in a Hub error.
                log.write(re.sub(r"""(https?://[^\s?'"<>]+)\?[^\s'"<>]+""", r"\1?[redacted]", line))
            status = process.wait()
        for output in Path(directory).glob("halo-predictions-*/predictions.jsonl"):
            with output.open("rb") as stream:
                descriptor = json.loads(stream.readline())["model"]
            role = roles_by_model.get((descriptor["id"], descriptor["revision"]))
            if role is None or role in predictions:
                raise ValueError("Public command wrote predictions for an unexpected or duplicate model")
            predictions[role] = output.rename(run / f"public-{label}-{role}-{SEEDS[0]}.jsonl")
    write_json(
        run / f"public-{label}-command.json",
        {
            "command": command,
            "returncode": status,
            "elapsed_seconds": time.monotonic() - started,
            "log_sha256": sha256(log_path),
            "raw_sha256": {role: sha256(path) for role, path in predictions.items()},
            "checkout": read_json(run / "receipt.json")["halo_base_commit" if label == "base" else "commit"],
            "cold_hub_cache": True,
        },
    )
    if status:
        raise subprocess.CalledProcessError(status, command)
    if predictions.keys() != models.keys():
        raise ValueError("Public command must produce one complete file for each model")
    for role, (model, revision) in models.items():
        verify_public_output(final / f"{role}-{SEEDS[0]}.jsonl", predictions[role], model, revision)
    return predictions


def verify_public_runs(job, run, final, adapter):
    config = job["public_release"]
    with (final / f"adapter-{SEEDS[0]}.jsonl").open() as predictions:
        model = json.loads(predictions.readline())["model"]
    if (
        sha256(adapter / "adapter_model.safetensors") != model["weights_sha256"]
        or sha256(adapter / "adapter_config.json") != model["config_sha256"]
    ):
        raise ValueError("The selected private checkpoint differs from the final evaluation")
    expected = read_json(final / f"paired-{SEEDS[0]}.json")
    expected["candidate_model"].update(id=config["adapter_repo"], revision=config["adapter_revision"])
    for label in ("base", "submission"):
        with clean_checkout(submitted=label == "submission") as checkout:
            predictions = public_replay(run, checkout, config, label, final)
        report = run / f"paired-public-{label}-{SEEDS[0]}.json"
        compare("test", predictions["base"], predictions["adapter"], report)
        if read_json(report) != expected:
            raise ValueError(f"Public rerun metrics from the {label} checkout differ from the final comparison")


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
    if stage in {"final", "verify"}:
        with clean_checkout(submitted=True) as clean:
            verify_source(run, clean, cpu_checks=job.get("cpu_checks"))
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
        final = require_run(run.parent / job["final_run"], {"final"}, freeze_hash)
        if read_json(final / "receipt.json")["adapter_run"] != job["adapter_run"]:
            raise ValueError("Final comparison used a different adapter")
        verify_public_runs(job, run, final, adapter)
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
