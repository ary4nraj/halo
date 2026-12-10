"""Run one geolocation stage on Modal with a single H100 and a wall-clock deadline."""

import argparse
import hashlib
import io
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from urllib.request import urlopen

import modal

BASE = "d18283633f241412d888c2d9a3c3858698be38bd"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
VOLUME = "halo-geolocation"
SOURCE = "/workspace/geo-checkout"
RUN_ROOT = "/mnt/halo/runs"
BUDGET_MINUTES = {"compatibility": 30, "base-dev": 60, "pilot": 120, "main": 240, "final": 240, "verify": 120}
ENTRY_FILES = (
    "freeze.json",
    "modal_run.py",
    "stages.py",
    "train.yaml",
    "training_data.py",
    "evaluate.py",
    "scoring.py",
    "visual_check.py",
)


def export_source(repo, destination, verify=False):
    paths = ["halo", "scripts/training/sft.py", *(f"competition/geolocation/{name}" for name in ENTRY_FILES)]
    git = ["git", "-C", str(repo)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run([*git, "merge-base", "--is-ancestor", BASE, commit], check=True)
    subprocess.run([*git, "diff", "--quiet", BASE, commit, "--", "halo", "scripts/training/sft.py"], check=True)
    if verify:
        paths.extend(["competition/geolocation/*.py", "competition/geolocation/overlay_exclusions.json"])
    annotations = "competition/geolocation/text_visibility.jsonl"
    if subprocess.check_output([*git, "status", "--porcelain", "--", *paths, annotations]):
        raise ValueError("Commit the source, recipe and evaluator before launching a stage.")
    if subprocess.check_output([*git, "ls-tree", "--name-only", commit, "--", annotations]):
        paths.append(annotations)
    archive = subprocess.check_output([*git, "archive", commit, "--", *paths])
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        if any(item.issym() or item.islnk() for item in files):
            raise ValueError("Source archive contains a link")
        files.extractall(destination, filter="data")
    if verify:
        # Conventions scan the docs, fixtures, workflows and examples of the public base.
        with (Path(destination) / "halo-public-base.tar.gz").open("xb") as output:
            subprocess.run([*git, "archive", "--format=tar.gz", BASE], stdout=output, check=True)
        # Overlay every changed tracked file on the clean base, including both submission files.
        submission = ["competition/SUBMISSION.md", "competition/submission.yaml", "competition/geolocation"]
        excludes = [f":(exclude){path}" for path in submission]
        subprocess.run([*git, "diff", "--quiet", BASE, commit, "--", ".", *excludes], check=True)
        with (Path(destination) / "halo-submission-overlay.tar.gz").open("xb") as output:
            subprocess.run([*git, "archive", "--format=tar.gz", commit, "--", *submission], stdout=output, check=True)
    return commit, hashlib.sha256(archive).hexdigest()


def check_inputs(volume, freeze, args):
    version = json.loads(freeze)["release_version"]
    if type(version) is not int or version < 3 or b"".join(volume.read_file(f"data-v{version}/freeze.json")) != freeze:
        raise ValueError("The staged dataset must match the committed release (v3 or newer)")
    digest = hashlib.sha256(freeze).hexdigest()
    for run, stages in [
        (args.baseline_run, {"base-dev"}),
        (args.adapter_run, {"pilot", "main"}),
        (args.final_run, {"final"}),
    ]:
        if run:
            prior = json.loads(b"".join(volume.read_file(f"runs/{run}/receipt.json")))
            if prior["status"] != "complete" or prior["stage"] not in stages or prior["freeze_sha256"] != digest:
                raise ValueError(f"Invalid prerequisite run {run}")
            if run == args.final_run and prior["adapter_run"] != args.adapter_run:
                raise ValueError("Selected adapter differs from the frozen final comparison")
    return digest


def reserve_stage(volume, args, commit, digest, deadline):
    destination = f"claims/{digest}/{args.stage}/initial.json"
    if args.retry_of:
        previous = json.loads(b"".join(volume.read_file(f"claims/ids/{args.retry_of}.json")))
        if previous["stage"] != args.stage or previous["freeze_sha256"] != digest:
            raise ValueError("Retry must name an attempt at the same stage and release")
        if args.adapter_run != previous["adapter_run"] or args.baseline_run != previous["baseline_run"]:
            raise ValueError("Retry must keep the original baseline and selected adapter")
        status = "reserved"
        with suppress(FileNotFoundError):
            status = json.loads(b"".join(volume.read_file(f"runs/{args.retry_of}/receipt.json")))["status"]
        if status == "complete" or (status != "failed" and time.time() <= previous["deadline_unix"]):
            raise ValueError("Retry requires a failed attempt or an incomplete attempt past its deadline")
        destination = f"claims/{digest}/{args.stage}/retry-of-{args.retry_of}.json"
    claim = {
        "commit": commit,
        "stage": args.stage,
        "run_id": args.run_id,
        "freeze_sha256": digest,
        "retry_of": args.retry_of,
        "adapter_run": args.adapter_run,
        "baseline_run": args.baseline_run,
        "deadline_unix": deadline,
    }
    # The server rejects a second initial attempt, a second retry of the same parent, or a reused ID.
    with volume.batch_upload(force=False) as upload:
        for path in (destination, f"claims/ids/{args.run_id}.json"):
            upload.put_file(io.BytesIO(json.dumps(claim).encode()), path)


def run_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise argparse.ArgumentTypeError("Use a run ID with 1–64 letters, digits, dashes or underscores")
    return value


def public_release(parser, args):
    release = {
        name: getattr(args, name) for name in ("dataset", "dataset_revision", "adapter_repo", "adapter_revision")
    }
    if args.stage != "verify":
        if any(release.values()):
            parser.error("Public release arguments apply only to verify")
        return None
    for name, value in release.items():
        pattern = r"[0-9a-f]{40}" if name.endswith("revision") else r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*"
        if not value or not re.fullmatch(pattern, value, flags=re.ASCII) or ".." in value or "--" in value:
            parser.error(f"verify requires a pinned public repository and revision: --{name.replace('_', '-')}")
    if args.adapter_repo == "Qwen/Qwen3.5-9B":
        parser.error("--adapter-repo must name the trained adapter")
    return release


def check_public_files(volume, final_run, release, source):
    dataset_url = f"https://huggingface.co/datasets/{release['dataset']}/resolve/{release['dataset_revision']}"
    adapter_url = f"https://huggingface.co/{release['adapter_repo']}/resolve/{release['adapter_revision']}"
    first = b"".join(volume.read_file(f"runs/{final_run}/adapter-17.jsonl")).split(b"\n", 1)[0]
    expected = {
        f"{dataset_url}/evaluation/{name}": hashlib.sha256((source / name).read_bytes()).hexdigest()
        for name in ("score.py", "reproduce.py", "evaluate.py", "scoring.py", "freeze.json")
    }
    expected[f"{dataset_url}/freeze.json"] = expected[f"{dataset_url}/evaluation/freeze.json"]
    expected[f"{adapter_url}/adapter_config.json"] = json.loads(first)["model"]["config_sha256"]
    for url, digest in expected.items():
        with urlopen(url, timeout=30) as response:
            if hashlib.sha256(response.read(1024 * 1024)).hexdigest() != digest or response.read(1):
                raise ValueError(f"Anonymous public file differs from the submitted artifact: {url}")


def checked_cpu_run(repo, commit, name):
    """Accept a full CPU-suite receipt only for a checkout with identical source and tests."""
    git = ["git", "-C", str(repo)]
    prefix = f"{commit}:competition/geolocation/results/{name}/"
    receipt = json.loads(subprocess.check_output([*git, "show", prefix + "receipt.json"]))
    checked = receipt["commit"]
    if (
        receipt["status"] != "complete"
        or receipt["stage"] != "cpu-checks"
        or receipt["convention_testcases"] <= 0
        or receipt["image"] != IMAGE
        or receipt["run_id"] != name
        or not re.fullmatch("[0-9a-f]{40}", checked)
    ):
        raise ValueError("Expected successful CPU checks on the pinned Halo image")
    subprocess.run([*git, "merge-base", "--is-ancestor", checked, commit], check=True)
    # Measurements and submission fields are filled after the test run. All other tracked bytes must match.
    allowed = ("competition/geolocation/results", "competition/SUBMISSION.md", "competition/submission.yaml")
    subprocess.run(
        [*git, "diff", "--quiet", checked, commit, "--", ".", *(f":(exclude){p}" for p in allowed)], check=True
    )
    for filename in ("source-checks.txt", "conventions.xml", "entry-tests.xml"):
        data = subprocess.check_output([*git, "show", prefix + filename])
        if receipt["sha256"][filename] != hashlib.sha256(data).hexdigest():
            raise ValueError(f"CPU receipt does not match {filename}")
    return {"run_id": name, "commit": checked, "conventions_sha256": receipt["sha256"]["conventions.xml"]}


@contextmanager
def stage_deadline(seconds):
    def expired(*_):
        raise TimeoutError("Stage wall-clock budget elapsed")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield time.time() + seconds
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=BUDGET_MINUTES)
    parser.add_argument("--run-id", type=run_id, required=True)
    parser.add_argument(
        "--max-minutes", type=int, help="shorter stage timeout when an earlier attempt used part of the budget"
    )
    parser.add_argument("--adapter-run", type=run_id, help="completed pilot or main run holding the selected adapter")
    parser.add_argument("--baseline-run", type=run_id, help="completed base-dev run used for development comparisons")
    parser.add_argument("--final-run", type=run_id, help="completed final run to score again during verification")
    parser.add_argument("--retry-of", type=run_id, help="previous failed or expired attempt approved for one retry")
    parser.add_argument(
        "--cpu-check-run", type=run_id, help="completed full CPU suite in the same image on a Linux VM"
    )
    parser.add_argument("--dataset", help="public dataset repository for the clean verification runs")
    parser.add_argument("--dataset-revision", help="full dataset commit SHA")
    parser.add_argument("--adapter-repo", help="public repository of the selected adapter")
    parser.add_argument("--adapter-revision", help="full adapter commit SHA")
    args = parser.parse_args()
    release = public_release(parser, args)
    if args.cpu_check_run and args.stage not in {"final", "verify"}:
        parser.error("--cpu-check-run applies to final and verify")
    if bool(args.adapter_run) != (args.stage in {"final", "verify"}):
        parser.error("Specify --adapter-run for final and verify only")
    if bool(args.baseline_run) != (args.stage in {"pilot", "main", "verify"}):
        parser.error("Specify --baseline-run for pilot, main and verify only")
    if bool(args.final_run) != (args.stage == "verify"):
        parser.error("Specify --final-run for verify only")
    if modal.__version__ != "1.7.0":
        parser.error("This launcher requires Modal 1.7.0")

    maximum = BUDGET_MINUTES[args.stage]
    minutes = maximum if args.max_minutes is None else args.max_minutes
    if not 5 <= minutes <= maximum:
        parser.error(f"{args.stage} requires a time limit from 5 to {maximum} minutes, including worker startup")
    seconds = 60 * minutes
    deadline = time.monotonic() + seconds
    repo = Path(__file__).resolve().parents[2]
    with stage_deadline(seconds) as stop_at, tempfile.TemporaryDirectory() as tmp:
        commit, digest = export_source(repo, tmp, verify=args.stage in {"final", "verify"})
        cpu_checks = checked_cpu_run(repo, commit, args.cpu_check_run) if args.cpu_check_run else None
        app = modal.App("halo-geolocation", include_source=False)
        volume = modal.Volume.from_name(VOLUME)
        freeze = (Path(tmp) / "competition/geolocation/freeze.json").read_bytes()
        freeze_digest = check_inputs(volume, freeze, args)
        if release:
            check_public_files(volume, args.final_run, release, Path(tmp) / "competition/geolocation")
        image = (
            modal.Image.from_registry(IMAGE)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": SOURCE,
                    "HF_HOME": "/mnt/halo/hf",
                    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                    "HF_HUB_DISABLE_TELEMETRY": "1",
                    "HF_HUB_DISABLE_XET": "1",
                    "HALO_DATA_ROOT": "/mnt/halo",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                }
            )
            .add_local_dir(tmp, remote_path=SOURCE)
        )

        @app.function(
            image=image,
            gpu="H100",
            cpu=(4.0, 4.0),
            memory=(65536, 65536),
            volumes={"/mnt/halo": volume},
            retries=0,
            min_containers=0,
            max_containers=1,
            buffer_containers=0,
            single_use_containers=True,
            startup_timeout=240,
            timeout=seconds - 245,
            scaledown_window=2,
            serialized=True,
        )
        def execute(stage, name, adapter_run, baseline_run, final_run, retry_of, source_commit, source_digest):
            run = Path(RUN_ROOT) / name
            run.mkdir(parents=True, exist_ok=False)
            receipt = run / "receipt.json"
            record = {
                "stage": stage,
                "run_id": name,
                "commit": source_commit,
                "halo_base_commit": BASE,
                "image": IMAGE,
                "archive_sha256": source_digest,
                "freeze_sha256": freeze_digest,
                "adapter_run": adapter_run,
                "baseline_run": baseline_run,
                "final_run": final_run,
                "retry_of": retry_of,
                "started_at_unix": time.time(),
                "deadline_unix": stop_at,
                "status": "started",
            }
            if release:
                record["public_release"] = release
            if cpu_checks:
                record["cpu_checks"] = cpu_checks
            receipt.write_text(json.dumps(record, indent=2) + "\n")
            volume.commit()
            try:
                remaining = stop_at - time.time() - 15
                if remaining <= 0:
                    raise TimeoutError("Stage deadline elapsed before the worker was ready")
                command = [sys.executable, "/workspace/geo-checkout/competition/geolocation/stages.py", str(run)]
                with subprocess.Popen(command, cwd=run, start_new_session=True) as process:
                    try:
                        status = process.wait(timeout=remaining)
                    except BaseException:
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                        raise
                    if status:
                        raise subprocess.CalledProcessError(status, command)
                record["status"] = "complete"
            except BaseException as exc:
                record["status"] = "failed"
                record["error_type"] = type(exc).__name__
                raise
            finally:
                record["finished_at_unix"] = time.time()
                receipt.write_text(json.dumps(record, indent=2) + "\n")
                volume.commit()

        reserve_stage(volume, args, commit, freeze_digest, stop_at)
        with modal.enable_output(), app.run():
            if time.monotonic() >= deadline:
                raise TimeoutError("Stage budget elapsed before dispatch")
            call = execute.spawn(
                args.stage,
                args.run_id,
                args.adapter_run,
                args.baseline_run,
                args.final_run,
                args.retry_of,
                commit,
                digest,
            )
            try:
                call.get(timeout=max(0, deadline - time.monotonic()))
            except BaseException:
                call.cancel(terminate_containers=True)
                raise
        sys.stdout.write(f"Completed {args.stage} in {VOLUME}:/runs/{args.run_id}\n")


if __name__ == "__main__":
    main()
