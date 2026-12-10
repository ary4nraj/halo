"""Exercise the public replay command without model inference, a Hub account or a network connection."""

import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


@pytest.fixture
def stages():
    source = Path(__file__).with_name("stages.py")
    spec = importlib.util.spec_from_file_location("verify_stages_fixture", source)
    module = importlib.util.module_from_spec(spec)
    # The Modal worker also imports GPU dependencies for stages unrelated to public replay.
    with patch.dict(sys.modules, {name: Mock() for name in ("torch", "safetensors", "halo")}):
        spec.loader.exec_module(module)
    return module


def test_both_checkouts_run_the_same_command_and_preserve_both_models_outputs(stages, tmp_path, monkeypatch):
    clean = tmp_path / "checkout"
    run = tmp_path / "run"
    final = tmp_path / "final"
    published = tmp_path / "publication"
    for directory in (clean, run, final, published):
        directory.mkdir()
    (run / "receipt.json").write_text(json.dumps({"halo_base_commit": "a" * 40, "commit": "b" * 40}))
    (clean / "huggingface_hub.py").write_text(
        "import os, shutil\nfrom pathlib import Path\n"
        "def snapshot_download(repo, *, revision, token, repo_type, local_dir, allow_patterns):\n"
        "    assert (repo, revision, token, repo_type) == ('test/scenes', '1'*40, False, 'dataset')\n"
        "    assert 'HF_TOKEN' not in os.environ\n"
        "    (Path(local_dir) / 'evaluation').mkdir()\n"
        "    for name in allow_patterns:\n"
        "        shutil.copyfile(Path(os.environ['FIXTURE_PUBLICATION']) / Path(name).name, Path(local_dir) / name)\n"
    )
    # Mirror the pinned Hub CLI's returned snapshot pathname and symlink-to-blob layout.
    cli = tmp_path / "hf"
    cli.write_text(
        "#!/usr/bin/env python\nimport os, sys\nfrom pathlib import Path\n"
        "assert sys.argv[1:] == ['download','-q','--repo-type','dataset','--revision','1'*40,'test/scenes','evaluation/score.py']\n"
        "assert os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] == '1'\n"
        "p = Path(os.environ['HF_HUB_CACHE']) / 'datasets--test--scenes/snapshots' / ('1'*40) / 'evaluation/score.py'\n"
        "p.parent.mkdir(parents=True)\np.symlink_to(Path(os.environ['FIXTURE_PUBLICATION']) / 'score.py')\nprint(p)\n"
    )
    cli.chmod(0o755)
    shutil.copyfile(Path(__file__).with_name("score.py"), published / "score.py")
    (published / "reproduce.py").write_text(
        "import sys, os, json\nfrom pathlib import Path\n"
        "args = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))\n"
        "assert args['--seed'] == '17' and args['--dataset-revision'] == '1'*40\n"
        "record = {'settings':{'seed':17},'model':{'id':args['--model'],'revision':args['--revision']}}\n"
        "Path(args['--output']).write_text(json.dumps(record) + '\\n' + os.environ['FIXTURE_BODY'])\n"
    )
    for name in ("evaluate.py", "scoring.py", "freeze.json", "adapter_config.json", "adapter_model.safetensors"):
        (published / name).write_bytes(name.encode())
    cfg = {
        "dataset": "test/scenes",
        "dataset_revision": "1" * 40,
        "adapter_repo": "test/adapter",
        "adapter_revision": "2" * 40,
    }
    body = '{"id":"s1","image_id":"s1","raw":"sample"}\n'
    for role in ("base", "adapter"):
        ref = final / f"{role}-17.jsonl"
        ref.write_text(
            json.dumps({"settings": {"seed": 17}, "model": {"id": "local", "revision": None}}) + "\n" + body
        )
    monkeypatch.setenv("FIXTURE_BODY", body)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    monkeypatch.setenv("PATH", str(cli.parent), prepend=os.pathsep)
    monkeypatch.setenv("FIXTURE_PUBLICATION", str(published))
    monkeypatch.setenv("HF_TOKEN", "test-only")
    receipts = []
    for label in ("base", "submission"):
        outputs = stages.public_replay(run, clean, cfg, label, final)
        receipt = json.loads((run / f"public-{label}-command.json").read_bytes())
        assert outputs.keys() == {"base", "adapter"}
        assert receipt["returncode"] == 0 and receipt["raw_sha256"] == {
            role: stages.sha256(path) for role, path in outputs.items()
        }
        assert receipt["log_sha256"] == stages.sha256(run / f"public-{label}.txt")
        assert receipt["elapsed_seconds"] > 0
        assert all(path.read_text().splitlines()[1] == body.strip() for path in outputs.values())
        receipts.append(receipt)
    assert receipts[0]["command"] == receipts[1]["command"]
    assert [item["checkout"] for item in receipts] == ["a" * 40, "b" * 40]
    # A matching prefix with a missing row is a failure on the full public rerun.
    ref = final / "adapter-17.jsonl"
    with ref.open("a") as stream:
        stream.write(body)
    with pytest.raises(ValueError, match="prediction bytes"):
        stages.verify_public_output(ref, outputs["adapter"], "test/adapter", "2" * 40)


@pytest.mark.parametrize("changed", [None, "score.py", "scoring.py", "freeze.json", "adapter_config.json"])
def test_public_preflight_checks_anonymous_downloads_before_dispatch(changed, monkeypatch):
    with patch.dict(sys.modules, {"modal": Mock()}):
        import modal_run  # noqa: PLC0415 -- no Modal account or client needed for this guard.

    source = Path(__file__).parent
    config = b"fixture"
    release = {
        "dataset": "test/scenes",
        "dataset_revision": "1" * 40,
        "adapter_repo": "test/adapter",
        "adapter_revision": "2" * 40,
    }
    volume = Mock()
    volume.read_file.return_value = [
        json.dumps({"model": {"config_sha256": hashlib.sha256(config).hexdigest()}}).encode()
    ]

    def fetch(url, timeout):
        name = url.rsplit("/", 1)[1]
        assert url.startswith("https://huggingface.co/") and timeout > 0
        original = config if name == "adapter_config.json" else (source / name).read_bytes()
        return io.BytesIO(b"changed" if name == changed else original)

    monkeypatch.setattr(modal_run, "urlopen", fetch)
    if changed:
        with pytest.raises(ValueError, match=changed):
            modal_run.check_public_files(volume, "final", release, source)
    else:
        modal_run.check_public_files(volume, "final", release, source)


@pytest.mark.parametrize("stage", ["compatibility", "base-dev", "pilot", "main", "final", "verify"])
def test_stage_checks_the_clean_submission_before_any_scoring(stages, tmp_path, monkeypatch, stage):
    with patch.dict(sys.modules, {"modal": Mock(__version__="1.7.0")}):
        import modal_run  # noqa: PLC0415 -- exercise argument routing without a cloud client.

    class Reached(RuntimeError):
        pass

    needs_checks = stage in {"final", "verify"}
    args = ["launcher", stage, "--run-id", "attempt"]
    if stage in {"pilot", "main", "verify"}:
        args += ["--baseline-run", "baseline"]
    if needs_checks:
        args += ["--adapter-run", "adapter"]
    if stage == "verify":
        args += [
            "--final-run",
            "final",
            "--dataset",
            "a/d",
            "--dataset-revision",
            "1" * 40,
            "--adapter-repo",
            "a/m",
            "--adapter-revision",
            "2" * 40,
        ]

    def stop_at_archive(repo, destination, verify):
        assert verify == needs_checks
        raise Reached("archive selection")

    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(modal_run, "export_source", stop_at_archive)
    with pytest.raises(Reached, match="archive selection"):
        modal_run.main()

    (tmp_path / "receipt.json").write_text(json.dumps({"stage": stage, "adapter_run": None, "baseline_run": None}))
    monkeypatch.setattr(stages, "verify_environment", lambda: {"freeze_sha256": "digest"})
    opened = []

    def open_checkout(*, submitted):
        opened.append(submitted)
        return nullcontext(tmp_path)

    monkeypatch.setattr(stages, "clean_checkout", open_checkout)
    monkeypatch.setattr(stages, "verify_source", Mock(side_effect=Reached("source checks")))
    monkeypatch.setattr(stages, "evaluate", Mock(side_effect=Reached("model work")))
    monkeypatch.setattr(stages, "train", Mock(side_effect=Reached("model work")))
    with pytest.raises(Reached, match="source checks" if needs_checks else "model work"):
        stages.main(tmp_path)
    assert opened == ([True] if needs_checks else [])


@pytest.mark.parametrize("pixel_result", ["passed", "skipped", "missing"])
def test_image_check_rejects_unexecuted_pixel_test_and_runs_without_credentials(
    stages, tmp_path, monkeypatch, pixel_result
):
    monkeypatch.setenv("UNEXPECTED_PRIVATE_TOKEN", "fixture")

    def run(command, *, env, **kwargs):
        assert "UNEXPECTED_PRIVATE_TOKEN" not in env and env["HOME"] != os.environ["HOME"]
        assert env["CUDA_VISIBLE_DEVICES"] == "" and env["HF_HUB_OFFLINE"] == "1"
        if "--junitxml" in command and "competition/geolocation" in command:
            assert "competition/geolocation" in command
            tag = "<skipped/>" if pixel_result == "skipped" else ""
            pixel = (
                f'<testcase classname="test_scoring.PixelInputTest" '
                f'name="test_generation_receives_only_pixels_and_question_and_decodes_only_new_tokens">{tag}</testcase>'
            )
            Path(command[-1]).write_text(
                '<testsuites><testsuite><testcase classname="test_public_verify" name="public"/>'
                + ("" if pixel_result == "missing" else pixel)
                + "</testsuite></testsuites>"
            )
        return Mock(returncode=0)

    monkeypatch.setattr(stages.subprocess, "run", run)
    if pixel_result == "passed":
        stages.verify_source(tmp_path, tmp_path)
    else:
        with pytest.raises(RuntimeError, match="image-dependent"):
            stages.verify_source(tmp_path, tmp_path)


@pytest.mark.parametrize("problem", ["hash", "failure", "skipped", "empty"])
def test_gpu_replay_rejects_unusable_external_convention_result(stages, tmp_path, problem):
    case = '<testcase name="test_fixture"/>'
    xml = (
        f'<testsuites><testsuite failures="{int(problem == "failure")}" skipped="{int(problem == "skipped")}">'
        + ("" if problem == "empty" else case)
        + "</testsuite></testsuites>"
    )
    result = tmp_path / "competition/geolocation/results/cpu-01/conventions.xml"
    result.parent.mkdir(parents=True)
    result.write_text(xml)
    checked = {
        "run_id": "cpu-01",
        "commit": "a" * 40,
        "conventions_sha256": "0" * 64 if problem == "hash" else stages.sha256(result),
    }
    with pytest.raises(ValueError, match="CPU"):
        stages.verify_source(tmp_path, tmp_path, cpu_checks=checked)


@pytest.mark.parametrize("minutes", ["4", "241"])
def test_final_timeout_stays_within_stage_limits(monkeypatch, minutes):
    with patch.dict(sys.modules, {"modal": Mock(__version__="1.7.0")}):
        import modal_run  # noqa: PLC0415 -- no cloud connection needed for CLI validation.

    monkeypatch.setattr(
        sys, "argv", ["launcher", "final", "--run-id", "retry", "--adapter-run", "main", "--max-minutes", minutes]
    )
    with pytest.raises(SystemExit) as failure:
        modal_run.main()
    assert failure.value.code == 2


def test_failed_conventions_still_record_the_entry_suite(stages, tmp_path, monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return Mock(returncode=int("tests/cpu/conventions" in command))

    monkeypatch.setattr(stages.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="Source checks failed"):
        stages.verify_source(tmp_path, tmp_path)
    assert any("tests/cpu/conventions" in cmd for cmd in commands)
    assert "competition/geolocation" in commands[-1] and "--junitxml" in commands[-1]
