"""Exercise the public replay command without model inference, a Hub account or a network connection."""

import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from scoring import BASE_MODEL, BASE_REVISION


@pytest.fixture
def stages():
    source = Path(__file__).with_name("stages.py")
    spec = importlib.util.spec_from_file_location("verify_stages_fixture", source)
    module = importlib.util.module_from_spec(spec)
    # The Modal worker also imports GPU dependencies for stages unrelated to public replay.
    with patch.dict(sys.modules, {name: Mock() for name in ("torch", "safetensors", "halo")}):
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("label", ["base", "adapter"])
def test_public_command_fetches_pinned_files_and_preserves_raw_outputs(stages, tmp_path, monkeypatch, label):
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
        f"record = {{'settings':{{'seed':17}},'model':{{'id':args['--model'],'revision':args.get('--revision','{BASE_REVISION}')}}}}\n"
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
    ref = final / f"{label}-17.jsonl"
    ref.write_text(json.dumps({"settings": {"seed": 17}, "model": {"id": "local", "revision": None}}) + "\n" + body)
    monkeypatch.setenv("FIXTURE_BODY", body)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    monkeypatch.setenv("PATH", str(cli.parent), prepend=os.pathsep)
    monkeypatch.setenv("FIXTURE_PUBLICATION", str(published))
    monkeypatch.setenv("HF_TOKEN", "test-only")
    result = stages.public_replay(run, clean, cfg, label, final)
    receipt = json.loads((run / f"public-{label}-command.json").read_bytes())
    assert receipt["returncode"] == 0 and receipt["raw_sha256"] == stages.sha256(result)
    assert receipt["log_sha256"] == stages.sha256(run / f"public-{label}.txt")
    assert receipt["elapsed_seconds"] > 0
    assert result.read_text().splitlines()[1] == body.strip()
    # A matching prefix with a missing row is a failure on the full public rerun.
    with ref.open("a") as stream:
        stream.write(body)
    with pytest.raises(ValueError, match="prediction bytes"):
        stages.verify_public_output(
            ref,
            result,
            BASE_MODEL if label == "base" else "test/adapter",
            BASE_REVISION if label == "base" else "2" * 40,
        )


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
