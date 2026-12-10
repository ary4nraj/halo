"""Check the public evaluator bootstrap without a Hub account or model weights."""

import hashlib
import json
import sys
from pathlib import Path

import pytest
import reproduce


@pytest.mark.parametrize("replace_freeze", [False, True])
def test_public_replay_uses_the_frozen_test_images(tmp_path, monkeypatch, replace_freeze):
    code = tmp_path / "evaluation"
    code.mkdir()
    image = "images/a.jpg"
    row = {
        "id": "a",
        "image": image,
        "sha256": "0" * 64,
        "country": "FR",
        "region": "FR/test",
        "latitude": 48.1,
        "longitude": 2.2,
    }
    manifest = json.dumps(row).encode() + b"\n"
    freeze = json.dumps({"manifest_sha256": {"test.jsonl": hashlib.sha256(manifest).hexdigest()}}).encode()
    (code / "freeze.json").write_bytes(freeze)
    monkeypatch.setattr(reproduce, "HERE", code)
    fetches = []

    def download(*, repo_id, repo_type, revision, local_dir, token, allow_patterns):
        assert (repo_id, repo_type, revision, token) == ("test/scenes", "dataset", "1" * 40, False)
        fetches.append(allow_patterns)
        if allow_patterns == ["freeze.json", "test.jsonl"]:
            (local_dir / "freeze.json").write_bytes(b"{}" if replace_freeze else freeze)
            (local_dir / "test.jsonl").write_bytes(manifest)

    launches = []
    monkeypatch.setattr(reproduce, "snapshot_download", download)
    monkeypatch.setattr(reproduce.subprocess, "run", lambda cmd, **kwargs: launches.append((cmd, kwargs)))
    output = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reproduce",
            "--dataset",
            "test/scenes",
            "--dataset-revision",
            "1" * 40,
            "--model",
            "test/adapter",
            "--revision",
            "2" * 40,
            "--seed",
            "17",
            "--output",
            str(output),
        ],
    )
    if replace_freeze:
        with pytest.raises(ValueError, match="frozen split"):
            reproduce.main()
        assert not launches
        assert len(fetches) == 1
    else:
        reproduce.main()
        assert fetches == [["freeze.json", "test.jsonl"], [image]]
        ((command, kwargs),) = launches
        assert command[1] == str(code / "evaluate.py")
        assert command[4:] == [
            "--split",
            "test",
            "--model",
            "test/adapter",
            "--seed",
            "17",
            "--output",
            str(output),
            "--revision",
            "2" * 40,
        ]
        assert kwargs["env"]["PYTHONPATH"] == str(Path.cwd())
        assert kwargs["env"]["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
