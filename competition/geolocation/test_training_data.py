"""CPU checks for the Halo training dataset and its release boundary."""

import hashlib
import json
import sys

import pytest
from datasets import load_from_disk
from PIL import Image
from scoring import PROMPT, format_answer
from training_data import main, sft_rows


def source_row(root, scene):
    relative = f"images/{scene}.jpg"
    file = root / relative
    Image.new("RGB", (16, 16), (ord(scene), 100, 200)).save(file)
    return {
        "id": scene,
        "image": relative,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "country": "FI",
        "region": "FI/Uusimaa",
        "latitude": 60.171,
        "longitude": 24.942,
    }


def test_converter_preserves_held_out_dev_and_omits_side_information(tmp_path, monkeypatch):
    (tmp_path / "images").mkdir()
    digests = {}
    for split, scene in [("train", "a"), ("dev", "b")]:
        path = tmp_path / f"{split}.jsonl"
        path.write_text(json.dumps(source_row(tmp_path, scene)) + "\n")
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "freeze.json").write_text(json.dumps({"manifest_sha256": digests}))
    output = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv", ["train", "--data-root", str(tmp_path), "--output", str(output), "--train-limit", "1"]
    )
    main()
    ds = load_from_disk(output)
    assert set(ds) == {"train", "validation"}
    for split, scene in [("train", "a"), ("validation", "b")]:
        assert len(ds[split]) == 1
        assert ds[split][0] == {
            "images": [str(tmp_path / f"images/{scene}.jpg")],
            "prompt": [
                {"role": "user", "content": PROMPT},
                {"role": "assistant", "content": format_answer("FI", 60.171, 24.942)},
            ],
        }


def test_rejects_unknown_image_name_and_replaced_bytes(tmp_path):
    (tmp_path / "images").mkdir()
    row = source_row(tmp_path, "a")
    with pytest.raises(ValueError, match="opaque"):
        sft_rows(tmp_path, [dict(row, image="images/helsinki.jpg")])
    (tmp_path / row["image"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="contents"):
        sft_rows(tmp_path, [row])
