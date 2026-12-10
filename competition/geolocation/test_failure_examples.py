"""Synthetic paired predictions exercise the preregistered illustration rules."""

import hashlib
import json
import math

import failure_examples
import pytest
from PIL import Image
from scoring import (
    BASE_MODEL,
    BASE_REVISION,
    EARTH_RADIUS_KM,
    MAX_NEW_TOKENS,
    MAX_PIXELS,
    MIN_PIXELS,
    PROMPT,
    format_answer,
)


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    data = tmp_path / "release"
    images = data / "images"
    images.mkdir(parents=True)
    reference = tmp_path / "submission"
    reference.mkdir()
    monkeypatch.setattr(failure_examples, "HERE", reference)
    right, wrong = format_answer("US", 0, 0), format_answer("CA", 1, 0)
    guesses = [(right, wrong), (right, wrong), (right, "invalid"), (wrong, wrong), (wrong, "invalid"), (wrong, wrong)]
    scenes, credits, labels = [], [], []
    predictions = {"base": [], "adapter": []}
    for i, (uid, pair) in enumerate(zip("abcdef", guesses, strict=True)):
        path = images / f"{uid}.jpg"
        Image.new("RGB", (9, 8), (20 * i, 80, 30)).save(path)
        image_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        scenes.append(
            {
                "id": uid,
                "image": f"images/{uid}.jpg",
                "sha256": image_hash,
                "region": "US/fixture",
                "country": "US",
                "latitude": 0,
                "longitude": 0,
            }
        )
        credits.append(
            {
                "id": uid,
                "source_image_id": f"fixture-{uid}",
                "creator_username": f"creator-{uid}",
                "source_image_url": f"https://example.org/image/{uid}",
                "license": "fixture-license",
                "creator_url": f"https://example.org/creator/{uid}",
                "source_rights_tags": {"Copyright": "original"},
            }
        )
        labels.append({"id": uid, "text_visibility": "readable" if uid == "f" else "little"})
        for role, raw in zip(predictions, pair, strict=True):
            predictions[role].append({"id": uid, "image_id": uid, "image_sha256": image_hash, "raw": raw})
    manifest, attribution, slices = (
        data / "test.jsonl",
        data / "attribution.jsonl",
        reference / "text_visibility.jsonl",
    )
    write_lines(manifest, scenes)
    write_lines(attribution, credits)
    write_lines(slices, labels)
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (manifest, attribution)}
    freeze = json.dumps({"source": "fixture", "source_revision": "a" * 40, "manifest_sha256": digests})
    for root in (data, reference):
        (root / "freeze.json").write_text(freeze)
    settings = {
        "manifest_sha256": digests["test.jsonl"],
        "split": "test",
        "seed": 17,
        "limit": None,
        "shuffle_images": False,
        "protocol": 1,
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "prompt": PROMPT,
        "enable_thinking": False,
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens": MAX_NEW_TOKENS,
        "min_pixels": MIN_PIXELS,
        "max_pixels": MAX_PIXELS,
        "dtype": "bfloat16",
        "attention": "flash_attention_2",
        "torch": "fixture",
        "transformers": "fixture",
        "gpu": "fixture",
    }
    models = {
        "base": {"id": BASE_MODEL, "revision": BASE_REVISION},
        "adapter": {
            "id": "fixture-adapter",
            "revision": None,
            "weights_sha256": "b" * 64,
            "config_sha256": "c" * 64,
            "verified_adapter_tensors": 1,
        },
    }
    for role in predictions:
        write_lines(
            tmp_path / f"{role}.jsonl", [{"settings": settings, "model": models[role]}, *reversed(predictions[role])]
        )
    return data, tmp_path / "base.jsonl", tmp_path / "adapter.jsonl", slices


def test_selects_ranked_distinct_cases_and_exports_unchanged_credited_images(inputs, tmp_path):
    out = tmp_path / "examples"
    report = failure_examples.select_examples(*inputs, output_dir=out)
    assert report == json.loads((out / "examples.json").read_text()) == failure_examples.select_examples(*inputs)
    loss, misses = (report["groups"][name] for name in failure_examples.GROUPS)
    assert loss["eligible_count"] == misses["eligible_count"] == 2
    assert [loss["example"]["id"], misses["example"]["id"]] == ["b", "e"]
    for example in (loss["example"], misses["example"]):
        uid = example["id"]
        assert (out / example["image"]).read_bytes() == (inputs[0] / f"images/{uid}.jpg").read_bytes()
        assert example["attribution"]["creator_username"] == f"creator-{uid}"
        assert example["attribution"]["source_rights_tags"] == {"Copyright": "original"}
    assert loss["example"]["base"]["distance_km"] == 0
    assert loss["example"]["adapter"]["guess"]["country"] == "CA"
    assert misses["example"]["adapter"]["guess"] is None
    assert misses["example"]["adapter"]["distance_km"] == math.pi * EARTH_RADIUS_KM
    with pytest.raises(FileExistsError):
        failure_examples.select_examples(*inputs, output_dir=out)


def test_reports_empty_groups_and_rejects_incomplete_or_incompatible_pairs(inputs):
    data, base, adapter, slices = inputs
    with pytest.raises(ValueError, match="unchanged base"):
        failure_examples.select_examples(data, adapter, base, slices)
    header, *rows = map(json.loads, adapter.read_text().splitlines())
    write_lines(adapter, [header, *(dict(row, raw=format_answer("US", 0, 0)) for row in rows)])
    report = failure_examples.select_examples(*inputs)
    assert list(report["groups"].values()) == [{"eligible_count": 0, "example": None}] * 2
    write_lines(adapter, [header, *rows[1:]])
    with pytest.raises(ValueError, match="missing predictions"):
        failure_examples.select_examples(*inputs)
    changed_runtime = dict(header, settings=dict(header["settings"], gpu="second fixture GPU"))
    write_lines(adapter, [changed_runtime, *rows])
    with pytest.raises(ValueError, match="matching settings"):
        failure_examples.select_examples(*inputs)
    header["settings"]["seed"] = 29
    write_lines(adapter, [header, *rows])
    with pytest.raises(ValueError, match="seed|settings"):
        failure_examples.select_examples(*inputs)
    base_header, *base_rows = map(json.loads, base.read_text().splitlines())
    base_header["settings"]["seed"] = 29
    write_lines(base, [base_header, *base_rows])
    with pytest.raises(ValueError, match="seed|settings"):
        failure_examples.select_examples(*inputs)


def test_rejects_changed_labels_credits_and_selected_jpeg_before_export(inputs, tmp_path):
    data, base, adapter, slices = inputs
    alternate = tmp_path / "other-slices.jsonl"
    alternate.write_text(slices.read_text().replace("little", "uncertain", 1))
    with pytest.raises(ValueError, match="blind annotations"):
        failure_examples.select_examples(data, base, adapter, alternate)
    image = data / "images/e.jpg"
    image.write_bytes(b"altered")
    out = tmp_path / "examples"
    with pytest.raises(ValueError, match="frozen JPEG"):
        failure_examples.select_examples(*inputs, output_dir=out)
    assert not out.exists()
    with (data / "attribution.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="attribution.jsonl: manifest digest differs"):
        failure_examples.select_examples(*inputs)
