"""Select and credit the two preregistered seed-17 test examples for the writeup."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from scoring import add_slices, load_manifest, load_predictions, parse_prediction, score_answer, verify_manifest_digest
from summarize_repeats import validate_test_header

HERE = Path(__file__).resolve().parent
GROUPS = ("adapter_lost_correct_country_both_valid", "little_text_both_missed_country")
IMAGE_CHANGES = (
    "We apply the same transform to every image. It corrects orientation, converts to RGB, removes 15% from each "
    "of the four edges (rounding up to whole pixels), limits the remaining longest side to 768 pixels, removes "
    "embedded metadata and re-encodes as JPEG."
)


def select_examples(data_root, baseline, candidate, slices, output_dir=None):
    root = data_root.resolve(strict=True)
    manifest = root / "test.jsonl"
    credits_path = root / "attribution.jsonl"
    if (root / "freeze.json").read_bytes() != (HERE / "freeze.json").read_bytes():
        raise ValueError("dataset freeze differs from the submitted release")
    if slices.read_bytes() != (HERE / "text_visibility.jsonl").read_bytes():
        raise ValueError("text labels differ from the submitted blind annotations")
    manifest_digest = verify_manifest_digest(manifest)
    verify_manifest_digest(credits_path)
    scenes = load_manifest(manifest)
    add_slices(scenes, slices)
    base_header, base_rows = load_predictions(baseline, manifest, scenes)
    adapter_header, adapter_rows = load_predictions(candidate, manifest, scenes)
    validate_test_header(base_header, "base", 17, baseline.name)
    validate_test_header(adapter_header, "adapter", 17, candidate.name)
    if base_header["settings"] != adapter_header["settings"]:
        raise ValueError("use matching settings for the two complete seed-17 test runs")
    groups = {group: [] for group in GROUPS}
    for scene, base_row, adapter_row in zip(scenes, base_rows, adapter_rows, strict=True):
        before = score_answer(scene, base_row["raw"])
        after = score_answer(scene, adapter_row["raw"])
        if before.correct_country and not after.correct_country and not after.invalid:
            groups[GROUPS[0]].append((scene, base_row, adapter_row, before, after))
        if scene.get("text_visibility") == "little" and not before.correct_country and not after.correct_country:
            groups[GROUPS[1]].append((scene, base_row, adapter_row, before, after))

    credits = {row["id"]: row for row in map(json.loads, credits_path.read_text(encoding="utf-8").splitlines())}
    release = json.loads((HERE / "freeze.json").read_bytes())
    report = {
        "seed": 17,
        "ranking": "ascending SHA256 of UTF-8 halo-example-17/<id>",
        "test_count": len(scenes),
        "test_manifest_sha256": manifest_digest,
        "text_annotations_sha256": hashlib.sha256(slices.read_bytes()).hexdigest(),
        "input_predictions_sha256": {
            role: hashlib.sha256(path.read_bytes()).hexdigest()
            for role, path in (("base", baseline), ("adapter", candidate))
        },
        "models": {"base": base_header["model"], "adapter": adapter_header["model"]},
        "source": release["source"],
        "source_revision": release["source_revision"],
        "historical_license_notice": "The original OSV-5M datasheet cites CC BY-SA 2.0 for the underlying imagery.",
        "image_changes": IMAGE_CHANGES,
        "distance_rule": "An invalid answer receives the antipodal distance penalty and its guess is null.",
        "groups": {},
    }
    chosen = set()
    exports = {}
    for group, matches in groups.items():
        result = {"eligible_count": len(matches), "example": None}
        report["groups"][group] = result
        ranked = sorted(matches, key=lambda item: hashlib.sha256(f"halo-example-17/{item[0]['id']}".encode()).digest())
        first = next((item for item in ranked if item[0]["id"] not in chosen), None)
        if first is None:
            continue
        scene, base_row, adapter_row, before, after = first
        chosen.add(scene["id"])
        path = (root / scene["image"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("selected image resolves outside the dataset root")
        image = path.read_bytes()
        if hashlib.sha256(image).hexdigest() != scene["sha256"]:
            raise ValueError(f"selected image differs from the frozen JPEG for {scene['id']}")
        filename = Path(scene["image"]).name
        exports[filename] = image
        example = {
            "id": scene["id"],
            "image": filename,
            "image_sha256": scene["sha256"],
            "reference": {key: scene[key] for key in ("country", "latitude", "longitude", "region")},
            "text_visibility": scene.get("text_visibility"),
            "attribution": credits[scene["id"]],
        }
        for role, raw, outcome in (("base", base_row["raw"], before), ("adapter", adapter_row["raw"], after)):
            example[role] = {
                "raw": raw,
                "guess": parse_prediction(raw),
                "invalid": outcome.invalid,
                "distance_km": outcome.distance_km,
            }
        result["example"] = example

    if output_dir is not None:
        if output_dir.exists():
            raise FileExistsError(f"use a new example directory: {output_dir}")
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output_dir.parent) as tmp:
            bundle = Path(tmp) / "examples"
            bundle.mkdir()
            for name, image in exports.items():
                (bundle / name).write_bytes(image)
            (bundle / "examples.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            bundle.rename(output_dir)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, required=True, help="frozen release with test.jsonl, attribution and images"
    )
    parser.add_argument("--baseline", type=Path, required=True, help="raw base predictions for seed 17")
    parser.add_argument("--candidate", type=Path, required=True, help="raw selected-adapter predictions for seed 17")
    parser.add_argument("--slices", type=Path, default=HERE / "text_visibility.jsonl")
    parser.add_argument("--output-dir", type=Path, help="new directory for verified JPEGs and examples.json")
    args = parser.parse_args()
    report = select_examples(args.data_root, args.baseline, args.candidate, args.slices, args.output_dir)
    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
