"""Combine frozen test predictions across the three registered paired evaluation seeds."""

import argparse
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles

from scoring import (
    BASE_MODEL,
    BASE_REVISION,
    MAX_NEW_TOKENS,
    MAX_PIXELS,
    MIN_PIXELS,
    PROMPT,
    add_slices,
    load_manifest,
    load_predictions,
    score_answer,
    verify_manifest_digest,
)

SEEDS = (17, 29, 43)
BOOTSTRAP_SEED = 6941
DRAWS = 2000
FREEZE = Path(__file__).with_name("freeze.json")


def summarize_cohort(indices, scenes, raw, hits):
    accuracies = {}
    changed = {}
    for role in ("base", "adapter"):
        accuracies[role] = [mean(seed[i] for i in indices) for seed in hits[role]]
        changed[role] = sum(len({seed[i] for seed in raw[role]}) > 1 for i in indices)

    blocks = defaultdict(list)
    for i in indices:
        delta = sum(ad[i] - ba[i] for ad, ba in zip(hits["adapter"], hits["base"], strict=True)) / len(SEEDS)
        blocks[scenes[i]["region"]].append(delta)
    interval = None
    if len(blocks) >= 2:
        totals = [(sum(blocks[region]), len(blocks[region])) for region in sorted(blocks)]
        rng = random.Random(BOOTSTRAP_SEED)
        draws = []
        for _ in range(DRAWS):
            selected = rng.choices(totals, k=len(totals))
            draws.append(sum(value for value, _ in selected) / sum(count for _, count in selected))
        percentiles = quantiles(draws, n=40, method="inclusive")
        interval = [percentiles[0], percentiles[-1]]
    by_model = {role: mean(values) for role, values in accuracies.items()}
    return {
        "scene_count": len(indices),
        "region_count": len(blocks),
        "country_accuracy_by_seed": {
            str(seed): {role: values[j] for role, values in accuracies.items()} for j, seed in enumerate(SEEDS)
        },
        "mean_country_accuracy": by_model,
        "adapter_minus_base_country_accuracy": by_model["adapter"] - by_model["base"],
        "paired_region_bootstrap_95pct": interval,
        "scenes_with_changed_raw_answer": changed,
    }


def validate_test_header(header, role, seed, filename):
    """Require the registered settings and the expected model role for a final test run."""
    expected_settings = {
        "protocol": 1,
        "split": "test",
        "limit": None,
        "shuffle_images": False,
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
    }
    settings = header["settings"]
    if settings["seed"] != seed or any(k not in settings or settings[k] != v for k, v in expected_settings.items()):
        raise ValueError(f"{filename}: seed or settings differ from the registered protocol")
    if not all(isinstance(settings.get(k), str) and settings[k] for k in ("torch", "transformers", "gpu")):
        raise ValueError(f"{filename}: missing runtime settings")
    model = header["model"]
    if role == "base" and model != {"id": BASE_MODEL, "revision": BASE_REVISION}:
        raise ValueError(f"{filename}: expected the pinned, unchanged base")
    if role == "adapter" and (
        not model.get("id")
        or model["id"] == BASE_MODEL
        or not all(re.fullmatch(r"[0-9a-f]{64}", model.get(k, "")) for k in ("weights_sha256", "config_sha256"))
        or "revision" not in model
        or (model["revision"] is not None and not re.fullmatch(r"[0-9a-f]{40}", model["revision"]))
        or type(model.get("verified_adapter_tensors")) is not int
        or model["verified_adapter_tensors"] < 1
    ):
        raise ValueError(f"{filename}: expected a verified adapter descriptor")


def summarize_repeats(manifest, directory, slices=None):
    digest = verify_manifest_digest(manifest)
    if manifest.name != "test.jsonl" or digest != json.loads(FREEZE.read_bytes())["manifest_sha256"]["test.jsonl"]:
        raise ValueError("the manifest must match the submitted frozen test split")
    scenes = load_manifest(manifest)
    if slices is not None:
        add_slices(scenes, slices)
    raw, hits, models, hashes = defaultdict(list), defaultdict(list), {}, {}
    common = None
    for role in ("base", "adapter"):
        expected_files = {f"{role}-{seed}.jsonl" for seed in SEEDS}
        if {path.name for path in directory.glob(f"{role}-*.jsonl")} != expected_files:
            raise ValueError(f"expected exactly the three {role} prediction files for seeds {SEEDS}")
        for seed in SEEDS:
            path = directory / f"{role}-{seed}.jsonl"
            header, rows = load_predictions(path, manifest, scenes)
            settings = dict(header["settings"])
            validate_test_header(header, role, seed, path.name)
            settings.pop("seed")
            if common is None:
                common = settings
            elif settings != common:
                raise ValueError(f"{path.name}: settings differ across predictions")
            model = header["model"]
            if models.setdefault(role, model) != model:
                raise ValueError(f"{path.name}: model descriptor differs across seeds")
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            raw[role].append([row["raw"] for row in rows])
            hits[role].append(
                [score_answer(scene, row["raw"]).correct_country for scene, row in zip(scenes, rows, strict=True)]
            )

    groups = defaultdict(list)
    for i, scene in enumerate(scenes):
        for key in ("low_source_representation", "text_visibility"):
            if key in scene:
                groups[f"{key}={scene[key]}"].append(i)
    return {
        "seeds": list(SEEDS),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_repeats": DRAWS,
        "models": models,
        "settings": common,
        "prediction_files_sha256": hashes,
        "slice_annotations_sha256": hashlib.sha256(slices.read_bytes()).hexdigest() if slices is not None else None,
        **summarize_cohort(range(len(scenes)), scenes, raw, hits),
        "slices": {label: summarize_cohort(indices, scenes, raw, hits) for label, indices in sorted(groups.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="frozen test.jsonl")
    parser.add_argument(
        "--final-dir", type=Path, required=True, help="directory containing all six raw prediction files"
    )
    parser.add_argument("--slices", type=Path, help="frozen scene text annotations")
    args = parser.parse_args()
    report = summarize_repeats(args.manifest, args.final_dir, args.slices)
    sys.stdout.write(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
