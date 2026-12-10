"""Development-motivated secondary diagnostic for a single Markdown fence around a location answer."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from scoring import load_manifest, load_predictions, score_answer, summarize, verify_manifest_digest

# Only a bare or JSON-labelled three-backtick block. Its contents still go through the strict parser.
FENCE = re.compile(r"[ \t\r\n]*```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```[ \t\r\n]*", re.I | re.S | re.ASCII)


def score_file(path, manifest, scenes):
    header, rows = load_predictions(path, manifest, scenes)
    if header["settings"]["limit"] is not None or header["settings"]["shuffle_images"]:
        raise ValueError("expected a complete split with its original image assignment")
    strict, diagnostic = [], []
    for scene, row in zip(scenes, rows, strict=True):
        raw = row["raw"]
        primary = score_answer(scene, raw)
        fence = FENCE.fullmatch(raw)
        strict.append(primary)
        diagnostic.append(score_answer(scene, fence[1]) if fence else primary)
    return header["settings"], {
        "model": header["model"],
        "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "strict": summarize(strict),
        "single_fence": summarize(diagnostic),
        "valid_answers_recovered": sum(s.invalid and not d.invalid for s, d in zip(strict, diagnostic, strict=True)),
    }


def report(manifest, baseline, candidate=None):
    verify_manifest_digest(manifest)
    if manifest.name not in ("dev.jsonl", "test.jsonl"):
        raise ValueError("expected a frozen dev.jsonl or test.jsonl")
    scenes = load_manifest(manifest)
    settings, base = score_file(baseline, manifest, scenes)
    result = {
        "diagnostic": "single_markdown_json_or_plain_fence",
        "count": len(scenes),
        "settings": settings,
        "baseline": base,
    }
    if candidate is not None:
        candidate_settings, tuned = score_file(candidate, manifest, scenes)
        if settings != candidate_settings:
            raise ValueError("generation or cohort settings differ between runs")
        result["candidate"] = tuned
        result["paired_candidate_minus_baseline_country_accuracy"] = {
            key: tuned[key]["country_accuracy"] - base[key]["country_accuracy"] for key in ("strict", "single_fence")
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, help="paired predictions for the same split and seed")
    args = parser.parse_args()
    sys.stdout.write(
        json.dumps(report(args.manifest, args.baseline, args.candidate), allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
