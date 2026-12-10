"""Frozen country and coordinate evaluation for the Halo street-scene task."""

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

BASE_MODEL = "Qwen/Qwen3.5-9B"
BASE_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
PROMPT = (
    "Estimate where this street scene was photographed. Return only a JSON object with the keys "
    "country, latitude, and longitude. Use an uppercase ISO 3166-1 alpha-2 country code and signed "
    "decimal degrees, rounded to one decimal place."
)
MIN_PIXELS = 65_536
MAX_PIXELS = 262_144
MAX_NEW_TOKENS = 64
EARTH_RADIUS_KM = 6371.0088
# ISO 3166-1 alpha-2, frozen for this evaluation. Reserved and user-assigned codes are excluded.
COUNTRIES = frozenset(
    """
AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR BS BT BV BW BY BZ
CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ DE DJ DK DM DO DZ EC EE EG EH ER ES ET FI FJ FK FM FO FR
GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY HK HM HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO
JP KE KG KH KI KM KN KP KR KW KY KZ LA LB LC LI LK LR LS LT LU LV LY MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR
MS MT MU MV MW MX MY MZ NA NC NE NF NG NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE RO
RS RU RW SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ TC TD TF TG TH TJ TK TL TM TN TO TR TT TV
TW TZ UA UG UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT ZA ZM ZW
""".split()
)


def _validate_location(country, latitude, longitude):
    if not isinstance(country, str) or country not in COUNTRIES:
        raise ValueError("expected an assigned uppercase ISO 3166-1 alpha-2 country code")
    for name, value, bound in (("latitude", latitude, 90), ("longitude", longitude, 180)):
        if type(value) not in (int, float) or not -bound <= value <= bound:
            raise ValueError(f"{name} must be a finite number in [{-bound}, {bound}]")


def format_answer(country, latitude, longitude):
    """Render training targets. Distance scoring always uses the original reference coordinates."""
    _validate_location(country, latitude, longitude)
    return json.dumps(
        {"country": country, "latitude": round(float(latitude), 1), "longitude": round(float(longitude), 1)},
        ensure_ascii=True,
        separators=(",", ":"),
    )


def model_messages(prompt=PROMPT):
    """The generation template sees one image placeholder and the same question for every scene."""
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]


def image_assignment(scenes, shuffle, seed):
    if not shuffle:
        return scenes
    if len(scenes) < 2:
        raise ValueError("the wrong-image control requires at least two scenes")
    order = list(range(len(scenes)))
    random.Random(seed).shuffle(order)
    assigned = list(scenes)
    for i, index in enumerate(order):
        assigned[index] = scenes[order[(i + 1) % len(order)]]
    return assigned


def verify_manifest_digest(manifest):
    expected = json.loads((manifest.parent / "freeze.json").read_text(encoding="utf-8"))["manifest_sha256"]
    observed = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if expected.get(manifest.name) != observed:
        raise ValueError(f"{manifest.name}: manifest digest differs from freeze.json")
    return observed


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def parse_prediction(raw):
    try:
        answer = json.loads(raw, object_pairs_hook=_unique_keys)
        if not isinstance(answer, dict) or set(answer) != {"country", "latitude", "longitude"}:
            return None
        _validate_location(**answer)
    except (TypeError, ValueError, RecursionError):
        return None
    return answer


def load_manifest(path):
    scenes = []
    ids = set()
    images = set()
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line, object_pairs_hook=_unique_keys)
            for key in ("id", "region", "image"):
                if not isinstance(row[key], str) or not row[key].strip():
                    raise ValueError(f"missing {key}")
            _validate_location(row["country"], row["latitude"], row["longitude"])
            if not isinstance(row["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"]):
                raise ValueError("invalid image sha256")
            image_path = Path(row["image"])
            if image_path.is_absolute() or ".." in image_path.parts:
                raise ValueError("image must be a relative path below the dataset root")
            if row["id"] in ids or row["image"] in images:
                raise ValueError("duplicate scene identifier or image path")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}:{index}: {error}") from error
        scenes.append(row)
        ids.add(row["id"])
        images.add(row["image"])
    if not scenes:
        raise ValueError(f"empty evaluation manifest: {path}")
    return scenes


def great_circle_km(lat1, lon1, lat2, lon2):
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1.0, max(0.0, a))))


@dataclass(frozen=True)
class Outcome:
    correct_country: bool
    distance_km: float
    invalid: bool


def score_answer(scene, raw):
    answer = parse_prediction(raw)
    if answer is None:
        return Outcome(False, math.pi * EARTH_RADIUS_KM, True)
    distance = great_circle_km(scene["latitude"], scene["longitude"], answer["latitude"], answer["longitude"])
    return Outcome(answer["country"] == scene["country"], distance, False)


def summarize(outcomes):
    count = len(outcomes)
    if count == 0:
        raise ValueError("cannot score an empty cohort")
    return {
        "country_accuracy": sum(row.correct_country for row in outcomes) / count,
        "median_error_km": median(row.distance_km for row in outcomes),
        "within_200_km": sum(row.distance_km <= 200 for row in outcomes) / count,
        "invalid_rate": sum(row.invalid for row in outcomes) / count,
    }


def _slice_indices(scenes):
    groups = defaultdict(list)
    for index, scene in enumerate(scenes):
        for field in ("country", "region", "text_visibility", "low_source_representation"):
            value = scene.get(field)
            if value is not None:
                groups[f"{field}={value}"].append(index)
    return groups


def score_report(scenes, outcomes):
    if len(scenes) != len(outcomes):
        raise ValueError("outcomes do not cover the entire cohort")
    valid_distances = [row.distance_km for row in outcomes if not row.invalid]
    return {
        "count": len(scenes),
        "region_count": len({s["region"] for s in scenes}),
        "metrics": summarize(outcomes),
        "valid_only_distance": {
            "count": len(valid_distances),
            "median_km": median(valid_distances) if valid_distances else None,
        },
        "slices": {
            label: {
                "count": len(indices),
                "region_count": len({scenes[i]["region"] for i in indices}),
                **summarize([outcomes[i] for i in indices]),
            }
            for label, indices in sorted(_slice_indices(scenes).items())
        },
    }


def _deltas(before, after):
    a = summarize(before)
    b = summarize(after)
    return {key: b[key] - a[key] for key in a}


def _percentile(sorted_values, fraction):
    offset = (len(sorted_values) - 1) * fraction
    low = int(offset)
    return sorted_values[low] + (offset - low) * (sorted_values[math.ceil(offset)] - sorted_values[low])


def paired_report(scenes, baseline, candidate, repeats, seed):
    if any(len(side) != len(scenes) for side in (baseline, candidate)):
        raise ValueError("both models must cover the entire evaluation cohort")
    if repeats < 2:
        raise ValueError("bootstrap requires at least two resamples")
    blocks = defaultdict(list)
    for i, scene in enumerate(scenes):
        blocks[scene["region"]].append(i)
    groups = [blocks[key] for key in sorted(blocks)]
    delta = _deltas(baseline, candidate)
    jointly_valid = [not (a.invalid or b.invalid) for a, b in zip(baseline, candidate, strict=True)]
    valid_indices = [i for i, valid in enumerate(jointly_valid) if valid]
    valid_blocks = len({scenes[i]["region"] for i in valid_indices})
    country_change = [
        int(b.correct_country) - int(a.correct_country) for a, b in zip(baseline, candidate, strict=True)
    ]
    transitions = Counter((a.invalid, b.invalid) for a, b in zip(baseline, candidate, strict=True))
    valid_draws = []
    intervals = None
    if len(groups) >= 2:
        draws = {key: [] for key in delta}
        rng = random.Random(seed)
        for _ in range(repeats):
            indices = [i for group in rng.choices(groups, k=len(groups)) for i in group]
            diffs = _deltas([baseline[i] for i in indices], [candidate[i] for i in indices])
            keep = [i for i in indices if jointly_valid[i]]
            if keep:
                valid_draws.append(sum(country_change[i] for i in keep) / len(keep))
            for key, value in diffs.items():
                draws[key].append(value)
        intervals = {}
        for key, values in draws.items():
            values.sort()
            intervals[key] = [_percentile(values, 0.025), _percentile(values, 0.975)]
    return {
        "baseline": score_report(scenes, baseline),
        "candidate": score_report(scenes, candidate),
        "candidate_minus_baseline": delta,
        "region_count": len(groups),
        "bootstrap_repeats": repeats,
        "bootstrap_seed": seed,
        "paired_region_bootstrap_95pct": intervals,
        "output_validity_transitions": {
            "both_valid": transitions[False, False],
            "both_invalid": transitions[True, True],
            "baseline_invalid_to_candidate_valid": transitions[True, False],
            "baseline_valid_to_candidate_invalid": transitions[False, True],
        },
        "jointly_valid_country_diagnostic": {
            "count": len(valid_indices),
            "region_count": valid_blocks,
            "baseline_accuracy": sum(baseline[i].correct_country for i in valid_indices) / len(valid_indices)
            if valid_indices
            else None,
            "candidate_accuracy": sum(candidate[i].correct_country for i in valid_indices) / len(valid_indices)
            if valid_indices
            else None,
            "candidate_minus_baseline": sum(country_change[i] for i in valid_indices) / len(valid_indices)
            if valid_indices
            else None,
            "paired_region_bootstrap_95pct": [_percentile(sorted(valid_draws), q) for q in (0.025, 0.975)]
            if valid_blocks >= 2 and valid_draws
            else None,
            "nonempty_resamples": len(valid_draws),
        },
    }


def load_predictions(path, manifest, scenes):
    with path.open(encoding="utf-8") as stream:
        header = json.loads(stream.readline(), object_pairs_hook=_unique_keys)
        settings = header["settings"]
        if settings["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
            raise ValueError(f"{path}: predictions do not match the manifest digest")
        limit = settings["limit"]
        if settings["split"] != manifest.stem or (manifest.stem != "dev" and settings["shuffle_images"]):
            raise ValueError(f"{path}: split or image-control setting differs from the evaluation cohort")
        if limit is not None and (manifest.stem != "dev" or type(limit) is not int or not 0 < limit <= len(scenes)):
            raise ValueError(f"{path}: invalid development subset")
        cohort = scenes[:limit]
        expected = {
            row["id"]: image
            for row, image in zip(
                cohort, image_assignment(cohort, settings["shuffle_images"], settings["seed"]), strict=True
            )
        }
        records = {}
        for line in stream:
            record = json.loads(line, object_pairs_hook=_unique_keys)
            uid = record["id"]
            if uid not in expected or uid in records:
                raise ValueError(f"{path}: unexpected or duplicate prediction for {uid}")
            if not isinstance(record["raw"], str) or not re.fullmatch(r"[a-f0-9]{64}", record["image_sha256"]):
                raise ValueError(f"{path}: malformed prediction for {uid}")
            if (record["image_id"], record["image_sha256"]) != (expected[uid]["id"], expected[uid]["sha256"]):
                raise ValueError(f"{path}: image ID or digest differs from the declared assignment for {uid}")
            records[uid] = record
        if records.keys() != expected.keys():
            raise ValueError(f"{path}: missing predictions ({len(records)}/{len(expected)})")
    return header, [records[uid] for uid in expected]


def add_slices(scenes, annotations):
    by_id = {row["id"]: row for row in scenes}
    seen = set()
    for line in annotations.read_text(encoding="utf-8").splitlines():
        row = json.loads(line, object_pairs_hook=_unique_keys)
        if set(row) != {"id", "text_visibility"} or row["id"] not in by_id or row["id"] in seen:
            raise ValueError(f"{annotations}: unknown, duplicate or malformed annotation")
        if not isinstance(row["text_visibility"], str) or not row["text_visibility"].strip():
            raise ValueError(f"{annotations}: missing text_visibility")
        by_id[row["id"]]["text_visibility"] = row["text_visibility"]
        seen.add(row["id"])
    if not seen:
        raise ValueError(f"{annotations}: empty annotations")


def compare_files(manifest, baseline_file, candidate_file, repeats, seed, slices=None):
    verify_manifest_digest(manifest)
    scenes = load_manifest(manifest)
    if slices is not None:
        add_slices(scenes, slices)
    base, base_rows = load_predictions(baseline_file, manifest, scenes)
    tuned, tuned_rows = load_predictions(candidate_file, manifest, scenes)
    if base["settings"] != tuned["settings"]:
        raise ValueError("generation or cohort settings differ between runs")
    for left, right in zip(base_rows, tuned_rows, strict=True):
        if (left["image_id"], left["image_sha256"]) != (right["image_id"], right["image_sha256"]):
            raise ValueError(f"image bytes or assignment differ for {left['id']}")
    cohort = scenes[: len(base_rows)]
    before = [score_answer(scene, row["raw"]) for scene, row in zip(cohort, base_rows, strict=True)]
    after = [score_answer(scene, row["raw"]) for scene, row in zip(cohort, tuned_rows, strict=True)]
    return {
        "baseline_model": base["model"],
        "candidate_model": tuned["model"],
        "settings": base["settings"],
        "slice_annotations_sha256": hashlib.sha256(slices.read_bytes()).hexdigest() if slices is not None else None,
        **paired_report(cohort, before, after, repeats, seed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--bootstrap-seed", type=int, default=6941)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--slices", type=Path, help="optional frozen JSONL subset of {id, text_visibility}")
    args = parser.parse_args()
    report = compare_files(
        args.manifest, args.baseline, args.candidate, args.bootstrap_reps, args.bootstrap_seed, args.slices
    )
    sys.stdout.write(json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
