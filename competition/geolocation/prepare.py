"""Build a deterministic, geographically held-out OSV-5M subset from one public training shard."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageOps, features
from scoring import COUNTRIES, EARTH_RADIUS_KM

REVISION = "cff33609b56b54d8743b7ee7a416eb8433e9a681"
HUB = "https://huggingface.co/datasets/osv5m/osv5m"
SOURCES = {
    "train.csv": ("train.csv", "e227f37faf2102d97d10a60b0c78658e896e783b53081d0ca08eb73acdd10206"),
    "00.zip": ("images/train/00.zip", "d5e323b36ff953705942681ff0edeb47820158ab2d58e34218332624a4def254"),
}
TARGET = {"train": 4000, "dev": 300, "test": 600}
FRACTION = {"train": 0.6, "dev": 0.17, "test": 0.23}
BUFFER_KM = 25.0
SEED = "osv5m-geolocation-v1"
DCT = np.cos(np.pi * np.arange(8)[:, None] * (np.arange(32) + 0.5) / 32)


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rank(value):
    return hashlib.sha256(f"{SEED}/{value}".encode()).hexdigest()


def json_line(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def ensure_sources(directory, download):
    directory.mkdir(parents=True, exist_ok=True)
    for name, (remote, expected) in SOURCES.items():
        path = directory / name
        if download and not path.is_file():
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".part") as staging:
                subprocess.run(
                    [
                        "curl",
                        "--fail",
                        "--silent",
                        "--show-error",
                        "--location",
                        "--retry",
                        "2",
                        "--output",
                        staging.name,
                        f"{HUB}/resolve/{REVISION}/{remote}?download=true",
                    ],
                    check=True,
                )
                if sha_file(Path(staging.name)) != expected:
                    raise ValueError(f"Downloaded {name} failed its SHA256 check.")
                os.link(staging.name, path)
        elif not path.is_file() or sha_file(path) != expected:
            raise ValueError(f"Missing or incorrect {name}. Supply the pinned original or use --download.")


@dataclass(frozen=True)
class Frame:
    id: str
    country: str
    region: str
    latitude: float
    longitude: float
    creator: str
    username: str
    sequence: str


def metadata(path, members):
    rows = []
    missing = Counter()
    with path.open(newline="", encoding="utf-8") as stream:
        for item in csv.DictReader(stream):
            if item["id"] not in members:
                continue
            fields = [item[k].strip() for k in ("region", "creator_id", "creator_username", "sequence")]
            if any(v.casefold() in {"", "nan", "null", "none"} for v in fields):
                missing["missing_region_author_or_sequence"] += 1
                continue
            region, creator, username, sequence = fields
            if item["country"] not in COUNTRIES:
                missing["unrecognized_country"] += 1
                continue
            try:
                lat, lon = float(item["latitude"]), float(item["longitude"])
            except ValueError:
                missing["invalid_coordinates"] += 1
                continue
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                missing["invalid_coordinates"] += 1
                continue
            rows.append(
                Frame(
                    item["id"],
                    item["country"],
                    f"{item['country']}/{region}",
                    lat,
                    lon,
                    creator.removesuffix(".0"),
                    username,
                    sequence,
                )
            )
    if len({r.id for r in rows}) != len(rows):
        raise ValueError("Duplicate metadata ID")
    return rows, missing


def contributor_components(rows):
    """Connect every creator ID, case-folded username and capture sequence in the source cohort."""
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in rows:
        author = root(("creator", row.creator))
        for key in (("sequence", row.sequence), ("username", row.username.casefold())):
            parent[root(key)] = author
    return {row.creator: root(("creator", row.creator)) for row in rows}


def excluded_creators(rows, components, controls):
    by_id = {r.id: r for r in rows}
    blocked = set()
    for control in controls:
        row = by_id[control["source_image_id"]]
        if row.creator != control["creator_id"]:
            raise ValueError(f"Overlay control {row.id} belongs to a different creator")
        blocked.add(components[row.creator])
    return {creator for creator, group in components.items() if group in blocked}


def assign_splits(rows, components, blocked):
    """Hold out full administrative regions and keep linked contributor IDs, names and sequences together."""
    regions = defaultdict(Counter)
    for row in rows:
        regions[row.country][row.region] += 1
    region_split = {}
    for counts in regions.values():
        loads = Counter()
        for name in sorted(counts, key=lambda name: (-counts[name], rank(name))):
            split = min(FRACTION, key=lambda s: (2 * loads[s] + counts[name]) / FRACTION[s])
            loads[split] += counts[name]
            region_split[name] = split

    votes = defaultdict(Counter)
    for row in rows:
        votes[components[row.creator]][region_split[row.region]] += 1
    component_split = {group: max(FRACTION, key=lambda s: counts[s] / FRACTION[s]) for group, counts in votes.items()}
    groups = {s: defaultdict(list) for s in FRACTION}
    for row in rows:
        split = region_split[row.region]
        if row.creator not in blocked and split == component_split[components[row.creator]]:
            groups[split][row.country].append(row)
    return groups


def balanced_rows(by_country, countries):
    """Cycle among countries, taking the next candidate by deterministic hash within each country."""
    pending = deque(deque(sorted(by_country[c], key=lambda r: rank(r.id))) for c in sorted(countries, key=rank))
    while pending:
        group = pending.popleft()
        if group:
            yield group.popleft()
            if group:
                pending.append(group)


def sphere(frame):
    lat, lon = np.radians([frame.latitude, frame.longitude])
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def nearest_km(query, pool):
    if not len(pool):
        return math.inf
    return EARTH_RADIUS_KM * np.arccos(np.clip((pool @ query).max(), -1, 1))


def hash_bits(bits):
    return int.from_bytes(np.packbits(bits).tobytes(), byteorder="big")


def fingerprints(rgb):
    exact = hashlib.sha256(f"{rgb.size}/".encode() + rgb.tobytes()).hexdigest()
    gray = rgb.convert("L")
    small = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    coefficients = np.round(DCT @ small @ DCT.T, 4).ravel()[1:]
    phash = hash_bits(coefficients > np.median(coefficients))
    gradient = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
    dhash = hash_bits(gradient[:, 1:] > gradient[:, :-1])
    return exact, phash, dhash


def sanitized_image(source):
    with Image.open(io.BytesIO(source)) as raw:
        notices = {str(tag): str(raw.getexif()[tag]) for tag in (315, 33432) if tag in raw.getexif()}
        pixels = ImageOps.exif_transpose(raw).convert("RGB")
    width, height = pixels.size
    dx, dy = math.ceil(0.15 * width), math.ceil(0.15 * height)
    pixels = pixels.crop((dx, dy, width - dx, height - dy))
    pixels.thumbnail((768, 768), Image.Resampling.LANCZOS)
    clean = Image.frombytes("RGB", pixels.size, pixels.tobytes())
    encoded = io.BytesIO()
    clean.save(encoded, format="JPEG", quality=90, subsampling=2, optimize=False, progressive=False)
    data = encoded.getvalue()
    with Image.open(io.BytesIO(data)) as decoded:
        rgb = decoded.convert("RGB")
        exact, phash, dhash = fingerprints(rgb)
    return data, exact, phash, dhash, notices


def similar(phash, dhash, prior_hashes):
    return any((phash ^ p).bit_count() <= 6 or (dhash ^ d).bit_count() <= 4 for p, d in prior_hashes)


def audit(selected):
    counts = {}
    minimum = {}
    vectors = {}
    for split, rows in selected.items():
        vectors[split] = np.array([sphere(r) for r in rows])
        counts[split] = {
            "images": len(rows),
            "regions": dict(sorted(Counter(r.region for r in rows).items())),
            "countries": dict(sorted(Counter(r.country for r in rows).items())),
            "photographers": len({r.creator for r in rows}),
            "sequences": len({r.sequence for r in rows}),
        }
    for a, b in combinations(selected, 2):
        for attr in ("id", "creator", "username", "sequence", "region"):
            av = {str(getattr(r, attr)).casefold() for r in selected[a]}
            bv = {str(getattr(r, attr)).casefold() for r in selected[b]}
            if av & bv:
                raise ValueError(f"{a}/{b}: shared {attr}")
        nearest = min(nearest_km(v, vectors[b]) for v in vectors[a])
        if nearest < BUFFER_KM:
            raise ValueError(f"{a}/{b}: buffer violated")
        minimum[f"{a}/{b}"] = round(nearest, 3)
    return counts, minimum


def build(source, out):
    with zipfile.ZipFile(source / "00.zip") as archive:
        members = {Path(k).stem: k for k in archive.namelist() if k.endswith(".jpg")}
        if len(members) != len([k for k in archive.namelist() if k.endswith(".jpg")]):
            raise ValueError("Source archive contains duplicate IDs")
        rows, exclusions = metadata(source / "train.csv", members)
        eligible_count = len(rows)
        components = contributor_components(rows)
        controls_path = Path(__file__).with_name("overlay_exclusions.json")
        controls = json.loads(controls_path.read_text())
        if controls["source_revision"] != REVISION:
            raise ValueError("Overlay controls do not match the source revision")
        blocked = excluded_creators(rows, components, controls["confirmed"])
        groups = assign_splits(rows, components, blocked)
        exclusions["overlay_contributor_component"] = sum(r.creator in blocked for r in rows)
        rows = [r for r in rows if r.creator not in blocked]
        shutil.copyfile(controls_path, out / controls_path.name)
        countries = {
            c
            for c in groups["train"]
            if len(groups["train"][c]) >= 35 and len(groups["dev"][c]) >= 8 and len(groups["test"][c]) >= 14
        }
        if len(countries) < 12:
            raise ValueError(f"Only {len(countries)} countries have sufficient disjoint eligible pools")
        source_counts = Counter(r.country for r in rows if r.country in countries)
        cutoff = sorted(source_counts.values())[math.ceil(len(countries) / 4) - 1]
        selected = {s: [] for s in TARGET}
        entries = {s: [] for s in TARGET}
        credits = []
        hashes = []
        exacts = set()
        positions = {s: np.empty((n, 3)) for s, n in TARGET.items()}
        (out / "images").mkdir()
        for split in ("test", "dev", "train"):
            owners = Counter()
            sequences = Counter()
            for row in balanced_rows(groups[split], countries):
                if len(selected[split]) == TARGET[split]:
                    break
                if owners[row.creator] >= max(4, math.ceil(0.04 * TARGET[split])):
                    exclusions[f"{split}_creator_cap"] += 1
                    continue
                if sequences[row.sequence] >= (2 if split == "train" else 1):
                    exclusions[f"{split}_sequence_cap"] += 1
                    continue
                xyz = sphere(row)
                if any(
                    nearest_km(xyz, positions[s][: len(selected[s])]) < (1 if s == split else BUFFER_KM)
                    for s in TARGET
                ):
                    exclusions[f"{split}_spatial_buffer"] += 1
                    continue
                data, exact, phash, dhash, notices = sanitized_image(archive.read(members[row.id]))
                if exact in exacts or similar(phash, dhash, hashes):
                    exclusions[f"{split}_duplicate"] += 1
                    continue
                opaque = rank(f"image/{row.id}")[:24]
                relpath = f"images/{opaque}.jpg"
                with (out / relpath).open("xb") as stream:
                    stream.write(data)
                positions[split][len(selected[split])] = xyz
                selected[split].append(row)
                owners[row.creator] += 1
                sequences[row.sequence] += 1
                hashes.append((phash, dhash))
                exacts.add(exact)
                entries[split].append(
                    {
                        "id": opaque,
                        "image": relpath,
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "latitude": row.latitude,
                        "longitude": row.longitude,
                        "country": row.country,
                        "region": row.region,
                        "low_source_representation": source_counts[row.country] <= cutoff,
                    }
                )
                credits.append(
                    {
                        "id": opaque,
                        "source_image_id": row.id,
                        "sequence": row.sequence,
                        "creator_id": row.creator,
                        "creator_username": row.username,
                        "source_image_url": f"https://www.mapillary.com/app/?pKey={row.id}&focus=photo",
                        "creator_url": f"https://www.mapillary.com/app/user/{quote(row.username, safe='')}",
                        "source_rights_tags": notices,
                        "license": "https://creativecommons.org/licenses/by-sa/4.0/",
                    }
                )
            if len(selected[split]) != TARGET[split]:
                raise ValueError(f"{split} exhausted at {len(selected[split])}/{TARGET[split]} images")
    counts, minimum = audit(selected)
    if any(set(x["countries"]) != countries for x in counts.values()):
        raise ValueError("An included country is absent from a final split")
    digests = {}
    for filename, records in [(f"{s}.jsonl", records) for s, records in entries.items()] + [
        ("attribution.jsonl", credits)
    ]:
        path = out / filename
        path.write_text("".join(map(json_line, records)), encoding="utf-8")
        digests[filename] = sha_file(path)
    report = {
        "schema": 1,
        "release_version": 3,
        "overlay_exclusions_sha256": sha_file(controls_path),
        "excluded_overlay_creator_ids": sorted(blocked),
        "crop": "After orientation, discard ceil(0.15 * dimension) pixels at each edge before resizing and hashing.",
        "seed": SEED,
        "source": HUB,
        "source_revision": REVISION,
        "source_files": dict(SOURCES.values()),
        "manifest_sha256": digests,
        "source_shard_frames": len(members),
        "eligible_source_frames": eligible_count,
        "splits": counts,
        "minimum_cross_split_km": minimum,
        "geographic_buffer_km": BUFFER_KM,
        "overlap": {
            "creator_ids": 0,
            "usernames": 0,
            "sequence_ids": 0,
            "admin1_regions": 0,
            "source_ids": 0,
            "decoded_pixel_hashes": 0,
            "perceptual_matches": 0,
        },
        "near_duplicate_rule": "Across and within all splits: 63-bit median AC-DCT hash Hamming <= 6 OR 64-bit horizontal dHash Hamming <= 4.",
        "eligible_source_counts_by_included_country": dict(sorted(source_counts.items())),
        "low_source_representation_rule": "Eligible frames in the original shard at or below the nearest-rank 25th percentile among included countries, before sampling.",
        "low_source_representation_max_source_frames": cutoff,
        "exclusions": dict(sorted(exclusions.items())),
        "pillow": Image.__version__,
        "libjpeg_turbo": features.version_feature("libjpeg_turbo"),
        "numpy": np.__version__,
    }
    (out / "freeze.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return counts, minimum


def verify(directory, frozen=None):
    """Reopen every manifest and image, then audit the final serialized dataset independently."""
    receipt = json.loads((directory / "freeze.json").read_text())
    if frozen and receipt != json.loads(frozen.read_text()):
        raise ValueError("Local freeze.json differs from the committed freeze")
    if sha_file(directory / "overlay_exclusions.json") != receipt["overlay_exclusions_sha256"]:
        raise ValueError("Overlay exclusion manifest digest mismatch")
    blocked = set(receipt["excluded_overlay_creator_ids"])
    names = {f"{s}.jsonl" for s in TARGET} | {"attribution.jsonl"}
    if names != set(receipt["manifest_sha256"]):
        raise ValueError("Unexpected set of manifests")
    records = {}
    for name in sorted(names):
        path = directory / name
        if sha_file(path) != receipt["manifest_sha256"][name]:
            raise ValueError(f"Manifest digest mismatch for {name}")
        records[name] = [json.loads(line) for line in path.read_text().splitlines()]
    attributions = records["attribution.jsonl"]
    credits = {r["id"]: r for r in attributions}
    if len(credits) != len(attributions):
        raise ValueError("Duplicate attribution IDs")
    selected = {}
    seen_ids = set()
    exacts = set()
    hashes = []
    for split in TARGET:
        selected[split] = []
        for row in records[f"{split}.jsonl"]:
            image_id = row["id"]
            credit = credits[image_id]
            if credit["creator_id"] in blocked:
                raise ValueError(f"Known overlay source in release at {image_id}")
            if image_id != rank(f"image/{credit['source_image_id']}")[:24] or image_id in seen_ids:
                raise ValueError("Incorrect or repeated opaque ID")
            seen_ids.add(image_id)
            if row["image"] != f"images/{image_id}.jpg":
                raise ValueError("Unexpected model-facing image path")
            path = directory / row["image"]
            if sha_file(path) != row["sha256"]:
                raise ValueError(f"Image digest mismatch for {image_id}")
            with Image.open(path) as img:
                if (
                    img.format != "JPEG"
                    or img.mode != "RGB"
                    or img.getexif()
                    or set(img.info) - {"jfif", "jfif_version", "jfif_unit", "jfif_density"}
                ):
                    raise ValueError(f"Unexpected pixel format or metadata for {image_id}")
                exact, phash, dhash = fingerprints(img)
            if exact in exacts or similar(phash, dhash, hashes):
                raise ValueError(f"Duplicate or near duplicate at {image_id}")
            exacts.add(exact)
            hashes.append((phash, dhash))
            selected[split].append(
                Frame(
                    credit["source_image_id"],
                    row["country"],
                    row["region"],
                    row["latitude"],
                    row["longitude"],
                    credit["creator_id"],
                    credit["creator_username"],
                    credit["sequence"],
                )
            )
    if seen_ids != set(credits) or seen_ids != {p.stem for p in (directory / "images").iterdir()}:
        raise ValueError("Release pixels, split records and attribution disagree")
    counts, minimum = audit(selected)
    if counts != receipt["splits"] or minimum != receipt["minimum_cross_split_km"]:
        raise ValueError("Split counts or distances differ from freeze")
    return counts, minimum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Cache directory for train.csv and 00.zip")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the portable release")
    parser.add_argument("--download", action="store_true", help="Download missing pinned sources (5.44 GB total)")
    parser.add_argument("--verify-only", action="store_true", help="Read back and audit an existing release")
    parser.add_argument("--frozen", type=Path, help="Compare the complete release receipt with a trusted copy")
    args = parser.parse_args()
    if args.verify_only:
        counts, minimum = verify(args.output, args.frozen)
        sys.stdout.write(
            json_line(
                {"verified_images": sum(v["images"] for v in counts.values()), "minimum_cross_split_km": minimum}
            )
        )
        return
    if not args.source:
        parser.error("--source is required to prepare a release")
    if args.output.exists():
        parser.error("Output already exists. Choose a new directory.")
    ensure_sources(args.source, args.download)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".osv5m-", dir=args.output.parent))
    try:
        counts, minimum = build(args.source, staging)
        shutil.copyfile(Path(__file__).with_name("dataset_card.md"), staging / "README.md")
        if args.frozen:
            verify(staging, args.frozen)
        staging.rename(args.output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    sys.stdout.write(
        json_line({"counts": {s: v["images"] for s, v in counts.items()}, "minimum_cross_split_km": minimum})
    )


if __name__ == "__main__":
    main()
