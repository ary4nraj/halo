"""Screen frozen image pixels for burned-in coordinates with offline English Tesseract."""

import argparse
import hashlib
import io
import json
import os
import re
import sys
import threading
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tesserocr
from PIL import Image, ImageOps
from scoring import load_manifest, verify_manifest_digest

TESSDATA_SHA = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
CONTROL_ID = "482542013170022"
CONTROL_SHA = "007bc1a3c64b13802711c906e2537e98ade15caea05c5fa020a9badf61c7fcb6"
worker = threading.local()


def start_reader(tessdata):
    worker.api = tesserocr.PyTessBaseAPI(path=str(tessdata), lang="eng", psm=tesserocr.PSM.SPARSE_TEXT)
    worker.api.SetVariable("classify_enable_learning", "0")


def reasons_for_line(line, latitude, longitude):
    text = line.upper()
    reasons = set()
    if re.search(r"\b(?:GPS|GARMIN|LATITUDE|LONGITUDE)\b|\d\s*(?:KM\s*/\s*H|MPH)\b", text):
        reasons.add("telemetry label")
    digits = re.sub(r"[OI](?=\d)|(?<=\d)[OI]", lambda m: {"O": "0", "I": "1"}[m[0]], text)
    if re.search(r"(?<!\d)\d{1,3}[.,]\d{3,8}(?!\d)", digits):
        reasons.add("printed decimal with three or more fractional digits")
    if re.search(r"\d{1,3}\s*[°º]\s*\d{1,2}|[NSEW]\s*\d{1,3}[.,]\d{2,}", digits):
        reasons.add("degrees or compass coordinate")
    candidates = []
    for integer, fraction in re.findall(r"(?<!\d)(\d{1,3})[.,\s_]+(\d{3,8})(?!\d)", digits):
        candidates.append(float(integer + "." + fraction))
    for numeral in re.findall(r"(?<!\d)\d{5,10}(?!\d)", digits):
        candidates.extend(float(numeral[:k] + "." + numeral[k:]) for k in (1, 2, 3) if len(numeral) - k >= 3)
    if any(abs(value - abs(truth)) <= 0.02 for value in candidates for truth in (latitude, longitude)):
        reasons.add("numeric OCR within 0.02 degrees of a reference coordinate")
    return sorted(reasons)


def screen(data, latitude, longitude):
    with Image.open(io.BytesIO(data)) as source:
        gray = source.convert("L")
    w, h = gray.size
    edge = max(1, round(0.14 * h))
    bands = (("full", gray), ("top", gray.crop((0, 0, w, edge))), ("bottom", gray.crop((0, h - edge, w, h))))
    evidence = []
    worker.api.ClearAdaptiveClassifier()
    worker.api.SetPageSegMode(tesserocr.PSM.SPARSE_TEXT)
    for name, band in bands:
        if name != "full":
            band = band.resize((3 * band.width, 3 * band.height), Image.Resampling.LANCZOS)
        worker.api.SetImage(band)
        for line in worker.api.GetUTF8Text().splitlines():
            reasons = reasons_for_line(line, latitude, longitude)
            if reasons:
                evidence.append({"pass": name, "text": line, "reasons": reasons})
    # A small bright dashcam caption can be missed by sparse layout analysis.
    edge_line = max(1, round(0.05 * h))
    worker.api.SetPageSegMode(tesserocr.PSM.SINGLE_LINE)
    for side, xmin, xmax in (("left", 0, (w + 1) // 2), ("right", w // 2, w)):
        for margin, ymin, ymax in (("top", 0, edge_line), ("bottom", h - edge_line, h)):
            corner = gray.crop((xmin, ymin, xmax, ymax))
            corner = corner.resize((corner.width * 3, corner.height * 3), Image.Resampling.LANCZOS)
            worker.api.SetImage(corner.point(lambda p: 0 if p > 180 else 255))
            for line in worker.api.GetUTF8Text().splitlines():
                reasons = reasons_for_line(line, latitude, longitude)
                if reasons:
                    evidence.append({"pass": f"{margin}-{side}-caption", "text": line, "reasons": reasons})
    worker.api.Clear()
    return evidence


def verify_control(shard):
    with zipfile.ZipFile(shard) as archive, Image.open(io.BytesIO(archive.read(f"00/{CONTROL_ID}.jpg"))) as source:
        pixels = ImageOps.exif_transpose(source).convert("RGB")
        pixels.thumbnail((768, 768), Image.Resampling.LANCZOS)
        clean = Image.frombytes("RGB", pixels.size, pixels.tobytes())
    out = io.BytesIO()
    clean.save(out, format="JPEG", quality=90, subsampling=2, optimize=False, progressive=False)
    data = out.getvalue()
    if hashlib.sha256(data).hexdigest() != CONTROL_SHA:
        raise ValueError("retired uncropped positive control differs from its recorded image hash")
    evidence = screen(data, 37.362392459244, 139.85722344577)
    if not any("numeric OCR within 0.02 degrees of a reference coordinate" in piece["reasons"] for piece in evidence):
        raise ValueError(f"failed to detect the GPS coordinate on the positive control: {evidence}")
    return {"source_image_id": CONTROL_ID, "sha256": CONTROL_SHA, "evidence": evidence}


def check_row(job):
    root, split, row = job
    data = (root / row["image"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"incorrect image bytes in {split} for {row['id']}")
    evidence = screen(data, row["latitude"], row["longitude"])
    return {"split": split, "id": row["id"], "evidence": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--control-shard", required=True, type=Path, help="pinned OSV-5M images/train/00.zip")
    parser.add_argument("--tessdata", required=True, type=Path, help="directory containing pinned eng.traineddata")
    parser.add_argument("--output", required=True, type=Path, help="new JSONL file with one record per image")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if hashlib.sha256((args.tessdata / "eng.traineddata").read_bytes()).hexdigest() != TESSDATA_SHA:
        raise ValueError(
            "OCR weights differ from tessdata_fast eng.traineddata at commit 87416418657359cb625c412a48b6e1d6d41c29bd"
        )
    if os.environ.get("OMP_THREAD_LIMIT") != "1":
        raise ValueError("set OMP_THREAD_LIMIT=1 to limit each Tesseract worker to one OpenMP thread")
    start_reader(args.tessdata)
    control = verify_control(args.control_shard)
    jobs = []
    digests = {}
    for split in ("train", "dev", "test"):
        manifest = args.data_root / f"{split}.jsonl"
        digests[split] = verify_manifest_digest(manifest)
        jobs.extend((args.data_root, split, row) for row in load_manifest(manifest))
    counts, flagged = Counter(), Counter()
    with (
        args.output.open("x", encoding="utf-8") as log,
        ThreadPoolExecutor(
            max_workers=args.workers,
            initializer=start_reader,
            initargs=(args.tessdata,),
        ) as pool,
    ):
        for row in pool.map(check_row, jobs):
            counts[row["split"]] += 1
            flagged[row["split"]] += bool(row["evidence"])
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            if sum(counts.values()) % 100 == 0:
                log.flush()
    result = {
        "tesseract": tesserocr.tesseract_version().splitlines()[0],
        "tesserocr": tesserocr.__version__,
        "weights_sha256": TESSDATA_SHA,
        "manifest_sha256": digests,
        "positive_control": control,
        "images_checked": counts,
        "images_flagged": flagged,
        "diagnostic_log_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
