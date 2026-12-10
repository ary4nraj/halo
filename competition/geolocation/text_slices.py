"""Choose a blind sample for readable-text annotation and attach the reviewed labels."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def sample(manifest):
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    return sorted(rows, key=lambda row: hashlib.sha256(f"halo-text-v1/{row['id']}".encode()).digest())[:96]


def write_sheets(rows, root, output):
    """Render anonymous, numbered scenes without their geographic labels."""
    output.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(rows), 6):
        sheet = Image.new("RGB", (1024, 1104), "white")
        draw = ImageDraw.Draw(sheet)
        for offset, row in enumerate(rows[start : start + 6]):
            with Image.open(root / row["image"]) as image:
                thumb = ImageOps.contain(image.convert("RGB"), (510, 340))
            left, top = (offset % 2) * 512, (offset // 2) * 368
            sheet.paste(thumb, (left + (512 - thumb.width) // 2, top + (340 - thumb.height) // 2))
            draw.text((left + 8, top + 343), str(start + offset + 1), fill="black", font_size=18)
        sheet.save(output / f"sheet-{start // 6 + 1:02d}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--sheets", type=Path, help="directory for numbered contact sheets")
    action.add_argument("--labels", type=Path, help="one of little, readable, uncertain per line in sheet order")
    parser.add_argument("--output", type=Path, help="new JSONL sidecar for the reviewed labels")
    args = parser.parse_args()
    rows = sample(args.data_root / "test.jsonl")
    if args.sheets:
        write_sheets(rows, args.data_root, args.sheets)
        return
    if args.output is None:
        parser.error("--labels requires --output")
    labels = args.labels.read_text().splitlines()
    if len(labels) != len(rows) or not set(labels) <= {"little", "readable", "uncertain"}:
        parser.error("provide exactly one valid label per displayed scene")
    with args.output.open("x", encoding="utf-8") as stream:
        for row, label in zip(rows, labels, strict=True):
            stream.write(json.dumps({"id": row["id"], "text_visibility": label}) + "\n")


if __name__ == "__main__":
    main()
