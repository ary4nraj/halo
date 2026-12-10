"""Score color, count, and spatial questions on a fixed set of generated images."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from evaluate import generate_answer, load_checkpoint
from PIL import Image, ImageDraw


def visual_questions():
    """Yield balanced, reproducible questions that share no street images with SFT."""
    rng = random.Random(1292026)
    colors = (("red", "#d22630"), ("blue", "#245acf"), ("green", "#168345"), ("yellow", "#ffcf21"))
    for i in range(24):
        canvas = Image.new("RGB", (384, 256), "white")
        draw = ImageDraw.Draw(canvas)
        color, fill = colors[i % len(colors)]
        triangle_x = 60 if (i // len(colors)) % 2 == 0 else 260
        circle_x = 320 - triangle_x
        x, y = triangle_x + rng.randint(-12, 12), 115 + rng.randint(-25, 25)
        draw.polygon([(x, y - 40), (x - 38, y + 34), (x + 38, y + 34)], fill=fill)
        draw.ellipse((circle_x - 37, 81, circle_x + 37, 155), fill="#555555")
        yield i, "color", canvas, "What color is the triangle? Reply only with the color name.", color
        yield (
            i,
            "side",
            canvas,
            "Is the triangle on the left or right? Reply only with left or right.",
            ("left" if triangle_x < circle_x else "right"),
        )

        canvas = Image.new("RGB", (384, 256), "white")
        draw = ImageDraw.Draw(canvas)
        count = 2 + i % 3
        for x, y in rng.sample([(60, 64), (190, 64), (320, 64), (60, 184), (190, 184), (320, 184)], count):
            draw.ellipse((x - 26, y - 26, x + 26, y + 26), fill=fill)
        yield i, "count", canvas, "How many circles are visible? Reply only with a single digit.", str(count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    model, processor, descriptor = load_checkpoint(args.model)
    rows = []
    correct = Counter()
    for index, task, image, prompt, target in visual_questions():
        raw = generate_answer(model, processor, image, prompt=prompt, max_new_tokens=16)
        match = raw.strip().lower().rstrip(".") == target
        correct[task] += int(match)
        rows.append({"id": f"{task}-{index:02d}", "prompt": prompt, "target": target, "raw": raw, "correct": match})
    output = {
        "model": descriptor,
        "items": rows,
        "correct_by_task": dict(correct),
        "accuracy": sum(correct.values()) / len(rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
