"""Check the three-seed headline and refusals using small, offline prediction files."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import summarize_repeats as repeats
from scoring import BASE_MODEL, BASE_REVISION, MAX_NEW_TOKENS, MAX_PIXELS, MIN_PIXELS, PROMPT, format_answer


def write_lines(path, lines):
    path.write_text("".join(json.dumps(row) + "\n" for row in lines))


class RepeatsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "test.jsonl"
        self.scenes = [
            {
                "id": str(i),
                "region": region,
                "country": "US",
                "latitude": 1,
                "longitude": 2,
                "image": f"images/{i}.jpg",
                "sha256": hashlib.sha256(str(i).encode()).hexdigest(),
            }
            for i, region in enumerate(("west", "west", "east"))
        ]
        write_lines(self.manifest, self.scenes)
        digest = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        freeze = self.root / "freeze.json"
        freeze.write_text(json.dumps({"manifest_sha256": {"test.jsonl": digest}}))
        self.enterContext(patch.object(repeats, "FREEZE", freeze))
        base = {"id": BASE_MODEL, "revision": BASE_REVISION}
        adapter = {
            "id": "adapter/checkpoint-64",
            "revision": None,
            "weights_sha256": "a" * 64,
            "config_sha256": "b" * 64,
            "verified_adapter_tensors": 5,
        }
        right, wrong = format_answer("US", 1, 2), format_answer("CA", 45, -100)
        for seed in (17, 29, 43):
            settings = {
                "protocol": 1,
                "seed": seed,
                "limit": None,
                "shuffle_images": False,
                "manifest_sha256": digest,
                "split": "test",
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
            answers = {
                "base": ["invalid" if seed == 43 else wrong, wrong, right],
                "adapter": [right, wrong if seed == 43 else right, wrong],
            }
            for role, model in (("base", base), ("adapter", adapter)):
                rows = [
                    {"id": row["id"], "image_id": row["id"], "image_sha256": row["sha256"], "raw": answer}
                    for row, answer in zip(self.scenes, answers[role], strict=True)
                ]
                write_lines(
                    self.root / f"{role}-{seed}.jsonl", [{"model": model, "settings": settings}, *reversed(rows)]
                )
        self.slices = self.root / "text.jsonl"
        write_lines(self.slices, [{"id": "0", "text_visibility": "little"}])

    def summarize(self):
        return repeats.summarize_repeats(self.manifest, self.root, self.slices)

    def test_seed_means_and_region_draws_use_each_scene_once(self):
        result = self.summarize()
        self.assertEqual(result["scene_count"], 3)
        self.assertEqual(result["region_count"], 2)
        self.assertEqual(result["bootstrap_repeats"], 2000)
        self.assertEqual(result["bootstrap_seed"], 6941)
        self.assertEqual(result["country_accuracy_by_seed"]["17"], {"base": 1 / 3, "adapter": 2 / 3})
        self.assertAlmostEqual(result["mean_country_accuracy"]["adapter"], 5 / 9)
        self.assertAlmostEqual(result["adapter_minus_base_country_accuracy"], 2 / 9)
        self.assertAlmostEqual(result["paired_region_bootstrap_95pct"][0], -1)
        self.assertAlmostEqual(result["paired_region_bootstrap_95pct"][1], 5 / 6)
        self.assertEqual(result["scenes_with_changed_raw_answer"], {"base": 1, "adapter": 1})
        self.assertIsNone(result["slices"]["text_visibility=little"]["paired_region_bootstrap_95pct"])
        self.assertEqual(len(result["prediction_files_sha256"]), 6)

    def test_refuses_incompatible_settings_models_and_input_rows(self):
        cases = [
            (0, "model", "weights_sha256", "c" * 64),
            (0, "model", "revision", "d" * 40),
            (0, "settings", "gpu", "other"),
            (0, "settings", "seed", 17),
            (0, "settings", "split", "dev"),
            (0, "settings", "base_revision", "e" * 40),
            (0, "settings", "prompt", "other"),
            (1, None, "id", "extra"),
            (1, None, "image_sha256", "f" * 64),
        ]
        path = self.root / "adapter-43.jsonl"
        original = path.read_text()
        for index, section, key, value in cases:
            with self.subTest(key=key):
                rows = list(map(json.loads, original.splitlines()))
                target = rows[index] if section is None else rows[index][section]
                target[key] = value
                write_lines(path, rows)
                with self.assertRaises(ValueError):
                    self.summarize()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "three adapter"):
            self.summarize()

    def test_requires_frozen_test_and_the_pinned_base(self):
        path = self.root / "base-17.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        rows[0]["model"]["revision"] = "b" * 40
        write_lines(path, rows)
        with self.assertRaisesRegex(ValueError, "unchanged base"):
            self.summarize()
        other = self.root / "submitted.json"
        other.write_text(json.dumps({"manifest_sha256": {"test.jsonl": "0" * 64}}))
        with patch.object(repeats, "FREEZE", other), self.assertRaisesRegex(ValueError, "frozen test"):
            self.summarize()


if __name__ == "__main__":
    unittest.main()
