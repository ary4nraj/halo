"""CPU checks for the frozen evaluator's input, output and pairing contracts."""

import hashlib
import json
import math
import tempfile
import unittest
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import scoring

HAS_MODEL_LIBRARIES = all(find_spec(mod) is not None for mod in ("torch", "transformers", "peft", "PIL"))
if HAS_MODEL_LIBRARIES:
    import evaluate


def fixture(scene_id, region, country="US"):
    return {
        "id": scene_id,
        "region": region,
        "country": country,
        "latitude": 0.0,
        "longitude": 0.0,
        "image": f"images/{scene_id}.jpg",
        "sha256": hashlib.sha256(scene_id.encode()).hexdigest(),
        "low_source_representation": country == "CA",
    }


class MetricTest(unittest.TestCase):
    def test_parser_requires_one_complete_finite_location(self):
        self.assertEqual(len(scoring.COUNTRIES), 249)
        correct = '{"country":"US","latitude":90,"longitude":-180}'
        self.assertEqual(scoring.parse_prediction(correct)["country"], "US")
        for raw in (
            correct + " explanation",
            "```json\n" + correct + "\n```",
            correct.replace('"US"', '"us"'),
            correct.replace('"US"', '"ZZ"'),
            correct.replace("90", "true"),
            correct.replace("90", "NaN"),
            correct.replace("90", "90.01"),
            correct.replace("-180", "1e1000"),
            correct.replace('"US"', '"US","country":"CA"'),
            correct.replace("90", '"90"'),
            correct.replace('"country"', '"ISO"'),
            correct[:-1] + ',"extra":0}',
            "null",
            "[]",
        ):
            with self.subTest(raw=raw):
                self.assertIsNone(scoring.parse_prediction(raw))

    def test_distance_uses_unrounded_labels_and_short_dateline_arc(self):
        self.assertAlmostEqual(scoring.great_circle_km(0, 179, 0, -179), 222.39016, places=3)
        self.assertAlmostEqual(scoring.great_circle_km(90, 0, -90, 37), math.pi * scoring.EARTH_RADIUS_KM)
        row = dict(fixture("a", "west"), longitude=0.042)
        raw = scoring.format_answer("US", 0.0, row["longitude"])
        self.assertEqual(json.loads(raw)["longitude"], 0)
        metrics = scoring.summarize([scoring.score_answer(row, raw), scoring.score_answer(row, "US")])
        self.assertEqual(metrics["country_accuracy"], 0.5)
        self.assertEqual(metrics["within_200_km"], 0.5)
        self.assertEqual(metrics["invalid_rate"], 0.5)
        expected = (scoring.great_circle_km(0, 0, 0, 0.042) + math.pi * scoring.EARTH_RADIUS_KM) / 2
        self.assertAlmostEqual(metrics["median_error_km"], expected)

    def test_region_bootstrap_preserves_pairs_and_uses_whole_blocks(self):
        rows = [fixture(str(i), "west" if i < 100 else "east") for i in range(101)]
        hit = scoring.Outcome(True, 0, False)
        miss = scoring.Outcome(False, 500, False)
        before = [miss] * 100 + [hit]
        after = [hit] * 100 + [miss]
        report = scoring.paired_report(rows, before, after, repeats=200, seed=7)
        self.assertEqual(report["paired_region_bootstrap_95pct"]["country_accuracy"], [-1, 1])
        self.assertAlmostEqual(report["candidate_minus_baseline"]["country_accuracy"], 99 / 101)
        report = scoring.paired_report(rows, before, before, repeats=100, seed=7)
        self.assertEqual(report["paired_region_bootstrap_95pct"]["country_accuracy"], [0, 0])
        self.assertIsNone(
            scoring.paired_report(rows[:1], before[:1], after[:1], 20, 7)["paired_region_bootstrap_95pct"]
        )

    def test_format_improvement_is_separated_from_jointly_valid_country_change(self):
        scenes = [fixture("x", "east"), fixture("y", "west")]
        hit = scoring.Outcome(True, 10, False)
        miss = scoring.Outcome(False, 1000, False)
        invalid = scoring.score_answer(scenes[0], "unknown")
        report = scoring.paired_report(scenes, [invalid, hit], [hit, miss], 20, 7)
        self.assertEqual(report["candidate_minus_baseline"]["country_accuracy"], 0)
        self.assertEqual(
            report["output_validity_transitions"],
            {
                "both_valid": 1,
                "both_invalid": 0,
                "baseline_invalid_to_candidate_valid": 1,
                "baseline_valid_to_candidate_invalid": 0,
            },
        )
        self.assertEqual(report["jointly_valid_country_diagnostic"]["count"], 1)
        self.assertEqual(report["jointly_valid_country_diagnostic"]["candidate_minus_baseline"], -1)
        self.assertIsNone(report["jointly_valid_country_diagnostic"]["paired_region_bootstrap_95pct"])
        self.assertEqual(report["baseline"]["valid_only_distance"], {"count": 1, "median_km": 10})

    def test_shuffle_is_seeded_and_has_no_fixed_points(self):
        scenes = [fixture(str(i), str(i)) for i in range(8)]
        assigned = scoring.image_assignment(scenes, True, 42)
        self.assertEqual(assigned, scoring.image_assignment(scenes, True, 42))
        self.assertCountEqual([row["id"] for row in assigned], [row["id"] for row in scenes])
        self.assertTrue(all(a != b for a, b in zip(assigned, scenes, strict=True)))
        self.assertEqual(scoring.image_assignment(scenes, False, 42), scenes)


class ArtifactTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "test.jsonl"
        self.scenes = [fixture("x", "east"), fixture("y", "west", "CA")]
        self.write_lines(self.manifest, self.scenes)
        self.sha = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        (self.root / "freeze.json").write_text(json.dumps({"manifest_sha256": {self.manifest.name: self.sha}}))
        self.header = {
            "model": {"id": "fixture"},
            "settings": {
                "manifest_sha256": self.sha,
                "limit": None,
                "shuffle_images": False,
                "split": "test",
                "seed": 42,
            },
        }
        self.rows = [
            {
                "id": s["id"],
                "image_id": s["id"],
                "image_sha256": s["sha256"],
                "raw": scoring.format_answer(s["country"], s["latitude"], s["longitude"]),
            }
            for s in self.scenes
        ]
        self.baseline = self.root / "base.jsonl"
        self.candidate = self.root / "adapter.jsonl"
        self.write_lines(self.baseline, [self.header, *self.rows])

    @staticmethod
    def write_lines(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def compare(self, slices=None):
        return scoring.compare_files(self.manifest, self.baseline, self.candidate, 30, 3, slices)

    def test_pairs_by_id_not_file_order_and_reports_slice_counts(self):
        self.write_lines(self.candidate, [self.header, *reversed(self.rows)])
        labels = self.root / "text.jsonl"
        self.write_lines(labels, [{"id": "x", "text_visibility": "low"}])
        report = self.compare(labels)
        self.assertEqual(report["candidate_minus_baseline"]["country_accuracy"], 0)
        self.assertEqual(report["candidate"]["slices"]["text_visibility=low"]["count"], 1)
        self.assertEqual(report["candidate"]["slices"]["low_source_representation=True"]["count"], 1)
        for invalid in ({"id": "z", "text_visibility": "low"}, {"id": "x", "text_visibility": "high"}):
            with labels.open("a") as stream:
                print(json.dumps(invalid), file=stream)
            with self.assertRaises(ValueError):
                self.compare(labels)
            self.write_lines(labels, [{"id": "x", "text_visibility": "low"}])

    def test_incomplete_duplicate_changed_pixels_or_settings_refused(self):
        first, second = self.rows
        cases = [
            [first],
            [first, first],
            [first, second, dict(second, id="third")],
            [first, dict(second, image_id="x", image_sha256=first["image_sha256"])],
            [first, dict(second, image_sha256=first["image_sha256"])],
        ]
        for records in cases:
            self.write_lines(self.candidate, [self.header, *records])
            with self.assertRaises(ValueError):
                self.compare()
        header = {"model": {"id": "other"}, "settings": dict(self.header["settings"], seed=43)}
        self.write_lines(self.candidate, [header, *self.rows])
        with self.assertRaisesRegex(ValueError, "settings differ"):
            self.compare()
        self.manifest.write_text(self.manifest.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "digest differs"):
            self.compare()

    def test_control_requires_its_declared_image_permutation(self):
        dev = self.root / "dev.jsonl"
        self.write_lines(dev, self.scenes)
        settings = dict(self.header["settings"], split="dev", shuffle_images=True)
        header = dict(self.header, settings=settings)
        self.write_lines(self.candidate, [header, *self.rows])
        with self.assertRaisesRegex(ValueError, "assignment"):
            scoring.load_predictions(self.candidate, dev, self.scenes)
        assigned = scoring.image_assignment(self.scenes, True, 42)
        rows = [
            dict(row, image_id=image["id"], image_sha256=image["sha256"])
            for row, image in zip(self.rows, assigned, strict=True)
        ]
        self.write_lines(self.candidate, [header, *rows])
        self.assertEqual(scoring.load_predictions(self.candidate, dev, self.scenes)[1], rows)

    def test_manifest_refuses_duplicate_or_traversing_images(self):
        for bad in (dict(self.scenes[1], image="../la.jpg"), self.scenes[0]):
            self.write_lines(self.manifest, [self.scenes[0], bad])
            with self.assertRaises(ValueError):
                scoring.load_manifest(self.manifest)


@unittest.skipUnless(
    HAS_MODEL_LIBRARIES,
    "requires the Halo image's Python dependencies",
)
class PixelInputTest(unittest.TestCase):
    def test_generation_receives_only_pixels_and_question_and_decodes_only_new_tokens(self):
        pixels = evaluate.Image.new("RGB", (12, 12), "#cc3322")
        pixels.info["GPS"] = "secret location"
        pixels.filename = "country-secret.jpg"
        model = SimpleNamespace(device="cpu", generation_config=SimpleNamespace(eos_token_id=999))
        processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=999, pad_token_id=888))
        with ExitStack() as stack:
            render = stack.enter_context(
                patch.object(processor, "apply_chat_template", create=True, return_value="text")
            )
            run = stack.enter_context(patch.object(evaluate, "run_vlm_processor"))
            run.return_value.to.return_value = {
                "input_ids": evaluate.torch.tensor([[99, 88]]),
                "pixel_values": True,
                "image_grid_thw": True,
            }
            stack.enter_context(
                patch.object(model, "generate", create=True, return_value=evaluate.torch.tensor([[99, 88, 222, 999]]))
            )
            decode = stack.enter_context(
                patch.object(processor.tokenizer, "decode", create=True, return_value="answer")
            )
            self.assertEqual(evaluate.generate_answer(model, processor, pixels), "answer")
        (messages,) = render.call_args.args
        self.assertEqual(
            messages, [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": scoring.PROMPT}]}]
        )
        self.assertFalse(render.call_args.kwargs["enable_thinking"])
        delivered = run.call_args.args[2][0][0]
        self.assertEqual(delivered.tobytes(), pixels.tobytes())
        self.assertFalse(delivered.info)
        self.assertFalse(getattr(delivered, "filename", ""))
        self.assertEqual(decode.call_args.args[0], [222])


if __name__ == "__main__":
    unittest.main()
