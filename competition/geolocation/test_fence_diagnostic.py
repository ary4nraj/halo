"""Only a single enclosing fence can make a strictly invalid answer valid in the secondary diagnostic."""

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from fence_diagnostic import report
from scoring import EARTH_RADIUS_KM, format_answer


class FenceDiagnosticTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.valid = format_answer("US", 0, 0)

    def prepare(self, split, answers):
        scenes = [
            {
                "id": str(i),
                "region": "west",
                "country": "US",
                "latitude": 0,
                "longitude": 0,
                "image": f"images/{i}.jpg",
                "sha256": hashlib.sha256(str(i).encode()).hexdigest(),
            }
            for i in range(len(answers))
        ]
        manifest = self.root / f"{split}.jsonl"
        manifest.write_text("".join(json.dumps(r) + "\n" for r in scenes))
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        (self.root / "freeze.json").write_text(json.dumps({"manifest_sha256": {manifest.name: digest}}))
        header = {
            "model": {"id": "fixture"},
            "settings": {
                "manifest_sha256": digest,
                "limit": None,
                "seed": 17,
                "split": split,
                "shuffle_images": False,
            },
        }
        rows = [
            {"id": s["id"], "image_id": s["id"], "image_sha256": s["sha256"], "raw": raw}
            for s, raw in zip(scenes, answers, strict=True)
        ]
        raw_file = self.root / "base.jsonl"
        raw_file.write_text("".join(json.dumps(row) + "\n" for row in [header, *rows]))
        return manifest, raw_file, header, rows

    def test_one_fence_only_and_no_other_repairs(self):
        good = self.valid
        block = f"```json\n{good}\n```"
        recovered = [block, f"\r\n```JSON \r\n{good}\r\n``` \r\n", f"```\n{good}\n```\n"]
        refused = [
            f"Here is the answer:\n{block}",
            block + "\nDone.",
            f"```python\n{good}\n```",
            block + "\n" + block,
            f"```\n{block}\n```",
            f"```json {good}```",
            f"```json\n{good}",
            f"```json\n[{good}]\n```",
            f"```\n{good.replace('US', 'ZZ')}\n```",
            f"```\n{good.replace('0.0', 'NaN')}\n```",
            "bad",
        ]
        answers = [good, *recovered, *refused]
        manifest, base, _, _ = self.prepare("dev", answers)
        result = report(manifest, base)["baseline"]
        self.assertEqual(result["valid_answers_recovered"], len(recovered))
        for key, correct in (("strict", 1), ("single_fence", 1 + len(recovered))):
            self.assertEqual(result[key]["country_accuracy"], correct / len(answers))
            self.assertEqual(result[key]["within_200_km"], correct / len(answers))
            self.assertEqual(result[key]["invalid_rate"], (len(answers) - correct) / len(answers))
            self.assertEqual(result[key]["median_error_km"], math.pi * EARTH_RADIUS_KM)

    def test_country_delta_uses_the_same_test_scenes_and_settings(self):
        manifest, base, header, rows = self.prepare("test", [f"```\n{self.valid}\n```", "invalid"])
        rows = [dict(row, raw=self.valid) for row in rows]
        adapter = self.root / "adapter.jsonl"

        def write_adapter():
            adapter.write_text("".join(json.dumps(r) + "\n" for r in [header, *reversed(rows)]))

        write_adapter()
        paired = report(manifest, base, adapter)
        self.assertEqual(paired["candidate"]["valid_answers_recovered"], 0)
        self.assertEqual(
            paired["paired_candidate_minus_baseline_country_accuracy"], {"strict": 1, "single_fence": 0.5}
        )
        header["settings"]["seed"] = 29
        write_adapter()
        with self.assertRaisesRegex(ValueError, "settings differ"):
            report(manifest, base, adapter)
        rows.pop()
        write_adapter()
        with self.assertRaisesRegex(ValueError, "missing predictions"):
            report(manifest, base, adapter)


if __name__ == "__main__":
    unittest.main()
