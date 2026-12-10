# Street-scene geolocation

Can a small supervised fine-tune improve Qwen3.5-9B's country and location predictions for street scenes from unfamiliar regions? We compare one Halo-trained adapter with the unchanged base. The holdout measures generalization beyond our training images. We cannot establish which public images Qwen saw during pretraining.

## Split and information available to the model

Use one fixed revision of OpenStreetView-5M. Select countries and geographic blocks using source metadata before looking at predictions. Exclude records with incomplete attribution or grouping information. Keep each photographer, capture sequence, and geographic block in one split. Apply a geographic buffer and audit decoded-pixel duplicates and near-duplicates across all three splits. Save split hashes, group counts, nearest cross-split distances, and exclusions with the data.

The model receives one upright, re-encoded RGB image and the same prompt on every row. Training labels consist of an ISO country code, latitude, and longitude. Keep image credits, source URLs, coordinates, and original names outside the model inputs. Audit a rendered training conversation to verify that only the assistant answer contains the target. Select the checkpoint using development data before opening final predictions.

Before training, a blind visual review found GPS coordinates printed onto an image by a camera. Cropping 15% from every edge removed that example, but OCR on all 4,900 cropped images found eight more frames with inset coordinates. Exclude the connected contributor groups of confirmed cases before sampling, rebuild the split and repeat the audit. Run full-frame and enlarged border OCR and visually inspect flagged images. A clean scan can still miss characters the OCR does not recognize.

## Scoring contract

Country accuracy on **all** test scenes is the primary metric. Also report median great-circle error in km, share within 200 km, and invalid-output rate. Require a single JSON object with a recognized country code and finite coordinates in range. A malformed answer misses both accuracy thresholds and gets the antipodal distance penalty. Report valid-only distances separately when interpreting a change in output validity.

Run base and adapter on exactly the same frozen image bytes, processor, prompt, decoding parameters, parser, and hardware. Use greedy decoding. Evaluate three paired seeds (17, 29, 43) and keep every result. Repeated greedy outputs count as one observation per scene when estimating uncertainty. Use paired 95% bootstrap intervals resampling whole held-out geographic blocks. Report sample and block counts, including for each slice.

The headline country accuracy is the mean of the three seed accuracies. For its interval, average the three paired correctness differences for each scene, then resample regions 2,000 times with seed 6941. Report the secondary metrics and their paired intervals for every seed. For changed answers across seeds, also report how many scenes changed.

A training-only geographic prior always returns the most frequent training country and its training location medoid. A shuffled-image development control tests whether an apparent improvement survives removing the link between image and label. Compare transitions in output validity and country accuracy on the subset for which both models returned valid answers.

Before training the pilot, the unchanged model's development answers showed that 43 of its 48 strict-parser failures began with a Markdown fence. As a secondary diagnostic, strip one enclosing plain or JSON Markdown fence from each answer and apply the same parser and penalties. Report both checkpoints on all rows under this rule so that formatting a plausible answer cannot be mistaken for learning geography. The strict primary metric and checkpoint-selection rule stay fixed.

## Checkpoint selection and failure analysis

Start with a 512-image pilot. Scale to the full training split only if development country accuracy improves by at least three percentage points, country accuracy also improves among jointly valid answers, and the timed run leaves room for the full final evaluation. Otherwise, inspect development failures for serialization errors, repeated country guesses, image preprocessing mistakes, or weak geographic coverage. An implementation repair requires a new documented run. A weak pilot can still go through the frozen evaluation. Keep the failed or negative points in the report.

If both training runs complete, choose the one with higher development country accuracy. Break a tie by lower development median distance, then by the smaller training set. Record the chosen run and its adapter hash before launching the final comparison.

Label a deterministic sample of 96 final images for readable scene text before viewing predictions. Use anonymous image views from the processed pixels and inspect ambiguous text at full resolution. Mark an image as having little readable text if fewer than two distinct words or meaningful place identifiers can be read. Ignore camera telemetry. Record uncertain cases separately. Report who annotated the scenes, the sample counts and the same metrics for countries in the bottom quartile of eligible source coverage. The latter measures representation within the source sample.

One Codex reviewer inspected the anonymized images and marked 92 as having little readable text, two as readable and two as uncertain. The readable group is too small for a reliable comparison between groups. The labels and sample IDs are in `text_visibility.jsonl`.

For illustrated failure examples, use seed 17 and rank IDs by SHA256 of `halo-example-17/<id>`. Show the first case where both models returned valid answers and the adapter lost a correct country, and the first little-text case where both models missed the country. If both rules pick the same image, use the next eligible image for the second example. Report an empty group when no scene qualifies. Include the source credit and distance errors with each example.

Separately score the base and selected adapter on identical generated color, count, and left/right questions. Report errors by question type. This narrow visual check measures whether instruction following or those visual skills regress on the adapter.

## Reproduction

From the repository root, the following command rebuilds the subset from the pinned source metadata and JPEG archive. The receipt pins the versions of Pillow, libjpeg-turbo and NumPy used for the byte-for-byte comparison.

```bash
python competition/geolocation/prepare.py --download --source /tmp/osv5m-source \
  --output /tmp/halo-scenes --frozen competition/geolocation/freeze.json
```

In the Hopper Halo image, start the pilot in an empty output directory on a mounted disk. The converter writes the training and validation splits in Halo's raw image-conversation format. Its selection file gives every ID in the order supplied to Halo. The full-data recipe uses the same command with `--train-limit 4000`.

```bash
entry=/workspace/competition/geolocation
mkdir -p /mnt/halo/pilot-reproduction
cd /mnt/halo/pilot-reproduction
python "$entry/training_data.py" --data-root /tmp/halo-scenes --output ./sft-data --train-limit 512
PYTHONPATH=/workspace python /workspace/scripts/training/sft.py "$entry/train.yaml"
```

The evaluator writes the raw answer for each scene and its input hash, then prints the scores. Pass the saved adapter directory as `--model` for the trained run. Use a fresh output filename for each model and seed.

```bash
PYTHONPATH=/workspace python "$entry/evaluate.py" --data-root /tmp/halo-scenes --split test \
  --model Qwen/Qwen3.5-9B --seed 17 --output /mnt/halo/base-17.jsonl
python "$entry/scoring.py" --manifest /tmp/halo-scenes/test.jsonl --baseline /mnt/halo/base-17.jsonl \
  --candidate /mnt/halo/adapter-17.jsonl --slices "$entry/text_visibility.jsonl"
```

## Publication

For the clean public replay, download the evaluator from a pinned dataset revision and score both the Qwen base and the pinned adapter at seed 17. Run that same command from clean copies of the original Halo base and the submitted branch, with a fresh Hub cache for each checkout. Compare every raw answer and each checkpoint hash with the frozen final run. Record each command, elapsed time and result.

The full Halo CPU convention suite requires a Linux kernel with a usable non-ephemeral test-port range and writable `/proc/self/clear_refs`. A private H100 attempt stopped on these requirements before reading a test image. Its offline cache also lacked public model fixtures. For a Linux CPU VM, use the pinned Halo image and supply the public fixture cache to `check_cpu.py`. The runner records both suites, their exit status through the receipt, and the full logs. A GPU run can reuse a passing convention report when its checked source and tests match. It reruns lint and the entry tests, including the image-input test, in its own image.

Publish the full training and evaluation subset, the attribution sidecar, the adapter, and the exact split and evaluator revisions after review. Preserve the original authors, links, licenses, and transformation notices. Keep credentials, source download signatures, caches, and large binaries outside Git. The writeup will identify every measured point, the selected checkpoint, coverage limitations, and the cost of the run.

The separable evaluator and recipes use Apache 2.0, as does the Qwen base model. Halo has its own license. The dataset card records the terms for the contributed images. [Competition Terms, section 6](https://whitecircle.com/halo/competition/terms.md) · [Apache 2.0](../../APACHE-2.0.txt) · [Halo License](../../LICENSE) · [Dataset card](dataset_card.md)
