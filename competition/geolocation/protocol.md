# Street-scene geolocation

Can a small supervised fine-tune improve Qwen3.5-9B's country and location predictions for street scenes from unfamiliar regions? We compare one Halo-trained adapter with the unchanged base. The holdout measures generalization beyond our training images. We cannot establish which public images Qwen saw during pretraining.

## Split and information available to the model

Use one fixed revision of OpenStreetView-5M. Select countries and geographic blocks using source metadata before looking at predictions. Exclude records with incomplete attribution or grouping information. Keep each photographer, capture sequence, and geographic block in one split. Apply a geographic buffer and audit decoded-pixel duplicates and near-duplicates across all three splits. Save split hashes, group counts, nearest cross-split distances, and exclusions with the data.

The model receives one upright, re-encoded RGB image and the same prompt on every row. Training labels consist of an ISO country code, latitude, and longitude. Keep image credits, source URLs, coordinates, and original names outside the model inputs. Audit a rendered training conversation to verify that only the assistant answer contains the target. Select the checkpoint using development data before opening final predictions.

Before training, a blind visual review found GPS coordinates printed onto an image by a camera. Cropping 15% from every edge removed that example, but OCR on all 4,900 cropped images found eight more frames with inset coordinates. Exclude the connected contributor groups of confirmed cases before sampling, rebuild the split and repeat the audit. Run full-frame and enlarged border OCR and visually inspect flagged images. A clean scan can still miss characters the OCR does not recognize.

## Scoring contract

Country accuracy on **all** test scenes is the primary metric. Also report median great-circle error in km, share within 200 km, and invalid-output rate. Require a single JSON object with a recognized country code and finite coordinates in range. A malformed answer misses both accuracy thresholds and gets the antipodal distance penalty. Report valid-only distances separately when interpreting a change in output validity.

Run base and adapter on exactly the same frozen image bytes, processor, prompt, decoding parameters, parser, and hardware. Use greedy decoding. Evaluate three paired seeds (17, 29, 43) and keep every result. Repeated greedy outputs count as one observation per scene when estimating uncertainty. Use paired 95% bootstrap intervals resampling whole held-out geographic blocks. Report sample and block counts, including for each slice.

A training-only geographic prior always returns the most frequent training country and its training location medoid. A shuffled-image development control tests whether an apparent improvement survives removing the link between image and label. Compare transitions in output validity and country accuracy on the subset for which both models returned valid answers.

## Checkpoint selection and failure analysis

Start with a 512-image pilot. Scale to the full training split only if development country accuracy improves by at least three percentage points, country accuracy also improves among jointly valid answers, and the timed run leaves room for the full final evaluation. Otherwise, inspect development failures for serialization errors, repeated country guesses, image preprocessing mistakes, or weak geographic coverage. An implementation repair requires a new documented run. A weak pilot can still go through the frozen evaluation. Keep the failed or negative points in the report.

Label a deterministic sample of 96 final images for readable scene text before viewing predictions. Use anonymous image views from the processed pixels and inspect ambiguous text at full resolution. Mark an image as having little readable text if fewer than two distinct words or meaningful place identifiers can be read. Ignore camera telemetry. Record uncertain cases separately. Report who annotated the scenes, the sample counts and the same metrics for countries in the bottom quartile of eligible source coverage. The latter measures representation within the source sample.

One Codex reviewer inspected the anonymized images and marked 92 as having little readable text, two as readable and two as uncertain. The readable group is too small for a reliable comparison between groups. The labels and sample IDs are in `text_visibility.jsonl`.

Separately score the base and selected adapter on identical generated color, count, and left/right questions. Report errors by question type. This narrow visual check measures whether instruction following or those visual skills regress on the adapter.

## Publication

Publish the full training and evaluation subset, the attribution sidecar, the adapter, and the exact split and evaluator revisions after review. Preserve the original authors, links, licenses, and transformation notices. Keep credentials, source download signatures, caches, and large binaries outside Git. The writeup will identify every measured point, the selected checkpoint, coverage limitations, and the cost of the run.
