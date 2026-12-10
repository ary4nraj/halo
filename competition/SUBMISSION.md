# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

Solo entry by @ary4nraj for `ft-hf` with `Qwen/Qwen3.5-9B`. Modal is the partner platform. The intended public branch is `work`. The branch currently lives in the private competition copy.

## What changed and why

We used Halo supervised fine-tuning on street photographs to improve country and coordinate estimates for places outside the training regions. We selected the adapter on development country accuracy and froze its hash before testing. [Protocol](geolocation/protocol.md) · [Checkpoint selection](geolocation/results/checkpoint-selection.json)

## Result

Across seeds 17, 29 and 43, mean country accuracy changed from 27.3% to 48.8%, a +21.5-point change (95% region-bootstrap interval +16.3 to +26.7 points). Both models received the same 600 scenes from 136 held-out regions on one H100. Median error went from 1,354 to 580 km. The share within 200 km changed from 13.5% to 20.2%. Invalid answers per 600 changed from 122 to 0. [Raw outputs and paired reports](geolocation/results/final) · [Three-seed summary](geolocation/results/final/repeats.json)

On 300 development images, the base, pilot and full-data models got the country right on 95, 122 and 146 images. Shuffling the images reduced those counts to 5, 2 and 2. The first final attempt stopped in source checks before inference. [Development comparison](geolocation/results/main/paired-dev.json) · [Failed run](geolocation/results/final-attempt-01)

## How to reproduce

From the entry checkout in the Halo Hopper image, set `DATA` to the frozen dataset and `MODEL` to the base Hub ID or selected adapter directory. Use a fresh output path for each model and seed.

```sh
PYTHONPATH="$PWD" python competition/geolocation/evaluate.py --data-root "$DATA" --split test --model "$MODEL" --seed 17 --output /tmp/predictions-17.jsonl
```

The frozen dataset and selected adapter are public. The private release receipt verifies every reviewed file against its Hub revision. [Dataset](https://huggingface.co/datasets/ary4nraj/halo-street-scenes/tree/842a4f621ac844cedfb8dd70bc2c8d11f0e0e9b7) · [Adapter](https://huggingface.co/ary4nraj/qwen3.5-9b-halo-geolocation/tree/c9a5ac1a8eb72fcf2ea97e47c712426f4f3d5708) · [Release receipt](geolocation/results/public-release.json)

## Reuse and limits

The manifest pins Halo 1.3.0, Qwen3.5-9B and the OpenStreetView-5M/Mapillary source. The holdout separates regions, photographers and sequences in one source shard. The base model's prior exposure to these public images is unknown. [Dataset and attribution](geolocation/dataset_card.md)

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ary4nraj, 2026-12-09
