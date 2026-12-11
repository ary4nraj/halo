# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

Solo entry by @ary4nraj for `ft-hf` with `Qwen/Qwen3.5-9B`. Modal is the partner platform. The submission branch is [ary4nraj/halo on `work`](https://github.com/ary4nraj/halo/tree/work). [Public writeup](https://huggingface.co/spaces/ary4nraj/halo-geolocation) · [X post](https://x.com/ary4nraj/status/2131188479904149860)

## What changed and why

We used Halo supervised fine-tuning on street photographs to improve country and coordinate estimates for places outside the training regions. We selected the adapter on development country accuracy and froze its hash before testing. [Protocol](geolocation/protocol.md) · [Checkpoint selection](geolocation/results/checkpoint-selection.json)

## Result

Across seeds 17, 29 and 43, mean country accuracy changed from 27.3% to 48.8%, a +21.5-point change (95% region-bootstrap interval +16.3 to +26.7 points). Both models received the same 600 scenes from 136 held-out regions on one H100. Median error went from 1,354 to 580 km. The share within 200 km changed from 13.5% to 20.2%. Invalid answers per 600 changed from 122 to 0. [Raw outputs and paired reports](geolocation/results/final) · [Three-seed summary](geolocation/results/final/repeats.json)

On 300 development images, the base, pilot and full-data models got the country right on 95, 122 and 146 images. Shuffling the images reduced those counts to 5, 2 and 2. The first final attempt stopped in source checks before inference. [Development comparison](geolocation/results/main/paired-dev.json) · [Failed run](geolocation/results/final-attempt-01)

Both models scored 24/24 on color, 24/24 on counting and 24/24 on left/right position. The adapter reproduced 8/8 development answers verbatim. The base reproduced 6/8. One longitude and one line break differed, leaving the four aggregate metrics unchanged. [Verification records](geolocation/results/verify/verification-summary.json)

## How to reproduce

Run this command from either clean checkout in the pinned Halo Hopper image. It scores both public models on the same test images at seed 17.

```sh
bash -ec '
  score="$(HF_HUB_DISABLE_IMPLICIT_TOKEN=1 hf download -q --repo-type dataset \
    --revision 842a4f621ac844cedfb8dd70bc2c8d11f0e0e9b7 ary4nraj/halo-street-scenes evaluation/score.py)"
  python "$score" --model Qwen/Qwen3.5-9B \
    --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --seed 17
  python "$score" --model ary4nraj/qwen3.5-9b-halo-geolocation \
    --revision c9a5ac1a8eb72fcf2ea97e47c712426f4f3d5708 --seed 17
'
```

The same anonymous seed-17 command reproduced all 600 answers per model on both clean checkouts (2,400 answer comparisons). The original base took 24.6 minutes and the entry took 25.4 minutes, each with a fresh Hub cache. The single-model command in the manifest accepts `MODEL` (either Hub ID) and `SEED` (17, 29 or 43). [Dataset](https://huggingface.co/datasets/ary4nraj/halo-street-scenes/tree/842a4f621ac844cedfb8dd70bc2c8d11f0e0e9b7) · [Adapter](https://huggingface.co/ary4nraj/qwen3.5-9b-halo-geolocation/tree/c9a5ac1a8eb72fcf2ea97e47c712426f4f3d5708) · [Verification](geolocation/results/verify/verification-summary.json)

## Reuse and limits

The manifest pins Halo 1.3.0, Qwen3.5-9B and the OpenStreetView-5M/Mapillary source. The holdout separates regions, photographers and sequences in one source shard. The base model's prior exposure to these public images is unknown. [Dataset and attribution](geolocation/dataset_card.md)

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ary4nraj, 2026-12-09
