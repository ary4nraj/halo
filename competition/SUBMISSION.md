# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-9B`
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @ary4nraj (solo)
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

This entry tests whether Halo image SFT helps Qwen identify the country and approximate coordinates of a street scene. The evaluation holds out photographers, capture sequences, and geographic regions. Country accuracy is the primary metric.

## Result

The compatibility run completed image SFT and reloaded the saved adapter on an H100. The paired final comparison is pending. [Run receipt](geolocation/results/compatibility/receipt.json)

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

The project uses Halo 1.3.0, Qwen3.5-9B, and Mapillary photographs from OpenStreetView-5M. The manifest pins all three versions. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) · [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m/tree/cff33609b56b54d8743b7ee7a416eb8433e9a681)

## Limits

The geographic holdout tests transfer beyond the training subset. Qwen's exposure to these images during pretraining is unknown.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ary4nraj, 2026-12-09
