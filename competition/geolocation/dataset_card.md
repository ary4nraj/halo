---
license: cc-by-sa-4.0
task_categories:
- image-to-text
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: dev.jsonl
  - split: test
    path: test.jsonl
---

# Held-out street scenes for the White Circle Halo Competition

This dataset tests whether supervised fine-tuning improves country and coordinate predictions on unfamiliar street scenes. Each of the 44 selected countries appears in training, development and test. Each photographer, capture sequence and first-level administrative region appears in a single split.

| Split | Images | Regions | Photographers | Capture sequences |
| --- | ---: | ---: | ---: | ---: |
| Training | 4,000 | 426 | 1,161 | 3,928 |
| Development | 300 | 102 | 190 | 300 |
| Test | 600 | 136 | 274 | 600 |

## Files and use

The files `train.jsonl`, `dev.jsonl` and `test.jsonl` contain one record per image. Each record gives an opaque ID, a relative path in `images/`, the SHA256 of that JPEG, the original latitude and longitude in degrees, the ISO 3166-1 alpha-2 country, and a country-qualified administrative region. The `low_source_representation` flag identifies countries with at most 247 eligible frames in the source shard, the nearest-rank 25th percentile among the 44 countries before balancing. The public labels allow independent scoring. Pass only decoded pixels and the common task prompt to the model. The submitted SFT code converts training labels to assistant messages.

`attribution.jsonl` credits every image. Look up its opaque ID for the original image ID, Mapillary image link, photographer name and profile, creator ID, sequence and license. `freeze.json` records the digests of all four JSONL files and both original files, the per-country and per-region counts, exclusions and nearest distances between splits. The submitted `competition/geolocation/prepare.py` rebuilds the release from these public source files. Its `--verify-only` mode reads back every image and audit record.

## Selection and overlap audit

We used only `images/train/00.zip` and `train.csv` from OpenStreetView-5M. Of 50,000 source frames, 49,736 had a recognized country, usable coordinates, an administrative region and contributor and sequence identifiers. We allocated whole administrative regions within each country to training, development or test. Each connected group of creator IDs, case-folded usernames and sequences was assigned to one split, and we discarded its frames from other regions' splits. We excluded all linked contributors associated with confirmed coordinate overlays, removing 470 candidate frames before balancing the remaining pool. We kept countries with at least 35 training, eight development and 14 test candidates after this step.

We sampled across countries in round-robin order, capped each creator's contribution to 4% of a split, and kept at most two images per training sequence and one per development or test sequence. Images within each split are at least 1 km apart and images across splits are at least 25 km apart. The minimum cross-split distances are 25.124 km between training and development, 25.154 km between training and test, and 26.170 km between development and test. We rejected identical decoded pixels and screened for near duplicates with a 63-bit DCT perceptual hash and a 64-bit difference hash. Either a DCT Hamming distance of six or less or a difference-hash distance of four or less triggered exclusion.

The source consists primarily of contributed street-level photos. Inspection also identified an aerial frame, so camera viewpoint varies. Country and road coverage depend on who contributed, the source shard and the split filters. Accuracy here measures performance on these sampled countries and held-out regions. Some streets may be visually similar across regions. The public images could have appeared in a base model's pretraining corpus.

A seven-pass OCR screen checked all 4,900 released images for coordinate overlays. It detected the known positive control. Visual review of the six flagged images found no coordinate displays. Faint text or unfamiliar camera displays could escape recognition. The competition repository records the screen in `competition/geolocation/overlay-audit.json`.

One Codex reviewer inspected a fixed sample of 96 anonymous test images before model comparison. At the released resolution, 92 had fewer than two discernible words or place identifiers, two had readable text and two were uncertain. The reviewer ignored camera text and common vehicle logos. The readable group is too small for a reliable comparison between groups. The per-image labels are in the competition repository at `competition/geolocation/text_visibility.jsonl`.

## Attribution and changes

Mapillary contributors hold the rights to their respective photographs. The release uses the OpenStreetView-5M dataset of Guillaume Astruc, Nicolas Dufour, Ioannis Siglidis and coauthors, CVPR 2024, pinned to revision `cff33609b56b54d8743b7ee7a416eb8433e9a681`. [Pinned dataset](https://huggingface.co/datasets/osv5m/osv5m/tree/cff33609b56b54d8743b7ee7a416eb8433e9a681) · [Original publication and complete author list](https://openaccess.thecvf.com/content/CVPR2024/html/Astruc_OpenStreetView-5M_The_Many_Roads_to_Global_Visual_Geolocation_CVPR_2024_paper.html)

We apply the same transform to every image. It corrects orientation, converts to RGB, removes 15% from each of the four edges (rounding up to whole pixels), limits the remaining longest side to 768 pixels, removes embedded metadata and re-encodes as JPEG. Before any model comparison, blinded inspection found a GPS display near one camera border. The fixed crop removed it, but a scan of the cropped pixels found inset displays from three other contributors. For release 3 we excluded every frame in the connected contributor groups associated with all nine confirmed overlays. The source image and creator IDs behind those exclusions are in `overlay_exclusions.json`. The crop also removes visual context, and faint or unrecognized overlays may remain. We assign opaque filenames and create grouped splits. Individual credits travel with the images in `attribution.jsonl`, including any source EXIF artist or copyright text when present. When redistributing individual images, retain the corresponding credit, source link, license link and change notice.

The OSV-5M Hub card and Mapillary's current imagery guidance identify CC BY-SA 4.0. The original OSV-5M datasheet cites CC BY-SA 2.0 for the underlying imagery. Preserve that historical notice alongside the source attributions. This derived dataset and transformed images are distributed under CC BY-SA 4.0. [Mapillary's attribution guidance](https://help.mapillary.com/hc/en-us/articles/115001770409-CC-BY-SA-license-for-open-data) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [Original datasheet](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Astruc_OpenStreetView-5M_The_Many_CVPR_2024_supplemental.pdf) · [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)
