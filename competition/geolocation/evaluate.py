"""Evaluate pinned Qwen weights or a Halo LoRA adapter on a frozen street-scene split."""

import argparse
import hashlib
import io
import json
import logging
import re
import sys
from pathlib import Path

import torch
import transformers
from huggingface_hub import snapshot_download
from peft import PeftConfig, get_peft_model_state_dict
from PIL import Image
from scoring import (
    BASE_MODEL,
    BASE_REVISION,
    MAX_NEW_TOKENS,
    MAX_PIXELS,
    MIN_PIXELS,
    PROMPT,
    image_assignment,
    load_manifest,
    model_messages,
    score_answer,
    score_report,
    verify_manifest_digest,
)
from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

from halo.checkpoint.adapters import read_adapter_keys
from halo.checkpoint.tools.adapter_merge import apply_adapter
from halo.data.vlm_render import apply_image_pixel_bounds, run_vlm_processor
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches


def load_checkpoint(model_ref, revision=None):
    """Load the fixed multimodal base and optionally attach the exact adapter supplied."""
    model_ref = str(model_ref)
    if model_ref == BASE_MODEL and revision not in (None, BASE_REVISION):
        raise ValueError("the base and processor revision is fixed")
    adapter_path = None
    descriptor = {"id": BASE_MODEL, "revision": BASE_REVISION}
    if model_ref != BASE_MODEL:
        adapter_path = Path(model_ref)
        if adapter_path.is_dir():
            if revision is not None:
                raise ValueError("pass --revision only for a Hub repo")
        else:
            if revision is None or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
                raise ValueError("a Hub adapter requires --revision with a full commit SHA")
            adapter_path = Path(
                snapshot_download(
                    model_ref,
                    revision=revision,
                    allow_patterns=[
                        "adapter_config.json",
                        "adapter_model.safetensors",
                    ],
                )
            )
        config = PeftConfig.from_pretrained(str(adapter_path))
        expected_snapshot = f"models--{BASE_MODEL.replace('/', '--')}/snapshots/{BASE_REVISION}"
        source = str(config.base_model_name_or_path)
        if source != BASE_MODEL and not source.endswith("/" + expected_snapshot):
            raise ValueError(f"adapter declares a different base: {source!r}")
        if config.peft_type != "LORA" or config.revision not in (None, BASE_REVISION):
            raise ValueError("adapter must be LoRA on the pinned base revision")
        with (adapter_path / "adapter_model.safetensors").open("rb") as weights:
            digest = hashlib.file_digest(weights, "sha256").hexdigest()
        descriptor = {
            "id": model_ref,
            "revision": revision,
            "weights_sha256": digest,
            "config_sha256": hashlib.sha256((adapter_path / "adapter_config.json").read_bytes()).hexdigest(),
        }
    configure_float32_matmul_precision()
    processor = AutoProcessor.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    apply_image_pixel_bounds(processor, MIN_PIXELS, MAX_PIXELS)
    model = from_pretrained_verified(
        AutoModelForImageTextToText,
        BASE_MODEL,
        excuse_task_head=False,
        revision=BASE_REVISION,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="flash_attention_2",
    )
    apply_family_patches(model.config, None)
    finalize_loaded_model(model)
    if adapter_path is not None:
        # Halo compares saved tensors with the live PEFT parameters and restores renamed keys.
        model = apply_adapter(
            str(adapter_path),
            model,
            adapter_processor=None,
            base_processor=processor,
            log=logging.getLogger(__name__).info,
        )
        live_keys = set(get_peft_model_state_dict(model, save_embedding_layers=False))
        if not live_keys or live_keys != set(read_adapter_keys(str(adapter_path))):
            raise ValueError("adapter weights do not exactly cover its configured LoRA parameters")
        descriptor["verified_adapter_tensors"] = len(live_keys)
    return model.eval(), processor, descriptor


@torch.inference_mode()
def generate_answer(model, processor, image, prompt=PROMPT, max_new_tokens=MAX_NEW_TOKENS):
    """Generate from fresh RGB pixels and the prompt, excluding all image metadata and row fields."""
    rgb = image.convert("RGB")
    pixels = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    rendered = processor.apply_chat_template(
        model_messages(prompt), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    encoded = run_vlm_processor(processor, [rendered], [[pixels]]).to(model.device)
    if "pixel_values" not in encoded or "image_grid_thw" not in encoded:
        raise ValueError("the Qwen processor did not emit image features and grid")
    output = model.generate(
        **encoded,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        return_dict_in_generate=False,
        eos_token_id=processor.tokenizer.eos_token_id,
        pad_token_id=processor.tokenizer.pad_token_id,
    )
    tokens = output[0, encoded["input_ids"].shape[1] :].tolist()
    if tokens and tokens[-1] == processor.tokenizer.eos_token_id:
        tokens.pop()
    return processor.tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def evaluate(args):
    root = args.data_root.resolve(strict=True)
    manifest = root / f"{args.split}.jsonl"
    manifest_digest = verify_manifest_digest(manifest)
    scenes = load_manifest(manifest)
    if args.split != "dev" and (args.limit is not None or args.shuffle_images):
        raise ValueError("subsets and shuffled image controls apply only to development data")
    if args.limit is not None and not 0 < args.limit <= len(scenes):
        raise ValueError("--limit must be between 1 and the number of development images")
    scenes = scenes[: args.limit]
    images = image_assignment(scenes, args.shuffle_images, args.seed)
    if args.output.exists():
        raise FileExistsError(f"preserve previous predictions: {args.output}")
    set_seed(args.seed)
    model, processor, descriptor = load_checkpoint(args.model, args.revision)
    settings = {
        "protocol": 1,
        "manifest_sha256": manifest_digest,
        "split": args.split,
        "seed": args.seed,
        "limit": args.limit,
        "shuffle_images": args.shuffle_images,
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
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
    }
    outcomes = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        print(json.dumps({"settings": settings, "model": descriptor}), file=output, flush=True)
        for scene, image_scene in zip(scenes, images, strict=True):
            path = (root / image_scene["image"]).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError("image resolves outside the dataset root")
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest != image_scene["sha256"]:
                raise ValueError(f"image bytes differ from frozen manifest for {image_scene['id']}")
            with Image.open(io.BytesIO(data)) as image:
                raw = generate_answer(model, processor, image)
            prediction = {"id": scene["id"], "image_id": image_scene["id"], "image_sha256": digest, "raw": raw}
            print(json.dumps(prediction, ensure_ascii=False), file=output, flush=True)
            outcomes.append(score_answer(scene, raw))
    return {"settings": settings, "model": descriptor, **score_report(scenes, outcomes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--model", required=True, help="Qwen/Qwen3.5-9B, local LoRA adapter, or Hub adapter ID")
    parser.add_argument("--revision", help="full commit SHA for a Hub adapter")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--limit", type=int, help="evaluate the first N development scenes")
    parser.add_argument("--shuffle-images", action="store_true", help="development-only wrong-image control")
    parser.add_argument("--output", required=True, type=Path, help="new JSONL path for raw per-image generations")
    sys.stdout.write(json.dumps(evaluate(parser.parse_args()), allow_nan=False, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
