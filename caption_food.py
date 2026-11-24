"""Compare vision-language models on food description + calorie estimation.

Each model gets the same task: describe a food photo and give a calorie range
in a fixed format. Outputs are written to results/<model>_results.csv.

Usage:
    python caption_food.py --model all --image-dir images/
    python caption_food.py --model qwen2vl --image-dir images/
"""
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

TASK = ("Describe this food and estimate calories using the format: "
        "[Detailed food description]. Calories between [lower bound] and [upper bound].")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def to_device(inputs, device, dtype):
    """Move processor outputs to the device; cast only floating tensors (pixel values) to the model dtype."""
    return {k: (v.to(device, dtype) if torch.is_floating_point(v) else v.to(device))
            for k, v in inputs.items()}


def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


# ---------------------------------------------------------------------------
# Model wrappers: each returns a function image -> text
# ---------------------------------------------------------------------------
def load_blip(device, dtype):
    from transformers import BlipForConditionalGeneration, BlipProcessor
    name = "Salesforce/blip-image-captioning-large"
    processor = BlipProcessor.from_pretrained(name)
    model = BlipForConditionalGeneration.from_pretrained(name, dtype=dtype).to(device)
    prompt = f"Question: {TASK} Answer:"

    def run(image):
        inputs = to_device(processor(image, prompt, return_tensors="pt"), device, dtype)
        output = model.generate(**inputs, max_new_tokens=80)
        return processor.decode(output[0], skip_special_tokens=True)
    return run


def load_qwen2vl(device, dtype):
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    name = "Qwen/Qwen2-VL-2B-Instruct"
    processor = AutoProcessor.from_pretrained(name)
    model = Qwen2VLForConditionalGeneration.from_pretrained(name, dtype=dtype).to(device)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": TASK}]}]
    text_prompt = processor.apply_chat_template(messages, add_generation_prompt=True)

    def run(image):
        inputs = to_device(processor(text=[text_prompt], images=[image], return_tensors="pt"), device, dtype)
        output = model.generate(**inputs, max_new_tokens=150)
        # decode only the newly generated tokens, not the echoed prompt
        return processor.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return run


def load_paligemma(device, dtype):
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    name = "google/paligemma-3b-mix-224"   # gated: accept the license on Hugging Face first
    processor = AutoProcessor.from_pretrained(name)
    model = PaliGemmaForConditionalGeneration.from_pretrained(name, dtype=dtype).to(device)
    prompt = f"answer en {TASK}"           # PaliGemma task-prefix format

    def run(image):
        inputs = to_device(processor(images=image, text=prompt, return_tensors="pt"), device, dtype)
        output = model.generate(**inputs, max_new_tokens=80)
        return processor.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return run


MODELS = {"blip": load_blip, "qwen2vl": load_qwen2vl, "paligemma": load_paligemma}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all")
    parser.add_argument("--image-dir", type=Path, default=Path("images"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    images = sorted(p for p in args.image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"No images found in {args.image_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device, dtype = pick_device()
    print(f"Device: {device} ({dtype}) | {len(images)} images")

    for key in (MODELS if args.model == "all" else [args.model]):
        print(f"\n=== {key} ===")
        run = MODELS[key](device, dtype)
        rows = []
        for path in images:
            result = run(Image.open(path).convert("RGB")).strip()
            print(f"{path.name} -> {result}")
            rows.append([path.name, result])

        out = args.out_dir / f"{key}_results.csv"
        with open(out, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "output"])
            writer.writerows(rows)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
