# Vision-Language Models for Food Description & Calorie Estimation

A side-by-side comparison of three open vision-language models on one structured task: look at a photo of a meal, describe it, and estimate a calorie range in a fixed format.

> *[Detailed food description]. Calories between [lower bound] and [upper bound].*

Built for **MET CS 788** at Boston University.

## Models compared

| Model | Size | Architecture style | How it's prompted |
|---|---|---|---|
| [BLIP (large)](https://huggingface.co/Salesforce/blip-image-captioning-large) | ~470M | Captioning model with a conditional text prefix | `Question: … Answer:` prefix |
| [Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) | 2B | Instruction-tuned chat VLM | Chat template with an image + text turn |
| [PaliGemma-3B-mix-224](https://huggingface.co/google/paligemma-3b-mix-224) | 3B | Multi-task VLM using task prefixes | `answer en …` task prefix |

The three were chosen to span the main prompting styles: a captioner that was never trained to follow instructions (BLIP), a chat-style instruction model (Qwen2-VL), and a task-prefix multitask model (PaliGemma). That shows how much following a structured output format depends on instruction tuning.

## What to look for

- **Format compliance:** does the model actually fill in the template, including the calorie bounds?
- **Description quality:** are the specific dishes and ingredients identified, or just "a plate of food"?
- **Calorie plausibility:** are the ranges in a sensible order of magnitude for the portion shown?

## Usage

```bash
pip install -r requirements.txt
# put your food photos in images/ (jpg/png/webp)
python caption_food.py --model all --image-dir images/
```

Each model writes `results/<model>_results.csv` with columns `image, output`.

The script picks CUDA, Apple Silicon (MPS), or CPU automatically. PaliGemma is a gated model: accept its license on Hugging Face and run `huggingface-cli login` first. The two larger models need several GB of memory, so a GPU is recommended.

## Tech

Python · PyTorch · Hugging Face Transformers · Pillow
