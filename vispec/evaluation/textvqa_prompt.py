from .benchmarks import INSTRUCTIONS

LONG_INSTRUCTION = "Perform an OCR task on the provided image. Please extract the text accurately and provide a detailed explanation of the process. Ensure the response is comprehensive and well-structured."
# The short-answer instruction of the Qwen runs (benchmarks.INSTRUCTIONS), also LLaVA's own
# short-answer prompt for TextVQA and GQA.
SHORT_INSTRUCTION = INSTRUCTIONS[("textvqa", "short")]


def instruction(args):
    """The answer-style instruction for --prompt-style (long when the flag is absent)."""
    style = getattr(args, "prompt_style", "long")
    if style not in ("long", "short"):
        raise ValueError(f"unknown prompt style {style!r}")
    return SHORT_INSTRUCTION if style == "short" else LONG_INSTRUCTION


def build_prompt(data, args):
    from transformers import AutoProcessor

    if "Qwen2.5-VL" in args.model:
        min_pixels = 256 * 28 * 28
        max_pixels = 1280 * 28 * 28
        processor = AutoProcessor.from_pretrained(
            args.model, use_fast=True, min_pixels=min_pixels, max_pixels=max_pixels
        )
    else:
        processor = AutoProcessor.from_pretrained(args.model)

    examples = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions.",
                },
            ],
        }
    ]
    images = [data["image"]]

    examples.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": data["question"],
                },
                {
                    "type": "text",
                    "text": instruction(args),
                },
                {"type": "image"},
            ],
        }
    )

    # create the prompt input
    prompt_input = processor.apply_chat_template(examples, add_generation_prompt=True)
    inputs = processor(images=images, text=prompt_input, return_tensors="pt").to(
        "cuda:0"
    )

    return inputs
