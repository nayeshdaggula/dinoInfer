"""Write reference outputs for the vision half of an image-text model.

    .venv/bin/python tools/make_vision_reference.py models/SmolVLM-256M-Instruct

Makes one fixed test picture and stores, in <model_dir>/reference/:
  test_image.png        the picture, 512 x 512
  vision_pixels.bin     the picture as the encoder receives it, f32 [3, 512, 512]
  vision_hidden.bin     vision encoder output, f32 [patches, vision_hidden]
  vision_tokens.bin     connector output: the rows spliced into the text
                        sequence, f32 [image_tokens, text_hidden]
  vision.json           the shapes, and the image question described below

It also asks one question about the picture through the model's own
processor, with tiling off so the picture is a single view:
  image_pixels.bin      the picture as the processor prepared it, f32 [3, 512, 512]
  image_logits.bin      logits at every position of the prompt, f32 [tokens, vocab]
  test_image_wide.png   the same picture stretched to 640 x 400
  image_wide_pixels.bin what the processor makes of that one, f32 [3, 512, 512]
vision.json holds the question, the prompt text before and after the image
placeholder is expanded, its token ids, and the model's answer.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def test_image(size: int) -> np.ndarray:
    """A picture with gradients, a disc and stripes: varied, and easy to remake."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    r = 255 * x
    g = 255 * y
    b = 255 * (0.5 + 0.5 * np.sin(20 * x) * np.cos(14 * y))
    disc = (x - 0.35) ** 2 + (y - 0.4) ** 2 < 0.04
    r[disc], g[disc], b[disc] = 240, 60, 30
    stripes = (y > 0.75) & ((x * 16).astype(int) % 2 == 0)
    r[stripes], g[stripes], b[stripes] = 20, 20, 20
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


def main(model_dir: Path) -> None:
    out = model_dir / "reference"
    out.mkdir(exist_ok=True)
    config = json.loads((model_dir / "config.json").read_text())
    size = config["vision_config"]["image_size"]
    pre = json.loads((model_dir / "preprocessor_config.json").read_text())
    mean, std = np.array(pre["image_mean"], np.float32), np.array(pre["image_std"], np.float32)

    pixels_u8 = test_image(size)
    Image.fromarray(pixels_u8).save(out / "test_image.png")
    # Rescale to 0..1, normalize, and put channels first: what the processor does.
    pixels = ((pixels_u8.astype(np.float32) * pre["rescale_factor"] - mean) / std).transpose(2, 0, 1)

    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.float32).eval()
    patch = config["vision_config"]["patch_size"]
    with torch.no_grad():
        px = torch.from_numpy(pixels)[None]
        mask = torch.ones(1, size // patch, size // patch, dtype=torch.bool)
        hidden = model.model.vision_model(pixel_values=px, patch_attention_mask=mask).last_hidden_state
        tokens = model.model.connector(hidden)

    pixels.astype("<f4").tofile(out / "vision_pixels.bin")
    hidden[0].numpy().astype("<f4").tofile(out / "vision_hidden.bin")
    tokens[0].numpy().astype("<f4").tofile(out / "vision_tokens.bin")
    shapes = {"pixels": list(pixels.shape), "hidden": list(hidden[0].shape), "tokens": list(tokens[0].shape)}
    print(shapes, "| hidden max", float(hidden.abs().max()), "| tokens max", float(tokens.abs().max()))

    # One question about the picture, through the processor, single view.
    proc = AutoProcessor.from_pretrained(model_dir)
    question = "What shape is in the picture?"
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    templated = proc.apply_chat_template(messages, add_generation_prompt=True)
    picture = Image.fromarray(pixels_u8)
    inputs = proc(text=templated, images=[picture], return_tensors="pt", do_image_splitting=False)
    with torch.no_grad():
        logits = model(**inputs).logits[0]
        answer_ids = model.generate(**inputs, max_new_tokens=40, do_sample=False)[0, inputs["input_ids"].shape[1]:]
    answer = proc.tokenizer.decode(answer_ids, skip_special_tokens=True)
    inputs["pixel_values"][0, 0].numpy().astype("<f4").tofile(out / "image_pixels.bin")
    logits.numpy().astype("<f4").tofile(out / "image_logits.bin")

    wide = picture.resize((640, 400))
    wide.save(out / "test_image_wide.png")
    wide_inputs = proc(text=templated, images=[wide], return_tensors="pt", do_image_splitting=False)
    wide_inputs["pixel_values"][0, 0].numpy().astype("<f4").tofile(out / "image_wide_pixels.bin")

    info = {
        **shapes,
        "question": question,
        "templated": templated,
        "expanded": proc.tokenizer.decode(inputs["input_ids"][0]),
        "ids": inputs["input_ids"][0].tolist(),
        "answer": answer,
    }
    (out / "vision.json").write_text(json.dumps(info))
    print("question:", question, "| answer:", repr(answer), "| prompt tokens:", len(info["ids"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
