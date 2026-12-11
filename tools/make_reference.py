"""Write reference token ids and logits from Hugging Face transformers.

The Rust engine is checked against these files. Run once per model, after
`dino quantize` if quantized weights should be checked too:
    .venv/bin/python tools/make_reference.py models/SmolLM2-135M
Output: <model_dir>/reference/prompts.json and raw little-endian f32 files
logits_<weights>_<prompt>.bin with shape [tokens, vocab], for f32 and for each
of q8, q4, mix whose file model.<weights>.safetensors exists.

The quantized references run the same transformers model with its weights
replaced by the values stored in the engine's quantized file. This file only
decodes that format (see src/quant.rs); it does not repeat the quantizer, so
the quantizer can change without touching this script.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

# Conversations for checking the chat template, when the model has one.
CHATS = [
    [{"role": "user", "content": "What is the capital of France?"}],
    [
        {"role": "system", "content": "You answer in one short sentence."},
        {"role": "user", "content": "Name a prime number."},
        {"role": "assistant", "content": "Seven is a prime number."},
        {"role": "user", "content": "  And another?\n"},
    ],
]
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n",
    "Edge devices have little memory, so a language model must be",
]
BLOCK = 32


def stored_values(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Decode one quantized matrix to f32. q is [rows, bytes], s is [rows, blocks].
    Signed bytes are 8-bit weights; unsigned bytes hold two 4-bit weights each."""
    if q.dtype == torch.int8:
        return (q.reshape(-1, BLOCK).float() * s.float().reshape(-1, 1)).reshape(q.shape[0], -1)
    # Byte i of a block holds weight i in its low half and weight i + 16 in
    # its high half. The header's low 10 bits are the scale, 2^(code/32 - 26);
    # its high 6 bits are the zero point in quarter levels.
    b = q.reshape(-1, BLOCK // 2).to(torch.int16)
    ints = torch.cat([b & 15, b >> 4], dim=1).float()
    header = s.reshape(-1, 1).to(torch.int32) & 0xFFFF
    # float32 arithmetic in the engine's order: scale * (integer - zero)
    scale = torch.pow(torch.tensor(2.0), (header & 1023).float() / 32.0 - 26.0)
    return (scale * (ints - (header >> 10).float() * 0.25)).reshape(q.shape[0], -1)


def main(model_dir: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    out_dir = model_dir / "reference"
    out_dir.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    except ValueError:
        # Image-text models; fed text only here, which exercises the decoder.
        model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.float32)
    model.eval()
    all_ids = [tok(text, return_tensors="pt").input_ids for text in PROMPTS]

    for weights in ["f32", "q8", "q4", "mix"]:
        path = model_dir / ("model.safetensors" if weights == "f32" else f"model.{weights}.safetensors")
        if not path.exists():
            print(f"{weights}: no {path.name}, skipped")
            continue
        file = load_file(path)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if f"{n}.q" in file:
                    w = stored_values(file[f"{n}.q"], file[f"{n}.s"])
                    if f"{n}.c" in file:
                        # Calibrated matrices keep a factor per input column.
                        w = w * file[f"{n}.c"]
                    p.copy_(w)
                else:
                    p.copy_(file[n].float())
            for i, ids in enumerate(all_ids):
                logits = model(ids).logits[0]  # [tokens, vocab]
                logits.numpy().astype("<f4").tofile(out_dir / f"logits_{weights}_{i}.bin")
                print(weights, i, "->", repr(tok.decode(int(logits[-1].argmax()))))
        del file

    entries = [{"text": text, "ids": ids[0].tolist()} for text, ids in zip(PROMPTS, all_ids)]
    chats = []
    if tok.chat_template:
        for messages in CHATS:
            text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
            ids = ids["input_ids"] if hasattr(ids, "keys") else ids
            chats.append({"messages": messages, "text": text, "ids": list(ids)})
        print(f"chat template: {len(chats)} conversations recorded")
    else:
        print("chat template: none in this model")
    (out_dir / "prompts.json").write_text(json.dumps({"prompts": entries, "chats": chats}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
