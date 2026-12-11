"""Make tiny models with random weights, plus reference logits.

    .venv/bin/python tools/make_tiny_models.py

Writes tests/fixtures/tiny-qwen3 (dense), tiny-qwen3-moe (mixture of
experts), tiny-phi3 (like Phi-3-mini), tiny-phi4 (like Phi-4-mini) and
tiny-gemma3 (Gemma 3 text), tiny-qwen2 (Qwen2 / Qwen2.5), tiny-mistral,
tiny-llama32 (like Llama 3.2) and tiny-smollm3. Each holds config.json,
model.safetensors and reference/ with token ids and logits from Hugging Face
transformers.
tiny-whisper (speech to text) also holds a short sound file and the
reference for each stage: sound features, encoder output, decoder logits
and the token ids of a greedy transcription.

Random weights say nothing about language, but they exercise the exact
arithmetic of the architecture, so the engine can be checked against the
reference implementation without downloading a 60 GB model. Files use the
tensor names real Qwen3 checkpoints on the Hub use (confirmed against the
header of Qwen/Qwen3-30B-A3B): one tensor per expert, router at mlp.gate.
The fixtures are small enough to keep in the repository and are used by
`cargo test`.
"""
import copy
import json
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import Gemma3ForCausalLM, Gemma3TextConfig, Phi3Config, Phi3ForCausalLM
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers import LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM
from transformers import Qwen2Config, Qwen2ForCausalLM, SmolLM3Config, SmolLM3ForCausalLM
from transformers import GenerationConfig, WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration

ROOT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
# Head size 32 with hidden 64 and 4 heads: deliberately not hidden / heads,
# as in real Qwen3 models.
COMMON = dict(
    vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
    num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=256,
    rms_norm_eps=1e-6, tie_word_embeddings=False,
)
PROMPTS = [[5, 17, 3, 90, 41, 41, 7, 62, 100, 2, 9], [127, 0, 64, 64, 64, 1, 33, 8, 120, 77, 15, 4, 50, 51]]


def randomize(model: torch.nn.Module) -> None:
    """Default init is tiny, which would make every expert and logit nearly
    equal. Larger weights make routing and outputs vary from token to token."""
    gen = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1:
                p.copy_(1.0 + 0.2 * (torch.rand(p.shape, generator=gen) - 0.5))
            else:
                p.copy_(torch.randn(p.shape, generator=gen) * (1.5 / p.shape[-1] ** 0.5))


def hub_tensors(model: torch.nn.Module) -> dict:
    """State dict under the names checkpoints on the Hub use."""
    out = {}
    for name, p in model.state_dict().items():
        if name.endswith("mlp.experts.gate_up_proj"):
            base = name.removesuffix("gate_up_proj")
            for e, both in enumerate(p):
                gate, up = both.chunk(2, dim=0)  # rows: gate first, then up
                out[f"{base}{e}.gate_proj.weight"] = gate.contiguous()
                out[f"{base}{e}.up_proj.weight"] = up.contiguous()
        elif name.endswith("mlp.experts.down_proj"):
            base = name.removesuffix("down_proj")
            for e, down in enumerate(p):
                out[f"{base}{e}.down_proj.weight"] = down.contiguous()
        elif name == "lm_head.weight" and model.config.tie_word_embeddings:
            pass  # checkpoints of tied models store the embedding only
        else:
            out[name] = p.contiguous()
    return out


def build(name: str, model: torch.nn.Module, config: dict) -> None:
    out = ROOT / name
    (out / "reference").mkdir(parents=True, exist_ok=True)
    randomize(model)
    model.eval()
    save_file(hub_tensors(model), out / "model.safetensors")
    (out / "config.json").write_text(json.dumps(config, indent=1))
    for i, ids in enumerate(PROMPTS):
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0]
        logits.numpy().astype("<f4").tofile(out / "reference" / f"logits_f32_{i}.bin")
    (out / "reference" / "prompts.json").write_text(json.dumps({"prompts": [{"ids": ids} for ids in PROMPTS], "chats": []}))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{name}: {len(hub_tensors(model))} tensors, {size // 1024} KB, logits up to {float(logits.abs().max()):.1f}")


dense = dict(COMMON, model_type="qwen3", rope_theta=10000.0)
build("tiny-qwen3", Qwen3ForCausalLM(Qwen3Config(**COMMON)), dense)

moe_extra = dict(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[1])
moe_model = Qwen3MoeForCausalLM(Qwen3MoeConfig(**COMMON, **moe_extra))
build("tiny-qwen3-moe", moe_model, dict(COMMON, model_type="qwen3_moe", rope_theta=10000.0, **moe_extra))

# Show that routing actually varies, so the test means something.
with torch.no_grad():
    hidden = moe_model.model.embed_tokens(torch.tensor([PROMPTS[1]]))
    _, _, picks = moe_model.model.layers[0].mlp.gate(moe_model.model.layers[0].post_attention_layernorm(hidden)[0])
print("experts picked in layer 0 for the first tokens:", picks[:6].tolist())

# Phi: queries, keys and values in one matrix (qkv_proj), gate and up in
# another (gate_up_proj). Configs are written with the keys checkpoints on
# the Hub use; transformers turns them into its newer form on loading, so the
# reference is computed from the same file the engine reads. It also fills
# the dicts it is given, hence the copies.
PHI = dict(
    vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
    max_position_embeddings=256, rms_norm_eps=1e-5, rope_theta=10000.0, pad_token_id=0, bos_token_id=1, eos_token_id=2,
)
# Like Phi-3-mini-4k: as many key/value heads as heads, plain rotation, and a
# sliding window, here shorter than the prompts so that it shows.
phi3 = dict(PHI, num_key_value_heads=4, original_max_position_embeddings=256, tie_word_embeddings=False, rope_scaling=None, sliding_window=8)
build("tiny-phi3", Phi3ForCausalLM(Phi3Config(**copy.deepcopy(phi3))), dict(phi3, model_type="phi3"))

# Like Phi-4-mini: fewer key/value heads, output tied to the embedding, only
# the first three quarters of each head rotated, and long-context rotation
# (a factor per speed, plus a scale on attention from the two lengths).
longrope = dict(type="longrope", short_factor=[1.0, 1.1, 1.25, 1.4, 1.7, 2.0], long_factor=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
phi4 = dict(PHI, num_key_value_heads=2, original_max_position_embeddings=64, tie_word_embeddings=True, partial_rotary_factor=0.75, rope_scaling=longrope)
build("tiny-phi4", Phi3ForCausalLM(Phi3Config(**copy.deepcopy(phi4))), dict(phi4, model_type="phi3"))

# Gemma 3 text: windowed and full layers with their own rotation bases, a
# window (4) shorter than the prompts, attention scaled by a number that is
# not the head size, and logits squashed at the end.
gemma = dict(
    vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
    num_key_value_heads=2, head_dim=32, max_position_embeddings=256, rms_norm_eps=1e-6, hidden_activation="gelu_pytorch_tanh",
    query_pre_attn_scalar=24, sliding_window=4, layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 1000000.0}, "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}},
    final_logit_softcapping=12.0, attn_logit_softcapping=None, tie_word_embeddings=True, pad_token_id=0, eos_token_id=1, bos_token_id=2,
)
build("tiny-gemma3", Gemma3ForCausalLM(Gemma3TextConfig(**copy.deepcopy(gemma))), dict(gemma, model_type="gemma3_text"))


# The Llama relatives below share this shape: head size 16 = hidden / heads,
# as their real checkpoints have, and the keys checkpoints on the Hub use.
SMALL = dict(
    vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
    num_key_value_heads=2, hidden_act="silu", max_position_embeddings=256, rms_norm_eps=1e-6,
)

# Qwen2 / Qwen2.5: query, key and value projections have biases (`randomize`
# sets them near 1, far from zero). Real checkpoints switch the window off;
# here it is on, shorter than the prompts, from the second layer, so that the
# engine's reading of those three keys is checked too.
qwen2 = dict(SMALL, rope_theta=1000000.0, tie_word_embeddings=False, use_sliding_window=True, sliding_window=4, max_window_layers=1)
build("tiny-qwen2", Qwen2ForCausalLM(Qwen2Config(**copy.deepcopy(qwen2))), dict(qwen2, model_type="qwen2"))

# Mistral: in transformers 5 `sliding_window` limits every layer (Mistral 7B
# v0.1 says 4096, later ones null). Here it is shorter than the prompts.
mistral = dict(SMALL, rope_theta=10000.0, tie_word_embeddings=False, sliding_window=5)
build("tiny-mistral", MistralForCausalLM(MistralConfig(**copy.deepcopy(mistral))), dict(mistral, model_type="mistral"))

# Like Llama 3.2: a large rotation base, output tied to the embedding, head
# size given (here 32, not hidden / heads, so that the key matters), and
# "llama3" rotation, which slows the slow speeds down. The original length (64)
# is chosen so that the 16 speeds fall in all three of its ranges: two kept,
# one blended, the rest divided by `factor`.
llama3_rope = dict(factor=32.0, high_freq_factor=4.0, low_freq_factor=1.0, original_max_position_embeddings=64, rope_type="llama3")
llama32 = dict(SMALL, head_dim=32, rope_theta=500000.0, tie_word_embeddings=True, attention_bias=False, mlp_bias=False, rope_scaling=llama3_rope)
build("tiny-llama32", LlamaForCausalLM(LlamaConfig(**copy.deepcopy(llama32))), dict(llama32, model_type="llama"))

# SmolLM3: every second layer here (every fourth in the real model) leaves
# queries and keys unrotated, so layers 0 and 2 know positions and 1 and 3 do not.
smollm3 = dict(
    SMALL, num_hidden_layers=4, rope_theta=2000000.0, tie_word_embeddings=True, no_rope_layer_interval=2,
    use_sliding_window=False, sliding_window=None, attention_bias=False, mlp_bias=False,
    pad_token_id=0, bos_token_id=1, eos_token_id=2,
)
smol_model = SmolLM3ForCausalLM(SmolLM3Config(**copy.deepcopy(smollm3)))
assert smol_model.config.no_rope_layers == [1, 0, 1, 0], smol_model.config.no_rope_layers
build("tiny-smollm3", smol_model, dict(smollm3, model_type="smollm3"))

# Whisper: sound in, text out. Everything about the sound is kept at its real
# size (80 mel bands, 30 second windows, 1500 encoder positions), so the
# engine runs the same path as for a real checkpoint; only the widths, depths,
# vocabulary (128) and decoder length (32 tokens instead of 448) are small.
# The files use the keys checkpoints on the Hub use, and the reference is
# computed from those same files.
def whisper() -> None:
    out = ROOT / "tiny-whisper"
    (out / "reference").mkdir(parents=True, exist_ok=True)
    config = dict(
        model_type="whisper", vocab_size=128, num_mel_bins=80, d_model=64, encoder_layers=2, decoder_layers=2,
        encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=128, decoder_ffn_dim=128,
        max_source_positions=1500, max_target_positions=32, activation_function="gelu", scale_embedding=False,
        decoder_start_token_id=120, pad_token_id=119,  # the end token is chosen below
    )
    # As in real vocabularies, the marker for "no timestamps" comes after the
    # other special tokens, and any id above it would mean a time; there are none.
    start, english, transcribe, plain = 120, 121, 123, 127
    generation = dict(
        decoder_start_token_id=start, is_multilingual=True,
        lang_to_id={"<|en|>": english, "<|de|>": 122}, task_to_id={"transcribe": transcribe, "translate": 124},
        no_timestamps_token_id=plain, max_length=32,
    )
    model = WhisperForConditionalGeneration(WhisperConfig(**copy.deepcopy(config)))
    # Scales found by trial so that the transcription visits many tokens: with
    # weaker matrices or stronger biases a random model repeats one token.
    gen = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name == "model.encoder.embed_positions.weight":
                pass  # the fixed sine table every real checkpoint stores
            elif name.endswith("bias"):
                p.copy_(torch.randn(p.shape, generator=gen) * 0.05)
            elif name == "model.decoder.embed_tokens.weight":
                # Small, or the output, which is tied to this table, would
                # always favour the token just read.
                p.copy_(torch.randn(p.shape, generator=gen) * 0.05)
            elif name == "model.decoder.embed_positions.weight":
                p.copy_(torch.randn(p.shape, generator=gen) * 0.57)
            elif p.dim() == 1:
                p.copy_(1.0 + 0.2 * (torch.rand(p.shape, generator=gen) - 0.5))
            else:
                p.copy_(torch.randn(p.shape, generator=gen) * (3.0 / (p.numel() / p.shape[0]) ** 0.5))
    model.eval()
    tensors = {n: p.contiguous() for n, p in model.state_dict().items() if n != "proj_out.weight"}  # tied to the embedding
    save_file(tensors, out / "model.safetensors")

    # 6.5 seconds of tones that come and go, plus noise, as 16-bit sound. The
    # rest of the 30 second window is the silence real short clips have.
    rng = np.random.default_rng(1234)
    t = np.arange(int(6.5 * 16000)) / 16000
    sound = sum(a * np.sin(2 * np.pi * f * t) * (0.5 + 0.5 * np.sin(2 * np.pi * m * t)) for a, f, m in [(0.3, 220, 0.7), (0.2, 1330, 1.9), (0.1, 5100, 0.3)])
    samples = np.round((sound + 0.02 * rng.standard_normal(len(t))).clip(-1, 1) * 32767).astype("<i2")
    with wave.open(str(out / "tones.wav"), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(16000), f.writeframes(samples.tobytes())

    extractor = WhisperFeatureExtractor(feature_size=config["num_mel_bins"])
    waveform = samples.astype(np.float32) / 32768
    features = extractor(waveform, sampling_rate=16000, return_tensors="pt").input_features
    exact = extractor._np_extract_fbank_features(np.pad(waveform, (0, 480000 - len(waveform)))[None], "cpu")[0]
    print(f"tiny-whisper: features in single precision differ from double by {float(np.abs(exact - features[0].numpy()).max()):.2e}")
    features[0].numpy().astype("<f4").tofile(out / "reference" / "mel.bin")

    with torch.no_grad():
        encoded = model.model.encoder(features).last_hidden_state
    encoded[0].numpy().astype("<f4").tofile(out / "reference" / "encoder.bin")

    def greedy(suppress, begin_suppress, end):
        """Plain greedy decoding, written out so it does not depend on generate()."""
        ids = [start, english, transcribe, plain]
        while len(ids) < generation["max_length"] and (ids[-1] != end or len(ids) == 4):
            with torch.no_grad():
                logits = model(encoder_outputs=(encoded,), decoder_input_ids=torch.tensor([ids])).logits[0, -1]
            logits[suppress + (begin_suppress if len(ids) == 4 else [])] = -float("inf")
            ids.append(int(logits.argmax()))
        return ids

    # Choose the lists and the end token from what this model does, so the
    # test shows each rule at work. Forbidden at the start only: its first
    # choice, which must come back later. Forbidden always: its other
    # favourite. End token: one it then first reaches late in the window.
    free = greedy([], [], None)
    others = [t for t in free[4:] if t != free[4]]
    generation.update(begin_suppress_tokens=[free[4]], suppress_tokens=[max(others, key=others.count), 1, 2])
    endless = greedy(generation["suppress_tokens"], generation["begin_suppress_tokens"], None)
    end = next(t for i, t in enumerate(endless) if i >= 12 and t not in endless[:i])
    config.update(bos_token_id=end, eos_token_id=end, pad_token_id=end)
    generation.update(bos_token_id=end, eos_token_id=end, pad_token_id=end)
    (out / "config.json").write_text(json.dumps(config, indent=1))
    (out / "generation_config.json").write_text(json.dumps(generation, indent=1))
    ids = greedy(generation["suppress_tokens"], generation["begin_suppress_tokens"], end)
    assert free[4] in ids[5:] and ids[-1] == end and len(ids) < generation["max_length"], ids

    # The same through generate(), which builds the opening tokens and applies
    # the lists itself, reading the files just written.
    model.generation_config = GenerationConfig.from_pretrained(out)
    with torch.no_grad():
        generated = model.generate(features, language="en", task="transcribe", do_sample=False, num_beams=1)[0].tolist()
    assert generated == ids[4:-1], (generated, ids)  # generate() leaves out the opening tokens and the end token

    # Logits for a fixed token sequence: the opening tokens, then arbitrary ones.
    fixed = [start, english, transcribe, plain, 5, 17, 3, 90, 41, 41, 7, 62]
    with torch.no_grad():
        logits = model(encoder_outputs=(encoded,), decoder_input_ids=torch.tensor([fixed])).logits[0]
    logits.numpy().astype("<f4").tofile(out / "reference" / "logits.bin")
    (out / "reference" / "tokens.json").write_text(json.dumps({"fixed": fixed, "greedy": ids}))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"tiny-whisper: {len(tensors)} tensors, {size // 1024} KB, logits up to {float(logits.abs().max()):.1f}, greedy {ids}")


whisper()
