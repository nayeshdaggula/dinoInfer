"""Make a tiny random-weight Krea 2 pipeline and what diffusers computes with
it, so dino's version can be checked without the gated 36 GB checkpoint.

    python tools/make_krea_reference.py tests/fixtures/tiny-krea2

Needs torch, diffusers (with Krea2Pipeline), transformers (with Qwen3-VL) and
safetensors. Writes, in diffusers' own folder layout:

  text_encoder/   a tiny Qwen3-VL; reference.safetensors: input ids (padding
                  in the middle, as Krea lays prompts out) and the tapped
                  hidden states after the system prefix is dropped
  transformer/    a tiny Krea 2 transformer; reference.safetensors: one call
  vae/            a tiny Qwen-Image VAE; reference.safetensors: one decode
  reference.safetensors   the whole thing: tapped text states in, starting
                  noise, two Euler steps with diffusers' scheduler, the picture
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, Krea2Transformer2DModel
from safetensors.torch import save_file
from transformers import Qwen3VLConfig, Qwen3VLModel

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)


def randomize(model, std):
    # Real initializations leave norms and tables at fixed values, which would
    # hide mistakes in them. Every parameter gets random values instead.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("gamma"):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            else:
                p.normal_(0.0, std)
    return model.float().eval()


# --- text encoder: hidden states tapped from several layers ------------------
taps, prefix = (1, 3, 5), 2
text_cfg = dict(
    vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6, tie_word_embeddings=True,
    rope_parameters={"rope_type": "default", "rope_theta": 5000000.0, "mrope_section": [2, 3, 3], "mrope_interleaved": True},
)
vision_cfg = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, deepstack_visual_indexes=[])
encoder = randomize(Qwen3VLModel(Qwen3VLConfig(text_config=text_cfg, vision_config=vision_cfg)), 0.05)
encoder.save_pretrained(out / "text_encoder", safe_serialization=True)
# Krea's layout: [system prefix | prompt | padding | suffix].
ids = torch.tensor([[11, 12, 40, 41, 42, 43, 0, 0, 0, 90, 91]])
mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1]], dtype=torch.bool)
position_ids = (mask.long().cumsum(-1) - 1).clamp(min=0).unsqueeze(0).expand(3, -1, -1)
with torch.no_grad():
    states = encoder(input_ids=ids, attention_mask=mask, position_ids=position_ids, output_hidden_states=True).hidden_states
tapped = torch.stack([states[i] for i in taps], dim=2)[0, prefix:]  # [tokens, taps, hidden]
real = mask[0, prefix:]
save_file(
    {"ids": ids[0][mask[0]].float(), "taps": torch.tensor(taps, dtype=torch.float32), "prefix": torch.tensor([float(prefix)]),
     "states": tapped[real].contiguous()},
    out / "text_encoder" / "reference.safetensors",
)
text = tapped[real][None]  # what the transformer sees: real tokens only

# --- transformer ---------------------------------------------------------------
config = dict(
    in_channels=16, num_layers=2, attention_head_dim=32, num_attention_heads=4, num_key_value_heads=2,
    intermediate_size=96, timestep_embed_dim=32, text_hidden_dim=64, num_text_layers=len(taps),
    text_num_attention_heads=2, text_num_key_value_heads=2, text_intermediate_size=96,
    num_layerwise_text_blocks=2, num_refiner_text_blocks=2, axes_dims_rope=(8, 12, 12), rope_theta=1000.0, norm_eps=1e-5,
)
transformer = randomize(Krea2Transformer2DModel(**config), 0.1)
transformer.save_pretrained(out / "transformer", safe_serialization=True)
grid_h, grid_w = 3, 4
n_img = grid_h * grid_w


def position(n_text):
    image_ids = torch.zeros(grid_h, grid_w, 3)
    image_ids[..., 1] = torch.arange(grid_h)[:, None]
    image_ids[..., 2] = torch.arange(grid_w)[None, :]
    return torch.cat([torch.zeros(n_text, 3), image_ids.reshape(-1, 3)])


# One call, with a padding token in the text, as the pipeline passes it.
padded = torch.cat([tapped[None], torch.randn(1, 1, len(taps), 64)], dim=1)
padded_mask = torch.cat([real, torch.tensor([False])])[None]
latents = torch.randn(1, n_img, 16)
with torch.no_grad():
    velocity = transformer(latents, padded, torch.tensor([0.7]), position(padded.shape[1]), encoder_attention_mask=padded_mask, return_dict=False)[0]
save_file(
    {"hidden_states": latents[0].contiguous(), "encoder_hidden_states": padded[0].contiguous(), "mask": padded_mask[0].float(),
     "timestep": torch.tensor([0.7]), "grid": torch.tensor([float(grid_h), float(grid_w)]), "velocity": velocity[0].contiguous()},
    out / "transformer" / "reference.safetensors",
)

# --- VAE -----------------------------------------------------------------------
z = 4
vae = randomize(AutoencoderKLQwenImage(base_dim=8, z_dim=z, dim_mult=[1, 2, 2, 2], num_res_blocks=1,
                                       latents_mean=[0.1, -0.2, 0.3, 0.0], latents_std=[1.5, 0.8, 1.2, 2.0]), 0.08)
vae.save_pretrained(out / "vae", safe_serialization=True)
mean = torch.tensor(vae.config.latents_mean).view(1, z, 1, 1, 1)
std = torch.tensor(vae.config.latents_std).view(1, z, 1, 1, 1)


def decode(normalized):  # [1, z, h, w] as the transformer leaves them
    with torch.no_grad():
        return vae.decode(normalized[:, :, None] * std + mean, return_dict=False)[0][0, :, 0]


lat = torch.randn(1, z, 4, 5)
image = decode(lat)
print("vae: share of pixels not clamped", ((image > -1) & (image < 1)).float().mean().item())
save_file({"latents": lat[0].contiguous(), "size": torch.tensor([4.0, 5.0]), "image": image.contiguous()}, out / "vae" / "reference.safetensors")

# --- the whole denoising loop, with diffusers' scheduler ------------------------
steps, mu = 2, 1.15
scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, base_shift=0.5, max_shift=1.15,
                                            base_image_seq_len=256, max_image_seq_len=6400, time_shift_type="exponential")
scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)
noise = torch.randn(1, n_img, 16)
x = noise.clone()
with torch.no_grad():
    for t in scheduler.timesteps:
        v = transformer(x, text, (t / 1000).expand(1), position(text.shape[1]), return_dict=False)[0]
        x = scheduler.step(v, t, x, return_dict=False)[0]
# Unpack [grid_h * grid_w, z * 2 * 2] into [z, 2 * grid_h, 2 * grid_w].
lat = x.view(1, grid_h, grid_w, z, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(1, z, 2 * grid_h, 2 * grid_w)
picture = decode(lat)
save_file({"noise": noise[0].contiguous(), "steps": torch.tensor([float(steps)]), "mu": torch.tensor([mu]),
           "sigmas": scheduler.sigmas.float(), "image": picture.contiguous()}, out / "reference.safetensors")
(out / "model_index.json").write_text(json.dumps({"_class_name": "Krea2Pipeline", "text_encoder_select_layers": list(taps), "prefix_tokens": prefix}))
print("wrote", out, "sigmas", scheduler.sigmas.tolist(), "picture", tuple(picture.shape))
