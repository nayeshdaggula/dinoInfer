# Multimodal input (image, video, audio) pipelines for edge inference engines, state as of November 2026

Scope note: research done 2026-11-20. Items dated after mid-2026 (Gemma 4 12B Unified, LFM3-VL-2B, VisionPsy-Nano, Moondream 3.1, the Strata issue) come only from the web sources cited and could not be cross-checked against a second primary source in the time available; they are flagged "single source". Vendor-reported numbers are flagged "vendor". Where a number is derived by arithmetic from cited numbers it is in an Inferences block, not a Cited Findings block.

## 1. The standard vision-language pipeline and the operators it adds

### Takeaway
Every current small VLM is the same four-stage shape: preprocess (resize, optional tiling, normalise) -> vision encoder (ViT, or conv+attention hybrid) -> token-reducing connector (pixel-unshuffle/2x2 merge + 2-layer MLP is now the default) -> splice the resulting float vectors into the decoder input sequence in place of placeholder tokens. The decoder itself is unchanged except, for some families, the position scheme (M-RoPE in Qwen-VL) or a non-causal mask over the image span (Gemma 3 family in llama.cpp).

### Cited Findings

**Overall shape and why engines isolate it**
- llama.cpp describes the mechanism as: images are encoded into embeddings by a separate model component and those embeddings are fed to the language model; it keeps this outside core `libllama` because vision models vary too much in preprocessing and projection — [llama.cpp tools/mtmd README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/README.md)
- libmtmd's stated design is a unified interface modelled on Hugging Face `Processor` classes, supporting text, audio and image while respecting each model's chat template — [llama.cpp tools/mtmd README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/README.md)
- The splice is marker based: `mtmd_tokenize()` takes a prompt containing a media marker per bitmap and returns an ordered list of chunks (text chunk, image chunk, text chunk ...); media chunks are encoded to float embeddings of size `n_embd_inp * n_tokens`, text chunks stay token ids — [mtmd.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/mtmd.h)
- Two per-model decoder-side switches are exposed by the API: `mtmd_decode_use_non_causal()` (a non-causal attention mask must be set before decoding that chunk) and `mtmd_decode_use_mrope()` (model uses M-RoPE; chunks then report a separate temporal position count via `mtmd_input_chunk_get_n_pos()`) — [mtmd.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/mtmd.h)

**Preprocessing variants actually in use**
- Fixed square with a small set of resolutions: Gemma 3n normalises images to 256x256, 512x512 or 768x768 and always emits 256 tokens — [Gemma 3n model card](https://ai.google.dev/gemma/docs/gemma-3n/model_card?authuser=0)
- Configurable token budget instead of fixed resolution: Gemma 4 supports visual budgets of 70, 140, 280, 560 and 1120 tokens per image — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Native resolution up to a cap, then tiling plus thumbnail: LFM2.5-VL processes images up to 512x512 at native resolution without upscaling and preserving aspect ratio; larger images are split into non-overlapping 512x512 tiles plus a thumbnail for global context; defaults are `min_image_tokens=64`, `max_image_tokens=256`, `do_image_splitting=True` — [LFM2.5-VL-1.6B model card](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B)
- Upscale-then-tile (Idefics3/SmolVLM style): the SmolVLM paper resizes the longest edge to 1920 (256M/500M) or 1536 (2.2B) and divides the image into sub-images plus a downsized copy of the original — [SmolVLM paper, arXiv 2504.05299](https://arxiv.org/html/2504.05299v1)
- A 2026 on-device paper documents the same family's policy precisely: one global view plus N local 512-pixel tiles, each view yielding exactly 64 projected embeddings, so N_vis = 64 * (1 + N_local); it adds a floor rule (short side below 512 scaled up) and a 2048-pixel long-side cap (single source) — [VisionPsy-Nano, arXiv 2609.31746](https://arxiv.org/pdf/2609.31746)
- FastVLM's finding on tiling: setting the encoder's input resolution directly gives the best accuracy-latency trade-off; dynamic resolution (AnyRes) only wins at extreme resolutions such as 1536x1536, and if tiling is used fewer tiles (2x2) do better — [FastVLM paper, arXiv 2412.13303](https://arxiv.org/html/2412.13303)

**Vision encoders**
- SigLIP-B/16 (about 93M params) in SmolVLM-256M/500M; SigLIP-SO400M (listed as 400M and 428M in different sections) in SmolVLM-2.2B. A 512x512 image through SigLIP-B/16 is 1024 patch tokens before compression — [SmolVLM paper](https://arxiv.org/html/2504.05299v1)
- SigLIP2 NaFlex (variable aspect ratio / resolution): LFM2-VL used the shape-optimised 400M variant for the 1.6B model and the base 86M variant for the 450M model — [Liquid AI LFM2-VL blog](https://www.liquid.ai/en/blog/lfm2-vl-efficient-vision-language-models)
- SigLIP2 continued at dynamic resolution in Qwen3-VL: SigLIP2-SO-400M by default, SigLIP2-Large (300M) for the 2B and 4B models — [Qwen3-VL technical report, arXiv 2511.21631](https://arxiv.org/pdf/2511.21631)
- MobileNet-V5-300 in Gemma 3n: 300M params, supports 256/512/768 input, vendor-claimed 60 FPS on a Google Pixel and better than ViT Giant with 3x fewer parameters — [Hugging Face Gemma 3n blog](https://huggingface.co/blog/gemma3n)
- FastViTHD in FastVLM: 5 stages, depths [2, 12, 24, 4, 2], dims [96, 192, 384, 768, 1536]; stages 1-3 are RepMixer (convolutional) blocks, stages 4-5 are multi-head self-attention; 125.1M params; overall 64x downsampling — [FastVLM paper](https://arxiv.org/html/2412.13303)
- LFM3-VL-2B (released 27 Oct 2026 per one listing) uses a custom 164M encoder: 14 layers, 8 gated depthwise 2D convolutions and 6 bidirectional attention layers, 16x16 patches, 2D rotary embeddings (single source) — [LFM3-VL-2B model card](https://huggingface.co/LiquidAI/LFM3-VL-2B); release date from [mixpeek list](https://mixpeek.com/curated-lists/best-vision-language-models)
- Gemma 4 E2B/E4B: vision encoder about 150M params; 26B A4B and 31B: about 550M — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Encoder-free variant: Gemma 4 12B Unified has no separate vision or audio encoder; it projects raw image patches (and audio) directly into the LLM through lightweight linear layers (single source; not an edge-size model but shows the direction) — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Qwen3.5 small models (0.8B/2B/4B/9B) are vision-language with image and video input; the vision encoder is undisclosed according to DeepLearning.AI — [The Batch on Qwen3.5](https://www.deeplearning.ai/the-batch/alibabas-latest-flagship-models-are-open-weights-moe-performers-in-sizes-from-less-than-1b-parameters)

**Connectors**
- Pixel shuffle (space-to-depth) then MLP: SmolVLM rearranges features with pixel shuffle, reducing tokens by r^2, then an MLP maps to LLM input space; small models prefer aggressive r=4 — [SmolVLM paper](https://arxiv.org/html/2504.05299v1)
- LFM2-VL: 2-layer MLP with pixel unshuffle — [VentureBeat on LFM2-VL](https://venturebeat.com/ai/liquid-ai-wants-to-give-smartphones-small-fast-ai-that-can-see-with-new-lfm2-vl-model)
- LFM3-VL-2B: each 2x2 block of patches becomes one language token; projector 25M params — [LFM3-VL-2B model card](https://huggingface.co/LiquidAI/LFM3-VL-2B)
- Qwen3-VL: two-layer MLP merger compressing 2x2 visual features into one token (secondary source for the merger detail); plus DeepStack, which injects visual tokens from multiple ViT layers into corresponding early LLM layers — [Qwen3-VL technical report](https://arxiv.org/pdf/2511.21631); merger detail from [Chinese-language clipping of the report](https://chenshi221.pages.dev/Clippings/Qwen3-VL-Technical-Report)
- Perceiver resampler (cross-attention to fixed learned queries) was used by older MiniCPM-V 2.0; MiniCPM-V 4.6 instead advertises mixed 4x/16x visual token compression on a SigLIP2-400M encoder with a Qwen3.5-0.8B LLM — [MiniCPM-V 4.6 model card](https://huggingface.co/openbmb/MiniCPM-V-4.6)
- Moondream 3 preview: SigLIP-based encoder with multi-crop channel concatenation for token-efficient high resolution — [Moondream 3 preview model card](https://huggingface.co/moondream/moondream3-preview)

**Position handling on the decoder side**
- Qwen3-VL uses interleaved M-RoPE (temporal, height and width frequencies interleaved across bands rather than chunked) and replaces Qwen2.5-VL's absolute-time position scheme with text timestamp tokens for video — [Qwen3-VL technical report](https://arxiv.org/pdf/2511.21631)
- SmolVLM found learned positional tokens for tile position beat raw strings like `<row_1_col_2>`, which caused an "OCR loss plague" — [SmolVLM paper](https://arxiv.org/html/2504.05299v1)

### Inferences
- Operators a ViT/SigLIP-style encoder needs that a pre-norm RMSNorm/SwiGLU/RoPE causal decoder does not: (a) patch embedding, which is a stride=kernel Conv2d and is exactly equivalent to "cut into patches, flatten, one matmul plus bias" so no general convolution is needed; (b) learned absolute 2D position embedding table, with bilinear/bicubic interpolation when resolution is dynamic (NaFlex, Qwen), or 2D RoPE (LFM3 encoder); (c) LayerNorm with bias (mean subtraction plus variance, versus RMSNorm); (d) GELU (tanh-approx or exact) MLP rather than gated SiLU; (e) unmasked (bidirectional) attention, which is the decoder's attention with the mask removed and no KV cache; (f) biases on linear layers; (g) space-to-depth (pixel unshuffle) as a pure index permute; (h) optionally an attention-pooling head, normally unused by VLMs. Everything else (matmul, softmax, residual add) is shared. Derived from the encoder descriptions in the [SmolVLM paper](https://arxiv.org/html/2504.05299v1), [LFM3-VL-2B card](https://huggingface.co/LiquidAI/LFM3-VL-2B) and [FastVLM paper](https://arxiv.org/html/2412.13303).
- Hybrid encoders (FastViTHD, MobileNet-V5, LFM3's encoder) additionally require real 2D convolution (depthwise and pointwise, strided), and usually BatchNorm folded at export, plus per-architecture block wiring. These are the expensive families to support in a from-scratch engine; a pure SigLIP/SigLIP2 ViT is the cheap one.
- DeepStack (Qwen3-VL) is the one connector that touches the decoder's inner loop: it adds vision features to hidden states at specific early layers for the image positions, so it cannot be implemented purely as "replace input embeddings".
- For a mixture-of-experts language model nothing changes at the splice: image embeddings are just rows of the input hidden state and get routed like any other token. The only MoE-specific consideration is that a long image prefix touches experts as densely as text prefill does.

### Gaps
- Could not fetch `clip.cpp` source (raw URL 404; file may have been split or renamed), so the exact per-family projector enum and the operator list as implemented in llama.cpp are not verified here.
- Qwen3-VL-2B patch size, pixels-per-token and default min/max pixel settings were not confirmed from the official card; sources also conflict on the 2B LLM depth (28 vs 32 layers).
- Internal layer layout of MobileNet-V5-300 and the Gemma 4 150M encoder (type not stated on the model card) not found.
- Phi-4-multimodal architecture details were not researched beyond its MIT licence.

## 2. Tokens per image and CPU prefill cost / time to first token

### Takeaway
Visual token count is the dominant cost on CPU: the same half-billion-parameter class spans 64 to 1,088 tokens for one 512x512 image and a 23x range in phone TTFT. Budgets of 64-256 tokens per image give single-digit-second TTFT on current phones and about 15 s on a Raspberry Pi 5 with llama.cpp; upscale-and-tile policies (SmolVLM2 style) cost one to two minutes on mid-range phone CPUs.

### Cited Findings

**Tokens per image**

| Model | Tokens per image | Source |
|---|---|---|
| Gemma 3n | 256, regardless of 256/512/768 input | [Gemma 3n model card](https://ai.google.dev/gemma/docs/gemma-3n/model_card?authuser=0) |
| Gemma 4 (all sizes) | selectable 70 / 140 / 280 / 560 / 1120 | [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/) |
| Gemma 4 E2B in llama.cpp, one photo | 169 image tokens observed | [Rovai, SLMs on Raspberry Pi 5](https://mjrovai.com/articles/slm-on-raspberry-pi-mtp/) |
| FastVLM (FastViTHD) | 16 @256, 64 @512, 144 @768, 256 @1024, 1280 @2048 (2x2 tiles) | [FastVLM paper](https://arxiv.org/html/2412.13303) |
| LFM2.5-VL-450M | 256 @512x512, 242 @512x1024, 2,290 @2048x1024 | [VisionPsy-Nano Table 11](https://arxiv.org/pdf/2609.31746) |
| Qwen3.5-0.8B | 256 @512x512, 512 @512x1024, 2,048 @2048x1024 | [VisionPsy-Nano Table 11](https://arxiv.org/pdf/2609.31746) |
| SmolVLM2-500M, nanoVLM-460M-8k | 1,088 @512x512, 576 @512x1024, 576 @2048x1024 | [VisionPsy-Nano Table 11](https://arxiv.org/pdf/2609.31746) |
| VisionPsy-Flash (460M) | 64 @512x512, 192 @512x1024, 576 @2048x1024 | [VisionPsy-Nano Table 11](https://arxiv.org/pdf/2609.31746) |
| LFM2-VL-450M | about 96 tokens for a 256x384 image | [NYU Shanghai RITS note](https://rits.shanghai.nyu.edu/ai/liquid-ais-lfm2-vl-450m-vision-language-ai-in-half-a-billion-parameters/) |
| LLaVA-OneVision 0.5B @1152 | 7,290 | [FastVLM paper](https://arxiv.org/html/2412.13303) |
| LLaVA-1.5 (ViT-L/14 @336) | 576 | [FastVLM paper](https://arxiv.org/html/2412.13303) |

- SmolVLM per-tile count: secondary write-ups say each 384x384 patch compresses to 81 tokens (the 2.2B model with 3x3 shuffle) — [PyImageSearch on SmolVLM2](https://pyimagesearch.com/2025/06/23/smolvlm-to-smolvlm2-compact-models-for-multi-image-vqa/); the 2026 paper reports 64 per 512 view for the 460M-500M class — [VisionPsy-Nano](https://arxiv.org/pdf/2609.31746)

**Measured time to first token, phones (llama.cpp fork, Q4_0 language model, Q8_0 vision parts, warm median of 3, one 512x512 image; CPU / GPU seconds)**

| Model | Pixel 9 (Tensor G4, 12 GB) | Galaxy S23 (SD 8 Gen 2, 8 GB) | S25 Ultra (SD 8 Elite, 12 GB) | iPhone 15 (A16, 6 GB) |
|---|---|---|---|---|
| nanoVLM-460M-8k | 153.0 / 138.3 | 119.0 / 116.7 | 67.0 / 58.8 | 70.3 / 10.9 |
| SmolVLM2-500M | 128.2 / 136.1 | 135.5 / 113.7 | 48.7 / 64.3 | 72.1 / 10.7 |
| LFM2.5-VL-450M | 14.9 / 21.9 | 13.6 / 14.2 | 7.7 / 5.7 | 3.4 / 0.4 |
| Qwen3.5-0.8B | 21.4 / 25.7 | 22.0 / 19.9 | 8.4 / 10.4 | 5.0 / 0.7 |
| VisionPsy-Flash (64 tokens) | 6.1 / 16.4 | 6.1 / 5.9 | 2.7 / 2.6 | 5.9 / 0.3 |

Source for the whole table: [VisionPsy-Nano Table 12, arXiv 2609.31746](https://arxiv.org/pdf/2609.31746) (single source; TTFT defined there as encode ms + prefill ms, excluding model load).

- Same source at 2048x1024 on CPU: LFM2.5-VL 140.3 s (Pixel 9), 98.0 s (S23), 70.3 s (S25 Ultra); Qwen3.5-0.8B 311.4 s, 265.2 s, 127.5 s; SmolVLM2 62.1 s, 70.9 s, 29.2 s — [VisionPsy-Nano Table 12](https://arxiv.org/pdf/2609.31746)
- The paper observes that on Android the CPU path matches or beats GPU TTFT on several devices (notably Pixel 9 with Mali GPU), attributing it to kernel launch and synchronisation overhead on short visual prefixes and weaker quantised matmul kernels on Mali, while Metal on iPhone dominates — [VisionPsy-Nano Sec. B.4](https://arxiv.org/pdf/2609.31746)
- Peak resident memory at 512x512 on Android CPU: LFM2.5-VL about 500 MiB, Qwen3.5-0.8B about 866 MiB, SmolVLM2 about 1,236 MiB, VisionPsy-Flash about 750 MiB — [VisionPsy-Nano Table 13](https://arxiv.org/pdf/2609.31746)

**Raspberry Pi 5**
- Pi 5 8 GB, llama.cpp build 10073, Gemma 4 E2B QAT UD-Q4_K_XL (2.43 GiB) with `mmproj-F16`, CPU only, ctx 8192: prompt phase of 177 tokens including 169 image tokens took 15 s (11.69 tok/s, 85.5 ms per token) versus 24.0 ms per token for text prompts on the same server, i.e. vision prompt tokens were 3.6x more expensive; decode 10.96 tok/s with multi-token prediction — [Rovai, SLMs on Raspberry Pi 5](https://mjrovai.com/articles/slm-on-raspberry-pi-mtp/)
- Official LiteRT-LM text-only figures on Raspberry Pi 5 16 GB CPU: Gemma 4 E2B prefill 133 tok/s, decode 8 tok/s, TTFT 7.8 s, peak 1546 MB; E4B prefill 51 tok/s, decode 3 tok/s, TTFT 20.5 s, peak 3069 MB (vendor) — [LiteRT-LM Gemma 4 page](https://developers.google.com/edge/litert-lm/models/gemma-4.md.txt)

**Phones and laptops, vendor text-prefill rates useful for sizing image prefill**
- LiteRT-LM Gemma 4 E2B CPU prefill: 557 tok/s (Galaxy S26 Ultra), 532 tok/s (iPhone 17 Pro), 901 tok/s (MacBook Pro M4), 435 tok/s (Intel Lunar Lake); E4B 195, 159, 277 (M4 Max), 173 respectively (vendor) — [LiteRT-LM Gemma 4 page](https://developers.google.com/edge/litert-lm/models/gemma-4.md.txt)

**Laptop-class measurements**
- FastVLM on M1 Max MacBook Pro (encoder on Neural Engine via Core ML, LLM on GPU via MLX, FP16): FastVLM 1024px with Qwen2-0.5B, encoder 116.3 ms + prefill 50.5 ms = 166 ms TTFT; LLaVA-OneVision 1152px same LLM, encoder 2721.4 ms + prefill 11402.4 ms = 14124 ms; LLaVA-1.5 Vicuna-7B, encoder 127.4 ms + prefill 1170.0 ms — [FastVLM paper](https://arxiv.org/html/2412.13303)
- CPU-only encoder cost on a desktop Ryzen 7 9700X, 4 encoder threads (third-party engine "Strata", model named Qwen3.8-Flash-Next): warm encode 6.3-6.4 s at a 300-token cap, 34-36 s at 768 tokens, 67-68 s at 1024 tokens (single source) — [Strata issue 625](https://github.com/Niko1221/Strata/issues/625)
- Anecdote: about 15 s overall per image for Gemma 3 4B on an M1 Mac in llama.cpp, independent of image size — [Hacker News thread on llama.cpp vision](https://news.ycombinator.com/item?id=43943047)

### Inferences
- Pi 5 encoder share estimate: 177 prompt tokens at the measured text rate of 24.0 ms/token is about 4.2 s; the vision prompt took 15 s, so roughly 10-11 s (about 70%) is attributable to the vision encoder plus projector for a 169-token image with an f16 mmproj on four Cortex-A76 cores. Derived from [Rovai](https://mjrovai.com/articles/slm-on-raspberry-pi-mtp/).
- The 1,088-token figure for SmolVLM2/nanoVLM at 512x512 equals 17 x 64: the policy upscales to a 2048 long side, giving a 4x4 tile grid plus one global view. The 576 figure for 512x1024 and 2048x1024 equals 9 x 64 (2x4 tiles plus global). So the preprocessing policy, not the encoder, is why these models are 10-20x slower than LFM2.5-VL on the same phone; capping tiles to global-only would make them 64 tokens. Derived from [VisionPsy-Nano Table 11 and Sec. 4](https://arxiv.org/pdf/2609.31746).
- CPU encoder time grows faster than linearly in tokens (6.3 s at 300, 35 s at 768, 67 s at 1024 on the Ryzen figure): roughly 2.6x tokens gives 5.5x time, consistent with attention's quadratic term mattering at these sequence lengths. A CPU-first engine should therefore expose a hard image-token cap as a first-class setting.
- Practical budget for a CPU-first engine on 8 GB hardware: target 64-256 image tokens. At a Pi 5 text prefill of 40-130 tok/s (llama.cpp vs LiteRT-LM figures above) 256 image tokens is 2-6 s of decoder prefill for a 2B-effective model, before encoder time.

### Gaps
- No measured Raspberry Pi 5 numbers found for SmolVLM/SmolVLM2, Moondream, LFM2.5-VL or Qwen3-VL; Gemma 4 E2B is the only VLM with a concrete Pi 5 per-image figure.
- No clean encode-only versus prefill-only split found for any CPU run except the FastVLM (accelerator) table; the VisionPsy-Nano paper reports the sum.
- No 8 GB x86 laptop per-image TTFT measurements found (only Ryzen desktop and Apple Silicon).
- LFM3-VL-2B edge prefill/decode/memory numbers exist only as chart images on the model card and could not be read.
- MiniCPM-V 4.6 iPhone TTFT numbers are in a chart, not text.

## 3. Video input

### Takeaway
Small models treat video as a list of sampled frames run through the image path, with reduced per-frame token budgets and either text timestamps or temporal position ids; none of the edge-size models needs a dedicated video encoder. Cost is simply frames x tokens-per-frame of prefill, so 1-2 fps with 64-ish tokens per frame is the workable regime.

### Cited Findings
- Gemma 4: video is processed as frame sequences; maximum 60 seconds assuming one frame per second — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- LFM3-VL-2B: video supported, sampled at 2 fps, 4 to 768 frames by default, configurable; prompt uses `<|vision_start|><|video|><|vision_end|>` (single source) — [LFM3-VL-2B model card](https://huggingface.co/LiquidAI/LFM3-VL-2B)
- SmolVLM2: frames are rescaled to the encoder resolution (no tiling for video); frame averaging (temporal pooling by factors 2, 4, 8) was tested and rejected because it degraded video benchmark scores; training video length gains level off beyond about 3.5 minutes — [SmolVLM paper](https://arxiv.org/html/2504.05299v1)
- A reference SmolVLM2-2.2B pipeline samples up to 50 evenly spaced frames, about 4,050 image tokens at 81 per frame — [KDnuggets SmolVLM2 video pipeline](https://kdnuggets.com/local-video-summarization-pipeline-processing-frames-with-smolvlm2-2-2b)
- Qwen3-VL: text-based timestamp tokens per frame group replace absolute-time position encoding; interleaved M-RoPE carries a temporal axis — [Qwen3-VL technical report](https://arxiv.org/pdf/2511.21631)
- Qwen3.5 small models accept video; the 2B card reports VideoMME and VideoMMMU scores — [Qwen3.5-2B via DeepInfra listing](https://deepinfra.com/Qwen/Qwen3.5-2B)
- Gemma 3n uses KV-cache sharing to speed long audio/video prefill, vendor-claimed 2x faster prefill than Gemma 3 4B — [Hugging Face Gemma 3n blog](https://huggingface.co/blog/gemma3n)
- llama.cpp lists video as a supported input and ships SmolVLM2 video GGUFs; `mtmd.h` has per-family video templates (`DEFAULT`, `LFM3`, `LFM3_OMNI`, `QWEN3VL`), a `mtmd_get_video_config()` returning recommended frame rate, frame count and frame size, lazy bitmaps that load frames through a callback ("useful for large video inputs") and flags to mark frames as mergeable video frames — [llama.cpp multimodal docs](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/multimodal.md); [mtmd.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/mtmd.h)
- mistral.rs lists Gemma 3n with image, audio and video, and Qwen3-VL (dense and MoE) with image and video — [mistral.rs vision walkthroughs](https://ericlbuehler.github.io/mistral.rs/guides/models/vision-model-walkthroughs/)
- One measured study figure: SmolVLM2-2.2B at 794 ms/query "continuous" versus 1379 ms/query with temporal token generation (hardware not stated in the snippet; not edge-verified) — [Emergent Mind SmolVLM2 topic page](https://www.emergentmind.com/topics/smolvlm2)

### Inferences
- Gemma 4 at the lowest budget: 60 frames x 70 tokens = 4,200 tokens for a 60 s clip. At the LiteRT-LM Pi 5 CPU prefill rate of 133 tok/s (E2B, text) that is about 32 s of decoder prefill alone, plus 60 encoder passes; on a Galaxy S26 Ultra CPU (557 tok/s) about 7.5 s. Derived from [Gemma 4 card](https://gemma.ai/models/gemma-4/model-card/) and [LiteRT-LM page](https://developers.google.com/edge/litert-lm/models/gemma-4.md.txt).
- Engine-side, video needs no new operators: a frame sampler (decode is out of scope; accept raw RGB frames), the image path in a loop (or batched), a per-family prompt template that interleaves timestamps, and for Qwen-family a temporal position id. The 2x temporal patch merge in Qwen2/2.5/3-VL (two frames per temporal patch) is the only "temporal pooling" that lives inside an encoder and needs per-family code.
- Frame embeddings are independent of each other in all the frame-list designs, so they can be encoded lazily and streamed into prefill, bounding peak memory to one frame's activations.

### Gaps
- No measured end-to-end time for a short video clip on a phone, Pi 5 or 8 GB laptop was found for any model.
- Per-frame token counts for video in Gemma 4 (whether the 70-token budget is the video default), Qwen3.5 and LFM3-VL are not stated in the sources read.
- Whether llama.cpp decodes video files itself or expects the caller to supply frames was not confirmed from documentation.

## 4. Audio input

### Takeaway
Audio follows the same template as vision: log-mel spectrogram -> convolutional downsampling stem -> bidirectional transformer encoder -> adapter that downsamples to roughly 6-12.5 tokens per second -> splice. Audio is cheap in tokens (30 s is 188-375 tokens) but the encoder is large relative to small LLMs (about 300M in Gemma 4 E2B) and Whisper-style encoders work on fixed 30 s windows, which is the main streaming obstacle.

### Cited Findings
- Gemma 3n: USM-based audio encoder, 160 ms per token, i.e. 6.25 tokens per second, single channel — [Gemma 3n model card](https://ai.google.dev/gemma/docs/gemma-3n/model_card?authuser=0); [Hugging Face Gemma 3n blog](https://huggingface.co/blog/gemma3n)
- The Transformers Gemma 3n processor defaults to an audio sequence length of 188 tokens — [Transformers Gemma3n docs](https://huggingface.co/docs/transformers/model_doc/gemma3n)
- Gemma 4: audio on E2B, E4B and 12B only; audio encoder about 300M params on E2B/E4B; maximum audio length 30 seconds; tasks are ASR and speech translation — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Voxtral: Whisper large-v3 encoder emits 50 Hz embeddings; a 4x MLP adapter reduces to 12.5 Hz; log-mel front end with 128 bins and 160-sample hop; 30 s chunks encoded independently. The authors tested 50, 25, 12.5 and 6.25 Hz; 12.5 Hz showed little ASR degradation — [Voxtral paper, arXiv 2507.13264](https://arxiv.org/pdf/2507.13264)
- Voxtral Realtime: causal encoder, 2x conv stem to 50 Hz, 4x adapter to 12.5 Hz (80 ms per token), 750-frame sliding window — [Voxtral Realtime paper, arXiv 2602.11298](https://arxiv.org/html/2602.11298)
- Native encoder rates: 50 Hz Whisper-large-v2, 25 Hz Qwen2.5-Omni audio encoder, 12.5 Hz Qwen3-Omni AuT encoder; best LLM-side rate is roughly 6.25-12.5 Hz — [arXiv 2608.18132](https://arxiv.org/pdf/2608.18132)
- llama.cpp audio support: Ultravox 0.5, Voxtral Mini 3B, Qwen3-ASR 0.6B/1.7B; mixed audio+vision: Qwen2.5-Omni 3B/7B, Qwen3-Omni 30B-A3B, Gemma 4 E2B/E4B. Qwen2-Audio and SeaLLM-Audio have no pre-quantised GGUF "because results were very poor" — [llama.cpp multimodal docs](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/multimodal.md)
- llama.cpp API: audio enters as float PCM (`mtmd_bitmap_init_from_audio`, length n_samples * sizeof(float)); the model's sample rate is queried with `mtmd_get_audio_sample_rate()` (example 16000 for Whisper); experimental realtime audio stream functions (`mtmd_audio_stream_*`) exist — [mtmd.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/mtmd.h)
- ExecuTorch ships a Voxtral demo (audio+text LLM) on CPU via XNNPACK — [ExecuTorch success stories](https://docs.pytorch.org/executorch/stable/success-stories.html)
- Pi 5: Gemma 4 E2B is reported at around 13 tok/s decode with multi-token prediction "vision and sound" enabled, but no audio-specific timing was measured — [Rovai](https://mjrovai.com/articles/slm-on-raspberry-pi-mtp/)
- Edge quality (vendor): Gemma 4 E2B CoVoST 33.47, FLEURS 0.09; E4B 35.54 and 0.08 — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)

### Inferences
- Token arithmetic: 30 s of audio is 188 tokens at 6.25 Hz (Gemma) or 375 at 12.5 Hz (Voxtral/Qwen3-Omni). Decoder prefill for audio is therefore smaller than for one 256-token image; the encoder pass dominates.
- Extra operators for a Whisper-style encoder beyond the ViT set: STFT + mel filterbank (one-off DSP code, about a hundred lines, no library needed), Conv1d with stride 2 (the only true convolution; kernel 3), sinusoidal absolute positions, GELU, LayerNorm, bidirectional attention. USM/Conformer-style encoders (Gemma 3n/4) additionally need depthwise Conv1d modules, relative-position attention and 2D conv subsampling, i.e. materially more per-model code.
- Streaming: a fixed-window bidirectional encoder must re-encode on each update or chunk at fixed boundaries; only causal encoders (Voxtral Realtime style, 80 ms per token) allow incremental encoding with an encoder-side KV cache. For a minimal engine, chunked non-streaming audio is the cheap path.

### Gaps
- Gemma 4's audio token rate is not stated on its model card (only the 30 s cap); assumed but not confirmed equal to Gemma 3n's 6.25 Hz.
- No measured audio encoder latency on phone/Pi CPU was found for any model.
- Ultravox adapter rate not found. LFM3 "omni" exists as a llama.cpp video template name but no model card was read.

## 5. Best small open-weight multimodal models for edge, late 2026 (about 5B parameters or less)

### Takeaway
The field has consolidated around three families that all run in llama.cpp: Gemma 4 E2B/E4B (image+audio+video, Apache 2.0), Liquid's LFM2.5-VL / LFM3-VL (fastest prefill, custom licence) and Qwen3.5 0.8B-4B (image+video, Apache 2.0), with MiniCPM-V 4.6 and SmolVLM2 at the very small end. MoE language models paired with vision encoders exist (Gemma 4 26B-A4B, Moondream 3 9B-A2B, Qwen3-VL MoE, Qwen3.5-35B-A3B) but none is under 5B total parameters, so they do not fit 8 GB at 4-bit except Moondream 3 marginally.

### Cited Findings

| Model | Architecture | Modalities | Licence | Notes and source |
|---|---|---|---|---|
| Gemma 4 E2B | 2.3B effective (5.1B with per-layer embeddings), 35 layers, about 150M vision encoder, about 300M audio encoder, 128K ctx | text, image, audio, video frames | Apache 2.0 | MMMU Pro 44.2, MATH-Vision 52.4, OmniDocBench edit distance 0.290 (vendor). LiteRT-LM file 2.58 GB. [Model card](https://gemma.ai/models/gemma-4/model-card/); [LiteRT-LM page](https://developers.google.com/edge/litert-lm/models/gemma-4.md.txt) |
| Gemma 4 E4B | 4.5B effective (8B with embeddings), 42 layers, same encoders | same | Apache 2.0 | MMMU Pro 52.6, MATH-Vision 59.5, OmniDocBench 0.181 (vendor). LiteRT-LM file 3.65 GB. Same sources |
| Gemma 3n E2B/E4B (2025) | MatFormer nested LLM, MobileNet-V5-300 (300M) vision, USM audio | text, image, audio, video | Gemma licence | E2B about 5B actual params runs in as little as 2 GB accelerator memory, E4B about 8B in 3 GB (vendor). Older. [HF blog](https://huggingface.co/blog/gemma3n) |
| LFM3-VL-2B (Oct 2026, single source) | 1.92B: 1.73B LFM3 LM (24 layers: 13 gated short conv, 5 sliding-window attention, 6 global attention) + 164M conv/attention encoder + 25M projector; 128K ctx | text, image, video (no audio) | LFM Open License v1.0 | Vendor: average 71.4 over 62 vision benchmarks, "matches Gemma 4 12B" (71.7). Needs llama.cpp b11960+. [Model card](https://huggingface.co/LiquidAI/LFM3-VL-2B) |
| LFM2.5-VL-1.6B / 450M | LFM2.5-1.2B LM + SigLIP2 NaFlex 400M (1.6B model); 86M base encoder on the 450M; pixel unshuffle + MLP; 32K ctx | text, image | lfm1.0 | MMStar 50.67, OCRBench v2 41.44, MMMU val 40.56 for the 1.6B. Fastest measured phone TTFT among released 0.5B models. [Model card](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B); [VisionPsy-Nano](https://arxiv.org/pdf/2609.31746) |
| Qwen3.5 0.8B / 2B / 4B (Mar 2026) | dense LLM with undisclosed vision encoder, described as early-fusion; 262K ctx | text, image, video | Apache 2.0 | 4B said to beat GPT-5-nano on most vision benchmarks (vendor via press). 0.8B is slow at high resolution (2,048 tokens at 2048x1024). [The Batch](https://www.deeplearning.ai/the-batch/alibabas-latest-flagship-models-are-open-weights-moe-performers-in-sizes-from-less-than-1b-parameters); [VisionPsy-Nano](https://arxiv.org/pdf/2609.31746) |
| Qwen3-VL 2B / 4B (late 2025) | Qwen3 LLM + SigLIP2-Large 300M, 2x2 MLP merger, DeepStack, interleaved M-RoPE | text, image, video | Apache 2.0 on most sizes | [Technical report](https://arxiv.org/pdf/2511.21631) |
| MiniCPM-V 4.6 | SigLIP2-400M + Qwen3.5-0.8B (about 1.3B), LLaVA-UHD v4, mixed 4x/16x token compression | text, image, video | not confirmed here | Vendor: over 50% fewer vision-encoding FLOPs, about 1.5x token throughput vs Qwen3.5-0.8B; demos on iPhone 17 Pro Max, Redmi K70. [Model card](https://huggingface.co/openbmb/MiniCPM-V-4.6) |
| SmolVLM2 256M / 500M / 2.2B (2025) | SigLIP-B/16 93M + SmolLM2-135M/360M; SigLIP-SO400M + SmolLM2-1.7B; pixel shuffle + MLP | text, image, video | Apache 2.0 (not re-verified) | GPU memory at batch 1: 0.8 GB / 1.2 GB / 4.9 GB (unquantised). [SmolVLM paper](https://arxiv.org/html/2504.05299v1) |
| FastVLM 0.5B / 1.5B / 7B (2025) | FastViTHD 125M + Qwen2 LLM | text, image | Apple research licence (not re-verified) | 166 ms TTFT at 1024px on M1 Max with accelerators. [FastVLM paper](https://arxiv.org/html/2412.13303) |
| Phi-4-multimodal | not researched in detail | text, image, audio | MIT | [mixpeek list](https://mixpeek.com/curated-lists/best-vision-language-models) |
| VisionPsy-Nano / Flash 460M (Sep 2026) | nanoVLM-460M-8k base: SigLIP2-family encoder + SmolLM2 + pixel-shuffle MLP; Flash uses 64 tokens per 512 view | text, image | not stated | 62.3 / 61.4 normalised average on 17 benchmarks, highest among released 0.5B models per authors; whole VLM 393 MB at Q4_K_M. [Paper](https://arxiv.org/pdf/2609.31746) |

**MoE language model + vision encoder**
- Gemma 4 26B A4B: 25.2B total, 3.8B active, 30 layers, 8 active of 128 experts plus 1 shared expert, about 550M vision encoder, no audio encoder, 256K ctx; MMLU Pro 82.6 (vendor) — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Moondream 3 preview: 9B total, 2B active; 24 layers, first four dense, the rest MoE FFNs; 64 experts with 8 active per token; hidden dim 2048, GeGLU expert FFNs with inner/gate dim 1024; SigLIP-based encoder; 32K context; Business Source License 1.1 with an additional use grant — [Moondream 3 preview card](https://huggingface.co/moondream/moondream3-preview); [Moondream blog](https://moondream.ai/blog/moondream-3-preview)
- Moondream 3.1 9B A2B is listed with a different layout: SigLIP2 encoder, MoE decoder with 8 experts, top-2 routing, 1 shared expert, under a "Moondream License" (single source) — [moondream.ai model page](https://moondream.ai/models/moondream_3-1_9B_A2B)
- Qwen3-VL has MoE variants (mistral.rs implements `Qwen3VLMoE`), and Qwen3-Omni 30B-A3B runs in llama.cpp with audio+vision input — [mistral.rs supported models](https://ericlbuehler.github.io/mistral.rs/guides/models/vision-model-walkthroughs/); [llama.cpp multimodal docs](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/multimodal.md)
- Qwen3.5 MoE models: 397B-A17B, 122B-A10B, 35B-A3B, all vision-language, Apache 2.0 — [The Batch](https://www.deeplearning.ai/the-batch/alibabas-latest-flagship-models-are-open-weights-moe-performers-in-sizes-from-less-than-1b-parameters)
- A 35B MoE MiniCPM vision model is mentioned by an aggregator (unverified) — [The Open Weights VLM category](https://theopenweights.com/categories/vlm)

**RAM**
- Measured peak RSS on phones (Q4_0 LM, Q8_0 vision): 500 MiB LFM2.5-VL-450M, 866 MiB Qwen3.5-0.8B, 1,236 MiB SmolVLM2-500M at 512x512 — [VisionPsy-Nano Table 13](https://arxiv.org/pdf/2609.31746)
- LiteRT-LM peak CPU memory, text-only: Gemma 4 E2B 1,546 MB (Pi 5), 1,733 MB (S26 Ultra); E4B 3,069 MB (Pi 5), 3,283 MB (S26 Ultra) (vendor) — [LiteRT-LM Gemma 4 page](https://developers.google.com/edge/litert-lm/models/gemma-4.md.txt)
- Gemma 4 E2B Q4 GGUF 2.43 GiB plus separate f16 mmproj on Pi 5 8 GB — [Rovai](https://mjrovai.com/articles/slm-on-raspberry-pi-mtp/)

### Inferences
- MoE + vision on 8 GB: Moondream 3 at 9B total is about 5-5.5 GB at 4-bit, plausible on an 8 GB machine only with memory-mapped experts and little else running; Gemma 4 26B-A4B (about 14-15 GB at 4-bit) is not, unless the engine pages cold experts from disk. So for the stated target, MoE support and multimodal support are independent features that currently meet only in Moondream 3; the sensible first VLM target is a dense small model.
- Gemma 4 E-series per-layer embeddings (2.8B of E2B's 5.1B parameters) are lookup tables, i.e. exactly the "row-read" tensor class: only rows for tokens present are touched, and image/audio positions presumably use no per-layer token embedding rows at all (not confirmed in sources).

### Gaps
- RAM at 4-bit for most models comes from different engines and conditions; no single like-for-like table exists.
- Licences for MiniCPM-V 4.6, SmolVLM2 and FastVLM were not re-verified in this session.
- Could not verify an aggregator's claim that Qwen3-VL-8B is the top local pick at about 6 GB Q4 (site unreachable).
- No model was found pairing a MoE language model under 5B total parameters with a vision encoder.
- Comparable benchmark numbers across families (same harness) were only found for the 0.5B class.

## 6. How existing engines implement multimodal

### Takeaway
Engines either bolt on a separate encoder graph and file (llama.cpp mmproj, MNN `visual.mnn`, LiteRT-LM sections) or implement each model family natively in the host language (Ollama's Go engine, MLX-VLM, mistral.rs). In all of them the per-family code is preprocessing + projector + prompt template; the transformer blocks are shared. The encoder is conventionally kept at f16 (sometimes Q8) and offloaded to GPU where one exists.

### Cited Findings

**llama.cpp (libmtmd)**
- Two GGUF files: the language model and a multimodal projector (`mmproj`) holding the encoder and projection; `convert_hf_to_gguf.py --mmproj` produces it for current models; legacy converters live in `tools/mtmd/legacy-models` — [tools/mtmd README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/README.md)
- libmtmd replaced llava.cpp and was built on `clip.cpp`; `llama-mtmd-cli` replaced the per-model CLIs (`qwen2vl-cli`, `minicpmv-cli`, `gemma3-cli`); `clip-quantize-cli` was removed in the same change (PR 13460) — [tools/mtmd README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/README.md); [commit mirror](https://cdn04132025.gitlink.org.cn/replica/llama.cpp/commit/b4726345aca49e2ad62d615e6e370b3dbad6434f)
- Supported in `llama-cli`, `llama-server` (OpenAI-compatible chat completions) and `llama-mtmd-cli`; the projector is offloaded to GPU by default, `--no-mmproj-offload` keeps it on CPU; `-hf` auto-fetches the mmproj, `--no-mmproj` disables it — [docs/multimodal.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/multimodal.md)
- Context parameters include `image_min_tokens`/`image_max_tokens` for dynamic-resolution models (default read from metadata), `warmup` (run a warm-up encode pass after init), `n_threads`, `use_gpu`, and `batch_max_tokens` (default 1024) for batched encoding; there is a batch encode API and a memory-usage query — [mtmd.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/mtmd.h)
- The library is marked experimental and "under very heavy development" with breaking changes expected — [tools/mtmd README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/README.md)
- Typical packaging: Q4_K language model plus `mmproj-model-f16.gguf`; Gemma 3 conversion uses `--outtype f16 --mmproj` — [MobileVLM doc mirror](https://sources.debian.org/src/llama.cpp/6641%2Bdfsg-1/docs/multimodal/MobileVLM.md); [gemma3 doc mirror](https://git.mitjafelicijan.com/llmnpc/tree/llama.cpp/docs/multimodal/gemma3.md)
- Server limitation: speculative decoding is disabled for requests with image chunks because they occupy multiple KV positions; on Pi 5 `--mmproj` did not work together with multi-token prediction for Qwen3.5 while it did for Gemma 4 — [llama.cpp PR 12898 mirror](https://proxy-ga.blitzz.co/proxy/123456/github.com/ggml-org/llama.cpp/pull/12898); [Rovai](https://mjrovai.com/articles/slm-on-raspberry-pi-mtp/)

**Ollama**
- Since May 2025 (v0.7) Ollama runs multimodal models in its own Go engine on GGML rather than through llama.cpp, starting with Llama 4 Scout, Gemma 3 and Qwen 2.5 VL; its stated criticism of the prior design is that text decoder and vision encoder are split into separate models executed independently, and in the new engine each model is self-contained with its own projection layer — [Ollama blog](https://registry.ollama.ai/blog/multimodal-models)

**MLX-VLM (Apple Silicon)**
- Per-family Python model classes; supported families include Qwen2-VL, Qwen3-VL, Qwen3.5, Gemma 3/3n, Phi-4 Multimodal, Idefics3, with omni support for image, audio and video; conversion supports bit width, group size and mixed-precision recipes — [mlx-vlm overview](https://www.mintlify.com/yocxy2/mlx-vlm/introduction); [mlx-vlm PyPI mirror](https://simple-repository.app.cern.ch/project/mlx-vlm)
- A related tool (mlx-optiq) keeps vision and audio towers at bf16 and quantises only the language tower, on the grounds that 4-bit vision degrades OCR and fine detail — [mlx-optiq vision docs](https://mlx-optiq.pages.dev/docs/vision)

**LiteRT-LM / MediaPipe (Google)**
- Single `.litertlm` bundle; Gemma 4 E2B 2.58 GB, E4B 3.65 GB; CPU via XNNPACK and GPU backends benchmarked; CPU inference for Gemma 3n uses the XNNPACK delegate with 4 threads — [LiteRT-LM Gemma 4 page](https://developers.google.com/edge/litert-lm/models/gemma-4.md.txt); [gemma-3n-E2B-it-litert-lm card](https://huggingface.co/google/gemma-3n-E2B-it-litert-lm/blob/refs%2Fpr%2F2/README.md)
- GPU peak CPU-side memory is far lower than CPU-backend memory on Android (E2B 676 MB vs 1,733 MB on S26 Ultra) (vendor) — [LiteRT-LM Gemma 4 page](https://developers.google.com/edge/litert-lm/models/gemma-4.md.txt)
- Gemma 3n's per-layer embeddings are kept on CPU to reduce accelerator memory — [Hugging Face Gemma 3n blog](https://huggingface.co/blog/gemma3n)

**MNN (Alibaba)**
- The `llm-export` tool exports vision models (Qwen2-VL, Qwen2.5-VL) and audio models (Qwen2.5-Omni) to MNN with 4-bit quantisation by default (`--quant_bit`, `--quant_block`); the encoder is a separate `visual.mnn` (+ `.weight`) file, and `llm_config.json` carries `is_visual: true` and the vision processor settings; prompts embed `<img>` and `<audio>` tags — [llm-export README](https://github.zerozr99.workers.dev/wangzhaode/llm-export/blob/master/README_en.md); [LFM3-VL-2B-MNN card](https://huggingface.co/Juxoola/LFM3-VL-2B-MNN); [Arm learning path](https://learn.arm.com/learning-paths/cross-platform/multimodel_mnn_v9/6_mnn_restock_ticket/)

**ExecuTorch**
- Started with a single LLaVA 1.5 example tightly coupled to the Llama definition; a July 2025 RFC added export APIs for early-fusion multimodal models and a C++ runner on XNNPACK, naming Gemma 3 4B and Voxtral; demo apps exist for Gemma 3 and Voxtral — [ExecuTorch issue 12913](https://github.com/pytorch/executorch/issues/12913); [success stories](https://docs.pytorch.org/executorch/stable/success-stories.html)
- LLaVA 1.5 7B on phones: runtime memory reduced from 11 GB to 5 GB (no latency given) — [ExecuTorch beta blog](https://pytorch.org/blog/executorch-beta/)

**mistral.rs (Rust)**
- Per-architecture loaders (`MultimodalArchitecture.Gemma3n`, `Qwen3VL`, `Qwen3VLMoE`, Idefics 3 path reused for SmolVLM); Gemma 3n supports image, audio and video; quantisation table includes Qwen 3.5 and Voxtral — [mistral.rs vision walkthroughs](https://ericlbuehler.github.io/mistral.rs/guides/models/vision-model-walkthroughs/)

**Encoder share of time and memory (measured)**
- With accelerators on an M1 Max: FastVLM 0.5B at 1024px, encoder 116 ms of 166 ms TTFT (70%); LLaVA-OneVision 0.5B, encoder 2.7 s of 14.1 s (19%, prefill of 7,290 tokens dominates); in Cambrian-1 vision encoding takes 3.2x longer than LLM prefill — [FastVLM paper](https://arxiv.org/html/2412.13303)
- Memory: vision encoder + projector for a 460M VLM is 104 MB at Q8_0 inside a 393 MB Q4_K_M package — [VisionPsy-Nano Sec. B.1](https://arxiv.org/pdf/2609.31746)
- Encoder process peak RSS on CPU for a roughly 0.9 GB bf16 mmproj: 1,016 / 1,100 / 1,155 MiB at 300 / 768 / 1024 image tokens (bf16), 738 / 821 / 876 MiB at Q8_0 (single source) — [Strata issue 625](https://github.com/Niko1221/Strata/issues/625)

### Inferences
- On CPU, the encoder is a larger share than accelerator papers suggest: on the Pi 5 measurement roughly 70% of a 15 s image prompt is not explained by decoder prefill at the text rate (see section 2). A CPU-first engine therefore gets more from a cheaper encoder or a lower image-token cap than from decoder prefill tuning.
- Load-on-demand falls out of memory mapping: an mmapped encoder file costs no RAM until the first image, and its pages can be dropped (madvise) after encoding since the embeddings, not the encoder, are needed during generation. The Strata numbers (about 1 GB peak for the encoder alone) show why this matters on 8 GB.
- Encoder activations, not weights, can dominate at high token counts: RSS grows about 140 MiB from 300 to 1024 tokens on top of fixed weights, which is small; so for small encoders weight precision is the main memory lever.
- In the engine's tensor-class vocabulary: all encoder and projector weights are "dense" (every weight is read on every image), the position-embedding table is dense or interpolated once per resolution, and nothing in the encoder is "row-read". Special image placeholder token rows in the text embedding table are "never-read" when replaced by projected embeddings.

### Gaps
- No documentation found on how LiteRT-LM lays out or lazily loads vision/audio encoders inside `.litertlm`, nor multimodal latency tables by modality (one unlabeled Pixel 11 Pro TPU figure of 149 ms for text+vision+audio appeared in search snippets but its model is unidentified).
- MNN per-device vision encoder timings not found. MNN support status for Qwen3-VL/Qwen3.5 not confirmed.
- mistral.rs: whether vision towers are quantised under ISQ/UQFF, and candle operator details, not confirmed (docs page 404).
- Whether MLX-VLM's own `convert` skips the vision tower by default was not confirmed.
- Ollama's image-embedding cache behaviour (believed to be described in its engine blog post) was not confirmed by the search results in this session.

## 7. Quantization sensitivity of encoders and projectors

### Takeaway
Common practice is f16/bf16 for the encoder and projector with a 4-bit language model, mostly out of caution: the encoder is small, so the saving is small and the risk is OCR/fine-detail loss. The measured evidence available says 8-bit encoders are effectively lossless; 4-bit encoder evidence is thin and mixed, and no rigorous Q4-vs-f16 mmproj accuracy table was found.

### Cited Findings
- Community guidance (Unsloth): vision components of VLMs are sensitive to quantisation, best left at higher precision (BF16/F16), with a Q8 projector as the half-size option — [Unsloth GLM-4.6V-Flash-GGUF discussion](https://huggingface.co/unsloth/GLM-4.6V-Flash-GGUF/discussions/4)
- Measured: BF16 vs Q8_0 mmproj per-token embedding cosine similarity mean 0.997-0.999 across 9 image/token-cap combinations, with a single worst token at 0.76; Q8_0 saved about 280 MiB RSS and was equal or faster on CPU; end-to-end at 768 tokens Q8_0 read a bar chart and shapes correctly and missed one 18 px text line (single source, small test) — [Strata issue 625](https://github.com/Niko1221/Strata/issues/625)
- Research practice: a 2026 on-device VLM paper fixes the vision encoder and projector at Q8_0 (104 MB) in every configuration and varies only the language model — [VisionPsy-Nano Sec. B.1](https://arxiv.org/pdf/2609.31746)
- Language-model side with Q8_0 vision, change in normalised 17-benchmark score vs FP32: BF16 -0.09, Q8_0 0.00, Q5_K_M -0.12, Q4_K_M (imatrix) -0.24, IQ4_XS -0.92, IQ4_NL -0.96, Q4_0 -2.85, IQ3_M -1.36, IQ3_XXS -1.70; i.e. uncalibrated Q4_0 is worse than calibrated 3-bit at the same size — [VisionPsy-Nano Table 9](https://arxiv.org/pdf/2609.31746)
- The same paper finds a model trained for a much smaller visual-token budget is not more sensitive to LM quantisation — [VisionPsy-Nano Sec. B.1](https://arxiv.org/pdf/2609.31746)
- MBQ (CVPR 2025): W4A8 quantisation of the ViT encoder does not cause a significant drop, attributed to redundancy in vision tokens; the paper's main point is that language and vision tokens have very different sensitivity and calibration should weight them differently — [MBQ, arXiv 2412.19509](https://arxiv.org/html/2412.19509)
- Bi-VLM: at ultra-low precision (about 1 bit) the vision model is highly sensitive when it is the only component quantised — [Bi-VLM, arXiv 2509.18763](https://arxiv.org/pdf/2509.18763)
- A PaddleOCR-VL GGUF card claims Q4 about equals F16 on OCR values for well-formed pages (small, informal test) — [PaddleOCR-VL-1.6-GGUF commit](https://huggingface.co/SanjeevSOLANKI/PaddleOCR-VL-1.6-GGUF/commit/38d399bdc5d8dc29dbd3b02a562ffaf60ac6f7f5)
- llama.cpp's own example mmproj name `mmproj-gemma-3-4b-it-Q4_K_M.gguf` appears in its docs, so quantised projectors are a supported configuration — [docs/multimodal.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/multimodal.md)
- Audio: llama.cpp notes Qwen2-Audio and SeaLLM-Audio gave very poor results and no pre-quantised GGUF is provided (cause not stated; not necessarily quantisation) — [docs/multimodal.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/multimodal.md)

### Inferences
- Why f16 is the default: (1) the encoder is 5-25% of total parameters, so going from f16 to 4-bit saves little (roughly 75 MB for a 93M SigLIP-B, about 300 MB for SO400M) against a multi-GB LLM; (2) encoder errors are injected into every image token and then amplified through the whole decoder; (3) small-magnitude tensors such as position embeddings, LayerNorm gains/biases and patch-embedding weights have distributions that block-wise 4-bit schemes handle poorly; (4) the old llama.cpp quantise tool for CLIP was removed, so f16 is what the converter emits.
- For a from-scratch quantiser the defensible default is: 8-bit (per-row or per-block scale) for encoder and projector matmul weights, f16/f32 for norms, biases, position embeddings and the patch-embedding kernel; offer 4-bit encoder as opt-in only after measuring embedding cosine similarity and an OCR/chart check, as the Strata issue did. The measured Q8 result (cosine 0.997-0.999) is the best evidence available that 8-bit is safe.
- Projector weights are tiny (25M in LFM3-VL-2B) and sit at the modality boundary; keeping them at f16 costs about 50 MB and removes one source of risk.

### Gaps
- No rigorous benchmark isolating vision-encoder or projector quantisation at 4-bit versus f16 with downstream accuracy was found.
- No measurements at all were found for audio-encoder quantisation sensitivity (Whisper/USM encoders at 8-bit or 4-bit inside an audio LLM).
- No measurement of activation-side (dynamic int8) quantisation of encoders on ARM CPUs in an LLM context was found.

## 8. Caching image embeddings and KV state

### Takeaway
Two caches matter: the encoder-output cache (keyed by a hash of the decoded bitmap plus preprocessing settings) removes the encoder pass, and ordinary KV prefix reuse removes the decoder prefill for an unchanged image prefix. llama.cpp provides the hooks (bitmap ids, placeholder chunks) but its server-side multimodal cache reuse is still immature; no clean published measurement of savings was found.

### Cited Findings
- llama.cpp bitmaps carry an optional user-defined id, "useful for KV cache tracking", with the suggestion to hash the data; a commit switched this to an FNV hash computed over the decoded bitmap rather than the file bytes — [mtmd.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/mtmd.h); [mtmd.cpp mirror](https://git.mitjafelicijan.com/r/llmnpc/blob/llama.cpp/tools/mtmd/mtmd.cpp)
- Chunks can be saved and loaded for KV-cache use; a loaded chunk is always a placeholder that knows its token count and positions but cannot be re-encoded, and placeholder bitmaps (null data) can be used to count tokens without encoding — [mtmd.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/mtmd.h)
- Lazy bitmaps let a whole video share one id — [mtmd.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/mtmd.h)
- llama-server prompt caching (`cache_prompt` default true, `--cache-ram` for a RAM prompt cache) works for text; a crash was reported with an assertion `!slot.prompt.tokens.has_mtmd` after several multimodal requests with slot reuse — [llama.cpp KV cache reuse tutorial](https://github.com/ggml-org/llama.cpp/discussions/13606); [llama.cpp PR 16391](https://github.com/ggml-org/llama.cpp/pull/16391)
- A forum thread reports that `--mmproj` setups still have serious limits around slot persistence and cache reuse, and that an open PR would add a `/vision/embedding` endpoint and `image_embedding` inputs to avoid re-running the projector (merge status unknown) — [Hugging Face forum thread](https://discuss.huggingface.co/t/avoid-re-encoding-reference-images-in-vision-llm-when-comparison-criteria-are-user-defined/174897)
- Warm-versus-cold matters: the Strata benchmark reports "warm, second encode of the same image" timings separately, and the VisionPsy-Nano protocol reports warm medians after a harness warm-up, excluding model load — [Strata issue 625](https://github.com/Niko1221/Strata/issues/625); [VisionPsy-Nano Sec. B.2](https://arxiv.org/pdf/2609.31746)
- Gemma 3n KV-cache sharing (an architectural feature, not an engine cache) is vendor-claimed to give 2x faster prefill on long audio/video inputs than Gemma 3 4B — [Hugging Face Gemma 3n blog](https://huggingface.co/blog/gemma3n)

### Inferences
- Expected savings by arithmetic from section 2: on the Pi 5 Gemma 4 E2B case, an embedding-cache hit removes the roughly 10-11 s encoder share and a KV-prefix hit removes the remaining roughly 4 s of prefill, taking a repeated-image follow-up question from about 15 s to the cost of the new text tokens only. On the Ryzen CPU case an embedding cache saves 6-67 s per image depending on token cap.
- Embedding cache storage is small: tokens x hidden_dim floats (256 tokens x 1536 dims x 4 bytes is about 1.6 MB at f32, half at f16), so persisting to disk keyed by bitmap hash + model id + preprocessing parameters (token cap, tiling) is cheap. The KV state for the same prefix is much larger (layers x tokens x 2 x kv_dim) and is model-quantisation specific.
- Causal models make image-prefix KV reuse trivially valid when the image comes before the varying text; it is invalid if the template puts varying text before the image, and needs care for models that set a non-causal mask over the image span (the span must be decoded as one unit, so partial-span reuse is not possible).
- Put images first in the prompt template where the model's chat template allows it; this is the single cheapest optimisation for "many questions about one image".

### Gaps
- No published measurement of time saved by image-embedding or image-prefix KV caching on edge hardware was found; the savings above are derived.
- Current state of llama-server multimodal slot reuse (whether the assertion crash and the `/vision/embedding` PR are resolved) not verified.
- Ollama's image cache behaviour not verified in this session.

## 9. Minimal-effort path for a from-scratch CPU-first Rust engine

### Takeaway
The smallest useful addition is one pure-ViT model family: SigLIP/SigLIP2-style encoder + pixel-unshuffle + 2-layer MLP + embedding splice. That needs about eight new primitives beyond a text decoder, no general convolution, and no decoder changes. The encoder blocks, the splice mechanism and the caches generalise; preprocessing rules, placeholder-token layout and chat templates are irreducibly per-family and are best expressed as data/config, as mtmd does with `image_min_tokens`/`image_max_tokens` read from metadata.

### Cited Findings
- llama.cpp's own justification for per-model code: vision models vary too much in preprocessing and projection to fold into the core library — [tools/mtmd README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/README.md)
- Its API reduces the engine-facing contract to: tokenize-with-markers into chunks; encode media chunk to `n_tokens x n_embd_inp` floats; two booleans for decoder behaviour (non-causal mask, M-RoPE); per-chunk token count and position count — [mtmd.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/mtmd.h)
- Families whose connector is exactly pixel-unshuffle + MLP on a SigLIP-family ViT: SmolVLM/SmolVLM2 (SigLIP-B/16 or SO400M, shuffle r=3 or 4), LFM2-VL/LFM2.5-VL (SigLIP2 NaFlex, 2-layer MLP with pixel unshuffle), nanoVLM/VisionPsy (pixel-shuffle MLP connector) — [SmolVLM paper](https://arxiv.org/html/2504.05299v1); [VentureBeat on LFM2-VL](https://venturebeat.com/ai/liquid-ai-wants-to-give-smartphones-small-fast-ai-that-can-see-with-new-lfm2-vl-model); [VisionPsy-Nano](https://arxiv.org/pdf/2609.31746)
- Families needing more: Qwen3-VL (dynamic-resolution SigLIP2, 2x2 merger, DeepStack injection into LLM layers, interleaved M-RoPE, text timestamps); FastVLM and LFM3-VL (conv+attention hybrid encoders); Gemma 3n (MobileNet-V5, USM audio); Moondream 3 (multi-crop channel concatenation, MoE decoder) — [Qwen3-VL technical report](https://arxiv.org/pdf/2511.21631); [FastVLM paper](https://arxiv.org/html/2412.13303); [LFM3-VL-2B card](https://huggingface.co/LiquidAI/LFM3-VL-2B); [HF Gemma 3n blog](https://huggingface.co/blog/gemma3n); [Moondream 3 card](https://huggingface.co/moondream/moondream3-preview)
- Per-family placeholder conventions differ: LFM2.5-VL uses an `<image>` placeholder in a ChatML-like template; LFM3-VL uses `<|vision_start|><|image|><|vision_end|>` and `<|video|>`; SmolVLM uses learned tile-position tokens and benefits from media intro/outro text — [LFM2.5-VL card](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B); [LFM3-VL-2B card](https://huggingface.co/LiquidAI/LFM3-VL-2B); [SmolVLM paper](https://arxiv.org/html/2504.05299v1)
- Token caps are the main user-facing performance control and engines expose them: `image_min_tokens`/`image_max_tokens` in mtmd, `--vision-tokens`/`--min-tokens` in Strata, `min_image_tokens`/`max_image_tokens` in LFM2.5-VL, token budgets in Gemma 4 — [mtmd.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/mtmd.h); [Strata issue 625](https://github.com/Niko1221/Strata/issues/625); [LFM2.5-VL card](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B); [Gemma 4 card](https://gemma.ai/models/gemma-4/model-card/)
- Measured consequence of preprocessing policy alone: same architecture and weights class, 1,088 tokens and 128-153 s TTFT (default upscale-and-tile) versus 64 tokens and 6.1 s (single global view) on a Pixel 9 CPU — [VisionPsy-Nano Tables 11-12](https://arxiv.org/pdf/2609.31746)

### Inferences

**Smallest operator set for one good VLM (pure SigLIP-family ViT + unshuffle + MLP)**
1. Image resize (bilinear or bicubic with antialias to match training) and per-channel normalise to (x/255 - mean)/std; for SigLIP mean = std = 0.5. One function; correctness matters more than speed.
2. Patch embedding as unfold + matmul + bias (stride-equals-kernel conv; no conv kernel needed).
3. Learned position-embedding add (fixed grid), with optional bilinear interpolation of the table for NaFlex/dynamic resolution.
4. LayerNorm with weight and bias.
5. Bidirectional multi-head attention: the decoder's attention without causal mask, without RoPE, without KV cache, with biases on q/k/v/out.
6. GELU MLP (tanh approximation, as used by SigLIP checkpoints) with biases.
7. Pixel unshuffle: reshape/permute [H, W, C] to [H/r, W/r, C*r*r].
8. Projector: Linear, GELU, Linear.
9. Splice: allow the decoder's input to be a mix of token-id rows (row-read from the embedding table) and externally supplied float rows; everything downstream is unchanged.

Roughly: the ViT block is the decoder block with three substitutions (norm type, activation, mask), so a parameterised block avoids a second transformer implementation. Estimated new code is preprocessing + items 2, 3, 7, 8, 9 plus a weight-name mapping from the Hugging Face checkpoint; this is an engineering estimate, not a sourced figure.

**Which model first**
- For least code and best CPU latency: LFM2.5-VL-450M/1.6B (SigLIP2 NaFlex + unshuffle + MLP; 256 tokens at 512x512; fastest measured phone CPU TTFT of released small models) or the SmolVLM2/nanoVLM family with a global-view-only (64-token) policy. Caveats: LFM licence is custom; LFM2.5's LM backbone uses gated convolution blocks, which is extra decoder work if the text engine only has attention blocks; NaFlex needs position-embedding interpolation and aspect-ratio-preserving patch grids with a padding mask.
- SmolVLM2-500M is the lowest-risk first target if the decoder already runs SmolLM2-class (Llama-style) models: fixed 512 input, fixed position table, no masks, Apache licence. Its weakness (1,088 tokens under the default tiling policy) is a preprocessing choice the engine controls.
- Gemma 4 E2B is the best single model covering image+audio+video under Apache 2.0, but costs more: undisclosed-type 150M vision encoder, 300M audio encoder, per-layer embeddings, and (in llama.cpp for the Gemma 3 family) a non-causal image span.
- Qwen3.5/Qwen3-VL bring the MoE path later (Qwen3-VL MoE variants share the vision stack with the dense ones) but need M-RoPE and, for Qwen3-VL, DeepStack.

**What generalises vs what is per-family**
- Generalises: ViT blocks; unshuffle+MLP projector; float-row splice; bitmap-hash embedding cache; KV prefix reuse; image-token cap; mmapped encoder that is loaded on first image and released after; batched/sequential tile encoding; treating video as frames.
- Per-family (keep as a small table or config struct): target resolution and resize rule; tiling grid rule and whether a global thumbnail is added; normalisation constants; patch size and shuffle factor; placeholder token ids and the exact token layout around tiles (row/column tokens, image start/end, newline tokens); chat template and media intro text; position scheme on the decoder side (plain sequential, M-RoPE with temporal axis); causal vs non-causal image span; video sampling fps, frame cap and timestamp format; audio sample rate, mel bins, window/hop and tokens per second.
- MoE interaction: none at the interface. Image rows are routed by each layer's gate like text rows. Worth checking empirically: whether image-token prefill touches a broader set of experts than text (which would raise the working set for a paged-expert design); no source was found on this.

**Image and audio generation (out of scope, one paragraph)**
- Output modalities would add a second model stack rather than extend this one: image generation needs a diffusion/flow transformer plus a VAE decoder (real 2D convolutions, group norm, upsampling) or a discrete image tokenizer with a conv decoder; speech output needs a codec or vocoder and usually a second small autoregressive "talker" model. llama.cpp's mtmd already carries experimental `mtmd_gen_*` audio-generation and voice-bitmap hooks, which indicates the scale of API surface it adds — [mtmd.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/mtmd.h). None of the operators above are reused beyond attention and MLP.

### Gaps
- No source quantifies lines of code or effort for adding a VLM family to an engine; the effort ranking above is judgement.
- Exact preprocessing parameters (resample filter, antialias, rounding of patch grids, padding value) per family must be read from each model's `preprocessor_config.json`/processor source; they were not collected here.
- The type of Gemma 4's 150M vision encoder (ViT vs MobileNet-V5 derivative) is not stated on the model card, which decides whether Gemma 4 E2B is a cheap or expensive second target.
- No evidence found on expert-routing behaviour of image tokens in MoE VLMs (Moondream 3, Gemma 4 26B-A4B, Qwen3-VL MoE).
