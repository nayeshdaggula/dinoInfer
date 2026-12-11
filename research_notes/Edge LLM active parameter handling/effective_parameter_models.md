# Effective-parameter small language models: what is resident, what is looked up, what is skipped (as of Nov 2026)

Conventions used below: V = vocab size, D = hidden size, L = decoder layers, P = per-layer embedding width. "Recalled" = from my prior knowledge, not re-fetched in this session; treat as unverified. Arithmetic I did myself is under Inferences, not Cited Findings.

## 1. Per-Layer Embeddings (PLE) in Gemma 3n / Gemma 4 E-series: shape, role, size, per-token cost

### Takeaway
PLE is ONE tensor of shape [V=262144, L*P] (P=256), i.e. one 256-wide vector per token per decoder layer, stored as a single wide embedding table; each generated/prompt token reads exactly one row (L*256 values), which is then sliced per layer and multiplied into a small gated bottleneck (D->256->D) inside every layer. It is ~2.3-2.8B parameters (more than the whole transformer in E2B) but is a pure row gather, so it can live on storage/mmap and costs only ~4.5-18 KB of reads per token.

### Cited Findings
- Gemma 4 model card: "The 'E' in E2B and E4B stands for 'effective' parameters"; PLE "give each decoder layer its own small embedding for every token"; tables "are large but are only used for quick lookups". E2B = 2.3B effective / 5.1B with embeddings, 35 layers; E4B = 4.5B effective / 8B, 42 layers; vocab 262K; sliding window 512; context 128K; vision encoder ~150M, audio encoder ~300M. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/) (ai.google.dev/gemma/docs/core/model_card_4 now 301-redirects here)
- Gemma 4 Technical Report, Table 1 parameter breakdown (E2B / E4B): Audio encoder 305M / 305M; Vision encoder 150M / 150M; Embedder "400M + 2,340M" / "670M + 2,820M" (the second term is the per-layer embeddings); "Einsums" (transformer matrices) 1,870M / 3,940M; MTP drafter 76M / 77M. Text: "E2B and E4B use per-layer embeddings as in Gemma 3n, making them 2.3B and 4.5B effective out of 5B and 8B total parameters respectively." — [Gemma 4 Technical Report (HF papers 2607.02770)](https://huggingface.co/papers/2607.02770.md)
- Gemma 4 E2B `text_config`: hidden_size 1536, num_hidden_layers 35, hidden_size_per_layer_input 256, vocab_size 262144, vocab_size_per_layer_input 262144, num_kv_shared_layers 20, intermediate_size 6144 (use_double_wide_mlp true), 8 attention heads, 1 KV head, head_dim 256 / global_head_dim 512, full attention every 5th layer (5,10,...,35) else sliding (window 512), tie_word_embeddings true. — [google/gemma-4-E2B-it config.json](https://huggingface.co/google/gemma-4-E2B-it/raw/main/config.json)
- Transformers Gemma 3n reference implementation (tensor-level):
  - `embed_tokens_per_layer = Gemma3nTextScaledWordEmbedding(vocab_size_per_layer_input, num_hidden_layers * hidden_size_per_layer_input, embed_scale = hidden_size_per_layer_input**0.5)` — a single table, weight shape [V_ple, L*P].
  - `get_per_layer_inputs`: lookup then reshape to [B, T, L, P]; ids outside [0, vocab_size_per_layer_input) are masked (multimodal soft tokens do not hit the table).
  - `per_layer_model_projection = nn.Linear(D, L*P, bias=False)`; `project_per_layer_inputs` = RMSNorm(proj(inputs_embeds) * D**-0.5 reshaped to [B,T,L,P]) then `(projection + per_layer_inputs) * 1/sqrt(2)`.
  - Per decoder layer: `per_layer_input_gate = Linear(D, P)`, `per_layer_projection = Linear(P, D)`; at the END of the layer: `x = gate(first_prediction); x = act(x); x = x * per_layer_input[:, :, i, :]; x = per_layer_projection(x); x = post_per_layer_input_norm(x); corrected_predictions[1:] += x` (Gemma 3n adds it to the non-active AltUp streams).
  — [transformers modeling_gemma3n.py](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/gemma3n/modeling_gemma3n.py)
- llama.cpp Gemma 4 implementation (same math, no AltUp): `per_layer_tok_embd` shape `{n_embd_per_layer * n_layer, n_vocab}`; `per_layer_model_proj` `{n_embd, n_embd_per_layer * n_layer}`; `per_layer_proj_norm` `{n_embd_per_layer}`; per layer `per_layer_inp_gate` `{n_embd, n_embd_per_layer}` and `per_layer_proj` `{n_embd_per_layer, n_embd}`. Lookup is `ggml_get_rows(per_layer_tok_embd, tokens)`, scaled by `sqrt(n_embd_per_layer)/sqrt(2)` (the 1/sqrt(2) folded in), reshaped to `[n_embd_per_layer, n_layer, n_tokens]`. Per layer: `cur = gate*cur; gelu; cur = cur * inp_this_layer; cur = per_layer_proj*cur; RMS norm; cur = pe_in + cur` (added to the residual). Multimodal embedding positions use the row for token ID 0 (padding). — [llama.cpp src/models/gemma4.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/gemma4.cpp)
- Google's Gemma 3n overview: parameters fall into four groups — text, visual, audio, per-layer embedding; "PLE data can be generated separately, outside the operating memory of the model, cached to fast storage, and then added to the model inference process as each layer runs"; standard E2B execution loads "over 5 billion parameters", with parameter skipping + PLE caching "an effective memory load of just under 2 billion (1.91B) parameters". — [Gemma 3n overview](https://gemma.ai/models/gemma-3n/)
- Gemma 3n developer guide: "per-layer embeddings can be efficiently loaded and computed on the CPU"; only the core transformer weights (~2B for E2B, ~4B for E4B) need to sit in accelerator memory (VRAM). — [Introducing Gemma 3n: the developer guide](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)
- Community write-up (secondary) repeats 256-dim PLE vectors projected to model width 1536 (E2B) / 2560 (E4B), 35 / 42 layers. — [dev.to: How Gemma 4's Per-Layer Embeddings Actually Work](https://dev.to/shreya111111/how-gemma-4s-per-layer-embeddings-actually-work-and-why-e2b-punches-above-2b-4l68)

### Inferences
- The config and Table 1 agree exactly: E2B PLE = 262,144 x (35 x 256 = 8,960) = 2,348.8M (report: 2,340M); E2B token embedding = 262,144 x 1,536 = 402.7M (report: 400M). E4B PLE = 262,144 x (42 x 256 = 10,752) = 2,818.6M (report: 2,820M); E4B token embedding 670M / 262,144 = D = 2,560. So E4B is D=2560, L=42, P=256 (derived from primary numbers; consistent with the secondary source).
- PLE vs transformer: E2B PLE (2.35B) is 1.26x the transformer matrices (1.87B) and 46% of all 5.1B params; E4B PLE (2.82B) is 0.72x the transformer (3.94B) and ~35% of 8B.
- Bytes read per token (one row of L*P values): E2B 8,960 values = 17,920 B at bf16, 8,960 B at int8, 4,480 B at 4-bit. E4B 10,752 values = 21,504 B / 10,752 B / 5,376 B. With 4 KiB pages that is 2-5 pages faulted per NEW token id; with 16 KiB pages (Apple silicon, newer Android) 1-2 pages. Repeated tokens hit the page cache. Compare with the dense path: every decode step reads all ~1.87B transformer params plus the tied 403M-param output embedding.
- Table size on disk (E2B): 4.70 GB bf16, 2.35 GB int8, 1.17 GB 4-bit. (E4B: 5.64 / 2.82 / 1.41 GB.)
- Why it can stay on flash: it is never a matmul operand. The only parameters that touch PLE densely are tiny: `per_layer_model_proj` [L*P, D] (13.8M params for E2B), and per layer two [D,P]-sized matrices (2 x 393K for E2B). Those ARE dense-read each token and must be resident.
- Gemma 3n differs from Gemma 4 in where the result lands: 3n adds to AltUp streams 1..N-1 (`corrected_predictions[1:]`), Gemma 4 (per llama.cpp) adds to the layer residual. An engine supporting both needs both paths.
- The PLE table can be precomputed/flattened further: because row r contributes only via `(RMSNorm(proj(emb)) + ple[r]) / sqrt(2)`, and `emb` is itself a function of the token id for text positions, an engine could bake the projection term into the table offline for pure-text positions ("PLE caching" in Google's wording plausibly means this or simply caching looked-up rows; Google does not specify).

### Gaps
- Gemma 3n config.json is gated (HTTP 401), so exact Gemma 3n values were not re-verified this session. Recalled, unverified: D=2048, P=256, vocab_size 262,400 with vocab_size_per_layer_input 262,144, L=30 (E2B) / 35 (E4B), num_kv_shared_layers 15, altup_num_inputs 4, laurel_rank 64. The 30/35 layer counts and FFN widths 2048x4 / 2048x8 are confirmed by the slicing-config dataset (section 3).
- I did not fetch transformers `modeling_gemma4.py`; Gemma 4 tensor math above is from llama.cpp only.
- No Google document states the PLE table's on-disk dtype/bit-width in the .litertlm bundle (see section 5 for an estimate).
- No measured page-fault / flash-latency numbers for PLE lookups on eMMC/UFS/SD storage were found.

## 2. How "effective parameters" are computed and what RAM footprints Google publishes

### Takeaway
Effective = transformer matrices ("einsums") + the ordinary token embedding, excluding the PLE table and the vision/audio encoders (E2B: 1.87B + 0.40B = 2.3B of 5.1B; E4B: 3.94B + 0.67B = 4.5B of 8B). Google's published memory numbers (0.8 GB / 2.3 GB "mobile quantization", 2 GB / 3 GB for Gemma 3n) count only that resident portion; the PLE still exists on disk and is memory-mapped.

### Cited Findings
- Table 1 breakdown and the "2.3B and 4.5B effective out of 5B and 8B" statement. — [Gemma 4 Technical Report](https://huggingface.co/papers/2607.02770.md)
- Table 3 memory footprints (text only, 32k context, GB): E2B bf16 4.6, quantized 0.8 ("mobile quantization"), KV cache (int8) +0.05; E4B bf16 9.0, quantized 2.3, KV cache +0.14. — [Gemma 4 Technical Report](https://huggingface.co/papers/2607.02770.md)
- Audio encoder on-disk "from 390 MB in Gemma 3n to 87 MB"; vision encoder forward-pass memory 400 MB -> 200 MB with W8A8 QAT. — [Gemma 4 Technical Report](https://huggingface.co/papers/2607.02770.md)
- LiteRT-LM model card: "LiteRT-LM uses a state of the art Gemma-4 mobile quantization scheme that uses a mixture of 2bit, 4bit and 8 bit weights"; "the weight footprint in memory can be as low as 0.8 GB"; "the runtime uses memory mapping to support the 1.12GB of embedding parameters"; "the Vision and Audio models are loaded on demand". File on disk 2,583 MB (web variant 2,341 MB; Qualcomm NPU variant 2,967 MB). — [litert-community/gemma-4-E2B-it-litert-lm](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm)
- Gemma 3n: E2B "can operate with as little as 2GB" and E4B "3GB" (vendor claim, mid-2025); 1.91B effective for E2B. — [Gemma 3n developer guide](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/); [Gemma 3n overview](https://gemma.ai/models/gemma-3n/)
- Gemma 3n E4B main model is listed at 3.98B effective, official E2B at 1.91B effective. — [google/gemma3n-slicing-configs](https://huggingface.co/datasets/google/gemma3n-slicing-configs)
- Unsloth guidance (third-party): E2B/E4B "Run on 5GB RAM (4-bit) or 15GB (full 16-bit)" — i.e. conventional runtimes budget for total, not effective, parameters. — [Unsloth Gemma 4 docs (mirror)](https://web.lumintu.workers.dev/someoddcodeguy/a-https-unsloth.ai/docs/models/gemma-4)

### Inferences
- Table 3's bf16 column matches effective params only: E2B (1,870M + 400M) x 2 B = 4.54 GB vs 4.6 GB published; E4B (3,940M + 670M) x 2 B = 9.2 GB vs 9.0. So Google's "memory footprint" excludes PLE (2.35B x 2 B = 4.7 GB more at bf16) and excludes encoders. The advertised footprint is only reachable if PLE is not counted as resident.
- 0.8 GB for 2.27B effective params is ~2.8 bits/param average (E2B); 2.3 GB for 4.61B is ~4.0 bits/param (E4B). The E2B number therefore requires sub-4-bit (2-bit) weights for a large fraction of the transformer; a plain 4-bit quantizer lands around 1.1-1.2 GB resident for E2B before KV cache and activations.
- "1.12GB of embedding parameters" mmapped: if it covers PLE + token embedding (2,752M params) that is ~3.3 bits/param; if PLE only (2,349M), ~3.8 bits/param. Either way the embedding tables in Google's bundle are stored at roughly 4 bits or below, not at 8/16.
- File accounting for the 2,583 MB .litertlm: ~0.8 GB transformer + ~1.12 GB embeddings + encoders (87 MB audio + vision) + MTP drafter + tokenizer leaves a few hundred MB; consistent.
- Effective/total ratio: E2B 0.45, E4B 0.56. PLE is a fixed-cost-per-layer term (V x 256 per layer), so the ratio improves (smaller relative table) as D grows.

### Gaps
- Google publishes no per-configuration RAM table (text-only vs +vision vs +audio, PLE mmapped vs loaded) in the model card; the card has no memory table at all. The only per-configuration evidence is the measured LiteRT-LM table in section 5.
- Exact per-tensor bit allocation of the "mobile quantization scheme" is unpublished.

## 3. MatFormer / nested Mix-n-Match sub-models

### Takeaway
In Gemma 3n, E2B is a strict slice of the E4B checkpoint: same D=2048, per-layer FFN width cut from 16384 (2048x8) to 8192 (2048x4), and layers 20-24 dropped (35 -> 30 layers); intermediate "E2.5B-E3.8B" points are per-layer choices of FFN width. An engine can do this at load time from one file by taking prefixes of the FFN tensors and skipping layer indices. For Gemma 4, I found no evidence that E2B is nested in E4B (different D: 1536 vs 2560), so MatFormer slicing appears to be a Gemma 3n-only feature.

### Cited Findings
- "a larger model contains smaller, fully functional versions of itself"; E2B is optimized simultaneously during E4B training; E2B ships pre-extracted (up to 2x faster inference). Mix-n-Match: "adjusting the feed forward network hidden dimension per layer (from 8192 to 16384) and selectively skipping some layers". Elastic execution (switching E4B/E2B paths at runtime) "is not part of today's launched implementations". — [Gemma 3n developer guide](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)
- Published slice points for Gemma 3n E4B (effective params, MMLU pre-trained accuracy): Main 35 layers 3.98B 62.30%; official E2B 30 layers 1.91B 50.90%, layers skipped [20-24]; E1.96B (layer-level) 30 layers 53.40%, skips [20-24]; layer-level, all 35 layers: E2.54B 55.40%, E2.69B 57.70%, E2.98B 59.50%, E3.18B 61.80%, E3.39B 63.00%, E3.59B 63.40%, E3.79B 63.40%; block-level: E2.49B 54.50%, E2.73B 57.10%, E2.98B 59.50%, E3.24B 60.70%, E3.49B 61.40%, "E3.79B" (table lists 3.74B) 62.00%. The config column "FFN Hidden Dims" is a per-layer list of `2_048 * 4` or `2_048 * 8`. "optimal configurations identified by calculating the accuracy of the pre-trained model". — [google/gemma3n-slicing-configs](https://huggingface.co/datasets/google/gemma3n-slicing-configs)
- mistral.rs (Rust engine) implements load-time MatFormer slicing: a slice name plus a JSON/CSV config file selects the sub-model; with no config the default slice loads. — [mistral.rs MatFormer guide](https://ericlbuehler.github.io/mistral.rs/guides/customize/matformer/)
- MatFormer (Devvrit, Kudugunta, et al.): nested structure is imposed on the FFN hidden dimension of each transformer block, with g granularities trained jointly so the first m_i neurons of each FFN form a valid sub-block; Mix'n'Match picks a different granularity per layer to get many un-trained-for sub-models. — [MatFormer paper, arXiv 2310.07707](https://arxiv.org/abs/2310.07707) (recalled, not re-fetched this session)
- Gemma 4: E2B D=1536, L=35; E4B L=42 and embedder 670M (=> D=2560). — [E2B config](https://huggingface.co/google/gemma-4-E2B-it/raw/main/config.json); [Gemma 4 Technical Report](https://huggingface.co/papers/2607.02770.md)

### Inferences
- Slice recipe from a Gemma 3n E4B safetensors file, per layer with target width m in {8192, 16384}: `mlp.gate_proj.weight[:m, :]`, `mlp.up_proj.weight[:m, :]` (row prefix; rows are contiguous in a row-major [out, in] tensor so this is a byte-range prefix of the mmapped tensor), and `mlp.down_proj.weight[:, :m]` (column prefix: NOT contiguous, needs a strided view or a copy/re-pack). Skipped layers: drop all tensors of layers 20-24 and renumber. The PLE table must also be sliced: reshape [V, 35, 256] and drop layer indices 20-24 (again non-contiguous within each row — either re-pack to [V, 30*256] offline or gather the 30 slices per token at runtime, which is cheap). `per_layer_model_projection` [L*P, D] rows for skipped layers are dropped likewise. Tensor names are recalled from the transformers Gemma 3n module layout; verify against the checkpoint.
- For a quantizer: because down_proj slicing is column-wise, block-quantized formats (e.g. 32-wide blocks along the input dim) remain sliceable only if m is a multiple of the block size (8192 is). Quantize once at E4B width with row/column-local scales and the same file serves every Mix-n-Match size; per-tensor global scales would also survive slicing.
- Quality per resident GB is nearly linear: 1.91B -> 50.9%, 2.98B -> 59.5%, 3.98B -> 62.3% MMLU; diminishing returns above ~3.4B effective.
- Since Gemma 4 E2B and E4B have different hidden sizes and layer counts, they cannot be FFN-prefix slices of each other. The Gemma 4 report excerpt I read does not mention MatFormer at all.

### Gaps
- The MatFormer Lab notebook link in the dataset card is a TODO placeholder; I did not read the notebook, so the exact slicing code (and whether anything besides FFN/layers/PLE is touched, e.g. KV-shared layer indices after skipping layers 20-24) is unverified.
- The dataset does not define "layer-level" vs "block-level".
- No confirmation either way from Google on whether Gemma 4 E-models were MatFormer-trained; absence in the report is not proof.
- MMLU numbers are for pre-trained (not instruction-tuned) checkpoints; no published latency/RAM per slice.

## 4. Conditional parameter loading (skipping vision/audio)

### Takeaway
Modality encoders are separate parameter groups (Gemma 4 E-series: ~150M vision + ~305M audio + ~77M MTP drafter out of 5.1B) that the text path never touches; runtimes skip them by packaging them as separate sections/files and loading on demand. In an mmap-based engine this is free: simply never touch those tensors.

### Cited Findings
- "Conditional parameter loading: ... you can skip loading some of those parameters into memory to reduce memory load. These parameters can be dynamically loaded at runtime if the device has the required resources"; four parameter groups: text, visual, audio, PLE. — [Gemma 3n overview](https://gemma.ai/models/gemma-3n/)
- LiteRT-LM: "the Vision and Audio models are loaded on demand to further reduce memory consumption." — [litert-community/gemma-4-E2B-it-litert-lm](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm)
- Ollama `gemma4:e2b` runnable set is split into separate blobs: `model` (arch gemma4, 4.65B params, Q4_K_M, 3.5 GB), `projector` (arch clip, 476M params, BF16, 987 MB), `draft` (gemma4-assistant, 77.2M params, Q8_0, 98 MB). — [ollama.com/library/gemma4:e2b](https://ollama.com/library/gemma4:e2b)
- llama.cpp loads the MTP drafter from a separate GGUF (`-md` / `--spec-draft-model`, `--spec-type draft-mtp`) and multimodal projector as a separate mmproj file. — [llama.cpp PR #23398](https://github.com/ggml-org/llama.cpp/pull/23398)
- Transformers Gemma 3n masks ids outside the PLE vocab range, and llama.cpp uses the token-0 PLE row for multimodal embedding positions, so image/audio soft tokens need no PLE entries of their own. — [modeling_gemma3n.py](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/gemma3n/modeling_gemma3n.py); [gemma4.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/gemma4.cpp)

### Inferences
- In the HF safetensors checkpoint the split is by key prefix (recalled, verify: `model.language_model.*`, `model.vision_tower.*`, `model.audio_tower.*`, `model.embed_vision.*`, `model.embed_audio.*`). A text-only engine filters the safetensors header by prefix and never maps/touches the other byte ranges; with mmap nothing more is needed.
- Ollama's 4.65B `model` blob = 5.1B total minus ~455M encoders, so the PLE table IS inside the main GGUF; the 987 MB BF16 projector blob (476M params x 2 B) is only needed for image/audio input.
- On a 0.8 GB resident E2B, loading both encoders un-quantized (~0.9 GB at bf16) would more than double RSS; on-demand loading matters more than it does for larger models.

### Gaps
- No documentation of the internal section layout of `.litertlm` (which sections are mmapped vs copied) was found on the model card.
- Did not verify whether Ollama / llama.cpp lazily load the projector or load it at startup whenever present.

## 5. How engines implement this, and measured RAM

### Takeaway
Only LiteRT-LM is documented and measured as actually leaving the embedding tables memory-mapped (Google-measured CPU RSS for E2B text decode: 607 MB iPhone 17 Pro, 736 MB M4 Max, 1.5-1.7 GB Android/Pi 5, vs a 2.58 GB file). llama.cpp keeps the PLE gather on the CPU/host side and (per current master source) marks the table lazy-read with row prefetch, but GGUF files still carry the whole table at 5-16 bits; MLX/Ollama/transformers load it like any other tensor, and community quantizations of the PLE table have repeatedly broken output.

### Cited Findings
- LiteRT-LM, Gemma 4 E2B, Google-published measurements (1024 prefill, 256 decode, 2048 context; file 2,583 MB):
  - Samsung S26 Ultra: CPU 557 prefill tok/s, 46.9 decode tok/s, TTFT 1.8 s, CPU memory 1,733 MB; GPU 3,808 / 52.1, 0.3 s, 676 MB CPU memory.
  - iPhone 17 Pro: CPU 532 / 25.0, 1.9 s, 607 MB; GPU 2,878 / 56.5, 0.3 s, 1,450 MB.
  - MacBook Pro M4 Max: CPU 901 / 41.6, 1.1 s, 736 MB; GPU 7,835 / 160.2, 1,623 MB.
  - Linux Arm (2.3 & 2.8 GHz): CPU 260 / 35.0, 4.0 s, 1,628 MB.
  - Raspberry Pi 5 16GB: CPU 133 / 7.6, TTFT 7.8 s, 1,546 MB.
  - Jetson Orin Nano: CPU 109 / 12.2, 3,681 MB; GPU 1,142 / 24.2, 2,739 MB.
  - Intel Lunar Lake (Windows): CPU 435 / 29.8, 3,505 MB; GPU 3,751 / 48.4, 3,540 MB.
  - Web (WebGPU, M4 Max): 4,853 / 73, GPU memory ~1,800 MB, separate 2,341 MB model.
  - With MTP speculative decoding on S26 Ultra CPU: 36-47.5 tok/s vs 40.7 baseline, memory 1,408-1,582 MB vs 1,362 MB; GPU 66.5-91.7 tok/s vs 51.5.
  — [litert-community/gemma-4-E2B-it-litert-lm](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm)
- LiteRT-LM "always keeps main weights in memory, while the embedding parameters are memory mapped which enables significant working memory savings on some platforms". — [litert-community model card, via search summary](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm)
- llama.cpp Gemma 4 (master source): PLE tensor created with `TENSOR_READ_LAZY`; comments "// do the PLE first to guarantee it is done in the host buffer" and "// note: this matrix multiplication will be performed in the input layer (i.e. on the CPU)"; `const bool prefetch = model.can_prefetch.count(ple);` then `llama_prefetch_rows(ple, ubatch->token, ubatch->n_tokens);`. — [llama.cpp src/models/gemma4.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/gemma4.cpp) (single-source reading via an automated page summarizer; a targeted search did not find the PR that introduced `TENSOR_READ_LAZY` / `llama_prefetch_rows` — verify in the repo before relying on it)
- llama.cpp PR #21612 "gemma : perform per-layer projections in the first layer" (merged; affects Gemma 3n, Gemma 4 E2B/E4B): "Previously, we performed this computations on the output layer which causes inefficiencies for multi GPU systems and partial offload"; "Now we perform the per-layer projections on the device assigned to layer 0". — [llama.cpp PR #21612](https://github.com/ggml-org/llama.cpp/pull/21612)
- GGUF conversion: llama.cpp added `MODEL_TENSOR.PER_LAYER_TOKEN_EMBD` (GGUF name `per_layer_token_embd.weight`) and a per-layer embedding length metadata key (`LLM_KV_EMBEDDING_LENGTH_PER_LAYER` -> `hparams.n_embd_per_layer`) for gemma3n. — [llama.cpp commit 8846aace](https://cdn04132025.gitlink.org.cn/replica/llama.cpp/commit/8846aace4934ad29651ea61b8c7e3f6b0556e3d2); [gemma4.cpp mirror](https://preview.hex.pm/preview/erllama/show/c_src/llama.cpp/src/models/gemma4.cpp)
- In some Gemma 4 GGUFs the `per_layer_token_embd.weight` tensor is stored as BF16; the SYCL backend lacked BF16 GET_ROWS, forcing a GPU<->CPU transfer every token until patched. — [tokenfeed: llama.cpp patches a GPU escape route Gemma 4 had been using](https://tokenfeed.pages.dev/llamacpp-patches-a-gpu-escape-route-gemma4-had-been-using)
- Gemma 3n GGUF bug (mid-2025): in the Q4_0 GGUF `per_layer_token_embd.weight` was stored as Q5_1, which broke output under GPU offload/Ollama; Unsloth stated the tensor should be Q8_0. — [unsloth/gemma-3n-E4B-it-GGUF discussion #6](https://hf-mirror.492719920.workers.dev/unsloth/gemma-3n-E4B-it-GGUF/discussions/6)
- Ollama `gemma4:e2b`: main blob 4.65B params, Q4_K_M, 3.5 GB; runnable set 4.6 GB; full-precision tag 7.4 GB / 2,061 tensors. No RAM requirement stated. — [ollama.com/library/gemma4:e2b](https://ollama.com/library/gemma4:e2b)
- MLX: community reports that mlx-community / unsloth 4-bit and 8-bit Gemma 4 conversions that quantize the PLE layers "produce garbage output"; the workaround keeps PLE, embeddings, vision and audio in bf16 and quantizes only attention/MLP linears. Third-party, not maintainer-confirmed. — [FakeRocket543/mlx-gemma4](https://github.com/FakeRocket543/mlx-gemma4); [ndurner: Notes on Google Gemma 4](https://ndurner.substack.com/p/notes-on-google-gemma-4)
- mlx-lm PR #1158 has a tester report of Gemma4-E4B loading and producing normal tokens (details/merge status not verified). — [mlx-lm PR #1158 (proxy)](https://proxy-dev.blitzz.co/proxy/123456/github.com/ml-explore/mlx-lm/pull/1158)
- Hugging Face transformers: PLE is an ordinary `nn.Embedding`-style module (`Gemma3nTextScaledWordEmbedding`) inside the text model. — [modeling_gemma3n.py](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/gemma3n/modeling_gemma3n.py)
- Unverified blog claims: MLX uses "about 40% less memory" than Ollama for the same Gemma 4 model; LM Studio MLX backend "50% less RAM" for E4B (single-author, no method). — [Gemma 4 on M4 Mac Mini guide](https://brain.ansonbiggs.com/Gemma-4-on-M4-Mac-Mini); [kartit.net local benchmark](https://www.kartit.net/blog/gemma4-local-benchmark)

### Inferences
- The LiteRT-LM numbers show what "mmapped embeddings" buys and how platform-dependent RSS accounting is: 607-736 MB on Apple (file-backed clean pages not charged to the app footprint), ~1.4-1.7 GB on Android/Linux Arm (where touched file pages show up in RSS/PSS, plus XNNPACK packed-weight copies), and 3.5 GB on Windows/Jetson CPU (apparently no mmap benefit — whole file effectively resident). Google's own caveat "on some platforms" matches this. For an 8 GB device the realistic text-only CPU budget for E2B with a LiteRT-class quantizer is ~0.6-1.7 GB.
- Ollama Q4_K_M blob arithmetic: 3.5 GB for 4.65B params is ~6 bits/param average, well above Q4_K_M's nominal ~4.85. With 1.87B transformer params at ~4.85 bpw (~1.13 GB) the remaining ~2.3 GB over 2.75B embedding params implies the embedding tables (mostly PLE) are stored at roughly 6-8 bits. So in GGUF the PLE table is the majority of the file (roughly 2/3). Estimate only; not read from the tensor list.
- Whether llama.cpp/Ollama "leave it on disk" then depends on mmap: with mmap on (default) and the PLE on the CPU backend, untouched rows are never faulted in, so steady-state RSS can sit near the transformer size even though nothing in the docs advertises it; with `--no-mmap`, mlock, or a full GPU upload of the table, the full 2-4.7 GB is resident. MLX and transformers read safetensors into process/unified memory (MLX loads lazily but materializes arrays on first eval — the whole table, since a gather op takes the full array), so they pay for the full table.
- Three independent incidents (Gemma 3n Q5_1, SYCL BF16, MLX 4/8-bit) all involve the PLE tensor's storage type. Lesson for a custom quantizer: treat the PLE table as its own quantization class with its own dequant path for row gathers, and regression-test it separately.
- Google's bundle evidently does quantize PLE to ~4 bits successfully (section 2), so the MLX "garbage" reports are more likely a bug in how the group-quantized embedding is scaled/dequantized (the lookup is multiplied by sqrt(256)=16 and then multiplicatively gates the residual stream) than proof that PLE cannot be quantized below 16 bits. Speculative.

### Gaps
- No controlled, same-device RSS comparison of llama.cpp vs Ollama vs MLX vs LiteRT-LM for Gemma 3n/4 E-models was found. All non-Google memory numbers found are anecdotal.
- The PR/commit introducing `TENSOR_READ_LAZY` and `llama_prefetch_rows` in llama.cpp was not located; behavior (what "lazy" does with mmap off, on GPU backends, on Windows) is unverified.
- MediaPipe LLM Inference `.task` bundle internals for Gemma 3n (TF_LITE_PREFILL_DECODE, TF_LITE_PER_LAYER_EMBEDDER, TF_LITE_EMBEDDER as separate tflite sections — recalled, unverified) were not re-checked; LiteRT-LM `.litertlm` section layout likewise undocumented on the pages read.
- No measured LiteRT-LM table for E4B was fetched (only E2B).

## 6. Other "few active parameters" designs relevant to edge

### Takeaway
Besides PLE, the mechanisms that shrink per-token work without shrinking the file are: tied input/output embeddings, KV-cache sharing across upper layers (Gemma 3n/4: 20 of 35 layers in E2B own no K/V projections), clustered/top-k LM heads (Gemma 4's MTP drafter), MoE (Gemma 4 26B A4B: 3.8B active of 25.2B), and runtime LoRA on a frozen mmapped base. Outside Google, "effective parameters" is used differently (Liquid: non-embedding parameters), and no 2026 Qwen/LFM/Phi/SmolLM/MobileLLM model was found using a PLE-style storage-resident table.

### Cited Findings
- KV sharing, Gemma 4: KV cache sharing ratios "20/35" (E2B) and "18/42" (E4B); config `num_kv_shared_layers: 20`. — [Gemma 4 Technical Report](https://huggingface.co/papers/2607.02770.md); [E2B config](https://huggingface.co/google/gemma-4-E2B-it/raw/main/config.json)
- llama.cpp KV sharing implementation: `n_layer_kv_from_start = n_layer_all - n_kv_shared_layers`; "shared layers read the KV of the last layer with own KV and the same SWA type" (`kv_source = n_layer_kv_from_start - (is_swa(il) ? 2 : 1)`); shared layers have no K/V weight tensors (`TENSOR_NOT_REQUIRED`); "KV-shared layers do not write to the KV cache, so prune non-output token rows before the first KV-shared layer". — [gemma4.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/gemma4.cpp)
- Transformers Gemma 3n: KV-shared layers' `k_proj`, `v_proj`, `k_norm`, `v_norm` are added to `_keys_to_ignore_on_load_unexpected`; a `KVSharingDict` is filled by the source layers and read by shared ones. — [modeling_gemma3n.py](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/gemma3n/modeling_gemma3n.py)
- Gemma 3n: KV sharing — keys/values of the middle layer's local and global attention are shared with all top layers, "2x improvement on prefill performance compared to Gemma 3 4B". — [Gemma 3n developer guide](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)
- Tied embeddings: Gemma 4 E2B `tie_word_embeddings: true`. — [E2B config](https://huggingface.co/google/gemma-4-E2B-it/raw/main/config.json)
- Clustered output head: Gemma 4 MTP drafter (76-77M params; model dim 256; 4-layer block, 3 local + 1 global attention) replaces the output projection with "a top-k operation on clusters of tokens", reducing the final matmul from d x 262,000 to d x 4096. — [Gemma 4 Technical Report](https://huggingface.co/papers/2607.02770.md)
- MoE: Gemma 4 26B A4B has 25.2B total / 3.8B active parameters, 8 active of 128 experts plus 1 shared. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Runtime LoRA: llama.cpp's Gemma 4 graph applies `build_lora_mm(...)` on `per_layer_inp_gate` and `per_layer_proj` (and other matmuls), i.e. adapters are applied as an extra low-rank matmul at inference without merging into the base weights. — [gemma4.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/gemma4.cpp)
- Embedding share of total parameters reported by Maxime Labonne (Liquid AI; AI Engineer Europe 2026 talk, first half of 2026): Gemma 3 270M 63%; Qwen3.5-0.8B 29%; LFM2 (configuration shown) ~19%. He defines "effective parameters" as the non-embedding budget, "the blocks available for reasoning and knowledge processing beyond the embedding layer". — [AI Engineer talk summary](https://ai.engineer/talks/fLUtUkqYHnQ-everything-i-learned-training-frontier-small)
- MobileLLM (Meta, 2024): combines input/output embedding sharing, grouped-query attention, and immediate block-wise weight sharing for sub-billion models. — [MobileLLM, arXiv 2402.14905](https://arxiv.org/abs/2402.14905). Recalled, unverified numbers: in the 125M model the embedding is ~16M params (>10% of the model) and sharing costs ~0.2 points, recovered by adding layers; block-wise sharing (MobileLLM-LS) doubles depth with no extra weights.

### Inferences
- KV sharing changes the engine in three ways: (a) 20 of 35 E2B layers have no k_proj/v_proj tensors to load; (b) the KV cache holds only 15 layers' worth (E2B) — consistent with the tiny +0.05 GB int8 KV figure at 32k context; (c) during prompt prefill, layers >= `n_layer_kv_from_start` need to run only for positions whose output is needed (the last token), so prefill cost is ~15/35 of the stack for E2B. Decode still runs all 35 layers.
- A tied embedding table is used two ways: as a sparse row gather on input (1 row = D values) and as a DENSE V x D matmul for logits on every decode step (E2B: 403M params, the single largest dense-read tensor; ~200 MB at 4-bit, ~21% of the E2B dense-read set). So unlike PLE, the token embedding cannot be left cold on flash unless the engine uses a clustered/top-k head or shortlist. The MTP drafter's 4096-cluster head is Google's own version of that trick, applied only to the drafter.
- MoE "active parameters" are NOT storage-resident-friendly the way PLE is: which experts fire changes per token and per layer, each expert is dense-read when chosen, so all experts must be effectively resident (page-cache thrash otherwise). "3.8B active" bounds compute/bandwidth per token, not RAM. PLE bounds both.
- Terminology clash to flag in any report: Google "effective" = total minus PLE minus encoders (still includes the 0.4-0.67B token embedding); Labonne/Liquid "effective" = total minus embeddings. By Labonne's definition Gemma 4 E2B would be ~1.87B effective.
- For large-vocab small models generally (Gemma 3 270M: 63% embeddings), with tied weights the "pure lookup" framing only holds on the input side; rows touched per token is 1 on input, V on output.

### Gaps
- No primary-source evidence found of any 2026 Qwen, Liquid LFM2/2.5, Phi, SmolLM, or MobileLLM release advertising an effective-vs-total parameter split in Google's sense, or using per-layer/storage-resident tables. Absence of evidence from two searches, not a definitive negative.
- LoRA hot-swap specifics on edge runtimes (LiteRT-LM adapter support for Gemma 4, Apple/Android system-model adapter schemes, swap latency, adapter sizes) were not researched this session.
- Vocab sizes and tying status for Qwen3.5-0.8B / LFM2.5 not confirmed.
- MobileLLM numbers above are from memory.

## 7. Tensor-level requirements for a CPU-first mmap engine (dense-read vs sparse-read)

### Takeaway
For Gemma 4 E2B, ~2.3B parameters are dense-read on every decode step and must be resident and aggressively quantized (they set tokens/s via memory bandwidth), while ~2.35B (PLE) are sparse-read at one 8,960-value row per token and should stay memory-mapped, in a row-aligned, gather-friendly format; ~0.53B (vision, audio, MTP drafter) are never touched in text-only mode.

### Cited Findings
- Tensor shapes and the compute path that define the classes below (PLE gather + reshape; per-layer gate/proj; model-level projection; KV-shared layers lacking K/V weights; row pruning before the first KV-shared layer). — [gemma4.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/gemma4.cpp); [modeling_gemma3n.py](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/gemma3n/modeling_gemma3n.py)
- Parameter group sizes (E2B / E4B): einsums 1,870M / 3,940M; token embedder 400M / 670M; PLE 2,340M / 2,820M; vision 150M; audio 305M; MTP drafter 76M / 77M. — [Gemma 4 Technical Report](https://huggingface.co/papers/2607.02770.md)
- Reference implementation behavior: main weights resident, embedding parameters memory-mapped (1.12 GB), vision/audio on demand, mixed 2/4/8-bit weights, 0.8 GB resident weights. — [litert-community/gemma-4-E2B-it-litert-lm](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm)
- llama.cpp does the PLE gather in the host (CPU) buffer first and prefetches the rows for the batch's token ids. — [gemma4.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/gemma4.cpp) (see verification caveat in section 5)
- Config facts the loader needs: `hidden_size_per_layer_input`, `vocab_size_per_layer_input`, `num_kv_shared_layers`, `layer_types`, `sliding_window`, `tie_word_embeddings`. — [E2B config](https://huggingface.co/google/gemma-4-E2B-it/raw/main/config.json)

### Inferences
Classification for Gemma 4 E2B (all sizes derived from the cited shapes; tensor key names must be checked against the actual safetensors header):

| Class | Tensors | Params (E2B) | Access per decoded token | Engine treatment |
|---|---|---|---|---|
| Dense, resident | attention q/o projections (all layers), k/v projections (15 non-shared layers only), MLP gate/up/down, norms | ~1.87B total incl. rows below | every byte read once | quantize hardest (2-4 bit, bandwidth-bound); pre-fault / madvise(WILLNEED); optionally mlock |
| Dense, resident (PLE plumbing) | `per_layer_model_projection` [8960, 1536] = 13.8M; per layer `per_layer_input_gate` [256, 1536] + `per_layer_projection` [1536, 256] = 0.79M x 35 = 27.5M; small RMS norm vectors | ~41M | every byte | same as above; small, could stay at 8-bit |
| Dense on output, sparse on input | tied token embedding / LM head [262144, 1536] | 403M | input: 1 row (1,536 values); output: all 403M | must be resident for exact logits; 4-bit ≈ 200 MB. Only candidate for savings is an approximate/clustered head |
| Sparse, mmap | `embed_tokens_per_layer` [262144, 8960] | 2,349M | 1 row = 8,960 values (4.5 KB @4-bit, 9 KB @8-bit, 17.9 KB @bf16) | keep file-backed, MADV_RANDOM, never copy or upload; quantization affects disk size and page-cache pressure, not speed |
| Skipped (text-only) | vision tower + embedder (~150M), audio tower + embedder (~305M), MTP drafter (~76M) | ~531M | none | do not map / touch; load on demand |

- Dense bytes per token for E2B at 4-bit: ~(1.87B + 0.40B) x 0.5 B ≈ 1.14 GB read per decode step; at the LiteRT mix (~2.8 bits) ≈ 0.8 GB. On a Pi 5-class memory bus (several GB/s) that directly caps tokens/s in the single digits, which matches the measured 7.6 tok/s on Pi 5.
- PLE quantization guidance: (1) Speed is not a reason to quantize it (4.5-18 KB/token is negligible either way); disk size and page-cache footprint are. Each distinct token id pins 2-5 4K pages at 8-bit, so a 4k-token context with ~1.5k distinct ids touches on the order of 15-25 MB — the table's realistic resident footprint is tens of MB, not GB. (2) Use a format with per-row or per-(row, layer-slice) scales so a row decodes without touching other rows; block structures spanning rows defeat the sparse access. (3) Align rows to fixed byte offsets (row stride = L*P*bits/8, plus per-row scale header) so lookup is a single pread/pointer offset; optionally pad rows to page multiples only if targeting 16K-page devices, where an 8,960-byte row fits one page. (4) Google ships it at ~4 bits; community 4/8-bit attempts have failed on other stacks — validate against bf16 outputs with a per-layer cosine check before trusting any PLE quantizer. (5) Apply the `sqrt(256)/sqrt(2)` scale after dequantization, in float.
- Reading directly from HF safetensors: the PLE tensor is a contiguous row-major [V, L*P] block at bf16 (4.70 GB for E2B), so a zero-conversion engine can mmap the original file and gather 17,920 bytes per token with no quantizer at all; resident cost is only the touched pages. The total 10.2 GB bf16 file is the storage cost of that convenience. The practical layout for an 8 GB device is two artifacts: a re-quantized dense blob for the resident class, plus the PLE table (original bf16 via mmap, or re-packed 8-bit rows).
- Avoid anything that densely touches the table at load: checksum passes, eager dtype conversion, `MAP_POPULATE`, read-into-Vec, or madvise(WILLNEED) over the whole file will fault in the entire 2.3-4.7 GB and erase the benefit. Platform note from the LiteRT table: Windows and some Linux/Jetson configurations showed ~3.5 GB "CPU memory" for the same 2.58 GB file, so RSS accounting of file-backed pages (and whether the OS evicts them under pressure) must be tested per target.
- KV-sharing checklist for the engine: skip loading k/v weights for layers >= L - num_kv_shared_layers; allocate KV cache only for the first 15 (E2B) / 24 (E4B) layers; shared layers read the cache of the last own-KV layer of the same attention type (sliding vs full); during prefill, evaluate shared layers only for positions whose logits are needed.
- Gemma 3n additionally needs AltUp (4 parallel streams of width D; only one "active" stream goes through attention/MLP) and LAuReL low-rank residual blocks; these are small dense tensors. Per the llama.cpp Gemma 4 code path read here, Gemma 4 does not use them (inferred from their absence in the quoted per-layer code; verify).
- MatFormer (Gemma 3n only): if supporting slice-at-load, quantize FFN tensors in a form where row/column prefixes remain valid (section 3).

### Gaps
- Exact safetensors key names and dtypes for Gemma 4 E2B/E4B were not read from the file header this session (only config.json was). The first engineering step should be dumping the header and confirming: PLE key, its dtype (bf16 expected), and that k/v tensors are absent for shared layers.
- No published guidance on flash wear/latency or worst-case cold-lookup latency (first-touch page faults on eMMC/SD) for PLE; needs measurement on target hardware.
- No primary-source statement of what precision the PLE table needs; Google's ~3.3-3.8 bits/param is my estimate from "1.12GB of embedding parameters".
- Whether an approximate (clustered) LM head is viable for the main model, to move the 403M-param tied embedding out of the dense class, is not addressed by any source found.
