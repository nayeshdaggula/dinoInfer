# DeepSeek models at inference time: architecture, optimizations, engine support, edge targets (as of Nov 2026)

Reading conventions used in these notes:
- "Primary" = paper, official config.json, official model card, or the PR page itself, opened this session.
- "Snippet-only" = taken from a search-result summary; the underlying page was not opened. Treat as lower confidence.
- "Recalled, not re-verified" items are confined to Gaps sections.
- Arithmetic under Inferences is my own, derived from the cited config values.

---

## 1. DeepSeek-V3/R1 at the tensor level: Multi-head Latent Attention (MLA) and how engines implement it

### Takeaway
MLA caches one 512-d latent plus one shared 64-d RoPE key per token per layer (576 elements) instead of per-head keys and values, which is about 1.8% of the equivalent full multi-head cache and about 28% of an 8-group GQA cache at the same head size. llama.cpp master does cache compressed latents (by presenting MLA as single-head MQA with K=576, V=512), but it stores the latent twice (K and V); the follow-up PR that removed the duplicate V cache was CUDA-only, broke the CPU backend, and was closed unmerged.

### Cited Findings
- DeepSeek-V3 config (primary): `hidden_size` 7168, `num_hidden_layers` 61, `num_attention_heads` 128, `kv_lora_rank` 512, `q_lora_rank` 1536, `qk_nope_head_dim` 128, `qk_rope_head_dim` 64, `v_head_dim` 128, `vocab_size` 129280, `max_position_embeddings` 163840, RoPE scaling type "yarn" (factor 40, original max positions 4096), `rope_theta` 10000, `hidden_act` silu, `rms_norm_eps` 1e-6, untied embeddings. — [DeepSeek-V3 config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json)
- KV cache elements per token (DeepSeek-V2 paper Table 1): MHA = 2·n_h·d_h·l; GQA = 2·n_g·d_h·l; MQA = 2·d_h·l; MLA = (d_c + d_h^R)·l ≈ (9/2)·d_h·l. With d_c = 4·d_h and d_h^R = d_h/2. — [DeepSeek-V2 paper](https://arxiv.org/html/2405.04434)
- DeepSeek-V2 dimensions: d_c = 512 (KV compression), d_c' = 1536 (query compression), d_h^R = 64 (decoupled RoPE dim per head), n_h = 128, d_h = 128. These are the same values as V3's config. — [DeepSeek-V2 paper](https://arxiv.org/html/2405.04434)
- Absorption trick: at inference W^UK can be folded into W^Q and W^UV into W^O, so full keys and values never have to be materialized and only the latent needs caching. — [DeepSeek-V2 paper](https://arxiv.org/html/2405.04434)
- Decoupled RoPE: RoPE applied to compressed keys would couple W^UK to a position-dependent matrix and block absorption (forcing prefix-key recomputation). MLA therefore uses separate multi-head RoPE queries and ONE shared RoPE key per token, which must also be cached; total (d_c + d_h^R)·l. — [DeepSeek-V2 paper](https://arxiv.org/html/2405.04434)
- DeepSeek-V2 headline: KV cache reduced 93.3% and max generation throughput 5.76x versus DeepSeek 67B (a dense predecessor, so the comparison bundles MLA with other changes). — [DeepSeek-V2 paper](https://arxiv.org/html/2405.04434)
- llama.cpp PR #12801 "DeepSeek V2/V3 MLA implementation" (jukofyork, building on fairydreaming's earlier PRs) was merged to master on 15 April 2025. The converter sets KV head count to 1 so the rest of llama.cpp sees MQA with key length 576 and value length 512; the cache holds the compressed latent per token. Original head sizes (192 key, 128 value) are stored as new metadata. `wkv_b` is split into `attn_k_b` and `attn_v_b` in new GGUFs; old non-MLA GGUFs still load but without the reduced cache. — [llama.cpp PR #12801](https://github.com/ggml-org/llama.cpp/pull/12801)
- Same PR: flash attention is forced off for the deepseek2 architecture; the author recommends keeping `attn_k_b` and `attn_v_b` in BF16 because quantized 3D matmuls performed poorly on CUDA; later users reported gibberish with partial CPU offload (reportedly fixed later) and an imatrix size mismatch for `attn_k_b` during quantization. — [llama.cpp PR #12801](https://github.com/ggml-org/llama.cpp/pull/12801)
- Same PR, measured: over 11 tok/s generation and 35–40 tok/s prompt processing on dual Xeon Gold 6248 + RTX 5000 Ada + 1.5 TB DDR4, Q4_K model run with 6 experts; raw perplexity difference versus Q8_0 reported under 2%. — [llama.cpp PR #12801](https://github.com/ggml-org/llama.cpp/pull/12801)
- llama.cpp PR #13529 (K-cache only for MLA + flash attention, "47% saving on KV-cache size") was NOT merged: closed 10 July 2025 due to conflicts. V became a view over the last 512 elements of the K-cache. A 160k context (kv_size 163840, f16) dropped to 10,980 MiB. It was CUDA-only; the CPU backend produced gibberish with the non-contiguous V view; context shifting was disabled. Related PR #13435 (CUDA: faster DeepSeek flash attention) was merged; issue #15407 asking to revive #13529 was closed. — [llama.cpp PR #13529](https://github.com/ggml-org/llama.cpp/pull/13529)
- A llama.cpp source file `src/models/deepseek2.cpp` with an `is_mla` check exists in a third-party mirror of a recent snapshot (snippet-only; indicates MLA handling persists in the per-model source layout). — [erllama mirror of llama.cpp](https://preview.hex.pm/preview/erllama/show/c_src/llama.cpp/src/models/deepseek2.cpp)
- A DataCrunch/Verda write-up covers SGLang's MLA implementation for DeepSeek (not opened; listed for the report writer). — [DataCrunch: DeepSeek + SGLang MLA](https://datacrunch.io/blog/deepseek-sglang-multi-head-latent-attention)

### Inferences
- V3 cache per token per layer: 512 + 64 = 576 elements. Equivalent full MHA with 128 heads x 128 dims: 2·128·128 = 32,768 elements, so MLA is 1.76% of that (about 57x smaller). An 8-group GQA at d_h = 128: 2·8·128 = 2,048 elements, so MLA is about 28% of that (3.6x smaller). A single-head MQA at d_h = 128 would be 256 elements, i.e. MLA is 2.25x larger than MQA, consistent with the paper's "(9/2)·d_h vs 2·d_h".
- Cross-check: 163,840 tokens x 61 layers x 576 elements x 2 bytes (f16) = 10,980 MiB, exactly the figure in PR #13529. So V3's minimum latent KV cache is about 70 KB/token at f16, about 35 KB/token at 8-bit. For an 8 GB device this is irrelevant for V3 itself (weights do not fit) but shows the ratio a small MLA model would get.
- The "47%" in PR #13529 equals 512 / (576 + 512): merged llama.cpp stores K (latent + RoPE key, 576) and V (latent again, 512) = 1,088 elements per token per layer, i.e. the latent is duplicated. A from-scratch engine can store 576 and read the first 512 as V with a plain slice if its attention kernel accepts a strided/offset view; the llama.cpp CPU failure was a backend limitation with non-contiguous views, not a mathematical problem.
- Extra per-token work versus standard attention (derived from config shapes): query path is two matmuls (7168→1536, then 1536→128·192 = 24,576) instead of one; KV path is 7168→576 (one down-projection giving latent + RoPE key). Per-layer attention weights are about 187M parameters (W^DQ 11.0M, W^UQ 37.7M, W^DKV 4.1M, W^UKV 16.8M, W^O 117.4M), all "dense, always read".
- Two ways to compute attention, with opposite CPU trade-offs:
  - Non-absorbed (decompress on read): for every cached token, expand 512 → 128·128 keys and 128·128 values each step. Cost per cached token is a 512x32,768 matmul. Unusable for long contexts on CPU.
  - Absorbed: per step, compute per-head q_h·W^UK_h once (128 heads x 128x512), then score against latents directly. Score cost per cached token is 128 heads x 576 multiply-adds = 73.7K, about 3x the FLOPs of scoring against materialized 192-d keys (24.6K), but it touches 576 cached numbers per token instead of 24,576. On a memory-bandwidth-bound CPU the absorbed form should win clearly; this is an inference, not a measured result.
- For a CPU engine the absorbed-form inner loop is "128 query vectors x one shared 576-d row per token", which is a small dense matmul over a contiguous latent matrix: cache-friendly and easy to SIMD. The value side is a weighted sum of 512-d latents per head followed by a per-head 512→128 up-projection.

### Gaps
- vLLM and MLX: I did not open source for either, so I cannot state whether they cache latents or decompressed K/V. Recalled, not re-verified: the Hugging Face reference `modeling_deepseek.py` decompresses and caches full per-head K/V (no latent caching), and engines that started from that code inherited it until they specialised. Verify in vLLM's DeepSeek model file and `mlx-lm`'s `deepseek_v3.py`.
- SGLang: an MLA-specific write-up exists (link above) but was not read; no verified statement on what it caches.
- No measured CPU numbers for absorbed versus non-absorbed MLA were found.
- Current (late 2026) llama.cpp state of the K-only cache: only confirmed that #13529 was closed in July 2025 and its revival issue closed; I did not confirm whether an equivalent landed later.

---

## 2. DeepSeekMoE: experts, routing, total versus active parameters, always-read weights

### Takeaway
V3 has 256 routed experts plus 1 shared expert per MoE layer, selects 8 routed experts per token with sigmoid scoring and group-limited top-k, and keeps the first 3 layers dense; about 98% of the 671B parameters are routed-expert weights of which only 8/256 are touched per token per layer. The shared expert, all attention weights, the three dense FFNs, the router matrices and the output head are read on every token, so they belong in an engine's "dense, always-read" class and deserve the best quantization.

### Cited Findings
- V3 MoE config (primary): `n_routed_experts` 256, `n_shared_experts` 1, `num_experts_per_tok` 8, `moe_intermediate_size` 2048, `intermediate_size` 18432 (dense FFN), `first_k_dense_replace` 3, `moe_layer_freq` 1, `scoring_func` "sigmoid", `topk_method` "noaux_tc", `n_group` 8, `topk_group` 4, `norm_topk_prob` true, `routed_scaling_factor` 2.5. — [DeepSeek-V3 config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json)
- V3 is stated as 671B total parameters with 37B activated per token; it uses an auxiliary-loss-free load-balancing strategy and a multi-token prediction objective. — [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437)
- Smaller DeepSeekMoE configurations (DeepSeek-VL2 Table 1, which reuses DeepSeek LLMs): 3B model = 12 layers, embed 1280, 10 heads, plain multi-head attention, 64 routed / 2 shared, top-6, softmax routing, no correction bias, 0.57B activated; 16B model = 27 layers, embed 2048, 16 heads, MLA rank 512, 64 routed / 2 shared, top-6, softmax, 2.4B activated, vocab 102,400; 27B model = 30 layers, embed 2560, 32 heads, MLA rank 512, 72 routed / 2 shared, top-6, sigmoid routing with expert correction bias, 4.1B activated. — [DeepSeek-VL2 paper](https://arxiv.org/html/2412.10302)
- DeepSeek-V2-Lite is 15.7B total, 2.4B activated per token. — [DeepSeek-V2 paper](https://arxiv.org/html/2405.04434)
- llama.cpp's merged MLA PR was benchmarked running V3-class weights "with 6 experts" instead of 8, i.e. the expert count is exposed as a runtime override; the author had not validated output quality at 6. — [llama.cpp PR #12801](https://github.com/ggml-org/llama.cpp/pull/12801)
- V4 scale for comparison: V4-Pro 1.6T total / 49B active; V4-Flash 284B total / 13B active. — [DeepSeek-V4-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)

### Inferences
- Parameter budget from config shapes (my arithmetic): one expert = 3 matrices of 7168x2048 = 44.0M params (SwiGLU-style gate/up/down, given `hidden_act` silu). Per MoE layer 257 experts = 11.3B; 58 MoE layers = about 656B, i.e. about 98% of the model. Active per token: 9 experts x 44.0M x 58 = 23.0B, plus attention 11.4B (187M x 61), plus 3 dense FFNs 1.19B, plus output head 0.93B = about 36.5B, matching the published 37B. The input embedding (0.93B) is row-read: one 7168-d row per token.
- Always-read set for V3: attention (11.4B) + shared experts (2.55B) + dense FFNs (1.19B) + output head (0.93B) + routers (256x7168 per layer, about 0.1B total) = about 16B, or 2.4% of weights. The remaining 97.6% are routed-expert weights with a per-token read probability of roughly 8/256 = 3.1% per layer if load is balanced. This is exactly the profile where a "dense / row-read / rarely-read" tensor classification and mmap-backed paging pay off, and why Unsloth could push routed experts to about 1.6 bits while keeping other tensors at 4–6 bits (see section 4).
- The shared expert is architecturally just an unconditional FFN added to the routed sum. An engine should treat it as a dense tensor (pinned in RAM, higher-precision quant), not as "expert 0" of the routed pool.
- Group-limited routing (`n_group` 8, `topk_group` 4): the 256 experts are in 8 groups of 32; first choose 4 groups, then top-8 experts within those 128. At inference this is a tiny extra top-k; it was designed so each token's experts land on at most 4 devices. On a single CPU it has no performance value but must be implemented for correctness on V3 weights. On an edge engine the same grouping could be reused as a storage locality hint (experts of one group contiguous on disk), which is speculative.
- With `scoring_func` sigmoid and `norm_topk_prob` true, the selected 8 sigmoid scores are renormalised to sum to 1 and multiplied by `routed_scaling_factor` 2.5. Softmax routing (V2-era, VL2 tiny/small) and sigmoid routing (V3, VL2 27B) are both needed if an engine wants to cover the family.
- Load balancing matters at inference only through one artefact: the "expert correction bias" (VL2 table) that the aux-loss-free method leaves in the checkpoint. It affects which experts are selected, so the engine must load and apply it.
- The V2-Lite / VL2-Small language model (16B total, 2.4B active, 64+2 experts, top-6, 27 layers, d=2048, MLA rank 512) is the only DeepSeek MoE+MLA LLM in a size class that is even arguably approachable: at about 4.5 bits/weight it is roughly 9 GB on disk, so it does not fit in 8 GB RAM resident, but its always-read set is small (attention + 2 shared experts + head) and routed experts could be paged from mmap. Whether paging gives acceptable tok/s on flash storage is untested here.

### Gaps
- Exact selection details not re-verified this session (recalled from the V3 reference code and paper): group score = sum of the top-2 expert scores in the group; the correction bias is added to scores for selection only, while the gating weight uses the un-biased sigmoid score. Verify in `modeling_deepseek.py` (`MoEGate`) before implementing.
- V2 full config (recalled, not re-verified): 60 layers, d=5120, 160 routed + 2 shared, top-6, 236B total / 21B active.
- No published per-expert usage histograms at inference for V3 were found, so the "3.1% per layer" read probability assumes balanced load.
- V4 expert counts and hidden sizes were not found in the sources opened.

---

## 3. Multi-Token Prediction (MTP) modules and speculative decoding

### Takeaway
V3 ships one MTP module (depth 1) that can act as a built-in draft head: DeepSeek reports 85–90% acceptance of the second token and about 1.8x tokens/s, and SGLang measured about +60% throughput at small batch but only +14% at high concurrency. It is self-speculation with a verify pass, so output is unchanged, but the draft is an extra transformer block at full model width, not a cheap head.

### Cited Findings
- V3 config has `num_nextn_predict_layers` 1, i.e. one MTP module is defined in the released architecture. — [DeepSeek-V3 config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json)
- DeepSeek's own evaluation: second-token acceptance between 85% and 90% across generation topics, enabling about 1.8x TPS (snippet-only quote of the technical report). — [DeepSeek-V3 technical report PDF](https://arxiv.org/pdf/2412.19437)
- SGLang, DeepSeek V3, 2 decode nodes with 16 H200, 2 concurrent requests per rank, 65,536 input / 4,096 output tokens: baseline 51.0 tok/s per rank; overlap scheduling only 60.4 (+20.4%); MTP 3-token window top-k 1: 81.5 (+59.8%), average acceptance length 2.18; MTP 4-token window: 82.0 (+60.8%), acceptance length 2.44. — [LMSYS/SGLang MTP blog, 17 Jul 2025](https://www.lmsys.org/blog/2025-07-17-mtp)
- SGLang at scale (16 nodes, 128 H200, 128 concurrent requests per rank, 2,000 in / 100 out, draft_token_num 2): only +14.2% output throughput. Default `draft_token_num` 2 recommended; raise only if average acceptance length stays above 2. MTP was not yet compatible with overlap scheduling. Outputs identical to standard decoding because every draft token is verified by the full model. — [LMSYS/SGLang MTP blog](https://www.lmsys.org/blog/2025-07-17-mtp)
- vLLM (Ascend docs) enables MTP via a speculative config with method "mtp" and notes that because DeepSeek exposes only a single MTP layer, accuracy and performance are not guaranteed for more than 1 speculative step (snippet-only). — [vLLM Ascend MTP docs](https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/Multi_Token_Prediction.html)
- Nebius published a fine-tuned MTP head (MTP-DeepSeek-V3-0324), stating the original module was trained mainly for next-next-token prediction and degrades when reused autoregressively for later draft positions (third-party claim, snippet-only). — [Nebius MTP-DeepSeek-V3-0324 (mirror)](https://hug-proxy.pages.dev/nebius/MTP-DeepSeek-V3-0324)
- V4-Pro keeps an MTP block at the end of its 61-layer stack; that block uses sliding-window attention only. — [Hugging Face blog: DeepSeek-V4](https://huggingface.co/blog/deepseekv4)

### Inferences
- The gain shrinks as batch concurrency rises (60% → 14%) because speculation spends spare compute; on a single-stream CPU engine there is no spare compute, so the economics differ: a draft step costs roughly one extra transformer block (about 1/61 of a V3 forward pass) and the verify step for 2 tokens costs about one batched forward pass of 2 positions. On CPU, a 2-position batched forward pass is not close to free the way it is on an underutilised GPU; the benefit depends on how much of the per-token cost is memory-bound weight streaming (shared across the 2 positions) versus per-position arithmetic. For MoE, the two positions generally select different experts, so expert weight reads are not shared. Expect a much smaller gain than 1.8x on CPU; this is reasoning, not measurement.
- MTP is not something a quantizer can add to an existing small model: it must be trained. It only applies to checkpoints that ship the head (V3-family, V4). None of the edge-sized DeepSeek models (R1 distills, Janus, VL2) are documented as shipping one.
- For an edge engine, the design should leave a generic "draft head" hook (extra block + shared embedding/unembedding, verify with main model) rather than build MTP-specific machinery.

### Gaps
- Recalled, not re-verified: the Hugging Face V3 repo is listed as 685B parameters = 671B main model + about 14B MTP module, and the MTP module shares the embedding and output head with the main model. Verify on the V3 model card / README_WEIGHTS.md.
- No llama.cpp or MLX MTP support was found or verified.
- No CPU measurements of MTP-based speculation exist in the sources found.
- Whether R1 (same architecture as V3) weights include a usable MTP head was not checked.

---

## 4. Precision and quantization: released formats, dynamic quants, quality loss

### Takeaway
DeepSeek ships its big models already quantized: V3 as FP8 (e4m3) with 128x128 weight block scales, and V4 instruct checkpoints with routed experts in quantization-aware-trained FP4 and everything else in FP8. Community results agree on one rule that transfers directly to a block quantizer: push routed experts hardest and protect attention, shared and other always-read tensors; quantizing everything uniformly to about 2 bits is worse than a mixed 1.58-bit build.

### Cited Findings
- V3 `quantization_config` (primary): `quant_method` "fp8", `fmt` "e4m3", `weight_block_size` [128, 128], `activation_scheme` "dynamic"; `torch_dtype` bfloat16. — [DeepSeek-V3 config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json)
- DeepSeek-V2 deployment: parameters converted to FP8; KV cache quantized to about 6 bits per element on average. — [DeepSeek-V2 paper](https://arxiv.org/html/2405.04434)
- V4 checkpoints: V4-Flash and V4-Pro are "FP4 + FP8 Mixed" — MoE expert parameters in FP4, most other parameters FP8; the "-Base" checkpoints are FP8. Hugging Face tensor types listed: BF16, I64, F32, F8_E4M3, I8. License MIT. — [DeepSeek-V4-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
- V4 KV cache precision: most KV entries stored in FP8, only the RoPE dimensions in BF16; the CSA lightning indexer runs in FP4. — [Hugging Face blog: DeepSeek-V4](https://huggingface.co/blog/deepseekv4)
- FP4 in V4 is described as quantization-aware-trained for routed expert weights and the indexer (secondary glossary, snippet-only). — [DeepSeek V4 glossary (third-party)](https://1011-a.github.io/reports/deepseek-v4/glossary/)
- Unsloth dynamic R1 GGUFs range from 131 GB to 212 GB. The 131 GB build (UD-IQ1_S) has MoE layers at about 1.56 bit, with MoE `down_proj` a 2.06/1.56-bit mixture (snippet-only from the model card). — [unsloth/DeepSeek-R1-GGUF](https://huggingface.co/unsloth/DeepSeek-R1-GGUF)
- Unsloth: quantizing ALL layers to 2.06 bits (175 GB) gives worse results than the 131 GB 1.58-bit dynamic quant (snippet-only; the blog returned HTTP 403 when fetched). — [Unsloth blog: DeepSeek-R1 dynamic 1.58-bit](https://unsloth.ai/blog/deepseekr1-dynamic)
- Unsloth's uploader on Reddit: only MoE layers go to 1.5 bit; attention and other layers stay at 4 or 6 bit (snippet-only, uploader statement). Offload table: 131 GB build fits 7 layers on a 24 GB GPU, 33 on 80 GB, of 61 total. — [r/LocalLLaMA thread (mirror)](https://redlib.ssps.io/r/LocalLLaMA/comments/1ibbloy/158bit_deepseek_r1_131gb_dynamic_gguf/m9kdti7)
- llama.cpp Q4_K of V3-class weights: perplexity difference versus Q8_0 reported under 2% by the MLA PR author; `attn_k_b`/`attn_v_b` recommended to stay BF16. — [llama.cpp PR #12801](https://github.com/ggml-org/llama.cpp/pull/12801)
- V4 GGUF status (third-party, snippet-only, internally inconsistent): no official GGUF; a community V4-Flash conversion of about 170 GB exists; "Q4_K_M is the sweet spot" and sub-Q4 is described as a dead end because experts are already FP4-trained. The model card itself lists 138 quantized derivatives for llama.cpp/Ollama/LM Studio. — [allthings.how V4 GGUF status](https://allthings.how/deepseek-v4-gguf-status-what-runs-locally-and-what-doesnt/); [DeepSeek-V4-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)

### Inferences
- V3's FP8 format is itself a block quantization: one scale per 128x128 weight tile, 8-bit e4m3 values, dynamic activation scaling. A Rust quantizer that reads official V3/V4 safetensors must implement e4m3 decode plus per-block scale dequantization before requantizing to its own 4-bit format; the scale tensors are stored separately from the weights. Requantizing FP8 → 4-bit compounds two rounding steps, so calibrating against dequantized FP8 (not a hypothetical BF16 original, which is not published for V3) is the only option.
- DeepSeek's own choice in V4 (experts FP4 via QAT, everything else FP8) and Unsloth's empirical result (experts 1.56 bit, the rest 4–6 bit, beats uniform 2 bit) are the same policy reached two ways: bit-width should follow read frequency and per-tensor share of the active path. This directly supports a per-tensor-class bit allocation in the planned engine: dense/always-read tensors get more bits, rarely-read routed experts get the 4-bit (or lower) block format.
- A KV cache at about 6 bits/element (V2 deployment) or FP8 with BF16 only for RoPE dims (V4) shows KV quantization is production-proven at DeepSeek. For a CPU engine, 8-bit KV with full-precision RoPE-key dims is the conservative transferable version.

### Gaps
- No DeepSeek-published perplexity or benchmark deltas for FP8 or FP4 versus higher precision were found in the pages opened.
- No tokens/s for the 1.58-bit R1 build were obtained (Unsloth blog blocked with 403). A third-party guide claims about 160 GB VRAM for fast inference (snippet-only, unverified).
- No bartowski-specific measurements were found.
- No quality measurements of 4-bit quants of the R1 distills specifically (versus their Qwen/Llama bases) were found.
- A snippet claimed a "158B-parameter footprint" for a community V4-Flash GGUF, conflicting with 284B total; unresolved.

---

## 5. What DeepSeek published about its own serving stack and inference efficiency

### Takeaway
Published facts are limited to: FP8 weights and roughly 6-bit KV cache in V2 serving with stated node throughput, an API-level prefix cache that DeepSeek explicitly says is stored on disk, and in V4 an architecture designed around a compressed FP8 KV cache. Anything about how the disk cache is laid out, what hardware serves V4, or batching policy is not published in the sources found.

### Cited Findings
- V2 serving (paper): FP8 parameters, KV cache about 6 bits/element, single node with 8 H800 GPUs exceeds 50K tokens/s generation and 100K tokens/s prompt input. — [DeepSeek-V2 paper](https://arxiv.org/html/2405.04434)
- API "Context Caching on Disk Technology": enabled for all users with no code change; every request builds a disk cache. — [DeepSeek API docs: context caching](https://api-docs.deepseek.com/guides/kv_cache)
- Hit rule: a hit requires a full match with a persisted "cache prefix unit"; partial overlap does not count. Prefix units are persisted at (1) the end of user input and end of model output of each request, (2) a common prefix detected across multiple requests, (3) fixed token intervals in long inputs/outputs. — [DeepSeek API docs: context caching](https://api-docs.deepseek.com/guides/kv_cache)
- Reporting and limits: `usage.prompt_cache_hit_tokens` and `prompt_cache_miss_tokens`; only input prefixes are cached, output is always generated; cache construction takes seconds; caches are cleared automatically after a few hours to a few days of disuse; best-effort, no guaranteed hit rate. — [DeepSeek API docs: context caching](https://api-docs.deepseek.com/guides/kv_cache)
- V4 efficiency claims at 1M-token context versus V3.2: V4-Pro uses 27% of single-token inference FLOPs and 10% of KV cache memory; V4-Flash 10% of FLOPs and 7% of KV memory; versus an 8-head GQA baseline in bf16 the V4 KV cache is roughly 2%. — [Hugging Face blog: DeepSeek-V4](https://huggingface.co/blog/deepseekv4)
- V4 attention design: CSA compresses KV entries 4x along the sequence (softmax-gated pooling with learned positional bias), then an FP4 "lightning indexer" (ReLU-scored multi-head dot product) picks top-k compressed blocks per query, plus a sliding-window branch over recent uncompressed tokens. HCA compresses 128x, attends densely to all compressed blocks with MQA, plus a sliding window. V4-Pro: 61 layers, layers 0–1 HCA, layers 2–60 alternate CSA/HCA. Residuals use manifold-constrained hyper-connections (mHC). — [Hugging Face blog: DeepSeek-V4](https://huggingface.co/blog/deepseekv4)
- V4 release facts: preview on 24 April 2026 with open weights and a tech report; `deepseek-chat` and `deepseek-reasoner` API names retired after 24 July 2026 (snippet-only). — [DeepSeek API news 2026-04-24](https://api-docs.deepseek.com/news/news260424)
- V4 official inference path: repo `inference` folder (weight conversion, chat demos) and `encoding` folder for prompt formatting; no Jinja chat template shipped; vLLM and SGLang listed as serving options; three reasoning modes (Non-think, Think High, Think Max; Think Max wants at least 384K context); recommended temperature 1.0, top_p 1.0; arXiv id 2606.19348. — [DeepSeek-V4-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
- Unconfirmed: one newsletter reports V4-Pro left preview on 12 August 2026 as 1.7T parameters / 893 GB under MIT (snippet-only, not confirmed against an official source; conflicts with 1.6T elsewhere). Press coverage ties V4 to Huawei chips (headline only). — [aiweekly alert](https://aiweekly.co/alerts/deepseek-v4-pro-exits-preview-with-mit-licensed-17t-weights); [Quartz](https://qz.com/deepseek-v4-model-huawei-chips-open-source-042426)

### Inferences
- "Persisted prefix units at request boundaries and fixed token intervals, exact-match only" is a description of a content-addressed checkpoint store for KV state: hash the token prefix at checkpoint positions, store the KV block, look up the longest stored prefix on a new request. DeepSeek does not say the stored object is the MLA latent cache, but MLA is what makes disk storage cheap enough (about 35–70 KB/token for V3 versus megabytes for uncompressed MHA). That link is speculation consistent with the facts, not a published statement.
- The V2 node throughput figures (50K tok/s out) are batch-aggregate numbers and say nothing about single-stream latency.
- V4's CSA/HCA are long-context (hundreds of thousands of tokens) mechanisms. At the 2K–8K contexts an 8 GB edge device can hold, a sliding window already covers most of the sequence and the compressed/sparse branches would save little; they also require the model to be trained with them.

### Gaps
- Recalled, not re-verified this session (V3 technical report, inference/deployment section): prefill and decode run as separate stages on H800 clusters; prefill minimum unit 4 nodes / 32 GPUs with MLA under 4-way tensor parallel + 8-way sequence parallel and MoE under 32-way expert parallel; decode minimum unit 40 nodes / 320 GPUs with 320-way expert parallelism, each GPU hosting one expert; redundant copies of high-load experts; InfiniBand all-to-all; a stated TPS-doubling goal. Verify at [arXiv 2412.19437](https://arxiv.org/abs/2412.19437) before citing.
- Recalled, not re-verified: at its 2024 launch, context caching had a 64-token minimum prefix and cache-hit input priced at roughly one tenth of cache-miss input. The current docs page does not state a minimum length or price.
- Recalled, not re-verified: V3.1 (Aug 2025), V3.1-Terminus and V3.2-Exp/V3.2 (late 2025, "DeepSeek Sparse Attention" with a lightning indexer + top-k token selection on top of MLA), and DeepSeek-OCR (Oct 2025). The only confirmation found this session is that the V4 material uses V3.2 as its efficiency baseline and reuses the "lightning indexer" term.
- Nothing published was found on DeepSeek's batching policy, on-disk cache format, storage medium, or the hardware mix serving V4.
- V4 CSA top-k value, sliding-window size, hidden sizes, expert counts, and V4-Flash layer count were not in the sources opened; the tech report (arXiv 2606.19348) was not read directly.

---

## 6. Edge-relevant DeepSeek models: R1 distills and 2026 releases

### Takeaway
The only DeepSeek language models that fit an 8 GB device are the R1 distills, and they are ordinary Qwen2.5 and Llama 3.1 dense transformers fine-tuned on R1 outputs, with no MLA, MoE or MTP. No small or edge-sized DeepSeek model released in 2026 was found; V4-Flash at 284B total is the smallest V4.

### Cited Findings
- Distill lineup and bases: R1-Distill-Qwen-1.5B (Qwen2.5-Math-1.5B), Qwen-7B (Qwen2.5-Math-7B), Llama-8B (Llama-3.1-8B), Qwen-14B (Qwen2.5-14B), Qwen-32B (Qwen2.5-32B), Llama-70B (Llama-3.3-70B-Instruct). Fine-tuned on 800k samples curated with R1. — [DeepSeek-R1-Distill-Qwen-1.5B model card](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
- DeepSeek states: "We slightly change their configs and tokenizers. Please use our setting to run these models." The 1.5B checkpoint is listed at 2B parameters (Hugging Face rounding), BF16 safetensors. — [DeepSeek-R1-Distill-Qwen-1.5B model card](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
- Recommended usage: temperature 0.5–0.7 (0.6 recommended) to avoid endless repetition; no system prompt (put instructions in the user turn); force the response to begin with "<think>\n" because the models sometimes emit an empty think block; evaluation used max generation length 32,768 tokens, top-p 0.95. — [DeepSeek-R1-Distill-Qwen-1.5B model card](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
- Licences: weights MIT; Qwen-based distills derive from Apache-2.0 Qwen2.5; Llama-8B is under the Llama 3.1 licence, Llama-70B under Llama 3.3. — [DeepSeek-R1-Distill-Qwen-1.5B model card](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
- Raspberry Pi 5 (8 GB), Ollama on CPU, 1.5B distill: 9.24 tok/s eval rate (snippet-only). — [It's FOSS: DeepSeek R1 on Raspberry Pi 5](https://itsfoss.com/deepseek-r1-raspberry-pi-5/)
- Another Pi 5 guide: about 9.77 tok/s for 1.5B versus 2.29 tok/s for a larger variant (snippet-only; which larger variant is not stated in the snippet). — [PiMyLifeUp: DeepSeek on Raspberry Pi](https://pimylifeup.com/raspberry-pi-deepseek/)
- Conflicting lower figures: one Pi 5 write-up reports about 1.43 tok/s for 1.5B, identical to its 7B figure and likely a labelling error; a Pi 4 report gives about 2 tok/s (snippet-only). — [Jeremy Morgan: DeepSeek R1 on Raspberry Pi](https://www.jeremymorgan.com/blog/generative-ai/deepseek-r1-raspberry-pi/); [funinkina blog](https://funinkina.is-a.dev/blog/running-deepseek-on-raspberry-pi)
- Rockchip RK3588 (Radxa ROCK 5B) with NPU acceleration: about 15 tok/s for R1-Distill-Qwen-1.5B (snippet-only). — [CNX Software, Feb 2025](https://cnx-software.com/2025/02/09/deepseek-rockchip-rk3588-npu-ai-acceleration-15-tokens-per-second)
- Galaxy S24 Ultra, LiteRT, 1.5B distill, dynamic int8, 4096 context, XNNPACK cache on: CPU 166.5 tok/s prefill, 26.35 tok/s decode, 2,221 MB peak RSS; GPU 927.5 tok/s prefill, 26.98 tok/s decode, 2,096 MB RSS + 1,659 MB GPU memory (snippet-only from the model card table). — [litert-community/DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/litert-community/DeepSeek-R1-Distill-Qwen-1.5B)
- iPhone 12 (4 GB RAM), PocketPal, Q4_0 1.5B distill: about 18 tok/s generation, about 27 tok/s prompt processing, about 1 GB memory (snippet-only; attributed to this blog by the search summary, page not opened). — [hissamshar: LLM on mobile](https://hissamshar.github.io/posts/llmonmobile)
- A phone test of the 8B distill found the reasoning behaviour is baked in by distillation, so `/no_think`-style switches have no effect (snippet-only; exact source page not identified from the summary). — [RunAnywhere Android assessment](https://runanywhereai.github.io/runanywhere-sdks/Playground/android-use-agent/ASSESSMENT.html)
- Accuracy cost of the smallest distill: 83.9% on MATH-500 for the 1.5B distill versus 97.3% for full R1 (snippet-only, third-party page). — [covebase: DeepSeek R1 Distill 1.5B](https://covebase.pages.dev/en/on-device-ai/models/deepseek)
- 2026 DeepSeek LLM releases found: V4-Pro (1.6T / 49B active) and V4-Flash (284B / 13B active) plus their Base variants; no smaller model listed on the model card. — [DeepSeek-V4-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)

### Inferences
- For an engine author the R1 distills cost nothing beyond Qwen2.5 and Llama 3.1 support: same GQA attention, RoPE, RMSNorm, SwiGLU, tied to the base tokenizers with modified chat templates/special tokens (the `<think>` tags). The DeepSeek-specific work is in the sampler and chat layer: prefill `<think>\n`, no system prompt, temperature about 0.6, and a streaming parser that separates reasoning from answer.
- Reasoning-token overhead is the real edge cost and is not removable by a prompt switch. DeepSeek evaluated with up to 32,768 generated tokens per query. At the Pi 5's roughly 9–10 tok/s, each 500 tokens of thinking adds about 50–55 s before the answer starts; at an S24 Ultra's 26 tok/s it adds about 19 s. I found no measured thinking-to-answer token ratio, so engines should expose a thinking-token budget (cap, then force `</think>`) and report time-to-first-answer-token separately from time-to-first-token.
- Memory fit under 8 GB (my estimates from parameter counts at roughly 4.5–5 bits/weight including overhead): 1.5B about 1.1–1.3 GB (consistent with the about 1 GB iPhone figure and 2.2 GB int8 LiteRT figure); 7B/8B about 4.5–5.5 GB plus KV cache, which is tight but feasible on 8 GB; 14B does not fit.
- Long thinking traces also inflate KV cache growth: every thinking token occupies cache until the turn ends. Dropping the think span from the cache/prompt on the next turn (DeepSeek's API does not feed reasoning back as context) requires a re-prefill or a prefix-cache checkpoint taken before the think span.
- V4-Flash's 13B active parameters would still read about 13B weights per token, so even with perfect paging of a 284B model it is not an 8 GB target.

### Gaps
- No measured thinking-token-to-answer-token ratio for the distills on typical prompts was found.
- No 8 GB laptop benchmarks with stated hardware for the 7B/8B distills were found in this session's searches.
- Most edge numbers above are snippet-only and vary by quantization, prompt length and cooling; none is a standardised benchmark.
- Whether DeepSeek released any small model in 2026 beyond V4 (for example a new OCR or small MoE model) was not established; I found none, which is not proof of absence. Recalled, not re-verified: the R1-0528 update (May 2025) came with a DeepSeek-R1-0528-Qwen3-8B distill on a Qwen3 base.
- The exact config/tokenizer deltas of the distills versus their bases were not diffed.

---

## 7. DeepSeek-VL2 and Janus-Pro: what an engine needs for images

### Takeaway
VL2 is SigLIP-SO400M tiles → 2x2 pixel shuffle → 2-layer MLP → a DeepSeekMoE language model; the Tiny variant (3B total, about 1.0B active, plain multi-head attention, 64+2 experts) is the one DeepSeek MoE model that plausibly fits an 8 GB CPU device. Janus-Pro is a dense LLM with two separate vision front ends (SigLIP for understanding, a VQ tokenizer for generation) and needs a VQ image decoder plus an image-token head to generate.

### Cited Findings
- VL2 vision encoder: a single SigLIP-SO400M-384 (about 0.4B parameters), 384x384 base resolution, 27x27 = 729 patch embeddings of 1152 dims per tile. — [DeepSeek-VL2 paper](https://arxiv.org/html/2412.10302)
- Dynamic tiling: candidate resolutions (m·384, n·384) with m·n ≤ 9; choose the candidate minimising padding after resizing the long side; add one 384x384 global thumbnail, so up to 10 tiles per image (limit raised to 18 local tiles for InfoVQA evaluation only). Tiling is disabled when more than two images are supplied. — [DeepSeek-VL2 paper](https://arxiv.org/html/2412.10302)
- Projector: 2x2 pixel shuffle reduces 27x27 to 14x14 = 196 tokens per tile, then a two-layer MLP into the LLM embedding space. — [DeepSeek-VL2 paper](https://arxiv.org/html/2412.10302)
- Layout tokens: `<tile_newline>` at the end of each row (thumbnail = 14x15 = 210 tokens), `<view_separator>` between thumbnail and local tiles; total visual tokens = 210 + 1 + (m·14) x (n·14 + 1). — [DeepSeek-VL2 paper](https://arxiv.org/html/2412.10302)
- LLM variants (Table 1): Tiny = 3B total, 0.57B activated (1.0B for the full VL model), 12 layers, embed 1280, 10 heads, plain multi-head attention, 64 routed / 2 shared, top-6, softmax routing, vocab 129,280. Small = 16B total, 2.4B activated (2.8B full), 27 layers, embed 2048, 16 heads, MLA rank 512, 64/2, top-6, softmax, vocab 102,400. Base = 27B total, 4.1B activated (4.5B full), 30 layers, embed 2560, 32 heads, MLA rank 512, 72/2, top-6, sigmoid routing with expert correction bias, vocab 129,280. — [DeepSeek-VL2 paper](https://arxiv.org/html/2412.10302)
- Stated GPU memory: the 3B, 16B and 27B models run on single GPUs with 10 GB, 40 GB and 80 GB respectively (unquantized). No speed numbers are given. — [DeepSeek-VL2 paper](https://arxiv.org/html/2412.10302)
- Janus-Pro-1B: understanding uses a SigLIP-L encoder at 384x384; generation uses the LlamaGen tokenizer with downsample rate 16; base LLM is DeepSeek-LLM-1.5b-base (7b-base for the larger sibling); "unified autoregressive transformer with decoupled visual encoding"; loaded as `MultiModalityCausalLM`; code MIT, model under the DeepSeek Model License. — [Janus-Pro-1B model card](https://huggingface.co/deepseek-ai/Janus-Pro-1B)

### Inferences
- VL2 visual token counts from the formula: a single-tile image (m = n = 1) costs 210 + 1 + 14x15 = 421 tokens; a 3x3 grid costs 210 + 1 + 42x43 = 2,017 tokens. On a CPU doing perhaps 20–150 tok/s prefill on a small model, a full 9-tile image is tens of seconds of prefill before any output, on top of 10 SigLIP forward passes (729 patches each through a 0.4B ViT). An edge engine should expose a tile cap (for example thumbnail only, or m·n ≤ 2) as the main latency knob.
- VL2-Tiny memory estimate at about 4.5 bits/weight: LLM 3B → about 1.7 GB; SigLIP 0.4B kept at 8-bit → about 0.4 GB; projector negligible. Total around 2.2 GB, comfortably inside 8 GB. Per-token read is only about 0.57B LLM weights. It needs MoE with softmax routing and 2 shared experts but NOT MLA, which makes it the lowest-effort real DeepSeekMoE target for validating routed/shared-expert support. This is an estimate; no measured CPU numbers were found.
- Engine checklist for VL2 image input: image resize/pad + tiling selector; ViT encoder (conv patch embed, learned position embeddings, pre-norm blocks with GELU MLP — standard SigLIP); pixel-shuffle reshape; 2-layer MLP; two learned special embeddings (`<tile_newline>`, `<view_separator>`); splice of image embeddings into the token embedding stream at placeholder positions. No cross-attention is involved.
- Janus-Pro generation at 384x384 with downsample 16 implies a 24x24 grid = 576 image tokens per image. On a 1.5B-class dense LLM at roughly 10–25 tok/s (the R1-distill-1.5B range from section 6), 576 tokens is on the order of 25–60 s per image on CPU before the VQ decoder runs, and double that compute if classifier-free guidance is used. Understanding-only support needs just SigLIP-L + projector and is no harder than a LLaVA-style pipeline.
- Engine checklist for Janus-Pro image generation: a separate generation embedding table/aligner for image tokens, a separate output head over the image codebook, a sampling loop that runs for a fixed token count, and a convolutional VQ decoder (LlamaGen-style) to turn the 24x24 code grid into pixels. This is a distinct code path from text generation and has no MoE or MLA involvement.

### Gaps
- Recalled, not re-verified for Janus-Pro: codebook size 16,384; 576 image tokens per 384x384 image; classifier-free guidance run as paired conditional/unconditional sequences (default guidance scale about 5), which doubles compute; separate MLP "aligners" for understanding and generation; Janus-Pro-1B base LLM is a dense Llama-style DeepSeek-LLM. Verify in the Janus GitHub repo and paper.
- Exact parameter count and tensor dtype of Janus-Pro-1B are not on the model card.
- No measured memory or speed for VL2-Tiny or Janus-Pro-1B on CPU, phone or Pi was found.
- Engine support status (llama.cpp mtmd, MLX-VLM, etc.) for VL2 and Janus-Pro was not checked this session.
- Recalled, not re-verified: DeepSeek-OCR (Oct 2025) and a follow-up are small vision-text compression models that may be more edge-relevant than VL2; not researched here.

---

## 8. Which DeepSeek ideas transfer to a small CPU engine, and which only pay off at data-centre scale

### Takeaway
The transferable ideas are architectural bookkeeping rather than new models: classify weights by read frequency (shared/always-read versus routed experts) and allocate bits accordingly, store KV state compactly and quantized, and persist prefix KV checkpoints to disk keyed by exact token prefix. MLA itself, MTP drafting and V4's compressed/sparse attention only exist in models far too large for 8 GB, apart from VL2-Small/V2-Lite-class weights that are borderline.

### Cited Findings
- Bit allocation by tensor role is used by DeepSeek itself (V4: experts FP4, rest FP8; KV in FP8 with BF16 RoPE dims). — [DeepSeek-V4-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash); [Hugging Face blog: DeepSeek-V4](https://huggingface.co/blog/deepseekv4)
- Community evidence for the same policy: experts at about 1.56 bit with other layers at 4–6 bit outperform uniform 2.06-bit (snippet-only). — [Unsloth blog](https://unsloth.ai/blog/deepseekr1-dynamic); [unsloth/DeepSeek-R1-GGUF](https://huggingface.co/unsloth/DeepSeek-R1-GGUF)
- Prefix caching on disk with exact-match prefix units persisted at request boundaries and fixed intervals, built in seconds, evicted after hours to days. — [DeepSeek API docs: context caching](https://api-docs.deepseek.com/guides/kv_cache)
- KV cache quantization to about 6 bits/element in production (V2). — [DeepSeek-V2 paper](https://arxiv.org/html/2405.04434)
- Latent KV caching works in a CPU-capable engine: llama.cpp caches K = 576 and V = 512 per token per layer for deepseek2 models; the further K-only reduction failed on the CPU backend because of non-contiguous views. — [llama.cpp PR #12801](https://github.com/ggml-org/llama.cpp/pull/12801); [llama.cpp PR #13529](https://github.com/ggml-org/llama.cpp/pull/13529)
- MTP gains are large only when compute is underused: +60% at 2 concurrent requests, +14% at 128. — [LMSYS/SGLang MTP blog](https://www.lmsys.org/blog/2025-07-17-mtp)
- The only DeepSeek models with MLA at small scale are the 16B and 27B VL2 language models (and V2-Lite at 15.7B); the 3B VL2-Tiny LLM uses plain multi-head attention. — [DeepSeek-VL2 paper](https://arxiv.org/html/2412.10302); [DeepSeek-V2 paper](https://arxiv.org/html/2405.04434)

### Inferences
Copy (pays off on a small CPU engine):
- Shared + routed expert handling as tensor classes. Shared experts, attention, dense FFNs, routers and output head are dense/always-read (pin in RAM, more bits). Routed experts are rarely-read per token (4-bit or lower block quant, mmap, optionally not resident). Input embedding is row-read. V3's numbers (about 2.4% always-read, about 3% of each layer's experts per token) show how extreme this split gets; VL2-Tiny (64+2, top-6, about 19% of total params active) shows the edge-scale version is far less sparse, so paging gains are modest there.
- Router details as data, not code paths: scoring function (softmax or sigmoid), top-k, optional group-limited selection, normalise-top-k flag, scaling factor, optional selection bias. All are config keys in DeepSeek checkpoints and cost almost nothing at inference.
- Prefix KV cache on disk. On a single-user edge device the common cases are a fixed system prompt, a long document re-queried, and a chat history that grows by appending. Persisting KV checkpoints at turn boundaries keyed by a hash of the exact token prefix (DeepSeek's "prefix unit" rule) avoids re-prefill, which is the slowest phase on CPU. It works for any architecture; it is simply cheaper per token with compact caches. With standard GQA small models the cache is larger per token than MLA but the models are shallow and narrow, so it is still megabytes, not gigabytes, for a few thousand tokens.
- Quantized KV cache (8-bit, keeping rotary/positional key dims at higher precision), following V2/V4 practice.
- Reasoning-aware decoding for R1 distills: forced `<think>\n` prefix, thinking budget, and checkpointing the KV state before the think span so the next turn can resume without the reasoning tokens.
- Reading FP8 e4m3 block-scaled safetensors, if official DeepSeek checkpoints are to be an input format for the quantizer.

Copy only if a target model needs it:
- MLA with absorbed projections and a 576-element latent cache. It is required to run V2-Lite / VL2-Small / VL2-base / V3 weights correctly and efficiently, but no sub-8 GB DeepSeek model uses it. If implemented, store the latent once (K-view and V-view over one buffer) and use the absorbed form; do not decompress per-head K/V.
- MTP drafting. Needs a checkpoint that ships the head; expected CPU benefit is uncertain and likely well below the published 1.8x because verification is not free on a saturated CPU and MoE expert reads are not shared across positions. Build a generic draft-and-verify hook instead.

Data-centre only (do not build):
- Group-limited routing as a performance feature, expert parallelism, redundant hot-expert replicas, prefill/decode disaggregation, overlap scheduling.
- V4's CSA/HCA compressed sparse attention and FP4 lightning indexer: aimed at 1M-token contexts, must be trained in, and the smallest model that has them is 284B parameters.
- mHC residual connections: a training-stability change that adds inference bookkeeping, relevant only if V4 weights are a target.

Realistic DeepSeek targets for an 8 GB CPU engine, in order of effort:
1. R1-Distill-Qwen-1.5B (plain Qwen2.5; about 1.1–1.3 GB at 4-bit; measured 9–10 tok/s on Pi 5, 18–26 tok/s on phones).
2. R1-Distill-Qwen-7B / Llama-8B (plain Qwen2.5 / Llama 3.1; about 4.5–5.5 GB at 4-bit; tight on 8 GB).
3. Janus-Pro-1B understanding path (dense LLM + SigLIP-L), then generation path (VQ decoder).
4. DeepSeek-VL2-Tiny (first real DeepSeekMoE target: 64 routed + 2 shared, softmax top-6, no MLA; about 2.2 GB estimated).
5. Stretch: V2-Lite / VL2-Small (MoE + MLA; about 9 GB at 4-bit, needs expert paging on 8 GB).
Not targets: V3, R1, V3.x, V4-Flash, V4-Pro.

### Gaps
- No measurement exists in the sources found for any of: MoE expert paging from flash on an 8 GB device, disk-backed prefix KV caching on edge hardware, MLA absorbed-form speed on CPU, or MTP speculation on CPU. All transfer judgements above are reasoned, not measured.
- Whether any non-DeepSeek small model (under 8B) adopted MLA or shipped MTP heads by late 2026 is outside this scope and was not researched.
- vLLM, SGLang and MLX internals for MLA/MoE were not read; the comparison of engine implementations rests on llama.cpp PR pages only.
