# Model-level and algorithm-level techniques for cheaper edge LLM inference (beyond quantization and kernels), as of November 2026

Reading notes for the report writer:
- "Any model" = works on an arbitrary pre-trained open-weight checkpoint with no retraining. "Special checkpoint" = needs a model trained or converted for the technique.
- Rust-engine difficulty ratings appear only under *Inferences*; they are my engineering judgement, not sourced facts.
- Source quality is flagged inline. Several small-model comparison numbers come from vendor pages or low-authority blogs; these are marked. Items tagged "(recalled, not re-fetched)" are from well-known papers that I cite by URL but did not re-open in this session.

## 1. Speculative decoding and variants (draft model, prompt-lookup / n-gram, self-speculative / LayerSkip, lookahead)

### Takeaway
Draft-model speculation gives roughly 1.3–2x on input-grounded tasks (code, math, summarization) and about 1.0x on open chat; it can be a large net slowdown when the target is already fast or memory bandwidth is shared (0.27x–0.59x measured). On RAM-limited edge devices the model-free n-gram/lookup variants are the safer default: zero or ~16 MB overhead, lossless, and no second model.

### Cited Findings
- CPU-only, llama.cpp, Qwen2.5-Coder 3B target: 12.9 → 22.1 tok/s overall (1.72x). Per task: math 2.03x, code 1.96x, reasoning 1.74x, summarization 1.69x, chat 1.01x. Greedy, 256 tokens, 12-prompt suite. CPU model, RAM, draft model and acceptance rate are not reported, so this is a single weakly specified data point (post dated 2026-06-25). — [InventiveHQ: llama.cpp speculative decoding](https://inventivehq.com/blog/llama-cpp-speculative-decoding-consumer-gpu)
- Same author, same GPU (RTX 5060 Ti): a 7B target with a 0.5B draft ran at 0.27x (CUDA) and 0.95x (Vulkan) of baseline — a slowdown attributed to per-cycle overhead, not bad guesses; a 14B target got 1.40x overall (math 1.85x, code 1.57x, reasoning 1.37x, summarization 0.97x, chat 0.92x). — [InventiveHQ: llama.cpp speculative decoding](https://inventivehq.com/blog/llama-cpp-speculative-decoding-consumer-gpu)
- Draft-size sweep, Qwen2.5-Coder-14B Q4_K_M (~9 GB) target, 5 draft tokens/round: 0.5B Q8 draft (531 MB file) → 1.37x at 26% acceptance; 1.5B Q4_K_M (986 MB) → 1.32x at 40%; 3B Q4_K_M (1,930 MB) → 1.25x at 87%. Speedup fell as draft size grew even though acceptance rose. Measured VRAM: 9,769 / 10,295 / 11,244 MB, i.e. the 3B draft costs ~1.5 GB more than the 0.5B one. (2026-06-26) — [InventiveHQ: draft model size sweep](https://inventivehq.com/blog/speculative-decoding-draft-model-size-sweep)
- Apple M3 Max (unified memory, Metal): every draft size was slower than no draft — 27.1 tok/s baseline vs 11.1 (0.41x), 16.0 (0.59x), 13.3 (0.49x) for 0.5B/1.5B/3B drafts. Author's advice: skip draft-model speculation on Apple Silicon and use model-free n-gram drafting instead. — [InventiveHQ: draft model size sweep](https://inventivehq.com/blog/speculative-decoding-draft-model-size-sweep)
- Anecdote from the llama.cpp launch thread (Nov 2024): 405B target with 70B draft on CPU went 0.34 → 0.674 tok/s (~2x). Not edge scale; shows the technique is not GPU-specific. — [r/LocalLLaMA thread mirror](https://redlib.hackliberty.org/r/LocalLLaMA/comments/1gzm93o/speculative_decoding_just_landed_in_llamacpps/lz0rrwb/?context=3)
- llama.cpp's current speculative menu (docs/speculative.md, fetched Nov 2026). Draft-model family: `draft` (separate small model; default 3 draft tokens), `draft-eagle3` (one-layer draft head reading the target's hidden states; higher acceptance than a standalone draft of the same size; needs a converted checkpoint), `draft-dflash` / `draft-dflash2` (block-diffusion drafters emitting a whole block per forward pass), `draft-dspark` (semi-autoregressive head; Qwen3 backbones only), `draft-lilicorr`. Draftless family: `ngram-cache`, `ngram-simple` (find most recent matching n-gram in context, draft the m tokens that followed; defaults n=12, m=48), `ngram-map-k`, `ngram-map-k4v` (experimental), and `ngram-mod` (rolling-hash pool shared across slots, "Lightweight (~16 MB)", constant memory; enabled by `--spec-default`). The doc gives no numeric speedups. — [llama.cpp docs/speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
- Same doc on when n-gram methods help: text with repetition — rewriting source code, iterating over text/code, reasoning models repeating their thinking, summarization. Draftless decoding takes precedence when combined with a draft model. — [llama.cpp docs/speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
- Tuning rule of thumb (from a Mintlify mirror of llama.cpp docs, not the official repo): acceptance >~60% is good; <~40% means shrink `--draft-max`, raise `--draft-p-min`, or change draft. The draft must share the target's tokenizer/vocabulary. — [llama.cpp speculative decoding (Mintlify mirror)](https://www.mintlify.com/ggml-org/llama.cpp/inference/speculative-decoding)
- LayerSkip (Meta, 2024): train with layer dropout + early-exit loss, then draft with the first E layers and verify with the remaining layers of the same model. Paper headline: up to 2.16x on CNN/DM summarization, 1.82x on coding, 2.0x on TOPv2 semantic parsing. — [LayerSkip, arXiv 2404.16710](https://arxiv.org/abs/2404.16710v1)
- Hugging Face per-model LayerSkip numbers are much more variable: Llama3-8B exit layer 4 ≈ 1.83x; Llama2-7B layer 4 ≈ 1.30x; Llama2-13B layer 4 ≈ 0.995x (no gain) but layer 8 ≈ 1.75x; Llama2-70B layer 10 ≈ 2.06x. For all sizes except Llama2-70B, self-speculative beat regular two-model speculation. These need the LayerSkip-trained checkpoints. (GPU measurements.) — [HF blog: Faster Text Generation with Self-Speculative Decoding](https://huggingface.co/blog/layerskip)
- Original speculative sampling result: 2–3x on T5-XXL with no change to the output distribution (recalled, not re-fetched; GPU/accelerator setting). — [Leviathan et al., arXiv 2211.17192](https://arxiv.org/abs/2211.17192)
- Lookahead decoding (Fu et al., 2024) is a draft-free, lossless method that generates and verifies n-grams in parallel within one model; it trades extra per-step FLOPs for fewer steps (recalled, not re-fetched; reported gains are on GPUs with spare parallel capacity). — [Lookahead decoding, arXiv 2402.02057](https://arxiv.org/abs/2402.02057)

### Inferences
- Applicability: classic draft-model, n-gram/lookup — **any model** (draft needs a compatible tokenizer, which in practice means a smaller sibling from the same family). LayerSkip, EAGLE-3, DFlash, DSpark — **special checkpoint** (trained heads or early-exit-trained weights).
- Speculation only pays when verifying K tokens in one batched pass is much cheaper than K sequential passes. On a CPU that is already saturating memory bandwidth and all cores, batch-of-K verification is closer to K times the cost than on a GPU, so the theoretical ceiling is lower on a Pi or phone than the GPU numbers suggest. The 7B-on-GPU 0.27x and M3 Max 0.41–0.59x results show the downside is real, not hypothetical. The one CPU data point (1.72x) is positive but under-specified.
- For ≤8 GB devices the draft's RAM is the binding cost: a 0.5B Q8 draft is ~0.5 GB plus its own KV cache. If that RAM could instead hold a larger or less-quantized target, speculation may be the worse use of memory.
- Lookahead decoding spends more total compute per token, so on energy-limited or fully loaded CPUs it is likely net-negative. I found no edge/CPU measurement.
- Rust-engine difficulty: n-gram/prompt-lookup — **low** (a hash map over the context plus a batched verify pass and KV-cache rollback; no second model). Draft-model — **medium** (two model instances, two KV caches, rollback, acceptance sampling for non-greedy). The shared prerequisite is the engine's ability to evaluate several positions in one forward pass and truncate the KV cache. Self-speculative/LayerSkip — medium engine work but pointless without special checkpoints. EAGLE/DFlash — high (new head architectures, hidden-state plumbing).
- Recommended order for a from-scratch engine: n-gram lookup first, draft-model second and off by default, with an acceptance-rate auto-disable.

### Gaps
- No well-specified CPU-only or phone/Raspberry Pi measurement of draft-model speculation (hardware, RAM, draft, acceptance all stated) was found. The single CPU number lacks hardware details.
- No measured speedups for llama.cpp's n-gram modes were found in the official docs; they point to a SPEED-Bench client instead. Prompt-lookup gains are strongly workload-dependent and I have no sourced figure.
- No energy-per-token measurement for any speculative method on edge hardware was found.

## 2. Early exit, layer skipping, dynamic depth

### Takeaway
On unmodified pre-trained models, exiting early through the final head (logit lens) is unreliable; training-free methods exist but the strong published numbers either come from trained checkpoints (LayerSkip) or from recent single-paper claims not yet independently replicated. Treat dynamic depth as research-grade for an engine that must run arbitrary models.

### Cited Findings
- LayerSkip requires training with layer dropout and an early-exit loss; the gains above (1.3x–2.16x) are for those checkpoints. — [LayerSkip, arXiv 2404.16710](https://arxiv.org/abs/2404.16710v1)
- Without fine-tuning, a pre-trained decoder-only model is "significantly more robust" to removing layers by skipping middle layers than by early exit; a learned token-level skipping controller was harder to make work than uniform skipping. — [arXiv 2410.20022](https://export.arxiv.org/pdf/2410.20022)
- SimLens (training-free decoder for single-token decision tasks): Llama-3.1-8B on ARC — full depth 83.5%, logit lens peaks at 83.9% at layer 31, SimLens 82.8% at layer 26 (of 32). So near-lossless exit points on an unmodified model are late in the stack, giving small compute savings. — [SimLens, arXiv 2507.17618](https://arxiv.org/html/2507.17618v2)
- River-LLM (ACL 2026): training-free token-level early exit that solves the missing-KV-cache problem for skipped layers with a KV-shared exit layer; reports 1.53x–2.16x wall-clock speedup with no training. Single-paper claim; I did not verify its quality metrics or hardware. — [River-LLM](https://www.alphaxiv.org/abs/2604.18396.md)
- AdaInfer: early-stop using inference-time signals with no parameter changes. — [Not all Layers of LLMs are Necessary during Inference, arXiv 2403.02181](https://ar5iv.labs.arxiv.org/html/2403.02181)
- A 2026 study found cosine similarity between an intermediate layer's distribution and the final layer's is the most reliable exit signal, and that instruction-tuned models leave a smaller early-exit window than base models. — [alphaXiv 2603.23701](https://www.alphaxiv.org/overview/2603.23701)
- Static layer removal without retraining (ShortGPT): rank layers by Block Influence and delete the lowest; removing 22 of 40 layers (55%) of a 13B-class model still gave MMLU 47.2 with no fine-tuning; average retention ~86% for Llama2-7B at its tested ratio. MMLU shows sharp drops at certain ratios (critical layers) and the authors acknowledge generative tasks are a weak point. — [ShortGPT, arXiv 2403.03853](https://arxiv.org/html/2403.03853v2)

### Inferences
- Applicability: static layer dropping and uniform skipping — **any model**, but with real quality loss that grows fast and is worst on generation. LayerSkip — **special checkpoint**. River-LLM/AdaInfer — claimed any-model, unverified.
- The key engineering obstacle for token-level early exit is the KV cache: a token that exits at layer L has no keys/values for layers >L, which later tokens need. Solutions (copying hidden state up, KV sharing) are where the quality loss comes from.
- Edge-sized models (≤4B) are already compressed/distilled, and instruction-tuned, so they plausibly have less depth redundancy than the 7B–13B Llama-2-era models most of this literature tested. Expect smaller gains than published.
- Rust-engine difficulty: a static "skip layers i..j" load-time option is **trivial** (just don't run those blocks) and useful as an experiment knob. Token-level dynamic exit is **high** (KV handling, confidence heuristics, per-model calibration) with uncertain payoff.

### Gaps
- No measured early-exit results on ≤4B instruction-tuned models on CPU were found.
- River-LLM's quality cost and independent replication status are unknown.

## 3. Pruning: unstructured (SparseGPT, Wanda) vs structured (layer, width, head)

### Takeaway
One-shot unstructured pruning reaches ~50% sparsity with modest perplexity loss on 7B+ models, but turning that into CPU speed needs a sparsity-aware runtime and it conflicts with dense low-bit quantized kernels. Depth (layer) pruning is the only form that speeds up any dense engine for free, and it needs light retraining to be usable beyond small ratios. For an arbitrary-model engine, pruning is something users bring as a pre-pruned checkpoint, not an engine feature.

### Cited Findings
- Wanda (prune by |weight| × input activation norm, no weight update): LLaMA-7B at 50% unstructured sparsity → WikiText perplexity 7.26 vs dense 5.68; magnitude pruning gives 17.29. Roughly on par with SparseGPT at 50%. — [Wanda, arXiv 2306.11695](https://arxiv.org/pdf/2306.11695)
- Wanda paper also notes a large sparse model can beat a smaller dense one on zero-shot tasks (50%-sparse LLaMA-65B vs dense LLaMA-30B). This is at 30B–65B scale, not edge scale. — [Wanda, arXiv 2306.11695](https://arxiv.org/pdf/2306.11695)
- SparseGPT measured end-to-end CPU speedups for unstructured sparsity on OPT-2.7B, but only inside the sparsity-aware DeepSparse engine: ~1.57x at 40%, 1.82x at 50%, 2.16x at 60% sparsity. (2023; FP32-era baseline.) — [SparseGPT, arXiv 2301.00774](https://arxiv.org/pdf/2301.00774)
- Sparse fine-tuning + quantization on CPU (Neural Magic line of work): up to 7.5x vs an FP32 dense baseline with minimal accuracy loss. The baseline is unquantized FP32, so most of that gain overlaps with what ordinary quantization already gives. — [arXiv 2310.06927](https://arxiv.org/pdf/2310.06927v2.pdf); context in [HF blog: Sparse LLM Inference on CPU](https://huggingface.co/blog/mwitiderrick/llm-infrerence-on-cpu)
- SLiM applies quantization then Wanda pruning plus low-rank adapters in one shot; its reported 3.8x–4.3x speedups are layer-wise on NVIDIA GPUs, not CPU end-to-end. — [SLiM, arXiv 2410.09615](https://arxiv.org/html/2410.09615v4)
- Wanda++ authors' own framing (2025): 4-bit post-training quantization (AWQ) is "almost" lossless, while pruning methods have not reached comparable quality at comparable compression. — [Wanda++, arXiv 2503.04992](https://arxiv.org/html/2503.04992v4)
- Width pruning (removing heads/neurons/channels) "is difficult to attain actual speedups" in small-batch autoregressive generation; depth pruning with LoRA retraining rivals width pruning in zero-shot quality at moderate ratios and does speed up generation. — [Shortened LLaMA, arXiv 2402.02834](https://arxiv.org/html/2402.02834v2)
- Depth pruning without retraining: see ShortGPT above (~86% average retention on Llama2-7B; critical-layer cliffs). A 2026 paper reports >91% of LLaMA2-7B performance at 25% pruning with minimal fine-tuning for recovery. — [ShortGPT](https://arxiv.org/html/2403.03853v2); [arXiv 2605.27786](https://arxiv.org/pdf/2605.27786)

### Inferences
- Applicability: SparseGPT/Wanda are post-training and need only a small calibration set, so they work on **any model** offline — but the output is a new checkpoint. The *speed* benefit is **not** available to a normal dense engine: 50% unstructured zeros inside a 4-bit block-quantized tensor are still stored and multiplied. Only the file gets slightly more compressible.
- Unstructured sparsity + 4-bit quantization compete for the same redundancy. 4-bit alone is ~4x smaller than FP16 at near-zero loss; 50% sparsity alone is at best 2x with visible perplexity loss (5.68 → 7.26 on a 7B, and worse on smaller models). A sparse 4-bit format also needs index overhead (bitmap = 1 bit/weight, i.e. +25% on a 4-bit model), so the real memory win of adding 50% sparsity to 4-bit is well under 2x. I found no clean published measurement of "Q4 + 50% sparse vs Q4 dense vs a smaller dense Q4 model" at ≤4B scale.
- Rust-engine difficulty: supporting depth-pruned checkpoints is **free** (they are just models with fewer layers). A sparse quantized matmul kernel is **high** effort and out of scope by the task's own definition (kernel-level). Recommendation: do not build pruning into the engine.

### Gaps
- No measured CPU tokens/sec for Wanda/SparseGPT-pruned models in a modern 4-bit engine (llama.cpp-class) was found.
- No study pruning already-small models (≤4B) with quality numbers was found; nearly all evidence is on 7B+ Llama-2-era models.
- Attention-head pruning specifically for decoder LLMs at edge scale: no measured results found.

## 4. Distillation and small purpose-built models (0.1B–4B) as of late 2026

### Takeaway
Model choice is the largest lever found in this research: between 2024-era and 2026-era small models the quality at a fixed RAM budget moved far more than any decoding trick's 1.3–2x. As of late 2026 the leading open-weight edge families are Gemma 4 E2B/E4B (Google), Qwen3.5 0.8B/2B/4B (Alibaba), and LFM2.5 (Liquid AI), with Phi-4-mini, SmolLM3, Llama 3.2 and Gemma 3 as older baselines. No single independent leaderboard covers them all; most numbers are vendor-reported.

### Cited Findings
- **Gemma 4 (2026, Apache 2.0)**: E2B = 2.3B effective params (5.1B with embeddings), 35 layers, 128K context. E4B = 4.5B effective (8B with embeddings), 42 layers. Also 12B, 31B dense and a 26B MoE with 3.8B active. Official benchmarks (instruction-tuned): MMLU-Pro E4B 69.4% / E2B 60.0% vs Gemma 3 27B 67.6%; GPQA Diamond 58.6% / 43.4% vs 42.4%; LiveCodeBench v6 52.0% / 44.0% vs 29.1%; Tau2 42.2% / 24.5% vs 16.2%. I.e. the ~4.5B-effective edge model beats the previous generation's 27B on Google's own table. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- A secondary source says the Gemma 4 results are with thinking mode enabled, which multiplies generated tokens per answer. — [search summary of secondary Gemma 4 coverage, e.g. wavespeed.ai](https://wavespeed.ai/blog/posts/what-is-google-gemma-4/)
- Gemma 4 footprint (secondary sources, some conflict): Q4_K_M GGUF ≈ 3.11 GB (E2B) and ≈ 4.98 GB (E4B). LiteRT E2B: ~2.58 GB model file, 1,733 MB CPU memory and ~46.9 tok/s decode on a Galaxy S26 Ultra CPU; ~7.6 tok/s on a Raspberry Pi 5. — [LM Studio Gemma 4 page](https://lmstudio.ai/models/gemma-4); [gemma-4-E2B-it-litert-lm card mirror](https://huggingface.co/IgnacioLD/gemma-4-E2B-it-litert-lm)
- **Qwen3.5 small series** (released 2026-03-02, Apache 2.0): 0.8B, 2B, 4B, 9B dense, natively multimodal, 262K native context. One secondary source says all use a Gated DeltaNet hybrid design (24/24/32 layers for 0.8B/2B/4B); not confirmed by an official write-up. Per-model benchmark scores for 0.8B/2B were not found in launch coverage. — [Gigazine](https://gigazine.net/gsc_news/en/20260303-qwen-3-5-small); [InsiderLLM](https://insiderllm.com/guides/qwen-3-5-small-models-9b-beats-30b/)
- **LFM2.5-350M** (Liquid AI, Mar 2026; vendor-reported): MMLU-Pro 20.01, IFEval 76.96, BFCLv3 44.11, GPQA 30.64. Same table: Qwen3.5-0.8B (instruct) MMLU-Pro 37.42, IFEval 59.94, BFCLv3 35.08; Gemma 3 1B IT MMLU-Pro 14.04, IFEval 63.49, BFCLv3 16.61. So a 350M model beats Gemma 3 1B on every listed benchmark, while Qwen3.5-0.8B has far higher knowledge (MMLU-Pro) and LFM2.5 leads on instruction following/tool use. — [Liquid AI: LFM2.5-350M](https://www.liquid.ai/blog/lfm2-5-350m-no-size-left-behind)
- LFM2.5-350M speed/memory (vendor; 1K prefill, 100 decode): Raspberry Pi 5 CPU, int8, Cactus engine — 200 tok/s prefill, 30 tok/s decode, 300 MB peak. Pixel 6a CPU — 208 / 42 tok/s, 328 MB. iPhone 13 Mini CPU — 496 / 88 tok/s, 56 MB reported peak (implausibly low; likely mmap accounting). Ryzen AI Max 395+ CPU, llama.cpp Q4 — 2.9K / 313 tok/s, 434 MB. — [Liquid AI: LFM2.5-350M](https://www.liquid.ai/blog/lfm2-5-350m-no-size-left-behind)
- LFM2.5-2.6B (vendor): 220 tok/s on Apple M5 Max, 113 on Ryzen AI Max+ 395, ~30 on a smartphone. — [aiweekly summary of Liquid AI release](https://aiweekly.co/alerts/liquid-ai-ships-lfm25-26b-agent-model-that-runs-on-device)
- **Gemma 3 270M** (Aug 2025): ~170M embedding params (256k vocab) + ~100M transformer params; INT4 model used 0.75% of a Pixel 9 Pro battery for 25 conversations (Google internal test). Positioned for task-specific fine-tuning, not general chat. — [Google Developers Blog: Gemma 3 270M](https://developers.googleblog.com/en/introducing-gemma-3-270m/)
- **MobileLLM-Pro** (Meta, Nov 2025): 1B, 30 layers, hidden 1280, 20 heads / 4 KV heads, shared embeddings, interleaved local/global attention; positioned against Gemma 3 1B and Qwen3 0.6B. — [MobileLLM-Pro tech report, arXiv 2511.06719](https://arxiv.org/pdf/2511.06719)
- Older-generation reference points (low-authority blogs; numbers conflict between sources): MMLU — Phi-4-mini 3.8B 67.3–68.5, Llama 3.2 3B 61.8–63.4, Gemma 3 4B 59.6 or 67.2 (sources disagree). Q4 footprint — Gemma 3 1B ~0.6–0.72 GB, Qwen3 1.7B ~1.1 GB, Llama 3.2 3B ~1.7–2.2 GB, SmolLM3-3B ~2 GB, Phi-4-mini ~2.2–2.5 GB, Gemma 3 4B ~2.3–2.9 GB. Unverified; check HF file listings before quoting. — [bestllmfor.com](https://bestllmfor.com/reviews/llama3-3b-deep-review/); [promptquorum](https://www.promptquorum.com/power-local-llm/mobile-llm-models-phi4-gemma-smollm); [ertas.ai](https://www.ertas.ai/blog/best-models-on-device-mobile-ai-2026)
- A 2026 phone study (eight models, 0.5B–9B, llama.cpp on a flagship phone) concluded that model architecture/size, not the quantization scheme (Q4_K_M vs IQ4_XS), is the decisive factor for battery life. — [Sustainability Is Not Linear, arXiv 2603.26603](https://arxiv.org/pdf/2603.26603)

### Inferences
- Rough quality per GB at Q4 (mixing sources, so indicative only): Gemma 4 E2B gives MMLU-Pro 60% in ~3.1 GB; E4B gives 69.4% in ~5 GB — the latter does not fit comfortably on a 4 GB phone and is tight on 8 GB once OS and KV cache are counted. Qwen3.5-0.8B gives MMLU-Pro ~37% in well under 1 GB (my size estimate, unverified). LFM2.5-350M gives ~20% in ~0.3–0.45 GB.
- "Pick a smaller, better model" versus engine optimisation: yes, it is the bigger win on the evidence here. Generation-over-generation, a ~4.5B-effective 2026 model matches or beats a 27B 2025 model on the vendor's table (≥5x fewer active weights, so roughly ≥5x fewer FLOPs/token), whereas the best algorithmic decode trick here is ≤2x and task-dependent. The engine consequence: **breadth of architecture support is itself the main optimisation** — an engine that cannot load Gemma 4 E-series (per-layer embeddings, local/global attention), Qwen3.5 (Gated DeltaNet hybrid, if confirmed), or LFM2.5 (conv + attention hybrid) is locked out of the best quality-per-watt models.
- Caveat: several 2026 headline scores are with thinking/reasoning mode on. Thinking multiplies output tokens, so energy per *answer* can rise even as quality per parameter improves. Compare models at equal token budgets.
- Vendor tables choose favourable competitors (Liquid compares against Gemma 3 1B, not Gemma 4 E2B; Google compares against its own previous generation).

### Gaps
- No independent, like-for-like leaderboard covering Gemma 4 E2B/E4B, Qwen3.5 0.8B/2B/4B, LFM2.5, Phi-4-mini, SmolLM3 and Llama 3.2 on the same benchmarks and quantization was found.
- Official Qwen3.5 0.8B/2B/4B benchmark tables and GGUF sizes were not retrieved.
- Gemma 4 release date not stated on the model card (2026 only); official memory-per-quantization table not on the card.
- Current status of Phi mini (any successor to Phi-4-mini), SmolLM (anything after SmolLM3), and Llama small models in 2026 was not verified. Gemma 3n is superseded in practice by Gemma 4 E2B/E4B, which keep the E-naming and per-layer embeddings.
- MobileLLM-R1 architecture/results not retrieved.

## 5. Architecture features that make models cheaper to run

### Takeaway
The features that matter for an engine in 2026 are no longer optional extras: grouped-query attention and tied embeddings are near-universal in small models, while per-layer embeddings (Gemma 3n/4 E-series), interleaved local/global attention, MoE with small active sets, and non-attention hybrids (LFM2 convolutions, Qwen3.5 Gated DeltaNet) are what the best edge models actually use. All of these are fixed at training time — the engine can only support them, not add them.

### Cited Findings
- MobileLLM (ICML 2024, 125M/350M): deep-and-thin layout + embedding sharing + grouped-query attention gave +2.7% (125M) and +4.3% (350M) accuracy over prior same-size models. Sharing input/output embeddings cut parameters ~11.8% for a 0.2-point accuracy drop; GQA cut size ~10% with minimal loss. Depth matters more than width at this scale. — [MobileLLM, arXiv 2402.14905](https://arxiv.org/pdf/2402.14905); summary at [emergentmind](https://www.emergentmind.com/papers/2402.14905)
- MobileLLM-Pro (1B): embedding sharing removes 260M parameters (~25% of the model); GQA with 4 KV heads for 20 query heads (5x smaller KV cache per layer than full multi-head); local+global attention lets it handle sequences 4x longer than Gemma 3 1B / Qwen3 0.6B. — [MobileLLM-Pro, arXiv 2511.06719](https://arxiv.org/html/2511.06719v1)
- Gemma 3n (June 2025): E2B and E4B have raw counts of 5B and 8B parameters but run in roughly 2 GB and 3 GB of accelerator memory, because Per-Layer Embedding tables can be kept on CPU/storage and only ~2B / ~4B core transformer weights sit in accelerator memory. E2B is a nested MatFormer sub-model inside E4B (narrower FFN, some layers skipped), trained jointly. Runtime elastic switching between E2B and E4B was described as a future capability, not shipped at launch. — [Google Developers Blog: Gemma 3n developer guide](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)
- Gemma 4 keeps Per-Layer Embeddings for E2B/E4B ("tables are large but used only for lookups"), interleaves local sliding-window attention with global attention in all sizes (final layer always global), and loads vision/audio encoders on demand. The Gemma 4 card does not mention MatFormer. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Mixture-of-experts on edge: LFM2.5-8B-A1B has 8.3B total / ~1.5B active parameters per token, 128K context, day-one llama.cpp support. You pay the RAM of the large model and the compute of the small one. Reported speeds (secondary sources, not confirmed from the vendor page): ~30 tok/s on an iPhone, 253 tok/s on M5 Max in under 6 GB. — [Liquid AI: LFM2.5-8B-A1B](https://www.liquid.ai/en/blog/lfm2-5-8b-a1b); [Liquid docs](https://docs.liquid.ai/lfm/models/lfm25-8b-a1b.md); [secondary coverage](https://pasqualepillitteri.it/en/news/3755/liquid-ai-lfm2-5-8b-a1b-on-device-moe)
- Gemma 4 26B A4B MoE: 128 experts, 8 active + 1 shared, ~3.8B active of 25.2B. Too large for ≤8 GB devices at 4-bit, but shows the direction. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- llama.cpp's speculative docs note MoE models need longer n-gram drafts than dense ones to benefit. — [llama.cpp docs/speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
- Non-transformer / hybrid: Liquid states LFM2.5-350M runs faster than similar-sized SSM hybrids (IBM Granite-4.0-H) and Gated Delta Network models (Qwen3.5-0.8B). Original LFM2-350M was reported at >600 tok/s prefill and >140 tok/s decode (hardware unstated). A third-party guide attributes the CPU efficiency to short convolutions mapping well onto CPU vector instructions. An LFM2-2.6B variant was reported 2x faster prefill/decode than Qwen3 on CPU (vendor-style claim). — [Liquid AI: LFM2.5-350M](https://www.liquid.ai/blog/lfm2-5-350m-no-size-left-behind); [InsiderLLM LFM2 guide](https://insiderllm.com/guides/liquidai-lfm2-local-setup-guide/); [premai blog](https://blog.premai.io/best-lightweight-language-models-worth-running)
- Hybrid SSM/attention models also exist from IBM (Granite 4.0-H 350M/1B), which Liquid uses as comparison points. — [Liquid AI: LFM2.5-350M](https://www.liquid.ai/blog/lfm2-5-350m-no-size-left-behind)

### Inferences
- Applicability: every item here is **special checkpoint / baked in at training**. Nothing can be retrofitted onto an arbitrary model.
- Engine design implications (Rust):
  - GQA and tied embeddings — **trivial**; tied embeddings must be stored once and reused for the output projection (for Gemma 3 270M that single table is ~63% of the weights).
  - Per-layer embeddings — **low/medium**: they are pure table lookups, so mmap them and never page in rows that are not used. This is what makes a "5.1B" model behave like a 2.3B one in RAM; an engine that eagerly loads all tensors loses the benefit.
  - Local sliding-window attention — **medium**, and a real saving: local layers only need the last W positions of KV cache, so KV memory and attention cost stop growing with context for those layers.
  - MoE — **medium**: router + top-k expert selection per token. With mmap, expert pages stay resident only if used, but total file size still must fit in RAM/page cache to avoid thrashing, so on 8 GB devices only small-total MoEs (e.g. 8B total at 4-bit ≈ 5 GB) are practical.
  - Conv/SSM/Gated-DeltaNet blocks — **medium each**, one new block type per family, with recurrent state replacing or supplementing the KV cache. Constant-size state is attractive on RAM-limited devices at long context.
  - MatFormer elastic slicing — only meaningful for checkpoints trained that way (Gemma 3n); low priority given Gemma 4 does not advertise it.
- A practical priority list is "support the block types the top three small families use", which is a larger and more certain win than any technique in sections 1–3.

### Gaps
- Official architecture description of Qwen3.5 small models (Gated DeltaNet claim comes from one secondary source).
- No independent CPU benchmark of LFM2/LFM2.5 against same-size transformers on identical hardware and runtime; all speed claims are vendor or vendor-adjacent.
- No measurement of how much RAM mmap'd per-layer embeddings actually occupy in practice on a phone or Pi.
- Whether Gemma 4 E2B is still a nested sub-model of E4B is not stated on the card.

## 6. Prompt-side savings

### Takeaway
On slow CPUs, prompt (prefill) tokens are often the dominant cost, so the cheapest wins are caching repeated prefixes and simply sending fewer tokens. Learned prompt compression works (2–5x fewer prompt tokens, small quality loss) but needs its own encoder model, which is a questionable trade on a Pi.

### Cited Findings
- LLMLingua-2 (Microsoft, 2024): a small token-classification encoder that drops low-information prompt tokens; 2x–5x compression, 1.6x–2.9x end-to-end latency improvement, 3x–6x faster than earlier compressors. Example: MeetingBank QA at 3x compression cut end-to-end latency 14.9 s → 7.5 s with 0.4 s compressor time. Quality at 5x: MeetingBank QA F1 86.9 vs 87.8 uncompressed. Measured against cloud GPT-class targets, not edge. — [LLMLingua-2, arXiv 2403.12968](https://arxiv.org/html/2403.12968v2); table via [emergentmind summary](https://www.emergentmind.com/papers/2403.12968)
- Prefill is typically several times faster per token than decode on edge CPUs but still significant: LFM2.5-350M on Raspberry Pi 5 does 200 tok/s prefill vs 30 tok/s decode, so a 1,000-token system prompt costs ~5 s before the first output token even for a 350M model. — [Liquid AI: LFM2.5-350M](https://www.liquid.ai/blog/lfm2-5-350m-no-size-left-behind)
- Gemma 4 E2B on Raspberry Pi 5 decodes at ~7.6 tok/s (secondary source), which bounds how many "wasted" output tokens are tolerable. — [gemma-4-E2B-it-litert-lm card mirror](https://huggingface.co/IgnacioLD/gemma-4-E2B-it-litert-lm)
- N-gram speculative modes specifically benefit when output repeats the prompt (code rewriting, summarization, repeated reasoning) — a prompt-side property that the engine can exploit. — [llama.cpp docs/speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)

### Inferences
- Applicability: all prompt-side techniques work on **any model**.
- Prefix/KV caching: reuse the KV cache for the longest common token prefix with the previous request, and optionally persist the KV state of a fixed system prompt to disk. This turns a repeated N-token system prompt from O(N) prefill into a file load. It is lossless, and for chat (where each turn re-sends the whole history) it is the difference between prefill cost growing quadratically versus linearly over a conversation. Rust difficulty: **low** (prefix match + KV truncation, which speculative decoding needs anyway; disk persistence is serialising the cache tensors). I did not retrieve a sourced measurement this session, but the saving is deterministic: skipped tokens cost zero.
- Grammar/JSON-schema-constrained decoding masks invalid tokens at sampling time. Its efficiency value is indirect: no retries on malformed output, no need for long format instructions/few-shot examples in the prompt, and tokens that are forced by the grammar (only one legal continuation) can be appended without sampling — though they still need a forward pass to populate the KV cache unless batched with the next step. Rust difficulty: **medium** (a grammar automaton over token strings; the fiddly part is tokens that span grammar boundaries). No sourced token-savings figure was found.
- Thinking/reasoning mode is the biggest "wasted token" lever on 2026 models: disabling or budget-capping it for simple requests can cut output tokens by a large factor at some quality cost. Supporting each model's thinking toggle in the chat template is a cheap, high-value engine feature.
- Learned prompt compression (LLMLingua-2) needs an extra encoder (XLM-RoBERTa/BERT-class, hundreds of MB) and its own forward pass over the full prompt. On a device where the LLM itself is 350M–2B, that is a poor trade except for very long retrieved contexts. Retrieval (embed + top-k chunks) is the more natural way to keep context short, with an embedding model of tens of MB.
- Shorter system prompts are free and proportional: on the Pi 5 numbers above, each 200 prompt tokens removed saves ~1 s of time-to-first-token for a 350M model, and proportionally more for 2B+ models.

### Gaps
- No sourced measurement of prompt-cache savings, grammar-constrained decoding token savings, or retrieval-vs-long-context energy on edge hardware was retrieved in this session (searches returned only LLMLingua results).
- No edge-hardware measurement of LLMLingua-style compression (compressor cost vs savings on a phone/Pi).

## 7. Low-rank and weight-sharing compression (SVD, clustering, tensor decompositions)

### Takeaway
No evidence was found that low-rank factorisation or weight clustering delivers gains beyond 4-bit quantization for edge LLMs in practice. SVD-based methods degrade quickly past ~20–40% compression, stack poorly with quantization in at least one report, and remain research artefacts rather than shipped formats.

### Cited Findings
- SVD-LLM notes that prior SVD-based LLM compression methods had not reported results above 20% compression. — [SVD-LLM, arXiv 2403.07378](https://arxiv.org/html/2403.07378v2)
- A later paper reports SVD-LLM's perplexity on LLaMA-7B rising from 7.94 (original) to 42.3 at a 0.4 compression ratio. — [Dobi-SVD, arXiv 2502.02723](https://arxiv.org/pdf/2502.02723)
- Stacking is contested: SVD-LLM's authors say it further improves GPTQ, but an (unreviewed) CVPR 2026 slide deck shows LLaMA2-7B SVD-LLM at 40% compression with perplexity 16.11 rising to 33.56 once GPTQ is added. — [SVD-LLM](https://arxiv.org/html/2403.07378v2); contradicted by [CVPR 2026 slides](https://cvpr.thecvf.com/media/cvpr-2026/Slides/37629.pdf)
- UniQL (ICLR 2026 poster) is a unified post-training quantization + low-rank framework for edge LLMs with on-device configurable pruning rates; evidence that combining the two is an active research topic rather than a solved one. — [UniQL, ICLR 2026](https://iclr.cc/virtual/2026/poster/10007967)
- General on-device surveys list low-rank factorisation alongside quantization, pruning and distillation but give no head-to-head showing low-rank winning. — [On-Device Language Models: A Comprehensive Review, arXiv 2409.00088](https://arxiv.org/pdf/2409.00088)
- For contrast, 4-bit post-training quantization is described as near-lossless by pruning researchers themselves. — [Wanda++, arXiv 2503.04992](https://arxiv.org/html/2503.04992v4)

### Inferences
- Applicability: SVD/low-rank compression is post-training, so **any model** offline, but produces a new checkpoint with factorised layers (W ≈ A·B). An engine supports it by allowing a linear layer to be two smaller matmuls — **low** effort — but nobody publishes popular small models in that form, so there is nothing to load.
- Weight sharing is already exploited where it is cheap and safe: tied input/output embeddings and GQA (section 5). Codebook/k-means weight clustering is effectively a form of non-uniform quantization and belongs to the quantization track; I found no separate edge result for it.
- 40% compression at 2–5x perplexity is a far worse trade than moving from a 4-bit to a ~3-bit quantization or to a smaller model. Recommendation for the report: list as "not worth building".

### Gaps
- No source found measuring low-rank-compressed LLMs for tokens/sec or energy on edge hardware.
- No results found for tensor-train or other tensor decompositions on ≤4B models; no dedicated weight-clustering LLM results retrieved.

## 8. Combined pipelines with end-to-end numbers

### Takeaway
Published end-to-end stacks on edge hardware are essentially "purpose-built small model + 4/8-bit quantization + optimised runtime"; I found no well-specified edge measurement that also stacks speculative decoding, pruning or early exit. The best documented numbers are vendor-reported: ~30 tok/s for a 350M model and ~7.6 tok/s for a 2.3B-effective model on a Raspberry Pi 5.

### Cited Findings
- Small hybrid model + int8 + vendor runtime: LFM2.5-350M on Raspberry Pi 5 CPU — 200 tok/s prefill, 30 tok/s decode, 300 MB peak memory; Pixel 6a — 42 tok/s decode, 328 MB. (Vendor-reported.) — [Liquid AI: LFM2.5-350M](https://www.liquid.ai/blog/lfm2-5-350m-no-size-left-behind)
- PLE architecture + 4-bit-class quantization + LiteRT: Gemma 4 E2B — ~46.9 tok/s decode and 1,733 MB on Galaxy S26 Ultra CPU; ~7.6 tok/s on Raspberry Pi 5. (Secondary source reproducing Google's table.) — [gemma-4-E2B-it-litert-lm card mirror](https://huggingface.co/IgnacioLD/gemma-4-E2B-it-litert-lm)
- Tiny model + INT4: Gemma 3 270M used 0.75% of a Pixel 9 Pro battery for 25 conversations (Google internal). — [Google Developers Blog: Gemma 3 270M](https://developers.googleblog.com/en/introducing-gemma-3-270m/)
- Small model + Q4 + CPU draft-model speculation: Qwen2.5-Coder 3B, 12.9 → 22.1 tok/s (1.72x); hardware unspecified. The only "small model + speculation on CPU" number found. — [InventiveHQ](https://inventivehq.com/blog/llama-cpp-speculative-decoding-consumer-gpu)
- Sparsity + quantization on CPU in a sparse-aware runtime: up to 7.5x vs FP32 dense. — [arXiv 2310.06927](https://arxiv.org/pdf/2310.06927v2.pdf)
- Energy: Raspberry Pi 4 study with a Joulescope found q3/q4 variants cut energy up to 79% vs FP16 (Qwen2.5-0.5B per-token figures). — [arXiv 2504.03360](https://alphaxiv.org/overview/2504.03360v1)
- Energy: on-device inference is on average ~3x less energy-efficient than batched server inference, and energy per token is non-monotonic in quantization bit-width. — [The Battery Price of edge AI, arXiv 2609.11940](https://arxiv.org/pdf/2609.11940)
- Energy: older (2024) MELT-based phone study reports 0.16–0.21 mWh per token and no single quantization scheme winning across models. — [MELT, arXiv 2403.12844](https://www.alphaxiv.org/overview/2403.12844)
- Energy: decoding on phones can be optimised by adaptive core selection (fewer/efficient cores) rather than max threads. — [MNN-AECS, arXiv 2506.19884](https://arxiv.org/html/2506.19884v1)

### Inferences
- Ranked by evidence strength and size of win for an arbitrary-model Rust CPU engine:
  1. Run the best current small model (requires supporting its architecture) — up to ~5x fewer active weights at equal quality across one model generation. Any model? N/A — it is model choice; engine cost is architecture breadth.
  2. Prefix/KV caching and prompt discipline (incl. thinking budget) — deterministic, lossless, any model, low effort.
  3. N-gram/prompt-lookup speculation — lossless, any model, ~zero RAM, low effort; large on repetitive outputs, zero on chat.
  4. Draft-model speculation — any model with a same-tokenizer sibling; 1.0–2.0x on CPU per one data point, can be <1x; costs ≥0.5 GB. Opt-in with auto-disable.
  5. Grammar-constrained output — any model, medium effort; reliability win more than a throughput win.
  6. Static layer skipping — any model, trivial, lossy; expose as an experimental knob only.
  7. Pruned / low-rank checkpoints, dynamic early exit, LayerSkip/EAGLE-style trained drafters — not worth engine work now: either need special checkpoints or sparse kernels, or lack edge evidence.
- Techniques multiply only when they act on different costs: model choice (FLOPs/token), quantization (bytes/weight, bandwidth), prefix caching (prompt tokens), speculation (sequential steps). Pruning and low-rank overlap with quantization and with "pick a smaller model", which is why they add little.
- Energy on a phone/Pi tracks active compute time closely, so speculation that speeds up wall-clock by using more total FLOPs (rejected drafts, lookahead) may improve tokens/sec while leaving joules/token flat or worse. This is unmeasured in the sources found.

### Gaps
- No published edge benchmark stacking small model + 4-bit + speculative decoding with stated hardware and energy was found.
- No joules-per-token comparison across the techniques in sections 1–3 on any edge device.
- Raspberry Pi 5 tokens/sec for Qwen 2.5 1.5B 4-bit (with/without Hailo-10H NPU) exists in a 2026 paper ([arXiv 2607.05475](https://www.alphaxiv.org/abs/2607.05475.md)) but the numbers were not retrieved.
