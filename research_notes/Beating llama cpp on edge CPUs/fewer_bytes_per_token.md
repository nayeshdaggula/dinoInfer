# Fewer bytes per token: reducing weights read or forward passes per generated token on memory-bandwidth-bound CPUs, without retraining the target model (2024-2026)

Researcher notes, November 2026. Label key used throughout:
- **[NT]** no training (at most an offline calibration/clustering/search pass over the frozen checkpoint)
- **[AUX]** small auxiliary component trained, base model frozen
- **[FT]** requires fine-tuning or pre-training of the base model

Hardware caveat that applies to almost every number below: unless a line says "CPU", the speed-up was measured on a GPU (or NPU / custom accelerator) at batch size 1. Very few papers report CPU numbers. Where I reason about transfer to a bandwidth-bound CPU, it is in the Inferences subsection, not in Cited Findings.

---

## 1. Speculative decoding on CPU: draft models, prompt-lookup / n-gram drafting, token trees, batched verification

### Takeaway
Copy-based (prompt-lookup / n-gram) drafting is the strongest no-training lever for a bandwidth-bound CPU because the draft costs no weight reads: published GPU results show roughly 2.1-3.1x (PLD) and up to 3.3-5.4x (PLD+) on summarisation and editing tasks but only about 1.6-1.9x on multi-turn chat, with output identical to greedy decoding. Draft-model speculation on CPU is poorly measured; the only CPU-drafter numbers I found (prima.cpp) show a 1.45-1.77x reduction in time per token for 70B-class targets, and I found no controlled mainline-llama.cpp CPU-only benchmark.

### Cited Findings

Draft-model speculative decoding
- llama.cpp's own documentation describes draft-model speculation as the most used approach; defaults are `--spec-draft-n-max 3`, `--spec-draft-n-min 0`, `--spec-draft-p-split 0.10`. The same doc lists the full menu now in `llama-server`: `draft-simple`, `draft-eagle3`, `draft-dflash` / `dflash2` / `dspark` / `lilicorr` (block-diffusion drafters that read the target's hidden states), `draft-mtp` (multi-token-prediction heads of the main model), and the draftless `ngram-cache`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`. — [llama.cpp docs/speculative.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md)
- GPU reference point (not CPU): in llama.cpp PR 10455, Qwen2.5-32B target with a 0.5B draft went from about 29 tok/s to about 46.7 tok/s with draft-max 16, everything on GPU (about 1.6x). — [llama.cpp PR #10455](https://github.com/ggerganov/llama.cpp/pull/10455)
- CPU-hosted drafter (prima.cpp, a llama.cpp derivative for home clusters), as reported in a search summary of its Table 10: DeepSeek-R1-Distill-Llama-70B at 593 +/- 65 ms/token with an 8B draft on CPU versus 859 ms without speculation; Qwen-2.5-72B at 544 +/- 19 ms/token with a 3B draft on CPU versus 963 ms. I did not open the table myself; the system is a heterogeneous multi-device cluster, so this is not a single-socket bandwidth-shared measurement. — [prima.cpp, arXiv 2504.08791](https://arxiv.org/pdf/2504.08791)
- Speculative-decoding throughput depends heavily on draft-model latency, and a draft's language-modelling quality does not correlate strongly with its speculative performance. — [Decoding Speculative Decoding, arXiv 2402.01528](https://arxiv.org/pdf/2402.01528)
- A study of speculative decoding combined with quantization finds that the memory benefit of 4-bit weight quantization is partly offset by the extra computation speculative decoding adds, and proposes a hierarchical framework for W4A16 targets. — [Speculative Decoding Meets Quantization, arXiv 2505.22179](https://arxiv.org/html/2505.22179v1)
- Speed-up shrinks as batch size grows (fewer speculation opportunities when compute-bound). — [Speculative Decoding: Performance or Illusion?, arXiv 2601.11580](https://arxiv.org/pdf/2601.11580)
- Speculative-decoding gains depend heavily on the data and the optimal draft length varies; SPEED-Bench is the unified benchmark, and llama.cpp ships a SPEED-Bench client in `tools/server/bench/speed-bench`. — [SPEED-Bench (NVIDIA)](https://research.nvidia.com/publication/2026-02_speed-bench-unified-and-diverse-benchmark-speculative-decoding); [llama.cpp docs/speculative.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md)

Prompt-lookup / n-gram / copy-based drafting **[NT]**
- Original prompt lookup decoding (PLD): draft by matching the trailing n-gram against the prompt and copying what followed; author reports a "relatively consistent" 2.4x average speed-up on summarisation and context-based QA; notes high n-gram overlap in input-grounded tasks (summarisation, document QA, multi-turn chat, code editing). — [apoorvumang/prompt-lookup-decoding](https://www.github.com/apoorvumang/prompt-lookup-decoding)
- PLD+ (tuning-free; ranks candidate copy spans using the model's own attentions or layer-9 hidden states; K=70 draft tokens) on Spec-Bench-style tasks, greedy, A100, speed-up over autoregressive:

  | Model | Method | Summ. | Code edit | Text edit short | Text edit long | Multi-turn |
  |---|---|---|---|---|---|---|
  | Vicuna-7B | PLD | 2.62x | 2.43x | 2.73x | 3.11x | 1.63x |
  | Vicuna-7B | PLD+ (h) | 3.39x | 3.83x | 4.01x | 5.16x | 1.92x |
  | Vicuna-7B | EAGLE (trained) | 2.43x | 3.16x | 2.58x | 2.85x | 2.77x |
  | Vicuna-7B | REST | 1.41x | 1.84x | 1.43x | 1.60x | 1.69x |
  | Vicuna-7B | Lookahead | 1.16x | 1.70x | 1.39x | 1.47x | 1.55x |
  | Vicuna-7B | SpS (68M draft model) | 1.75x | 1.97x | 2.04x | 1.78x | 1.73x |
  | Vicuna-13B | PLD | 2.47x | 3.04x | 2.68x | 2.76x | 1.61x |
  | Vicuna-13B | PLD+ (h) | 2.73x | 5.37x | 3.88x | 3.85x | 1.79x |
  | Vicuna-33B | PLD | 2.13x | 2.77x | 2.87x | 2.45x | 1.56x |
  | Vicuna-33B | PLD+ (h) | 2.09x | 3.80x | 4.29x | 3.18x | 1.59x |

  — [PLD+, arXiv 2412.01447](https://arxiv.org/html/2412.01447v1)
- Same paper, sampling at T=1 (Vicuna-7B): PLD drops to 2.04x / 1.78x / 2.26x / 1.57x / 1.45x and PLD+ (a) to 2.28x / 2.52x / 2.75x / 2.06x / 1.56x across the same five tasks, i.e. sampling costs every method a large part of its gain. — [PLD+, arXiv 2412.01447](https://arxiv.org/html/2412.01447v1)
- Same paper, other targets (greedy, summarisation): Llama-2-7B-Chat PLD 1.87x, PLD+ 2.12x, EAGLE 2.35x, REST 1.48x; Mistral-7B-Instruct PLD 3.32x, PLD+ 4.78x. — [PLD+, arXiv 2412.01447](https://arxiv.org/html/2412.01447v1)
- PLD+ states it "guarantees the same generation as standard autoregressive decoding": drafts are verified by the target and everything after the first mismatch is discarded. REST needs an external datastore; Medusa, EAGLE and Hydra need tuning. — [PLD+, arXiv 2412.01447](https://arxiv.org/html/2412.01447v1)
- Lookahead decoding (Jacobi-style, no extra module) is reported at 1.2-1.4x and plain parallel/Jacobi decoding at 0.9-1.0x in SWIFT's comparison table. — [SWIFT, arXiv 2410.06916](https://arxiv.org/html/2410.06916v2)
- llama.cpp draftless modes: `ngram-simple` finds the last matching n-gram in history and drafts the following m tokens (defaults n=12, m=48, min-hits 1); `ngram-map-k` requires repeated occurrences; `ngram-mod` hashes n-grams into a pool shared across server slots, described as "Lightweight (~16 MB)" with constant memory and complexity (defaults n-match 24, n-min 48, n-max 64), recommended for repeated text, reasoning models and summarisation; `--spec-default` enables ngram-mod. The doc's example statistics line shows `draft acceptance rate = 0.70312 (90 accepted / 128 generated)` for ngram_mod. Stated applications include iterating over a block of text/code (as in llama.vim) and summarisation. — [llama.cpp docs/speculative.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md)
- A secondary report says a developer fork made llama.cpp's prompt-lookup drafting up to 42x faster with up to 2.6x less memory; this is drafting time only, not end-to-end generation, and was not merged upstream. Low-reliability source (news aggregator). — [WebProNews](https://www.webpronews.com/prompt-lookup-in-llama-cpp-speeds-up-llm-inference-by-40-70/)
- Code repair framed as "speculative edits": a smaller edit distance between input and output translates directly into a larger speed-up. — [QiMeng-PRepair, arXiv 2604.05963](https://arxiv.org/pdf/2604.05963)
- Quasar pairs n-gram drafting (draft length 1-4) with a W8A8 verifier; its plain n-gram baseline on general benchmarks (MT-bench, HumanEval, GSM8K, Alpaca, CNN/DM) reaches only 1.18x on Qwen3-8B and 1.08x on OpenPangu-7B with mean acceptance length 1.33 / 1.27, on an Ascend 910B2 NPU. This is the low end of what copy drafting gives on non-copy-heavy workloads. — [Quasar, arXiv 2603.01399](https://arxiv.org/html/2603.01399v1)

### Inferences
- Workload ranking for copy-based drafting, from the PLD+ table: long text editing and code editing (about 2.4-5.4x on GPU) > summarisation (about 2.1-3.4x) > multi-turn chat (about 1.6-1.9x) > generic benchmarks with little input overlap (about 1.1-1.2x, Quasar's n-gram baseline). RAG/document-QA should sit near summarisation because answers quote retrieved context (the PLD author groups them together), but I found no separate RAG measurement.
- Why copy drafting suits a bandwidth-bound CPU: the drafter reads zero model weights, so bytes per accepted token is roughly (model bytes) / (mean tokens accepted per verification pass). A draft model instead adds (draft bytes x draft tokens) per cycle on the same memory bus. With a draft-to-target size ratio r and k draft tokens per cycle, the cycle costs about (1 + k*r) target-reads, so a 0.5B draft for a 3B target at k=4 already costs about 1.67 target-reads per cycle and needs more than 1.67 accepted tokens per cycle just to break even. This is my model, not a measured result; it explains why the measured CPU-drafter gains above are for 70B-class targets with 3-8B drafts (r about 0.04-0.11).
- Batched verification on CPU: verifying k drafted tokens in one pass streams each weight matrix once (if the k activation vectors are processed together per matrix), so the bandwidth cost is about one pass regardless of k, but the arithmetic is k times larger. On a core-starved edge CPU, large k will move the workload from bandwidth-bound to compute-bound; the benefit therefore saturates at whatever k fills the gap between memory bandwidth and available FLOPs. I found no published measurement of verification-pass latency as a function of k on a CPU; this needs to be measured directly (llama.cpp's `--spec-synth-rates` / `--spec-synth-len` synthetic-acceptance mode exists for exactly this kind of benchmarking).
- GPU speed-ups overstate CPU gains for the same reason: on GPU a k-token verify pass costs about the same wall-clock as a 1-token pass; on CPU that only holds while the pass is bandwidth-limited.
- Token-tree verification multiplies the number of positions verified per pass; on a CPU where verify compute scales with tree size it is less attractive than on GPU, and a single high-confidence chain (as n-gram drafting produces) is the cheaper choice. Inference only.

### Gaps
- No controlled, mainline llama.cpp, CPU-only, same-machine benchmark of draft-model speculation (tok/s with and without `-md`, no GPU offload) was found. Hugging Face "assisted generation" CPU numbers were not retrieved.
- Token-tree methods (SpecInfer, Sequoia) and REST / suffix-automaton (SAM-Decoding) were not found with CPU measurements; an ICLR 2026 slide deck lists REST among training-free n-gram methods with GPU numbers only ([slides](https://iclr.cc/media/iclr-2026/Slides/10010752.pdf)). REST's GPU figures above come second-hand from the PLD+ comparison table.
- No published curve of CPU verification latency versus number of drafted tokens.
- No RAG-specific speed-up measurement for copy drafting.
- The PLD claim that effectiveness "drops sharply for instruction-tuned models" appeared in a search summary without a traceable primary source; the PLD+ Llama-2-Chat rows (1.87x) versus Mistral-Instruct (3.32x) show large model-to-model variance but do not confirm the claim.

---

## 2. Self-speculative decoding and early exit without retraining

### Takeaway
Layer-skipping self-speculation needs no second model and preserves the target's output through verification; the fully plug-and-play variant (SWIFT) gives 1.3-1.6x on GPU with skip ratios of 0.4-0.5, while Kangaroo gets about 1.5x average (up to 1.68x) with a small trained adapter. All published numbers are GPU; none are CPU.

### Cited Findings
- SWIFT **[NT]** (ICLR 2025): skips intermediate layers of the target as the draft, choosing the skipped set on the fly per task; 1.3-1.6x wall-clock over autoregressive decoding. Per-model (greedy, FP16): LLaMA-2-13B overall 1.41x (28.26 vs 20.10 tok/s) at skip ratio 0.45, with CNN/DM 1.37x (mean accepted tokens M=4.34, acceptance 0.99), GSM8K 1.31x (M=3.13), TinyStories 1.53x (M=8.21); LLaMA-2-70B 1.48x at skip ratio 0.5; LLaMA-3-70B 1.43x at skip ratio 0.4; CodeLLaMA-13B 1.40x and CodeLLaMA-34B 1.46x on HumanEval; LLaMA-2-13B-Chat 1.34x; Yi-34B 1.31x. Hardware: NVIDIA RTX A6000 GPUs, batch size 1. — [SWIFT, arXiv 2410.06916](https://arxiv.org/html/2410.06916v2)
- SWIFT exactness: speculative sampling theoretically preserves the target distribution; HumanEval pass@1 matched vanilla decoding. Its on-line layer-set optimisation costs 0.8% of inference latency. Ablation: uniform skipping alone gives about 1.2x; confidence-based early stopping of drafting improves token acceptance by 55%. — [SWIFT, arXiv 2410.06916](https://arxiv.org/html/2410.06916v2)
- Draft & Verify / Self-SD (Zhang et al.) **[NT, but expensive offline search]**: same layer-skipping idea with the skipped set found by Bayesian optimisation; SWIFT reports that search (8 CNN/DM samples, 1000 iterations) took nearly 7.5 hours for LLaMA-2-13B and about 20 hours for LLaMA-2-70B on an A6000 server, and classes Self-SD as not plug-and-play for that reason. — [SWIFT, arXiv 2410.06916](https://arxiv.org/html/2410.06916v2)
- Kangaroo **[AUX]** (NeurIPS 2024): uses a fixed shallow sub-network of the target plus the target's own LM head as the drafter, bridged by a small trained adapter, with a second early exit that stops drafting when top-1 draft confidence falls below a threshold. Vicuna-7B on Spec-Bench: 1.24-1.68x across subtasks, 1.50x average; 67M additional parameters, 88.7% fewer than Medusa-1's 591M. The NeurIPS poster abstract quotes "up to 2.04x". Lossless (verification by the full model). — [Kangaroo, arXiv 2404.18911](https://arxiv.org/html/2404.18911v1); [NeurIPS 2024 poster](https://neurips.cc/virtual/2024/poster/93829)
- LayerSkip **[FT]**: exits at early layers and verifies/corrects with the remaining layers; requires training the base model with layer dropout and early-exit loss, so it does not apply to existing checkpoints (SWIFT groups it with Self-SD as needing time-consuming offline training). — [LayerSkip, arXiv 2404.16710](https://arxiv.org/html/2404.16710v1); [SWIFT, arXiv 2410.06916](https://arxiv.org/html/2410.06916v2)
- ConfLayers (2026) continues this line with adaptive confidence-based layer skipping for self-speculative decoding and describes Draft & Verify as the seminal work and Kangaroo as a fixed shallow prefix plus confidence-based early stopping. — [ConfLayers, arXiv 2604.14612](https://arxiv.org/pdf/2604.14612)
- PLD+ shows a hybrid: it uses the model's own layer-9 hidden states or induction-head attentions only to choose which prompt span to copy, staying tuning-free and exact. — [PLD+, arXiv 2412.01447](https://arxiv.org/html/2412.01447v1)

### Inferences
- Bandwidth accounting for layer-skip drafting on CPU: each draft token still reads (1 - skip ratio) of the block weights plus the full LM head. At skip ratio 0.45 and M about 3-4 accepted tokens per cycle, a cycle costs roughly 0.55 x (draft tokens) + 1 full reads. With about 4 draft tokens that is about 3.2 full-model reads for about 3-4 accepted tokens, i.e. little or no gain in bytes per token unless verification reuses the draft's computation for the non-skipped prefix. SWIFT's GPU speed-up relies on verification of several tokens costing about one pass of wall-clock; on a bandwidth-bound CPU the saving is real only to the extent that the k-token verify pass stays bandwidth-limited. Expect the 1.3-1.6x GPU figure to be an upper bound on CPU. My estimate, not measured.
- Kangaroo-style drafting (a fixed shallow prefix, e.g. the first few layers) is better matched to CPU than scattered layer skipping because the verify pass can reuse the prefix activations already computed for the draft tokens, so the shallow layers are read once, not twice. The adapter is small enough (67M parameters for a 7B model) that training is an auxiliary job, but I found no figure for its training time.
- Because exactness is restored by verification in all of these, they can be stacked with n-gram drafting (try the free copy draft first, fall back to layer-skip drafting), which is how llama.cpp already orders draftless and draft-model modes ("draftless decoding takes precedence").

### Gaps
- No CPU measurement of any layer-skip self-speculative method was found.
- Draft & Verify's own headline speed-up (commonly quoted as up to 1.99x) was not verified in this session; treat as unconfirmed.
- LayerSkip's speed-up numbers were not retrieved.
- CALM (confident adaptive language modelling), per-token dynamic depth without verification, and logit-lens / tuned-lens exits: no 2024-2026 decoder-LLM results retrieved. I found no evidence of a training-free, non-verified early-exit scheme with quantified quality loss on modern open checkpoints; tuned-lens needs a trained affine probe per layer (auxiliary training) and unverified exits are not exact.

---

## 3. Multi-token heads (Medusa, Hydra, EAGLE, and what llama.cpp now ships)

### Takeaway
Extra decoding heads on a frozen base are lossless after verification and give about 2.2x (Medusa-1) to 2.7x (Hydra++) on GPU, with EAGLE-3 claiming up to 6.5x, but all need per-target training of the head; llama.cpp now supports EAGLE-3 and several newer hidden-state drafters, so for popular targets pre-trained heads can be downloaded instead of trained.

### Cited Findings
- Medusa-1 **[AUX]** (heads fine-tuned on a frozen backbone): over 2.2x speed-up without compromising generation quality; Medusa-2 **[FT]** (joint fine-tuning) reaches 2.3-2.8x. — [Medusa, arXiv 2401.10774](https://arxiv.org/pdf/2401.10774)
- Hydra **[AUX]** (draft heads conditioned on earlier draft tokens): up to 1.1x over Medusa; Hydra++ improves throughput 1.31x over Medusa decoding and 2.71x over autoregressive decoding. — [Hydra, arXiv 2402.05109](https://arxiv.org/html/2402.05109v2)
- Medusa-1 adds 591M parameters for Vicuna-7B; Kangaroo's adapter adds 67M. — [Kangaroo, arXiv 2404.18911](https://arxiv.org/html/2404.18911v1)
- EAGLE-3 **[AUX]**: speed-up ratio up to 6.5x, about 1.4x over EAGLE-2; moves from feature prediction to direct token prediction; 1.38x throughput gain at batch size 64 in SGLang. — [EAGLE-3, arXiv 2503.01840](https://arxiv.org/html/2503.01840v3)
- EAGLE (first version, trained) on Vicuna-7B, greedy, A100: 2.43x summarisation, 3.16x code editing, 2.77x multi-turn; it beats tuning-free PLD+ only on multi-turn conversation. — [PLD+, arXiv 2412.01447](https://arxiv.org/html/2412.01447v1)
- llama.cpp supports `--spec-type draft-eagle3` (a one-layer draft that reads the target's hidden states, converted with `convert_hf_to_gguf.py --target-model-dir`; example `Qwen3-4B-eagle3.gguf`), `draft-mtp` (multi-token-prediction heads belonging to the main model), and block-diffusion drafters `draft-dflash`, `draft-dflash2`, `draft-dspark` (Qwen3 backbones only), `draft-lilicorr` that emit a whole block per forward pass. — [llama.cpp docs/speculative.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md)
- Vocabulary pruning of the drafter's LM head (VocabTrim, **[NT]**): rebuilds the drafter head with only frequently sampled tokens; reduces the head's output dimension by up to 75% for Llama-3 with negligible effect on acceptance, and improves memory-bound speed-up by 16% for Llama-3.2-3B-Instruct on Spec-Bench. — [VocabTrim, arXiv 2506.22694](https://arxiv.org/abs/2506.22694)
- MicroSpec **[NT]**: context-sensitive active vocabulary kept under 3k tokens for the drafter; 1.12-1.32x additional speed-up on top of EAGLE-2. — [MicroSpec, arXiv 2605.26444](https://arxiv.org/pdf/2605.26444)
- SPEQ reports Medusa adds roughly 11% memory overhead for Vicuna-7B. — [SPEQ, arXiv 2510.18525](https://arxiv.org/html/2510.18525v1)

### Inferences
- For a bandwidth-bound CPU the relevant cost of a head-based drafter is its bytes per draft token. A one-layer EAGLE-style drafter of a 3-4B target is on the order of one transformer block plus an LM head; for small targets the LM head dominates that (see section 5), which is exactly why VocabTrim/MicroSpec report "memory-bound" gains by shrinking the drafter head. A CPU implementation should apply drafter-head vocabulary trimming by default.
- Because these heads are tied to one specific checkpoint (and usually to full-precision hidden states), their acceptance rate under 4-bit target quantization is an open question; the quantization-compatibility study cited in section 1 suggests gains shrink for W4 targets.

### Gaps
- Training cost (GPU-hours, data) for Medusa-1, Hydra, Kangaroo and EAGLE-3 heads was not found in retrieved sources, so I cannot confirm whether any fits "minutes to hours on a laptop". Not confirmed for any of them.
- No CPU tok/s measurement for `draft-eagle3`, `draft-mtp` or the DFlash family in llama.cpp was retrieved, and I did not retrieve the primary papers for DFlash / DSpark / LiliCorr.

---

## 4. Contextual and activation sparsity on SwiGLU/SiLU models without fine-tuning

### Takeaway
On modern SwiGLU models, only magnitude-thresholding methods work without fine-tuning: CATS reaches about 50% MLP activation sparsity within 1-2% of baseline quality, and TEAL reaches 40-50% model-wide sparsity with reported decoding speed-ups up to 1.53x and 1.8x. Predictor-based contextual sparsity (Deja Vu, ShadowLLM, Apple's LLM-in-a-flash) and the 90%+ sparsity regimes depend on ReLU models or on ReLU-fication plus fine-tuning.

### Cited Findings
- TEAL **[NT]** (ICLR 2025): training-free magnitude-based activation sparsity applied to hidden states throughout the model (inputs of every weight matrix, not only the MLP intermediate); 40-50% model-wide sparsity with minimal degradation on Llama-2, Llama-3 and Mistral from 7B to 70B; wall-clock decoding speed-ups up to 1.53x at 40% and 1.8x at 50% sparsity; compatible with weight quantization. — [TEAL, arXiv 2408.14690](https://arxiv.org/abs/2408.14690)
- CATS **[NT]**: replaces the SwiGLU gate with a thresholded activation giving controllable sparsity; Mistral-7B and Llama-2 7B/13B stay within 1-2% of base downstream performance at 50% activation sparsity without fine-tuning (v4 abstract: about 99% of base performance); a custom GPU kernel gives about 15% lower token-generation latency. TEAL characterises CATS as about 25% model-wide sparsity because it only sparsifies part of the MLP. — [CATS, arXiv 2404.08763](https://arxiv.org/abs/2404.08763); [TEAL, arXiv 2408.14690](https://arxiv.org/abs/2408.14690)
- TEAL's framing: modern LLMs have moved away from ReLU feed-forward layers to SwiGLU variants, which do not produce exact zeros, and prior activation-sparsity approaches required extensive continued pre-training on up to hundreds of billions of tokens. — [TEAL, arXiv 2408.14690](https://arxiv.org/abs/2408.14690)
- Deja Vu **[AUX]**: predicts input-dependent sets of attention heads and MLP neurons on the fly with trained predictors; reduces OPT-175B latency by over 2x versus FasterTransformer and over 6x versus Hugging Face without compromising quality (GPU). The repository requires collecting activation data over C4 and training the sparsity predictors. OPT is a ReLU model. — [Deja Vu, arXiv 2310.17157](https://arxiv.org/pdf/2310.17157); [FMInference/DejaVu](https://github.com/FMInference/DejaVu)
- ShadowLLM **[AUX]**: a single predictor-based contextual sparsity scheme; over 15% better end-to-end accuracy than prior methods and up to 20% speed-up over Deja Vu. — [ShadowLLM, arXiv 2406.16635](https://arxiv.org/abs/2406.16635)
- Apple "LLM in a flash" **[AUX, on ReLU or ReLU-fied models]**: exploits more than 90% FFN sparsity in ReLU models; a small low-rank predictor guesses which intermediate neurons will be active (predicting the ReLU output rather than the FFN input); with windowing and row-column bundling only about 2% of the FFN layer is loaded from flash per query; runs models up to 2x larger than DRAM with speed-ups of 4-5x on CPU and 20-25x on GPU versus naive loading. The baseline is naive flash loading, not in-DRAM inference. — [LLM in a flash, arXiv 2312.11514](https://arxiv.org/html/2312.11514v3); [Apple ML Research](https://machinelearning.apple.com/research/efficient-large-language)
- "ReLU Strikes Back" **[FT]**: argues for ReLU activations and shows that inserting additional ReLU layers after normalisation can cut inference FLOPs up to threefold; this is relufication with fine-tuning. — [ReLU Strikes Back, arXiv 2310.04564](https://arxiv.org/pdf/2310.04564)
- A March 2026 paper proposes training-free SVD-based contextual sparsity predictors but targets ReGLU-based models, noting that replacing activations with ReLU variants plus fine-tuning recovers substantial sparsity. — [arXiv 2603.14110](https://arxiv.org/html/2603.14110v1)
- A 2025 system applies active-weight swapping between DRAM and flash on-device, building on the contextual-sparsity idea. — [Active-Weight Swapping, arXiv 2504.08378](https://arxiv.org/html/2504.08378v2)

### Inferences
- What the sparsity saves in bytes, by matrix, on a SwiGLU MLP (my analysis): sparsity in the gated intermediate activation lets the down-projection (W_down) skip the columns of zeroed neurons, a direct proportional cut in bytes read, provided W_down is stored column-contiguous per neuron. Saving the same neurons' rows in W_up requires knowing the gate before computing it; CATS does this by computing the gate projection first and only then reading the corresponding rows of W_up. So with 50% gate sparsity, roughly one of three MLP matrices is read in full and two at half, about a one-third cut in MLP bytes, which is consistent with TEAL's description of CATS as about 25% model-wide. TEAL's input-side sparsity applies to every matrix but needs column-wise access keyed on the input vector.
- Interaction with 4-bit block quantization is the practical obstacle on CPU: llama.cpp's K-quants pack weights in row-oriented blocks, so skipping columns selected by a sparse input vector does not skip contiguous bytes. Exploiting TEAL/CATS on a CPU engine requires a column-major (per-input-neuron) weight layout so that a zero activation skips a contiguous run of memory. TEAL says it is compatible with quantization, but I did not verify on what hardware or layout its 1.53x/1.8x was measured.
- A trained predictor (Deja Vu style) on SwiGLU without fine-tuning has no published support that I could find; the thresholding methods avoid the predictor entirely because the gate projection itself serves as an exact "predictor" at the cost of one full matrix read.

### Gaps
- Hardware for TEAL's wall-clock speed-ups (CPU or GPU) was not confirmed from the abstract; the exact perplexity/accuracy deltas at 40% and 50% were not retrieved.
- ProSparse, "Sparsing Law" and Q-Sparse: not retrieved in this session. My unverified recollection is that all three involve training the base model (ProSparse: progressive ReLU-fication with sparsity regularisation; Q-Sparse: top-K sparsification with straight-through training), which would make them **[FT]**; treat this as unconfirmed.
- No measurement of contextual/activation sparsity on a CPU with 4-bit quantized weights was found.
- No published training-free neuron predictor for SwiGLU models with quality numbers was found.

---

## 5. Structured approaches that cut bytes: layer dropping, low-rank factorisation, LM-head / vocabulary reduction

### Takeaway
For small models the output head is the single largest block of bytes read per token (21% of parameters in Llama-3.2-1B, 30% in Gemma-3-1B, 63% in Gemma-3-270M), and a training-free clustered head (FlashHead) cuts head latency 4.27x on a laptop CPU for a 1.17x whole-model gain with top-1 agreement of 0.97-1.00. Layer dropping without healing costs roughly 5-10% of benchmark performance for a 25% parameter cut, and SVD compression reports 1.5x on CPU at 40% compression but with perplexity cost I could not quantify.

### Cited Findings

LM head / vocabulary reduction
- FlashHead **[NT]** (March 2026): treats the output head as retrieval. Offline, token embeddings are clustered with balanced spherical k-means into equal-sized clusters (default 8,016); at inference the hidden state is scored against centroids, the top 512 clusters are probed, and logits are computed only for their tokens. Clustering took about 4 hours on one A40 GPU for Llama-3.2's vocabulary; no gradient training. — [FlashHead, arXiv 2603.14591](https://arxiv.org/html/2603.14591v1)
- Head share of parameters (from the paper's Table 9) and of BF16 latency (Table 4): Llama-3.2-1B 262M of 1.236B (about 21%) and about 25% of latency; Llama-3.2-3B 394M of 3.213B (about 12%), about 11%; Llama-3.1-8B 525M of 8.03B (about 7%); Qwen-3-1.7B 311M of 1.721B (about 18%), about 16%; Gemma-3-1B 302M of 1.0B (about 30%), about 25%; Gemma-3-270M 168M of 268M (about 63%), about 39%. The abstract says the head can be up to 60% of parameters and 50% of inference compute. (Percentages were computed from the tables by the fetch tool, not quoted from the paper.) — [FlashHead, arXiv 2603.14591](https://arxiv.org/html/2603.14591v1)
- FlashHead speed-ups on GPU (RTX 3500 Ada, batch 1): head-only 4.9x and full-model 1.2x (BF16) / 1.75x (INT4 body) for Llama-3.2-1B; 3.1x head, 1.1x / 1.3x for Llama-3.2-3B; 2.2x head, 1.1x (INT4) for Llama-3.1-8B; 2.7x head, 1.3x / 1.4x for Gemma-3-270M; 3.2x head, 1.2x / 1.4x for Gemma-3-1B. — [FlashHead, arXiv 2603.14591](https://arxiv.org/html/2603.14591v1)
- FlashHead on CPU (Intel Core i7-10870H, transformers + HQQ; model not named in the table): head latency 15.92 ms to 3.73 ms (4.27x); full-model latency 85.75 ms to 73.55 ms (1.17x). — [FlashHead, arXiv 2603.14591](https://arxiv.org/html/2603.14591v1)
- FlashHead quality: approximate, not exact. Top-1 containment versus the dense head 1.00 on Alpaca and MATH-Hard, 0.97 on XNLI; top-3 containment 1.00 on all three. Llama-3.2-1B matched baseline on all seven benchmarks at reported precision; the largest drop was Gemma-3-1B (IFEval 0.55 to 0.49, GSM8K 0.42 to 0.39). It does not provide a closed-form full-vocabulary distribution. — [FlashHead, arXiv 2603.14591](https://arxiv.org/html/2603.14591v1)
- Drafter-side head trimming (VocabTrim, MicroSpec) is covered in section 3; both are training-free and only affect the drafter, so exactness of the final output is preserved by verification. — [VocabTrim, arXiv 2506.22694](https://arxiv.org/abs/2506.22694); [MicroSpec, arXiv 2605.26444](https://arxiv.org/pdf/2605.26444)

Layer dropping
- ShortGPT **[NT]**: ranks layers by Block Influence (how much a layer changes the hidden state) and deletes the lowest; about 25% fewer parameters and computation while keeping about 90% (latest abstract) to 92% (another version) of performance; example: removing 10 of 40 layers of Llama-2-13B lowers MMLU from 55.0 to 52.2. — [ShortGPT, arXiv 2403.03853](https://arxiv.org/html/2403.03853v3)
- "The Unreasonable Ineffectiveness of the Deeper Layers" **[NT for pruning; optional small QLoRA heal]**: picks a contiguous block by angular distance between representations; question-answering accuracy (MMLU, BoolQ) is robust until a sharp transition at roughly 40-50% of layers removed for Llama-2-70B, but next-token loss degrades smoothly from the start, and the paper notes other measures are less robust than QA benchmarks. — [Gromov et al., arXiv 2403.17887](https://arxiv.org/html/2403.17887v2)

Low-rank
- SVD-LLM **[NT, calibration data only; optional LoRA update]**: truncation-aware SVD; at most 1.7x speed-up on GPU and 1.5x on CPU at 40% compression ratio. — [SVD-LLM, arXiv 2403.07378](https://arxiv.org/html/2403.07378v3)
- SVD-LLM V2: GPU speed-up 1.29x at 20%, 1.63x at 40%, 2.08x at 60%, 2.71x at 80% compression. — [SVD-LLM V2, arXiv 2503.12340](https://arxiv.org/html/2503.12340v1)

### Inferences
- The LM head is a first-order term for the small models an edge CPU actually runs. With tied input/output embeddings the input lookup touches one row, but the output projection reads the whole V x d matrix every token. Using FlashHead's own CPU table, the head is 15.92 / 85.75 = about 19% of per-token latency; replacing it gives 1.17x for free. For Gemma-3-270M-class models (head about 63% of parameters) the head is likely the dominant bandwidth cost, so the achievable gain is much larger than 1.17x. Derived from the cited tables.
- FlashHead reads 8,016 centroids plus 512 clusters. With equal-sized clusters over a roughly 128k vocabulary that is about 16 tokens per cluster, so about 8k + 8k = roughly 16k rows instead of 128k: about one-eighth of the head's bytes. This is my arithmetic from the stated defaults; it is consistent with the measured 4.27x head speed-up on CPU (not 8x, presumably due to gather overhead and non-contiguous access).
- An exact variant is possible in principle (the brief's "low-rank head with exact re-ranking"): use the cheap head to propose, and fall back to the full head only when the top-1 margin is small. I found no paper that measures this for LLM heads; with speculative decoding in the loop the approximate head can be used for drafting only and the full head for the (less frequent) verify pass, which keeps exactness. This is a design inference.
- Layer dropping is the one technique here that reduces bytes on every token unconditionally, but without healing it is a quality trade (about 5% relative MMLU loss at 25% of layers on Llama-2-13B, and smoothly worse next-token loss), and the evidence is on 13B-70B models; small 1-4B models have less redundancy to drop. The better use on CPU is as the drafter in a self-speculative scheme (section 2), where verification restores exactness.
- SVD factorisation after 4-bit quantization is unattractive for bandwidth: a 40% parameter cut at 16 bits is a smaller saving than going 16 to 4 bits, and the low-rank factors are less tolerant of aggressive quantization. No source measured SVD plus 4-bit on CPU; inference only.

### Gaps
- SVD-LLM perplexity at each compression ratio was not retrieved, so quality loss for the 1.5x CPU figure is unquantified here.
- Low-rank + sparse decompositions and cross-layer weight sharing applied post hoc to existing checkpoints: no 2024-2026 source with measured CPU speed and quality was found.
- Adaptive softmax and classical candidate pre-selection for LLM heads: nothing recent retrieved beyond FlashHead / VocabTrim / MicroSpec.
- FlashHead's CPU table does not name the model, and the result was produced with transformers + HQQ, not llama.cpp; no llama.cpp implementation was found.
- Layer-dropping results for 1-4B models without healing were not found.

---

## 6. Run-time mixed precision and same-model cascades at two precisions

### Takeaway
Published evidence exists for same-model, two-precision speculation, but none on a commodity CPU: SPEQ builds a 4-bit draft from a subset of the bits of the FP16 weights and reports 2.07x over FP16 with about 0.977 acceptance, but on a custom 28 nm accelerator; QSpec and Quasar switch precision between draft and verify with shared weights. I found no published per-token "read residual bit-planes only when uncertain" scheme measured on CPU.

### Cited Findings
- SPEQ **[NT]**: self-speculative decoding where the draft model is a 4-bit version of the target constructed from the target's own FP16/BF16 weight bits (bit-sharing format: 3-bit exponent, no mantissa, group size 128 with per-group scale), so there is no extra memory for a draft; draft and full model share one KV cache; drafting stops when the draft's top probability falls below 0.6 (max draft length 16). Mean acceptance 0.965-0.990 across Vicuna-7B, Llama-2-7B, Llama-3.1-8B, Llama-3.2-3B, Llama-2-13B. Speed-up 2.07x over FP16 autoregressive (2.00x to 2.18x per model). Measured on a custom reconfigurable accelerator (28 nm, 500 MHz), not a CPU or GPU. — [SPEQ, arXiv 2510.18525](https://arxiv.org/html/2510.18525v1)
- QSpec **[NT]**: drafts with low-precision joint activation-weight quantization and verifies with higher-precision weight-only quantization, sharing weights and KV cache between modes so switching is cheap and no separate draft model is needed. — [QSpec, arXiv 2410.11305](https://arxiv.org/pdf/2410.11305v3)
- Quasar **[NT]**: quantizes the verifier instead of the drafter: n-gram drafting plus a W8A8 (enhanced SmoothQuant) verification pass, argued to halve memory traffic versus BF16. Qwen3-8B: 1.28x overall versus vanilla (n-gram with BF16 verification: 1.18x), up to 1.64x on GSM8K; OpenPangu-7B: 1.13x. Ascend 910B2 NPU only. Output is identical to the W8A8 model, not to the BF16 target; reported benchmark deltas average about 3%. Its latency model is analytical (verification latency proportional to model bytes over bandwidth); bandwidth was not measured. — [Quasar, arXiv 2603.01399](https://arxiv.org/html/2603.01399v1)
- Cassandra **[NT]**: derives a draft from the target by pruning values and truncating mantissas, then verifies with full-precision data. — [Cassandra, arXiv 2605.26558](https://arxiv.org/pdf/2605.26558)
- With a 4-bit (W4A16) target, speculative decoding's extra computation partly offsets the memory benefit of quantization. — [Speculative Decoding Meets Quantization, arXiv 2505.22179](https://arxiv.org/html/2505.22179v1)

### Inferences
- The SPEQ result supports the bit-plane idea in principle: a low-bit view that is a strict subset of the stored bits gives about 97-98% draft acceptance. But its baseline is FP16. On an edge CPU the baseline is already about 4-5 bits per weight, so the analogous scheme would be a 2-bit draft nested inside a 4-bit target (reading half the bytes per draft token). No retrieved source measures acceptance for a 2-bit-inside-4-bit nesting; given that plain 2-bit post-training quantization is known to be far more damaging than 4-bit, acceptance would be much lower than 0.977. This is the crux and it is unmeasured.
- Byte accounting for a nested-precision cascade on CPU (my model): a cycle of k draft tokens at fraction f of the bytes plus one full verify costs (k*f + 1) full reads, plus the residual planes are read during verify. With f = 0.5 and k = 4 that is 3 reads; break-even needs more than 3 accepted tokens per cycle, i.e. per-token acceptance above roughly 0.9. So nested precision only pays if the low-precision view is both at most half the bytes and at least about 90% accurate at top-1.
- A token-adaptive variant without verification (add residual planes only when the low-precision logit margin is small) would not be exact and I found no published evidence for it on LLMs.
- For 16-bit targets the picture is different: Quasar's point that a cheaper verify pass helps as much as a cheaper draft is relevant, but llama.cpp users already run the "cheap verifier" (4-bit) as the model.

### Gaps
- No CPU measurement of any two-precision self-speculative scheme was found.
- No published scheme for 2-bit or 3-bit planes nested in a 4-bit GGUF-style quantization with acceptance rates was found.
- Matryoshka / nested quantization papers were not retrieved; whether nested low-bit models from such methods require training of the base model is unconfirmed here.
- QSpec's numeric speed-ups were not retrieved.

---

## 7. MoE models on CPU

### Takeaway
One controlled same-machine measurement shows an MoE running at the speed of its active parameters: Qwen3-(VL-)30B-A3B at Q4_K_M ran at 10.6 tok/s on a DDR4 i7-8700, next to a dense 3B at 11.8 tok/s and more than twice as fast as dense 7-8B models, while RAM must hold all 18.6 GB. This is the largest "fewer bytes per token" effect found, but it is a model-choice lever, not something applicable to an existing dense checkpoint.

### Cited Findings
- Same-machine CPU benchmark (Intel Core i7-8700, 6 threads, 64 GB DDR4-2400 dual-channel, `-ngl 0`, greedy, 256 tokens, all Q4_K_M): Qwen2.5-Coder-1.5B (986 MB) 22.4 tok/s; Qwen2.5-Coder-3B (1,930 MB) 11.8 tok/s; Qwen3-VL-30B-A3B-Instruct MoE (18,557 MB, about 3.3B active) 10.6 tok/s; Qwen2.5-Coder-7B (4,683 MB) 4.9 tok/s; Llama-3.1-8B (4,921 MB) 4.2 tok/s. On the author's 10-question exact-match set the MoE scored 8/10 versus 5/10 for the 7B and 1/10 for the 3B (a tiny, informal quality check). The "9.2x faster than a dense 30B" claim rests on a projected 1.16 tok/s, not a measurement. llama.cpp build not stated. Single-author blog; the intro calls the model Qwen3-30B-A3B while the setup names the VL variant. — [InventiveHQ: MoE on CPU benchmark](https://inventivehq.com/blog/moe-on-cpu-benchmark)
- Community reports (uncontrolled): Qwen3-30B-A3B at 12-15 tok/s on a Ryzen 9 7950X3D with 32 GB RAM at Q6_K. — [r/LocalLLaMA thread, Apr 2025](https://lr.eu.psf.lt/r/LocalLLaMA/comments/1kag4er/qwen330ba3b_runs_at_1215_tokenspersecond_on_cpu/ms7tp46/?context=3)
- Community reports for the later Qwen3.5-35B-A3B on CPU range from 5.56 tok/s at 8 threads to about 18.4 tok/s at Q4_K_M on a 64 GB DDR5 system (different machines; from a search summary, not individually verified). — [igllama showcase](https://bkataru.github.io/igllama/showcase/qwen35-35b/); [Ampere community benchmarks](https://community.amperecomputing.com/t/qwen3-5-35b-a3b-benchmarks-on-ampereone/3336)
- A hybrid CPU/GPU test on 8 GB VRAM reports the 35B-A3B MoE 2.4x faster than a dense 27B (3.57 tok/s). — [DEV Community post](https://dev.to/plasmon_imp/moe-beat-dense-27b-by-24x-on-8gb-vram-the-35b-a3b-benchmark-nobody-expected-24n)
- A forum post claims the ik_llama.cpp fork runs MoE inference about 1.9x faster than mainline llama.cpp (from a search summary; primary source not opened). — [NVIDIA developer forum thread](https://forums.developer.nvidia.com/t/mtp-llama-cpp-a-look-at-qwen3-6-27b/370298)

### Inferences
- Effective bandwidth check on the InventiveHQ data (my arithmetic): tok/s x file size for the dense models gives 22.4 x 0.986 = 22.1 GB/s, 11.8 x 1.93 = 22.8 GB/s, 4.9 x 4.68 = 22.9 GB/s, 4.2 x 4.92 = 20.7 GB/s. The near-constant product (about 21-23 GB/s) is direct support for the premise "tokens/s = bandwidth / bytes touched per token" on a dual-channel DDR4 desktop.
- Applying the same constant to the MoE: 22.5 / 10.6 = about 2.1 GB touched per token out of 18.6 GB, i.e. about 11% of the file. That matches the roughly 3.3B-of-30.5B active fraction, so llama.cpp's MoE path on this machine is already close to the bandwidth-ideal for that model; the remaining headroom is in the always-read parts (attention, router, LM head) rather than in expert selection.
- MoE is the only technique in these notes with a roughly 9x reduction in bytes per token relative to total parameters at no approximation, but it needs RAM for all experts, and expert access is scattered: each token touches a different 8-of-128-style subset, which defeats hardware prefetch across tokens and makes page-cache/mmap eviction costly on RAM-constrained edge devices. Inference only.
- MoE composes with the other levers: n-gram drafting and batched verification still apply, but a k-token verify pass touches the union of the experts selected by k tokens, so the "weights read once" advantage of batched verification is weaker for MoE than for dense models. Inference only; no measurement found.

### Gaps
- No rigorous same-hardware benchmark of an MoE against a dense model of equal measured quality on standard evaluations was found; the only controlled test uses a 10-question quality check.
- No CPU measurements were found for small MoEs (IBM Granite MoE 1B/3B, Phi-3.5-MoE) versus dense peers.
- The ik_llama.cpp 1.9x MoE claim was not verified against a primary benchmark.
- No measurement of MoE behaviour when total size exceeds RAM (expert paging from flash) on edge devices was retrieved, beyond the general DRAM-flash swapping work cited in section 4.

