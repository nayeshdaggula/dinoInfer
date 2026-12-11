# Current technical state of llama.cpp (and main competitors) for CPU inference on edge devices, 2025-2026

Research date: 2026-11-21. Every number below carries the date of its source. Items marked "(vendor)" are self-reported by an interested party. Anything I could not source this session is in a Gaps list, not in Cited Findings.

## Quantization formats: K-quants, legacy quants, i-quants, imatrix, and published quality numbers

### Takeaway
llama.cpp's formats are all block-wise post-training quantization with a diagonal (activation-energy) importance weighting; nothing is learned or cross-row corrected. Public quality tables exist almost only for 7-8B models (Mistral-7B, Llama-3-8B); I found no reliable single-protocol KL/PPL table for 1-4B models, which is exactly where the errors are largest.

### Cited Findings

K-quants (PR by ikawrakow, merged 2023-06-05):
- "Type-0" blocks store w = d*q; "type-1" blocks add a block minimum, w = d*q + m. — [llama.cpp PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684)
- Super-block layouts and nominal bits per weight: Q2_K = 16 blocks x 16 weights, 4-bit scales and mins, 2.5625 bpw; Q3_K = 16x16, 6-bit scales, 3.4375 bpw; Q4_K = 8 blocks x 32 weights, 6-bit scales and mins, 4.5 bpw; Q5_K same layout, 5.5 bpw; Q6_K = 16x16, 8-bit scales, 6.5625 bpw. — [PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684)
- Q8_K is an 8-bit type with block size 256 that is "only used for intermediate results" (i.e. not a storage format). — [PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684)
- The _S/_M/_L suffixes are per-tensor mixes, not different codecs: Q4_K_S = Q4_K everywhere; Q4_K_M = Q6_K for half of attention.wv and feed_forward.w2, Q4_K elsewhere; Q5_K_M the same pattern over Q5_K; Q3_K_M = Q4_K for attention.wv/wo and feed_forward.w2, Q3_K elsewhere; Q3_K_L uses Q5_K for those tensors. — [PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684)
- The PR text says output.weight is 6-bit in all variants while a later commit message says Q5_K; the two disagree. — [PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684)
- Original 2023 wikitext perplexity (LLaMA-v1): 7B F16 5.9066, Q4_K_S 6.0215, Q4_K_M 5.9601, Q5_K_M 5.9208, Q6_K 5.9110, Q3_K_M 6.1503, Q2_K 6.7764; 13B F16 5.2543, Q4_K_M 5.3002. — [PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684)

i-quants (IQ2_XXS PR opened 2024-01-04, merged 2024-01-08):
- IQ2_XXS is 2.0625 bpw: super-blocks of 256 weights with one fp16 scale (0.0625 bpw); each block of 32 weights is 64 bits; each group of 8 weights uses 8 bits for a codebook index plus 7 sign bits; the 4 spare bits per block hold a 4-bit block scale. — [llama.cpp PR #4773](https://github.com/ggml-org/llama.cpp/pull/4773)
- Signs: each group of 8 is forced to an even number of negatives so only 7 bits are stored; the quantizer flips the least important weight's sign when needed. — [PR #4773](https://github.com/ggml-org/llama.cpp/pull/4773)
- Magnitudes: E8-lattice points with three magnitude levels (6561 grid points, 3281 after the even-sum constraint), of which only 256 are kept for the 8-bit index, chosen empirically by frequency over several models. The author states this differs from the QuIP# codebook. — [PR #4773](https://github.com/ggml-org/llama.cpp/pull/4773)
- Reported IQ2_XXS perplexity at context 4096: Mistral-7B 6.446 (1.855 GiB), LLaMA-v2-7B 7.067, LLaMA-v2-13B 5.728, LLaMA-v2-70B 4.079. — [PR #4773](https://github.com/ggml-org/llama.cpp/pull/4773)
- At introduction, CPU TG-128 on a Ryzen 5975WX for 7B was 24.3 t/s IQ2_XXS vs 15.4 t/s Q4_0 (smaller model, memory-bound decode), while on Metal (M2 Max) it was slower, 54 vs 63.5 t/s. An early NEON version was called "strangely slow (112 ms/token)". — [PR #4773](https://github.com/ggml-org/llama.cpp/pull/4773)

Importance matrix (PR merged 2024-01-12):
- The imatrix is the diagonal of the activation second moment, roughly E[a_i^2] per input column of each tensor, gathered by running calibration text through the model; no gradients. It is used as the weight in a weighted-RMSE minimisation during quantization. — [llama.cpp PR #4861](https://github.com/ggml-org/llama.cpp/pull/4861)
- Off-diagonal terms are deliberately dropped; a commenter notes GPTQ uses the full a*a^T matrix, and the author says dropping them is the point. — [PR #4861](https://github.com/ggml-org/llama.cpp/pull/4861)
- Typical calibration is about 50k tokens (roughly 10 minutes for 7B on a 32-core CPU); output.weight is excluded by default because the matrix worked poorly for it; chat-template tokens are not handled specially. — [PR #4861](https://github.com/ggml-org/llama.cpp/pull/4861)
- Follow-ups extended imatrix to all k-quants (#4930) and legacy Q4_0/Q4_1/Q5_0/Q5_1 (#4969). — [PR #4861](https://github.com/ggml-org/llama.cpp/pull/4861)

Bits per weight as actually shipped (current README, Llama-3.1-8B):
- IQ1_S 2.00, IQ1_M 2.15, IQ2_XXS 2.38, IQ2_XS 2.59, IQ2_S 2.74, IQ2_M 2.93, Q2_K 3.16, IQ3_XXS 3.25, IQ3_XS 3.50, Q3_K_S 3.64, IQ3_S 3.66, IQ3_M 3.76, Q3_K_M 4.00, Q3_K_L 4.30, IQ4_XS 4.46, Q4_K_S 4.67, IQ4_NL 4.68, Q4_K_M 4.89, Q5_K_S 5.57, Q5_K_M 5.70, Q6_K 6.56, Q8_0 8.50, F16 16.00. — [llama.cpp tools/quantize/README.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/quantize/README.md)
- That README's speed columns (e.g. Q4_K_M 821.81 t/s prompt, 71.93 t/s generation) do not state the hardware. — [quantize README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/quantize/README.md)
- Quantize options: `--imatrix`, `--include-weights` / `--exclude-weights`, `--pure` (disable mixes), `--output-tensor-type`, `--token-embedding-type`, regex `--tensor-type`, `--prune-layers`. — [quantize README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/quantize/README.md)

KL-divergence table, Mistral-7B, imatrix from wiki.train 200x512 tokens, measured on wiki.test (last updated 2024-02-27; columns: bpw / median KLD / q99 KLD / top-token mismatch rate):
- IQ1_S 1.78 / 0.5495 / 5.5174 / 0.3840
- IQ2_XXS 2.20 / 0.1751 / 2.4983 / 0.2313
- IQ2_M 2.76 / 0.0702 / 1.0935 / 0.1557
- Q2_K 3.00 / 0.0588 / 1.0337 / 0.1492
- IQ3_XXS 3.21 / 0.0330 / 0.5492 / 0.1137
- IQ3_S 3.52 / 0.0205 / 0.3018 / 0.0895
- Q3_K_M 3.89 / 0.0171 / 0.2546 / 0.0839
- IQ4_XS 4.32 / 0.0088 / 0.1082 / 0.0606
- Q4_K_S 4.57 / 0.0083 / 0.1012 / 0.0600
- Q4_K_M 4.83 / 0.0075 / 0.0885 / 0.0576
- Q5_K_M 5.67 / 0.0043 / 0.0368 / 0.0444
- Q6_K 6.57 / 0.0032 / 0.0222 / 0.0394
— [Artefact2 gist](https://gist.github.com/Artefact2/b5f810600771265fc1e39442288e8ec9)

Small-model data (the only 1-2B numbers I found; from a search-result summary of the paper's appendix, not verified against the table itself):
- On Qwen3-1.7B, Q4_K_M reportedly loses about 4.8% perplexity vs BF16 at about 5.15 bpw, and IQ4_XS about 8.9% at about 4.73 bpw; on OLMoE-1B-7B, Q4_K_M loses 2.2% at 4.87 bpw and IQ4_XS 2.7% at 4.34 bpw (Nov 2026). — [arXiv 2611.00486](https://arxiv.org/html/2611.00486v1)
- The same paper states Q4_K_M (about 5 bpw) is more accurate than its own 4.26-bit integer-exact formats under llama.cpp's perplexity protocol, and that its 16-wide-block format beats Q4_0. — [arXiv 2611.00486](https://arxiv.org/html/2611.00486v1)

Measurement tooling:
- llama.cpp's perplexity tool computes KLD by first saving FP16 logits (`--kl-divergence-base`, about 11 GiB for LLaMA-2 on Wikitext-2) then scoring the quantized model (`--kl-divergence`); the README warns llama.cpp perplexities are not comparable with other projects' numbers. — [llama.cpp tools/perplexity/README.md (Debian mirror)](https://sources.debian.org/src/llama.cpp/7965%2Bdfsg-1/tools/perplexity/README.md)

### Inferences
- Effective bpw rises sharply on small models: "Q4_K_M" is 4.83-4.89 bpw on 7-8B but a reported ~5.15 bpw on Qwen3-1.7B, because the embedding/output tensors and the Q6_K-upgraded tensors are a larger share. A fair comparison against llama.cpp on 1-4B models must use measured file bpw, not the nominal "4-bit" label.
- Relative degradation is roughly 2x worse on a 1.7B model than on 7-8B at the same format (4.8% PPL loss vs under 1% ln-PPL on Mistral-7B), so the quality headroom for a better quantizer is largest precisely in the edge size class.
- The imatrix is a diagonal-Hessian proxy with no error feedback between weights, so methods that use the full Hessian or learned rounding (GPTQ-style, QAT) are a legitimate axis on which to beat it. The LiteRT-LM QAT result below is consistent with this but confounded.
- The Mistral-7B table shows the i-quants sit on a slightly better rate-distortion curve than K-quants below about 4 bpw (IQ3_S at 3.52 bpw beats Q3_K_S at 3.50 bpw: 0.0205 vs 0.0304 median KLD) and are roughly on the same curve at 4+ bpw.

### Gaps
- No authoritative, single-protocol KLD/PPL table for 1-4B models (Llama-3.2-1B/3B, Qwen 0.5-3B, Gemma 1-4B, Phi mini) across all llama.cpp formats was found. The Qwen3-1.7B figures above come from a search summary of an appendix I could not read directly.
- Exact structure of IQ3_*, IQ4_NL/IQ4_XS (non-linear 4-bit levels), IQ1_S/IQ1_M and the legacy Q4_0/Q4_1/Q5_0/Q8_0 block layout (commonly described as blocks of 32 weights with one fp16 scale, hence 4.5/5.0/5.5/8.5 bpw) was not re-verified against a primary source this session; the 8.50 bpw for Q8_0 in the README is consistent with that description.
- Ternary types TQ1_0/TQ2_0 exist (referenced by the bitnet.cpp paper) but are not in the quantize README table; their layout was not checked.
- No source found that quantifies imatrix overfitting to the calibration set.

## CPU kernels: ARM and x86 paths, tinyBLAS, activation quantization, BLAS/Accelerate

### Takeaway
Mainline's fast paths are narrow: tinyBLAS covers F32/F16 and Q4_0/Q8_0 on x86, and the Arm/KleidiAI path covers Q4_0/Q8_0/F16 weights only. The most-downloaded formats (Q4_K_M and the i-quants) run through slower generic per-row dot-product kernels, which is why ik_llama.cpp shows 2.5-7x prompt-processing gains on the same hardware.

### Cited Findings

tinyBLAS / llamafile sgemm (merged 2024-04-16):
- PR "Improve cpu prompt eval speed" upstreamed llamafile's matmul kernels; it targets prompt and image evaluation, not token generation. — [llama.cpp PR #6414](https://github.com/ggml-org/llama.cpp/pull/6414)
- Author's estimate: Q4_0/Q8_0 about 40% faster and F16/F32 about 2x faster prompt processing; F16 on an i9-14900K went from 13 to 52 tok/s on a 215-token Mistral-7B prompt. — [PR #6414](https://github.com/ggml-org/llama.cpp/pull/6414)
- Independent check (Ryzen 5950X, pp512): Q4_0 24.60 to 32.34 t/s (1.31x), F16 27.70 to 42.74 t/s (1.54x), token generation essentially unchanged. — [PR #6414](https://github.com/ggml-org/llama.cpp/pull/6414)
- Per a commenter, the Q4_0/Q8_0 kernels initially covered only AVX2 and AVX512. ggerganov measured no gain for batch sizes below 8. — [PR #6414](https://github.com/ggml-org/llama.cpp/pull/6414)
- Apple Accelerate: ggerganov noted Accelerate's CBLAS remains more efficient for large batches because it uses Apple's AMX coprocessor, and the tinyBLAS path was disabled by default on Apple silicon with matmul-int8. — [PR #6414](https://github.com/ggml-org/llama.cpp/pull/6414)
- The PR also changed default thread counting to exclude Intel efficiency cores on Alder Lake, on Linux only. — [PR #6414](https://github.com/ggml-org/llama.cpp/pull/6414)

Arm / KleidiAI / SME2:
- KleidiAI is a `ggml-cpu` trait enabled with build option `GGML_CPU_KLEIDIAI`; it accelerates `GGML_OP_MUL_MAT` with F32 activations against Q4_0, Q8_0 and F16 weights, producing F32. — [Arm Learning Path: KleidiAI integration](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/kleidiai_integration/)
- Kernel selection priority is SME2, then I8MM, then DotProd. — [Arm Learning Path: KleidiAI integration](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/kleidiai_integration/)
- Weights are repacked once at load (e.g. `kai_run_rhs_pack_nxk_qsi4c32ps1s0scalef16_qsu4c32s16s0_neon` for Q4_0). Activations are dynamically quantized to signed 8-bit and packed on every forward pass (`kai_run_lhs_quant_pack_qsi8d32p_f32_neon`). — [Arm Learning Path: KleidiAI integration](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/kleidiai_integration/)
- Prefill uses an SME2 outer-product GEMM kernel (`..._sme2_mopa`, 512-bit streaming vector length shown); decode uses a GEMV kernel (`..._sme2_sdot`). — [Arm Learning Path: KleidiAI integration](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/kleidiai_integration/)
- SME can be toggled at runtime with `GGML_KLEIDIAI_SME=1/0`; SME2 builds need GCC 14.2+; the guide uses llama.cpp tag b7610. — [Arm Learning Path: build](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/build_llama_cpp/), [Arm Learning Path: measure](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/run_llm/)
- Vivo X300, 128-token prefill (vendor; quant and versions not stated, undated): llama.cpp Llama-3.2-1B 148 t/s without SME2 and 173 with (1 thread), 124 and 191 (2 threads); MNN on the same phone and model 196 and 339 (1 thread), 275 and 396 (2 threads). MNN decode 27.2 t/s at 1 thread without SME2. — [Arm Learning Path: voice assistant performance](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/voice-assistant/7-performance/)

Activation quantization in the quantized matmul:
- K-quant matmuls use Q8_K (8-bit, block size 256) as the intermediate type for the other operand; the AVX2 implementation restricts Q8_K to -127..127. — [PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684), [PR #4773](https://github.com/ggml-org/llama.cpp/pull/4773)
- A Nov 2026 paper states llama.cpp-style kernels multiply integer-valued weight codes against INT8 activations and apply each block's scale to that block's partial sum. — [arXiv 2611.00486](https://arxiv.org/html/2611.00486v1)

How far mainline is from a tuned CPU implementation (ik_llama.cpp vs llama.cpp build 4384, 2024-12-24, Llama-3.1-8B, author-reported):
- Ryzen 7950X (AVX2/Zen4), PP-512 at 16 threads, llama.cpp vs ik: Q4_0 153.5 vs 273.5 t/s (1.78x); Q4_K_S 108.4 vs 269.6 (2.49x); Q5_K_S 75.5 vs 254.7 (3.37x); Q6_K 82.6 vs 259.2 (3.14x); IQ4_XS 74.4 vs 269.9 (3.63x); IQ3_S 30.2 vs 156.5 (5.18x); BF16 78.6 vs 256.9 (3.27x). — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- Same CPU, TG-128 at 2 threads: Q4_0 11.23 vs 12.92 (1.15x); Q4_K_S 9.57 vs 13.48 (1.41x); IQ4_XS 8.15 vs 13.58 (1.67x); Q8_0 4.95 vs 7.63 (1.54x). — [discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- M2 Max (NEON), PP-512 at 8 threads: Q4_0 114.6 vs 122.5 (1.07x); Q4_K_S 43.3 vs 126.5 (2.92x); Q6_K 26.7 vs 106.2 (3.97x); IQ4_XS 37.9 vs 134.0 (3.54x); IQ3_S 11.5 vs 80.9 (7.04x); F16 29.0 vs 91.2 (3.15x). TG: Q4_0 23.89 vs 23.43 (0.98x); Q4_K_S 17.55 vs 22.49 (1.28x); IQ4_XS 16.03 vs 23.36 (1.46x). — [discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- The author's reading: on ARM only mainline's Q4_0 (repacked to a 4-row interleaved layout) is competitive; the largest gaps are the i-quants. ik_llama.cpp's own peak with its row-interleaved `Q8_K_R8` type was 370 t/s (Zen4) and 171 t/s (M2 Max) PP-512. — [discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- Earlier (July 2024) the fork's wiki put the gain at 1.75-4x for quantized types and noted i-quants gain most "due to the higher quant unpacking cost". — [ik_llama.cpp wiki, July 2024](https://github.com/ikawrakow/ik_llama.cpp/wiki)

### Inferences
- Mainline llama.cpp is not the CPU performance frontier even within the GGUF ecosystem. The honest baseline for "beating llama.cpp on CPU" should include ik_llama.cpp, since it shows what the same formats achieve with row-interleaved repacking and proper GEMM kernels: about 2.5-3.5x on K-quant prefill and 1.3-1.7x on decode.
- Decode gains (1.0-1.7x) are much smaller than prefill gains (2-7x), consistent with decode being memory-bandwidth-bound and prefill compute-bound (see roofline data below). A new engine's kernel work will show mostly in prefill; decode wins must come from reading fewer bytes per token.
- Format choice and kernel coverage are coupled in mainline: the best-quality formats (K/i-quants with imatrix) have the worst kernels, and the best kernels (KleidiAI, tinyBLAS) only serve Q4_0/Q8_0, the lowest-quality formats per bit. An engine with one good format and one good kernel avoids that trade.
- All integer paths quantize activations dynamically to 8-bit per forward pass (Q8_K for K-quants, qsi8d32p in KleidiAI). That is a per-token cost and a small accuracy cost that static or wider activation handling could avoid.

### Gaps
- Whether mainline has since closed the ik_llama.cpp gap is unknown: the comparison is against a December 2024 build and is self-reported by the fork's author. No independent 2026 CPU-only rerun was found.
- I could not confirm from a primary source this session: SVE kernel coverage in ggml-cpu, AVX-VNNI / AVX512-VNNI usage, whether tinyBLAS now has NEON Q4_0/Q8_0 paths, and the runtime repacking ("Q4_0 4x4/4x8 interleave") PRs by name. Treat any statement about these as unverified.
- Exact conditions under which a CPU build calls Accelerate/OpenBLAS (batch-size threshold, which tensor types) were not verified; the only sourced fact is that Accelerate was faster than tinyBLAS at batch 512 on Apple silicon as of April 2024.
- The KleidiAI page gives no tokens/s for llama.cpp itself and no detail on how SME (a shared resource on many cores) is threaded.

## Decoding-speed features: speculative decoding, lookup decoding, KV cache, mmap, threading

### Takeaway
llama.cpp now has a large speculative-decoding menu (draft model, EAGLE-3, block-diffusion drafts, several n-gram modes), but the docs publish no speedups and all gains are workload-dependent. Threading remains manual: decode on a Raspberry Pi 5 peaks at 2 threads and gets 19% slower at 4, and the default thread count is not workload-aware.

### Cited Findings

Speculative decoding (current docs):
- `--spec-type` modes include `draft`/`draft-simple` (separate small model via `-md`), `draft-eagle3` (one-layer draft on target hidden states), `draft-dflash` / `draft-dflash2` / `draft-dspark` / `draft-lilicorr` (block-diffusion style drafts), `draft-mtp`, and draftless `ngram-cache`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v` (experimental), `ngram-mod` (about 16 MB rolling hash shared across server slots). Default is `none`; `--spec-default` enables `ngram-mod`. — [llama.cpp docs/speculative.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md)
- The docs claim "substantial speedups" when drafts are accepted but give no numbers; n-gram modes only help when earlier text repeats (code rewriting, iterating on a text block, reasoning restating itself). — [docs/speculative.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md)
- EAGLE-3/DFlash/DSpark/LiliCorr drafts are trained per target model and must be converted with `--target-model-dir`; DSpark currently supports only Qwen3 backbones. — [docs/speculative.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md)
- A bug report found llama-server drafting fewer tokens and performing worse than the standalone `llama-speculative-simple` on repeated content. — [llama.cpp issue #12968](https://github.com/ggml-org/llama.cpp/issues/12968)

KV cache:
- `--cache-type-k` / `--cache-type-v` quantize the KV cache; a mixed q8_0-K with q4_0-V configuration fails with an error indicating quantized V cache needs flash attention, while q4_0/q4_0 and f16/f16 load with flash attention on. — [llama.cpp issue #21450](https://github.com/ggml-org/llama.cpp/issues/21450)
- With flash attention plus quantized KV, a build without the all-quants option can silently fall back to slow CPU attention. — [llama.cpp issue #24485](https://github.com/ggml-org/llama.cpp/issues/24485)
- Community measurement: symmetric q8_0 KV changed perplexity by under about 0.1% on most models; q4_0 on both showed real degradation. — [dev.to, kenimo49](https://dev.to/kenimo49/kv-cache-quantization-i-stretched-qwen-35bs-context-8x-on-12gb-vram-2o8j)

Threading, memory bandwidth and scaling:
- Raspberry Pi 5 (2 GB), llama.cpp commit 836d571, GCC 12.2, small Qwen2.5 Q4_0 model (403 MiB file), 5 runs: prefill pp512 = 93.5 / 173.7 / 233.2 / 289.9 t/s at 1/2/3/4 threads (3.10x at 4 threads); decode tg128 = 32.4 / 33.8 / 29.4 / 27.3 t/s. Decode knee is 2 threads; 4 threads is 19.4% slower than the peak. — [Arm Learning Path: thread sweep](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/)
- Arm's roofline model: expected decode t/s = fitted memory bandwidth / bytes read per token; fitted Pi 5 bandwidth 11.82 GB/s, so a model reading 2 GB per token decodes at about 6 t/s. A model 2.68x smaller decoded 2.75x faster. — [Arm Learning Path: thread sweep](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/)
- The same guide: "Always set `-t` explicitly. The default isn't chosen for your workload"; a growing KV cache adds reads and slows decode further. — [Arm Learning Path: thread sweep](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/)
- A sibling page of the same learning path is reported as giving 13.8 GB/s sustained bandwidth for the Pi 5, which conflicts with the 11.82 GB/s fitted value. — [Arm Learning Path: how decode uses memory](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/how-decode-uses-memory/)
- If `-t` is not given, llama.cpp defaults to the number of CPU cores. — [Arm Learning Path: multithread analysis](https://learn.arm.com/learning-paths/servers-and-cloud-computing/llama_cpp_streamline/6_multithread_analyze/)
- Hybrid Intel: a long-running discussion reports about 3x better performance using P-cores only on 12th-gen Intel; users attribute the slowdown to spin-waiting threads and P-cores waiting on E-cores. — [llama.cpp discussion #572](https://github.com/ggerganov/llama.cpp/discussions/572)
- On an iPhone 15 Pro, a CPU-only 2-thread F16 configuration reached 17 t/s on a 1B model, and adding threads beyond a threshold gave diminishing returns or degradation (May 2025). — [arXiv 2505.06461](https://arxiv.org/pdf/2505.06461v1)
- Manual affinity exists (`-C` / `--cpu-mask`, `--cpu-strict`), e.g. `-t 2 -C 0x3`. — [Arm Learning Path: multithread analysis](https://learn.arm.com/learning-paths/servers-and-cloud-computing/llama_cpp_streamline/6_multithread_analyze/)

### Inferences
- Decode on edge CPUs is bandwidth-bound at very low thread counts (2 on a Pi 5). The lever for decode speed is bytes read per token: lower bpw, avoiding re-reading weights, and keeping the KV cache small. More threads or wider SIMD do not help and can hurt.
- Prefill and decode have different optimal thread counts on the same device (4 vs 2 on a Pi 5) and llama.cpp uses one user-supplied `-t` (with a separate batch-thread flag available). An engine that auto-selects threads per phase would beat default-configured llama.cpp on decode by roughly 20% on a Pi 5 with no kernel work at all. This is a configuration win, not an algorithmic one, and should be reported as such.
- Speculative decoding on a bandwidth-bound CPU is plausible in principle (verification batches several tokens per weight pass) but the draft model competes for the same memory bandwidth; no CPU-edge measurement was found either way.

### Gaps
- No published speedup numbers for any speculative mode on CPU-only edge hardware (Pi 5, phone, laptop) were found.
- mmap/mlock behaviour (mmap default, page-cache eviction under memory pressure on phones, `--mlock`, `--no-mmap`) was not sourced this session.
- Whether llama.cpp now auto-detects P/E or big.LITTLE topology on Windows, macOS and Android (the 2024 change was Linux/Alder Lake only) is unverified.
- No source for prompt-cache / slot-save behaviour or context-shift costs on CPU.

## Known weaknesses and open issues

### Takeaway
The documented weak points are: slow kernels for K-quants and i-quants relative to what the same hardware can do, no autotuning of threads or affinity, decode pinned to the memory-bandwidth roofline, a diagonal-only PTQ quantizer, and fast-path fragmentation across formats and ISAs.

### Cited Findings
- Kernel gap on the popular formats: a tuned fork is 2.5-3.6x faster on Q4_K_S/IQ4_XS prefill on Zen4 and 2.9-3.5x on M2 Max, and up to 7x on IQ3_S (Dec 2024, fork author's numbers). — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- i-quants are the slowest mainline CPU formats in absolute terms: IQ3_S prefill is 30.2 t/s vs Q4_0 153.5 t/s on a 7950X, and 11.5 vs 114.6 t/s on an M2 Max. — [discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- Fast-path coverage is format-specific: tinyBLAS helps F16/F32 and Q4_0/Q8_0 prefill only and gives nothing below batch size 8; KleidiAI covers Q4_0/Q8_0/F16 only. — [PR #6414](https://github.com/ggml-org/llama.cpp/pull/6414), [Arm KleidiAI integration](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/kleidiai_integration/)
- Thread scaling: decode degrades past 2 threads on a Pi 5, and the default thread count is all cores. — [Arm thread sweep](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/), [Arm multithread analysis](https://learn.arm.com/learning-paths/servers-and-cloud-computing/llama_cpp_streamline/6_multithread_analyze/)
- Hybrid-core handling relies on manual masks; mixing E-cores in has been reported as up to 3x slower. — [llama.cpp discussion #572](https://github.com/ggerganov/llama.cpp/discussions/572)
- Memory-bandwidth limit also shows on servers: a mainline discussion is devoted to token-generation bottlenecks on dual Epyc Genoa/Turin. — [llama.cpp discussion #11733](https://github.com/ggml-org/llama.cpp/discussions/11733)
- Quantizer limits: imatrix ignores off-diagonal Hessian terms, excludes output.weight, and does not treat chat-template tokens specially. — [PR #4861](https://github.com/ggml-org/llama.cpp/pull/4861)
- Ternary-model fidelity: Microsoft reports llama.cpp's TQ1_0/TQ2_0 matched FP32 output exactly on only 1.4% of 1,000 prompts versus 100% for bitnet.cpp kernels (700M model, Oct 2024, vendor). — [arXiv 2410.16144v2](https://arxiv.org/html/2410.16144v2)
- Memory overhead: in Google's Pi 5 test llama.cpp Q4_0 used 4406 MB peak for Gemma 4 E2B versus 1432 MB for LiteRT-LM (vendor, 2026). — [Raspberry Pi news: LiteRT and Gemma](https://raspberrypi.com/news/mastering-edge-ai-on-raspberry-pi-with-litert-and-gemma)
- SME2 gains in llama.cpp are smaller than in MNN on the same phone (16.9% vs 73.0% single-thread prefill uplift on Llama-3.2-1B), and llama.cpp's 2-thread prefill without SME2 was slower than 1-thread (124 vs 148 t/s). — [Arm voice assistant performance](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/voice-assistant/7-performance/)

### Inferences
- The clearest beatable target is prefill on K-quant/i-quant models: mainline leaves a 2.5-7x factor on the table that a fork already demonstrates, so a new engine claiming "Nx faster prefill than llama.cpp" on Q4_K_M is reproducing a known gap, not discovering a new one. The honest claim needs ik_llama.cpp as a second baseline.
- Decode cannot be beaten by more than tens of percent with the same bytes per token; anything larger must come from a smaller effective model (lower bpw at equal quality, sparsity, or not reading all weights).
- llama.cpp's strengths that a from-scratch engine will not match quickly: breadth of model architectures and formats, GGUF ecosystem, every ISA from plain AVX to SME2, and extensive speculative-decoding options. A fair comparison should be scoped to named models and devices.

### Gaps
- No primary source found for an explicit maintainers' statement on lack of autotuning; it is inferred from the "always set -t explicitly" guidance and manual mask flags.
- No 2026 independent benchmark of mainline prompt processing with and without BLAS on Linux/Android ARM.
- A third-party "CPU-fast inference bake-off" site (deemwar-products.github.io/llama-cpu-benchmarks) appeared in search results but was not read; its claims are unverified.

## Competitors for CPU edge inference (brief)

### Takeaway
Published head-to-heads against llama.cpp on CPU are sparse, vendor-run, and usually confound runtime with quantization method. The best-documented CPU wins over llama.cpp are bitnet.cpp on ternary models (1.4-6.2x), LiteRT-LM with QAT on a Pi 5 (about 2.3x decode, 4x prefill), MNN on an SME2 phone (about 2x prefill), and ONNX Runtime GenAI on Phi-3 (1.03-1.39x).

### Cited Findings

Microsoft bitnet.cpp:
- Kernels: I2_S stores 2 bits per weight and runs a standard GEMV; TL1 packs 2 ternary weights into a 4-bit index with an int16 lookup table of precomputed activation combinations; TL2 packs 3 weights into 5 bits (about 1.67 bpw). — [arXiv 2410.16144v2](https://arxiv.org/html/2410.16144v2)
- Versus llama.cpp (Oct 2024, vendor; llama.cpp baseline described as fp16 in a figure caption; models are untrained "dummy" configurations): Apple M2 Ultra 1.37x (125M) to 5.07x (70B), e.g. 3.8B 28.31 vs 84.77 t/s; Intel i7-13700H 2.37x to 6.17x, e.g. 1B 22.31 vs 86.50 t/s and 3.8B 5.85 vs 30.51 t/s; at 2 threads on Intel up to 6.46x. — [arXiv 2410.16144v2](https://arxiv.org/html/2410.16144v2)
- Raspberry Pi 5 running BitNet-b1.58-2B-4T via bitnet.cpp: 6.43 t/s decode, 5.57 t/s prompt eval (single run, hobbyist guide). — [Adafruit: local LLMs on Raspberry Pi](https://learn.adafruit.com/local-llms-on-raspberry-pi/bitnet)

LiteRT-LM / MediaPipe (Google):
- Gemma 4 E2B on Raspberry Pi 5 8 GB, 4 threads, 1024-token prefill / 256 decode (vendor, 2026): LiteRT-LM with QAT weights 9 t/s decode, 99 t/s prefill, 1432 MB peak; llama.cpp Q4_0 4 t/s decode, 24 t/s prefill, 4406 MB peak. — [Raspberry Pi news](https://raspberrypi.com/news/mastering-edge-ai-on-raspberry-pi-with-litert-and-gemma), [Google Developers Blog](https://developers.googleblog.com/en/mastering-edge-ai-on-raspberry-pi-with-litert-and-gemma/)
- A reviewer notes this is not apples-to-apples: QAT weights on one side, post-hoc Q4_0 on the other. — [raspberry.tips hands-on](https://raspberry.tips/en/kuenstliche-intelligenz/gemma-raspberry-pi-5-litert)

ExecuTorch (XNNPACK + KleidiAI):
- Quantized Llama 3.2 1B: over 350 t/s prefill and over 40 t/s decode on a Samsung S24+ (Arm, vendor); 50.2 t/s decode and 260 t/s prefill on a OnePlus 12 (PyTorch, vendor). KleidiAI integration made prefill 20% faster. — [Arm blog: Llama quantized models with ExecuTorch and KleidiAI](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/llm-inference-llama-quantized-models-executorch-kleidiai), [PyTorch blog: ExecuTorch beta](https://pytorch.org/blog/executorch-beta/)
- Llama-3 8B with groupwise 4-bit (group size 128): 10.91 t/s decode on a Galaxy S24. — [ExecuTorch llama example README (AOSP mirror)](https://android.googlesource.com/platform/external/executorch/+/HEAD/examples/models/llama)

MNN (Alibaba), included because it is the only same-device phone comparison found:
- Vivo X300, Llama-3.2-1B, 128-token prefill: MNN 196 t/s (1 thread, no SME2) and 339 t/s (SME2) vs llama.cpp 148 and 173 t/s (vendor, undated, quant unstated). — [Arm voice assistant performance](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/voice-assistant/7-performance/)

ONNX Runtime GenAI:
- Phi-3-mini-4k INT4 on CPU vs llama.cpp at prompt lengths 16 / 64 / 256 / 1024: 14.97 / 14.47 / 13.32 / 10.14 vs 13.57 / 10.39 / 10.31 / 9.83, i.e. 1.10x / 1.39x / 1.29x / 1.03x (vendor, 2024; hardware, llama.cpp quant and thread count not stated in what I retrieved). — [Microsoft Phi-3-mini-4k-instruct-onnx model card](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-onnx)
- For Phi-2, Microsoft claimed INT4 ORT was 3.9x faster than llama.cpp on average (vendor, early 2024). — [ONNX Runtime blog: accelerating Phi-2](https://onnxruntime.ai/blogs/accelerating-phi-2)

MLX and MLC-LLM (Apple silicon, GPU-backed, not CPU):
- On a Mac Studio M2 Ultra, a comparative study ranked throughput MLX about 230 t/s, MLC-LLM about 190 t/s, llama.cpp about 150 t/s (short contexts), all on Metal (Oct 2025). — [arXiv 2511.05502](https://arxiv.org/abs/2511.05502)
- An MLX-based W4A8 system on an M5 Max GPU reported 1.56-2.49x faster prefill and 1.22x faster decode than llama.cpp Q4_0 on Qwen3-1.7B (llama.cpp: 287 t/s decode, 41.2 ms TTFT at 512 tokens), and noted Q4_K_M/IQ4_XS prefill runs at 0.82-0.96x of Q4_0 (Nov 2026, Metal not CPU). — [arXiv 2611.00486](https://arxiv.org/html/2611.00486v1)

mistral.rs and candle:
- A mirrored release post claims mistral.rs v0.9.0 decodes up to 1.8x faster than llama.cpp on CPU for Qwen3 4B Q4_K on x86 (Sapphire Rapids) and ARM (GB10), using best-config sweeps for both engines; I could not reach a primary benchmark log. — [prismix.dev mirror of r/LocalLLaMA post](https://prismix.dev/news/98c2d7f6ec07)

Raspberry Pi 5 context for llama.cpp itself:
- TinyLlama 1.1B Q4_K_M on a 4 GB Pi 5: 8.2 +/- 0.4 t/s via llama.cpp. — [dev.to, baretensor](https://dev.to/baretensor/llamacpp-vs-ollama-on-raspberry-pi-the-performance-trade-off-nobody-talks-about-4hg0)
- Via Ollama (llama.cpp underneath), Q4_K_M: llama3.2:1b about 11.2 t/s and qwen2.5:1.5b about 10.0 t/s on a Pi 5. — [Stratosphere Linux IPS research notes](https://stratospherelinuxips.readthedocs.io/en/develop/immune/research_rpi_llm_performance.html)

### Inferences
- Every large published win over llama.cpp on CPU changes the weights, not just the runtime: ternary training (bitnet.cpp), QAT (LiteRT-LM), or a vendor-specific int4 scheme (ORT, ExecuTorch groupwise 4-bit). Pure runtime wins on identical GGUF weights are in the 1.0-2x range (MNN prefill, ik_llama.cpp, the unverified mistral.rs claim).
- Google's llama.cpp figure of 4 t/s decode for Gemma 4 E2B on a Pi 5 looks low against the roofline (a roughly 2-3 GB Q4_0 file at about 12 GB/s predicts about 4-6 t/s, so it is at the low end but not impossible), and 4 threads is past the Pi 5 decode knee. The comparison likely understates llama.cpp by a thread-setting margin of up to about 20%. This is my estimate, not a sourced fact.
- ExecuTorch's 40-50 t/s decode for Llama-3.2-1B on flagship phones vs MNN's 27 t/s single-thread and the iPhone 15 Pro llama.cpp F16 figure of 17 t/s are on different devices, quantizations and thread counts and cannot be ranked.
- MLX and MLC-LLM are GPU-first; they are not meaningful CPU-edge competitors and their numbers should not be used as CPU baselines.

### Gaps
- No same-device, same-weights comparison of ExecuTorch vs llama.cpp on a phone was found. A dev.to post titled as showing ExecuTorch 77x slower than llama.cpp for Gemma 4 on a Pi 5 returned HTTP 404 and could not be verified.
- No CPU tokens/s numbers found for candle, and no primary-source benchmark for mistral.rs on edge-class CPUs (the 1.8x claim is on server/workstation chips and from a mirror).
- No CPU-only numbers found for MLX or MLC-LLM on laptops or phones.
- MobiBench (arXiv 2609.13159, July 2026) evaluates only llama.cpp across SoCs; its per-device numbers were not retrievable from the abstract page.
- arXiv 2511.07425 (25 quantized LLMs on three single-board computers, Ollama vs llamafile, Nov 2025) was surfaced but not read.
- Arm's model pages reportedly compare ONNX Runtime GenAI and llama.cpp on Llama/Qwen models on a Vivo X300 and Pi 5; the numbers were not retrieved.
