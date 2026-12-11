# Compute kernels, threading, and hardware backends for quantized LLM inference on edge devices (as of Nov 2026)

Reading notes for the report writer:
- "PP" = prompt processing / prefill (batched, matrix-matrix). "TG" = token generation / decode (one token at a time, matrix-vector).
- Items tagged **[recalled, not re-fetched]** come from the researcher's prior knowledge of the cited source file or doc; the URL points at where to verify, but the page was not opened in this session. Treat them as lower confidence than fetched items.
- Items tagged **[search snippet only]** were seen only in a search-result summary; the primary page could not be opened (justine.lol refused connections, phoronix.com returned 403, the Qualcomm QMX blog returned only its title).
- Many numbers are vendor- or author-self-reported; this is flagged per item.

## 1. Hot loops and their share of time (single-stream generation vs prompt processing)

### Takeaway
Decode is a memory-bandwidth problem (every token reads all weights once, tokens/s = bandwidth / bytes per token), prefill is a compute problem (weights are reused across all prompt tokens); in both, the quantized matmul is essentially everything (85-99% of pipeline time in the one stage-level breakdown found), so RMSNorm, softmax and sampling are not worth SIMD effort until the matmul kernels are done.

### Cited Findings
- Arm's "llama-roofline" learning path states decode tokens/s = effective memory bandwidth (bytes/s) / bytes read per token; each generated token reads the model weights from DRAM once, arithmetic per byte is low, and cores "spend most of each token waiting for memory." Prefill reuses each weight across all prompt tokens and is compute-bound. — [Arm Learning Paths, llm-decode-roofline](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/how-decode-uses-memory/)
- Raspberry Pi 5 reference numbers from the same page: sustained memory bandwidth 13.8 GB/s; smallest test model reads 346 MB per token; implied decode ceiling about 40 tokens/s. Pi 5 = 4x Cortex-A76 at 2.4 GHz, NEON + DotProd (no i8mm, no SVE), 512 KB L2 per core, 2 MB shared L3. — [Arm Learning Paths, llm-decode-roofline](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/how-decode-uses-memory/)
- Same page's practical rules: halving bytes read per token roughly doubles decode speed; threads beyond memory saturation do not improve decode and often slow it; prefill keeps scaling with threads, so the best thread count for prefill and decode often differs. — [Arm Learning Paths, llm-decode-roofline](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/how-decode-uses-memory/)
- Stage-level breakdown on Snapdragon 8 Gen 3 with llama.cpp b7588, Q4_0 models, 6 threads (measured on the Hexagon offload pipeline, so "compute" here is operator execution vs dispatch/quantization overhead): prefill is 97.4-99.4% compute; decode is 85.1-89.5% compute with 9.9-13.0% communication. For light ops (RMS_NORM, ADD) on the NPU, call overhead is 8-22x the op time. — [arXiv 2605.27435, "When NPUs Are Not Always Faster" (May 2026)](https://www.alphaxiv.org/abs/2605.27435.md)
- Decode executes about 533 operators per token in the framework graph measured by a July 2026 study; element-wise ops do only 1-3 µs of useful work each. — [arXiv 2607.05475, "Is Your NPU Ready for LLMs?" (Jul 2026)](https://www.alphaxiv.org/abs/2607.05475.md)
- ExecuTorch paper appendix (Galaxy S25 Ultra): on CPU, llama.cpp's single-token decode attention is faster, while ExecuTorch's prefill attention is 2.1-2.6x faster, i.e. attention is a visible but secondary cost that different engines optimise differently per stage. — [arXiv 2605.08195, ExecuTorch (May 2026)](https://arxiv.org/html/2605.08195v1)
- llama.cpp splits MUL_MAT across threads by partitioning the output matrix so each thread computes a part of it. — [Arm Learning Paths, llama.cpp Streamline analysis](https://learn.arm.com/learning-paths/servers-and-cloud-computing/llama_cpp_streamline/6_multithread_analyze/)
- Base Apple Silicon (Metal, llama-2-7B, llama.cpp build 1550, Nov 2023 — old): M1 68 GB/s bandwidth gives Q4_0 TG 14.2 t/s and Q8_0 TG 7.9 t/s; M2 100 GB/s gives 21.7 and 12.2; M4 (10-GPU) 120 GB/s gives 24.1 and 13.5. Q8_0 TG is about 0.56x Q4_0 TG on every chip while PP is identical for Q4_0 and Q8_0. — [llama.cpp discussion #4167](https://github.com/ggml-org/llama.cpp/discussions/4167)

### Inferences
- The #4167 table is a clean demonstration of the roofline rule: TG scales with bandwidth (68 -> 100 -> 120 GB/s gives 14.2 -> 21.7 -> 24.1 t/s) and inversely with bytes per weight (Q8_0 about half of Q4_0), while PP does not care about Q4 vs Q8. For an engine author: for decode, bits-per-weight and unpack cost per byte matter; for prefill, kernel arithmetic throughput matters.
- Practical priority for a new engine: (1) quantized mat-vec for decode, (2) quantized mat-mat for prefill, (3) attention with KV cache, (4) everything else in scalar/auto-vectorised code. RMSNorm/softmax/sampling operate on vectors of d_model or vocab size once per layer or once per token, versus a matmul that touches every weight.
- Because decode is bandwidth-bound, a faster decode kernel only helps until memory is saturated; after that only fewer bytes per token (lower bit width, smaller model) helps. This is why low-bit LUT kernels (section 4) show their biggest wins at 1-2 bits.

### Gaps
- No source found with a function-level profile giving percentages for RMSNorm, softmax, sampling, and attention separately on an edge CPU. The claim that they are negligible is an inference from the matmul-dominance numbers above, not a measured breakdown.
- Sampling cost with large vocabularies (e.g. 150k-260k tokens, top-k/top-p sort) on small CPUs was not found measured.

## 2. How llama.cpp / ggml implement quantized dot products per instruction set, and speedup over scalar

### Takeaway
llama.cpp's fast paths are integer dot products of unpacked 4/8-bit weights against int8-quantized activations, using SDOT on ARMv8.2, SMMLA (i8mm) 2x2 blocks where available, maddubs/madd on AVX2, VNNI dpbusd on AVX-512/AVX-VNNI, and a still-patchy RVV path; KleidiAI microkernels (SME2 > i8mm > DotProd) are layered on top for Q4_0. Clean "x-over-scalar" numbers per ISA were not found in this session.

### Cited Findings
- Arm (Yibo Cai, 27 Jun 2025) describes the i8mm kernels upstreamed to llama.cpp for Q6_K (PR #13519) and Q4_K (PR #13886): the kernel progresses "in two rows and two columns", loads two rows of x and two columns of y, zips vectors so that `smmla` (intrinsic `vmmlaq_s32`) computes four partial results with two instructions, and accumulates across blocks. Measured on Neoverse-N2; speedup values are only in a figure (not extractable). — [Arm community blog, "Optimize llama.cpp with Arm i8mm instruction"](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/optimize-llama-cpp-with-arm-i8mm-instruction)
- Q8_0 uses blocks of 32 values sharing one scale factor. — [Arm community blog, i8mm](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/optimize-llama-cpp-with-arm-i8mm-instruction)
- KleidiAI integration in llama.cpp: when several KleidiAI matmul microkernels apply, selection order is SME2 first, then I8MM, then DotProd; RHS weights in GGML Q4_0 are repacked for the microkernel. Arm's learning path tells users to measure SME2 on/off themselves and publishes no tokens/s figure. — [Arm Learning Paths, llama.cpp + KleidiAI + SME2](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/kleidiai_integration/), [KleidiAI SME2 matmul microkernel explained](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/kai_sme2_matmul_ukernel_explained/explain_with_an_example_p1/)
- Arm reports (XNNPACK/KleidiAI path, not llama.cpp) up to 6x faster chatbot responses for Gemma 3 on SME2 hardware versus the same device without SME2; and for ExecuTorch + KleidiAI quantized Llama 3.2 1B, over 350 tokens/s prefill and over 40 tokens/s decode (Samsung S24+ class). Vendor figures. — [Arm Learning Paths, SME2 + llama.cpp introduction](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/introduction/), [Arm blog, Llama quantized models with ExecuTorch and KleidiAI](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/llm-inference-llama-quantized-models-executorch-kleidiai)
- As of Dec 2024, mainline llama.cpp repacks Q4_0 on ARM NEON into a 4-row interleaved format at load, and that is the only mainline quant type competitive with ik_llama.cpp's kernels on M2-Max (114.6 vs 122.5 t/s PP, 23.9 vs 23.4 t/s TG). Non-repacked types in mainline are 3-7x slower in PP. — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- Proxy for "what a tuned kernel is worth" in mainline on the same M2-Max (LLaMA-3.1-8B, 8 threads PP): Q4_0 (repacked GEMM kernel) 114.6 t/s vs Q4_K_S (per-row dot product path at the time) 43.3 t/s vs Q5_0 25.2 t/s; on Ryzen 7950X AVX2 (16 threads) Q4_0 153.5 vs Q4_K_S 108.4 vs Q5_K_S 75.5 t/s. — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- llama.cpp does not speed up as weight bits drop from 4 to 2 and is about 15% slower at 3-bit, attributed to inefficient 3-bit unpacking (T-MAC authors' measurement of llama.cpp, 2024). — [T-MAC, arXiv 2407.00088v2](https://arxiv.org/html/2407.00088v2)
- RISC-V: llama.cpp has a `GGML_RVV` CMake option, on by default; on SpacemiT K3, RVV-enabled was fastest for text generation but RVV-disabled was fastest for prompt processing on one model **[search snippet only]**. — [Phoronix, RVV benchmarks on SpacemiT K3](https://www.phoronix.com/review/risc-v-rvv-vector-benchmarks/4)
- RISC-V K1 (Banana Pi F3, 8x X60, RVV 1.0 256-bit): TinyLlama 1.1B Q4_K_M about 8.2-8.8 t/s generation; FP32 same model 0.93 t/s; author found generic RVV build flags miss the float16 vector extension the X60 supports **[search snippet only]**. — [dev.to, llama.cpp on Banana Pi F3 part 1](https://dev.to/gounthar/running-a-local-llm-on-risc-v-building-llamacpp-on-a-banana-pi-f3-part-1-4d5g), [dev.to, K3 vs standard RVV part 4](https://dev.to/gounthar/benchmarking-llamacpp-on-spacemit-k3-risc-v-ai-cores-vs-standard-rvv-part-4-10mc)
- An RVV port of the llamafile SGEMM for the BPI-F3 exists as a community effort, with reported inconsistency between llama-cli and llama-bench results **[search snippet only]**. — [llama.cpp discussion #18104](https://gh.r-mj.com/ggml-org/llama.cpp/discussions/18104)
- Qualcomm published (Apr 2026) "Boosting Llama models performance on mobile CPUs with Qualcomm Matrix Extension" (QMX), i.e. a matrix-extension CPU path for llama models on Snapdragon; body text could not be retrieved, no numbers. — [Qualcomm developer blog](https://www.qualcomm.com/developer/blog/2026/04/llama-models-acceleration-on-cpu-qmx)

Kernel structure **[recalled, not re-fetched]** — verify against `ggml/src/ggml-cpu/quants.c`, `ggml/src/ggml-cpu/arch/arm/quants.c`, `arch/x86/quants.c`, `arch/riscv/quants.c`, `arch/arm/repack.cpp` in [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cpu):
- Formats: Q4_0 block = 32 weights, one fp16 scale + 16 bytes of nibbles (5.0 bpw effective including scale = 18 bytes/32). Q8_0 block = fp16 scale + 32 int8 (34 bytes). K-quants use 256-weight super-blocks split into 16 sub-blocks with 6-bit (Q4_K/Q5_K) or 8-bit (Q6_K) sub-block scales and, for Q4_K/Q5_K, per-sub-block mins. Activations are quantized on the fly to Q8_0 (for Q4_0/Q8_0 weights) or Q8_K (for K-quants), so the inner loop is int8 x int8 (or 4-bit-unpacked x int8).
- `ggml_vec_dot_q4_0_q8_0` NEON: load 16 bytes, split low/high nibbles with AND 0x0F and shift-right 4, subtract 8 to get signed [-8,7], then two `vdotq_s32` (SDOT) per 32-weight block (or `vmull_s8` + pairwise add when DotProd is absent), convert int32 sum to float and multiply-accumulate by the product of the two block scales. An i8mm variant processes two rows at once with `vmmlaq_s32`.
- AVX2: nibbles expanded to bytes in a 256-bit register, offset by -8; int8 x int8 is done with the `_mm256_sign_epi8` trick then `_mm256_maddubs_epi16` (u8 x s8 -> s16 pairs) and `_mm256_madd_epi16` with ones to reach int32; then `_mm256_cvtepi32_ps` and FMA with the scale product. With AVX-VNNI / AVX512-VNNI the maddubs+madd pair is replaced by a single `dpbusd`.
- Mainline also has repacked GEMV/GEMM kernels (`ggml_gemv_q4_0_4x4_q8_0`, `ggml_gemm_q4_0_4x8_q8_0`, `..._8x8_...`, later Q4_K 8x8 and IQ4_NL variants) selected at load by CPU feature (NEON+dotprod, i8mm, SVE-256, AVX2, AVX-512, RVV); weights are interleaved across 4 or 8 rows so one activation load feeds several output rows.
- RVV: `quants.c` has RVV intrinsics paths (vector-length-agnostic, some specialised for VLEN 128/256) for the Q4_0/Q8_0/K-quant dot products, and a repack GEMM path for VLEN=256 was contributed; coverage is narrower than NEON/AVX2.

### Inferences
- The structural lessons to copy: (a) quantize activations to int8 per block once per matmul and do integer dot products; (b) apply the float scale once per 32-weight block, not per element; (c) interleave rows at load time so that the nibble-unpack and the activation load are shared across 4-8 output rows; (d) pick the kernel once at startup by CPU feature.
- On ARM the feature ladder is NEON baseline -> DotProd (ARMv8.2: Pi 5, every phone since about 2018) -> i8mm (ARMv8.6: Apple M2+, Cortex-X2/A710+, Snapdragon 8 Gen 1+) -> SME2 (Apple M4, 2025+ Arm C1 cores). Pi 5 stops at DotProd, so an SDOT kernel is the one that matters for the widest hardware; i8mm is a second step for prefill.
- On x86 with 8 GB laptops, AVX2 is the universal target; AVX-VNNI (Alder Lake and later, Zen 5) replaces two instructions with one in the inner loop — a modest gain given decode is bandwidth-bound.

### Gaps
- No fetched source gives a clean scalar -> NEON -> SDOT -> i8mm -> SME2 or scalar -> AVX2 -> VNNI speedup ladder for the same quant type on the same edge device. The Arm i8mm blog's speedups are only in an image; the Arm SME2 learning path publishes no numbers; the Qualcomm QMX post body was unavailable.
- No clean RVV-on vs RVV-off measurement on a K1/JH7110-class board was found; the only on/off comparison (Phoronix, K3) could not be opened.
- Kernel details in the "recalled" block should be re-verified against current source, since llama.cpp refactored ggml-cpu into arch/ subdirectories during 2025 and function names may have moved.

## 3. What ik_llama.cpp changed and how large the gains are

### Takeaway
ik_llama.cpp's main lever is repacking every quant type into row-interleaved (`_R4`/`_R8`) layouts at load (`-rtr`) and running hand-written GEMM kernels over them: measured Dec 2024, this gave 1.8-7x faster prompt processing and 1.0-2.1x faster generation than mainline on the same CPU, with the smallest gains where mainline already repacks (Q4_0 on NEON).

### Cited Findings
- Setup: 24 Dec 2024, llama.cpp build 4384 (14b699ec) vs ik_llama.cpp with `-rtr 1` ("repacks ... into row-interleaved format (if available)"), LLaMA-3.1-8B-Instruct, llama-bench PP-512 / TG-128. — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- M2-Max NEON, PP at 8 threads (llama.cpp -> ik, t/s): Q4_0 114.6 -> 122.5 (1.07x); Q8_0 54.5 -> 129.7 (2.38x); Q4_K_S 43.3 -> 126.5 (2.92x); Q5_K_S 27.8 -> 108.4 (3.90x); Q6_K 26.7 -> 106.2 (3.97x); IQ4_XS 37.9 -> 134.0 (3.54x); IQ3_S 11.5 -> 80.9 (7.04x); F16 29.0 -> 91.2 (3.15x). — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- M2-Max NEON, TG at 4 threads: Q4_0 23.9 -> 23.4 (0.98x); Q8_0 14.0 -> 14.3 (1.02x, 3 threads); Q4_K_S 17.6 -> 22.5 (1.28x); Q2_K_S 13.9 -> 23.5 (1.69x); IQ4_XS 16.0 -> 23.4 (1.46x); F16 7.89 -> 7.89 (1.00x). — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- Ryzen 7950X AVX2, PP at 16 threads: Q4_0 153.5 -> 273.5 (1.78x); Q8_0 147.9 -> 268.2 (1.81x); Q4_K_S 108.4 -> 269.6 (2.49x); Q5_K_S 75.5 -> 254.7 (3.37x); IQ3_S 30.2 -> 156.5 (5.18x); BF16 78.6 -> 256.9 (3.27x). TG at 2 threads: Q4_0 11.2 -> 12.9 (1.15x); Q5_0 5.3 -> 11.1 (2.10x); Q4_K_S 9.6 -> 13.5 (1.41x). Desktop CPU — reference point only. — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- A dedicated prompt-processing format, Q8_K_R8 (8-bit, 8-row interleaved), reached 170.7 t/s PP on M2-Max NEON (8 threads) and 370.1 t/s on Zen4 (16 threads) for LLaMA-3.1-8B. — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- With ik's kernels, PP speed on a given machine is nearly flat across quant types (about 250-275 t/s on the 7950X for everything from BF16 to Q2_K_S; about 104-134 t/s on M2-Max for 4-8 bit types), whereas mainline varies 5x by type. — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- Author's note (Jan 2025): pre-packed `_R4` GGUF quants were intended to match llama.cpp's quantization mixes but did not fully succeed; he recommends run-time repack `-rtr` instead. IQ4_XS_R4 was about 30% faster than IQ4_XS for PP on Mixtral 8x7B. — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- Caveat from the ik_llama.cpp README (via search summary): `-rtr` repacks all tensors left in RAM at load and should not be used for hybrid CPU/GPU inference without care; a user reported 159 vs 407 t/s when `-rtr` disabled GPU op-offload. — [ik_llama.cpp discussion #164 / README via search](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)

### Inferences
- The flat-across-quant-types PP result implies that with a good interleaved GEMM kernel, unpack cost is amortised and PP is limited by int8 multiply-accumulate throughput. So an engine can use one well-optimised internal int8 GEMM layout for prefill regardless of on-disk format.
- TG gains are small (0.98-1.7x) and largest for the types with the most expensive unpacking (2-3 bit, 5-bit), consistent with decode being bandwidth-bound: the win comes from cheaper unpack per byte, not from more arithmetic throughput.
- Run-time repacking costs load time and defeats mmap sharing (repacked weights are private anonymous memory). On 8 GB devices this is a real trade-off; shipping the file already in the interleaved layout avoids it. This is an inference; no source quantified repack load time or RSS on a small device.

### Gaps
- The head-to-head numbers are from Dec 2024. Mainline has since added more repack kernels (e.g. Q4_K 8x8 and i8mm Q4_K/Q6_K per section 2), so the gap for K-quants has probably narrowed; no current (2026) like-for-like comparison on an edge device was found.
- No ik_llama.cpp numbers on a Raspberry Pi 5, a phone SoC, or RISC-V were found; M2-Max is the closest "edge" data point.
- Other "similar forks" (e.g. vendor forks) with measured kernel gains were not found beyond those covered in sections 2 and 5.

## 4. Lookup-table kernels: T-MAC and bitnet.cpp

### Takeaway
LUT kernels replace multiply-accumulate with in-register table lookups (NEON TBL / AVX2 PSHUFB) over bit-planes or ternary groups, giving speed that scales with lower bit width: T-MAC reports 2-4x multi-thread and up to 11x single-thread kernel speedups over llama.cpp at 1-2 bits and roughly one-third the energy per token on a Jetson; bitnet.cpp reports 1.4-6.5x over llama.cpp on ternary models with 55-82% energy savings. All figures are Microsoft self-reported, 2024.

### Cited Findings
T-MAC mechanism — [T-MAC, arXiv 2407.00088v2](https://arxiv.org/html/2407.00088v2):
- Bit-serial decomposition: an n-bit weight matrix is split into n one-bit planes; A x W = sum over i of 2^i x (A x W_i), so one kernel serves every bit width.
- Group size g=4: for each group of 4 activations, precompute all 2^4 = 16 signed partial sums; each 4-bit group of weight bits is an index into that table. No multiplications in the inner loop.
- The 16-entry int8 table fits one 128-bit NEON register and is looked up with TBL; on AVX2 it is duplicated into both 128-bit lanes for PSHUFB. Tables are quantized from fp16 to int8 with a scale (reported negligible accuracy impact); "mirror consolidation" stores only half the symmetric table and negates on demand (lossless); together these cut table storage to as little as a quarter.
- Loop order iterates the K axis first to keep the table small and in registers; weights are permuted and interleaved offline so access is sequential and unpack is cheap. Optional "fast aggregation" uses 8-bit averaging (`vrhaddq_u8` / `_mm256_avg_epu8`) instead of widening to int16; it is lossy.
- Ablation (M2-Ultra multi-thread GEMV): tiling up to 1.45x, permutation 1.39x, interleaving 1.42x, fast aggregation 1.29x; the base LUT with table quantization only reaches llama.cpp parity.

T-MAC measurements — [T-MAC, arXiv 2407.00088v2](https://arxiv.org/html/2407.00088v2):
- Raspberry Pi 5: about 11 t/s on BitNet-b1.58-3B. Single-thread speedups vs llama.cpp reported as 2.8x / 6.7x / 5.8x across Llama-2-7B-4bit / Llama-2-7B-2bit / BitNet-3B (mapping per a secondary summary; the paper text also says 2.8x end-to-end for 2-bit on the Pi — the two readings conflict, verify against the paper's table). — also [liner review](https://liner.com/review/tmac-cpu-renaissance-via-table-lookup-for-lowbit-llm-deployment)
- Single-thread kernel (mpGEMV) max speedup vs llama.cpp: 11.2x (1-bit), 5.8x (2-bit), 4.7x (3-bit), 3.1x (4-bit). Multi-thread 2-bit: 2.5-5.3x across four devices. Overall up to 6.6x, average 3.6x.
- mpGEMM (seq len 256, multi-thread, 2-bit): up to 4.0x on Raspberry Pi 5, 5.3x on Jetson AGX Orin, 5.3x on Surface Laptop 7; only 2.0x (at 1-bit) on M2-Ultra because llama.cpp's baseline there benefits from Apple AMX via Accelerate.
- End-to-end, Surface Laptop 7 (12 Oryon cores, 4 used): Llama-2-7B-4bit 21.6 t/s vs llama.cpp CPU 10.6 vs NPU 10.4; 2-bit 31.8 vs 9.4 CPU. OnePlus 12 (1 core): 4-bit 10.2 vs llama.cpp CPU 8.2 vs Adreno GPU 1.6 vs NPU 11.3; 2-bit 16.6 vs 6.95 CPU. Jetson Orin NX (6 cores): 4-bit 7.5 vs CPU 4.0 vs GPU 14.8; 2-bit 11.4 vs CPU 3.2 vs GPU 7.9.
- Energy, Jetson AGX Orin, Llama-2-7B-2bit: llama.cpp CPU 7.08 t/s at 15.0 W = 2.12 J/token; llama.cpp GPU 20.03 t/s at 30.8 W = 1.54 J/token; T-MAC CPU 15.62 t/s at 10.4 W = 0.66 J/token.
- Energy, M2-Ultra multi-thread: energy down 20.6% (7B 4-bit), 61.2% (7B 2-bit), 51.3% (BitNet-3B). The abstract's "70%" is not matched by this section's 61.2% maximum.
- Stated limits: multi-thread mpGEMV is limited by memory bandwidth; fast aggregation raises WikiText-2 perplexity 5.96 -> 6.38 and the paper's text ("0.3%") and table (70.8 -> 67.8) disagree on the accuracy drop; TBL/PSHUFB are 8-bit only so g>4 needs two registers and slower instructions; 1-bit llama.cpp and 2-bit NPU baselines are deduced, not measured.

bitnet.cpp — [bitnet.cpp, arXiv 2410.16144v2](https://arxiv.org/html/2410.16144v2):
- I2_S: 2 bits per ternary weight; unpack to values and run a standard multiply-add GEMV; recommended with many threads. TL1: pack 2 weights into a 4-bit index, precompute the 3^2 = 9 activation combinations in an int16 table, GEMV by lookup+add. TL2: pack 3 weights into a 5-bit index (1 sign bit + 4-bit index); model 1/6 smaller than TL1, recommended when memory/bandwidth-limited.
- Lossless claim: 1,000 WildChat prompts, 100 tokens, exact-match vs FP32 kernel on a 700M model: bitnet.cpp I2_S/TL1/TL2 100%; llama.cpp TQ1_0 and TQ2_0 1.4%. (T-MAC-style kernels are not lossless because of table quantization — this is the paper's stated motivation for element-wise int16 tables.)
- Apple M2 (Mac Studio M2 Ultra per setup), best thread count: 700M 114.5 -> 194.4 t/s (1.70x); 3.8B 28.3 -> 84.8 (2.99x); 7B 15.6 -> 52.4 (3.35x). At 2 threads: 3.8B 11.9 -> 26.8 (2.25x); 7B 6.7 -> 15.3 (2.27x).
- Intel i7-13700H, best thread count: 700M 30.7 -> 119.1 (3.88x); 3.8B 5.9 -> 30.5 (5.22x); 7B 3.3 -> 18.8 (5.68x). At 2 threads: 3.8B 3.5 -> 20.5 (5.88x); 7B 1.9 -> 12.4 (6.46x).
- Energy (J/token, best-speed config): M2 700M 0.314 -> 0.140 (-55.4%), 7B 3.013 -> 1.068 (-64.6%); i7-13700H 700M 1.367 -> 0.384 (-71.9%), 7B 11.305 -> 2.017 (-82.2%).
- Baseline caveat: the figure caption lists the llama.cpp baseline as fp16, so the headline speedups are ternary-kernel vs fp16 llama.cpp, not vs llama.cpp's own TQ1_0/TQ2_0 ternary types or Q4. Model configs above 3B are dummy weights for speed testing. CPU-only at release.

### Inferences
- For a Rust engine, the LUT approach maps directly onto stable intrinsics: `vqtbl1q_s8` on aarch64 and `_mm256_shuffle_epi8` on AVX2. It is only worth building if the engine targets 1-2 bit or ternary weights; at 4 bits T-MAC's edge over llama.cpp was 1.3-3x in 2024, and mainline/ik kernels have improved since, so the 4-bit advantage today is uncertain.
- The bitnet.cpp speedups are inflated relative to a "fair" 4-bit integer-kernel baseline because the comparison is against fp16; the T-MAC-vs-llama.cpp 2-bit numbers (2.5-5.3x multi-thread) are the better guide to what a LUT kernel buys.
- Energy savings track speedups plus slightly lower power draw (T-MAC used 69% of llama.cpp's CPU power on Orin), which suggests LUT kernels finish faster and also keep fewer SIMD multiplier units busy; the paper does not isolate the cause.

### Gaps
- No independent (non-Microsoft) reproduction of T-MAC or bitnet.cpp speedups against 2026-era llama.cpp/ik_llama.cpp was found.
- No bitnet.cpp numbers on Raspberry Pi, phone SoCs, or RISC-V were found in the paper (M2 and i7-13700H only).
- Whether later bitnet.cpp releases added GPU/NPU kernels (listed as future work) and their measured speed was not checked.

## 5. Threading on heterogeneous cores

### Takeaway
Use threads = number of big (prime + performance) cores, pinned; adding efficiency cores usually lowers throughput, decode saturates memory bandwidth at few threads while prefill keeps scaling, and affinity alone can swing results by up to 35%.

### Cited Findings
- Mobile LLM benchmarking study: "In most cases, setting the number of threads equal to the number of big cores (prime and performance cores) can achieve the optimal performance. Adding more cores (efficiency cores) may degrade the performance." — [arXiv 2410.03613, "Understanding LLMs in Your Pockets"](https://arxiv.org/html/2410.03613v3)
- July 2026 measurement on Snapdragon 8 Elite-class phones: thread-to-core affinity alone causes up to 35% performance variance; lowering CPU frequency during NPU runs cuts decode energy up to 39.7%; for GPU runs a mid-range CPU frequency cut energy about 51% and raised throughput 13%. — [arXiv 2607.05475](https://www.alphaxiv.org/abs/2607.05475.md)
- Decode: threads beyond memory saturation do not help and often hurt; prefill keeps scaling; optimal thread counts differ between the two stages. — [Arm Learning Paths, llm-decode-roofline](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/how-decode-uses-memory/)
- ik_llama.cpp's own benchmark practice reflects this: on M2-Max, PP was run with 8 threads but TG with 4 (3 for Q8_0); on a 16-core Ryzen 7950X, PP with 16 threads but TG with 2. — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- llama.cpp defaults `-t` to the number of CPU cores when unset, and supports affinity masks via `-C` (e.g. `-t 2 -C 0x3` places two workers on cores 0-1); MUL_MAT is statically partitioned by output rows across the threadpool. — [Arm Learning Paths, llama.cpp Streamline analysis](https://learn.arm.com/learning-paths/servers-and-cloud-computing/llama_cpp_streamline/6_multithread_analyze/)
- Snapdragon 8 Gen 3 study used 6 threads on a 1 Prime + 5 Performance + 2 Efficiency SoC (i.e. all non-efficiency cores). — [arXiv 2605.27435](https://www.alphaxiv.org/abs/2605.27435.md)
- bitnet.cpp authors recommend the multiply-based I2_S kernel with many threads and the LUT TL1 kernel with fewer threads; T-MAC notes multi-thread GEMV is bandwidth-limited. — [arXiv 2410.16144v2](https://arxiv.org/html/2410.16144v2), [arXiv 2407.00088v2](https://arxiv.org/html/2407.00088v2)
- Practitioner report (anecdotal, methodology not given): on Android/Termux, 3 threads pinned to big cores with partial GPU offload gave about 47 t/s vs 29.9 t/s with 8 CPU threads. A separate proposal ("ARPL") recommends choosing thread count from detected CPU clusters rather than total cores **[search snippet only]**. — [jonathansblog, llama.cpp in Termux](https://jonathansblog.co.uk/running-local-llms-on-android-with-llama-cpp-in-termux), [remio.ai on ARPL](https://www.remio.ai/post/arpl-wants-llama-cpp-to-stop-treating-every-arm-phone-the-same)
- Cache sizes relevant to tiling: Pi 5 has 512 KB L2 per core and 2 MB shared L3; a Snapdragon 8 Elite-generation CPU cluster has 12 MB L2 vs 1 MB on the Hexagon NPU. — [Arm roofline](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/how-decode-uses-memory/), [arXiv 2607.05475](https://www.alphaxiv.org/abs/2607.05475.md)

### Inferences
- Why efficiency cores hurt with static partitioning: each thread gets an equal slice of rows, the matmul finishes when the slowest thread finishes, and the fast cores then spin or sleep at the barrier. Two fixes: (a) do not schedule on E-cores; (b) chunked dynamic scheduling (threads pull small row-chunks from a shared atomic counter) so fast cores do more chunks. (b) is how llamafile/tinyBLAS-derived code and ik_llama.cpp are understood to distribute GEMM work, but this was not verified from a fetched source — see Gaps.
- A simple policy that matches the evidence: detect clusters via `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq` (Linux/Android) or `hw.perflevel0.physicalcpu` (macOS), set prefill threads = big-core count, set decode threads = min(big-core count, about 4) and tune down if tokens/s does not improve, pin threads, and keep the pool hot (short spin then park) between the roughly 500 small ops per token.
- NUMA is irrelevant on these devices, but the analogue is shared L3/SLC and a single memory controller: on a Pi 5 the 4 cores share 2 MB L3 and 13.8 GB/s, so tile sizes for prefill should be chosen against the 512 KB per-core L2 and decode will saturate with fewer than 4 threads for larger models.

### Gaps
- No fetched source gives a controlled chunked-work-stealing vs static-partition measurement on a big.LITTLE device. llama.cpp's internal chunked scheduling for the tinyBLAS path and ik_llama.cpp's scheduler are known to the researcher only from memory.
- No thread-sweep table (t/s vs thread count) for a specific phone SoC or Apple base M-series was extracted; the "big cores only" rule rests on the 2410.03613 study's qualitative statement plus the 35% affinity variance figure.
- Effect of thermal throttling over multi-minute generation on optimal thread count was not found quantified.

## 6. Prompt processing vs token generation: when BLAS-style matrix-matrix kernels help

### Takeaway
GEMM-style kernels help only where the same weights are multiplied by many activation vectors — prompt processing, batched/parallel decoding, image-encoder passes — and there they are worth 2-10x; they do nothing for single-stream decode, which is a bandwidth-bound mat-vec.

### Cited Findings
- llamafile 0.7 (Justine Tunney, 31 Mar 2024 — older): prompt-eval 30%-500% faster for F16 and Q8_0 weights on CPU, largest gains on ARMv8.2+ (e.g. Raspberry Pi 5), Intel Alder Lake, and AVX-512; release notes say F16 on Raspberry Pi 5 became 8x faster; Mozilla's write-up cites 84 new matmul kernels and up to 10x vs the previous release; gains concentrated in prompt evaluation, with generation much less affected; best for prompts under about 1,000 tokens; kernels later upstreamed to llama.cpp as "cpu matrix multiplication kernels which improve image and prompt evaluation speed" **[search snippet only — primary page justine.lol/matmul could not be opened]**. — [justine.lol/matmul](https://justine.lol/matmul), [llamafile 0.7 release](https://github.com/Mozilla-Ocho/llamafile/releases/tag/0.7), [Mozilla Hacks](https://hacks.mozilla.org/2024/04/llamafiles-progress-four-months-in/), [The Register](https://www.theregister.com/2024/04/03/llamafile_performance_gains/)
- Same post's table (garbled in the snippet, treat as approximate): TinyLlama 1.1B F16 on Raspberry Pi 5 with llamafile 0.7 about 62 t/s prompt and about 5 t/s generation **[search snippet only]**. — [justine.lol/matmul](https://justine.lol/matmul)
- ik_llama.cpp: interleaved GEMM kernels gave 1.8-7x PP but only 1.0-1.7x TG on the same machines (section 3). F16: PP 3.15x, TG exactly 1.00x on M2-Max. — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- T-MAC: on M2-Ultra its mpGEMM advantage shrinks to at most 2.0x because llama.cpp's baseline uses Apple's AMX coprocessor (through Accelerate) for matrix-matrix work. — [arXiv 2407.00088v2](https://arxiv.org/html/2407.00088v2)
- Typical PP:TG ratios on a phone CPU with tuned kernels (S25 Ultra, Snapdragon 8 Elite, 256-token prompt): llama.cpp CPU Llama 3.2 1B 513-538 t/s prefill vs 65.6-66.5 decode (about 8x); Phi-4-mini 151-153 vs 22-23 (about 7x); ExecuTorch XNNPACK similar. — [arXiv 2605.08195](https://arxiv.org/html/2605.08195v1)
- NPU study: large GEMM prefill favours "the CPU's mature libraries and caches" over the Hexagon HVX path (CPU up to 1.6x faster in prefill), while decode mat-vec favoured the NPU by 1.55-1.67x at the op level. — [arXiv 2605.27435](https://www.alphaxiv.org/abs/2605.27435.md)
- MNN-LLM (Xiaomi 14, CPU 4 threads; self-reported, mid-2025): prefill 8.6x faster than llama.cpp, decode 2.3x faster; secondary summaries disagree on which baseline the figures attach to. — [arXiv 2506.10443](https://arxiv.org/pdf/2506.10443)

### Inferences
- A general float BLAS (OpenBLAS, Accelerate sgemm) is only directly usable for F32/F16 weights; for quantized weights the equivalent is a custom int8 GEMM (ik's `_R4/_R8`, mainline's `gemm_q4_0_*`, KleidiAI/XNNPACK qp8 kernels). For a 4-bit-only engine there is no reason to link a BLAS; write one interleaved int8 GEMM kernel per ISA.
- Rule of thumb from the data: when batch (number of tokens processed together) is 1, use the mat-vec kernel; when it is at least about 4-8, use GEMM with row interleaving and K-axis tiling sized to L2. Prefill throughput of 5-10x decode tokens/s on the same CPU is the expected outcome of a good GEMM.
- Prefill matters more than its share of wall time suggests on edge devices: with RAG or long system prompts, a 1,000-token prompt at 60 t/s is 17 s of time-to-first-token on a Pi 5-class device, so prompt caching (KV reuse) is the cheapest "kernel".

### Gaps
- The primary tinyBLAS write-up could not be opened, so kernel-design details (outer-product register tiling such as 3x4/5x5 unrolls, the thread-chunking scheme) and the per-device table could not be verified this session.
- No measurement of Accelerate/AMX-backed prefill vs hand-written NEON GEMM on an 8 GB base M-series Mac was found.
- No OpenBLAS-on-Raspberry-Pi quantized-model comparison was found (BLAS backends in llama.cpp only apply to float matmuls).

## 7. GPU and NPU backends on edge

### Takeaway
As of 2026 the pattern is consistent across independent studies: phone GPUs and NPUs win prefill (2-5x CPU on GPU, up to about 10x on a fully-delegated NPU graph), but CPU decode is equal or faster than GPU/NPU in most measured cases, NPU decode costs 2-4x more energy per token than CPU unless activations are also quantized (W4A16, which hurts perplexity), and NPU paths impose static shapes, fixed context, and sampler restrictions. Apple Silicon is the exception where the GPU (Metal/MLX) is the default fast path; Raspberry Pi's GPU is useless for this.

### Cited Findings
Snapdragon 8 Elite, same device, same models — ExecuTorch paper (May 2026), Galaxy S25 Ultra, 256 prompt + 256 generated tokens, 3 runs — [arXiv 2605.08195](https://arxiv.org/html/2605.08195v1):
- Llama 3.2 1B (prefill / decode t/s): llama.cpp CPU 513-538 / 65.6-66.5; ET XNNPACK CPU 525-529 / 65.9-67.1; llama.cpp GPU (OpenCL Adreno) 1065-1093 / 36.7-42.0; ET Vulkan GPU 928-931 / 59.2-59.4; ET QNN NPU 2813-2977 / 46.5-46.6; QAIRT NPU 2278-2392 / 52.0-52.7; llama.cpp Hexagon NPU 330-374 / 23.6-25.6.
- Phi-4-mini 3.8B: llama.cpp CPU 151-153 / 22.1-22.9; llama.cpp GPU 339-342 / 11.6-13.1; ET Vulkan 191-239 / 16.0-16.4; ET QNN NPU 1161-1229 / 18.1-19.6; llama.cpp NPU 114-130 / 12.1-12.5.
- Qwen3 0.6B: llama.cpp CPU 748-750 / 97.9-100.8; llama.cpp GPU 1710-1718 / 77.8-78.8; ET QNN NPU 1463-1542 / 61.0-62.4.
- Model size on disk grows for NPU: Llama 3.2 1B is 728 MiB GGUF vs 1434 MiB for ET QNN and 1229 MiB for QAIRT; Phi-4-mini 2216 vs 3584 MiB (16-bit embeddings, separate 8-bit LM head, no tied embeddings).
- QNN restrictions: static shapes; prefill padded to the max context (2048, fixed at export); decode uses a separate single-token graph; QAIRT requires static quantization with 4-bit weights / 16-bit activations and failed to export Qwen3 0.6B and Phi-4-mini.
- LiteRT CPU in this study was far slower (Llama 3.2 1B 143-150 / 31-33).

Pixel 9 Pro XL (Tensor G4, Mali GPU) — [arXiv 2605.08195](https://arxiv.org/html/2605.08195v1):
- Llama 3.2 1B: llama.cpp CPU 158-202 / 29.6-30.9; ET XNNPACK 236-246 / 31.3-33.0; ET Vulkan GPU 193-197 / 23.4-23.5; llama.cpp GPU 36-39 / 15.7-18.3 (paper attributes this to llama.cpp's optimized shaders existing only for Adreno). No NPU path reported for Tensor.

Snapdragon 8 Elite Gen 5 (SM8850) phones — July 2026 study, Qwen2.5-1.5B W4, 256-token workloads, Xiaomi 17 / OnePlus 15 — [arXiv 2607.05475](https://www.alphaxiv.org/abs/2607.05475.md):
- Prefill t/s: GENIE (QNN) NPU 1625 / 1464; llama.cpp GPU 570 / 755; llama.cpp CPU 417 / 300; llama.cpp NPU 108 / 115.
- Decode t/s: llama.cpp CPU 51.6 / 55.7; llama.cpp GPU 38.9 / 50.3; MNN CPU 42.3 / 47.5; GENIE NPU 23.1 / 23.0; MLLM NPU W4A16 34.0 / 34.3.
- Decode energy per token: llama.cpp CPU 0.12 / 0.097 J; llama.cpp GPU 0.11 / 0.14 J; GENIE NPU 0.43 / 0.32 J; MLLM NPU W4A16 0.075 / 0.087 J. NPU decode energy with GENIE is 2-4x CPU/GPU. NPU prefill energy with GENIE is about 0.0056-0.0068 J/token, far below CPU/GPU prefill.
- Activation quantization (W4A16) on NPU: 2.2-2.6x prefill and 2.3-2.6x decode throughput, 53.5-66.9% less energy per token, but perplexity +20.7% (Llama 1B) / +4.7% (Llama 3B) vs NPU W4, and 10.1-41.6% worse than the best CPU W4 baseline.
- Causes: about 533 operators per decode token with 20-30 µs host-NPU round trip each (sync/dispatch 3449 ms on NPU vs 71 ms on CPU); small attention matmuls 10-12x slower on NPU; NPU has 1 MB L2 vs 12 MB on the CPU cluster and 39.7 GB/s DDR read vs 57-60 GB/s for CPU/GPU; llama.cpp's Hexagon backend uses only HVX, not the HMX matrix unit (QNN MatMul uses 26.9-30.7x fewer cycles).
- Static-shape cost: context must be preallocated (e.g. 4096) so each decode step pays for full context; NPU decode fell 23.8% (61.6 -> 47.0 t/s, Llama 1B) as context grew 16 -> 4096.
- llama.cpp Hexagon path produced perplexity above 1000 on Qwen 7B and Phi-3.5-mini (numerical failures).

Snapdragon 8 Gen 3, llama.cpp Hexagon backend vs CPU (May 2026) — [arXiv 2605.27435](https://www.alphaxiv.org/abs/2605.27435.md):
- Prefill: CPU up to 1.6x faster than NPU. Decode: NPU only 1.05-1.20x faster end-to-end. Battery drain with full NPU offload vs CPU-only: +22% (321-token prompt), +32% (641), +51% (1,281). FLASH_ATTN_EXT unsupported on NPU and falls back to CPU. Authors recommend prefill on CPU, decode on NPU.

Snapdragon 8 Elite, LiteRT-LM (single-run blog, May 2026 data) — Gemma 4 E2B INT4 on S25 Ultra — [dev.to, jdshah](https://dev.to/jdshah/what-i-learned-benchmarking-the-same-llm-on-my-phones-npu-gpu-and-cpu-4c80):
- Decode: NPU about 42 t/s, GPU about 25 t/s, CPU about 4-6 t/s ("engineering data"). TTFT: NPU 92-104 ms vs GPU 366-381 ms. Peak RSS: NPU 1,934 MB vs GPU 1,375 MB; NPU model build 3.02 GB vs 2.59 GB.
- Restrictions hit: constrained decoding unsupported on HTP, sampler config must be null (no top-k/top-p); NPU build has a fixed 1024-token KV cache regardless of requested 4000.
- Conflict to note: this blog's 4-6 t/s LiteRT CPU decode vs about 25 (GPU) and 42 (NPU) contrasts with the two academic studies where llama.cpp/XNNPACK CPU decode beats NPU. The difference is the CPU runtime (LiteRT CPU is also the slowest CPU engine in the ExecuTorch paper), not the hardware.

Older Snapdragon data (2024) — [T-MAC, arXiv 2407.00088v2](https://arxiv.org/html/2407.00088v2):
- OnePlus 12 (8 Gen 3), Llama-2-7B-4bit: llama.cpp CPU 1 core 8.2 t/s, Adreno GPU 1.6 t/s, NPU 11.3 t/s. Shows how much the Adreno OpenCL path improved between 2024 and 2026.

Qualcomm vendor claims — [Qualcomm blog, ExecuTorch 1.0 (Oct 2025)](https://www.qualcomm.com/developer/blog/2025/10/bringing-edge-ai-performance-to-pytorch-developers-with-executorch-1-0), [Qualcomm OpenCL backend announcement (Nov 2024)](https://www.qualcomm.com/developer/blog/2024/11/introducing-new-opn-cl-gpu-backend-llama-cpp-for-qualcomm-adreno-gpu):
- Hexagon NPU vs CPU: 30-75% faster load, 2-4x token rate (vendor; model/settings not shown). The llama.cpp OpenCL backend is Adreno-tuned and tested on Snapdragon 8 Gen 1-3, 8 Elite, X Elite.
- Thundercomm RUBIK Pi 3 (QCS6490 board) guide: GPU 9.6 t/s vs CPU 7.2 t/s decode (about 33% faster) **[search snippet only]**. — [Thundercomm docs](https://www.thundercomm.com/rubik-pi-3/en/docs/rubik-pi-3-user-manual/1.0.0-u/Application%20Development%20and%20Execution%20Guide/Framework-Driven%20AI%20Sample%20Execution/llama_cpp)

MNN-LLM (Xiaomi 14, OpenCL GPU; self-reported 2025) — [arXiv 2506.10443](https://arxiv.org/pdf/2506.10443):
- vs llama.cpp GPU: up to 25.3x prefill, 7.1x decode; vs MLC-LLM GPU: 2.8x prefill, 1.7x decode. MLC-LLM has no CPU path. (In the 2026 study above, MNN GPU decode was 33.4 / 12.3 t/s vs llama.cpp GPU 38.9 / 50.3, so the 2025 advantage did not hold against 2026 llama.cpp.)

Apple:
- Metal on base M-series, llama-2-7B, `-ngl 99` (Nov 2023 build, old): M1 108-118 PP / 14.2 TG (Q4_0); M2 146-180 / 21.7-21.9; M3 187 / 21.3; M4 221 / 24.1. — [llama.cpp discussion #4167](https://github.com/ggml-org/llama.cpp/discussions/4167)
- iPhone 17 Pro (A19 Pro), June 2026 blog, decode t/s and peak memory: Gemma 4 E2B — LiteRT-LM 55.4 (641 MB), MLX 47.5 (2,900 MB), llama.cpp 37.8 (3,156 MB), Core ML/ANE 33.4 (1,187 MB). Qwen 3.5 2B — MLX 61.2 (1,279 MB), llama.cpp 39.1 (1,479 MB), Core ML/ANE 27.9 (241 MB). First Core ML load triggers ANE compilation (longer load). Author built the Core ML runtime tested (possible bias); quantization differs per runtime. — [dev.to, john-rocky](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42)
- ANE vs GPU on Mac: ANEMLL about 9 t/s on an 8B model vs MLX GPU 93+ (chip not named); on M4 Max package power 12.7 W (Core ML/ANE) vs 24.7 W (MLX/GPU); Core ML said to add 2-4x overhead on small ops; ANEMLL is beta and partly relies on reverse-engineered APIs **[search snippet only, secondary sources]**. — [insiderllm.com guide](https://insiderllm.com/guides/apple-neural-engine-llm-inference/), [Towards AI](https://pub.towardsai.net/your-mac-is-running-local-llms-on-the-wrong-engine-443b2539247a)
- A 2026 "Inference Arena" comparison on Apple M3 found llama.cpp ahead of MLX on its LLM test and PyTorch MPS more than 3x slower than MLX (relative only, no t/s). — [kvark blog, 19 Apr 2026](https://kvark.github.io/ai/performance/2026/04/19/tales-from-the-inference-land.html)

Android NNAPI / LiteRT:
- NNAPI was deprecated in Android 15; Google's migration guide points to TensorFlow Lite (LiteRT) in Google Play services and optionally the GPU delegate; the Neural Networks HAL remains supported for vendors. — [Android NNAPI Migration Guide](https://developer.android.com/ndk/guides/neuralnetworks/migration-guide), [AOSP NNAPI module](https://source.android.com/docs/core/ota/modular-system/nnapi)
- LiteRT-LM reaches the Hexagon NPU through QNN/HTP with ahead-of-time compiled model builds. — [dev.to, jdshah](https://dev.to/jdshah/what-i-learned-benchmarking-the-same-llm-on-my-phones-npu-gpu-and-cpu-4c80)

Raspberry Pi GPU:
- VideoCore (Pi 4 and Pi 5 VideoCore VII) does not accelerate LLM inference: reports of Vulkan being slower than the Cortex-A76 CPU, garbage output, and a llama.cpp Vulkan build failing to serve models on Pi 5; CPU-only is the practical path. Secondhand/anecdotal sources **[search snippet only]**. — [zhoupingjay notes, Nov 2024](https://zhoupingjay.github.io/notes/20241116_llamapi_update_rpi_videocore/), [ramalama issue #2592](https://github.com/containers/ramalama/issues/2592)
- Pi 5 CPU baselines: about 6 t/s Llama 3.2 1B Q4 (8 GB Pi 5, Ollama); about 4.6 t/s Llama 3.2 3B. A Pi 5 with an external AMD GPU over Vulkan reaches about 40-56 t/s on a 3B model (discrete GPU, not VideoCore) **[search snippet only]**. — [specpicks](https://specpicks.com/reviews/local-ai-on-raspberry-pi-5-ollama-guide), [geerlingguy ollama-benchmark](https://github.com/geerlingguy/ollama-benchmark/issues/1), [Jeff Geerling eGPU post](https://jeffgeerling.com/node/3421)

### Inferences
- Decision rule supported by the 2026 data: on Qualcomm phones, a tuned CPU path is the best decode engine and the best energy-per-token decode engine among lossless-ish (W4, float activation) options; a GPU path is worth it for prefill (2-3x) and for freeing the CPU; an NPU path is worth it only if (a) long prompts dominate (prefill 3-10x CPU at about 1/20 the energy per prefill token) and (b) the product accepts W4A16 static quantization, fixed context and a vendor toolchain.
- A hybrid (NPU or GPU prefill, CPU decode) is what the evidence points to, and is explicitly recommended in reverse form by 2605.27435 for llama.cpp's weak Hexagon path. The right split depends on whether the NPU graph is fully delegated (QNN/GENIE) or op-by-op (llama.cpp Hexagon).
- Implementation cost ranking for a from-scratch Rust engine (inference from restrictions above): CPU kernels (weeks, fully under your control) < Metal or Vulkan/wgpu compute shaders for matmul (weeks to months; per-vendor shader tuning matters — llama.cpp's OpenCL path is 5-30x slower on Mali than ExecuTorch Vulkan for prefill) < Core ML/ANE (model conversion, static shapes, chunking, compile on first load) < QNN/Hexagon (separate export pipeline, calibration data for activation quantization, two graphs for prefill/decode, doubled model size, no custom sampler in some stacks).
- For 8 GB Apple laptops, Metal's advantage is that unified memory gives the GPU the same 68-120 GB/s bandwidth; decode on Metal tracks the bandwidth roofline (section 1). A CPU-only Rust engine on M-series will be bandwidth-limited at the same ceiling for decode but will lose on prefill unless it has a strong GEMM (or uses Accelerate/AMX/SME).
- WebGPU: no measured edge numbers were found this session; by analogy to Vulkan results it should deliver GPU-class prefill but pay per-dispatch overhead in decode.

### Gaps
- No same-device CPU-vs-Metal table for 8 GB base M-series with a current (2026) llama.cpp or MLX build; the #4167 numbers are Metal-only and from 2023.
- No energy-per-token measurements for Apple GPU vs CPU vs ANE on 8 GB machines beyond one M4 Max package-power pair from a secondary source.
- WebGPU (wgpu / WebLLM) tokens/s on edge devices: not found this session.
- MediaTek NeuroPilot / Dimensity NPU LLM numbers: not found. Google Tensor TPU LLM path: none reported in the ExecuTorch paper.
- MLC LLM current per-device tables: not retrieved (only MNN's 2025 comparison against it).
- NPU model load/compile times: neither 2026 NPU study reports them; Qualcomm's "30-75% faster load" is a vendor claim without method.
- Raspberry Pi 5 VideoCore VII: no rigorous tokens/s measurement, only anecdotal reports that it is slower than CPU.
- LiteRT's current official NPU delegate story (beyond QNN on Snapdragon) was not confirmed from Google docs.

## 8. Rust-specific: std::arch, portable SIMD, feature detection, and existing Rust engines

### Takeaway
Stable Rust is sufficient for NEON (incl. dotprod/i8mm via target_feature) and AVX2/AVX-512 kernels with runtime dispatch; RVV is the hole (no stable vector intrinsics, scalable-vector types still a project goal), so RISC-V needs inline asm, a C/asm shim, or autovectorisation. No trustworthy CPU head-to-head of candle/burn/mistral.rs against llama.cpp was found; the one 2026 cross-engine benchmark found flagged correctness problems in the Rust engines' LLM output.

### Cited Findings
- RISC-V target features: "Stabilize 29 RISC-V target features (`riscv_ratified_v2`)" merged 3 Jan 2026 (rust-lang/rust #145948); 20 of them support runtime detection through `is_riscv_feature_detected!`. Whether `v` itself is in the stabilized set was not confirmed. — [rust-lang/rust commit 316a79f](https://rust.googlesource.com/rust/+/316a79f4320bbdfd7fd1eead13ea45f71bc66d5b)
- RISC-V intrinsics in `core::arch::riscv64` remain behind the unstable `riscv_ext_intrinsics` gate (tracking issue #114544) in nightly docs; these are scalar-extension intrinsics, not RVV. — [nightly core_arch riscv64 source](https://doc.rust-lang.org/nightly/src/core/stdarch/crates/core_arch/src/riscv64/mod.rs.html), [tracking issue #114544](https://github.com/rust-lang/rust/issues/114544)
- Scalable vectors (SVE and RVV types) are a Rust 2025H2 project goal with no completed milestones listed at the time of the search. — [Rust project goals 2025H2, scalable vectors](https://rust-lang.github.io/rust-project-goals/2025h2/scalable-vectors.html)
- "Inference Arena" (kvark, Apr 2026) compared PyTorch, MLX, llama.cpp ("GGML"), ONNX Runtime, the author's Vulkan engine Meganeura, and the Rust frameworks Burn (about 32 MB binary), Candle (about 5 MB), Luminal (about 8 MB) on GPUs/Apple M3. Findings: llama.cpp beat MLX on the LLM test on Apple; on Linux/CUDA llama.cpp was about 6x slower than PyTorch; the Rust engines' LLM outputs had loss too far from PyTorch's, so their timings were deemed less meaningful; no tokens/s published; no wgpu engine evaluated. GPU-focused, not a CPU comparison. — [kvark blog, 19 Apr 2026](https://kvark.github.io/ai/performance/2026/04/19/tales-from-the-inference-land.html)
- Anecdotal: a March 2025 r/LocalLLaMA thread reports a pure-Rust candle-based local LLM at "relatively the same speed as llama.cpp" (single user, no method) **[search snippet only]**. — [r/LocalLLaMA thread mirror](https://redlib.ssps.io/r/LocalLLaMA/comments/1jh4s2h/llamacpp_smillar_speed_but_in_pure_rust_local_llm)
- Anecdotal: one blog measured a small model at about 122 t/s with Burn vs about 137 t/s with Ollama (llama.cpp) vs about 50 t/s with Python Transformers; hardware unspecified **[search snippet only]**. — [Medium, mectors](https://mectors.medium.com/ai-explained-llm-performance-slow-python-transformers-fast-golang-rust-but-not-always-e3895f03c760)
- "Ferrox", a pure-Rust GGUF engine (CPU, Metal, CUDA; no llama.cpp bindings), claims to match llama.cpp on Metal — claim is for Metal, not CPU **[search snippet only]**. — [zeli.app story on Ferrox](https://zeli.app/en/story/49180302)

Rust toolchain state **[recalled, not re-fetched]** — verify at [doc.rust-lang.org/core/arch](https://doc.rust-lang.org/core/arch/index.html) and [std::simd](https://doc.rust-lang.org/std/simd/index.html):
- `core::arch::aarch64` NEON intrinsics have been stable since Rust 1.59 (2022); `std::arch::is_aarch64_feature_detected!` stable since 1.60, covering `"dotprod"`, `"i8mm"`, `"sve"` etc. `vdotq_s32` (SDOT) and `vmmlaq_s32` (SMMLA) intrinsics exist but were long gated behind unstable features (`stdarch_neon_dotprod`, `stdarch_neon_i8mm`); their current stable/unstable status as of late 2026 must be checked. Workarounds if still unstable: `asm!` (stable) with `sdot`/`smmla` mnemonics inside a `#[target_feature(enable = "dotprod")]` function, or a small C file compiled with `cc`.
- x86: SSE through AVX2/FMA intrinsics stable since 1.27; AVX-512 intrinsics (including `avx512vnni` `_mm512_dpbusd_epi32`) and AVX-VNNI stabilized in Rust 1.89 (Aug 2025). `is_x86_feature_detected!` is stable.
- `#[target_feature(enable = "...")]` on safe functions (target_feature 1.1) stabilized in 1.86, which removes much `unsafe` boilerplate around multiversioned kernels. Idiomatic dispatch: detect once at startup, store function pointers in a `OnceLock`/static table (crates such as `multiversion` automate this).
- `std::simd` (portable SIMD) is still nightly-only (`#![feature(portable_simd)]`). On stable, the `wide` and `pulp`/`macerator` crates give portable wrappers; none expose SDOT/SMMLA/maddubs/dpbusd/TBL-style ops portably, which are exactly the instructions the quantized kernels need.
- SVE/SME intrinsics are not available in stable `core::arch`; RVV intrinsics are not in `core::arch` at all.
- Existing Rust projects: candle (Hugging Face) has its own CPU backend with optional Accelerate/MKL and reads GGUF quantized weights with a limited set of SIMD dot kernels; mistral.rs is built on candle; burn is backend-generic (ndarray, wgpu/CubeCL, candle, tch); rten is an ONNX runtime with its own portable SIMD abstraction and int8 GEMM kernels (NEON dotprod, AVX2, AVX-512 VNNI); `llama-cpp-2`/`llama_cpp` crates are bindings to llama.cpp.

### Inferences
- A Rust engine using `std::arch` can match llama.cpp's NEON/AVX2 kernels in principle: the intrinsics compile to the same instructions and LLVM is the same backend as clang. The difference between engines is kernel design (interleaving, tiling, threading), not language. The absence of any credible CPU benchmark showing candle/burn at parity on quantized models, plus candle's narrower set of quantized SIMD kernels, suggests existing Rust engines are behind llama.cpp/ik_llama.cpp on CPU prefill — but this is an inference, not a measurement.
- RVV plan for a Rust engine: write scalar code that LLVM autovectorises (`-C target-feature=+v`), and for the one hot int8 dot kernel use `asm!` or a C intrinsics shim; RVV edge hardware (K1: about 8 t/s on a 1.1B Q4 model) is slow enough that this is the lowest-priority target.
- Suggested implementation order for a Rust engine, derived from sections 1-7:
  1. Scalar reference kernels + correctness tests against llama.cpp outputs for one format (Q4_0-style 32-weight blocks with fp16 scale; int8 block-quantized activations).
  2. Decode mat-vec: NEON+SDOT and AVX2 (maddubs/madd) kernels, runtime-dispatched. This sets tokens/s on every target.
  3. Thread pool: big cores only, pinned, row-chunked work with an atomic chunk counter; separate thread counts for prefill and decode.
  4. Load-time (or file-format) row interleaving (4 rows NEON, 8 rows AVX2) + int8 GEMM for prefill; expect 2-4x PP for non-Q4_0 formats (ik data) and 5-10x PP:TG ratio.
  5. KV-cache/prompt-cache reuse (cheapest prefill win), then attention/RMSNorm/softmax tidy-ups only if a profile shows them above a few percent.
  6. i8mm (SMMLA 2x2) and AVX-VNNI variants; then SME2 if targeting M4/2025+ Arm cores (possibly by linking KleidiAI rather than hand-writing, since SME intrinsics are not in stable Rust).
  7. Only if targeting 2-bit or ternary models: TBL/PSHUFB LUT kernels (T-MAC/TL1 style).
  8. GPU: Metal (Apple) or wgpu/Vulkan compute for prefill first; keep decode on CPU on phones. NPU last, and only via vendor stacks (QNN, Core ML) for fixed-shape product builds.

### Gaps
- No controlled CPU benchmark (same GGUF, same quant, same threads, same device) of candle, mistral.rs, burn, or rten against llama.cpp was found. All Rust-vs-llama.cpp CPU claims above are anecdotal.
- Current stabilization status of `vdotq_s32` / `vmmlaq_s32` in `core::arch::aarch64` on stable Rust (late 2026) was not verified this session — this directly affects whether the SDOT kernel can be written without `asm!`.
- Whether the `v` target feature and `is_riscv_feature_detected!("v")` are in the Jan 2026 stabilized set was not confirmed.
- No measured numbers for wgpu-based Rust LLM engines (burn-wgpu, others) on edge GPUs were found.
- rten, candle and mistral.rs repository details are from memory; their 2026 kernel coverage (e.g. whether candle added interleaved GEMM or i8mm paths) was not checked.
