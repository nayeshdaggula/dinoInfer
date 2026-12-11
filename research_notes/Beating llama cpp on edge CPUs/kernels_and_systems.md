# Low-level CPU kernels and systems techniques for low-bit LLM inference on edge hardware (2024-2026)

Notes on reading: every number carries device / model / bit width / threads where the source gives them. "t/s" = tokens per second. Items under "Inferences" are mine, not the sources'. Several pages were read through a summarising fetch tool; numbers that live only in figures (not text) were not recoverable and are listed under Gaps.

## 1. Lookup-table matmul for low-bit weights (T-MAC, bitnet.cpp, follow-ups)

### Takeaway
LUT kernels are a clear win at 1-2 bits (roughly 2-6x over llama.cpp) but shrink to about 1.3x single-thread at 4 bits and to roughly 1.1x multi-threaded on a high-bandwidth machine; once decode is memory-bound, the kernel type stops mattering and only bytes-per-weight does. For a 4-bit/8-bit sdot engine, LUT is not an obvious upgrade unless the engine also moves to 2-bit or ternary weights.

### Cited Findings

Mechanism (T-MAC)
- Bit-serial: a b-bit weight matrix is split into b one-bit matrices; the product is the sum of one-bit products scaled by 2^i, so one kernel serves any bit width and cost grows linearly with bits. — [T-MAC paper](https://arxiv.org/html/2407.00088v2)
- One-bit weights are grouped g=4; for each group of 4 activations a 16-entry table of all signed sums is precomputed; weight nibbles become table indices. Lookups are done in-register with NEON `TBL` (`vqtbl1q_u8`) and AVX2 `PSHUFB` (`_mm256_shuffle_epi8`). — [T-MAC paper](https://arxiv.org/html/2407.00088v2)
- Supporting tricks: table quantization to int8 with a scale, mirror consolidation (store half the table, negate for the rest), tiling to reuse tables across output rows, weight permutation and interleaving so loads are sequential. Optional "fast aggregation" with averaging instructions (`vrhaddq_u8`, `_mm256_avg_epu8`) is lossy: NMSE rises about 2.5x, WikiText2 PPL 5.96 -> 6.38 on Llama-2-7B 4-bit. — [T-MAC paper](https://arxiv.org/html/2407.00088v2)

T-MAC measured numbers
- Single-thread GEMV kernel speed-up over llama.cpp, maxima across devices: 11.2x (1-bit), 5.8x (2-bit), 4.7x (3-bit), 3.1x (4-bit). Paper headline: up to 6.6x, average 3.6x at kernel level. — [T-MAC paper](https://arxiv.org/html/2407.00088v2)
- Multi-thread GEMV is described by the authors as "primarily limited by memory bandwidth". Multi-thread batched matmul (seq len 256, 2-bit): up to 4.0x on Raspberry Pi 5, 5.3x on Jetson AGX Orin, 5.3x on Surface; only 2.0x (1-bit) on M2 Ultra because llama.cpp uses Apple's AMX coprocessor via Accelerate there. — [T-MAC paper](https://arxiv.org/html/2407.00088v2)
- End-to-end, Llama-2-7B 4-bit, M2 Ultra, 1 thread: llama.cpp 5.65 t/s, T-MAC 7.34 t/s (1.30x), T-MAC with lossy fast aggregation 8.97 t/s. — [T-MAC paper, Table 4](https://arxiv.org/html/2407.00088v2)
- End-to-end multi-thread on M2 Ultra: 1.1x, 2.3x, 1.7x over llama.cpp across the three test models (Llama-2-7B 4-bit, Llama-2-7B 2-bit, BitNet-3B; the text does not map numbers to models explicitly). Single-thread on Raspberry Pi 5: 2.8x, 6.7x, 5.8x. — [T-MAC paper](https://arxiv.org/html/2407.00088v2)
- BitNet-b1.58-3B: 30 t/s on 1 core and 71 t/s on 8 cores of M2 Ultra; 11 t/s on Raspberry Pi 5. — [T-MAC paper](https://arxiv.org/abs/2407.00088)
- Jetson AGX Orin, Llama-2-7B 2-bit: llama.cpp CPU 7.08 t/s at 15.0 W (2.12 J/token); llama.cpp GPU 20.03 t/s at 30.8 W (1.54 J/token); T-MAC CPU 15.62 t/s at 10.4 W (0.66 J/token). — [T-MAC paper, Table 5](https://arxiv.org/html/2407.00088v2)
- Energy on M2 Ultra multi-thread vs llama.cpp: -20.6% (7B 4-bit), -61.2% (7B 2-bit), -51.3% (BitNet-3B). — [T-MAC paper](https://arxiv.org/html/2407.00088v2)
- T-MAC vs accelerators, Llama-2-7B (t/s): Surface Laptop 7 (Snapdragon X Elite) 4-bit: T-MAC 21.63, llama.cpp CPU 10.64, NPU 10.40; 2-bit: T-MAC 31.83, llama.cpp 9.39. OnePlus 12 (Snapdragon 8 Gen 3) 4-bit: T-MAC 10.19, llama.cpp CPU 8.24, llama.cpp GPU 1.60, NPU 11.30; 2-bit: T-MAC 16.62, llama.cpp 6.95. Jetson Orin NX 4-bit: T-MAC 7.53, llama.cpp CPU 3.97, GPU 14.76. — [T-MAC paper, Table 7](https://arxiv.org/html/2407.00088v2)
- Conflict: the T-MAC README (as reported by search) gives Llama-2-7B 4-bit on Surface Laptop 7 as 12.6 t/s at 2 threads and 18.7 t/s at 4 threads, and BitNet-3B as 20 t/s (1 core) / 48 t/s (4 cores); the paper's Table 7 gives 21.63 t/s without a thread count in the extracted text. — [T-MAC README mirror](https://awesome.ecosyste.ms/projects/github.com%2Fmicrosoft%2FT-MAC); [T-MAC paper](https://arxiv.org/html/2407.00088v2)
- Microsoft's blog claims T-MAC matches llama.cpp's Pi 5 generation rate with 1/4 to 1/6 of the cores. — [Microsoft Research blog](https://www.microsoft.com/research/blog/advances-to-low-bit-quantization-enable-llms-on-edge-devices/)
- T-MAC's device table lists (theoretical) memory bandwidth: M2 Ultra 819.2 GB/s, Raspberry Pi 5 17.1 GB/s, Jetson AGX Orin 204.8 GB/s, Surface Book 3 (i5-1035G7) 58.2 GB/s. — [T-MAC paper, Table 2](https://arxiv.org/html/2407.00088v2)

bitnet.cpp (ternary only)
- Kernels: I2_S = 2 bits/weight, multiply-add based, lossless for BitNet b1.58; TL1 = element-wise LUT over 2 weights per 4-bit index (2 bpw); TL2 = 3 weights per 5 bits (4-bit index + sign, 1.67 bpw) with mirror consolidation. Element-wise LUT allows non-integer bits per weight, which bit-serial T-MAC cannot. — [Bitnet.cpp paper](https://arxiv.org/html/2502.11880v1)
- Intel i7-13700H, unlimited threads, 3.8B model (t/s): llama.cpp Float16 5.85, Q4_0 16.33, T-MAC 18.12, llama.cpp TQ1_0 26.59, TQ2_0 33.19, TL1_0 17.91, TL2_0 35.43, I2_S 35.04. 700M model: Q4_0 67.57, T-MAC 76.29, TQ2_0 123.94, TL2_0 126.99, I2_S 125.37. — [Bitnet.cpp paper, Table 7](https://arxiv.org/html/2502.11880v1)
- Apple M2 Ultra, 3.8B model (t/s): Float16 28.31, Q4_0 71.89, T-MAC 91.84, TQ1_0 73.14, TQ2_0 88.66, TL1_0 90.73, TL2_0 92.12, I2_S 91.65. 7B: Q4_0 39.47, T-MAC 53.37, TL2_0 55.42, I2_S 54.74. — [Bitnet.cpp paper, Table 7](https://arxiv.org/html/2502.11880v1)
- Stated speed-ups: I2_S up to 6.25x over Float16; TL2_0 up to 2.32x over T-MAC on the i7 and 1.19x on M2 Ultra. — [Bitnet.cpp paper](https://arxiv.org/html/2502.11880v1)
- On the i7-13700H, throughput saturates at about 4 threads and the throughput and bandwidth curves are "nearly identical"; TL2_0 (1.67 bpw) keeps scaling to 5 threads while T-MAC (2 bpw) declines, i.e. the denser format reaches the memory-bound state later. — [Bitnet.cpp paper](https://arxiv.org/html/2502.11880v1)
- Earlier tech report: bitnet.cpp vs llama.cpp speed-ups 2.37x-6.17x on x86 and 1.37x-5.07x on ARM; energy reductions 55.4%-70.0% (ARM) and 71.9%-82.2% (x86); 100B BitNet at 5-7 t/s on a single CPU. — [1-bit AI Infra Part 1.1](https://arxiv.org/html/2410.16144v2)

Follow-ups (existence confirmed, not read in depth)
- T-MAN (Nov 2025): unified table lookup for end-to-end low-bit inference on NPUs. — [T-MAN](https://arxiv.org/html/2511.11248v1)
- Vec-LUT (Dec 2025): vector table lookup for parallel ultra-low-bit inference on edge devices. — [Vec-LUT](https://arxiv.org/html/2512.06443v1)

### Inferences
- LUT cost is linear in bit width (4 bit-planes at 4-bit), so its advantage over a multiply-based sdot kernel falls from ~6-11x at 1 bit to ~1.3x end-to-end at 4 bits single-threaded (M2 Ultra) and about 1.1x multi-threaded. The crossover against a well-tuned sdot/i8mm kernel is therefore somewhere between 3 and 4 bits; T-MAC's baseline was 2024 llama.cpp, which has since gained i8mm and KleidiAI kernels, so the 4-bit margin today is probably smaller.
- In bitnet.cpp's own tables the multiply-based I2_S kernel equals the LUT kernels (35.0 vs 35.4 t/s on i7; 91.7 vs 92.1 on M2 Ultra). That is direct evidence that once multi-threaded, the kernel style is irrelevant and bytes read per token decides throughput. LUT does not help a memory-bound 8-bit decode at all.
- LUT is worth implementing for this engine only if (a) a 2-bit/ternary format is on the roadmap, or (b) the target is single-thread or few-thread energy-limited decode on slow cores (Pi 5, phone efficiency budget), where T-MAC's "same speed with a quarter of the cores" result is the real prize.

### Gaps
- Per-device, per-bit kernel curves in T-MAC are figures only; I could not extract e.g. the exact 4-bit speed-up on Pi 5.
- No independent replication of T-MAC numbers found; all are self-reported by Microsoft.
- No source compares T-MAC against llama.cpp with i8mm/KleidiAI/SME2 kernels enabled.
- T-MAN and Vec-LUT numeric results not extracted.

## 2. ARM and x86 instruction sets (dotprod, i8mm, SVE2, SME2, VNNI, AMX) and KleidiAI

### Takeaway
On ARM, i8mm (`smmla`) is the cheap, widely available step up from sdot (documented as 2x the per-instruction throughput), and SME2 gives a measured ~1.5x for both prefill and decode on one C1-Pro core in llama.cpp; x86 VNNI gains were not found with clean numbers.

### Cited Findings
- llama.cpp + KleidiAI on an SME2 Android phone, Llama-3.2-3B Q4_0, 1 thread pinned to an Arm C1-Pro core: SME2 on 12.3 t/s prompt / 9.1 t/s generation; SME2 off (falls back to i8mm/dotprod micro-kernels) 7.9 / 5.9 t/s. That is ~1.56x and ~1.54x (ratios computed by me from the page's numbers). — [Arm learning path: SME2 in llama.cpp](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/run_llm/)
- KleidiAI in llama.cpp is enabled with `GGML_CPU_KLEIDIAI`; kernel selection order is SME2 -> I8MM -> DotProd; SME can be toggled at run time with `GGML_KLEIDIAI_SME`. — [Arm learning path: KleidiAI integration](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/kleidiai_integration/)
- Arm's i8mm work in llama.cpp targets the Q4_K and Q6_K matmul kernels with a 2x2 tile: two rows of x and two columns of y are zipped so two `smmla` instructions produce four dot products. Measured on Neoverse-N2 (server core); the blog shows the uplift only in a figure. — [Arm blog: optimize llama.cpp with i8mm](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/optimize-llama-cpp-with-arm-i8mm-instruction)
- MNN-LLM states `smmla` has twice the throughput of `sdot` and repacks weights at load time for it; its tile sizes (e_p/h_p/l_p) are ARM sdot 12/8/4, ARM i8mm 10/8/8, x86 AVX2 4/8/4, AVX-512 4/64/4. — [MNN-LLM paper](https://arxiv.org/html/2506.10443v1)
- Arm claims up to 6x faster response for Gemma 3 with SME2 through XNNPACK (vendor claim, not llama.cpp, not tokens/s). — [Arm SME2 page](https://www.arm.com/technologies/sme2/accelerate-on-device-ai)
- SME2 availability: Apple M4 has it; Arm's FAQ lists iPhone 17 (A19) and an Arm blog lists iPhone 16 (A18) as SME2 devices; Arm's Lumex C1-Ultra and C1-Pro cores include SME2; Exynos 2600 confirmed to ship with SME2. — [Android Authority](https://www.androidauthority.com/arm-sme2-cpus-android-3575038/); [Arm SME2 page](https://www.arm.com/technologies/sme2); [Arm "get ready for SME"](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/get-ready-for-sme); [Notebookcheck on Exynos 2600](https://www.notebookcheck.net/Arm-confirms-Exynos-2600-will-support-SME2-at-launch.1224328.0.html)
- Conflict: whether A18 has SME2 is disputed in forum discussion (M4 is ARMv9.2 while SME2 is nominally v9.4). — [AnandTech forum thread](https://forums.anandtech.com/threads/apple-silicon-soc-thread.2587205/page-283)
- Snapdragon 8 Elite generations: only tipster-level reports (one says SME1 + SVE2 without SME2); treat as unconfirmed. — [WCCFtech](https://wccftech.com/snapdragon-8-elite-gen-2-and-dimensity-9500-to-support-arm-sme-next-year/)
- On Qualcomm NPUs, llama.cpp uses only the vector unit (HVX) while QNN maps large matmuls to the matrix unit (HMX); at N=1024 QNN's matmul takes 28.9-48.0x fewer cycles. — [Is Your NPU Ready for LLMs? (2026)](https://www.alphaxiv.org/abs/2607.05475)
- x86: llama.cpp uses VNNI (`VPDPBUSD`) by default where available. — [OpenBenchmarking llama.cpp page](https://openbenchmarking.org/test/pts/llama-cpp&eval=6ec440762e0ebc1af4c8a53ca2fae5a7403dd9fd)
- x86: a llama.cpp PR on Ryzen 9 9950X (Zen 5, AVX512-VNNI, desktop) reports ~21% faster Q4_0 prompt processing from an accumulation-pattern change, with generation flat. — [llama.cpp PR #12773 mirror](https://gb.xjqchip.workers.dev/ggml-org/llama.cpp/pull/12773)

### Inferences
- The SME2 result (1.5x on decode at one thread) shows 3B Q4_0 decode on a single phone core is compute-bound; with more threads the gain should shrink toward the bandwidth ceiling. SME2 is shared hardware on some designs, so multi-thread scaling may not be linear (not verified by a source here).
- The Zen 5 PR (prefill +21%, generation flat) is consistent with x86 desktop/laptop decode already being bandwidth-bound at Q4_0 with many threads; faster int8 instructions mostly buy prefill there.
- For this engine: adding an i8mm path with a 2-row tile is low-risk (every ARMv8.6+/v9 phone core, Apple M2+). SME2 needs a separate streaming-mode kernel or KleidiAI as a dependency; Accelerate already uses Apple's matrix unit for prompt batches.

### Gaps
- No clean published sdot-vs-i8mm tokens/s on phone or Pi-class hardware (Pi 5's Cortex-A76 has dotprod but not i8mm; I did not find a source to cite for that).
- No measured AVX2 `maddubs` vs AVX-VNNI `dpbusd` number on Alder/Meteor/Lunar Lake or Zen 4 found. No source found on AMX in laptops.
- No SVE2 LLM kernel measurements on phones found.
- KleidiAI gains in ExecuTorch and MNN: only vendor blog titles found, numbers not extracted.

## 3. Memory system: bandwidth, thread scaling, prefetch, huge pages, layout

### Takeaway
Measured usable bandwidth is far below "theoretical" figures (Pi 5: ~12-14 GB/s measured vs 17.1; Snapdragon 8 Gen 3: 40-45 GB/s per processor vs 68), and on the Pi 5 even a 0.5B Q4_0 model stops scaling at 2 threads and gets 19% slower at 4. Choosing the decode thread count separately from the prefill thread count is the single cheapest win.

### Cited Findings
- Raspberry Pi 5 (2 GB), llama.cpp, Qwen2.5-0.5B Q4_0, threads unpinned: prompt 512 = 93.5 / 173.7 / 233.2 / 289.9 t/s and generation = 32.4 / 33.8 / 29.4 / 27.3 t/s at 1/2/3/4 threads. Decode knee is 2 threads; 4 threads is 19.4% slower than the peak; prefill scales 3.10x at 4 threads. Fitted bandwidth 11.82 GB/s. — [Arm learning path: decode roofline, thread sweep](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/)
- Same source: decode speed is modelled as bandwidth / bytes read per token; the 0.5B model is 2.68x smaller than the 1.5B and decodes 2.75x faster. — [Arm learning path: decode roofline](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/)
- Pi 5 sustained read ceiling about 13.8 GB/s single-thread; read throughput falls with threads: 13.7 (1T), 12.7 (2T), 10.5 GB/s (4T); copy falls from 10.3 to 6.5 GB/s. Measured with Arm's own kernels, not STREAM. — [Arm learning path: measure bandwidth](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/measure-bandwidth/)
- Pi 5 theoretical: 17.1 GB/s. — [T-MAC paper, Table 2](https://arxiv.org/html/2407.00088v2)
- Snapdragon 8 Gen 3: theoretical 68 GB/s, maximum achievable ~61.9 GB/s; any single processor (CPU, GPU or NPU) reaches 40-45 GB/s in decode; GPU+NPU together reach 59.5 GB/s. Snapdragon 8 Elite has the same bandwidth, and decode did not get faster on it. — [HeteroInfer (v2)](https://arxiv.org/html/2501.14794v2)
- Recent Snapdragon phones (OnePlus 15 class): DDR read 57-60 GB/s for CPU and GPU, 39.7 GB/s for the NPU; cached read 480-536 GB/s CPU vs 178-288 GB/s NPU; CPU cluster L2 12 MB vs NPU 1 MB. — [Is Your NPU Ready for LLMs? (2026)](https://www.alphaxiv.org/abs/2607.05475)
- LPDDR5X quoted at ~58 GB/s. — [MNN-LLM paper](https://arxiv.org/html/2506.10443v1)
- Intel i7-13700H: "less than 100 GB/s" and throughput saturates at ~4 threads; M2 Ultra "exceeding 800 GB/s". — [Bitnet.cpp paper](https://arxiv.org/html/2502.11880v1)
- Apple chose the GPU for its Core ML Llama 3.1 8B deployment on M1 Max explicitly because the model is memory-bandwidth bound. — [Apple ML Research: On-device Llama 3.1 with Core ML](https://machinelearning.apple.com/research/core-ml-on-device-llama)
- Weight layout: T-MAC permutes and interleaves weights so each tile is a sequential load; MNN-LLM repacks weights at load time into its tile format and says this beats llama.cpp's layout for prefill. — [T-MAC paper](https://arxiv.org/html/2407.00088v2); [MNN-LLM paper](https://arxiv.org/html/2506.10443v1)
- Linux THP documentation (5.x-era) says THP applies to anonymous memory and tmpfs/shmem, not ordinary file-backed mappings. — [kernel.org THP docs](https://www.kernel.org/doc/html/v5.15/admin-guide/mm/transhuge.html)

### Inferences
- The Pi 5 result contradicts the assumption "4-bit decode is compute-bound" on that board: a 400 MB Q4_0 model is already bandwidth-limited at 1-2 Cortex-A76 threads. On Pi-class hardware the 4-bit lever is fewer bytes per token (denser format, skipping work), not a faster kernel. On phones and Apple silicon (40-60+ GB/s, faster cores) 4-bit decode of 1-4B models is more plausibly compute-bound at low thread counts, matching the SME2 measurement in section 2.
- Throughput falling when threads are added past the knee means a thread pool on "all fast cores" is wrong for decode on bandwidth-poor boards. A one-time calibration (as MNN-AECS does, section 4) that picks separate thread counts for prefill and decode is cheap to build.
- Given the kernel THP docs, mmap'd weight files will not get huge pages; getting them would require copying weights into anonymous memory with `MADV_HUGEPAGE`, which gives up the page-cache sharing and instant-load benefits of mmap. Benefit is unmeasured in any source I found.
- NUMA is not a factor on single-socket edge SoCs (no source needed; the only NUMA material found is for Neoverse servers).

### Gaps
- No published STREAM numbers found for Pi 5, Snapdragon 8 Gen 3/8 Elite, or Apple M-series by thread count.
- No measurements found for software prefetch, non-temporal/streaming loads, THP, or `madvise` settings in LLM decode on edge devices.
- No measurement found of interleaving per-block scales with weights vs storing them separately.

## 4. Scheduling: big.LITTLE, affinity, thermal, energy per token

### Takeaway
Fewer, well-chosen cores beat "all cores": MNN-AECS shows 2 big cores in one cluster match 4-core decode speed within a few percent at about 25-40% less energy, and llama.cpp using all 8 cores was half the speed at more than twice the energy per token.

### Cited Findings
- Huawei Mate 40 Pro, Qwen2.5-1.5B 4-bit, decode: llama.cpp on 8 cores 10.2 t/s, 8.8 W, 860 mJ/token; MNN on 4 cores (two upper clusters) 21.7 t/s, 8.7 W, 403 mJ/token; MNN-AECS on 2 cores in one cluster 20.6 t/s, 6.2 W, 300 mJ/token. Savings are attributed to idle clusters dropping frequency. — [MNN-AECS paper](https://arxiv.org/html/2506.19884v1)
- iPhone 12, Qwen2.5-1.5B 4-bit: llama.cpp 2 threads 15.3 t/s, 955 mJ/token; MNN 4 threads 27.6 t/s, 871 mJ/token; MNN-AECS 1 thread 31.5 t/s, 506 mJ/token (energy column inferred from text by the summariser). — [MNN-AECS paper](https://arxiv.org/html/2506.19884v1)
- Tuned decode selections: 2 big cores on Mate 40 Pro, Honor V30 Pro, Galaxy A56 and Xiaomi 15 Pro (2 Oryon cores at 4.32 GHz); 1 X4 + 1 A720 on Meizu 21; 1 thread on iPhone 12; 2 threads on iPhone 15. Other engines used 4-8 cores. — [MNN-AECS paper](https://arxiv.org/html/2506.19884v1)
- Method: one-off tuning after install; stage 1 finds the fastest config adding big cores first (efficiency cores never considered); stage 2 searches nearby configs with a power heuristic and rejects anything more than 8% slower. Prefill gets its own config. — [MNN-AECS paper](https://arxiv.org/html/2506.19884v1)
- Results: ~23% less energy than stock MNN with no slowdown (7 devices, 4 datasets; range 10%-42%); 39-78% less energy and 12-363% faster decode than llama.cpp, ExecuTorch, mllm and MediaPipe on average. — [MNN-AECS paper](https://arxiv.org/html/2506.19884v1)
- Affinity: Android allows binding with `sched_setaffinity`; iOS exposes no affinity, only thread count. — [MNN-AECS paper](https://arxiv.org/html/2506.19884v1)
- Thermal: CPU temperature can reach ~80 C during LLM inference and trigger throttling; the authors cool phones below 40 C and keep battery above 50% before each test. — [MNN-AECS paper](https://arxiv.org/html/2506.19884v1)
- MNN-LLM measures each core's capability at start-up and splits work in proportion (static weighted split rather than uniform) for 1 prime + 3 performance layouts such as Snapdragon 8 Gen 3; no numeric gain is given in the text. — [MNN-LLM paper](https://arxiv.org/html/2506.10443v1)
- CPU frequency tuning alone cut energy per token by up to 39.7% in decode and 23.7% in prefill on Snapdragon phones. — [Is Your NPU Ready for LLMs? (2026)](https://www.alphaxiv.org/abs/2607.05475)
- Arm's Pi 5 guidance: "always set -t explicitly"; use the decode knee for chat, all cores for long prompts. — [Arm learning path: decode roofline](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/)

### Inferences
- An install-time or first-run calibration that sweeps (cluster, thread count) for decode and prefill separately is a small amount of code and is the best-evidenced scheduling win. The engine's "persistent pool on fast cores" should support a smaller active subset for decode.
- A capability-weighted static split (MNN-LLM) suits heterogeneous prime+performance clusters; no source found comparing it against work stealing.

### Gaps
- No quantified data on sustained (10+ minute) thermal throttling curves for LLM decode on phones.
- No source on Android affinity being blocked for third-party apps in practice; MNN-AECS reports it working via `sched_setaffinity`.
- No work-stealing vs static-split comparison found.

## 5. Compressed weights with fast decode (entropy coding)

### Takeaway
Published entropy-coding results either target FP16 weights with hardware decoders (Huff-LLM) or decode everything up front at load time (EntroLLM); I found no source demonstrating on-the-fly CPU entropy decode that beats reading uncompressed 4-bit weights from DRAM.

### Cited Findings
- Huff-LLM: Huffman-codes FP16 weights (sign kept raw, remaining bits split into groups of 5/5/5) with a hardware decoder; evaluated by simulation and an FPGA prototype: model size down up to 32%, latency down up to 31%, energy down up to 26%, memory-bandwidth requirement down 15-32%. Entropy of Llama-3-8B FP16 weights is 10.54 bits/parameter. — [Huff-LLM](https://arxiv.org/pdf/2502.00922)
- EntroLLM: per-layer mixed (unsigned symmetric / asymmetric) quantization followed by Huffman coding. Effective bits after Huffman: uint8 -> 5.58 (phi3-mini), 5.92 (smolLM-1.7B), 5.84 (Mistral-7B); uint4 -> 1.39, 1.57, 1.62. Storage savings up to 30% vs uint8 and 65% vs uint4. — [EntroLLM](https://arxiv.org/html/2505.02380v3)
- EntroLLM decodes all weights up front ("only once per sequence"), in parallel across threads split along tensor boundaries: phi3-mini on Jetson P3450 with 4 CPU threads takes 6.66 s (uint8) or 1.66 s (uint4). — [EntroLLM](https://arxiv.org/html/2505.02380v3)
- EntroLLM reports per-token generation latency 0.083 s -> 0.063 s (uint8) and 0.062 s -> 0.025 s (uint4) with Huffman, summarised as 31.9%-146.6% faster on memory-bandwidth-limited devices. — [EntroLLM](https://arxiv.org/html/2505.02380v3)

### Inferences
- EntroLLM's numbers need caution. If weights are fully decoded before inference, generation should read the same bytes as without Huffman, so a 2.5x per-token speed-up is not explained by the described mechanism; and 1.4-1.6 bits of entropy for 4-bit weights implies a far more peaked distribution than a well-fitted 4-bit quantizer normally leaves (a quantizer that spreads values evenly over 16 levels leaves little to save). Treat the 65% saving as specific to their quantizer, not as what a tuned 4-bit format would yield.
- For this engine's regime: 8-bit decode is bandwidth-bound, so a ~30% size cut would only help if decode ran at many GB/s per core inside the matvec loop; none of the sources demonstrate that on CPU. The safer route to fewer bytes per token at 8-bit is a lower fixed bit width (5-6 bit) the kernel can consume directly.
- Entropy coding is clearly useful for download and on-disk size, with decode at load time, at the cost of losing zero-copy mmap.

### Gaps
- No CPU decode throughput (GB/s) for rANS/tANS/Huffman over quantized LLM weights found; no source answers "is decode ever faster than reading uncompressed" for CPU inference.
- ZipNN, "ECQ" and rANS-coded GGUF variants were not found or not read; no claims made about them.
- No measurement of achievable entropy savings on standard GGUF Q4_0/Q4_K or block-32-with-scale formats.

## 6. Models larger than RAM

### Takeaway
Plain mmap paging is the slow path (377 MB/s observed vs 2.8 GB/s from explicit large overlapped reads on the same NVMe); the designs that work read large contiguous chunks explicitly, keep a hot set pinned, and overlap I/O with compute. MoE models are the favourable case because bytes touched per token are a small fraction of the file.

### Cited Findings
- "LLM in a flash" (Apple): keeps ~50% of the model in DRAM and loads predicted-active FFN neurons from flash using a sliding window over recent tokens plus row-column bundling. Claims 4-5x (CPU) and 20-25x (GPU) over naive loading (ACL version); arXiv v3 says up to 4x CPU, 7x Metal, 20x NVIDIA. — [ACL Anthology](https://aclanthology.org/2024.acl-long.678); [arXiv v3](https://arxiv.org/html/2312.11514v3)
- M1 Max 1 TB SSD: over 6 GiB/s for a 1 GiB sequential uncached read; 6.1 GB/s dense vs 1.25 GB/s sparse reads, 2.25 GB/s with bundling; reads need to be 32 KiB or larger and spread over many threads (32 used). — [LLM in a flash, arXiv v3](https://arxiv.org/html/2312.11514v3)
- Per-token latency on CPU (I/O / memory management / compute / total, ms): OPT-6.7B naive 2196/0/986/3182 vs full method 105/58/506/669; Falcon-7B 2295/0/800/3095 vs 161/92/453/706; Llama-2-7B 2166/0/929/3095 vs 279/152/563/994. — [LLM in a flash, arXiv v3](https://arxiv.org/html/2312.11514v3)
- The method depends on ReLU-style FFN sparsity (OPT ~97%, relufied Falcon ~95%, FATReLU Llama 2 ~90%); it covers single-batch decode only, and sparse runs use more total energy because they take longer. OS block cache hit rate is near zero with rolling layer access. — [LLM in a flash, arXiv v3](https://arxiv.org/html/2312.11514v3)
- UFS 4.0 is quoted at about 450 MB/s to 3 GB/s vs ~58 GB/s for LPDDR5X (DRAM 19-130x faster). — [MNN-LLM paper](https://arxiv.org/html/2506.10443v1)
- MNN-LLM keeps embeddings on flash (saves ~2.18 GB DRAM for Qwen2-7B at a decode cost of about 1.4 per ten thousand) and spills old KV cache to flash, prefetching it during the MLP/QKV phases. — [MNN-LLM paper](https://arxiv.org/html/2506.10443v1)
- llama.cpp MoE disk-offload RFC, Apple M3 Pro 36 GB, Qwen3-30B-A3B Q6_K, Metal, LRU pool of expert slots filled with `pread`: fully resident 38.1 t/s at ~27.2 GiB wired; 64 slots 27.5 t/s saving ~11.1 GiB; 32 slots 22.1 t/s saving ~16.6 GiB; 8 slots 12 t/s saving ~20.9 GiB. Reported 13 t/s on an M1 Pro 16 GB. Requires `--no-mmap`. — [llama.cpp discussion #23324](https://github.com/ggml-org/llama.cpp/discussions/23324)
- Same thread, Windows desktop (i7-8700K, 32 GB RAM, NVMe 2.98 GB/s), GLM-4.5-Air Q4_K_M 73.5 GB: baseline mmap 0.43 t/s; 12-worker async read pool 0.66 t/s; with I/O-compute overlap 0.68; with first expert blocks pinned in VRAM 0.75. Explicit 16 MiB overlapped reads hit ~2.80 GB/s vs 377 MB/s via mmap paging; ~4.13 GB read per token; pinning 24 GiB on a 32 GB machine collapsed to 0.12 t/s under memory pressure. — [llama.cpp discussion #23324](https://github.com/ggml-org/llama.cpp/discussions/23324)
- Same thread, CPU path on M1 MacBook Air 16 GB (Accelerate), Qwen3-30B-A3B f16 experts: at 75% expert cache hit rate, 2.92 t/s sequential vs 3.81 t/s with next-layer I/O pipelined; at 100% hits 4.46 t/s. Expert pinning hit rates: random 6%, text-calibrated 42%, calibrated + LRU 56%, oracle top-32 88%. SLRU gave no gain over LRU. — [llama.cpp discussion #23324](https://github.com/ggml-org/llama.cpp/discussions/23324)
- Research on SSD-backed MoE on edge: FlashMoE (ML-based cache replacement combining recency and frequency); a caching-scheduling co-design claiming to move on-device MoE from I/O-bound to compute-bound (tested with a 2 GB/s NVMe); and a counter-paper arguing SSD offloading of expert weights is harmful for energy efficiency during decode. — [FlashMoE](https://arxiv.org/html/2601.17063v1); [arXiv 2601.21198](https://arxiv.org/pdf/2601.21198); [SSD offloading considered harmful](https://arxiv.org/pdf/2508.06978)

### Inferences
- For a dense model larger than RAM, each token must touch every weight, so throughput is bounded by storage GB/s divided by the non-resident bytes: at ~1-3 GB/s (UFS 4.0 / NVMe) and several GB missing, that is well under 1 t/s. Only sparsity (LLM in a flash) or MoE routing changes this.
- The mmap-vs-explicit-read gap (377 MB/s vs 2.8 GB/s) suggests an mmap-based engine should, for over-RAM models, switch cold tensors to explicit large reads on a helper thread one layer ahead, rather than tune `madvise`.

### Gaps
- A Hugging Face "MoE expert streaming" (2026) article was not found; the closest material is the llama.cpp RFC and the papers above.
- No measurements on phone UFS storage under LLM workloads beyond MNN-LLM's quoted range; no Android low-memory-killer behaviour data.
- llama.cpp mmap behaviour under memory pressure on Linux/Android: only anecdote in the RFC thread (resident share drops when idle, rises during chat).

## 7. Heterogeneous execution on phones: CPU vs GPU vs NPU

### Takeaway
The 2025-2026 evidence splits cleanly by phase: NPUs win compute-bound prefill by a wide margin (1,000+ t/s for 1.5-1.8B models), while a good CPU engine is competitive or best for memory-bound decode of 1-4B models (55.7 t/s CPU vs 23.0 t/s NPU on the same phone). CPU-only is credible for generation; it is not for long-prompt time-to-first-token.

### Cited Findings
- OnePlus 15, Qwen2.5-1.5B, 4-bit weights, 256-token workloads: Qualcomm GENIE on NPU prefill 1,463.7 t/s; llama.cpp CPU decode 55.7 t/s; GENIE NPU decode 23.0 t/s. Paper's conclusion: "CPUs outperform all other backends in memory-bound decoding"; NPU framework gaps reach 10x. Four Snapdragon phones, models Qwen2.5-1.5B, Llama-3.2-1B/3B. — [Is Your NPU Ready for LLMs? (2026)](https://www.alphaxiv.org/abs/2607.05475)
- Same paper, NPU bottlenecks: sync/dispatch 3,449 ms vs 71 ms on CPU in the decode breakdown; NPU decode drops 20-24% from context 16 to 4096; W4A16 activation quantization raises perplexity 10.1-41.6% vs CPU W4 baselines; MNN's partial offload (attention on CPU) hurts NPU efficiency. — [Is Your NPU Ready for LLMs? (2026)](https://www.alphaxiv.org/abs/2607.05475)
- HeteroInfer (GPU+NPU), Snapdragon 8 Gen 3, prompt 256: decode 51.12 t/s (InternLM-1.8B), 29.9 t/s (Llama-3B), up to 14.01 t/s (Llama-8B); prefill up to 1,092 t/s (InternLM-1.8B) vs 564 t/s for llm.npu on a similar-size model, and 247.9 t/s for Llama-8B. — [HeteroInfer (v2)](https://arxiv.org/html/2501.14794v2)
- HeteroInfer vs others on Llama-8B: decode 2.53x llama.cpp (CPU), 1.50x MNN-OpenCL, 1.52x MLC; prefill (layer-level variant) 24.9x llama.cpp, 5.85x MNN-OpenCL, 5.64x MLC. End-to-end energy (256 in / 32 out) 55% below GPU-only; NPU-heavy prefill draws 2.23 W. — [HeteroInfer (v2)](https://arxiv.org/html/2501.14794v2)
- HeteroInfer under a concurrent game: GPU-only prefill drops the game to 0 FPS; hetero decode slows 17.7% with frame rate unaffected. — [HeteroInfer (v2)](https://arxiv.org/html/2501.14794v2)
- A later paper notes HeteroInfer mixes backends (QNN for NPU, OpenCL for GPU), so its comparison may conflate scheduling with quantization and kernel differences. — [HeteroMosaic](https://arxiv.org/pdf/2607.12839)
- T-MAC, Llama-2-7B 4-bit: OnePlus 12 (8 Gen 3) CPU 10.19 t/s vs NPU 11.30 vs llama.cpp Adreno GPU 1.60; Surface Laptop 7 CPU 21.63 vs NPU 10.40. — [T-MAC paper, Table 7](https://arxiv.org/html/2407.00088v2)
- MNN-LLM on Xiaomi 14 (8 Gen 3), CPU 4 threads: 8.6x faster prefill and 2.3x faster decode than llama.cpp; 20.5x / 8.9x vs fastllm. GPU (OpenCL): up to 25.3x prefill and 7.1x decode vs llama.cpp's GPU path, 2.8x / 1.7x vs MLC-LLM. Models Qwen2-1.5B, Qwen2-7B, Llama3-8B; decode capped at 16 tokens. Absolute t/s only in figures. — [MNN-LLM paper](https://arxiv.org/html/2506.10443v1)
- Conflict: secondary summaries attribute the 8.6x/8.9x CPU figures to different baselines; the paper text reads 8.6x prefill and 2.3x decode vs llama.cpp. — [MNN-LLM paper](https://arxiv.org/html/2506.10443v1); [Moonlight review](https://www.themoonlight.io/review/mnn-llm-a-generic-inference-engine-for-fast-large-language-model-deployment-on-mobile-devices)
- Apple Core ML, Llama-3.1-8B-Instruct on M1 Max GPU, context 2048: fp16 with stateful KV cache 16.26 t/s (TTFT 128 ms); with Int4 block-wise quantization (block size 32, symmetric, data-free) 33.67 t/s (TTFT 52 ms); model 16 GB -> 4.2 GB. — [Apple ML Research](https://machinelearning.apple.com/research/core-ml-on-device-llama)
- Jetson AGX Orin, Llama-2-7B 2-bit: T-MAC CPU reaches 78% of llama.cpp GPU throughput at 34% of the power (0.66 vs 1.54 J/token). — [T-MAC paper, Table 5](https://arxiv.org/html/2407.00088v2)

### Inferences
- MNN-LLM's 8.6x prefill lead over llama.cpp on CPU (vs 2.3x on decode) says llama.cpp's weakest point on phones is batched prefill, not decode. An engine that already beats llama.cpp on decode should check its prefill against MNN, not llama.cpp.
- Apple's Int4 format (block 32, per-block scale) matches this engine's layout; 33.7 t/s for an 8B model on M1 Max GPU is a concrete reference point for the same format on CPU.
- Since decode on every processor is capped by the same DRAM (40-45 GB/s per processor on 8 Gen 3), an NPU cannot beat a bandwidth-saturating CPU engine at decode; its edge is prefill and watts. A CPU engine that wants competitive time-to-first-token on long prompts needs the best batched kernel available (SME2 / Accelerate) or must accept a 5-25x prefill gap to NPUs.

### Gaps
- llm.npu's own numbers, Qualcomm Genie's official figures, ExecuTorch-QNN and MediaTek NPU results were not read directly; only values quoted in the papers above are reported.
- No Apple Neural Engine tokens/s for 1-4B LLMs from a primary source.
- No energy-per-token comparison of CPU vs NPU decode in joules from a single consistent source (the 2026 NPU paper gives percentages and estimates only).
