# Runtime memory and data-movement techniques for cheaper edge LLM inference (as of Nov 2026)

Scope: everything except weight-quantization schemes. Edge hardware only (phones, SBCs, <=8 GB laptops).
Research note: 25 tool calls used. Items marked UNVERIFIED come from the researcher's background knowledge or from a secondary source that could not be checked against a primary one. One primary source (justine.lol/mmap) refused the connection; the original llama.cpp PR was used instead.

## 1. KV cache: size, and techniques that shrink it

### Takeaway
With grouped-query attention the f16 KV cache costs roughly 32 KiB/token (1B), 112 KiB/token (3B) and 128 KiB/token (8B), so it is small at 4k context but reaches 1-4 GiB at 32k and then rivals the 4-bit weights. 8-bit KV quantization is measured as near-lossless (about +0.002 PPL); 4-bit on K is clearly lossy (about +0.21 PPL), and K is more sensitive than V.

### Cited Findings
- Apple's Core ML export of Llama-3.1-8B uses a KV state of shape (32, 1, 8, 2048, 128) for each of K and V at context 2048, i.e. layers x batch x KV-heads x ctx x head_dim. Apple states the cache "can reach about 1 GB" at 8192 context. This confirms the formula below for the 8B case (2 x 32 x 8 x 128 x 8192 x 2 bytes = 1.0 GiB). — [Apple ML Research, On-Device Llama 3.1 with Core ML](https://machinelearning.apple.com/research/core-ml-on-device-llama)
- llama.cpp KV types: `-ctk/--cache-type-k` and `-ctv/--cache-type-v`, default `f16`; allowed values f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1. (The f8_e4m3 / fp8 option is newer than most blog posts.) — [llama.cpp server README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)
- Measured perplexity from the original llama.cpp KV-quantization PR (format weights/K/V, bits-per-value of the cache, PPL delta vs f16): f16/f16/q8_0 12.25 bpv +0.0030; f16/q8_0/f16 12.25 bpv +0.0033; f16/q8_0/q8_0 8.50 bpv +0.0046 (baseline self-delta 0.0024, so effectively noise); f16/f16/q4_0 10.25 bpv +0.022; f16/q8_0/q4_0 6.50 bpv +0.024; f16/q4_0/q4_0 4.50 bpv +0.209. For comparison q6_K weights with f16 cache cost +0.022 and q4_0 weights cost +0.465. Model not named on the page. — [llama.cpp PR #7412](https://github.com/ggml-org/llama.cpp/pull/7412)
- PR author: "The K cache seems to be much more sensitive to quantization than the V cache"; q4_0 for V only was more precise than q6_K weights with an f16 cache; q8_0 KV shows "no significant quality loss". Author also said the research implementation's performance was "much worse" and expected quantized KV to stay slower than f16 on GPUs. (2024 claim; old.) — [llama.cpp PR #7412](https://github.com/ggml-org/llama.cpp/pull/7412)
- So q8_0 KV = 8.5 bits/value (0.53x of f16) and q4_0 = 4.5 bits/value (0.28x), because ggml block formats carry a per-block scale. — [llama.cpp PR #7412](https://github.com/ggml-org/llama.cpp/pull/7412)
- Independent check on Qwen 2.5 Coder 7B (Q6_K weights): f16 KV PPL 8.3891 +/- 0.0202 vs q8_0 KV 8.3934 +/- 0.0202 (+0.0043). Stated memory for an "8B model at 32K": f16 about 6 GB, q8_0 about 3 GB, q4_0 about 2 GB. Embedding models are most sensitive (Ollama disables KV quantization for them); requires flash attention in Ollama; quantizing K slightly improves speed, quantizing V may slightly hurt it. (Dec 2024; older.) — [smcleod.net](https://smcleod.net/2024/12/bringing-k/v-context-quantisation-to-ollama/)
- Apple's shipping ~3B on-device model stores the KV cache at 8 bits (weights 2-bit QAT, embedding table 4-bit), and uses KV-cache sharing: Block 1 = 62.5% of layers, Block 2 = 37.5% of layers has no K/V projections and reuses Block 1's cache. This cuts KV memory by 37.5% and time-to-first-token by about 37.5% because prefill skips Block 2. — [Apple Intelligence Foundation Language Models, arXiv 2507.13575](https://arxiv.org/html/2507.13575v3)
- MNN-LLM quantizes the KV cache with keys in int4/int8 and values in fp8, chosen so that new entries can be appended without requantizing old ones, and stores the cache in the already-rearranged (kernel-ready) layout so history is not reordered each step. — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- MNN-LLM spills KV overflow to flash once a DRAM threshold is passed and prefetches it during the current layer's MLP and the next layer's QKV projection; it claims prefetch hides the cost up to a threshold and then each additional 1K tokens of flash-held KV adds about 1 ms. The paper's own arithmetic here is inconsistent (it cites about 1 KB per token for Qwen2 7B and a "3072K" threshold), so treat the exact threshold as unreliable. — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- Research-grade compression: KIVI quantizes keys per-channel and values per-token at 2 bits while keeping a small window of recent tokens at full precision (keys have outlier channels that dominate error); KVQuant reaches 2-bit with "modest, task-dependent loss"; SnapKV eviction stays close to full-cache accuracy at about 25% retention on aggregate long-context benchmarks, but eviction is irreversible and degrades sharply on tasks needing arbitrary earlier positions. — [The KV Cache Is the New Memory Wall, arXiv 2609.30854](https://arxiv.org/pdf/2609.30854)
- Surveys: five directions (eviction, compression, hybrid memory, novel attention, combinations) — [arXiv 2603.20397](https://arxiv.org/html/2603.20397v1); eviction and quantization as post-training methods — [Keep the Cost Down, arXiv 2407.18003](https://arxiv.org/html/2407.18003v4)
- A critical re-evaluation of KIVI, GEAR, StreamingLLM and H2O found compression produces "negative samples" with significant accuracy drops, with summarization and QA most affected. Seen only via a third-party review page. — [Moonlight review of "Rethinking KV Cache Compression Techniques"](https://themoonlight.io/review/rethinking-key-value-cache-compression-techniques-for-large-language-model-serving)
- llama.cpp context management flags: `--context-shift` (default disabled) "context shift on infinite text generation"; `--keep N` tokens of the initial prompt to keep (default 0, -1 = all); `--swa-full` "use full-size SWA cache (default: false)", i.e. sliding-window-attention models get a window-sized cache by default; `--kv-unified` single KV buffer shared across sequences; `--ctx-checkpoints N` (default 32). — [llama.cpp server README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)
- llama.cpp allocates the KV cache for the full context window at startup, so memory cost is set by `n_ctx`, not by tokens actually used (secondary source). — [techplained.com](https://www.techplained.com/kv-cache-quantization)

### Inferences
- Formula (derived, cross-checked against Apple's 8B shape): `KV bytes = 2 x n_layers x n_kv_heads x head_dim x n_ctx x bytes_per_element`. With GQA, `n_kv_heads < n_heads`; without it replace `n_kv_heads x head_dim` with `d_model`.
- Worked examples, f16 (2 bytes). Architecture numbers are from the public model configs and UNVERIFIED in this session except the 8B shape:

| Model | layers | KV heads x head_dim | per token (f16) | 4k | 8k | 32k |
|---|---|---|---|---|---|---|
| Llama 3.2 1B | 16 | 8 x 64 | 32 KiB | 128 MiB | 256 MiB | 1.0 GiB |
| Llama 3.2 3B | 28 | 8 x 128 | 112 KiB | 448 MiB | 896 MiB | 3.5 GiB |
| Llama 3.1 8B | 32 | 8 x 128 | 128 KiB | 512 MiB | 1.0 GiB | 4.0 GiB |

- Multiply by 0.53 for q8_0 and 0.28 for q4_0. Example: 8B at 32k = 4.0 GiB f16, 2.1 GiB q8_0, 1.1 GiB q4_0.
- GQA is the single largest KV saving: Llama 3.1 8B has 32 query heads but 8 KV heads, so the cache is 4x smaller than it would be with full multi-head attention (32k would be 16 GiB).
- The smcleod "about 6 GB at 32K for an 8B model" figure does not match the 4.0 GiB computed for Llama 3.1 8B; it likely refers to a different model or includes other buffers. Conflict noted, not resolved.
- For a CPU engine, an asymmetric scheme is the measured sweet spot: K at 8-bit, V at 4-bit costs +0.024 PPL at 6.5 bpv (0.41x), whereas 4-bit K is what causes the big loss.
- An append-friendly KV quantizer needs a fixed scale (fp8) or per-token/per-block scale. Per-channel key scales (KIVI) need a calibration window, which is why KIVI keeps recent tokens in full precision.
- On a 4k context the KV cache is 5-12% of the weight footprint; KV quantization only pays off for long contexts. For a first Rust engine, allocate f16 KV lazily (grow by chunks) rather than for the full window, and add q8 later.

### Gaps
- No measured quality numbers for KIVI/KVQuant 2-bit were retrieved from the primary papers.
- No edge-specific (phone/Pi) measurement of speed with quantized KV on CPU; the only speed statements are GPU-oriented and from 2024.
- Context-shift internals (discard half of the non-kept tokens then shift KV positions; cheap with RoPE because positions are applied at attention time) are from background knowledge, UNVERIFIED here.
- Exact per-token KV sizes for Gemma 3/4, Qwen 3, Phi-4-mini were not computed.

## 2. Memory-mapped weights: mmap, mlock, page cache, file layout

### Takeaway
mmap of a file whose tensors are stored aligned and in kernel-ready form gives near-instant warm loads, shares pages across processes, and lets the OS drop clean weight pages for free under pressure. It does not make a model larger than RAM usable at speed, and on Android mlock is effectively unavailable to apps.

### Cited Findings
- llama.cpp PR #613 ("Make loading weights 10-100x faster", merged 30 Mar 2023) changed the file format so weights are `mmap()`ed instead of read and copied. Mapped weights live in the kernel file cache so concurrent processes share them; tensors were aligned to a 32-byte boundary; multi-file models merged into one file so the loader does no reshaping. No benchmark table on the page. Follow-ups: Windows "page fault disk i/o slow on first load" (#705) and "Change mmap parameters to avoid much swap thrashing" (#753). (2023; old but foundational.) — [llama.cpp PR #613](https://github.com/ggerganov/llama.cpp/pull/613)
- GGUF v3 layout: magic `GGUF`, u32 version = 3, u64 tensor count, u64 metadata count, metadata KV pairs, tensor infos (name, n_dims <= 4, u64 dims, u32 ggml_type, u64 offset relative to the start of tensor data), zero padding to `ALIGNMENT`, then raw tensor data. Every tensor offset must be a multiple of `general.alignment` (u32, multiple of 8, default 32 if absent). `align_offset(x) = x + (ALIGNMENT - (x % ALIGNMENT)) % ALIGNMENT`. Little-endian by default. The stated reason for alignment is mmap compatibility. — [GGUF spec](https://raw.githubusercontent.com/ggml-org/ggml/master/docs/gguf.md)
- Current llama.cpp (late 2026 README) folds the loading options into `-lm, --load-mode` with default `auto` = "mmap, unless a device does not support it"; `mmap` = "memory-map model (if mmap disabled, slower load but may reduce pageouts if not using mlock)"; `mlock` = "force system to keep model in RAM rather than swapping or compressing"; `dio` = "use DirectIO if available". (Extracted by a summarizer from the first 100k characters of the README; older `--mlock` / `--no-mmap` spellings appear in most guides.) — [llama.cpp server README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)
- With mmap, resident memory shows up as file cache rather than process-private memory, which confuses accounting: a Windows user saw about 79% RAM used and no process owning it; `--no-mmap` "significantly reduced RAM usage" when the model was on the GPU. Load log reported `mmap = true`, `direct_io = false`. (Feb 2026.) — [llama.cpp discussion #19883](https://github.com/ggml-org/llama.cpp/discussions/19883)
- Android, 12 GB phone, kernel 6.12 (one device, one author): clean file-backed pages (mmap'd weights) are dropped for free and re-read later; anonymous pages are compressed to zram at CPU cost in both directions. `mlock`/`mlockall`/`MAP_LOCKED` fail because `RLIMIT_MEMLOCK` is 65536 bytes and raising it needs `CAP_SYS_RESOURCE`. `MADV_HUGEPAGE` is a no-op (THP = never). `MAP_POPULATE` prefaults but does not pin. `MADV_COLD`/`MADV_PAGEOUT` (kernel 5.4+) are unprivileged and let the app choose reclaim victims. dma-buf via `AHardwareBuffer` BLOB stays pinned without privileges, max 2047 MiB per buffer. — [BigMoeOnEdge android-memory.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/android-memory.md)
- Same source, measured: pinning dense weights raised decode from 2.588 to 3.053 tok/s (+17.9%) on gpt-oss-120b; the gain came from avoiding zram decompression, not fewer major faults (265 vs 257 per token). File refaults were 27x larger than anon swap-ins (114.8M vs 4.2M), so `VmSwap` hides most of the reclaim cost. Leaving `token_embd` mmap'd cost 16% decode speed, so small row-gathered tables are read once at load instead. Restoring 1.76 GB of evicted pages with `MADV_WILLNEED` took 6.4 s and the kernel reclaimed it again within 8 s. — [BigMoeOnEdge android-memory.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/android-memory.md)
- Same source, model larger than RAM (MoE models, where only some experts are touched per token): Qwen3-30B-A3B 18.5 GB file ran at 4.57 tok/s with 77.1% cache hit rate; Gemma-4-26B-A4B 17.0 GB at 4.76 tok/s (82.9%); gpt-oss-120b 58.5 GB at 1.15 tok/s (13.4%). — [BigMoeOnEdge android-memory.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/android-memory.md)
- Anecdote: a 176 GB GGUF ran on a 16 GB machine via mmap with peak RSS 8.34 GB as the page cache evicted read-only pages (forum post, single report, speed not captured here). — [Hugging Face forum](https://discuss.huggingface.co/t/i-ran-glm-5-1-754b-176gb-gguf-on-a-16gb-ram-apu-machine-heres-what-happened/176096)
- mmap is not always faster to load: on NVIDIA DGX Spark, lazy page-by-page faulting of about 60 GB made mmap loading slower than plain reads. (Not edge-class, but the mechanism applies to slow SD cards and eMMC.) — [NVIDIA developer forum](https://forums.developer.nvidia.com/t/very-slow-mmap-on-dgx-spark-that-affects-model-loading-questions-to-nvidia/349886)
- A llama.cpp commit message notes that on Linux with a warm file cache, mlock takes noticeable time whereas mmap without mlock starts almost instantly. — [llama.cpp commit via semanticdiff](https://app.semanticdiff.com/gh/ggml-org/llama.cpp/commit/78ca9838ee36660a776e97e3391b6fb5dcaacf7f)
- Safetensors describes itself as zero-copy; supports lazy per-tensor loading and slicing (`safe_open(...).get_slice`). Format details were not rendered on the fetched page. — [safetensors docs](https://huggingface.co/docs/safetensors/index)

### Inferences
- For a Rust engine: open the file, `mmap` read-only (`memmap2`), parse the header, and build tensor views as `&[u8]` slices at `data_start + offset`. With 32-byte alignment, the slices can be cast directly to SIMD-friendly block structs without copying, provided the on-disk quantized layout is exactly what the kernel consumes.
- A dense model must be read in full for every generated token, so a dense model larger than RAM turns every token into a full sequential re-read from storage. It works, but at storage speed (seconds to minutes per token). The usable larger-than-RAM cases measured above are MoE models with high expert-cache hit rates.
- Because clean file pages are free to evict and anonymous pages are not, the cheapest memory posture on phones is: weights mmap'd and never copied or dequantized into heap memory; only KV cache and scratch buffers as anonymous memory.
- Do not mmap tiny random-access tables (embedding rows) on Android; read them into heap once, per the 16% measurement. This conflicts with MNN-LLM's choice to leave embeddings on flash (section 6); the difference is likely model/table size and reclaim pressure. Conflict noted.
- `madvise(MADV_SEQUENTIAL | MADV_WILLNEED)` at load or `MAP_POPULATE` helps cold starts on slow storage; Direct I/O is the alternative when the page cache itself is the memory problem.

### Gaps
- justine.lol/mmap (the original write-up with the "100x faster, half the memory" claim) refused the connection; the claim is reported only via a search snippet and PR #613's title.
- No measured cold vs warm load times on a Pi (SD/NVMe) or phone (UFS) were found.
- Safetensors binary layout (8-byte little-endian header length, JSON header with dtype/shape/byte offsets, then one contiguous buffer) and whether it guarantees tensor alignment: UNVERIFIED in this session.
- Huge pages for weights on Linux SBCs (THP for file-backed mappings, hugetlbfs): no measurements found; on the Android device above THP is disabled.
- iOS mmap/jetsam accounting of file-backed pages (clean mmap'd pages generally do not count toward the footprint): not confirmed from a primary source here.

## 3. Is CPU token generation bound by memory bandwidth?

### Takeaway
Yes for decode, no for prompt processing: single-stream generation must stream every weight once per token, so tokens/sec is capped near bandwidth divided by model bytes, while batched prefill is compute-bound. Doubling memory channels gave about +56% generation and about +1% prefill in a controlled test.

### Cited Findings
- Upper bound: `T <= R / W` (T tokens/s, R memory bandwidth GB/s, W weight bytes touched per token); refined `T <= R / (W + K_read)` where K_read is the KV bytes read per token at the active context length. For MoE, W is the active weight traffic, not the file size. Bandwidth figures used are catalog values, and the bound ignores compute, so real numbers are lower. — [solmaz.io, LLM throughput upper bounds](https://solmaz.io/llm-throughput-upper-bounds)
- Controlled single- vs dual-channel test, i7-6700T (4C/8T), DDR4-2133, llama.cpp build b10326, Q4_K_M, `-p 512 -n 128`, 4 threads. Generation tok/s single -> dual: Gemma 3 1B 18.20 -> 27.75 (+52.5%); SmolLM3 3B 7.72 -> 12.22 (+58.4%); Llama 3.2 3B 7.36 -> 11.59 (+57.5%); Gemma 3 4B 5.89 -> 9.15 (+55.4%). — [InsiderLLM](https://insiderllm.com/guides/dual-channel-ram-local-llm-cpu-inference/)
- Same test, prompt processing barely moved: 111.89 -> 112.33, 43.90 -> 44.67, 44.49 -> 44.97, 38.69 -> 39.27 tok/s (+0.4% to +1.8%). — [InsiderLLM](https://insiderllm.com/guides/dual-channel-ram-local-llm-cpu-inference/)
- Same test, thread scaling 2 -> 4 threads: single-channel +3.1% to +12.9% (flat, channel saturated); dual-channel +31% to +47%. The author did not measure GB/s directly; the bandwidth explanation is inferred. — [InsiderLLM](https://insiderllm.com/guides/dual-channel-ram-local-llm-cpu-inference/)
- On a 6-core i7-8700, throughput peaked near the physical core count and 12 threads was slower than 8. — [InventiveHQ](https://inventivehq.com/blog/cpu-thread-scaling-llm-inference)
- Apple, on Llama-3.1-8B on M1 Max: such models "are usually constrained by memory bandwidth". Going from Float16 (16 GB) to Int4 block-wise (4.2 GB) doubled decode from 16.26 to 33.67 tok/s at 2048 context, and TTFT fell from 128.32 ms to 51.91 ms. — [Apple ML Research](https://machinelearning.apple.com/research/core-ml-on-device-llama)
- Apple, same post: decode speed falls as the allocated KV state grows, even with in-place updates: 39.44 tok/s at context 128, 33.67 at 2048, 29.39 at 4096, 21.46 at 8192 (Int4 model). — [Apple ML Research](https://machinelearning.apple.com/research/core-ml-on-device-llama)
- MNN-LLM cites LPDDR5X at about 58 GB/s versus UFS 4.0 at 450 MB/s to 3 GB/s (DRAM 19-130x faster), and about 103 ms to stream the non-embedding parameters per decode step for Qwen2 7B on a Xiaomi 14. — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- Raspberry Pi 5 8GB, Q4_K_M, community figures: about 11.2 tok/s Llama 3.2 1B, about 10.0 Qwen 2.5 1.5B, about 4.7 Llama 3.2 3B; another source claims 20 and 7 tok/s for the 1B and 3B. Conflicting, methodology unclear. — [benchmarklist.com](https://benchmarklist.com/models/llama-3.2-1b-6/); contradicted by [specpicks.com](https://specpicks.com/reviews/raspberry-pi-5-vs-orange-pi-5-plus-llm-2026)
- Prompt processing benefits from wider SIMD (AVX-512) while generation does not, consistent with compute-bound prefill and bandwidth-bound decode (secondary). — [InsiderLLM, CPU-only LLMs](https://insiderllm.com/guides/cpu-only-llms-what-actually-works/)

### Inferences
- Sanity check of `T <= R/W` on the Apple numbers: halving bytes per token (and more) gave almost exactly 2x decode, and on the 6700T test the weight size ordering matches the tok/s ordering. Smaller weights are faster in direct proportion until compute or per-token fixed overhead takes over; the 1B model gained least from extra bandwidth (+52.5%), the sign of a larger compute share.
- Therefore, for decode on a CPU, bits-per-weight is a speed knob, not only a size knob. A 4-bit model should run close to 2x an 8-bit one on the same bandwidth, as long as the unpack-and-dot kernel keeps up (which needs it to be reading the packed format directly).
- Thread count: use physical performance cores, and stop adding threads once the channel is saturated. On big.LITTLE phones, extra efficiency cores add contention for the same bandwidth. Prefill, being compute-bound, scales with threads and SIMD width, so separate thread counts for prefill and decode are reasonable (llama.cpp exposes `--threads` and `--threads-batch`; UNVERIFIED in this session).
- Long contexts add KV reads to the per-token traffic (K_read term), so KV quantization also buys decode speed at long context, not just RAM.
- A claimed Pi 5 memory bandwidth of 51.2 GB/s appeared in one search result; that is implausible for LPDDR4X-4267 on a 32-bit bus (theoretical about 17 GB/s) and should not be used. UNVERIFIED either way.

### Gaps
- No controlled bandwidth-vs-tok/s study on ARM phones or Pi 5 with measured GB/s (e.g. STREAM) was found; no Pi 5 thread sweep.
- The 2026 paper "Is Your NPU Ready for LLMs?" (arXiv 2607.05475) reportedly separates compute-bound prefill from memory-bound decode on mobile SoCs, but its text was not read.

## 4. Activation quantization on edge engines

### Takeaway
Activation quantization is mandatory on NPUs (fixed-point, static-shape graphs, typically 16-bit activations with 4-bit weights) and optional on CPU, where it is used to enable integer dot-product instructions, not to save memory.

### Cited Findings
- MNN-LLM quantizes activations to int8 at run time: CPU uses W4A8 or W8A8, GPU uses W4A16 or W8A16. The CPU choice is tied to integer kernels: ARM `sdot` (i8sdot) and `smmla` (i8mm); the paper says smmla throughput is twice sdot. Softmax stays in float32, and queries are pre-scaled by 1/sqrt(dk) before QK^T to avoid float16 overflow. — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- ExecuTorch on Qualcomm NPU (QNN): the Llama 3 8B recipe uses `--pt2e_quantize qnn_16a4w --use_kv_cache --disable_dynamic_shape --num_sharding 8`, i.e. 16-bit activations, 4-bit weights, static shapes, and the graph split into 8 shards to ease memory pressure. — [ExecuTorch docs](https://docs.pytorch.org/executorch/0.6/llm/build-run-llama3-qualcomm-ai-engine-direct-backend.html)
- ExecuTorch changed the QNN default from 16a8w to 16a4w_block (Sept 2025): Qwen 2.5 0.5B PPL 12.05 -> 13.81 and 131 -> 164 tok/s; Qwen 2.5 1.5B PPL 9.33 -> 9.83 and 34 -> 50 tok/s. — [ExecuTorch PR #14047](https://github.com/pytorch/executorch/pull/14047)
- Static activation quantization for the NPU needs proper calibration to give reasonable output; SpinQuant suggested (forum report, Llama 3.2 3B). — [PyTorch forums](https://discuss.pytorch.org/t/executorch-qnn-backend/216275)
- NPU backends dominate compute-bound prefill, with peak throughput above 1,400 tokens/s reported in a 2026 study (abstract-level only). — [arXiv 2607.05475 via alphaxiv](https://www.alphaxiv.org/abs/2607.05475)
- Apple's Core ML path keeps Float16 activations on GPU; only weights are Int4 block-wise. — [Apple ML Research](https://machinelearning.apple.com/research/core-ml-on-device-llama)

### Inferences
- On CPU, activations for one token are a few kilobytes per layer, so quantizing them saves no meaningful memory or bandwidth. The only reason to do it is to use int8 x int8 dot-product instructions (ARM SDOT / SMMLA, x86 VNNI) on the packed weights. llama.cpp's Q4_K/Q8 kernels do the equivalent dynamically per row (quantize the activation vector to int8 with a per-vector scale, integer dot, rescale); UNVERIFIED in this session.
- For a CPU-only Rust engine: per-vector dynamic int8 activation quantization inside the matmul kernel is worthwhile on ARMv8.2+ with dotprod/i8mm; static calibrated activation quantization (W4A8/W4A16 graphs) is pointless unless an NPU is targeted.
- The measured cost of NPU-style quantization is real: +0.5 to +1.8 PPL in the ExecuTorch numbers above, far larger than weight-only 4-bit loss on CPU.

### Gaps
- LiteRT/MediaPipe LLM Inference activation handling on CPU (XNNPACK dynamic-range quantization) and on NPU: not researched.
- No apples-to-apples CPU measurement of float-activation vs int8-activation kernels at the same weight format was found.

## 5. Prompt caching, session state, prefix reuse

### Takeaway
Reusing the KV cache for a shared prefix removes prefill for that prefix; saving it to disk makes this survive restarts. Keeping the KV cache as in-place state, rather than copying it each step, is itself a 13x decode difference in Apple's measurement.

### Cited Findings
- llama.cpp server `cache_prompt` (default true): "Re-use KV cache from a previous request if possible"; only the differing suffix is evaluated. Caveat: can be nondeterministic because logits differ across batch sizes. — [llama.cpp server README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)
- `--cache-reuse N` / `n_cache_reuse`: "min chunk size to attempt reusing from the cache via KV shifting" (default 0 = off), which reuses matching chunks even when they are not a strict prefix. — [llama.cpp server README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)
- `--slot-save-path` plus `POST /slots/{id}?action=save|restore|erase` persist and reload a slot's KV cache to a file, returning `n_saved`/`n_restored` and timings. `--cache-ram N` caps the host-RAM prompt cache (default 8192 MiB, which exceeds an 8 GB device and should be lowered). `--slot-prompt-similarity` (default 0.10) picks the slot whose cached prompt best matches. — [llama.cpp server README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)
- Apple Core ML, Llama-3.1-8B, M1 Max, context 2048: no KV cache = TTFT 5374 ms and 0.19 tok/s; KV cache passed as model input/output = 933.89 ms and 1.25 tok/s; KV cache as in-place updated state = 128.32 ms and 16.26 tok/s. The I/O version is slow because the whole cache is copied every step. — [Apple ML Research](https://machinelearning.apple.com/research/core-ml-on-device-llama)
- Architectural TTFT reduction: Apple's KV-cache-sharing model skips 37.5% of layers during prefill, cutting TTFT by about 37.5%. — [arXiv 2507.13575](https://arxiv.org/html/2507.13575v3)
- MNN-LLM stores KV in the kernel's rearranged layout so history is never re-laid-out per step. — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)

### Inferences
- TTFT saving from a cached system prompt is roughly `prefix_tokens / prefill_rate`. Using the 6700T prefill rate of about 44 tok/s for a 3B model (section 3), a 1,000-token system prompt costs about 23 s cold and close to zero when its KV is cached; on a Pi 5 at about 10 tok/s prefill (one cited figure) it is over a minute. On edge CPUs this is the largest single latency win available.
- Session file size equals the KV bytes for the saved tokens: about 112 MiB per 1,000 tokens for a 3B model at f16 (section 1 table), so a saved 1k-token system prompt is about 110 MB f16 or about 60 MB q8. Loading that from flash is far faster than recomputing it.
- Implementation sketch for Rust: keep `Vec<token>` alongside the KV buffer; on a new request compute the longest common prefix with the cached tokens, truncate the KV length to that, and evaluate only the rest. Write KV as an append-only buffer per layer so that truncation is a length change and save/restore is a straight `write`/`mmap` of the buffer plus the token list and a model hash.
- Never copy the KV cache per step; append in place.

### Gaps
- `llama-cli --prompt-cache FILE` / `llama_state_save_file` session-file behaviour was not fetched; UNVERIFIED here.
- No measured TTFT-with-vs-without-prefix-cache numbers on a phone or Pi were found.
- MLX `mlx_lm` prompt-cache files and LiteRT-LM session cloning: not researched.

## 6. Weight sharing, layout tricks, embeddings, streaming from disk

### Takeaway
Store weights on disk in exactly the packed layout the matmul kernel reads so they can be mmap'd and never dequantized or reordered; keep the embedding table out of the per-token bandwidth budget because only one row is read per token.

### Cited Findings
- MNN-LLM stores the embedding table in flash, not DRAM: embeddings are about 15% of Qwen2 7B's 7.07B parameters, each decode step reads one row (about 7 KB in bf16), the UFS 4.0 read is about 15 microseconds slower than LPDDR5X against about 103 ms for the rest of the step (about 0.014% overhead), and it saves about 2.18 GB of DRAM for Qwen-7B. Layer and LM-head weights stay in DRAM because they are fully read every token. — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- Contrasting measurement on Android under memory pressure: leaving `token_embd` mmap'd cost 16% decode speed, so that project copies small row-gathered tables into RAM at load. — [BigMoeOnEdge android-memory.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/android-memory.md)
- MNN-LLM mixes precision by role: embedding bf16, layers int4/int8 asymmetric, LM head int8 "prioritized for accuracy". Apple quantizes its embedding table to 4 bits (jointly trained in QAT). — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443v1); [arXiv 2507.13575](https://arxiv.org/html/2507.13575v3)
- Kernel-matched layout in MNN-LLM: weights are rearranged into tiles sized for the target instruction set (ep/hp/lp: ARM i8sdot 12/8/4, ARM i8mm 10/8/8, x86 AVX2 4/8/4, AVX512 4/64/4); on i8mm CPUs rearranged with lp=8 at load. On GPU, 4-bit weights are packed into OpenCL images so one work item loads 128 bits. — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- MNN-LLM balances work across unequal cores (e.g. Snapdragon 8 Gen 3: 1 prime + 3 performance) by measuring core capability at startup and splitting by load rate rather than uniformly; no numbers in text. Benchmarked on Xiaomi 14 with 4 CPU threads: up to 8.6x faster prefill and 2.3x faster decode than llama.cpp (2025 comparison; llama.cpp has changed since). — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- LoRA without copies: MNN-LLM loads multiple adapters that share base weights, and reorders the low-rank product so memory access is about 0.5% of the naive form (Qwen2 7B, h=3584, r=8). — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- Sharding as a memory tool: ExecuTorch splits Llama 3 8B into 8 shards for the QNN backend to reduce memory pressure. — [ExecuTorch docs](https://docs.pytorch.org/executorch/0.6/llm/build-run-llama3-qualcomm-ai-engine-direct-backend.html)
- Disk-backed execution for models larger than RAM is viable for MoE models with an expert cache: 4.57 tok/s for an 18.5 GB model on a 12 GB phone at 77% hit rate, 1.15 tok/s for a 58.5 GB model at 13% hit rate. Tensors larger than `MemAvailable` stay mmap'd with `MADV_RANDOM`. — [BigMoeOnEdge android-memory.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/android-memory.md)
- A self-reported experimental runtime (MemVanta) claims peak RSS 3.80 GiB vs llama.cpp's 7.24 GiB on a 7B Q4_0 CPU run, completing under a 3584 MiB cgroup limit where llama.cpp was OOM-killed, at much lower speed. Promotional comment, not independently verified. — [llama.cpp discussion #19883](https://github.com/ggml-org/llama.cpp/discussions/19883)
- Llama 3.1 vocabulary is 128,256 tokens. — [Apple ML Research](https://machinelearning.apple.com/research/core-ml-on-device-llama)

### Inferences
- Embedding cost worked example: a 128,256 x 4096 table is 525M parameters, about 1.0 GiB at f16. For a 1B-class model with hidden 2048 it is 263M parameters, about a quarter of the model, so tying input and output embeddings (one table used for both lookup and the LM head) saves that whole amount again. Whether a given small model ties them must be checked per model; UNVERIFIED here.
- The input embedding is a row gather (cheap, random access); the LM head is a full matmul over the same-sized table every token (bandwidth cost of the whole table). If the two are tied and quantized, the engine needs both a row-dequantize path and a matmul path over the same bytes; this avoids holding two copies.
- Rules for the file format of a custom engine: (1) one file, tensors aligned (32 or 64 bytes); (2) quantized blocks stored in the exact order the SIMD kernel walks them, including any interleaving; (3) no load-time transforms, otherwise the pages become anonymous/dirty and lose the "free to evict" property; (4) order tensors in the file in execution order so a cold first token reads sequentially.
- Dense-model layer streaming (load a layer, run, drop it) bounds RAM to one layer but re-reads the whole model per token; at UFS 1-3 GB/s that is 1.5-5 s per token for a 4.7 GB model, and far worse on SD cards. It is a last resort, not a speed technique.

### Gaps
- No primary source was retrieved on which popular small models tie embeddings (Gemma, Qwen, SmolLM reportedly do; Llama 3.2 reportedly does) — UNVERIFIED.
- AirLLM-style per-layer streaming measurements on edge hardware: not found.
- Whether llama.cpp ever holds dequantized copies of weights on the CPU path (believed not: kernels read quantized blocks directly from the mapping): UNVERIFIED in this session.
- Large-vocabulary handling beyond the above (e.g. vocabulary pruning, hashed or factorized embeddings in Gemma 3n-style per-layer embeddings) not researched; the android-memory note mentions a 28.8 GB `per_layer_token_embd` tensor kept mmap'd but unmeasured.

## 7. Mobile-specific constraints: memory limits, kills, thermal

### Takeaway
A phone app gets far less than the device's RAM: about 6 GB on 8-12 GB iPhones even with the increased-memory entitlement, and on Android the practical limit is reclaim pressure rather than a fixed cap. Sustained speed is set by thermals: reported sustained throughput is 38-67% of burst on phones and about 70% on an uncooled Pi 5.

### Cited Findings
- iOS, measured June 2026 with `os_proc_available_memory()` and `phys_footprint`: iPhone 16 Pro Max (8 GB) with `com.apple.developer.kernel.increased-memory-limit` about 6144 MB; iPhone 17 Pro Max (12 GB) also about 6144 MB; adding `extended-virtual-addressing` no change; adding the debugging-memory entitlement about 6656 MB. Single developer report, no Apple reply. A Gemma 4 multimodal model loaded at about 4.4 GB resident, leaving about 1.7 GB; cutting a GPU buffer cache from 512 MB to 64 MB avoided jetsam. — [Apple Developer Forums thread 834805](https://developer.apple.com/forums/thread/834805)
- Apple documents the entitlement as allowing a higher limit "on supported devices" only, and apps must work without it; `os_proc_available_memory` is the supported way to query headroom. — [Apple entitlement docs](https://developer.apple.com/tutorials/data/documentation/bundleresources/entitlements/com.apple.developer.kernel.increased-memory-limit.md)
- Other developer reports: the entitlement had no effect in an App Store build in one case; it cannot be applied to some extension types; the limit without it was not measured in these threads. — [Apple Developer Forums thread 770868](https://developer.apple.com/forums/thread/770868)
- Android (12 GB device, Android 16, kernel 6.12, single author): memory reclaim is a standing condition during decoding. lmkd only kills, never reclaims, and stays silent while free swap is at least 10% (the device sat at 70-79% free of a 12 GB zram swap), so the process is not killed but its pages are continuously stolen. Vendor kswapd swappiness 160 vs direct-reclaim 60 scans anonymous memory about 4x harder than file cache. Direct reclaim was 23% of page steals. `onTrimMemory` is notification-only and largely deprecated since API 34; `oom_score_adj`/foreground service affect kill order only. Android has no equivalent of `os_proc_available_memory`. — [BigMoeOnEdge android-memory.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/android-memory.md)
- Same source, measurement advice: read `MemFree`, `MemAvailable`, `Cached` together (about 95 MB free is normal); split RSS into `RssAnon`/`RssFile`/`VmSwap`; watch `allocstall_*` and `pgsteal_direct`; test in-app with idle gaps between turns because single-shot benchmarks miss the eviction-while-idle problem. — [BigMoeOnEdge android-memory.md](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/android-memory.md)
- Thermal, peer-reviewed-style: a sustained-load study ran 4-bit Qwen 2.5 1.5B for 20 back-to-back iterations per device and concluded thermal and power limits, not peak compute, govern sustained phone inference; a Galaxy S24 Ultra hit an OS-enforced frequency floor that terminated the benchmark. MLPerf edge LLM scenarios measure peak only. Per-device numbers not extracted. — [arXiv 2603.23640](https://arxiv.org/html/2603.23640)
- Thermal, single-author measurement: Gemma 4 E2B on iPhone 17 Pro over 10 minutes, Core ML/Neural Engine 33 -> 22 tok/s (67% retained) vs MLX/GPU retaining 38%. — [dev.to, john-rocky](https://dev.to/john-rocky/iphone-on-device-llm-the-gpu-wins-the-sprint-the-neural-engine-wins-the-marathon-42lo)
- Raspberry Pi 5 without cooling: Llama 3.2 1B fell from about 7.8 to 5.4 tok/s over 30 minutes as the SoC hit 84 C (secondary source). — [specpicks.com](https://specpicks.com/reviews/llama-3-2-raspberry-pi-5-vs-pi-4-benchmark-2026)
- On-phone fine-tuning study: once plugged in, runs settled at about half of cold-start throughput and did not recover; pausing between steps cooled the device but lowered net throughput. (Training, not inference.) — [arXiv 2610.06325](https://arxiv.org/pdf/2610.06325)

### Inferences
- Budget for iOS: assume about 6 GB total process footprint on Pro iPhones with the entitlement and plan for much less without it (commonly cited as roughly half of device RAM; UNVERIFIED). After a 4-bit 3B model (about 2 GB) there is room for a few thousand tokens of f16 KV; an 8B Q4 model (about 4.7 GB) leaves little.
- On Android the failure mode is slowdown, not a crash: anonymous buffers get compressed into zram and decompressed on every touch. Minimise anonymous memory (mmap weights, small KV, no dequantized copies) and keep the working set hot.
- Report and design for sustained tokens/sec (minutes 5-10), not the first 30 seconds. Using fewer threads can give higher sustained throughput than max threads once throttling starts; this follows from the bandwidth-saturation result in section 3 but was not measured directly.
- Lower-power backends (NPU) sustain better than GPU on phones per the one iPhone measurement; for CPU-only engines the analogue is pinning to performance cores and capping thread count.

### Gaps
- No Apple-published table of per-device jetsam limits exists in the sources found; all numbers are developer measurements.
- Default (no entitlement) iOS limits and iPad limits were not measured in any source read.
- No Android per-app hard cap figures (Java heap limits do not apply to native allocations; native use is bounded by lmkd/reclaim) from a primary Android source.
- Per-device sustained vs burst numbers from arXiv 2603.23640 and 2603.26603 were not extracted.
