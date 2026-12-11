# Inference engine design review (llama.cpp/ggml, MLX, MNN-LLM, ExecuTorch, LiteRT-LM, ONNX Runtime GenAI, mistral.rs/candle, MLC LLM, vLLM, SGLang) — lessons for a small Rust CPU-first edge engine

Research date: 2026-11-20. Reader context: from-scratch Rust engine, CPU-first, <=8 GB RAM, hand-written forward pass, 4-bit block quant, mmap weights classed dense / row-read / never-read, MoE and multimodal planned.

Reliability conventions used below:
- "Primary" = project repo/docs/paper by the maintainers. "Vendor-reported" = the project benchmarking itself (treat as upper bound).
- Most web pages were read through a summarising fetcher; anything I could not see verbatim is marked "(via summary)". Numbers from the ExecuTorch paper Table 5 and appendix were read from the PDF text directly.
- Items in "Inferences" are my reasoning, not sourced fact. Items resting on my background knowledge rather than a fetched source are marked "(unverified, background knowledge)" and placed in Inferences or Gaps.

---

## 1. How does each engine define a model, and what does a new architecture cost?

### Takeaway
There are four families: per-architecture graph code in the engine (llama.cpp/ggml), exported/traced graphs (ExecuTorch, LiteRT-LM, ONNX Runtime GenAI, MNN), tensor library + model code (MLX/mlx-lm, candle/mistral.rs), and compiled artifacts (MLC/TVM). In every family a genuinely new architecture needs a human to write code; the difference is who (engine maintainer vs model vendor) and in which language. llama.cpp's cost is spread over a Python converter, a constants/tensor-name registry, and C++ graph code, with several switch sites that are easy to miss.

### Cited Findings
- llama.cpp: adding a model is four steps — convert to GGUF, define the architecture, build the GGML graph, optionally add a multimodal encoder in libmtmd. Files touched: a `TextModel`/`MmprojModel` subclass in the conversion folder, `gguf-py/gguf/constants.py` (`MODEL_ARCH`, `MODEL_ARCH_NAMES`, `MODEL_TENSORS`), `gguf-py/gguf/tensor_mapping.py`, `src/llama-arch.h`, `src/llama-arch.cpp` (`LLM_ARCH_NAMES`, possibly `LLM_KV_NAMES`, `LLM_TENSOR_NAMES`, `LLM_TENSOR_INFOS`), `src/llama-model-loader.cpp`, `src/llama-model.cpp` (a struct inheriting `llama_model_base` implementing `build_arch_graph`, registered in `llama_model_mapping`), plus `llama-model-saver.cpp` and mandatory-hparam lists (primary, via summary) — [HOWTO-add-model.md, HEAD](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/development/HOWTO-add-model.md)
- llama.cpp: the guide tells contributors to grep for `LLM_ARCH_` because a missed switch site is "a common cause of `test-llama-archs` CI failures" (via summary) — [HOWTO-add-model.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/development/HOWTO-add-model.md)
- llama.cpp: the arch string must be chosen carefully because renaming it later "breaks the community's existing files"; tensor names must end in `.weight` or `.bias` because tools such as `quantize` rely on it; GGML dimension order is typically the reverse of PyTorch's — [HOWTO-add-model.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/development/HOWTO-add-model.md)
- llama.cpp design tips worth copying: apply constant tensor modifications (for example folding `1 +` into a norm weight) at conversion time rather than in the graph; store constant scales as metadata and apply them at inference instead of folding into weights — [HOWTO-add-model.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/development/HOWTO-add-model.md)
- llama.cpp: after a new arch, the checklist is to confirm `cli`, `completion`, `imatrix`, `quantize`, `server` work and that the CUDA, Metal and CPU backends work; "Some GGML backends lack certain ops" and backend support "can be added in a separate PR" — [HOWTO-add-model.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/development/HOWTO-add-model.md)
- GGUF was designed partly because, pre-GGUF, each architecture needed its own conversion script and files did not identify their architecture — [GGUF spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- ExecuTorch: LLMs are exported either through ExecuTorch's own modular transformer-decoder definition (Llama 3.2, Qwen3) or through Hugging Face Transformers via Optimum ExecuTorch; the paper claims "Over 80% of models on Hugging Face's text generation leaderboard can be exported through Optimum ExecuTorch" (vendor claim) — [ExecuTorch paper, arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- ExecuTorch: `torch.export` marks sequence length dynamic so one graph serves prefill and decode; backends needing static shapes (QNN) get two exported models, one prefill padded to max context and one single-token decode — [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- ExecuTorch: workflow is two steps (export to `.pte`, run via C++/Swift/Java); three export paths are offered — native `export_llm`, Optimum, custom — [ExecuTorch LLM getting started](https://docs.pytorch.org/executorch/stable/llm/getting-started.html)
- ExecuTorch cost of the export approach: ops such as RMSNorm, SiLU and RoPE are decomposed into core ATen ops, which "makes it difficult to categorize/identify operators" when profiling and "contributes to a slight disadvantage for ExecuTorch" versus llama.cpp — [arXiv 2605.08195, Appendix A](https://arxiv.org/pdf/2605.08195)
- MNN-LLM: export replaces Linear with custom operators so ONNX export covers only the parameter-free graph; parameters are handled separately then converted to MNN format; conversion applies RMSNorm fusion and attention fusion (via summary) — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- ONNX Runtime GenAI: a model builder produces the ONNX graph plus `genai_config.json`, a JSON with `model` and `search` sections — [ORT GenAI config reference](https://onnxruntime.ai/docs/genai/reference/config.html)
- MLC LLM: a "model library" is compiled from a model architecture plus a quantization setting; the Python API can JIT-compile it; compiling requires the TVM Unity compiler; new architectures are requested by issue and added by writing a Relax model definition (docs are older; no 2026 status found) — [MLC compile docs](https://llm.mlc.ai/docs/compilation/compile_models.html)
- mlx-lm: unsupported models are added by filing an issue or submitting a PR; some models need `trust_remote_code` for the tokenizer — [mlx-lm README](https://raw.githubusercontent.com/ml-explore/mlx-lm/HEAD/README.md)
- mistral.rs: built on candle; claims 45+ architectures across text, vision/video/audio, speech, image generation and embeddings; architecture, weight format and chat template are auto-detected for supported HF and GGUF models; new model support is requested through issues (via summary) — [mistral.rs README](https://github.com/EricLBuehler/mistral.rs/blob/master/README.md)
- Ollama built its own engine (v0.7.0, May 2025) calling GGML directly from Go, stating this gave "a portable way to design custom inference graphs and tackle harder model architectures not available before in Ollama"; it had previously "relied on the ggml-org/llama.cpp project for model support" — [Ollama blog](https://ollama.com/blog/multimodal-models)

### Inferences
- For the reader's engine, "hand-written forward pass per architecture family" is the same choice as llama.cpp and candle, minus the generic graph. The measurable costs of the alternative (export) are visible in ExecuTorch's own paper: op decomposition overhead, duplicated embedding tables when a delegate lacks tied embeddings, two graphs for static-shape backends. None of these arise with a hand-written pass.
- The llama.cpp lesson that transfers directly: keep the number of places that enumerate architectures to one. Their own guide documents that scattered switch sites are a recurring CI failure cause. One Rust enum with exhaustive `match` gets this from the compiler for free.
- The second transferable lesson: push all model-specific weirdness into the converter (tensor renames, constant folding, dimension order), keep the runtime reading a canonical layout. Both llama.cpp (tips section) and MNN (fusions at conversion) do this.
- Time-to-support after a model release: I found no measured data. (Unverified, background knowledge:) mlx-lm and transformers-based paths typically support a new decoder-only model within days because the model file is ~100-300 lines of Python mirroring the reference; llama.cpp ranges from same-day (when vendors upstream support before release) to months for unusual architectures.

### Gaps
- No source gave lines-of-code per architecture for any engine. Could be measured directly by cloning repos (not done here).
- No measured "days from model release to support" comparison across engines was found.
- MLC LLM's 2026 maintenance status is unknown; only older docs and a mirror date (2026-03) surfaced.
- The HEAD llama.cpp HOWTO summary also mentioned a "Decision models (`POST /v1/systemone`)" section referencing PR #29818; I could not corroborate this from a second source and have not relied on it.

---

## 2. Memory management: weight loading, activation memory, KV cache, peak RAM

### Takeaway
The engines that do best on small devices treat memory as a planned budget: mmap-able aligned weights (GGUF, .pte segments), a pre-planned activation arena (ggml graph allocator, ExecuTorch AOT memory plan), and explicit tiering of rarely-touched data to flash (MNN-LLM puts the embedding table on flash and spills KV cache). MNN-LLM's flash-resident embedding is the direct published precedent for the reader's "row-read" weight class, with numbers.

### Cited Findings
- GGUF: tensor data is aligned to `general.alignment` (default 32, multiple of 8) explicitly so that "models can be loaded using `mmap` for fast loading and saving"; tensor offsets are relative to the tensor-data region — [GGUF spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- ggml graph allocator: usage is create allocator, optionally reserve from a worst-case graph, then allocate each real graph; `ggml_gallocr_alloc_graph` reallocates automatically if needed in the single-buffer case; inputs are allocated at the start in non-overlapping addresses and outputs are never freed or overwritten (header comments, read via mirror) — [ggml-alloc.h mirror](https://git.mitjafelicijan.com/llmnpc/tree/llama.cpp/ggml/include/ggml-alloc.h)
- ExecuTorch: "Memory planning is performed before serialization as the final preprocessing step. ExecuTorch analyzes the size and lifespan of each tensor to allocate space within fixed-size" arenas — [arXiv 2605.08195 §4.2](https://arxiv.org/pdf/2605.08195)
- ExecuTorch: "The core runtime does not create or manage heap-allocated memory or use C++ STL types which allocate or manage their own memory. All memory must be user provided via the MemoryManager abstraction" — [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- ExecuTorch .pte: segments are "discrete, aligned memory blocks that can be independently loaded and freed"; large delegate blobs "can be freed after model initialization to reduce peak memory"; "Page-aligned segments also support direct mmap access without additional copying"; a `DataLoader` interface allows file I/O or mmap strategies; a separate `.ptd` format stores named tensor data for weight sharing between PTE files — [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- ExecuTorch on a microcontroller (Raspberry Pi Pico 2): int8 quantization and operator fusion reduce the planned arena from 101.2 KiB to 3.8 KiB, total RAM about 11 KiB — [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- ExecuTorch runtime size: README states a 50 KB base footprint; an MLSys 2026 slide deck states portable runtime ~20 KiB (figures differ, measurement method not stated) — [ExecuTorch repo](https://github.com/pytorch/executorch); [MLSys 2026 slides](https://mlsys.org/media/mlsys-2026/Slides/3768_4KzY8Rk.pdf)
- ExecuTorch artifacts are larger than competitors': the XNNPACK delegate "does not yet support tied embeddings ... which results in a duplicated embedding table"; Vulkan stores pre-computed per-group weight sums whose overhead grows at smaller group sizes; QNN uses 16-bit embeddings and 8-bit LM head which prevents tying — [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- ExecuTorch LLM memory features: flash-style attention that avoids materialising intermediate attention tensors; a per-channel quantized KV cache with quantized attention; for sliding-window attention (Gemma 3) cache positions tracked in a separate array so the KV cache is never shifted — [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- ExecuTorch Vulkan stores KV cache as fp32 while llama.cpp uses fp16 cache tensors; the paper names this as a cause of its slower attention at head dim 128 — [arXiv 2605.08195, A.2](https://arxiv.org/pdf/2605.08195)
- MNN-LLM (Qwen2 7B): embedding is 1.09B of 7.07B parameters (~15%); embedding weights are kept on flash in bfloat16, one row (~7 KB) read per decode step; this saves ~2.18 GB DRAM at an estimated ~1.4 per ten-thousand decode-time cost (via summary) — [arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- MNN-LLM KV cache: starts in DRAM, overflow beyond a threshold spills to flash, prefetched during the current layer's MLP and next layer's QKV projection; paper's estimate is that flash-resident KV for up to ~3072K tokens is hidden behind compute, after which each extra 1K tokens adds ~1 ms (via summary; paper's own model, not independently verified) — [arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- MNN-LLM KV quantization: keys int4/int8, values fp8 so appending new values needs no re-quantization of old ones — [arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- ONNX Runtime GenAI: without `past_present_share_buffer`, the present KV buffers "are re-allocated before every forward pass of the model and copied to the past KV cache buffers"; with sharing, cache size is determined by `max_length` (pre-allocated) — [ORT GenAI how-to](https://onnxruntime.ai/docs/genai/howto/past-present-share-buffer.html)
- mlx-lm: offers a rotating fixed-size KV cache (`--max-kv-size`), chunked prefill (`--prefill-step-size`, default 2048; smaller lowers peak memory), prompt cache files saved as safetensors; wiring model memory needs macOS 15+ — [mlx-lm README](https://raw.githubusercontent.com/ml-explore/mlx-lm/HEAD/README.md)
- mlx-lm issue: the server wires ~75% of RAM at startup via `mx.set_wired_limit(...)`; wired memory cannot be paged; reporter describes a crash on a 96 GB machine (user bug report, status not checked) — [mlx-lm issue #883](https://github.com/ml-explore/mlx-lm/issues/883)
- MoE and wired memory on Apple GPU: Qwen3-30B-A3B Q6_K wires ~27 GiB of expert weights on an M3 Pro 36 GB; "Wired memory on Apple Silicon can't be compressed or swapped"; Metal must wire buffers before execution so OS paging does not help — [llama.cpp discussion #23324](https://github.com/ggml-org/llama.cpp/discussions/23324)
- Measured RAM on phone, ExecuTorch own benchmark: Llama 3.2 1B BF16 on OnePlus 12 — 2,358 MiB model, 3,185 MiB RSS; 4-bit quantized variants cut memory ~41% on average versus BF16 (vendor-reported) — [PyTorch blog / ExecuTorch repo, via search summary](https://pytorch.org/blog/executorch-beta/)
- Model artifact sizes for the same model at 4-bit group-size 32 (MiB), Llama 3.2 1B: ExecuTorch XNNPACK 821, llama.cpp Q4_0 728, ONNX 769, LiteRT 667; Phi-4 mini: ET 2428, llama.cpp 2216, ONNX 2337 — [arXiv 2605.08195 Table 5](https://arxiv.org/pdf/2605.08195)

### Inferences
- The reader's three-way weight classification maps onto published practice: "row-read" = MNN's flash embedding (and by extension an untied LM head should stay dense, since it is touched in full every token); "never-read" has a MoE analogue in the discussion #23324 data (see section 8). MNN quantifies the win: ~15% of a 7B model's parameters leave DRAM for a negligible decode cost.
- On CPU with plain mmap, cold experts and embedding rows are left to the page cache for free; the wired-memory problem in #23324 is GPU-specific. A CPU-first engine gets MoE paging nearly for free but must avoid any load-time pass that touches every page (checksums, prefault, madvise WILLNEED on everything).
- Tied embeddings: ExecuTorch's size penalty shows the cost of an abstraction that cannot express sharing. With row-read embedding plus dense LM head, a tied model needs both access patterns over one tensor; plan that explicitly (one mapping, two access paths) rather than duplicating.
- fp16 KV cache is the mainstream default (llama.cpp); quantized KV (MNN int8 keys / fp8 values, ExecuTorch per-channel) is an established further step for long contexts on small RAM. Append-only friendly formats (MNN's fp8 values) matter more than raw bit-width.
- Static pre-planned scratch is strictly simpler with a hand-written forward pass than with a graph: buffer sizes are known from config and max batch, so a single arena sized at load replaces ggml's gallocr and ExecuTorch's planner.

### Gaps
- No independent study measuring peak RSS across llama.cpp / MNN / ExecuTorch / LiteRT-LM / MLC for the same model on the same device was found. The 2026 NPU study explicitly does not report memory.
- I did not read llama.cpp's `llama-memory` / KV cache source directly; KV layout details beyond "fp16 cache tensors" (from the ExecuTorch paper) are unverified here.
- LiteRT-LM memory behaviour: no figures found.

---

## 3. Kernel strategy and backend abstraction

### Takeaway
Hand-written, quant-format-specific CPU kernels win or tie against delegate/BLAS approaches on phones: in ExecuTorch's own March-2026 benchmark llama.cpp CPU matches or beats XNNPACK on decode and beats ONNX Runtime and LiteRT clearly. MNN-LLM's gain over llama.cpp comes from weight layout repacking chosen per instruction set (sdot vs i8mm) and big.LITTLE-aware work splitting, not from a more general abstraction. Multi-backend support is where complexity and bugs concentrate.

### Cited Findings
- CPU, Samsung S25 Ultra (Snapdragon 8 Elite), 4-bit group size 32, tokens/s min-max, framework versions as of 2026-03-31. Llama 3.2 1B: ET XNNPACK prefill 524.6-528.9 / decode 65.9-67.1; llama.cpp 512.7-537.8 / 65.6-66.5; ONNX 284.1-328.8 / 60.4-64.7; LiteRT 143.5-149.6 / 31.4-33.0. Qwen3 0.6B: ET 716.6-732.6 / 72.3-72.7; llama.cpp 747.7-750.4 / 97.9-100.8; ONNX 387.7-443.9 / 60.3-65.1; LiteRT 150.8-153.4 / 11.9-12.5. Phi-4 mini: ET 143.6-159.7 / 18.5-19.9; llama.cpp 151.2-153.3 / 22.1-22.9; ONNX 60.0-65.7 / 17.4-18.3 (benchmark run by the ExecuTorch team) — [arXiv 2605.08195 Table 5](https://arxiv.org/pdf/2605.08195)
- Same table, Pixel 9 Pro XL (Tensor G4) CPU, Llama 3.2 1B: ET 235.5-245.9 / 31.3-33.0; llama.cpp 158.1-202.4 / 29.6-30.9; ONNX 133.3-156.7 / 22.6-27.1; LiteRT 94.0-99.2 / 19.9-20.7 — [arXiv 2605.08195 Table 5](https://arxiv.org/pdf/2605.08195)
- Why llama.cpp decodes faster on CPU: "Linear layers are at parity across frameworks (11.22 vs 12.10 ms for Llama). The dominant gap is SDPA; llama.cpp's implementation is 1.1-2.3x faster than XNNPACK's custom sdpa for single-query decode (1.71 vs 1.95 ms on Llama, 2.39 vs 5.37 ms on Qwen, 4.36 vs 10.01 ms on Phi4)" — [arXiv 2605.08195 A.1](https://arxiv.org/pdf/2605.08195)
- Quant format difference in that comparison: ExecuTorch uses 8da4w (int8 dynamic activations x int4 weights, group size 32); llama.cpp Q4_0 uses int4 weights group size 32 with a 6-bit group-wise LM head — [arXiv 2605.08195 Appendix A](https://arxiv.org/pdf/2605.08195)
- Group size matters: ET XNNPACK at group size 128 vs 32 raises Llama 3.2 1B prefill from ~527 to ~654 tok/s and shrinks the file from 821 to 742 MiB — [arXiv 2605.08195 Table 5](https://arxiv.org/pdf/2605.08195)
- GPU is not a free win: S25 Ultra llama.cpp OpenCL Llama 3.2 1B decode 36.7-42.0 tok/s versus 65.6-66.5 on CPU; llama.cpp "currently only contains optimized compute shaders for Adreno GPUs", so on the Pixel's Mali GPU it gets 36.0-38.7 prefill / 15.7-18.3 decode — [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- The per-quant-type cost on GPU: llama.cpp's 6-bit LM-head compute shader is 3.8-6.7x slower than ExecuTorch Vulkan's 4-bit linear shader (9.74 vs 2.58 ms Llama; 40.86 vs 6.06 ms Phi4) — [arXiv 2605.08195 A.2](https://arxiv.org/pdf/2605.08195)
- MNN-LLM CPU kernel tiling parameters (ep, hp, lp): ARM sdot 12/8/4; ARM i8mm 10/8/8; AVX2 4/8/4; AVX512 4/64/4; weights are re-laid-out as [h/hp, l/lp, hp, lp]; when i8mm is detected weights are rearranged with lp=8; `smmla` is stated to have twice `sdot` throughput (via summary) — [arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- MNN-LLM uses W4A8/W8A8 on CPU to exploit int8 dot-product instructions, W4A16/W8A16 on GPU; all weight quantization asymmetric; LM head prioritised for int8 — [arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- MNN-LLM threading: measures per-core capability at startup and splits work by per-core load rate rather than uniformly (Snapdragon 8 Gen 3: 1 prime + 3 performance cores used) — [arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- MNN-LLM uses float16 on ARMv8.2+ (stated 2x float32 NEON throughput) but keeps softmax in float32 and divides the query by sqrt(dk) before the QK product to avoid fp16 overflow (>65,504) — [arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- MNN-LLM vendor-reported results (Xiaomi 14, 4 threads, Qwen2 1.5B/7B, Llama3 8B): CPU prefill 8.6x and decode 2.3x faster than llama.cpp; published at an MMAsia '24 workshop, so this compares against 2024 llama.cpp — [arXiv 2506.10443](https://arxiv.org/html/2506.10443v1)
- ExecuTorch delegate model: each backend provides an AOT compiler producing a "delegate blob" plus a runtime to execute it; a partitioner routes supported subgraphs — [arXiv 2605.08195 §4.4](https://arxiv.org/pdf/2605.08195)
- ExecuTorch reported 50.2 tok/s decode and 260 tok/s prefill for quantized Llama 3.2 1B on OnePlus 12 "using the latest CPU kernels from XNNPACK and Kleidi libraries" (vendor) — [PyTorch blog](https://pytorch.org/blog/executorch-beta/)
- NPU reality check: llama.cpp's NPU backend MatMul uses only the Hexagon vector unit (HVX), not the matrix unit (HMX); llama.cpp NPU on Qwen2.5-7B produced perplexity above 1000; framework gaps are much larger on NPU than CPU/GPU (via summary) — [arXiv 2607.05475](https://www.alphaxiv.org/abs/2607.05475)
- llama.cpp contributing guide flags new quantization data types as carrying disproportionate maintenance burden (via search summary) — [llama.cpp CONTRIBUTING.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/CONTRIBUTING.md)
- candle: an older issue reports its custom matmul ran ~1.5-2x slower than Accelerate on M1 (old; may not reflect current candle) — [candle issue #313](https://github.com/huggingface/candle/issues/313)
- Burn 0.22 deprecates its LibTorch backend in favour of CubeCL backends (CUDA, ROCm, Metal, Vulkan, WebGPU) written once in Rust — [burn 0.22 docs](https://docs.rs/crate/burn/0.22.0)

### Inferences
- With linear layers "at parity" between XNNPACK and ggml, the 4-bit matmul is no longer where engines differ on modern ARM; the differentiators are single-token attention, per-op overhead, and prefill tiling. For a hand-written pass, a tight fused attention loop for decode (one query row against the cache) is cheap to write and is exactly where the exported-graph engines lose.
- One quant format, one kernel per ISA. llama.cpp's breadth (Q4_0, Q4_K, Q5_K, Q6_K, IQ*, ...) multiplies by backends; the 6-bit LM-head shader being 4-7x slower is a concrete case of a format that is fine on CPU and neglected elsewhere. The maintainers themselves flag new quant types as a burden.
- MNN's two ideas are cheap for a from-scratch engine to adopt: (a) repack 4-bit blocks at load or quantize time into the layout the detected ISA wants (the reader owns the quantizer, so emit it directly, or choose a layout that serves both sdot and i8mm); (b) weight thread chunk sizes by measured core speed instead of an even split, which matters on every phone SoC.
- GPU/NPU backends should be explicitly out of scope initially: on the best phone SoC CPU decode beats or matches GPU decode for 1B-4B models in three independent data sets (ExecuTorch paper, NPU study, MoE discussion), and NPU decode costs 2-4x the energy per token (section 9).

### Gaps
- MNN-LLM vs current (2026) llama.cpp CPU: the 8.6x prefill claim predates llama.cpp's later ARM work; the 2026 NPU study's CPU table (via summary) listed only llama.cpp and GENIE CPU numbers, so no current independent MNN-vs-llama.cpp CPU figure was obtained.
- I did not obtain x86 (AVX2/AVX-512) cross-engine edge comparisons.
- No source quantified backend-abstraction cost in lines of code.

---

## 4. Model file formats and metadata

### Takeaway
GGUF's single self-describing file (typed KV metadata, tokenizer, chat template, aligned mmap-able tensors) is the most copied design decision in this space and is praised for removing model-specific code paths; its known holes are multimodal projectors living in a second file, no capability flags (tools/thinking are detected by substring-matching the template), and missing fields relative to upstream HF repos. Exported-graph formats (.pte, ONNX + genai_config.json, .litertlm) bundle the compute graph as well, which ties files to exporter and backend versions.

### Cited Findings
- GGUF design goals: single-file deployment, extensible, mmap compatibility, easy to use, full information; loadable with a small amount of code and no external libraries; "new information can be added to models without breaking compatibility with existing models" — [GGUF spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- GGUF fixed specific GGML/GGJT failures: files did not identify architecture; adding/removing hyperparameters was a breaking change detectable only by heuristics; quantization version was packed into `ftype` inconsistently — [GGUF spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- GGUF structure: header (magic, version, tensor count, KV count), typed KV pairs, tensor infos (name <=64 bytes, up to 4 dims, type, offset), padding to `general.alignment`, tensor data. Versions: v2 widened counts to uint64, v3 added big-endian. Version "should only be increased for structural changes"; legacy keys (old RoPE scaling) must be supported "indefinitely" — [GGUF spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- GGUF tokenizer keys: `tokenizer.ggml.model`, `.tokens`, `.scores`, `.token_type`, `.merges`, `.added_tokens`, special token ids, optional embedded `tokenizer.huggingface.json`, and `tokenizer.chat_template` (Jinja string) — [GGUF spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- Independent engine author (NobodyWho) on GGUF: one file versus scattered HF JSON or layered Ollama OCI images is "really neat"; "parsing and using that stuff lets us avoid a lot of model-specific codepaths"; a recent addition allows the sampler chain to be specified in the model file (`general.sampling.sequence`), though many models omit it — [What's in a GGUF](https://www.nobodywho.ooo/posts/whats-in-a-gguf/)
- Same author's criticisms: tool-call formats are hard-coded per model in each engine (wants a grammar in the file); upstream `think_token` is typically not carried into GGUF conversions; the separate projector file "breaks the just-one-file ergonomics"; no feature flags, so tool support is detected by "substring matching on the chat template", which is "obviously hacky" — [What's in a GGUF](https://www.nobodywho.ooo/posts/whats-in-a-gguf/)
- llama.cpp multimodal still needs two files (model + mmproj); the mtmd README says integrating encoder diversity directly into libllama "is currently challenging" (via mirror summary) — [mtmd README (Debian mirror)](https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/tools/mtmd/README.md)
- .pte: flatbuffer program plus aligned segments, supports multi-method files and program/data separation via `.ptd` — [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- ONNX: `.onnx` holds the graph and a separate `.onnx.data` holds weights — [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- .litertlm: described by third-party guides as a single archive bundling quantized weights/graph, tokenizer, chat template and inference metadata such as context length and sampler settings (secondary sources) — [EdgeML ebook chapter](https://mjrovai.github.io/EdgeML_Made_Ease_ebook/raspi/litert-lm/litert-lm.html)
- mistral.rs supports safetensors, GGUF, and its own UQFF format — [mistral.rs README](https://github.com/EricLBuehler/mistral.rs/blob/master/README.md)
- Format churn examples: llama.cpp removed `libllava` and `clip-quantize-cli` (#13460) and made `clip.h` private (#13510) during the mtmd transition; LiteRT-LM C API 1.0.0 contained breaking changes (fallible functions now return status with out-parameters) — [mtmd commit history (mirror)](https://git.peisongxiao.com/CS348Project/llama.cpp/src/tag/b5220/examples/llava); [LiteRT-LM repo](https://github.com/google-ai-edge/LiteRT-LM)

### Inferences
- For a private format, copy GGUF's structure, not necessarily its bytes: typed KV metadata + aligned tensor table + data region, architecture string, format version bumped only for structural change, everything else as optional keys with defaults. This is the property that let GGUF absorb three years of new architectures with only three structural versions.
- Things GGUF lacks that a new format can add cheaply on day one: (a) explicit capability flags (tools, thinking, vision, audio); (b) the vision/audio encoder tensors in the same file under a namespace; (c) per-tensor access-class hint (dense / row-read / never-read) so the loader can set madvise policy without heuristics; (d) declared special-token roles including think tokens; (e) a quantizer/version stamp and a reference-logit checksum for validation (section 7).
- Reading GGUF as an import path (convert once into the native format) gets the whole community model zoo, including tokenizer and template, without making GGUF's quant zoo a runtime burden. candle, mistral.rs and Ollama all chose GGUF compatibility for this reason (inference from their feature lists).
- Never rename the architecture string or tensor names after release — the llama.cpp guide states the cost explicitly.

### Gaps
- No primary-source specification of `.litertlm` internals was retrieved; the description above is from third-party guides.
- I found no documented large-scale breakage from GGUF v1->v2->v3 itself; the well-known breakage era (unverified, background knowledge) is the pre-GGUF GGML/GGJT format changes in 2023 and the 2024 BPE pre-tokenizer change that required re-converting models.

---

## 5. Tokenization and chat templates

### Takeaway
llama.cpp reimplements tokenizers in C++ and guards them with a pre-tokenizer hash registry; this has been a persistent source of friction (unrecognised fine-tune tokenizers refuse to convert). It ran Jinja templates through minja (2025) and then wrote its own Jinja engine (PR #18462) plus a PEG parser layer for model output. Python-side engines (mlx-lm) simply call the Hugging Face tokenizer's `apply_chat_template`. Double-BOS from template-plus-tokenizer both adding BOS is the canonical silent bug.

### Cited Findings
- llama.cpp: adding a new tokenizer requires updating `convert_hf_to_gguf_update.py` to fetch it from a reference model; "Don't add a new tokenizer if it's the same tokenizer as one already used" — [HOWTO-add-model.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/development/HOWTO-add-model.md)
- llama.cpp fingerprints BPE pre-tokenizers by hashing tokenizer output on canonical test strings; an unknown hash stops conversion with "BPE pre-tokenizer was not recognized - update get_vocab_base_pre()"; users fine-tuning models (report involves a Qwen3.5-4B fine-tune) hit this, and running the update script is not a guaranteed fix (forum reports) — [HF forum thread](https://discuss.huggingface.co/t/the-bpe-pre-tokenizer-was-not-recognized/175714)
- The `tokenizer.ggml.pre` key was introduced with the Llama 3 BPE pre-tokenization fix (PR #6920) — [commit mirror](https://cdn04132025.gitlink.org.cn/replica/llama.cpp/commit/f4ab2a41476600a98067a9474ea8f9e6db41bcfa)
- llama.cpp runs a CI workflow dedicated to checking pre-tokenizer hashes — [pre-tokenizer-hashes.yml (mirror)](https://sources.debian.org/src/llama.cpp/7965%2Bdfsg-1/.github/workflows/pre-tokenizer-hashes.yml)
- Jinja history in llama.cpp: minja-based Jinja support arrived in PR #11016; a new in-tree engine was introduced in PR #18462 ("common : implement new jinja template engine"), described as "originally inspired by huggingface.js's jinja package" — [common/jinja README (Debian mirror)](https://sources.debian.org/src/llama.cpp/7965%2Bdfsg-1/common/jinja/README.md)
- Double BOS: commit "common : fix double bos, use common_chat_templates for add_bos and add_eos (#15326)" fixed a path where two BOS tokens were added; the root pattern is a template that already emits BOS while the tokenizer also adds one; some GGUFs set `add_bos_token` false for this reason (GLM-4, PR #13099) — [commit mirror](https://cdn04132025.gitlink.org.cn/replica/llama.cpp/commit/cde383323959544abe10a4d79e1d3e1ee479933c); [PR #13099](https://github.com/ggml-org/llama.cpp/pull/13099)
- The same double-BOS class appears on the HF side: "duplicated bos_token when using apply_chat_template with Tokenizer" — [DeepSeek-R1-Distill discussion](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/discussions/20)
- mlx-lm formats chats with `tokenizer.apply_chat_template(...)` and accepts a `tokenizer_config` override (for example to set `eos_token`) — [mlx-lm README](https://raw.githubusercontent.com/ml-explore/mlx-lm/HEAD/README.md)
- ExecuTorch "provides a C++ tokenizer that can be deployed to native platforms with minimal dependencies"; the runner loads a `.pte` plus a tokenizer file — [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195); [ExecuTorch repo](https://github.com/pytorch/executorch)
- Engines use different Jinja implementations with "a sizeable performance difference" between them (author downplays it as a bottleneck) — [What's in a GGUF](https://www.nobodywho.ooo/posts/whats-in-a-gguf/)
- Older multimodal CLI (`llava-cli`) "lacked support for the increasingly complex chat templates required by these models", one motivation for libmtmd — [mtmd README (mirror)](https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/tools/mtmd/README.md)

### Inferences
- In Rust the lazy, correct path exists and llama.cpp did not have it: the Hugging Face `tokenizers` crate is the reference implementation, and `minijinja` is a mature Jinja engine (unverified, background knowledge: mistral.rs and candle use `tokenizers`; mistral.rs uses minijinja for templates). Using them removes llama.cpp's whole class of pre-tokenizer hash problems. The cost is binary size and needing `tokenizer.json` content, which can be embedded verbatim in the model file (GGUF already defines `tokenizer.huggingface.json` for this).
- If a from-scratch tokenizer is wanted for size reasons, the mandatory test is exact token-id equality against the HF tokenizer on an adversarial corpus (unicode, whitespace runs, special tokens inside text, numbers), per model, in CI. llama.cpp's hash registry is a weaker version of this.
- A Jinja interpreter is needed in practice: llama.cpp abandoned hard-coded templates and went through two interpreters. Templates now carry tool-calling and thinking logic that string templates cannot express.
- Make "who adds BOS" a single explicit decision in one place: tokenize the rendered template with add-special-tokens off, and assert at load that the rendered prompt does not start with two BOS ids.

### Gaps
- I did not directly confirm from source which tokenizer/Jinja libraries candle, mistral.rs, MNN-LLM, LiteRT-LM and ONNX Runtime GenAI use; the mistral.rs README summary did not mention Jinja.
- I could not confirm whether minja is fully removed from llama.cpp as of November 2026; sources show the new engine exists and a downstream fork notes the minja polyfill being disabled in mainline.

---

## 6. Sampling and output control

### Takeaway
A usable engine needs: a small ordered sampler chain, correct stop/EOS handling, and some form of constrained decoding for JSON/tool calls. Tool-call parsing is the part that sprawls — every engine ends up with per-model parsers; llama.cpp moved to a PEG-parser infrastructure and an automatic parser generator to contain it. Constrained decoding has measurable accuracy and speed benefits in an academic benchmark.

### Cited Findings
- JSONSchemaBench evaluated six constrained-decoding frameworks including llama.cpp's grammar module, XGrammar and Guidance (llguidance); constrained decoding can speed generation by ~50% versus unconstrained, and the best framework supports about twice as many schemas as the worst; GSM8K accuracy: Guidance 83.8%, XGrammar 83.7%, llama.cpp 82.4%, unconstrained 80.1% (via summary) — [JSONSchemaBench, arXiv 2501.10868](https://arxiv.org/html/2501.10868v3)
- vLLM: XGrammar integration brought up to 5x improvement in time-per-output-token under load (Jan 2025, vendor) — [vLLM blog](https://vllm.ai/blog/2025-01-14-struct-decode-intro)
- vLLM community advice (2026 forum, anecdotal): prefer JSON-schema constraints to complex BNF/EBNF grammars for speed — [vLLM forum](https://discuss.vllm.ai/t/as-of-july-2026-what-are-some-general-tips-in-improving-the-speed-of-guided-decoding-in-vllm/2845)
- Grammar compile cost per unique schema (secondary blog, unverified): Outlines seconds; XGrammar 0.12-0.30 s; Guidance under 60 ms — [tianpan.co blog](https://tianpan.co/blog/2026/04/16/grammar-constrained-generation-output-reliability)
- llama.cpp has a PEG parser implementation in `common` for parsing model output (developer doc `parsing.md`); tool calls and content are extracted from the stream with it; a draft PR migrates the per-model parsers to this infrastructure — [parsing.md (Debian mirror)](https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/docs/development/parsing.md); [PR #18353 mirror](https://gh.r-mj.com/ggml-org/llama.cpp/pull/18353)
- Release notes still show per-model parser work (a MiniCPM5 parser in b9833), i.e. the per-model burden continues — [release b9833](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b9833)
- Each engine hard-codes parsers for tool-call formats such as Qwen3, Qwen3.5, Gemma 4; detecting tool support is done by substring-matching the template — [What's in a GGUF](https://www.nobodywho.ooo/posts/whats-in-a-gguf/)
- GGUF can now carry the sampler chain order (`general.sampling.sequence`); many models omit it and rely on llama.cpp's default order — [What's in a GGUF](https://www.nobodywho.ooo/posts/whats-in-a-gguf/)
- mlx-lm exposes `sampler` and `logits_processors` callables on `generate`/`stream_generate`, with stock ones in `sample_utils`; its README does not mention structured output — [mlx-lm README](https://raw.githubusercontent.com/ml-explore/mlx-lm/HEAD/README.md)
- LiteRT-LM: function calling via tool-use APIs, constrained decoding with GPU logit masking, speculative decoding via MTP drafters (claimed "up to 3x faster" for Gemma 4) — [LiteRT-LM repo](https://github.com/google-ai-edge/LiteRT-LM)
- mistral.rs: tool calling with grammar enforcement and a strict schema mode — [mistral.rs README](https://github.com/EricLBuehler/mistral.rs/blob/master/README.md)
- ExecuTorch explicitly invites users to write their own tokenizer and sampler; QNN and CoreML backends support speculative decoding — [ExecuTorch LLM docs](https://docs.pytorch.org/executorch/stable/llm/getting-started.html); [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)

### Inferences
- Essential set for a small engine: temperature, top-k, top-p (min-p optional), repetition penalty, seedable RNG; EOS/EOT set from metadata plus user stop strings with held-back partial matches so a stop string is never streamed; UTF-8-safe streaming (do not emit incomplete code points).
- Constrained decoding: `llguidance` is a Rust crate (unverified, background knowledge: it is the engine behind Guidance, has an optional llama.cpp integration, and consumes JSON Schema and Lark-like grammars). Depending on it is far cheaper than writing a GBNF engine, and the benchmark above has it at the top on both coverage-related accuracy and compile cost. Put it behind a "logit mask" trait so it stays optional.
- Tool-call parsing: do not build a per-model parser zoo. The cheapest robust approach is to force the tool-call syntax with the grammar (so the output is parseable by construction) and support a small number of wire formats declared in model metadata. This is what the GGUF critic asks model files to carry.
- Skip: speculative/MTP decoding, beam search, logprobs APIs, sampler zoo (mirostat, DRY, XTC...). ORT GenAI's KV buffer sharing being incompatible with beam search illustrates that rarely-used search modes constrain the hot path.

### Gaps
- No source found comparing sampler-chain designs or measuring their cost.
- SGLang's structured-output backend details were not found in this pass.
- I did not verify llguidance's current API/licensing from its repo.

---

## 7. Correctness and testing practice

### Takeaway
The standard practice for validating quantization is llama.cpp's perplexity tool in KL-divergence mode against saved FP16 logits, reporting mean KLD, perplexity ratio and top-token agreement. For validating a new architecture, practices are weaker than expected: llama.cpp's own guide lists "run the examples on three backends" plus an eval-callback tensor dump rather than a mandatory reference-logit comparison; ExecuTorch ships tooling to compare intermediate tensors against a reference model.

### Cited Findings
- llama.cpp KLD workflow: record baseline logits from the FP16/BF16 model with `--kl-divergence-base`, then run the quantized model with `--kl-divergence`; output includes perplexity ratio and a "Same top p" agreement rate; uncertainty on mean KLD assumes Gaussian per-token distribution (questioned in PR #4739 thread) — [perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md); [PR #4739](https://github.com/ggerganov/llama.cpp/pull/4739)
- Cost: base logits file can reach 11 GiB (LLaMA 2) or 37 GiB (LLaMA 3) on Wikitext-2; the README warns its numbers are not directly comparable to other projects' — [perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md)
- A third-party MLX tool (`mlx-kld`) replicates the method for MLX quantizations, i.e. KLD-vs-reference has become the cross-engine norm — [mlx-kld on PyPI](https://pypi.org/project/mlx-kld/)
- llama.cpp new-arch debugging tools: `llama-eval-callback` to inspect graph tensors; `llama-mtmd-debug` for the multimodal encoder; `test-llama-archs` CI; `@ModelBase.example(...)` requires a non-gated test model or "tiny random weights" — [HOWTO-add-model.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/development/HOWTO-add-model.md)
- ExecuTorch Inspector: "When a model is producing incorrect outputs, intermediate tensor values can be inspected and compared to a reference model to identify the source of the error" — [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- Silent-bug classes documented in sources above: double BOS (template + tokenizer) — [#15326 commit](https://cdn04132025.gitlink.org.cn/replica/llama.cpp/commit/cde383323959544abe10a4d79e1d3e1ee479933c); pre-tokenizer mismatch — [PR #6920 commit](https://cdn04132025.gitlink.org.cn/replica/llama.cpp/commit/f4ab2a41476600a98067a9474ea8f9e6db41bcfa); reversed dimension order between PyTorch and GGML — [HOWTO-add-model.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/development/HOWTO-add-model.md); fp16 overflow in attention (MNN scales Q before QK, keeps softmax fp32) — [arXiv 2506.10443](https://arxiv.org/html/2506.10443v1); a backend producing garbage without erroring (llama.cpp NPU, PPL > 1000 on Qwen2.5-7B) — [arXiv 2607.05475](https://www.alphaxiv.org/abs/2607.05475); a framework's self-reported speed not matching wall-clock (mllm logging ~4,858 tok/s while observed decode was ~0.5 tok/s) — [arXiv 2507.08505](https://arxiv.org/html/2507.08505v1)
- Activation quantization is a real accuracy trade: W4A16 on GENIE gave ~2x throughput and 53-67% lower energy but raised perplexity 4.7-20.7% — [arXiv 2607.05475](https://www.alphaxiv.org/abs/2607.05475)

### Inferences
- A three-tier test ladder that fits a small codebase: (1) unquantized f32 forward pass vs PyTorch/transformers logits on fixed prompts, max-abs-diff and top-1 agreement, plus per-layer hidden-state dumps for bisecting — this catches architecture bugs (RoPE variant, norm placement, dimension order); (2) quantized vs own f32: mean KLD and top-1 agreement on a few thousand tokens — this validates the quantizer and kernels; (3) tokenizer id-equality and rendered-template string-equality vs HF. Each new model must pass all three before being listed as supported.
- Keep tier-1 cheap by storing only top-k logits or a hash of argmax sequences in the repo rather than tens of GiB of logits.
- Always sanity-check throughput with wall-clock time around the generate call (the mllm example shows internal counters can be wrong by four orders of magnitude).
- A perplexity gate catches the "silently wrong but fluent-looking" class: a PPL-over-threshold check per model/backend would have flagged the NPU failure reported in the study.

### Gaps
- I found no primary source describing systematic per-release logit-regression testing in any of the engines (it may exist in CI; not confirmed).
- No published catalogue of silent bugs per engine was found; the list above is assembled from individual sources.

---

## 8. Mixture-of-experts and multimodal support

### Takeaway
MoE fits a graph engine as one indexed-matmul op (`mul_mat_id`) but the memory side has needed repeated bolt-ons (CPU-expert flags, expert caches, a disk-paging RFC). Community measurements show strong expert locality that a mmap-first CPU engine can exploit. Multimodal was llama.cpp's most painful area: per-model CLIs, a full rewrite into libmtmd, and still two files; Ollama cited multimodal as the reason to build its own engine. ExecuTorch and llama.cpp both converge on "split into encoder, projector, text decoder; feed embeddings into the decoder".

### Cited Findings
- llama.cpp MoE memory controls: `--cpu-moe` / `--n-cpu-moe N` keep expert tensors in CPU RAM while the rest is on GPU (guide with gpt-oss-120b example, 36 layers) — [HF blog guide](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide)
- Further bolt-ons: a hot-expert cache PR that only engages at `n_tokens == 1` and otherwise falls back to stock `mul_mat_id`, author-reported 56 vs 33 tok/s on one configuration, initially correct only on CUDA — [PR #26563](https://github.com/ggml-org/llama.cpp/pull/26563); a November 2026 release note describes CPU execution for expert-cache misses (PR #30966; details not independently confirmed) — [release b8648 listing](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b8648)
- Disk-paging RFC (May 2026): per-layer pool of N expert slots, LRU, misses loaded with `pread` from the GGUF, `MUL_MAT_ID` unchanged, exact results. Qwen3-30B-A3B Q6_K on M3 Pro 36 GB: vanilla ~27.2 GiB wired / 38.1 tok/s; 64 of 128 slots ~16.1 GiB / 27.5 tok/s; 32 slots ~10.6 GiB / 22.1 tok/s; 16 slots ~7.8 GiB / 15.7 tok/s; 8 slots ~6.3 GiB / 12 tok/s. Author later ran the same model on an M1 Pro 16 GB at ~13 tok/s (author-reported PoC) — [discussion #23324](https://github.com/ggml-org/llama.cpp/discussions/23324)
- Expert locality (community benchmark in the same thread, M1 Air 16 GB): hit rate ~6% with a random slot profile, ~42% calibrated on ~10 tokens, ~56% calibrated + LRU, ~88% with an oracle top-32-per-layer set; SLRU gave no improvement over LRU; the author notes results depend on model sparsity and that some models spread knowledge more uniformly across experts — [discussion #23324](https://github.com/ggml-org/llama.cpp/discussions/23324)
- I/O path matters for cold experts: on Windows/CUDA with GLM-4.5-Air Q4_K_M (16 GB VRAM, 32 GB RAM), mmap paging read at ~377 MB/s versus ~2.80 GB/s with overlapped explicit reads; baseline mmap 0.43 tok/s, async read pool 0.66 tok/s; an oversized 24 GiB RAM tier collapsed to 0.12 tok/s under memory pressure (single community report) — [discussion #23324](https://github.com/ggml-org/llama.cpp/discussions/23324)
- Commenter point: on Linux plain `--mmap` already gives on-demand behaviour for CPU; the PoC is needed because Metal must wire buffers — [discussion #23324](https://github.com/ggml-org/llama.cpp/discussions/23324)
- The llama.cpp guide lists "mandatory-hparam lists (such as MoE requirements)" among the switch sites to update for a new arch — [HOWTO-add-model.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/development/HOWTO-add-model.md)
- candle has a PR porting llama.cpp's two-pass Metal `mul_mm_id` kernel design (map pass + matmul pass) — [candle PR #3555 (mirror)](https://github.gg22.workers.dev/huggingface/candle/pull/3555)
- mistral.rs lists MoE models (for example Gemma 4 26B-A4B) and an "AnyMoE" feature to build an MoE on any base model — [mistral.rs README](https://github.com/EricLBuehler/mistral.rs/blob/master/README.md)
- llama.cpp multimodal history: LLaVA 1.5 introduced `llava.cpp`/`clip.cpp` and `llava-cli`; later models accumulated model-specific CLIs; PR #12849 introduced libmtmd as replacement with goals of a single unified CLI and both audio and image input; #13012 added `mtmd-cli`; #12898 brought vision to the server; #13460 removed libllava; #13510 made `clip.h` private; README states multimodal is "under very heavy development, and breaking changes are expected" (via mirrors) — [mtmd README (mirror)](https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/tools/mtmd/README.md)
- llama.cpp current multimodal rules: reuse an existing encoder graph (siglip, pixtral, qwen) with a model-specific projector where possible — "it is generally better to extend an existing model than to duplicate code"; model-specific APIs or CLIs are called "an anti-pattern"; prompts must come from the user or the Jinja template — [HOWTO-add-model.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/development/HOWTO-add-model.md)
- Ollama's stated reason for a new engine: make "multimodal models first-class citizens"; in the llama.cpp arrangement the text decoder and vision encoder are separate models executed independently so passing image embeddings needs model-specific orchestration logic (second half via translated mirror) — [Ollama blog](https://ollama.com/blog/multimodal-models)
- ExecuTorch multimodal: models are split at export into text embedding, text decoder, and modality encoder components — [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- On-phone VLM cost is dominated by the image path: OnePlus 13R, LLaVA-1.5 7B on llama.cpp — image encoding 2.4 s, prompt evaluation ~70 s of an ~82 s total, ~10 W, 88-90 C die temperature; MobileVLM-3B on llama.cpp ~22.8 s total; mllm took ~2x llama.cpp on the same LLaVA model, attributed to scheduler/thread-affinity choices; the paper has internal inconsistencies (SoC generation, RAM, some latency figures) so treat as order-of-magnitude — [arXiv 2507.08505](https://arxiv.org/html/2507.08505v1)
- LiteRT-LM supports vision and audio inputs for Gemma 3n/4 and lists ASR/TTS models (Qwen3-ASR, Kokoro, Qwen3-TTS) — [LiteRT-LM repo](https://github.com/google-ai-edge/LiteRT-LM)
- mistral.rs prefix caching covers multimodal prompts — [mistral.rs README](https://github.com/EricLBuehler/mistral.rs/blob/master/README.md)

### Inferences
- MoE on CPU with a hand-written pass is a loop: router matmul, top-k, then k ordinary matmuls on slices of the expert tensor. No new op, no scheduler. The engine design the reader has (mmap + access classes) already is the feature llama.cpp is bolting on for GPUs.
- The locality numbers suggest a concrete mechanism for the "never-read" class: a short calibration pass yields per-layer expert hit statistics (42% hit rate from ~10 tokens of calibration, 88% oracle with a quarter of experts). Store expert-usage stats in the file; madvise hot experts WILLNEED and leave the rest to demand paging. Do not mlock or prefault experts.
- Watch the cold-miss path: one report shows explicit reads ~7x faster than mmap page-faulting. For expert tensors a `pread`-into-slot path (or `madvise(WILLNEED)` on the whole expert as soon as the router picks it, before the matmul reaches it) is worth having as an option; Linux/Android readahead behaviour should be measured rather than assumed. The MNN paper uses the same trick (prefetch during the preceding compute).
- The decoder must expose "eval these embedding vectors at these positions" from day one, not only "eval these token ids". That single API is what both llama.cpp (mtmd) and ExecuTorch use to attach any encoder, and its absence is what forced llama.cpp's rewrite.
- Budget for the vision tokens, not the encoder: in the phone VLM study the encoder was seconds, and prompt evaluation over hundreds of image tokens was most of the time. Fast prefill (batched matmul kernels, not just single-token decode) and caching the image-prefix KV matter more for multimodal than for chat.
- Put encoder weights in the same model file under a namespace; the two-file mmproj split is the most-cited GGUF ergonomics complaint.
- Preprocessing (resize, crop/tile policies, normalisation) is where per-model divergence hides; llama.cpp had to refactor llava-uhd preprocessing separately (#14247 per commit log). Keep preprocessing parameters as metadata, not code branches.

### Gaps
- I did not read `ggml_mul_mat_id` or the Qwen3-MoE/gpt-oss graph code directly.
- No MoE numbers for MNN-LLM, ExecuTorch, LiteRT-LM, ONNX Runtime GenAI or MLC were found; whether they support MoE at all is unconfirmed here.
- No CPU-only Linux/Android measurement of MoE under memory pressure with plain mmap was found; the thread's numbers are Metal and CUDA.
- MNN-LLM multimodal design: not covered in the paper text retrieved.

---

## 9. Performance comparisons on edge hardware (2025-2026)

### Takeaway
On flagship phones in 2026, for 0.6B-4B models at 4-bit: CPU decode is 20-100 tok/s; llama.cpp CPU is at or near the top for decode; NPUs win prefill by 3-10x when the vendor stack is used but lose on decode speed and use 2-4x more energy per decoded token; GPU results depend heavily on whether the engine has shaders tuned for that GPU family. Energy is governed as much by core selection and polling behaviour as by the engine.

### Cited Findings
- ExecuTorch-team benchmark, S25 Ultra and Pixel 9 Pro XL, framework versions as of 2026-03-31 — full CPU numbers in section 3. GPU on S25 Ultra, Llama 3.2 1B: ET Vulkan 927.5-930.9 prefill / 59.2-59.4 decode; llama.cpp OpenCL 1064.8-1092.7 / 36.7-42.0. NPU, Llama 3.2 1B: ET QNN 2813-2977 prefill / 46.5-46.6 decode; Qualcomm QAIRT 2278-2392 / 52.0-52.7; llama.cpp NPU 329.9-374.4 / 23.6-25.6 — [arXiv 2605.08195 Table 5](https://arxiv.org/pdf/2605.08195)
- Independent July 2026 study, four Snapdragon phones (SM8650/8750/8850, 16 GB), five frameworks (llama.cpp, MNN, MLC-LLM, MLLM, GENIE), W4 models, 256-token prefill and decode. OnePlus 15, Qwen2.5-1.5B tok/s: llama.cpp CPU 299.9 prefill / 55.7 decode; llama.cpp GPU 754.8 / 50.3; llama.cpp NPU 115.1 / 33.3; GENIE NPU 1463.7 / 23.0; MNN NPU 700.9 / 10.3. llama.cpp CPU decode for Llama 3.2-1B ~70-76 tok/s on the newest devices (via summary) — [arXiv 2607.05475](https://www.alphaxiv.org/abs/2607.05475)
- Energy, same study, Qwen2.5-1.5B decode on OnePlus 15 (micro-joules per token): llama.cpp CPU 9.7e4; llama.cpp GPU 1.4e5; GENIE NPU 3.2e5. NPU decode energy roughly 2-4x CPU/GPU. Tuning host-CPU polling cut NPU energy per token 30.9-37.8%; NPU sleep-latency settings 44.6-50.9%; lowering CPU frequency cut decode energy up to 39.7% — [arXiv 2607.05475](https://www.alphaxiv.org/abs/2607.05475)
- Same study's explanation of NPU decode weakness: small attention kernels, per-operator dispatch overhead, and static graphs that fix context size in advance; MNN keeps attention on CPU; GENIE runs the full graph on NPU — [arXiv 2607.05475](https://www.alphaxiv.org/abs/2607.05475)
- May 2026 stage-level study on Snapdragon 8 Gen 3 with llama.cpp and four Q4_0 models finds the NPU is not always faster than CPU (via search summary) — [arXiv 2605.27435](https://arxiv.org/html/2605.27435)
- MNN-AECS: adaptive core selection for decoding reports 39-78% energy saving and 12-363% speedup averaged across 7 devices versus llama.cpp, ExecuTorch, mllm and MediaPipe baselines (vendor-authored; via search summary) — [arXiv 2506.19884](https://arxiv.org/html/2506.19884v1)
- Apple Silicon (M2 Ultra 192 GB, Qwen-2.5 family, Oct 2025): MLX had the highest sustained generation throughput; MLC-LLM lower TTFT at moderate prompt sizes; llama.cpp efficient for lightweight single-stream use; Ollama behind on throughput and TTFT; PyTorch MPS memory-constrained (abstract only; no numbers retrieved) — [arXiv 2511.05502](https://arxiv.org/abs/2511.05502v1)
- ExecuTorch vendor numbers on OnePlus 12, Llama 3.2 1B: BF16 19.2 tok/s decode, 60.3 tok/s prefill, 1.06 s TTFT, 3,185 MiB RSS; 4-bit quantized 50.2 decode / 260 prefill; Arm/KleidiAI reports >350 prefill and >40 decode for quantized 1B — [PyTorch blog](https://pytorch.org/blog/executorch-beta/); [Arm blog](https://community.arm.com/arm-community-blogs/b/ai-blog/posts/llm-inference-llama-quantized-models-executorch-kleidiai)
- mistral.rs vendor claims: v0.9.0 "up to 1.8x faster CPU decode than llama.cpp on x86 and ARM" (Qwen3 4B Q4_K, best config per engine; no independent verification found); an older README row showed mistral.rs 11 vs llama.cpp 23 tok/s on a Xeon 8358 for Mistral-7B Q4_K_M; a March 2025 Reddit thread called its CPU performance "awful" compared with llama.cpp (anecdotal) — [mistral.rs repo](https://github.com/EricLBuehler/mistral.rs); [Reddit thread mirror](https://redlib.ssps.io/r/LocalLLaMA/comments/1jh4s2h/llamacpp_smillar_speed_but_in_pure_rust_local_llm)
- Marketing-grade comparisons exist (Cactus comparison page; an "AGI-RUN" blog claiming 58/60 wins with tables pending) and should not be used as evidence — [Cactus](https://cactuscompute.com/compare/best-on-device-llm-framework); [AGI blog](https://theagi.company/blog/agi-run-benchmarking-agis-on-device-inference-engine)

### Inferences
- Target numbers for a credible CPU engine on a current flagship ARM SoC (4 big cores, 4-bit): roughly 65 tok/s decode and 500+ tok/s prefill for a 1B model, ~20 tok/s decode and ~150 tok/s prefill for a 3.8B model. Within ~20% of those is "competitive"; LiteRT's CPU path at half or less shows that a production engine can be far off without being considered broken.
- The reader's devices (<=8 GB RAM, likely mid-range cores) will be several times slower than these 16 GB flagships; no source measured that class with multiple engines.
- CPU-first is a defensible position, not a compromise: decode speed parity or better with GPU/NPU on phones, the best energy per decoded token in the independent study, and no shader-per-GPU-family maintenance. Its real weakness is prefill, where GPU/NPU are 2.5-10x faster — which argues for investing in prefix/KV caching and prompt-state save/restore instead of accelerators.
- Energy: thread count/affinity policy is an engine feature. Defaulting to big cores only, avoiding busy-wait spin in the thread pool, and exposing a low-power mode are cheap and are where the published savings come from.

### Gaps
- No single independent study covers all of llama.cpp, MNN, ExecuTorch, LiteRT-LM, MLC and ONNX GenAI on the same device with RAM, TTFT and energy. The two best data sets are complementary (ExecuTorch-team: 4 frameworks, no energy/RAM; independent NPU study: 5 frameworks, no ExecuTorch/LiteRT, no memory/TTFT).
- No multi-engine benchmark on <=8 GB devices, Raspberry Pi class boards, or x86 laptops was retrieved.
- The Apple Silicon paper's quantitative tables were not retrieved.
- LiteRT-LM first-party benchmark tables were not found on the repo page.

---

## 10. Project health lessons

### Takeaway
The large engines pay continuously for breadth: llama.cpp for backends x quant types x architectures x per-model chat/tool parsers; ExecuTorch for delegates and export quirks; LiteRT-LM and mtmd for API churn. Their own contributor docs say most cost arrives after merge. A small engine should decline breadth explicitly (GPU/NPU backends, a quant zoo, server features, a parser zoo) and compete on memory behaviour and correctness for a short model list.

### Cited Findings
- llama.cpp CONTRIBUTING: new quantization data types carry disproportionate maintenance burden; most of the work on a feature happens after the PR is merged; code should have designated owners in CODEOWNERS (via search summary) — [CONTRIBUTING.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/CONTRIBUTING.md)
- llama.cpp release cadence: build tags advanced from b5xxx (spring 2025) through b7756, b7983, b8648 to b9833/b9856 in the sources seen, i.e. thousands of tagged builds per year — [release b7756](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b7756); [release b9833](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b9833)
- A third-party repo analyser flags llama.cpp's concentration in ~5 top contributors as a bus-factor concern (third-party tool, not a primary source) — [RepoPilot](https://repopilot.app/r/ggml-org/llama.cpp)
- llama.cpp backend coverage is uneven and documented as such: "Some GGML backends lack certain ops"; OpenCL shaders tuned only for Adreno; Hexagon NPU backend using HVX only — [HOWTO-add-model.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/development/HOWTO-add-model.md); [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195); [arXiv 2607.05475](https://www.alphaxiv.org/abs/2607.05475)
- Multimodal README: "under very heavy development, and breaking changes are expected"; libllava and clip CLI removed outright during the transition — [mtmd README (mirror)](https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/tools/mtmd/README.md)
- Downstream fork pressure: Ollama built a separate engine on GGML in Go; community commenters note this makes upstreaming fixes to llama.cpp hard and that Ollama still depends on shared GGML code (community opinion) — [Ollama blog](https://ollama.com/blog/multimodal-models); [Reddit thread mirror](https://axebps-redlib.hf.space/r/LocalLLaMA/comments/1kno67v/ollama_now_supports_multimodal_models)
- ExecuTorch: 1.0 GA shipped October 2025 (conference slides); the paper reports missing benchmark entries "due to issues during model export or inference" for some framework/model/backend combinations (including LiteRT on Phi-4 mini and all ONNX/LiteRT GPU LLM runs) — [PyTorch Conf EU 2026 slides](https://hosted-files.sched.co/pytorchconferenceeu2026/05/Bringing%20ExecuTorch%20to%20the%20Next%20Frontiers%20of%20Edge%20AI.pdf); [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- ExecuTorch scale claim: "powers billions of daily inferences across Meta's family of apps" (vendor) — [arXiv 2605.08195](https://arxiv.org/pdf/2605.08195)
- LiteRT-LM: v0.19.0 at time of reading; Python/Kotlin/C++ stable, Swift and JS early preview, Flutter community; C API 1.0.0 had breaking changes — [LiteRT-LM repo](https://github.com/google-ai-edge/LiteRT-LM)
- MLC LLM requires installing the TVM Unity compiler to compile model libraries — [MLC docs](https://llm.mlc.ai/docs/compilation/compile_models.html)
- Burn-LM (alpha, Aug 2025) is described by its authors as "really a testbed for Burn and CubeCL", in contrast to vLLM and llama.cpp "which are solely focused on LLM inference performance" — [Burn-LM announcement](https://burn.dev/blog/burn-lm-announcement)
- Server-side ideas worth borrowing in miniature: SGLang keeps prompt and generation KV in a radix tree with LRU eviction and cache-aware scheduling instead of discarding after each request; vLLM's automatic prefix caching hashes fixed-size token blocks (typically 16) so matching is block-aligned; PagedAttention addresses fragmentation, not prefix sharing (second and third points via third-party write-up) — [SGLang paper, arXiv 2312.07104](https://arxiv.org/pdf/2312.07104); [Momento blog](https://www.gomomento.com/blog/vllms-hash-chain-and-why-prefix-caching-is-still-prefix-caching/)
- LiteRT-LM's Engine/Session split: Engine owns heavy shared resources (decoder, tokenizer); Session owns per-conversation state including KV cache and LoRA; sessions can be saved/restored — [Google Developers blog](https://developers.googleblog.com/on-device-genai-in-chrome-chromebook-plus-and-pixel-watch-with-litert-lm/)

### Inferences
- Explicit "do not match" list for a small engine, each traceable to a cost documented above: multiple GPU/NPU backends; more than one or two quant formats; training/LoRA merging; batching/multi-tenant server scheduling (continuous batching, paged KV); beam search; speculative decoding; a per-model tool-call parser collection; in-tree converters for every HF architecture; stable C ABI for third-party bindings before the internals settle.
- Worth copying at small scale: Engine/Session split (immutable mmap'd model shared; mutable KV per session); single-session longest-common-prefix KV reuse (the degenerate, 30-line version of RadixAttention) plus save/restore of KV to disk — on a CPU engine with slow prefill this is the highest-value "server idea"; GGUF-style self-describing file; KLD-based quant validation; conversion-time canonicalisation.
- A short "supported models" list with a per-model validation record is a feature, not a weakness: the big engines' most visible user complaints in the sources (template bugs, tokenizer mismatches, broken backends for a given model) come from claiming support broader than what is tested.
- Versioning discipline: date-tagged rolling builds work for llama.cpp because of its contributor base; a small project benefits more from a frozen file-format version and a tiny public API.

### Gaps
- No lines-of-code figures were obtained for any engine (would need a local `cloc` on clones).
- No primary-source statement about maintainer burnout or strain was found; I looked and found only third-party bus-factor commentary.
- User-complaint evidence here is anecdotal (individual issues, forum threads); no systematic issue-tracker analysis was done.
- MediaPipe LLM Inference's relationship to LiteRT-LM (unverified, background knowledge: LiteRT-LM is the successor runtime underneath/replacing MediaPipe's LLM Inference API and `.task` bundles) was not confirmed from a primary source in this pass.

---

## 11. Rust-specific: candle, mistral.rs, burn

### Takeaway
The Rust options are a general tensor library (candle), a feature-rich engine on top of it aimed mostly at GPU/server use (mistral.rs), and a general framework whose LLM engine is self-described as a testbed (Burn-LM). None is positioned as a small CPU-first edge engine; public evidence on their CPU speed versus llama.cpp is mixed and mostly self-reported. The gap the reader is targeting appears real.

### Cited Findings
- candle's quantized LLaMA example uses llama.cpp's quantized types, so GGUF files are compatible while the kernels are separate code — [candle quantized example (fork mirror)](https://github.com/MdnAgency/candle/blob/main/candle-examples/examples/quantized)
- candle CPU matmul history: custom matmul ~1.5-2x slower than Accelerate on M1, with a separate gemm crate effort (old issue) — [candle issue #313](https://github.com/huggingface/candle/issues/313)
- Community view (March 2025, anecdotal): candle kernels "not being as optimized as llama.cpp" is a known gap; another candle-based project was reported at roughly llama.cpp speed — [Reddit thread mirror](https://redlib.ssps.io/r/LocalLLaMA/comments/1jh4s2h/llamacpp_smillar_speed_but_in_pure_rust_local_llm)
- mistral.rs scope (README, via summary): CLI/server with OpenAI- and Anthropic-compatible endpoints, web UI, Prometheus metrics, multi-model load/unload, Python SDK and Rust crate; CUDA with FlashAttention, Metal, multi-GPU/distributed; PagedAttention and prefix caching on CUDA or Apple Silicon; continuous batching by default; LoRA/X-LoRA; tool calling with grammar enforcement; server-side agentic loop, code/shell execution, web search, MCP client — [mistral.rs README](https://github.com/EricLBuehler/mistral.rs/blob/master/README.md)
- mistral.rs quantization: in-situ quantization (ISQ) of HF models at load, GGUF 2-8 bit, GPTQ, AWQ, HQQ, FP8, BNB; per-layer topology; a `tune` command that recommends quantization and device mapping; own UQFF format — [mistral.rs README](https://github.com/EricLBuehler/mistral.rs/blob/master/README.md)
- mistral.rs published benchmarks are CUDA on GB10/B200/H100 (for example Q8 decode Gemma 4 E4B on B200 241.4 vs llama.cpp 194.4 tok/s; BF16 prefill on GB10 592.2 vs vLLM 3,878.6 tok/s) — datacenter hardware, vendor-reported — [mistral.rs README](https://github.com/EricLBuehler/mistral.rs/blob/master/README.md)
- mistral.rs CPU: conflicting evidence — v0.9.0 self-reported "up to 1.8x faster CPU decode than llama.cpp", versus an older README row at about half llama.cpp's speed on a Xeon and community reports of poor CPU performance in 2025 — [mistral.rs repo](https://github.com/EricLBuehler/mistral.rs); [Reddit thread mirror](https://redlib.ssps.io/r/LocalLLaMA/comments/1jh4s2h/llamacpp_smillar_speed_but_in_pure_rust_local_llm)
- Burn: 0.21 (May 2026) claims up to 8.2x lower framework overhead, relevant to small-model inference; 0.22 deprecates LibTorch backend for CubeCL (CUDA, ROCm, Metal, Vulkan, WebGPU) — [Burn 0.21 release post](https://burn.dev/blog/release-0.21.0/); [burn 0.22 docs](https://docs.rs/crate/burn/0.22.0)
- Burn-LM is alpha and positioned as a testbed rather than a performance-focused engine — [Burn-LM announcement](https://burn.dev/blog/burn-lm-announcement)
- Other Rust crates that surfaced with MoE dispatch code: `llama-rs` 0.15.0 (`src/model/moe.rs`) and `ferrum-models` (`moe/dispatch.rs`); not evaluated — [docs.rs llama-rs](https://docs.rs/crate/llama-rs/0.15.0/source/src/model/moe.rs); [docs.rs ferrum-models](https://docs.rs/ferrum-models/0.7.7/ferrum_models/moe/dispatch/)

### Inferences
- What candle/mistral.rs got right for reuse: GGUF compatibility; HF `tokenizers`; pure-Rust build without a C++ toolchain. What does not suit <=8 GB edge use: a general tensor abstraction between the model code and the kernels (generic dispatch, intermediate tensor allocations, less control over which pages of the weight file are touched), in-situ quantization at load (needs the full-precision model in memory or on disk), and a feature surface whose centre of gravity is CUDA serving.
- A hand-written forward pass over mmap'd 4-bit blocks avoids the tensor-library layer entirely; that is the same structural advantage the ExecuTorch paper attributes to llama.cpp over decomposed-op graphs (fewer, fused, model-shaped operations).
- Kernel implementation in Rust: runtime ISA dispatch with `std::arch` intrinsics for NEON+dotprod, i8mm, AVX2 and AVX-512/VNNI covers the set MNN tunes for. (Unverified, background knowledge: aarch64 dotprod/i8mm intrinsics were stabilised in Rust later than NEON; confirm current stable status before relying on them, with `asm!` as the fallback.)
- Before trusting any "faster than llama.cpp on CPU" claim including one's own: same file-equivalent quant, same thread count, pinned big cores, report prefill and decode separately, wall-clock timed.

### Gaps
- No independent 2026 CPU benchmark of candle or mistral.rs against llama.cpp was found.
- I did not inspect candle's current quantized matmul implementation (SIMD coverage for k-quants, threading) directly.
- Whether any other Rust engine has verified competitive CPU performance on ARM phones is unknown from this pass; none surfaced with independent numbers.
- mistral.rs's tokenizer/Jinja implementation details and peak-RAM behaviour on small devices were not found in its README.
