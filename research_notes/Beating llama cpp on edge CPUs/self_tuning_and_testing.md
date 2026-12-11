# Self-tuning inference prior art (A) and fair benchmarking of an edge CPU LLM engine (B)

Notes written 2026-11-21. Sourcing convention used throughout:
- **[fetched]** = I read the page (or a search summary of it) in this session.
- **[background]** = the claim comes from my prior knowledge of a well-known paper/doc; the URL is the canonical location but was NOT opened in this session. The report writer should treat these as reliable-but-unverified and avoid quoting exact numbers from them.
- Prices are third-party snapshots unless stated; all need re-checking on the provider page before spending money.

---

## A1. Classic autotuning systems: what they tune, how, and what transfers

### Takeaway
Install-time/first-run empirical search that is saved and reused per machine (ATLAS, FFTW "wisdom") is a 25-year-old, well-accepted pattern; the reader's `tune` command is a direct descendant. None of the classic systems trade *accuracy* for speed: they all search among numerically equivalent implementations, so "search under a measured quality budget" is the part that classic autotuning does not cover.

### Cited Findings
- ATLAS: at install time, empirically times many generated variants of BLAS kernels (blocking factors, unrolling, etc.) and keeps the fastest for that machine. Pure empirical search, no accuracy trade. [background] — [Whaley, Petitet, Dongarra, LAPACK Working Note 147](https://www.netlib.org/lapack/lawnspdf/lawn147.pdf)
- FFTW: the planner chooses a decomposition ("plan") per transform size on the actual machine; `FFTW_ESTIMATE` uses a heuristic cost model, `FFTW_MEASURE`/`FFTW_PATIENT` actually time candidates; results are saved and reloaded as "wisdom" keyed to the machine. [background] — [FFTW docs: Words of Wisdom](https://www.fftw.org/fftw3_doc/Words-of-Wisdom_002dSaving-Plans.html), [Planner flags](https://www.fftw.org/fftw3_doc/Planner-Flags.html)
- SPIRAL: generates DSP transform code from a formula language and searches the space of algorithms/implementations with feedback from measured runtime (search + learning). [background] — [spiral.net](https://www.spiral.net/)
- OSKI: sparse-matrix kernels tuned at *run time*, because the best format depends on the user's matrix; combines offline benchmarking with run-time heuristics, and lets the user state how many calls are expected so tuning cost is amortised. [background] — [OSKI project page](https://bebop.cs.berkeley.edu/oski/)
- Halide autoscheduler (Adams et al., 2019): tree/beam search over schedules guided by a *learned cost model*, optionally refined by real benchmarking ("autotuning" mode). [background] — [Halide autoscheduler 2019](https://halide-lang.org/papers/autoscheduler2019.html)
- TVM: AutoTVM = template-based search with a learned cost model trained on real on-device measurements; Ansor = template-free sketch search + evolutionary search + learned cost model; MetaSchedule = unified probabilistic-programming formulation of the same. All measure on the target device, all are compile-time, none change numerics. [background] — [AutoTVM](https://arxiv.org/abs/1805.08166), [Ansor](https://arxiv.org/abs/2006.06762), [MetaSchedule](https://arxiv.org/abs/2205.13603)
- OpenBLAS `DYNAMIC_ARCH`: one binary containing kernels for many CPU families; picks by CPUID at load time. Dispatch by *identification*, not by measurement. [background] — [OpenBLAS repo](https://github.com/OpenMathLib/OpenBLAS)
- oneDNN: JIT-generates kernels at primitive-creation time for the detected ISA (SSE4.1 … AVX-512, AMX); ISA choice is by CPUID with an override env var, not by timing. [background] — [oneDNN CPU dispatcher control](https://uxlfoundation.github.io/oneDNN/dev_guide_cpu_dispatcher_control.html)
- XNNPACK: hand-written microkernels per ISA and per core type, selected at init from detected CPU features (table lookup, not timing). [background] — [XNNPACK repo](https://github.com/google/XNNPACK)
- A measured example of why per-device empirical thread tuning matters for LLMs: on a Raspberry Pi 5, llama.cpp decode peaked at **2 threads** (33.84 t/s) and was 19.4% slower at 4 threads (27.28 t/s), while prefill kept scaling to 4 threads (93 → 290 t/s, 3.10x). Arm's conclusion: decode is memory-bandwidth-bound, prefill is compute-bound; "always set `-t` explicitly". [fetched] — [Arm Learning Path: thread sweep](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/)

### Inferences
- What transfers directly: (1) FFTW-style persistent "wisdom" keyed by (CPU, model, engine version) — the reader already has this; add invalidation keys (engine build hash, OS/governor, RAM speed). (2) FFTW's tiered effort (ESTIMATE vs MEASURE vs PATIENT) = a fast heuristic default plus an optional longer search. (3) OSKI's amortisation idea: only spend tuning time proportional to expected use. (4) TVM-style learned cost models are probably overkill for a search space of a few dozen configurations; exhaustive timing is fine.
- The Arm thread-sweep result implies the `tune` command should pick **separate thread counts for prompt processing and for generation**, not one number. The prior-art dispatchers (OpenBLAS/oneDNN/XNNPACK) do not do this; they dispatch on CPUID only.
- The gap in classic autotuning relative to the reader's tool: all of these search over *bit-equivalent or floating-point-equivalent* implementations. Choosing kernel precision under a KL budget is "approximate autotuning", which belongs to a different literature (A3).

### Gaps
- None of the classic-system URLs were opened in this session; descriptions are from background knowledge and should be spot-checked before being quoted in detail.

---

## A2. Adaptivity that already exists in LLM engines (2025-2026)

### Takeaway
Existing engines adapt to **memory fit and device/backend choice**, not to quality: llama.cpp `--fit`, Ollama's scheduler, OpenVINO AUTO and ONNX Runtime EP policies all decide "where does it run and does it fit". I found no shipping engine that chooses quantization or kernel precision per device under a *measured* quality budget at run time.

### Cited Findings
- llama.cpp `--fit`: binaries "automatically fit the projected memory use of a model to the free device memory available at runtime"; `-fit, --fit [on|off]` adjusts *unset* arguments, **default on**; env var `LLAMA_ARG_FIT`. Originates from PR #16653 ("automatically set parameters not set by the user in such a way that maximizes GPU utilization"). Companion tool `llama-fit-params` prints the resulting CLI args so they can be saved and reused; example run reduced context 40960 → 4096 and split layers between GPU and RAM with a 1024 MiB free-memory margin. It adjusts context size, `n_gpu_layers`, tensor split and buffer overrides — nothing about threads, precision or quality. [fetched, via mirrors of the upstream README — verify against your llama.cpp version] — [fit-params README (Debian mirror, build 8064)](https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/tools/fit-params/README.md), [llama-server manpage](https://manpages.debian.org/unstable/llama.cpp-tools/llama-server.1.en.html), [PR #16653 overview](https://app.semanticdiff.com/gh/ggml-org/llama.cpp/pull/16653/overview)
- llama.cpp thread selection: `llama-bench` lists `-t` default as "system dependent"; it exposes `--cpu-mask`, `--cpu-strict`, `--poll`, `--prio`, `--numa` as manual knobs. No auto-sweep is documented. [fetched] — [llama-bench README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/llama-bench/README.md)
- Ollama (Sept 2025 "new model scheduling"): the new engine *measures* the memory a model needs before running it instead of estimating, giving fewer OOMs and more layers on GPU (example: gemma3:12b 48/49 → 49/49 layers). Still a memory-fit decision only. [fetched via search summary] — [Ollama blog: new model scheduling](https://ollama.com/blog/new-model-scheduling)
- OpenVINO AUTO: a virtual device that picks the physical device automatically from a priority list, steered by performance hints (LATENCY / THROUGHPUT); one stated benefit is lower first-inference latency (start on CPU while the GPU compiles). Device choice only. [fetched via search summary] — [OpenVINO AUTO docs](https://docs.openvino.ai/2024/openvino_docs_OV_UG_supported_plugins_AUTO.html)
- ONNX Runtime: automatic EP selection via `SetEpSelectionPolicy` with policies such as `PREFER_NPU`, `MAX_EFFICIENCY`, or a custom delegate. Device/backend choice only. [fetched via search summary] — [ORT ExecutionProviderDevicePolicy](https://onnxruntime.ai/docs/api/csharp/api/Microsoft.ML.OnnxRuntime.ExecutionProviderDevicePolicy.html), [Windows ML: select execution providers](https://learn.microsoft.com/en-in/windows/ai/new-windows-ml/select-execution-providers)
- Arm KleidiAI/i8mm in llama.cpp: kernel choice is by CPU feature flags at build/run time (DOTPROD, SVE, MATMUL_INT8, SME2). A community report on Graviton4/5 found i8mm was the main prefill win and that *adding SVE slowed prefill* — i.e. feature-flag dispatch can pick a slower kernel than a measured choice would. [fetched via search summary] — [Arm: optimize llama.cpp with i8mm](https://community.arm.com/arm-community-blogs/b/ai-blog/posts/optimize-llama-cpp-with-arm-i8mm-instruction), [AWS Graviton llama.cpp guide](https://aws.github.io/graviton/machinelearning/llama.cpp.html)
- Third-party wrappers exist that tune llama.cpp-style settings by profile: `llm-autotune` (PyPI) offers fast/balanced/quality profiles touching temperature, context length, KV precision, OS QoS class; `llmfit` does hardware-fit analysis of which model/quant fits. Profile/heuristic based, no measured quality budget. [fetched via search summary] — [llm-autotune](https://pypi.org/project/llm-autotune/), [llmfit fit analysis](https://www.mintlify.com/AlexsJones/llmfit/concepts/fit-analysis)
- MLC-LLM (TVM-based compilation, tuning done at compile time by the model packager, not on the user's device), ExecuTorch (delegate/partitioner chosen ahead of time at export), Core ML (`MLComputeUnits`: developer hints cpuOnly/cpuAndGPU/cpuAndNeuralEngine/all, OS decides placement), Qualcomm AI Hub (cloud-hosted profiling on real Snapdragon devices; a developer tool, not on-device runtime adaptation). [background] — [MLC LLM docs](https://llm.mlc.ai/docs/), [ExecuTorch docs](https://docs.pytorch.org/executorch/stable/), [Core ML MLComputeUnits](https://developer.apple.com/documentation/coreml/mlcomputeunits), [Qualcomm AI Hub docs](https://app.aihub.qualcomm.com/docs/)

### Inferences
- Answer to "does any of them choose quantization or kernel precision per device under a measured quality budget at run time?": **not that I could find.** The quality-aware tools (A3) run offline on a developer workstation; the on-device adaptive tools (this section) are quality-blind.
- The closest shipping analogue to the reader's `tune` is `llama-fit-params` (compute once, save args, reuse) — but its objective is memory fit and GPU offload, irrelevant to a CPU-only engine. An honest positioning line: "llama.cpp auto-fits memory; this engine auto-fits speed under a quality bound".
- The Graviton i8mm/SVE anecdote is good ammunition for measured dispatch over CPUID dispatch.

### Gaps
- LM Studio's hardware "fit" estimate: I found no primary documentation in this session; not characterised here.
- Whether llama.cpp gained any automatic thread/affinity sweep after mid-2026 was not checked against the upstream repo; the README lists only manual flags.
- The exact merge date of `--fit` (I believe late 2025) was not confirmed from the upstream PR page.

---

## A3. Quality-aware automation (accuracy-controlled quantization, mixed-precision search, quality monitors)

### Takeaway
"Quantize as aggressively as possible subject to a maximum measured accuracy drop" is established prior art (NNCF, Intel Neural Compressor, Olive, HAWQ/HAQ) — but it is an **offline, developer-side, labelled-validation-set** workflow producing one artifact. Doing it on the end user's device, per device, with a label-free metric (KL to a reference) is the reader's distinguishing twist.

### Cited Findings
- NNCF `nncf.quantize_with_accuracy_control(model, calibration_dataset, validation_dataset, validation_fn, max_drop=0.01)`: quantizes, measures the metric, and reverts the most impactful operations to higher precision until the drop is within `max_drop` (default 0.01, `drop_type` ABSOLUTE by default or RELATIVE); errors out if the bound cannot be met. [fetched via search summary] — [OpenVINO: Quantizing with Accuracy Control](https://docs.openvino.ai/2023.3/quantization_w_accuracy_control.html), [NNCF example README](https://GitHub.com/openvinotoolkit/nncf/blob/develop/examples/post_training_quantization/openvino/anomaly_stfpm_quantize_with_accuracy_control/README.md)
- Intel Neural Compressor "accuracy-driven tuning": exit policy = accuracy goal (`tolerable_loss`, example 0.01 = 1%, relative by default) or `max_trials`; the "basic" strategy first tries model-wide configs, then falls back op-by-op to FP32/BF16 ranked by accuracy impact. [fetched via search summary] — [INC tuning strategies](https://intel.github.io/neural-compressor/2.0/tuning_strategies.html), [INC 3.x autotune](https://intel.github.io/neural-compressor/latest/docs/source/3x/autotune.html)
- HAWQ / HAWQ-V2 (Hessian-based per-layer sensitivity to assign mixed precision) and HAQ (reinforcement-learning search for per-layer bit-widths with *hardware latency/energy feedback in the loop*). Offline. [background] — [HAWQ](https://arxiv.org/abs/1905.03696), [HAWQ-V2](https://arxiv.org/abs/1911.03852), [HAQ](https://arxiv.org/abs/1811.08886)
- HAQA (Jan 2026): an LLM agent that tunes quantization and deployment settings with hardware awareness; reports 2.3x inference speedup on LLaMA2-7B. Offline agent-driven tuner, not a runtime engine. [fetched via search summary] — [HAQA, arXiv 2601.03484](https://arxiv.org/html/2601.03484v1)
- Microsoft Olive: workflow tool that chains optimisation "passes" (conversion, quantization, graph optimisation) and can search pass configurations against evaluator metrics/goals per target hardware. Offline. [background — my Olive search returned nothing; treat as unverified] — [Olive docs](https://microsoft.github.io/Olive/)
- llama.cpp's own quality tooling is manual: record FP16 logits with `--kl-divergence-base`, then run the quant with `--kl-divergence`; reports Mean KLD, ΔPPL, RMS Δp, "Same top p". No automated gate or regression tracker is described. [fetched] — [llama.cpp perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md)
- An ecosystem tool exists for the same measurement on MLX (`mlx-kld`), indicating KL-vs-reference is becoming the conventional quant-quality metric across runtimes. [fetched via search listing only] — [mlx-kld on PyPI](https://pypi.org/project/mlx-kld/)

### Inferences
- The reader's KL-budget selection is conceptually NNCF's `max_drop` loop with three differences: (a) runs on the target device, (b) metric is label-free KL vs a higher-precision reference rather than task accuracy, (c) what is being chosen is the *kernel's arithmetic precision at run time*, not the stored weights. I found no source doing all three for LLMs.
- A cheap, defensible addition: make the budget two-sided like NNCF (`max_drop` + hard failure/fallback when unmet) and log the measured KL next to the saved choice, so every saved config is auditable.
- Runtime "canary" checks for quantized LLMs (periodically re-running a fixed prompt set and comparing logits to stored reference hashes/KL) — I found no published system doing this; it is a natural, low-cost mechanism the reader could claim.

### Gaps
- Olive's accuracy-goal search semantics were not verified this session.
- No source found for production "KL/perplexity regression tracking" dashboards for GGUF quants beyond individual benchmark blogs (e.g. localbench, see B4).

---

## A4. Runtime adaptation ideas in the literature

### Takeaway
Per-token/per-layer dynamic precision (DP-LLM, 2025), early exit, model cascades/routers, and usage-trained n-gram draft caches all exist as separate research or example code; thermal-aware precision control exists only as a proposal. Each is a single mechanism evaluated offline — none is packaged as an engine that self-measures on the user's device.

### Cited Findings
- **DP-LLM** (Seoul National Univ., arXiv Aug 2025): each linear layer picks between a high- and low-bit weight matrix **per decoding step**, using a lightweight estimator of the relative error ‖ΔWx‖ against a per-layer threshold. Requires offline calibration/fine-tuning (~1 h for Llama-3-8B on an RTX 3090; 1,000 C4 samples); selector overhead ~1.45% latency (Llama-3-8B), ~0.81% (Phi-3-Medium); only decode is improved, prefill unchanged; QoS is "best effort", guaranteed QoS is future work; quality is evaluated offline (perplexity, GSM8K, MBPP, BBH, MATH) — **not measured on the user's device**. Builds on Any-Precision LLM. [fetched] — [DP-LLM, arXiv 2508.06041](https://arxiv.org/html/2508.06041v1)
- Any-Precision LLM: one stored model from which multiple bit-widths can be served (nested/upscaled quantization), enabling run-time precision switching without multiple files. [background] — [Any-Precision LLM](https://arxiv.org/abs/2402.10517)
- Adaptive early exit: CALM (confidence-thresholded exit per token with calibrated global consistency guarantees) and LayerSkip (train with layer dropout, exit early, verify with remaining layers = self-speculative decoding). [background] — [CALM](https://arxiv.org/abs/2207.07061), [LayerSkip](https://arxiv.org/abs/2404.16710)
- Cascades/routers: FrugalGPT (learned cascade that escalates to bigger models only when a scorer says the cheap answer is unreliable), RouteLLM (learned router between a strong and a weak model trained on preference data), Hybrid LLM (quality-aware query routing between edge-small and cloud-large models). [background] — [FrugalGPT](https://arxiv.org/abs/2305.05176), [RouteLLM](https://arxiv.org/abs/2406.18665), [Hybrid LLM](https://arxiv.org/abs/2404.14618)
- **Lookup decoding that improves with use** (llama.cpp `examples/lookup`): n-gram drafts instead of a draft model, with three caches — context (current tokens), **dynamic (built from earlier runs, merged and saved to disk after each run)**, and static (built from a corpus with `llama-lookup-create`). Parameters `ngram_min`, `ngram_max`, `n_draft`. Draft tokens are verified by the model, so output is unchanged (lossless speedup). A 2026 fork reports up to 42x faster drafting and 3.76 s → 0.23 s static-cache load, but those are drafting-stage numbers; **no upstream end-to-end speedup figure found.** [fetched via search summary] — [lookup README (Debian mirror)](https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/examples/lookup/README.md), [lookup.cpp](https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/examples/lookup/lookup.cpp), [fork report](https://www.webpronews.com/prompt-lookup-in-llama-cpp-speeds-up-llm-inference-by-40-70/), [original prompt-lookup-decoding](https://github.com/apoorvumang/prompt-lookup-decoding)
- Thermal behaviour is large and real on phones: on Snapdragon 8 Gen 3, prime/performance core frequency "nearly halves" by the 99th inference round; temperature passes 40°C within ~500 s and plateaus ~42°C after ~1000 s; long prompts throttle within 1-2 rounds. [fetched] — [Understanding LLMs in Your Pockets, arXiv 2410.03613](https://arxiv.org/html/2410.03613v5)
- iPhone 16 Pro (Qwen2.5-1.5B 4-bit, GPU path): 40.35 t/s peak → 25.31 t/s "Warm" (−37%) → 22.56 t/s "Hot" (−44%), degradation within two inferences; Galaxy S24 Ultra: governor floored GPU frequency at iteration 6, ending the run. [fetched] — [LLM Inference at the Edge … Under Sustained Load, arXiv 2603.23640 (Mar 2026)](https://arxiv.org/html/2603.23640v1)
- Background load changes the optimal thread count: with a ~300%-CPU camera app running, the best thread count on a Snapdragon 8 Gen 3 fell to 4, and at 8 threads prefill dropped ~60% and decode >90%; even a <10%-CPU music app cost >10% decode at 8 threads. On that SoC, adding two little cores slows inference. [fetched] — [arXiv 2410.03613](https://arxiv.org/html/2410.03613v5)
- Thermal-adaptive precision as a control variable (PID controller over bit-width for "graceful quality degradation under heat") is a 2026 *proposal*, not a measured system. [fetched via search summary] — [arXiv 2608.02608](https://arxiv.org/pdf/2608.02608)

### Inferences
- Ranking of adaptive mechanisms by value-for-effort for a CPU edge engine (my judgment, grounded in the above):
  1. **Split thread tuning (prefill vs decode) + re-tune on contention/thermal change.** Evidence: Pi 5 decode knee at 2 threads; phone optimum moves from 8 to 4 threads under background load; frequency halves under heat. A static one-time `tune` is demonstrably wrong minutes later on a phone. Lossless.
  2. **Persistent per-user n-gram/lookup draft cache + per-user prefix (system-prompt KV) cache.** Lossless (verified drafts), genuinely "improves with use", and exists upstream only as an example program, not an integrated default.
  3. **Precision choice under a KL budget, re-validated by canary** (already built; add drift detection + auto-fallback).
  4. **Dynamic per-layer/per-token precision (DP-LLM-style).** Highest research novelty if done *without* GPU fine-tuning, but DP-LLM needs offline calibration and only helps decode; risky.
  5. Early exit / small-large routing: need trained models or a second model in RAM; poor fit for 2-8 GB devices; lossy and hard to bound with a KL budget.
- Lossless mechanisms (1, 2) should be the default "self-improving" story; lossy ones (3, 4) should always sit behind the explicit budget.

### Gaps
- No published end-to-end tokens/sec gain for llama.cpp lookup decoding with a warm dynamic cache on CPU; the reader would have to measure this.
- I did not find a published on-device (no-GPU) calibration procedure for dynamic precision.
- Battery-aware (as distinct from thermal-aware) LLM throttling literature was not searched specifically.

---

## A5. Is there prior art for a continuously self-measuring, self-reconfiguring engine under an explicit quality budget?

### Takeaway
I found no published or shipping system that does all of: (i) measure on the end user's device, (ii) continuously (not once), (iii) reconfigure kernels/precision/caching/drafting, (iv) under an explicit, measured quality budget. The pieces all exist separately, so the honest novelty claim is **the integration and the on-device quality-bounded loop**, not any individual mechanism.

### Cited Findings
- Closest by *quality-bounded search*: NNCF accuracy control and INC accuracy-driven tuning — offline, labelled data, one-shot. — [NNCF](https://docs.openvino.ai/2023.3/quantization_w_accuracy_control.html), [INC](https://intel.github.io/neural-compressor/latest/docs/source/3x/autotune.html)
- Closest by *runtime precision adaptation*: DP-LLM — per-token/per-layer, but thresholds fixed offline on a GPU, quality not measured on-device, QoS best-effort. — [DP-LLM](https://arxiv.org/html/2508.06041v1)
- Closest by *on-device measured self-configuration*: llama.cpp `--fit`/`llama-fit-params` and Ollama's measured memory scheduling — on-device and automatic, but objective is memory fit, quality-blind, one-shot at load. — [fit-params README](https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/tools/fit-params/README.md), [Ollama scheduling](https://ollama.com/blog/new-model-scheduling)
- Closest by *improves with use*: llama.cpp lookup dynamic n-gram cache — persists across runs, lossless, but an example binary with manual flags. — [lookup.cpp](https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/examples/lookup/lookup.cpp)
- Closest by *machine-specific persistent tuning*: FFTW wisdom / ATLAS — measured and saved per machine, but exact (no quality dimension) and one-shot. [background] — [FFTW wisdom](https://www.fftw.org/fftw3_doc/Words-of-Wisdom_002dSaving-Plans.html)
- My targeted search for "self-tuning LLM inference engine on-device … quality budget" surfaced only DP-LLM, HAQA and `llm-autotune`; none matches the full description. [fetched] — [HAQA](https://arxiv.org/html/2601.03484v1), [llm-autotune](https://pypi.org/project/llm-autotune/)

### Inferences
- What is missing in each closest system: NNCF/INC → not on-device, not continuous; DP-LLM → not self-measuring, needs GPU calibration; `--fit`/Ollama → no quality or speed objective; lookup cache → not integrated with any budget or auto-enable logic; FFTW → no accuracy axis.
- "Novel" must be worded carefully. Absence in ~20 searches is weak evidence: a negative search result is not proof, and academic systems on "approximate computing autotuners" (e.g. accuracy-aware autotuning in the PetaBricks/Green/ApproxTuner lineage — background knowledge, not searched) established the general idea of *autotuning with an accuracy bound* for non-LLM programs over a decade ago. The defensible claim is "first LLM inference engine (that we know of) to apply on-device, continuous, quality-bounded autotuning", not "new idea".

### Gaps
- Approximate-computing autotuner literature (ApproxTuner, PetaBricks variable accuracy, Green) was not searched or verified this session; it is the most likely source of a reviewer's "this is not new" objection and should be cited by the report writer after checking.
- Closed-source vendor stacks (Apple Intelligence runtime, Gemini Nano/AICore, Samsung) may adapt internally; nothing public was found.

---

## B1. How llama.cpp speed and quality are conventionally measured; common mistakes

### Takeaway
Speed = `llama-bench` reporting **pp** (prompt processing) and **tg** (text generation) tokens/sec separately, default pp512/tg128 x 5 repetitions, excluding tokenization and sampling. Quality = `llama-perplexity --kl-divergence` against saved FP16 logits. A credible comparison uses the *same GGUF file*, CPU-only flags, explicit threads, and reports both numbers with spread.

### Cited Findings
- `llama-bench` tests: pp (`-p`, default 512), tg (`-n`, default 128), pg (combined, default empty); `-r` repetitions default **5**; reports mean ± stddev t/s; "measurements … do not include the times for tokenization and for sampling". Defaults: `-b 2048`, `-ub 512`, `-ngl -1`, `-t` system dependent, `-d` (context depth) 0, `--delay 0`, `--poll 50`, `--prio 0`, load mode auto. Outputs md/csv/json/jsonl/sql; JSON includes per-repetition samples and build/hardware info. [fetched] — [llama-bench README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/llama-bench/README.md)
- Because `-ngl` defaults to −1 (offload all layers), a CPU comparison on any machine with a GPU **must pass `-ngl 0`** (or use a CPU-only build). [fetched default; the consequence is my inference] — [llama-bench README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/llama-bench/README.md)
- `-d/--n-depth` exists to measure speed at a filled context (`pp512 @ d512`, `tg128 @ d512`); Arm notes the short-context number over-predicts real decode speed as the KV cache grows. [fetched] — [llama-bench README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/llama-bench/README.md), [Arm thread sweep](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/)
- KL workflow: (1) Wikitext-2 test set via `scripts/get-wikitext-2.sh`; (2) run FP16 model with `--kl-divergence-base file.kld` to save logits; (3) run the quant with the same file plus `--kl-divergence`. Logit file ≈ 11 GiB (LLaMA 2) / 37 GiB (LLaMA 3) for Wikitext-2 test. [fetched] — [perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md)
- Reference KL values, LLaMA 3 8B vs FP16, Wikitext-2 test (Mean KLD / RMS Δp / Same top p): q8_0 0.00136 / 1.20% / 97.67%; q6_K 0.00545 / 2.30% / 96.03%; q5_K_M 0.0108 / 3.16%; **q4_K_M 0.0313 / 5.52% / 91.90%**; q4_0 0.0719 / 8.43%; q3_K_M 0.102 / 10.2%; q2_K 0.445 / 21.4% / 71.14%; iq4_XS (imatrix) 0.0363. [fetched] — [perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md)
- For Llama-2 7B, Q4_K_S KLD ≈ 0.0246 (master) / 0.0226 (PR) — same order of magnitude on an older model. [fetched via search summary] — [llama.cpp PR #4739](https://github.com/ggerganov/llama.cpp/pull/4739)
- Mistakes documented in sources:
  - *Thermal state:* phones lose 37-50% within a few runs (see A4); recommended protocol: 10 min equilibration at 22±2°C, load once, discard a warm-up inference, confirm ΔT < 2°C over 60 s, 20 iterations, greedy decoding for deterministic lengths, log per-iteration. — [arXiv 2603.23640](https://arxiv.org/html/2603.23640v1)
  - *Even on a Pi:* Arm's write-up records governor (`ondemand`) and checks `get_throttled` = 0x0 before and after the sweep. — [Arm thread sweep](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/)
  - *Background load:* a <10%-CPU music app cost >10% decode at 8 threads. — [arXiv 2410.03613](https://arxiv.org/html/2410.03613v5)
  - *Cold start / mmap:* cold model preparation up to 20 s vs 1.2 s warm on one tablet; ~10x on another. — [arXiv 2410.03613](https://arxiv.org/html/2410.03613v5)
  - *Thread count left at default:* decode can be faster with fewer threads. — [Arm thread sweep](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/)
  - *Quant format differences are large:* one study reports Q4_0 ~5x faster than Q4_K_M in prefill on an i8mm-accelerated path — so "4-bit vs 4-bit" is not like-for-like unless the format is identical. — [arXiv 2410.03613](https://arxiv.org/html/2410.03613v5)
  - *Harness differences:* published Pi 5 numbers for the same model differ ~2x between Ollama-based and raw llama.cpp runs and across cooling setups (see B3).

### Inferences
- A fair protocol against llama.cpp (my synthesis): same GGUF file (same bits-per-weight, same quant format); pin a llama.cpp commit and build flags and publish them; give llama.cpp its **best** thread count per phase from a sweep (not the default) — otherwise the comparison is "tuned vs untuned" and reviewers will dismiss it; `-ngl 0`; report pp and tg separately at ≥2 context depths; ≥5 repetitions with stddev; warm page cache and state it, plus a separate cold-start time-to-first-token number; record governor, temperature/throttle flags before and after; interleave engines A/B/A/B rather than running one then the other, to cancel thermal drift.
- **Quality parity is the crux for this engine.** Because the engine may run lower-precision kernels than llama.cpp does on the same file, every speed number should be published as a (speed, KL-vs-F16) pair, and llama.cpp's own KL for that file should be reported beside it. The honest comparison is at *equal measured KL*, not equal file. If the engine at KL 0.05 beats llama.cpp Q4_K_M at KL 0.03, the fair counter-baseline is llama.cpp with a smaller/faster quant at similar KL.
- `llama-bench` excludes sampling/tokenization; the reader's timers must exclude the same things or state the difference.
- Prompt-cache effects: any prefix/KV caching or lookup-draft cache must be reported in a separate "warm, repeated use" scenario, never mixed into the headline cold numbers.

### Gaps
- The llama.cpp README does not state the chunk count/token count behind its KL table; I could not confirm it.
- I did not verify current upstream recommendations (GitHub discussions) on canonical llama-bench reporting format for CPU; the README is the only primary source used.

---

## B2. What a rented cloud machine does and does not validate

### Takeaway
A rented GPU box validates correctness, reproducibility, x86 server-ISA kernel paths and the quality (KL) pipeline — it does **not** validate edge performance claims. Edge decode speed is bounded by memory bandwidth (Pi 5 measured ≈ 11.8 GB/s), thermals and big.LITTLE scheduling, none of which a multi-channel-DDR5 Xeon/EPYC VM reproduces; and since the engine is CPU-only, the GPU itself is paid for and unused (except as a convenient way to generate reference logits quickly with llama.cpp).

### Cited Findings
- Edge decode is memory-bandwidth-bound: Arm's roofline model is tokens/s ≈ fitted bandwidth ÷ bytes read per token; Pi 5 fitted bandwidth **11.82 GB/s**, so a model reading 2 GB/token decodes at ~6 t/s. [fetched] — [Arm roofline learning path](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/)
- ARM cloud instances and ISA: AWS states Graviton3/4/5 support SVE (earlier Gravitons do not); Graviton4 supports SVE2; Graviton3/4 support BF16 and int8 matrix-multiply (i8mm/MMLA). A Graviton4 llama.cpp build reported DOTPROD, SVE, MATMUL_INT8 enabled (`-mcpu=neoverse-v2+…+dotprod+i8mm+sve`). Graviton3 = SVE 256-bit; Graviton4 = SVE 128-bit. [fetched via search summary] — [AWS Graviton C/C++ guide](https://aws.github.io/graviton/c-c++.html), [AWS Graviton llama.cpp guide](https://aws.github.io/graviton/machinelearning/llama.cpp.html), [Arm learning path: build llama.cpp on Graviton4](https://learn.arm.com/learning-paths/servers-and-cloud-computing/arcee-foundation-model-on-aws/03_building_llama_cpp/)
- Prices (snapshots; verify): AWS c8g.xlarge (Graviton4, 4 vCPU/8 GiB) ≈ **$0.16/h** on-demand us-east-1, ≈ $0.058 spot; c8g.4xlarge ≈ $0.64/h. — [Vantage c8g.xlarge](https://instances.vantage.sh/aws/ec2/c8g.xlarge), [Vantage c8g.4xlarge](https://instances.vantage.sh/aws/ec2/c8g.4xlarge)
- Hetzner CAX (shared vCPUs on Ampere Altra): reseller table shows a 2 vCPU/4 GB plan at $0.0210 → $0.0237/h and an 8 vCPU/16 GB plan at $0.0696 → $0.0789/h after Hetzner's 1 April 2026 price increase. Sources disagree on exact figures. — [Hetzner cost-optimized page](https://www.hetzner.com/cloud/cost-optimized), [price-change notice (reseller)](https://docs.elest.io/books/announcement/page/hetzner-price-change-notice-effective-april-1st)
- Bare-metal Macs: AWS `mac2.metal` (M1) ≈ **$0.65/h** with a **24-hour minimum** allocation (≈ $15.60 minimum), no spot; `mac-m4.metal` ≈ $1.23/h (≈ $29.52 per 24 h); EBS extra. Scaleway Mac mini M4 (10 CPU cores, 16 GB) **€0.22/h or €149/month**; a competitor page claims a 24 h minimum on Scaleway too (unconfirmed on Scaleway's site). — [Vantage mac-m4.metal](https://instances.vantage.sh/aws/ec2/mac-m4.metal), [AWS EC2 Mac](https://aws.amazon.com/ec2/instance-types/mac/?nc1=h_ls), [Scaleway Apple silicon pricing](https://scaleway.com/en/pricing/apple-silicon), [Green Mini comparison](https://www.greenmini.nl/compare/scaleway-alternative/)
- Phone device farms: AWS Device Farm "custom test environment" runs a YAML test spec and "any framework that operates over ADB"; AWS has a blog on benchmarking with **rooted private devices and a locked clock**. Firebase Test Lab: all tests capped at **45 min on physical devices**; Spark plan 5 physical-device runs/day; Game Loop tests exist for app-driven performance checks. Neither documents thermal behaviour or sustained-load guarantees. [fetched via search summary] — [Device Farm custom environments](https://docs.aws.amazon.com/devicefarm/latest/developerguide/custom-test-environments.html), [AWS blog: benchmarking with rooted private devices](https://aws.amazon.com/blogs/mobile/benchmarking-your-mobile-app-with-rooted-android-private-devices-and-aws-device-farm), [Firebase Test Lab quotas](https://firebase.google.com/docs/test-lab/usage-quotas-pricing), [Firebase Game Loop](https://firebase.google.com/docs/test-lab/android/game-loop)
- MLPerf Inference includes edge LLM scenarios as of v5.1 but "measures peak performance without tracking thermal throttling or sustained-workload behaviour". — [arXiv 2603.23640](https://arxiv.org/html/2603.23640v1)

### Inferences
(These are my reasoning from general hardware knowledge; I did not fetch sources for server-CPU specifics.)
- **What a typical rented GPU instance is:** a GPU paired with 4-32 x86 server vCPUs (Xeon or EPYC), where a vCPU is normally one hyperthread, on a host with 8-12 DDR4/DDR5 memory channels, large L3, and AVX2 + usually AVX-512/VNNI (AMX on Sapphire Rapids and later Xeons). Per-socket memory bandwidth is on the order of 10-20x a Raspberry Pi 5's measured 11.8 GB/s, though a small VM slice shares it with neighbours.
- **What it validates:** (1) correctness and determinism of the engine on x86-64; (2) the AVX2/AVX-512/VNNI kernel paths compile, run and agree numerically; (3) the full KL/perplexity pipeline, including quickly generating F16 reference logits (this is the one job the GPU is actually useful for — via llama.cpp, not the reader's engine); (4) CI-style regression of *relative* speed between commits on fixed hardware; (5) an x86-server head-to-head vs llama.cpp, valid only as "server x86" evidence.
- **What it does not validate:** (1) any ARM/NEON/dotprod/i8mm kernel; (2) memory-bandwidth-bound decode behaviour on 1-2 channel LPDDR — a bandwidth-rich server can hide exactly the bottleneck that dominates on edge, and can reverse which kernel/precision is faster; (3) big.LITTLE thread placement; (4) thermal throttling and sustained performance; (5) low-RAM behaviour, mmap pressure, slow storage cold-start; (6) the `tune` command's decisions — the tuned optimum on a Xeon tells you nothing about the optimum on a Pi or phone, which is the whole premise of per-device tuning; (7) absolute tokens/sec for any edge claim. Also noisy neighbours and hyperthread-vCPUs add run-to-run variance that makes small (<10%) wins unprovable; use dedicated/metal or many repetitions.
- **Better use of the same money:** the CPU-only ARM instance is the closest cloud proxy for ARM edge ISA at roughly 1/10 the cost of a GPU instance — c8g (Graviton4, Neoverse V2: SVE2, i8mm, bf16, dotprod) is architecturally close to recent flagship-phone big cores in *instruction set* though not in memory bandwidth or thermals. Hetzner CAX/Ampere Altra (Neoverse N1 — to my knowledge NEON + dotprod only, no SVE/i8mm; unverified this session) is a reasonable ISA proxy for Cortex-A76-class devices such as Pi 5/RK3588 big cores. To mimic edge more closely on any cloud box, restrict to 4 threads with `taskset` — but bandwidth per thread will still be far more generous than on a Pi.
- Scaleway M4 at ~€0.22/h is the cheapest way found to validate Apple-silicon behaviour; device farms can run a native benchmark via ADB but with a 45-min cap (Firebase) and no thermal control, so they are suitable for "does it run and roughly how fast" across SoCs, not for publishable sustained numbers.
- Bottom line for the report: rent the GPU box only if reference-logit generation or x86 validation is the goal; for edge credibility, buy one or two physical boards (B3) and optionally rent a Graviton4 and a Scaleway M4 by the hour.

### Gaps
- No primary source fetched for specific GPU-instance CPU models, AVX-512/AMX availability per provider, or server memory-bandwidth figures — the first two inference bullets are background knowledge.
- Ampere Altra/AmpereOne feature flags and Oracle Cloud Ampere pricing (including its free tier), Azure Cobalt 100 features/pricing, MacStadium and BrowserStack terms were not retrieved.
- Whether AWS Device Farm public (non-private) devices permit pushing and executing an arbitrary native binary via `adb shell` was suggested but not confirmed by a source.

---

## B3. Cheap representative physical hardware and published llama.cpp numbers

### Takeaway
A Raspberry Pi 5 (~$80 for 8 GB at the time of the cited paper) is the best-documented reference edge device: expect roughly 6-11 t/s decode for 1B Q4_K_M and 3-5 t/s for 3B Q4_K_M, with published figures varying ~2x by harness and cooling. Good published numbers for N100 mini PCs and mid-range Android phones were not found in this session.

### Cited Findings
- Raspberry Pi 5, raw llama.cpp (`llama-bench`, commit 836d571, 5 reps, unpinned): Qwen2.5-0.5B Q4_0 — prefill 93.5 / 173.7 / 233.2 / 289.9 t/s and decode 32.4 / 33.8 / 29.4 / 27.3 t/s at 1/2/3/4 threads. The 0.5B model is 2.68x smaller than the 1.5B Q4_0 and decodes 2.75x faster (implying ≈ 12 t/s for 1.5B at the same settings). — [Arm thread sweep](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/)
- Raspberry Pi 5 via Ollama-style tooling: Llama 3.2 1B Q4_K_M ≈ 11.2 t/s; Gemma 3 1B ≈ 11.5; Llama 3.2 3B Q4_K_M ≈ 4.7; Qwen2.5 3B ≈ 5.2. — [Stratosphere Linux IPS research page](https://stratospherelinuxips.readthedocs.io/en/develop/immune/research_rpi_llm_performance.html)
- Lower third-party estimates for Pi 5: 1B Q4_K_M 6-8 t/s, 3B Q4_K_M 2-4 t/s; another gives 5-15 t/s for 1.5B and 2-5 for 3B. One blog's 18 t/s for Llama 3.2 3B on a Pi is an outlier and should be disregarded. — [SpecPicks 2026](https://specpicks.com/reviews/llama-3-2-raspberry-pi-5-vs-pi-4-benchmark-2026), [TinyWeights](https://tinyweights.dev/posts/run-llms-raspberry-pi-5/); outlier: [bestllmfor.com](https://bestllmfor.com/best/raspberry-pi-5-llm/)
- SBC study (arXiv Nov 2025; Ollama, all q4_k_m; Pi 4 4 GB ~$55, Pi 5 8 GB ~$80, Orange Pi 5 Pro RK3588S 6 GB $130): Pi 5 — ≤1.5B at 5-15 TPS, 3B at 2-5 TPS, sub-360M >20 TPS. Orange Pi 5 Pro — 1-1.5B at 5-15 TPS, 3-7B at 1.5-5 TPS. Pi 4 — ≥1B below 5 TPS. Llamafile on Orange Pi 5 Pro (4 cores): TinyLlama 1.1B 27.5 TPS and 3-4x faster than Ollama at low core counts. Peak power: Pi 4 8 W, Pi 5 10 W, Orange Pi 5 Pro 14 W (9 W with only the 4 big cores). — [An Evaluation of LLMs Inference on Popular SBCs, arXiv 2511.07425](https://arxiv.org/html/2511.07425v1)
- Phones/tablets, llama.cpp CPU, **Llama 2 7B Q4_0** (64-token prompt, 128 generated): Dimensity 9300 — prefill 6.1/8.1/9.8, decode 5.0/6.4/7.1 t/s at 4/6/8 threads; Snapdragon 8+ Gen 1 — prefill ~5.6-6.1, decode ~4.1 flat across 4-8 threads (12.9 prefill with i8mm-accelerated build); Kirin 9000E — decode ~3.5; Apple M1 ~10 t/s decode; Cortex-A76/A77-class devices 2-4 t/s decode. — [arXiv 2410.03613](https://arxiv.org/html/2410.03613v5)
- Old low-power x86 reference: a Lenovo Yoga 730 (8th-gen Core U-series laptop), 7B Q4_0, 4 threads: pp512 13.40 ± 0.08, tg128 5.64 ± 0.14 t/s. — [Benchmarking llama.cpp on legacy hardware](https://www.mgroeber.de/benchmarking-llamacpp-on-legacy-hardware-2.html)
- Jeff Geerling maintains a public repo of llama.cpp/Ollama benchmark results across SBCs and mini PCs with reproducible commands (not read in detail this session). — [geerlingguy/ai-benchmarks](https://github.com/geerlingguy/ai-benchmarks)

### Inferences
- Scaling the 7B phone numbers by parameter count (decode is roughly inversely proportional to bytes read per token, per the Arm roofline): a flagship-class phone CPU doing ~5-7 t/s on 7B Q4_0 should do very roughly 12-16 t/s on 3B and 35-45 t/s on 1B before thermal throttling; a Cortex-A76-class mid-range phone (2-4 t/s on 7B) lands near Pi 5 figures (≈ 5-9 t/s on 3B). These are extrapolations, not measurements.
- The Ollama-vs-Llamafile 3-4x gap on the same board and the ~2x spread across Pi 5 write-ups show that "published llama.cpp numbers" are not a stable baseline — the reader must re-run llama.cpp themselves on the same board, same day, same file.
- Recommended minimum physical test set (judgment): Pi 5 8 GB with active cooler (best-documented, A76, ~12 GB/s), one RK3588 board (big.LITTLE scheduling + A76/A55 mix), one N100 mini PC (x86 without AVX-512, single-channel DDR — the opposite of a cloud Xeon), and one mid-range Android phone via Termux/adb for thermal behaviour.

### Gaps
- **Intel N100 and Ryzen U-series llama-bench numbers for 1-4B Q4 models: none found** in this session's searches. Geerling's repo likely contains N100-class results but was not read.
- No 2025-2026 llama.cpp CPU numbers for 1-4B models on mid-range (non-flagship) Android phones were found; the phone study's CPU table uses Llama 2 7B.
- Current retail prices for Pi 5 16 GB, Orange Pi 5, N100 mini PCs were not retrieved (RAM prices moved in 2026; the $80 figure is from the Nov 2025 paper).

---

## B4. Quality evaluation beyond perplexity, and how much text KL needs

### Takeaway
The conventional triad is mean KL divergence vs the full-precision model, top-1 token agreement ("Same top p"), and RMS Δp — all label-free and computable from saved reference logits; KL on Wikitext understates degradation on harder inputs (chat-templated, code, tool calls, long documents, non-Latin text). The whole Wikitext-2 test set gives sub-1% relative error on mean KL, so a few tens of thousands of tokens suffices for a go/no-go budget check, but an on-device check on a few hundred tokens is only a coarse canary.

### Cited Findings
- llama.cpp metrics: Mean PPL ratio (ln = 0 when distributions match), Mean KLD, Mean Δp, RMS Δp (≈ std-dev of the "noise" quantization adds to token probabilities), Same top p (top-1 agreement, with binomial uncertainty). — [perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md)
- Precision achieved on the full Wikitext-2 test set (LLaMA 3 8B): q4_K_M Mean KLD 0.031273 **± 0.000238** (≈ 0.8% relative standard error); q8_0 0.001355 ± 0.000006; Same top p 91.901 ± 0.072%. — [perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md)
- Harder-distribution methodology (localbench, oobabooga, 14 Apr 2026): ~250,000 tokens across 6 categories (coding, general chat, tool calling, science, non-Latin scripts, long documents up to ~30k tokens), rendered through the model's real chat template; reference = BF16 GGUF; KL computed from top-40 logprobs per position over the union of both models' top-40; reports KL and top-1 agreement. The author notes that the commonly quoted Q4_K_M KL of 0.01-0.03 comes from "easier" Wikipedia text at ~2048-token context and that this harder benchmark yields higher values. No confidence intervals reported. — [GGUF Quantization Quality Benchmark: Methodology](https://localbench.substack.com/p/gguf-benchmark-methodology)
- Task-suite practice in recent quantization papers: DP-LLM evaluates perplexity on WikiText2 and C4 plus downstream GSM8K, MBPP, BBH, MATH. — [DP-LLM](https://arxiv.org/html/2508.06041v1)
- A sustained-load edge study recommends greedy decoding so output lengths are deterministic across runs. — [arXiv 2603.23640](https://arxiv.org/html/2603.23640v1)

### Inferences
- Sample-size rule of thumb (my calculation from the README's error bars, assuming the Wikitext-2 test run is on the order of 3x10^5 tokens — the README does not state the count — and that standard error scales as 1/√N): relative SE of mean KL ≈ 0.8% at ~300k tokens → ≈ 2.5% at ~30k → ≈ 8% at ~3k → ≈ 25% at ~300 tokens. Per-token KL is heavy-tailed and neighbouring tokens are correlated, so real uncertainty is somewhat worse than this. Practical consequence: a KL *budget* decision between kernels whose KLs differ by 2x can be made on-device with a few thousand tokens; distinguishing 10% differences needs tens of thousands and belongs offline.
- For the on-device `tune`, report a confidence interval with the measured KL and require the *upper bound* to be under budget; on tiny devices, ship precomputed reference logits (top-k only, as localbench does with top-40, to keep the file small — the full-logit file is 11-37 GiB) rather than running an F16 model locally.
- Mean KL hides rare catastrophic tokens; also track a tail statistic (e.g. 99th-percentile KL or max Δp) and top-1 agreement. llama.cpp prints percentile KLD statistics in its output (background knowledge; the README summary I fetched did not list them).
- Recommended credible quality package for publication: (1) mean KL + top-1 agreement vs F16 on Wikitext-2 for comparability with llama.cpp's table; (2) the same on a chat-templated mixed set (code, tool calls, long context) because Wikitext understates damage; (3) a small greedy-decoded task suite (e.g. GSM8K subset, MBPP subset) reporting accuracy delta vs llama.cpp on the same GGUF; (4) all three reported for the *exact configuration* the speed numbers came from.
- Because the reader's engine and llama.cpp load the same GGUF, the cleanest single claim is "engine-vs-llama.cpp KL on the same file" (how far the faster kernels drift from llama.cpp's own arithmetic), in addition to both-vs-F16.

### Gaps
- No source found that directly studies minimum token count for stable KL estimates on quantized LLMs; the rule of thumb above is derived, not cited.
- The token/chunk count of llama.cpp's reference KL table is not stated in the README.
- I did not find a standard, widely adopted "small task suite" specifically for 1-4B quantized models; choices above follow what quantization papers use.
