# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (pre-1.0: minor versions may break
command-line flags and the C API).

## [Unreleased]

## [0.1.0] - unreleased

First public release.

### Added

- Text generation for Llama-style models (SmolLM2, Llama 3.1/3.2), Qwen2/2.5,
  Qwen3 and Qwen3 mixture-of-experts, Mistral, SmolLM3, Phi-3/Phi-4 mini,
  Gemma 3 text, and SmolVLM image input.
- Own quantizer: 8-, 4-, 3- and 2-bit weights in blocks of 32, a measured
  per-matrix mix, and activation-aware calibration (`dino calibrate`).
- `dino pull`, `run`, `chat`, `tune`, `bench`, `check`, `drift` commands.
- `dino serve`: OpenAI-style `/v1/chat/completions` and `/v1/completions`
  with streaming and tool calling.
- Whisper speech-to-text (`dino transcribe`).
- Krea 2 Turbo image generation (`dino imagine`), with prompt-state caching.
- NVIDIA CUDA on Linux and Windows, loaded at run time (no CUDA needed to
  build); Accelerate on Apple devices.
- C interface (`include/dino.h`) for Swift, Kotlin and other languages.

[Unreleased]: https://github.com/nayeshdaggula/dinoInfer/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/nayeshdaggula/dinoInfer/releases/tag/v0.1.0
