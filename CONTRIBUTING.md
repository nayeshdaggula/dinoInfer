# Contributing to dino

Thanks for taking a look. Bug reports, measurements on hardware we have not
tried, and small focused pull requests are all welcome.

## Before you start

- For anything bigger than a bug fix, open an issue first so we can agree on
  the approach. dino is deliberately small; a change that adds a dependency or
  a new subsystem needs a clear reason.
- Search existing issues before filing a new one.

## Building and testing

```sh
cargo build --release
cargo test --release          # no model download needed; uses tests/fixtures
```

Tests run on the CPU by default, and several hold kernels to bit-for-bit
results. On a machine with an NVIDIA GPU you can also run:

```sh
DINO_DEVICE=gpu cargo test --release   # fails loudly if the GPU cannot be used
```

Before opening a pull request:

```sh
cargo fmt
cargo clippy --release --all-targets
cargo test --release
```

## How the code is written

- **Check against a reference.** Every model piece is compared with the
  Hugging Face / diffusers implementation on a tiny random-weight model in
  `tests/fixtures/` before it is trusted. The scripts that make those
  references live in `tools/` (`make_reference.py`, `make_krea_reference.py`,
  `make_tiny_models.py`). A new architecture needs a fixture and a test.
- **Measure, don't guess.** Performance changes should come with numbers
  (`dino bench`, `dino kernels`, `DINO_PROFILE=1`, `dino drift` for quality)
  and the hardware they were taken on.
- **Comments say why**, in plain sentences, with measured numbers where a
  choice was measured. Deliberate shortcuts are marked `ponytail:` with their
  limit and the upgrade path.
- **Few dependencies.** The build stays pure Rust (no C/C++ toolchain needed)
  so it cross-compiles to phones; CUDA is loaded at run time, never linked.

## Pull requests

- Keep each PR to one change, and describe what you measured.
- Add or update a test when you change behaviour.
- Add a line under `## [Unreleased]` in `CHANGELOG.md` for user-visible changes.
- Never commit model weights; `models/` is git-ignored.

## License

By contributing, you agree that your contributions are dual-licensed under
the MIT and Apache-2.0 licenses, as described in the README, without any
additional terms or conditions.
