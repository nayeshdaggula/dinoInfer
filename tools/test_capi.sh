#!/bin/sh
# Build the library, compile the C example against it both ways, and run it.
#
#   tools/test_capi.sh models/SmolLM2-135M-Instruct q8
#
# Needs a chat model that has already been quantized. macOS link flags; on
# Linux replace the frameworks with: -lpthread -ldl -lm
# The library is pure Rust, so no C++ runtime is needed.
set -eu

model=${1:?usage: tools/test_capi.sh <model_dir> <f32|q8|q4|mix>}
weights=${2:?usage: tools/test_capi.sh <model_dir> <f32|q8|q4|mix>}

cargo build --release
cc -Wall -Wextra -Iinclude tools/capi_example.c -Ltarget/release -ldino -o target/capi_example
DYLD_LIBRARY_PATH=target/release LD_LIBRARY_PATH=target/release target/capi_example "$model" "$weights"

cc -Iinclude tools/capi_example.c target/release/libdino.a -framework Security -framework CoreFoundation \
    -o target/capi_example_static 2>/dev/null
target/capi_example_static "$model" "$weights" | tail -1
