#!/bin/sh
# Download a model from Hugging Face, build its reference outputs, quantize it,
# check the engine against the reference, and measure speed.
#
#   tools/setup_model.sh HuggingFaceTB/SmolLM2-135M        (quantizes to q4)
#   tools/setup_model.sh HuggingFaceTB/SmolLM2-1.7B q8
#
# Run from the project folder. Needs the Python environment in .venv
# (torch, transformers) for the reference step. Files already downloaded are
# kept. The reference step holds the model in f32, about 4 bytes per parameter
# of RAM: fine for 135M, tight for 1.7B on a 16 GB machine.
set -eu

repo=${1:?usage: tools/setup_model.sh <owner/name> [q4|q8]}
bits=${2:-q4}
case $repo in
    */*/* | *[!A-Za-z0-9._/-]* | /* | */ ) echo "repo must look like owner/name" >&2; exit 1 ;;
    */*) ;;
    *) echo "repo must look like owner/name" >&2; exit 1 ;;
esac
case $bits in q4 | q8) ;; *) echo "bits must be q4 or q8" >&2; exit 1 ;; esac

dir=models/$(basename "$repo")
mkdir -p "$dir"
fetch() { # fetch <file> <required: yes|no>
    [ -f "$dir/$1" ] && return 0
    if curl -fSL --progress-bar -o "$dir/$1.part" "https://huggingface.co/$repo/resolve/main/$1"; then
        mv "$dir/$1.part" "$dir/$1"
    else
        rm -f "$dir/$1.part"
        [ "$2" = no ] || { echo "could not download $1 (gated models need a login this script does not do)" >&2; exit 1; }
    fi
}
fetch config.json yes
fetch tokenizer.json yes
fetch tokenizer_config.json no
fetch special_tokens_map.json no
fetch model.safetensors yes

cargo build --release
dino=./target/release/dino

# Optional: a plain text file of ordinary writing lets the quantizer see which
# inputs matter. A few thousand words is enough to start.
if [ -f calibration.txt ]; then
    "$dino" calibrate "$dir" calibration.txt
else
    echo "no calibration.txt in the project folder; quantizing without calibration"
fi
"$dino" quantize "$dir" "$bits"
.venv/bin/python tools/make_reference.py "$dir"
"$dino" check "$dir"
"$dino" check "$dir" --weights "$bits"
"$dino" bench "$dir" --weights "$bits"
