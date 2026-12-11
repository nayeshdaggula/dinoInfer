# Weight quantization schemes for cheap edge LLM inference (state as of Nov 2026)

Reader context: building a CPU-only Rust inference engine + quantizer that loads HF safetensors. Notes prioritise on-disk layouts, exact bits per weight (bpw), measured loss, and implementation effort. Source URLs abbreviated below:

- **[common.h]** = https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-common.h (fetched Nov 2026)
- **[quants.c]** = https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-quants.c
- **[llama-quant]** = https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-quant.cpp
- **[qREADME]** = https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/quantize/README.md
- **[PR1684]** = https://github.com/ggml-org/llama.cpp/pull/1684 (k-quants, ikawrakow, June 2023)
- **[PR4773]** = https://github.com/ggml-org/llama.cpp/pull/4773 (IQ2_XXS, Jan 2024)
- **[PR4861]** = https://github.com/ggml-org/llama.cpp/pull/4861 (imatrix, merged 12 Jan 2024)
- **[PR4930]** = https://github.com/ggml-org/llama.cpp/pull/4930 (imatrix for all k-quants, Jan 2024)
- **[Artefact2]** = https://gist.github.com/Artefact2/b5f810600771265fc1e39442288e8ec9 (Mistral-7B KLD table, Feb-Mar 2024)

Caveat on method: pages were read through a summarising fetch tool; struct definitions and tables were returned verbatim, but algorithm descriptions from [quants.c] are the tool's paraphrase of the code. Check against source before relying on a constant.

## 1. How exactly do llama.cpp's GGUF formats work (Q4_0, Q8_0, K-quants, IQ-quants; block sizes, scale/offset encoding, bpw, _S/_M mixes)?

### Takeaway
There are three families: legacy 32-weight blocks with one fp16 scale (Q4_0 = 4.5 bpw, Q8_0 = 8.5 bpw), K-quants with 256-weight super-blocks whose sub-block scales (and optionally mins) are themselves quantized to 4/6/8 bits (Q4_K = 4.5, Q5_K = 5.5, Q6_K = 6.5625, Q3_K = 3.4375, Q2_K = 2.625 bpw), and IQ-quants that use codebooks/lattices or a non-linear level table (1.56 to 4.5 bpw). The file-level names (Q4_K_M etc.) are per-tensor mixes, so real whole-model bpw is higher than the base type: Q4_K_M measures 4.89 bpw on Llama-3.1-8B.

### Cited Findings

**Legacy blocks (32 weights, fp16 scale `d`; bpw computed from the struct sizes)**
- `block_q4_0`: `ggml_half d; uint8_t qs[16]` = 18 bytes / 32 weights = 4.5 bpw. — [common.h]
- `block_q4_1`: `d`, `m` (min), 16 nibble bytes = 20 bytes = 5.0 bpw. `block_q5_0`: `d`, `qh[4]` (5th bits), `qs[16]` = 22 bytes = 5.5 bpw. `block_q5_1`: 24 bytes = 6.0 bpw. `block_q8_0`: `d` + `int8 qs[32]` = 34 bytes = 8.5 bpw. — [common.h]
- Q4_0 quantize: find the element with the largest |x| keeping its sign (`max`), `d = max / -8`, `id = 1/d`; each weight becomes `min(15, (int8)(x*id + 8.5f))`; byte `qs[j] = q[j] | (q[j+16] << 4)` (low nibble = first half of block, high nibble = second half). Dequant: `(nibble - 8) * d`. — [quants.c]
- Q8_0 quantize: `d = amax/127`, `qs[j] = roundf(x[j]/d)`; dequant `qs*d`. — [quants.c]
- Q4_1: `d = (max-min)/15`, `m = min`, `q = min(15, (int)((x-min)/d + 0.5))`; dequant `q*d + m`. — [quants.c]

**K-quants (super-block = 256 weights, `QK_K 256`, `K_SCALE_SIZE 12`)**
- "type-0" means `w = d*q`; "type-1" means `w = d*q + m` (scale plus min). — [PR1684]
- `block_q2_K`: type-1, 16 sub-blocks x 16 weights; `scales[16]` holds a 4-bit scale and 4-bit min per sub-block; `qs[64]` 2-bit quants; fp16 `d` and `dmin` super-block scales for the scales and mins. Struct comment: 2.625 bpw. — [common.h]. The original PR text says 2.5625 bpw; a commenter flagged the mismatch and the PR does not resolve it. — [PR1684]
- `block_q3_K`: type-0, 16 x 16; `hmask[32]` (high bit), `qs[64]` (low 2 bits), `scales[12]` (16 scales at 6 bits), fp16 `d`. 3.4375 bpw. — [common.h]
- `block_q4_K`: type-1, 8 sub-blocks x 32 weights; fp16 `d`, `dmin`; `scales[12]` = 8 scales + 8 mins at 6 bits each; `qs[128]` 4-bit quants. 4.5 bpw. — [common.h]
- `block_q5_K`: same layout as Q4_K plus `qh[32]` high bits. 5.5 bpw. — [common.h]
- `block_q6_K`: type-0, 16 x 16; `ql[128]` low 4 bits, `qh[64]` upper 2 bits, `int8 scales[16]` (8-bit), fp16 `d`. 6.5625 bpw. — [common.h]
- `block_q8_K` (float `d`, `int8 qs[256]`, `int16 bsums[16]`) is only for intermediate activations/dot products, never stored. — [common.h]
- Q4_K 6-bit packing into 12 bytes: for sub-block j<4, `scales[j] = ls`, `scales[j+4] = lm`; for j>=4, `scales[j+4] = (ls & 0xF) | ((lm & 0xF) << 4)` and the top 2 bits of `ls`/`lm` go into bits 6-7 of `scales[j-4]` / `scales[j]`. Unpack (`get_scale_min_k4`): j<4: `sc = q[j] & 63, m = q[j+4] & 63`; j>=4: `sc = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4)`, `m = (q[j+4] >> 4) | ((q[j] >> 6) << 4)`. Dequant: `y = (d*sc)*q - (dmin*m)`. Nibble packing: 64 values per 32 bytes, low nibble = first 32, high nibble = next 32. — [quants.c]
- Q6_K: per 16-weight group `make_qx_quants(16, 32, ...)`; `iscale = -128/max_scale`; `scales[ib] = min(127, nearest_int(iscale*scale))`; `q = clamp(nearest_int(x/(d*scales[j])), -32, 31) + 32`. Dequant: `y = d * scales[is] * (q6 - 32)`. — [quants.c]
- Q3_K: 16 sub-block scales, `iscale = -32/max_scale`, stored as 6-bit `l = clamp(nearest_int(iscale*s), -32, 31) + 32`; low 4 bits in nibbles of `scales[0..7]`, top 2 bits in `scales[8 + j%4] << 2*(j/4)`; weight `q = clamp(nearest_int(x/(d*sc)), -4, 3) + 4`; dequant `d*sc * (q2 - (hmask_bit ? 0 : 4))`. — [quants.c]
- Scale search (the part that makes K-quants better than naive rounding): `make_qx_quants` tries 18 candidate scales `iscale = -(nmax + 0.1*is)/max` for `is` in -9..9 and keeps the one maximising `sumlx^2/suml2` (weighted least squares; closed-form scale `sumlx/suml2`). `make_qkx2/qkx3_quants` do the same for scale+min: candidates `iscale = (rmin + rdelta*is + nmax)/(max-min)`, solve the 2x2 weighted least-squares for scale and min, clamp min <= 0. Production parameters for Q2_K/Q4_K/Q5_K: `rmin=-0.9, rdelta=0.05, nstep=36`. — [quants.c]
- Default per-weight weights with no imatrix (Q4_K): `weights[l] = av_x + |x[l]|` where `av_x = sqrt(2*sum(x^2)/256)` (larger weights matter more). — [quants.c]

**IQ-quants (struct sizes; bpw from struct comments or computed)**
- `block_iq4_nl`: 32 weights, fp16 `d` + 16 nibble bytes = 4.5 bpw, same size as Q4_0 but the 16 levels are the non-linear table `kvalues_iq4nl = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}`. — [common.h]
- `block_iq4_xs`: 256 weights; fp16 `d`, `uint16 scales_h`, `scales_l[4]`, `qs[128]` = 136 bytes = 4.25 bpw (same non-linear levels, 6-bit sub-block scales split into high/low parts). — [common.h]
- `block_iq3_s`: `d`, `qs[64]`, `qh[8]`, `signs[32]`, `scales[4]` = 110 bytes = 3.4375 bpw. `block_iq3_xxs`: `d` + `qs[96]` = 3.0625 bpw. — [common.h]
- `block_iq2_s`: 2.5625 bpw; `block_iq2_xs`: `d`, `uint16 qs[32]`, `scales[8]` = 2.3125 bpw; `block_iq2_xxs`: `d` + `uint16 qs[32]` = 2.0625 bpw. — [common.h]
- `block_iq1_s`: `d`, `qs[32]`, `uint16 qh[8]` = 1.5625 bpw; `block_iq1_m`: `qs[32]`, `qh[16]`, `scales[8]`, no separate fp16 = 1.75 bpw. — [common.h]
- IQ2_XXS bit budget: per group of 8 weights, 8 bits index a 256-entry codebook of magnitudes and 7 bits store signs (parity trick: sign count forced even, flipping the least important weight by `w*x^2` if needed); the spare bit per group x 4 groups gives a 4-bit scale per 32 weights; 64 bits per 32 weights = 2 bpw, plus one fp16 per 256 = 2.0625 bpw. — [PR4773]
- IQ2_XXS codebook: chosen from the 3,281 E8-lattice points with magnitudes {1/2, 3/2, 5/2}; the 256 kept points were selected by usage frequency across several models. Author says results are "similar to QuIP#". Without an importance matrix 2-bit output is "total garbage". — [PR4773]
- Ternary container types also exist in the header: `block_tq1_0` (1.6875 bpw, 5 trits per byte since 3^5=243<256) and `block_tq2_0` (2.0625 bpw, 2 bits per element, one fp16 scale per 256). The current header additionally defines `block_q1_0`, `block_q2_0`, `block_mxfp4`, `block_nvfp4` (not examined). — [common.h]

**Which tensors get which precision (current master)**
- Never quantized: anything with fewer than 2 dims or not ending in "weight" (so all biases and norm gains), `_norm.weight`, position/patch embeddings and several architecture-specific small tensors. — [llama-quant]
- `use_more_bits(i_layer, n_layers)` = `i_layer < n_layers/8 || i_layer >= 7*n_layers/8 || (i_layer - n_layers/8)%3 == 2`. — [llama-quant]
- `output.weight` (and a tied `token_embd`): Q6_K for all K ftypes and IQ3_XS and above; Q5_K for IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ2_M, IQ3_XXS; Q8_0 if the row length is not a multiple of 256. — [llama-quant]
- Untied `token_embd`: base type for K ftypes; Q2_K for IQ1/IQ2_XXS/IQ2_XS; IQ3_S for IQ2_S/IQ2_M/IQ3_XXS; Q4_K for ternary ftypes. — [llama-quant]
- Q4_K_S: base Q4_K; first 4 `attn_v` tensors Q5_K; `ffn_down` Q5_K for layers < n/8. — [llama-quant]
- Q4_K_M: base Q4_K; `attn_v` and `ffn_down` get Q6_K where `use_more_bits` is true (about half the layers); fused `attn_qkv` gets Q5_K. — [llama-quant]; matches the original description "Q6_K for half of attention.wv and feed_forward.w2, else Q4_K" — [PR1684]
- Q5_K_S: pure Q5_K. Q5_K_M: Q6_K for `attn_v`/`ffn_down` where `use_more_bits`; `attn_qkv` Q6_K. Q6_K: pure. — [llama-quant]
- Q3_K_S: pure Q3_K. Q3_K_M: first 2 `attn_v` Q5_K then Q4_K; `attn_output` Q4_K; `ffn_down` Q5_K for i < n/16 else Q4_K. Q3_K_L: `attn_v`, `attn_output`, `ffn_down` at Q5_K. — [llama-quant]
- Q2_K: base Q2_K; `attn_v` Q4_K if GQA ratio >= 4 else Q3_K; `attn_output` and `ffn_down` Q3_K. Q2_K_S: `attn_v` Q4_K if GQA >= 4; `ffn_down` Q4_K for first n/8 layers. — [llama-quant]
- IQ file types: IQ2_S file = base IQ2_XS; IQ2_M file = base IQ2_S; IQ3_XS file = base IQ3_S with attn_k/attn_q and middle-layer ffn_up/gate at IQ3_XXS; IQ3_M = IQ3_S base with attn_v, attn_output and early ffn_down at Q4_K; IQ4_XS: attn_v Q5_K when GQA >= 4. — [llama-quant]
- Shape fallback when `ncols % block_size != 0`: IQ types -> IQ4_NL; Q2_K/Q3_K/ternary -> Q4_0; Q4_K -> Q5_0; Q5_K -> Q5_1; Q6_K -> Q8_0; if still incompatible, F16. — [llama-quant]
- Imatrix is mandatory for IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M, IQ1_S and Q2_K_S (never for token_embd/output). — [llama-quant]
- Other CLI knobs: `--pure` disables mixes; `--output-tensor-type`, `--token-embedding-type`, `--tensor-type <regex>=<type>`, `--leave-output-tensor`. — [qREADME]

**Measured whole-file bpw (Llama-3.1-8B, official README)**

| ftype | bpw | GiB | | ftype | bpw | GiB |
|---|---|---|---|---|---|---|
| IQ1_S | 2.0042 | 1.87 | | Q2_K_S | 2.9697 | 2.78 |
| IQ1_M | 2.1460 | 2.01 | | Q2_K | 3.1593 | 2.95 |
| IQ2_XXS | 2.3824 | 2.23 | | Q3_K_S | 3.6429 | 3.41 |
| IQ2_XS | 2.5882 | 2.42 | | Q3_K_M | 3.9960 | 3.74 |
| IQ2_S | 2.7403 | 2.56 | | Q3_K_L | 4.2979 | 4.02 |
| IQ2_M | 2.9294 | 2.74 | | Q4_K_S | 4.6672 | 4.36 |
| IQ3_XXS | 3.2548 | 3.04 | | Q4_K_M | 4.8944 | 4.58 |
| IQ3_XS | 3.4977 | 3.27 | | Q5_K_S | 5.5704 | 5.21 |
| IQ3_S | 3.6606 | 3.42 | | Q5_K_M | 5.7036 | 5.33 |
| IQ3_M | 3.7628 | 3.52 | | Q6_K | 6.5633 | 6.14 |
| IQ4_XS | 4.4597 | 4.17 | | Q8_0 | 8.5008 | 7.95 |
| IQ4_NL | 4.6818 | 4.38 | | F16 | 16.0005 | 14.96 |

— [qREADME]

**Decode speed**
- Same README table, text generation t/s @128 tokens (hardware not stated in the extract; prompt speeds of ~800 t/s imply GPU): F16 29.2, Q8_0 50.9, Q6_K 58.7, Q5_K_M 67.2, Q4_K_M 71.9, Q4_K_S 76.7, IQ4_XS 77.5, Q3_K_M 71.7, IQ3_XXS 74.0, Q2_K 79.9, IQ2_XXS 79.9. — [qREADME]
- CPU-only (`-ngl 0`, Mistral-7B, Mar 2024) tg128 t/s: f16 3.06, Q8_0 5.74, Q6_K 7.34, Q5_K 8.54, Q4_0 10.44, IQ4_XS 11.06, IQ3_XS 10.49, IQ2_XS 15.11, IQ1_S 15.66. — [Artefact2]
- IQ2_XXS vs Q4_0 on a Ryzen 5975WX CPU, 7B: 24.3 t/s vs 15.4 t/s. — [PR4773]
- ik_llama.cpp (ikawrakow's fork) adds fork-only types: IQ2_K..IQ6_K, IQ4_KS, IQ4_KSS, IQ5_KS and a trellis family IQ1_KT..IQ4_KT "based on a novel, integer-base trellis, which allows reasonable CPU performance"; files in these types do not load in mainline llama.cpp, Ollama, LM Studio or KoboldCpp. — [ik_llama.cpp README](https://github.com/ikawrakow/ik_llama.cpp), [ubergarm model card](https://huggingface.co/ubergarm/Kimi-K2-Instruct-0905-GGUF)
- ikawrakow reports IQ4_K (about 4.5 bpw) has 2.7x lower quantization error than Q4_0 and 40% lower than Q4_K_S on LLaMA-3.1-70B (quantization error metric, not perplexity). — [ik_llama.cpp discussion #8](https://github.com/ikawrakow/ik_llama.cpp/discussions/8) (via search snippet, not fetched in full)

### Inferences
- Implementation effort from scratch, lowest to highest (my estimate from the code structure above): Q8_0 and Q4_0 are about 20 lines each for quantize and dequantize; Q4_K/Q5_K/Q6_K need the candidate-scale search plus the 6-bit packing, roughly a few hundred lines and fully specified above; Q3_K/Q2_K add awkward bit layouts; IQ2/IQ3 need the exact lattice codebook tables and sign tables copied from llama.cpp plus a nearest-codeword search, so they are only worth doing for GGUF compatibility.
- IQ4_NL is the cheapest step up from Q4_0: identical 18-byte block layout and decode cost (a 16-entry table lookup instead of `nibble - 8`), but the quantizer has to search scale against a non-uniform grid.
- For a dot-product kernel the K formats decode to "int quant times (d*sc) minus (dmin*m)"; the min term can be folded in using the activation block sums, which is why the intermediate `block_q8_K` carries `bsums`.
- Whole-model bpw is 0.2 to 0.6 above the base type because of the Q6_K output head, higher-precision attn_v/ffn_down and unquantized 1-D tensors; on models under 2B the embedding and head are a larger share, so the overhead grows (not measured here).

### Gaps
- The second half of [quants.c] (IQ quantizers, grid tables, IQ1/IQ3 specifics, TQ1/TQ2 code) was not read; IQ3 and IQ1 codebook construction is therefore not documented here beyond struct layouts.
- Hardware for the README speed table is not identified in the extract.
- No mainline-versus-ik_llama perplexity table for IQ4_KS/IQ2_KT was found.
- Semantics of the newer `block_q1_0`/`block_q2_0`/MXFP4/NVFP4 types were not examined.

## 2. What is the importance matrix (imatrix), how is it computed, and how much does it recover at each bit width?

### Takeaway
The imatrix is one vector per weight matrix holding the mean squared input activation per input column (the diagonal of the GPTQ Hessian `<a a^T>`), collected by running ~50k tokens of text through the model; the quantizer uses it as per-weight weights in its weighted least-squares scale search. It cuts the perplexity gap by roughly 30 to 45% at 4 to 5 bits and 2 bits, 20% at 3 bits, and is marginal at Q6_K; below about 3.1 bpw (IQ2/IQ1/IQ3_XXS) it is mandatory.

### Cited Findings
- Definition: for each tensor, store `<a_i^2>`, the mean of squared activations feeding column i of the matmul; one array per tensor sized by its input dimension. Off-diagonal terms are dropped because mixed-sign activations make them much smaller. — [PR4861]
- Use: starting from the error `F = [Sum_j (q_j - w_j) a_j]^2`, the diagonal values become weights in a weighted RMSE minimisation for each block. — [PR4861]
- In Q4_K the combination is `weights[l] = qw[l] * sqrt(sigma2 + x[l]^2)` with `sigma2 = 2*sum(x^2)/256` over the super-block; without imatrix it is `av_x + |x[l]|`. — [quants.c]
- Relation to GPTQ: GPTQ uses the same matrix including off-diagonal elements (`a a^T` averaged over calibration data = Hessian of F); ikawrakow's stated contribution is that the diagonal alone is "fully adequate" and much simpler. — [PR4861]
- Cost: 50k tokens took about 10 minutes for a 7B model and about 1 hour for a 70B model on a 32-core Ryzen 5975WX, CPU only. — [PR4861]
- Text is chunked into `n_ctx`-token pieces; `wiki.train.raw` is the example corpus; `output.weight` is excluded by default because using the matrix there was found to be worse. A matrix must be generated per model (TheBloke). — [PR4861]
- The tool computes on squared activations; current versions save GGUF-format imatrix files (legacy `.dat` still supported). — [imatrix README mirror](https://sources.debian.org/src/llama.cpp/8461%2Bdfsg-1/tools/imatrix/README.md)
- Measured gain, Mistral-7B, fp16 PPL 5.6924, calibration 50k tokens of wiki.train (PPL without -> with imatrix; percent is PPL excess over fp16):

| Quant | PPL no imatrix | PPL imatrix | excess no imatrix | excess imatrix | ratio |
|---|---|---|---|---|---|
| Q2_K | 6.7580 | 6.4268 | 18.72% | 12.90% | 0.689 |
| Q3_K_S | 6.0692 | 6.0022 | 6.62% | 5.44% | 0.822 |
| Q3_K_M | 5.8894 | 5.8490 | 3.46% | 2.75% | 0.795 |
| Q4_K_S | 5.7764 | 5.7428 | 1.48% | 0.89% | 0.601 |
| Q4_K_M | 5.7539 | 5.7353 | 1.08% | 0.75% | 0.694 |
| Q5_K_S | 5.7258 | 5.7107 | 0.59% | 0.32% | 0.542 |
| Q5_K_M | 5.7168 | 5.7097 | 0.53% | 0.30% | 0.566 |
| Q6_K | 5.7028 | 5.7011 | 0.18% | 0.15% | 0.833 |

— [PR4930]
- Phi-2 (2.7B) Q4_K_S: mean KLD 0.0419 without vs 0.0358 with the change. — [PR4930]
- Unsloth claims most imatrix GGUFs are calibrated on Wikipedia-style text and therefore look better on Wikipedia-based KLD tests than on chat data (vendor claim, not independently verified). — [Unsloth Dynamic 2.0 docs](https://docs.unsloth.ai/basics/unsloth-dynamic-2.0-ggufs)
- A 2026 single-model benchmark is reported as showing imatrix cutting Q4_K_M KLD by roughly two-thirds (seen only in a search summary; unverified). — [d-central.tech](https://d-central.tech/gguf-quantization-quality/)

### Inferences
- For a from-scratch Rust quantizer the imatrix is cheap to add: a forward pass over ~100 chunks of 512 tokens accumulating `sum(a^2)` per input column for every linear layer, then one multiply in the weight calculation. No Hessian inverse, no layer-by-layer re-propagation. It needs a working forward pass on the unquantized model, which the engine has anyway.
- The 2024 numbers were measured on wiki.test with wiki.train calibration, so they are a best case for in-domain calibration.

### Gaps
- No with/without-imatrix table for models of 1B to 3B was found; the only small-model point is Phi-2.
- No sourced with/without comparison for IQ4_XS or for legacy Q4_0 (imatrix support for legacy quants came in PR #4969, not read).
- Effect of calibration-text choice (chat vs wiki vs random tokens) is discussed in the community but no controlled numbers were retrieved.

## 3. How do GPTQ, AWQ and newer post-training methods (QuIP#, AQLM, QTIP, EXL2/EXL3) compare at 4, 3, 2 bits, and what do they cost?

### Takeaway
At 4 bits all calibrated methods are within about 0.1 to 0.3 perplexity of each other and of fp16, so the method barely matters; at 3 bits GPTQ falls behind AWQ/SpQR/AQLM; at 2 bits only vector/lattice/trellis methods (QuIP#, AQLM, QTIP, EXL3, and llama.cpp's IQ2) are usable. The research-grade 2-bit methods need GPU hours for calibration and have GPU-oriented decoders; llama.cpp i-quants are the only one of this class with a mature CPU decoder.

### Cited Findings
- AWQ mechanism: scale salient input channels by `s = s_X^alpha` (s_X = mean activation magnitude per channel), alpha from a 20-point grid search over [0,1], then clip weights to minimise MSE; no backprop; scaling folds into the previous op. Uses group size 128; works with 16 calibration sequences where GPTQ needed 192. — [AWQ paper](https://arxiv.org/html/2306.00978)
- AWQ Table 4, WikiText-2 perplexity:

| Method | Llama-2 7B | Llama-2 13B | Llama-2 70B |
|---|---|---|---|
| FP16 | 5.47 | 4.88 | 3.32 |
| RTN INT4 g128 | 5.73 | 4.98 | 3.46 |
| GPTQ INT4 g128 | 5.69 | 4.98 | 3.42 |
| AWQ INT4 g128 | 5.60 | 4.97 | 3.41 |
| RTN INT3 g128 | 6.66 | 5.52 | 3.98 |
| GPTQ INT3 g128 | 6.43 | 5.48 | 3.88 |
| AWQ INT3 g128 | 6.24 | 5.32 | 3.74 |

— [AWQ paper](https://arxiv.org/html/2306.00978)
- AWQ on edge: 7B at 0.7 tokens/s on a Raspberry Pi 4B with TinyChat (2023 number). — [AWQ paper](https://arxiv.org/html/2306.00978)
- AQLM paper tables (Llama-2, WikiText-2 PPL, context 4096; FP16 = 5.12 / 4.57 / 3.12 for 7B / 13B / 70B):

| Bits | Method | 7B | 13B | 70B |
|---|---|---|---|---|
| ~4 | GPTQ | 5.49 | 4.78 | 3.34 |
| ~4 | SpQR | 5.28 | 4.69 | 3.24 |
| ~4 | QuIP# | 5.29 | 4.68 | 3.22 |
| ~4 | AQLM | 5.21 | 4.64 | 3.17 |
| ~3 | GPTQ | 8.28 | 5.87 | 4.41 |
| ~3 | SpQR | 6.21 | 5.28 | 3.85 |
| ~3 | AQLM | 5.46 | 4.83 | 3.36 |
| ~2 | QuIP | 222.54 | 13.48 | 5.90 |
| ~2 | QuIP# | 8.22 | 6.06 | 4.16 |
| ~2 | AQLM | 6.93 | 5.70 | 3.94 |

— [AQLM paper v1](https://arxiv.org/html/2401.06118v1). Note FP16 baselines differ from the AWQ paper (5.12 vs 5.47 for Llama-2 7B) because of context length, so compare within a table only.
- AQLM cost: slower to quantize than GPTQ, fine-tuning adds 10 to 30% of calibration time; codebooks are learned (example: groups of 8 weights, 2 codebooks of 12 bits); v1 reports no CPU or GPU decode speed. — [AQLM paper v1](https://arxiv.org/html/2401.06118v1)
- QTIP (trellis-coded quantization + incoherence processing), Llama-2 7B WikiText-2: 5.17 at 4 bits vs QuIP# 5.19 and AQLM 5.21; 6.82 at 2 bits (3INST code) vs QuIP# 8.22. Llama-2 70B 2-bit C4 PPL: QTIP 5.48, AQLM 5.62, QuIP# 5.71. — [QTIP summary](https://theorempath.com/papers/qtip) (secondary source; primary is arXiv 2406.11235)
- PV-Tuning claims "the first Pareto-optimal quantization for Llama-2 family models at 2 bits per parameter" by fine-tuning over AQLM/QuIP# representations. — [PV-Tuning, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/091166620a04a289c555f411d8899049-Abstract.html)
- llama.cpp IQ2_XXS (2.06 bpw base, PPL at context 4096): Llama-2 7B 7.067 (1.728 GiB), 13B 5.728, 70B 4.079, Mistral-7B 6.446. — [PR4773]. Against the AQLM table above (same context length), that sits between QuIP# (8.22) and AQLM (6.93) for 7B, with the caveat that the IQ2_XXS file mixes in higher-precision tensors.
- EXL3 (ExLlamaV3) is "a variant of QTIP" using trellis-based vector quantization; its author says GGUF i-quants hold up well against state-of-the-art formats. — [exllamav3 exl3.md](https://raw.githubusercontent.com/turboderp-org/exllamav3/master/doc/exl3.md) (via search snippet; direct fetch returned 404)
- EXL3 runtime is CUDA-only in the tested path; "CPU-only means GGUF". — [atomic.chat](https://atomic.chat/blog/guides/exl3-vs-gguf), [d-central.tech](https://d-central.tech/llm-quantization-formats/)
- EXL3 vs GGUF quality is disputed: one test found EXL3 better per bit, another by the same site found a GGUF Q5_K_M about 30% closer to the original than EXL3 at equal size. — [atomic.chat test](https://atomic.chat/blog/guides/exl3-vs-gguf); contradicted by [atomic.chat guide](https://atomic.chat/blog/guides/llm-quantization-explained-gguf-mlx-gptq-awq-exl3-nvfp4)
- A 2026 TMLR study evaluated BitsAndBytes, AWQ, GPTQ, HQQ, Quanto and AQLM (AQLM-PV at 2 bits) across 2/3/4/8 bits and found task performance scales monotonically with total model bits while reliability peaks at 4-bit. — [Reliability Scaling Laws, arXiv 2607.10855](https://arxiv.org/abs/2607.10855)

### Inferences
- For a CPU engine the relevant split is decode cost, not quantization cost: GPTQ and AWQ output plain uniform integers with group scales, so they decode exactly like Q4_0/Q4_1-style blocks and could be stored in such a layout; AQLM needs codebook lookups and adds per group; QuIP#/QTIP/EXL3 need an inverse Hadamard-type transform per layer plus lattice or trellis decoding, which is why their public runtimes are GPU-first.
- At 4 bits, GPTQ's full-Hessian machinery buys about 0.04 to 0.1 PPL over RTN with group scales on 7B; the diagonal imatrix approach plus a good scale search captures a similar gain for a fraction of the code.
- GPTQ needs layer-by-layer calibration with a Cholesky inverse of a d_in x d_in Hessian per layer; AWQ needs only activation statistics and a grid search, so AWQ is the easier of the two to reimplement, and the llama.cpp imatrix is easier still.

### Gaps
- EXL3 documentation could not be fetched (404), so supported bitrates, quantization time and its own perplexity charts are not captured.
- No EXL2 numbers retrieved.
- No apples-to-apples table placing GGUF IQ/K quants against AWQ/GPTQ/EXL3 on a 2025-2026 model was found.
- GPTQ/AQLM/QuIP# calibration time in GPU hours per model size was not found in the pages read.
- All paper tables are Llama-2 era (2023-2024); no equivalent tables for Llama-3.2/Gemma-3/Qwen3 small models were retrieved.

## 4. Measured loss vs full precision at 8, 6, 5, 4, 3, 2 bits; dependence on model size; the practical floor

### Takeaway
On 7B models: Q8_0 and Q6_K are indistinguishable from fp16 (PPL +0.1 to 0.2%), Q5_K_M about +0.3 to 0.5%, Q4_K_M about +0.75 to 1%, Q3_K_M about +3 to 4%, Q2_K +13 to 19%, IQ2_XXS about +35%, IQ1_S about +150%. Loss falls with model size at every bit width, and the knee is between 4 and 3 bpw; for 1B to 3B models hard published GGUF numbers are scarce but all evidence points to 4-bit being the lowest safe level and 2-bit being unusable.

### Cited Findings
- Mistral-7B, imatrix (wiki.train 200x512 tokens), measured on wiki.test, Feb 2024. `ln(PPL(Q)/PPL(base))` approximates fractional PPL increase:

| Quant | bpw | KLD median | KLD q99 | top-1 differs | ln(PPL ratio) |
|---|---|---|---|---|---|
| IQ1_S | 1.78 | 0.5495 | 5.5174 | 0.3840 | 0.9235 |
| IQ2_XXS | 2.20 | 0.1751 | 2.4983 | 0.2313 | 0.2988 |
| IQ2_XS | 2.43 | 0.1146 | 1.7693 | 0.1943 | 0.2046 |
| IQ2_S | 2.55 | 0.0949 | 1.6284 | 0.1806 | 0.1722 |
| IQ2_M | 2.76 | 0.0702 | 1.0935 | 0.1557 | 0.1223 |
| Q2_K_S | 2.79 | 0.0829 | 1.5111 | 0.1735 | 0.1600 |
| Q2_K | 3.00 | 0.0588 | 1.0337 | 0.1492 | 0.1103 |
| IQ3_XXS | 3.21 | 0.0330 | 0.5492 | 0.1137 | 0.0589 |
| IQ3_XS | 3.32 | 0.0296 | 0.4550 | 0.1071 | 0.0458 |
| Q3_K_S | 3.50 | 0.0304 | 0.4481 | 0.1068 | 0.0511 |
| IQ3_S | 3.52 | 0.0205 | 0.3018 | 0.0895 | 0.0306 |
| IQ3_M | 3.63 | 0.0186 | 0.2740 | 0.0859 | 0.0268 |
| Q3_K_M | 3.89 | 0.0171 | 0.2546 | 0.0839 | 0.0258 |
| Q3_K_L | 4.22 | 0.0152 | 0.2202 | 0.0797 | 0.0205 |
| IQ4_XS | 4.32 | 0.0088 | 0.1082 | 0.0606 | 0.0079 |
| IQ4_NL | 4.56 | 0.0085 | 0.1077 | 0.0605 | 0.0074 |
| Q4_K_S | 4.57 | 0.0083 | 0.1012 | 0.0600 | 0.0081 |
| Q4_K_M | 4.83 | 0.0075 | 0.0885 | 0.0576 | 0.0060 |
| Q5_K_S | 5.52 | 0.0045 | 0.0393 | 0.0454 | 0.0005 |
| Q5_K_M | 5.67 | 0.0043 | 0.0368 | 0.0444 | 0.0005 |
| Q6_K | 6.57 | 0.0032 | 0.0222 | 0.0394 | -0.0008 |

— [Artefact2]
- Original k-quant PR, no imatrix (June 2023), LLaMA-1 PPL: 7B F16 5.9066, Q2_K 6.7764, Q3_K_S 6.4571, Q3_K_M 6.1503, Q3_K_L 6.0869, Q4_K_S 6.0215, Q4_K_M 5.9601, Q5_K_S 5.9419, Q5_K_M 5.9208, Q6_K 5.9110. 13B F16 5.2543, Q2_K 5.8545, Q3_K_S 5.6033, Q3_K_M 5.4498, Q3_K_L 5.4063, Q4_K_S 5.3404, Q4_K_M 5.3002, Q5_K_S 5.2785, Q5_K_M 5.2638, Q6_K 5.2568. — [PR1684]
- Derived from those numbers: Q4_K_M costs +0.91% PPL at 7B vs +0.87% at 13B; Q3_K_M +4.1% vs +3.7%; Q2_K +14.7% vs +11.4%. (Arithmetic on [PR1684] data.)
- A 2026 guide lists 7B deltas of Q8_0 +0.0004, Q6_K +0.0044, Q5_K_M +0.0142, Q4_K_M +0.0535, Q4_K_S +0.1149, Q3_K_M +0.2437, Q3_K_S +0.5505, Q2_K +0.8698, Q4_0 +0.2499 PPL. These equal the 2023 PR #1684 differences, so they are old data republished, not new measurements. — [tonisagrista.com, Mar 2026](https://tonisagrista.com/blog/2026/quantization/)
- A 2026 single-model benchmark vs BF16 is reported with mean KLD about 0.002 to 0.005 for Q8_0/Q6_K, about 0.026 for Q5_K_M, 0.034 for Q4_K_M, 0.080 for Q3_K_M, 0.228 for Q2_K, with "below Q3_K_M the curve breaks" (from a search summary of the page; model not identified; unverified). — [d-central.tech](https://d-central.tech/gguf-quantization-quality/)
- Size dependence at 2 bits (Llama-2, PPL ratio to FP16 computed from the table): AQLM 7B 6.93/5.12 = 1.35x, 13B 5.70/4.57 = 1.25x, 70B 3.94/3.12 = 1.26x; QuIP# 7B 1.61x, 13B 1.33x, 70B 1.33x. — [AQLM paper v1](https://arxiv.org/html/2401.06118v1)
- Size dependence at 3 bits (uniform, AWQ g128): Llama-2 7B 6.24/5.47 = +14%, 13B +9%, 70B +12.7%; at 4 bits +2.4%, +1.8%, +2.7%. — [AWQ paper](https://arxiv.org/html/2306.00978)
- Llama-3.2-1B, Llama-3.2-3B, Llama-3-8B and 70B were studied at 2/3/4/8 bits: "as model size increases from 1B to 8B parameters, the behavioral shift induced by 3-bit quantization diminishes"; "2-bit quantized models exhibit a substantial behavioral shift relative to their full-precision counterparts", contributing to "consistently poor performance"; 4-bit is the reliability peak. Per-bit numbers are only in figures. — [Reliability Scaling Laws, arXiv 2607.10855](https://arxiv.org/html/2607.10855v1)
- Unquantized TriviaQA accuracy in the same paper for scale: Llama-3.2-1B 0.338, 3B 0.549, Llama-3-8B 0.691. — [arXiv 2607.10855](https://arxiv.org/html/2607.10855v1)
- Gemma 3 27B, Unsloth dynamic Q4_K_XL: KLD 0.024916 vs base; 5-shot MMLU 71.47 at 15.64 GB vs 70.64 for Google's QAT Q4_0 build at 17.2 GB (vendor numbers). — [Unsloth Dynamic 2.0 docs](https://docs.unsloth.ai/basics/unsloth-dynamic-2.0-ggufs), [iThome summary](https://www.ithome.com.tw/news/174118)
- A practitioner guide recommends Q8_0 for 1B to 3B models on the grounds that small models have little redundancy; this is advice, its own tests used 14B+ models. — [bestllmfor.com](https://bestllmfor.com/guide/quantization-gguf-q5km-comparatif/)
- Qwen3.6 27B: 4-bit quants (Q4_K_M, UD-Q4_K_XL) reported "essentially indistinguishable" from BF16; a related post argues quantization hurts factual knowledge nonlinearly. — [Quesma](https://quesma.com/blog/qwen38-27b-quantizations-benchmarked/), [Quesma](https://quesma.com/blog/quantization-hurts-knowledge/)
- PPL and bit width are not always monotonic in practice: a user report had Q3_K beating Q4_K on perplexity for one model; KLD against the fp16 logits is the preferred damage metric because two models can share PPL and still differ in token distributions. — [localbench methodology](https://localbench.substack.com/p/gguf-benchmark-methodology)

### Inferences
- Practical floor by target RAM (my synthesis): for 7B to 8B, about 3.2 to 3.5 bpw with imatrix (IQ3_XXS to IQ3_S, KLD 0.02 to 0.03, 9 to 11% top-token flips) is the lowest setting that still behaves like the original model; 2.x bpw changes 15 to 23% of top tokens. For 1B to 3B, treat 4 bpw (with imatrix) as the floor and prefer 5 to 6 bpw when RAM allows; the files are small enough (a 1B model at Q6_K is under 1 GB) that going lower saves little.
- A larger model at fewer bits generally beats a smaller model at more bits down to about 3 bpw, consistent with the "performance scales with total model bits" finding; below 3 bpw this stops holding for uniform/GGUF quantizers.
- Top-token disagreement of about 4% even at Q6_K in the Artefact2 table shows the metric saturates from near-ties; use it for relative ranking only.

### Gaps
- No trustworthy published KLD/PPL ladder (Q8 to Q2) for Llama-3.2-1B/3B, Gemma-3-1B/4B or Qwen3 0.6B/1.7B was found. This is the largest gap for the 8 GB-RAM target and should be measured locally (llama.cpp `llama-perplexity --kl-divergence` gives the reference numbers to match).
- The 2026 d-central numbers could not be tied to a named model or verified at source.
- Task-benchmark deltas (MMLU, HumanEval) per GGUF quant level for small models were not found.

## 5. Ternary / 1.58-bit and other QAT models: quality, speed, available weights, convertibility

### Takeaway
A natively trained ternary 2B model (BitNet b1.58 2B4T) matches or beats full-precision 1B to 2B models on average benchmark score while using 0.4 GB and decoding at 29 ms/token on CPU, but it requires training from scratch (4T tokens) and a dedicated runtime; only a handful of open ternary checkpoints exist. Post-training conversion of an ordinary model to ternary is an active 2025-2026 research area with real but lossy results, not a drop-in option. Google's QAT Gemma 3 Q4_0 builds are the practical QAT option today.

### Cited Findings
- BitNet b1.58 2B4T: about 2B parameters (the bitnet.cpp table lists 2.4B), trained from scratch on 4T tokens; ternary {-1,0,+1} weights via absmean quantization in the forward pass; 8-bit activations with per-token absmax (W1.58A8); BitLinear layers, RoPE, squared ReLU, subln norm, no biases; 4096 context; Llama-3 tokenizer (vocab 128,256). — [model card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T)
- Model-card comparison (instruction-tuned models, CPU decode latency per token, non-embedding memory):

| | Llama 3.2 1B | Gemma-3 1B | Qwen2.5 1.5B | SmolLM2 1.7B | MiniCPM 2B | BitNet b1.58 2B |
|---|---|---|---|---|---|---|
| Memory | 2 GB | 1.4 GB | 2.6 GB | 3.2 GB | 4.8 GB | 0.4 GB |
| CPU latency | 48 ms | 41 ms | 65 ms | 67 ms | 124 ms | 29 ms |
| Energy (est.) | 0.258 J | 0.186 J | 0.347 J | 0.425 J | 0.649 J | 0.028 J |
| MMLU | 45.58 | 39.91 | 60.25 | 49.24 | 51.82 | 53.17 |
| GSM8K | 38.21 | 31.16 | 56.79 | 45.11 | 4.40 | 58.38 |
| HumanEval+ | 31.10 | 37.20 | 50.60 | 28.00 | 43.90 | 38.40 |
| IFEval | 62.71 | 66.67 | 50.12 | 57.91 | 36.81 | 53.48 |
| Average (16 tasks) | 44.90 | 43.74 | 55.23 | 48.70 | 42.05 | 54.19 |

— [model card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T). The baselines appear to be full-precision, not 4-bit quantized, so the memory/latency comparison flatters BitNet relative to a Q4 GGUF of the same baselines (not stated on the card; see Inferences).
- Efficiency gains require the dedicated C++ runtime ("you MUST use the dedicated C++ implementation"); transformers gives no speed benefit. Variants: packed 1.58-bit safetensors, BF16 master weights (training only), GGUF for bitnet.cpp. — [model card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T)
- bitnet.cpp: kernels I2_S, TL1 (ARM), TL2 (x86); I2_S is described as "lossless inference with 2 bits per weight". Claimed speedups 1.37x to 5.07x on ARM and 2.37x to 6.17x on x86, energy reductions 55.4 to 70.0% and 71.9 to 82.2%, larger models gaining more; a 100B-parameter BitNet model is claimed at 5 to 7 tokens/s on a single CPU (hardware unspecified). — [microsoft/BitNet README](https://github.com/microsoft/BitNet)
- bitnet.cpp timeline: 1.0 on 17 Oct 2024; 2B4T model 14 Apr 2025; GPU kernel 20 May 2025; CPU optimisations with a further 1.15x to 2.1x on 15 Jan 2026; BitNet-embedding-0.6B and 270M on 20 Jul 2026; VibeASR.cpp on 23 Jul 2026. NPU support still "coming next". — [microsoft/BitNet README](https://github.com/microsoft/BitNet)
- Open ternary models listed: BitNet-b1.58-2B-4T (2.4B), BitNet-embedding 0.6B/270M, community bitnet_b1_58-large (0.7B), bitnet_b1_58-3B (3.3B), Llama3-8B-1.58-100B-tokens (8.0B, fine-tuned into ternary with 100B tokens), Falcon3 family (1B to 10B), Falcon-E family (1B to 3B). — [microsoft/BitNet README](https://github.com/microsoft/BitNet)
- Conversion of arbitrary full-precision models is not offered by bitnet.cpp; its converter takes BitNet checkpoints (bf16 safetensors -> GGUF -> I2_S/TL1). — [microsoft/BitNet README](https://github.com/microsoft/BitNet)
- llama.cpp can hold ternary weights in TQ1_0 (1.6875 bpw) and TQ2_0 (2.0625 bpw) blocks. — [common.h]
- Post-training ternarization research: CAT-Q (arXiv 2606.26650, 2026) converts pretrained 1.7B to 8B models to ternary with 512 calibration sequences and reports beating the BitNet 1.58 v1/v2 100B-token fine-tunes; it notes BitNet, TriLM and Tequila all rely on QAT. — [CAT-Q](https://arxiv.org/pdf/2606.26650)
- PTQTP (arXiv 2509.16989, 2025) reports approaching 1.58-bit QAT quality on LLaMA-3.x and Qwen3 with about one hour of quantization, using a multi-trit-plane representation; it also states other low-bit PTQ methods lose math reasoning. — [PTQTP](https://arxiv.org/abs/2509.16989v1)
- A 2026 preprint ternarizing Qwen3-4B post-training reports WikiText-2 PPL rising from 13.639 to 18.748 (+37%). — [via search summary, emergentmind listing](https://www.emergentmind.com/papers/2609.01962) (unverified at source)
- QAT at 4 bits: Google fine-tuned Gemma 3 with QAT for about 5,000 steps using the unquantized model's probabilities as targets and reports the Q4_0 perplexity drop reduced by 54% (llama.cpp eval); Gemma 3 1B goes from 2 GB (BF16) to 0.5 GB (int4). — [Google Developers Blog](https://developers.googleblog.com/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/)
- Community test on Gemma 3 4B: the Google QAT Q4_0 was worse than a same-size-class Q6_K on KLD but better than plain Q4_0 (anecdotal Reddit test). — [r/LocalLLaMA thread](https://redlib.hbubli.cc/r/LocalLLaMA/comments/1jqnnfp/official_gemma_3_qat_checkpoints_3x_less_memory)

### Inferences
- A ternary runtime is simple to write: weights are {-1,0,+1} with one scale per tensor, matmul becomes add/subtract over 8-bit activations, packed 2 bits per weight (or 5 trits per byte). The hard part is the SIMD kernel (lookup-table kernels like TL1/TL2), not the format. Supporting the BitNet 2B4T checkpoint needs its specific architecture (BitLinear with activation quantization, subln, ReLU squared), so it is a separate model family in the engine rather than another quant type.
- Since the model-card baselines look like unquantized models, the fair comparison is BitNet 2B (0.4 GB) vs a 1.5B to 2B model at Q4_K_M (about 1.0 to 1.3 GB): BitNet's edge is roughly 3x memory at similar average quality, not 5 to 12x.
- "Convert without retraining" verdict: plain absmean ternarization of a normal checkpoint destroys it (this is why 2-bit PTQ needs lattice codebooks); 2025-2026 PTQ papers get usable ternary models only with multi-plane tricks (which raise effective bpw) or calibration-heavy optimisation, and reported losses (+37% PPL on a 4B) are still far above a 4-bit quant.

### Gaps
- No independent (non-Microsoft) benchmark of BitNet 2B4T vs Q4_K_M quants of the same baselines was retrieved.
- Exact bpw of TL1/TL2 kernels not stated on the README.
- CAT-Q and PTQTP numbers were seen as abstracts/search summaries only; effective bpw of PTQTP (two trit planes implies about 3.2 bpw) is my reading, not confirmed.
- The 2B4T model card reports about 2B parameters while HF metadata shows 0.8B (packed storage); not reconciled.
- Whether bitnet.cpp's January 2026 speedups change the 29 ms/token figure is unknown.

## 6. Which tensors are most sensitive, and what mixed-precision rules are used in practice?

### Takeaway
llama.cpp's rules encode the community's empirical ranking: the output head is the most protected (Q6_K even in 3-bit files, Q5_K in 2-bit files), then `attn_v` and `ffn_down` (the tensors that write into the residual stream), then the first and last eighth of layers; `attn_q`/`attn_k` are the least sensitive and get cut first. Norms, biases and all 1-D tensors stay in float.

### Cited Findings
- Output head: Q6_K for every K-quant file and for IQ3_XS and above, Q5_K for IQ1/IQ2/IQ3_XXS files; original k-quant PR already used 6-bit for `output.weight` in all mixes. — [llama-quant], [PR1684]
- `attn_v` and `ffn_down` are the tensors that get +1 to +2 bits in the _M and _L mixes (Q4_K_M: Q6_K on about half the layers; Q3_K_M: Q4_K/Q5_K; Q3_K_L: Q5_K), plus `attn_output` in the Q3 mixes and Q2_K. — [llama-quant]
- Layer position rule: `use_more_bits` selects the first 1/8 of layers, the last 1/8, and every third layer in between. Several low-bit mixes give only the first n/8 (or n/16) layers of `ffn_down` extra bits. — [llama-quant]
- With grouped-query attention (GQA ratio >= 4) `attn_v` is small, so it is raised to Q4_K even in IQ1/IQ2/Q2_K files and Q5_K in IQ4_XS files. — [llama-quant]
- Least sensitive: in IQ3_XXS files `attn_k` and `attn_q` are dropped to IQ2_S; in IQ3_XS files they and mid-layer `ffn_up`/`ffn_gate` are dropped to IQ3_XXS. — [llama-quant]
- Token embedding: kept at the base type in K files (no extra protection), Q2_K in IQ1/IQ2_XXS/IQ2_XS files, i.e. embeddings are treated as tolerant; a tied embedding inherits the output head's higher precision. — [llama-quant]
- Never quantized: tensors with <2 dims, `_norm.weight`, position embeddings. — [llama-quant]
- The imatrix is not applied to `output.weight` by default because it made results worse. — [PR4861]
- Unsloth Dynamic 2.0 selects per-layer, per-model quant types instead of fixed rules and reports lower KLD than standard imatrix quants for a small size increase (about 7.5% KLD reduction for a low-bit XL variant at about 2% more disk; sources disagree whether that figure is Q2_K_XL or Q3_K_XL). A Dynamic v3.0 now supersedes it. — [Unsloth docs](https://docs.unsloth.ai/basics/unsloth-dynamic-2.0-ggufs), [Unsloth blog](https://unsloth.ai/blog/dynamic-v2)
- AWQ's finding on within-tensor sensitivity: protecting the 1% of weights in the most activated input channels "can greatly reduce quantization error"; saliency follows activation magnitude, not weight magnitude. — [AWQ paper](https://arxiv.org/html/2306.00978)

### Inferences
- A minimal rule set that captures most of the benefit for a custom quantizer: (1) float for 1-D tensors; (2) output head at 6 or 8 bits; (3) `attn_v` and `ffn_down` one step above the base type in the first/last eighth of layers; (4) everything else at the base type. This is essentially Q4_K_M.
- On sub-2B models with tied embeddings, the embedding/head matrix is a large fraction of all parameters (vocab x d_model), so its precision dominates file size; Q6_K vs Q8_0 there is a meaningful size lever and should be measured rather than assumed.
- Per-tensor sensitivity can be measured directly in the engine: quantize one tensor group at a time and record KLD against the fp32 logits; this is cheap and is effectively what the "dynamic" quant producers do.

### Gaps
- No published per-tensor ablation table (KLD when only tensor X is quantized) was retrieved; the ranking above is inferred from llama.cpp's rules, which were tuned empirically by ikawrakow.
- Unsloth's exact layer-selection method is not public in the pages found.
- No data on whether embeddings of small models tolerate 4-bit as well as large models' embeddings do.

## 7. Which simple schemes give most of the benefit for least code, and what is the gap to the best schemes?

### Takeaway
Per-block symmetric 4-bit with one fp16 scale per 32 weights (Q4_0, 4.5 bpw) is about 20 lines and loses about 4% perplexity on a 7B model; a Q4_K-style scheme at the same 4.5 bpw base cuts that to about 1 to 2%, and adding the imatrix gets under 1%. Q8_0 (8.5 bpw) is trivially lossless. Most of the gap between naive and best comes from three cheap things: searching the scale instead of using max-abs, weighting errors by activation statistics, and giving a few sensitive tensors more bits.

### Cited Findings
- Q4_0 algorithm in full: `d = signed_max/-8`, `q = min(15, (int8)(x/d + 8.5))`, dequant `(q-8)*d`, 18 bytes per 32 weights. — [quants.c], [common.h]
- Q8_0: `d = amax/127`, `q = round(x/d)`, 34 bytes per 32 weights. — [quants.c], [common.h]
- Q4_0 vs K-quants on LLaMA-1 7B (no imatrix): Q4_0 +0.2499 PPL (+4.2% on 5.9066) vs Q4_K_S +0.1149 (+1.9%) vs Q4_K_M +0.0535 (+0.9%). — [tonisagrista.com](https://tonisagrista.com/blog/2026/quantization/) (republishing [PR1684]-era numbers)
- Adding imatrix to K-quants on Mistral-7B: Q4_K_S 1.48% -> 0.89% PPL excess; Q4_K_M 1.08% -> 0.75%. — [PR4930]
- At equal 4.5 bpw base size, non-linear levels help: IQ4_NL (4.56 bpw file) KLD median 0.0085 vs Q4_K_S (4.57 bpw) 0.0083; IQ4_XS reaches 0.0088 at only 4.32 bpw. — [Artefact2]
- Quantization-error view: IQ4_K has 2.7x lower error than Q4_0 and 40% lower than Q4_K_S at about 4.5 bpw (LLaMA-3.1-70B). — [ik_llama.cpp discussion #8](https://github.com/ikawrakow/ik_llama.cpp/discussions/8) (search snippet)
- Round-to-nearest with group-128 scale+zero-point at 4 bits is already close on larger models: Llama-2 7B RTN 5.73 vs AWQ 5.60 vs FP16 5.47; 13B 4.98 vs 4.97 vs 4.88. At 3 bits RTN degrades faster: 6.66 vs AWQ 6.24. — [AWQ paper](https://arxiv.org/html/2306.00978)
- The scale search itself is small: 18 candidate scales per block, each a weighted least-squares closed form (`scale = sumlx/suml2`). — [quants.c]
- Speed is not a reason to avoid 4-bit blocks: on CPU, Q4_0 ran 10.44 t/s vs Q8_0 5.74 and f16 3.06 (Mistral-7B, memory-bandwidth bound), and K/IQ 4-bit types were within about 10% of Q4_0. — [Artefact2]
- Mixed precision is exposed as plain per-tensor type choice (`--tensor-type`, `--output-tensor-type`), no format change needed. — [qREADME]

### Inferences
- Suggested build order for the Rust quantizer, each step independently shippable (my recommendation from the numbers above):
  1. Q8_0: lossless in practice, validates the loader and kernels.
  2. Q4_0 layout with a searched scale (try ~18 scales around max-abs, pick min weighted error with weight `|x|`-based) instead of pure max-abs. Same decoder, same 4.5 bpw, better quality than stock Q4_0.
  3. Per-tensor mix: output head and embeddings at Q8_0, rest 4-bit.
  4. Diagonal imatrix (sum of squared input activations per column) as error weights. Still the same decoder.
  5. Only then Q4_K/Q6_K super-blocks (type-1 with 6-bit scales/mins) or the IQ4_NL level table, mainly if GGUF interoperability is wanted.
- Expected ladder on a 7B-class model, combining the sources: stock Q4_0 about +4% PPL; Q4_K_S about +1.5 to 2%; Q4_K_M about +1%; Q4_K_M with imatrix about +0.75%; Q5_K_M about +0.3%; Q6_K about +0.15%. So the simplest scheme is about 3 percentage points of perplexity behind the best 4-bit scheme, and steps 2 to 4 above should recover most of that without a new format.
- Writing a custom non-GGUF format is defensible: block quantization with a searched scale and optional min is all that matters for quality at 4 bits and above; GGUF's bit-packing complexity (12-byte 6-bit scale packing, split high bits) only buys about 0.25 to 0.5 bpw of metadata overhead.
- Below 4 bits the simple schemes stop working: uniform 3-bit costs +14% PPL at 7B even with AWQ, and 2-bit needs codebooks. If the RAM budget forces under 4 bpw, use a smaller model at 4 to 5 bpw before reaching for IQ-style formats.

### Gaps
- No direct measurement of "Q4_0 with searched scale plus imatrix" vs Q4_K_M was found (legacy-quant imatrix results are in PR #4969, not read); the step-2-to-4 recovery estimate is an inference.
- No measured numbers for any of these simple schemes on 1B to 3B models.
- Per-row or per-channel (rather than per-32-block) scale schemes, as used by MLX/bitsandbytes-style quantizers, were not researched.
