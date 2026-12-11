//! Llama-style decoder: weights in f32 or quantized blocks, one token per
//! step, with a key/value cache so each new token costs one pass.

use crate::pool::{self, Pool};
use crate::quant::{self, dequantize_row, Bits, IntInput, Kernel, BLOCK};
use crate::weights::{Dtype, Result, Weights};
use serde::Deserialize;
use std::io::Write;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

/// Architectures the engine knows. Adding one makes the compiler point at
/// every `match` that must handle it.
#[derive(Clone, Copy, Debug)]
pub enum Arch {
    Llama,
    /// Image-text models such as SmolVLM: a Llama-style decoder stored
    /// beside a vision encoder (see `vision.rs`), with its own output head.
    Idefics3,
    /// Qwen3, dense or mixture-of-experts: head size set on its own, a norm
    /// on queries and keys, and layers whose feed-forward is a set of experts.
    Qwen3,
    /// Phi-3 and Phi-4-mini: queries, keys and values come from one matrix,
    /// as do the two inner halves of the feed-forward block.
    Phi3,
    /// Gemma 3 text: norms after attention and feed-forward as well as
    /// before, some layers that see only recent positions, and its own
    /// scaling of embeddings and attention.
    Gemma3,
    /// Qwen2 and Qwen2.5 (and the DeepSeek-R1 distills built on them): Llama
    /// with biases on the query, key and value projections, and optionally
    /// a window on the later layers.
    Qwen2,
    /// Mistral: Llama with, optionally, a window on every layer.
    Mistral,
    /// SmolLM3: Llama with some layers that leave queries and keys unrotated.
    SmolLM3,
}

/// Which weight file of a model folder to run.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Variant {
    F32,
    Q(Bits),
    /// Some matrices at 8 bits, the rest at 4, chosen by the quantizer.
    Mix,
}

impl Variant {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "f32" => Ok(Variant::F32),
            "q8" => Ok(Variant::Q(Bits::Q8)),
            "q4" => Ok(Variant::Q(Bits::Q4)),
            "q3" => Ok(Variant::Q(Bits::Q3)),
            "q2" => Ok(Variant::Q(Bits::Q2)),
            "mix" => Ok(Variant::Mix),
            _ => Err(format!("unknown weights {s}; use f32, q8, q4, q3, q2 or mix")),
        }
    }

    pub fn file(self) -> &'static str {
        match self {
            Variant::F32 => "model.safetensors",
            Variant::Q(Bits::Q8) => "model.q8.safetensors",
            Variant::Q(Bits::Q4) => "model.q4.safetensors",
            Variant::Q(Bits::Q3) => "model.q3.safetensors",
            Variant::Q(Bits::Q2) => "model.q2.safetensors",
            Variant::Mix => "model.mix.safetensors",
        }
    }

    /// Short name, as used on the command line and in reference file names.
    pub fn name(self) -> &'static str {
        match self {
            Variant::F32 => "f32",
            Variant::Q(Bits::Q8) => "q8",
            Variant::Q(Bits::Q4) => "q4",
            Variant::Q(Bits::Q3) => "q3",
            Variant::Q(Bits::Q2) => "q2",
            Variant::Mix => "mix",
        }
    }
}

#[derive(Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    #[serde(default)]
    rope_theta: Option<f32>,
    /// Newer configs nest the rotation base here.
    #[serde(default)]
    rope_parameters: serde_json::Value,
    #[serde(default)]
    pub eos_token_id: serde_json::Value,
    /// Width of one attention head, when it is not hidden / heads.
    #[serde(default)]
    head_dim: Option<usize>,
    /// Mixture-of-experts settings; zero experts means a dense model.
    #[serde(default, alias = "num_local_experts")]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    norm_topk_prob: bool,
    #[serde(default)]
    decoder_sparse_step: usize,
    #[serde(default)]
    mlp_only_layers: Vec<usize>,
    /// How many of the latest positions a windowed layer attends over.
    #[serde(default)]
    sliding_window: Option<usize>,
    /// Gemma: attention scores are divided by the root of this, not of the head size.
    #[serde(default)]
    query_pre_attn_scalar: Option<f32>,
    /// Gemma: logits are squashed into this range with tanh.
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Width of the cached keys and values of one position.
    pub fn kv_dim(&self) -> usize {
        self.head_dim() * self.num_key_value_heads
    }

    fn rope_theta(&self) -> f32 {
        self.rope_theta.or(self.rope_parameters["rope_theta"].as_f64().map(|t| t as f32)).unwrap_or(10000.0)
    }

    /// Whether layer `i`'s feed-forward is a set of routed experts.
    fn is_expert_layer(&self, i: usize) -> bool {
        self.num_experts > 0 && !self.mlp_only_layers.contains(&i) && (i + 1) % self.decoder_sparse_step.max(1) == 0
    }
}

/// A weight matrix `[n_out, n_in]`. Quantized ones are byte ranges of the
/// memory-mapped file, used in place with no f32 copy.
pub(crate) enum Mat {
    F32(Vec<f32>),
    Q {
        bits: Bits,
        q: Range<usize>,
        s: Range<usize>,
        /// Factor per input column from calibration; inputs are multiplied
        /// by it before the product. See `quant::quantize_matrix`.
        col: Option<Vec<f32>>,
        /// Rotation block (see `quant::rotate_row`), or 0 when not rotated.
        rot: usize,
    },
}

/// Working space for one matrix product.
#[derive(Default)]
pub struct Scratch {
    int: IntInput,
    col: Vec<f32>,
}

impl Mat {
    /// Find a matrix in a weight file, in whatever precision it was stored.
    /// Each quantized matrix says its own precision through the type of its
    /// integers; the quantizer leaves a matrix in f32 when its rows are not a
    /// multiple of 32.
    pub(crate) fn load(w: &Weights, name: &str, n_out: usize, n_in: usize) -> Result<Mat> {
        let qname = format!("{name}.q");
        let dtype = w.dtype(&qname);
        if dtype.is_some() && n_in % BLOCK != 0 {
            return Err(format!("{qname}: {n_in} columns do not fit {BLOCK}-weight blocks"));
        }
        let bits = match dtype {
            Some(Dtype::I8) => Bits::Q8,
            // Unsigned formats are distinguished by the packed row length.
            Some(Dtype::U8) if n_in >= 4 && w.span(&qname, Dtype::U8, &[n_out, Bits::Q2.row_bytes(n_in)]).is_ok() => Bits::Q2,
            Some(Dtype::U8) if n_in >= BLOCK && w.span(&qname, Dtype::U8, &[n_out, Bits::Q3.row_bytes(n_in)]).is_ok() => Bits::Q3,
            Some(Dtype::U8) => Bits::Q4,
            Some(other) => return Err(format!("{name}.q: unexpected dtype {other:?}")),
            None => return Ok(Mat::F32(w.f32(name, &[n_out, n_in])?)),
        };
        Ok(Mat::Q {
            bits,
            q: w.span(&qname, if bits == Bits::Q8 { Dtype::I8 } else { Dtype::U8 }, &[n_out, bits.row_bytes(n_in)])?,
            // A 4-bit file from before blocks had a zero point has BF16 here
            // and is refused: its integers mean something else.
            s: w.span(&format!("{name}.s"), if bits == Bits::Q8 { Dtype::BF16 } else { Dtype::U16 }, &[n_out, n_in / BLOCK])
                .map_err(|e| if bits == Bits::Q4 { format!("{e} (4-bit files from an older dino must be made again with dino quantize)") } else { e })?,
            col: if w.has(&format!("{name}.c")) { Some(w.f32(&format!("{name}.c"), &[n_in])?) } else { None },
            rot: if w.has(&format!("{name}.r")) {
                let b = w.f32(&format!("{name}.r"), &[1])?[0] as usize;
                if b == 0 || n_in % b != 0 || !b.is_power_of_two() {
                    return Err(format!("{name}.r: rotation block {b} does not fit rows of {n_in}"));
                }
                b
            } else {
                0
            },
        })
    }

    pub(crate) fn is_quantized(&self) -> bool {
        matches!(self, Mat::Q { .. })
    }

    /// Whether the batched integer kernels can take this matrix as stored.
    pub(crate) fn integer_kernels(&self) -> bool {
        matches!(self, Mat::Q { bits: Bits::Q4 | Bits::Q8, rot: 0, .. })
    }

    /// Cut the matrix into consecutive runs of rows, one matrix per entry of
    /// `rows`. Phi stores several projections of the same input stacked in
    /// one tensor; rows are stored one after another in every precision, so
    /// each part is used exactly as a tensor of its own would be.
    fn split_rows(self, n_in: usize, rows: &[usize]) -> Vec<Mat> {
        let mut start = 0;
        rows.iter()
            .map(|&n| {
                let part = start..start + n;
                start += n;
                match &self {
                    Mat::F32(w) => Mat::F32(w[part.start * n_in..part.end * n_in].to_vec()),
                    Mat::Q { bits, q, s, col, rot } => {
                        let (qr, sr) = (bits.row_bytes(n_in), n_in / BLOCK * 2);
                        Mat::Q { bits: *bits, q: q.start + part.start * qr..q.start + part.end * qr, s: s.start + part.start * sr..s.start + part.end * sr, col: col.clone(), rot: *rot }
                    }
                }
            })
            .collect()
    }

    /// Where this matrix lies in the weight file; `None` when it was loaded
    /// into memory as f32.
    fn span(&self) -> Option<Range<usize>> {
        match self {
            Mat::F32(_) => None,
            Mat::Q { q, s, .. } => Some(q.start.min(s.start)..q.end.max(s.end)),
        }
    }

    /// Bytes of weights read by one product with this matrix.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Mat::F32(w) => w.len() * 4,
            Mat::Q { q, s, .. } => q.len() + s.len(),
        }
    }

    /// Row `id` of the matrix as f32, `[n_in]`. `data` is the weight file.
    pub(crate) fn row_f32(&self, data: &[u8], id: usize, out: &mut [f32]) {
        let n_in = out.len();
        match self {
            Mat::F32(w) => out.copy_from_slice(&w[id * n_in..(id + 1) * n_in]),
            Mat::Q { bits, q, s, col, rot } => {
                let (qr, sr) = (bits.row_bytes(n_in), n_in / BLOCK * 2);
                dequantize_row(&data[q.start + id * qr..][..qr], &data[s.start + id * sr..][..sr], *bits, out);
                if let Some(col) = col {
                    out.iter_mut().zip(col).for_each(|(o, c)| *o *= c);
                }
                if *rot > 0 {
                    crate::quant::unrotate_row(out, *rot);
                }
            }
        }
    }

    /// The matrix as the device module takes it; `data` is the weight file.
    pub(crate) fn view<'a>(&'a self, data: &'a [u8]) -> crate::device::Weights<'a> {
        match self {
            Mat::F32(w) => crate::device::Weights::F32(w),
            Mat::Q { bits, q, s, col, rot } => crate::device::Weights::Quant { bits: *bits, q: &data[q.clone()], s: &data[s.clone()], col: col.as_deref(), rot: *rot },
        }
    }

    /// Rows `o0..o0 + rows` as f32 into a panel for `gemm::matmul`:
    /// `panel[k * PANEL + r]` is weight `k` of row `o0 + r`.
    pub(crate) fn pack(&self, data: &[u8], n_in: usize, o0: usize, rows: usize, panel: &mut [f32]) {
        use crate::gemm::PANEL;
        let mut row = vec![0f32; n_in];
        for r in 0..rows {
            self.row_f32(data, o0 + r, &mut row);
            for (k, v) in row.iter().enumerate() {
                panel[k * PANEL + r] = *v;
            }
        }
    }

    /// Get ready to multiply by `x`, and return a function giving the product's
    /// value for any output row. Applies calibration's column factors, and with
    /// `fast` rounds the input once for the integer kernels.
    pub(crate) fn times<'a>(&'a self, data: &'a [u8], x: &'a [f32], kernel: Kernel, scratch: &'a mut Scratch) -> impl Fn(usize) -> f32 + Sync + 'a {
        let n_in = x.len();
        let Scratch { int, col: scaled } = scratch;
        let x: &'a [f32] = match self {
            Mat::Q { col: Some(col), .. } => {
                scaled.clear();
                scaled.extend(x.iter().zip(col).map(|(v, c)| v * c));
                let scaled: &'a Vec<f32> = scaled;
                scaled
            }
            // The rotation is orthonormal: a stored row against the rotated
            // input equals the real row against the input.
            Mat::Q { rot, .. } if *rot > 0 => {
                scaled.clear();
                scaled.extend_from_slice(x);
                quant::rotate_row(scaled, *rot);
                let scaled: &'a Vec<f32> = scaled;
                scaled
            }
            _ => x,
        };
        let fast = kernel != Kernel::Exact && matches!(self, Mat::Q { bits: Bits::Q4 | Bits::Q8, .. });
        if fast {
            int.set(x, kernel == Kernel::Fast8);
        }
        let int: &'a IntInput = int;
        move |o: usize| match self {
            Mat::F32(w) => dot(&w[o * n_in..][..n_in], x),
            Mat::Q { bits, q, s, .. } => {
                let (qr, sr) = (bits.row_bytes(n_in), n_in / BLOCK * 2);
                let (q, s) = (&data[q.start + o * qr..][..qr], &data[s.start + o * sr..][..sr]);
                if fast { quant::dot_int(*bits, q, s, int) } else { quant::dot(*bits, q, s, x) }
            }
        }
    }
}

/// A gated feed-forward block: `down(act(gate(x)) * up(x))`, with SiLU as the
/// activation everywhere but Gemma.
struct Ffn {
    gate: Mat,
    up: Mat,
    down: Mat,
}

impl Ffn {
    fn load(w: &Weights, prefix: &str, hidden: usize, inner: usize) -> Result<Self> {
        Ok(Self {
            gate: Mat::load(w, &format!("{prefix}gate_proj.weight"), inner, hidden)?,
            up: Mat::load(w, &format!("{prefix}up_proj.weight"), inner, hidden)?,
            down: Mat::load(w, &format!("{prefix}down_proj.weight"), hidden, inner)?,
        })
    }

    fn bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }

    /// The stretch of the weight file holding this block. The quantizer
    /// writes tensors in name order, which puts one expert's three matrices
    /// next to each other, so this is one read.
    fn span(&self) -> Option<Range<usize>> {
        let (g, u, d) = (self.gate.span()?, self.up.span()?, self.down.span()?);
        Some(g.start.min(u.start).min(d.start)..g.end.max(u.end).max(d.end))
    }
}

/// The feed-forward half of a layer.
enum Mlp {
    Dense(Ffn),
    /// Mixture of experts: a router scores every expert for the token, the
    /// best few run, and their outputs are mixed by the router's weights.
    /// Only the chosen experts' weights are read, so cost follows the active
    /// size while the file holds them all.
    Experts { router: Mat, experts: Vec<Ffn> },
}

struct Layer {
    norm1: Vec<f32>,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    /// Qwen2's biases on the query, key and value projections, added to each
    /// product. Always f32: the quantizer only touches matrices.
    qkv_bias: Option<[Vec<f32>; 3]>,
    /// Norms applied to each head of the query and key, when the model has them.
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    norm2: Vec<f32>,
    mlp: Mlp,
    /// Gemma's norms on what attention and the feed-forward block produce,
    /// applied before each is added back.
    post_attn: Option<Vec<f32>>,
    post_mlp: Option<Vec<f32>>,
    /// How many of the latest positions this layer attends over, itself
    /// included; `usize::MAX` for all of them.
    window: usize,
    /// Which entry of the model's `inv_freq` rotates this layer's heads.
    rope: usize,
}

pub struct Model {
    pub cfg: Config,
    w: Weights,
    embed: Mat,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    /// Output head. `None` means it is tied to the token embedding.
    head: Option<Mat>,
    /// Start of this decoder's tensor names in the weight file.
    pub prefix: &'static str,
    /// Rotation speed of each rotated pair of a head. One set for most
    /// models; Gemma has a second, used by its windowed layers. A set
    /// shorter than `head_dim / 2` leaves the end of each head unrotated.
    inv_freq: Vec<Vec<f32>>,
    /// Factor on the rotation's cosines and sines; 1 unless the config
    /// stretches positions for long context.
    rope_scale: f32,
    /// Positions the rotation settings are valid for.
    max_positions: usize,
    /// Factor on attention scores before the softmax.
    attn_scale: f32,
    /// Factor on every embedding row.
    embed_scale: f32,
    /// The feed-forward activation is GELU (tanh form) instead of SiLU.
    gelu: bool,
    /// Logits are squashed into plus or minus this with tanh.
    softcap: Option<f32>,
    /// Phi's fused projections; only their names matter after loading.
    fused: bool,
    pool: Pool,
    /// Matrices with fewer weights than this run on one thread.
    pub(crate) par_min: usize,
    /// Which arithmetic products with quantized weights use: 0 exact, 1
    /// fast, 2 fast with 8-bit inputs. See `set_kernel`.
    kernel: AtomicU8,
    /// `dino tune` measured 8-bit inputs as within the drift budget and
    /// quicker for these weights on this device.
    tuned_fast8: bool,
    /// New sessions keep their cache at 8 bits. See `set_small_cache`.
    small_cache: AtomicBool,
    /// Ask the system for experts ahead of use. See `set_expert_streaming`.
    streaming: AtomicBool,
    /// Experts guessed one layer ahead, and how many of those were then used.
    guesses: AtomicUsize,
    hits: AtomicUsize,
    /// Read prompts with f32 matrix products on the stored weights: Apple's
    /// Accelerate library there, `gemm` elsewhere. See `set_accelerate`.
    accelerate: AtomicBool,
    /// Prompt tokens taken through a layer together. See `set_prompt_chunk`.
    prompt_chunk: AtomicUsize,
    /// Whether a token step can run whole on a GPU: dense layers, attention
    /// over every position, one set of rotation speeds, plain RMS norms.
    #[cfg_attr(not(any(target_os = "linux", target_os = "windows", target_os = "macos")), allow(dead_code))]
    gpu_step: bool,
    /// Norms and biases on the GPU, made at the first GPU step.
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    gpu: std::sync::OnceLock<std::result::Result<GpuConstants, String>>,
}

/// Small per-layer vectors a GPU step needs, kept there.
#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
struct GpuConstants {
    layers: Vec<GpuLayer>,
    norm: crate::device::Buf,
}

#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
struct GpuLayer {
    norm1: crate::device::Buf,
    norm2: crate::device::Buf,
    q_norm: Option<crate::device::Buf>,
    k_norm: Option<crate::device::Buf>,
    bias: Option<[crate::device::Buf; 3]>,
}

const KV_MAGIC: &[u8; 8] = b"DINOKV01";

/// File in a model folder holding settings measured by `dino tune`.
pub const TUNE_FILE: &str = "tune.json";

/// Weights' worth of rows a thread takes at a time from a matrix product.
const GRAB_WEIGHTS: usize = 1 << 15;

/// Output of a matrix product, shared so threads can each write their own rows.
struct SharedOut(*mut f32);
// SAFETY: threads write disjoint elements; see the use in `matvec`.
unsafe impl Sync for SharedOut {}

impl SharedOut {
    /// SAFETY: `i` must be inside the slice and written by no other thread.
    unsafe fn write(&self, i: usize, value: f32) {
        unsafe { *self.0.add(i) = value };
    }
}

/// Prompt tokens taken through a layer together by default. Large enough
/// that a weight row is reused many times once read, small enough that the
/// tokens' inputs stay in the CPU cache while it is.
const PROMPT_CHUNK: usize = 32;

#[cfg(target_vendor = "apple")]
use crate::gemm::sgemm;

/// Attention for a chunk of `n` prompt tokens through Accelerate: for each
/// head, every query against every cached key in one product, then the
/// weights against the values in another. `keys` and `values` are the
/// caches, one row of `kvd` per position, the chunk's own included; `q` is
/// `[n, qd]`; `att` receives `[n, qd]`. Token `t` sits at position `p0 + t`
/// and sees at most `window` positions up to itself.
#[cfg(target_vendor = "apple")]
#[allow(clippy::too_many_arguments)]
fn attention_accelerate(pool: &Pool, keys: &[f32], values: &[f32], q: &[f32], att: &mut [f32], p0: usize, hd: usize, kvd: usize, qd: usize, group: usize, window: usize, scale: f32) {
    let n = q.len() / qd;
    // Positions any token of the chunk can see: `lo` up to the chunk's end.
    let lo = (p0 + 1).saturating_sub(window);
    let ctx = p0 + n - lo;
    assert!(keys.len() >= (p0 + n) * kvd && values.len() >= (p0 + n) * kvd && att.len() == n * qd);
    let (mut kh, mut vh) = (vec![0f32; ctx * hd], vec![0f32; ctx * hd]);
    let (mut qh, mut oh, mut scores) = (vec![0f32; n * hd], vec![0f32; n * hd], vec![0f32; n * ctx]);
    for kv_head in 0..kvd / hd {
        // One head's keys and values, gathered side by side.
        for j in 0..ctx {
            let at = (lo + j) * kvd + kv_head * hd;
            kh[j * hd..][..hd].copy_from_slice(&keys[at..at + hd]);
            vh[j * hd..][..hd].copy_from_slice(&values[at..at + hd]);
        }
        for head in kv_head * group..(kv_head + 1) * group {
            for t in 0..n {
                qh[t * hd..][..hd].copy_from_slice(&q[t * qd + head * hd..][..hd]);
            }
            // SAFETY: qh is n by hd, kh is ctx by hd, scores is n by ctx.
            unsafe { sgemm(true, n, ctx, hd, scale, qh.as_ptr(), kh.as_ptr(), hd, scores.as_mut_ptr(), ctx) };
            pool.for_each_row(&mut scores, ctx, &|t, row| {
                let last = p0 + t - lo;
                let first = (p0 + t + 1).saturating_sub(window) - lo;
                softmax(&mut row[first..=last]);
                // What this token may not see carries no weight.
                row[..first].fill(0.0);
                row[last + 1..].fill(0.0);
            });
            // SAFETY: scores is n by ctx, vh is ctx by hd, oh is n by hd.
            unsafe { sgemm(false, n, hd, ctx, 1.0, scores.as_ptr(), vh.as_ptr(), hd, oh.as_mut_ptr(), hd) };
            for t in 0..n {
                att[t * qd + head * hd..][..hd].copy_from_slice(&oh[t * hd..][..hd]);
            }
        }
    }
}

/// Fewest inputs worth an f32 product together; below this, turning the
/// weights back into f32 costs more than the faster product saves.
const ACCELERATE_MIN_INPUTS: usize = 8;

/// Prompt tokens taken through a layer together when Accelerate is on.
const ACCELERATE_CHUNK: usize = 256;

/// Bytes of f32 weights prepared at a time for Accelerate.
#[cfg(target_vendor = "apple")]
const ACCELERATE_BAND_BYTES: usize = 32 << 20;

#[cfg(target_vendor = "apple")]
thread_local! {
    static ACCELERATE_ROWS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Working space for a product of one matrix with several inputs.
#[derive(Default)]
struct BatchScratch {
    col: Vec<f32>,
    ints: Vec<IntInput>,
}

/// Bytes of weight rows handled together in a batched product: a quarter of
/// a typical 128 KB first-level cache, leaving room for one input beside them.
const ROW_GROUP_BYTES: usize = 32 << 10;

/// Attention over fewer values than this (heads x positions x head size)
/// stays on one thread.
const ATTENTION_PAR_MIN: usize = 1 << 15;

thread_local! {
    /// Attention scores over the cache, per thread.
    static ATTENTION_SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// A group of weight rows unpacked to a byte per weight, per thread.
    static UNPACKED_ROWS: std::cell::RefCell<Vec<i8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Most experts one token can be sent to.
const MAX_EXPERTS_PER_TOKEN: usize = 32;

/// Smallest matrix (weights) worth sending to a GPU for one token: below
/// this the trip there and back costs more than the CPU takes.
const GPU_MATVEC_MIN: usize = 1 << 20;

/// Matrices smaller than this many weights are not worth splitting across threads.
const PAR_MIN: usize = 1 << 17;

impl Model {
    /// Size of the weight file this model reads, in bytes.
    pub fn file_bytes(&self) -> usize {
        self.w.len()
    }

    pub fn load(dir: &Path, variant: Variant) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let raw: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        // Where the decoder's settings and tensors live differs by family.
        let model_type = raw["model_type"].as_str().unwrap_or_default();
        let (arch, mut settings, mut prefix) = match model_type {
            "llama" => (Arch::Llama, raw.clone(), "model."),
            "idefics3" => (Arch::Idefics3, raw["text_config"].clone(), "model.text_model."),
            "qwen3" | "qwen3_moe" => (Arch::Qwen3, raw.clone(), "model."),
            // Qwen3-VL's text tower is Qwen3. Its rotary positions have three
            // axes (time, height, width); for text all three are the token's
            // index, and the interleaved rotation is then exactly Qwen3's.
            // Pictures are not read, so only text prompts are right. Krea 2
            // uses this as its text encoder.
            "qwen3_vl" => (Arch::Qwen3, raw["text_config"].clone(), "model.language_model."),
            "phi3" => (Arch::Phi3, raw.clone(), "model."),
            "gemma3_text" => (Arch::Gemma3, raw.clone(), "model."),
            "qwen2" => (Arch::Qwen2, raw.clone(), "model."),
            "mistral" => (Arch::Mistral, raw.clone(), "model."),
            "smollm3" => (Arch::SmolLM3, raw.clone(), "model."),
            other => return Err(format!("unsupported model_type {other:?}")),
        };
        if model_type == "qwen3_vl" && settings["rope_theta"].is_null() && settings["rope_parameters"]["rope_theta"].is_null() {
            settings["rope_theta"] = 500000.0.into(); // the reference's default for this family
        }
        // Phi configs may leave this out, meaning one key/value head per head.
        if matches!(arch, Arch::Phi3) && settings["num_key_value_heads"].is_null() {
            settings["num_key_value_heads"] = settings["num_attention_heads"].clone();
        }
        let cfg: Config = serde_json::from_value(settings.clone()).map_err(|e| format!("{}: {e}", path.display()))?;
        let (d, m, vocab) = (cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size);
        let (heads, kv_heads) = (cfg.num_attention_heads, cfg.num_key_value_heads);
        if d == 0 || m == 0 || vocab == 0 || heads == 0 || kv_heads == 0 {
            return Err("config has a zero size".into());
        }
        let hd = cfg.head_dim();
        if hd == 0 || hd % 2 != 0 || heads % kv_heads != 0 {
            return Err(format!("config head layout is invalid: hidden {d}, heads {heads}, kv heads {kv_heads}, head size {hd}"));
        }
        let (experts, top_k, inner) = (cfg.num_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size);
        if experts > 0 && (top_k == 0 || top_k > experts.min(MAX_EXPERTS_PER_TOKEN) || inner == 0) {
            return Err(format!("config expert layout is invalid: {experts} experts, {top_k} per token, inner size {inner}"));
        }
        let (qd, kvd) = (hd * heads, cfg.kv_dim());

        // What the family changes around the shared decoder. Anything a
        // config asks for that is not computed here is refused by name:
        // loading it anyway would give plausible, wrong text.
        let unsupported = |key: &str, value: &serde_json::Value| format!("{}: {key} = {value} is not supported", path.display());
        let speeds = |theta: f32, factors: &[f32]| -> Vec<f32> {
            let n = factors.len() as f32;
            factors.iter().enumerate().map(|(i, f)| 1.0 / (f * theta.powf(i as f32 / n))).collect()
        };
        let mut inv_freq = vec![speeds(cfg.rope_theta(), &vec![1.0; hd / 2])];
        let (mut rope_scale, mut max_positions) = (1.0, usize::MAX);
        let mut attn_scale = 1.0 / (hd as f32).sqrt();
        // Per layer: positions attended over, and which rotation speeds.
        let mut kinds = vec![(usize::MAX, 0); cfg.num_hidden_layers];
        // The decoder's own settings; for image-text models they are nested.
        let s = &settings;
        // What the Llama relatives share.
        if !matches!(arch, Arch::Phi3 | Arch::Gemma3) {
            if s["hidden_act"].as_str().is_some_and(|a| a != "silu") {
                return Err(unsupported("hidden_act", &s["hidden_act"]));
            }
            // Biases are read for Qwen2 only, which has no switch for them.
            for key in ["attention_bias", "mlp_bias"] {
                if s[key].as_bool() == Some(true) {
                    return Err(unsupported(key, &s[key]));
                }
            }
            // Older configs say `rope_scaling`, newer ones `rope_parameters`.
            let rp = if s["rope_parameters"].is_object() { &s["rope_parameters"] } else { &s["rope_scaling"] };
            let kind = if rp["rope_type"].is_null() { &rp["type"] } else { &rp["rope_type"] };
            match kind.as_str().unwrap_or("default") {
                "default" => {}
                // Llama 3.1 and 3.2: speeds whose full turn is longer than
                // the original context are divided by `factor`, the
                // quickest are kept, and those between are blended.
                // Checked for Llama only, so only allowed there.
                "llama3" if matches!(arch, Arch::Llama) => {
                    let number = |key: &str| rp[key].as_f64().ok_or_else(|| unsupported(&format!("rope_scaling.{key}"), &rp[key]));
                    let (factor, low, high) = (number("factor")?, number("low_freq_factor")?, number("high_freq_factor")?);
                    // The reference falls back to the model's full length.
                    let original = rp["original_max_position_embeddings"].as_f64().or(s["max_position_embeddings"].as_f64());
                    let original = original.ok_or_else(|| unsupported("rope_scaling.original_max_position_embeddings", &rp["original_max_position_embeddings"]))?;
                    if rp["partial_rotary_factor"].as_f64().is_some_and(|f| f != 1.0) {
                        return Err(unsupported("rope_scaling.partial_rotary_factor", &rp["partial_rotary_factor"]));
                    }
                    let theta = cfg.rope_theta() as f64;
                    let factors: Vec<f32> = (0..hd / 2)
                        .map(|i| {
                            let turn = 2.0 * std::f64::consts::PI * theta.powf(2.0 * i as f64 / hd as f64);
                            let blend = (original / turn - low) / (high - low);
                            let divide_by = if turn > original / low {
                                factor
                            } else if turn < original / high {
                                1.0
                            } else {
                                1.0 / ((1.0 - blend) / factor + blend)
                            };
                            divide_by as f32
                        })
                        .collect();
                    inv_freq = vec![speeds(cfg.rope_theta(), &factors)];
                }
                _ => return Err(unsupported("rope_scaling.rope_type", kind)),
            }
        }
        // The window a config names, if any. Absent and null differ: the
        // reference fills in a length for the first in some families.
        let window = |absent: Option<usize>| -> Result<Option<usize>> {
            match s.get("sliding_window") {
                None => Ok(absent),
                Some(serde_json::Value::Null) => Ok(None),
                Some(w) => w.as_u64().filter(|w| *w > 0).map(|w| Some(w as usize)).ok_or_else(|| unsupported("sliding_window", w)),
            }
        };
        let windowed = s["use_sliding_window"].as_bool() == Some(true);
        // ponytail: Qwen3 and SmolLM3 can window layers as Qwen2 does, but no
        // released checkpoint does and it is not checked against the
        // reference, so it is refused. To lift: fixtures with the window
        // on, then share Qwen2's lines below.
        let no_windows = || -> Result<()> {
            if windowed {
                return Err(unsupported("use_sliding_window", &s["use_sliding_window"]));
            }
            match s["layer_types"].as_array().is_none_or(|types| types.iter().all(|t| t == "full_attention")) {
                true => Ok(()),
                false => Err(unsupported("layer_types", &s["layer_types"])),
            }
        };
        match arch {
            // The reference has no window in these.
            Arch::Llama | Arch::Idefics3 => {}
            Arch::Qwen3 => no_windows()?,
            // transformers 5 applies Mistral's window in every layer, and
            // takes 4096 when the config does not say.
            Arch::Mistral => kinds.fill((window(Some(4096))?.unwrap_or(usize::MAX), 0)),
            // Layers from `max_window_layers` on are windowed, or the ones
            // listed, and only when the config switches the window on.
            Arch::Qwen2 => {
                let window = if windowed { window(Some(4096))? } else { None };
                let from = s["max_window_layers"].as_u64().unwrap_or(28) as usize;
                for (i, kind) in kinds.iter_mut().enumerate() {
                    let listed = &s["layer_types"][i];
                    kind.0 = match listed.as_str().unwrap_or(if window.is_some() && i >= from { "sliding_attention" } else { "full_attention" }) {
                        "full_attention" => usize::MAX,
                        "sliding_attention" => window.ok_or_else(|| unsupported("layer_types", listed))?,
                        _ => return Err(unsupported("layer_types", listed)),
                    };
                }
            }
            // Layers marked 0 in `no_rope_layers`, or else every
            // `no_rope_layer_interval`-th, do not rotate. They use a second
            // set of speeds, all zero: every angle is then zero, and a
            // rotation by zero leaves each value as it is.
            Arch::SmolLM3 => {
                no_windows()?;
                let interval = s["no_rope_layer_interval"].as_u64().unwrap_or(4) as usize;
                let listed = &s["no_rope_layers"];
                if interval == 0 && listed.is_null() {
                    return Err(unsupported("no_rope_layer_interval", &s["no_rope_layer_interval"]));
                }
                if !listed.is_null() && listed.as_array().is_none_or(|l| l.len() != kinds.len()) {
                    return Err(unsupported("no_rope_layers", listed));
                }
                for (i, kind) in kinds.iter_mut().enumerate() {
                    let rotates = match &listed[i] {
                        serde_json::Value::Null if listed.is_null() => (i + 1) % interval != 0,
                        flag => flag.as_i64().map(|f| f != 0).or(flag.as_bool()).ok_or_else(|| unsupported("no_rope_layers", listed))?,
                    };
                    kind.1 = usize::from(!rotates);
                }
                inv_freq.push(vec![0.0; hd / 2]);
            }
            Arch::Phi3 => {
                if raw["hidden_act"].as_str().is_some_and(|a| a != "silu") {
                    return Err(unsupported("hidden_act", &raw["hidden_act"]));
                }
                // transformers 5 applies this window in every layer, so the
                // reference does too. Real Phi windows are about as long as
                // the context the model was trained on.
                kinds.fill((cfg.sliding_window.unwrap_or(usize::MAX), 0));
                // Older configs say `rope_scaling` and `type`; newer ones
                // `rope_parameters` and `rope_type`.
                let rp = if raw["rope_parameters"].is_object() { &raw["rope_parameters"] } else { &raw["rope_scaling"] };
                let partial = rp["partial_rotary_factor"].as_f64().or(raw["partial_rotary_factor"].as_f64()).unwrap_or(1.0);
                // Only this many leading values of each head are rotated.
                let rotated = (hd as f64 * partial) as usize;
                if rotated == 0 || rotated % 2 != 0 || rotated > hd {
                    return Err(unsupported("partial_rotary_factor", &partial.into()));
                }
                let kind = if rp["rope_type"].is_null() { &rp["type"] } else { &rp["rope_type"] };
                match kind.as_str().unwrap_or("default") {
                    "default" => inv_freq = vec![speeds(cfg.rope_theta(), &vec![1.0; rotated / 2])],
                    // Long-context Phi: each speed is divided by a factor
                    // from the config, and rotations are scaled up a little.
                    "longrope" => {
                        let short: Vec<f32> = serde_json::from_value(rp["short_factor"].clone()).unwrap_or_default();
                        if short.len() != rotated / 2 {
                            return Err(unsupported("rope_scaling.short_factor", &rp["short_factor"]));
                        }
                        let original = if rp["original_max_position_embeddings"].is_null() { &raw["original_max_position_embeddings"] } else { &rp["original_max_position_embeddings"] };
                        let Some(original) = original.as_u64().filter(|o| *o > 1) else {
                            return Err(unsupported("original_max_position_embeddings", original));
                        };
                        let factor = rp["factor"].as_f64().unwrap_or(raw["max_position_embeddings"].as_f64().unwrap_or(original as f64) / original as f64);
                        let default = if factor <= 1.0 { 1.0 } else { (1.0 + factor.ln() / (original as f64).ln()).sqrt() };
                        rope_scale = rp["attention_factor"].as_f64().unwrap_or(default) as f32;
                        inv_freq = vec![speeds(cfg.rope_theta(), &short)];
                        // ponytail: past the original length the reference
                        // switches every position to `long_factor`, which
                        // would mean rebuilding the whole cache. Sessions
                        // stop at the original length instead (4096 tokens
                        // for Phi-4-mini). Lift by recomputing cached keys
                        // when a session crosses it.
                        max_positions = original as usize;
                    }
                    _ => return Err(unsupported("rope_scaling.type", kind)),
                }
            }
            Arch::Gemma3 => {
                for key in ["attn_logit_softcapping", "rope_scaling"] {
                    if !raw[key].is_null() {
                        return Err(unsupported(key, &raw[key]));
                    }
                }
                for key in ["use_bidirectional_attention", "attention_bias"] {
                    if raw[key].as_bool() == Some(true) {
                        return Err(unsupported(key, &raw[key]));
                    }
                }
                if raw["hidden_activation"].as_str().is_some_and(|a| a != "gelu_pytorch_tanh") {
                    return Err(unsupported("hidden_activation", &raw["hidden_activation"]));
                }
                // Two rotation bases: a slow one for layers that see every
                // position, a fast one for the windowed layers. Newer configs
                // nest them by layer type; older ones name them at the top.
                let rp = &raw["rope_parameters"];
                let mut theta = [1_000_000.0, 10_000.0];
                for (i, (layer_type, old_key)) in [("full_attention", "rope_theta"), ("sliding_attention", "rope_local_base_freq")].into_iter().enumerate() {
                    let kind = &rp[layer_type]["rope_type"];
                    if kind.as_str().is_some_and(|k| k != "default") {
                        return Err(unsupported(&format!("rope_parameters.{layer_type}.rope_type"), kind));
                    }
                    theta[i] = rp[layer_type]["rope_theta"].as_f64().or(raw[old_key].as_f64()).map_or(theta[i], |t| t as f32);
                }
                inv_freq = theta.iter().map(|&t| speeds(t, &vec![1.0; hd / 2])).collect();
                // Which layers are windowed: listed, or every layer but each
                // `sliding_window_pattern`-th in older configs.
                let pattern = raw["sliding_window_pattern"].as_u64().unwrap_or(6).max(1) as usize;
                for (i, kind) in kinds.iter_mut().enumerate() {
                    let listed = &raw["layer_types"][i];
                    *kind = match listed.as_str().unwrap_or(if (i + 1) % pattern != 0 { "sliding_attention" } else { "full_attention" }) {
                        "full_attention" => (usize::MAX, 0),
                        "sliding_attention" => (cfg.sliding_window.filter(|w| *w > 0).ok_or_else(|| unsupported("sliding_window", &raw["sliding_window"]))?, 1),
                        _ => return Err(unsupported("layer_types", listed)),
                    };
                }
                attn_scale = 1.0 / cfg.query_pre_attn_scalar.unwrap_or(256.0).sqrt();
            }
        }
        let gemma = matches!(arch, Arch::Gemma3);
        let fused = matches!(arch, Arch::Phi3);
        let embed_scale = if gemma { (d as f32).sqrt() } else { 1.0 };
        let softcap = cfg.final_logit_softcapping.filter(|_| gemma);

        let path = dir.join(variant.file());
        if !path.exists() && variant != Variant::F32 {
            return Err(format!("{} not found. Create it with: dino quantize <model_dir> {}", path.display(), variant.name()));
        }
        let w = Weights::open(&path)?;
        // A Qwen3-VL saved without its generation head has no leading `model.`.
        if model_type == "qwen3_vl" && !w.has(&format!("{prefix}embed_tokens.weight")) && !w.has(&format!("{prefix}embed_tokens.weight.q")) {
            prefix = "language_model.";
        }
        let mat = |name: &str, n_out: usize, n_in: usize| Mat::load(&w, name, n_out, n_in);
        // Gemma stores norm weights as their distance from one.
        let norm_weight = |name: &str, n: usize| -> Result<Vec<f32>> {
            let mut weight = w.f32(name, &[n])?;
            if gemma {
                weight.iter_mut().for_each(|v| *v += 1.0);
            }
            Ok(weight)
        };
        // One decoder layout serves every family: the differences are read
        // from the config above and from which tensors the file holds.
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let p = format!("{prefix}layers.{i}.");
                let head_norm = |name: &str| -> Result<Option<Vec<f32>>> {
                    let name = format!("{p}self_attn.{name}.weight");
                    if w.has(&name) { Ok(Some(norm_weight(&name, hd)?)) } else { Ok(None) }
                };
                let [q, k, v] = if fused {
                    // Rows are the queries, then the keys, then the values.
                    let parts = mat(&format!("{p}self_attn.qkv_proj.weight"), qd + 2 * kvd, d)?.split_rows(d, &[qd, kvd, kvd]);
                    <[Mat; 3]>::try_from(parts).map_err(|_| "split_rows returned the wrong count")?
                } else {
                    [
                        mat(&format!("{p}self_attn.q_proj.weight"), qd, d)?,
                        mat(&format!("{p}self_attn.k_proj.weight"), kvd, d)?,
                        mat(&format!("{p}self_attn.v_proj.weight"), kvd, d)?,
                    ]
                };
                // The norm in front of the feed-forward block; Gemma uses
                // Llama's name for it on its extra norm after attention.
                let (norm2, post_attn, post_mlp) = if gemma {
                    ("pre_feedforward_layernorm", Some(norm_weight(&format!("{p}post_attention_layernorm.weight"), d)?), Some(norm_weight(&format!("{p}post_feedforward_layernorm.weight"), d)?))
                } else {
                    ("post_attention_layernorm", None, None)
                };
                let qkv_bias = if matches!(arch, Arch::Qwen2) {
                    let bias = |name: &str, n: usize| w.f32(&format!("{p}self_attn.{name}_proj.bias"), &[n]);
                    Some([bias("q", qd)?, bias("k", kvd)?, bias("v", kvd)?])
                } else {
                    None
                };
                Ok(Layer {
                    norm1: norm_weight(&format!("{p}input_layernorm.weight"), d)?,
                    q,
                    k,
                    v,
                    o: mat(&format!("{p}self_attn.o_proj.weight"), d, qd)?,
                    qkv_bias,
                    q_norm: head_norm("q_norm")?,
                    k_norm: head_norm("k_norm")?,
                    norm2: norm_weight(&format!("{p}{norm2}.weight"), d)?,
                    mlp: if cfg.is_expert_layer(i) {
                        Mlp::Experts {
                            router: mat(&format!("{p}mlp.gate.weight"), experts, d)?,
                            experts: (0..experts).map(|e| Ffn::load(&w, &format!("{p}mlp.experts.{e}."), d, inner)).collect::<Result<_>>()?,
                        }
                    } else if fused {
                        // Rows are the gate, then the up projection.
                        let mut parts = mat(&format!("{p}mlp.gate_up_proj.weight"), 2 * m, d)?.split_rows(d, &[m, m]);
                        let (up, gate) = (parts.pop().ok_or("split_rows returned too few")?, parts.pop().ok_or("split_rows returned too few")?);
                        Mlp::Dense(Ffn { gate, up, down: mat(&format!("{p}mlp.down_proj.weight"), d, m)? })
                    } else {
                        Mlp::Dense(Ffn::load(&w, &format!("{p}mlp."), d, m)?)
                    },
                    post_attn,
                    post_mlp,
                    window: kinds[i].0,
                    rope: kinds[i].1,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let has_head = w.has("lm_head.weight") || w.has("lm_head.weight.q");
        let _ = variant; // which file was opened; each tensor carries its own type
        let embed = mat(&format!("{prefix}embed_tokens.weight"), vocab, d)?;
        let norm = norm_weight(&format!("{prefix}norm.weight"), d)?;
        let head = if has_head { Some(mat("lm_head.weight", vocab, d)?) } else { None };
        // Thread count, most specific first: DINO_THREADS, then what `dino
        // tune` measured for this model and weight file on this device, then
        // the number of fast cores.
        let tune = std::fs::read_to_string(dir.join(TUNE_FILE)).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()).unwrap_or_default();
        let tuned = tune[variant.name()]["threads"].as_u64().map(|t| t as usize);
        let tuned_fast8 = tune[variant.name()]["kernel"].as_str() == Some("fast8");
        let tuned_accelerate = tune[variant.name()]["accelerate"].as_bool() == Some(true);
        let threads = std::env::var("DINO_THREADS").ok().and_then(|t| t.parse().ok()).or(tuned).filter(|t| *t > 0).unwrap_or_else(pool::fast_cores);
        let pool = Pool::new(threads);
        // Experts are read in scattered pieces, a few per token. Tell the
        // system so, and decide whether to ask for them ahead of use: worth
        // it when the file is large against this device's memory, so that
        // some experts will not be in memory when a token needs them.
        let mut expert_bytes = 0usize;
        for l in &layers {
            if let Mlp::Experts { experts, .. } = &l.mlp {
                let spans: Vec<Range<usize>> = experts.iter().filter_map(Ffn::span).collect();
                if let (Some(start), Some(end)) = (spans.iter().map(|s| s.start).min(), spans.iter().map(|s| s.end).max()) {
                    w.random_access(&(start..end));
                    expert_bytes += spans.iter().map(Range::len).sum::<usize>();
                }
            }
        }
        let streaming = expert_bytes > 0 && pool::physical_memory().is_some_and(|ram| w.len() as u64 > ram / 2);
        let gpu_step = !gemma
            && softcap.is_none()
            && inv_freq.len() == 1
            && layers.iter().all(|l| matches!(l.mlp, Mlp::Dense(_)) && l.window == usize::MAX && l.post_attn.is_none() && l.post_mlp.is_none() && l.rope == 0);
        Ok(Self { cfg, w, embed, layers, norm, head, prefix, inv_freq, rope_scale, max_positions, attn_scale, embed_scale, gelu: gemma, softcap, fused, pool, par_min: PAR_MIN, kernel: AtomicU8::new(0), tuned_fast8, small_cache: AtomicBool::new(false), streaming: AtomicBool::new(streaming), guesses: AtomicUsize::new(0), hits: AtomicUsize::new(0), prompt_chunk: AtomicUsize::new(if tuned_accelerate || crate::device::has_gpu() { ACCELERATE_CHUNK } else { PROMPT_CHUNK }), accelerate: AtomicBool::new(tuned_accelerate), gpu_step, #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))] gpu: std::sync::OnceLock::new() })
    }

    /// Write the input row for one token id into `out`, `[hidden]`.
    pub fn embed_row(&self, id: u32, out: &mut [f32]) -> Result<()> {
        let (id, d) = (id as usize, self.cfg.hidden_size);
        if id >= self.cfg.vocab_size {
            return Err(format!("token id {id} is outside the vocabulary"));
        }
        debug_assert_eq!(out.len(), d);
        self.embed.row_f32(self.w.data(), id, out);
        out.iter_mut().for_each(|v| *v *= self.embed_scale);
        Ok(())
    }

    /// Whether the output head is the token embedding table.
    pub fn tied_head(&self) -> bool {
        self.head.is_none()
    }

    /// Weight bytes read to produce one token: every layer matrix plus the
    /// output head. This, against memory bandwidth, sets the speed ceiling.
    pub fn bytes_per_token(&self) -> usize {
        let per_token = self.cfg.num_experts_per_tok;
        let layers: usize = self
            .layers
            .iter()
            .map(|l| {
                let attention: usize = [&l.q, &l.k, &l.v, &l.o].into_iter().map(Mat::bytes).sum();
                attention
                    + match &l.mlp {
                        Mlp::Dense(f) => f.bytes(),
                        // The router, plus the few experts a token is sent to.
                        Mlp::Experts { router, experts } => router.bytes() + experts.iter().map(Ffn::bytes).sum::<usize>() / experts.len() * per_token,
                    }
            })
            .sum();
        layers + self.head.as_ref().unwrap_or(&self.embed).bytes()
    }

    /// Choose the kernels for quantized weights. Fast ones round each input
    /// vector to 8 bits per value and work on integers: several times quicker,
    /// slightly approximate. Exact ones keep inputs in f32 and are what
    /// `dino check` holds to the reference. Off until switched on.
    pub fn set_fast(&self, fast: bool) {
        self.set_kernel(match fast {
            true if self.tuned_fast8 => Kernel::Fast8,
            true => Kernel::Fast,
            false => Kernel::Exact,
        });
    }

    /// Choose the arithmetic for products with quantized weights.
    pub fn set_kernel(&self, kernel: Kernel) {
        self.kernel.store(kernel as u8, Ordering::Relaxed);
    }

    pub fn kernel(&self) -> Kernel {
        match self.kernel.load(Ordering::Relaxed) {
            0 => Kernel::Exact,
            1 => Kernel::Fast,
            _ => Kernel::Fast8,
        }
    }

    /// Make sessions created from now on keep keys and values at 8 bits:
    /// about a quarter of the cache memory. Off until switched on; the
    /// reference check always runs with it off.
    pub fn set_small_cache(&self, on: bool) {
        self.small_cache.store(on, Ordering::Relaxed);
    }

    /// Ask the system for experts ahead of use: the ones a token is routed
    /// to, all at once, and a guess at the next layer's, made by running that
    /// layer's router early. For expert models too large to stay in memory,
    /// this turns a stall on every missing page into reads that overlap with
    /// computation. It costs a few system calls per layer, so it is off for
    /// models that fit comfortably and on by default for ones that do not.
    pub fn set_expert_streaming(&self, on: bool) {
        self.streaming.store(on, Ordering::Relaxed);
    }

    pub fn expert_streaming(&self) -> bool {
        self.streaming.load(Ordering::Relaxed)
    }

    /// Experts guessed one layer ahead so far, and how many were then used.
    pub fn lookahead_stats(&self) -> (usize, usize) {
        (self.guesses.load(Ordering::Relaxed), self.hits.load(Ordering::Relaxed))
    }

    /// Cache memory one position takes, in bytes, with the current setting.
    pub fn cache_bytes_per_token(&self) -> usize {
        let c = &self.cfg;
        let per_row = if self.small_cache.load(Ordering::Relaxed) { c.kv_dim() + c.num_key_value_heads * 4 } else { c.kv_dim() * 4 };
        c.num_hidden_layers * 2 * per_row
    }

    /// `y = mat * x`, rows split across threads when the matrix is large.
    fn matvec(&self, mat: &Mat, x: &[f32], y: &mut [f32], scratch: &mut Scratch) {
        let n_in = x.len();
        // With a GPU in use, large matrices go there: one token's product
        // against weights kept on the GPU as f32.
        if y.len() * n_in >= GPU_MATVEC_MIN && crate::device::has_gpu() && crate::device::matmul(mat.view(self.w.data()), n_in, y.len(), x, y, true) {
            return;
        }
        let row = mat.times(self.w.data(), x, self.kernel(), scratch);
        let threads = self.pool.threads();
        if threads == 1 || y.len() * n_in < self.par_min {
            y.iter_mut().enumerate().for_each(|(o, yo)| *yo = row(o));
            return;
        }
        // Threads take small runs of rows from a shared counter until none
        // are left. A thread on a slow core simply takes fewer; with an even
        // split every product would wait for the slowest thread.
        let rows = y.len();
        let grab = (GRAB_WEIGHTS / n_in).max(1);
        let next = AtomicUsize::new(0);
        let out = SharedOut(y.as_mut_ptr());
        self.pool.run(&|_| loop {
            let start = next.fetch_add(grab, Ordering::Relaxed);
            if start >= rows {
                break;
            }
            for o in start..(start + grab).min(rows) {
                // SAFETY: every `start` is a different multiple of `grab`, so
                // each row index below `rows` is written by exactly one thread,
                // and `y` is not touched otherwise until `run` returns.
                unsafe { out.write(o, row(o)) };
            }
        });
    }

    /// How many prompt tokens go through a layer together. 1 reads the
    /// prompt one token at a time, like generation.
    pub fn set_prompt_chunk(&self, tokens: usize) {
        self.prompt_chunk.store(tokens.max(1), Ordering::Relaxed);
    }

    /// `y[t] = mat * x[t]` for every input row: `x` is `[n, n_in]`, `y` is
    /// `[n, n_out]`. Each weight row is read once and applied to all `n`
    /// inputs before moving on, so the weights cross from memory once per
    /// batch instead of once per input. Every value is computed exactly as
    /// `matvec` would compute it.
    fn matmul(&self, mat: &Mat, x: &[f32], n_in: usize, y: &mut [f32], scratch: &mut BatchScratch) {
        let n = x.len() / n_in;
        if n == 0 {
            return;
        }
        let n_out = y.len() / n;
        // A GPU, when one is in use, takes every chunk of prompt.
        if n >= ACCELERATE_MIN_INPUTS && crate::device::matmul(mat.view(self.w.data()), n_in, n_out, x, y, true) {
            return;
        }
        // 2-bit, 3-bit and rotated weights use the f32 kernel.
        if !mat.integer_kernels() && mat.is_quantized() {
            let data = self.w.data();
            return crate::gemm::matmul(&self.pool, x, n_in, n_out, y, &|o0, rows, panel| mat.pack(data, n_in, o0, rows, panel));
        }
        if n >= ACCELERATE_MIN_INPUTS && self.accelerate.load(Ordering::Relaxed) {
            #[cfg(target_vendor = "apple")]
            return self.matmul_accelerate(mat, x, n_in, y);
            // Elsewhere this engine's own f32 kernel: weights unpacked a
            // panel at a time, calibration factors folded in, every input
            // against each panel. About three times the integer kernels'
            // products per second on an AVX2 core.
            #[cfg(not(target_vendor = "apple"))]
            {
                let data = self.w.data();
                return crate::gemm::matmul(&self.pool, x, n_in, y.len() / n, y, &|o0, rows, panel| mat.pack(data, n_in, o0, rows, panel));
            }
        }
        let BatchScratch { col: scaled, ints } = scratch;
        let x: &[f32] = match mat {
            Mat::Q { col: Some(col), .. } => {
                scaled.clear();
                for row in x.chunks_exact(n_in) {
                    scaled.extend(row.iter().zip(col).map(|(v, c)| v * c));
                }
                &scaled[..]
            }
            _ => x,
        };
        let kernel = self.kernel();
        let fast = kernel != Kernel::Exact && mat.is_quantized();
        if fast {
            if ints.len() < n {
                ints.resize_with(n, IntInput::default);
            }
            x.chunks_exact(n_in).zip(ints.iter_mut()).for_each(|(row, int)| int.set(row, kernel == Kernel::Fast8));
        }
        let (ints, data) = (&ints[..], self.w.data());
        let out = SharedOut(y.as_mut_ptr());
        // Rows are handled in groups small enough to stay in the fastest
        // cache next to one input, and each input meets the whole group
        // before the next input is touched. Sweeping all inputs for every
        // row, as a first version did, re-streams the inputs from the slower
        // cache for each row and was measured at half the kernel's speed.
        let group = (ROW_GROUP_BYTES / n_in).max(1);
        // Every input against weight rows `rows`.
        let rows_block = |rows: Range<usize>| {
            // SAFETY: each row index is handled by exactly one thread, so each
            // index `t * n_out + o` is written once, and all are inside `y`.
            let write = |t: usize, o: usize, value: f32| unsafe { out.write(t * n_out + o, value) };
            match mat {
                Mat::F32(w) => {
                    for t in 0..n {
                        let input = &x[t * n_in..][..n_in];
                        rows.clone().for_each(|o| write(t, o, dot(&w[o * n_in..][..n_in], input)));
                    }
                }
                Mat::Q { bits, q, s, .. } => {
                    let (qr, sr) = (bits.row_bytes(n_in), n_in / BLOCK * 2);
                    let stored = |o: usize| (&data[q.start + o * qr..][..qr], &data[s.start + o * sr..][..sr]);
                    if !fast {
                        for t in 0..n {
                            let input = &x[t * n_in..][..n_in];
                            rows.clone().for_each(|o| write(t, o, quant::dot(*bits, stored(o).0, stored(o).1, input)));
                        }
                        return;
                    }
                    UNPACKED_ROWS.with(|unpacked| {
                        // 4-bit rows are brought to one byte per weight once
                        // for the group; 8-bit rows are used as stored.
                        let mut unpacked = unpacked.borrow_mut();
                        if *bits == Bits::Q4 {
                            unpacked.resize(rows.len() * n_in, 0);
                            for (i, o) in rows.clone().enumerate() {
                                quant::unpack_q4(stored(o).0, &mut unpacked[i * n_in..][..n_in]);
                            }
                        }
                        let weights = |i: usize, o: usize| match bits {
                            Bits::Q8 => quant::q8_weights(stored(o).0),
                            Bits::Q4 => &unpacked[i * n_in..][..n_in],
                            Bits::Q2 | Bits::Q3 => unreachable!("2- and 3-bit weights use the f32 kernel"),
                        };
                        // Four inputs at a time, then whatever is left.
                        let fours = n / 4 * 4;
                        for t in (0..fours).step_by(4) {
                            let inputs = [&ints[t], &ints[t + 1], &ints[t + 2], &ints[t + 3]];
                            for (i, o) in rows.clone().enumerate() {
                                let got = quant::dot_weights4(*bits, weights(i, o), stored(o).1, inputs);
                                (0..4).for_each(|k| write(t + k, o, got[k]));
                            }
                        }
                        for t in fours..n {
                            for (i, o) in rows.clone().enumerate() {
                                write(t, o, quant::dot_weights(*bits, weights(i, o), stored(o).1, &ints[t]));
                            }
                        }
                    });
                }
            }
        };
        if self.pool.threads() == 1 || n_out * n_in * n < self.par_min {
            (0..n_out).step_by(group).for_each(|start| rows_block(start..(start + group).min(n_out)));
            return;
        }
        let next = AtomicUsize::new(0);
        self.pool.run(&|_| loop {
            let start = next.fetch_add(group, Ordering::Relaxed);
            if start >= n_out {
                break;
            }
            rows_block(start..(start + group).min(n_out));
        });
    }

    /// `matmul` through Apple's Accelerate library, which on Apple chips
    /// drives a matrix unit no ordinary instruction reaches. Weights are
    /// turned back into f32 a band of rows at a time and handed over with all
    /// inputs at once. The arithmetic is plain f32 on the stored weights, so
    /// results match the exact kernel to rounding, not bit for bit.
    #[cfg(target_vendor = "apple")]
    fn matmul_accelerate(&self, mat: &Mat, x: &[f32], n_in: usize, y: &mut [f32]) {
        let n = x.len() / n_in;
        let n_out = y.len() / n;
        // y[.., start..start + rows] = x * weights[start..start + rows]^T
        let product = |weights: &[f32], start: usize, y: &mut [f32]| {
            let rows = weights.len() / n_in;
            assert!(start + rows <= n_out && x.len() == n * n_in && y.len() == n * n_out);
            // SAFETY: `x` is n by n_in and `weights` is rows by n_in. The
            // output is the n by rows block of `y` starting at column
            // `start`, with rows of `y` n_out apart; the assertion above
            // keeps its last element inside `y`.
            unsafe { sgemm(true, n, rows, n_in, 1.0, x.as_ptr(), weights.as_ptr(), n_in, y.as_mut_ptr().add(start), n_out) }
        };
        if let Mat::F32(w) = mat {
            return product(&w[..n_out * n_in], 0, y);
        }
        let band = (ACCELERATE_BAND_BYTES / 4 / n_in).clamp(1, n_out);
        ACCELERATE_ROWS.with(|rows| {
            let mut rows = rows.borrow_mut();
            rows.resize(band * n_in, 0.0);
            for start in (0..n_out).step_by(band) {
                let weights = &mut rows[..band.min(n_out - start) * n_in];
                self.pool.for_each_row(weights, n_in, &|r, out| mat.row_f32(self.w.data(), start + r, out));
                product(weights, start, y);
            }
        });
    }

    /// Read prompts with f32 matrix products: Apple's Accelerate library on
    /// Apple devices, `gemm` elsewhere. Results match the integer kernels to
    /// rounding, not bit for bit. Returns whether it is now on.
    pub fn set_accelerate(&self, on: bool) -> bool {
        self.accelerate.store(on, Ordering::Relaxed);
        // Both earn more the more inputs they are given at once, and
        // weights are turned back into f32 once per chunk: measured about
        // twice as fast at 256 tokens as at 32.
        self.prompt_chunk.store(if on { ACCELERATE_CHUNK } else { PROMPT_CHUNK }, Ordering::Relaxed);
        on
    }

    /// Cosine and sine of position `p`'s angle at every rotation speed, one
    /// stretch per set of speeds. Kept out of line so that `step` and
    /// `prefill` run the same machine code: compiled into each, the two
    /// loops were seen to differ in the last bit of a sine.
    #[inline(never)]
    fn rotation(&self, p: usize, cos: &mut [f32], sin: &mut [f32]) {
        for (i, f) in self.inv_freq.iter().flatten().enumerate() {
            let angle = p as f32 * f;
            (cos[i], sin[i]) = (angle.cos() * self.rope_scale, angle.sin() * self.rope_scale);
        }
    }

    /// Scores for the next token from the final normalized state `h`.
    fn logits(&self, h: &[f32], logits: &mut [f32], scratch: &mut Scratch) {
        self.matvec(self.head.as_ref().unwrap_or(&self.embed), h, logits, scratch);
        if let Some(cap) = self.softcap {
            logits.iter_mut().for_each(|v| *v = (*v / cap).tanh() * cap);
        }
    }

    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// Replace the thread pool with one of `threads` threads.
    pub fn set_threads(&mut self, threads: usize) {
        self.pool = Pool::new(threads);
    }
}

/// Running record of how strongly each matrix's input columns are driven.
///
/// Matrices in a layer share inputs, so four vectors per layer plus the
/// output head's input cover every matrix: `[layer * 4 + slot]`, then the head.
pub struct Calib {
    sums: Vec<Vec<f64>>,
    steps: usize,
}

/// Which input a matrix reads, as an index into a layer's four slots.
const ATTN_IN: usize = 0; // q, k, v projections
const ATTN_OUT_IN: usize = 1; // o projection
const MLP_IN: usize = 2; // gate, up
const MLP_OUT_IN: usize = 3; // down

impl Calib {
    pub fn new(cfg: &Config) -> Self {
        let (d, m) = (cfg.hidden_size, cfg.intermediate_size);
        let qd = cfg.head_dim() * cfg.num_attention_heads;
        let mut sums: Vec<Vec<f64>> =
            (0..cfg.num_hidden_layers).flat_map(|_| [vec![0.0; d], vec![0.0; qd], vec![0.0; d], vec![0.0; m]]).collect();
        sums.push(vec![0.0; d]);
        Self { sums, steps: 0 }
    }

    fn add(&mut self, slot: usize, x: &[f32]) {
        self.sums[slot].iter_mut().zip(x).for_each(|(s, &v)| *s += (v as f64) * (v as f64));
    }

    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Mean squared input per column, under the name of each matrix it
    /// applies to. `model` supplies the tensor name prefix and head layout.
    pub fn tensors(&self, model: &Model) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let prefix = model.prefix;
        let mean = |slot: usize| -> Vec<f32> { self.sums[slot].iter().map(|s| (s / self.steps.max(1) as f64) as f32).collect() };
        let mut out = Vec::new();
        let layers = (self.sums.len() - 1) / 4;
        for layer in 0..layers {
            // Phi's fused matrices are stored, and so quantized, under one name.
            let (attn, mlp): (&[&str], &[&str]) = match model.fused {
                true => (&["self_attn.qkv_proj"], &["mlp.gate_up_proj"]),
                false => (&["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], &["mlp.gate_proj", "mlp.up_proj"]),
            };
            for (slot, names) in [(ATTN_IN, attn), (ATTN_OUT_IN, &["self_attn.o_proj"]), (MLP_IN, mlp), (MLP_OUT_IN, &["mlp.down_proj"])] {
                let values = mean(layer * 4 + slot);
                for name in names {
                    out.push((format!("{prefix}layers.{layer}.{name}.weight"), vec![values.len()], values.clone()));
                }
            }
        }
        // The head's input. A tied head is the embedding table, stored under
        // that name; an untied embedding is only looked up, never multiplied,
        // so it gets no record.
        let head = mean(layers * 4);
        let name = if model.tied_head() { format!("{prefix}embed_tokens.weight") } else { "lm_head.weight".to_string() };
        out.push((name, vec![head.len()], head));
        out
    }
}

/// Cached keys, or values, of one layer: one row of `kv_dim` numbers per
/// position, as f32 or as 8-bit integers with a scale per head.
///
/// The cache is the part of memory that grows with the conversation. At 8
/// bits it takes about a quarter of the space. Each row is quantized once,
/// when it is added, and never rewritten.
enum Cache {
    F32(Vec<f32>),
    Q8 { q: Vec<i8>, scale: Vec<f32> },
}

impl Cache {
    fn new(eight_bit: bool, positions: usize, kv_dim: usize, kv_heads: usize) -> Self {
        // Capacity is reserved address space; memory is used only as the cache fills.
        if eight_bit {
            Cache::Q8 { q: Vec::with_capacity(positions * kv_dim), scale: Vec::with_capacity(positions * kv_heads) }
        } else {
            Cache::F32(Vec::with_capacity(positions * kv_dim))
        }
    }

    /// Append one position's row.
    fn push(&mut self, row: &[f32], head_dim: usize) {
        match self {
            Cache::F32(rows) => rows.extend_from_slice(row),
            Cache::Q8 { q, scale } => {
                for head in row.chunks_exact(head_dim) {
                    let max = head.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
                    scale.push(max / 127.0);
                    q.extend(head.iter().map(|v| (v * inv).round() as i8));
                }
            }
        }
    }

    fn truncate(&mut self, positions: usize, kv_dim: usize, kv_heads: usize) {
        match self {
            Cache::F32(rows) => rows.truncate(positions * kv_dim),
            Cache::Q8 { q, scale } => {
                q.truncate(positions * kv_dim);
                scale.truncate(positions * kv_heads);
            }
        }
    }

    /// One position's row as f32.
    fn row(&self, position: usize, kv_dim: usize, head_dim: usize, out: &mut [f32]) {
        match self {
            Cache::F32(rows) => out.copy_from_slice(&rows[position * kv_dim..][..kv_dim]),
            Cache::Q8 { q, scale } => {
                let kv_heads = kv_dim / head_dim;
                for (h, head) in out.chunks_exact_mut(head_dim).enumerate() {
                    let s = scale[position * kv_heads + h];
                    head.iter_mut().zip(&q[position * kv_dim + h * head_dim..]).for_each(|(o, &v)| *o = s * v as f32);
                }
            }
        }
    }

    /// Dot product of `x` with head `head` of position `position`.
    #[inline]
    fn dot(&self, position: usize, head: usize, kv_dim: usize, x: &[f32]) -> f32 {
        let hd = x.len();
        match self {
            Cache::F32(rows) => dot(x, &rows[position * kv_dim + head * hd..][..hd]),
            Cache::Q8 { q, scale } => {
                let ints = &q[position * kv_dim + head * hd..][..hd];
                let mut acc = [0f32; 8];
                for (xc, qc) in x.chunks_exact(8).zip(ints.chunks_exact(8)) {
                    for i in 0..8 {
                        acc[i] += xc[i] * qc[i] as f32;
                    }
                }
                let tail: f32 = x.chunks_exact(8).remainder().iter().zip(ints.chunks_exact(8).remainder()).map(|(a, &b)| a * b as f32).sum();
                scale[position * kv_dim / hd + head] * (acc.iter().sum::<f32>() + tail)
            }
        }
    }

    /// `out += weight * (head `head` of position `position`)`.
    #[inline]
    fn add_to(&self, position: usize, head: usize, kv_dim: usize, weight: f32, out: &mut [f32]) {
        let hd = out.len();
        match self {
            Cache::F32(rows) => out.iter_mut().zip(&rows[position * kv_dim + head * hd..][..hd]).for_each(|(a, &b)| *a += weight * b),
            Cache::Q8 { q, scale } => {
                let w = weight * scale[position * kv_dim / hd + head];
                out.iter_mut().zip(&q[position * kv_dim + head * hd..][..hd]).for_each(|(a, &b)| *a += w * b as f32);
            }
        }
    }
}

/// One conversation: the cache and working buffers for a model.
/// Everything is sized here, so `step` allocates nothing.
pub struct Session<'m> {
    m: &'m Model,
    max_ctx: usize,
    pos: usize,
    /// Cached keys and values per layer, each `[pos, kv_dim]`.
    k: Vec<Cache>,
    v: Vec<Cache>,
    /// The new position's key and value before they join the cache.
    k_new: Vec<f32>,
    v_new: Vec<f32>,
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    att: Vec<f32>,
    o: Vec<f32>,
    /// Sum of the chosen experts' outputs, and the router's score per expert.
    mix: Vec<f32>,
    route: Vec<f32>,
    /// Scores from the next layer's router, run early to guess its experts.
    route_ahead: Vec<f32>,
    /// The guess made for the layer about to run; `usize::MAX` where none.
    guessed: [usize; MAX_EXPERTS_PER_TOKEN],
    gate: Vec<f32>,
    up: Vec<f32>,
    scores: Vec<f32>,
    /// Rotation of the new position, one stretch per set of speeds.
    cos: Vec<f32>,
    sin: Vec<f32>,
    xi: Scratch,
    /// When set, every step adds its matrix inputs to this record.
    pub calib: Option<Calib>,
    /// Hidden states to keep, numbered as the reference numbers them: 0 is
    /// the input rows, `i` the output of layer `i` (1-based), before the
    /// final norm. Each fed token appends its row to `taps.1[slot]`.
    pub taps: Option<(Vec<usize>, Vec<Vec<f32>>)>,
    /// The cache mirrored on the GPU, when token steps run there. The CPU
    /// cache stays complete; this follows it.
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    kv_gpu: Option<crate::device::Kv>,
}

impl<'m> Session<'m> {
    /// A session for `m`, with the cache precision the model is set to.
    pub fn new(m: &'m Model, max_ctx: usize) -> Self {
        let eight_bit = m.small_cache.load(Ordering::Relaxed);
        // A model whose position settings stop early is full there.
        let max_ctx = max_ctx.min(m.max_positions);
        let c = &m.cfg;
        let (d, hd, kvd) = (c.hidden_size, c.head_dim(), c.kv_dim());
        let qd = hd * c.num_attention_heads;
        let inner = c.intermediate_size.max(c.moe_intermediate_size);
        let cache = || (0..c.num_hidden_layers).map(|_| Cache::new(eight_bit, max_ctx, kvd, c.num_key_value_heads)).collect();
        Self {
            m,
            max_ctx,
            pos: 0,
            k: cache(),
            v: cache(),
            k_new: vec![0.0; kvd],
            v_new: vec![0.0; kvd],
            x: vec![0.0; d],
            h: vec![0.0; d],
            q: vec![0.0; qd],
            att: vec![0.0; qd],
            o: vec![0.0; d],
            mix: vec![0.0; d],
            route: vec![0.0; c.num_experts],
            route_ahead: vec![0.0; c.num_experts],
            guessed: [usize::MAX; MAX_EXPERTS_PER_TOKEN],
            gate: vec![0.0; inner],
            up: vec![0.0; inner],
            scores: vec![0.0; max_ctx],
            cos: vec![0.0; m.inv_freq.iter().map(Vec::len).sum()],
            sin: vec![0.0; m.inv_freq.iter().map(Vec::len).sum()],
            xi: Scratch::default(),
            calib: None,
            taps: None,
            #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
            kv_gpu: None,
        }
    }

    /// Number of positions held in the cache.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Forget everything after the first `pos` positions.
    pub fn truncate(&mut self, pos: usize) {
        let (kvd, kv_heads) = (self.kv_dim(), self.m.cfg.num_key_value_heads);
        if pos < self.pos {
            self.pos = pos;
            self.k.iter_mut().chain(self.v.iter_mut()).for_each(|c| c.truncate(pos, kvd, kv_heads));
        }
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
        if let Some(kv) = self.kv_gpu.as_mut() {
            kv.len = kv.len.min(pos);
        }
    }

    fn kv_dim(&self) -> usize {
        self.m.cfg.kv_dim()
    }

    /// Write the cache to a file so a later run can skip these positions.
    pub fn save(&self, path: &Path) -> Result<()> {
        let io = |e: std::io::Error| format!("{}: {e}", path.display());
        let mut out = std::io::BufWriter::new(std::fs::File::create(path).map_err(io)?);
        out.write_all(KV_MAGIC).map_err(io)?;
        for n in [self.k.len(), self.kv_dim(), self.pos] {
            out.write_all(&(n as u64).to_le_bytes()).map_err(io)?;
        }
        // Always written as f32. An 8-bit cache comes back unchanged: the
        // largest value of each head maps to the top level again.
        let (kvd, hd) = (self.kv_dim(), self.m.cfg.head_dim());
        let mut row = vec![0f32; kvd];
        for (k, v) in self.k.iter().zip(&self.v) {
            for cache in [k, v] {
                for p in 0..self.pos {
                    cache.row(p, kvd, hd, &mut row);
                    for x in &row {
                        out.write_all(&x.to_le_bytes()).map_err(io)?;
                    }
                }
            }
        }
        out.flush().map_err(io)
    }

    /// Replace the cache with one saved by `save`. The file is checked against
    /// this model and context limit first; on error the session is unchanged.
    pub fn load(&mut self, path: &Path) -> Result<()> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let bad = |what: &str| format!("{}: {what}", path.display());
        if bytes.len() < 32 || &bytes[..8] != KV_MAGIC {
            return Err(bad("not a dino cache file"));
        }
        let field = |i: usize| u64::from_le_bytes(bytes[8 + i * 8..16 + i * 8].try_into().unwrap());
        let (layers, kvd) = (self.k.len(), self.kv_dim());
        if field(0) != layers as u64 || field(1) != kvd as u64 {
            return Err(bad("made for a different model"));
        }
        let pos = usize::try_from(field(2)).ok().filter(|&p| p <= self.max_ctx).ok_or_else(|| bad("longer than the context limit"))?;
        let per_cache = pos * kvd;
        if bytes.len() != 32 + layers * 2 * per_cache * 4 {
            return Err(bad("wrong size for its header"));
        }
        let mut values = bytes[32..].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let (hd, kv_heads) = (self.m.cfg.head_dim(), self.m.cfg.num_key_value_heads);
        let mut row = vec![0f32; kvd];
        for (k, v) in self.k.iter_mut().zip(self.v.iter_mut()) {
            for cache in [k, v] {
                cache.truncate(0, kvd, kv_heads);
                for _ in 0..pos {
                    row.iter_mut().zip(values.by_ref()).for_each(|(r, x)| *r = x);
                    cache.push(&row, hd);
                }
            }
        }
        debug_assert_eq!(per_cache, pos * kvd);
        self.pos = pos;
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
        if let Some(kv) = self.kv_gpu.as_mut() {
            kv.len = 0; // refilled from the CPU cache at the next GPU step
        }
        Ok(())
    }

    /// Feed several input rows, `[n, hidden]`, as a prompt. When `logits` is
    /// given it receives the scores for the token after the last row.
    ///
    /// The rows go through each layer together, a chunk at a time, so the
    /// layer's weights are read once per chunk instead of once per token.
    /// The result is exactly what feeding the rows to `step` one by one
    /// would give; `step` remains the reference this is tested against.
    pub fn prefill(&mut self, rows: &[f32], mut logits: Option<&mut [f32]>) -> Result<()> {
        let d = self.m.cfg.hidden_size;
        let total = rows.len() / d;
        if self.pos + total > self.max_ctx {
            return Err(format!("context is full at {} tokens", self.max_ctx));
        }
        let chunk = self.m.prompt_chunk.load(Ordering::Relaxed);
        // Calibration records inputs inside `step`, so it goes token by token.
        if chunk == 1 || total == 1 || self.calib.is_some() {
            for (i, row) in rows.chunks_exact(d).enumerate() {
                self.step(row, if i + 1 == total { logits.as_deref_mut() } else { None })?;
            }
            return Ok(());
        }
        let chunks = total.div_ceil(chunk);
        for (i, part) in rows.chunks(chunk * d).enumerate() {
            self.prefill_chunk(part, if i + 1 == chunks { logits.as_deref_mut() } else { None })?;
        }
        Ok(())
    }

    fn prefill_chunk(&mut self, rows: &[f32], logits: Option<&mut [f32]>) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let (d, heads, top_k) = (c.hidden_size, c.num_attention_heads, c.num_experts_per_tok);
        let (hd, kvd) = (c.head_dim(), c.kv_dim());
        // `half` pairs of each head are rotated; every set of speeds has as many.
        let (qd, half, group) = (hd * heads, m.inv_freq[0].len(), heads / c.num_key_value_heads);
        let (scale, sets) = (m.attn_scale, m.inv_freq.len());
        let (n, p0) = (rows.len() / d, self.pos);
        let streaming = m.streaming.load(Ordering::Relaxed);

        // Rotation of every position in the chunk, for each set of speeds.
        let (mut cos, mut sin) = (vec![0f32; n * sets * half], vec![0f32; n * sets * half]);
        for (t, (cos, sin)) in cos.chunks_exact_mut(sets * half).zip(sin.chunks_exact_mut(sets * half)).enumerate() {
            m.rotation(p0 + t, cos, sin);
        }
        let inner_max = c.intermediate_size.max(c.moe_intermediate_size);
        let mut x = rows.to_vec();
        tap(&mut self.taps, 0, &x);
        let (mut h, mut o) = (vec![0f32; n * d], vec![0f32; n * d]);
        let (mut q, mut att) = (vec![0f32; n * qd], vec![0f32; n * qd]);
        let (mut k_new, mut v_new) = (vec![0f32; n * kvd], vec![0f32; n * kvd]);
        let (mut gate, mut up) = (vec![0f32; n * inner_max], vec![0f32; n * inner_max]);
        let mut scratch = BatchScratch::default();
        // Expert layers: scores, choices and lookahead guesses per token.
        let experts_count = c.num_experts;
        let (mut route, mut route_ahead) = (vec![0f32; n * experts_count], vec![0f32; n * experts_count]);
        let mut chosen = vec![[usize::MAX; MAX_EXPERTS_PER_TOKEN]; n];
        let mut guessed = vec![[usize::MAX; MAX_EXPERTS_PER_TOKEN]; n];
        let (mut picked_in, mut picked_out) = (Vec::new(), vec![0f32; n * top_k * d]);

        for (li, l) in m.layers.iter().enumerate() {
            h.chunks_exact_mut(d).zip(x.chunks_exact(d)).for_each(|(h, x)| rmsnorm(x, &l.norm1, c.rms_norm_eps, h));
            m.matmul(&l.q, &h, d, &mut q, &mut scratch);
            m.matmul(&l.k, &h, d, &mut k_new, &mut scratch);
            m.matmul(&l.v, &h, d, &mut v_new, &mut scratch);
            if let Some([bq, bk, bv]) = &l.qkv_bias {
                for (rows, bias) in [(&mut q, bq), (&mut k_new, bk), (&mut v_new, bv)] {
                    rows.chunks_exact_mut(bias.len()).for_each(|row| add(row, bias));
                }
            }
            for t in 0..n {
                let (qt, kt) = (&mut q[t * qd..][..qd], &mut k_new[t * kvd..][..kvd]);
                if let Some(w) = &l.q_norm {
                    qt.chunks_exact_mut(hd).for_each(|head| rmsnorm_in_place(head, w, c.rms_norm_eps));
                }
                if let Some(w) = &l.k_norm {
                    kt.chunks_exact_mut(hd).for_each(|head| rmsnorm_in_place(head, w, c.rms_norm_eps));
                }
                let (cos, sin) = (&cos[(t * sets + l.rope) * half..][..half], &sin[(t * sets + l.rope) * half..][..half]);
                rope(qt, hd, cos, sin);
                rope(kt, hd, cos, sin);
                self.k[li].push(kt, hd);
                self.v[li].push(&v_new[t * kvd..][..kvd], hd);
            }

            // Each token attends over the cache up to and including itself,
            // from `first` on in a windowed layer.
            let (kc, vc) = (&self.k[li], &self.v[li]);
            att.fill(0.0);
            #[cfg(target_vendor = "apple")]
            let through_library = match (kc, vc) {
                (Cache::F32(keys), Cache::F32(values)) if n >= ACCELERATE_MIN_INPUTS && m.accelerate.load(Ordering::Relaxed) => {
                    attention_accelerate(&m.pool, keys, values, &q, &mut att, p0, hd, kvd, qd, group, l.window, scale);
                    true
                }
                _ => false,
            };
            #[cfg(not(target_vendor = "apple"))]
            let through_library = false;
            let own = |t: usize, out: &mut [f32]| {
                let last = p0 + t;
                let first = (last + 1).saturating_sub(l.window);
                let mut scores = vec![0f32; last + 1 - first];
                for head in 0..heads {
                    let kv_head = head / group;
                    let qh = &q[t * qd + head * hd..][..hd];
                    for (j, s) in scores.iter_mut().enumerate() {
                        *s = kc.dot(first + j, kv_head, kvd, qh) * scale;
                    }
                    softmax(&mut scores);
                    let out = &mut out[head * hd..][..hd];
                    for (j, &s) in scores.iter().enumerate() {
                        vc.add_to(first + j, kv_head, kvd, s, out);
                    }
                }
            };
            // Following one head through the cache touches a little of every
            // row. Copying each head's keys and values side by side first was
            // tried and measured no faster at 1800 tokens, so it is not done.
            if !through_library {
                m.pool.for_each_row(&mut att, qd, &own);
            }
            m.matmul(&l.o, &att, qd, &mut o, &mut scratch);
            if let Some(w) = &l.post_attn {
                o.chunks_exact_mut(d).for_each(|o| rmsnorm_in_place(o, w, c.rms_norm_eps));
            }
            add(&mut x, &o);

            h.chunks_exact_mut(d).zip(x.chunks_exact(d)).for_each(|(h, x)| rmsnorm(x, &l.norm2, c.rms_norm_eps, h));
            let swiglu = |g: &mut [f32], u: &[f32]| gate_times_up(g, u, m.gelu);
            match &l.mlp {
                Mlp::Dense(f) => {
                    let inner = c.intermediate_size;
                    m.matmul(&f.gate, &h, d, &mut gate[..n * inner], &mut scratch);
                    m.matmul(&f.up, &h, d, &mut up[..n * inner], &mut scratch);
                    swiglu(&mut gate[..n * inner], &up[..n * inner]);
                    m.matmul(&f.down, &gate[..n * inner], inner, &mut o, &mut scratch);
                    if let Some(w) = &l.post_mlp {
                        o.chunks_exact_mut(d).for_each(|o| rmsnorm_in_place(o, w, c.rms_norm_eps));
                    }
                    add(&mut x, &o);
                }
                Mlp::Experts { router, experts } => {
                    let inner = c.moe_intermediate_size;
                    m.matmul(router, &h, d, &mut route, &mut scratch);
                    for t in 0..n {
                        let scores = &mut route[t * experts_count..][..experts_count];
                        softmax(scores);
                        choose(scores, &mut chosen[t][..top_k]);
                    }
                    if streaming {
                        // Everything this layer needs for the whole chunk is
                        // known now: ask for it all, then guess the next
                        // layer's and ask for those, to load while this one runs.
                        let wanted = |picks: &[[usize; MAX_EXPERTS_PER_TOKEN]], bank: &[Ffn]| {
                            let mut seen = vec![false; bank.len()];
                            picks.iter().flat_map(|p| &p[..top_k]).for_each(|&e| seen[e] = true);
                            (0..bank.len()).filter(|&e| seen[e]).filter_map(|e| bank[e].span()).for_each(|span| m.w.will_need(&span));
                        };
                        wanted(&chosen, experts);
                        let hits: usize = (0..n).map(|t| chosen[t][..top_k].iter().filter(|e| guessed[t][..top_k].contains(e)).count()).sum();
                        m.hits.fetch_add(hits, Ordering::Relaxed);
                        guessed.iter_mut().for_each(|g| *g = [usize::MAX; MAX_EXPERTS_PER_TOKEN]);
                        if let Some(Mlp::Experts { router: next_router, experts: next_experts }) = m.layers.get(li + 1).map(|l| &l.mlp) {
                            m.matmul(next_router, &h, d, &mut route_ahead, &mut scratch);
                            for t in 0..n {
                                choose(&route_ahead[t * experts_count..][..experts_count], &mut guessed[t][..top_k]);
                            }
                            wanted(&guessed, next_experts);
                            m.guesses.fetch_add(n * top_k, Ordering::Relaxed);
                        }
                    }
                    // Run each expert once, on all the tokens routed to it,
                    // so its weights are read once for the chunk.
                    for (e, expert) in experts.iter().enumerate() {
                        let users: Vec<(usize, usize)> =
                            (0..n).filter_map(|t| chosen[t][..top_k].iter().position(|&c| c == e).map(|pick| (t, pick))).collect();
                        if users.is_empty() {
                            continue;
                        }
                        let count = users.len();
                        picked_in.clear();
                        users.iter().for_each(|&(t, _)| picked_in.extend_from_slice(&h[t * d..][..d]));
                        m.matmul(&expert.gate, &picked_in, d, &mut gate[..count * inner], &mut scratch);
                        m.matmul(&expert.up, &picked_in, d, &mut up[..count * inner], &mut scratch);
                        swiglu(&mut gate[..count * inner], &up[..count * inner]);
                        m.matmul(&expert.down, &gate[..count * inner], inner, &mut o[..count * d], &mut scratch);
                        for (i, &(t, pick)) in users.iter().enumerate() {
                            picked_out[(t * top_k + pick) * d..][..d].copy_from_slice(&o[i * d..][..d]);
                        }
                    }
                    // Mix each token's experts in the order they were chosen,
                    // the same order `step` adds them in.
                    for t in 0..n {
                        let scores = &route[t * experts_count..][..experts_count];
                        let mut mix = vec![0f32; d];
                        let mut total = 0.0;
                        for (pick, &e) in chosen[t][..top_k].iter().enumerate() {
                            total += scores[e];
                            mix.iter_mut().zip(&picked_out[(t * top_k + pick) * d..][..d]).for_each(|(a, &b)| *a += scores[e] * b);
                        }
                        let rescale = if c.norm_topk_prob && total > 0.0 { 1.0 / total } else { 1.0 };
                        x[t * d..][..d].iter_mut().zip(&mix).for_each(|(a, &b)| *a += rescale * b);
                    }
                }
            }
            tap(&mut self.taps, li + 1, &x);
        }
        self.pos += n;
        if let Some(logits) = logits {
            let last = &x[(n - 1) * d..];
            rmsnorm(last, &m.norm, c.rms_norm_eps, &mut self.h);
            m.logits(&self.h, logits, &mut self.xi);
        }
        Ok(())
    }

    /// Run a token on the GPU and read the new keys, values, and optional
    /// logits back together. The CPU cache stays complete for fallback.
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    fn step_gpu(&mut self, row: &[f32], logits: Option<&mut [f32]>) -> Result<()> {
        use crate::device as d;
        let m = self.m;
        let c = &m.cfg;
        let (dm, heads, hd, kvd) = (c.hidden_size, c.num_attention_heads, c.head_dim(), c.kv_dim());
        let (qd, group, eps, inner) = (heads * hd, heads / c.num_key_value_heads, c.rms_norm_eps, c.intermediate_size);
        let half = m.inv_freq[0].len();
        let p = self.pos;
        m.rotation(p, &mut self.cos, &mut self.sin);
        let mut gpu = d::lock_decode()?;
        let consts = m.gpu.get_or_init(|| {
            let up = |v: &[f32]| gpu.upload(v);
            Ok(GpuConstants {
                layers: m
                    .layers
                    .iter()
                    .map(|l| {
                        Ok(GpuLayer {
                            norm1: up(&l.norm1)?,
                            norm2: up(&l.norm2)?,
                            q_norm: l.q_norm.as_deref().map(up).transpose()?,
                            k_norm: l.k_norm.as_deref().map(up).transpose()?,
                            bias: l.qkv_bias.as_ref().map(|[a, b, c]| Ok::<_, String>([up(a)?, up(b)?, up(c)?])).transpose()?,
                        })
                    })
                    .collect::<Result<_>>()?,
                norm: up(&m.norm)?,
            })
        });
        let consts = consts.as_ref().map_err(|e| e.clone())?;
        let layers = m.layers.len();
        if self.kv_gpu.as_ref().is_none_or(|kv| kv.cap < self.max_ctx) {
            self.kv_gpu = Some(gpu.new_kv(c, layers, self.max_ctx, half)?);
        }
        let kv = self.kv_gpu.as_mut().unwrap();
        // Bring the GPU cache up to the CPU one (after a prompt read on the
        // CPU, or a restored cache).
        if kv.len < p {
            let mut rows = vec![0f32; (p - kv.len) * kvd];
            for li in 0..layers {
                for (cache, dst) in [(&self.k[li], &mut kv.k[li]), (&self.v[li], &mut kv.v[li])] {
                    for (i, r) in rows.chunks_exact_mut(kvd).enumerate() {
                        cache.row(kv.len + i, kvd, hd, r);
                    }
                    gpu.upload_at(dst, kv.len * kvd, &rows)?;
                }
            }
        }
        gpu.upload_at(&mut kv.work.cos, 0, &self.cos[..half])?;
        gpu.upload_at(&mut kv.work.sin, 0, &self.sin[..half])?;
        gpu.upload_at(&mut kv.work.x, 0, row)?;
        let data = m.w.data();
        for (li, (l, g)) in m.layers.iter().zip(&consts.layers).enumerate() {
            let w = &mut kv.work;
            gpu.rms_into(&mut w.h, Some(&w.x), &g.norm1, dm, eps, 0.0)?;
            gpu.project(&l.q.view(data), &w.h, dm, qd, &mut w.q, 0)?;
            gpu.project(&l.k.view(data), &w.h, dm, kvd, &mut w.k, 0)?;
            gpu.project(&l.v.view(data), &w.h, dm, kvd, &mut w.v, 0)?;
            if let Some([bq, bk, bv]) = &g.bias {
                gpu.add(&mut w.q, bq, None, qd)?;
                gpu.add(&mut w.k, bk, None, kvd)?;
                gpu.add(&mut w.v, bv, None, kvd)?;
            }
            if let Some(norm) = &g.q_norm {
                gpu.rms_into(&mut w.q, None, norm, hd, eps, 0.0)?;
            }
            if let Some(norm) = &g.k_norm {
                gpu.rms_into(&mut w.k, None, norm, hd, eps, 0.0)?;
            }
            gpu.rope_half(&mut w.q, &w.cos, &w.sin, hd)?;
            gpu.cache_kv(kv, li, p, hd)?;
            gpu.attend_one(kv, li, heads, group, hd, p + 1, m.attn_scale)?;
            let w = &mut kv.work;
            gpu.project(&l.o.view(data), &w.attention, qd, dm, &mut w.residual, 0)?;
            gpu.add(&mut w.x, &w.residual, None, dm)?;
            gpu.rms_into(&mut w.h, Some(&w.x), &g.norm2, dm, eps, 0.0)?;
            let Mlp::Dense(f) = &l.mlp else { return Err("expert layer in a GPU step".into()) };
            gpu.project(&f.gate.view(data), &w.h, dm, inner, &mut w.gate, 0)?;
            gpu.project(&f.up.view(data), &w.h, dm, inner, &mut w.up, 0)?;
            gpu.silu_mul(&mut w.gate, &w.up)?;
            gpu.project(&f.down.view(data), &w.gate, inner, dm, &mut w.residual, 0)?;
            gpu.add(&mut w.x, &w.residual, None, dm)?;
        }
        let w = &mut kv.work;
        let logits_at = 2 * layers * kvd;
        let logits_len = logits.as_ref().map_or(0, |l| l.len());
        if logits_len != 0 {
            gpu.rms_into(&mut w.h, Some(&w.x), &consts.norm, dm, eps, 0.0)?;
            let head = m.head.as_ref().unwrap_or(&m.embed);
            gpu.project(&head.view(data), &w.h, dm, logits_len, &mut w.output, logits_at)?;
        }
        gpu.read_decode_output(w, logits_at + logits_len)?;
        drop(gpu);
        if let Some(lg) = logits {
            lg.copy_from_slice(&w.host[logits_at..logits_at + logits_len]);
        }
        for li in 0..layers {
            self.k[li].push(&w.host[li * 2 * kvd..][..kvd], hd);
            self.v[li].push(&w.host[(li * 2 + 1) * kvd..][..kvd], hd);
        }
        kv.len = p + 1;
        self.pos += 1;
        Ok(())
    }

    /// Feed one input row `[hidden]` at the next position. When `logits` is
    /// given, `[vocab]`, it receives the scores for the following token.
    ///
    /// Takes a row, not a token id, so image and audio encoders can feed the
    /// decoder later without changing it.
    #[cfg_attr(not(any(target_os = "linux", target_os = "windows", target_os = "macos")), allow(unused_mut))]
    pub fn step(&mut self, row: &[f32], mut logits: Option<&mut [f32]>) -> Result<()> {
        if row.len() != self.m.cfg.hidden_size {
            return Err(format!("expected {} input values, received {}", self.m.cfg.hidden_size, row.len()));
        }
        if logits.as_ref().is_some_and(|out| out.len() > self.m.cfg.vocab_size) {
            return Err(format!("at most {} logits can be returned", self.m.cfg.vocab_size));
        }
        if self.pos >= self.max_ctx {
            return Err(format!("context is full at {} tokens", self.max_ctx));
        }
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
        if self.m.gpu_step && self.calib.is_none() && self.taps.is_none()
            && self.k.first().is_none_or(|cache| matches!(cache, Cache::F32(_)))
            && crate::device::has_gpu()
        {
            match self.step_gpu(row, logits.as_deref_mut()) {
                Ok(()) => return Ok(()),
                Err(e) => {
                    self.kv_gpu = None;
                    if crate::device::gpu_required() {
                        return Err(format!("GPU step failed: {e}"));
                    }
                    eprintln!("GPU step failed ({e}); continuing on the CPU");
                }
            }
        }
        let Self { m, pos, k, v, k_new, v_new, x, h, q, att, o, mix, route, route_ahead, guessed, gate, up, scores, cos, sin, xi, calib, taps, .. } = self;
        let streaming = m.streaming.load(Ordering::Relaxed);
        *guessed = [usize::MAX; MAX_EXPERTS_PER_TOKEN];
        let mut record = |slot: usize, x: &[f32]| {
            if let Some(c) = calib.as_mut() {
                c.add(slot, x);
            }
        };
        let c = &m.cfg;
        let heads = c.num_attention_heads;
        let (hd, kvd) = (c.head_dim(), c.kv_dim());
        let group = heads / c.num_key_value_heads;
        let (scale, half) = (m.attn_scale, m.inv_freq[0].len());
        let p = *pos;
        m.rotation(p, cos, sin);
        // Feed-forward block: out = down(act(gate(x)) * up(x)). Leaves the input
        // of `down`, which calibration records, in `gate`.
        let ffn = |f: &Ffn, x: &[f32], gate: &mut [f32], up: &mut [f32], out: &mut [f32], xi: &mut Scratch| {
            m.matvec(&f.gate, x, gate, xi);
            m.matvec(&f.up, x, up, xi);
            gate_times_up(gate, up, m.gelu);
            m.matvec(&f.down, gate, out, xi);
        };

        x.copy_from_slice(row);
        tap(taps, 0, x);
        for (li, (l, (kc, vc))) in m.layers.iter().zip(k.iter_mut().zip(v.iter_mut())).enumerate() {
            rmsnorm(x, &l.norm1, c.rms_norm_eps, h);
            record(li * 4 + ATTN_IN, h);
            m.matvec(&l.q, h, q, xi);
            m.matvec(&l.k, h, k_new, xi);
            m.matvec(&l.v, h, v_new, xi);
            // The same additions, in the same order, as `prefill_chunk` makes.
            if let Some([bq, bk, bv]) = &l.qkv_bias {
                add(q, bq);
                add(k_new, bk);
                add(v_new, bv);
            }
            // Qwen3 normalizes each head of the query and key before rotating.
            if let Some(w) = &l.q_norm {
                q.chunks_exact_mut(hd).for_each(|head| rmsnorm_in_place(head, w, c.rms_norm_eps));
            }
            if let Some(w) = &l.k_norm {
                k_new.chunks_exact_mut(hd).for_each(|head| rmsnorm_in_place(head, w, c.rms_norm_eps));
            }
            let (cos, sin) = (&cos[l.rope * half..][..half], &sin[l.rope * half..][..half]);
            rope(q, hd, cos, sin);
            rope(k_new, hd, cos, sin);
            kc.push(k_new, hd);
            vc.push(v_new, hd);

            // The new token attends over every cached position, itself
            // included; from `first` on in a windowed layer. Heads are independent, so with a long cache they are
            // spread over the threads; this was measured at nearly half of
            // generation time when left on one thread.
            att.fill(0.0);
            let (kc, vc, q) = (&*kc, &*vc, &*q);
            let first = (p + 1).saturating_sub(l.window);
            let one_head = |head: usize, out: &mut [f32], scores: &mut [f32]| {
                let kv_head = head / group;
                let qh = &q[head * hd..][..hd];
                for (j, s) in scores.iter_mut().enumerate() {
                    *s = kc.dot(first + j, kv_head, kvd, qh) * scale;
                }
                softmax(scores);
                for (j, &s) in scores.iter().enumerate() {
                    vc.add_to(first + j, kv_head, kvd, s, out);
                }
            };
            if m.pool.threads() == 1 || heads * (p + 1 - first) * hd < ATTENTION_PAR_MIN {
                att.chunks_exact_mut(hd).enumerate().for_each(|(head, out)| one_head(head, out, &mut scores[..p + 1 - first]));
            } else {
                m.pool.for_each_row(att, hd, &|head, out| {
                    ATTENTION_SCORES.with(|scores| {
                        let mut scores = scores.borrow_mut();
                        scores.resize(p + 1 - first, 0.0);
                        one_head(head, out, &mut scores);
                    });
                });
            }
            record(li * 4 + ATTN_OUT_IN, att);
            m.matvec(&l.o, att, o, xi);
            if let Some(w) = &l.post_attn {
                rmsnorm_in_place(o, w, c.rms_norm_eps);
            }
            add(x, o);

            rmsnorm(x, &l.norm2, c.rms_norm_eps, h);
            match &l.mlp {
                Mlp::Dense(f) => {
                    record(li * 4 + MLP_IN, h);
                    let inner = c.intermediate_size;
                    ffn(f, h, &mut gate[..inner], &mut up[..inner], o, xi);
                    record(li * 4 + MLP_OUT_IN, &gate[..inner]);
                    if let Some(w) = &l.post_mlp {
                        rmsnorm_in_place(o, w, c.rms_norm_eps);
                    }
                    add(x, o);
                }
                Mlp::Experts { router, experts } => {
                    // Score every expert, keep the best few, and mix their
                    // outputs by score. Only the chosen experts are computed.
                    m.matvec(router, h, route, xi);
                    softmax(route);
                    let inner = c.moe_intermediate_size;
                    let top_k = c.num_experts_per_tok;
                    let mut chosen = [usize::MAX; MAX_EXPERTS_PER_TOKEN];
                    choose(route, &mut chosen[..top_k]);
                    if streaming {
                        // Ask for every chosen expert before computing the
                        // first, so missing ones are read side by side.
                        chosen[..top_k].iter().filter_map(|&e| experts[e].span()).for_each(|span| m.w.will_need(&span));
                        m.hits.fetch_add(chosen[..top_k].iter().filter(|e| guessed[..top_k].contains(e)).count(), Ordering::Relaxed);
                        // Guess the next layer's experts by running its router
                        // on this layer's input, which is close to what it
                        // will see, and ask for those too. They are read
                        // while this layer computes.
                        *guessed = [usize::MAX; MAX_EXPERTS_PER_TOKEN];
                        if let Some(Mlp::Experts { router: next_router, experts: next_experts }) = m.layers.get(li + 1).map(|l| &l.mlp) {
                            m.matvec(next_router, h, route_ahead, xi);
                            choose(route_ahead, &mut guessed[..top_k]);
                            guessed[..top_k].iter().filter_map(|&e| next_experts[e].span()).for_each(|span| m.w.will_need(&span));
                            m.guesses.fetch_add(top_k, Ordering::Relaxed);
                        }
                    }
                    let mut total = 0.0;
                    mix.fill(0.0);
                    for &best in &chosen[..top_k] {
                        total += route[best];
                        ffn(&experts[best], h, &mut gate[..inner], &mut up[..inner], o, xi);
                        mix.iter_mut().zip(o.iter()).for_each(|(a, &b)| *a += route[best] * b);
                    }
                    // With normalization the kept scores are rescaled to sum to one.
                    let rescale = if c.norm_topk_prob && total > 0.0 { 1.0 / total } else { 1.0 };
                    x.iter_mut().zip(mix.iter()).for_each(|(a, &b)| *a += rescale * b);
                }
            }
            tap(taps, li + 1, x);
        }
        *pos += 1;
        if logits.is_some() || calib.is_some() {
            rmsnorm(x, &m.norm, c.rms_norm_eps, h);
            if let Some(c) = calib.as_mut() {
                c.add(m.layers.len() * 4, h);
                c.steps += 1;
            }
        }
        if let Some(logits) = logits {
            m.logits(h, logits, xi);
        }
        Ok(())
    }
}

/// Keep `rows` if hidden state `index` is one of the taps asked for.
fn tap(taps: &mut Option<(Vec<usize>, Vec<Vec<f32>>)>, index: usize, rows: &[f32]) {
    if let Some((want, kept)) = taps {
        if let Some(slot) = want.iter().position(|&i| i == index) {
            kept.resize(want.len(), Vec::new());
            kept[slot].extend_from_slice(rows);
        }
    }
}

/// The inner step of a feed-forward block, in place: `gate = act(gate) * up`,
/// with SiLU, or the tanh form of GELU that Gemma uses.
fn gate_times_up(gate: &mut [f32], up: &[f32], gelu: bool) {
    if gelu {
        let c = (2.0 / std::f32::consts::PI).sqrt();
        gate.iter_mut().zip(up).for_each(|(g, &u)| *g = 0.5 * *g * (1.0 + (c * (*g + 0.044715 * *g * *g * *g)).tanh()) * u);
    } else {
        gate.iter_mut().zip(up).for_each(|(g, &u)| *g = *g / (1.0 + (-*g).exp()) * u);
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Eight running sums let the compiler use vector instructions.
    let mut acc = [0f32; 8];
    let (ac, bc) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ac.remainder().iter().zip(bc.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ac.zip(bc) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Fill `chosen` with the indices of the highest scores, best first. The
/// lower index wins a tie.
fn choose(scores: &[f32], chosen: &mut [usize]) {
    for pick in 0..chosen.len() {
        chosen[pick] = (0..scores.len()).filter(|e| !chosen[..pick].contains(e)).fold(usize::MAX, |b, e| {
            if b == usize::MAX || scores[e] > scores[b] { e } else { b }
        });
    }
}

fn rmsnorm_in_place(x: &mut [f32], weight: &[f32], eps: f32) {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter_mut().zip(weight).for_each(|(v, w)| *v = *v * inv * w);
}

fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * inv * w;
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// Rotate every head of one row in place. Pairs are (i, i + half), the
/// layout Hugging Face Llama models use, where `half` is the number of
/// angles given: usually head_dim / 2, fewer when a model (Phi-4-mini)
/// rotates only the start of each head and leaves the rest as it is.
fn rope(row: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for head in row.chunks_exact_mut(head_dim) {
        let (a, b) = head.split_at_mut(half);
        for i in 0..half {
            let (x1, x2) = (a[i], b[i]);
            a[i] = x1 * cos[i] - x2 * sin[i];
            b[i] = x2 * cos[i] + x1 * sin[i];
        }
    }
}
