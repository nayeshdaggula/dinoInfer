//! Where matrix products run: the CPU, or an NVIDIA GPU when one is found.
//!
//! The choice is made once, when the first product asks: `DINO_DEVICE` or
//! `--device` says `auto` (the default), `cpu` or `gpu`. With `auto` a GPU is
//! used if the CUDA driver loads and a device answers; otherwise everything
//! stays on the CPU. Nothing about CUDA is needed to build or run the
//! program: the driver and cuBLAS are looked for when the program starts.
//! Phones and Apple devices have no CUDA path; there the CPU (with Apple's
//! Accelerate where present) does the work.
//!
//! Only many-input products come here: a diffusion step, a decoder
//! convolution, a chunk of prompt. Weights from a model file stay on the GPU
//! in their stored (quantized) form after first use and are turned into f32
//! there, a matrix at a time, just before the product. They are dropped from
//! the GPU when their file is closed.

use crate::quant::Bits;
use std::sync::atomic::{AtomicU8, Ordering};

/// A weight matrix as stored, `[n_out, n_in]`.
// Read only by the CUDA path, which Apple and phone builds do not have.
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))]
pub enum Weights<'a> {
    /// Quantized blocks as in the file: integers `q`, block headers `s`, and
    /// calibration factors per input column if any.
    /// `rot`: rotation block, 0 when not rotated (see `quant::rotate_row`).
    Quant { bits: Bits, q: &'a [u8], s: &'a [u8], col: Option<&'a [f32]>, rot: usize },
    F32(&'a [f32]),
}

/// Time spent in GPU products and attention, in nanoseconds, for
/// `DINO_PROFILE` lines.
pub static GPU_NANOS: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// `--device`: 0 auto, 1 cpu, 2 gpu.
static CHOICE: AtomicU8 = AtomicU8::new(u8::MAX);

/// Set the device choice from the command line, before any product runs.
pub fn choose(name: &str) -> Result<(), String> {
    let v = match name {
        "auto" => 0,
        "cpu" => 1,
        "gpu" => 2,
        other => return Err(format!("unknown device {other}; use auto, cpu or gpu")),
    };
    check_backend(v)?;
    CHOICE.store(v, Ordering::Relaxed);
    Ok(())
}

fn check_backend(want: u8) -> Result<(), String> {
    if want == 2 && !cfg!(any(target_os = "linux", target_os = "windows", target_os = "macos")) {
        return Err("GPU inference needs NVIDIA CUDA (Linux, Windows) or Metal (macOS); this build has neither".into());
    }
    Ok(())
}

/// Reject an explicit GPU request on builds that have no GPU backend.
pub fn validate_choice() -> Result<(), String> {
    check_backend(choice())
}

fn choice() -> u8 {
    match CHOICE.load(Ordering::Relaxed) {
        u8::MAX => match std::env::var("DINO_DEVICE").as_deref() {
            Ok("cpu") => 1,
            Ok("gpu") => 2,
            Ok(_) => 0,
            // Tests hold the CPU kernels to bit-for-bit results; the GPU is
            // checked by tests that ask for it.
            Err(_) if cfg!(test) => 1,
            Err(_) => 0,
        },
        v => v,
    }
}

#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
pub(crate) fn gpu_required() -> bool {
    choice() == 2
}

/// Most GPU memory seen in use so far, in bytes, and the GPU's total; `None`
/// without a GPU. Sampled with `note_memory`, so short peaks between samples
/// are missed. The GPU may be shared, so this counts other programs too.
pub fn gpu_memory() -> Option<(u64, u64)> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    return cuda::memory();
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    None
}

/// Take a sample for `gpu_memory`.
pub fn note_memory() {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    cuda::note_memory();
}

/// Whether products go to a GPU.
pub fn has_gpu() -> bool {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    return cuda::is_available();
    #[cfg(target_os = "macos")]
    return metal::is_available();
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    false
}

/// What does the work, in a few words, for progress lines.
pub fn describe() -> String {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if let Some(name) = cuda::name() {
        return format!("GPU ({name})");
    }
    #[cfg(target_os = "macos")]
    if let Some(name) = metal::name() {
        return format!("GPU ({name})");
    }
    "CPU".into()
}

/// `y = x * W^T` for `n` input rows, on the GPU if one is in use: `x` is
/// `[n, n_in]`, `y` is `[n, n_out]`. `keep` says the weights live as long as
/// their weight file and may stay on the GPU. Returns false, touching
/// nothing, when the CPU should do it.
pub fn matmul(w: Weights, n_in: usize, n_out: usize, x: &[f32], y: &mut [f32], keep: bool) -> bool {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    return cuda::matmul(w, n_in, n_out, x, y, keep);
    #[cfg(target_os = "macos")]
    {
        let _ = keep; // weights are read where they are mapped
        metal::matmul(w, n_in, n_out, x, y)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        let _ = (w, n_in, n_out, x, y, keep);
        false
    }
}

/// Self-attention of one sequence of `n` rows, every row attending to every
/// row, on the GPU if one is in use. `q` is `[n, heads * hd]`, `k` and `v`
/// `[n, kv_heads * hd]` (each key head shared by `heads / kv_heads` query
/// heads), `out` `[n, heads * hd]`. Returns false, touching nothing, when
/// the CPU should do it.
pub fn attention(q: &[f32], k: &[f32], v: &[f32], n: usize, heads: usize, kv_heads: usize, hd: usize, scale: f32, out: &mut [f32]) -> bool {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    return cuda::attention(q, k, v, n, heads, kv_heads, hd, scale, out);
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (q, k, v, n, heads, kv_heads, hd, scale, out);
        false
    }
}

/// Same-size convolution (zero padding, kernel 1 or 3) of planes `x`
/// `[cin, h, w]` with weights `[cout, cin, k, k]` and biases, on the GPU if
/// one is in use: `[cout, h, w]`, or `None` for the CPU to do it.
#[allow(clippy::too_many_arguments)]
pub fn conv2d(x: &[f32], wt: &[f32], bias: &[f32], cin: usize, cout: usize, k: usize, h: usize, w: usize) -> Option<Vec<f32>> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if has_gpu() {
        match cuda::conv2d(x, wt, bias, cin, cout, k, h, w) {
            Ok(y) => return Some(y),
            Err(e) => eprintln!("GPU convolution failed ({e}); using the CPU for it"),
        }
    }
    let _ = (x, wt, bias, cin, cout, k, h, w);
    None
}

/// A weight file at `start..start + len` in memory is being closed: drop
/// any of its matrices from the GPU, so no later file at the same address
/// is mistaken for it.
pub fn forget(start: usize, len: usize) {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    cuda::forget(start, len);
    #[cfg(target_os = "macos")]
    metal::forget(start, len);
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    let _ = (start, len);
}

/// A weight file was mapped at `start..start + len`: on Apple GPUs it is
/// read where it lies, with no copy.
pub fn register(start: usize, len: usize) {
    #[cfg(target_os = "macos")]
    metal::register(start, len);
    let _ = (start, len);
}

#[cfg(target_os = "macos")]
#[path = "metal.rs"]
mod metal;
#[cfg(target_os = "macos")]
pub(crate) use metal::{lock_decode, Buf, Kv};

/// Operations on values kept on the GPU, for running whole blocks there.
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(unused_imports)] // used by the program's image path, not by the library
pub(crate) use cuda::{Kv, lock_decode};
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(unused_imports)] // used by the program's image path, not by the library
pub use cuda::{add, attention_buf, attention_planes, conv_buf, copy, double_planes, download, linear, modulate, rms, rms_channels, rope, sigmoid_mul, silu, silu_mul, upload, Buf};

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod cuda {
    use super::{choice, Weights};
    use crate::quant::Bits;
    use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, StridedBatchedConfig};
    use cudarc::cublas::sys::cublasOperation_t;
    use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtrMut, LaunchConfig, PushKernelArg};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    /// Turns stored blocks of 32 weights into f32, one thread per weight.
    /// The same arithmetic as `quant::dequantize_row`.
    const KERNELS: &str = r#"
extern "C" __global__ void dequant(float* w, const unsigned char* q, const unsigned char* s,
                                   const float* col, int has_col, int n_in, long long count, int kind) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    long long b = i >> 5;
    int j = (int)(i & 31);
    unsigned int h = (unsigned int)s[2 * b] | ((unsigned int)s[2 * b + 1] << 8);
    float v;
    if (kind == 4) {
        unsigned char byte = q[b * 16 + (j & 15)];
        float level = (float)(j < 16 ? (byte & 15) : (byte >> 4));
        float scale = exp2f((float)(h & 1023) / 32.0f - 26.0f);
        v = scale * (level - (float)(h >> 10) * 0.25f);
    } else if (kind == 2 || kind == 3) {
        int part = j >> 3;
        int lane = j & 7;
        const unsigned char* block = q + b * (kind == 3 ? 12 : 8);
        int level = (block[lane] >> (2 * part)) & 3;
        if (kind == 3) level |= ((block[8 + part] >> lane) & 1) << 2;
        float scale = exp2f((float)(h & 1023) / 32.0f - 26.0f);
        v = scale * ((float)level - (float)(h >> 10) * 0.25f);
    } else {
        v = __uint_as_float(h << 16) * (float)(signed char)q[i];
    }
    if (has_col) v *= col[i % n_in];
    w[i] = v;
}

// Undo `quant::rotate_row` on each `b`-wide stretch of every row: one block
// per stretch, an in-place Walsh-Hadamard transform in shared memory, then
// the normalization and the column's sign flip.
extern "C" __global__ void unrotate(float* w, int n_in, int b) {
    __shared__ float buf[4096];
    int parts = n_in / b;
    long long row = blockIdx.x / parts;
    int part = blockIdx.x % parts;
    float* x = w + row * n_in + (long long)part * b;
    for (int j = threadIdx.x; j < b; j += blockDim.x) buf[j] = x[j];
    __syncthreads();
    for (int h = 1; h < b; h <<= 1) {
        for (int t = threadIdx.x; t < b / 2; t += blockDim.x) {
            int i = (t / h) * 2 * h + (t % h);
            float a = buf[i], c = buf[i + h];
            buf[i] = a + c;
            buf[i + h] = a - c;
        }
        __syncthreads();
    }
    float norm = rsqrtf((float)b);
    for (int j = threadIdx.x; j < b; j += blockDim.x) {
        unsigned int k = (unsigned int)(part * b + j);
        float sign = ((k * 0x9E3779B1u) >> 31) ? -1.0f : 1.0f;
        x[j] = buf[j] * norm * sign;
    }
}

// Softmax of each row of `s` in place, one block of 256 threads per row.
extern "C" __global__ void softmax_rows(float* s, int n) {
    float* row = s + (long long)blockIdx.x * n;
    __shared__ float red[256];
    float m = -3.402823466e+38f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, row[j]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) { float e = expf(row[j] - m); row[j] = e; sum += e; }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
        __syncthreads();
    }
    float inv = 1.0f / red[0];
    for (int j = threadIdx.x; j < n; j += blockDim.x) row[j] *= inv;
}

// RMS norm of each `dim`-wide row, gain 1 + w; one block of 256 per row.
// `out` may be `x`.
extern "C" __global__ void rms(float* out, const float* x, const float* w, int dim, float eps, float plus) {
    const float* row = x + (long long)blockIdx.x * dim;
    float* o = out + (long long)blockIdx.x * dim;
    __shared__ float red[256];
    float s = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) s += row[j] * row[j];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / dim + eps);
    for (int j = threadIdx.x; j < dim; j += blockDim.x) o[j] = row[j] * inv * (plus + w[j]);
}

// Rotation of each head's first `half` values with the next `half`, as
// language models here lay it out: (a, b) -> (a cos - b sin, b cos + a sin).
extern "C" __global__ void rope_half(float* x, const float* cs, const float* sn, int hd, int half, long long total) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    long long head = t / half;
    int i = (int)(t % half);
    float* h = x + head * hd;
    float a = h[i], b = h[half + i];
    h[i] = a * cs[i] - b * sn[i];
    h[half + i] = b * cs[i] + a * sn[i];
}

// Rotate the new keys while writing them and the values to both cache copies.
// The mirror is packed across layers for the single readback at the end.
extern "C" __global__ void cache_kv(float* kd, float* vd, float* mirror, const float* k, const float* v,
                                   const float* cs, const float* sn, int hd, int half, int kvd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kvd) return;
    int col = i % hd;
    float key = k[i];
    if (col < half) {
        key = key * cs[col] - k[i + half] * sn[col];
    } else if (col < 2 * half) {
        int at = col - half;
        key = key * cs[at] + k[i - half] * sn[at];
    }
    kd[i] = mirror[i] = key;
    vd[i] = mirror[kvd + i] = v[i];
}

// One query per head against `len` cached positions; one block per head.
extern "C" __global__ void attend_one(float* out, const float* q, const float* kc, const float* vc, float* scores,
                                      int group, int hd, int kvd, int len, int stride, float scale) {
    int head = blockIdx.x, kvh = head / group;
    const float* qh = q + (long long)head * hd;
    float* s = scores + (long long)head * stride;
    __shared__ float red[256];
    float m = -3.402823466e+38f;
    for (int j = threadIdx.x; j < len; j += blockDim.x) {
        const float* kr = kc + (long long)j * kvd + kvh * hd;
        float d = 0.0f;
        for (int t = 0; t < hd; t++) d += qh[t] * kr[t];
        d *= scale;
        s[j] = d;
        m = fmaxf(m, d);
    }
    red[threadIdx.x] = m;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = threadIdx.x; j < len; j += blockDim.x) { float e = expf(s[j] - m); s[j] = e; sum += e; }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
        __syncthreads();
    }
    float inv = 1.0f / red[0];
    for (int t = threadIdx.x; t < hd; t += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < len; j++) acc += s[j] * vc[(long long)j * kvd + kvh * hd + t];
        out[(long long)head * hd + t] = acc * inv;
    }
}

extern "C" __global__ void modulate(float* h, const float* scale, const float* shift, int dim, long long total) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int d = (int)(i % dim);
    h[i] = (1.0f + scale[d]) * h[i] + shift[d];
}

extern "C" __global__ void add(float* x, const float* y, const float* gate, int has_gate, int dim, long long total) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    x[i] += has_gate ? gate[i % dim] * y[i] : y[i];
}

extern "C" __global__ void silu_mul(float* g, const float* u, long long total) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = g[i];
    g[i] = v / (1.0f + expf(-v)) * u[i];
}

extern "C" __global__ void sigmoid_mul(float* a, const float* gate, long long total) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    a[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

// Adjacent pairs rotated: (a, b) -> (a cos - b sin, b cos + a sin).
extern "C" __global__ void rope(float* x, const float* cs, const float* sn, int width, int hd, long long pairs) {
    long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) return;
    long long i = 2 * p;
    long long t = i / width;
    int c = (int)(i % hd);
    long long at = t * hd + c;
    float a = x[i], b = x[i + 1];
    x[i] = a * cs[at] - b * sn[at];
    x[i + 1] = b * cs[at + 1] + a * sn[at + 1];
}

// Neighbourhoods of output pixels p0.. p0 + np of a same-size convolution,
// laid out [cin * k * k][np]: column p holds pixel p0 + p's inputs.
extern "C" __global__ void im2col(float* col, const float* x, int cin, int h, int w, int k, long long p0, long long np) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)cin * k * k * np) return;
    long long kk = idx / np, p = idx % np + p0;
    int i = (int)(kk / (k * k)), r = (int)(kk % (k * k));
    int ky = r / k, kx = r % k, pad = k / 2;
    int sy = (int)(p / w) + ky - pad, sx = (int)(p % w) + kx - pad;
    col[idx] = (sy >= 0 && sy < h && sx >= 0 && sx < w) ? x[((long long)i * h + sy) * w + sx] : 0.0f;
}

// Per pixel of `c` planes: divide by the channel vector's length, times
// sqrt(c) and a gain per channel (the VAE's RMS norm), in place.
extern "C" __global__ void rms_channels(float* x, const float* gamma, int c, long long plane) {
    long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= plane) return;
    float s = 0.0f;
    for (int i = 0; i < c; i++) { float v = x[i * plane + p]; s += v * v; }
    float k = sqrtf((float)c) / fmaxf(sqrtf(s), 1e-12f);
    for (int i = 0; i < c; i++) x[i * plane + p] *= k * gamma[i];
}

extern "C" __global__ void silu(float* x, long long total) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = x[i];
    x[i] = v / (1.0f + expf(-v));
}

// Nearest-neighbour doubling of planes [c][h][w] into [c][2h][2w].
extern "C" __global__ void double_planes(float* out, const float* x, int h, int w, long long total) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    long long ow = 2 * w, oplane = 4LL * h * w;
    long long ch = i / oplane, r = (i % oplane) / ow, col = i % ow;
    out[i] = x[(ch * h + r / 2) * w + col / 2];
}

extern "C" __global__ void bias_planes(float* y, const float* b, long long plane, long long total) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    y[i] += b[i / plane];
}
"#;

    /// Kernels in `Gpu::ops`, by position.
    const NAMES: [&str; 15] = ["rms", "modulate", "add", "silu_mul", "sigmoid_mul", "rope", "im2col", "bias_planes", "unrotate", "rms_channels", "silu", "double_planes", "rope_half", "attend_one", "cache_kv"];
    const CACHE_KV: usize = 14;
    const ROPE_HALF: usize = 12;
    const ATTEND_ONE: usize = 13;
    const RMS_CHANNELS: usize = 9;
    const SILU: usize = 10;
    const DOUBLE: usize = 11;
    const UNROTATE: usize = 8;
    const IM2COL: usize = 6;
    const BIAS_PLANES: usize = 7;
    const RMS: usize = 0;
    const MODULATE: usize = 1;
    const ADD: usize = 2;
    const SILU_MUL: usize = 3;
    const SIGMOID_MUL: usize = 4;
    const ROPE: usize = 5;

    enum Resident {
        Quant { q: CudaSlice<u8>, s: CudaSlice<u8>, col: Option<CudaSlice<f32>> },
    }

    pub(crate) struct Gpu {
        name: String,
        ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        blas: CudaBlas,
        dequant: CudaFunction,
        softmax: CudaFunction,
        ops: Vec<CudaFunction>,
        /// Attention's buffers: queries, keys, values, scores, output.
        att: [Option<CudaSlice<f32>>; 5],
        /// Weights kept on the GPU, by the address of their integers.
        resident: HashMap<usize, (usize, Resident)>,
        /// Weights kept already turned into f32, for products with one
        /// input (generating text), where turning a whole matrix into f32
        /// for every token would take longer than the product.
        dense: HashMap<usize, CudaSlice<f32>>,
        /// Bytes they take, and the most they may.
        used: usize,
        budget: usize,
        /// Working buffers, grown as needed: weights as f32, inputs, outputs.
        w: Option<CudaSlice<f32>>,
        x: Option<CudaSlice<f32>>,
        y: Option<CudaSlice<f32>>,
    }

    static GPU: OnceLock<Option<Mutex<Gpu>>> = OnceLock::new();

    fn gpu() -> Option<&'static Mutex<Gpu>> {
        GPU.get_or_init(|| {
            let want = choice();
            if want == 1 {
                return None;
            }
            match open() {
                Ok(g) => Some(Mutex::new(g)),
                // Asked for by name: running on the CPU instead would
                // hide the failure (and pass a test that meant the GPU).
                Err(e) if want == 2 => panic!("--device gpu: no usable GPU: {e}"),
                Err(e) => {
                    // A GPU that is present but unusable is worth a line;
                    // a machine without the driver is not.
                    if !e.contains("not found") {
                        eprintln!("GPU not used ({e}); running on the CPU");
                    }
                    None
                }
            }
        })
        .as_ref()
    }

    static PEAK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    pub fn note_memory() {
        if let Some(g) = GPU.get().and_then(Option::as_ref) {
            if let Ok((free, total)) = g.lock().unwrap_or_else(std::sync::PoisonError::into_inner).ctx.mem_get_info() {
                PEAK.fetch_max((total - free) as u64, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    pub fn memory() -> Option<(u64, u64)> {
        let g = GPU.get().and_then(Option::as_ref)?;
        let total = g.lock().unwrap_or_else(std::sync::PoisonError::into_inner).ctx.mem_get_info().ok()?.1 as u64;
        Some((PEAK.load(std::sync::atomic::Ordering::Relaxed), total))
    }

    pub(super) fn is_available() -> bool {
        gpu().is_some()
    }

    pub fn name() -> Option<String> {
        gpu().map(|g| g.lock().unwrap_or_else(std::sync::PoisonError::into_inner).name.clone())
    }

    /// Load the driver and set up device 0. Loading a library that is not
    /// there panics inside cudarc; that is caught and means "no GPU".
    fn open() -> Result<Gpu, String> {
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let opened = std::panic::catch_unwind(|| -> Result<Gpu, String> {
            let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
            let name = ctx.name().map_err(|e| e.to_string())?;
            let (free, _) = ctx.mem_get_info().map_err(|e| e.to_string())?;
            let stream = ctx.default_stream();
            // SAFETY: all device operations and frees use this same stream,
            // so its queue orders buffer accesses and tracks their lifetimes.
            unsafe { ctx.disable_event_tracking() };
            let blas = CudaBlas::new(stream.clone()).map_err(|e| e.to_string())?;
            let ptx = cudarc::nvrtc::compile_ptx(KERNELS).map_err(|e| e.to_string())?;
            let module = ctx.load_module(ptx).map_err(|e| e.to_string())?;
            let dequant = module.load_function("dequant").map_err(|e| e.to_string())?;
            let softmax = module.load_function("softmax_rows").map_err(|e| e.to_string())?;
            let ops = NAMES.iter().map(|n| module.load_function(n).map_err(|e| e.to_string())).collect::<Result<Vec<_>, _>>()?;
            // Room for working buffers (the largest matrix as f32, inputs
            // and outputs) is left; the rest may hold weights.
            let budget = free.saturating_sub(3 << 30);
            Ok(Gpu { name, ctx: ctx.clone(), stream, blas, dequant, softmax, ops, att: [None, None, None, None, None], resident: HashMap::new(), dense: HashMap::new(), used: 0, budget, w: None, x: None, y: None })
        });
        std::panic::set_hook(hook);
        opened.unwrap_or_else(|_| Err("the CUDA driver or a CUDA library was not found".into()))
    }

    /// A buffer of at least `n` values, reusing `slot` when it is big enough.
    fn grow(stream: &Arc<CudaStream>, slot: &mut Option<CudaSlice<f32>>, n: usize) -> Result<(), String> {
        if slot.as_ref().is_none_or(|b| b.len() < n) {
            *slot = None; // free the old one first
            *slot = Some(stream.alloc_zeros::<f32>(n.max(1)).map_err(|e| e.to_string())?);
        }
        Ok(())
    }

    pub fn matmul(w: Weights, n_in: usize, n_out: usize, x: &[f32], y: &mut [f32], keep: bool) -> bool {
        let Some(gpu) = gpu() else { return false };
        let n = x.len() / n_in.max(1);
        if n == 0 || x.len() != n * n_in || y.len() != n * n_out {
            return false;
        }
        let start = std::time::Instant::now();
        let mut g = gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut done = g.product(&w, n_in, n_out, x, y, keep);
        // Out of memory (other programs share the GPU, or the cache grew
        // too far): drop every cached weight and try once more.
        if done.as_ref().is_err_and(|e| e.contains("OUT_OF_MEMORY")) {
            g.clear_cached_weights();
            done = g.product(&w, n_in, n_out, x, y, keep);
        }
        super::GPU_NANOS[0].fetch_add(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        match done {
            Ok(()) => true,
            Err(e) => {
                // A failure here leaves `y` untouched; the CPU does it instead.
                eprintln!("GPU product failed ({e}); using the CPU for it");
                false
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention(q: &[f32], k: &[f32], v: &[f32], n: usize, heads: usize, kv_heads: usize, hd: usize, scale: f32, out: &mut [f32]) -> bool {
        let Some(gpu) = gpu() else { return false };
        let (qd, kvd) = (heads * hd, kv_heads * hd);
        if n == 0 || kv_heads == 0 || heads % kv_heads != 0 || q.len() != n * qd || k.len() != n * kvd || v.len() != n * kvd || out.len() != n * qd {
            return false;
        }
        let start = std::time::Instant::now();
        let mut g = gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let done = g.attend_host(q, k, v, n, heads, kv_heads, hd, scale, out);
        super::GPU_NANOS[1].fetch_add(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        match done {
            Ok(()) => true,
            Err(e) => {
                eprintln!("GPU attention failed ({e}); using the CPU for it");
                false
            }
        }
    }

    pub fn forget(start: usize, len: usize) {
        let Some(gpu) = GPU.get().and_then(Option::as_ref) else { return };
        let mut g = gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let gone: Vec<usize> = g.resident.keys().chain(g.dense.keys()).copied().filter(|k| (start..start + len).contains(k)).collect();
        for k in gone {
            if let Some((bytes, _)) = g.resident.remove(&k) {
                g.used -= bytes;
            }
            if let Some(d) = g.dense.remove(&k) {
                g.used -= d.len() * 4;
            }
        }
    }

    /// `y = x * W^T` with the weights already in `w`, all on the GPU: `x` is
    /// `[n, n_in]`, `y` is `[n, n_out]`, both row-major. cuBLAS is
    /// column-major, so it computes `y^T = W^T(op T) * x^T`.
    fn gemm(blas: &CudaBlas, w: &CudaSlice<f32>, x: &CudaView<f32>, n: usize, n_in: usize, n_out: usize, y: &mut CudaViewMut<f32>) -> Result<(), String> {
        let cfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: n_out as i32,
            n: n as i32,
            k: n_in as i32,
            alpha: 1.0f32,
            lda: n_in as i32,
            ldb: n_in as i32,
            beta: 0.0f32,
            ldc: n_out as i32,
        };
        // SAFETY: `w` holds n_out x n_in weights, `x` n x n_in values and
        // `y` room for n x n_out; the callers size them so.
        unsafe { blas.gemm(cfg, w, x, y) }.map_err(|e| e.to_string())
    }

    /// Attention of one sequence of `n` rows on the GPU. For each group
    /// member `g`, the query heads `kv * group + g` form one strided batch
    /// over the key heads: scores `Q K^T * scale`, softmax along each row,
    /// then `P V` into the output columns of those heads.
    #[allow(clippy::too_many_arguments)]
    fn attend(blas: &CudaBlas, stream: &Arc<CudaStream>, softmax: &CudaFunction, scores: &mut CudaSlice<f32>, q: &CudaView<f32>, k: &CudaView<f32>, v: &CudaView<f32>, o: &mut CudaViewMut<f32>, n: usize, heads: usize, kv_heads: usize, hd: usize, scale: f32) -> Result<(), String> {
        let blas_err = |e: cudarc::cublas::result::CublasError| e.to_string();
        let (qd, kvd, group) = (heads * hd, kv_heads * hd, heads / kv_heads);
        let (n_i, hd_i) = (n as i32, hd as i32);
        for g in 0..group {
            // S^T (n x n, column-major) = K^T(op T) * Q^T, per key head.
            let cfg = StridedBatchedConfig {
                gemm: GemmConfig { transa: cublasOperation_t::CUBLAS_OP_T, transb: cublasOperation_t::CUBLAS_OP_N, m: n_i, n: n_i, k: hd_i, alpha: scale, lda: kvd as i32, ldb: qd as i32, beta: 0.0, ldc: n_i },
                batch_size: kv_heads as i32,
                stride_a: hd as i64,
                stride_b: (group * hd) as i64,
                stride_c: (n * n) as i64,
            };
            let qv = q.slice(g * hd..);
            // SAFETY: every batch reads `n` rows of `hd` values at its offset
            // in the queries and keys and writes an n x n block of `scores`,
            // which holds kv_heads of them.
            unsafe { blas.gemm_strided_batched(cfg, k, &qv, scores) }.map_err(blas_err)?;
            let launch_cfg = LaunchConfig { grid_dim: ((kv_heads * n) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut launch = stream.launch_builder(softmax);
            launch.arg(&mut *scores).arg(&n_i);
            // SAFETY: kv_heads * n rows of n scores each are in `scores`.
            unsafe { launch.launch(launch_cfg) }.map_err(|e| e.to_string())?;
            // O^T (hd x n) = V^T * P^T, into this group's output heads.
            let cfg = StridedBatchedConfig {
                gemm: GemmConfig { transa: cublasOperation_t::CUBLAS_OP_N, transb: cublasOperation_t::CUBLAS_OP_N, m: hd_i, n: n_i, k: n_i, alpha: 1.0, lda: kvd as i32, ldb: n_i, beta: 0.0, ldc: qd as i32 },
                batch_size: kv_heads as i32,
                stride_a: hd as i64,
                stride_b: (n * n) as i64,
                stride_c: (group * hd) as i64,
            };
            let mut ov = o.slice_mut(g * hd..);
            // SAFETY: as above, with the output laid out like the queries.
            unsafe { blas.gemm_strided_batched(cfg, v, &*scores, &mut ov) }.map_err(blas_err)?;
        }
        Ok(())
    }

    impl Gpu {
        fn clear_cached_weights(&mut self) {
            self.resident.clear();
            self.dense.clear();
            self.used = 0;
            self.budget /= 2;
        }

        // A partial set of logits may have cached only the first rows of the
        // head. Reuse a dense copy only when it covers the current product.
        fn prepare_weights(&mut self, w: &Weights, n_in: usize, n_out: usize, keep: bool, cache_dense: bool) -> Result<Option<usize>, String> {
            let key = match w {
                Weights::Quant { q, .. } => Some(q.as_ptr() as usize),
                Weights::F32(_) => None,
            };
            let count = n_in * n_out;
            if key.and_then(|k| self.dense.get(&k)).is_some_and(|d| d.len() >= count) {
                return Ok(key);
            }
            self.weights(w, n_in, n_out, keep)?;
            if let Some(key) = key.filter(|_| keep && cache_dense) {
                let bytes = count * size_of::<f32>();
                let free = self.ctx.mem_get_info().map_or(0, |m| m.0);
                if self.used + bytes <= self.budget && free > bytes + (2 << 30) {
                    let copy = self.stream.clone_dtod(&self.w.as_ref().unwrap().slice(..count)).map_err(derr)?;
                    if let Some(old) = self.dense.insert(key, copy) {
                        self.used -= old.len() * size_of::<f32>();
                    }
                    self.used += bytes;
                    return Ok(Some(key));
                }
            }
            Ok(None)
        }

        /// Put weights `w` into the f32 buffer `self.w`: copied as given, or
        /// turned from stored blocks (kept on the GPU when `keep` and there
        /// is room).
        fn weights(&mut self, w: &Weights, n_in: usize, n_out: usize, keep: bool) -> Result<(), String> {
            let err = |e: cudarc::driver::DriverError| e.to_string();
            let stream = self.stream.clone();
            let count = n_out * n_in;
            grow(&stream, &mut self.w, count)?;
            match w {
                // Only the rows asked for: callers may want fewer than stored.
                &Weights::F32(v) => stream.memcpy_htod(&v[..count], &mut self.w.as_mut().unwrap().slice_mut(..count)).map_err(err),
                &Weights::Quant { bits, q, s, col, rot } => {
                    let key = q.as_ptr() as usize;
                    let bytes = q.len() + s.len() + col.map_or(0, |c| c.len() * 4);
                    let fresh;
                    let parts = match self.resident.get(&key) {
                        Some((_, r)) => r,
                        None => {
                            let r = Resident::Quant {
                                q: stream.clone_htod(q).map_err(err)?,
                                s: stream.clone_htod(s).map_err(err)?,
                                col: col.map(|c| stream.clone_htod(c)).transpose().map_err(err)?,
                            };
                            // Cached while the budget and the GPU's free
                            // memory (shared with other programs) allow.
                            let free = self.ctx.mem_get_info().map_or(0, |m| m.0);
                            if keep && self.used + bytes <= self.budget && free > bytes + (2 << 30) {
                                self.used += bytes;
                                self.resident.insert(key, (bytes, r));
                                &self.resident[&key].1
                            } else {
                                fresh = r;
                                &fresh
                            }
                        }
                    };
                    let Resident::Quant { q, s, col } = parts;
                    let dummy;
                    let col_buf = match col {
                        Some(c) => c,
                        None => {
                            dummy = stream.alloc_zeros::<f32>(1).map_err(err)?;
                            &dummy
                        }
                    };
                    let kind = match bits {
                        Bits::Q8 => 8i32,
                        Bits::Q4 => 4,
                        Bits::Q3 => 3,
                        Bits::Q2 => 2,
                    };
                    let (has_col, n_in_i, count_i) = (col.is_some() as i32, n_in as i32, count as i64);
                    let out = self.w.as_mut().unwrap();
                    let mut launch = stream.launch_builder(&self.dequant);
                    launch.arg(&mut *out).arg(q).arg(s).arg(col_buf).arg(&has_col).arg(&n_in_i).arg(&count_i).arg(&kind);
                    // SAFETY: `out` holds at least `count` floats; `q` and `s`
                    // hold the blocks of `count` weights; `col` holds `n_in`
                    // factors when `has_col`. Every thread checks `i < count`.
                    unsafe { launch.launch(LaunchConfig::for_num_elems(count as u32)) }.map_err(err)?;
                    if rot > 0 {
                        let (n_in_i, b_i) = (n_in as i32, rot as i32);
                        let cfg = LaunchConfig { grid_dim: ((n_out * (n_in / rot)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        let mut launch = stream.launch_builder(&self.ops[UNROTATE]);
                        launch.arg(out).arg(&n_in_i).arg(&b_i);
                        // SAFETY: one block per `rot`-wide stretch of the
                        // n_out rows in `out`; `rot` is at most 4096, the
                        // shared buffer's size.
                        unsafe { launch.launch(cfg) }.map_err(err)?;
                    }
                    Ok(())
                }
            }
        }

        fn product(&mut self, w: &Weights, n_in: usize, n_out: usize, x: &[f32], y: &mut [f32], keep: bool) -> Result<(), String> {
            let n = x.len() / n_in;
            let err = |e: cudarc::driver::DriverError| e.to_string();
            let stream = self.stream.clone();
            grow(&stream, &mut self.x, n * n_in)?;
            grow(&stream, &mut self.y, n * n_out)?;
            stream.memcpy_htod(x, &mut self.x.as_mut().unwrap().slice_mut(..n * n_in)).map_err(err)?;
            let key = self.prepare_weights(w, n_in, n_out, keep, n == 1)?;
            math(self, false);
            let xs = self.x.as_ref().unwrap().slice(..n * n_in);
            let mut ys = self.y.as_mut().unwrap().slice_mut(..n * n_out);
            let weights = key.map_or_else(|| self.w.as_ref().unwrap(), |k| &self.dense[&k]);
            gemm(&self.blas, weights, &xs, n, n_in, n_out, &mut ys)?;
            stream.memcpy_dtoh(&ys, y).map_err(err)?;
            stream.synchronize().map_err(err)
        }

        #[allow(clippy::too_many_arguments)]
        fn attend_host(&mut self, q: &[f32], k: &[f32], v: &[f32], n: usize, heads: usize, kv_heads: usize, hd: usize, scale: f32, out: &mut [f32]) -> Result<(), String> {
            math(self, false);
            let err = |e: cudarc::driver::DriverError| e.to_string();
            let stream = self.stream.clone();
            let (qd, kvd) = (heads * hd, kv_heads * hd);
            for (slot, len) in self.att.iter_mut().zip([n * qd, n * kvd, n * kvd, kv_heads * n * n, n * qd]) {
                grow(&stream, slot, len)?;
            }
            let [qb, kb, vb, sb, ob] = &mut self.att;
            let (qb, kb, vb, sb, ob) = (qb.as_mut().unwrap(), kb.as_mut().unwrap(), vb.as_mut().unwrap(), sb.as_mut().unwrap(), ob.as_mut().unwrap());
            stream.memcpy_htod(q, &mut qb.slice_mut(..n * qd)).map_err(err)?;
            stream.memcpy_htod(k, &mut kb.slice_mut(..n * kvd)).map_err(err)?;
            stream.memcpy_htod(v, &mut vb.slice_mut(..n * kvd)).map_err(err)?;
            attend(&self.blas, &stream, &self.softmax, sb, &qb.slice(..n * qd), &kb.slice(..n * kvd), &vb.slice(..n * kvd), &mut ob.slice_mut(..n * qd), n, heads, kv_heads, hd, scale)?;
            stream.memcpy_dtoh(&ob.slice(..n * qd), out).map_err(err)?;
            stream.synchronize().map_err(err)
        }
    }

    // ---- Values kept on the GPU between operations -------------------------
    //
    // A transformer block run here moves its input up once and its output
    // down once; everything between stays on the GPU. Measured on Krea 2 at
    // 512 x 512, copying every product's input and output each way took
    // longer than the products themselves.

    /// f32 values on the GPU.
    pub struct Buf(CudaSlice<f32>);

    impl Buf {
        pub fn len(&self) -> usize {
            self.0.len()
        }
    }

    /// Tensor-core products (TF32: inputs rounded to 10-bit mantissas,
    /// sums in f32) for the image path, several times plain f32 on recent
    /// GPUs. Not where results are held to f32: prompt reading, and tests,
    /// unless they ask. `DINO_GPU_EXACT=1` turns it off everywhere.
    fn math(g: &Gpu, fast: bool) {
        static EXACT: OnceLock<bool> = OnceLock::new();
        let exact = *EXACT.get_or_init(|| std::env::var("DINO_GPU_EXACT").map_or(cfg!(test), |v| v == "1"));
        use cudarc::cublas::sys::cublasMath_t;
        let mode = if fast && !exact { cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH } else { cublasMath_t::CUBLAS_DEFAULT_MATH };
        // SAFETY: the handle is live for as long as `g`; setting the mode
        // only changes how later products on it are computed.
        unsafe { cudarc::cublas::sys::cublasSetMathMode(*g.blas.handle(), mode) };
    }

    fn lock() -> Result<std::sync::MutexGuard<'static, Gpu>, String> {
        let gpu = gpu().ok_or("no GPU in use")?;
        Ok(gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
    }

    pub(crate) fn lock_decode() -> Result<std::sync::MutexGuard<'static, Gpu>, String> {
        let g = lock()?;
        math(&g, false);
        Ok(g)
    }

    fn with<T>(f: impl FnOnce(&mut Gpu) -> Result<T, String>) -> Result<T, String> {
        let mut g = lock()?;
        f(&mut g)
    }

    fn derr(e: cudarc::driver::DriverError) -> String {
        e.to_string()
    }

    pub fn upload(x: &[f32]) -> Result<Buf, String> {
        with(|g| g.upload(x))
    }

    /// A copy made on the GPU.
    pub fn copy(b: &Buf) -> Result<Buf, String> {
        with(|g| g.stream.clone_dtod(&b.0).map(Buf).map_err(derr))
    }

    pub fn download(b: &Buf) -> Result<Vec<f32>, String> {
        with(|g| {
            let v = g.stream.clone_dtoh(&b.0).map_err(derr)?;
            g.stream.synchronize().map_err(derr)?;
            Ok(v)
        })
    }

    /// `x * W^T` for the `x.len() / n_in` rows of `x`.
    pub fn linear(w: &Weights, x: &Buf, n_in: usize, n_out: usize) -> Result<Buf, String> {
        with(|g| {
            let n = x.len() / n_in;
            let mut y = Buf(g.stream.alloc_zeros::<f32>(n * n_out).map_err(derr)?);
            math(g, n != 1 || matches!(w, Weights::F32(_)));
            g.project(w, x, n_in, n_out, &mut y, 0)?;
            Ok(y)
        })
    }

    impl Gpu {
        pub(crate) fn upload(&self, x: &[f32]) -> Result<Buf, String> {
            self.stream.clone_htod(x).map(Buf).map_err(derr)
        }

        pub(crate) fn upload_at(&self, dst: &mut Buf, at: usize, src: &[f32]) -> Result<(), String> {
            self.stream.memcpy_htod(src, &mut dst.0.slice_mut(at..at + src.len())).map_err(derr)
        }

        pub(crate) fn project(&mut self, w: &Weights, x: &Buf, n_in: usize, n_out: usize, y: &mut Buf, at: usize) -> Result<(), String> {
            let start = std::time::Instant::now();
            let n = x.len() / n_in;
            let mut prepared = self.prepare_weights(w, n_in, n_out, true, n == 1);
            if prepared.as_ref().is_err_and(|e| e.contains("OUT_OF_MEMORY")) {
                self.clear_cached_weights();
                prepared = self.prepare_weights(w, n_in, n_out, true, n == 1);
            }
            let weights = prepared?.map_or_else(|| self.w.as_ref().unwrap(), |k| &self.dense[&k]);
            let done = gemm(&self.blas, weights, &x.0.slice(..), n, n_in, n_out, &mut y.0.slice_mut(at..at + n * n_out));
            super::GPU_NANOS[0].fetch_add(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            done
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_buf(q: &Buf, k: &Buf, v: &Buf, n: usize, heads: usize, kv_heads: usize, hd: usize, scale: f32) -> Result<Buf, String> {
        let start = std::time::Instant::now();
        let done = with(|g| {
            let stream = g.stream.clone();
            grow(&stream, &mut g.att[3], kv_heads * n * n)?;
            let mut o = stream.alloc_zeros::<f32>(n * heads * hd).map_err(derr)?;
            math(g, true);
            attend(&g.blas, &stream, &g.softmax, g.att[3].as_mut().unwrap(), &q.0.slice(..), &k.0.slice(..), &v.0.slice(..), &mut o.slice_mut(..), n, heads, kv_heads, hd, scale)?;
            Ok(Buf(o))
        });
        super::GPU_NANOS[1].fetch_add(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        done
    }

    /// One thread per element.
    fn elems(total: usize) -> LaunchConfig {
        LaunchConfig::for_num_elems(total as u32)
    }

    // SAFETY, for every launch below: each kernel checks its index against
    // the total it is given, and is handed buffers of the sizes it reads.

    /// RMS norm of each `dim`-wide row of `x`, gain `1 + w`: into a new
    /// buffer, or in place when `in_place`.
    pub fn rms(x: &mut Buf, w: &Buf, dim: usize, eps: f32, in_place: bool) -> Result<Option<Buf>, String> {
        rms_gain(x, w, dim, eps, in_place, 1.0)
    }

    /// `rms` with gain `plus + w`: 1 for Krea's zero-centred weights, 0 for
    /// weights stored as the gain itself.
    pub fn rms_gain(x: &mut Buf, w: &Buf, dim: usize, eps: f32, in_place: bool, plus: f32) -> Result<Option<Buf>, String> {
        with(|g| {
            if in_place {
                g.rms_into(x, None, w, dim, eps, plus)?;
                return Ok(None);
            }
            let mut out = Buf(g.stream.alloc_zeros::<f32>(x.len()).map_err(derr)?);
            g.rms_into(&mut out, Some(x), w, dim, eps, plus)?;
            Ok(Some(out))
        })
    }

    impl Gpu {
        /// With no input buffer, the kernel normalizes the destination in place.
        pub(crate) fn rms_into(&self, out: &mut Buf, x: Option<&Buf>, w: &Buf, dim: usize, eps: f32, plus: f32) -> Result<(), String> {
            let rows = out.len() / dim;
            let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let dim = dim as i32;
            let (ptr, _write) = out.0.device_ptr_mut(&self.stream);
            let mut b = self.stream.launch_builder(&self.ops[RMS]);
            b.arg(&ptr);
            if let Some(x) = x {
                b.arg(&x.0);
            } else {
                b.arg(&ptr);
            }
            b.arg(&w.0).arg(&dim).arg(&eps).arg(&plus);
            // SAFETY: each block reduces its own row before writing any
            // outputs, so the same device pointer can be used twice.
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(derr)
        }
    }

    /// `h = (1 + m[scale..]) * h + m[shift..]`, per column.
    pub fn modulate(h: &mut Buf, m: &Buf, scale: usize, shift: usize, dim: usize) -> Result<(), String> {
        with(|g| {
            let (n, total, dim_i) = (h.len(), h.len() as i64, dim as i32);
            let (sc, sh) = (m.0.slice(scale..), m.0.slice(shift..));
            let mut b = g.stream.launch_builder(&g.ops[MODULATE]);
            b.arg(&mut h.0).arg(&sc).arg(&sh).arg(&dim_i).arg(&total);
            unsafe { b.launch(elems(n)) }.map(|_| ()).map_err(derr)
        })
    }

    /// `x += gate * y` per column (`gate` at `m[at..]`), or `x += y`.
    pub fn add(x: &mut Buf, y: &Buf, gate: Option<(&Buf, usize)>, dim: usize) -> Result<(), String> {
        with(|g| g.add(x, y, gate, dim))
    }

    impl Gpu {
        pub(crate) fn add(&self, x: &mut Buf, y: &Buf, gate: Option<(&Buf, usize)>, dim: usize) -> Result<(), String> {
            let (total, dim_i, has) = (x.len() as i64, dim as i32, gate.is_some() as i32);
            // The kernel does not read this argument when the gate is absent.
            let (gated, start) = gate.unwrap_or((y, 0));
            let gv = gated.0.slice(start..);
            let n = x.len();
            let mut b = self.stream.launch_builder(&self.ops[ADD]);
            b.arg(&mut x.0).arg(&y.0).arg(&gv).arg(&has).arg(&dim_i).arg(&total);
            unsafe { b.launch(elems(n)) }.map(|_| ()).map_err(derr)
        }

        pub(crate) fn silu_mul(&self, gt: &mut Buf, u: &Buf) -> Result<(), String> {
            let (n, total) = (gt.len(), gt.len() as i64);
            let mut b = self.stream.launch_builder(&self.ops[SILU_MUL]);
            b.arg(&mut gt.0).arg(&u.0).arg(&total);
            unsafe { b.launch(elems(n)) }.map(|_| ()).map_err(derr)
        }
    }

    /// `g = silu(g) * u`.
    pub fn silu_mul(gt: &mut Buf, u: &Buf) -> Result<(), String> {
        with(|g| g.silu_mul(gt, u))
    }

    /// `a *= sigmoid(gate)`.
    pub fn sigmoid_mul(a: &mut Buf, gate: &Buf) -> Result<(), String> {
        with(|g| {
            let (n, total) = (a.len(), a.len() as i64);
            let mut b = g.stream.launch_builder(&g.ops[SIGMOID_MUL]);
            b.arg(&mut a.0).arg(&gate.0).arg(&total);
            unsafe { b.launch(elems(n)) }.map(|_| ()).map_err(derr)
        })
    }

    /// Rotate adjacent pairs of every head of `x` (`width` values per row,
    /// heads of `hd`) by the row's angles, `cos`/`sin` `[rows, hd]`.
    pub fn rope(x: &mut Buf, cos: &Buf, sin: &Buf, width: usize, hd: usize) -> Result<(), String> {
        with(|g| {
            let (pairs, width_i, hd_i) = (x.len() / 2, width as i32, hd as i32);
            let pairs_i = pairs as i64;
            let mut b = g.stream.launch_builder(&g.ops[ROPE]);
            b.arg(&mut x.0).arg(&cos.0).arg(&sin.0).arg(&width_i).arg(&hd_i).arg(&pairs_i);
            unsafe { b.launch(elems(pairs)) }.map(|_| ()).map_err(derr)
        })
    }

    /// Convolution as products of the weights with neighbourhoods laid out
    /// on the GPU, from and to host memory.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(x: &[f32], wt: &[f32], bias: &[f32], cin: usize, cout: usize, k: usize, h: usize, w: usize) -> Result<Vec<f32>, String> {
        let y = conv_buf(&upload(x)?, wt, bias, cin, cout, k, h, w)?;
        download(&y)
    }

    /// Same-size convolution of planes on the GPU, a band of pixels at a
    /// time (about 512 MB of laid-out neighbourhoods), each band's result
    /// written straight into its columns of the output.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_buf(x: &Buf, wt: &[f32], bias: &[f32], cin: usize, cout: usize, k: usize, h: usize, w: usize) -> Result<Buf, String> {
        with(|g| {
            let stream = g.stream.clone();
            let (p, kk) = (h * w, cin * k * k);
            let ws = stream.clone_htod(wt).map_err(derr)?;
            let bs = stream.clone_htod(bias).map_err(derr)?;
            let mut y = stream.alloc_zeros::<f32>(cout * p).map_err(derr)?;
            let band = ((512usize << 20) / (4 * kk)).clamp(1, p);
            let mut col = stream.alloc_zeros::<f32>(kk * band).map_err(derr)?;
            math(g, true);
            let (cin_i, h_i, w_i, k_i) = (cin as i32, h as i32, w as i32, k as i32);
            for p0 in (0..p).step_by(band) {
                let np = band.min(p - p0);
                let (p0_i, np_i) = (p0 as i64, np as i64);
                let mut b = stream.launch_builder(&g.ops[IM2COL]);
                b.arg(&mut col).arg(&x.0).arg(&cin_i).arg(&h_i).arg(&w_i).arg(&k_i).arg(&p0_i).arg(&np_i);
                // SAFETY: `col` holds kk * band >= kk * np values; reads of
                // `x` stay inside its cin * h * w planes.
                unsafe { b.launch(elems(kk * np)) }.map_err(derr)?;
                // Row-major y[cout][p] = W[cout][kk] * col[kk][np], seen by
                // cuBLAS as y^T (np x cout, leading size p) = col^T * W^T.
                let cfg = GemmConfig { transa: cublasOperation_t::CUBLAS_OP_N, transb: cublasOperation_t::CUBLAS_OP_N, m: np as i32, n: cout as i32, k: kk as i32, alpha: 1.0f32, lda: np as i32, ldb: kk as i32, beta: 0.0f32, ldc: p as i32 };
                let mut out = y.slice_mut(p0..);
                // SAFETY: `col` is kk x np, `W` cout x kk, and the output
                // block (np rows within each of cout planes of p) is in `y`.
                unsafe { g.blas.gemm(cfg, &col, &ws, &mut out) }.map_err(|e| e.to_string())?;
            }
            let (plane, total) = (p as i64, (cout * p) as i64);
            let mut b = stream.launch_builder(&g.ops[BIAS_PLANES]);
            b.arg(&mut y).arg(&bs).arg(&plane).arg(&total);
            // SAFETY: `y` holds cout planes of p; `bs` cout biases.
            unsafe { b.launch(elems(cout * p)) }.map_err(derr)?;
            Ok(Buf(y))
        })
    }

    /// The VAE's norm over channels, per pixel, in place.
    pub fn rms_channels(x: &mut Buf, gamma: &Buf, c: usize) -> Result<(), String> {
        with(|g| {
            let plane = x.len() / c;
            let (c_i, plane_i) = (c as i32, plane as i64);
            let mut b = g.stream.launch_builder(&g.ops[RMS_CHANNELS]);
            b.arg(&mut x.0).arg(&gamma.0).arg(&c_i).arg(&plane_i);
            unsafe { b.launch(elems(plane)) }.map(|_| ()).map_err(derr)
        })
    }

    pub fn silu(x: &mut Buf) -> Result<(), String> {
        with(|g| {
            let (n, total) = (x.len(), x.len() as i64);
            let mut b = g.stream.launch_builder(&g.ops[SILU]);
            b.arg(&mut x.0).arg(&total);
            unsafe { b.launch(elems(n)) }.map(|_| ()).map_err(derr)
        })
    }

    /// Nearest-neighbour doubling of `c` planes of `h` x `w`.
    pub fn double_planes(x: &Buf, c: usize, h: usize, w: usize) -> Result<Buf, String> {
        with(|g| {
            let total = c * 4 * h * w;
            let mut out = g.stream.alloc_zeros::<f32>(total).map_err(derr)?;
            let (h_i, w_i, t) = (h as i32, w as i32, total as i64);
            let mut b = g.stream.launch_builder(&g.ops[DOUBLE]);
            b.arg(&mut out).arg(&x.0).arg(&h_i).arg(&w_i).arg(&t);
            unsafe { b.launch(elems(total)) }.map_err(derr)?;
            Ok(Buf(out))
        })
    }

    /// One head over every pixel, channel-first: `qkv` holds the query,
    /// key and value planes, `[3c][n]`; returns `[c][n]`. Scores
    /// `S[i][j] = q_i . k_j * scale`, softmax per row, `O = P V^T`.
    pub fn attention_planes(qkv: &Buf, c: usize, n: usize, scale: f32) -> Result<Buf, String> {
        with(|g| {
            let stream = g.stream.clone();
            grow(&stream, &mut g.att[3], n * n)?;
            let mut o = stream.alloc_zeros::<f32>(c * n).map_err(derr)?;
            math(g, true);
            let (q, k, v) = (qkv.0.slice(..c * n), qkv.0.slice(c * n..2 * c * n), qkv.0.slice(2 * c * n..3 * c * n));
            let sb = g.att[3].as_mut().unwrap();
            let (n_i, c_i) = (n as i32, c as i32);
            // S row-major is S^T column-major = K^T(as stored) * Q(op T).
            let cfg = GemmConfig { transa: cublasOperation_t::CUBLAS_OP_N, transb: cublasOperation_t::CUBLAS_OP_T, m: n_i, n: n_i, k: c_i, alpha: scale, lda: n_i, ldb: n_i, beta: 0.0, ldc: n_i };
            // SAFETY: q and k are c x n, the scores n x n.
            unsafe { g.blas.gemm(cfg, &k, &q, sb) }.map_err(|e| e.to_string())?;
            let launch_cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut b = stream.launch_builder(&g.softmax);
            b.arg(&mut *sb).arg(&n_i);
            // SAFETY: n rows of n scores.
            unsafe { b.launch(launch_cfg) }.map_err(derr)?;
            // O row-major [c][n] is O^T column-major (n x c) = P(op T) * V^T(as stored).
            let cfg = GemmConfig { transa: cublasOperation_t::CUBLAS_OP_T, transb: cublasOperation_t::CUBLAS_OP_N, m: n_i, n: c_i, k: n_i, alpha: 1.0, lda: n_i, ldb: n_i, beta: 0.0, ldc: n_i };
            // SAFETY: P is n x n, v c x n, the output c x n.
            unsafe { g.blas.gemm(cfg, &*sb, &v, &mut o) }.map_err(|e| e.to_string())?;
            Ok(Buf(o))
        })
    }

    /// Keys and values of one conversation on the GPU, a buffer per layer
    /// for `cap` positions; the first `len` are filled.
    pub(crate) struct Kv {
        pub k: Vec<Buf>,
        pub v: Vec<Buf>,
        pub len: usize,
        pub cap: usize,
        pub scores: Buf,
        pub work: DecodeWork,
    }

    /// Buffers reused by all layers, with a staging area for the new KV rows
    /// and the optional logits that get read back together.
    pub(crate) struct DecodeWork {
        pub x: Buf,
        pub h: Buf,
        pub q: Buf,
        pub k: Buf,
        pub v: Buf,
        pub attention: Buf,
        pub residual: Buf,
        pub gate: Buf,
        pub up: Buf,
        pub cos: Buf,
        pub sin: Buf,
        pub output: Buf,
        pub host: Vec<f32>,
    }

    impl Gpu {
        pub(crate) fn new_kv(&self, cfg: &crate::model::Config, layers: usize, cap: usize, half: usize) -> Result<Kv, String> {
            let kvd = cfg.kv_dim();
            let qd = cfg.num_attention_heads * cfg.head_dim();
            let output = 2 * layers * kvd + cfg.vocab_size;
            // SAFETY: only initialized sections of the cache, score, and
            // output buffers are read. Other buffers are written before use.
            let alloc = |n| unsafe { self.stream.alloc::<f32>(n) }.map(Buf).map_err(derr);
            let k = (0..layers).map(|_| alloc(cap * kvd)).collect::<Result<Vec<_>, _>>()?;
            let v = (0..layers).map(|_| alloc(cap * kvd)).collect::<Result<Vec<_>, _>>()?;
            let work = DecodeWork {
                x: alloc(cfg.hidden_size)?,
                h: alloc(cfg.hidden_size)?,
                q: alloc(qd)?,
                k: alloc(kvd)?,
                v: alloc(kvd)?,
                attention: alloc(qd)?,
                residual: alloc(cfg.hidden_size)?,
                gate: alloc(cfg.intermediate_size)?,
                up: alloc(cfg.intermediate_size)?,
                cos: alloc(half)?,
                sin: alloc(half)?,
                output: alloc(output)?,
                host: vec![0.0; output],
            };
            Ok(Kv { k, v, len: 0, cap, scores: alloc(cfg.num_attention_heads * cap)?, work })
        }

        /// Half-split rotation of every head in `x` by `cos`/`sin`.
        pub(crate) fn rope_half(&self, x: &mut Buf, cos: &Buf, sin: &Buf, hd: usize) -> Result<(), String> {
            let half = cos.len();
            let total = x.len() / hd * half;
            let (hd_i, half_i, t) = (hd as i32, half as i32, total as i64);
            let mut b = self.stream.launch_builder(&self.ops[ROPE_HALF]);
            b.arg(&mut x.0).arg(&cos.0).arg(&sin.0).arg(&hd_i).arg(&half_i).arg(&t);
            unsafe { b.launch(elems(total)) }.map(|_| ()).map_err(derr)
        }

        pub(crate) fn cache_kv(&self, kv: &mut Kv, layer: usize, pos: usize, hd: usize) -> Result<(), String> {
            let w = &mut kv.work;
            let kvd = w.k.len();
            let mut kd = kv.k[layer].0.slice_mut(pos * kvd..(pos + 1) * kvd);
            let mut vd = kv.v[layer].0.slice_mut(pos * kvd..(pos + 1) * kvd);
            let mut mirror = w.output.0.slice_mut(layer * 2 * kvd..(layer + 1) * 2 * kvd);
            let (hd_i, half_i, kvd_i) = (hd as i32, w.cos.len() as i32, kvd as i32);
            let mut b = self.stream.launch_builder(&self.ops[CACHE_KV]);
            b.arg(&mut kd).arg(&mut vd).arg(&mut mirror).arg(&w.k.0).arg(&w.v.0).arg(&w.cos.0).arg(&w.sin.0).arg(&hd_i).arg(&half_i).arg(&kvd_i);
            // SAFETY: the destinations hold a key row, value row, and their
            // concatenation, and both rotation tables hold `half` values.
            unsafe { b.launch(elems(kvd)) }.map(|_| ()).map_err(derr)
        }

        /// One query per head against the first `len` positions of a layer's cache.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn attend_one(&self, kv: &mut Kv, layer: usize, heads: usize, group: usize, hd: usize, len: usize, scale: f32) -> Result<(), String> {
            let kvd = heads / group * hd;
            let (g_i, hd_i, kvd_i, len_i, st_i) = (group as i32, hd as i32, kvd as i32, len as i32, kv.cap as i32);
            let cfg = LaunchConfig { grid_dim: (heads as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut b = self.stream.launch_builder(&self.ops[ATTEND_ONE]);
            b.arg(&mut kv.work.attention.0).arg(&kv.work.q.0).arg(&kv.k[layer].0).arg(&kv.v[layer].0).arg(&mut kv.scores.0).arg(&g_i).arg(&hd_i).arg(&kvd_i).arg(&len_i).arg(&st_i).arg(&scale);
            // SAFETY: `len` positions of `kvd` are in the caches, `scores`
            // holds heads x stride with stride >= len.
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(derr)
        }

        pub(crate) fn read_decode_output(&self, work: &mut DecodeWork, len: usize) -> Result<(), String> {
            self.stream.memcpy_dtoh(&work.output.0.slice(..len), &mut work.host[..len]).map_err(derr)?;
            self.stream.synchronize().map_err(derr)
        }
    }
}
