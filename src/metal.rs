//! Apple GPUs through Metal: the same token step the CUDA path runs, so
//! `Session::step_gpu` works unchanged on a Mac.
//!
//! Apple chips share one memory between CPU and GPU, so nothing is copied:
//! each weight file's mapping is wrapped as a GPU buffer as it is, and the
//! kernels read the 4- and 8-bit blocks straight from it, turning them into
//! f32 inside the product. One token's work is recorded into a single
//! command buffer and runs as one submission; `read_decode_output` waits for
//! it and copies the new key/value rows and logits back.

use super::Weights;
use crate::quant::Bits;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Mutex, OnceLock};

const SHADERS: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Products of stored weights `[n_out, n_in]` with `n` input rows: one
// simdgroup per output row, 8 rows per threadgroup, input row = grid y.
// Each lane takes every 32nd block of 32 weights; the row's sum is one
// simdgroup reduction. Column factors from calibration scale the input.

kernel void mv_q4(device const uchar* q [[buffer(0)]], device const uchar* s [[buffer(1)]],
                  device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                  device const float* col [[buffer(4)]], constant uint* dims [[buffer(5)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    uint n_in = dims[0], n_out = dims[1], has_col = dims[2];
    uint row = tg.x * 8 + sg;
    if (row >= n_out) return;
    uint nb = n_in / 32;
    device const uchar* qr = q + (ulong)row * nb * 16;
    device const uchar* sr = s + (ulong)row * nb * 2;
    device const float* xr = x + (ulong)tg.y * n_in;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        uint h = uint(sr[2 * b]) | (uint(sr[2 * b + 1]) << 8);
        float scale = exp2(float(h & 1023) / 32.0f - 26.0f);
        float zero = float(h >> 10) * 0.25f;
        device const float* xb = xr + b * 32;
        device const uchar* qb = qr + b * 16;
        float sw = 0.0f, sx = 0.0f;
        if (has_col) {
            device const float* cb = col + b * 32;
            for (uint i = 0; i < 16; i++) {
                uchar byte = qb[i];
                float x0 = xb[i] * cb[i], x1 = xb[16 + i] * cb[16 + i];
                sw += float(byte & 15) * x0 + float(byte >> 4) * x1;
                sx += x0 + x1;
            }
        } else {
            for (uint i = 0; i < 16; i++) {
                uchar byte = qb[i];
                float x0 = xb[i], x1 = xb[16 + i];
                sw += float(byte & 15) * x0 + float(byte >> 4) * x1;
                sx += x0 + x1;
            }
        }
        acc += scale * (sw - zero * sx);
    }
    acc = simd_sum(acc);
    if (lane == 0) y[(ulong)tg.y * n_out + row] = acc;
}

// The same product with 16-byte aligned blocks: each simdgroup takes 4
// rows, so every input block loaded into registers serves 4 rows, and each
// block's 16 bytes come in one load. 2 simdgroups (8 rows) per threadgroup.
kernel void mv_q4r(device const uchar* q [[buffer(0)]], device const uchar* s [[buffer(1)]],
                   device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                   device const float* col [[buffer(4)]], constant uint* dims [[buffer(5)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint n_in = dims[0], n_out = dims[1], has_col = dims[2];
    uint row0 = (tg.x * 2 + sg) * 4;
    if (row0 >= n_out) return;
    uint nb = n_in / 32;
    uint rows = min(4u, n_out - row0);
    device const float4* xr = (device const float4*)(x + (ulong)tg.y * n_in);
    device const float4* cr = (device const float4*)col;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = lane; b < nb; b += 32) {
        float4 xl[4], xh[4];
        for (uint i = 0; i < 4; i++) { xl[i] = xr[b * 8 + i]; xh[i] = xr[b * 8 + 4 + i]; }
        if (has_col) {
            for (uint i = 0; i < 4; i++) { xl[i] *= cr[b * 8 + i]; xh[i] *= cr[b * 8 + 4 + i]; }
        }
        float4 t = xl[0] + xl[1] + xl[2] + xl[3] + xh[0] + xh[1] + xh[2] + xh[3];
        float sx = t.x + t.y + t.z + t.w;
        for (uint r = 0; r < rows; r++) {
            ulong blk = (ulong)(row0 + r) * nb + b;
            uint4 qw = *(device const uint4*)(q + blk * 16);
            uint h = uint(*(device const ushort*)(s + blk * 2));
            float scale = exp2(float(h & 1023) / 32.0f - 26.0f);
            float zero = float(h >> 10) * 0.25f;
            float sw = 0.0f;
            for (uint w = 0; w < 4; w++) {
                uint word = qw[w];
                float4 lo = float4((uint4(word) >> uint4(0, 8, 16, 24)) & 15u);
                float4 hi = float4((uint4(word) >> uint4(4, 12, 20, 28)) & 15u);
                sw += dot(lo, xl[w]) + dot(hi, xh[w]);
            }
            acc[r] += scale * (sw - zero * sx);
        }
    }
    for (uint r = 0; r < rows; r++) {
        float v = simd_sum(acc[r]);
        if (lane == 0) y[(ulong)tg.y * n_out + row0 + r] = v;
    }
}

// Many input rows (a chunk of prompt) against 4-bit weights, on the GPU's
// matrix units. One threadgroup (4 simdgroups) makes a 64-row x 32-input
// tile of the output: each step turns one block of 32 weights per row into
// f32 in threadgroup memory, loads the matching 32 values of each input, and
// multiplies 8x8 pieces with simdgroup_matrix. y is `[n, n_out]`.
kernel void mm_q4(device const uchar* q [[buffer(0)]], device const uchar* s [[buffer(1)]],
                  device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                  device const float* col [[buffer(4)]], constant uint* dims [[buffer(5)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n_in = dims[0], n_out = dims[1], has_col = dims[2], n = dims[3];
    threadgroup float sa[64 * 32];
    threadgroup float sb[32 * 32];
    uint row0 = tg.x * 64, tok0 = tg.y * 32;
    uint nb = n_in / 32;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; i++) for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    // Weight loading: thread t takes row t / 2, half t % 2 of the block.
    uint ar = t / 2, ah = t % 2;
    // Input loading: thread t takes input t / 4, values (t % 4) * 8 .. + 8.
    uint bt = t / 4, bk = (t % 4) * 8;
    for (uint b = 0; b < nb; b++) {
        uint row = row0 + ar;
        if (row < n_out) {
            ulong blk = (ulong)row * nb + b;
            uint4 qw = *(device const uint4*)(q + blk * 16);
            uint h = uint(*(device const ushort*)(s + blk * 2));
            float scale = exp2(float(h & 1023) / 32.0f - 26.0f);
            float zero = float(h >> 10) * 0.25f;
            for (uint w = 0; w < 4; w++) {
                uint word = qw[w];
                for (uint j = 0; j < 4; j++) {
                    uint byte = (word >> (8 * j)) & 255u;
                    float level = float(ah == 0 ? (byte & 15u) : (byte >> 4));
                    sa[ar * 32 + ah * 16 + w * 4 + j] = scale * (level - zero);
                }
            }
        } else {
            for (uint i = 0; i < 16; i++) sa[ar * 32 + ah * 16 + i] = 0.0f;
        }
        uint tok = tok0 + bt;
        for (uint i = 0; i < 8; i++) {
            uint k = b * 32 + bk + i;
            float v = tok < n ? x[(ulong)tok * n_in + k] : 0.0f;
            if (has_col) v *= col[k];
            sb[(bk + i) * 32 + bt] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 a[2], bm[4];
            for (uint i = 0; i < 2; i++) simdgroup_load(a[i], sa + (sg * 16 + i * 8) * 32 + kk, 32);
            for (uint j = 0; j < 4; j++) simdgroup_load(bm[j], sb + kk * 32 + j * 8, 32);
            for (uint i = 0; i < 2; i++) for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Through threadgroup memory to the output, skipping rows and inputs past the end.
    for (uint i = 0; i < 2; i++) for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], sa + (sg * 16 + i * 8) * 32 + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = t; e < 64 * 32; e += 128) {
        uint r = e / 32, c = e % 32;
        if (row0 + r < n_out && tok0 + c < n) y[(ulong)(tok0 + c) * n_out + row0 + r] = sa[e];
    }
}

kernel void mv_q8(device const uchar* q [[buffer(0)]], device const uchar* s [[buffer(1)]],
                  device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                  device const float* col [[buffer(4)]], constant uint* dims [[buffer(5)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    uint n_in = dims[0], n_out = dims[1], has_col = dims[2];
    uint row = tg.x * 8 + sg;
    if (row >= n_out) return;
    uint nb = n_in / 32;
    device const char* qr = (device const char*)(q + (ulong)row * n_in);
    device const uchar* sr = s + (ulong)row * nb * 2;
    device const float* xr = x + (ulong)tg.y * n_in;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        uint h = uint(sr[2 * b]) | (uint(sr[2 * b + 1]) << 8);
        float scale = as_type<float>(h << 16);
        device const float* xb = xr + b * 32;
        device const char* qb = qr + b * 32;
        float sw = 0.0f;
        if (has_col) {
            device const float* cb = col + b * 32;
            for (uint i = 0; i < 32; i++) sw += float(qb[i]) * xb[i] * cb[i];
        } else {
            for (uint i = 0; i < 32; i++) sw += float(qb[i]) * xb[i];
        }
        acc += scale * sw;
    }
    acc = simd_sum(acc);
    if (lane == 0) y[(ulong)tg.y * n_out + row] = acc;
}

kernel void mv_f32(device const float* w [[buffer(0)]], device const uchar* unused [[buffer(1)]],
                   device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                   device const float* col [[buffer(4)]], constant uint* dims [[buffer(5)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint n_in = dims[0], n_out = dims[1];
    uint row = tg.x * 8 + sg;
    if (row >= n_out) return;
    device const float* wr = w + (ulong)row * n_in;
    device const float* xr = x + (ulong)tg.y * n_in;
    float acc = 0.0f;
    for (uint i = lane; i < n_in; i += 32) acc += wr[i] * xr[i];
    acc = simd_sum(acc);
    if (lane == 0) y[(ulong)tg.y * n_out + row] = acc;
}

// RMS norm of each `dim`-wide row, gain plus + w; 256 threads per row.
// `out` may be `x`: every thread has read its values before any is written.
kernel void rms(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                device const float* w [[buffer(2)]], constant uint& dim [[buffer(3)]],
                constant float& eps [[buffer(4)]], constant float& plus [[buffer(5)]],
                uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device const float* r = x + (ulong)row * dim;
    device float* o = out + (ulong)row * dim;
    float s = 0.0f;
    for (uint j = tid; j < dim; j += 256) s += r[j] * r[j];
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8; i++) total += red[i];
    float inv = rsqrt(total / float(dim) + eps);
    for (uint j = tid; j < dim; j += 256) o[j] = r[j] * inv * (plus + w[j]);
}

// (a, b) -> (a cos - b sin, b cos + a sin) for each head's two halves.
kernel void rope_half(device float* x [[buffer(0)]], device const float* cs [[buffer(1)]],
                      device const float* sn [[buffer(2)]], constant uint* dims [[buffer(3)]],
                      uint t [[thread_position_in_grid]]) {
    uint hd = dims[0], half_ = dims[1], total = dims[2];
    if (t >= total) return;
    uint head = t / half_, i = t % half_;
    device float* h = x + (ulong)head * hd;
    float a = h[i], b = h[half_ + i];
    h[i] = a * cs[i] - b * sn[i];
    h[half_ + i] = b * cs[i] + a * sn[i];
}

// Rotate the new keys while writing them and the values into the cache and
// into the packed readback area.
kernel void cache_kv(device float* kd [[buffer(0)]], device float* vd [[buffer(1)]],
                     device float* mirror [[buffer(2)]], device const float* k [[buffer(3)]],
                     device const float* v [[buffer(4)]], device const float* cs [[buffer(5)]],
                     device const float* sn [[buffer(6)]], constant uint* dims [[buffer(7)]],
                     uint i [[thread_position_in_grid]]) {
    uint hd = dims[0], half_ = dims[1], kvd = dims[2];
    if (i >= kvd) return;
    uint c = i % hd;
    float key = k[i];
    if (c < half_) {
        key = key * cs[c] - k[i + half_] * sn[c];
    } else if (c < 2 * half_) {
        uint at = c - half_;
        key = key * cs[at] + k[i - half_] * sn[at];
    }
    kd[i] = key;
    mirror[i] = key;
    vd[i] = v[i];
    mirror[kvd + i] = v[i];
}

// One query per head against `len` cached positions; 256 threads per head.
kernel void attend_one(device float* out [[buffer(0)]], device const float* q [[buffer(1)]],
                       device const float* kc [[buffer(2)]], device const float* vc [[buffer(3)]],
                       device float* scores [[buffer(4)]], constant uint* dims [[buffer(5)]],
                       constant float& scale [[buffer(6)]],
                       uint head [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint group = dims[0], hd = dims[1], kvd = dims[2], len = dims[3], stride = dims[4];
    uint kvh = head / group;
    device const float* qh = q + (ulong)head * hd;
    device float* s = scores + (ulong)head * stride;
    threadgroup float red[8];
    float m = -INFINITY;
    for (uint j = tid; j < len; j += 256) {
        device const float* kr = kc + (ulong)j * kvd + kvh * hd;
        float d = 0.0f;
        for (uint t = 0; t < hd; t++) d += qh[t] * kr[t];
        d *= scale;
        s[j] = d;
        m = max(m, d);
    }
    m = simd_max(m);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = red[0];
    for (uint i = 1; i < 8; i++) m = max(m, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint j = tid; j < len; j += 256) { float e = exp(s[j] - m); s[j] = e; sum += e; }
    sum = simd_sum(sum);
    if (lane == 0) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float total = 0.0f;
    for (uint i = 0; i < 8; i++) total += red[i];
    float inv = 1.0f / total;
    for (uint t = tid; t < hd; t += 256) {
        float acc = 0.0f;
        for (uint j = 0; j < len; j++) acc += s[j] * vc[(ulong)j * kvd + kvh * hd + t];
        out[(ulong)head * hd + t] = acc * inv;
    }
}

kernel void add(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                device const float* gate [[buffer(2)]], constant uint* dims [[buffer(3)]],
                uint i [[thread_position_in_grid]]) {
    uint has_gate = dims[0], dim = dims[1], total = dims[2];
    if (i >= total) return;
    x[i] += has_gate ? gate[i % dim] * y[i] : y[i];
}

kernel void silu_mul(device float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                     constant uint& total [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= total) return;
    float v = g[i];
    g[i] = v / (1.0f + exp(-v)) * u[i];
}
"#;

const MV_Q4: usize = 0;
const MV_Q8: usize = 1;
const MV_F32: usize = 2;
const RMS: usize = 3;
const ROPE_HALF: usize = 4;
const CACHE_KV: usize = 5;
const ATTEND_ONE: usize = 6;
const ADD: usize = 7;
const SILU_MUL: usize = 8;
const MV_Q4R: usize = 9;
const MM_Q4: usize = 10;
const NAMES: [&str; 11] = ["mv_q4", "mv_q8", "mv_f32", "rms", "rope_half", "cache_kv", "attend_one", "add", "silu_mul", "mv_q4r", "mm_q4"];

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

/// f32 values in memory the CPU and GPU share.
pub struct Buf {
    b: Buffer,
    len: usize,
}

// SAFETY: Metal buffers may be used from any thread; every use of one goes
// through the GPU lock or the session that owns it.
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    pub fn len(&self) -> usize {
        self.len
    }

    fn values(&self) -> &[f32] {
        // SAFETY: a shared buffer of `len` f32; read by the CPU only between
        // submissions, which `read_decode_output` waits for.
        unsafe { std::slice::from_raw_parts(self.b.contents().as_ptr().cast::<f32>(), self.len) }
    }

    fn values_mut(&mut self) -> &mut [f32] {
        // SAFETY: as `values`; `&mut self` keeps CPU writes exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.b.contents().as_ptr().cast::<f32>(), self.len) }
    }
}

/// A session's key/value cache on the GPU, with the buffers one token uses.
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

/// One argument of a kernel, in binding order.
enum Arg<'a> {
    /// A buffer and a byte offset into it.
    B(&'a ProtocolObject<dyn MTLBuffer>, usize),
    U(&'a [u32]),
    F(f32),
}

pub(crate) struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipes: Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    enc: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    /// Calibration factors and f32 matrices outside any weight file, by address and length.
    copies: HashMap<(usize, usize), Buf>,
    name: String,
    /// Inputs and outputs of `matmul`, grown as needed and reused.
    staging: [Option<Buf>; 2],
    /// When the current command buffer was begun, for `DINO_PROFILE`.
    begun: Option<std::time::Instant>,
}

// SAFETY: Metal objects are thread-safe to send; the GPU is used under its lock.
unsafe impl Send for Gpu {}

/// A weight file's mapping: start address, length, and its GPU wrapper once made.
struct Region {
    start: usize,
    len: usize,
    buf: Option<Buffer>,
}

// SAFETY: as for `Buf`.
unsafe impl Send for Region {}

/// Weight files open now. Kept apart from the GPU so files can be opened
/// before anyone asks for it.
static REGIONS: Mutex<Vec<Region>> = Mutex::new(Vec::new());

static GPU: OnceLock<Option<Mutex<Gpu>>> = OnceLock::new();

fn gpu() -> Option<&'static Mutex<Gpu>> {
    GPU.get_or_init(|| {
        let want = super::choice();
        if want == 1 {
            return None;
        }
        match open() {
            Ok(g) => Some(Mutex::new(g)),
            Err(e) if want == 2 => panic!("--device gpu: no usable GPU: {e}"),
            Err(e) => {
                eprintln!("Metal GPU not usable ({e}); using the CPU");
                None
            }
        }
    })
    .as_ref()
}

fn open() -> Result<Gpu, String> {
    let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
    let queue = device.newCommandQueue().ok_or("no command queue")?;
    let library = device.newLibraryWithSource_options_error(&NSString::from_str(SHADERS), None).map_err(|e| e.to_string())?;
    let pipes = NAMES
        .iter()
        .map(|n| {
            let f = library.newFunctionWithName(&NSString::from_str(n)).ok_or(format!("kernel {n} missing"))?;
            device.newComputePipelineStateWithFunction_error(&f).map_err(|e| e.to_string())
        })
        .collect::<Result<Vec<_>, String>>()?;
    let name = device.name().to_string();
    Ok(Gpu { device, queue, pipes, cmd: None, enc: None, copies: HashMap::new(), name, staging: [None, None], begun: None })
}

pub(super) fn is_available() -> bool {
    gpu().is_some()
}

pub fn name() -> Option<String> {
    gpu().map(|g| lock_on(g).name.clone())
}

fn lock_on(g: &'static Mutex<Gpu>) -> std::sync::MutexGuard<'static, Gpu> {
    g.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Smallest number of input rows worth the GPU: below it the CPU finishes
/// before the GPU's round trip does.
const MATMUL_MIN_ROWS: usize = 4;

/// `y = x * W^T` for the `x.len() / n_in` rows of `x` (a chunk of prompt),
/// on the GPU. Returns false, touching nothing, when the CPU should do it:
/// weights the GPU kernels do not read yet, or too few rows.
pub fn matmul(w: Weights, n_in: usize, n_out: usize, x: &[f32], y: &mut [f32]) -> bool {
    let Some(g) = gpu() else { return false };
    let n = x.len() / n_in.max(1);
    if n < MATMUL_MIN_ROWS || x.len() != n * n_in || y.len() != n * n_out || n_in % 32 != 0 {
        return false;
    }
    let Weights::Quant { bits: Bits::Q4, rot: 0, .. } = w else { return false };
    let start = std::time::Instant::now();
    let done = lock_on(g).product_now(&w, n_in, n_out, x, y);
    super::GPU_NANOS[0].fetch_add(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    match done {
        Ok(()) => true,
        Err(e) => {
            eprintln!("GPU product failed ({e}); using the CPU for it");
            false
        }
    }
}

pub(crate) fn lock_decode() -> Result<std::sync::MutexGuard<'static, Gpu>, String> {
    Ok(lock_on(gpu().ok_or("no GPU in use")?))
}

/// A weight file was mapped at `start..start + len`.
pub fn register(start: usize, len: usize) {
    REGIONS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(Region { start, len, buf: None });
}

/// A weight file is being closed: drop its GPU wrapper and every copy, so
/// nothing later at the same address is mistaken for it.
pub fn forget(start: usize, len: usize) {
    REGIONS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|r| !(r.start == start && r.len == len));
    if let Some(g) = GPU.get().and_then(Option::as_ref) {
        lock_on(g).copies.clear();
    }
}

impl Gpu {
    fn alloc(&self, n: usize) -> Result<Buf, String> {
        let b = self.device.newBufferWithLength_options((n.max(1) * 4) as _, MTLResourceOptions::StorageModeShared).ok_or("GPU memory allocation failed")?;
        Ok(Buf { b, len: n })
    }

    pub(crate) fn upload(&self, x: &[f32]) -> Result<Buf, String> {
        let mut b = self.alloc(x.len())?;
        b.values_mut().copy_from_slice(x);
        Ok(b)
    }

    pub(crate) fn upload_at(&self, dst: &mut Buf, at: usize, src: &[f32]) -> Result<(), String> {
        dst.values_mut()[at..at + src.len()].copy_from_slice(src);
        Ok(())
    }

    /// The buffer holding `bytes` and its offset there: the weight file's
    /// own mapping when `bytes` lie in one.
    fn locate(&self, bytes: &[u8]) -> Result<Option<(Buffer, usize)>, String> {
        let at = bytes.as_ptr() as usize;
        let mut regions = REGIONS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(r) = regions.iter_mut().find(|r| at >= r.start && at + bytes.len() <= r.start + r.len) else { return Ok(None) };
        if r.buf.is_none() {
            // Mappings start on a page; the length is rounded up to whole
            // pages, which the mapping covers.
            let page = 16384;
            let len = r.len.div_ceil(page) * page;
            if len as u64 > self.device.maxBufferLength() as u64 {
                return Err(format!("weight file of {} MB is larger than this GPU's largest buffer", r.len >> 20));
            }
            let ptr = NonNull::new(r.start as *mut c_void).ok_or("null mapping")?;
            // SAFETY: the mapping stays valid until `forget` removes this
            // region, which drops the buffer first; it is only read.
            let b = unsafe { self.device.newBufferWithBytesNoCopy_length_options_deallocator(ptr, len as _, MTLResourceOptions::StorageModeShared, None) };
            r.buf = Some(b.ok_or("could not wrap a weight file for the GPU")?);
        }
        Ok(Some((r.buf.clone().unwrap(), at - r.start)))
    }

    /// A copy on the GPU of values outside every weight file, made once.
    fn copy_of(&mut self, v: &[f32]) -> Result<(Buffer, usize), String> {
        let key = (v.as_ptr() as usize, v.len());
        if !self.copies.contains_key(&key) {
            let b = self.upload(v)?;
            self.copies.insert(key, b);
        }
        Ok((self.copies[&key].b.clone(), 0))
    }

    fn encoder(&mut self) -> Result<&ProtocolObject<dyn MTLComputeCommandEncoder>, String> {
        if self.enc.is_none() {
            let cmd = self.queue.commandBuffer().ok_or("no command buffer")?;
            let enc = cmd.computeCommandEncoder().ok_or("no compute encoder")?;
            self.cmd = Some(cmd);
            self.enc = Some(enc);
            self.begun = Some(std::time::Instant::now());
        }
        Ok(self.enc.as_deref().unwrap())
    }

    /// Record one kernel run: `groups` threadgroups of `threads` each.
    fn run(&mut self, pipe: usize, args: &[Arg], groups: (usize, usize), threads: usize) -> Result<(), String> {
        let p = self.pipes[pipe].clone();
        let enc = self.encoder()?;
        enc.setComputePipelineState(&p);
        for (i, a) in args.iter().enumerate() {
            // SAFETY: every kernel reads its arguments at these indices with
            // these types, and the buffers outlive the submission.
            unsafe {
                match a {
                    Arg::B(b, off) => enc.setBuffer_offset_atIndex(Some(b), *off as _, i as _),
                    Arg::U(v) => enc.setBytes_length_atIndex(NonNull::new(v.as_ptr() as *mut c_void).unwrap(), (v.len() * 4) as _, i as _),
                    Arg::F(f) => enc.setBytes_length_atIndex(NonNull::from(f).cast(), 4, i as _),
                }
            }
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: groups.0 as _, height: groups.1 as _, depth: 1 },
            MTLSize { width: threads as _, height: 1, depth: 1 },
        );
        Ok(())
    }

    /// Element-wise kernels: one thread per value.
    fn run_elems(&mut self, pipe: usize, args: &[Arg], n: usize) -> Result<(), String> {
        self.run(pipe, args, (n.div_ceil(256), 1), 256)
    }

    /// `y[at..] = x * W^T` for the `x.len() / n_in` rows of `x`.
    pub(crate) fn project(&mut self, w: &Weights, x: &Buf, n_in: usize, n_out: usize, y: &mut Buf, at: usize) -> Result<(), String> {
        let n = x.len() / n_in;
        if n == 0 || y.len() < at + n * n_out {
            return Err("product shapes do not match".into());
        }
        let start = std::time::Instant::now();
        let (pipe, wq, ws, col) = match *w {
            Weights::Quant { bits, q, s, col, rot } => {
                if rot != 0 {
                    return Err("rotated weights are not supported on Metal yet".into());
                }
                let pipe = match bits {
                    Bits::Q4 => MV_Q4,
                    Bits::Q8 => MV_Q8,
                    _ => return Err("2- and 3-bit weights are not supported on Metal yet".into()),
                };
                let wq = self.locate(q)?.ok_or("weights outside a weight file")?;
                let ws = self.locate(s)?.ok_or("weights outside a weight file")?;
                let col = col.map(|c| self.copy_of(c)).transpose()?;
                (pipe, wq, ws, col)
            }
            Weights::F32(v) => {
                // SAFETY: viewing f32 values as their bytes.
                let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
                let wq = match self.locate(bytes)? {
                    Some(found) => found,
                    None => self.copy_of(v)?,
                };
                (MV_F32, wq.clone(), wq, None)
            }
        };
        let dims = [n_in as u32, n_out as u32, col.is_some() as u32];
        let col = col.unwrap_or_else(|| (x.b.clone(), 0));
        // Aligned 4-bit blocks take the faster kernel: 8 rows in 64 threads.
        let (pipe, threads) = if pipe == MV_Q4 && (wq.1 % 16, ws.1 % 2) == (0, 0) && std::env::var_os("DINO_METAL_SIMPLE").is_none() { (MV_Q4R, 64) } else { (pipe, 256) };
        self.run(
            pipe,
            &[Arg::B(&wq.0, wq.1), Arg::B(&ws.0, ws.1), Arg::B(&x.b, 0), Arg::B(&y.b, at * 4), Arg::B(&col.0, col.1), Arg::U(&dims)],
            (n_out.div_ceil(8), n),
            threads,
        )?;
        super::GPU_NANOS[0].fetch_add(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// One prompt product run to completion on its own command buffer: copy
    /// `x` in, multiply, copy `y` out. Never called with a token step half
    /// recorded, since both hold the GPU lock for their whole length.
    fn product_now(&mut self, w: &Weights, n_in: usize, n_out: usize, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        let Weights::Quant { q, s, col, .. } = *w else { return Err("not 4-bit".into()) };
        let n = x.len() / n_in;
        for (slot, len) in [(0, x.len()), (1, y.len())] {
            if self.staging[slot].as_ref().is_none_or(|b| b.len() < len) {
                self.staging[slot] = Some(self.alloc(len)?);
            }
        }
        let (xb, yb) = (self.staging[0].as_ref().unwrap().b.clone(), self.staging[1].as_ref().unwrap().b.clone());
        self.staging[0].as_mut().unwrap().values_mut()[..x.len()].copy_from_slice(x);
        let wq = self.locate(q)?.ok_or("weights outside a weight file")?;
        let ws = self.locate(s)?.ok_or("weights outside a weight file")?;
        if wq.1 % 16 != 0 || ws.1 % 2 != 0 {
            return Err("4-bit blocks not 16-byte aligned".into());
        }
        let col = col.map(|c| self.copy_of(c)).transpose()?;
        let dims = [n_in as u32, n_out as u32, col.is_some() as u32, n as u32];
        let col = col.unwrap_or_else(|| (xb.clone(), 0));
        let cmd = self.queue.commandBuffer().ok_or("no command buffer")?;
        let enc = cmd.computeCommandEncoder().ok_or("no compute encoder")?;
        enc.setComputePipelineState(&self.pipes[MM_Q4]);
        // SAFETY: the kernel reads these bindings with these types; the
        // buffers outlive the wait below.
        unsafe {
            for (i, (b, off)) in [(&wq.0, wq.1), (&ws.0, ws.1), (&xb, 0), (&yb, 0), (&col.0, col.1)].into_iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), off as _, i as _);
            }
            enc.setBytes_length_atIndex(NonNull::new(dims.as_ptr() as *mut c_void).unwrap(), 16, 5);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: n_out.div_ceil(64) as _, height: n.div_ceil(32) as _, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        if cmd.status() == MTLCommandBufferStatus::Error {
            return Err(cmd.error().map_or("GPU command failed".into(), |e| e.to_string()));
        }
        y.copy_from_slice(&self.staging[1].as_ref().unwrap().values()[..y.len()]);
        Ok(())
    }

    /// RMS norm of every `dim`-wide row of `x` (or of `out` itself) into `out`.
    pub(crate) fn rms_into(&mut self, out: &mut Buf, x: Option<&Buf>, w: &Buf, dim: usize, eps: f32, plus: f32) -> Result<(), String> {
        let rows = out.len() / dim;
        let src = x.map_or(out.b.clone(), |x| x.b.clone());
        let dim_u = [dim as u32];
        self.run(RMS, &[Arg::B(&out.b, 0), Arg::B(&src, 0), Arg::B(&w.b, 0), Arg::U(&dim_u), Arg::F(eps), Arg::F(plus)], (rows, 1), 256)
    }

    pub(crate) fn add(&mut self, x: &mut Buf, y: &Buf, gate: Option<(&Buf, usize)>, dim: usize) -> Result<(), String> {
        let dims = [gate.is_some() as u32, dim as u32, x.len() as u32];
        let (g, start) = gate.map_or((&y.b, 0), |(g, s)| (&g.b, s * 4));
        let n = x.len();
        self.run_elems(ADD, &[Arg::B(&x.b, 0), Arg::B(&y.b, 0), Arg::B(g, start), Arg::U(&dims)], n)
    }

    pub(crate) fn silu_mul(&mut self, gt: &mut Buf, u: &Buf) -> Result<(), String> {
        let n = gt.len();
        self.run_elems(SILU_MUL, &[Arg::B(&gt.b, 0), Arg::B(&u.b, 0), Arg::U(&[n as u32])], n)
    }

    pub(crate) fn new_kv(&self, cfg: &crate::model::Config, layers: usize, cap: usize, half: usize) -> Result<Kv, String> {
        let kvd = cfg.kv_dim();
        let qd = cfg.num_attention_heads * cfg.head_dim();
        let output = 2 * layers * kvd + cfg.vocab_size;
        let k = (0..layers).map(|_| self.alloc(cap * kvd)).collect::<Result<Vec<_>, _>>()?;
        let v = (0..layers).map(|_| self.alloc(cap * kvd)).collect::<Result<Vec<_>, _>>()?;
        let work = DecodeWork {
            x: self.alloc(cfg.hidden_size)?,
            h: self.alloc(cfg.hidden_size)?,
            q: self.alloc(qd)?,
            k: self.alloc(kvd)?,
            v: self.alloc(kvd)?,
            attention: self.alloc(qd)?,
            residual: self.alloc(cfg.hidden_size)?,
            gate: self.alloc(cfg.intermediate_size)?,
            up: self.alloc(cfg.intermediate_size)?,
            cos: self.alloc(half)?,
            sin: self.alloc(half)?,
            output: self.alloc(output)?,
            host: vec![0.0; output],
        };
        Ok(Kv { k, v, len: 0, cap, scores: self.alloc(cfg.num_attention_heads * cap)?, work })
    }

    pub(crate) fn rope_half(&mut self, x: &mut Buf, cos: &Buf, sin: &Buf, hd: usize) -> Result<(), String> {
        let half = cos.len();
        let total = x.len() / hd * half;
        let dims = [hd as u32, half as u32, total as u32];
        self.run_elems(ROPE_HALF, &[Arg::B(&x.b, 0), Arg::B(&cos.b, 0), Arg::B(&sin.b, 0), Arg::U(&dims)], total)
    }

    pub(crate) fn cache_kv(&mut self, kv: &mut Kv, layer: usize, pos: usize, hd: usize) -> Result<(), String> {
        let w = &kv.work;
        let kvd = w.k.len();
        let dims = [hd as u32, w.cos.len() as u32, kvd as u32];
        let (kd, vd, out) = (kv.k[layer].b.clone(), kv.v[layer].b.clone(), w.output.b.clone());
        let (k, v, cs, sn) = (w.k.b.clone(), w.v.b.clone(), w.cos.b.clone(), w.sin.b.clone());
        let row = pos * kvd * 4;
        self.run_elems(
            CACHE_KV,
            &[Arg::B(&kd, row), Arg::B(&vd, row), Arg::B(&out, layer * 2 * kvd * 4), Arg::B(&k, 0), Arg::B(&v, 0), Arg::B(&cs, 0), Arg::B(&sn, 0), Arg::U(&dims)],
            kvd,
        )
    }

    /// One query per head against the first `len` positions of a layer's cache.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_one(&mut self, kv: &mut Kv, layer: usize, heads: usize, group: usize, hd: usize, len: usize, scale: f32) -> Result<(), String> {
        let kvd = heads / group * hd;
        let dims = [group as u32, hd as u32, kvd as u32, len as u32, kv.cap as u32];
        let (out, q, kc, vc, s) = (kv.work.attention.b.clone(), kv.work.q.b.clone(), kv.k[layer].b.clone(), kv.v[layer].b.clone(), kv.scores.b.clone());
        self.run(ATTEND_ONE, &[Arg::B(&out, 0), Arg::B(&q, 0), Arg::B(&kc, 0), Arg::B(&vc, 0), Arg::B(&s, 0), Arg::U(&dims), Arg::F(scale)], (heads, 1), 256)
    }

    /// Run everything recorded since the last call, wait for it, and copy
    /// the first `len` output values to `work.host`.
    pub(crate) fn read_decode_output(&mut self, work: &mut DecodeWork, len: usize) -> Result<(), String> {
        if let (Some(enc), Some(cmd)) = (self.enc.take(), self.cmd.take()) {
            enc.endEncoding();
            let encoded = self.begun.take().map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
            let committed = std::time::Instant::now();
            cmd.commit();
            cmd.waitUntilCompleted();
            if std::env::var_os("DINO_PROFILE").is_some() {
                eprintln!(
                    "metal: recording {encoded:.2} ms, GPU {:.2} ms, commit to done {:.2} ms",
                    (cmd.GPUEndTime() - cmd.GPUStartTime()) * 1e3,
                    committed.elapsed().as_secs_f64() * 1e3
                );
            }
            if cmd.status() == MTLCommandBufferStatus::Error {
                return Err(cmd.error().map_or("GPU command failed".into(), |e| e.to_string()));
            }
        }
        work.host[..len].copy_from_slice(&work.output.values()[..len]);
        Ok(())
    }
}
