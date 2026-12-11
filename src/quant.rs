//! Weight quantizer and the kernels that compute on quantized weights.
//!
//! A matrix row is cut into blocks of 32 weights. Each block stores two
//! bytes of header and 32 small integers.
//!   Q8: integers in -127..=127, one byte each   -> 8.5 bits per weight
//!       header is a bfloat16 scale; weight = scale * integer
//!   Q4: integers in 0..=15, two per byte          -> 4.5 bits per weight
//!       header is a scale and a zero point; weight = scale * (integer - zero)
//! In a Q4 block, byte `i` holds weight `i` in its low half and weight
//! `i + 16` in its high half. Its header is 16 bits, little-endian: the low
//! 10 are the scale, `2^(code / 32 - 26)`, and the high 6 are the zero point
//! in quarters of a level. A zero point lets a block whose weights are not
//! centred on zero use all sixteen levels; measured on a real model it more
//! than halved the quality lost at 4 bits, at the same file size.

use crate::weights::{bf16, Result, Weights};
use serde_json::json;
use std::io::Write;
use std::path::Path;

pub const BLOCK: usize = 32;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Bits {
    /// Integers 0..=3 with the 4-bit header: 2.5 bits per weight. Byte `i`
    /// of a block holds weights `i`, `i + 8`, `i + 16`, `i + 24`, two bits
    /// each from the lowest. Computed through f32 (`dequantize_row`), never
    /// the integer kernels.
    Q2,
    /// Integers 0..=7 with the 4-bit header: 3.5 bits per weight. A block
    /// stores the low two bits in Q2 order, followed by four bytes holding
    /// the high bits of eight consecutive weights each, low bit first.
    Q3,
    Q4,
    Q8,
}

impl Bits {
    /// Bytes of integer data for a row of `n_in` weights.
    pub fn row_bytes(self, n_in: usize) -> usize {
        match self {
            Bits::Q2 => n_in / 4,
            Bits::Q3 => n_in / BLOCK * 12,
            Bits::Q4 => n_in / 2,
            Bits::Q8 => n_in,
        }
    }

    fn dtype(self) -> &'static str {
        match self {
            Bits::Q2 | Bits::Q3 | Bits::Q4 => "U8",
            Bits::Q8 => "I8",
        }
    }

    /// Type of the per-block header. Files written before 4-bit blocks had
    /// a zero point used BF16 for both, so they are refused, not misread.
    fn header_dtype(self) -> &'static str {
        match self {
            Bits::Q2 | Bits::Q3 | Bits::Q4 => "U16",
            Bits::Q8 => "BF16",
        }
    }
}

/// Smallest bfloat16 value that is not below `x` (for `x >= 0`).
/// Rounding the scale up means no weight in the block can overflow its range.
fn ceil_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits >> 16) + u32::from(bits & 0xFFFF != 0)) as u16
}

fn bf16_value(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Starting ranges tried per 4-bit block, each a little narrower than the last.
const SEARCH_STEPS: usize = 12;

/// The 1024 scales a 4-bit block can have: `2^(code / 32 - 26)`, about 2%
/// apart, from far below any real weight to far above.
fn q4_scales() -> &'static [f32; 1024] {
    static TABLE: std::sync::OnceLock<[f32; 1024]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|code| 2f32.powf(code as f32 / 32.0 - 26.0)))
}

/// A 4-bit block's header: (scale code, zero point in quarter levels).
#[inline]
fn q4_header(s: &[u8]) -> (usize, i32) {
    let code = u16::from_le_bytes([s[0], s[1]]);
    ((code & 1023) as usize, (code >> 10) as i32)
}

/// One 8-bit block: the largest weight goes on the top level.
fn quantize_block_q8(block: &[f32]) -> (u16, [i8; BLOCK]) {
    let max = block.iter().fold(0f32, |m, v| m.max(v.abs()));
    let scale = ceil_bf16(max / 127.0);
    let inv = if bf16_value(scale) > 0.0 { 1.0 / bf16_value(scale) } else { 0.0 };
    (scale, std::array::from_fn(|i| (block[i] * inv).round().clamp(-127.0, 127.0) as i8))
}

/// Pick the header and integers for one 4-bit block.
///
/// A weight is stored as `scale * (integer - zero)` with integers 0..=15.
/// Starting from the block's own range, the integers are chosen, then the
/// scale and zero point that fit those integers best (least squares) are
/// solved for, and so on; the result is snapped to what the header can hold
/// and the integers chosen once more. Narrower starting ranges are tried
/// too, since clipping one outlier often serves the other 31 weights better.
///
/// `importance`, when given, weights each weight's error by how strongly its
/// input column is driven in real use (from `dino calibrate`), so the fit
/// protects the weights that move the output most.
fn quantize_block_q4(block: &[f32], importance: Option<&[f32]>) -> (u16, [i8; BLOCK]) {
    quantize_block_zero(block, importance, 15.0)
}

/// `quantize_block_q4` with a configurable number of quantization levels.
fn quantize_block_zero(block: &[f32], importance: Option<&[f32]>, top: f32) -> (u16, [i8; BLOCK]) {
    let table = q4_scales();
    let weight = |i: usize| importance.map_or(1.0, |imp| imp[i]);
    // The range always includes zero, as the zero point must lie within the levels.
    let low = block.iter().fold(0f32, |m, v| m.min(*v));
    let high = block.iter().fold(0f32, |m, v| m.max(*v));
    let mut best = (0u16, [0i8; BLOCK]);
    if !(high - low > 0.0) || !(high - low).is_finite() {
        return best; // all zero: scale code 0, zero point 0, integers 0
    }
    let ints = |scale: f32, offset: f32| -> [i8; BLOCK] { std::array::from_fn(|i| ((block[i] - offset) / scale).round().clamp(0.0, top) as i8) };
    let total: f32 = (0..BLOCK).map(weight).sum();
    let mut best_error = f32::INFINITY;
    for step in 0..=SEARCH_STEPS {
        let shrink = 1.0 - 0.04 * step as f32;
        let (mut scale, mut offset) = ((high - low) * shrink / top, low * shrink);
        let mut q = ints(scale, offset);
        let mut code = 0u16;
        for round in 0..3 {
            // Weighted least squares for block ~ scale * q + offset.
            let (mut sq, mut sx, mut sqq, mut sqx) = (0f32, 0f32, 0f32, 0f32);
            for i in 0..BLOCK {
                let (w, v) = (weight(i), q[i] as f32);
                sq += w * v;
                sx += w * block[i];
                sqq += w * v * v;
                sqx += w * v * block[i];
            }
            let det = total * sqq - sq * sq;
            if det > 1e-6 * total * sqq {
                let fitted = (total * sqx - sq * sx) / det;
                if fitted > 0.0 && fitted.is_finite() {
                    (scale, offset) = (fitted, (sx - fitted * sq) / total);
                }
            }
            if round == 2 {
                let scale_code = ((scale.log2() + 26.0) * 32.0).round().clamp(0.0, 1023.0);
                scale = table[scale_code as usize];
                let zero = (-offset / scale * 4.0).round().clamp(0.0, (4.0 * top).min(63.0));
                offset = -scale * zero / 4.0;
                code = scale_code as u16 | (zero as u16) << 10;
            }
            q = ints(scale, offset);
        }
        let error: f32 = (0..BLOCK).map(|i| weight(i) * (block[i] - (scale * q[i] as f32 + offset)).powi(2)).sum();
        if error < best_error {
            (best_error, best) = (error, (code, q));
        }
    }
    best
}

/// Quantize blocks starting at block number `first` of the matrix.
fn quantize_part(w: &[f32], bits: Bits, importance: Option<&[f32]>, first: usize) -> (Vec<u8>, Vec<u8>) {
    let mut q = Vec::with_capacity(bits.row_bytes(w.len()));
    let mut s = Vec::with_capacity(w.len() / BLOCK * 2);
    for (b, block) in w.chunks_exact(BLOCK).enumerate() {
        // Importance is per input column, so it repeats for every row.
        let imp = importance.map(|imp| &imp[(first + b) % (imp.len() / BLOCK) * BLOCK..][..BLOCK]);
        let (header, ints) = match bits {
            Bits::Q8 => quantize_block_q8(block),
            Bits::Q4 => quantize_block_q4(block, imp),
            Bits::Q3 => quantize_block_zero(block, imp, 7.0),
            Bits::Q2 => quantize_block_zero(block, imp, 3.0),
        };
        s.extend_from_slice(&header.to_le_bytes());
        match bits {
            Bits::Q8 => q.extend(ints.iter().map(|&v| v as u8)),
            Bits::Q4 => q.extend((0..16).map(|i| (ints[i] | ints[i + 16] << 4) as u8)),
            Bits::Q2 | Bits::Q3 => {
                q.extend((0..8).map(|i| {
                    (ints[i] as u8 & 3)
                        | (ints[i + 8] as u8 & 3) << 2
                        | (ints[i + 16] as u8 & 3) << 4
                        | (ints[i + 24] as u8 & 3) << 6
                }));
                if bits == Bits::Q3 {
                    q.extend(ints.chunks_exact(8).map(|group| {
                        group.iter().enumerate().fold(0u8, |byte, (i, &v)| byte | ((v as u8 >> 2) << i))
                    }));
                }
            }
        }
    }
    (q, s)
}

/// Share of the average importance added to every column, so a column that
/// happened to stay quiet during calibration is still quantized with care.
const IMPORTANCE_FLOOR: f32 = 0.01;

/// Quantize a matrix whose row length is a multiple of 32, using every core.
/// `importance` holds one value per input column (row length), or `None`.
/// Returns (integer bytes, scale bytes).
pub fn quantize(w: &[f32], bits: Bits, importance: Option<&[f32]>) -> (Vec<u8>, Vec<u8>) {
    let importance: Option<Vec<f32>> = importance.filter(|imp| !imp.is_empty() && imp.len() % BLOCK == 0).map(|imp| {
        let floor = imp.iter().sum::<f32>() / imp.len() as f32 * IMPORTANCE_FLOOR;
        imp.iter().map(|v| v + floor).collect()
    });
    let importance = importance.as_deref().filter(|imp| imp.iter().all(|v| v.is_finite() && *v > 0.0));
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per_thread = (w.len() / BLOCK).div_ceil(threads).max(1);
    let parts: Vec<(Vec<u8>, Vec<u8>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = w
            .chunks(per_thread * BLOCK)
            .enumerate()
            .map(|(i, part)| scope.spawn(move || quantize_part(part, bits, importance, i * per_thread)))
            .collect();
        handles.into_iter().map(|h| h.join().expect("quantizer thread panicked")).collect()
    });
    let mut q = Vec::with_capacity(bits.row_bytes(w.len()));
    let mut s = Vec::with_capacity(w.len() / BLOCK * 2);
    for (pq, ps) in parts {
        q.extend_from_slice(&pq);
        s.extend_from_slice(&ps);
    }
    (q, s)
}

/// A quantized matrix.
pub struct Quantized {
    pub q: Vec<u8>,
    pub s: Vec<u8>,
    /// One factor per input column, present when calibration was used. The
    /// stored weights are the real ones with column `j` divided by `col[j]`,
    /// so inputs are multiplied by `col` before the product.
    pub col: Option<Vec<f32>>,
    /// Expected output error over expected output size for this matrix.
    /// Used to pick the column scaling. Measured on a real model, it does
    /// not predict which matrices hurt final output most; `dino quantize mix
    /// --text` measures that directly instead.
    #[allow(dead_code)]
    pub noise: f64,
}

/// Squared error over squared size, each value weighted by its column's importance.
fn noise(w: &[f32], back: &[f32], n_in: usize, importance: Option<&[f32]>) -> f64 {
    let weight = |i: usize| importance.map_or(1.0, |imp| imp[i % n_in] as f64);
    let (mut error, mut signal) = (0f64, 0f64);
    for (i, (a, b)) in w.iter().zip(back).enumerate() {
        error += weight(i) * ((a - b) as f64) * ((a - b) as f64);
        signal += weight(i) * (*a as f64) * (*a as f64);
    }
    if signal > 0.0 { error / signal } else { 0.0 }
}

/// Strengths of column scaling tried per matrix; 0 is none.
const ALPHAS: [f32; 4] = [0.0, 0.25, 0.5, 0.75];

/// Largest factor, either way, a column may be scaled by.
const COL_LIMIT: f32 = 64.0;

/// Quantize a whole matrix `[rows, n_in]`, using calibration when given.
///
/// A column whose input is usually large turns weight error into output
/// error more than a quiet column does. Before quantizing, each column is
/// multiplied by a power of its input size, so those columns take up more of
/// the integer range and are stored more finely; the inverse factor is kept
/// and applied to the input at run time. Several powers are tried and the one
/// with the least expected output error is kept. No scaling is one of them,
/// so by that measure this never loses to plain quantization.
pub fn quantize_matrix(w: &[f32], n_in: usize, bits: Bits, importance: Option<&[f32]>) -> Quantized {
    let usable = |imp: &&[f32]| imp.len() == n_in && n_in % BLOCK == 0 && imp.iter().all(|v| v.is_finite() && *v >= 0.0) && imp.iter().any(|v| *v > 0.0);
    let Some(importance) = importance.filter(usable) else {
        let (q, s) = quantize(w, bits, None);
        let mut back = vec![0f32; w.len()];
        dequantize_row(&q, &s, bits, &mut back);
        return Quantized { noise: noise(w, &back, n_in.max(1), None), q, s, col: None };
    };
    let mean = importance.iter().sum::<f32>() / n_in as f32;
    let importance: Vec<f32> = importance.iter().map(|v| v + mean * IMPORTANCE_FLOOR).collect();
    let mut best: Option<(f64, Quantized)> = None;
    for alpha in ALPHAS {
        let factor: Vec<f32> = importance.iter().map(|v| (v / mean).powf(alpha / 2.0).clamp(1.0 / COL_LIMIT, COL_LIMIT)).collect();
        let scaled: Vec<f32> = w.chunks_exact(n_in).flat_map(|row| row.iter().zip(&factor).map(|(v, f)| v * f)).collect();
        // Inputs shrink by the factor, so their importance shrinks by its square.
        let scaled_importance: Vec<f32> = importance.iter().zip(&factor).map(|(i, f)| i / (f * f)).collect();
        let (q, s) = quantize(&scaled, bits, Some(&scaled_importance));
        let mut back = vec![0f32; scaled.len()];
        dequantize_row(&q, &s, bits, &mut back);
        // Scaling leaves the expected output size unchanged, so this ratio
        // compares strengths fairly.
        let error = noise(&scaled, &back, n_in, Some(&scaled_importance));
        if best.as_ref().is_none_or(|(e, _)| error < *e) {
            best = Some((error, Quantized { q, s, col: Some(factor.iter().map(|f| 1.0 / f).collect()), noise: error }));
        }
    }
    best.expect("at least one strength is tried").1
}

/// Dot product of one quantized row with `x`.
#[inline]
pub fn dot(bits: Bits, q: &[u8], s: &[u8], x: &[f32]) -> f32 {
    match bits {
        Bits::Q8 => dot_q8(q, s, x),
        Bits::Q4 => dot_q4(q, s, x),
        Bits::Q2 | Bits::Q3 => q.chunks_exact(bits.row_bytes(BLOCK))
            .zip(s.chunks_exact(2))
            .zip(x.chunks_exact(BLOCK))
            .flat_map(|((q, s), x)| {
                let mut w = [0.0; BLOCK];
                dequantize_low_block(q, s, &mut w);
                w.into_iter().zip(x).map(|(w, x)| w * x)
            })
            .sum(),
    }
}

/// Dot product of one Q8 row with `x`.
#[inline]
pub fn dot_q8(q: &[u8], s: &[u8], x: &[f32]) -> f32 {
    // Eight running sums carried across the whole row let the compiler use
    // vector instructions and add them up once at the end.
    let mut acc = [0f32; 8];
    for ((qb, sb), xb) in q.chunks_exact(BLOCK).zip(s.chunks_exact(2)).zip(x.chunks_exact(BLOCK)) {
        let scale = bf16(sb);
        for (qc, xc) in qb.chunks_exact(8).zip(xb.chunks_exact(8)) {
            for i in 0..8 {
                acc[i] += (qc[i] as i8) as f32 * scale * xc[i];
            }
        }
    }
    acc.iter().sum()
}

/// Dot product of one Q4 row with `x`.
#[inline]
pub fn dot_q4(q: &[u8], s: &[u8], x: &[f32]) -> f32 {
    let table = q4_scales();
    let mut acc = [0f32; 8];
    for ((qb, sb), xb) in q.chunks_exact(BLOCK / 2).zip(s.chunks_exact(2)).zip(x.chunks_exact(BLOCK)) {
        let (code, zero) = q4_header(sb);
        let (scale, zero) = (table[code], zero as f32 * 0.25);
        // Unpack to one byte per weight first: plain byte operations that the
        // compiler turns into vector instructions, then the Q8 loop.
        let mut w = [0i8; BLOCK];
        unpack_q4(qb, &mut w);
        for (wc, xc) in w.chunks_exact(8).zip(xb.chunks_exact(8)) {
            for i in 0..8 {
                acc[i] += (wc[i] as f32 - zero) * scale * xc[i];
            }
        }
    }
    acc.iter().sum()
}

/// Largest integer an input value is rounded to: 127 * 128 + 63, about 15
/// bits. Measured on a real model, 8-bit inputs cost more accuracy than 8-bit
/// weights did; this precision costs nothing measurable.
const INPUT_LEVELS: f32 = 16319.0;

/// An input vector rounded to integers, block by block, so the weight
/// kernels can run on integers. Made once per matrix product and reused for
/// every row.
///
/// Each integer is held as two signed bytes, `value = 128 * hi + lo`. A
/// product of 8-bit weights with a 16-bit input needs wide multiplies; with
/// the input split this way it becomes two products of bytes with bytes,
/// which processors do sixteen at a time.
#[derive(Default)]
pub struct IntInput {
    hi: Vec<i8>,
    lo: Vec<i8>,
    scale: Vec<f32>,
    /// Sum of each block's integers, which a 4-bit block's zero point multiplies.
    sum: Vec<i32>,
    /// Rounded to 8 bits only: `hi` holds the whole value and `lo` is unused.
    eight: bool,
}

/// Which arithmetic a product with quantized weights uses.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kernel {
    /// Inputs stay f32. Slowest; what the reference check is held to.
    Exact,
    /// Inputs rounded to about 15 bits. Measured indistinguishable from exact.
    Fast,
    /// Inputs rounded to 8 bits, one byte-product pass instead of two. This
    /// is what llama.cpp does. Faster, with a quality cost that depends on
    /// the model and should be measured (`dino drift`), not assumed.
    Fast8,
}

impl IntInput {
    pub fn set(&mut self, x: &[f32], eight: bool) {
        self.eight = eight;
        self.hi.resize(x.len(), 0);
        self.lo.resize(x.len(), 0);
        self.scale.resize(x.len() / BLOCK, 0.0);
        self.sum.resize(x.len() / BLOCK, 0);
        if eight {
            for (((xb, hb), s), sum) in x.chunks_exact(BLOCK).zip(self.hi.chunks_exact_mut(BLOCK)).zip(&mut self.scale).zip(&mut self.sum) {
                let max = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
                *s = max / 127.0;
                let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
                for i in 0..BLOCK {
                    hb[i] = (xb[i] * inv).round() as i8;
                }
                *sum = hb.iter().map(|v| *v as i32).sum();
            }
            self.lo.fill(0);
            return;
        }
        let blocks = x.chunks_exact(BLOCK).zip(self.hi.chunks_exact_mut(BLOCK)).zip(self.lo.chunks_exact_mut(BLOCK)).zip(&mut self.scale).zip(&mut self.sum);
        for ((((xb, hb), lb), s), sum) in blocks {
            let max = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            *s = max / INPUT_LEVELS;
            let inv = if max > 0.0 { INPUT_LEVELS / max } else { 0.0 };
            *sum = 0;
            for i in 0..BLOCK {
                let q = (xb[i] * inv).round() as i32;
                *sum += q;
                // hi is q / 128 rounded to nearest, so lo stays within -64..=63.
                let hi = (q + 64) >> 7;
                hb[i] = hi as i8;
                lb[i] = (q - (hi << 7)) as i8;
            }
        }
    }
}

/// Blocks of `x` that are safe to read.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn fits(x: &IntInput) -> usize {
    (x.hi.len() / BLOCK).min(x.lo.len() / BLOCK).min(x.scale.len()).min(x.sum.len())
}

/// What a block's two header bytes mean: (scale, zero point in quarters).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
unsafe fn header<const Q4: bool>(s: &[u8], b: usize, table: &[f32; 1024]) -> (f32, i32) {
    // SAFETY: the caller keeps `b` within `s`.
    let bytes = unsafe { s.get_unchecked(b * 2..b * 2 + 2) };
    if Q4 {
        let (code, zero) = q4_header(bytes);
        (table[code], zero)
    } else {
        (bf16(bytes), 0)
    }
}

/// Kernels written with ARM vector instructions.
///
/// The byte dot-product instruction (`sdot`: sixteen byte products summed
/// into four 32-bit lanes) has no stable Rust intrinsic, so it is issued
/// through inline assembly. Everything else uses the standard intrinsics.
/// Sums stay in four lanes for the whole row and are added up once at the
/// end. Letting the compiler vectorize plain loops instead reached about
/// half this speed, and rewriting those loops to hint at lanes made the
/// compiler stop vectorizing altogether.
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{fits, header, q4_scales, IntInput, BLOCK};
    use std::arch::aarch64::*;
    use std::arch::asm;

    /// `acc + (a . b)`, four byte products per lane.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        // SAFETY: the caller guarantees the dot-product extension is present.
        unsafe {
            asm!(
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) acc,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        acc
    }

    /// One block: weights `w0`, `w1` against the input's two byte planes,
    /// scaled and added to the running lanes.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn block(acc: float32x4_t, w0: int8x16_t, w1: int8x16_t, hi: *const i8, lo: *const i8, scale: f32) -> float32x4_t {
        // SAFETY: `hi` and `lo` each point at 32 readable bytes.
        unsafe {
            let zero = vdupq_n_s32(0);
            let high = sdot(sdot(zero, w0, vld1q_s8(hi)), w1, vld1q_s8(hi.add(16)));
            let low = sdot(sdot(zero, w0, vld1q_s8(lo)), w1, vld1q_s8(lo.add(16)));
            // value = 128 * high + low
            let sum = vaddq_s32(vshlq_n_s32::<7>(high), low);
            vaddq_f32(acc, vmulq_n_f32(vcvtq_f32_s32(sum), scale))
        }
    }

    /// One block against an input held in a single byte plane.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn block8(acc: float32x4_t, w0: int8x16_t, w1: int8x16_t, x: *const i8, scale: f32) -> float32x4_t {
        // SAFETY: `x` points at 32 readable bytes.
        unsafe {
            let sum = sdot(sdot(vdupq_n_s32(0), w0, vld1q_s8(x)), w1, vld1q_s8(x.add(16)));
            vaddq_f32(acc, vmulq_n_f32(vcvtq_f32_s32(sum), scale))
        }
    }

    /// One block of one-byte weights against one input: the block's product
    /// is added to `acc`, and a 4-bit block's zero-point term to `zeros`.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn one<const Q4: bool>(acc: &mut float32x4_t, zeros: &mut f32, w0: int8x16_t, w1: int8x16_t, base: f32, zero: i32, x: &IntInput, b: usize) {
        // SAFETY: the caller keeps `b` within the input's blocks.
        unsafe {
            let scale = base * x.scale.get_unchecked(b);
            // sum(scale * (q - zero) * x) = scale * (sum(q * x) - zero * sum(x)).
            // 8-bit weights have no zero point; leaving the term out of
            // their kernel was measured worth a sixth of their speed.
            if Q4 {
                *zeros += (zero * x.sum.get_unchecked(b)) as f32 * scale;
            }
            let at = b * BLOCK;
            *acc = if x.eight { block8(*acc, w0, w1, x.hi.as_ptr().add(at), scale) } else { block(*acc, w0, w1, x.hi.as_ptr().add(at), x.lo.as_ptr().add(at), scale) };
        }
    }

    // Every kernel below keeps two running sums, one for even blocks and one
    // for odd, added together at the end. With a single sum each block waits
    // for the previous block's addition to finish, which was measured to cap
    // speed at one block per three processor cycles whatever else was done.
    // All of them split blocks the same way, so they agree bit for bit.

    /// Finish a row: both running sums, less the zero-point terms.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn finish(acc: [float32x4_t; 2], zeros: [f32; 2]) -> f32 {
        // SAFETY: plain arithmetic on values.
        vaddvq_f32(vaddq_f32(acc[0], acc[1])) - 0.25 * (zeros[0] + zeros[1])
    }

    /// Weights already one byte each: signed 8-bit weights with bfloat16
    /// scales, or (`q4`) unpacked 4-bit integers with 4-bit block headers.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_weights<const Q4: bool>(w: &[i8], s: &[u8], x: &IntInput) -> f32 {
        let blocks = (w.len() / BLOCK).min(s.len() / 2).min(fits(x));
        let table = q4_scales();
        // SAFETY: every pointer stays within its slice: `blocks` is bounded
        // by each slice's length.
        unsafe {
            let (mut a0, mut a1, mut z0, mut z1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), 0f32, 0f32);
            let load = |b: usize| (vld1q_s8(w.as_ptr().add(b * BLOCK)), vld1q_s8(w.as_ptr().add(b * BLOCK + 16)), header::<Q4>(s, b, table));
            let mut b = 0;
            while b + 1 < blocks {
                let ((w0, w1, (base, zero)), (v0, v1, (base1, zero1))) = (load(b), load(b + 1));
                one::<Q4>(&mut a0, &mut z0, w0, w1, base, zero, x, b);
                one::<Q4>(&mut a1, &mut z1, v0, v1, base1, zero1, x, b + 1);
                b += 2;
            }
            if b < blocks {
                let (w0, w1, (base, zero)) = load(b);
                one::<Q4>(&mut a0, &mut z0, w0, w1, base, zero, x, b);
            }
            finish([a0, a1], [z0, z1])
        }
    }

    /// `dot_weights` for four inputs at once: each block of weights is
    /// loaded and its header decoded once, then meets all four inputs. Each
    /// result is computed by the same operations in the same order as
    /// `dot_weights` would use, so the two agree bit for bit.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_weights4<const Q4: bool>(w: &[i8], s: &[u8], x: [&IntInput; 4]) -> [f32; 4] {
        let blocks = (w.len() / BLOCK).min(s.len() / 2).min(x.iter().map(|x| fits(x)).min().unwrap_or(0));
        let table = q4_scales();
        // SAFETY: as in `dot_weights`.
        unsafe {
            // Sixteen running sums, each its own named variable: held in an
            // array they were measured to live in memory, not in registers,
            // and the kernel ran at little over half its speed.
            let z = vdupq_n_f32(0.0);
            let (mut e0, mut e1, mut e2, mut e3, mut o0, mut o1, mut o2, mut o3) = (z, z, z, z, z, z, z, z);
            let (mut ze0, mut ze1, mut ze2, mut ze3, mut zo0, mut zo1, mut zo2, mut zo3) = (0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
            let load = |b: usize| (vld1q_s8(w.as_ptr().add(b * BLOCK)), vld1q_s8(w.as_ptr().add(b * BLOCK + 16)), header::<Q4>(s, b, table));
            let mut b = 0;
            while b < blocks {
                let (w0, w1, (base, zero)) = load(b);
                one::<Q4>(&mut e0, &mut ze0, w0, w1, base, zero, x[0], b);
                one::<Q4>(&mut e1, &mut ze1, w0, w1, base, zero, x[1], b);
                one::<Q4>(&mut e2, &mut ze2, w0, w1, base, zero, x[2], b);
                one::<Q4>(&mut e3, &mut ze3, w0, w1, base, zero, x[3], b);
                if b + 1 < blocks {
                    let (w0, w1, (base, zero)) = load(b + 1);
                    one::<Q4>(&mut o0, &mut zo0, w0, w1, base, zero, x[0], b + 1);
                    one::<Q4>(&mut o1, &mut zo1, w0, w1, base, zero, x[1], b + 1);
                    one::<Q4>(&mut o2, &mut zo2, w0, w1, base, zero, x[2], b + 1);
                    one::<Q4>(&mut o3, &mut zo3, w0, w1, base, zero, x[3], b + 1);
                }
                b += 2;
            }
            [finish([e0, o0], [ze0, zo0]), finish([e1, o1], [ze1, zo1]), finish([e2, o2], [ze2, zo2]), finish([e3, o3], [ze3, zo3])]
        }
    }

    /// 4-bit weights as stored: byte `i` of a block holds weight `i` in its
    /// low half and weight `i + 16` in its high half.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_q4(q: &[u8], s: &[u8], x: &IntInput) -> f32 {
        let blocks = (q.len() / (BLOCK / 2)).min(s.len() / 2).min(fits(x));
        let table = q4_scales();
        // SAFETY: as in `dot_weights`.
        unsafe {
            let mask = vdupq_n_u8(15);
            let (mut a0, mut a1, mut z0, mut z1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), 0f32, 0f32);
            let load = |b: usize| {
                let packed = vld1q_u8(q.as_ptr().add(b * (BLOCK / 2)));
                (vreinterpretq_s8_u8(vandq_u8(packed, mask)), vreinterpretq_s8_u8(vshrq_n_u8::<4>(packed)), header::<true>(s, b, table))
            };
            let mut b = 0;
            while b + 1 < blocks {
                let ((w0, w1, (base, zero)), (v0, v1, (base1, zero1))) = (load(b), load(b + 1));
                one::<true>(&mut a0, &mut z0, w0, w1, base, zero, x, b);
                one::<true>(&mut a1, &mut z1, v0, v1, base1, zero1, x, b + 1);
                b += 2;
            }
            if b < blocks {
                let (w0, w1, (base, zero)) = load(b);
                one::<true>(&mut a0, &mut z0, w0, w1, base, zero, x, b);
            }
            finish([a0, a1], [z0, z1])
        }
    }
}

/// Kernels written with x86 AVX2 instructions, laid out like the ARM ones:
/// the same per-block steps, the same even/odd running sums, the same
/// finish, so the three kernels here agree bit for bit with each other.
/// They need not agree bit for bit with ARM: a block's 32 products land in
/// eight lanes here and four there, so the float additions group differently.
///
/// A block of 32 weights is one 256-bit register.
// ponytail: plain AVX2 only. AVX-VNNI / AVX-512 VNNI (`vpdpbusd`) would do
// the two multiply-add steps in one instruction; add when measured on real
// x86 hardware to be worth a second code path.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{fits, header, q4_scales, IntInput, BLOCK};
    use std::arch::x86_64::*;

    /// Weights times one byte plane of the input, summed four products per
    /// 32-bit lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn products<const Q4: bool>(w: __m256i, plane: *const i8) -> __m256i {
        // SAFETY: `plane` points at 32 readable bytes.
        unsafe {
            let x = _mm256_loadu_si256(plane.cast());
            // The byte multiply wants its first operand unsigned and adds
            // products in pairs into 16 bits, saturating. 4-bit weights are
            // 0..=15 already. For 8-bit weights, |w| goes first and w's sign
            // moves onto the input, which leaves every product unchanged
            // (input bytes never reach -128, so negating them is exact).
            // No pair can saturate: 2 * 128 * 127 = 32512 is below 32767.
            let pairs = if Q4 { _mm256_maddubs_epi16(w, x) } else { _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)) };
            _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
        }
    }

    /// One block of one-byte weights against one input: the block's product
    /// is added to `acc`, and a 4-bit block's zero-point term to `zeros`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn one<const Q4: bool>(acc: &mut __m256, zeros: &mut f32, w: __m256i, base: f32, zero: i32, x: &IntInput, b: usize) {
        // SAFETY: the caller keeps `b` within the input's blocks, so both
        // planes have 32 readable bytes at `b * BLOCK`.
        unsafe {
            let scale = base * x.scale.get_unchecked(b);
            // sum(scale * (q - zero) * x) = scale * (sum(q * x) - zero * sum(x)).
            if Q4 {
                *zeros += (zero * x.sum.get_unchecked(b)) as f32 * scale;
            }
            let at = b * BLOCK;
            let high = products::<Q4>(w, x.hi.as_ptr().add(at));
            // value = 128 * high + low
            let sum = if x.eight { high } else { _mm256_add_epi32(_mm256_slli_epi32::<7>(high), products::<Q4>(w, x.lo.as_ptr().add(at))) };
            // Multiply then add, never a fused multiply-add: every kernel
            // must round the same way.
            *acc = _mm256_add_ps(*acc, _mm256_mul_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(scale)));
        }
    }

    /// Finish a row: both running sums, less the zero-point terms.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish(acc: [__m256; 2], zeros: [f32; 2]) -> f32 {
        // SAFETY: plain arithmetic on values.
        let sum = _mm256_add_ps(acc[0], acc[1]);
        let quad = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
        let pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
        _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps::<1>(pair, pair))) - 0.25 * (zeros[0] + zeros[1])
    }

    /// Weights already one byte each: signed 8-bit weights with bfloat16
    /// scales, or (`Q4`) unpacked 4-bit integers with 4-bit block headers.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_weights<const Q4: bool>(w: &[i8], s: &[u8], x: &IntInput) -> f32 {
        let blocks = (w.len() / BLOCK).min(s.len() / 2).min(fits(x));
        let table = q4_scales();
        // SAFETY: every pointer stays within its slice: `blocks` is bounded
        // by each slice's length.
        unsafe {
            let (mut a0, mut a1, mut z0, mut z1) = (_mm256_setzero_ps(), _mm256_setzero_ps(), 0f32, 0f32);
            let load = |b: usize| (_mm256_loadu_si256(w.as_ptr().add(b * BLOCK).cast()), header::<Q4>(s, b, table));
            let mut b = 0;
            while b + 1 < blocks {
                let ((w0, (base, zero)), (w1, (base1, zero1))) = (load(b), load(b + 1));
                one::<Q4>(&mut a0, &mut z0, w0, base, zero, x, b);
                one::<Q4>(&mut a1, &mut z1, w1, base1, zero1, x, b + 1);
                b += 2;
            }
            if b < blocks {
                let (w0, (base, zero)) = load(b);
                one::<Q4>(&mut a0, &mut z0, w0, base, zero, x, b);
            }
            finish([a0, a1], [z0, z1])
        }
    }

    /// `dot_weights` for four inputs at once: each block of weights is
    /// loaded and its header decoded once, then meets all four inputs. Each
    /// result is computed by the same operations in the same order as
    /// `dot_weights` would use, so the two agree bit for bit.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_weights4<const Q4: bool>(w: &[i8], s: &[u8], x: [&IntInput; 4]) -> [f32; 4] {
        let blocks = (w.len() / BLOCK).min(s.len() / 2).min(x.iter().map(|x| fits(x)).min().unwrap_or(0));
        let table = q4_scales();
        // SAFETY: as in `dot_weights`.
        unsafe {
            let (mut even, mut odd) = ([_mm256_setzero_ps(); 4], [_mm256_setzero_ps(); 4]);
            let (mut zeros_even, mut zeros_odd) = ([0f32; 4], [0f32; 4]);
            for b in 0..blocks {
                let wb = _mm256_loadu_si256(w.as_ptr().add(b * BLOCK).cast());
                let (base, zero) = header::<Q4>(s, b, table);
                let (acc, zeros) = if b % 2 == 0 { (&mut even, &mut zeros_even) } else { (&mut odd, &mut zeros_odd) };
                for t in 0..4 {
                    one::<Q4>(&mut acc[t], &mut zeros[t], wb, base, zero, x[t], b);
                }
            }
            std::array::from_fn(|t| finish([even[t], odd[t]], [zeros_even[t], zeros_odd[t]]))
        }
    }

    /// 4-bit weights as stored: byte `i` of a block holds weight `i` in its
    /// low half and weight `i + 16` in its high half.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_q4(q: &[u8], s: &[u8], x: &IntInput) -> f32 {
        let blocks = (q.len() / (BLOCK / 2)).min(s.len() / 2).min(fits(x));
        let table = q4_scales();
        // SAFETY: as in `dot_weights`.
        unsafe {
            let mask = _mm_set1_epi8(15);
            let (mut a0, mut a1, mut z0, mut z1) = (_mm256_setzero_ps(), _mm256_setzero_ps(), 0f32, 0f32);
            let load = |b: usize| {
                let packed = _mm_loadu_si128(q.as_ptr().add(b * (BLOCK / 2)).cast());
                // There is no byte shift, so shift 16-bit lanes and mask off
                // the neighbour's bits that came across.
                let (low, high) = (_mm_and_si128(packed, mask), _mm_and_si128(_mm_srli_epi16::<4>(packed), mask));
                (_mm256_set_m128i(high, low), header::<true>(s, b, table))
            };
            let mut b = 0;
            while b + 1 < blocks {
                let ((w0, (base, zero)), (w1, (base1, zero1))) = (load(b), load(b + 1));
                one::<true>(&mut a0, &mut z0, w0, base, zero, x, b);
                one::<true>(&mut a1, &mut z1, w1, base1, zero1, x, b + 1);
                b += 2;
            }
            if b < blocks {
                let (w0, (base, zero)) = load(b);
                one::<true>(&mut a0, &mut z0, w0, base, zero, x, b);
            }
            finish([a0, a1], [z0, z1])
        }
    }
}

/// Whether this x86 processor has AVX2 (nearly all since 2013 do).
#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    static FOUND: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FOUND.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// Whether this processor has the byte dot-product instruction.
#[cfg(target_arch = "aarch64")]
#[inline]
fn has_dotprod() -> bool {
    // Checked once; Apple chips and ARMv8.4 and later always have it.
    static FOUND: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FOUND.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

/// One block on any processor: sum of weight integers times input integers,
/// in the input's integer units.
#[inline]
fn block_sum(w: &[i8], x: &IntInput, b: usize) -> i32 {
    let (hb, lb) = (&x.hi[b * BLOCK..][..BLOCK], &x.lo[b * BLOCK..][..BLOCK]);
    let (mut high, mut low) = (0i32, 0i32);
    for i in 0..BLOCK {
        high += w[i] as i32 * hb[i] as i32;
        low += w[i] as i32 * lb[i] as i32;
    }
    if x.eight { high } else { high * 128 + low }
}

/// Integer dot product of weights already one byte each (`w`), their block
/// headers (`s`), and a quantized input. `bits` says what the bytes and
/// headers mean: 8-bit weights as stored, or 4-bit ones from `unpack_q4`.
/// A block's sums cannot overflow: 32 * 127 * 127 * 128 is below 2^31.
#[inline]
pub fn dot_weights(bits: Bits, w: &[i8], s: &[u8], x: &IntInput) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if has_dotprod() {
        // SAFETY: the instruction's presence was just checked.
        return unsafe { if bits == Bits::Q4 { neon::dot_weights::<true>(w, s, x) } else { neon::dot_weights::<false>(w, s, x) } };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the instructions' presence was just checked.
        return unsafe { if bits == Bits::Q4 { avx2::dot_weights::<true>(w, s, x) } else { avx2::dot_weights::<false>(w, s, x) } };
    }
    // Any other processor: plain loops, which compilers vectorize reasonably.
    let table = q4_scales();
    let mut total = 0f32;
    for (b, (wb, sb)) in w.chunks_exact(BLOCK).zip(s.chunks_exact(2)).enumerate().take(x.scale.len()) {
        let sum = block_sum(wb, x, b);
        total += match bits {
            Bits::Q2 | Bits::Q3 => unreachable!("2- and 3-bit weights are computed through f32"),
            Bits::Q8 => sum as f32 * (bf16(sb) * x.scale[b]),
            Bits::Q4 => {
                let (code, zero) = q4_header(sb);
                (sum as f32 - 0.25 * (zero * x.sum[b]) as f32) * (table[code] * x.scale[b])
            }
        };
    }
    total
}

/// `dot_weights` against four inputs, bit for bit the same results. Reading
/// a prompt spends its time here: the weights are loaded once for four tokens.
#[inline]
pub fn dot_weights4(bits: Bits, w: &[i8], s: &[u8], x: [&IntInput; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    if has_dotprod() {
        // SAFETY: the instruction's presence was just checked.
        return unsafe { if bits == Bits::Q4 { neon::dot_weights4::<true>(w, s, x) } else { neon::dot_weights4::<false>(w, s, x) } };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the instructions' presence was just checked.
        return unsafe { if bits == Bits::Q4 { avx2::dot_weights4::<true>(w, s, x) } else { avx2::dot_weights4::<false>(w, s, x) } };
    }
    x.map(|x| dot_weights(bits, w, s, x))
}

/// Unpack a row of 4-bit weights to one byte each, 0..=15.
#[inline]
pub fn unpack_q4(q: &[u8], out: &mut [i8]) {
    for (qb, ob) in q.chunks_exact(BLOCK / 2).zip(out.chunks_exact_mut(BLOCK)) {
        let (lo, hi) = ob.split_at_mut(16);
        for i in 0..16 {
            lo[i] = (qb[i] & 15) as i8;
        }
        for i in 0..16 {
            hi[i] = (qb[i] >> 4) as i8;
        }
    }
}

/// 8-bit weights as stored are already one signed byte each.
#[inline]
pub fn q8_weights(q: &[u8]) -> &[i8] {
    // SAFETY: u8 and i8 have the same size and alignment, and every bit
    // pattern is valid for both.
    unsafe { std::slice::from_raw_parts(q.as_ptr().cast(), q.len()) }
}

/// Integer dot product of one quantized row with a quantized input.
/// Approximate: the input has about 15 bits per value. Faster than `dot`.
#[inline]
pub fn dot_int(bits: Bits, q: &[u8], s: &[u8], x: &IntInput) -> f32 {
    match bits {
        Bits::Q2 | Bits::Q3 => unreachable!("2- and 3-bit weights are computed through f32"),
        Bits::Q8 => dot_weights(bits, q8_weights(q), s, x),
        Bits::Q4 => {
            #[cfg(target_arch = "aarch64")]
            if has_dotprod() {
                // SAFETY: the instruction's presence was just checked.
                return unsafe { neon::dot_q4(q, s, x) };
            }
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                // SAFETY: the instructions' presence was just checked.
                return unsafe { avx2::dot_q4(q, s, x) };
            }
            let table = q4_scales();
            let mut total = 0f32;
            for (b, (qb, sb)) in q.chunks_exact(BLOCK / 2).zip(s.chunks_exact(2)).enumerate().take(x.scale.len()) {
                let mut w = [0i8; BLOCK];
                unpack_q4(qb, &mut w);
                let (code, zero) = q4_header(sb);
                total += (block_sum(&w, x, b) as f32 - 0.25 * (zero * x.sum[b]) as f32) * (table[code] * x.scale[b]);
            }
            total
        }
    }
}

/// Rotation block for rows of `n_in` weights: the largest power of two up
/// to 4096 that divides `n_in`, at least 32; 0 when there is none.
pub fn rotation_block(n_in: usize) -> usize {
    let b = (1usize << n_in.trailing_zeros().min(12)).min(n_in);
    if b >= 32 { b } else { 0 }
}

/// Sign flip of column `k` before the rotation: fixed, pseudo-random.
#[inline]
fn flip(k: usize) -> f32 {
    if (k as u32).wrapping_mul(0x9E37_79B1) >> 31 == 1 { -1.0 } else { 1.0 }
}

/// Fast Walsh-Hadamard transform in place, unnormalized; `x.len()` a power of two.
fn fwht(x: &mut [f32]) {
    let mut h = 1;
    while h < x.len() {
        for start in (0..x.len()).step_by(2 * h) {
            for i in start..start + h {
                let (a, b) = (x[i], x[i + h]);
                (x[i], x[i + h]) = (a + b, a - b);
            }
        }
        h *= 2;
    }
}

/// Spread each stretch of `b` weights of a row over all `b` positions: flip
/// signs, then an orthonormal Hadamard transform. Outliers stop dominating
/// their blocks, which is what lets 2 bits per weight keep most of the
/// matrix. `unrotate_row` undoes it exactly (up to rounding).
pub fn rotate_row(row: &mut [f32], b: usize) {
    let norm = 1.0 / (b as f32).sqrt();
    for (part, seg) in row.chunks_exact_mut(b).enumerate() {
        seg.iter_mut().enumerate().for_each(|(j, v)| *v *= flip(part * b + j));
        fwht(seg);
        seg.iter_mut().for_each(|v| *v *= norm);
    }
}

pub fn unrotate_row(row: &mut [f32], b: usize) {
    let norm = 1.0 / (b as f32).sqrt();
    for (part, seg) in row.chunks_exact_mut(b).enumerate() {
        fwht(seg);
        seg.iter_mut().enumerate().for_each(|(j, v)| *v *= norm * flip(part * b + j));
    }
}

/// Whether matrices are rotated before quantizing: only with
/// `DINO_ROTATE=1`. With 32-weight blocks that each carry a scale, rotation
/// measured worse on rows with a few outliers (see the test); it is kept to
/// measure on real models.
fn rotates(_bits: Bits) -> bool {
    std::env::var("DINO_ROTATE").as_deref() == Ok("1")
}

/// Decode a 2- or 3-bit block. The third bit is zero for every 2-bit weight.
#[inline]
fn dequantize_low_block(q: &[u8], header: &[u8], out: &mut [f32]) {
    let (code, zero) = q4_header(header);
    let (scale, zero) = (q4_scales()[code], zero as f32 * 0.25);
    let (low, high) = q.split_at(8);
    for (part, group) in out.chunks_exact_mut(8).enumerate() {
        let high = high.get(part).copied().unwrap_or(0);
        for (i, (value, &byte)) in group.iter_mut().zip(low).enumerate() {
            let integer = ((byte >> (2 * part)) & 3) | ((high >> i & 1) << 2);
            *value = scale * (integer as f32 - zero);
        }
    }
}

/// Turn one quantized row back into f32. Used for token embedding lookup.
pub fn dequantize_row(q: &[u8], s: &[u8], bits: Bits, out: &mut [f32]) {
    let table = q4_scales();
    for ((qb, sb), ob) in q.chunks_exact(bits.row_bytes(BLOCK)).zip(s.chunks_exact(2)).zip(out.chunks_exact_mut(BLOCK)) {
        match bits {
            Bits::Q8 => {
                let scale = bf16(sb);
                ob.iter_mut().zip(qb).for_each(|(o, &b)| *o = scale * (b as i8) as f32)
            }
            Bits::Q4 => {
                let (code, zero) = q4_header(sb);
                let (scale, zero) = (table[code], zero as f32 * 0.25);
                for i in 0..16 {
                    ob[i] = scale * ((qb[i] & 15) as f32 - zero);
                    ob[i + 16] = scale * ((qb[i] >> 4) as f32 - zero);
                }
            }
            Bits::Q2 | Bits::Q3 => dequantize_low_block(qb, sb, ob),
        }
    }
}

/// Read a full-precision safetensors file and write a quantized one.
///
/// Every 2-D tensor whose row length is a multiple of 32 becomes `<name>.q`
/// plus `<name>.s`, and `<name>.c` (input column factors) when calibrated;
/// everything else (the norm weights) is stored as f32, and so are Whisper's
/// position tables (`embed_positions.weight`): they are added to every input
/// rather than multiplied, so their rounding error arrives whole, and they
/// are a small part of the file.
/// One tensor is in memory at a time. `importance` is the file written by
/// `dino calibrate`; tensors it does not cover are quantized without it.
/// `bits_for` gives the precision for each tensor name.
pub fn quantize_file(src: &Path, dst: &Path, bits_for: &dyn Fn(&str) -> Bits, importance: Option<&Weights>) -> Result<()> {
    let w = Weights::open(src)?;
    let mut header = serde_json::Map::new();
    let mut plan = Vec::new();
    let mut offset = 0usize;
    let mut entry = |name: String, dtype: &str, shape: Vec<usize>, bytes: usize| {
        header.insert(name, json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes]}));
        offset += bytes;
    };
    for (name, shape) in w.shapes() {
        // Krea 2's modulation tables are read as f32 vectors, not multiplied as matrices.
        let quantized = shape.len() == 2 && shape[1] % BLOCK == 0 && !name.ends_with("embed_positions.weight") && !name.ends_with("scale_shift_table");
        let mut rot = 0;
        if quantized {
            let (n_out, n_in) = (shape[0], shape[1]);
            let bits = bits_for(&name);
            rot = if rotates(bits) { rotation_block(n_in) } else { 0 };
            entry(format!("{name}.q"), bits.dtype(), vec![n_out, bits.row_bytes(n_in)], n_out * bits.row_bytes(n_in));
            entry(format!("{name}.s"), bits.header_dtype(), vec![n_out, n_in / BLOCK], n_out * n_in / BLOCK * 2);
            // Rotated matrices are quantized without calibration factors.
            if rot == 0 && importance.is_some_and(|i| i.has(&name)) {
                entry(format!("{name}.c"), "F32", vec![n_in], n_in * 4);
            }
            if rot > 0 {
                entry(format!("{name}.r"), "F32", vec![1], 4);
            }
        } else {
            let bytes = shape.iter().product::<usize>() * 4;
            entry(name.clone(), "F32", shape.clone(), bytes);
        }
        plan.push((name, shape, quantized, rot));
    }
    header.insert("__metadata__".into(), json!({"format": "dino"}));
    let mut text = serde_json::to_string(&header).map_err(|e| e.to_string())?;
    while text.len() % 8 != 0 {
        text.push(' ');
    }

    // Write beside the target and rename, so a stopped run leaves no half file.
    let tmp = dst.with_extension("tmp");
    let io = |e: std::io::Error| format!("{}: {e}", tmp.display());
    let mut out = std::io::BufWriter::new(std::fs::File::create(&tmp).map_err(io)?);
    out.write_all(&(text.len() as u64).to_le_bytes()).map_err(io)?;
    out.write_all(text.as_bytes()).map_err(io)?;
    for (name, shape, quantized, rot) in plan {
        let mut t = w.f32(&name, &shape)?;
        if quantized {
            let imp = if rot > 0 { None } else { importance.filter(|i| i.has(&name)).map(|i| i.f32(&name, &shape[1..])).transpose()? };
            let n_in = shape[1];
            if rot > 0 {
                t.chunks_exact_mut(n_in).for_each(|row| rotate_row(row, rot));
            }
            let quantized = quantize_matrix(&t, n_in, bits_for(&name), imp.as_deref());
            out.write_all(&quantized.q).map_err(io)?;
            out.write_all(&quantized.s).map_err(io)?;
            if imp.is_some() {
                // The header promised this tensor; unusable calibration stores ones.
                for v in quantized.col.unwrap_or_else(|| vec![1.0; n_in]) {
                    out.write_all(&v.to_le_bytes()).map_err(io)?;
                }
            }
            if rot > 0 {
                out.write_all(&(rot as f32).to_le_bytes()).map_err(io)?;
            }
        } else {
            for v in t {
                out.write_all(&v.to_le_bytes()).map_err(io)?;
            }
        }
    }
    out.flush().map_err(io)?;
    drop(out);
    std::fs::rename(&tmp, dst).map_err(|e| format!("{}: {e}", dst.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values spread over a few magnitudes, with sign changes.
    fn sample(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.0037 * (1 + i / 32) as f32).collect()
    }

    fn round_trip(w: &[f32], bits: Bits) -> (Vec<f32>, Vec<u8>) {
        let (q, s) = quantize(w, bits, None);
        let mut back = vec![0f32; w.len()];
        dequantize_row(&q, &s, bits, &mut back);
        (back, s)
    }

    #[test]
    fn q8_round_trip_stays_within_half_a_step() {
        let w = sample(96);
        let (back, s) = round_trip(&w, Bits::Q8);
        for (i, (v, b)) in w.iter().zip(&back).enumerate() {
            let half_step = bf16(&s[i / BLOCK * 2..]) / 2.0;
            assert!((v - b).abs() <= half_step * 1.001, "weight {i}: error {} over half step {half_step}", (v - b).abs());
        }
    }

    #[test]
    fn q4_scale_search_never_loses_to_the_largest_weight_scale() {
        // Bell-shaped values with a few large ones, like real weight blocks.
        let mut seed = 12345u32;
        let mut uniform = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        let w: Vec<f32> = (0..BLOCK * 200).map(|_| (0..6).map(|_| uniform() - 0.5).sum::<f32>() * 0.05).collect();
        let (back, _) = round_trip(&w, Bits::Q4);
        let (mut searched, mut plain, mut improved) = (0f32, 0f32, 0);
        for (wb, bb) in w.chunks_exact(BLOCK).zip(back.chunks_exact(BLOCK)) {
            let got: f32 = wb.iter().zip(bb).map(|(a, b)| (a - b) * (a - b)).sum();
            // The plain way: largest weight on the top level, no zero point.
            let scale = bf16_value(ceil_bf16(wb.iter().fold(0f32, |m, v| m.max(v.abs())) / 7.0));
            let base: f32 = wb.iter().map(|v| (v - scale * (v / scale).round().clamp(-7.0, 7.0)).powi(2)).sum();
            improved += usize::from(got < base * 0.999);
            (searched, plain) = (searched + got, plain + base);
        }
        println!("q4 squared error with search is {:.1}% of without; {improved}/200 blocks improved", searched / plain * 100.0);
        assert!(searched < plain * 0.9, "search should cut total error: {searched} vs {plain}");
        assert!(improved > 150, "most blocks should improve: {improved}/200");
    }

    #[test]
    fn quantized_dot_equals_dot_of_dequantized_weights() {
        let w = sample(64);
        let x: Vec<f32> = (0..64).map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.21).collect();
        for bits in [Bits::Q8, Bits::Q4, Bits::Q3, Bits::Q2] {
            let (q, s) = quantize(&w, bits, None);
            let mut back = vec![0f32; w.len()];
            dequantize_row(&q, &s, bits, &mut back);
            let want: f32 = back.iter().zip(&x).map(|(a, b)| a * b).sum();
            let got = dot(bits, &q, &s, &x);
            assert!((got - want).abs() < 1e-4, "{bits:?}: {got} vs {want}");
        }
    }

    #[test]
    fn integer_kernel_error_stays_within_its_bound() {
        // Rounding an input to an integer moves it by at most half a step, so the
        // dot product can move by at most sum(|weight|) * step / 2 per block.
        let w = sample(128);
        let x: Vec<f32> = (0..128).map(|i| ((i * 29 % 61) as f32 - 30.0) * 0.013 * (1 + i / 40) as f32).collect();
        let mut xi = IntInput::default();
        xi.set(&x, false);
        for bits in [Bits::Q8, Bits::Q4] {
            let (q, s) = quantize(&w, bits, None);
            let mut stored = vec![0f32; w.len()];
            dequantize_row(&q, &s, bits, &mut stored);
            let bound: f32 = stored
                .chunks_exact(BLOCK)
                .zip(&xi.scale)
                .map(|(wb, step)| wb.iter().map(|v| v.abs()).sum::<f32>() * step / 2.0)
                .sum();
            let err = (dot(bits, &q, &s, &x) - dot_int(bits, &q, &s, &xi)).abs();
            assert!(err > 0.0, "{bits:?}: integer kernel should differ slightly from exact");
            assert!(err <= bound * 1.001 + 1e-6, "{bits:?}: error {err} over bound {bound}");
        }
    }

    #[test]
    fn single_and_batched_integer_kernels_agree_bit_for_bit() {
        // Five blocks: an odd count, so the kernels' leftover-block path runs.
        let n = 5 * BLOCK;
        let w = sample(n);
        let inputs: [Vec<f32>; 4] = std::array::from_fn(|t| (0..n).map(|i| ((i * (29 + 6 * t) % 61) as f32 - 30.0) * 0.013 * (1 + (i + t) / 40) as f32).collect());
        for bits in [Bits::Q8, Bits::Q4] {
            let (q, s) = quantize(&w, bits, None);
            let mut stored = vec![0f32; n];
            dequantize_row(&q, &s, bits, &mut stored);
            let mut unpacked = vec![0i8; n];
            let bytes: &[i8] = match bits {
                Bits::Q8 => q8_weights(&q),
                Bits::Q4 => {
                    unpack_q4(&q, &mut unpacked);
                    &unpacked
                }
                Bits::Q2 | Bits::Q3 => unreachable!("only 8 and 4 bits have integer kernels"),
            };
            for eight in [false, true] {
                let xi: [IntInput; 4] = std::array::from_fn(|t| {
                    let mut xi = IntInput::default();
                    xi.set(&inputs[t], eight);
                    xi
                });
                let four = dot_weights4(bits, bytes, &s, std::array::from_fn(|t| &xi[t]));
                for t in 0..4 {
                    let single = dot_int(bits, &q, &s, &xi[t]);
                    assert_eq!(single.to_bits(), dot_weights(bits, bytes, &s, &xi[t]).to_bits(), "{bits:?} eight={eight} input {t}: dot_weights");
                    assert_eq!(single.to_bits(), four[t].to_bits(), "{bits:?} eight={eight} input {t}: dot_weights4");
                    let bound: f32 = stored.chunks_exact(BLOCK).zip(&xi[t].scale).map(|(wb, step)| wb.iter().map(|v| v.abs()).sum::<f32>() * step / 2.0).sum();
                    let err = (dot(bits, &q, &s, &inputs[t]) - single).abs();
                    assert!(err <= bound * 1.001 + 1e-6, "{bits:?} eight={eight} input {t}: error {err} over bound {bound}");
                }
            }
        }
    }

    #[test]
    fn importance_moves_error_away_from_the_columns_that_matter() {
        let mut seed = 99u32;
        let mut uniform = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        // 100 rows of 64 columns; columns 3 and 40 are driven 1000 times harder.
        let w: Vec<f32> = (0..64 * 100).map(|_| (0..6).map(|_| uniform() - 0.5).sum::<f32>() * 0.05).collect();
        let importance: Vec<f32> = (0..64).map(|c| if c == 3 || c == 40 { 1000.0 } else { 1.0 }).collect();
        let weighted_error = |imp: Option<&[f32]>| -> f32 {
            let (q, s) = quantize(&w, Bits::Q4, imp);
            let mut back = vec![0f32; w.len()];
            dequantize_row(&q, &s, Bits::Q4, &mut back);
            w.iter().zip(&back).enumerate().map(|(i, (a, b))| importance[i % 64] * (a - b) * (a - b)).sum()
        };
        let (plain, aware) = (weighted_error(None), weighted_error(Some(&importance)));
        println!("importance-weighted error with calibration is {:.1}% of without", aware / plain * 100.0);
        assert!(aware < plain * 0.9, "calibration should cut the error that matters: {aware} vs {plain}");
        // Unusable importance is ignored, not trusted.
        assert_eq!(quantize(&w, Bits::Q4, Some(&[0.0; 64])), quantize(&w, Bits::Q4, None));
        assert_eq!(quantize(&w, Bits::Q4, Some(&[f32::NAN; 64])).0.len(), w.len() / 2);
    }

    #[test]
    fn column_scaling_cuts_expected_output_error() {
        let mut seed = 7u32;
        let mut uniform = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        let w: Vec<f32> = (0..64 * 100).map(|_| (0..6).map(|_| uniform() - 0.5).sum::<f32>() * 0.05).collect();
        let importance: Vec<f32> = (0..64).map(|c| if c % 9 == 0 { 400.0 } else { 1.0 }).collect();
        for bits in [Bits::Q8, Bits::Q4] {
            // Expected output error: importance times squared error of the real weights.
            let error = |m: &Quantized| -> f64 {
                let mut back = vec![0f32; w.len()];
                dequantize_row(&m.q, &m.s, bits, &mut back);
                let real = |i: usize| back[i] * m.col.as_ref().map_or(1.0, |c| c[i % 64]);
                (0..w.len()).map(|i| importance[i % 64] as f64 * ((w[i] - real(i)) as f64).powi(2)).sum()
            };
            let (plain, calibrated) = (quantize_matrix(&w, 64, bits, None), quantize_matrix(&w, 64, bits, Some(&importance)));
            assert!(plain.col.is_none() && calibrated.col.as_ref().is_some_and(|c| c.len() == 64));
            let (e_plain, e_cal) = (error(&plain), error(&calibrated));
            println!("{bits:?}: expected output error with column scaling is {:.1}% of without", e_cal / e_plain * 100.0);
            assert!(e_cal < e_plain * 0.7, "{bits:?}: {e_cal} vs {e_plain}");
        }
        assert!(quantize_matrix(&w, 64, Bits::Q4, Some(&[f32::NAN; 64])).col.is_none(), "bad calibration is ignored");
    }

    #[test]
    fn all_zero_block_is_safe() {
        let (q, s) = quantize(&[0.0; 32], Bits::Q4, None);
        let mut back = [1f32; 32];
        dequantize_row(&q, &s, Bits::Q4, &mut back);
        assert_eq!(back, [0.0; 32]);
    }

    /// 2-bit blocks: the integers stay in 0..=3, values come back close,
    /// and packing and unpacking agree.
    #[test]
    fn two_bit_blocks_round_trip() {
        let w = sample(32 * 64);
        let (q, s) = quantize(&w, Bits::Q2, None);
        assert_eq!(q.len(), w.len() / 4);
        let mut back = vec![0f32; w.len()];
        dequantize_row(&q, &s, Bits::Q2, &mut back);
        let err: f32 = w.iter().zip(&back).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / w.iter().map(|a| a * a).sum::<f32>();
        assert!(err < 0.1, "relative squared error {err}");
        // Four levels exactly reproduce a block that has only four values.
        let block: Vec<f32> = (0..32).map(|i| [-0.3f32, -0.1, 0.1, 0.3][i % 4]).collect();
        let (q, s) = quantize(&block, Bits::Q2, None);
        let mut back = vec![0f32; 32];
        dequantize_row(&q, &s, Bits::Q2, &mut back);
        let worst = block.iter().zip(&back).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 0.01, "{worst}");
    }

    #[test]
    fn three_bit_blocks_follow_the_packed_layout() {
        // All eight codes cross the low and high bytes in the first block.
        // The second block uses a different scale and zero point.
        let row: [f32; 2 * BLOCK] = std::array::from_fn(|i| {
            if i < BLOCK {
                (i % 2 + i / 8 * 2) as f32 - 3.0
            } else {
                (7 - (i - BLOCK) % 8) as f32 * 0.5 - 1.0
            }
        });
        let (q, s) = quantize(&row, Bits::Q3, None);
        assert_eq!(q.len(), 24);
        assert_eq!(s.len(), 4);
        assert_eq!(&q[..12], &[136, 221, 136, 221, 136, 221, 136, 221, 0, 0, 255, 255]);
        let mut back = [0f32; 2 * BLOCK];
        dequantize_row(&q, &s, Bits::Q3, &mut back);
        assert_eq!(back, row);
    }

    /// Rotation is undone exactly and keeps lengths.
    #[test]
    fn rotation_round_trips_and_helps_outliers() {
        assert_eq!((rotation_block(6144), rotation_block(16384), rotation_block(2560), rotation_block(6912), rotation_block(12)), (2048, 4096, 512, 256, 0));
        // Even noise, as real weights roughly are, plus a few outliers.
        let mut state = 1u64;
        let mut row: Vec<f32> = (0..2048)
            .map(|_| {
                (0..4).map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                }).sum::<f32>() * 0.05
            })
            .collect();
        for i in [100, 700, 1500] {
            row[i] = 1.5;
        }
        let mut r = row.clone();
        rotate_row(&mut r, 512);
        let len = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
        assert!((len(&r) - len(&row)).abs() < 1e-3 * len(&row));
        let mut back = r.clone();
        unrotate_row(&mut back, 512);
        assert!(row.iter().zip(&back).all(|(a, b)| (a - b).abs() < 1e-4));
        let loss = |v: &[f32], rotate: bool| {
            let (q, s) = quantize(v, Bits::Q2, None);
            let mut out = vec![0f32; v.len()];
            dequantize_row(&q, &s, Bits::Q2, &mut out);
            if rotate {
                unrotate_row(&mut out, 512);
            }
            row.iter().zip(&out).map(|(a, b)| (a - b).powi(2)).sum::<f32>()
        };
        // With 32-weight blocks that each have their own scale, an outlier
        // spoils only its block; rotation spreads it over all of them, which
        // measured worse here. Recorded so a change in that shows up.
        assert!(loss(&r, true) > loss(&row, false), "rotated {} plain {}", loss(&r, true), loss(&row, false));
    }
}
