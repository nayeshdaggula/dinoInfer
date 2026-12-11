//! One weight matrix against many inputs at once, in f32: the shape of a
//! diffusion step (thousands of image patches) and of a long prompt.
//!
//! Weights are unpacked 16 rows at a time into a panel laid out input
//! position by input position, so a single load brings one value of each of
//! the 16 rows. Six inputs meet each panel together: 6 x 16 running sums live
//! in registers (twelve 8-wide registers on x86, twenty-four 4-wide on ARM)
//! and every weight and input value loaded feeds several multiply-adds. Input
//! positions go in stretches of 256 so a stretch of the panel stays in the
//! first-level cache while every input passes over it.
//!
//! The arithmetic is plain f32 on the stored weights, the way a matrix
//! library does it: results match the integer kernels to rounding, not bit
//! for bit, and carry no rounding of the inputs.

use crate::pool::Pool;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Weight rows per panel.
pub const PANEL: usize = 16;
/// The BLAS call pays off for image-sized batches, with the packed panel
/// small enough to reuse without unpacking the whole weight matrix.
#[cfg(target_vendor = "apple")]
const ACCELERATE_MIN_INPUTS: usize = 64;
/// Inputs per tile.
const TILE: usize = 6;
/// Input positions per stretch.
const STRETCH: usize = 256;
/// Most panels handled together; their stretches (8 x 16 KB) fit the
/// second-level cache.
const GROUP: usize = 8;

thread_local! {
    static PANEL_BUF: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

struct Out(*mut f32);
// SAFETY: threads write disjoint columns of the output; see `matmul`.
unsafe impl Sync for Out {}

impl Out {
    /// Pointer to element `i`. A method, so closures capture the whole
    /// `Sync` wrapper rather than its raw pointer field.
    fn at(&self, i: usize) -> *mut f32 {
        self.0.wrapping_add(i)
    }
}

/// `y[t][o] = sum_k x[t][k] * W[o][k]`: `x` is `[n, k_len]`, `y` is
/// `[n, n_out]`. `pack(o0, rows, panel)` writes weight rows `o0..o0 + rows`
/// (at most 16) into `panel` as `panel[k * 16 + r]`; the rest of the panel is
/// zero when it is called.
pub fn matmul(pool: &Pool, x: &[f32], k_len: usize, n_out: usize, y: &mut [f32], pack: &(dyn Fn(usize, usize, &mut [f32]) + Sync)) {
    let n = x.len() / k_len.max(1);
    assert!(x.len() == n * k_len && y.len() == n * n_out, "matmul: sizes do not match");
    if n == 0 || n_out == 0 {
        return;
    }
    let panels = n_out.div_ceil(PANEL);
    // Several panels per piece of work, so each tile of inputs brought into
    // the first-level cache serves all of them: with one panel per piece the
    // inputs crossed from memory once per 16 rows and the kernel ran at a
    // fraction of its single-thread speed. Enough pieces stay for every
    // thread to have two.
    let group = (panels / (2 * pool.threads())).clamp(1, GROUP);
    let pieces = panels.div_ceil(group);
    let next = AtomicUsize::new(0);
    let out = Out(y.as_mut_ptr());
    pool.run(&|_| {
        PANEL_BUF.with(|buf| {
            let mut buf = buf.borrow_mut();
            buf.resize(group * k_len * PANEL, 0.0);
            loop {
                let piece = next.fetch_add(1, Ordering::Relaxed);
                if piece >= pieces {
                    break;
                }
                let first = piece * group;
                let count = group.min(panels - first);
                let rows_of = |g: usize| (n_out - (first + g) * PANEL).min(PANEL);
                for g in 0..count {
                    let panel = &mut buf[g * k_len * PANEL..][..k_len * PANEL];
                    panel.fill(0.0);
                    pack((first + g) * PANEL, rows_of(g), panel);
                }
                #[cfg(target_vendor = "apple")]
                if n >= ACCELERATE_MIN_INPUTS && k_len >= STRETCH && n.max(k_len).max(n_out) <= i32::MAX as usize {
                    for g in 0..count {
                        let panel = &buf[g * k_len * PANEL..][..k_len * PANEL];
                        let o0 = (first + g) * PANEL;
                        // SAFETY: the panel has k_len rows at stride PANEL.
                        // This piece owns these columns of every output row.
                        unsafe { sgemm(false, n, rows_of(g), k_len, 1.0, x.as_ptr(), panel.as_ptr(), PANEL, out.at(o0), n_out) };
                    }
                    continue;
                }
                for kc in (0..k_len).step_by(STRETCH) {
                    let kn = STRETCH.min(k_len - kc);
                    let mut t = 0;
                    while t < n {
                        let tn = TILE.min(n - t);
                        let xs: [&[f32]; TILE] = std::array::from_fn(|i| if i < tn { &x[(t + i) * k_len + kc..][..kn] } else { &[][..] });
                        for g in 0..count {
                            let (o0, rows) = ((first + g) * PANEL, rows_of(g));
                            let w = &buf[(g * k_len + kc) * PANEL..][..kn * PANEL];
                            let mut acc = [[0f32; PANEL]; TILE];
                            tile(tn, &xs, w, kn, &mut acc);
                            for (i, sums) in acc.iter().take(tn).enumerate() {
                                for (r, s) in sums.iter().take(rows).enumerate() {
                                    // SAFETY: this piece owns columns o0..o0 + rows
                                    // of every output row, and no other thread
                                    // touches them; `(t + i) * n_out + o0 + r` is
                                    // inside `y` as t + i < n and o0 + r < n_out.
                                    unsafe {
                                        let at = out.at((t + i) * n_out + o0 + r);
                                        *at = if kc == 0 { *s } else { *at + s };
                                    }
                                }
                            }
                        }
                        t += tn;
                    }
                }
            }
        })
    });
}

/// `c = alpha * a * b` through Accelerate. `a` is tightly packed and row-major
/// with shape `[m, k]`. `b` and `c` have row strides `ldb` and `ldc` and shapes
/// `[k, n]` and `[m, n]`, respectively. A transposed `b` has shape `[n, k]`.
///
/// SAFETY: pointers must cover those shapes, dimensions and strides fit i32,
/// and the written cells in `c` must be disjoint from the inputs and other writers.
#[cfg(target_vendor = "apple")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sgemm(b_transposed: bool, m: usize, n: usize, k: usize, alpha: f32, a: *const f32, b: *const f32, ldb: usize, c: *mut f32, ldc: usize) {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn cblas_sgemm(order: i32, trans_a: i32, trans_b: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32, ldc: i32);
    }
    let (row_major, no_trans, trans) = (101, 111, 112);
    let trans_b = if b_transposed { trans } else { no_trans };
    // SAFETY: the caller supplies valid buffers and dimensions.
    unsafe { cblas_sgemm(row_major, no_trans, trans_b, m as i32, n as i32, k as i32, alpha, a, k as i32, b, ldb as i32, 0.0, c, ldc as i32) }
}

/// Run the tile kernel for `tn` inputs with the best instructions here.
fn tile(tn: usize, xs: &[&[f32]; TILE], w: &[f32], kn: usize, acc: &mut [[f32; PANEL]; TILE]) {
    macro_rules! go {
        ($f:ident) => {
            match tn {
                6 => $f::<6>(xs, w, kn, acc),
                5 => $f::<5>(xs, w, kn, acc),
                4 => $f::<4>(xs, w, kn, acc),
                3 => $f::<3>(xs, w, kn, acc),
                2 => $f::<2>(xs, w, kn, acc),
                _ => $f::<1>(xs, w, kn, acc),
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    {
        static FMA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *FMA.get_or_init(|| std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")) {
            // SAFETY: both features were just checked.
            unsafe { go!(tile_avx2) };
            return;
        }
        go!(tile_plain);
    }
    // ARM always has fused multiply-add in its vector unit.
    #[cfg(target_arch = "aarch64")]
    go!(tile_fused);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    go!(tile_plain);
}

/// The kernel itself, written plainly; each wrapper below compiles it for
/// one instruction set. `FUSED` uses fused multiply-add, which is one
/// instruction where the processor has it and a slow library call where not.
#[inline(always)]
fn body<const T: usize, const FUSED: bool>(xs: &[&[f32]; TILE], w: &[f32], kn: usize, acc: &mut [[f32; PANEL]; TILE]) {
    let mut sums = [[0f32; PANEL]; T];
    let xs: [&[f32]; T] = std::array::from_fn(|i| &xs[i][..kn]);
    for (k, wk) in w.chunks_exact(PANEL).take(kn).enumerate() {
        for t in 0..T {
            let a = xs[t][k];
            for r in 0..PANEL {
                sums[t][r] = if FUSED { a.mul_add(wk[r], sums[t][r]) } else { a * wk[r] + sums[t][r] };
            }
        }
    }
    acc[..T].copy_from_slice(&sums);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_avx2<const T: usize>(xs: &[&[f32]; TILE], w: &[f32], kn: usize, acc: &mut [[f32; PANEL]; TILE]) {
    body::<T, true>(xs, w, kn, acc)
}

#[cfg(target_arch = "aarch64")]
fn tile_fused<const T: usize>(xs: &[&[f32]; TILE], w: &[f32], kn: usize, acc: &mut [[f32; PANEL]; TILE]) {
    body::<T, true>(xs, w, kn, acc)
}

#[cfg(not(target_arch = "aarch64"))]
fn tile_plain<const T: usize>(xs: &[&[f32]; TILE], w: &[f32], kn: usize, acc: &mut [[f32; PANEL]; TILE]) {
    body::<T, false>(xs, w, kn, acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against a plain triple loop, for sizes that leave partial panels,
    /// tiles and stretches.
    #[test]
    fn matmul_matches_plain_loops() {
        let pool = Pool::new(3);
        for (n, k, m) in [(1, 7, 3), (13, 300, 37), (6, 513, 16), (20, 64, 50), (65, 257, 33)] {
            let x: Vec<f32> = (0..n * k).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01).collect();
            let w: Vec<f32> = (0..m * k).map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.02).collect();
            let mut y = vec![0f32; n * m];
            matmul(&pool, &x, k, m, &mut y, &|o0, rows, panel| {
                for r in 0..rows {
                    for kk in 0..k {
                        panel[kk * PANEL + r] = w[(o0 + r) * k + kk];
                    }
                }
            });
            for t in 0..n {
                for o in 0..m {
                    let want: f64 = (0..k).map(|kk| x[t * k + kk] as f64 * w[o * k + kk] as f64).sum();
                    let got = y[t * m + o] as f64;
                    assert!((got - want).abs() < 1e-3 * (1.0 + want.abs()), "n {n} k {k} m {m} at {t},{o}: {got} vs {want}");
                }
            }
        }
    }
}
