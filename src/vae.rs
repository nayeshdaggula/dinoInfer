//! The Qwen-Image VAE decoder (Krea 2's): latents in, an RGB picture out.
//!
//! The model is built for video, with convolutions that are causal in time.
//! A picture is one frame decoded as the first of its clip, and then each
//! time-causal convolution sees two frames of zero padding before the real
//! one: only the last slice of its kernel in time ever touches data, so it is
//! that slice used as a 2D convolution. The upsamplers' time convolutions are
//! skipped on a first frame. What remains is a plain 2D decoder: residual
//! blocks with RMS norms over channels, one single-head attention block in
//! the middle, nearest-neighbour upsampling.
//!
//! Everything is f32, channel first: `[channels, height, width]`.

use crate::pool::{fast_cores, Pool};
use crate::vision::softmax;
use crate::weights::{Result, Weights};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

struct Conv {
    cin: usize,
    cout: usize,
    /// Kernel side, 1 or 3; padding keeps the size.
    k: usize,
    /// `[cout, cin, k, k]`
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Residual {
    norm1: Vec<f32>,
    conv1: Conv,
    norm2: Vec<f32>,
    conv2: Conv,
    shortcut: Option<Conv>,
}

struct Attention {
    norm: Vec<f32>,
    qkv: Conv,
    proj: Conv,
}

struct Up {
    resnets: Vec<Residual>,
    /// After the nearest-neighbour doubling.
    upsample: Option<Conv>,
}

pub struct Vae {
    z: usize,
    mean: Vec<f32>,
    std: Vec<f32>,
    post_quant: Conv,
    conv_in: Conv,
    mid: (Residual, Attention, Residual),
    ups: Vec<Up>,
    norm_out: Vec<f32>,
    conv_out: Conv,
    pool: Pool,
}

/// An image being decoded: `[c, h, w]`.
struct Planes {
    c: usize,
    h: usize,
    w: usize,
    data: Vec<f32>,
}

impl Vae {
    /// The `vae` folder of a diffusers pipeline: `config.json` and
    /// `diffusion_pytorch_model.safetensors`. Only the decoder is read.
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let c: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let numbers = |key: &str| -> Vec<f64> { c[key].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default() };
        let num = |key: &str, default: u64| c[key].as_u64().unwrap_or(default) as usize;
        let (base, z, res_blocks) = (num("base_dim", 96), num("z_dim", 16), num("num_res_blocks", 2));
        let mult: Vec<usize> = c["dim_mult"].as_array().map(|a| a.iter().filter_map(Value::as_u64).map(|v| v as usize).collect()).unwrap_or_else(|| vec![1, 2, 4, 4]);
        let (mean, std): (Vec<f32>, Vec<f32>) = (numbers("latents_mean").iter().map(|v| *v as f32).collect(), numbers("latents_std").iter().map(|v| *v as f32).collect());
        if mult.is_empty() || mean.len() != z || std.len() != z {
            return Err(format!("{}: dim_mult, latents_mean and latents_std must match z_dim {z}", path.display()));
        }
        if !c["attn_scales"].as_array().is_none_or(|a| a.is_empty()) {
            return Err(format!("{}: attn_scales = {} is not supported", path.display(), c["attn_scales"]));
        }

        let w = Weights::open(&dir.join("diffusion_pytorch_model.safetensors"))?;
        let shapes: HashMap<String, Vec<usize>> = w.shapes().into_iter().collect();
        // A convolution stored 2D or 3D; of a 3D one, its last slice in time.
        let conv = |name: &str| -> Result<Conv> {
            let shape = shapes.get(&format!("{name}.weight")).ok_or_else(|| format!("missing tensor {name}.weight"))?;
            let all = w.f32(&format!("{name}.weight"), shape)?;
            let (cout, cin, k) = match shape[..] {
                [o, i, kh, kw] if kh == kw => (o, i, kh),
                [o, i, _, kh, kw] if kh == kw => (o, i, kh),
                _ => return Err(format!("{name}.weight: unexpected shape {shape:?}")),
            };
            if k != 1 && k != 3 {
                return Err(format!("{name}.weight: kernel {k} is not supported"));
            }
            let (kk, kt) = (k * k, all.len() / (cout * cin * k * k));
            let mut weights = Vec::with_capacity(cout * cin * kk);
            for oi in 0..cout * cin {
                weights.extend_from_slice(&all[(oi * kt + kt - 1) * kk..][..kk]);
            }
            Ok(Conv { cin, cout, k, w: weights, b: w.f32(&format!("{name}.bias"), &[cout])? })
        };
        // A norm's gain is stored with trailing unit dimensions.
        let gamma = |name: &str| -> Result<Vec<f32>> {
            let shape = shapes.get(&format!("{name}.gamma")).ok_or_else(|| format!("missing tensor {name}.gamma"))?;
            w.f32(&format!("{name}.gamma"), shape)
        };
        let residual = |p: &str| -> Result<Residual> {
            Ok(Residual {
                norm1: gamma(&format!("{p}.norm1"))?,
                conv1: conv(&format!("{p}.conv1"))?,
                norm2: gamma(&format!("{p}.norm2"))?,
                conv2: conv(&format!("{p}.conv2"))?,
                shortcut: if shapes.contains_key(&format!("{p}.conv_shortcut.weight")) { Some(conv(&format!("{p}.conv_shortcut"))?) } else { None },
            })
        };
        let d = "decoder";
        let a = format!("{d}.mid_block.attentions.0");
        let ups = (0..mult.len())
            .map(|i| {
                Ok(Up {
                    resnets: (0..=res_blocks).map(|j| residual(&format!("{d}.up_blocks.{i}.resnets.{j}"))).collect::<Result<_>>()?,
                    upsample: if i + 1 < mult.len() { Some(conv(&format!("{d}.up_blocks.{i}.upsamplers.0.resample.1"))?) } else { None },
                })
            })
            .collect::<Result<_>>()?;
        let _ = base; // the channel counts come from the stored tensors
        Ok(Self {
            z,
            mean,
            std,
            post_quant: conv("post_quant_conv")?,
            conv_in: conv(&format!("{d}.conv_in"))?,
            mid: (residual(&format!("{d}.mid_block.resnets.0"))?, Attention { norm: gamma(&format!("{a}.norm"))?, qkv: conv(&format!("{a}.to_qkv"))?, proj: conv(&format!("{a}.proj"))? }, residual(&format!("{d}.mid_block.resnets.1"))?),
            ups,
            norm_out: gamma(&format!("{d}.norm_out"))?,
            conv_out: conv(&format!("{d}.conv_out"))?,
            pool: Pool::new(fast_cores()),
        })
    }

    /// Latent channels.
    pub fn channels(&self) -> usize {
        self.z
    }

    /// Decode latents as the transformer leaves them, `[z, h, w]` (still
    /// normalized), into RGB in `[-1, 1]`, `[3, 8h, 8w]` for this model.
    /// Returns the values and the picture's height and width.
    pub fn decode(&self, latents: &[f32], h: usize, w: usize) -> Result<(Vec<f32>, usize, usize)> {
        if latents.len() != self.z * h * w {
            return Err(format!("expected {} x {h} x {w} latents", self.z));
        }
        let mut data = latents.to_vec();
        for (c, plane) in data.chunks_exact_mut(h * w).enumerate() {
            plane.iter_mut().for_each(|v| *v = *v * self.std[c] + self.mean[c]);
        }
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if crate::device::has_gpu() {
            match self.decode_gpu(&data, h, w) {
                Ok(out) => return Ok(out),
                Err(e) if crate::device::gpu_required() => return Err(format!("GPU decode failed: {e}")),
                Err(e) => eprintln!("GPU decode failed ({e}); using the CPU"),
            }
        }
        let x = Planes { c: self.z, h, w, data };
        let x = self.conv(&x, &self.post_quant);
        let mut x = self.conv(&x, &self.conv_in);
        x = self.residual(x, &self.mid.0);
        x = self.attention(x, &self.mid.1);
        x = self.residual(x, &self.mid.2);
        for up in &self.ups {
            for r in &up.resnets {
                x = self.residual(x, r);
            }
            if let Some(c) = &up.upsample {
                x = self.conv(&double(&x), c);
            }
        }
        rms(&mut x, &self.norm_out);
        x.data.iter_mut().for_each(|v| *v = silu(*v));
        let mut x = self.conv(&x, &self.conv_out);
        x.data.iter_mut().for_each(|v| *v = v.clamp(-1.0, 1.0));
        Ok((x.data, x.h, x.w))
    }

    /// `decode` with every step on the GPU: the latents go up once and the
    /// picture comes back once.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn decode_gpu(&self, latents: &[f32], h: usize, w: usize) -> Result<(Vec<f32>, usize, usize)> {
        use crate::device::{self as d, Buf};
        let conv = |x: &Buf, c: &Conv, h: usize, w: usize| d::conv_buf(x, &c.w, &c.b, c.cin, c.cout, c.k, h, w);
        let residual = |x: Buf, r: &Residual, h: usize, w: usize| -> Result<Buf> {
            let short = match &r.shortcut {
                Some(c) => conv(&x, c, h, w)?,
                None => d::copy(&x)?,
            };
            let mut t = x;
            d::rms_channels(&mut t, &d::upload(&r.norm1)?, r.conv1.cin)?;
            d::silu(&mut t)?;
            let mut t = conv(&t, &r.conv1, h, w)?;
            d::rms_channels(&mut t, &d::upload(&r.norm2)?, r.conv2.cin)?;
            d::silu(&mut t)?;
            let mut t = conv(&t, &r.conv2, h, w)?;
            d::add(&mut t, &short, None, 1)?;
            Ok(t)
        };
        let (mut h, mut w) = (h, w);
        let x = d::upload(latents)?;
        let x = conv(&x, &self.post_quant, h, w)?;
        let mut x = conv(&x, &self.conv_in, h, w)?;
        x = residual(x, &self.mid.0, h, w)?;
        {
            let a = &self.mid.1;
            let c = a.qkv.cin;
            let mut t = d::copy(&x)?;
            d::rms_channels(&mut t, &d::upload(&a.norm)?, c)?;
            let qkv = conv(&t, &a.qkv, h, w)?;
            let o = d::attention_planes(&qkv, c, h * w, 1.0 / (c as f32).sqrt())?;
            let mut y = conv(&o, &a.proj, h, w)?;
            d::add(&mut y, &x, None, 1)?;
            x = y;
        }
        x = residual(x, &self.mid.2, h, w)?;
        for up in &self.ups {
            for r in &up.resnets {
                x = residual(x, r, h, w)?;
            }
            if let Some(c) = &up.upsample {
                x = d::double_planes(&x, c.cin, h, w)?;
                (h, w) = (2 * h, 2 * w);
                x = conv(&x, c, h, w)?;
            }
        }
        d::rms_channels(&mut x, &d::upload(&self.norm_out)?, self.conv_out.cin)?;
        d::silu(&mut x)?;
        let x = conv(&x, &self.conv_out, h, w)?;
        let mut out = d::download(&x)?;
        out.iter_mut().for_each(|v| *v = v.clamp(-1.0, 1.0));
        Ok((out, h, w))
    }

    fn residual(&self, x: Planes, r: &Residual) -> Planes {
        let short = match &r.shortcut {
            Some(c) => self.conv(&x, c).data,
            None => x.data.clone(),
        };
        let mut h = x;
        rms(&mut h, &r.norm1);
        h.data.iter_mut().for_each(|v| *v = silu(*v));
        let mut h = self.conv(&h, &r.conv1);
        rms(&mut h, &r.norm2);
        h.data.iter_mut().for_each(|v| *v = silu(*v));
        let mut h = self.conv(&h, &r.conv2);
        h.data.iter_mut().zip(&short).for_each(|(a, b)| *a += b);
        h
    }

    /// One head over every pixel of the picture, channels as its width.
    fn attention(&self, x: Planes, a: &Attention) -> Planes {
        let (c, n) = (x.c, x.h * x.w);
        let mut h = Planes { c, h: x.h, w: x.w, data: x.data.clone() };
        rms(&mut h, &a.norm);
        let qkv = self.conv(&h, &a.qkv).data; // [3c, n]
        // Pixel-major copies so each pixel's vector is contiguous.
        let rows = |part: usize| -> Vec<f32> {
            let mut t = vec![0f32; n * c];
            for ch in 0..c {
                for p in 0..n {
                    t[p * c + ch] = qkv[(part * c + ch) * n + p];
                }
            }
            t
        };
        let (q, k, v) = (rows(0), rows(1), rows(2));
        let scale = 1.0 / (c as f32).sqrt();
        let mut out = vec![0f32; n * c];
        // One head as wide as the channels, every pixel attending to all.
        let on_gpu = crate::device::attention(&q, &k, &v, n, 1, 1, c, scale, &mut out);
        if !on_gpu {
            self.pool.for_each_row(&mut out, c, &|i, o| {
                let qi = &q[i * c..][..c];
                let mut scores: Vec<f32> = (0..n).map(|j| crate::model::dot(qi, &k[j * c..][..c]) * scale).collect();
                softmax(&mut scores);
                for (j, s) in scores.iter().enumerate() {
                    o.iter_mut().zip(&v[j * c..][..c]).for_each(|(o, v)| *o += s * v);
                }
            });
        }
        let mut planes = vec![0f32; c * n];
        for p in 0..n {
            for ch in 0..c {
                planes[ch * n + p] = out[p * c + ch];
            }
        }
        let mut y = self.conv(&Planes { c, h: x.h, w: x.w, data: planes }, &a.proj);
        y.data.iter_mut().zip(&x.data).for_each(|(a, b)| *a += b);
        y
    }

    /// Convolution with zero padding that keeps the size, as a matrix
    /// product: each pixel's neighbourhood (every input channel, every
    /// kernel position) laid out as one input row, the kernels as weight
    /// rows. Done in bands of picture rows so the laid-out neighbourhoods
    /// stay near 64 MB whatever the picture size.
    fn conv(&self, x: &Planes, c: &Conv) -> Planes {
        debug_assert_eq!(x.c, c.cin);
        let (h, w, k, pad) = (x.h, x.w, c.k, c.k / 2);
        if let Some(data) = crate::device::conv2d(&x.data, &c.w, &c.b, c.cin, c.cout, k, h, w) {
            return Planes { c: c.cout, h, w, data };
        }
        let width = c.cin * k * k;
        let band = ((64 << 20) / (4 * w * width)).clamp(1, h);
        let mut data = vec![0f32; c.cout * h * w];
        let (mut cols, mut y) = (Vec::new(), Vec::new());
        for y0 in (0..h).step_by(band) {
            let rows = band.min(h - y0);
            cols.clear();
            cols.resize(rows * w * width, 0.0);
            self.pool.for_each_row(&mut cols, w * width, &|r, line| {
                let py = y0 + r;
                for (px, col) in line.chunks_exact_mut(width).enumerate() {
                    for i in 0..c.cin {
                        for ky in 0..k {
                            let Some(sy) = (py + ky).checked_sub(pad).filter(|sy| *sy < h) else { continue };
                            let src = &x.data[(i * h + sy) * w..][..w];
                            for kx in 0..k {
                                if let Some(sx) = (px + kx).checked_sub(pad).filter(|sx| *sx < w) {
                                    col[(i * k + ky) * k + kx] = src[sx];
                                }
                            }
                        }
                    }
                }
            });
            y.clear();
            y.resize(rows * w * c.cout, 0.0);
            if !crate::device::matmul(crate::device::Weights::F32(&c.w), width, c.cout, &cols, &mut y, false) {
                crate::gemm::matmul(&self.pool, &cols, width, c.cout, &mut y, &|o0, n, panel| {
                    for r in 0..n {
                        for (kk, v) in c.w[(o0 + r) * width..][..width].iter().enumerate() {
                            panel[kk * crate::gemm::PANEL + r] = *v;
                        }
                    }
                });
            }
            for (p, out) in y.chunks_exact(c.cout).enumerate() {
                for (o, v) in out.iter().enumerate() {
                    data[o * h * w + y0 * w + p] = v + c.b[o];
                }
            }
        }
        Planes { c: c.cout, h, w, data }
    }
}

/// Normalize each pixel's channel vector to length one, then scale by the
/// root of the channel count and a per-channel gain.
fn rms(x: &mut Planes, gamma: &[f32]) {
    let (c, n) = (x.c, x.h * x.w);
    let scale = (c as f32).sqrt();
    let mut length = vec![0f32; n];
    for plane in x.data.chunks_exact(n) {
        length.iter_mut().zip(plane).for_each(|(s, v)| *s += v * v);
    }
    length.iter_mut().for_each(|s| *s = scale / s.sqrt().max(1e-12));
    for (ch, plane) in x.data.chunks_exact_mut(n).enumerate() {
        plane.iter_mut().zip(&length).for_each(|(v, s)| *v *= s * gamma[ch]);
    }
}

/// Nearest-neighbour doubling in both directions.
fn double(x: &Planes) -> Planes {
    let (h, w) = (x.h * 2, x.w * 2);
    let mut data = Vec::with_capacity(x.c * h * w);
    for plane in x.data.chunks_exact(x.h * x.w) {
        for y in 0..h {
            let src = &plane[(y / 2) * x.w..][..x.w];
            data.extend((0..w).map(|i| src[i / 2]));
        }
    }
    Planes { c: x.c, h, w, data }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against diffusers' decode of the tiny random VAE made by
    /// `tools/make_krea_reference.py`.
    #[test]
    fn vae_decode_matches_diffusers() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-krea2/vae");
        let vae = Vae::load(&dir).unwrap();
        let r = Weights::open(&dir.join("reference.safetensors")).unwrap();
        let size = r.f32("size", &[2]).unwrap();
        let (h, w) = (size[0] as usize, size[1] as usize);
        let latents = r.f32("latents", &[vae.channels(), h, w]).unwrap();
        let (got, oh, ow) = vae.decode(&latents, h, w).unwrap();
        let want = r.f32("image", &[3, oh, ow]).unwrap();
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-4, "largest difference {worst}");
    }
}
