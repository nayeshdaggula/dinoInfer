//! Vision encoder and connector for Idefics3-style image-text models
//! (SmolVLM): a picture in, rows for the text decoder out.
//!
//! The encoder is a plain transformer over 16 x 16 pixel patches: the same
//! attention and feed-forward shape as the decoder, with LayerNorm, GELU,
//! biases, and every patch attending to every other. The connector merges
//! each 4 x 4 group of patches into one row and projects it to the decoder's
//! width. Weights are used in whatever precision the chosen weight file
//! stores them, through the same kernels as the decoder.

use crate::model::{dot, Mat, Scratch, Variant};
use crate::pool::{fast_cores, Pool};
use crate::weights::{Result, Weights};
use serde_json::Value;
use std::path::Path;

struct Linear {
    w: Mat,
    b: Option<Vec<f32>>,
    n_in: usize,
    n_out: usize,
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Layer {
    norm1: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    norm2: Norm,
    fc1: Linear,
    fc2: Linear,
}

/// Text the chat template leaves where a picture goes.
const IMAGE_MARKER: &str = "<image>";

pub struct Vision {
    weights: Weights,
    /// Token id that marks a position to be filled with an image row.
    pub image_token: u32,
    /// Per-channel mean and spread used to normalize pixels.
    mean: [f32; 3],
    std: [f32; 3],
    /// Side of the square picture the encoder takes, in pixels.
    pub image: usize,
    patch: usize,
    hidden: usize,
    heads: usize,
    eps: f32,
    /// Patches merged per side by the connector.
    scale: usize,
    patch_embed: Linear,
    position: Vec<f32>,
    layers: Vec<Layer>,
    post: Norm,
    project: Linear,
    pool: Pool,
}

/// Rows from the vision encoder for the pictures of one conversation, in
/// order, and the token id whose positions they fill.
pub struct ImageRows {
    pub token: u32,
    pub rows: Vec<f32>,
}

impl ImageRows {
    /// Fill `row` with the decoder input at position `i` of `ids`: the
    /// token's embedding, or, at an image placeholder, the next image row.
    pub fn input_row(image: Option<&ImageRows>, model: &crate::model::Model, ids: &[u32], i: usize, row: &mut [f32]) -> Result<()> {
        match image.filter(|im| ids[i] == im.token) {
            Some(im) => {
                let nth = ids[..i].iter().filter(|&&id| id == im.token).count();
                let d = row.len();
                let source = im.rows.get(nth * d..(nth + 1) * d).ok_or("the prompt has more image positions than image rows")?;
                row.copy_from_slice(source);
                Ok(())
            }
            None => model.embed_row(ids[i], row),
        }
    }
}

/// What `encode` returns.
pub struct Encoded {
    /// Encoder output, `[patches, vision_hidden]`. Kept for checking.
    pub hidden: Vec<f32>,
    /// Rows to place in the text sequence, `[tokens, text_hidden]`.
    pub tokens: Vec<f32>,
}

impl Vision {
    /// The vision half of the model in `dir`, from the weight file `variant`
    /// names, or `None` for a text-only model.
    pub fn load(dir: &Path, variant: Variant) -> Result<Option<Self>> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let config: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if config["model_type"] != "idefics3" {
            return Ok(None);
        }
        let vc = &config["vision_config"];
        let num = |v: &Value, key: &str| -> Result<usize> {
            v[key].as_u64().map(|n| n as usize).filter(|n| *n > 0).ok_or_else(|| format!("config.json: missing {key}"))
        };
        let (hidden, inter, n_layers) = (num(vc, "hidden_size")?, num(vc, "intermediate_size")?, num(vc, "num_hidden_layers")?);
        let (heads, patch, image) = (num(vc, "num_attention_heads")?, num(vc, "patch_size")?, num(vc, "image_size")?);
        let scale = num(&config, "scale_factor")?;
        let text_hidden = num(&config["text_config"], "hidden_size")?;
        let side = image / patch;
        if image % patch != 0 || side % scale != 0 || hidden % heads != 0 {
            return Err(format!("config.json: vision sizes do not fit together (image {image}, patch {patch}, scale {scale})"));
        }

        let w = Weights::open(&dir.join(variant.file()))?;
        let linear = |name: &str, n_out: usize, n_in: usize, bias: bool| -> Result<Linear> {
            Ok(Linear {
                w: Mat::load(&w, &format!("{name}.weight"), n_out, n_in)?,
                b: if bias { Some(w.f32(&format!("{name}.bias"), &[n_out])?) } else { None },
                n_in,
                n_out,
            })
        };
        let norm = |name: &str| -> Result<Norm> {
            Ok(Norm { w: w.f32(&format!("{name}.weight"), &[hidden])?, b: w.f32(&format!("{name}.bias"), &[hidden])? })
        };
        let v = "model.vision_model.";
        let layers = (0..n_layers)
            .map(|i| {
                let p = format!("{v}encoder.layers.{i}.");
                Ok(Layer {
                    norm1: norm(&format!("{p}layer_norm1"))?,
                    q: linear(&format!("{p}self_attn.q_proj"), hidden, hidden, true)?,
                    k: linear(&format!("{p}self_attn.k_proj"), hidden, hidden, true)?,
                    v: linear(&format!("{p}self_attn.v_proj"), hidden, hidden, true)?,
                    o: linear(&format!("{p}self_attn.out_proj"), hidden, hidden, true)?,
                    norm2: norm(&format!("{p}layer_norm2"))?,
                    fc1: linear(&format!("{p}mlp.fc1"), inter, hidden, true)?,
                    fc2: linear(&format!("{p}mlp.fc2"), hidden, inter, true)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // The patch embedding is stored as a convolution with kernel = stride
        // = patch size, which is one matrix applied to each flattened patch.
        let patch_in = 3 * patch * patch;
        let patch_embed = Linear {
            // Four-dimensional, so the quantizer leaves it in f32.
            w: Mat::F32(w.f32(&format!("{v}embeddings.patch_embedding.weight"), &[hidden, 3, patch, patch])?),
            b: Some(w.f32(&format!("{v}embeddings.patch_embedding.bias"), &[hidden])?),
            n_in: patch_in,
            n_out: hidden,
        };
        // Normalization comes from the processor settings; these models use 0.5.
        let pre: Value = std::fs::read_to_string(dir.join("preprocessor_config.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or(Value::Null);
        let triple = |key: &str| -> [f32; 3] { std::array::from_fn(|i| pre[key][i].as_f64().unwrap_or(0.5) as f32) };
        Ok(Some(Self {
            image_token: num(&config, "image_token_id")? as u32,
            mean: triple("image_mean"),
            std: triple("image_std"),
            image,
            patch,
            hidden,
            heads,
            eps: vc["layer_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            scale,
            patch_embed,
            position: {
                // A table added to the patches, read whole once per picture.
                let table = Mat::load(&w, &format!("{v}embeddings.position_embedding.weight"), side * side, hidden)?;
                let mut rows = vec![0f32; side * side * hidden];
                rows.chunks_exact_mut(hidden).enumerate().for_each(|(i, row)| table.row_f32(w.data(), i, row));
                rows
            },
            layers,
            post: norm(&format!("{v}post_layernorm"))?,
            project: linear("model.connector.modality_projection.proj", text_hidden, hidden * scale * scale, false)?,
            pool: Pool::new(fast_cores()),
            weights: w,
        }))
    }

    /// Megabytes of weights the encoder and connector hold or map.
    pub fn megabytes(&self) -> f64 {
        let linears = self.layers.iter().flat_map(|l| [&l.q, &l.k, &l.v, &l.o, &l.fc1, &l.fc2]).chain([&self.patch_embed, &self.project]);
        (linears.map(|l| l.w.bytes()).sum::<usize>() + self.position.len() * 4) as f64 / 1e6
    }

    /// Rows produced per picture.
    pub fn tokens_per_image(&self) -> usize {
        let side = self.image / self.patch / self.scale;
        side * side
    }

    /// Replace each picture marker in a rendered prompt with the tokens the
    /// model expects around and in place of one picture seen as a single view.
    pub fn expand(&self, prompt: &str) -> String {
        let one = format!("<fake_token_around_image><global-img>{}<fake_token_around_image>", IMAGE_MARKER.repeat(self.tokens_per_image()));
        prompt.replace(IMAGE_MARKER, &one)
    }

    /// Read a picture file and prepare it for `encode`: stretched to the
    /// encoder's square size, as these models are used with one view, then
    /// normalized, channel first.
    ///
    /// ponytail: one view only. The reference processor can also cut large
    /// pictures into tiles, 17 views for a 512 pixel picture, which reads
    /// fine detail better and costs 17 times the tokens. Add when needed.
    pub fn load_pixels(&self, path: &Path) -> Result<Vec<f32>> {
        let picture = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?.to_rgb8();
        let size = self.image as u32;
        let picture = image::imageops::resize(&picture, size, size, image::imageops::FilterType::Lanczos3);
        let n = self.image * self.image;
        let mut pixels = vec![0f32; 3 * n];
        for (i, p) in picture.pixels().enumerate() {
            for c in 0..3 {
                pixels[c * n + i] = (p.0[c] as f32 / 255.0 - self.mean[c]) / self.std[c];
            }
        }
        Ok(pixels)
    }

    /// `y = x * w^T + b` for every row of `x`, rows spread over threads.
    fn linear(&self, x: &[f32], l: &Linear) -> Vec<f32> {
        let mut y = vec![0f32; x.len() / l.n_in * l.n_out];
        let data = self.weights.data();
        self.pool.for_each_row(&mut y, l.n_out, &|r, out| {
            // Integer kernels on quantized weights; measured effectively exact.
            let mut scratch = Scratch::default();
            let product = l.w.times(data, &x[r * l.n_in..][..l.n_in], crate::quant::Kernel::Fast, &mut scratch);
            for (o, out) in out.iter_mut().enumerate() {
                *out = product(o) + l.b.as_ref().map_or(0.0, |b| b[o]);
            }
        });
        y
    }

    fn norm(&self, x: &[f32], n: &Norm) -> Vec<f32> {
        let d = self.hidden;
        let mut y = Vec::with_capacity(x.len());
        for row in x.chunks_exact(d) {
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + self.eps).sqrt();
            y.extend(row.iter().zip(&n.w).zip(&n.b).map(|((v, w), b)| (v - mean) * inv * w + b));
        }
        y
    }

    /// Encode one picture given as normalized pixels, channel first:
    /// `[3, image, image]`.
    pub fn encode(&self, pixels: &[f32]) -> Result<Encoded> {
        let (size, p, d) = (self.image, self.patch, self.hidden);
        if pixels.len() != 3 * size * size {
            return Err(format!("picture must be 3 x {size} x {size} values, got {}", pixels.len()));
        }
        let side = size / p;
        let n = side * side;

        // Cut into patches, each flattened channel by channel, row by row.
        let mut patches = Vec::with_capacity(n * self.patch_embed.n_in);
        for (py, px) in (0..side).flat_map(|py| (0..side).map(move |px| (py, px))) {
            for c in 0..3 {
                for ky in 0..p {
                    let start = c * size * size + (py * p + ky) * size + px * p;
                    patches.extend_from_slice(&pixels[start..start + p]);
                }
            }
        }
        let mut x = self.linear(&patches, &self.patch_embed);
        x.iter_mut().zip(&self.position).for_each(|(a, b)| *a += b);

        let hd = d / self.heads;
        let scale = 1.0 / (hd as f32).sqrt();
        for l in &self.layers {
            let h = self.norm(&x, &l.norm1);
            let (q, k, v) = (self.linear(&h, &l.q), self.linear(&h, &l.k), self.linear(&h, &l.v));
            // Every patch attends to every patch: no mask, no cache.
            let mut att = vec![0f32; n * d];
            self.pool.for_each_row(&mut att, d, &|i, out| {
                let mut scores = vec![0f32; n];
                for head in 0..self.heads {
                    let qh = &q[i * d + head * hd..][..hd];
                    for (j, s) in scores.iter_mut().enumerate() {
                        *s = dot(qh, &k[j * d + head * hd..][..hd]) * scale;
                    }
                    softmax(&mut scores);
                    let out = &mut out[head * hd..][..hd];
                    for (j, &s) in scores.iter().enumerate() {
                        out.iter_mut().zip(&v[j * d + head * hd..][..hd]).for_each(|(a, &b)| *a += s * b);
                    }
                }
            });
            let o = self.linear(&att, &l.o);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

            let h = self.norm(&x, &l.norm2);
            let mut m = self.linear(&h, &l.fc1);
            m.iter_mut().for_each(|v| *v = gelu_tanh(*v));
            let m = self.linear(&m, &l.fc2);
            x.iter_mut().zip(&m).for_each(|(a, b)| *a += b);
        }
        let hidden = self.norm(&x, &self.post);

        // Connector: each scale x scale group of patches becomes one long row.
        let (s, out_side) = (self.scale, side / self.scale);
        let mut merged = Vec::with_capacity(out_side * out_side * d * s * s);
        for (gy, gx) in (0..out_side).flat_map(|gy| (0..out_side).map(move |gx| (gy, gx))) {
            for (dy, dx) in (0..s).flat_map(|dy| (0..s).map(move |dx| (dy, dx))) {
                let patch = (gy * s + dy) * side + gx * s + dx;
                merged.extend_from_slice(&hidden[patch * d..][..d]);
            }
        }
        let tokens = self.linear(&merged, &self.project);
        Ok(Encoded { hidden, tokens })
    }
}

pub(crate) fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    x.iter_mut().for_each(|v| *v /= sum);
}

/// GELU, tanh form, as these encoders are trained with.
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}
