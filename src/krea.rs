//! The Krea 2 image transformer: one denoising call, latents in, velocity out.
//!
//! A single-stream diffusion transformer. Text arrives as hidden states tapped
//! from several layers of the text encoder; a small fusion transformer first
//! attends across those layers for each token, a projection collapses them,
//! and two more blocks attend across the tokens. The text rows are then put in
//! front of the image patches and every block attends over the whole
//! sequence. The time of the step enters every block as one shared
//! modulation vector plus a table each block learned.
//!
//! The building blocks are the ones the language models here use: RMSNorm,
//! grouped-query attention with normalized queries and keys, rotary
//! positions, SwiGLU. Weights go through the same kernels, in whatever
//! precision the file stores them.
//!
//! Padding in the fixed-length text layout is never attended to, its own
//! outputs are thrown away, and text rows all sit at rotary position zero, so
//! leaving padding tokens out gives exactly the same image result. Callers pass
//! only the real text tokens.

use crate::model::{dot, Mat, Model, Session, Variant};
use crate::sample::Sampler;
use crate::vae::Vae;
use crate::pool::{fast_cores, Pool};
use crate::vision::{gelu_tanh, softmax};
use crate::weights::{Result, Weights};
use serde_json::Value;
use std::collections::hash_map::DefaultHasher;
use std::fs::{self, File, OpenOptions};
use std::hash::{Hash, Hasher};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tokenizers::Tokenizer;

struct Linear {
    w: Mat,
    b: Option<Vec<f32>>,
    n_in: usize,
    n_out: usize,
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    gate: Linear,
    out: Linear,
    norm_q: Vec<f32>,
    norm_k: Vec<f32>,
    heads: usize,
    kv_heads: usize,
}

struct Block {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    attn: Attention,
    gate: Linear,
    up: Linear,
    down: Linear,
    /// `[6, hidden]` for image blocks, which the step's time modulates; text
    /// fusion blocks have none.
    table: Option<Vec<f32>>,
}

pub struct Krea {
    weights: Weights,
    pub in_channels: usize,
    hidden: usize,
    head_dim: usize,
    text_dim: usize,
    text_layers: usize,
    time_dim: usize,
    axes: [usize; 3],
    theta: f64,
    eps: f32,
    img_in: Linear,
    time1: Linear,
    time2: Linear,
    time_mod: Linear,
    layerwise: Vec<Block>,
    /// Weights that collapse the tapped-layer axis, `[text_layers]`.
    projector: Vec<f32>,
    refiner: Vec<Block>,
    txt_norm: Vec<f32>,
    txt1: Linear,
    txt2: Linear,
    blocks: Vec<Block>,
    final_table: Vec<f32>,
    final_norm: Vec<f32>,
    final_linear: Linear,
    pool: Pool,
}

/// Krea's prompt layout: the system prompt, then the user's text, then the
/// start of the answer. The encoder states of the system prompt are dropped.
const SYSTEM: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
const SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";
/// Tokens of `SYSTEM`, as the reference drops them.
const SYSTEM_TOKENS: usize = 34;
/// Longest user text, in tokens, the reference keeps.
const MAX_TEXT_TOKENS: usize = 512;
/// Encoder layers whose outputs Krea 2 reads, unless model_index.json says.
const TAPS: [usize; 12] = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35];

/// What `generate` makes: RGB bytes, row by row, and the picture's size.
pub struct Picture {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

/// Make a picture from `prompt` with the pipeline in `dir`, laid out as
/// diffusers keeps it: `tokenizer/`, `text_encoder/`, `transformer/`, `vae/`.
/// One part is in memory at a time: the text encoder runs and is dropped,
/// then the transformer, then the decoder. `say` hears progress lines.
pub fn generate(dir: &Path, prompt: &str, width: usize, height: usize, steps: usize, seed: u64, variant: Variant, cache: Option<(&Path, u64)>, say: &mut dyn FnMut(String)) -> Result<Picture> {
    if width % 16 != 0 || height % 16 != 0 || width == 0 || height == 0 || steps == 0 {
        return Err("width and height must be multiples of 16, and steps at least 1".into());
    }
    let start = std::time::Instant::now();
    if let Some((cache_dir, _)) = cache {
        fs::create_dir_all(cache_dir).map_err(|e| format!("{}: {e}", cache_dir.display()))?;
    }
    let ids = PromptTokenizer::load(dir)?.ids(prompt)?;
    let (text, cached) = TextEncoder::new(dir, variant).states(&ids, cache)?;
    let tokens = ids.len() - SYSTEM_TOKENS;
    say(format!("running on {}", crate::device::describe()));
    let source = if cached { " from cache" } else { "" };
    say(format!("text: {tokens} tokens{source} in {:.2}s", start.elapsed().as_secs_f32()));

    let t = std::time::Instant::now();
    let model = load_transformer(dir, variant)?;
    let (grid_h, grid_w) = (height / 16, width / 16);
    let z = model.in_channels / 4;
    let noise = noise(grid_h * grid_w * model.in_channels, seed);
    say(format!("transformer loaded in {:.1}s", t.elapsed().as_secs_f32()));
    let mut last = std::time::Instant::now();
    let latents = model.denoise(&text, &noise, grid_h, grid_w, &sigmas(steps, 1.15), &mut |i| {
        say(format!("step {}/{steps}: {:.1}s", i + 1, last.elapsed().as_secs_f32()));
        last = std::time::Instant::now();
    })?;
    drop(model);

    let t = std::time::Instant::now();
    let vae = Vae::load(&dir.join("vae"))?;
    if vae.channels() != z {
        return Err(format!("the decoder takes {} channels, the transformer makes {z}", vae.channels()));
    }
    let (values, h, w) = vae.decode(&unpack(&latents, z, grid_h, grid_w), 2 * grid_h, 2 * grid_w)?;
    crate::device::note_memory();
    say(format!("decoded in {:.1}s; {:.1}s in all", t.elapsed().as_secs_f32(), start.elapsed().as_secs_f32()));
    let n = h * w;
    let mut rgb = vec![0u8; 3 * n];
    for p in 0..n {
        for c in 0..3 {
            rgb[p * 3 + c] = ((values[c * n + p] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Ok(Picture { rgb, width: w, height: h })
}

struct PromptTokenizer {
    tokenizer: Tokenizer,
    suffix: Vec<u32>,
}

impl PromptTokenizer {
    fn load(dir: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer/tokenizer.json")).map_err(|e| format!("tokenizer: {e}"))?;
        let system = tokenizer.encode(SYSTEM, true).map_err(|e| format!("tokenizer: {e}"))?;
        if system.len() != SYSTEM_TOKENS {
            return Err(format!("the system prompt is {} tokens with this tokenizer, Krea expects {SYSTEM_TOKENS}", system.len()));
        }
        let suffix = tokenizer.encode(SUFFIX, true).map_err(|e| format!("tokenizer: {e}"))?.get_ids().to_vec();
        Ok(Self { tokenizer, suffix })
    }

    fn ids(&self, prompt: &str) -> Result<Vec<u32>> {
        let encoding = self.tokenizer.encode(format!("{SYSTEM}{prompt}"), true).map_err(|e| format!("tokenizer: {e}"))?;
        let ids = encoding.get_ids();
        let mut ids = ids[..ids.len().min(SYSTEM_TOKENS + MAX_TEXT_TOKENS - 5)].to_vec();
        ids.extend_from_slice(&self.suffix);
        Ok(ids)
    }
}

struct TextEncoder {
    dir: PathBuf,
    variant: Variant,
    taps: Vec<usize>,
    model: Option<Model>,
}

impl TextEncoder {
    /// Use the requested precision if present, then try 4-bit and the original weights.
    fn new(dir: &Path, variant: Variant) -> Self {
        let index: Value = fs::read_to_string(dir.join("model_index.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        let taps = index["text_encoder_select_layers"].as_array().map(|a| a.iter().filter_map(Value::as_u64).map(|v| v as usize).collect()).unwrap_or_else(|| TAPS.to_vec());
        let dir = dir.join("text_encoder");
        let variant = [variant, Variant::Q(crate::quant::Bits::Q4), Variant::F32].into_iter().find(|v| dir.join(v.file()).exists()).unwrap_or(variant);
        Self { dir, variant, taps, model: None }
    }

    fn states(&mut self, ids: &[u32], cache: Option<(&Path, u64)>) -> Result<(Vec<f32>, bool)> {
        let saved = cache.and_then(|(dir, limit)| {
            let entry = self.cache_entry(dir, ids)?;
            (entry.1 as u64 <= limit).then_some(entry)
        });
        if let (Some((path, bytes)), Some((dir, limit))) = (&saved, cache) {
            if let Some(text) = read_text_cache(path, *bytes) {
                crate::engine::touch(path);
                crate::engine::prune_cache(dir, limit);
                return Ok((text, true));
            }
        }
        let encoder = match &self.model {
            Some(model) => model,
            None => self.model.insert(Model::load(&self.dir, self.variant)?),
        };
        let text = text_states(encoder, ids, &self.taps, SYSTEM_TOKENS)?;
        if let (Some((path, bytes)), Some((dir, limit))) = (saved, cache) {
            if text.len().checked_mul(4) == Some(bytes) && write_text_cache(&path, &text).is_ok() {
                crate::engine::prune_cache(dir, limit);
            }
        }
        Ok((text, false))
    }

    /// Identify the chosen weight file without reading its multi-GB contents.
    fn cache_entry(&self, cache: &Path, ids: &[u32]) -> Option<(PathBuf, usize)> {
        let weights = self.dir.join(self.variant.file()).canonicalize().ok()?;
        let metadata = fs::metadata(&weights).ok()?;
        let config = fs::read(self.dir.join("config.json")).ok()?;
        let tuning = fs::read(self.dir.join(crate::model::TUNE_FILE)).ok();
        let settings: Value = serde_json::from_slice(&config).ok()?;
        let hidden = settings["text_config"]["hidden_size"].as_u64().or_else(|| settings["hidden_size"].as_u64())?;
        let bytes = ids.len().checked_sub(SYSTEM_TOKENS)?
            .checked_mul(self.taps.len())?
            .checked_mul(usize::try_from(hidden).ok()?)?
            .checked_mul(4)?;

        let mut key = DefaultHasher::new();
        ("krea-text-v1", env!("CARGO_PKG_VERSION"), std::env::consts::OS, std::env::consts::ARCH).hash(&mut key);
        (weights, metadata.len(), metadata.modified().ok()?, metadata.created().ok()).hash(&mut key);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            (metadata.dev(), metadata.ino(), metadata.ctime(), metadata.ctime_nsec()).hash(&mut key);
        }
        (config, tuning, ids, &self.taps).hash(&mut key);
        (crate::device::describe(), std::env::var_os("DINO_GPU_EXACT"), std::env::var_os("DINO_THREADS")).hash(&mut key);
        Some((cache.join(format!("{:016x}.krea", key.finish())), bytes))
    }
}

fn read_text_cache(path: &Path, bytes: usize) -> Option<Vec<f32>> {
    let mut file = File::open(path).ok()?;
    if file.metadata().ok()?.len() != bytes as u64 {
        return None;
    }
    let mut data = vec![0u8; bytes];
    file.read_exact(&mut data).ok()?;
    let text: Vec<_> = data.chunks_exact(4).map(|row| f32::from_le_bytes(row.try_into().unwrap())).collect();
    text.iter().all(|v| v.is_finite()).then_some(text)
}

fn write_text_cache(path: &Path, text: &[f32]) -> std::io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!("{}.{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let result = (|| {
        let mut out = BufWriter::new(file);
        for x in text {
            out.write_all(&x.to_le_bytes())?;
        }
        out.flush()?;
        drop(out);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// The transformer in the precision asked for.
fn load_transformer(dir: &Path, variant: Variant) -> Result<Krea> {
    let tdir = dir.join("transformer");
    let file = match variant {
        Variant::F32 if !tdir.join(Variant::F32.file()).exists() => "diffusion_pytorch_model.safetensors",
        v => v.file(),
    };
    if !tdir.join(file).exists() {
        return Err(format!("{} not found; prepare the pipeline with: dino quantize {} {}", tdir.join(file).display(), dir.display(), variant.name()));
    }
    Krea::load(&tdir, file)
}

/// Starting noise: standard normal, by Box-Muller from a seeded generator.
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Sampler::new(1.0, 1.0, seed);
    (0..n)
        .map(|_| {
            let (u, v) = (rng.uniform().max(1e-7), rng.uniform());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos()
        })
        .collect()
}

/// Prompts `drift` uses when none are given: people, text, texture, a scene.
pub const DRIFT_PROMPTS: [&str; 4] = [
    "a portrait of an old fisherman with a weathered face, natural light, photograph",
    "a neon sign that says OPEN on a rainy street at night",
    "a close-up of a red apple with water droplets on a wooden table",
    "a mountain village above the clouds at sunrise, wide landscape",
];

/// How far transformer weights `a` stray from `b`: along `b`'s own
/// denoising path for each prompt, both predict the velocity at every step,
/// and the error is `|v_a - v_b| / |v_b|`. Returns the mean error per step
/// over the prompts. Text states come from `b`'s encoder for both, so only
/// the transformer is compared. A small number is what "same quality"
/// means here; it is not pixel identity, which diffusion does not keep.
pub fn drift(dir: &Path, prompts: &[&str], size: usize, steps: usize, seed: u64, a: Variant, b: Variant, say: &mut dyn FnMut(String)) -> Result<Vec<f64>> {
    if size == 0 || size % 16 != 0 || steps == 0 {
        return Err("size must be a positive multiple of 16, and steps at least 1".into());
    }
    if prompts.is_empty() {
        return Err("provide at least one prompt to compare".into());
    }
    // For small jobs, keep the tapped rows so the encoder can be dropped
    // before loading either transformer. For long lists, keep one encoder
    // resident and process each prompt's states before allocating the next.
    const MAX_STAGED_TEXT_BYTES: usize = 64 << 20;
    let tokenizer = PromptTokenizer::load(dir)?;
    let mut encoder = TextEncoder::new(dir, b);
    let mut texts = Vec::new();
    let mut staged_bytes = 0;
    for prompt in prompts {
        let (text, _) = encoder.states(&tokenizer.ids(prompt)?, None)?;
        staged_bytes += std::mem::size_of_val(text.as_slice());
        if staged_bytes > MAX_STAGED_TEXT_BYTES {
            texts.clear();
            break;
        }
        texts.push(text);
    }
    let mut streaming = texts.is_empty().then_some(encoder);
    let (ma, mb) = (load_transformer(dir, a)?, load_transformer(dir, b)?);
    let grid = size / 16;
    let levels = sigmas(steps, 1.15);
    let mut per_step = vec![0f64; steps];
    let mut texts = texts.into_iter();
    for (pi, prompt) in prompts.iter().enumerate() {
        let text = match &mut streaming {
            Some(encoder) => encoder.states(&tokenizer.ids(prompt)?, None)?.0,
            None => texts.next().ok_or("missing staged text encoding")?,
        };
        let ca = ma.condition(&text, grid, grid)?;
        let cb = mb.condition(&text, grid, grid)?;
        drop(text);
        let mut x = noise(grid * grid * mb.in_channels, seed.wrapping_add(pi as u64));
        for (i, pair) in levels.windows(2).enumerate() {
            let vb = mb.velocity(&x, &cb, pair[0])?;
            let va = ma.velocity(&x, &ca, pair[0])?;
            let diff: f64 = va.iter().zip(&vb).map(|(p, q)| ((p - q) as f64).powi(2)).sum();
            let size: f64 = vb.iter().map(|q| (*q as f64).powi(2)).sum();
            let e = (diff / size.max(1e-30)).sqrt();
            per_step[i] += e / prompts.len() as f64;
            x.iter_mut().zip(&vb).for_each(|(x, v)| *x += (pair[1] - pair[0]) * v);
        }
        say(format!("prompt {}/{}: {prompt}", pi + 1, prompts.len()));
    }
    Ok(per_step)
}

/// Noise levels for `steps` Euler steps, from 1 down, ending with 0: the
/// even grid `1, ..., 1/steps`, shifted toward the noisy end by
/// `e^mu / (e^mu + 1/sigma - 1)`. The distilled (Turbo) checkpoint is used
/// with `mu = 1.15` at every size.
/// This is diffusers' Euler flow-matching scheduler as Krea-2-Turbo's
/// scheduler_config.json sets it: exponential dynamic shift, and no terminal
/// stretch, Karras, exponential or beta spacing, or stochastic sampling.
pub fn sigmas(steps: usize, mu: f64) -> Vec<f32> {
    let mut s: Vec<f32> = (0..steps)
        .map(|i| {
            let even = if steps == 1 { 1.0 } else { 1.0 + (1.0 / steps as f64 - 1.0) * i as f64 / (steps - 1) as f64 };
            (mu.exp() / (mu.exp() + (1.0 / even - 1.0))) as f32
        })
        .collect();
    s.push(0.0);
    s
}

/// Tapped hidden states of the text encoder for one prompt's token ids, the
/// first `prefix` tokens (the system prompt) left out: `[tokens, taps, hidden]`,
/// what `Krea::velocity` takes. `taps` are numbered as the reference numbers
/// hidden states (layer outputs, 1-based). The ids must be the real tokens
/// only: padding counts no position in Krea's layout, so leaving it out gives
/// the same states for every real token.
pub fn text_states(encoder: &Model, ids: &[u32], taps: &[usize], prefix: usize) -> Result<Vec<f32>> {
    let d = encoder.cfg.hidden_size;
    if ids.len() <= prefix {
        return Err("the prompt has no tokens after the system prefix".into());
    }
    let mut rows = vec![0f32; ids.len() * d];
    for (id, row) in ids.iter().zip(rows.chunks_exact_mut(d)) {
        encoder.embed_row(*id, row)?;
    }
    let mut session = Session::new(encoder, ids.len());
    session.taps = Some((taps.to_vec(), Vec::new()));
    session.prefill(&rows, None)?;
    let (_, kept) = session.taps.take().ok_or("taps were not kept")?;
    if kept.len() != taps.len() || kept.iter().any(|k| k.len() != rows.len()) {
        return Err(format!("the text encoder has {} layers; taps {taps:?} are out of range", encoder.cfg.num_hidden_layers));
    }
    let mut out = Vec::with_capacity((ids.len() - prefix) * taps.len() * d);
    for t in prefix..ids.len() {
        for k in &kept {
            out.extend_from_slice(&k[t * d..][..d]);
        }
    }
    Ok(out)
}

/// Patches `[grid_h * grid_w, z * 4]` (2 x 2 each) back into latent planes
/// `[z, 2 grid_h, 2 grid_w]`.
pub fn unpack(x: &[f32], z: usize, grid_h: usize, grid_w: usize) -> Vec<f32> {
    let (h, w) = (2 * grid_h, 2 * grid_w);
    let mut out = vec![0f32; z * h * w];
    for r in 0..grid_h {
        for c in 0..grid_w {
            let patch = &x[(r * grid_w + c) * z * 4..][..z * 4];
            for ch in 0..z {
                for i in 0..2 {
                    for j in 0..2 {
                        out[(ch * h + 2 * r + i) * w + 2 * c + j] = patch[ch * 4 + i * 2 + j];
                    }
                }
            }
        }
    }
    out
}

/// Rotary angles for one combined sequence, `[tokens, head_dim]` each.
struct Rope {
    cos: Vec<f32>,
    sin: Vec<f32>,
}

/// Projected text and rotary positions are shared by every step in a run.
struct Conditioning {
    text: Vec<f32>,
    rope: Rope,
    image_rows: usize,
}

impl Krea {
    /// The transformer in `dir`: diffusers' `config.json` and a weight file
    /// named `file` (`model.safetensors`, or a quantized one).
    pub fn load(dir: &Path, file: &str) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let c: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let num = |key: &str| -> Result<usize> { c[key].as_u64().map(|n| n as usize).filter(|n| *n > 0).ok_or_else(|| format!("config.json: missing {key}")) };
        let (head_dim, heads, kv_heads) = (num("attention_head_dim")?, num("num_attention_heads")?, num("num_key_value_heads")?);
        let hidden = head_dim * heads;
        let (in_channels, inner, time_dim) = (num("in_channels")?, num("intermediate_size")?, num("timestep_embed_dim")?);
        let (text_dim, text_layers, text_heads, text_kv, text_inner) =
            (num("text_hidden_dim")?, num("num_text_layers")?, num("text_num_attention_heads")?, num("text_num_key_value_heads")?, num("text_intermediate_size")?);
        let axes: Vec<usize> = c["axes_dims_rope"].as_array().map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect()).unwrap_or_default();
        let axes: [usize; 3] = axes.try_into().map_err(|_| "config.json: axes_dims_rope must have three entries")?;
        if axes.iter().sum::<usize>() != head_dim || axes.iter().any(|a| a % 2 != 0) || heads % kv_heads != 0 || text_dim % text_heads != 0 || text_heads % text_kv != 0 {
            return Err("config.json: attention sizes do not fit together".into());
        }

        let w = Weights::open(&dir.join(file))?;
        let linear = |name: &str, n_out: usize, n_in: usize, bias: bool| -> Result<Linear> {
            Ok(Linear {
                w: Mat::load(&w, &format!("{name}.weight"), n_out, n_in)?,
                b: if bias { Some(w.f32(&format!("{name}.bias"), &[n_out])?) } else { None },
                n_in,
                n_out,
            })
        };
        let vector = |name: &str, n: usize| w.f32(name, &[n]);
        let block = |p: &str, dim: usize, heads: usize, kv_heads: usize, inner: usize, table: bool| -> Result<Block> {
            let hd = dim / heads;
            Ok(Block {
                norm1: vector(&format!("{p}norm1.weight"), dim)?,
                norm2: vector(&format!("{p}norm2.weight"), dim)?,
                attn: Attention {
                    q: linear(&format!("{p}attn.to_q"), heads * hd, dim, false)?,
                    k: linear(&format!("{p}attn.to_k"), kv_heads * hd, dim, false)?,
                    v: linear(&format!("{p}attn.to_v"), kv_heads * hd, dim, false)?,
                    gate: linear(&format!("{p}attn.to_gate"), dim, dim, false)?,
                    out: linear(&format!("{p}attn.to_out.0"), dim, dim, false)?,
                    norm_q: vector(&format!("{p}attn.norm_q.weight"), hd)?,
                    norm_k: vector(&format!("{p}attn.norm_k.weight"), hd)?,
                    heads,
                    kv_heads,
                },
                gate: linear(&format!("{p}ff.gate"), inner, dim, false)?,
                up: linear(&format!("{p}ff.up"), inner, dim, false)?,
                down: linear(&format!("{p}ff.down"), dim, inner, false)?,
                table: if table { Some(w.f32(&format!("{p}scale_shift_table"), &[6, dim])?) } else { None },
            })
        };
        let text_block = |p: String| block(&p, text_dim, text_heads, text_kv, text_inner, false);
        let count = |key: &str| c[key].as_u64().map(|n| n as usize).ok_or_else(|| format!("config.json: missing {key}"));
        Ok(Self {
            in_channels,
            hidden,
            head_dim,
            text_dim,
            text_layers,
            time_dim,
            axes,
            theta: c["rope_theta"].as_f64().unwrap_or(1000.0),
            eps: c["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            img_in: linear("img_in", hidden, in_channels, true)?,
            time1: linear("time_embed.linear_1", hidden, time_dim, true)?,
            time2: linear("time_embed.linear_2", hidden, hidden, true)?,
            time_mod: linear("time_mod_proj", 6 * hidden, hidden, true)?,
            layerwise: (0..count("num_layerwise_text_blocks")?).map(|i| text_block(format!("text_fusion.layerwise_blocks.{i}."))).collect::<Result<_>>()?,
            projector: w.f32("text_fusion.projector.weight", &[1, text_layers])?,
            refiner: (0..count("num_refiner_text_blocks")?).map(|i| text_block(format!("text_fusion.refiner_blocks.{i}."))).collect::<Result<_>>()?,
            txt_norm: vector("txt_in.norm.weight", text_dim)?,
            txt1: linear("txt_in.linear_1", hidden, text_dim, true)?,
            txt2: linear("txt_in.linear_2", hidden, hidden, true)?,
            blocks: (0..num("num_layers")?).map(|i| block(&format!("transformer_blocks.{i}."), hidden, heads, kv_heads, inner, true)).collect::<Result<_>>()?,
            final_table: w.f32("final_layer.scale_shift_table", &[2, hidden])?,
            final_norm: vector("final_layer.norm.weight", hidden)?,
            final_linear: linear("final_layer.linear", in_channels, hidden, true)?,
            pool: Pool::new(fast_cores()),
            weights: w,
        })
    }

    /// Denoise `noise` (packed patches) over the noise levels `sigmas`, with
    /// one Euler step each: `x += (next - this) * velocity`. `each` hears of
    /// every finished step.
    pub fn denoise(&self, text: &[f32], noise: &[f32], grid_h: usize, grid_w: usize, sigmas: &[f32], each: &mut dyn FnMut(usize)) -> Result<Vec<f32>> {
        let mut x = noise.to_vec();
        if sigmas.len() < 2 {
            return Ok(x);
        }
        let conditioning = self.condition(text, grid_h, grid_w)?;
        let profile = std::env::var_os("DINO_PROFILE").is_some();
        for (i, pair) in sigmas.windows(2).enumerate() {
            let (start, before) = (std::time::Instant::now(), crate::device::GPU_NANOS.each_ref().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)));
            let v = self.velocity(&x, &conditioning, pair[0])?;
            if profile {
                let gpu = crate::device::GPU_NANOS.each_ref().map(|a| a.load(std::sync::atomic::Ordering::Relaxed));
                eprintln!("  step {}: {:.2}s, of it GPU products {:.2}s (with transfers), GPU attention {:.2}s", i + 1, start.elapsed().as_secs_f64(), (gpu[0] - before[0]) as f64 / 1e9, (gpu[1] - before[1]) as f64 / 1e9);
            }
            x.iter_mut().zip(&v).for_each(|(x, v)| *x += (pair[1] - pair[0]) * v);
            crate::device::note_memory();
            each(i);
        }
        Ok(x)
    }

    /// Project the unpadded text encoder states, `[tokens, text_layers, text_dim]`.
    fn condition(&self, text: &[f32], grid_h: usize, grid_w: usize) -> Result<Conditioning> {
        let (td, layers) = (self.text_dim, self.text_layers);
        if text.len() % (td * layers) != 0 {
            return Err(format!("expected whole text rows of {layers} x {td}"));
        }
        let n_txt = text.len() / (td * layers);

        // Text fusion: first each token on its own, attending across its
        // tapped layers; then the layers collapse into one row per token.
        let mut t = text.to_vec();
        for b in &self.layerwise {
            self.block(&mut t, b, layers, None, None);
        }
        let mut fused = vec![0f32; n_txt * td];
        for (tok, out) in fused.chunks_exact_mut(td).enumerate() {
            for (l, &weight) in self.projector.iter().enumerate() {
                out.iter_mut().zip(&t[(tok * layers + l) * td..][..td]).for_each(|(o, x)| *o += weight * x);
            }
        }
        for b in &self.refiner {
            self.block(&mut fused, b, n_txt, None, None);
        }
        let mut txt = self.norm(&fused, &self.txt_norm);
        txt = self.linear(&txt, &self.txt1);
        txt.iter_mut().for_each(|v| *v = gelu_tanh(*v));
        Ok(Conditioning {
            text: self.linear(&txt, &self.txt2),
            rope: self.rope(n_txt, grid_h, grid_w),
            image_rows: grid_h * grid_w,
        })
    }

    /// Predict the packed image velocity at flow time `time` in `[0, 1]`.
    fn velocity(&self, latents: &[f32], conditioning: &Conditioning, time: f32) -> Result<Vec<f32>> {
        let h = self.hidden;
        let n_img = conditioning.image_rows;
        let n_txt = conditioning.text.len() / h;
        if latents.len() != n_img * self.in_channels {
            return Err(format!("expected {n_img} x {} latents", self.in_channels));
        }

        // Time: sinusoidal embedding (cosines first, time scaled by 1000),
        // then a two-layer MLP. `temb` drives the final layer; its projection
        // `modulation` drives every block.
        let half = self.time_dim / 2;
        let mut emb = vec![0f32; self.time_dim];
        for i in 0..half {
            let angle = time * 1000.0 * (-(1e4f32).ln() * i as f32 / half as f32).exp();
            (emb[i], emb[half + i]) = (angle.cos(), angle.sin());
        }
        let mut temb = self.linear(&emb, &self.time1);
        temb.iter_mut().for_each(|v| *v = gelu_tanh(*v));
        let temb = self.linear(&temb, &self.time2);
        let modulation = self.linear(&temb.iter().map(|v| gelu_tanh(*v)).collect::<Vec<_>>(), &self.time_mod);

        // One sequence: text rows first, then the image patches.
        let mut x = Vec::with_capacity((n_txt + n_img) * h);
        x.extend_from_slice(&conditioning.text);
        x.extend(self.linear(latents, &self.img_in));
        let rope = &conditioning.rope;
        #[allow(unused_mut)] // set only where a GPU path exists
        let mut on_gpu = false;
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if crate::device::has_gpu() {
            match self.blocks_gpu(&x, rope, &modulation) {
                Ok(y) => (x, on_gpu) = (y, true),
                Err(e) if crate::device::gpu_required() => return Err(format!("GPU transformer blocks failed: {e}")),
                Err(e) => eprintln!("GPU blocks failed ({e}); using the CPU"),
            }
        }
        if !on_gpu {
            for b in &self.blocks {
                self.block(&mut x, b, n_txt + n_img, Some(rope), Some(&modulation));
            }
        }

        // Final layer on the image rows only.
        let x = self.norm(&x[n_txt * h..], &self.final_norm);
        let (scale, shift) = (&self.final_table[..h], &self.final_table[h..]);
        let mut y = x;
        for row in y.chunks_exact_mut(h) {
            for d in 0..h {
                row[d] = (1.0 + scale[d] + temb[d]) * row[d] + shift[d] + temb[d];
            }
        }
        Ok(self.linear(&y, &self.final_linear))
    }

    /// Every image block on the GPU: the sequence goes up once and comes
    /// back once, and each block runs as `block` does, step for step.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn blocks_gpu(&self, x: &[f32], rope: &Rope, modulation: &[f32]) -> Result<Vec<f32>> {
        use crate::device::{self as d, Buf};
        let (h, hd, eps) = (self.hidden, self.head_dim, self.eps);
        let data = self.weights.data();
        let lin = |l: &Linear, x: &Buf| -> Result<Buf> {
            debug_assert!(l.b.is_none(), "image block projections have no bias");
            d::linear(&l.w.view(data), x, l.n_in, l.n_out)
        };
        let (cos, sin) = (d::upload(&rope.cos)?, d::upload(&rope.sin)?);
        let mut x = d::upload(x)?;
        let rows = x.len() / h;
        for b in &self.blocks {
            let table = b.table.as_ref().ok_or("image block without a modulation table")?;
            // prescale, preshift, pregate, postscale, postshift, postgate
            let m = d::upload(&modulation.iter().zip(table).map(|(a, t)| a + t).collect::<Vec<_>>())?;
            let a = &b.attn;
            let mut hb = d::rms(&mut x, &d::upload(&b.norm1)?, h, eps, false)?.ok_or("rms gave no output")?;
            d::modulate(&mut hb, &m, 0, h, h)?;
            let (mut q, mut k, v, gate) = (lin(&a.q, &hb)?, lin(&a.k, &hb)?, lin(&a.v, &hb)?, lin(&a.gate, &hb)?);
            d::rms(&mut q, &d::upload(&a.norm_q)?, hd, eps, true)?;
            d::rms(&mut k, &d::upload(&a.norm_k)?, hd, eps, true)?;
            d::rope(&mut q, &cos, &sin, a.heads * hd, hd)?;
            d::rope(&mut k, &cos, &sin, a.kv_heads * hd, hd)?;
            let mut att = d::attention_buf(&q, &k, &v, rows, a.heads, a.kv_heads, hd, 1.0 / (hd as f32).sqrt())?;
            d::sigmoid_mul(&mut att, &gate)?;
            d::add(&mut x, &lin(&a.out, &att)?, Some((&m, 2 * h)), h)?;
            let mut hb = d::rms(&mut x, &d::upload(&b.norm2)?, h, eps, false)?.ok_or("rms gave no output")?;
            d::modulate(&mut hb, &m, 3 * h, 4 * h, h)?;
            let (mut g, u) = (lin(&b.gate, &hb)?, lin(&b.up, &hb)?);
            d::silu_mul(&mut g, &u)?;
            d::add(&mut x, &lin(&b.down, &g)?, Some((&m, 5 * h)), h)?;
        }
        d::download(&x)
    }

    /// One transformer block in place over `x`, which holds sequences of
    /// `seq` rows each. With `modulation`, the step's time scales, shifts and
    /// gates both halves (image blocks); without, it is a plain pre-norm block.
    fn block(&self, x: &mut [f32], b: &Block, seq: usize, rope: Option<&Rope>, modulation: Option<&[f32]>) {
        let dim = b.norm1.len();
        // prescale, preshift, pregate, postscale, postshift, postgate
        let m: Option<Vec<f32>> = modulation.zip(b.table.as_ref()).map(|(m, t)| m.iter().zip(t).map(|(a, b)| a + b).collect());
        let part = |k: usize| m.as_ref().map(|m| &m[k * dim..][..dim]);
        let modulate = |x: &mut [f32], scale: Option<&[f32]>, shift: Option<&[f32]>| {
            if let (Some(scale), Some(shift)) = (scale, shift) {
                for row in x.chunks_exact_mut(dim) {
                    row.iter_mut().zip(scale).zip(shift).for_each(|((v, s), t)| *v = (1.0 + s) * *v + t);
                }
            }
        };
        let residual = |x: &mut [f32], y: &[f32], gate: Option<&[f32]>| {
            for (row, yr) in x.chunks_exact_mut(dim).zip(y.chunks_exact(dim)) {
                match gate {
                    Some(g) => row.iter_mut().zip(yr).zip(g).for_each(|((v, y), g)| *v += g * y),
                    None => row.iter_mut().zip(yr).for_each(|(v, y)| *v += y),
                }
            }
        };

        let mut h = self.norm(x, &b.norm1);
        modulate(&mut h, part(0), part(1));
        let a = self.attention(&h, &b.attn, seq, rope);
        residual(x, &a, part(2));

        let mut h = self.norm(x, &b.norm2);
        modulate(&mut h, part(3), part(4));
        let mut g = self.linear(&h, &b.gate);
        let u = self.linear(&h, &b.up);
        g.iter_mut().zip(&u).for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u);
        let f = self.linear(&g, &b.down);
        residual(x, &f, part(5));
    }

    /// Gated self-attention within each run of `seq` rows of `h`.
    fn attention(&self, h: &[f32], a: &Attention, seq: usize, rope: Option<&Rope>) -> Vec<f32> {
        let hd = a.norm_q.len();
        let (qd, kvd) = (a.heads * hd, a.kv_heads * hd);
        let (mut q, mut k, v) = (self.linear(h, &a.q), self.linear(h, &a.k), self.linear(h, &a.v));
        let gate = self.linear(h, &a.gate);
        // Each head's query and key normalized, then rotated by position.
        for (data, w, heads) in [(&mut q, &a.norm_q, a.heads), (&mut k, &a.norm_k, a.kv_heads)] {
            for (i, head) in data.chunks_exact_mut(hd).enumerate() {
                rms_in_place(head, w, self.eps);
                if let Some(r) = rope {
                    let row = i / heads;
                    rotate(head, &r.cos[row * hd..][..hd], &r.sin[row * hd..][..hd]);
                }
            }
        }
        let rows = h.len() / a.out.n_in;
        let group = a.heads / a.kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut att = vec![0f32; rows * qd];
        if seq == rows && crate::device::attention(&q, &k, &v, rows, a.heads, a.kv_heads, hd, scale, &mut att) {
            att.iter_mut().zip(&gate).for_each(|(a, g)| *a *= 1.0 / (1.0 + (-g).exp()));
            return self.linear(&att, &a.out);
        }
        self.pool.for_each_row(&mut att, qd, &|i, out| {
            let first = i / seq * seq;
            let mut scores = vec![0f32; seq];
            for head in 0..a.heads {
                let qh = &q[i * qd + head * hd..][..hd];
                let kvh = head / group;
                for (j, s) in scores.iter_mut().enumerate() {
                    *s = dot(qh, &k[(first + j) * kvd + kvh * hd..][..hd]) * scale;
                }
                softmax(&mut scores);
                let out = &mut out[head * hd..][..hd];
                for (j, &s) in scores.iter().enumerate() {
                    out.iter_mut().zip(&v[(first + j) * kvd + kvh * hd..][..hd]).for_each(|(o, &v)| *o += s * v);
                }
            }
        });
        att.iter_mut().zip(&gate).for_each(|(a, g)| *a *= 1.0 / (1.0 + (-g).exp()));
        self.linear(&att, &a.out)
    }

    /// Rotary angles: text rows at the origin, image patch `(r, c)` at
    /// `(0, r, c)`; each axis owns a slice of the head, adjacent pairs rotate
    /// together. Angles in f64, as the reference computes them.
    fn rope(&self, n_txt: usize, grid_h: usize, grid_w: usize) -> Rope {
        let hd = self.head_dim;
        let n = n_txt + grid_h * grid_w;
        let (mut cos, mut sin) = (vec![1f32; n * hd], vec![0f32; n * hd]);
        for i in n_txt..n {
            let p = i - n_txt;
            let pos = [0.0, (p / grid_w) as f64, (p % grid_w) as f64];
            let mut at = i * hd;
            for (axis, &dim) in self.axes.iter().enumerate() {
                for j in 0..dim / 2 {
                    let angle = pos[axis] / self.theta.powf((2 * j) as f64 / dim as f64);
                    let (c, s) = (angle.cos() as f32, angle.sin() as f32);
                    (cos[at + 2 * j], cos[at + 2 * j + 1], sin[at + 2 * j], sin[at + 2 * j + 1]) = (c, c, s, s);
                }
                at += dim;
            }
        }
        Rope { cos, sin }
    }

    /// `y = x * w^T + b` for every row of `x`, through the many-input kernel:
    /// each panel of weights is unpacked once for all rows.
    fn linear(&self, x: &[f32], l: &Linear) -> Vec<f32> {
        let mut y = vec![0f32; x.len() / l.n_in * l.n_out];
        let data = self.weights.data();
        if !crate::device::matmul(l.w.view(data), l.n_in, l.n_out, x, &mut y, true) {
            crate::gemm::matmul(&self.pool, x, l.n_in, l.n_out, &mut y, &|o0, rows, panel| l.w.pack(data, l.n_in, o0, rows, panel));
        }
        if let Some(b) = &l.b {
            y.chunks_exact_mut(l.n_out).for_each(|row| row.iter_mut().zip(b).for_each(|(v, b)| *v += b));
        }
        y
    }

    /// RMSNorm of every row; the stored weight is centred on zero, the
    /// multiplier is `1 + weight`.
    fn norm(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        let mut y = x.to_vec();
        y.chunks_exact_mut(w.len()).for_each(|row| rms_in_place(row, w, self.eps));
        y
    }
}

fn rms_in_place(x: &mut [f32], w: &[f32], eps: f32) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    x.iter_mut().zip(w).for_each(|(v, w)| *v *= inv * (1.0 + w));
}

/// Rotate adjacent pairs: `(a, b) -> (a cos - b sin, b cos + a sin)`.
fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    for j in (0..x.len()).step_by(2) {
        let (a, b) = (x[j], x[j + 1]);
        x[j] = a * cos[j] - b * sin[j];
        x[j + 1] = b * cos[j + 1] + a * sin[j + 1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-krea2")
    }

    fn worst(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max)
    }

    /// Tapped Qwen3-VL states against transformers, for a prompt laid out
    /// with padding in the middle; dino is given the real tokens only.
    #[test]
    fn krea_text_states_match_transformers() {
        let dir = fixture().join("text_encoder");
        let encoder = Model::load(&dir, Variant::F32).unwrap();
        let r = Weights::open(&dir.join("reference.safetensors")).unwrap();
        let shapes: std::collections::HashMap<_, _> = r.shapes().into_iter().collect();
        let ids: Vec<u32> = r.f32("ids", &shapes["ids"]).unwrap().iter().map(|v| *v as u32).collect();
        let taps: Vec<usize> = r.f32("taps", &shapes["taps"]).unwrap().iter().map(|v| *v as usize).collect();
        let prefix = r.f32("prefix", &[1]).unwrap()[0] as usize;
        let got = text_states(&encoder, &ids, &taps, prefix).unwrap();
        let w = worst(&got, &r.f32("states", &shapes["states"]).unwrap());
        assert!(w < 1e-4, "largest difference {w}");
    }

    #[test]
    fn krea_text_cache_reuses_states_and_invalidates_changed_weights() {
        let dir = std::env::temp_dir().join(format!("dino-krea-cache-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let encoder_dir = dir.join("text_encoder");
        let cache_dir = dir.join("cache");
        fs::create_dir_all(&encoder_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        for name in ["model_index.json", "text_encoder/config.json", "text_encoder/model.safetensors"] {
            fs::copy(fixture().join(name), dir.join(name)).unwrap();
        }
        let ids: Vec<u32> = (0..(SYSTEM_TOKENS + 5) as u32).collect();
        let mut cold = TextEncoder::new(&dir, Variant::F32);
        let (entry, bytes) = cold.cache_entry(&cache_dir, &ids).unwrap();
        let cache = Some((cache_dir.as_path(), bytes as u64));
        let (first, cached) = cold.states(&ids, Some((cache_dir.as_path(), 0))).unwrap();
        assert!(!cached && cold.model.is_some());
        assert!(!entry.exists(), "an entry larger than the budget must not be saved");
        assert_eq!(cold.states(&ids, cache).unwrap(), (first.clone(), false));
        drop(cold);

        let mut warm = TextEncoder::new(&dir, Variant::F32);
        assert_eq!(warm.states(&ids, cache).unwrap(), (first.clone(), true));
        assert!(warm.model.is_none(), "a cache hit must skip loading the encoder");
        fs::write(&entry, b"truncated").unwrap();
        assert_eq!(warm.states(&ids, cache).unwrap(), (first.clone(), false));
        assert!(warm.model.is_some(), "a damaged entry must be recomputed");
        drop(warm);

        let old = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000);
        File::options().write(true).open(&entry).unwrap().set_modified(old).unwrap();
        let weights = File::options().write(true).open(encoder_dir.join(Variant::F32.file())).unwrap();
        let changed = weights.metadata().unwrap().modified().unwrap() + std::time::Duration::from_secs(2);
        weights.set_modified(changed).unwrap();
        drop(weights);
        let mut refresh = TextEncoder::new(&dir, Variant::F32);
        assert_ne!(refresh.cache_entry(&cache_dir, &ids).unwrap().0, entry);
        assert_eq!(refresh.states(&ids, cache).unwrap(), (first, false));
        assert!(!entry.exists(), "the stale entry should be pruned at the size limit");

        let unchanged_config = refresh.cache_entry(&cache_dir, &ids).unwrap().0;
        let mut config = OpenOptions::new().append(true).open(encoder_dir.join("config.json")).unwrap();
        config.write_all(b"\n").unwrap();
        assert_ne!(refresh.cache_entry(&cache_dir, &ids).unwrap().0, unchanged_config);
        drop(config);
        drop(refresh);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Text states, two Euler steps, unpacking and decoding, against the
    /// same run with diffusers' scheduler and models.
    #[test]
    fn krea_pipeline_matches_diffusers() {
        let dir = fixture();
        let r = Weights::open(&dir.join("reference.safetensors")).unwrap();
        let shapes: std::collections::HashMap<_, _> = r.shapes().into_iter().collect();
        let steps = r.f32("steps", &[1]).unwrap()[0] as usize;
        let mu = r.f32("mu", &[1]).unwrap()[0] as f64;
        let s = sigmas(steps, mu);
        assert!(worst(&s, &r.f32("sigmas", &shapes["sigmas"]).unwrap()) < 1e-6, "{s:?}");

        let te = Weights::open(&dir.join("text_encoder/reference.safetensors")).unwrap();
        let text = te.f32("states", &te.shapes().into_iter().find(|(n, _)| n == "states").unwrap().1).unwrap();
        let model = Krea::load(&dir.join("transformer"), "diffusion_pytorch_model.safetensors").unwrap();
        let vae = Vae::load(&dir.join("vae")).unwrap();
        let (gh, gw) = (3, 4);
        let x = model.denoise(&text, &r.f32("noise", &shapes["noise"]).unwrap(), gh, gw, &s, &mut |_| {}).unwrap();
        let (picture, h, w) = vae.decode(&unpack(&x, vae.channels(), gh, gw), 2 * gh, 2 * gw).unwrap();
        let want = r.f32("image", &[3, h, w]).unwrap();
        let d = worst(&picture, &want);
        assert!(d < 1e-3, "largest difference {d}");
    }

    /// Against diffusers' own output for the tiny random model made by
    /// `tools/make_krea_reference.py`, padding token included in its input.
    #[test]
    fn krea_velocity_matches_diffusers() {
        let dir = fixture().join("transformer");
        let model = Krea::load(&dir, "diffusion_pytorch_model.safetensors").unwrap();
        let r = Weights::open(&dir.join("reference.safetensors")).unwrap();
        let grid = r.f32("grid", &[2]).unwrap();
        let (gh, gw) = (grid[0] as usize, grid[1] as usize);
        let n = r.shapes().into_iter().find(|(name, _)| name == "mask").unwrap().1[0];
        let mask = r.f32("mask", &[n]).unwrap();
        let text = r.f32("encoder_hidden_states", &[n, model.text_layers, model.text_dim]).unwrap();
        let per = model.text_layers * model.text_dim;
        let real: Vec<f32> = text.chunks_exact(per).zip(&mask).filter(|(_, m)| **m > 0.5).flat_map(|(t, _)| t.iter().copied()).collect();
        let latents = r.f32("hidden_states", &[gh * gw, model.in_channels]).unwrap();
        let time = r.f32("timestep", &[1]).unwrap()[0];
        let want = r.f32("velocity", &[gh * gw, model.in_channels]).unwrap();
        let conditioning = model.condition(&real, gh, gw).unwrap();
        let got = model.velocity(&latents, &conditioning, time).unwrap();
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-3, "largest difference {worst}; first got {:?} want {:?}", &got[..4], &want[..4]);
    }
}
