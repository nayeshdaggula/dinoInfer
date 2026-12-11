//! Speech to text with OpenAI's Whisper models (`model_type: "whisper"`).
//!
//! Two networks. The encoder turns 30 seconds of sound, as log-mel features,
//! into 1500 rows: two convolutions, then transformer layers in which every
//! position attends to every other. The decoder writes the text one token at
//! a time, attending to its own earlier tokens (cached) and to the encoder's
//! rows (their keys and values computed once per window).
//!
//! Unlike the text models here, Whisper normalizes with LayerNorm, adds
//! positions from stored tables and uses biases. Weight matrices are used in
//! whatever precision the weight file stores them; biases, norms, position
//! tables and the convolutions are always f32.

use crate::audio::{Mel, HOP};
use crate::model::{dot, Mat, Scratch, Variant};
use crate::pool::{fast_cores, Pool};
use crate::quant::Kernel;
use crate::sample::argmax;
use crate::vision::softmax;
use crate::weights::{Result, Weights};
use serde_json::Value;
use std::path::Path;

// ponytail: a guess, not measured. Waking the threads costs about as much as
// a few hundred thousand multiplications, so smaller jobs run on the calling
// thread. Upgrade: time both on the device, as `dino tune` does for text.
const WORTH_THREADS: usize = 1 << 18;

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

/// Attention with the norm applied before it.
struct Attention {
    norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
}

/// The feed-forward half of a layer, with its norm.
struct Mlp {
    norm: Norm,
    fc1: Linear,
    fc2: Linear,
}

pub struct Whisper {
    weights: Weights,
    pool: Pool,
    /// Arithmetic used with quantized matrices.
    pub kernel: Kernel,
    mel: Mel,
    hidden: usize,
    /// Mel bands per frame of sound.
    bands: usize,
    /// Rows the encoder produces per window; it takes twice as many frames.
    source: usize,
    /// Tokens the decoder has positions for.
    target: usize,
    vocab: usize,
    encoder_heads: usize,
    decoder_heads: usize,
    conv1: Linear,
    conv2: Linear,
    encoder_positions: Vec<f32>,
    encoder: Vec<(Attention, Mlp)>,
    encoder_norm: Norm,
    /// Token embedding, also the output projection.
    embed: Linear,
    decoder_positions: Vec<f32>,
    /// Attention to itself, attention to the encoder, feed-forward.
    decoder: Vec<(Attention, Attention, Mlp)>,
    decoder_norm: Norm,
    /// Tokens every transcription starts with: start, language, task, no timestamps.
    prefix: Vec<u32>,
    eos: u32,
    /// Tokens never chosen, and tokens not chosen as the first.
    suppress: Vec<usize>,
    begin_suppress: Vec<usize>,
    /// Longest token sequence per window, opening tokens included.
    max_length: usize,
}

/// The decoder's state while it writes the text of one window.
pub struct Decoding<'m> {
    model: &'m Whisper,
    /// Per layer: keys and values of the encoder's rows.
    cross: Vec<(Vec<f32>, Vec<f32>)>,
    /// Per layer: keys and values of the tokens read so far.
    own: Vec<(Vec<f32>, Vec<f32>)>,
    position: usize,
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

impl Whisper {
    /// The model in `dir`, from the weight file `variant` names, set up to
    /// transcribe `language` (a code like `en`; English when not given).
    pub fn load(dir: &Path, variant: Variant, language: Option<&str>) -> Result<Self> {
        let config = read_json(&dir.join("config.json"))?;
        if config["model_type"] != "whisper" {
            return Err(format!("config.json: model_type is {}, not \"whisper\"", config["model_type"]));
        }
        let num = |key: &str| -> Result<usize> {
            config[key].as_u64().map(|n| n as usize).filter(|n| *n > 0).ok_or_else(|| format!("config.json: missing {key}"))
        };
        let (hidden, bands, vocab) = (num("d_model")?, num("num_mel_bins")?, num("vocab_size")?);
        let (source, target) = (num("max_source_positions")?, num("max_target_positions")?);
        let (encoder_heads, decoder_heads) = (num("encoder_attention_heads")?, num("decoder_attention_heads")?);
        if hidden % encoder_heads != 0 || hidden % decoder_heads != 0 {
            return Err(format!("config.json: d_model {hidden} is not a multiple of the attention heads"));
        }
        if !config["activation_function"].is_null() && config["activation_function"] != "gelu" {
            return Err(format!("config.json: activation_function {} is not supported, only \"gelu\"", config["activation_function"]));
        }
        if config["scale_embedding"] == true {
            return Err("config.json: scale_embedding is not supported".into());
        }

        // How to start and steer the text: newer checkpoints keep this in a
        // file of its own, older ones in config.json.
        let generation = std::fs::read_to_string(dir.join("generation_config.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
        let setting = |key: &str| if generation[key].is_null() { &config[key] } else { &generation[key] };
        let token = |v: &Value, key: &str| -> Result<u32> {
            v.as_u64().filter(|&id| id < vocab as u64).map(|id| id as u32).ok_or_else(|| format!("generation_config.json: {key} is missing or not a token of this model"))
        };
        let tokens = |key: &str| -> Result<Vec<usize>> {
            setting(key).as_array().map_or(Ok(Vec::new()), |list| list.iter().map(|v| Ok(token(v, key)? as usize)).collect())
        };
        let mut prefix = vec![token(setting("decoder_start_token_id"), "decoder_start_token_id")?];
        if let Some(languages) = generation["lang_to_id"].as_object() {
            // A model of many languages is told which one, then to write
            // what was said in that language, then to leave out timestamps.
            let name = format!("<|{}|>", language.unwrap_or("en"));
            let id = languages.get(&name).ok_or_else(|| format!("generation_config.json: lang_to_id has no {name}; this model does not know that language"))?;
            prefix.push(token(id, "lang_to_id")?);
            prefix.push(token(&generation["task_to_id"]["transcribe"], "task_to_id.transcribe")?);
            prefix.push(token(&generation["no_timestamps_token_id"], "no_timestamps_token_id")?);
        } else if language.is_some() {
            return Err("generation_config.json: no lang_to_id, so this model's language cannot be chosen".into());
        } else if let Some(forced) = setting("forced_decoder_ids").as_array() {
            // Older form: [position, token] pairs; a pair without a token is skipped.
            for pair in forced.iter().filter(|pair| !pair[1].is_null()) {
                prefix.push(token(&pair[1], "forced_decoder_ids")?);
            }
        }
        let max_length = setting("max_length").as_u64().map_or(target, |n| (n as usize).min(target));
        if prefix.len() >= max_length {
            return Err(format!("generation_config.json: max_length {max_length} leaves no room after the {} opening tokens", prefix.len()));
        }

        let w = Weights::open(&dir.join(variant.file()))?;
        // Some files leave out the "model." most checkpoints start names with.
        let root = if w.has("model.encoder.conv1.weight") { "model." } else { "" };
        let linear = |name: &str, n_out: usize, n_in: usize, bias: bool| -> Result<Linear> {
            Ok(Linear {
                w: Mat::load(&w, &format!("{root}{name}.weight"), n_out, n_in)?,
                b: if bias { Some(w.f32(&format!("{root}{name}.bias"), &[n_out])?) } else { None },
                n_in,
                n_out,
            })
        };
        let norm = |name: &str| -> Result<Norm> {
            Ok(Norm { w: w.f32(&format!("{root}{name}.weight"), &[hidden])?, b: w.f32(&format!("{root}{name}.bias"), &[hidden])? })
        };
        let attention = |name: &str| -> Result<Attention> {
            Ok(Attention {
                norm: norm(&format!("{name}_layer_norm"))?,
                q: linear(&format!("{name}.q_proj"), hidden, hidden, true)?,
                // Keys have no bias: one added to every key would change no choice.
                k: linear(&format!("{name}.k_proj"), hidden, hidden, false)?,
                v: linear(&format!("{name}.v_proj"), hidden, hidden, true)?,
                o: linear(&format!("{name}.out_proj"), hidden, hidden, true)?,
            })
        };
        let mlp = |p: &str, inner: usize| -> Result<Mlp> {
            Ok(Mlp { norm: norm(&format!("{p}final_layer_norm"))?, fc1: linear(&format!("{p}fc1"), inner, hidden, true)?, fc2: linear(&format!("{p}fc2"), hidden, inner, true)? })
        };
        // A convolution over three neighbouring frames is one matrix applied
        // to those frames laid end to end. Stored `[out, in, 3]`; turned to
        // `[out, 3, in]` so a row matches that layout. Three-dimensional, so
        // the quantizer leaves it in f32.
        let conv = |name: &str, n_in: usize| -> Result<Linear> {
            let stored = w.f32(&format!("{root}{name}.weight"), &[hidden, n_in, 3])?;
            let mut rows = vec![0f32; stored.len()];
            for (i, v) in stored.iter().enumerate() {
                let (o, c, k) = (i / (n_in * 3), i / 3 % n_in, i % 3);
                rows[(o * 3 + k) * n_in + c] = *v;
            }
            Ok(Linear { w: Mat::F32(rows), b: Some(w.f32(&format!("{root}{name}.bias"), &[hidden])?), n_in: 3 * n_in, n_out: hidden })
        };
        let (encoder_inner, decoder_inner) = (num("encoder_ffn_dim")?, num("decoder_ffn_dim")?);
        let encoder = (0..num("encoder_layers")?)
            .map(|i| {
                let p = format!("encoder.layers.{i}.");
                Ok((attention(&format!("{p}self_attn"))?, mlp(&p, encoder_inner)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let decoder = (0..num("decoder_layers")?)
            .map(|i| {
                let p = format!("decoder.layers.{i}.");
                Ok((attention(&format!("{p}self_attn"))?, attention(&format!("{p}encoder_attn"))?, mlp(&p, decoder_inner)?))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            pool: Pool::new(fast_cores()),
            kernel: Kernel::Fast,
            mel: Mel::new(bands),
            hidden,
            bands,
            source,
            target,
            vocab,
            encoder_heads,
            decoder_heads,
            conv1: conv("encoder.conv1", bands)?,
            conv2: conv("encoder.conv2", hidden)?,
            // `dino quantize` keeps the position tables in f32; see `quantize_file`.
            encoder_positions: w.f32(&format!("{root}encoder.embed_positions.weight"), &[source, hidden])?,
            encoder,
            encoder_norm: norm("encoder.layer_norm")?,
            embed: linear("decoder.embed_tokens", vocab, hidden, false)?,
            decoder_positions: w.f32(&format!("{root}decoder.embed_positions.weight"), &[target, hidden])?,
            decoder,
            decoder_norm: norm("decoder.layer_norm")?,
            prefix,
            eos: token(setting("eos_token_id"), "eos_token_id")?,
            suppress: tokens("suppress_tokens")?,
            begin_suppress: tokens("begin_suppress_tokens")?,
            max_length,
            weights: w,
        })
    }

    /// Frames of sound in one window.
    fn frames(&self) -> usize {
        2 * self.source
    }

    /// Call `f(row_index, row)` for every `width`-wide row of `y`, on all
    /// threads when `work` multiplications make that worth it.
    fn rows(&self, y: &mut [f32], width: usize, work: usize, f: &(dyn Fn(usize, &mut [f32]) + Sync)) {
        if work < WORTH_THREADS {
            y.chunks_mut(width).enumerate().for_each(|(r, row)| f(r, row));
        } else {
            self.pool.for_each_row(y, width, f);
        }
    }

    /// `y = x * w^T + b` for every row of `x`.
    ///
    // ponytail: one row at a time through `Mat::times`, as the vision
    // encoder does. The encoder here is most of the time for a real model;
    // the batched products of `Model::matmul` (or the system's matrix
    // library on Apple devices) would be the upgrade.
    fn linear(&self, x: &[f32], l: &Linear) -> Vec<f32> {
        let rows = x.len() / l.n_in;
        let mut y = vec![0f32; rows * l.n_out];
        let data = self.weights.data();
        let bias = |o: usize| l.b.as_ref().map_or(0.0, |b| b[o]);
        let work = y.len() * l.n_in;
        if rows == 1 {
            // One row, a decoding step: threads share its outputs instead.
            let mut scratch = Scratch::default();
            let product = l.w.times(data, x, self.kernel, &mut scratch);
            let share = l.n_out.div_ceil(self.pool.threads());
            self.rows(&mut y, share, work, &|r, out| {
                for (i, out) in out.iter_mut().enumerate() {
                    *out = product(r * share + i) + bias(r * share + i);
                }
            });
        } else {
            self.rows(&mut y, l.n_out, work, &|r, out| {
                let mut scratch = Scratch::default();
                let product = l.w.times(data, &x[r * l.n_in..][..l.n_in], self.kernel, &mut scratch);
                for (o, out) in out.iter_mut().enumerate() {
                    *out = product(o) + bias(o);
                }
            });
        }
        y
    }

    /// LayerNorm: each row to mean 0 and spread 1, then a scale and a shift.
    fn norm(&self, x: &[f32], n: &Norm) -> Vec<f32> {
        let d = self.hidden;
        let mut y = Vec::with_capacity(x.len());
        for row in x.chunks_exact(d) {
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + 1e-5).sqrt();
            y.extend(row.iter().zip(&n.w).zip(&n.b).map(|((v, w), b)| (v - mean) * inv * w + b));
        }
        y
    }

    /// What attention adds for each row of `q`: its mix of the rows of `v`,
    /// chosen by how well it matches the rows of `k`, head by head, then
    /// through the output matrix. No mask: a caller hides rows by not
    /// passing them.
    fn attend(&self, a: &Attention, heads: usize, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
        let d = self.hidden;
        let (hd, n) = (d / heads, k.len() / d);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut mixed = vec![0f32; q.len()];
        self.rows(&mut mixed, d, q.len() * n, &|i, out| {
            let mut scores = vec![0f32; n];
            for head in 0..heads {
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
        self.linear(&mixed, &a.o)
    }

    /// `x += fc2(gelu(fc1(norm(x))))`.
    fn feed_forward(&self, x: &mut [f32], m: &Mlp) {
        let mut h = self.linear(&self.norm(x, &m.norm), &m.fc1);
        h.iter_mut().for_each(|v| *v = gelu(*v));
        add(x, &self.linear(&h, &m.fc2));
    }

    /// A convolution of width 3 over rows of `x`, with a row of zeros
    /// imagined before the first and after the last, then GELU.
    fn conv(&self, x: &[f32], stride: usize, l: &Linear) -> Vec<f32> {
        let width = l.n_in / 3;
        let n = x.len() / width;
        let mut windows = vec![0f32; n.div_ceil(stride) * l.n_in];
        for (t, window) in windows.chunks_exact_mut(l.n_in).enumerate() {
            for k in 0..3 {
                // Output `t` sees input rows `t * stride - 1 ..= t * stride + 1`.
                if let Some(row) = (t * stride + k).checked_sub(1).and_then(|i| x.get(i * width..(i + 1) * width)) {
                    window[k * width..][..width].copy_from_slice(row);
                }
            }
        }
        let mut y = self.linear(&windows, l);
        y.iter_mut().for_each(|v| *v = gelu(*v));
        y
    }

    /// Encode one window of sound given as features, frame after frame:
    /// `[2 * max_source_positions, num_mel_bins]` in, `[max_source_positions,
    /// d_model]` out.
    pub fn encode(&self, features: &[f32]) -> Result<Vec<f32>> {
        if features.len() != self.frames() * self.bands {
            return Err(format!("sound features must be {} x {} values, got {}", self.frames(), self.bands, features.len()));
        }
        let mut x = self.conv(&self.conv(features, 1, &self.conv1), 2, &self.conv2);
        add(&mut x, &self.encoder_positions);
        for (attention, mlp) in &self.encoder {
            let h = self.norm(&x, &attention.norm);
            let (q, k, v) = (self.linear(&h, &attention.q), self.linear(&h, &attention.k), self.linear(&h, &attention.v));
            add(&mut x, &self.attend(attention, self.encoder_heads, &q, &k, &v));
            self.feed_forward(&mut x, mlp);
        }
        Ok(self.norm(&x, &self.encoder_norm))
    }

    /// Start writing the text for one window, given the encoder's rows.
    pub fn decoding(&self, encoded: &[f32]) -> Decoding<'_> {
        // The encoder's rows do not change while the text is written, so
        // their keys and values are computed here, once.
        let cross = self.decoder.iter().map(|(_, a, _)| (self.linear(encoded, &a.k), self.linear(encoded, &a.v))).collect();
        Decoding { model: self, cross, own: vec![Default::default(); self.decoder.len()], position: 0 }
    }

    /// Token ids of what is said in `samples` (one channel, 16 kHz), without
    /// the opening and end tokens. Always the likeliest next token.
    pub fn transcribe(&self, samples: &[f32]) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        // ponytail: sound longer than one window is cut into windows that are
        // transcribed separately and joined. A word across a cut can be lost
        // or doubled, and each window starts with no memory of the last.
        // Upgrade: predict timestamps and start the next window at the last
        // one, as the reference long-form transcription does.
        for window in samples.chunks(self.frames() * HOP) {
            let encoded = self.encode(&self.mel.features(window, self.frames()))?;
            let mut decoding = self.decoding(&encoded);
            let mut logits = Vec::new();
            for &id in &self.prefix {
                logits = decoding.step(id)?;
            }
            for n in self.prefix.len()..self.max_length {
                let first: &[usize] = if n == self.prefix.len() { &self.begin_suppress } else { &[] };
                self.suppress.iter().chain(first).for_each(|&t| logits[t] = f32::NEG_INFINITY);
                let next = argmax(&logits) as u32;
                if next == self.eos {
                    break;
                }
                ids.push(next);
                if n + 1 < self.max_length {
                    logits = decoding.step(next)?;
                }
            }
        }
        Ok(ids)
    }
}

impl Decoding<'_> {
    /// Read one more token; returns the scores for the token after it.
    pub fn step(&mut self, id: u32) -> Result<Vec<f32>> {
        let m = self.model;
        let d = m.hidden;
        if self.position >= m.target {
            return Err(format!("the decoder has room for {} tokens only", m.target));
        }
        if id as usize >= m.vocab {
            return Err(format!("token id {id} is outside the vocabulary of {}", m.vocab));
        }
        let mut x = vec![0f32; d];
        m.embed.w.row_f32(m.weights.data(), id as usize, &mut x);
        add(&mut x, &m.decoder_positions[self.position * d..][..d]);
        self.position += 1;

        for (((own, cross, mlp), (keys, values)), (cross_keys, cross_values)) in m.decoder.iter().zip(&mut self.own).zip(&self.cross) {
            // Earlier tokens never see later ones, so their keys and values
            // are kept as they were and this token's are added.
            let h = m.norm(&x, &own.norm);
            keys.extend(m.linear(&h, &own.k));
            values.extend(m.linear(&h, &own.v));
            add(&mut x, &m.attend(own, m.decoder_heads, &m.linear(&h, &own.q), keys, values));

            let h = m.norm(&x, &cross.norm);
            add(&mut x, &m.attend(cross, m.decoder_heads, &m.linear(&h, &cross.q), cross_keys, cross_values));
            m.feed_forward(&mut x, mlp);
        }
        Ok(m.linear(&m.norm(&x, &m.decoder_norm), &m.embed))
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

/// GELU in its exact form, `x * P(a standard normal value < x)`, as Whisper
/// is trained with; the vision encoder's tanh form differs in the third digit.
fn gelu(x: f32) -> f32 {
    // The standard library has no error function. This fit of its
    // complement (Numerical Recipes, `erfcc`) is within 1.2e-7 of the true
    // value everywhere, relative, which is as fine as an f32 can show.
    let z = (x as f64).abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = [0.17087277, -0.82215223, 1.48851587, -1.13520398, 0.27886807, -0.18628806, 0.09678418, 0.37409196, 1.00002368, -1.26551223];
    let tail = t * (poly.iter().fold(0.0, |acc, c| acc * t + c) - z * z).exp();
    // `tail` is erfc(|x| / sqrt 2), twice the chance of a value beyond |x|.
    (x as f64 * 0.5 * if x < 0.0 { tail } else { 2.0 - tail }) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{self, Bits};
    use std::path::PathBuf;

    /// Tiny random Whisper with reference numbers from Hugging Face
    /// transformers, made by tools/make_tiny_models.py.
    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-whisper")
    }

    fn reference(name: &str) -> Vec<f32> {
        let bytes = std::fs::read(fixture().join("reference").join(name)).unwrap();
        bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }

    fn reference_tokens(key: &str) -> Vec<u32> {
        let tokens = read_json(&fixture().join("reference/tokens.json")).unwrap();
        tokens[key].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    /// The reference features, stored band after band, as frame after frame.
    fn reference_features(bands: usize) -> Vec<f32> {
        let stored = reference("mel.bin");
        let frames = stored.len() / bands;
        (0..stored.len()).map(|i| stored[i % bands * frames + i / bands]).collect()
    }

    /// Logits after each token of `ids`, read one at a time.
    fn step_logits(model: &Whisper, encoded: &[f32], ids: &[u32]) -> Vec<f32> {
        let mut decoding = model.decoding(encoded);
        ids.iter().flat_map(|&id| decoding.step(id).unwrap()).collect()
    }

    /// A copy of the fixture's model in a temporary folder, with `edit`
    /// applied to its config.
    fn fixture_copy(label: &str, edit: impl FnOnce(&mut Value)) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dino-test-{}-whisper-{label}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for file in ["model.safetensors", "generation_config.json"] {
            std::fs::copy(fixture().join(file), dir.join(file)).unwrap();
        }
        let mut config = read_json(&fixture().join("config.json")).unwrap();
        edit(&mut config);
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        dir
    }

    #[test]
    fn exact_gelu_matches_known_values() {
        for (x, want) in [(0.0f32, 0.0f32), (0.5, 0.345_731_23), (1.0, 0.841_344_75), (-1.0, -0.158_655_25), (3.0, 2.995_950_3), (-3.0, -0.004_049_694), (-9.0, 0.0), (9.0, 9.0)] {
            assert!((gelu(x) - want).abs() < 2e-7, "gelu({x}) = {}, expected {want}", gelu(x));
        }
    }

    #[test]
    fn sound_features_match_hugging_face() {
        let samples = crate::audio::read_wav(&fixture().join("tones.wav")).unwrap();
        let start = std::time::Instant::now();
        let got = Mel::new(80).features(&samples, 3000);
        let seconds = start.elapsed().as_secs_f32();
        let diff = max_diff(&got, &reference_features(80));
        eprintln!("whisper features: max difference {diff:.2e}, {seconds:.3}s for one window with {:.1}s of sound", samples.len() as f32 / 16000.0);
        // The reference is computed in single precision and is itself 1.1e-5
        // from the same sum in double precision (printed by the fixture tool).
        assert!(diff < 3e-5, "features differ from the reference by {diff}");

        // A full window of sound, so that no frame is skipped as silence:
        // the direct transform must still be quick.
        let noise: Vec<f32> = (0..480_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 8) as f32 / (1 << 24) as f32 - 0.5).collect();
        let start = std::time::Instant::now();
        let full = Mel::new(80).features(&noise, 3000);
        eprintln!("whisper features: {:.3}s for a full 30s window", start.elapsed().as_secs_f32());
        assert!(full.len() == 240_000 && full.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn encoder_and_decoder_match_hugging_face() {
        let model = Whisper::load(&fixture(), Variant::F32, None).unwrap();
        assert_eq!(model.prefix, reference_tokens("fixed")[..4], "opening tokens: start, <|en|>, transcribe, no timestamps");

        let start = std::time::Instant::now();
        let encoded = model.encode(&reference_features(model.bands)).unwrap();
        let encode_seconds = start.elapsed().as_secs_f32();
        let encoder_diff = max_diff(&encoded, &reference("encoder.bin"));
        assert!(encoder_diff < 2e-4, "encoder output differs from the reference by {encoder_diff}");

        // The reference ran the whole sequence at once under a mask; here
        // each token is read alone against the cache, so this also shows
        // the cache gives what a full run gives.
        let ids = reference_tokens("fixed");
        let start = std::time::Instant::now();
        let got = step_logits(&model, &encoded, &ids);
        let decode_seconds = start.elapsed().as_secs_f32();
        let want = reference("logits.bin");
        let diff = max_diff(&got, &want);
        eprintln!("whisper: encoder max difference {encoder_diff:.2e} in {encode_seconds:.3}s, decoder logits max difference {diff:.2e}, {} tokens in {decode_seconds:.4}s", ids.len());
        assert!(diff < 1e-4, "decoder logits differ from the reference by {diff}");
        for (position, (got, want)) in got.chunks(model.vocab).zip(want.chunks(model.vocab)).enumerate() {
            assert_eq!(argmax(got), argmax(want), "top token at position {position}");
        }

        // The decoder refuses what it has no row for instead of reading past a table.
        let mut decoding = model.decoding(&encoded);
        assert!(decoding.step(model.vocab as u32).is_err());
        for _ in 0..model.target {
            decoding.step(1).unwrap();
        }
        assert!(decoding.step(1).is_err());
        assert!(model.encode(&[0.0; 80]).is_err());
    }

    #[test]
    fn transcription_gives_the_tokens_hugging_face_gives() {
        let model = Whisper::load(&fixture(), Variant::F32, None).unwrap();
        let samples = crate::audio::read_wav(&fixture().join("tones.wav")).unwrap();
        // The reference list holds the opening tokens and the end token too.
        let want = reference_tokens("greedy");
        let want = &want[4..want.len() - 1];
        let first = model.transcribe(&samples).unwrap();
        assert_eq!(first, want);

        // Sound longer than a window: each window on its own, joined.
        let window = model.frames() * HOP;
        let mut long = samples.clone();
        long.resize(window, 0.0);
        long.extend(samples.iter().map(|v| v * 0.5));
        let second = model.transcribe(&long[window..]).unwrap();
        assert_eq!(model.transcribe(&long).unwrap(), [first, second].concat());
        assert!(model.transcribe(&[]).unwrap().is_empty());

        // Another language changes the opening tokens; an unknown one is refused.
        assert_eq!(Whisper::load(&fixture(), Variant::F32, Some("de")).unwrap().prefix[1], 122);
        assert!(Whisper::load(&fixture(), Variant::F32, Some("xx")).err().unwrap().contains("lang_to_id"));
    }

    #[test]
    fn unsupported_settings_are_refused_by_name() {
        let cases: [(&str, &str, Value); 5] = [
            ("activation", "activation_function", "relu".into()),
            ("scale", "scale_embedding", true.into()),
            ("type", "model_type", "speech_to_text".into()),
            ("heads", "encoder_attention_heads", 5.into()),
            ("mel", "num_mel_bins", Value::Null),
        ];
        for (label, key, value) in cases {
            let dir = fixture_copy(label, |config| config[key] = value);
            let error = Whisper::load(&dir, Variant::F32, None).err().unwrap_or_else(|| panic!("{key} was accepted"));
            assert!(error.contains(if key == "encoder_attention_heads" { "d_model" } else { key }), "{key}: {error}");
        }
        // More mel bands than the weights were made for: the tensor's shape says so.
        let dir = fixture_copy("bands", |config| config["num_mel_bins"] = 128.into());
        assert!(Whisper::load(&dir, Variant::F32, None).err().unwrap().contains("conv1"));
    }

    #[test]
    fn quantized_whisper_computes_its_stored_values() {
        let dir = fixture_copy("quant", |_| {});
        let original = Weights::open(&dir.join("model.safetensors")).unwrap();
        let features = reference_features(80);
        let ids = reference_tokens("fixed");
        let run = |model: &Whisper| {
            let encoded = model.encode(&features).unwrap();
            let logits = step_logits(model, &encoded, &ids);
            (encoded, logits)
        };
        let full = run(&Whisper::load(&dir, Variant::F32, None).unwrap());
        for bits in [Bits::Q8, Bits::Q4] {
            let variant = Variant::Q(bits);
            crate::quantize_quiet(&dir, variant, &[]).unwrap();
            let file = Weights::open(&dir.join(variant.file())).unwrap();
            assert!(file.has("model.encoder.layers.0.fc1.weight.q") && file.has("model.decoder.embed_tokens.weight.q"));
            // Position tables, convolutions and biases stay as they were.
            for name in ["model.encoder.embed_positions.weight", "model.decoder.embed_positions.weight", "model.encoder.conv2.weight", "model.encoder.conv1.bias"] {
                assert_eq!(file.dtype(name), Some(crate::weights::Dtype::F32), "{name}");
            }

            // A full-precision copy holding exactly what the quantizer stored.
            let stored: Vec<_> = original
                .shapes()
                .into_iter()
                .map(|(name, shape)| {
                    let mut w = original.f32(&name, &shape).unwrap();
                    if file.has(&format!("{name}.q")) {
                        let (q, s) = quant::quantize(&w.clone(), bits, None);
                        quant::dequantize_row(&q, &s, bits, &mut w);
                    }
                    (name, shape, w)
                })
                .collect();
            let stored_dir = dir.join(format!("stored-{bits:?}"));
            std::fs::create_dir_all(&stored_dir).unwrap();
            for file in ["config.json", "generation_config.json"] {
                std::fs::copy(dir.join(file), stored_dir.join(file)).unwrap();
            }
            crate::weights::write_f32(&stored_dir.join("model.safetensors"), &stored).unwrap();

            let mut quantized = Whisper::load(&dir, variant, None).unwrap();
            quantized.kernel = Kernel::Exact;
            let (exact, plain) = (run(&quantized), run(&Whisper::load(&stored_dir, Variant::F32, None).unwrap()));
            let same = max_diff(&exact.0, &plain.0).max(max_diff(&exact.1, &plain.1));
            assert!(same < 1e-4, "{bits:?}: quantized model differs from f32 on the same values by {same}");

            quantized.kernel = Kernel::Fast;
            let fast = run(&quantized);
            let rounding = max_diff(&fast.0, &exact.0).max(max_diff(&fast.1, &exact.1));
            assert!(rounding < 0.05, "{bits:?}: fast kernels should stay close to exact, differ by {rounding}");
            let drift = (max_diff(&exact.0, &full.0), max_diff(&exact.1, &full.1));
            eprintln!("whisper {bits:?}: stored values {same:.2e}, fast kernel {rounding:.2e}, against f32: encoder {:.3}, logits {:.3}", drift.0, drift.1);
            if bits == Bits::Q8 {
                assert!(drift.0 < 0.2 && drift.1 < 0.15, "8-bit weights should stay close to f32: {drift:?}");
            }
        }
    }

    #[test]
    fn command_prints_text_or_token_ids() {
        // No tokenizer in the fixture: the command prints token ids.
        let wav = fixture().join("tones.wav");
        assert!(crate::transcribe(&fixture(), &wav, Variant::F32, true, None).unwrap());
        // With one, it prints text.
        let dir = fixture_copy("command", |_| {});
        crate::synth::write_tokenizer(&dir, 128).unwrap();
        assert!(crate::transcribe(&dir, &wav, Variant::F32, false, Some("de")).unwrap());
        assert!(crate::transcribe(&dir, &dir.join("missing.wav"), Variant::F32, true, None).is_err());
    }
}
