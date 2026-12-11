//! The engine as a library: load a model once, then ask it for text.
//!
//! This is what an app links against. The command-line program is a
//! separate front end over the same modules.

use crate::chat::{Message, Template};
use crate::json::Json;
use crate::model::{Model, Session, Variant};
use crate::sample::Sampler;
use crate::vision::{ImageRows, Vision};
use crate::weights::Result;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

/// How to produce one piece of text.
#[derive(Clone)]
pub struct Options {
    /// Most tokens to generate.
    pub max_tokens: usize,
    /// 0 always picks the most likely token.
    pub temperature: f32,
    pub top_p: f32,
    /// Consider only this many of the most likely tokens; 0 means all.
    pub top_k: usize,
    /// Above 1, recently used tokens are made less likely. 1 changes nothing.
    pub repeat_penalty: f32,
    pub seed: u64,
    /// Only allow text that is a valid JSON object or array, and stop when
    /// it is complete. The model chooses the content; the form is guaranteed.
    pub json: bool,
    /// Functions the model may ask to have called, as apps send them: a list
    /// of `{"type": "function", "function": {name, description, parameters}}`.
    /// Only `chat` uses it, and only with a template that describes tools.
    pub tools: Option<serde_json::Value>,
}

impl Default for Options {
    fn default() -> Self {
        Self { max_tokens: 256, temperature: 0.0, top_p: 0.95, top_k: 0, repeat_penalty: 1.0, seed: 1, json: false, tools: None }
    }
}

/// Most bytes kept in a cache folder unless set otherwise.
const CACHE_LIMIT: u64 = 1 << 30;

/// Whether a file name is one this engine writes into its cache folder:
/// sixteen hex digits followed by a supported cache extension.
fn is_cache_file(path: &Path) -> bool {
    let hex = path.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()));
    hex && matches!(path.extension().and_then(|e| e.to_str()), Some("kv" | "img" | "krea"))
}

/// Delete the least recently used cache files until the folder holds at most
/// `limit` bytes of them. The newest file always stays. Only files this
/// engine wrote are counted or removed.
pub(crate) fn prune_cache(dir: &Path, limit: u64) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| is_cache_file(p))
        .filter_map(|p| std::fs::metadata(&p).ok().and_then(|m| Some((m.modified().ok()?, m.len(), p))))
        .collect();
    files.sort();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    for (_, size, path) in files.iter().take(files.len().saturating_sub(1)) {
        if total <= limit {
            break;
        }
        if std::fs::remove_file(path).is_ok() {
            total -= size;
        }
    }
}

/// Record that a cache file was just used, so it is the last to be deleted.
pub(crate) fn touch(path: &Path) {
    if let Ok(file) = std::fs::File::options().write(true).open(path) {
        let _ = file.set_modified(std::time::SystemTime::now());
    }
}

/// How many of the latest tokens the repetition penalty looks at.
const REPEAT_WINDOW: usize = 64;

/// Hash of every prefix of `ids`: entry `i` covers `ids[..=i]`. FNV-1a, 64-bit.
/// `seed` ties the hashes to one weight file and set of pictures.
pub(crate) fn prefix_hashes(seed: u64, ids: &[u32]) -> Vec<u64> {
    let mut h = seed;
    ids.iter()
        .map(|id| {
            for b in id.to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
            }
            h
        })
        .collect()
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3))
}

/// Token ids that end a reply, from settings that hold one id or a list.
fn end_tokens(settings: &[&serde_json::Value]) -> Vec<u32> {
    let mut ids: Vec<u32> = settings
        .iter()
        .flat_map(|v| v.as_array().map_or_else(|| vec![*v], |list| list.iter().collect()))
        .filter_map(|v| v.as_u64().and_then(|id| u32::try_from(id).ok()))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// What one call produced, and what it cost.
#[derive(Default)]
pub struct Reply {
    pub text: String,
    /// Tokens in the prompt, and how many of them were already in the cache.
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub generated_tokens: usize,
    /// Oldest messages left out because the conversation outgrew the context.
    pub dropped_messages: usize,
    /// In JSON mode: generation had to stop before the document was
    /// finished, and the engine completed it with the shortest valid ending.
    pub closed_early: bool,
    pub prompt_seconds: f32,
    pub generate_seconds: f32,
}

pub struct Engine {
    tok: Tokenizer,
    template: Option<Template>,
    /// The picture half of the model, when it has one.
    vision: Option<Vision>,
    /// Encoded pictures of the current conversation.
    pictures: Option<ImageRows>,
    picture_count: usize,
    /// Identifies the attached pictures, so saved work is not mixed up.
    picture_id: u64,
    /// Identifies the weight file.
    model_id: u64,
    /// Where finished work is kept between runs. See `set_cache_dir`.
    cache_dir: Option<PathBuf>,
    cache_limit: u64,
    /// The text each token adds, for JSON mode. Built on first use.
    pieces: Vec<String>,
    /// Sampling settings for callers that give only a length and temperature.
    pub defaults: Options,
    /// The cache and working memory. Borrows the model below, so it is
    /// dropped first; see `Drop`.
    session: Option<Session<'static>>,
    /// Owned by this engine; boxed so its address never changes.
    model: *mut Model,
    /// Token ids the session has been fed, in order.
    fed: Vec<u32>,
    /// Token ids that end a reply.
    stop: Vec<u32>,
    context: usize,
}

// SAFETY: the raw pointer is this engine's own heap allocation; nothing else
// holds it, so moving the engine to another thread moves sole ownership.
unsafe impl Send for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        // The session borrows the model, so it goes first.
        self.session = None;
        // SAFETY: `model` came from `Box::into_raw` in `load` and is freed only here.
        unsafe { drop(Box::from_raw(self.model)) };
    }
}

impl Engine {
    /// Load the model in `dir`. `weights` is f32, q8, q4 or mix; `context` is
    /// the most tokens a conversation may hold; `small_cache` keeps the
    /// conversation's memory at 8 bits.
    pub fn load(dir: &Path, weights: &str, context: usize, small_cache: bool) -> Result<Self> {
        if context == 0 {
            return Err("context must be at least one token".into());
        }
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer: {e}"))?;
        let template = Template::load(dir)?;
        let variant = Variant::parse(weights)?;
        let model = Model::load(dir, variant)?;
        let file = dir.join(variant.file());
        let model_id = fnv(format!("{}:{}", file.display(), std::fs::metadata(&file).map_or(0, |m| m.len())).as_bytes());
        let vision = Vision::load(dir, variant)?;
        model.set_fast(true);
        model.set_small_cache(small_cache);
        // A model can name its end tokens in three places, and several
        // models end a chat turn with a token only the last one lists.
        let generation: serde_json::Value = std::fs::read_to_string(dir.join("generation_config.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        let mut stop = end_tokens(&[&model.cfg.eos_token_id, &generation["eos_token_id"]]);
        stop.extend(template.as_ref().and_then(|t| tok.token_to_id(t.eos())));
        let model = Box::into_raw(Box::new(model));
        // SAFETY: the box lives until `drop`, which destroys the session
        // first, so this reference never outlives the model.
        let session = Session::new(unsafe { &*model }, context);
        Ok(Self {
            tok,
            template,
            vision,
            pictures: None,
            picture_count: 0,
            picture_id: 0,
            model_id,
            cache_dir: None,
            cache_limit: CACHE_LIMIT,
            pieces: Vec::new(),
            defaults: Options::default(),
            session: Some(session),
            model,
            fed: Vec::new(),
            stop,
            context,
        })
    }

    /// Most bytes to keep in the cache folder. Default 1 GiB.
    pub fn set_cache_limit(&mut self, bytes: u64) {
        self.cache_limit = bytes;
    }

    /// The text each token adds to what came before, by token id. Tokens that
    /// add nothing readable (special tokens, halves of a character) are empty.
    fn token_pieces(&self) -> Result<Vec<String>> {
        // A token's text can depend on its neighbour (a leading space may be
        // dropped at the very start), so each is decoded after an anchor.
        let decode = |ids: &[u32]| self.tok.decode(ids, true).map_err(|e| format!("tokenizer: {e}"));
        let anchor = *self.tok.encode("a", false).map_err(|e| format!("tokenizer: {e}"))?.get_ids().first().ok_or("tokenizer gave no token for a letter")?;
        let base = decode(&[anchor])?;
        (0..self.model().cfg.vocab_size as u32)
            .map(|id| {
                let text = decode(&[anchor, id])?;
                let piece = text.strip_prefix(base.as_str()).unwrap_or("");
                Ok(if piece.contains('\u{FFFD}') { String::new() } else { piece.to_string() })
            })
            .collect()
    }

    /// The model, for settings this type does not wrap.
    pub(crate) fn model(&self) -> &Model {
        // SAFETY: see `load`.
        unsafe { &*self.model }
    }

    /// Keep finished work in `dir` between runs: the state after each prompt,
    /// so a later run that starts with the same tokens skips them, and the
    /// encoding of each picture, so a picture seen before is not encoded
    /// again. `None` turns this off. The folder is kept under a size limit
    /// (see `set_cache_limit`) by deleting the least recently used files.
    ///
    /// ponytail: files are named by a 64-bit hash of what they hold the
    /// result for; a collision would load the wrong state. Store the tokens
    /// in the file if that ever matters.
    pub fn set_cache_dir(&mut self, dir: Option<&Path>) -> Result<()> {
        if let Some(dir) = dir {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        self.cache_dir = dir.map(Path::to_path_buf);
        Ok(())
    }

    /// Use the exact kernels instead of the fast ones. For comparisons.
    pub fn set_fast_kernels(&self, fast: bool) {
        // SAFETY: see `load`.
        unsafe { &*self.model }.set_fast(fast);
    }

    /// How many prompt tokens go through a layer together; 1 reads one at a time.
    pub fn set_prompt_chunk(&self, tokens: usize) {
        // SAFETY: see `load`.
        unsafe { &*self.model }.set_prompt_chunk(tokens);
    }

    /// Whether the model can take pictures.
    pub fn takes_pictures(&self) -> bool {
        self.vision.is_some()
    }

    /// Read and encode pictures (png or jpeg) for the conversation. They
    /// belong to the first user message of every later `chat` call, in the
    /// order given, until replaced. An empty list removes them. Returns the
    /// number of tokens the pictures take.
    pub fn attach_pictures(&mut self, paths: &[&Path]) -> Result<usize> {
        if paths.is_empty() {
            (self.pictures, self.picture_count, self.picture_id) = (None, 0, 0);
            return Ok(0);
        }
        let vision = self.vision.as_ref().ok_or("this model cannot take pictures")?;
        let width = self.model().cfg.hidden_size;
        let (mut rows, mut id) = (Vec::new(), self.model_id);
        for path in paths {
            // A picture is known by its bytes, not its name.
            let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let key = fnv(&bytes) ^ self.model_id;
            id = (id ^ key).wrapping_mul(0x0000_0100_0000_01B3);
            let saved = self.cache_dir.as_ref().map(|d| d.join(format!("{key:016x}.img")));
            let wanted = vision.tokens_per_image() * width * 4;
            match saved.as_ref().and_then(|p| std::fs::read(p).ok()).filter(|b| b.len() == wanted) {
                Some(b) => {
                    saved.as_deref().map(touch);
                    rows.extend(b.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])));
                }
                None => {
                    let tokens = vision.encode(&vision.load_pixels(path)?)?.tokens;
                    if let Some(p) = &saved {
                        let bytes: Vec<u8> = tokens.iter().flat_map(|v| v.to_le_bytes()).collect();
                        std::fs::write(p, bytes).map_err(|e| format!("{}: {e}", p.display()))?;
                        self.cache_dir.as_deref().map(|d| prune_cache(d, self.cache_limit));
                    }
                    rows.extend(tokens);
                }
            }
        }
        self.pictures = Some(ImageRows { token: vision.image_token, rows });
        (self.picture_count, self.picture_id) = (paths.len(), id);
        Ok(paths.len() * vision.tokens_per_image())
    }

    /// Whether the model ships a chat template, so `chat` can be used.
    pub fn has_chat_template(&self) -> bool {
        self.template.is_some()
    }

    /// Continue `prompt` as plain text. `on_text` receives each piece as it
    /// is produced and returns false to stop early.
    pub fn complete(&mut self, prompt: &str, options: &Options, on_text: &mut dyn FnMut(&str) -> bool) -> Result<Reply> {
        let ids = self.tok.encode(prompt, true).map_err(|e| format!("tokenizer: {e}"))?.get_ids().to_vec();
        self.generate(ids, false, options, on_text)
    }

    /// Reply to a conversation, using the model's own chat template. Calling
    /// again with the same messages plus new ones reuses the work already
    /// done. When the conversation no longer fits the context, the oldest
    /// exchanges are left out; instructions, pictures and the newest message stay.
    pub fn chat(&mut self, messages: &[Message], options: &Options, on_text: &mut dyn FnMut(&str) -> bool) -> Result<Reply> {
        let template = self.template.as_ref().ok_or("this model has no chat template; use complete")?;
        if options.tools.is_some() && !template.supports_tools() {
            // Better refused than a model that silently never hears of them.
            return Err("this model's chat template does not support tools".into());
        }
        let mut messages = messages.to_vec();
        // Attached pictures go with the first user message.
        if let Some(first) = messages.iter_mut().find(|m| m.role == "user") {
            first.images = self.picture_count;
        }
        let room_for_reply = options.max_tokens.min(self.context / 4);
        let mut dropped = 0;
        let ids = loop {
            let prompt = template.render_with_tools(&messages, options.tools.as_ref(), true)?;
            let prompt = self.vision.as_ref().map_or(prompt.clone(), |v| v.expand(&prompt));
            let ids = self.tok.encode(prompt, false).map_err(|e| format!("tokenizer: {e}"))?.get_ids().to_vec();
            if ids.len() + room_for_reply <= self.context {
                break ids;
            }
            let oldest = messages.iter().position(|m| m.role != "system").unwrap_or(messages.len());
            // A message goes together with everything that answered it: the
            // reply, and any tool calls and results in between, which make
            // no sense to a template on their own.
            let end = messages.get(oldest + 1..).and_then(|rest| rest.iter().position(|m| m.role != "assistant" && m.role != "tool")).map(|i| oldest + 1 + i);
            let Some(end) = end.filter(|_| messages[oldest].images == 0) else {
                // Nothing left to drop but the newest exchange, or the one
                // that carries the pictures the conversation is about.
                return Err(format!(
                    "the conversation is {} tokens and cannot be shortened to fit the context limit of {}",
                    ids.len(),
                    self.context
                ));
            };
            dropped += end - oldest;
            messages.drain(oldest..end);
        };
        let mut reply = self.generate(ids, true, options, on_text)?;
        reply.dropped_messages = dropped;
        Ok(reply)
    }

    fn generate(&mut self, ids: Vec<u32>, with_pictures: bool, options: &Options, on_text: &mut dyn FnMut(&str) -> bool) -> Result<Reply> {
        if ids.is_empty() {
            return Err("the prompt has no tokens".into());
        }
        if ids.len() >= self.context {
            return Err(format!("the prompt is {} tokens, over the context limit of {}", ids.len(), self.context));
        }
        if options.json && self.pieces.is_empty() {
            self.pieces = self.token_pieces()?;
        }
        // SAFETY: see `load`. The model outlives every use of this reference.
        let model: &Model = unsafe { &*self.model };
        let session = self.session.as_mut().expect("present until drop");
        let pictures = self.pictures.as_ref().filter(|_| with_pictures);
        let (mut row, mut logits) = (vec![0f32; model.cfg.hidden_size], vec![0f32; model.cfg.vocab_size]);

        // A fresh conversation may start with tokens an earlier run already
        // worked through: load the longest saved state that matches.
        let seed = self.model_id ^ if with_pictures { self.picture_id } else { 0 };
        let saved = |len: usize, hashes: &[u64]| self.cache_dir.as_ref().map(|d| d.join(format!("{:016x}.kv", hashes[len - 1])));
        let hashes = if self.cache_dir.is_some() { prefix_hashes(seed, &ids) } else { Vec::new() };
        if self.fed.is_empty() && !hashes.is_empty() {
            for len in (1..=ids.len()).rev() {
                let Some(path) = saved(len, &hashes).filter(|p| p.exists()) else { continue };
                match session.load(&path) {
                    Ok(()) if session.pos() == len => {
                        touch(&path);
                        self.fed.extend_from_slice(&ids[..len]);
                        break;
                    }
                    // Not what its name promised, or unreadable: ignore it.
                    _ => session.truncate(0),
                }
            }
        }

        // Keep what the cache already holds of this prompt. The last token
        // is always recomputed, because its logits are needed.
        let common = self.fed.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        session.truncate(common);
        self.fed.truncate(common);
        let start = Instant::now();
        // The new part of the prompt goes through the layers together.
        let d = row.len();
        let mut rows = vec![0f32; (ids.len() - common) * d];
        for (i, row) in (common..ids.len()).zip(rows.chunks_exact_mut(d)) {
            ImageRows::input_row(pictures, model, &ids, i, row)?;
        }
        session.prefill(&rows, Some(&mut logits))?;
        self.fed.extend_from_slice(&ids[common..]);
        let prompt_seconds = start.elapsed().as_secs_f32();
        if let Some(path) = (!hashes.is_empty()).then(|| saved(ids.len(), &hashes)).flatten().filter(|p| !p.exists()) {
            session.save(&path)?;
            self.cache_dir.as_deref().map(|d| prune_cache(d, self.cache_limit));
        }

        let start = Instant::now();
        let mut sampler = Sampler::new(options.temperature, options.top_p, options.seed);
        (sampler.top_k, sampler.repeat_penalty) = (options.top_k, options.repeat_penalty);
        let mut out: Vec<u32> = Vec::new();
        let (mut text, mut sent) = (String::new(), 0);
        let mut json = options.json.then(Json::default);
        let mut allowed = Vec::new();
        while out.len() < options.max_tokens && session.pos() < self.context {
            let recent = &self.fed[self.fed.len().saturating_sub(REPEAT_WINDOW)..];
            let next = match &mut json {
                None => {
                    let next = sampler.pick(&logits, recent);
                    if self.stop.contains(&next) {
                        break;
                    }
                    next
                }
                Some(state) => {
                    if state.complete() {
                        break;
                    }
                    // Rule out every token whose text would break the
                    // document, then let the model choose among the rest.
                    allowed.clear();
                    allowed.extend(logits.iter().zip(&self.pieces).map(|(&l, piece)| if state.after(piece).is_some() { l } else { f32::NEG_INFINITY }));
                    if allowed.iter().all(|l| *l == f32::NEG_INFINITY) {
                        break;
                    }
                    let next = sampler.pick(&allowed, recent);
                    *state = state.after(&self.pieces[next as usize]).expect("chosen from the allowed tokens");
                    next
                }
            };
            out.push(next);
            // Decode everything so far: one token can be part of a character.
            text = self.tok.decode(&out, true).map_err(|e| format!("tokenizer: {e}"))?;
            if !text.ends_with('\u{FFFD}') && text.len() > sent {
                let keep_going = on_text(&text[sent..]);
                sent = text.len();
                if !keep_going {
                    break;
                }
            }
            model.embed_row(next, &mut row)?;
            session.step(&row, Some(&mut logits))?;
            self.fed.push(next);
        }
        // In JSON mode the reply is a complete document whatever stopped
        // generation: if it was cut short, finish it with the shortest ending.
        let ending = json.map(|state| state.closing()).unwrap_or_default();
        if !ending.is_empty() {
            on_text(&ending);
            text.push_str(&ending);
        }
        Ok(Reply {
            text,
            closed_early: !ending.is_empty(),
            prompt_tokens: ids.len(),
            reused_tokens: common,
            generated_tokens: out.len(),
            dropped_messages: 0,
            prompt_seconds,
            generate_seconds: start.elapsed().as_secs_f32(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_end_token_a_model_declares_is_found() {
        use serde_json::json;
        // One id, a list (as Llama 3 and Gemma ship), nothing, and nonsense.
        assert_eq!(end_tokens(&[&json!(2), &json!([1, 106, 2])]), [1, 2, 106]);
        assert_eq!(end_tokens(&[&json!(null), &json!([128001, 128008, 128009])]), [128001, 128008, 128009]);
        assert!(end_tokens(&[&json!(null), &json!("x"), &json!([-1, 1.5, {}])]).is_empty());
    }
}
