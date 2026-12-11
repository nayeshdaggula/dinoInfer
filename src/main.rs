mod audio;
mod chat;
// The library's entry point, used here for chat. Its plain-completion call
// is for apps; `dino run` has its own loop with the on-disk prompt cache.
mod device;
#[allow(dead_code)]
mod engine;
mod gemm;
mod json;
// Krea 2 image generation, `dino imagine`.
mod krea;
mod vae;
mod model;
mod pool;
mod quant;
mod sample;
mod server;
mod synth;
mod vision;
#[cfg(test)]
mod tests;
mod weights;
mod whisper;

use chat::{Message, Template};
use model::{Calib, Model, Session, Variant};
use quant::Bits;
use sample::argmax;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use tokenizers::Tokenizer;
use weights::Result;

const USAGE: &str = "usage:
  dino calibrate <model_dir> <text>   run a text file through the model and record which
                                      inputs matter; quantize then uses it (--count tokens, default 4096)
  dino quantize <model_dir> <q8|q4|q3|q2|mix>  write model.<kind>.safetensors
      mix --text FILE [--max-kl 0.01]  measure what each kind of matrix costs at 4 bits on FILE, then put
                                      the cheapest at 4 bits and the rest at 8 while drift stays under --max-kl
      mix --q4 q_proj,k_proj          choose by hand: names containing a pattern get 4 bits, the rest 8
  dino drift <model_dir> <text>       quality cost of --weights against --against (default f32) on a text file
  dino check <model_dir>              compare tokens and logits with the saved reference
  dino run <model_dir> <prompt>       generate text
  dino chat <model_dir>               talk to a chat model; one line per turn, empty line or end of input quits
                                      --system TEXT sets instructions, --message TEXT asks once and exits,
                                      --image FILE attaches a picture (png or jpeg) to the first message;
                                      several, comma-separated, are sent in order, e.g. frames of a video
  dino pull <owner/name>              download a model from huggingface.co into models/ and quantize it
                                      (--weights q8|q4|q3|q2|f32; by default 8-bit if that fits this device's
                                      memory comfortably, else 4-bit; --into DIR). For models that need
                                      a login, set HF_TOKEN to an access token from huggingface.co (or log in
                                      with the hf tool). --text FILE: calibrate on FILE first, for better 4-bit.
                                      Image pipelines (krea/Krea-2-Turbo) download per part and become 4-bit
  dino serve <model_dir>              answer chat requests over HTTP in the format most apps already use
                                      (/v1/chat/completions, with streaming); --port 8080, --host 127.0.0.1
  dino imagine <pipeline_dir> <prompt>  make a picture with a Krea 2 pipeline as downloaded from huggingface.co
                                      (krea/Krea-2-Turbo); --out picture.png, --size 512 (or --width W --height H,
                                      multiples of 16), --steps 8, --seed 1, --weights q8|q4|q3|q2|f32. Prepare it once
                                      with: dino quantize <pipeline_dir> q4
  dino krea-drift <pipeline_dir>      how far --weights strays from --against (default q8) in a Krea 2
                                      pipeline: velocity error along the reference's own path, by step
                                      (--prompts FILE, one per line; --size 512 --steps 8 --seed 1)
  dino transcribe <model_dir> <file.wav>  write down what is said in a sound file, with a Whisper model
                                      (WAV, 16-bit or float, any rate and channel count; 30-second
                                      windows, each on its own). --language de picks the language of a
                                      model that knows several; it is not detected, and English if not given
  dino bench <model_dir>              measure speed and memory, append to bench_history.jsonl
  dino tune <model_dir>               measure every thread count on this device and remember the best;
                                      with --text FILE [--max-kl 0.001] also measure what 8-bit layer inputs
                                      cost in quality and gain in speed, and use them from then on if within budget
  dino kernels                        speed of each dot-product kernel on made-up data
  dino synth <model_dir>              write a made-up model for speed tests (meaningless output)
                                      --hidden 2048 --intermediate 8192 --layers 4 --heads 32 --kv-heads 32 --vocab 49152
                                      --experts N --top-k K --expert-inner M makes a mixture-of-experts model

options:
  --weights f32|q8|q4|q3|q2|mix  which weight file to use (default f32)
  --count N             tokens to generate (default 40)
  --temp T              sampling temperature, 0 = always the top token (default 0)
  --top-p P             keep the most likely tokens adding up to P (default 0.95)
  --top-k K             consider only the K most likely tokens (default 0 = all)
  --repeat-penalty R    above 1, recently used tokens become less likely; try 1.1 to 1.3 (default 1 = off)
  --seed S              random seed (default 1; serve: a new one for each request that sends none)
  --kernel fast|fast8|exact  fast rounds layer inputs to 15 bits and is indistinguishable from exact;
                        fast8 rounds them to 8 bits as llama.cpp does, quicker at a quality cost that
                        depends on the model (measure with dino drift); exact keeps f32 (default fast)
  --prompt-math f32|own  f32 reads prompts with f32 matrix products on the stored weights: the system's
                        matrix library on Apple devices, dino's own f32 kernel elsewhere; own uses the integer
                        kernels, exactly as generation does (default: whatever dino tune measured as faster,
                        else own). accelerate is another name for f32
  --device auto|cpu|gpu  where big matrix products run: auto uses an NVIDIA GPU when its driver is found
                        (Linux, Windows), else the CPU (default auto; also DINO_DEVICE)
  --threads N           cores to compute on (default: the fast cores, or what dino tune chose); fewer leaves
                        more for other work
  --priority low|normal low (default) lets everything else on the machine go first; normal competes with it
  --kv f32|q8           precision of the key/value cache; q8 takes a quarter of the memory (default f32)
  --expert-read auto|ahead|plain  for mixture-of-experts models: ahead asks the system for experts before they
                        are needed; auto does so when the file is large for this device's memory (default auto)
  --prompt-chunk N      prompt tokens taken through each layer together (default 32; 1 reads one at a time)
  --ctx N               context limit in tokens (default 2048)
  --json yes            only produce a valid JSON object or array, and stop when it is complete
  --cache DIR           keep finished work in DIR between runs: the state after each prompt, so the same
                        opening text is not read twice, the encoding of each input picture, and Krea prompt states
  --cache-mb N          size limit of that folder; least recently used files go first (default 1024)";

/// Every `--name` some command reads.
const OPTIONS: &[&str] = &[
    "against", "cache", "cache-mb", "count", "ctx", "device", "expert-inner", "expert-read", "experts", "heads", "height",
    "hidden", "host", "image", "intermediate", "into", "json", "keep", "kernel", "kv", "kv-heads", "language", "layers",
    "max-kl", "message", "out", "port", "prompt-chunk", "prompt-math", "prompts", "q2", "q4", "repeat-penalty", "rounds",
    "priority", "seed", "size", "steps", "system", "temp", "text", "threads", "top-k", "top-p", "vocab", "weights", "width",
];

/// Warn when the model and its conversation cache need more memory than is
/// free now: it still runs, the weights being read from the file, but every
/// token then waits on the disk and other programs get pushed out.
fn check_memory(model: &Model, ctx: usize) {
    let Some(free) = pool::available_memory() else { return };
    let c = &model.cfg;
    let per_value = if SMALL_CACHE.load(std::sync::atomic::Ordering::Relaxed) { 1 } else { 4 };
    let cache = c.num_hidden_layers * 2 * c.num_key_value_heads * c.head_dim() * ctx * per_value;
    let need = (model.file_bytes() + cache) as u64;
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    if need > free {
        eprintln!(
            "warning: this needs up to {:.1} GB ({:.1} weights, {:.1} cache once the text reaches --ctx {ctx}) and {:.1} GB \
             is free now; past that expect it to be slow and other programs to stall. Close some, or try --kv q8, \
             a smaller --ctx, or fewer bits",
            gb(need), gb(model.file_bytes() as u64), gb(cache as u64), gb(free)
        );
    }
}

/// The known option a mistyped one most likely meant, in this order: the same
/// with `_` for `-` (repeat_penalty), a longer or shorter spelling
/// (temperature, weight), or one letter wrong, missing or extra (seeed).
fn suggest(name: &str) -> Option<&'static str> {
    let name = name.replace('_', "-");
    let close = |a: &str, b: &str| {
        let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
        let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
        match long.len() - short.len() {
            0 => long.iter().zip(&short).filter(|(x, y)| x != y).count() <= 1,
            1 => (0..long.len()).any(|i| long[..i] == short[..i] && long[i + 1..] == short[i..]),
            _ => false,
        }
    };
    let prefix = |k: &&str| k.len() >= 3 && (name.starts_with(k) || k.starts_with(name.as_str()));
    OPTIONS.iter().copied().find(|&k| k == name)
        .or_else(|| OPTIONS.iter().copied().filter(prefix).max_by_key(|k| k.len()))
        .or_else(|| OPTIONS.iter().copied().find(|k| close(k, &name)))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

/// Whether `--kv q8` was given. Kept here so the choice reaches every
/// command that generates text without threading it through each one.
static SMALL_CACHE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--prompt-math`: 0 not given, 1 accelerate, 2 own.
static ACCELERATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `--kernel`: 0 not given, 1 fast, 2 fast8.
static KERNEL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `--cache-mb`.
static CACHE_MB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1024);

/// `--prompt-chunk`; 0 leaves the engine's default.
static PROMPT_CHUNK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `--expert-read`: 0 leaves the model's own choice, 1 forces reading ahead, 2 forces it off.
static EXPERTS_AHEAD: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Apply the speed and memory options to a model about to be used.
fn configure(model: &Model, fast: bool) {
    model.set_fast(fast);
    match ACCELERATE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => drop(model.set_accelerate(true)),
        2 => drop(model.set_accelerate(false)),
        _ => {}
    }
    match KERNEL.load(std::sync::atomic::Ordering::Relaxed) {
        1 => model.set_kernel(quant::Kernel::Fast),
        2 => model.set_kernel(quant::Kernel::Fast8),
        _ => {}
    }
    model.set_small_cache(SMALL_CACHE.load(std::sync::atomic::Ordering::Relaxed));
    match PROMPT_CHUNK.load(std::sync::atomic::Ordering::Relaxed) {
        0 => {}
        tokens => model.set_prompt_chunk(tokens),
    }
    match EXPERTS_AHEAD.load(std::sync::atomic::Ordering::Relaxed) {
        1 => model.set_expert_streaming(true),
        2 => model.set_expert_streaming(false),
        _ => {}
    }
}

fn dispatch(args: &[String]) -> Result<bool> {
    // Split "--name value" options from positional arguments.
    let mut opts = HashMap::new();
    let mut pos = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.strip_prefix("--") {
            Some(name) => {
                opts.insert(name, it.next().ok_or_else(|| format!("--{name} needs a value"))?.as_str());
            }
            None => pos.push(a.as_str()),
        }
    }
    // Lower priority unless asked not to: a model run is long work, and the
    // rest of the machine should stay responsive while it goes on.
    match opts.get("priority").copied().unwrap_or("low") {
        "low" => pool::lower_priority(),
        "normal" => {}
        other => return Err(format!("--priority takes low or normal, not {other}")),
    }
    if let Some(threads) = opts.get("threads") {
        if !threads.parse::<usize>().is_ok_and(|t| t > 0) {
            return Err(format!("--threads: {threads} is not a positive number"));
        }
        // SAFETY: set before any thread is started; the model reads it at load.
        unsafe { std::env::set_var("DINO_THREADS", threads) };
    }
    // A misspelled option would otherwise be ignored without a word.
    for name in opts.keys() {
        if !OPTIONS.contains(name) {
            return Err(match suggest(name) {
                Some(known) => format!("unknown option --{name}; did you mean --{known}?"),
                None => format!("unknown option --{name}; run dino with no arguments to list them"),
            });
        }
    }
    fn num<T: std::str::FromStr>(opts: &HashMap<&str, &str>, name: &str, default: T) -> Result<T> {
        match opts.get(name) {
            Some(v) => v.parse().map_err(|_| format!("--{name}: {v} is not a valid number")),
            None => Ok(default),
        }
    }
    fn sampling(opts: &HashMap<&str, &str>, count: usize) -> Result<engine::Options> {
        let options = engine::Options {
            max_tokens: num(opts, "count", count)?,
            temperature: num(opts, "temp", 0.0)?,
            top_p: num(opts, "top-p", 0.95)?,
            top_k: num(opts, "top-k", 0)?,
            repeat_penalty: num(opts, "repeat-penalty", 1.0)?,
            seed: num(opts, "seed", 1)?,
            json: match opts.get("json").copied().unwrap_or("no") {
                "yes" => true,
                "no" => false,
                other => return Err(format!("--json takes yes or no, not {other}")),
            },
            tools: None,
        };
        if !(options.top_p > 0.0 && options.top_p <= 1.0) || !(options.repeat_penalty >= 1.0) {
            return Err("--top-p must be above 0 and at most 1; --repeat-penalty at least 1".into());
        }
        Ok(options)
    }
    SMALL_CACHE.store(
        match opts.get("kv").copied().unwrap_or("f32") {
            "f32" => false,
            "q8" => true,
            other => return Err(format!("unknown cache precision {other}; use f32 or q8")),
        },
        std::sync::atomic::Ordering::Relaxed,
    );
    EXPERTS_AHEAD.store(
        match opts.get("expert-read").copied().unwrap_or("auto") {
            "auto" => 0,
            "ahead" => 1,
            "plain" => 2,
            other => return Err(format!("unknown expert-read setting {other}; use auto, ahead or plain")),
        },
        std::sync::atomic::Ordering::Relaxed,
    );
    PROMPT_CHUNK.store(num(&opts, "prompt-chunk", 0usize)?, std::sync::atomic::Ordering::Relaxed);
    CACHE_MB.store(num(&opts, "cache-mb", 1024u64)?, std::sync::atomic::Ordering::Relaxed);
    let variant = Variant::parse(opts.get("weights").copied().unwrap_or("f32"))?;
    let ctx = num(&opts, "ctx", 2048usize)?;
    let fast = match opts.get("kernel").copied().unwrap_or("fast") {
        "fast" | "fast8" => true,
        "exact" => false,
        other => return Err(format!("unknown kernel {other}; use fast, fast8 or exact")),
    };
    ACCELERATE.store(
        match opts.get("prompt-math").copied() {
            None => 0,
            Some("f32" | "accelerate") => 1,
            Some("own") => 2,
            Some(other) => return Err(format!("unknown prompt math {other}; use f32 or own")),
        },
        std::sync::atomic::Ordering::Relaxed,
    );
    if let Some(d) = opts.get("device") {
        device::choose(d)?;
    }
    device::validate_choice()?;
    // An explicit --kernel beats what `dino tune` chose.
    KERNEL.store(match opts.get("kernel").copied() { Some("fast") => 1, Some("fast8") => 2, _ => 0 }, std::sync::atomic::Ordering::Relaxed);

    match pos.as_slice() {
        ["quantize", dir, kind] => {
            let variant = Variant::parse(kind)?;
            if variant == Variant::F32 {
                return Err("quantize to q8, q4, q3, q2 or mix".into());
            }
            if Path::new(dir).join("model_index.json").exists() {
                return prepare_pipeline(Path::new(dir), variant);
            }
            let q4: Vec<&str> = opts.get("q4").map(|p| p.split(',').filter(|p| !p.is_empty()).collect()).unwrap_or_default();
            match (variant, q4.is_empty(), opts.get("text")) {
                (Variant::Mix, true, Some(text)) => tune_mix(Path::new(dir), text, num(&opts, "max-kl", 0.01)?, num(&opts, "count", 256)?),
                (Variant::Mix, true, None) => Err("mix needs either --q4 with name patterns, or --text FILE to choose by measurement".into()),
                (Variant::Mix, false, _) | (_, true, _) => quantize(Path::new(dir), variant, &q4),
                _ => Err("--q4 only applies to mix".into()),
            }
        }
        ["drift", dir, text] => {
            let against = Variant::parse(opts.get("against").copied().unwrap_or("f32"))?;
            drift(Path::new(dir), variant, against, fast, text, num(&opts, "count", 512)?)
        }
        ["calibrate", dir, text] => calibrate_file(Path::new(dir), variant, text, num(&opts, "count", 4096)?, ctx).map(|_| true),
        ["check", dir] => check(Path::new(dir), variant, ctx),
        ["tune", dir] => tune(Path::new(dir), variant, fast, ctx, num(&opts, "rounds", 3)?, opts.get("text").copied(), num(&opts, "max-kl", 0.001)?, num(&opts, "count", 256)?),
        ["kernels"] => Ok(kernels()),
        ["synth", dir] => {
            let heads = num(&opts, "heads", 32)?;
            let shape = synth::Shape {
                hidden: num(&opts, "hidden", 2048)?,
                intermediate: num(&opts, "intermediate", 8192)?,
                layers: num(&opts, "layers", 4)?,
                heads,
                kv_heads: num(&opts, "kv-heads", heads)?,
                vocab: num(&opts, "vocab", 49152)?,
                experts: num(&opts, "experts", 0)?,
                top_k: num(&opts, "top-k", 0)?,
                expert_inner: num(&opts, "expert-inner", 0)?,
            };
            synth::write(Path::new(dir), &shape)?;
            synth::write_tokenizer(Path::new(dir), shape.vocab)?;
            println!("wrote {dir}; next: dino quantize {dir} q4 && dino bench {dir} --weights q4");
            Ok(true)
        }
        ["run", dir, prompt] => {
            let cache = opts.get("cache").map(PathBuf::from);
            run(Path::new(dir), variant, fast, ctx, prompt, sampling(&opts, 40)?, cache.as_deref())
        }
        ["chat", dir] => {
            let pictures: Vec<&Path> = opts.get("image").map(|p| p.split(',').filter(|p| !p.is_empty()).map(Path::new).collect()).unwrap_or_default();
            let cache = opts.get("cache").map(PathBuf::from);
            chat(Path::new(dir), variant, fast, ctx, sampling(&opts, 256)?, opts.get("system").copied(), opts.get("message").copied(), &pictures, cache.as_deref())
        }
        ["pull", repo] => {
            // No --weights: choose by this device's memory once the size is known.
            let variant = opts.get("weights").map(|w| Variant::parse(w)).transpose()?;
            pull(repo, Path::new(opts.get("into").copied().unwrap_or("models")), variant, opts.get("text").copied())
        }
        ["serve", dir] => {
            let cache = opts.get("cache").map(PathBuf::from);
            let addr = format!("{}:{}", opts.get("host").copied().unwrap_or("127.0.0.1"), num::<u16>(&opts, "port", 8080)?);
            serve(Path::new(dir), variant, fast, ctx, sampling(&opts, 256)?, !opts.contains_key("seed"), cache.as_deref(), &addr)
        }
        ["imagine", dir, prompt] => {
            let started = Instant::now();
            let size = num(&opts, "size", 512usize)?;
            let (width, height) = (num(&opts, "width", size)?, num(&opts, "height", size)?);
            let out = opts.get("out").copied().unwrap_or("picture.png");
            let limit = CACHE_MB.load(std::sync::atomic::Ordering::Relaxed).saturating_mul(1 << 20);
            let cache = opts.get("cache").map(|dir| (Path::new(dir), limit));
            let p = krea::generate(Path::new(dir), prompt, width, height, num(&opts, "steps", 8)?, num(&opts, "seed", 1)?, variant, cache, &mut |line| eprintln!("{line}"))?;
            image::RgbImage::from_raw(p.width as u32, p.height as u32, p.rgb).ok_or("picture size mismatch")?.save(out).map_err(|e| format!("{out}: {e}"))?;
            println!("wrote {out} ({} x {})", p.width, p.height);
            println!("{}", resources(started));
            Ok(true)
        }
        ["krea-mix", dir] => {
            // Matrices named by --q2 come from the 2-bit file, the rest (and
            // any also named by --keep) from the 4-bit one. Copied, not
            // quantized again, so trying a mix takes seconds.
            let list = |key: &str| -> Vec<String> { opts.get(key).map(|p| p.split(',').filter(|p| !p.is_empty()).map(str::to_owned).collect()).unwrap_or_default() };
            let (q2, keep) = (list("q2"), list("keep"));
            let two = |name: &str| {
                let matrix = name.rsplit_once('.').map_or(name, |(m, _)| m);
                q2.iter().any(|p| p == "*" || matrix.contains(p.as_str())) && !keep.iter().any(|p| matrix.contains(p.as_str()))
            };
            let tdir = Path::new(dir).join("transformer");
            let parts = [tdir.join(Variant::Q(Bits::Q2).file()), tdir.join(Variant::Q(Bits::Q4).file())];
            let dst = tdir.join(Variant::Mix.file());
            // From the 2-bit file only its quantized parts (.q .s .c .r) of
            // chosen matrices; everything else from the 4-bit file.
            let quantized_part = |name: &str| [".q", ".s", ".c", ".r"].iter().any(|s| name.ends_with(s));
            weights::merge_picking(&parts, &dst, &|part, name| if part == 0 { quantized_part(name) && two(name) } else { !(quantized_part(name) && two(name)) })?;
            let gb = |p: &Path| std::fs::metadata(p).map_or(0.0, |m| m.len() as f64 / 1e9);
            println!("wrote {} ({:.2} GB)", dst.display(), gb(&dst));
            Ok(true)
        }
        ["krea-drift", dir] => {
            let against = Variant::parse(opts.get("against").copied().unwrap_or("q8"))?;
            let text;
            let prompts: Vec<&str> = match opts.get("prompts") {
                Some(file) => {
                    text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
                    text.lines().filter(|l| !l.trim().is_empty()).collect()
                }
                None => krea::DRIFT_PROMPTS.to_vec(),
            };
            let errors = krea::drift(Path::new(dir), &prompts, num(&opts, "size", 512)?, num(&opts, "steps", 8)?, num(&opts, "seed", 1)?, variant, against, &mut |l| eprintln!("{l}"))?;
            let mean = errors.iter().sum::<f64>() / errors.len().max(1) as f64;
            let steps: Vec<String> = errors.iter().map(|e| format!("{:.4}", e)).collect();
            println!("{} against {}: velocity error {mean:.4} on average; by step {}", variant.name(), against.name(), steps.join(" "));
            Ok(true)
        }
        ["transcribe", dir, wav] => transcribe(Path::new(dir), Path::new(wav), variant, fast, opts.get("language").copied()),
        ["bench", dir] => {
            bench(Path::new(dir), variant, fast, ctx, num(&opts, "count", 64)?, Path::new("bench_history.jsonl"), 256 << 20)
        }
        _ => Err(USAGE.into()),
    }
}

/// What a run used: peak memory, processor time against wall time (how
/// many cores were busy on average), and GPU memory when one was used.
/// Memory and processor time are read from /proc, so Linux and Android only.
fn resources(started: Instant) -> String {
    let wall = started.elapsed().as_secs_f64();
    let mut parts = Vec::new();
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        if let Some(kb) = status.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<f64>().ok()) {
            parts.push(format!("peak RAM {:.1} GB", kb / 1048576.0));
        }
    }
    if let Ok(stat) = std::fs::read_to_string("/proc/self/stat") {
        // Fields after the command name: utime and stime are 14th and 15th.
        let rest: Vec<&str> = stat.rsplit(')').next().unwrap_or("").split_whitespace().collect();
        if let (Some(u), Some(s)) = (rest.get(11).and_then(|v| v.parse::<f64>().ok()), rest.get(12).and_then(|v| v.parse::<f64>().ok())) {
            let cpu = (u + s) / 100.0; // clock ticks, 100 per second on Linux
            parts.push(format!("CPU {cpu:.0}s over {wall:.0}s ({:.1} cores busy on average)", cpu / wall));
        }
    }
    if let Some((used, total)) = device::gpu_memory() {
        parts.push(format!("GPU memory up to {:.1} of {:.1} GB", used as f64 / 1e9, total as f64 / 1e9));
    }
    if parts.is_empty() { format!("took {wall:.1}s") } else { format!("used: {}", parts.join(", ")) }
}

/// File in a model folder holding what `dino calibrate` recorded.
const IMPORTANCE_FILE: &str = "importance.safetensors";

/// Tokens per pass during calibration. Short passes keep it quick: cost per
/// token grows with position, and the statistics do not need long context.
const CALIB_WINDOW: usize = 256;

/// Run `count` tokens of the text file `text` through the model and save
/// which inputs matter, for the quantizer.
fn calibrate_file(dir: &Path, variant: Variant, text: &str, count: usize, ctx: usize) -> Result<()> {
    let text = std::fs::read_to_string(text).map_err(|e| format!("{text}: {e}"))?;
    let mut ids = encode(&tokenizer(dir)?, &text)?;
    ids.truncate(count);
    let model = Model::load(dir, variant)?;
    let calib = calibrate(&model, &ids, ctx.min(CALIB_WINDOW))?;
    weights::write_f32(&dir.join(IMPORTANCE_FILE), &calib.tensors(&model))?;
    println!("recorded {} tokens into {}", calib.steps(), dir.join(IMPORTANCE_FILE).display());
    Ok(())
}

/// Run `ids` through the model in passes of `window` tokens, recording the
/// inputs of every matrix.
fn calibrate(model: &Model, ids: &[u32], window: usize) -> Result<Calib> {
    if ids.is_empty() || window == 0 {
        return Err("calibration needs at least one token".into());
    }
    let mut row = vec![0f32; model.cfg.hidden_size];
    let mut calib = Calib::new(&model.cfg);
    for pass in ids.chunks(window) {
        let mut session = Session::new(model, window);
        session.calib = Some(calib);
        for &id in pass {
            model.embed_row(id, &mut row)?;
            session.step(&row, None)?;
        }
        calib = session.calib.take().expect("set above");
    }
    Ok(calib)
}

fn quantize(dir: &Path, variant: Variant, q4: &[&str]) -> Result<bool> {
    let (src, dst) = (dir.join(Variant::F32.file()), dir.join(variant.file()));
    let calibrated = dir.join(IMPORTANCE_FILE).exists();
    println!("{}", if calibrated { "using calibration from importance.safetensors" } else { "no calibration file; run dino calibrate first for better quality" });
    let start = Instant::now();
    quantize_quiet(dir, variant, q4)?;
    let mb = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len()) / (1 << 20);
    println!("{} MB -> {} MB in {:.1}s: {}", mb(&src), mb(&dst), start.elapsed().as_secs_f32(), dst.display());
    Ok(true)
}

/// Quantize a diffusers image pipeline in place: the text encoder, and the
/// transformer after joining its shards into one file. The decoder stays as
/// it is (small, and read as f32).
fn prepare_pipeline(dir: &Path, variant: Variant) -> Result<bool> {
    let start = Instant::now();
    let transformer = dir.join("transformer");
    let joined = transformer.join(Variant::F32.file());
    if !joined.exists() {
        let mut parts: Vec<PathBuf> = std::fs::read_dir(&transformer)
            .map_err(|e| format!("{}: {e}", transformer.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors") && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("diffusion_pytorch_model")))
            .collect();
        parts.sort();
        if parts.is_empty() {
            return Err(format!("{}: no diffusion_pytorch_model*.safetensors", transformer.display()));
        }
        // Each part goes once copied: Krea's transformer is 26 GB, and
        // keeping the parts too would need 52.
        weights::merge_consuming(&parts, &joined)?;
        println!("joined {} parts into {} (parts removed)", parts.len(), joined.display());
    }
    // The text encoder is a fifth of the size and reads the prompt once;
    // below 4 bits it stays at 4.
    let encoder_variant = if matches!(variant, Variant::Q(Bits::Q2 | Bits::Q3)) { Variant::Q(Bits::Q4) } else { variant };
    for (part, variant) in [("text_encoder", encoder_variant), ("transformer", variant)] {
        if part == "text_encoder" && dir.join(part).join(variant.file()).exists() {
            continue;
        }
        quantize_quiet(&dir.join(part), variant, &[])?;
        println!("{part}: wrote {}", dir.join(part).join(variant.file()).display());
    }
    println!("ready in {:.0}s; next: dino imagine {} \"a red fox in snow\" --weights {}", start.elapsed().as_secs_f32(), dir.display(), variant.name());
    Ok(true)
}

/// Write the quantized file for `variant`, using calibration when present.
fn quantize_quiet(dir: &Path, variant: Variant, q4: &[&str]) -> Result<()> {
    let (src, dst) = (dir.join(Variant::F32.file()), dir.join(variant.file()));
    let importance = dir.join(IMPORTANCE_FILE);
    let importance = if importance.exists() { Some(weights::Weights::open(&importance)?) } else { None };
    // mix: matrices whose name contains one of the `q4` patterns get 4 bits,
    // all others 8.
    let bits_for = |name: &str| match variant {
        // A router decides which experts run; an error there changes the
        // whole computation, and routers are tiny. Always 8 bits.
        _ if name.ends_with("mlp.gate.weight") => Bits::Q8,
        Variant::Q(bits) => bits,
        _ if q4.iter().any(|p| name.contains(p)) => Bits::Q4,
        _ => Bits::Q8,
    };
    quant::quantize_file(&src, &dst, &bits_for, importance.as_ref())
}

/// Speed of each dot-product kernel on one thread, on made-up data larger
/// than the CPU caches. Prints billions of weights per second and GB/s read.
fn kernels() -> bool {
    const N_IN: usize = 2048;
    const ROWS: usize = 32 * 1024; // 67M weights
    let w: Vec<f32> = (0..N_IN * ROWS).map(|i| ((i * 31 % 257) as f32 - 128.0) * 1e-3).collect();
    let x: Vec<f32> = (0..N_IN).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1).collect();
    // Cost of handing one job to the thread pool and getting it back.
    for threads in [2, 4] {
        let pool = pool::Pool::new(threads);
        let counter = std::sync::atomic::AtomicUsize::new(0);
        let rounds = 20_000;
        let start = Instant::now();
        for _ in 0..rounds {
            pool.run(&|_| {
                counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            });
        }
        println!("thread hand-off, {threads} threads: {:.2} microseconds each", start.elapsed().as_secs_f64() * 1e6 / rounds as f64);
    }
    // Many inputs against one matrix in f32, as a diffusion step or long
    // prompt does it, on one thread. Counted per weight-input product.
    {
        let (k, m, n) = (2048, 1024, 256);
        let (gx, gw): (Vec<f32>, Vec<f32>) = ((0..n * k).map(|i| (i % 7) as f32 * 0.1).collect(), (0..m * k).map(|i| (i % 5) as f32 * 0.1).collect());
        let mut gy = vec![0f32; n * m];
        let one = pool::Pool::new(1);
        let run = |gy: &mut [f32]| gemm::matmul(&one, &gx, k, m, gy, &|o0, rows, panel| (0..rows).for_each(|r| (0..k).for_each(|kk| panel[kk * gemm::PANEL + r] = gw[(o0 + r) * k + kk])));
        let best = (0..3).map(|_| (Instant::now(), run(&mut gy)).0.elapsed().as_secs_f64()).fold(f64::MAX, f64::min);
        println!("f32 many inputs (gemm): {:5.2} G weight-input products/s", (k * m * n) as f64 / best / 1e9);
    }
    let time = |name: &str, bytes: usize, f: &dyn Fn() -> f32| {
        let best = (0..5).map(|_| (Instant::now(), std::hint::black_box(f())).0.elapsed().as_secs_f64()).fold(f64::MAX, f64::min);
        println!("{name}: {:5.2} G weights/s | {:5.1} GB/s", (N_IN * ROWS) as f64 / best / 1e9, bytes as f64 / best / 1e9);
    };
    time("f32", w.len() * 4, &|| w.chunks_exact(N_IN).map(|r| model::dot(r, &x)).sum());
    for (name, bits) in [("q8 ", Bits::Q8), ("q4 ", Bits::Q4)] {
        let (q, s) = quant::quantize(&w, bits, None);
        let (qr, sr) = (bits.row_bytes(N_IN), N_IN / quant::BLOCK * 2);
        time(name, q.len() + s.len(), &|| {
            q.chunks_exact(qr).zip(s.chunks_exact(sr)).map(|(q, s)| quant::dot(bits, q, s, &x)).sum()
        });
        let mut xi = quant::IntInput::default();
        xi.set(&x, false);
        time(&format!("{name}int"), q.len() + s.len(), &|| {
            q.chunks_exact(qr).zip(s.chunks_exact(sr)).map(|(q, s)| quant::dot_int(bits, q, s, &xi)).sum()
        });
        // Four inputs per pass over the weights, as prompt reading does it.
        // Counted per weight-input product, so it compares with the line above.
        let mut unpacked = vec![0i8; N_IN * ROWS];
        match bits {
            Bits::Q8 => unpacked.copy_from_slice(quant::q8_weights(&q)),
            Bits::Q4 => quant::unpack_q4(&q, &mut unpacked),
            Bits::Q2 | Bits::Q3 => unreachable!("only 8 and 4 bits are timed here"),
        }
        let four = || unpacked.chunks_exact(N_IN).zip(s.chunks_exact(sr)).map(|(w, s)| quant::dot_weights4(bits, w, s, [&xi; 4]).iter().sum::<f32>()).sum::<f32>();
        let best = (0..5).map(|_| (Instant::now(), std::hint::black_box(four())).0.elapsed().as_secs_f64()).fold(f64::MAX, f64::min);
        println!("{name}int, four inputs: {:5.2} G weights/s", (N_IN * ROWS * 4) as f64 / best / 1e9);
        let exact: f32 = quant::dot(bits, &q[..qr], &s[..sr], &x);
        println!("     first row: exact {exact:.5}, int {:.5}", quant::dot_int(bits, &q[..qr], &s[..sr], &xi));
    }
    true
}

fn tokenizer(dir: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer: {e}"))
}

fn encode(tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    Ok(tok.encode(text, true).map_err(|e| format!("tokenizer: {e}"))?.get_ids().to_vec())
}

/// Tokenize text that already contains its special tokens, as chat templates
/// produce. Nothing is added, so a start token cannot be doubled.
fn encode_templated(tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    Ok(tok.encode(text, false).map_err(|e| format!("tokenizer: {e}"))?.get_ids().to_vec())
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (dot, na, nb) = a.iter().zip(b).fold((0f64, 0f64, 0f64), |(d, x, y), (&p, &q)| (d + (p * q) as f64, x + (p * p) as f64, y + (q * q) as f64));
    (dot / (na.sqrt() * nb.sqrt()).max(1e-30)) as f32
}

/// Compare the whole picture path with the reference, when the model has a
/// vision half and tools/make_vision_reference.py has been run: encoder,
/// connector, prompt layout, the splice into the decoder, and picture loading.
fn check_vision(dir: &Path, tok: &Tokenizer, model: &Model, variant: Variant, ctx: usize) -> Result<bool> {
    let ref_dir = dir.join("reference");
    let (Some(vision), true) = (vision::Vision::load(dir, variant)?, ref_dir.join("vision.json").exists()) else {
        return Ok(true);
    };
    let floats = |name: &str| -> Result<Vec<f32>> {
        let path = ref_dir.join(name);
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    };
    let start = Instant::now();
    let got = vision.encode(&floats("vision_pixels.bin")?)?;
    let seconds = start.elapsed().as_secs_f32();
    let mut all_ok = true;
    for (what, got, want) in [("encoder output", &got.hidden, floats("vision_hidden.bin")?), ("image tokens", &got.tokens, floats("vision_tokens.bin")?)] {
        if got.len() != want.len() {
            return Err(format!("{what}: {} values, reference has {}", got.len(), want.len()));
        }
        let max_diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        if variant == Variant::F32 {
            // Values here reach tens to hundreds, so the limit scales with them.
            let ok = max_diff <= TOLERANCE * size.max(1.0);
            all_ok &= ok;
            println!("{} vision {what}: max diff {max_diff:.2e} on values up to {size:.1}", if ok { "PASS" } else { "FAIL" });
        } else {
            // Quantized weights cannot match f32 exactly; this bound only catches breakage.
            let similarity = cosine(got, &want);
            let ok = similarity > 0.97;
            all_ok &= ok;
            println!("{} vision {what} on {} weights: {similarity:.4} similar to f32 (1 is identical)", if ok { "PASS" } else { "FAIL" }, variant.name());
        }
    }
    println!("     vision encode took {seconds:.2}s for {} image tokens, {:.0} MB of vision weights", vision.tokens_per_image(), vision.megabytes());

    let info: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(ref_dir.join("vision.json")).map_err(|e| e.to_string())?)
        .map_err(|e| format!("vision.json: {e}"))?;
    let Some(question) = info["question"].as_str() else { return Ok(all_ok) };

    // Prompt layout: template with a picture, then the placeholder expanded.
    let template = Template::load(dir)?.ok_or("the model has a vision half but no chat template")?;
    let mut message = Message::new("user", question);
    message.images = 1;
    let templated = template.render(&[message], true)?;
    let expanded = vision.expand(&templated);
    let want_ids: Vec<u32> = serde_json::from_value(info["ids"].clone()).map_err(|e| format!("vision.json: {e}"))?;
    let layout_ok = Some(templated.as_str()) == info["templated"].as_str() && encode_templated(tok, &expanded)? == want_ids;
    all_ok &= layout_ok;
    println!("{} image prompt: template and {} tokens {}", if layout_ok { "PASS" } else { "FAIL" }, want_ids.len(), if layout_ok { "match" } else { "DIFFER" });

    // The splice: the reference picture's rows in the placeholder positions,
    // through the decoder, against the reference logits.
    let image = vision::ImageRows { token: vision.image_token, rows: vision.encode(&floats("image_pixels.bin")?)?.tokens };
    let (d, vocab) = (model.cfg.hidden_size, model.cfg.vocab_size);
    let want = read_logits(&ref_dir.join("image_logits.bin"), want_ids.len(), vocab)?;
    model.set_fast(variant != Variant::F32);
    let mut session = Session::new(model, ctx.max(want_ids.len()));
    let (mut row, mut logits) = (vec![0f32; d], vec![0f32; vocab]);
    let (mut max_diff, mut agree, mut kl_sum) = (0f32, 0usize, 0f64);
    for (i, want) in want.chunks_exact(vocab).enumerate() {
        vision::ImageRows::input_row(Some(&image), model, &want_ids, i, &mut row)?;
        session.step(&row, Some(&mut logits))?;
        max_diff = logits.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(max_diff, f32::max);
        agree += usize::from(argmax(&logits) == argmax(want));
        kl_sum += kl(want, &logits);
    }
    let n = want_ids.len();
    if variant == Variant::F32 {
        let ok = max_diff <= TOLERANCE && agree == n;
        all_ok &= ok;
        println!("{} image question logits: max diff {max_diff:.2e} | top token agrees {agree}/{n}", if ok { "PASS" } else { "FAIL" });
    } else {
        println!("     image question on {} weights, drift from f32: mean KL {:.2e} | top token agrees {agree}/{n}", variant.name(), kl_sum / n as f64);
    }

    // Our own picture loading against the processor's. Resizing filters
    // differ slightly between libraries, so this is a closeness check.
    let ours = vision.encode(&vision.load_pixels(&ref_dir.join("test_image_wide.png"))?)?.tokens;
    let theirs = vision.encode(&floats("image_wide_pixels.bin")?)?.tokens;
    let similarity = cosine(&ours, &theirs);
    let ok = similarity > 0.98;
    all_ok &= ok;
    println!("{} picture loading: image tokens {:.4} similar to the processor's (1 is identical)", if ok { "PASS" } else { "FAIL" }, similarity);
    Ok(all_ok)
}

/// Compare the chat template's output and its tokens with the reference.
fn check_chats(dir: &Path, tok: &Tokenizer, reference: &serde_json::Value) -> Result<bool> {
    let chats = reference["chats"].as_array().map(Vec::as_slice).unwrap_or_default();
    if chats.is_empty() {
        return Ok(true);
    }
    let template = Template::load(dir)?.ok_or("reference has chats but the model folder has no chat template")?;
    let mut all_ok = true;
    for c in chats {
        let messages: Vec<Message> = c["messages"]
            .as_array()
            .ok_or("prompts.json: chat without messages")?
            .iter()
            .map(|m| Message::new(m["role"].as_str().unwrap_or_default(), m["content"].as_str().unwrap_or_default()))
            .collect();
        let want_ids: Vec<u32> = serde_json::from_value(c["ids"].clone()).map_err(|e| format!("prompts.json: {e}"))?;
        let text = template.render(&messages, true)?;
        let (text_ok, ids_ok) = (Some(text.as_str()) == c["text"].as_str(), encode_templated(tok, &text)? == want_ids);
        all_ok &= text_ok && ids_ok;
        println!(
            "{} chat template: text {} | tokens {} | {} messages",
            if text_ok && ids_ok { "PASS" } else { "FAIL" },
            if text_ok { "match" } else { "DIFFER" },
            if ids_ok { "match" } else { "DIFFER" },
            messages.len(),
        );
    }
    Ok(all_ok)
}

/// KL divergence from the reference distribution to ours, in nats.
fn kl(want: &[f32], got: &[f32]) -> f64 {
    let log_probs = |x: &[f32]| -> Vec<f64> {
        let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let log_sum = x.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln() + max;
        x.iter().map(|&v| v as f64 - log_sum).collect()
    };
    let (p, q) = (log_probs(want), log_probs(got));
    p.iter().zip(&q).map(|(lp, lq)| lp.exp() * (lp - lq)).sum()
}

/// Largest allowed logit difference from the reference for the same weights.
/// The quantized references are made by tools/make_reference.py from the
/// values the quantizer stores, so quantized runs are held to the same limit.
const TOLERANCE: f32 = 1e-3;

fn read_logits(path: &Path, tokens: usize, vocab: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() != tokens * vocab * 4 {
        return Err(format!("{}: wrong size for {tokens} tokens", path.display()));
    }
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn check(dir: &Path, variant: Variant, ctx: usize) -> Result<bool> {
    let ref_dir = dir.join("reference");
    let text = std::fs::read_to_string(ref_dir.join("prompts.json"))
        .map_err(|e| format!("no reference in {}: {e}. Run tools/make_reference.py first", ref_dir.display()))?;
    let reference: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("prompts.json: {e}"))?;
    // Test models made of random weights have no tokenizer; their reference
    // gives token ids only.
    let tok = if dir.join("tokenizer.json").exists() { Some(tokenizer(dir)?) } else { None };
    let model = Model::load(dir, variant)?;
    let (d, vocab) = (model.cfg.hidden_size, model.cfg.vocab_size);

    let mut all_ok = match &tok {
        Some(tok) => check_chats(dir, tok, &reference)? & check_vision(dir, tok, &model, variant, ctx)?,
        None => true,
    };
    let name = variant.name();
    let (mut drift_kl, mut drift_agree, mut total) = (0f64, 0usize, 0usize);
    let (mut fast_diff, mut fast_kl, mut fast_agree) = (0f32, 0f64, 0usize);
    for (i, p) in reference["prompts"].as_array().ok_or("prompts.json: no prompts")?.iter().enumerate() {
        let prompt = p["text"].as_str().unwrap_or("(token ids only)");
        let ids: Vec<u32> = serde_json::from_value(p["ids"].clone()).map_err(|e| format!("prompts.json: {e}"))?;
        let ids_ok = match (&tok, p["text"].as_str()) {
            (Some(tok), Some(text)) => encode(tok, text)? == ids,
            _ => true,
        };
        let n = ids.len();
        let want = read_logits(&ref_dir.join(format!("logits_{name}_{i}.bin")), n, vocab)?;
        let full = read_logits(&ref_dir.join(format!("logits_f32_{i}.bin")), n, vocab)?;

        // Feed the reference ids, so a tokenizer mismatch is reported once and not twice.
        model.set_fast(false);
        let mut session = Session::new(&model, ctx);
        let (mut row, mut got) = (vec![0f32; d], vec![0f32; vocab]);
        let mut exact = Vec::with_capacity(n * vocab);
        let (mut max_diff, mut agree) = (0f32, 0usize);
        for (t, &id) in ids.iter().enumerate() {
            let (want, full) = (&want[t * vocab..][..vocab], &full[t * vocab..][..vocab]);
            model.embed_row(id, &mut row)?;
            session.step(&row, Some(&mut got))?;
            max_diff = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(max_diff, f32::max);
            agree += usize::from(argmax(&got) == argmax(want));
            drift_agree += usize::from(argmax(&got) == argmax(full));
            drift_kl += kl(full, &got);
            exact.extend_from_slice(&got);
        }
        total += n;

        // Same tokens again on the fast kernels, measured against the exact pass.
        if variant != Variant::F32 {
            model.set_fast(true);
            let mut session = Session::new(&model, ctx);
            for (t, &id) in ids.iter().enumerate() {
                let exact = &exact[t * vocab..][..vocab];
                model.embed_row(id, &mut row)?;
                session.step(&row, Some(&mut got))?;
                fast_diff = got.iter().zip(exact).map(|(a, b)| (a - b).abs()).fold(fast_diff, f32::max);
                fast_agree += usize::from(argmax(&got) == argmax(exact));
                fast_kl += kl(exact, &got);
            }
        }
        let ok = ids_ok && max_diff <= TOLERANCE && agree == n;
        all_ok &= ok;
        println!(
            "{} tokens {} | max logit diff {max_diff:.2e} | top token agrees {agree}/{n} | {prompt:?}",
            if ok { "PASS" } else { "FAIL" },
            if ids_ok { "match" } else { "DIFFER" },
        );
    }
    // Quality cost of the weight type, against full precision. Reported, not judged.
    println!(
        "{name} drift from f32: mean KL {:.2e} | top token agrees {drift_agree}/{total}",
        drift_kl / total.max(1) as f64
    );
    if variant != Variant::F32 {
        println!(
            "fast kernel drift from exact: max logit diff {fast_diff:.2e} | mean KL {:.2e} | top token agrees {fast_agree}/{total}",
            fast_kl / total.max(1) as f64
        );
    }
    Ok(all_ok)
}

/// Continue a prompt as plain text, through the same library an app would use.
fn run(dir: &Path, variant: Variant, fast: bool, ctx: usize, prompt: &str, options: engine::Options, cache: Option<&Path>) -> Result<bool> {
    let start = Instant::now();
    let mut engine = engine::Engine::load(dir, variant.name(), ctx, SMALL_CACHE.load(std::sync::atomic::Ordering::Relaxed))?;
    configure(engine.model(), fast);
    check_memory(engine.model(), ctx);
    engine.set_cache_limit(CACHE_MB.load(std::sync::atomic::Ordering::Relaxed) << 20);
    engine.set_cache_dir(cache)?;
    let load = start.elapsed().as_secs_f32();
    print!("{prompt}");
    let reply = engine.complete(prompt, &options, &mut |piece| {
        print!("{piece}");
        std::io::stdout().flush().ok();
        true
    })?;
    println!();
    eprintln!(
        "load {load:.2}s | prompt {} tokens ({} from cache), {:.1} tok/s | generated {} tokens, {:.1} tok/s",
        reply.prompt_tokens,
        reply.reused_tokens,
        (reply.prompt_tokens - reply.reused_tokens) as f32 / reply.prompt_seconds,
        reply.generated_tokens,
        reply.generated_tokens as f32 / reply.generate_seconds,
    );
    Ok(true)
}

/// Write down what is said in a sound file, using a Whisper model.
fn transcribe(dir: &Path, wav: &Path, variant: Variant, fast: bool, language: Option<&str>) -> Result<bool> {
    let start = Instant::now();
    let mut model = whisper::Whisper::load(dir, variant, language)?;
    model.kernel = match (fast, KERNEL.load(std::sync::atomic::Ordering::Relaxed)) {
        (false, _) => quant::Kernel::Exact,
        (true, 2) => quant::Kernel::Fast8,
        _ => quant::Kernel::Fast,
    };
    // A folder without a tokenizer (the test models) gets token ids printed.
    let tok = dir.join("tokenizer.json").exists().then(|| tokenizer(dir)).transpose()?;
    let samples = audio::read_wav(wav)?;
    let load = start.elapsed().as_secs_f32();
    let start = Instant::now();
    let ids = model.transcribe(&samples)?;
    match tok {
        Some(tok) => println!("{}", tok.decode(&ids, true).map_err(|e| format!("tokenizer: {e}"))?.trim()),
        None => println!("{}", ids.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(" ")),
    }
    let (sound, took) = (samples.len() as f32 / audio::RATE as f32, start.elapsed().as_secs_f32());
    eprintln!("load {load:.2}s | {sound:.1}s of sound in {took:.2}s, {:.1}x real time | {} tokens", sound / took, ids.len());
    Ok(true)
}

/// Read speed of memory, in bytes per second, using `threads` threads over a
/// buffer much larger than the CPU caches.
fn bandwidth(threads: usize, bytes: usize) -> f64 {
    let buf = vec![1u8; bytes];
    let best = (0..3)
        .map(|_| {
            let start = Instant::now();
            std::thread::scope(|scope| {
                for part in buf.chunks(bytes.div_ceil(threads)) {
                    scope.spawn(move || {
                        let sum = part
                            .chunks_exact(8)
                            .fold(0u64, |a, c| a.wrapping_add(u64::from_le_bytes(c.try_into().unwrap())));
                        std::hint::black_box(sum)
                    });
                }
            });
            start.elapsed().as_secs_f64()
        })
        .fold(f64::MAX, f64::min);
    bytes as f64 / best
}

/// Resident memory of this process in MB, or 0 when it cannot be read.
fn rss_mb() -> u64 {
    std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map_or(0, |kb| kb / 1024)
}

/// Tokens per second for reading `prompt` made-up tokens, then generating
/// `count` more. Uses made-up ids, so it needs no tokenizer.
fn speed(model: &Model, ctx: usize, prompt: usize, count: usize) -> Result<(f64, f64)> {
    let (d, vocab) = (model.cfg.hidden_size, model.cfg.vocab_size);
    let mut session = Session::new(model, ctx);
    let (mut row, mut logits) = (vec![0f32; d], vec![0f32; vocab]);
    let mut rows = vec![0f32; prompt * d];
    for (i, row) in rows.chunks_exact_mut(d).enumerate() {
        model.embed_row(((i * 7919 + 13) % vocab) as u32, row)?;
    }
    let start = Instant::now();
    session.prefill(&rows, Some(&mut logits))?;
    let prompt_tps = prompt as f64 / start.elapsed().as_secs_f64();
    let start = Instant::now();
    for _ in 0..count {
        model.embed_row(argmax(&logits) as u32, &mut row)?;
        session.step(&row, Some(&mut logits))?;
    }
    Ok((prompt_tps, count as f64 / start.elapsed().as_secs_f64()))
}

/// Measure generation speed at every thread count on this device and
/// remember the best one for this model and weight file.
///
/// The right count cannot be known ahead of time: it depends on how many
/// fast cores the device has, how busy it is, and how much of the work is
/// limited by memory instead of arithmetic. So it is measured. Each count is
/// tried `rounds` times and its best run kept, which filters out moments
/// when something else was using the machine. A smaller count within 3% of
/// the best is preferred: same speed for less power.
fn tune(dir: &Path, variant: Variant, fast: bool, ctx: usize, rounds: usize, text: Option<&str>, max_kl: f64, count: usize) -> Result<bool> {
    const PROMPT: usize = 16;
    const COUNT: usize = 48;
    if PROMPT + COUNT > ctx {
        return Err(format!("tuning needs a context of at least {} tokens", PROMPT + COUNT));
    }
    let mut model = Model::load(dir, variant)?;
    configure(&model, fast);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut results = Vec::new();
    for threads in 1..=cores {
        model.set_threads(threads);
        let mut best = 0f64;
        for _ in 0..rounds.max(1) {
            best = best.max(speed(&model, ctx, PROMPT, COUNT)?.1);
        }
        println!("{threads:>3} threads: {best:8.1} tok/s");
        results.push((threads, best));
    }
    let top = results.iter().map(|r| r.1).fold(0f64, f64::max);
    let (threads, tps) = *results.iter().find(|r| r.1 >= top * 0.97).expect("at least one thread count was measured");

    // Keep what was measured for this model's other weight files.
    let path = dir.join(model::TUNE_FILE);
    let mut saved: serde_json::Value =
        std::fs::read_to_string(&path).ok().and_then(|t| serde_json::from_str(&t).ok()).filter(serde_json::Value::is_object).unwrap_or_else(|| serde_json::json!({}));
    saved[variant.name()] = serde_json::json!({ "threads": threads, "tokens_per_second": tps, "cores": cores });

    // Prompt reading: f32 matrix products (the system's library on Apple
    // devices, the engine's own f32 kernel elsewhere) against the integer
    // kernels, whichever is faster here for these weights.
    {
        let tokens = (ctx - 1).min(256);
        model.set_threads(threads);
        let mut read = [0f64; 2];
        for (on, best) in [false, true].into_iter().zip(&mut read) {
            model.set_accelerate(on);
            for _ in 0..rounds.max(1) {
                *best = best.max(speed(&model, ctx, tokens, 1)?.0);
            }
        }
        let take = read[1] > read[0] * 1.1;
        model.set_accelerate(take);
        println!("prompt reading: f32 products {:.1} tok/s against integer kernels {:.1}: {}", read[1], read[0], if take { "taken" } else { "not taken" });
        saved[variant.name()]["accelerate"] = serde_json::json!(take);
    }

    // Kernel: 8-bit inputs read prompts about twice as fast but change the
    // output. Take them only when the change, measured on the given text
    // against exact arithmetic on the same weights, stays under the budget.
    if let (Some(text), true) = (text, fast && variant != Variant::F32) {
        const LONG: usize = 64;
        model.set_threads(threads);
        let ids = text_ids(dir, text, count)?;
        model.set_kernel(quant::Kernel::Exact);
        let want = all_logits(&model, &ids)?;
        model.set_kernel(quant::Kernel::Fast8);
        let (kl, agree) = compare(&want, &all_logits(&model, &ids)?, model.cfg.vocab_size);
        let mut read = [0f64; 2];
        for (kernel, best) in [quant::Kernel::Fast, quant::Kernel::Fast8].into_iter().zip(&mut read) {
            model.set_kernel(kernel);
            for _ in 0..rounds.max(1) {
                *best = best.max(speed(&model, ctx.max(LONG + 1), LONG, 1)?.0);
            }
        }
        let take = kl <= max_kl && read[1] > read[0] * 1.05;
        println!(
            "8-bit inputs: prompt {:.1} tok/s against {:.1}; drift KL {kl:.2e}, top token agrees {agree}/{} (budget {max_kl:.0e}): {}",
            read[1],
            read[0],
            ids.len(),
            if take { "taken" } else { "not taken" }
        );
        saved[variant.name()]["kernel"] = serde_json::json!(if take { "fast8" } else { "fast" });
        saved[variant.name()]["fast8_kl"] = serde_json::json!(kl);
    }
    std::fs::write(&path, format!("{saved:#}\n")).map_err(|e| format!("{}: {e}", path.display()))?;
    println!("best: {threads} threads at {tps:.1} tok/s, saved to {}; used from now on for these weights", path.display());
    Ok(true)
}

/// Time a fixed workload and compare it with what memory speed allows.
/// Uses made-up token ids, so it needs no tokenizer and the text is meaningless;
/// only the timings matter. Appends one JSON line to `history`.
fn bench(
    dir: &Path,
    variant: Variant,
    fast: bool,
    ctx: usize,
    count: usize,
    history: &Path,
    bw_bytes: usize,
) -> Result<bool> {
    // DINO_BENCH_PROMPT changes the prompt length, for profiling.
    let prompt_len: usize = std::env::var("DINO_BENCH_PROMPT").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    #[allow(non_snake_case)]
    let PROMPT = prompt_len;
    if PROMPT + count > ctx {
        return Err(format!("{PROMPT} prompt tokens plus {count} generated do not fit a context of {ctx}"));
    }
    let start = Instant::now();
    let model = Model::load(dir, variant)?;
    configure(&model, fast);
    let load = start.elapsed().as_secs_f64();
    let (prompt_tps, gen_tps) = speed(&model, ctx, PROMPT, count)?;

    // Read memory use before the bandwidth test, which allocates its own buffer.
    let rss = rss_mb();
    let bytes_per_token = model.bytes_per_token();
    let bw = bandwidth(model.threads(), bw_bytes);
    let ceiling = bw / bytes_per_token as f64;
    println!("load                {load:.2} s");
    println!("prompt              {prompt_tps:.1} tok/s for {PROMPT} tokens (first pass, includes reading weights from disk)");
    println!("generation          {gen_tps:.1} tok/s on {} threads", model.threads());
    println!("weights per token   {:.1} MB", bytes_per_token as f64 / 1e6);
    println!("cache per token     {:.1} KB", model.cache_bytes_per_token() as f64 / 1e3);
    if model.cfg.num_experts > 0 {
        let (guesses, hits) = model.lookahead_stats();
        match (model.expert_streaming(), guesses) {
            (true, g) if g > 0 => println!("experts             read ahead; next-layer guesses right {:.0}% of the time", hits as f64 / g as f64 * 100.0),
            (true, _) => println!("experts             read ahead"),
            (false, _) => println!("experts             read on use (file fits this device's memory comfortably)"),
        }
    }
    println!("memory bandwidth    {:.1} GB/s", bw / 1e9);
    println!("speed ceiling       {ceiling:.1} tok/s, generation is at {:.0}% of it", gen_tps / ceiling * 100.0);
    println!("resident memory     {rss} MB");

    let line = serde_json::json!({
        "unix_time": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |t| t.as_secs()),
        "model": dir.display().to_string(),
        "weights": variant.file(),
        "kernel": if fast { "fast" } else { "exact" },
        "threads": model.threads(),
        "load_s": load,
        "prompt_tps": prompt_tps,
        "gen_tps": gen_tps,
        "bytes_per_token": bytes_per_token,
        "bandwidth_bytes_per_s": bw,
        "ceiling_tps": ceiling,
        "rss_mb": rss,
    });
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(history)
        .map_err(|e| format!("{}: {e}", history.display()))?;
    writeln!(file, "{line}").map_err(|e| format!("{}: {e}", history.display()))?;
    Ok(true)
}

/// Talk to a chat model, through the same library an app would use.
#[allow(clippy::too_many_arguments)]
/// Files of a Hugging Face model this engine reads, and whether a model
/// cannot run without each.
const MODEL_FILES: [(&str, bool); 9] = [
    ("config.json", true),
    ("tokenizer.json", true),
    ("tokenizer_config.json", false),
    ("chat_template.json", false),
    ("chat_template.jinja", false),
    ("generation_config.json", false),
    ("special_tokens_map.json", false),
    ("preprocessor_config.json", false),
    ("model.safetensors", true),
];

/// The small files of an image pipeline (Krea 2), and whether each is needed.
const PIPELINE_FILES: [(&str, bool); 7] = [
    ("scheduler/scheduler_config.json", true),
    ("tokenizer/tokenizer.json", true),
    ("tokenizer/tokenizer_config.json", false),
    ("tokenizer/chat_template.jinja", false),
    ("text_encoder/config.json", true),
    ("transformer/config.json", true),
    ("vae/config.json", true),
];

/// Where a model file lives, or an error if `repo` is not `owner/name`.
/// The name goes into a URL and a folder name, so only plain characters pass.
fn model_url(repo: &str, file: &str) -> Result<String> {
    let plain = |part: &str| !part.is_empty() && !part.starts_with('.') && part.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
    match repo.split_once('/') {
        Some((owner, name)) if plain(owner) && plain(name) => Ok(format!("https://huggingface.co/{owner}/{name}/resolve/main/{file}")),
        _ => Err(format!("{repo}: a model is named owner/name, as on huggingface.co")),
    }
}

/// Which precision suits a model of `weights` weights on a device with
/// `memory` bytes, and a line saying why. Half the memory is left for the
/// system, other programs and the conversation: a model that does not stay
/// in memory is read from disk again for every token.
fn fitting(weights: u64, memory: Option<u64>) -> (Variant, String) {
    let gb = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    // 8.5 and 4.5 bits per weight.
    let (q8, q4) = (weights * 17 / 16, weights * 9 / 16);
    let Some(memory) = memory else { return (Variant::Q(Bits::Q8), "could not read this device's memory; using 8-bit weights".into()) };
    if q8 <= memory / 2 {
        (Variant::Q(Bits::Q8), format!("8-bit weights ({:.1} GB) fit this device's {:.0} GB comfortably", gb(q8), gb(memory)))
    } else if q4 <= memory / 2 {
        (Variant::Q(Bits::Q4), format!("8-bit weights ({:.1} GB) are large for this device's {:.0} GB; using 4-bit ({:.1} GB), which loses some quality", gb(q8), gb(memory), gb(q4)))
    } else {
        (Variant::Q(Bits::Q4), format!("warning: even 4-bit weights ({:.1} GB) are large for this device's {:.0} GB; expect it to be slow. A smaller model will serve better", gb(q4), gb(memory)))
    }
}

/// The Hugging Face access token to send, if one is set. It is written into
/// a curl config line, so anything but the plain characters real tokens are
/// made of is refused rather than passed along.
fn hub_token(value: Option<String>) -> Result<Option<String>> {
    match value.map(|v| v.trim().to_string()).filter(|v| !v.is_empty()) {
        None => Ok(None),
        // Access tokens are short; tokens saved by `hf auth login` can be
        // long dotted ones. Either way nothing that could end the header.
        Some(v) if v.len() <= 4096 && v.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')) => Ok(Some(v)),
        Some(_) => Err("HF_TOKEN does not look like an access token (letters, digits, _ - and . only)".into()),
    }
}

/// Weight file names listed in a model's index, sorted. The names come from
/// the network and become file paths, so only the expected form passes.
fn shard_names(index: &str, stem: &str) -> Result<Vec<String>> {
    let index: serde_json::Value = serde_json::from_str(index).map_err(|e| format!("weight index: {e}"))?;
    let map = index["weight_map"].as_object().filter(|m| !m.is_empty()).ok_or("weight index lists no files")?;
    let mut names = std::collections::BTreeSet::new();
    for file in map.values() {
        let name = file.as_str().unwrap_or("");
        let middle = name.strip_prefix(stem).and_then(|n| n.strip_prefix('-')).and_then(|n| n.strip_suffix(".safetensors"));
        if !middle.is_some_and(|m| !m.is_empty() && m.bytes().all(|b| b.is_ascii_digit() || b == b'-' || b == b'o' || b == b'f')) {
            return Err(format!("weight index names an unexpected file: {name:?}"));
        }
        names.insert(name.to_string());
    }
    Ok(names.into_iter().collect())
}

/// Download a model from Hugging Face and quantize it, ready to run.
/// Files already present are kept, and a stopped download resumes.
// ponytail: downloads by running curl, which every Mac and Linux has; a
// built-in client would add a TLS stack to the engine.
fn pull(repo: &str, into: &Path, variant: Option<Variant>, text: Option<&str>) -> Result<bool> {
    model_url(repo, "")?;
    let dir = into.join(repo.split_once('/').map_or(repo, |(_, name)| name));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    // HF_TOKEN, else the token `hf auth login` saved.
    let saved = || std::env::var("HOME").ok().and_then(|home| std::fs::read_to_string(Path::new(&home).join(".cache/huggingface/token")).ok());
    let token = hub_token(std::env::var("HF_TOKEN").ok().or_else(saved))?;
    // Download one file unless it is already here; false if the site has none.
    let fetch = |file: &str| -> Result<bool> {
        let path = dir.join(file);
        if path.exists() {
            return Ok(true);
        }
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        }
        let part = dir.join(format!("{file}.part"));
        eprintln!("downloading {file}");
        let mut curl = std::process::Command::new("curl");
        // A progress bar only helps someone watching; in a log it is
        // thousands of redrawn lines.
        use std::io::IsTerminal;
        let progress = if std::io::stderr().is_terminal() { "--progress-bar" } else { "--silent" };
        curl.args(["--fail", "--location", "--retry", "3", "--continue-at", "-", progress, "--output"]).arg(&part).arg(model_url(repo, file)?);
        // A login token goes to curl on its standard input, never on its
        // command line, where other programs on the machine could read it.
        // curl does not pass the header on when the site redirects elsewhere.
        if token.is_some() {
            curl.args(["--config", "-"]).stdin(std::process::Stdio::piped());
        }
        let mut child = curl.spawn().map_err(|e| format!("could not run curl: {e}"))?;
        if let (Some(token), Some(mut stdin)) = (&token, child.stdin.take()) {
            // If curl has already gone, its exit status below says why.
            let _ = writeln!(stdin, "header = \"Authorization: Bearer {token}\"");
        }
        let status = child.wait().map_err(|e| format!("could not run curl: {e}"))?;
        if status.success() {
            std::fs::rename(&part, &path).map_err(|e| format!("{}: {e}", path.display()))?;
        } else {
            let _ = std::fs::remove_file(&part);
        }
        Ok(status.success())
    };
    let missing = |file: &str| {
        let hint = if token.is_some() { "your token may lack access to it" } else { "if it needs a login, accept its terms on huggingface.co and set HF_TOKEN to an access token" };
        format!("could not download {file} from {repo}. Check the name; {hint}")
    };
    // An image pipeline as diffusers lays it out: one folder per part.
    if fetch("model_index.json")? {
        for (file, required) in PIPELINE_FILES {
            if !fetch(file)? && required {
                return Err(missing(file));
            }
        }
        // Weights in one file, or in pieces listed by an index. Only Krea's
        // own parts are fetched: its repo also holds a 26 GB single-file
        // copy of the transformer that the engine does not read.
        let fetch_weights = |folder: &str, stem: &str| -> Result<Vec<PathBuf>> {
            if fetch(&format!("{folder}/{stem}.safetensors"))? {
                return Ok(vec![]);
            }
            let index = format!("{folder}/{stem}.safetensors.index.json");
            if !fetch(&index)? {
                return Err(missing(&format!("{folder}/{stem}.safetensors")));
            }
            let text = std::fs::read_to_string(dir.join(&index)).map_err(|e| format!("{index}: {e}"))?;
            let mut paths = vec![];
            for shard in shard_names(&text, stem)? {
                let file = format!("{folder}/{shard}");
                if !fetch(&file)? {
                    return Err(missing(&file));
                }
                paths.push(dir.join(file));
            }
            Ok(paths)
        };
        let encoder = fetch_weights("text_encoder", "model")?;
        if !encoder.is_empty() {
            weights::merge_consuming(&encoder, &dir.join("text_encoder").join(Variant::F32.file()))?;
        }
        fetch_weights("vae", "diffusion_pytorch_model")?;
        // prepare_pipeline joins the transformer's pieces.
        fetch_weights("transformer", "diffusion_pytorch_model")?;
        let variant = variant.unwrap_or(Variant::Q(Bits::Q4));
        if variant == Variant::F32 {
            println!("ready: dino imagine {} \"a red fox in snow\"", dir.display());
            return Ok(true);
        }
        return prepare_pipeline(&dir, variant);
    }
    for (file, required) in MODEL_FILES {
        if fetch(file)? || !required {
            continue; // not every model has every optional file
        }
        if file != "model.safetensors" {
            return Err(missing(file));
        }
        // Large models keep their weights in several files, listed in an
        // index. Fetch each and join them into the one file the engine reads.
        const INDEX: &str = "model.safetensors.index.json";
        if !fetch(INDEX)? {
            return Err(missing(file));
        }
        let index = std::fs::read_to_string(dir.join(INDEX)).map_err(|e| format!("{INDEX}: {e}"))?;
        let shards = shard_names(&index, "model")?;
        for shard in &shards {
            if !fetch(shard)? {
                return Err(missing(shard));
            }
        }
        let paths: Vec<PathBuf> = shards.iter().map(|s| dir.join(s)).collect();
        eprintln!("joining {} weight files", paths.len());
        // The joined file holds everything; each piece goes once copied.
        weights::merge_consuming(&paths, &dir.join(file))?;
    }
    let variant = match variant {
        Some(variant) => variant,
        None => {
            let weights: u64 = weights::Weights::open(&dir.join(Variant::F32.file()))?.shapes().iter().map(|(_, shape)| shape.iter().product::<usize>() as u64).sum();
            let (variant, note) = fitting(weights, pool::physical_memory());
            println!("{note}");
            variant
        }
    };
    if variant != Variant::F32 && !dir.join(variant.file()).exists() {
        // Text like what the model will see tells the quantizer which
        // inputs matter; most useful at 4 bits and below.
        if let Some(text) = text {
            calibrate_file(&dir, Variant::F32, text, 4096, 2048)?;
        }
        quantize(&dir, variant, &[])?;
    }
    println!("ready. Try:\n  dino chat {0} --weights {1}\n  dino serve {0} --weights {1}\n  dino tune {0} --weights {1}    (once, to fit this device)", dir.display(), variant.name());
    Ok(true)
}

/// Answer chat requests from other programs on this device over HTTP.
fn serve(dir: &Path, variant: Variant, fast: bool, ctx: usize, defaults: engine::Options, random_seed: bool, cache: Option<&Path>, addr: &str) -> Result<bool> {
    let small_cache = SMALL_CACHE.load(std::sync::atomic::Ordering::Relaxed);
    let mut engine = engine::Engine::load(dir, variant.name(), ctx, small_cache)?;
    configure(engine.model(), fast);
    check_memory(engine.model(), ctx);
    engine.set_cache_limit(CACHE_MB.load(std::sync::atomic::Ordering::Relaxed) << 20);
    engine.set_cache_dir(cache)?;
    let listener = std::net::TcpListener::bind(addr).map_err(|e| format!("{addr}: {e}"))?;
    let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("model").to_string();
    eprintln!("serving {name} ({}) at http://{addr}/v1  (stop with ctrl-c)", variant.name());
    if !addr.starts_with("127.0.0.1:") && !addr.starts_with("localhost:") {
        eprintln!("warning: listening beyond this machine; anyone who can reach {addr} can use the model. There is no password.");
    }
    let chat_ready = engine.has_chat_template();
    server::serve(listener, &name, &defaults, random_seed, &mut |job, options, on_text| match job {
        server::Job::Chat(_) if !chat_ready => Err("this model has no chat template; use /v1/completions".into()),
        server::Job::Chat(messages) => engine.chat(messages, options, on_text),
        server::Job::Complete(prompt) => engine.complete(prompt, options, on_text),
    })?;
    Ok(true)
}

fn chat(
    dir: &Path,
    variant: Variant,
    fast: bool,
    ctx: usize,
    options: engine::Options,
    system: Option<&str>,
    one_shot: Option<&str>,
    pictures: &[&Path],
    cache: Option<&Path>,
) -> Result<bool> {
    let small_cache = SMALL_CACHE.load(std::sync::atomic::Ordering::Relaxed);
    let mut engine = engine::Engine::load(dir, variant.name(), ctx, small_cache)?;
    configure(engine.model(), fast);
    check_memory(engine.model(), ctx);
    engine.set_cache_limit(CACHE_MB.load(std::sync::atomic::Ordering::Relaxed) << 20);
    engine.set_cache_dir(cache)?;
    if !engine.has_chat_template() {
        return Err("this model has no chat template; use dino run for plain completion".into());
    }
    if !pictures.is_empty() {
        let start = Instant::now();
        let tokens = engine.attach_pictures(pictures)?;
        eprintln!("[{} picture(s) encoded in {:.2}s as {tokens} tokens]", pictures.len(), start.elapsed().as_secs_f32());
    }
    let mut messages: Vec<Message> = system.map(|s| vec![Message::new("system", s)]).unwrap_or_default();
    let mut lines = std::io::stdin().lines();
    let mut asked = false;
    loop {
        let user = match one_shot {
            Some(text) if !asked => text.to_string(),
            Some(_) => break,
            None => {
                eprint!("> ");
                match lines.next() {
                    Some(Ok(line)) if !line.trim().is_empty() => line,
                    _ => break,
                }
            }
        };
        asked = true;
        messages.push(Message::new("user", &user));
        let reply = engine.chat(&messages, &options, &mut |piece| {
            print!("{piece}");
            std::io::stdout().flush().ok();
            true
        })?;
        println!();
        if reply.closed_early {
            eprintln!("[length limit reached: the JSON was completed with the shortest valid ending]");
        }
        if reply.dropped_messages > 0 {
            eprintln!("[context full: left out the {} oldest messages]", reply.dropped_messages);
        }
        eprintln!(
            "[prompt {} tokens, {} reused, {:.1} tok/s | reply {} tokens, {:.1} tok/s]",
            reply.prompt_tokens,
            reply.reused_tokens,
            (reply.prompt_tokens - reply.reused_tokens) as f32 / reply.prompt_seconds,
            reply.generated_tokens,
            reply.generated_tokens as f32 / reply.generate_seconds,
        );
        messages.push(Message::new("assistant", &reply.text));
    }
    Ok(true)
}

/// Tokens per pass when comparing two weight files.
const DRIFT_WINDOW: usize = 128;

/// Logits of `model` after every token of `ids`, `[tokens, vocab]`.
fn all_logits(model: &Model, ids: &[u32]) -> Result<Vec<f32>> {
    let vocab = model.cfg.vocab_size;
    let mut row = vec![0f32; model.cfg.hidden_size];
    let mut out = vec![0f32; ids.len() * vocab];
    for (pass, chunk) in ids.chunks(DRIFT_WINDOW).zip(out.chunks_mut(DRIFT_WINDOW * vocab)) {
        let mut session = Session::new(model, DRIFT_WINDOW);
        for (&id, logits) in pass.iter().zip(chunk.chunks_mut(vocab)) {
            model.embed_row(id, &mut row)?;
            session.step(&row, Some(logits))?;
        }
    }
    Ok(out)
}

/// Mean KL divergence from `want` to `got`, and how many top tokens agree.
fn compare(want: &[f32], got: &[f32], vocab: usize) -> (f64, usize) {
    let n = (want.len() / vocab).max(1);
    let pairs = || want.chunks_exact(vocab).zip(got.chunks_exact(vocab));
    (pairs().map(|(w, g)| kl(w, g)).sum::<f64>() / n as f64, pairs().filter(|(w, g)| argmax(w) == argmax(g)).count())
}

fn text_ids(dir: &Path, text: &str, count: usize) -> Result<Vec<u32>> {
    let content = std::fs::read_to_string(text).map_err(|e| format!("{text}: {e}"))?;
    let mut ids = encode(&tokenizer(dir)?, &content)?;
    ids.truncate(count);
    if ids.is_empty() {
        return Err(format!("{text} has no tokens"));
    }
    Ok(ids)
}

/// Run the same text through two weight files of one model and report how far
/// the second strays from the first: mean KL divergence of the next-token
/// distribution, and how often the most likely token is the same.
/// Needs no Python: the reference is this engine on the other weights.
fn drift(dir: &Path, variant: Variant, against: Variant, fast: bool, text: &str, count: usize) -> Result<bool> {
    let ids = text_ids(dir, text, count)?;
    let (base, test) = (Model::load(dir, against)?, Model::load(dir, variant)?);
    configure(&test, fast);
    let (kl, agree) = compare(&all_logits(&base, &ids)?, &all_logits(&test, &ids)?, base.cfg.vocab_size);
    println!(
        "{} against {}: mean KL {kl:.3e} | top token agrees {agree}/{} ({:.1}%) | {:.1} MB against {:.1} MB per token",
        variant.name(),
        against.name(),
        ids.len(),
        agree as f64 / ids.len() as f64 * 100.0,
        test.bytes_per_token() as f64 / 1e6,
        base.bytes_per_token() as f64 / 1e6,
    );
    Ok(true)
}

/// Kinds of matrix that are measured and chosen as a group.
const MATRIX_KINDS: [&str; 8] = ["embed_tokens", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

/// Choose which kinds of matrix can drop to 4 bits by measuring, not guessing.
///
/// Starting from everything at 8 bits, each kind is put at 4 bits on its own
/// and the drift from full precision is measured on `text`. Kinds are then
/// moved to 4 bits in order of drift added per megabyte saved, for as long as
/// the total stays under `max_kl`. Measured costs added up to the cost of
/// doing all at once on a real model, which is what makes this greedy choice sound.
fn tune_mix(dir: &Path, text: &str, max_kl: f64, count: usize) -> Result<bool> {
    let ids = text_ids(dir, text, count)?;
    let full = Model::load(dir, Variant::F32)?;
    let vocab = full.cfg.vocab_size;
    let want = all_logits(&full, &ids)?;
    drop(full);
    let measure = |q4: &[&str]| -> Result<(f64, usize, usize)> {
        quantize_quiet(dir, Variant::Mix, q4)?;
        let model = Model::load(dir, Variant::Mix)?;
        let (kl, agree) = compare(&want, &all_logits(&model, &ids)?, vocab);
        Ok((kl, agree, model.bytes_per_token()))
    };

    let (base_kl, _, base_bytes) = measure(&[])?;
    println!("all at 8 bits: KL {base_kl:.3e}, {:.1} MB per token", base_bytes as f64 / 1e6);
    let mut costs = Vec::new();
    for kind in MATRIX_KINDS {
        let (kl, _, bytes) = measure(&[kind])?;
        if bytes < base_bytes {
            let (added, saved) = ((kl - base_kl).max(0.0), (base_bytes - bytes) as f64 / 1e6);
            println!("  {kind:<13} at 4 bits: adds KL {added:.3e}, saves {saved:.1} MB");
            costs.push((kind, added, saved));
        }
    }
    costs.sort_by(|a, b| (a.1 / a.2).total_cmp(&(b.1 / b.2)));
    let mut chosen = Vec::new();
    let mut expected = base_kl;
    for (kind, added, _) in costs {
        if expected + added <= max_kl {
            expected += added;
            chosen.push(kind);
        }
    }
    let (kl, agree, bytes) = measure(&chosen)?;
    println!(
        "chosen at 4 bits: {} | expected KL {expected:.3e}, measured {kl:.3e} | top token agrees {agree}/{} | {:.1} MB per token",
        if chosen.is_empty() { "none".to_string() } else { chosen.join(",") },
        ids.len(),
        bytes as f64 / 1e6,
    );
    println!("wrote {}", dir.join(Variant::Mix.file()).display());
    Ok(true)
}
