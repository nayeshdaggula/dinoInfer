//! C interface, declared in `include/dino.h`. Lets Swift, Kotlin, C and
//! anything else that can call C use the engine.
//!
//! Every function catches panics and reports failure through its return
//! value; the reason is available from `dino_last_error`.

use crate::chat::Message;
use crate::engine::{Engine, Options};
use std::cell::RefCell;
use std::ffi::{c_char, c_float, c_int, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn fail(message: String) {
    let clean = message.replace('\0', " ");
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(clean).unwrap_or_default());
}

/// Run `f`, turning an error or a panic into `on_error` plus a stored message.
fn guard<T>(on_error: T, f: impl FnOnce() -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value)) => {
            // A success clears the reason left by an earlier failure.
            LAST_ERROR.with(|e| *e.borrow_mut() = CString::default());
            value
        }
        Ok(Err(message)) => {
            fail(message);
            on_error
        }
        Err(_) => {
            fail("internal error".into());
            on_error
        }
    }
}

/// Borrow a C string as text. SAFETY: `p` must be null or a valid C string.
unsafe fn text<'a>(p: *const c_char, what: &str) -> Result<&'a str, String> {
    if p.is_null() {
        return Err(format!("{what} is null"));
    }
    unsafe { CStr::from_ptr(p) }.to_str().map_err(|_| format!("{what} is not valid UTF-8"))
}

/// Called with each piece of generated text; returns 0 to stop.
pub type OnText = Option<unsafe extern "C" fn(text: *const c_char, user: *mut c_void) -> c_int>;

/// The engine's sampling settings with this call's length and temperature.
fn options(engine: &Engine, max_tokens: c_int, temperature: c_float) -> Options {
    Options { max_tokens: max_tokens.max(0) as usize, temperature, ..engine.defaults.clone() }
}

/// Pass pieces of text to the C callback, when there is one.
fn forward(on_text: OnText, user: *mut c_void) -> impl FnMut(&str) -> bool {
    move |piece: &str| match (on_text, CString::new(piece.replace('\0', " "))) {
        // SAFETY: the caller supplied this function and its `user` value.
        (Some(f), Ok(piece)) => unsafe { f(piece.as_ptr(), user) != 0 },
        _ => true,
    }
}

/// Load a model. Returns null on failure.
///
/// # Safety
/// `model_dir` and `weights` must be valid C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dino_load(model_dir: *const c_char, weights: *const c_char, context: c_int, small_cache: c_int) -> *mut Engine {
    guard(std::ptr::null_mut(), || {
        let (dir, weights) = unsafe { (text(model_dir, "model_dir")?, text(weights, "weights")?) };
        let engine = Engine::load(Path::new(dir), weights, context.max(0) as usize, small_cache != 0)?;
        Ok(Box::into_raw(Box::new(engine)))
    })
}

/// Free an engine from `dino_load`. Null is ignored.
///
/// # Safety
/// `engine` must come from `dino_load` and not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dino_free(engine: *mut Engine) {
    if !engine.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(engine) });
            Ok(())
        });
    }
}

/// Continue `prompt` as plain text. Returns the number of bytes of text
/// generated, or -1 on failure.
///
/// # Safety
/// `engine` must be a live engine; `prompt` a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dino_complete(
    engine: *mut Engine,
    prompt: *const c_char,
    max_tokens: c_int,
    temperature: c_float,
    on_text: OnText,
    user: *mut c_void,
) -> c_int {
    guard(-1, || {
        let engine = unsafe { engine.as_mut() }.ok_or("engine is null")?;
        let prompt = unsafe { text(prompt, "prompt")? };
        let out = engine.complete(prompt, &options(engine, max_tokens, temperature), &mut forward(on_text, user))?;
        Ok(out.text.len().min(c_int::MAX as usize) as c_int)
    })
}

/// Reply to a conversation of `count` messages given as parallel arrays of
/// roles ("system", "user", "assistant") and contents. Returns the number of
/// bytes of text generated, or -1 on failure.
///
/// # Safety
/// `engine` must be a live engine; `roles` and `contents` must each point to
/// `count` valid C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dino_chat(
    engine: *mut Engine,
    roles: *const *const c_char,
    contents: *const *const c_char,
    count: c_int,
    max_tokens: c_int,
    temperature: c_float,
    on_text: OnText,
    user: *mut c_void,
) -> c_int {
    guard(-1, || {
        let engine = unsafe { engine.as_mut() }.ok_or("engine is null")?;
        if roles.is_null() || contents.is_null() || count <= 0 {
            return Err("a conversation needs at least one message".into());
        }
        let messages = (0..count as usize)
            .map(|i| unsafe { Ok(Message::new(text(*roles.add(i), "role")?, text(*contents.add(i), "content")?)) })
            .collect::<Result<Vec<_>, String>>()?;
        let out = engine.chat(&messages, &options(engine, max_tokens, temperature), &mut forward(on_text, user))?;
        Ok(out.text.len().min(c_int::MAX as usize) as c_int)
    })
}

/// Set how tokens are chosen in later calls. `top_p` 1 and `top_k` 0 keep
/// every token in play; `repeat_penalty` above 1 discourages repeating
/// recent tokens, 1 turns that off. Returns 0, or -1 on failure.
///
/// # Safety
/// `engine` must be a live engine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dino_set_sampling(engine: *mut Engine, top_p: c_float, top_k: c_int, repeat_penalty: c_float, seed: u64) -> c_int {
    guard(-1, || {
        let engine = unsafe { engine.as_mut() }.ok_or("engine is null")?;
        if !(top_p > 0.0 && top_p <= 1.0) || top_k < 0 || !(repeat_penalty >= 1.0) {
            return Err("top_p must be in (0, 1], top_k at least 0, repeat_penalty at least 1".into());
        }
        engine.defaults = Options { top_p, top_k: top_k as usize, repeat_penalty, seed, ..engine.defaults.clone() };
        Ok(0)
    })
}

/// Keep finished work in a folder between runs: the state after each prompt
/// and the encoding of each picture. Null turns this off. The folder is kept
/// under `max_megabytes` by deleting the least recently used files; 0 keeps
/// the default of 1024. Returns 0, or -1 on failure.
///
/// # Safety
/// `engine` must be a live engine; `dir` null or a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dino_set_cache_dir(engine: *mut Engine, dir: *const c_char, max_megabytes: c_int) -> c_int {
    guard(-1, || {
        let engine = unsafe { engine.as_mut() }.ok_or("engine is null")?;
        let dir = if dir.is_null() { None } else { Some(Path::new(unsafe { text(dir, "dir")? })) };
        if max_megabytes > 0 {
            engine.set_cache_limit((max_megabytes as u64) << 20);
        }
        engine.set_cache_dir(dir)?;
        Ok(0)
    })
}

/// Non-zero makes later calls produce only a valid JSON object or array and
/// stop when it is complete. Returns 0, or -1 on failure.
///
/// # Safety
/// `engine` must be a live engine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dino_set_json(engine: *mut Engine, on: c_int) -> c_int {
    guard(-1, || {
        let engine = unsafe { engine.as_mut() }.ok_or("engine is null")?;
        engine.defaults.json = on != 0;
        Ok(0)
    })
}

/// Read and encode `count` picture files (png or jpeg) for the conversation.
/// They go with the first user message of later `dino_chat` calls. A count of
/// 0 removes them. Returns the tokens the pictures take, or -1 on failure.
///
/// # Safety
/// `engine` must be a live engine; `paths` must point to `count` valid C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dino_attach_pictures(engine: *mut Engine, paths: *const *const c_char, count: c_int) -> c_int {
    guard(-1, || {
        let engine = unsafe { engine.as_mut() }.ok_or("engine is null")?;
        if count > 0 && paths.is_null() {
            return Err("paths is null".into());
        }
        let paths = (0..count.max(0) as usize)
            .map(|i| unsafe { text(*paths.add(i), "path") }.map(Path::new))
            .collect::<Result<Vec<_>, String>>()?;
        Ok(engine.attach_pictures(&paths)?.min(c_int::MAX as usize) as c_int)
    })
}

/// Why the last call on this thread failed; empty if it succeeded. Valid
/// until the next call on the same thread.
#[unsafe(no_mangle)]
pub extern "C" fn dino_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}
