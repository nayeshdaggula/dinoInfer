//! A small local HTTP server speaking the chat-completions format most apps
//! and libraries already use, so they can talk to a model on this device.
//!
//!   GET  /health
//!   GET  /v1/models
//!   POST /v1/chat/completions   {"messages": [...], "stream": true, "tools": [...], ...}
//!   POST /v1/completions        {"prompt": "...", ...}
//!
//! Standard library only. One request is served at a time: there is one
//! model and it uses every core, so a second request would only slow the
//! first.
// ponytail: one request at a time, others wait in the listen queue; add a
// queue with cancellation if several apps share one server.
//!
//! No cross-origin headers are sent, on purpose: with them, any web page
//! open in a browser on this machine could use the model unasked.

use crate::chat::Message;
use crate::engine::{Options, Reply};
use crate::weights::Result;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

/// Largest request body accepted. A full context of text is far smaller.
const MAX_BODY: usize = 4 << 20;
/// Largest request line plus headers accepted.
const MAX_HEAD: usize = 16 << 10;
/// How long a client may take to send its request.
const READ_TIMEOUT: Duration = Duration::from_secs(30);

/// What a request asks the model to do.
pub enum Job {
    Chat(Vec<Message>),
    Complete(String),
}

/// Runs a job, handing each piece of text to the callback as it is made.
/// The callback returns false to stop early.
pub type Generate<'a> = dyn FnMut(&Job, &Options, &mut dyn FnMut(&str) -> bool) -> Result<Reply> + 'a;

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

/// An error with the HTTP status it should be reported under.
struct Refusal(u16, String);

fn bad(message: impl Into<String>) -> Refusal {
    Refusal(400, message.into())
}

fn read_request(stream: &mut impl Read) -> std::result::Result<Request, Refusal> {
    let mut reader = BufReader::new(stream.take((MAX_HEAD + MAX_BODY) as u64));
    let mut head = Vec::new();
    // Lines until the empty one that ends the headers.
    loop {
        let before = head.len();
        let read = reader.read_until(b'\n', &mut head).map_err(|e| bad(format!("reading request: {e}")))?;
        if read == 0 {
            return Err(bad("request ended before its headers did"));
        }
        if head.len() > MAX_HEAD {
            return Err(Refusal(431, "request headers too large".into()));
        }
        if matches!(&head[before..], b"\r\n" | b"\n") {
            break;
        }
    }
    let head = String::from_utf8_lossy(&head).into_owned();
    let mut lines = head.lines();
    let mut first = lines.next().unwrap_or("").split_whitespace();
    let (method, path) = (first.next().unwrap_or("").to_string(), first.next().unwrap_or("").to_string());
    let mut length = 0usize;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().map_err(|_| bad("content-length is not a number"))?;
            } else if name.eq_ignore_ascii_case("transfer-encoding") {
                return Err(Refusal(501, "chunked request bodies are not supported; send content-length".into()));
            }
        }
    }
    if length > MAX_BODY {
        return Err(Refusal(413, format!("request body over {MAX_BODY} bytes")));
    }
    let mut body = vec![0u8; length];
    reader.read_exact(&mut body).map_err(|e| bad(format!("reading request body: {e}")))?;
    // Ignore any query string.
    let path = path.split('?').next().unwrap_or("").to_string();
    Ok(Request { method, path, body })
}

fn write_response(out: &mut dyn Write, status: u16, content_type: &str, body: &[u8]) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        _ => "Internal Server Error",
    };
    write!(out, "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len())?;
    out.write_all(body)?;
    out.flush()
}

fn write_json(out: &mut dyn Write, status: u16, value: &Value) -> std::io::Result<()> {
    write_response(out, status, "application/json", value.to_string().as_bytes())
}

/// The text of a message: a plain string, or a list of parts of which only
/// text ones are understood.
fn content_text(content: &Value) -> std::result::Result<String, Refusal> {
    match content {
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => {
            let mut text = String::new();
            for part in parts {
                match (part["type"].as_str(), part["text"].as_str()) {
                    (Some("text"), Some(piece)) => text.push_str(piece),
                    (kind, _) => return Err(bad(format!("message part of type {} is not supported; send text", kind.unwrap_or("?")))),
                }
            }
            Ok(text)
        }
        _ => Err(bad("message content must be a string or a list of text parts")),
    }
}

/// Sampling settings from a request body, starting from the server's defaults.
fn options(body: &Value, defaults: &Options) -> std::result::Result<Options, Refusal> {
    let mut o = defaults.clone();
    let number = |name: &str| -> std::result::Result<Option<f64>, Refusal> {
        match &body[name] {
            Value::Null => Ok(None),
            v => v.as_f64().filter(|n| n.is_finite() && *n >= 0.0).map(Some).ok_or_else(|| bad(format!("{name} must be a number, zero or more"))),
        }
    };
    if let Some(n) = number("max_tokens")?.or(number("max_completion_tokens")?) {
        o.max_tokens = n as usize;
    }
    if let Some(n) = number("temperature")? {
        o.temperature = n as f32;
    }
    if let Some(n) = number("top_p")? {
        o.top_p = n as f32;
    }
    if let Some(n) = number("top_k")? {
        o.top_k = n as usize;
    }
    if let Some(n) = number("repeat_penalty")? {
        o.repeat_penalty = n as f32;
    }
    if let Some(n) = number("seed")? {
        o.seed = n as u64;
    }
    match body["response_format"]["type"].as_str() {
        None | Some("text") => {}
        Some("json_object") => o.json = true,
        Some(other) => return Err(bad(format!("response_format {other} is not supported; use json_object or text"))),
    }
    Ok(o)
}

fn job(path: &str, body: &Value) -> std::result::Result<Job, Refusal> {
    if path == "/v1/completions" {
        return body["prompt"].as_str().map(|p| Job::Complete(p.to_string())).ok_or_else(|| bad("prompt must be a string"));
    }
    let list = body["messages"].as_array().filter(|m| !m.is_empty()).ok_or_else(|| bad("messages must be a list with at least one message"))?;
    let mut messages = Vec::with_capacity(list.len());
    for m in list {
        let role = m["role"].as_str().ok_or_else(|| bad("every message needs a role"))?;
        // An assistant message that only calls tools has no content.
        let content = if m["content"].is_null() && m["tool_calls"].is_array() { String::new() } else { content_text(&m["content"])? };
        let mut message = Message::new(role, &content);
        match &m["tool_calls"] {
            Value::Null => {}
            Value::Array(calls) => {
                let mut calls = calls.clone();
                for call in &mut calls {
                    if !call["function"]["name"].is_string() {
                        return Err(bad("every tool call needs function.name"));
                    }
                    // Apps send the arguments as JSON text; templates expect the object.
                    let parsed = match &call["function"]["arguments"] {
                        Value::String(text) => serde_json::from_str::<Value>(text).ok(),
                        Value::Object(_) => None,
                        _ => return Err(bad("tool call arguments must be a string or an object")),
                    };
                    if let Some(parsed) = parsed {
                        call["function"]["arguments"] = parsed;
                    }
                }
                message.extra.insert("tool_calls".into(), calls.into());
            }
            _ => return Err(bad("tool_calls must be a list")),
        }
        for key in ["tool_call_id", "name"] {
            match &m[key] {
                Value::Null => {}
                Value::String(text) => drop(message.extra.insert(key.into(), text.as_str().into())),
                _ => return Err(bad(format!("{key} must be a string"))),
            }
        }
        messages.push(message);
    }
    Ok(Job::Chat(messages))
}

/// The tools a chat request offers the model, if any.
fn tools(body: &Value) -> std::result::Result<Option<Value>, Refusal> {
    let offered = match body["tool_choice"].as_str() {
        None if body["tool_choice"].is_null() => true,
        Some("auto") => true,
        Some("none") => false,
        _ => return Err(bad("this tool_choice is not supported; use \"auto\" or \"none\"")),
    };
    match &body["tools"] {
        Value::Null => Ok(None),
        Value::Array(list) if list.iter().all(|t| t["function"]["name"].is_string()) => Ok((offered && !list.is_empty()).then(|| body["tools"].clone())),
        _ => Err(bad("tools must be a list of {\"type\": \"function\", \"function\": {\"name\": ...}}")),
    }
}

/// A tool call as apps expect it, from the JSON a model wrote: a name and
/// its arguments, which some models call "parameters". `None` if it is not one.
fn tool_call(text: &str, number: usize) -> Option<Value> {
    let call = serde_json::from_str::<Value>(text.trim()).ok().filter(|call| call["name"].is_string())?;
    // Apps expect the arguments as JSON text.
    let arguments = match call.get("arguments").or(call.get("parameters")) {
        Some(Value::String(text)) => text.clone(),
        None | Some(Value::Null) => "{}".to_string(),
        Some(other) => other.to_string(),
    };
    Some(json!({"id": format!("call_{number}"), "type": "function", "function": {"name": call["name"], "arguments": arguments}}))
}

/// Split a reply into its plain text and the tool calls it asks for. Two
/// forms are understood: `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`
/// blocks (Qwen, SmolLM2, Hermes), and a reply that is nothing but one JSON
/// object with a name and "parameters" (Llama 3), with or without its
/// `<|python_tag|>` marker. Anything else stays text: no call is made up.
// ponytail: other forms (Mistral's [TOOL_CALLS], several Llama calls in one
// reply) need their own cases here.
fn parse_tool_calls(text: &str) -> (String, Vec<Value>) {
    if !text.contains("<tool_call>") {
        let bare = text.trim();
        let bare = bare.strip_prefix("<|python_tag|>").unwrap_or(bare);
        // Only a whole reply counts, and only with its arguments present:
        // an answer that merely is JSON with a "name" must not become a call.
        if bare.starts_with('{') && (bare.contains("\"parameters\"") || bare.contains("\"arguments\"")) {
            if let Some(call) = tool_call(bare, 0) {
                return (String::new(), vec![call]);
            }
        }
    }
    let (mut content, mut calls, mut rest) = (String::new(), Vec::new(), text);
    while let Some((before, after)) = rest.split_once("<tool_call>") {
        // An unfinished block (the reply was cut short) stays text.
        let Some((inner, tail)) = after.split_once("</tool_call>") else { break };
        content.push_str(before);
        match tool_call(inner, calls.len()) {
            Some(call) => calls.push(call),
            None => content.push_str(&rest[before.len()..rest.len() - tail.len()]),
        }
        rest = tail;
    }
    content.push_str(rest);
    (content.trim().to_string(), calls)
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Answer one request. `out` is the connection; everything the client sees
/// is written here.
fn respond(request: &Request, model: &str, defaults: &Options, generate: &mut Generate, out: &mut dyn Write) -> std::io::Result<()> {
    let refuse = |out: &mut dyn Write, Refusal(status, message): Refusal| write_json(out, status, &json!({"error": {"message": message, "type": "invalid_request_error"}}));
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/health") => return write_json(out, 200, &json!({"status": "ok"})),
        ("GET", "/v1/models") => return write_json(out, 200, &json!({"object": "list", "data": [{"id": model, "object": "model", "owned_by": "local"}]})),
        ("POST", "/v1/chat/completions" | "/v1/completions") => {}
        (_, "/health" | "/v1/models" | "/v1/chat/completions" | "/v1/completions") => return refuse(out, Refusal(405, "wrong method for this path".into())),
        _ => return refuse(out, Refusal(404, format!("no such path: {}", request.path))),
    }
    let chat = request.path == "/v1/chat/completions";
    let parsed = serde_json::from_slice::<Value>(&request.body)
        .map_err(|e| bad(format!("body is not JSON: {e}")))
        .and_then(|body| {
            let mut options = options(&body, defaults)?;
            if chat {
                options.tools = tools(&body)?;
            }
            Ok((job(&request.path, &body)?, options, body["stream"].as_bool().unwrap_or(false)))
        });
    let (job, options, stream) = match parsed {
        Ok(parsed) => parsed,
        Err(refusal) => return refuse(out, refusal),
    };
    let (id, created) = (format!("dino-{}", now()), now());
    let finish = |reply: &Reply| if reply.generated_tokens >= options.max_tokens { "length" } else { "stop" };
    // Only a request that offered tools has its reply searched for calls;
    // every other reply is passed on untouched.
    let called = |reply: &Reply| if options.tools.is_some() { parse_tool_calls(&reply.text) } else { (String::new(), Vec::new()) };
    let usage = |reply: &Reply| json!({"prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.generated_tokens, "total_tokens": reply.prompt_tokens + reply.generated_tokens});

    if !stream {
        return match generate(&job, &options, &mut |_| true) {
            Ok(reply) => {
                let (content, calls) = called(&reply);
                let choice = if !calls.is_empty() {
                    let content = if content.is_empty() { Value::Null } else { content.into() };
                    json!({"index": 0, "message": {"role": "assistant", "content": content, "tool_calls": calls}, "finish_reason": "tool_calls"})
                } else if chat {
                    json!({"index": 0, "message": {"role": "assistant", "content": reply.text}, "finish_reason": finish(&reply)})
                } else {
                    json!({"index": 0, "text": reply.text, "finish_reason": finish(&reply)})
                };
                let object = if chat { "chat.completion" } else { "text_completion" };
                write_json(out, 200, &json!({"id": id, "object": object, "created": created, "model": model, "choices": [choice], "usage": usage(&reply)}))
            }
            Err(message) => refuse(out, bad(message)),
        };
    }

    // Streaming: one event per piece of text, the connection's end marks the
    // end of the body. Headers go out with the first piece, so a request the
    // engine refuses still gets a proper error status.
    let object = if chat { "chat.completion.chunk" } else { "text_completion" };
    let event = |delta: Value, finish: Value| {
        let choice = if chat { json!({"index": 0, "delta": delta, "finish_reason": finish}) } else { json!({"index": 0, "text": delta["content"], "finish_reason": finish}) };
        format!("data: {}\n\n", json!({"id": id, "object": object, "created": created, "model": model, "choices": [choice]}))
    };
    let started = std::cell::Cell::new(false);
    let mut failed: Option<std::io::Error> = None;
    let result = {
        let send = |out: &mut dyn Write, text: &str| -> std::io::Result<()> {
            if !started.replace(true) {
                out.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
                if chat {
                    out.write_all(event(json!({"role": "assistant", "content": ""}), Value::Null).as_bytes())?;
                }
            }
            out.write_all(text.as_bytes())?;
            out.flush()
        };
        // With tools on offer nothing is sent until the reply is complete,
        // because only then is it known whether it is text or calls.
        // ponytail: a buffered reply is not shown as it is written, and a
        // client that leaves is not noticed until the end; send text as it
        // comes up to the first possible "<tool_call>" if that matters.
        let buffered = options.tools.is_some();
        let result = generate(&job, &options, &mut |piece| match if buffered { Ok(()) } else { send(out, &event(json!({"content": piece}), Value::Null)) } {
            Ok(()) => true,
            // The client went away: stop generating for nobody.
            Err(e) => {
                failed = Some(e);
                false
            }
        });
        match (&result, &failed) {
            (Ok(reply), None) => {
                let (content, mut calls) = called(reply);
                let text = if calls.is_empty() { reply.text.as_str() } else { content.as_str() };
                if buffered && !text.is_empty() {
                    send(out, &event(json!({"content": text}), Value::Null))?;
                }
                let reason = if calls.is_empty() { finish(reply) } else { "tool_calls" };
                if !calls.is_empty() {
                    // In a stream each call says which place in the list it has.
                    for (index, call) in calls.iter_mut().enumerate() {
                        call["index"] = index.into();
                    }
                    send(out, &event(json!({"tool_calls": calls}), Value::Null))?;
                }
                let last = event(json!({}), json!(reason));
                send(out, &format!("{last}data: [DONE]\n\n"))?;
            }
            // Refused before any text was sent: a normal error response.
            (Err(_), _) if !started.get() => {}
            // Failed midway: say so in the stream, the status is already sent.
            (Err(message), None) => send(out, &format!("data: {}\n\n", json!({"error": {"message": message}})))?,
            _ => {}
        }
        result
    };
    match (result, started.get(), failed) {
        (Err(message), false, _) => refuse(out, bad(message)),
        (_, _, Some(e)) => Err(e),
        _ => Ok(()),
    }
}

/// Serve requests on `listener` until the process is stopped.
/// With `random_seed`, a request that sends no `seed` gets a new one, so the
/// same prompt sampled twice gives two answers, as other OpenAI-style servers do.
pub fn serve(listener: TcpListener, model: &str, defaults: &Options, random_seed: bool, generate: &mut Generate) -> Result<()> {
    let mut defaults = defaults.clone();
    for stream in listener.incoming() {
        if random_seed {
            use std::hash::{BuildHasher, Hasher};
            defaults.seed = std::collections::hash_map::RandomState::new().build_hasher().finish();
        }
        let mut stream: TcpStream = match stream {
            Ok(stream) => stream,
            Err(e) => {
                eprintln!("connection failed: {e}");
                continue;
            }
        };
        let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
        let outcome = match read_request(&mut stream) {
            Ok(request) => {
                eprintln!("{} {}", request.method, request.path);
                respond(&request, model, &defaults, generate, &mut stream)
            }
            Err(Refusal(status, message)) => write_json(&mut stream, status, &json!({"error": {"message": message, "type": "invalid_request_error"}})),
        };
        if let Err(e) = outcome {
            eprintln!("client left: {e}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_json_replies_are_calls_only_when_they_name_arguments() {
        for reply in [r#"{"name": "get_weather", "parameters": {"city": "Oslo"}}"#, "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Oslo\"}}\n"] {
            let (content, calls) = parse_tool_calls(reply);
            assert_eq!((content.as_str(), calls.len()), ("", 1), "{reply}");
            assert_eq!(calls[0]["function"]["name"], "get_weather");
            assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Oslo"}"#);
        }
        // JSON that is an answer, not a call, and text around JSON, stay text.
        for reply in [r#"{"name": "Ada", "age": 36}"#, r#"Sure: {"name": "get_weather", "parameters": {}}"#, r#"{"parameters": {}}"#, "{broken"] {
            let (content, calls) = parse_tool_calls(reply);
            assert!(calls.is_empty() && content == reply, "{reply}");
        }
    }

    /// Send raw request bytes through the parser and the responder with a
    /// stand-in model that says "Hello world" in two pieces.
    fn ask(raw: &str) -> String {
        let mut out = Vec::new();
        let mut generate = |job: &Job, options: &Options, on_text: &mut dyn FnMut(&str) -> bool| -> Result<Reply> {
            if let Job::Chat(messages) = job {
                if messages.iter().any(|m| m.content == "fail") {
                    return Err("the model refused".into());
                }
            }
            let mut pieces = vec!["Hello", " world"];
            if let Job::Chat(messages) = job {
                // The engine's answer when the model's template has no place for tools.
                if options.tools.is_some() && messages.iter().any(|m| m.content == "old template") {
                    return Err("this model's chat template does not support tools".into());
                }
                // "say:..." makes the stand-in reply with that text, cut in
                // two so a tag can straddle pieces.
                if let Some(text) = messages.last().and_then(|m| m.content.strip_prefix("say:")) {
                    let (a, b) = text.split_at(text.len() / 2);
                    pieces = vec![a, b];
                }
            }
            let mut reply = Reply { prompt_tokens: 3, ..Reply::default() };
            for piece in pieces.into_iter().take(options.max_tokens) {
                reply.text.push_str(piece);
                reply.generated_tokens += 1;
                if !on_text(piece) {
                    break;
                }
            }
            Ok(reply)
        };
        match read_request(&mut raw.as_bytes()) {
            Ok(request) => respond(&request, "tiny", &Options::default(), &mut generate, &mut out).unwrap(),
            Err(Refusal(status, message)) => write_json(&mut out, status, &json!({"error": {"message": message}})).unwrap(),
        }
        String::from_utf8(out).unwrap()
    }

    fn post(path: &str, body: &str) -> String {
        ask(&format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len()))
    }

    fn body(response: &str) -> Value {
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    #[test]
    fn chat_request_gets_a_chat_reply() {
        let got = post("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}]}"#);
        assert!(got.starts_with("HTTP/1.1 200 OK\r\n"), "{got}");
        let v = body(&got);
        assert_eq!(v["choices"][0]["message"]["content"], "Hello world");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["usage"]["total_tokens"], 5);
        // Content given as parts, a token limit that is reached, and plain completion.
        let v = body(&post("/v1/chat/completions", r#"{"max_tokens":1,"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}"#));
        assert_eq!((v["choices"][0]["message"]["content"].as_str(), v["choices"][0]["finish_reason"].as_str()), (Some("Hello"), Some("length")));
        assert_eq!(body(&post("/v1/completions", r#"{"prompt":"Once"}"#))["choices"][0]["text"], "Hello world");
    }

    #[test]
    fn streaming_sends_each_piece_then_done() {
        let got = post("/v1/chat/completions", r#"{"stream":true,"messages":[{"role":"user","content":"hi"}]}"#);
        assert!(got.contains("Content-Type: text/event-stream"), "{got}");
        let events: Vec<&str> = got.split_once("\r\n\r\n").unwrap().1.split("\n\n").filter(|e| !e.is_empty()).collect();
        assert_eq!(events.len(), 5, "role, two pieces, finish, done: {events:?}");
        let text: String = events[..4].iter().filter_map(|e| serde_json::from_str::<Value>(&e[6..]).unwrap()["choices"][0]["delta"]["content"].as_str().map(String::from)).collect();
        assert_eq!(text, "Hello world");
        assert!(events[3].contains(r#""finish_reason":"stop""#));
        assert_eq!(events[4], "data: [DONE]");
        // A request the engine refuses before any text is an ordinary error, even when streaming.
        let refused = post("/v1/chat/completions", r#"{"stream":true,"messages":[{"role":"user","content":"fail"}]}"#);
        assert!(refused.starts_with("HTTP/1.1 400 "), "{refused}");
        assert_eq!(body(&refused)["error"]["message"], "the model refused");
    }

    const TOOLS: &str = r#""tools":[{"type":"function","function":{"name":"get_weather","description":"Weather in a city","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#;

    /// Ask with tools on offer; the stand-in model replies with `say`.
    fn with_tools(extra: &str, say: &str) -> String {
        post("/v1/chat/completions", &format!(r#"{{{TOOLS},{extra}"messages":[{{"role":"user","content":{}}}]}}"#, json!(format!("say:{say}"))))
    }

    #[test]
    fn finds_tool_calls_in_text() {
        let (content, calls) = parse_tool_calls("<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\": 1}}\n</tool_call>");
        assert_eq!((content.as_str(), calls.len()), ("", 1));
        assert_eq!(calls[0], json!({"id": "call_0", "type": "function", "function": {"name": "a", "arguments": "{\"x\":1}"}}));
        // Text around and between calls is kept; calls are numbered in order.
        let (content, calls) = parse_tool_calls("First <tool_call>{\"name\":\"a\"}</tool_call> then\n<tool_call>{\"name\":\"b\",\"arguments\":\"{}\"}</tool_call> done");
        assert_eq!(content, "First  then\n done");
        assert_eq!((calls[0]["function"]["arguments"].as_str(), calls[1]["id"].as_str(), calls[1]["function"]["arguments"].as_str()), (Some("{}"), Some("call_1"), Some("{}")));
        // Not JSON, no name, or never closed: all of it stays text.
        for text in ["<tool_call>{name: a}</tool_call>", "<tool_call>{\"arguments\":{}}</tool_call>", "<tool_call>[1]</tool_call>", "x <tool_call>{\"name\":\"a\"}", "</tool_call><tool_call>", "plain"] {
            assert_eq!(parse_tool_calls(text), (text.to_string(), vec![]), "{text}");
        }
        // A broken block next to a good one: the good one is still a call.
        let (content, calls) = parse_tool_calls("<tool_call>oops</tool_call><tool_call>{\"name\":\"a\"}</tool_call>");
        assert_eq!((content.as_str(), calls.len()), ("<tool_call>oops</tool_call>", 1));
    }

    #[test]
    fn tool_calls_come_back_in_the_reply() {
        let v = body(&with_tools("", r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Oslo"}}</tool_call>"#));
        let (choice, message) = (&v["choices"][0], &v["choices"][0]["message"]);
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert!(message["content"].is_null(), "{v}");
        assert_eq!(message["tool_calls"], json!([{"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}}]));
        // Text beside the call is kept as content.
        let v = body(&with_tools("", "Let me look.\n<tool_call>{\"name\": \"get_weather\", \"arguments\": {}}</tool_call>\n"));
        assert_eq!(v["choices"][0]["message"]["content"], "Let me look.");
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather");
        // Two calls.
        let v = body(&with_tools(r#""tool_choice":"auto","#, "<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>\n<tool_call>{\"name\": \"b\", \"arguments\": {}}</tool_call>"));
        let calls = v["choices"][0]["message"]["tool_calls"].as_array().unwrap();
        assert_eq!((calls.len(), calls[1]["id"].as_str(), calls[1]["function"]["name"].as_str()), (2, Some("call_1"), Some("b")));
        // A call that is not valid JSON is ordinary text; so is any reply without one.
        let broken = r#"<tool_call>{"name": "a", "arguments": </tool_call>"#;
        let v = body(&with_tools("", broken));
        assert_eq!((v["choices"][0]["message"]["content"].as_str(), v["choices"][0]["finish_reason"].as_str()), (Some(broken), Some("stop")));
        assert!(v["choices"][0]["message"].get("tool_calls").is_none());
        // Tags mean nothing when no tools were offered, or the app said not to use them.
        let call = r#"<tool_call>{"name": "a"}</tool_call>"#;
        let v = body(&with_tools(r#""tool_choice":"none","#, call));
        assert_eq!(v["choices"][0]["message"], json!({"role": "assistant", "content": call}));
        let v = body(&post("/v1/chat/completions", &format!(r#"{{"messages":[{{"role":"user","content":{}}}]}}"#, json!(format!("say:{call}")))));
        assert_eq!(v["choices"][0]["message"], json!({"role": "assistant", "content": call}));
    }

    #[test]
    fn streaming_with_tools_decides_at_the_end() {
        let events = |got: &str| -> Vec<Value> {
            assert!(got.contains("Content-Type: text/event-stream"), "{got}");
            let (events, done) = got.split_once("\r\n\r\n").unwrap().1.rsplit_once("data: ").unwrap();
            assert_eq!(done, "[DONE]\n\n");
            events.split("\n\n").filter(|e| !e.is_empty()).map(|e| serde_json::from_str::<Value>(&e[6..]).unwrap()["choices"][0].clone()).collect()
        };
        let got = events(&with_tools(r#""stream":true,"#, r#"On it. <tool_call>{"name": "get_weather", "arguments": {"city": "Oslo"}}</tool_call>"#));
        assert_eq!(got.len(), 4, "role, text, calls, finish: {got:?}");
        assert_eq!(got[1]["delta"]["content"], "On it.");
        assert_eq!(got[2]["delta"]["tool_calls"], json!([{"index": 0, "id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}}]));
        assert_eq!((&got[2]["finish_reason"], &got[3]["finish_reason"]), (&Value::Null, &json!("tool_calls")));
        // No call: the whole text in one piece.
        let got = events(&with_tools(r#""stream":true,"#, "Just words"));
        assert_eq!(got.len(), 3, "role, text, finish: {got:?}");
        assert_eq!((got[1]["delta"]["content"].as_str(), got[2]["finish_reason"].as_str()), (Some("Just words"), Some("stop")));
    }

    #[test]
    fn tool_requests_reach_the_template_or_are_refused() {
        // The conversation after a call: arguments sent as text arrive as an object.
        let body: Value = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"Weather?"},
                {"role":"assistant","content":null,"tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Oslo\"}"}},{"function":{"name":"b","arguments":"not json"}}]},
                {"role":"tool","tool_call_id":"call_0","name":"get_weather","content":"4 degrees"}]}"#,
        )
        .unwrap();
        let Ok(Job::Chat(messages)) = job("/v1/chat/completions", &body) else { panic!("refused") };
        assert_eq!(messages[1].content, "");
        assert_eq!(messages[1].extra["tool_calls"][0]["function"], json!({"name": "get_weather", "arguments": {"city": "Oslo"}}));
        assert_eq!(messages[1].extra["tool_calls"][1]["function"]["arguments"], "not json");
        assert_eq!((messages[2].content.as_str(), &messages[2].extra["tool_call_id"], &messages[2].extra["name"]), ("4 degrees", &json!("call_0"), &json!("get_weather")));
        assert!(messages[0].extra.is_empty());

        for (request, reason) in [
            (with_tools(r#""tool_choice":"required","#, "x"), "tool_choice"),
            (with_tools(r#""tool_choice":{"type":"function","function":{"name":"get_weather"}},"#, "x"), "tool_choice"),
            (post("/v1/chat/completions", &format!(r#"{{{TOOLS},"messages":[{{"role":"user","content":"old template"}}]}}"#)), "does not support tools"),
            (post("/v1/chat/completions", &format!(r#"{{{TOOLS},"stream":true,"messages":[{{"role":"user","content":"old template"}}]}}"#)), "does not support tools"),
            (post("/v1/chat/completions", r#"{"tools":"get_weather","messages":[{"role":"user","content":"hi"}]}"#), "tools must be"),
            (post("/v1/chat/completions", r#"{"tools":[7],"messages":[{"role":"user","content":"hi"}]}"#), "tools must be"),
            (post("/v1/chat/completions", r#"{"messages":[{"role":"assistant","tool_calls":{}}]}"#), "content must be"),
            (post("/v1/chat/completions", r#"{"messages":[{"role":"assistant","content":"","tool_calls":{}}]}"#), "tool_calls must be"),
            (post("/v1/chat/completions", r#"{"messages":[{"role":"assistant","tool_calls":[{"name":"a"}]}]}"#), "function.name"),
            (post("/v1/chat/completions", r#"{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"a","arguments":7}}]}]}"#), "arguments must be"),
            (post("/v1/chat/completions", r#"{"messages":[{"role":"tool","tool_call_id":7,"content":"x"}]}"#), "tool_call_id must be"),
        ] {
            assert!(request.starts_with("HTTP/1.1 400 "), "{request}");
            let message = super::tests::body(&request)["error"]["message"].as_str().unwrap().to_string();
            assert!(message.contains(reason), "wanted {reason}: {message}");
        }
        // The same template is fine when no tools are offered, or they are switched off.
        for request in [post("/v1/chat/completions", r#"{"tools":[],"messages":[{"role":"user","content":"old template"}]}"#), post("/v1/chat/completions", &format!(r#"{{{TOOLS},"tool_choice":"none","messages":[{{"role":"user","content":"old template"}}]}}"#))] {
            assert!(request.starts_with("HTTP/1.1 200 "), "{request}");
        }
    }

    #[test]
    fn answers_over_a_real_connection() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        // The server loops until the process ends; the test just leaves it.
        std::thread::spawn(move || {
            let mut generate = |_: &Job, _: &Options, on_text: &mut dyn FnMut(&str) -> bool| -> Result<Reply> {
                on_text("ok");
                Ok(Reply { text: "ok".into(), generated_tokens: 1, ..Reply::default() })
            };
            serve(listener, "tiny", &Options::default(), false, &mut generate).unwrap();
        });
        // Two requests in a row: the server must come back for the second.
        for _ in 0..2 {
            let mut stream = TcpStream::connect(addr).unwrap();
            let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
            write!(stream, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut got = String::new();
            stream.read_to_string(&mut got).unwrap();
            assert_eq!(super::tests::body(&got)["choices"][0]["message"]["content"], "ok", "{got}");
        }
    }

    #[test]
    fn bad_requests_are_refused_with_a_reason() {
        for (raw, status) in [
            (post("/v1/chat/completions", "not json"), 400),
            (post("/v1/chat/completions", r#"{"messages":[]}"#), 400),
            (post("/v1/chat/completions", r#"{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}"#), 400),
            (post("/v1/chat/completions", r#"{"temperature":-1,"messages":[{"role":"user","content":"hi"}]}"#), 400),
            (post("/v1/nothing", "{}"), 404),
            (ask("GET /v1/chat/completions HTTP/1.1\r\n\r\n"), 405),
            (ask(&format!("POST /v1/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n", MAX_BODY + 1)), 413),
            (ask(&format!("GET /health HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(MAX_HEAD))), 431),
            (ask("POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"), 501),
            (ask("POST /v1/completions HTTP/1.1\r\nContent-Length: 50\r\n\r\n{}"), 400),
        ] {
            assert!(raw.starts_with(&format!("HTTP/1.1 {status} ")), "wanted {status}: {raw}");
            assert!(body(&raw)["error"]["message"].is_string());
        }
        assert_eq!(body(&ask("GET /health HTTP/1.1\r\n\r\n"))["status"], "ok");
        assert_eq!(body(&ask("GET /v1/models?x=1 HTTP/1.1\r\n\r\n"))["data"][0]["id"], "tiny");
    }
}
