//! Chat templates: turning a list of messages into the exact prompt text a
//! model was trained on. The template is the Jinja text shipped in the
//! model's `tokenizer_config.json`; getting it wrong is a silent quality bug,
//! so `dino check` compares the result with Hugging Face's.

use crate::weights::Result;
use minijinja::{context, Environment, Error, ErrorKind};
use serde_json::Value;
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: String,
    pub content: String,
    /// Pictures attached to this message, placed before its text.
    pub images: usize,
    /// Tool-calling fields handed to the template as they are: `tool_calls`
    /// on an assistant message, `tool_call_id` and `name` on a tool result.
    pub extra: serde_json::Map<String, Value>,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Self {
        Self { role: role.into(), content: content.into(), images: 0, extra: Default::default() }
    }
}

pub struct Template {
    source: String,
    bos: String,
    eos: String,
}

/// Special tokens are stored either as plain text or as `{"content": ...}`.
fn token_text(v: &Value) -> String {
    v.as_str().or_else(|| v["content"].as_str()).unwrap_or_default().to_string()
}

/// A JSON object for templates, with keys in the order the app sent them,
/// as Python would have them: a model then sees the same prompt either way.
/// (serde_json's preserve_order feature in Cargo.toml keeps the order on the
/// way in.) Lookup walks the list; these objects have a handful of keys.
#[derive(Debug)]
struct Ordered(Vec<(String, minijinja::Value)>);

impl minijinja::value::Object for Ordered {
    fn get_value(self: &std::sync::Arc<Self>, key: &minijinja::Value) -> Option<minijinja::Value> {
        let key = key.as_str()?;
        self.0.iter().find(|(name, _)| name == key).map(|(_, value)| value.clone())
    }

    fn enumerate(self: &std::sync::Arc<Self>) -> minijinja::value::Enumerator {
        minijinja::value::Enumerator::Values(self.0.iter().map(|(name, _)| name.as_str().into()).collect())
    }
}

/// JSON data as a value templates can read.
fn for_template(v: &Value) -> minijinja::Value {
    match v {
        Value::Null => minijinja::Value::from(()),
        Value::Bool(b) => (*b).into(),
        Value::Number(n) => n.as_i64().map(Into::into).or(n.as_u64().map(Into::into)).unwrap_or_else(|| n.as_f64().into()),
        Value::String(s) => s.as_str().into(),
        Value::Array(list) => list.iter().map(for_template).collect(),
        Value::Object(map) => minijinja::Value::from_object(Ordered(map.iter().map(|(k, v)| (k.clone(), for_template(v))).collect())),
    }
}

/// Write `v` as JSON the way Python's `json.dumps(v, ensure_ascii=False)`
/// does, which is what templates are written against: ", " and ": " between
/// items, or one item per line when `indent` is given.
fn python_json(v: &minijinja::Value, indent: Option<usize>, depth: usize, out: &mut String) {
    use minijinja::value::ValueKind;
    let (open, close) = match v.kind() {
        ValueKind::Undefined | ValueKind::None => return out.push_str("null"),
        ValueKind::Map => ('{', '}'),
        ValueKind::Seq | ValueKind::Iterable => ('[', ']'),
        ValueKind::Bool => return out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number => return out.push_str(&v.to_string()),
        _ => return out.push_str(&Value::from(v.to_string()).to_string()),
    };
    let line = |out: &mut String, depth: usize| {
        if let Some(width) = indent {
            out.push('\n');
            out.push_str(&" ".repeat(width * depth));
        }
    };
    out.push(open);
    let mut count = 0;
    for item in v.try_iter().into_iter().flatten() {
        if count > 0 {
            out.push_str(if indent.is_some() { "," } else { ", " });
        }
        count += 1;
        line(out, depth + 1);
        if open == '{' {
            // Iterating a map gives its keys.
            out.push_str(&Value::from(item.to_string()).to_string());
            out.push_str(": ");
            python_json(&v.get_item(&item).unwrap_or_default(), indent, depth + 1, out);
        } else {
            python_json(&item, indent, depth + 1, out);
        }
    }
    if count > 0 {
        line(out, depth);
    }
    out.push(close);
}

impl Template {
    /// The model's chat template, or `None` when it ships without one.
    pub fn load(dir: &Path) -> Result<Option<Self>> {
        let path = dir.join("tokenizer_config.json");
        let Ok(text) = std::fs::read_to_string(&path) else { return Ok(None) };
        let mut config: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        // Image-text models keep the template that understands pictures in a
        // file of its own; it takes precedence.
        let own = dir.join("chat_template.json");
        if let Ok(text) = std::fs::read_to_string(&own) {
            let file: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", own.display()))?;
            if file["chat_template"].is_string() {
                config["chat_template"] = file["chat_template"].clone();
            }
        }
        // Newer models keep the template as plain text in a file of its own.
        if let Ok(text) = std::fs::read_to_string(dir.join("chat_template.jinja")) {
            config["chat_template"] = text.into();
        }
        // Usually one template; some models ship a list of named ones.
        let source = match &config["chat_template"] {
            Value::String(s) => s.clone(),
            Value::Array(list) => {
                let named = |n: &str| list.iter().find(|t| t["name"] == n).and_then(|t| t["template"].as_str());
                match named("default").or_else(|| list.first().and_then(|t| t["template"].as_str())) {
                    Some(s) => s.to_string(),
                    None => return Ok(None),
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(Self::new(source, token_text(&config["bos_token"]), token_text(&config["eos_token"]))))
    }

    pub fn new(source: String, bos: String, eos: String) -> Self {
        Self { source, bos, eos }
    }

    /// Text that ends an assistant turn.
    pub fn eos(&self) -> &str {
        &self.eos
    }

    /// Whether the template does anything with a list of tools.
    // ponytail: a text search, so a template that merely mentions the word
    // counts; parse the template for a `tools` variable if that ever misleads.
    pub fn supports_tools(&self) -> bool {
        self.source.contains("tools")
    }

    /// The prompt for `messages`. With `add_generation_prompt`, it ends where
    /// the assistant's reply should begin.
    pub fn render(&self, messages: &[Message], add_generation_prompt: bool) -> Result<String> {
        self.render_with_tools(messages, None, add_generation_prompt)
    }

    /// `render`, also telling the model which tools (a list of function
    /// descriptions, as apps send them) it may call.
    pub fn render_with_tools(&self, messages: &[Message], tools: Option<&Value>, add_generation_prompt: bool) -> Result<String> {
        let mut env = Environment::new();
        // Templates are written for Python's Jinja: they call string methods
        // such as .strip() and raise errors through this helper.
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |message: String| -> std::result::Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        });
        // A message with pictures has a list for content: one entry per
        // picture, then the text. Templates turn each picture into a marker.
        // Templates print tools and call arguments with this filter. It is
        // not built in here, and the model was trained on Python's spacing.
        env.add_filter("tojson", |value: minijinja::Value, indent: Option<usize>, options: minijinja::value::Kwargs| {
            let indent = indent.or(options.get::<Option<usize>>("indent").ok().flatten());
            let mut out = String::new();
            python_json(&value, indent, 0, &mut out);
            out
        });
        let messages: Vec<minijinja::Value> = messages
            .iter()
            .map(|m| {
                // Role and content go in last, so extra fields cannot replace them.
                let mut message = m.extra.clone();
                message.insert("role".into(), m.role.as_str().into());
                let content = if m.images == 0 {
                    m.content.as_str().into()
                } else {
                    let mut parts = vec![serde_json::json!({"type": "image"}); m.images];
                    parts.push(serde_json::json!({"type": "text", "text": m.content}));
                    parts.into()
                };
                message.insert("content".into(), content);
                for_template(&Value::Object(message))
            })
            .collect();
        env.render_str(
            &self.source,
            context! {
                messages => messages,
                // Absent tools are `none`, as templates written for Hugging Face expect.
                tools => tools.map_or(minijinja::Value::from(()), for_template),
                add_generation_prompt => add_generation_prompt,
                bos_token => self.bos.as_str(),
                eos_token => self.eos.as_str(),
            },
        )
        .map_err(|e| format!("chat template: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_template_in_its_own_file_is_used() {
        let dir = std::env::temp_dir().join(format!("dino-test-{}-jinja", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // No template in the tokenizer settings: the model has none.
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"eos_token": "</s>"}"#).unwrap();
        assert!(Template::load(&dir).unwrap().is_none());
        // The separate file supplies it, and wins over one in the settings.
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"eos_token": "</s>", "chat_template": "old"}"#).unwrap();
        std::fs::write(dir.join("chat_template.jinja"), "{% for m in messages %}[{{ m.role }}]{{ m.content }}{{ eos_token }}{% endfor %}").unwrap();
        let t = Template::load(&dir).unwrap().unwrap();
        assert_eq!(t.render(&[Message::new("user", "hi")], false).unwrap(), "[user]hi</s>");
    }

    #[test]
    fn json_in_templates_keeps_the_order_it_was_sent_in() {
        let sent: Value = serde_json::from_str(r#"{"name":"get","b":1,"a":{"z":null,"y":[true,"x"]}}"#).unwrap();
        let mut out = String::new();
        python_json(&for_template(&sent), None, 0, &mut out);
        assert_eq!(out, r#"{"name": "get", "b": 1, "a": {"z": null, "y": [true, "x"]}}"#);
    }

    /// The template SmolLM2 Instruct models ship.
    const CHATML: &str = "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

    #[test]
    fn renders_a_real_template() {
        let t = Template::new(CHATML.into(), "<|im_start|>".into(), "<|im_end|>".into());
        let user = [Message::new("user", "Hi")];
        assert_eq!(
            t.render(&user, true).unwrap(),
            "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
        let with_system = [Message::new("system", "Be brief."), Message::new("user", "Hi"), Message::new("assistant", "Hello")];
        assert_eq!(
            t.render(&with_system, false).unwrap(),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n"
        );
    }

    #[test]
    fn renders_a_message_with_a_picture() {
        // The template SmolVLM ships.
        let t = Template::new(
            "<|im_start|>{% for message in messages %}{{message['role'] | capitalize}}{% if message['content'] is string %}{{': ' + message['content']}}{% else %}{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}{% endif %}<end_of_utterance>\n{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}".into(),
            String::new(),
            "<end_of_utterance>".into(),
        );
        let mut with_picture = Message::new("user", "What is this?");
        with_picture.images = 1;
        assert_eq!(t.render(&[with_picture], true).unwrap(), "<|im_start|>User:<image>What is this?<end_of_utterance>\nAssistant:");
        assert_eq!(t.render(&[Message::new("user", "Hi")], true).unwrap(), "<|im_start|>User: Hi<end_of_utterance>\nAssistant:");
    }

    #[test]
    fn renders_tools_calls_and_results() {
        // Written for this test, in the style of templates that describe
        // tools as JSON and wrap calls in <tool_call> tags.
        let t = Template::new(
            "{% if tools %}Tools:\n{% for tool in tools %}{{ tool | tojson }}\n{% endfor %}{% endif %}{% for m in messages %}<{{ m.role }}{% if m.tool_call_id %} {{ m.tool_call_id }}{% endif %}>{{ m.content }}{% for call in m.tool_calls %}<tool_call>{{ call.function.name }} {{ call.function.arguments | tojson }} city={{ call.function.arguments.city }}</tool_call>{% endfor %}\n{% endfor %}".into(),
            String::new(),
            String::new(),
        );
        assert!(t.supports_tools());
        let tools = serde_json::json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city", "parameters": {"type": "object"}}}]);
        let mut call = Message::new("assistant", "");
        call.extra.insert("tool_calls".into(), serde_json::json!([{"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}]));
        let mut result = Message::new("tool", "4 degrees");
        result.extra.insert("tool_call_id".into(), "call_0".into());
        let messages = [Message::new("user", "Weather in Oslo?"), call, result];
        let got = t.render_with_tools(&messages, Some(&tools), false).unwrap();
        assert!(got.starts_with("Tools:\n{"), "{got}");
        assert!(got.contains(r#""name": "get_weather", "description": "Weather in a city", "parameters": {"type": "object"}"#), "{got}");
        assert!(got.contains(r#"<assistant><tool_call>get_weather {"city": "Oslo"} city=Oslo</tool_call>"#), "{got}");
        assert!(got.contains("<tool call_0>4 degrees\n"), "{got}");
        // Without tools the same template says nothing about them.
        assert_eq!(t.render(&messages[..1], false).unwrap(), "<user>Weather in Oslo?\n");
        assert!(!Template::new(CHATML.into(), String::new(), String::new()).supports_tools());
        // The filter's other form, and text Python would leave as it is.
        let t = Template::new("{{ tools | tojson(indent=2) }}".into(), String::new(), String::new());
        let tools = serde_json::json!([{"a": "it's <é>", "b": [], "c": [1, 2.5, true, null]}]);
        assert_eq!(t.render_with_tools(&[], Some(&tools), false).unwrap(), "[\n  {\n    \"a\": \"it's <é>\",\n    \"b\": [],\n    \"c\": [\n      1,\n      2.5,\n      true,\n      null\n    ]\n  }\n]");
    }

    #[test]
    fn supports_python_string_methods_and_template_errors() {
        let t = Template::new(
            "{{ bos_token }}{% for m in messages %}{% if m['role'] == 'tool' %}{{ raise_exception('no tools') }}{% endif %}[{{ m['content'].strip() }}]{% endfor %}{{ eos_token }}".into(),
            "<s>".into(),
            "</s>".into(),
        );
        assert_eq!(t.render(&[Message::new("user", "  padded \n")], false).unwrap(), "<s>[padded]</s>");
        let err = t.render(&[Message::new("tool", "x")], false).unwrap_err();
        assert!(err.contains("no tools"), "{err}");
    }
}
