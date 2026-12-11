//! Keeping generated text valid JSON.
//!
//! `Json` reads text one character at a time and says whether it can still
//! become a valid JSON document. During generation every candidate token is
//! tried against the current state, and tokens that would break the document
//! are ruled out before one is chosen. The model still decides the content;
//! it just cannot produce something a JSON parser would reject.
//!
//! The document must be an object or an array, so its end is unambiguous.

/// Deepest nesting of objects and arrays allowed.
const MAX_DEPTH: usize = 32;

/// Most whitespace characters in a row between tokens of the document.
/// Without a limit a model can pad forever and never finish.
const MAX_SPACE: u8 = 16;

#[derive(Clone, Copy, PartialEq, Debug)]
enum State {
    /// Before the document: `{` or `[` expected.
    Start,
    /// A value is expected.
    Value,
    /// Just after `[`: a value, or `]` for an empty array.
    ArrayStart,
    /// Just after `{`: a key, or `}` for an empty object.
    ObjectStart,
    /// After `,` in an object: a key is expected.
    Key,
    /// Inside a string. `escape` is 0 normally, 1 after a backslash, and
    /// 2 to 5 while the four hex digits of `\u` are still to come.
    String { key: bool, escape: u8 },
    /// After a key: `:` expected.
    Colon,
    Number(Number),
    /// Inside `true`, `false` or `null`: which word, and how many letters so far.
    Word { word: &'static str, at: u8 },
    /// After a complete value: `,` or the closing bracket.
    AfterValue,
    /// The document is complete.
    Done,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Number {
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpDigits,
}

impl Number {
    /// Whether the digits so far already form a complete number.
    fn complete(self) -> bool {
        matches!(self, Number::Zero | Number::Int | Number::Frac | Number::ExpDigits)
    }
}

#[derive(Clone, Copy)]
pub struct Json {
    state: State,
    /// Open containers, innermost last: true for an object, false for an array.
    stack: [bool; MAX_DEPTH],
    depth: usize,
    space: u8,
}

impl Default for Json {
    fn default() -> Self {
        Self { state: State::Start, stack: [false; MAX_DEPTH], depth: 0, space: 0 }
    }
}

impl Json {
    /// Whether a whole document has been read.
    pub fn complete(&self) -> bool {
        self.state == State::Done
    }

    /// The state after reading `text`, or `None` if `text` cannot follow
    /// what has been read so far. Empty text is refused, so a token that
    /// adds nothing is never chosen.
    pub fn after(&self, text: &str) -> Option<Json> {
        if text.is_empty() {
            return None;
        }
        let mut next = *self;
        text.chars().all(|c| next.feed(c)).then_some(next)
    }

    /// The shortest text that turns what has been read into a complete
    /// document. Used when generation has to stop early (length limit,
    /// context full), so the result is valid whatever happens. Empty when
    /// the document is already complete.
    pub fn closing(&self) -> String {
        let mut out = String::new();
        // Finish whatever is half-written, leaving a complete value.
        match self.state {
            State::Start => return "{}".into(),
            State::Done => return out,
            State::Value => out.push_str("null"),
            State::ArrayStart | State::ObjectStart | State::AfterValue => {}
            // After a comma an object needs one more member.
            State::Key => out.push_str("\"\":null"),
            State::String { key, escape } => {
                // Complete a pending escape, then close the string.
                match escape {
                    0 => {}
                    1 => out.push('n'),
                    pending => out.push_str(&"0".repeat(6 - pending as usize)),
                }
                out.push('"');
                if key {
                    out.push_str(":null");
                }
            }
            State::Colon => out.push_str(":null"),
            State::Number(n) => {
                if !n.complete() {
                    out.push('0');
                }
            }
            State::Word { word, at } => out.push_str(&word[at as usize..]),
        }
        // Then close every open container, innermost first.
        out.extend(self.stack[..self.depth].iter().rev().map(|&object| if object { '}' } else { ']' }));
        out
    }

    fn close(&mut self, object: bool) -> bool {
        if self.depth == 0 || self.stack[self.depth - 1] != object {
            return false;
        }
        self.depth -= 1;
        self.state = if self.depth == 0 { State::Done } else { State::AfterValue };
        true
    }

    fn open(&mut self, object: bool) -> bool {
        if self.depth == MAX_DEPTH {
            return false;
        }
        self.stack[self.depth] = object;
        self.depth += 1;
        self.state = if object { State::ObjectStart } else { State::ArrayStart };
        true
    }

    /// Start a value with `c`.
    fn value(&mut self, c: char) -> bool {
        match c {
            '{' => self.open(true),
            '[' => self.open(false),
            '"' => self.set(State::String { key: false, escape: 0 }),
            '-' => self.set(State::Number(Number::Minus)),
            '0' => self.set(State::Number(Number::Zero)),
            '1'..='9' => self.set(State::Number(Number::Int)),
            't' => self.set(State::Word { word: "true", at: 1 }),
            'f' => self.set(State::Word { word: "false", at: 1 }),
            'n' => self.set(State::Word { word: "null", at: 1 }),
            _ => false,
        }
    }

    fn set(&mut self, state: State) -> bool {
        self.state = state;
        true
    }

    /// Read one character. False means the text is no longer valid JSON.
    fn feed(&mut self, c: char) -> bool {
        let space = matches!(c, ' ' | '\n' | '\r' | '\t');
        // Whitespace is allowed between the pieces of a document, within limits.
        if space && !matches!(self.state, State::String { .. } | State::Number(_) | State::Word { .. } | State::Start) {
            self.space += 1;
            return self.space <= MAX_SPACE && self.state != State::Done;
        }
        if !space {
            self.space = 0;
        }
        match self.state {
            State::Start => match c {
                '{' => self.open(true),
                '[' => self.open(false),
                _ => false,
            },
            State::Value => self.value(c),
            State::ArrayStart => c == ']' && self.close(false) || c != ']' && self.value(c),
            State::ObjectStart => match c {
                '}' => self.close(true),
                '"' => self.set(State::String { key: true, escape: 0 }),
                _ => false,
            },
            State::Key => c == '"' && self.set(State::String { key: true, escape: 0 }),
            State::String { key, escape: 0 } => match c {
                '"' => self.set(if key { State::Colon } else { State::AfterValue }),
                '\\' => self.set(State::String { key, escape: 1 }),
                // Control characters must be written as escapes.
                c => c >= ' ',
            },
            State::String { key, escape: 1 } => match c {
                '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' => self.set(State::String { key, escape: 0 }),
                'u' => self.set(State::String { key, escape: 2 }),
                _ => false,
            },
            State::String { key, escape } => c.is_ascii_hexdigit() && self.set(State::String { key, escape: if escape == 5 { 0 } else { escape + 1 } }),
            State::Colon => c == ':' && self.set(State::Value),
            State::Number(n) => {
                let next = match (n, c) {
                    (Number::Minus, '0') => Some(Number::Zero),
                    (Number::Minus, '1'..='9') => Some(Number::Int),
                    (Number::Int, '0'..='9') => Some(Number::Int),
                    (Number::Zero | Number::Int, '.') => Some(Number::Dot),
                    (Number::Dot | Number::Frac, '0'..='9') => Some(Number::Frac),
                    (Number::Zero | Number::Int | Number::Frac, 'e' | 'E') => Some(Number::Exp),
                    (Number::Exp, '+' | '-') => Some(Number::ExpSign),
                    (Number::Exp | Number::ExpSign | Number::ExpDigits, '0'..='9') => Some(Number::ExpDigits),
                    _ => None,
                };
                match next {
                    Some(n) => self.set(State::Number(n)),
                    // A number ends at whatever follows it, which is then read
                    // as coming after a value.
                    None => n.complete() && self.set(State::AfterValue) && self.feed(c),
                }
            }
            State::Word { word, at } => {
                word.as_bytes().get(at as usize) == Some(&(c as u8))
                    && c.is_ascii()
                    && self.set(if at as usize + 1 == word.len() { State::AfterValue } else { State::Word { word, at: at + 1 } })
            }
            State::AfterValue => {
                let object = self.depth > 0 && self.stack[self.depth - 1];
                match c {
                    ',' => self.set(if object { State::Key } else { State::Value }),
                    '}' => self.close(true),
                    ']' => self.close(false),
                    _ => false,
                }
            }
            State::Done => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed a document whole; `Some(complete)` if every character was accepted.
    fn read(text: &str) -> Option<bool> {
        Json::default().after(text).map(|j| j.complete())
    }

    #[test]
    fn accepts_valid_documents() {
        for doc in [
            "{}",
            "[]",
            r#"{"name":"Tom","age":3}"#,
            r#"{ "a" : [1, 2.5, -0.1e+7, true, false, null], "b": {"c": "d\n\"e\" é"} }"#,
            "[\n  {\"x\": 0},\n  [[]],\n  \"text\"\n]",
            r#"[-0, 1E5, 10.01]"#,
        ] {
            assert_eq!(read(doc), Some(true), "{doc}");
            assert!(serde_json::from_str::<serde_json::Value>(doc).is_ok(), "test data must itself be valid: {doc}");
            // Every proper prefix is still on the way to a document, and not yet
            // one; and from any of them the closing text completes it.
            for end in (1..doc.len()).filter(|&e| doc.is_char_boundary(e)) {
                let prefix = &doc[..end];
                assert_eq!(read(prefix), Some(false), "prefix {prefix:?} of {doc}");
                let closed = format!("{prefix}{}", Json::default().after(prefix).unwrap().closing());
                assert!(serde_json::from_str::<serde_json::Value>(&closed).is_ok(), "{prefix:?} was closed as {closed:?}");
                assert_eq!(read(&closed), Some(true), "{closed:?}");
            }
            assert_eq!(Json::default().after(doc).unwrap().closing(), "", "a complete document needs nothing");
        }
    }

    #[test]
    fn rejects_what_a_parser_would_reject() {
        for bad in [
            "x", "1", "\"text\"", "true", // the document must be an object or array
            "{]", "[}", "{,", "[,", "[1,]", r#"{"a":1,}"#, r#"{"a" 1}"#, r#"{a:1}"#, r#"{"a":}"#,
            "[01]", "[1.]", "[.5]", "[-]", "[1e]", "[+1]", "[tru]", "[nul,", "[True]",
            "[\"a\nb\"]", r#"["\x"]"#, r#"["\u12g4"]"#,
            "[] []", "{}x", "[1 2]",
        ] {
            assert_eq!(read(bad), None, "accepted {bad:?}");
        }
        // Nothing may follow a finished document, not even whitespace, so generation stops there.
        assert_eq!(read("{} "), None);
        assert!(Json::default().after("").is_none(), "empty text adds nothing and is refused");
    }

    #[test]
    fn closes_awkward_stopping_points() {
        for (cut, want) in [
            ("", "{}"),
            ("{", "{}"),
            (r#"{"na"#, r#"{"na":null}"#),
            (r#"{"a""#, r#"{"a":null}"#),
            (r#"{"a":"#, r#"{"a":null}"#),
            (r#"{"a":1,"#, r#"{"a":1,"":null}"#),
            (r#"["x\"#, r#"["x\n"]"#),
            (r#"["\u00"#, r#"["\u0000"]"#),
            ("[-", "[-0]"),
            ("[1.", "[1.0]"),
            ("[1e+", "[1e+0]"),
            ("[tr", "[true]"),
            (r#"[[{"a":["#, r#"[[{"a":[]}]]"#),
            ("[1,", "[1,null]"),
        ] {
            let state = if cut.is_empty() { Json::default() } else { Json::default().after(cut).unwrap_or_else(|| panic!("{cut:?} should be a valid start")) };
            let closed = format!("{cut}{}", state.closing());
            assert_eq!(closed, want);
            assert!(serde_json::from_str::<serde_json::Value>(&closed).is_ok(), "{closed:?}");
        }
    }

    #[test]
    fn limits_depth_and_padding() {
        assert_eq!(read(&"[".repeat(MAX_DEPTH)), Some(false));
        assert_eq!(read(&"[".repeat(MAX_DEPTH + 1)), None);
        let padded = |n: usize| format!("[{}1]", " ".repeat(n));
        assert_eq!(read(&padded(MAX_SPACE as usize)), Some(true));
        assert_eq!(read(&padded(MAX_SPACE as usize + 1)), None, "endless padding is cut off");
    }

    #[test]
    fn agrees_with_a_real_parser_on_made_up_text() {
        // Every string over a small alphabet, up to length 6: whatever this
        // accepts as complete must parse, and what parses as an object or
        // array must be accepted.
        let alphabet = ['{', '}', '[', ']', '"', ':', ',', '1', 'a', ' '];
        let mut text = String::new();
        fn walk(text: &mut String, alphabet: &[char], left: usize, checked: &mut usize) {
            if !text.is_empty() {
                let state = Json::default().after(text);
                let ours = state.is_some_and(|j| j.complete());
                // Anything accepted so far can be completed into a document a parser takes.
                if let Some(state) = state {
                    let closed = format!("{text}{}", state.closing());
                    assert!(serde_json::from_str::<serde_json::Value>(&closed).is_ok(), "{text:?} was closed as {closed:?}");
                }
                let parsed = serde_json::from_str::<serde_json::Value>(text).is_ok_and(|v| v.is_object() || v.is_array());
                // A real parser allows whitespace around the document; this one stops at its end.
                let trimmed = text.trim() == text.as_str();
                assert_eq!(ours, parsed && trimmed, "{text:?}");
                *checked += 1;
            }
            if left > 0 {
                for &c in alphabet {
                    text.push(c);
                    walk(text, alphabet, left - 1, checked);
                    text.pop();
                }
            }
        }
        let mut checked = 0;
        walk(&mut text, &alphabet, 6, &mut checked);
        assert!(checked > 1_000_000);
    }
}
