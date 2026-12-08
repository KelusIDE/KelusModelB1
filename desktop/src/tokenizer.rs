//! Kani's tokenizer, ported from site/b1.js: bytes 0-255, five special tokens, then BPE merges applied to the
//! pieces that a pre-split pattern finds. The patterns must match the JavaScript ones exactly, or the model sees
//! different tokens than it was trained on.
use regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Mutex;

pub const PAD: u32 = 256;
pub const BOS: u32 = 257;
pub const EOS: u32 = 258;
pub const USER: u32 = 259;
pub const ASSISTANT: u32 = 260;

const SPACE: &str = r"\t\n\x0B\x0C\r\x1C-\x20\x{85}\x{A0}\x{1680}\x{2000}-\x{200A}\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}";
const LATIN: &str = r"A-Za-z\x{C0}-\x{D6}\x{D8}-\x{F6}\x{F8}-\x{24F}\x{1E00}-\x{1EFF}";
const HANGUL: &str = r"\x{AC00}-\x{D7A3}\x{1100}-\x{11FF}\x{3130}-\x{318F}";
const KANA: &str = r"\x{3040}-\x{309F}\x{30A0}-\x{30FF}\x{31F0}-\x{31FF}";
const HAN: &str = r"\x{3400}-\x{4DBF}\x{4E00}-\x{9FFF}\x{F900}-\x{FAFF}";

fn rest() -> String {
    format!(r" ?[A-Za-z]+| ?[0-9]+|[{SPACE}]+|[^A-Za-z0-9{SPACE}]")
}

fn pattern(version: u64) -> Option<Regex> {
    let source = match version {
        1 => rest(),
        2 => format!("```[A-Za-z]*|{}", rest()),
        3 => format!(
            "```[A-Za-z]*| ?[{LATIN}]+| ?[{HANGUL}]+|[{KANA}]+|[{HAN}]+| ?[0-9]+|[{SPACE}]+|[^{SPACE}]"
        ),
        _ => return None,
    };
    Some(Regex::new(&source).expect("tokenizer pattern"))
}

pub struct Tokenizer {
    pieces: Vec<Vec<u8>>,
    ranks: HashMap<(u32, u32), (u32, u32)>,
    pattern: Option<Regex>,
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

impl Tokenizer {
    pub fn from_spec(spec: &Value) -> Result<Self, String> {
        let kind = spec.get("kind").and_then(Value::as_str).unwrap_or("bytes");
        let mut pieces: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        pieces.extend((0..5).map(|_| Vec::new()));
        let mut ranks = HashMap::new();
        let mut pattern_regex = None;
        match kind {
            "bytes" => {}
            "bpe" => {
                let version = spec.get("version").and_then(Value::as_u64).unwrap_or(1);
                pattern_regex = Some(pattern(version).ok_or("Unknown BPE pattern version")?);
                let merges = spec
                    .get("merges")
                    .and_then(Value::as_array)
                    .ok_or("Tokenizer has no merges")?;
                for (rank, pair) in merges.iter().enumerate() {
                    let a = pair.get(0).and_then(Value::as_u64).ok_or("Bad merge")? as u32;
                    let b = pair.get(1).and_then(Value::as_u64).ok_or("Bad merge")? as u32;
                    if a as usize >= pieces.len() || b as usize >= pieces.len() {
                        return Err("Bad merge".into());
                    }
                    ranks.insert((a, b), (rank as u32, pieces.len() as u32));
                    let mut piece = pieces[a as usize].clone();
                    piece.extend_from_slice(&pieces[b as usize]);
                    pieces.push(piece);
                }
            }
            _ => return Err("Unknown tokenizer".into()),
        }
        Ok(Self {
            pieces,
            ranks,
            pattern: pattern_regex,
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    fn encode_piece(&self, piece: &str) -> Vec<u32> {
        if let Some(hit) = self.cache.lock().unwrap().get(piece) {
            return hit.clone();
        }
        let mut sequence: Vec<u32> = piece.bytes().map(u32::from).collect();
        while sequence.len() > 1 {
            let mut best: Option<(u32, u32, u32, u32)> = None; // rank, token, a, b
            for pair in sequence.windows(2) {
                if let Some(&(rank, token)) = self.ranks.get(&(pair[0], pair[1])) {
                    if best.is_none_or(|b| rank < b.0) {
                        best = Some((rank, token, pair[0], pair[1]));
                    }
                }
            }
            let Some((_, token, a, b)) = best else { break };
            let mut merged = Vec::with_capacity(sequence.len());
            let mut i = 0;
            while i < sequence.len() {
                if i + 1 < sequence.len() && sequence[i] == a && sequence[i + 1] == b {
                    merged.push(token);
                    i += 2;
                } else {
                    merged.push(sequence[i]);
                    i += 1;
                }
            }
            sequence = merged;
        }
        let mut cache = self.cache.lock().unwrap();
        if cache.len() < 16384 {
            cache.insert(piece.to_owned(), sequence.clone());
        }
        sequence
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        match &self.pattern {
            None => text.bytes().map(u32::from).collect(),
            Some(pattern) => pattern
                .find_iter(text)
                .flat_map(|m| self.encode_piece(m.as_str()))
                .collect(),
        }
    }

    pub fn token_bytes(&self, token: u32) -> &[u8] {
        &self.pieces[token as usize]
    }
}

/// Turns token bytes into text as they arrive, holding back an incomplete UTF-8 sequence (like TextDecoder's stream mode).
#[derive(Default)]
pub struct Utf8Stream {
    held: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.held.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.held) {
                Ok(text) => {
                    out.push_str(text);
                    self.held.clear();
                    return out;
                }
                Err(error) => {
                    let good = error.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.held[..good]).unwrap());
                    match error.error_len() {
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.held.drain(..good + bad);
                        }
                        None => {
                            self.held.drain(..good);
                            return out;
                        }
                    }
                }
            }
        }
    }

    pub fn finish(&mut self) -> String {
        let out = if self.held.is_empty() {
            String::new()
        } else {
            "\u{FFFD}".into()
        };
        self.held.clear();
        out
    }
}
