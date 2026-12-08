//! Kani's model engine, ported from site/b1.js (format "kelus-b1-web" version 1): a GPT-style transformer with
//! LayerNorm, GELU, RoPE or learned positions, int8 per-channel weights and f32 norms. It runs on the CPU with rayon.
//! Same files as the website (b1.json + b1.bin), so a model the site serves runs here unchanged.
use crate::tokenizer::{ASSISTANT, BOS, EOS, PAD, Tokenizer, USER, Utf8Stream};
use rayon::prelude::*;
use regex::Regex;
use serde_json::Value;
use std::collections::HashSet;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Turn {
    pub role: Role,
    pub content: String,
}

pub struct Config {
    pub context: usize,
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
    pub vocab: usize,
    pub rope: bool,
    pub tied: bool,
}

/// An int8 matrix with one f32 scale per output column (`by_row` false) or per row (embedding tables).
struct Q8 {
    data: Vec<i8>,
    scale: Vec<f32>,
    rows: usize,
    cols: usize,
    by_row: bool,
}

enum Matrix {
    Q8(Q8),
    F32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

impl Matrix {
    fn rows(&self) -> usize {
        match self {
            Matrix::Q8(m) => m.rows,
            Matrix::F32 { rows, .. } => *rows,
        }
    }
    fn cols(&self) -> usize {
        match self {
            Matrix::Q8(m) => m.cols,
            Matrix::F32 { cols, .. } => *cols,
        }
    }

    /// Row `index` as f32 (embedding lookup).
    fn row(&self, index: usize) -> Vec<f32> {
        match self {
            Matrix::Q8(m) => {
                let scale = if m.by_row { m.scale[index] } else { 1.0 };
                let row = &m.data[index * m.cols..(index + 1) * m.cols];
                row.iter()
                    .enumerate()
                    .map(|(j, &v)| v as f32 * if m.by_row { scale } else { m.scale[j] })
                    .collect()
            }
            Matrix::F32 { data, cols, .. } => data[index * cols..(index + 1) * cols].to_vec(),
        }
    }

    /// out[t] = xs[t] · M for every input row t (M is rows × cols, row-major), split by columns across threads.
    fn multiply(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (rows, cols) = (self.rows(), self.cols());
        let threads = rayon::current_num_threads().max(1);
        let chunk = (cols / (threads * 4))
            .max(64)
            .next_multiple_of(32)
            .min(cols);
        let starts: Vec<usize> = (0..cols).step_by(chunk).collect();
        let parts: Vec<(usize, Vec<f32>)> = starts
            .par_iter()
            .map(|&c0| {
                let len = chunk.min(cols - c0);
                let mut acc = vec![0f32; xs.len() * len];
                for i in 0..rows {
                    match self {
                        Matrix::Q8(m) => {
                            let w = &m.data[i * cols + c0..i * cols + c0 + len];
                            for (t, x) in xs.iter().enumerate() {
                                let value = x[i];
                                if value != 0.0 {
                                    let out = &mut acc[t * len..(t + 1) * len];
                                    for (o, &v) in out.iter_mut().zip(w) {
                                        *o += value * v as f32;
                                    }
                                }
                            }
                        }
                        Matrix::F32 { data, .. } => {
                            let w = &data[i * cols + c0..i * cols + c0 + len];
                            for (t, x) in xs.iter().enumerate() {
                                let value = x[i];
                                if value != 0.0 {
                                    let out = &mut acc[t * len..(t + 1) * len];
                                    for (o, &v) in out.iter_mut().zip(w) {
                                        *o += value * v;
                                    }
                                }
                            }
                        }
                    }
                }
                if let Matrix::Q8(m) = self {
                    debug_assert!(!m.by_row);
                    for t in 0..xs.len() {
                        for (o, s) in acc[t * len..(t + 1) * len]
                            .iter_mut()
                            .zip(&m.scale[c0..c0 + len])
                        {
                            *o *= s;
                        }
                    }
                }
                (c0, acc)
            })
            .collect();
        let mut out = vec![vec![0f32; cols]; xs.len()];
        for (c0, acc) in parts {
            let len = acc.len() / xs.len();
            for (t, row) in out.iter_mut().enumerate() {
                row[c0..c0 + len].copy_from_slice(&acc[t * len..(t + 1) * len]);
            }
        }
        out
    }

    /// out[r] = row r · x, for every row (tied output embedding).
    fn rows_dot(&self, x: &[f32]) -> Vec<f32> {
        match self {
            Matrix::Q8(m) => (0..m.rows)
                .into_par_iter()
                .map(|r| {
                    let row = &m.data[r * m.cols..(r + 1) * m.cols];
                    let total: f32 = row.iter().zip(x).map(|(&v, &a)| v as f32 * a).sum();
                    if m.by_row { total * m.scale[r] } else { total }
                })
                .collect(),
            Matrix::F32 { data, rows, cols } => (0..*rows)
                .into_par_iter()
                .map(|r| {
                    data[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x)
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect(),
        }
    }
}

struct Norm {
    gain: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() as f64;
        let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
        let variance = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
        let scale = (variance + 1e-5).powf(-0.5);
        x.iter()
            .enumerate()
            .map(|(i, &v)| ((v as f64 - mean) * scale) as f32 * self.gain[i] + self.bias[i])
            .collect()
    }
}

struct Block {
    norm1: Norm,
    norm2: Norm,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    projection: Matrix,
    up: Matrix,
    down: Matrix,
}

pub struct Model {
    pub name: String,
    pub config: Config,
    pub tokenizer: Tokenizer,
    token: Matrix,
    position: Option<Matrix>,
    output: Option<Matrix>,
    blocks: Vec<Block>,
    finale: Norm,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

/// Key/value cache for one generation.
pub struct Cache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    length: usize,
}

#[derive(Clone, Copy)]
pub struct Settings {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
}

impl Model {
    pub fn load(manifest: Value, buffer: &[u8]) -> Result<Self, String> {
        if manifest["format"] != "kelus-b1-web" || manifest["version"] != 1 {
            return Err("Unsupported model files".into());
        }
        let c = &manifest["config"];
        let get = |key: &str| {
            c[key]
                .as_u64()
                .map(|v| v as usize)
                .ok_or(format!("Model config has no {key}"))
        };
        let config = Config {
            context: get("context")?,
            width: get("width")?,
            heads: get("heads")?,
            layers: get("layers")?,
            vocab: get("vocab_size")?,
            rope: c["positions"] == "rope",
            tied: c["tie_embeddings"].as_bool().unwrap_or(false),
        };
        let tokenizer = Tokenizer::from_spec(&manifest["tokenizer"])?;
        if tokenizer.vocab_size() != config.vocab || config.width % config.heads != 0 {
            return Err("Model and tokenizer do not match".into());
        }
        let floats = buffer.len() / 4;
        let f32_at = |offset: usize, size: usize| -> Result<Vec<f32>, String> {
            if offset + size > floats {
                return Err("Model weights are incomplete".into());
            }
            Ok(buffer[offset * 4..(offset + size) * 4]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect())
        };
        let mut tensors = std::collections::HashMap::new();
        for tensor in manifest["tensors"]
            .as_array()
            .ok_or("Model has no tensors")?
        {
            let name = tensor["name"]
                .as_str()
                .ok_or("Tensor has no name")?
                .to_owned();
            let shape: Vec<usize> = tensor["shape"]
                .as_array()
                .ok_or("Tensor has no shape")?
                .iter()
                .filter_map(|v| v.as_u64())
                .map(|v| v as usize)
                .collect();
            let size: usize = shape.iter().product();
            let (rows, cols) = if shape.len() == 2 {
                (shape[0], shape[1])
            } else {
                (1, size)
            };
            let matrix = if tensor["dtype"] == "int8" {
                let by_row = tensor["scale_axis"] == 1;
                let start = tensor["byte_offset"]
                    .as_u64()
                    .ok_or("int8 tensor has no byte_offset")? as usize;
                if start + size > buffer.len() {
                    return Err("Model weights are incomplete".into());
                }
                let scales = if by_row { rows } else { cols };
                let scale = f32_at(
                    tensor["scale"].as_u64().ok_or("int8 tensor has no scale")? as usize,
                    scales,
                )?;
                let data = buffer[start..start + size]
                    .iter()
                    .map(|&b| b as i8)
                    .collect();
                Matrix::Q8(Q8 {
                    data,
                    scale,
                    rows,
                    cols,
                    by_row,
                })
            } else {
                let offset = tensor["offset"].as_u64().ok_or("Tensor has no offset")? as usize;
                Matrix::F32 {
                    data: f32_at(offset, size)?,
                    rows,
                    cols,
                }
            };
            tensors.insert(name, matrix);
        }
        let mut take = |name: &str| {
            tensors
                .remove(name)
                .ok_or(format!("Model is missing {name}"))
        };
        let vector = |m: Matrix| match m {
            Matrix::F32 { data, .. } => Ok(data),
            Matrix::Q8(_) => Err("Expected an f32 vector".to_string()),
        };
        let mut blocks = Vec::new();
        for layer in 0..config.layers {
            let p = format!("block{layer}.");
            blocks.push(Block {
                norm1: Norm {
                    gain: vector(take(&format!("{p}norm1.gain"))?)?,
                    bias: vector(take(&format!("{p}norm1.bias"))?)?,
                },
                norm2: Norm {
                    gain: vector(take(&format!("{p}norm2.gain"))?)?,
                    bias: vector(take(&format!("{p}norm2.bias"))?)?,
                },
                q: take(&format!("{p}q"))?,
                k: take(&format!("{p}k"))?,
                v: take(&format!("{p}v"))?,
                projection: take(&format!("{p}projection"))?,
                up: take(&format!("{p}up"))?,
                down: take(&format!("{p}down"))?,
            });
        }
        let finale = Norm {
            gain: vector(take("final.gain")?)?,
            bias: vector(take("final.bias")?)?,
        };
        let token = take("token")?;
        let position = if config.rope {
            None
        } else {
            Some(take("position")?)
        };
        let output = if config.tied {
            None
        } else {
            Some(take("output")?)
        };
        let head = config.width / config.heads;
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        if config.rope {
            let half = head / 2;
            cos = vec![0f32; config.context * head];
            sin = vec![0f32; config.context * head];
            for position in 0..config.context {
                for i in 0..half {
                    let angle = position as f64 * 10000f64.powf(-(i as f64) / half as f64);
                    let base = position * head;
                    cos[base + i] = angle.cos() as f32;
                    cos[base + i + half] = angle.cos() as f32;
                    sin[base + i] = angle.sin() as f32;
                    sin[base + i + half] = angle.sin() as f32;
                }
            }
        }
        let name = manifest["name"].as_str().unwrap_or("Kani").to_owned();
        Ok(Self {
            name,
            config,
            tokenizer,
            token,
            position,
            output,
            blocks,
            finale,
            cos,
            sin,
        })
    }

    pub fn new_cache(&self) -> Cache {
        Cache {
            keys: vec![Vec::new(); self.config.layers],
            values: vec![Vec::new(); self.config.layers],
            length: 0,
        }
    }

    fn rotate(&self, vector: &mut [f32], position: usize) {
        let head = self.config.width / self.config.heads;
        let half = head / 2;
        let base = position * head;
        for chunk in vector.chunks_exact_mut(head) {
            let original = chunk.to_vec();
            for i in 0..head {
                let turned = if i < half {
                    -original[i + half]
                } else {
                    original[i - half]
                };
                chunk[i] = original[i] * self.cos[base + i] + turned * self.sin[base + i];
            }
        }
    }

    fn attend(&self, q: &[f32], keys: &[f32], values: &[f32], position: usize) -> Vec<f32> {
        let d = self.config.width;
        let hw = d / self.config.heads;
        let scale = (hw as f32).powf(-0.5);
        let per_head = |head: usize| -> Vec<f32> {
            let offset = head * hw;
            let qh = &q[offset..offset + hw];
            let mut scores: Vec<f32> = (0..=position)
                .map(|p| {
                    keys[p * d + offset..p * d + offset + hw]
                        .iter()
                        .zip(qh)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let highest = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - highest).exp();
                total += *s;
            }
            let mut mixed = vec![0f32; hw];
            for (p, s) in scores.iter().enumerate() {
                let weight = s / total;
                for (m, v) in mixed
                    .iter_mut()
                    .zip(&values[p * d + offset..p * d + offset + hw])
                {
                    *m += weight * v;
                }
            }
            mixed
        };
        let heads: Vec<Vec<f32>> = if position >= 128 {
            (0..self.config.heads)
                .into_par_iter()
                .map(per_head)
                .collect()
        } else {
            (0..self.config.heads).map(per_head).collect()
        };
        heads.concat()
    }

    /// Logits for the token after `tokens`, reusing (and extending) `cache` for the tokens it already holds.
    pub fn next_logits(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>, String> {
        let (d, context) = (self.config.width, self.config.context);
        let start = cache.length;
        if !(tokens.len() > start && tokens.len() <= context) {
            return Err("Expected new tokens within the context limit".into());
        }
        let mut last = Vec::new();
        let mut position = start;
        while position < tokens.len() {
            let count = (tokens.len() - position).min(64);
            let positions: Vec<usize> = (position..position + count).collect();
            let mut xs: Vec<Vec<f32>> = Vec::with_capacity(count);
            for &p in &positions {
                let token = tokens[p] as usize;
                if token >= self.config.vocab {
                    return Err("Invalid token ID".into());
                }
                let mut row = self.token.row(token);
                if let Some(table) = &self.position {
                    for (a, b) in row.iter_mut().zip(table.row(p)) {
                        *a += b;
                    }
                }
                xs.push(row);
            }
            for (layer, block) in self.blocks.iter().enumerate() {
                let normalized: Vec<Vec<f32>> = xs.iter().map(|x| block.norm1.apply(x)).collect();
                let mut q = block.q.multiply(&normalized);
                let mut k = block.k.multiply(&normalized);
                let v = block.v.multiply(&normalized);
                for (t, &p) in positions.iter().enumerate() {
                    if self.config.rope {
                        self.rotate(&mut q[t], p);
                        self.rotate(&mut k[t], p);
                    }
                    let keys = &mut cache.keys[layer];
                    let values = &mut cache.values[layer];
                    keys.truncate(p * d);
                    values.truncate(p * d);
                    keys.extend_from_slice(&k[t]);
                    values.extend_from_slice(&v[t]);
                }
                let (keys, values) = (&cache.keys[layer], &cache.values[layer]);
                let mixed: Vec<Vec<f32>> = positions
                    .iter()
                    .enumerate()
                    .map(|(t, &p)| self.attend(&q[t], keys, values, p))
                    .collect();
                let projected = block.projection.multiply(&mixed);
                for (x, p) in xs.iter_mut().zip(&projected) {
                    for (a, b) in x.iter_mut().zip(p) {
                        *a += b;
                    }
                }
                let normalized: Vec<Vec<f32>> = xs.iter().map(|x| block.norm2.apply(x)).collect();
                let mut hidden = block.up.multiply(&normalized);
                for h in hidden.iter_mut() {
                    for value in h.iter_mut() {
                        let v = *value as f64;
                        *value = (0.5
                            * v
                            * (1.0
                                + ((2.0 / std::f64::consts::PI).sqrt()
                                    * (v + 0.044715 * v * v * v))
                                    .tanh())) as f32;
                    }
                }
                let down = block.down.multiply(&hidden);
                for (x, p) in xs.iter_mut().zip(&down) {
                    for (a, b) in x.iter_mut().zip(p) {
                        *a += b;
                    }
                }
            }
            last = xs.pop().unwrap();
            position += count;
        }
        cache.length = tokens.len();
        let final_x = self.finale.apply(&last);
        Ok(match &self.output {
            Some(output) => output.multiply(&[final_x]).remove(0),
            None => self.token.rows_dot(&final_x),
        })
    }

    /// The prompt tokens, after dropping the oldest turns (two at a time) until the reply fits.
    pub fn prepare_prompt(
        &self,
        messages: &[Turn],
        reserve: usize,
    ) -> Result<(Vec<u32>, usize), String> {
        let context = self.config.context;
        let reserve = reserve.min((context / 3).max(1));
        let mut skip = 0;
        let mut tokens = conversation(&messages[skip..], &self.tokenizer)?;
        while tokens.len() + reserve > context && messages.len() - skip > 1 {
            skip += 2;
            tokens = conversation(&messages[skip..], &self.tokenizer)?;
        }
        if tokens.len() > context - (context / 4).clamp(2, 16) {
            return Err(
                "This message is longer than the model's context. Shorten it or start a new chat."
                    .into(),
            );
        }
        Ok((tokens, skip))
    }

    /// Generate a reply, calling `on_text` with each new piece of text. Stops early when `stop` is set.
    pub fn generate(
        &self,
        messages: &[Turn],
        settings: Settings,
        stop: &AtomicBool,
        mut on_text: impl FnMut(&str),
    ) -> Result<Usage, String> {
        let (mut tokens, _) = self.prepare_prompt(messages, settings.max_tokens)?;
        let mut usage = Usage {
            input: tokens.len(),
            output: 0,
        };
        let mut cache = self.new_cache();
        let mut decoder = Utf8Stream::default();
        let mut said = Repeats::new();
        let mut random = Random::seeded();
        let steps = settings.max_tokens.min(self.config.context - tokens.len());
        let mut generated = Vec::new();
        for _ in 0..steps {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let mut logits = self.next_logits(&tokens, &mut cache)?;
            let token = pick_token(
                &mut logits,
                settings.temperature,
                settings.top_k,
                &mut random,
            );
            if token == EOS {
                break;
            }
            tokens.push(token);
            generated.push(token);
            usage.output += 1;
            let text = said.push(&decoder.push(self.tokenizer.token_bytes(token)));
            if !text.is_empty() {
                on_text(&text);
            }
            if said.stopped || looping(&generated, 4, 32, 32) {
                break;
            }
        }
        let tail = said.push(&decoder.finish()) + &said.finish();
        if !tail.is_empty() {
            on_text(&tail);
        }
        Ok(usage)
    }
}

pub struct Usage {
    pub input: usize,
    pub output: usize,
}

pub fn conversation(messages: &[Turn], tokenizer: &Tokenizer) -> Result<Vec<u32>, String> {
    if messages.is_empty() {
        return Err("Expected a nonempty messages list".into());
    }
    let mut tokens = vec![BOS];
    let mut expected = Role::User;
    for message in messages {
        if message.role != expected {
            return Err("Messages must alternate user and assistant, beginning with user".into());
        }
        tokens.push(if expected == Role::User {
            USER
        } else {
            ASSISTANT
        });
        tokens.extend(tokenizer.encode(&message.content));
        if expected == Role::Assistant {
            tokens.push(EOS);
        }
        expected = if expected == Role::User {
            Role::Assistant
        } else {
            Role::User
        };
    }
    if expected != Role::Assistant {
        return Err("A generation prompt must end with a user message".into());
    }
    tokens.push(ASSISTANT);
    Ok(tokens)
}

/// xorshift64*, seeded from the clock: sampling needs no stronger randomness.
pub struct Random(u64);

impl Random {
    pub fn seeded() -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1);
        Random(nanos | 1)
    }
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / (1u64 << 24) as f32
    }
}

pub fn pick_token(logits: &mut [f32], temperature: f32, top_k: usize, random: &mut Random) -> u32 {
    for blocked in [PAD, BOS, USER, ASSISTANT] {
        logits[blocked as usize] = f32::NEG_INFINITY;
    }
    if temperature == 0.0 {
        let mut best = 0;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        return best as u32;
    }
    let mut top: Vec<usize> = (0..logits.len()).collect();
    top.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    top.truncate(top_k.max(1));
    let highest = logits[top[0]] / temperature;
    let weights: Vec<f32> = top
        .iter()
        .map(|&i| (logits[i] / temperature - highest).exp())
        .collect();
    let total: f32 = weights.iter().sum();
    let mut pick = random.next() * total;
    for (i, w) in weights.iter().enumerate() {
        pick -= w;
        if pick <= 0.0 {
            return top[i] as u32;
        }
    }
    *top.last().unwrap() as u32
}

/// True when the end of `generated` repeats one short stretch over and over (site/b1.js `looping`).
pub fn looping(generated: &[u32], repeats: usize, least: usize, longest: usize) -> bool {
    for period in 1..=longest {
        let span = period * repeats.max(least.div_ceil(period));
        if span > generated.len() {
            break;
        }
        let n = generated.len();
        if (n - span + period..n).all(|i| generated[i] == generated[i - period]) {
            return true;
        }
    }
    false
}

static LIST_MARK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(?:\d+[.)]?|[-*•])(?:\s+|$)").unwrap());
static NOT_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\p{L}\p{N}']+").unwrap());
static ENDED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"[.!?]["')\]]?\s$"#).unwrap());
static FENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*```").unwrap());

/// Stops a reply that starts saying the same sentence again (site/b1.js `Repeats`); code blocks pass through.
pub struct Repeats {
    least: usize,
    start: usize,
    said: HashSet<String>,
    starts: HashSet<String>,
    sentence: String,
    line: String,
    held: String,
    fenced: bool,
    pub stopped: bool,
}

impl Repeats {
    pub fn new() -> Self {
        Self {
            least: 4,
            start: 8,
            said: HashSet::new(),
            starts: HashSet::new(),
            sentence: String::new(),
            line: String::new(),
            held: String::new(),
            fenced: false,
            stopped: false,
        }
    }

    fn plain(text: &str) -> String {
        let lower = text.to_lowercase();
        let unlisted = LIST_MARK.replace(&lower, "");
        NOT_WORD.replace_all(&unlisted, " ").trim().to_owned()
    }

    pub fn push(&mut self, text: &str) -> String {
        let mut shown = String::new();
        for ch in text.chars() {
            if self.stopped {
                break;
            }
            self.held.push(ch);
            self.sentence.push(ch);
            self.line.push(ch);
            let newline = ch == '\n';
            if self.fenced {
                shown.push_str(&self.held);
                self.held.clear();
                self.sentence.clear();
            } else {
                let plain = Self::plain(&self.sentence);
                let words: Vec<&str> = if plain.is_empty() {
                    vec![""]
                } else {
                    plain.split(' ').collect()
                };
                let ended = !plain.is_empty() && (newline || ENDED.is_match(&self.sentence));
                let opening = words[..words.len().min(self.start)].join(" ");
                if (ended && words.len() >= self.least && self.said.contains(&plain))
                    || (words.len() > self.start && self.starts.contains(&opening))
                {
                    self.stopped = true;
                    self.held.clear();
                    break;
                }
                if ended && words.len() >= self.least {
                    self.said.insert(plain.clone());
                    if words.len() >= self.start {
                        self.starts.insert(opening);
                    }
                }
                if ended || newline || !self.said.iter().any(|s| s.starts_with(&plain)) {
                    let trimmed = self.held.trim_end().len();
                    shown.push_str(&self.held[..trimmed]);
                    self.held = self.held[trimmed..].to_owned();
                }
                if ended || newline {
                    self.sentence.clear();
                }
            }
            if newline {
                if FENCE.is_match(&self.line) {
                    self.fenced = !self.fenced;
                }
                self.line.clear();
            }
        }
        shown
    }

    pub fn finish(&mut self) -> String {
        let rest = if self.stopped {
            String::new()
        } else {
            std::mem::take(&mut self.held)
        };
        self.held.clear();
        rest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looping_finds_short_repeats() {
        let mut generated: Vec<u32> = (0..40).collect();
        generated.extend(std::iter::repeat_n([1, 2], 20).flatten());
        assert!(looping(&generated, 4, 32, 32));
        assert!(!looping(&(0..100).collect::<Vec<_>>(), 4, 32, 32));
    }

    #[test]
    fn repeats_stops_a_sentence_said_twice() {
        let mut said = Repeats::new();
        let out =
            said.push("I like the sea very much. Next one here. I like the sea very much. More.");
        assert!(said.stopped);
        assert_eq!(out, "I like the sea very much. Next one here.");
    }
}
