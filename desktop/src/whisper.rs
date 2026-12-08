//! Whisper base.en (OpenAI, MIT) as ONNX: speech to text on this computer. A port of site/voice/whisper.js (the
//! website's listening model), run with ONNX Runtime instead of its WebAssembly build.
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;

pub const SAMPLE_RATE: u32 = 16000;
pub const MAX_SECONDS: usize = 30;
const N_FFT: usize = 400;
const HOP: usize = 160;
const MELS: usize = 80;
const FRAMES: usize = 3000;
const SAMPLES: usize = MAX_SECONDS * SAMPLE_RATE as usize;
const BINS: usize = N_FFT / 2 + 1;
const SOT: i64 = 50257;
const EOT: usize = 50256;
const NO_TIMESTAMPS: i64 = 50362;
const LAYERS: usize = 6;
const HEADS: usize = 8;
const HEAD_SIZE: usize = 64;
const VOCAB: usize = 51864;
/// generation_config.json's suppress_tokens: symbols Whisper should not write (music notes, brackets and so on).
const SUPPRESS: &[usize] = &[
    1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63, 90, 91, 92, 93, 357, 366, 438, 532, 685, 705, 796, 930, 1058,
    1220, 1267, 1279, 1303, 1343, 1377, 1391, 1635, 1782, 1875, 2162, 2361, 2488, 3467, 4008, 4211, 4600, 4808, 5299, 5855, 6329, 7203,
    9609, 9959, 10563, 10786, 11420, 11709, 11907, 13163, 13697, 13700, 14808, 15306, 16410, 16791, 17992, 19203, 19510, 20724, 22305,
    22935, 27007, 30109, 30420, 33409, 34949, 40283, 40493, 40549, 47282, 49146,
];

/// Whisper's log-mel spectrogram of up to 30 seconds of 16 kHz audio: 80 x 3000, mel-major (as whisper.js computes it).
pub fn log_mel(audio: &[f32]) -> Vec<f32> {
    // Slaney mel filters (librosa's default, as Whisper's feature extractor uses).
    let to_mel = |f: f64| if f < 1000.0 { 3.0 * f / 200.0 } else { 15.0 + 27.0 * (f / 1000.0).ln() / 6.4f64.ln() };
    let to_hz = |m: f64| if m < 15.0 { 200.0 * m / 3.0 } else { 1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp() };
    let top = to_mel(SAMPLE_RATE as f64 / 2.0);
    let points: Vec<f64> = (0..MELS + 2).map(|i| to_hz(top * i as f64 / (MELS + 1) as f64)).collect();
    let mut filters = vec![0f32; MELS * BINS];
    for m in 0..MELS {
        let (low, centre, high) = (points[m], points[m + 1], points[m + 2]);
        let norm = 2.0 / (high - low);
        for k in 0..BINS {
            let f = k as f64 * SAMPLE_RATE as f64 / N_FFT as f64;
            filters[m * BINS + k] = (((f - low) / (centre - low)).min((high - f) / (high - centre)).max(0.0) * norm) as f32;
        }
    }
    let window: Vec<f32> = (0..N_FFT).map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos()) as f32).collect();
    let mut cos = vec![0f32; BINS * N_FFT];
    let mut sin = vec![0f32; BINS * N_FFT];
    for k in 0..BINS {
        for n in 0..N_FFT {
            let angle = 2.0 * std::f64::consts::PI * (k * n % N_FFT) as f64 / N_FFT as f64;
            cos[k * N_FFT + n] = angle.cos() as f32;
            sin[k * N_FFT + n] = angle.sin() as f32;
        }
    }

    let length = audio.len().min(SAMPLES);
    let half = N_FFT / 2;
    let mut padded = vec![0f32; SAMPLES + N_FFT];
    padded[half..half + length].copy_from_slice(&audio[..length]);
    for i in 1..=half {
        padded[half - i] = padded[half + i];
        padded[half + SAMPLES - 1 + i] = padded[half + SAMPLES - 1 - i];
    }
    let used = FRAMES.min((length + half).div_ceil(HOP) + 1);
    // One column of 80 values per frame, computed in parallel, then laid out mel-major.
    let columns: Vec<[f32; MELS]> = (0..FRAMES)
        .into_par_iter()
        .map(|t| {
            let mut power = [0f32; BINS];
            if t < used {
                let mut frame = [0f32; N_FFT];
                for n in 0..N_FFT {
                    frame[n] = padded[t * HOP + n] * window[n];
                }
                for k in 0..BINS {
                    let (c, s) = (&cos[k * N_FFT..(k + 1) * N_FFT], &sin[k * N_FFT..(k + 1) * N_FFT]);
                    let (mut re, mut im) = (0f32, 0f32);
                    for n in 0..N_FFT {
                        re += frame[n] * c[n];
                        im -= frame[n] * s[n];
                    }
                    power[k] = re * re + im * im;
                }
            }
            let mut column = [0f32; MELS];
            for m in 0..MELS {
                let row = &filters[m * BINS..(m + 1) * BINS];
                let sum: f32 = row.iter().zip(&power).map(|(f, p)| f * p).sum();
                column[m] = sum.max(1e-10).log10();
            }
            column
        })
        .collect();
    let peak = columns.iter().flatten().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut mel = vec![0f32; MELS * FRAMES];
    for (t, column) in columns.iter().enumerate() {
        for m in 0..MELS {
            mel[m * FRAMES + t] = (column[m].max(peak - 8.0) + 4.0) / 4.0;
        }
    }
    mel
}

/// GPT-2 style byte-level tokens (Whisper's tokenizer, site/voice/whisper-tokens.json): decoding only.
pub struct Tokens {
    tokens: Vec<String>,
    unbytes: HashMap<char, u8>,
}

impl Tokens {
    pub fn from_json(json: &[u8]) -> Result<Self, String> {
        #[derive(serde::Deserialize)]
        struct File {
            tokens: Vec<String>,
        }
        let file: File = serde_json::from_slice(json).map_err(|e| format!("Whisper's word list is damaged: {e}"))?;
        let mut unbytes = HashMap::new();
        let mut extra = 0u32;
        for b in 0..=255u8 {
            let keep = (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
            let c = if keep { b as char } else {
                extra += 1;
                char::from_u32(256 + extra - 1).unwrap()
            };
            unbytes.insert(c, b);
        }
        Ok(Tokens { tokens: file.tokens, unbytes })
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let bytes: Vec<u8> = ids
            .iter()
            .filter_map(|&id| self.tokens.get(id))
            .flat_map(|token| token.chars().filter_map(|c| self.unbytes.get(&c).copied()))
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

pub struct Whisper {
    encoder: Session,
    decoder: Session,
    tokens: Tokens,
}

fn err(e: impl std::fmt::Display) -> String {
    format!("The listening model failed: {e}")
}

impl Whisper {
    pub fn new(encoder: Session, decoder: Session, tokens: Tokens) -> Self {
        Whisper { encoder, decoder, tokens }
    }

    /// What was said in `audio` (16 kHz mono, up to 30 seconds), greedily, as whisper.js transcribes it.
    pub fn transcribe(&mut self, audio: &[f32], max_tokens: usize) -> Result<String, String> {
        let mel = log_mel(audio);
        let input = Tensor::from_array(([1usize, MELS, FRAMES], mel)).map_err(err)?;
        let states = self
            .encoder
            .run(ort::inputs!["input_features" => input])
            .map_err(err)?
            .remove("last_hidden_state")
            .ok_or("The listening model gave no output.")?;

        let mut chosen: Vec<usize> = Vec::new();
        let mut past: Option<HashMap<String, DynValue>> = None;
        let mut input: Vec<i64> = vec![SOT, NO_TIMESTAMPS];
        for step in 0..max_tokens {
            let mut feeds: Vec<(Cow<str>, SessionInputValue)> = Vec::new();
            feeds.push(("input_ids".into(), Tensor::from_array(([1usize, input.len()], input.clone())).map_err(err)?.into()));
            feeds.push(("encoder_hidden_states".into(), (&states).into()));
            feeds.push(("use_cache_branch".into(), Tensor::from_array(([1usize], vec![past.is_some()])).map_err(err)?.into()));
            for i in 0..LAYERS {
                for part in ["decoder", "encoder"] {
                    for kind in ["key", "value"] {
                        let name = format!("past_key_values.{i}.{part}.{kind}");
                        let present = format!("present.{i}.{part}.{kind}");
                        let value: SessionInputValue = match past.as_ref().and_then(|p| p.get(&present)) {
                            Some(value) => value.into(),
                            None => Tensor::from_array(([1usize, HEADS, 0, HEAD_SIZE], Vec::<f32>::new())).map_err(err)?.into(),
                        };
                        feeds.push((name.into(), value));
                    }
                }
            }
            let mut out = self.decoder.run(feeds).map_err(err)?;
            let (shape, logits) = out["logits"].try_extract_tensor::<f32>().map_err(err)?;
            let vocab = shape[2] as usize;
            let offset = (input.len() - 1) * vocab;
            let mut row = logits[offset..offset + vocab.min(VOCAB)].to_vec();
            for &id in SUPPRESS {
                row[id] = f32::NEG_INFINITY;
            }
            for value in row.iter_mut().skip(EOT + 1) {
                *value = f32::NEG_INFINITY;
            }
            if step == 0 {
                row[220] = f32::NEG_INFINITY;
                row[EOT] = f32::NEG_INFINITY;
            }
            let best = (1..row.len()).fold(0, |best, id| if row[id] > row[best] { id } else { best });
            if best == EOT {
                break;
            }
            chosen.push(best);
            // Stop a loop ("the the the ...").
            let n = chosen.len();
            if n >= 12 && chosen[n - 4..] == chosen[n - 8..n - 4] && chosen[n - 4..] == chosen[n - 12..n - 8] {
                break;
            }
            let mut next = HashMap::new();
            for i in 0..LAYERS {
                for kind in ["key", "value"] {
                    let name = format!("present.{i}.decoder.{kind}");
                    next.insert(name.clone(), out.remove(&name).ok_or("The listening model lost its memory.")?);
                    // The encoder's keys and values are computed once, on the first step, then reused.
                    let name = format!("present.{i}.encoder.{kind}");
                    let value = match past.as_mut().and_then(|p| p.remove(&name)) {
                        Some(value) => value,
                        None => out.remove(&name).ok_or("The listening model lost its memory.")?,
                    };
                    next.insert(name, value);
                }
            }
            drop(out);
            past = Some(next);
            input = vec![best as i64];
        }
        Ok(self.tokens.decode(&chosen).trim().to_owned())
    }
}

/// Windowed-sinc resampling (the microphone's 44.1/48 kHz to Whisper's 16 kHz, Kokoro's 24 kHz to the speakers').
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = from as f64 / to as f64;
    let length = (samples.len() as f64 / ratio).floor() as usize;
    let cutoff = (to as f64 / from as f64).min(1.0) * 0.95;
    let taps = 16.0;
    (0..length)
        .into_par_iter()
        .map(|i| {
            let centre = i as f64 * ratio;
            let start = (centre - taps / cutoff).ceil().max(0.0) as usize;
            let end = ((centre + taps / cutoff).floor() as usize).min(samples.len() - 1);
            let (mut sum, mut weight) = (0.0f64, 0.0f64);
            for (j, sample) in samples.iter().enumerate().take(end + 1).skip(start) {
                let x = (j as f64 - centre) * cutoff;
                let w = 0.5 + 0.5 * (std::f64::consts::PI * (j as f64 - centre) * cutoff / taps).cos();
                let s = if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) } * w;
                sum += *sample as f64 * s;
                weight += s;
            }
            if weight != 0.0 { (sum / weight) as f32 } else { 0.0 }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn mel_of_silence_is_flat() {
        let mel = super::log_mel(&vec![0.0; 16000]);
        assert_eq!(mel.len(), 80 * 3000);
        assert!(mel.iter().all(|v| (*v - mel[0]).abs() < 1e-6));
    }

    #[test]
    fn resample_keeps_length_ratio() {
        let tone: Vec<f32> = (0..48000).map(|i| (i as f32 * 0.05).sin()).collect();
        assert_eq!(super::resample(&tone, 48000, 16000).len(), 16000);
    }
}
