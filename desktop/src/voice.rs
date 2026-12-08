//! Voice chat: talk to Kani with the microphone and hear replies, all on this computer. The same models as the
//! website's voice tools (Whisper base.en to listen, Kokoro-82M to speak), run with ONNX Runtime, which ships beside the
//! app (Kani.app/Contents/Frameworks on macOS, next to Kani.exe on Windows). The models download once, on first use.
use crate::models;
use crate::speech::{self, Dictionary, KOKORO_RATE, Kokoro};
use crate::whisper::{self, Whisper};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use ort::session::Session;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct VoiceFile {
    pub name: &'static str,
    pub url: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

macro_rules! whisper {
    ($file:literal) => {
        concat!("https://huggingface.co/onnx-community/whisper-base.en/resolve/51eefc0af78b103839eda9e7e4f4186acc6517fe/onnx/", $file)
    };
}
macro_rules! kokoro {
    ($file:literal) => {
        concat!("https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/", $file)
    };
}

/// Fixed revisions, checked against their SHA-256 (the list in site/voice/models.js, plus the website's word lists).
/// Whisper base.en is OpenAI's (MIT), Kokoro-82M is hexgrad's (Apache-2.0), the CMU dictionary is BSD-style.
pub const FILES: &[VoiceFile] = &[
    VoiceFile { name: "encoder.onnx", url: whisper!("encoder_model_quantized.onnx"), bytes: 23_201_320, sha256: "6e8001198c490bbae018c0044f630c2915efb826bad957006ce36152d0ab2a10" },
    VoiceFile { name: "decoder.onnx", url: whisper!("decoder_model_merged_quantized.onnx"), bytes: 53_692_803, sha256: "dd4761a3f7add26afda3512abff4706920404c2517e85a9f2ff090b0c0987909" },
    VoiceFile { name: "kokoro.onnx", url: kokoro!("onnx/model_quantized.onnx"), bytes: 92_361_116, sha256: "fbae9257e1e05ffc727e951ef9b9c98418e6d79f1c9b6b13bd59f5c9028a1478" },
    VoiceFile { name: "af_heart.bin", url: kokoro!("voices/af_heart.bin"), bytes: 522_240, sha256: "d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b" },
    VoiceFile { name: "am_michael.bin", url: kokoro!("voices/am_michael.bin"), bytes: 522_240, sha256: "1d1f21dd8da39c30705cd4c75d039d265e9bc4a2a93ed09bc9e1b1225eb95ba1" },
    VoiceFile { name: "cmudict.txt", url: "https://kani.kelus.org/voice/cmudict.txt", bytes: 3_292_832, sha256: "9c8bcb6765604497a21275b1cb8750281b0608e62b4e79045cde725b90cc3aab" },
    VoiceFile { name: "whisper-tokens.json", url: "https://kani.kelus.org/voice/whisper-tokens.json", bytes: 1_064_265, sha256: "383f19757c9b7d802be4eca5af9c30d92e6f30ff987b06ebd046db285837c096" },
];

/// The voices people can pick: (file stem, label).
pub const VOICES: &[(&str, &str)] = &[("af_heart", "Heart"), ("am_michael", "Michael")];

pub fn total_bytes() -> u64 {
    FILES.iter().map(|f| f.bytes).sum()
}

pub fn dir() -> PathBuf {
    models::models_dir().join("voice")
}

pub fn is_downloaded() -> bool {
    FILES.iter().all(|f| std::fs::metadata(dir().join(f.name)).is_ok_and(|m| m.len() == f.bytes))
}

pub fn delete() -> std::io::Result<()> {
    if std::env::var_os("KANI_MODEL_DIR").is_some() {
        return Err(std::io::Error::other("Models in KANI_MODEL_DIR are not deleted by the app."));
    }
    std::fs::remove_dir_all(dir())
}

/// Download every voice file that is missing, verify each, then move it into place.
pub fn download(progress: Arc<models::Progress>) -> Result<(), String> {
    let agent = models::agent();
    let folder = dir();
    std::fs::create_dir_all(&folder).map_err(|e| format!("Could not create {}: {e}", folder.display()))?;
    progress.total.store(total_bytes(), Ordering::Relaxed);
    let mut before = 0u64;
    for file in FILES {
        let target = folder.join(file.name);
        if std::fs::metadata(&target).is_ok_and(|m| m.len() == file.bytes) {
            before += file.bytes;
            progress.done.store(before, Ordering::Relaxed);
            continue;
        }
        let part = folder.join(format!("{}.part", file.name));
        let mut response = agent.get(file.url).call().map_err(|e| format!("Could not download the voice models: {e}"))?;
        let mut reader = response.body_mut().with_config().limit(file.bytes + 1).reader();
        let mut out = std::fs::File::create(&part).map_err(|e| format!("Could not write {}: {e}", part.display()))?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 1 << 20];
        let mut done = 0u64;
        loop {
            if progress.cancel.load(Ordering::Relaxed) {
                drop(out);
                let _ = std::fs::remove_file(&part);
                return Err("Download canceled.".into());
            }
            let n = reader.read(&mut buffer).map_err(|e| format!("The download stopped: {e}"))?;
            if n == 0 {
                break;
            }
            hasher.update(&buffer[..n]);
            out.write_all(&buffer[..n]).map_err(|e| format!("Could not save the voice models (is the disk full?): {e}"))?;
            done += n as u64;
            progress.done.store(before + done, Ordering::Relaxed);
        }
        drop(out);
        if done != file.bytes || models::hex(&hasher.finalize()) != file.sha256 {
            let _ = std::fs::remove_file(&part);
            return Err("The voice download failed verification. Try again.".into());
        }
        std::fs::rename(&part, &target).map_err(|e| e.to_string())?;
        before += file.bytes;
    }
    Ok(())
}

const RUNTIME: &str = if cfg!(windows) { "onnxruntime.dll" } else if cfg!(target_os = "macos") { "libonnxruntime.dylib" } else { "libonnxruntime.so" };

/// ONNX Runtime's library: KANI_ORT if set, beside the program (Windows), in the app's Frameworks folder (macOS), or
/// the copy package.sh unpacks into target/onnxruntime (running from source).
pub fn runtime() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("KANI_ORT") {
        return Some(PathBuf::from(path));
    }
    let exe = std::env::current_exe().ok()?;
    let here = exe.parent()?;
    let platform = if cfg!(windows) { "win-x64" } else { "osx-arm64" };
    [
        here.join(RUNTIME),
        here.join("../Frameworks").join(RUNTIME),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/onnxruntime").join(platform).join(RUNTIME),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

/// Why voice cannot work on this computer, if it cannot.
pub fn unavailable() -> Option<&'static str> {
    if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        return Some("Voice needs a Mac with Apple silicon.");
    }
    if runtime().is_none() {
        return Some("Voice needs ONNX Runtime, which is missing from this copy of Kani. Download Kani again.");
    }
    None
}

/// Sound waiting to play, at the speakers' rate, shared with the audio callback.
type Queue = Arc<Mutex<VecDeque<f32>>>;

enum Job {
    Transcribe(Vec<f32>),
    Speak { id: u64, text: String, voice: String, speed: f32, queue: Queue, rate: u32 },
}

pub enum Event {
    Heard(Result<String, String>),
    SpeakFailed(String),
}

/// Runs the voice models on a background thread, loading each on first use.
pub struct Worker {
    jobs: Sender<Job>,
    pub events: Receiver<Event>,
    /// The speech now wanted; a newer number (or 0) makes the worker drop what it is reading.
    speech: Arc<AtomicU64>,
    pub synthesizing: Arc<AtomicBool>,
}

impl Worker {
    pub fn start() -> Self {
        let (jobs, inbox) = channel::<Job>();
        let (send, events) = channel();
        let speech = Arc::new(AtomicU64::new(0));
        let synthesizing = Arc::new(AtomicBool::new(false));
        let (wanted, busy) = (speech.clone(), synthesizing.clone());
        std::thread::spawn(move || {
            let mut models = Loaded::default();
            for job in inbox {
                match job {
                    Job::Transcribe(audio) => {
                        let result = models.whisper().and_then(|w| w.transcribe(&audio, 160));
                        let _ = send.send(Event::Heard(result));
                    }
                    Job::Speak { id, text, voice, speed, queue, rate } => {
                        if wanted.load(Ordering::Relaxed) != id {
                            continue;
                        }
                        busy.store(true, Ordering::Relaxed);
                        if let Err(error) = models.speak(&text, &voice, speed, &queue, rate, || wanted.load(Ordering::Relaxed) == id) {
                            let _ = send.send(Event::SpeakFailed(error));
                        }
                        busy.store(false, Ordering::Relaxed);
                    }
                }
            }
        });
        Worker { jobs, events, speech, synthesizing }
    }

    pub fn transcribe(&self, audio: Vec<f32>) {
        let _ = self.jobs.send(Job::Transcribe(audio));
    }

    /// Read `text` aloud through `player`, replacing anything being read now.
    pub fn speak(&self, player: &Player, text: &str, voice: &str, speed: f32) {
        let id = self.speech.fetch_add(1, Ordering::Relaxed) + 1;
        player.clear();
        let _ = self.jobs.send(Job::Speak {
            id,
            text: text.to_owned(),
            voice: voice.to_owned(),
            speed,
            queue: player.queue.clone(),
            rate: player.rate,
        });
    }

    pub fn stop_speaking(&self, player: Option<&Player>) {
        self.speech.fetch_add(1, Ordering::Relaxed);
        if let Some(player) = player {
            player.clear();
        }
    }
}

#[derive(Default)]
struct Loaded {
    environment: Option<ort::environment::Environment>,
    whisper: Option<Whisper>,
    kokoro: Option<Kokoro>,
    words: Option<Dictionary>,
}

impl Loaded {
    fn environment(&mut self) -> Result<ort::environment::Environment, String> {
        if let Some(environment) = &self.environment {
            return Ok(environment.clone());
        }
        let path = runtime().ok_or("ONNX Runtime is missing from this copy of Kani.")?;
        let environment = ort::init_from(&path)
            .map_err(|e| format!("Could not start ONNX Runtime ({}): {e}", path.display()))?
            .with_name("kani-voice")
            .build()
            .map_err(|e| format!("Could not start ONNX Runtime: {e}"))?;
        self.environment = Some(environment.clone());
        Ok(environment)
    }

    fn session(&mut self, name: &str) -> Result<Session, String> {
        let environment = self.environment()?;
        let path = dir().join(name);
        Session::builder(&environment)
            .map_err(|e| e.to_string())?
            .commit_from_file(&path)
            .map_err(|e| format!("Could not load {name}: {e}"))
    }

    fn whisper(&mut self) -> Result<&mut Whisper, String> {
        if self.whisper.is_none() {
            let tokens = whisper::Tokens::from_json(&std::fs::read(dir().join("whisper-tokens.json")).map_err(|e| e.to_string())?)?;
            let (encoder, decoder) = (self.session("encoder.onnx")?, self.session("decoder.onnx")?);
            self.whisper = Some(Whisper::new(encoder, decoder, tokens));
        }
        Ok(self.whisper.as_mut().unwrap())
    }

    fn speak(&mut self, text: &str, voice: &str, speed: f32, queue: &Queue, rate: u32, wanted: impl Fn() -> bool) -> Result<(), String> {
        if self.words.is_none() {
            let text = std::fs::read_to_string(dir().join("cmudict.txt")).map_err(|e| e.to_string())?;
            self.words = Some(speech::parse_dictionary(&text));
        }
        if self.kokoro.is_none() {
            let session = self.session("kokoro.onnx")?;
            let mut voices = HashMap::new();
            for (name, _) in VOICES {
                let bytes = std::fs::read(dir().join(format!("{name}.bin"))).map_err(|e| e.to_string())?;
                voices.insert(name.to_string(), bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect());
            }
            self.kokoro = Some(Kokoro::new(session, voices));
        }
        let chunks = speech::kokoro_chunks(text, self.words.as_ref().unwrap(), 400);
        let kokoro = self.kokoro.as_mut().unwrap();
        for chunk in chunks {
            if !wanted() {
                return Ok(());
            }
            let samples = whisper::resample(&kokoro.speak(&chunk, voice, speed)?, KOKORO_RATE, rate);
            if !wanted() {
                return Ok(());
            }
            queue.lock().unwrap().extend(samples);
        }
        Ok(())
    }
}

fn stream_error(error: cpal::Error) {
    eprintln!("audio: {error}");
}

/// The speakers: plays whatever the worker puts in its queue.
pub struct Player {
    _stream: cpal::Stream,
    queue: Queue,
    pub rate: u32,
}

impl Player {
    pub fn start() -> Result<Self, String> {
        let device = cpal::default_host().default_output_device().ok_or("No speakers or headphones were found.")?;
        let config = device.default_output_config().map_err(|e| format!("Could not use the speakers: {e}"))?;
        let rate = config.sample_rate();
        let channels = config.channels() as usize;
        let queue: Queue = Arc::new(Mutex::new(VecDeque::new()));
        let feed = queue.clone();
        let stream = match config.sample_format() {
            cpal::SampleFormat::F32 => device.build_output_stream(
                config.into(),
                move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    let mut queue = feed.lock().unwrap();
                    for frame in data.chunks_mut(channels) {
                        frame.fill(queue.pop_front().unwrap_or(0.0));
                    }
                },
                stream_error,
                None,
            ),
            cpal::SampleFormat::I16 => device.build_output_stream(
                config.into(),
                move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                    let mut queue = feed.lock().unwrap();
                    for frame in data.chunks_mut(channels) {
                        frame.fill((queue.pop_front().unwrap_or(0.0).clamp(-1.0, 1.0) * 32767.0) as i16);
                    }
                },
                stream_error,
                None,
            ),
            other => return Err(format!("The speakers use a sample format Kani cannot play ({other}).")),
        }
        .map_err(|e| format!("Could not use the speakers: {e}"))?;
        stream.play().map_err(|e| format!("Could not use the speakers: {e}"))?;
        Ok(Player { _stream: stream, queue, rate })
    }

    pub fn clear(&self) {
        self.queue.lock().unwrap().clear();
    }

    pub fn playing(&self) -> bool {
        !self.queue.lock().unwrap().is_empty()
    }
}

/// The microphone, while the person speaks: mono samples at the device's rate, and how loud it is now (for the meter).
pub struct Recorder {
    _stream: cpal::Stream,
    samples: Arc<Mutex<Vec<f32>>>,
    level: Arc<AtomicU32>,
    rate: u32,
    pub started: Instant,
}

impl Recorder {
    pub fn start() -> Result<Self, String> {
        let device = cpal::default_host().default_input_device().ok_or("No microphone was found.")?;
        let config = device.default_input_config().map_err(|e| format!("Could not use the microphone: {e}"))?;
        let rate = config.sample_rate();
        let channels = config.channels() as usize;
        let limit = rate as usize * whisper::MAX_SECONDS;
        let samples = Arc::new(Mutex::new(Vec::with_capacity(limit)));
        let level = Arc::new(AtomicU32::new(0));
        fn take(frames: impl Iterator<Item = f32>, samples: &Mutex<Vec<f32>>, level: &AtomicU32, limit: usize) {
            let mut samples = samples.lock().unwrap();
            let mut peak = 0f32;
            for sample in frames {
                if samples.len() < limit {
                    samples.push(sample);
                }
                peak = peak.max(sample.abs());
            }
            level.store(peak.to_bits(), Ordering::Relaxed);
        }
        let (s, l) = (samples.clone(), level.clone());
        let stream = match config.sample_format() {
            cpal::SampleFormat::F32 => device.build_input_stream(
                config.into(),
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    take(data.chunks(channels).map(|f| f.iter().sum::<f32>() / channels as f32), &s, &l, limit)
                },
                stream_error,
                None,
            ),
            cpal::SampleFormat::I16 => device.build_input_stream(
                config.into(),
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    take(data.chunks(channels).map(|f| f.iter().map(|&v| v as f32 / 32768.0).sum::<f32>() / channels as f32), &s, &l, limit)
                },
                stream_error,
                None,
            ),
            other => return Err(format!("The microphone uses a sample format Kani cannot read ({other}).")),
        }
        .map_err(|e| format!("Could not use the microphone: {e}"))?;
        stream.play().map_err(|e| format!("Could not use the microphone: {e}"))?;
        Ok(Recorder { _stream: stream, samples, level, rate, started: Instant::now() })
    }

    /// How loud the last moment was, 0 to 1.
    pub fn level(&self) -> f32 {
        f32::from_bits(self.level.load(Ordering::Relaxed)).min(1.0)
    }

    pub fn full(&self) -> bool {
        self.samples.lock().unwrap().len() >= self.rate as usize * whisper::MAX_SECONDS
    }

    /// Stop and return what was heard at 16 kHz, or why it cannot be used.
    pub fn finish(self) -> Result<Vec<f32>, String> {
        let rate = self.rate;
        drop(self._stream);
        let samples = std::mem::take(&mut *self.samples.lock().unwrap());
        if samples.len() < rate as usize / 4 {
            return Err("That was too short. Click the microphone, speak, then click it again.".into());
        }
        if samples.iter().all(|s| s.abs() < 1e-4) {
            return Err(if cfg!(target_os = "macos") {
                "Kani heard nothing. Allow Kani in System Settings > Privacy & Security > Microphone, then try again.".into()
            } else {
                "Kani heard nothing. Check that the microphone is on and allowed in Windows Settings > Privacy > Microphone.".into()
            });
        }
        Ok(whisper::resample(&samples, rate, whisper::SAMPLE_RATE))
    }
}

/// Test hooks on the terminal (like `--ask`):
/// `--voice-download`, `--phonemes "text"`, `--speak "text" out.wav [--voice am_michael]`, `--listen in.wav`.
pub fn command(args: &[String]) -> Option<i32> {
    let after = |flag: &str| args.iter().position(|a| a == flag).map(|i| args[i + 1..].to_vec());
    let run = || -> Result<(), String> {
        if after("--voice-download").is_some() {
            return download(Arc::new(models::Progress::default()));
        }
        if let Some(rest) = after("--phonemes") {
            let words = speech::parse_dictionary(&std::fs::read_to_string(dir().join("cmudict.txt")).map_err(|e| e.to_string())?);
            for chunk in speech::kokoro_chunks(rest.first().ok_or("--phonemes needs text")?, &words, 400) {
                println!("{chunk}");
            }
            return Ok(());
        }
        let mut loaded = Loaded::default();
        if let Some(rest) = after("--speak") {
            let (text, out) = (rest.first().ok_or("--speak needs text")?, rest.get(1).ok_or("--speak needs a .wav path")?);
            let voice = after("--voice").and_then(|v| v.first().cloned()).unwrap_or_else(|| VOICES[0].0.to_owned());
            let queue: Queue = Arc::new(Mutex::new(VecDeque::new()));
            let started = Instant::now();
            loaded.speak(text, &voice, 1.0, &queue, KOKORO_RATE, || true)?;
            let samples: Vec<f32> = queue.lock().unwrap().iter().copied().collect();
            eprintln!("{:.1} s of speech in {:.1} s", samples.len() as f32 / KOKORO_RATE as f32, started.elapsed().as_secs_f32());
            return write_wav(out, &samples, KOKORO_RATE);
        }
        if let Some(rest) = after("--listen") {
            let (samples, rate) = read_wav(rest.first().ok_or("--listen needs a .wav path")?)?;
            let audio = whisper::resample(&samples, rate, whisper::SAMPLE_RATE);
            let started = Instant::now();
            let text = loaded.whisper()?.transcribe(&audio, 160)?;
            eprintln!("transcribed in {:.1} s", started.elapsed().as_secs_f32());
            println!("{text}");
            return Ok(());
        }
        Err(String::new())
    };
    match run() {
        Ok(()) => Some(0),
        Err(error) if error.is_empty() => None,
        Err(error) => {
            eprintln!("{error}");
            Some(1)
        }
    }
}

/// 16-bit mono PCM.
fn write_wav(path: &str, samples: &[f32], rate: u32) -> Result<(), String> {
    let data = samples.len() as u32 * 2;
    let mut out = Vec::with_capacity(44 + data as usize);
    out.extend(b"RIFF");
    out.extend((36 + data).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(rate.to_le_bytes());
    out.extend((rate * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(data.to_le_bytes());
    for s in samples {
        out.extend(((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(path, out).map_err(|e| e.to_string())
}

/// 16-bit PCM or 32-bit float WAV, mixed down to mono.
fn read_wav(path: &str) -> Result<(Vec<f32>, u32), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let (mut at, mut format, mut channels, mut rate, mut bits) = (12usize, 0u16, 1usize, 0u32, 0u16);
    while at + 8 <= bytes.len() {
        let size = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = &bytes[at + 8..(at + 8 + size).min(bytes.len())];
        match &bytes[at..at + 4] {
            b"fmt " => {
                format = u16::from_le_bytes([body[0], body[1]]);
                channels = u16::from_le_bytes([body[2], body[3]]) as usize;
                rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
                bits = u16::from_le_bytes([body[14], body[15]]);
            }
            b"data" => {
                let values: Vec<f32> = match (format, bits) {
                    (1, 16) => body.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect(),
                    (3, 32) => body.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
                    _ => return Err("Only 16-bit or float WAV files can be read.".into()),
                };
                return Ok((values.chunks(channels).map(|f| f.iter().sum::<f32>() / channels as f32).collect(), rate));
            }
            _ => {}
        }
        at += 8 + size + size % 2;
    }
    Err("No sound found in that WAV file.".into())
}

#[cfg(test)]
mod tests {
    #[test]
    fn download_urls() {
        assert_eq!(super::FILES[0].url, "https://huggingface.co/onnx-community/whisper-base.en/resolve/51eefc0af78b103839eda9e7e4f4186acc6517fe/onnx/encoder_model_quantized.onnx");
        assert_eq!(super::total_bytes(), 174_656_816);
    }

    /// Kokoro reads a sentence and Whisper writes it back, with the real models: `cargo test -- --ignored`
    /// (needs `kani-desktop --voice-download` first, and ONNX Runtime from package.sh in target/onnxruntime).
    #[test]
    #[ignore]
    fn round_trip() {
        let mut loaded = super::Loaded::default();
        let queue: super::Queue = Default::default();
        loaded.speak("Can you explain how rainbows form?", "am_michael", 1.0, &queue, super::KOKORO_RATE, || true).unwrap();
        let samples: Vec<f32> = queue.lock().unwrap().iter().copied().collect();
        assert!(samples.len() > super::KOKORO_RATE as usize);
        let audio = crate::whisper::resample(&samples, super::KOKORO_RATE, crate::whisper::SAMPLE_RATE);
        assert_eq!(loaded.whisper().unwrap().transcribe(&audio, 160).unwrap(), "Can you explain how rainbows form?");
    }
}
