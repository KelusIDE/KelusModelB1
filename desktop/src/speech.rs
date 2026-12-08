//! Kokoro-82M (hexgrad, Apache-2.0) as ONNX: text to 24 kHz speech on this computer. Phonemes come from the CMU
//! Pronouncing Dictionary, as on the website: a port of site/voice/pronounce.js (the reading-aloud parts) and
//! site/voice/kokoro.js.
use ort::session::Session;
use ort::value::Tensor;
use regex::Regex;
use std::collections::HashMap;
use std::sync::LazyLock;

pub const KOKORO_RATE: u32 = 24000;
const MAX_TOKENS: usize = 510;
const STYLE: usize = 256;

pub type Dictionary = HashMap<String, Vec<String>>;

pub fn parse_dictionary(text: &str) -> Dictionary {
    text.lines()
        .filter_map(|line| {
            let (word, phones) = line.split_once(' ')?;
            Some((word.to_owned(), phones.split(' ').map(str::to_owned).collect()))
        })
        .collect()
}

const VOWELS: &[&str] = &["AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"];

/// Kokoro v1.0 was trained on misaki's American phonemes: one letter for each diphthong (A = eɪ, I = aɪ, O = oʊ, W = aʊ,
/// Y = ɔɪ).
fn kokoro_phone(base: &str) -> &'static str {
    match base {
        "AA" => "ɑ", "AE" => "æ", "AH" => "ʌ", "AO" => "ɔ", "AW" => "W", "AY" => "I", "EH" => "ɛ", "ER" => "ɜɹ", "EY" => "A",
        "IH" => "ɪ", "IY" => "i", "OW" => "O", "OY" => "Y", "UH" => "ʊ", "UW" => "u", "B" => "b", "CH" => "ʧ", "D" => "d",
        "DH" => "ð", "F" => "f", "G" => "ɡ", "HH" => "h", "JH" => "ʤ", "K" => "k", "L" => "l", "M" => "m", "N" => "n",
        "NG" => "ŋ", "P" => "p", "R" => "ɹ", "S" => "s", "SH" => "ʃ", "T" => "t", "TH" => "θ", "V" => "v", "W" => "w",
        "Y" => "j", "Z" => "z", "ZH" => "ʒ",
        _ => "",
    }
}

fn bare(phone: &str) -> &str {
    phone.trim_end_matches(|c: char| c.is_ascii_digit())
}

fn is_vowel(phone: &str) -> bool {
    VOWELS.contains(&bare(phone))
}

const ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
];
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

pub fn number_words(n: u64) -> String {
    if n < 20 {
        return ONES[n as usize].into();
    }
    if n < 100 {
        let rest = if n % 10 > 0 { format!("-{}", ONES[(n % 10) as usize]) } else { String::new() };
        return format!("{}{rest}", TENS[(n / 10) as usize]);
    }
    if n < 1000 {
        let rest = if n % 100 > 0 { format!(" {}", number_words(n % 100)) } else { String::new() };
        return format!("{} hundred{rest}", ONES[(n / 100) as usize]);
    }
    for (size, name) in [(1_000_000_000_000u64, "trillion"), (1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")] {
        if n >= size {
            let rest = if n % size > 0 { format!(" {}", number_words(n % size)) } else { String::new() };
            return format!("{} {name}{rest}", number_words(n / size));
        }
    }
    n.to_string()
}

fn year(n: u64) -> String {
    if n % 100 == 0 {
        format!("{} hundred", number_words(n / 100))
    } else if n % 100 < 10 {
        format!("{} oh {}", number_words(n / 100), ONES[(n % 100) as usize])
    } else {
        format!("{} {}", number_words(n / 100), number_words(n % 100))
    }
}

fn ordinal(n: u64) -> String {
    let words = number_words(n);
    let split = words.rfind(|c: char| !c.is_ascii_alphanumeric()).map_or(0, |i| i + 1);
    let (head, last) = words.split_at(split);
    let last = match last {
        "one" => "first".into(),
        "two" => "second".into(),
        "three" => "third".into(),
        "five" => "fifth".into(),
        "eight" => "eighth".into(),
        "nine" => "ninth".into(),
        "twelve" => "twelfth".into(),
        l if l.ends_with('y') => format!("{}ieth", &l[..l.len() - 1]),
        l => format!("{l}th"),
    };
    format!("{head}{last}")
}

fn digits(text: &str) -> String {
    text.chars().filter_map(|d| d.to_digit(10)).map(|d| ONES[d as usize]).collect::<Vec<_>>().join(" ")
}

macro_rules! re {
    ($name:ident, $pattern:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pattern).unwrap());
    };
}
re!(CODE_BLOCK, r"(?s)```.*?(```|$)");
re!(CODE, r"`([^`]*)`");
re!(LINK, r"\[([^\]]*)\]\([^)]*\)");
re!(URL, r"https?://\S+");
re!(MARKS, r"[*_#>]+");
re!(DOLLARS, r"\$(\d+(?:\.\d\d)?)");
re!(PERCENT, r"(\d+(?:\.\d+)?)\s?%");
re!(YEAR, r"\b(1[1-9]\d\d|20\d\d)\b");
re!(THOUSANDS, r"\b\d{1,3}(,\d{3})+\b");
re!(DECIMAL, r"\b(\d+)\.(\d+)\b");
re!(ORDINAL, r"(?i)\b(\d+)(st|nd|rd|th)\b");
re!(NUMBER, r"\b\d+\b");
re!(SPACES, r"\s+");
re!(UNSPOKEN, r#"[^A-Za-z0-9'’\s;:,.!?…"()-]"#);
re!(PARTS, r#"[A-Za-z0-9'’-]+|\s+|[;:,.!?…"()]+"#);
re!(SENTENCES, r"[^.!?…\n]+[.!?…]*|\n+");

/// Text as it should be read aloud: no markdown or code, numbers and symbols as words.
pub fn speakable(text: &str) -> String {
    let text = CODE_BLOCK.replace_all(text, " (code on screen) ");
    let text = CODE.replace_all(&text, "$1");
    let text = LINK.replace_all(&text, "$1");
    let text = URL.replace_all(&text, "a link");
    let text = MARKS.replace_all(&text, "").replace('|', " ");
    let text = DOLLARS.replace_all(&text, "${1} dollars");
    let text = PERCENT.replace_all(&text, "${1} percent").replace('&', " and ");
    let text = YEAR.replace_all(&text, |c: &regex::Captures| year(c[1].parse().unwrap_or(0)));
    let text = THOUSANDS.replace_all(&text, |c: &regex::Captures| c[0].replace(',', ""));
    let text = DECIMAL.replace_all(&text, |c: &regex::Captures| {
        format!("{} point {}", number_words(c[1].parse().unwrap_or(0)), digits(&c[2]))
    });
    let text = ORDINAL.replace_all(&text, |c: &regex::Captures| ordinal(c[1].parse().unwrap_or(0)));
    let text = NUMBER.replace_all(&text, |c: &regex::Captures| {
        if c[0].len() > 12 { digits(&c[0]) } else { number_words(c[0].parse().unwrap_or(0)) }
    });
    let text = text.replace(['–', '—'], ", ").replace(['“', '”'], "\"").replace(['‘', '’'], "'");
    SPACES.replace_all(&text, " ").trim().to_owned()
}

const SUFFIXES: &[(&str, &[&str])] = &[
    ("ing", &["IH0", "NG"]),
    ("ed", &["D"]),
    ("es", &["IH0", "Z"]),
    ("s", &["Z"]),
    ("er", &["ER0"]),
    ("ly", &["L", "IY0"]),
    ("ness", &["N", "AH0", "S"]),
];
/// Names the dictionary does not have.
fn name(word: &str) -> Option<&'static str> {
    Some(match word {
        "kani" => "K AA1 N IY0",
        "kelus" => "K EH1 L AH0 S",
        "cide" => "S AY1 D",
        "otter" => "AA1 T ER0",
        "webgpu" => "W EH1 B JH IY1 P IY1 Y UW1",
        _ => return None,
    })
}
fn letter_name(letter: char) -> &'static str {
    match letter {
        'a' => "EY1", 'b' => "B IY1", 'c' => "S IY1", 'd' => "D IY1", 'e' => "IY1", 'f' => "EH1 F", 'g' => "JH IY1", 'h' => "EY1 CH",
        'i' => "AY1", 'j' => "JH EY1", 'k' => "K EY1", 'l' => "EH1 L", 'm' => "EH1 M", 'n' => "EH1 N", 'o' => "OW1", 'p' => "P IY1",
        'q' => "K Y UW1", 'r' => "AA1 R", 's' => "EH1 S", 't' => "T IY1", 'u' => "Y UW1", 'v' => "V IY1", 'w' => "D AH1 B AH0 L Y UW0",
        'x' => "EH1 K S", 'y' => "W AY1", 'z' => "Z IY1",
        _ => "",
    }
}
const ACRONYMS: &[&str] = &["ai", "api", "usa", "uk", "pdf", "cpu", "gpu", "html", "css", "url", "tv", "faq", "diy"];
/// Letter groups to phones, longest first, for words nobody listed: good enough to sound a name out.
const LETTERS: &[(&str, &str)] = &[
    ("tch", "CH"), ("igh", "AY1"), ("ough", "AO1"), ("tion", "SH AH0 N"), ("sion", "ZH AH0 N"), ("ch", "CH"), ("sh", "SH"), ("th", "TH"),
    ("ph", "F"), ("ck", "K"), ("ng", "NG"), ("qu", "K W"), ("wh", "W"), ("ee", "IY1"), ("ea", "IY1"), ("oo", "UW1"), ("ou", "AW1"),
    ("ow", "OW1"), ("ai", "EY1"), ("ay", "EY1"), ("oa", "OW1"), ("oi", "OY1"), ("oy", "OY1"), ("au", "AO1"), ("aw", "AO1"), ("ew", "UW1"),
    ("ie", "IY1"), ("ar", "AA1 R"), ("or", "AO1 R"), ("er", "ER0"), ("ir", "ER1"), ("ur", "ER1"), ("a", "AE1"), ("e", "EH1"), ("i", "IH1"),
    ("o", "AA1"), ("u", "AH1"), ("y", "IY0"), ("b", "B"), ("c", "K"), ("d", "D"), ("f", "F"), ("g", "G"), ("h", "HH"), ("j", "JH"),
    ("k", "K"), ("l", "L"), ("m", "M"), ("n", "N"), ("p", "P"), ("r", "R"), ("s", "S"), ("t", "T"), ("v", "V"), ("w", "W"),
    ("x", "K S"), ("z", "Z"),
];

fn split(phones: &str) -> Vec<String> {
    phones.split(' ').filter(|p| !p.is_empty()).map(str::to_owned).collect()
}

/// Pairs of the same letter become one ("ll" -> "l"), as /(.)\1/g does.
fn undouble(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        out.push(chars[i]);
        i += if i + 1 < chars.len() && chars[i] == chars[i + 1] { 2 } else { 1 };
    }
    out
}

fn sound_out(word: &str) -> Vec<String> {
    let mut text = word.to_owned();
    let chars: Vec<char> = text.chars().collect();
    if chars.len() >= 2 && chars[chars.len() - 1] == 'e' && !"aeiou".contains(chars[chars.len() - 2]) {
        text.pop();
    }
    let mut text = undouble(&text);
    let mut phones = Vec::new();
    let mut stressed = false;
    while !text.is_empty() {
        let mut next = text.chars().skip(1);
        let second = next.next();
        let soft = match (text.chars().next(), second) {
            (Some('c'), Some('e' | 'i' | 'y')) => Some(("c", "S")),
            (Some('g'), Some('e' | 'i' | 'y')) if text.chars().count() > 2 => Some(("g", "JH")),
            _ => None,
        };
        let (letters, sound) = soft
            .or_else(|| LETTERS.iter().find(|(l, _)| text.starts_with(l)).copied())
            .unwrap_or((&text[..text.chars().next().unwrap().len_utf8()], ""));
        let taken = letters.len();
        for phone in sound.split(' ').filter(|p| !p.is_empty()) {
            // Only the first vowel is stressed; later ones are reduced.
            let mut phone = phone.to_owned();
            if phone.ends_with('1') {
                if stressed {
                    phone = phone.replace('1', "0");
                }
                stressed = true;
            }
            let phone = match phone.as_str() {
                "AE0" | "EH0" | "AA0" | "AH0" => "AH0".to_owned(),
                "IH0" => "IY0".to_owned(),
                _ => phone,
            };
            phones.push(phone);
        }
        text = text[taken..].to_owned();
    }
    phones
}

/// ARPAbet phones for one word: names, then the dictionary (short capitals are spelled: AI, PDF), then a known word plus
/// an ending, then two known words, then sounded out from its letters.
pub fn phones_for(word: &str, words: &Dictionary) -> Vec<String> {
    let w = word.to_lowercase().replace('’', "'");
    let clean: String = w.chars().filter(|c| c.is_ascii_lowercase() || *c == '\'').collect();
    if clean.is_empty() {
        return Vec::new();
    }
    if let Some(phones) = name(&clean) {
        return split(phones);
    }
    let capitals = (2..=5).contains(&word.len()) && word.chars().all(|c| c.is_ascii_uppercase());
    if ACRONYMS.contains(&clean.as_str()) || (capitals && !words.contains_key(&clean)) {
        return clean.chars().flat_map(|letter| split(letter_name(letter))).collect();
    }
    if let Some(phones) = words.get(&w).or_else(|| words.get(&clean)) {
        return phones.clone();
    }
    for (ending, phones) in SUFFIXES {
        if clean.ends_with(ending) && clean.len() - ending.len() > 2 {
            let stem = &clean[..clean.len() - ending.len()];
            let bytes = stem.as_bytes();
            let undoubled = if bytes.len() >= 2 && bytes[bytes.len() - 1] == bytes[bytes.len() - 2] { &stem[..stem.len() - 1] } else { stem };
            let y = stem.strip_suffix('i').map(|s| format!("{s}y")).unwrap_or_else(|| stem.to_owned());
            for root in [stem.to_owned(), format!("{stem}e"), undoubled.to_owned(), y] {
                if let Some(found) = words.get(&root) {
                    return found.iter().cloned().chain(phones.iter().map(|p| p.to_string())).collect();
                }
            }
        }
    }
    let mut cut = clean.len() as isize - 3;
    while cut >= 3 {
        let (a, b) = clean.split_at(cut as usize);
        if let (Some(a), Some(b)) = (words.get(a), words.get(b)) {
            return a.iter().chain(b).cloned().collect();
        }
        cut -= 1;
    }
    sound_out(&clean.replace('\'', ""))
}

/// The US flap: t between a vowel (or r) and an unstressed vowel sounds like a quick d ("water", "better").
fn flapped(phones: &[String], i: usize) -> bool {
    phones[i] == "T"
        && i > 0
        && i + 1 < phones.len()
        && (is_vowel(&phones[i - 1]) || phones[i - 1] == "R")
        && is_vowel(&phones[i + 1])
        && phones[i + 1].ends_with('0')
}

fn word_to_kokoro(phones: &[String]) -> String {
    (0..phones.len())
        .map(|i| {
            let phone = &phones[i];
            if flapped(phones, i) {
                return "ɾ".to_owned();
            }
            let base = bare(phone);
            let stress = if phone.ends_with('1') { "ˈ" } else if phone.ends_with('2') { "ˌ" } else { "" };
            if base == "AH" && phone.ends_with('0') {
                return "ə".to_owned();
            }
            if base == "ER" && phone.ends_with('0') {
                return "ɚ".to_owned();
            }
            format!("{stress}{}", kokoro_phone(base))
        })
        .collect()
}

/// Text to Kokoro's phoneme string: words become phonemes, punctuation Kokoro knows stays.
pub fn to_kokoro(text: &str, words: &Dictionary) -> String {
    let text = speakable(text);
    let text = UNSPOKEN.replace_all(&text, " ");
    let joined: String = PARTS
        .find_iter(&text)
        .map(|part| {
            let part = part.as_str();
            if part.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '\'' | '’' | '-')) {
                part.split('-').filter(|w| !w.is_empty()).map(|w| word_to_kokoro(&phones_for(w, words))).collect::<Vec<_>>().join(" ")
            } else {
                SPACES.replace_all(part, " ").into_owned()
            }
        })
        .collect();
    SPACES.replace_all(&joined, " ").trim().to_owned()
}

fn char_slice(text: &str, start: usize, end: usize) -> String {
    text.chars().skip(start).take(end.saturating_sub(start)).collect()
}

/// Phoneme strings short enough for one Kokoro call, split after sentences (or commas, for very long sentences).
pub fn kokoro_chunks(text: &str, words: &Dictionary, limit: usize) -> Vec<String> {
    let mut chunks: Vec<String> = Vec::new();
    for sentence in SENTENCES.find_iter(text) {
        let phonemes = to_kokoro(sentence.as_str(), words);
        if phonemes.is_empty() {
            continue;
        }
        let pieces: Vec<String> = if phonemes.chars().count() <= limit {
            vec![phonemes]
        } else {
            // Split after , ; or : followed by a space (the space goes).
            let mut pieces = vec![String::new()];
            let chars: Vec<char> = phonemes.chars().collect();
            for (i, &c) in chars.iter().enumerate() {
                if c == ' ' && i > 0 && matches!(chars[i - 1], ',' | ';' | ':') {
                    pieces.push(String::new());
                } else {
                    pieces.last_mut().unwrap().push(c);
                }
            }
            pieces
        };
        for piece in pieces {
            let length = piece.chars().count();
            let mut start = 0;
            while start < length {
                let part = char_slice(&piece, start, start + limit).trim().to_owned();
                start += limit;
                let size = part.chars().count();
                match chunks.last_mut() {
                    Some(last) if last.chars().count() + size < limit && size < 60 => {
                        last.push(' ');
                        last.push_str(&part);
                    }
                    _ if !part.is_empty() => chunks.push(part),
                    _ => {}
                }
            }
        }
    }
    chunks
}

fn kokoro_id(symbol: char) -> Option<i64> {
    Some(match symbol {
        ';' => 1, ':' => 2, ',' => 3, '.' => 4, '!' => 5, '?' => 6, '—' => 9, '…' => 10, '"' => 11, '(' => 12, ')' => 13, '“' => 14,
        '”' => 15, ' ' => 16, 'A' => 24, 'I' => 25, 'O' => 31, 'Q' => 33, 'S' => 35, 'T' => 36, 'W' => 39, 'Y' => 41, 'ᵊ' => 42,
        'a' => 43, 'b' => 44, 'c' => 45, 'd' => 46, 'e' => 47, 'f' => 48, 'h' => 50, 'i' => 51, 'j' => 52, 'k' => 53, 'l' => 54,
        'm' => 55, 'n' => 56, 'o' => 57, 'p' => 58, 'q' => 59, 'r' => 60, 's' => 61, 't' => 62, 'u' => 63, 'v' => 64, 'w' => 65,
        'x' => 66, 'y' => 67, 'z' => 68, 'ɑ' => 69, 'ɐ' => 70, 'ɒ' => 71, 'æ' => 72, 'ɔ' => 76, 'ð' => 81, 'ʤ' => 82, 'ə' => 83,
        'ɚ' => 85, 'ɛ' => 86, 'ɜ' => 87, 'ɡ' => 92, 'ɪ' => 102, 'ŋ' => 112, 'θ' => 119, 'ɹ' => 123, 'ɾ' => 125, 'ʃ' => 131,
        'ʧ' => 133, 'ʊ' => 135, 'ʌ' => 138, 'ʒ' => 147, 'ʔ' => 148, 'ˈ' => 156, 'ˌ' => 157, 'ː' => 158, 'ᵻ' => 177,
        _ => return None,
    })
}

pub struct Kokoro {
    session: Session,
    /// name -> 510 styles of 256 numbers, one per input length.
    voices: HashMap<String, Vec<f32>>,
}

impl Kokoro {
    pub fn new(session: Session, voices: HashMap<String, Vec<f32>>) -> Self {
        Kokoro { session, voices }
    }

    /// One chunk of phonemes (see kokoro_chunks) to samples at KOKORO_RATE.
    pub fn speak(&mut self, phonemes: &str, voice: &str, speed: f32) -> Result<Vec<f32>, String> {
        let mut ids: Vec<i64> = phonemes.chars().filter_map(kokoro_id).collect();
        ids.truncate(MAX_TOKENS - 2);
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let styles = self.voices.get(voice).or_else(|| self.voices.values().next()).ok_or("No voice is loaded.")?;
        let row = ids.len().min(styles.len() / STYLE - 1);
        let style = styles[row * STYLE..(row + 1) * STYLE].to_vec();
        let mut input = vec![0i64];
        input.extend(&ids);
        input.push(0);
        let err = |e: ort::Error| format!("The speaking model failed: {e}");
        let outputs = self
            .session
            .run(ort::inputs![
                "input_ids" => Tensor::from_array(([1usize, input.len()], input)).map_err(err)?,
                "style" => Tensor::from_array(([1usize, STYLE], style)).map_err(err)?,
                "speed" => Tensor::from_array(([1usize], vec![speed])).map_err(err)?,
            ])
            .map_err(err)?;
        let (_, samples) = outputs["waveform"].try_extract_tensor::<f32>().map_err(err)?;
        Ok(samples.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dictionary() -> Dictionary {
        parse_dictionary("hello HH AH0 L OW1\nworld W ER1 L D\nwater W AO1 T ER0\nrun R AH1 N\nthe DH AH0\n")
    }

    #[test]
    fn reads_numbers_and_markdown_aloud() {
        assert_eq!(speakable("**Hi** it costs $5 in 1999, 12th place"), "Hi it costs five dollars in nineteen ninety-nine, twelfth place");
        assert_eq!(speakable("3.14 and 1,200 and 50%"), "three point one four and one thousand two hundred and fifty percent");
        assert_eq!(speakable("see ```rust\nfn x(){}\n``` [docs](https://a.b)"), "see (code on screen) docs");
        assert_eq!(speakable("2005"), "twenty oh five");
        assert_eq!(speakable("21st"), "twenty-first");
    }

    #[test]
    fn words_to_kokoro_phonemes() {
        let words = dictionary();
        assert_eq!(to_kokoro("Hello, world!", &words), "həlˈO, wˈɜɹld!");
        assert_eq!(to_kokoro("water", &words), "wˈɔɾɚ");
        assert_eq!(phones_for("running", &words), ["R", "AH1", "N", "IH0", "NG"]);
        assert_eq!(phones_for("AI", &words), ["EY1", "AY1"]);
        assert_eq!(phones_for("Kani", &words), ["K", "AA1", "N", "IY0"]);
        assert!(!phones_for("zorblax", &words).is_empty());
    }

    #[test]
    fn chunks_stay_under_the_limit() {
        let words = dictionary();
        let text = "hello world. ".repeat(80);
        let chunks = kokoro_chunks(&text, &words, 400);
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|c| c.chars().count() <= 400));
    }
}
