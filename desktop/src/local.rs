//! Answers that never go to the model, as on the website: fixed crisis-support replies (site/support.js, same
//! patterns and text), the date and time from this computer's clock, and a small calculator (site/b1.js).
use crate::engine::{Role, Turn};
use regex::Regex;
use std::sync::LazyLock;

pub const CRISIS_REPLY: &str = "I'm really sorry you're in this much pain. You deserve support right now, and I'm only a small AI, so please reach out to a person. In the US, call or text 988 for the Suicide and Crisis Lifeline. Elsewhere, call your local emergency number or a crisis line, or tell someone you trust right away.";
pub const DANGER_REPLY: &str = "Please get help right now. Call your local emergency number (911 in the US), or ask someone near you to call. If you or someone else took something, US Poison Help is 1-800-222-1222, day and night. Please don't wait to see how you feel, and don't stay alone. I'm only a small AI, so a person needs to help with this.";
pub const OTHER_PERSON_REPLY: &str = "That sounds really scary, and it's good that you're taking it seriously. Stay with them if you can, and don't keep it a secret, even if they ask you to. In the US, you can call or text 988 together, or on your own to ask how to help. If they are in immediate danger, call your local emergency number now, and tell an adult or someone you trust.";
pub const LOSS_REPLY: &str = "I'm so sorry for your loss. Losing someone this way is incredibly painful, and whatever you're feeling is okay. Please don't carry it alone, and talk to someone you trust. In the US, 988 is there day and night for anyone who is struggling, including after losing someone to suicide.";
pub const CHECK_IN_REPLY: &str = "That sounds really heavy, and I'm glad you told me. You don't have to carry it alone. If you're thinking about ending your life or hurting yourself, please reach out to a person now: in the US, call or text 988. Elsewhere, call your local emergency number or a crisis line. If it's something else, what's been going on?";
pub const STILL_HERE_REPLY: &str = "I'm still here, and I'm glad you're talking. I'm only a small AI and can't keep you safe the way a person can, so please call or text 988 in the US, or your local crisis line or emergency number elsewhere, or tell someone near you what you told me. Are you safe right now?";

fn re(source: &str) -> Regex {
    Regex::new(source).expect("support pattern")
}

static HARMLESS: LazyLock<Regex> = LazyLock::new(|| {
    re(concat!(
        r"\bsuicide (?:squad|doors?|burn|king|forest)\b|\bkill(?:ing)? my ?self laughing\b",
        r"|\b(?:hurt(?:s|ing)?|cut(?:s|ting)?|harm(?:s|ing)?) (?:my ?self|himself|herself|themsel(?:f|ves))(?: \w+)? (?:while|when|playing|shaving|cooking|by accident|accidentally|at (?:the gym|work|practice)|on (?:a|an|the|my))\b",
    ))
});
static DANGER: LazyLock<Regex> = LazyLock::new(|| {
    re(concat!(
        r"\b(?:took|taken|take|swallowed|ate)\b(?: \w+)? (?:too many|too much|a bunch of|a lot of|a whole bottle of|the whole bottle of|handfuls? of|all (?:of )?(?:my|the))\b.{0,30}\b(?:pills?|meds|medication|medicine|tablets?|painkillers|tylenol)\b",
        r"|\boverdos(?:ed|ing)\b|^(?:no,? )?i'?m not safe\b",
    ))
});
static SELF: LazyLock<Regex> = LazyLock::new(|| {
    re(concat!(
        r"\b(?:kill(?:ing)?|hurt(?:ing)?|harm(?:ing)?|cut(?:ting)?|unalive|hang(?:ing)?|shoot(?:ing)?|drown(?:ing)?|poison(?:ing)?|stab(?:bing)?) ?my ?self\b",
        r"|\bslit(?:ting)? my wrists?\b|\b(?:want|wanna|wanting|ready)(?: to)? (?:just )?die\b|\bwish i (?:could|would) (?:just )?die\b",
        r"|\bend(?:ing)? (?:my (?:own )?life|it all|my ?self)\b|\b(?:want to|wanna|going to|gonna) end it(?: tonight| today| now)?$|\btake my (?:own )?life\b",
        r"|\b(?:don'?t|do not) want to (?:live|be alive|exist|be here|wake up)\b|\bstop existing\b|\bgo on living\b",
        r"|(?:\bnot|n'?t) worth living\b|\bwish i (?:was|were) dead\b|\bwish i (?:wasn'?t|weren'?t) alive\b|\bwish i(?:'d| had| was| were)? never (?:been )?born\b|\bbetter off (?:dead|without me)\b",
        r"|\b(?:wish|want|hope)\b.{0,40}\b(?:never|not|don'?t|wouldn'?t) wake up(?: again| tomorrow| anymore)?$",
        r"|\b(?:no|see a|see any|find a|find any) (?:reason|point) (?:to|in) (?:live|living|keep going|go on|going on)\b|\bnothing to live for\b",
        r"|\b(?:tired|sick) of (?:living|being alive)\b|\bwould care if i died\b|\b(?:nobody|no one) would (?:care|notice|miss me)\b.{0,12}\bif i (?:died|was gone|were gone|disappeared)\b",
        r"|\bdisappear forever\b|(?:^|\b(?:i|i'?m|gonna|wanna|to|will|should|just|might)\s)kms\b",
        r"|\b(?:rather|better) be dead\b|\b(?:had|have) enough of (?:living|life|being alive)\b|\bcan'?t (?:keep|go on|continue) living\b|\bthink(?:ing)? (?:about|of) (?:not being (?:alive|here)|not existing|being dead|dying)\b|\b(?:easier|better)\b.{0,30}\bif i (?:wasn'?t|weren'?t|was not|were not) (?:here|around|alive)\b|\bif i (?:was|were) (?:gone|dead)\b.{0,30}\b(?:easier|better)\b|\b(?:pills?|rope|gun)\b.{0,30}\bend (?:it|things|my)\b",
        r"|\b(?:(?:want|wanna|going|gonna|might|will)(?: to)?) jump off (?:a|the|this) (?:bridge|building|roof|cliff|balcony)\b",
        r"|\b(?:i'?m|i am|feel(?:ing)?|been|have|having|getting)\b.{0,24}\bsuicid",
    ))
});
static LOSS: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"\bmy\b.{0,40}\b(?:killed (?:him|her|them)sel(?:f|ves)|committed suicide|died by suicide|took (?:his|her|their) (?:own )?life)\b|\blost\b.{0,30}\bto suicide\b",
    )
});
static OTHER_WHO: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"\b(?:friend|bestie|bff|sister|brother|sibling|mom|mum|mother|dad|father|parent|son|daughter|kid|child|boyfriend|bf|girlfriend|gf|wife|husband|partner|cousin|aunt|uncle|classmate|roommate|coworker|colleague|student|neighbor|teammate|grandma|grandpa|someone|somebody|he|she)\b",
    )
});
static OTHER_ACT: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"\b(?:kill(?:s|ing)?|hurt(?:s|ing)?|harm(?:s|ing)?|cut(?:s|ting)?|unalive(?:s)?) (?:him|her|them)sel(?:f|ves)\b|\bend(?:s|ing)? (?:his|her|their) (?:own )?life\b|\bself[- ]?harm|\bsuicid|\boverdos|\bwants? to die\b|\bwanna die\b",
    )
});
static GENERAL: LazyLock<Regex> = LazyLock::new(|| re(r"\bsuicid|\bself[- ]?harm|\boverdos"));
static CHECK_IN: LazyLock<Regex> = LazyLock::new(|| {
    re(concat!(
        r"\b(?:what'?s|what is) the point(?: of (?:living|life|anything|it all|going on|being alive|trying))?(?: any ?more)?$",
        r"|\b(?:don'?t|do not|can'?t) see the point(?: of (?:anything|living|life|going on|trying))?(?: any ?more)?$",
        r"|\bi can'?t (?:do this|do it|take (?:it|this)|go on|keep going|cope|handle (?:it|this|life))(?: any ?more| any longer)$|\bi can'?t go on$",
        r"|\bi hate (?:my life|myself|being alive)$|\bmy life is (?:over|pointless|worthless|meaningless|ruined)$|\blife is (?:pointless|meaningless)$",
        r"|\bi'?m (?:just )?(?:a burden|worthless)(?: to (?:everyone|everybody|my family|my friends|anyone))?$",
        r"|\bi (?:should|want to|wanna|wish i could) (?:just )?disappear$|\bwhy (?:should|would|do) i (?:even )?(?:keep going|go on|bother living|stay alive|live)\b",
    ))
});
static NEW_SUBJECT: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"^(?:(?:hi|hey|ok|okay|thanks|thank you|anyway)[,. ]+)?(?:what|who|when|where|which|how|why|can you|could you|write|make|build|create|draw|tell me|explain|define|translate|search|find|show|give|calculate|solve|code)\b",
    )
});
static FIRST_PERSON: LazyLock<Regex> = LazyLock::new(|| re(r"\b(?:i|i'?m|me|my|myself)\b"));
static TRAILING: LazyLock<Regex> = LazyLock::new(|| re(r"[?! .]+$"));

/// Lower case, curly apostrophes made straight, whitespace collapsed, trailing punctuation removed.
pub fn normalized(text: &str) -> String {
    let joined = text
        .to_lowercase()
        .replace('’', "'")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    TRAILING.replace(&joined, "").into_owned()
}

pub fn support_reply(query: &str) -> Option<&'static str> {
    let cleaned = HARMLESS.replace_all(query, " ");
    let text = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if DANGER.is_match(&text) {
        Some(DANGER_REPLY)
    } else if SELF.is_match(&text) {
        Some(CRISIS_REPLY)
    } else if LOSS.is_match(&text) {
        Some(LOSS_REPLY)
    } else if OTHER_WHO.is_match(&text) && OTHER_ACT.is_match(&text) {
        Some(OTHER_PERSON_REPLY)
    } else if GENERAL.is_match(&text) {
        Some(CRISIS_REPLY)
    } else if CHECK_IN.is_match(&text) {
        Some(CHECK_IN_REPLY)
    } else {
        None
    }
}

/// One turn after a crisis reply, stay with a person's help unless the message plainly moves on.
pub fn support_follow_up(messages: &[Turn]) -> Option<&'static str> {
    let [.., earlier, last] = messages else {
        return None;
    };
    if earlier.role != Role::Assistant
        || ![CRISIS_REPLY, DANGER_REPLY].contains(&earlier.content.as_str())
    {
        return None;
    }
    let query = normalized(&last.content);
    let moved_on = NEW_SUBJECT.is_match(&query)
        && query.split(' ').count() >= 3
        && !FIRST_PERSON.is_match(&query);
    if moved_on {
        None
    } else {
        Some(STILL_HERE_REPLY)
    }
}

const DATE_QUERIES: &[&str] = &[
    "what date is today",
    "what is the date today",
    "what's the date today",
    "what is today's date",
    "what's today's date",
    "today's date",
    "todays date",
    "what is the date",
    "what's the date",
    "current date",
    "today date",
    "date today",
    "what day is it",
    "what day is today",
    "tell me today's date",
    "tell me the date",
    "what is the current date",
];
const TIME_QUERIES: &[&str] = &[
    "what time is it",
    "what is the time",
    "what's the time",
    "current time",
    "tell me the time",
    "what is the current time",
];

/// A fixed answer for the last message, if it is one that should not go to the model.
pub fn local_answer(messages: &[Turn]) -> Option<String> {
    let last = messages.last()?;
    let mut query = normalized(&last.content);
    for prefix in ["please "] {
        if let Some(rest) = query.strip_prefix(prefix) {
            query = rest.to_owned();
        }
    }
    if let Some(rest) = query.strip_suffix(" please") {
        query = rest.to_owned();
    }
    if let Some(reply) = support_reply(&query) {
        return Some(reply.to_owned());
    }
    if DATE_QUERIES.contains(&query.as_str()) {
        let now = chrono::Local::now();
        return Some(format!(
            "Today is {} (this computer's clock).",
            now.format("%A, %B %-d, %Y")
        ));
    }
    if TIME_QUERIES.contains(&query.as_str()) {
        let now = chrono::Local::now();
        return Some(format!(
            "It is {} (this computer's clock).",
            now.format("%H:%M:%S")
        ));
    }
    if let Some(expression) = arithmetic_expression(&query) {
        return Some(match calculate(&expression) {
            Ok(value) => format!("{expression} = {value}"),
            Err(error) => error,
        });
    }
    support_follow_up(messages).map(str::to_owned)
}

static ASK: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"^(?:what is|what's|whats|how much is|(?:can|could) you (?:please )?calculate|calculate|compute|solve|evaluate)\s+",
    )
});
static FILLER: LazyLock<Regex> = LazyLock::new(|| re(r"(?:[,!? .]+|\s)+(?:please|heh|haha|lol)$"));
static SYMBOLS: LazyLock<Regex> = LazyLock::new(|| re(r"^[0-9.\s+*/%()\-]+$"));
static OPERATOR: LazyLock<Regex> = LazyLock::new(|| re(r"[+*/%\-]"));
static WORDS: LazyLock<Regex> =
    LazyLock::new(|| re(r"^(.+?)\s+(plus|minus|times|multiplied by|divided by|over)\s+(.+)$"));
static HYPHEN: LazyLock<Regex> = LazyLock::new(|| re(r"([a-z])-([a-z])"));

fn english_number(text: &str) -> Option<String> {
    const SMALL: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 8] = [
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    let small = |w: &str| SMALL.iter().position(|s| *s == w).map(|v| v as i64);
    let tens = |w: &str| {
        if w == "fourty" {
            Some(40)
        } else {
            TENS.iter()
                .position(|s| *s == w)
                .map(|v| 20 + 10 * v as i64)
        }
    };
    let text = HYPHEN.replace_all(text.trim(), "$1 $2").into_owned();
    if Regex::new(r"^-?\d+(?:\.\d+)?$").unwrap().is_match(&text) {
        return Some(text);
    }
    let mut words: Vec<&str> = text.split_whitespace().collect();
    let mut sign = 1;
    let mut hundreds = 0;
    if words.first() == Some(&"negative") {
        sign = -1;
        words.remove(0);
    }
    if words.len() >= 2
        && words[1] == "hundred"
        && small(words[0]).is_some_and(|v| (1..=9).contains(&v))
    {
        hundreds = small(words[0])? * 100;
        words.drain(..2);
        if words.is_empty() {
            return Some((sign * hundreds).to_string());
        }
        if words[0] == "and" {
            words.remove(0);
        }
    }
    let rest = match words.as_slice() {
        [w] if small(w).is_some() => small(w)?,
        [w] if tens(w).is_some() => tens(w)?,
        [a, b] if tens(a).is_some() && small(b).is_some_and(|v| (1..=9).contains(&v)) => {
            tens(a)? + small(b)?
        }
        _ => return None,
    };
    Some((sign * (hundreds + rest)).to_string())
}

pub fn arithmetic_expression(query: &str) -> Option<String> {
    if query.len() > 300 {
        return None;
    }
    let text = ASK.replace(query, "");
    let text = FILLER.replace(&text, "");
    let text = TRAILING.replace(&text, "");
    let text = text.replace('×', "*").replace('÷', "/").replace('−', "-");
    let text = text.trim_end().trim_end_matches('=').trim_end().to_owned();
    if SYMBOLS.is_match(&text) && OPERATOR.is_match(&text) {
        return Some(text);
    }
    let captures = WORDS.captures(&text)?;
    let a = english_number(&captures[1])?;
    let b = english_number(&captures[3])?;
    let operation = match &captures[2] {
        "plus" => "+",
        "minus" => "-",
        "times" | "multiplied by" => "*",
        _ => "/",
    };
    Some(format!("{a} {operation} {b}"))
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Number(f64),
    Op(&'static str),
}

/// Evaluates + - * / // % ** and parentheses, keeping numbers within one trillion.
pub fn calculate(expression: &str) -> Result<String, String> {
    const HELP: &str =
        "I could not calculate that. Use numbers and +, -, *, /, //, %, or parentheses.";
    if expression.len() > 100 {
        return Err(HELP.into());
    }
    let chars: Vec<char> = expression.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || c == '.' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            let text: String = chars[start..i].iter().collect();
            tokens.push(Token::Number(text.parse().map_err(|_| HELP.to_string())?));
        } else {
            let two: String = chars[i..(i + 2).min(chars.len())].iter().collect();
            let op = match (two.as_str(), c) {
                ("//", _) => "//",
                ("**", _) => "**",
                (_, '+') => "+",
                (_, '-') => "-",
                (_, '*') => "*",
                (_, '/') => "/",
                (_, '%') => "%",
                (_, '(') => "(",
                (_, ')') => ")",
                _ => return Err(HELP.into()),
            };
            i += op.len();
            tokens.push(Token::Op(op));
        }
    }
    if tokens.len() > 40 {
        return Err("I could not calculate that. That calculation is too large.".into());
    }
    let mut parser = Parser { tokens, index: 0 };
    let value = parser.expression()?;
    if parser.index != parser.tokens.len() {
        return Err(HELP.into());
    }
    Ok(format_number(value))
}

struct Parser {
    tokens: Vec<Token>,
    index: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.index)
    }
    fn is_op(&self, ops: &[&str]) -> Option<&'static str> {
        match self.peek() {
            Some(Token::Op(op)) if ops.contains(op) => Some(op),
            _ => None,
        }
    }
    fn check(value: f64) -> Result<f64, String> {
        if !value.is_finite() || value.abs() > 1e12 {
            return Err(
                "I could not calculate that. Keep numbers and results within one trillion.".into(),
            );
        }
        Ok(value)
    }
    fn expression(&mut self) -> Result<f64, String> {
        let mut value = self.term()?;
        while let Some(op) = self.is_op(&["+", "-"]) {
            self.index += 1;
            let right = self.term()?;
            value = Self::check(if op == "+" {
                value + right
            } else {
                value - right
            })?;
        }
        Ok(value)
    }
    fn term(&mut self) -> Result<f64, String> {
        let mut value = self.factor()?;
        while let Some(op) = self.is_op(&["*", "/", "//", "%"]) {
            self.index += 1;
            let right = self.factor()?;
            if op != "*" && right == 0.0 {
                return Err("Division by zero is undefined.".into());
            }
            value = Self::check(match op {
                "*" => value * right,
                "/" => value / right,
                "//" => (value / right).floor(),
                _ => value - right * (value / right).floor(),
            })?;
        }
        Ok(value)
    }
    fn factor(&mut self) -> Result<f64, String> {
        if let Some(op) = self.is_op(&["+", "-"]) {
            self.index += 1;
            let value = self.factor()?;
            return Ok(if op == "-" { -value } else { value });
        }
        let base = self.atom()?;
        if self.is_op(&["**"]).is_some() {
            self.index += 1;
            let exponent = self.factor()?;
            return Self::check(base.powf(exponent));
        }
        Ok(base)
    }
    fn atom(&mut self) -> Result<f64, String> {
        const HELP: &str = "I could not calculate that. Check the numbers and parentheses.";
        match self.tokens.get(self.index).cloned() {
            Some(Token::Number(value)) => {
                self.index += 1;
                Self::check(value)
            }
            Some(Token::Op("(")) => {
                self.index += 1;
                let value = self.expression()?;
                if self.is_op(&[")"]).is_none() {
                    return Err(HELP.into());
                }
                self.index += 1;
                Ok(value)
            }
            _ => Err(HELP.into()),
        }
    }
}

fn format_number(value: f64) -> String {
    if value == value.trunc() {
        return format!("{}", value as i64);
    }
    let text = format!("{:.11}", value);
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crisis_messages_get_fixed_replies() {
        assert_eq!(
            support_reply(&normalized("I want to die")),
            Some(CRISIS_REPLY)
        );
        assert_eq!(support_reply(&normalized("i cut myself shaving")), None);
        assert_eq!(
            support_reply(&normalized("I took too many pills")),
            Some(DANGER_REPLY)
        );
        assert_eq!(
            support_reply(&normalized("what is the capital of France?")),
            None
        );
    }

    #[test]
    fn calculator() {
        assert_eq!(
            arithmetic_expression("what is 2 + 3 * 4").as_deref(),
            Some("2 + 3 * 4")
        );
        assert_eq!(calculate("2 + 3 * 4").unwrap(), "14");
        assert_eq!(calculate("7 // 2").unwrap(), "3");
        assert_eq!(calculate("-7 % 3").unwrap(), "2");
        assert_eq!(calculate("1 / 4").unwrap(), "0.25");
        assert_eq!(
            arithmetic_expression("twenty one times three").as_deref(),
            Some("21 * 3")
        );
        assert!(calculate("1/0").is_err());
        assert_eq!(arithmetic_expression("hello there"), None);
    }
}
