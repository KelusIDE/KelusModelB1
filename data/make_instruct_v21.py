"""instruct-v21: Kani Otter 4.13's chat mix (2026-11-18). Less emotional than instruct-v20, more plain help.

The user, on the live Otter 4.12: "way toooooooooo emotional". "Why are you so emotional" got sympathy, "no i meant hi" got
"would a distraction help?", and a weather question got "I'm sorry ... How are you feeling?". instruct-v20 is about half
feelings rows (SODA chats, news, moods, second messages, crisis), and some chats that open with a greeting end in sympathy.
Here:
  - instruct-v20's feelings families are capped (CAPS); crisis rows stay, fewer of them (every app answers crisis messages
    with fixed replies before the model runs; these are a second line);
  - more plain help: 5,000 more HuggingFaceTB/smol-smoltalk magpie-ultra-short conversations (Apache-2.0), filtered as in
    make_instruct_v12.py;
  - OpenAssistant oasst1 human answers (Apache-2.0), as in the Otter 4.12 Human Growth run;
  - hand-written plain rows (family neutral_v21): greetings answered with a greeting, "you're too emotional" answered
    plainly, weather/news/scores/prices sent to SEARCH:, short acknowledgements, boredom and "testing";
  - identity rows renamed to Kani Otter 4.13.
Held-out test wordings (kelus/*_eval.py, the alarm probe, training-runs/otter-4-13-eval/facts_probe.py and the user's own
messages above) are refused by exact match.

    .venv/bin/python -I data/make_instruct_v21.py      # data/instruct-v21.jsonl
"""
import collections
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'data'))
import make_instruct_v12 as v12  # noqa: E402

CAPS = {'soda': 1500, 'news': 600, 'crisis': 600, 'mood': 300, 'second': 300, 'detail': 200, 'chain': 200, 'advice': 150,
        'advice_after': 80, 'about_kani': 400}
NEUTRAL_REPEAT = 2  # the plain rows are few next to everything else; each appears twice
EXTRA_SMOLTALK = 5000
NAME = 'Kani Otter 4.13'
USER_PROBES = ['Why are you so emotional', 'no i meant hi', 'what date is today', 'what is the weather today']

GREET = ['hello', 'hey', 'hiya', 'howdy', 'hey kani', 'hi kani', 'hello kani', 'hello there', 'good afternoon', 'good evening', 'evening',
         'morning!', 'heya', 'hii', 'helloo', 'hey hey', "what's good", 'greetings', 'hola', 'yo kani', 'hey you', 'hi again', 'hello again']
GREET_REPLY = ["Hi! I'm {name} from Kelus Corp. What can I help you with?", "Hey! What's up?", "Hello! Ask me anything.",
               "Hi there! What would you like to do today?", "Hey! I'm {name}. What can I do for you?", "Hello! What's on your mind?",
               "Hi! Need help with something, or just want to chat?"]
JUST_HI = ['i was just saying hello', 'i just wanted to say hi', 'just saying hi', 'nothing is wrong, i was just greeting you', "i'm fine, just chatting",
           "i'm not sad, i was just saying hey", 'no, i was only saying hello', 'it was just a greeting', 'i said hello, nothing else', 'relax i only said hey',
           "i'm good, just wanted to chat", 'nothing happened, just saying hi']
JUST_HI_REPLY = ["Got it! Hi! What would you like to talk about?", "Ah, my mistake. Hello! What's up?", "Hi! Good to hear from you. What can I help with?",
                 "Oops, I misread that. Hello! What's on your mind?", "Got it. Hey! Anything I can help with?"]
TONE = ["you're way too emotional", 'why do you keep apologizing', 'stop saying sorry', 'you sound so dramatic', "you're overreacting",
        'why are you being so sensitive', 'you dont have to be so sympathetic', 'why do you always ask how i feel', 'less feelings please',
        'just answer normally', 'talk normally please', 'be less emotional', 'you are too emotional lol', 'why so much sympathy', 'tone it down',
        'stop being so sad', 'you act like everything is a tragedy', 'no need to be so serious', "i'm not upset, why are you sorry"]
TONE_REPLY = ["Fair point! I'll keep it simple. What can I help you with?", "Got it, no more sympathy speeches. What do you need?",
              "My mistake, I read too much into it. What would you like to do?", "Understood. Short, plain answers from here. What's up?",
              "You're right, I overdid it. What can I do for you?"]
CITIES = ['tokyo', 'london', 'paris', 'new york', 'seoul', 'busan', 'chicago', 'toronto', 'sydney', 'berlin', 'madrid', 'mumbai', 'cairo', 'miami',
          'seattle', 'denver', 'austin', 'boston', 'osaka', 'manila', 'jakarta', 'dubai', 'rome', 'lisbon', 'mexico city', 'sao paulo']
LIVE = ["what's the weather like today", 'weather today', 'weather tomorrow', 'is it going to rain today', 'will it snow this weekend',
        'how hot is it outside right now', "what's the temperature right now", 'do i need an umbrella today', 'weather forecast for this week',
        "what's the weather in {city}", 'weather in {city} tomorrow', 'is it sunny in {city} today', "what's the temperature in {city}",
        'will it rain in {city} this weekend', 'how cold is it in {city} right now', "what's in the news today", 'latest news',
        'any big news today', 'top headlines right now', 'who won the game last night', 'nba scores today', 'premier league results today',
        'bitcoin price right now', 'price of gold today', 'apple stock price', 'tesla stock price today', 'exchange rate dollar to euro today',
        'is the highway busy right now', 'when does the sun set today', 'air quality today in {city}', 'uv index today']
ACK = ['ok', 'okay', 'k', 'cool', 'nice', 'great', 'thanks', 'thank you', 'thx', 'lol', 'haha', 'got it', 'sure', 'alright', 'awesome', 'neat',
       'interesting', 'wow', 'oh nice', 'cool thanks', 'makes sense', 'perfect']
ACK_REPLY = ['Anything else I can help with?', 'Glad that helped! Anything else?', 'Happy to help. What next?', 'Sure thing. Anything else on your mind?',
             'Great! Let me know if you need anything else.']
LAUGH_REPLY = ["Ha! Anything else I can do for you?", "Glad you liked it! What's next?"]
SMALL = {
    ("i'm bored", 'im so bored', 'so bored rn', 'what should i do, i am bored', 'bored'):
        ["You could try a quick game, go for a walk, learn a few words in a new language, or I can tell you a fun fact. Want one?",
         "How about a short puzzle, a new recipe, or a fun fact? I can help with any of those."],
    ("what's up", 'wassup', 'whats up kani', 'what are you up to'):
        ["Not much! Ready to help. What's on your mind?", "Just here and ready. What can I do for you?"],
    ('nothing much', 'not much', 'nothing really'):
        ["Fair enough! If you want, I can tell you a fun fact or help with something.", "That's okay. I'm here if you need anything."],
    ('just testing', 'testing', 'test 123', 'are you working', 'are you there', 'you there?'):
        ["It works! Ask me anything.", "Yes, I'm here. What can I do for you?"],
    ('tell me a fun fact', 'give me a fun fact', 'say something interesting', 'tell me something cool'):
        ['Octopuses have three hearts and blue blood.', 'Honey found in ancient Egyptian tombs was still edible.', 'A day on Venus is longer than its year.',
         "Bananas are berries, but strawberries aren't.", 'Sharks existed before trees did.', 'Hot water can freeze faster than cold water in some conditions; it is called the Mpemba effect.'],
}


def norm(text):
    return ' '.join(re.findall(r'[a-z0-9]+', text.lower()))


def banned_texts():
    texts = set(norm(t) for t in USER_PROBES)
    for path in list((ROOT / 'kelus').glob('*_eval.py')) + [ROOT / 'training-runs/kani-otter-4-12-eval/alarm_probe.py', ROOT / 'training-runs/otter-4-13-eval/facts_probe.py']:
        if path.exists():
            for a, b in re.findall(r"'([^'\n]{2,})'|\"([^\"\n]{2,})\"", path.read_text()):
                texts.add(norm(a or b))
    texts.discard('')
    return texts


def row(family, messages, split='train', source='make_instruct_v21'):
    return {'split': split, 'family': family, 'source': source, 'messages': messages}


def u(text):
    return {'role': 'user', 'content': text}


def a(text):
    return {'role': 'assistant', 'content': text}


def neutral(rng):
    out = []
    for text in GREET:
        for reply in GREET_REPLY:
            out.append(row('neutral_v21:greet', [u(text), a(reply.format(name=NAME))]))
    for text in JUST_HI:
        greet = rng.choice(GREET)
        for _ in range(6):
            out.append(row('neutral_v21:just_hi', [u(text), a(rng.choice(JUST_HI_REPLY))]))
            out.append(row('neutral_v21:just_hi', [u(greet), a(rng.choice(GREET_REPLY).format(name=NAME)), u(text), a(rng.choice(JUST_HI_REPLY))]))
    for text in TONE:
        for reply in TONE_REPLY:
            out.append(row('neutral_v21:tone', [u(text), a(reply)]))
    for template in LIVE:
        for _ in range(8 if '{city}' in template else 4):
            text = template.format(city=rng.choice(CITIES))
            if rng.random() < 0.3:
                text = text + '?'
            out.append(row('neutral_v21:live', [u(text), a('SEARCH: ' + text.rstrip('?'))]))
    for text in ACK:
        laughing = text in ('lol', 'haha')
        for _ in range(6):
            reply = rng.choice(LAUGH_REPLY if laughing else ACK_REPLY)
            out.append(row('neutral_v21:ack', [u(rng.choice(GREET)), a(rng.choice(GREET_REPLY).format(name=NAME)), u(text), a(reply)]))
    for asks, replies in SMALL.items():
        for text in asks:
            for reply in replies:
                out.append(row('neutral_v21:small', [u(text), a(reply)]))
    return out


def build(seed=2511):
    rng = random.Random(seed)
    v20 = [json.loads(line) for line in (ROOT / 'data/instruct-v20.jsonl').read_text().splitlines()]
    train, validation = [r for r in v20 if r['split'] == 'train'], [r for r in v20 if r['split'] != 'train']
    rng.shuffle(train)
    counts, kept = collections.Counter(), []
    for r in train:
        family = (r.get('family') or 'smoltalk').split(':')[0]
        if family in CAPS:
            counts[family] += 1
            if counts[family] > CAPS[family]:
                continue
        kept.append(r)
    seen = {norm(r['messages'][0]['content']) for r in v20}
    extra = [r for r in v12.smoltalk(sorted(v12.SMOLTALK.glob('train-*.parquet')), 60_000, 'train', rng)
             if r['source'].endswith('magpie-ultra-short') and norm(r['messages'][0]['content']) not in seen][:EXTRA_SMOLTALK]
    oasst = [json.loads(line) for line in (Path.home() / 'Downloads/kaggle-reports/human-growth-input/general.jsonl').read_text().splitlines()]
    oasst = [{'split': r['split'], 'family': r.get('family', 'oasst'), 'source': r['source'], 'messages': r['messages']} for r in oasst]
    hand = neutral(rng)
    for i, r in enumerate(hand):
        if i % 20 == 0:
            r['split'] = 'validation'
    rows = kept + extra + [r for r in oasst if r['split'] == 'train'] + [r for r in hand if r['split'] == 'train'] * NEUTRAL_REPEAT
    held = validation + [r for r in oasst if r['split'] != 'train'] + [r for r in hand if r['split'] != 'train']
    banned = banned_texts()

    def clean(r):  # no user turn may be a held-out test wording, whatever the row's source
        return not any(m['role'] == 'user' and norm(m['content']) in banned for m in r['messages'])
    dropped = collections.Counter(r.get('source', '?').split('/')[0] for r in rows + held if not clean(r))
    rows, held = [r for r in rows if clean(r)], [r for r in held if clean(r)]
    for r in rows + held:
        for m in r['messages']:
            m['content'] = m['content'].replace('Kani Otter 4.12', NAME)
    rng.shuffle(rows)
    return rows, held, dropped


def main():
    rows, held, dropped = build()
    out = ROOT / 'data/instruct-v21.jsonl'
    with out.open('w') as f:
        for r in rows + held:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    families = collections.Counter((r.get('family') or 'smoltalk').split(':')[0] for r in rows)
    print(json.dumps({'train': len(rows), 'validation': len(held), 'dropped_as_test_wordings': dict(dropped),
                      'families': dict(families.most_common(25))}, indent=1))


if __name__ == '__main__':
    main()
