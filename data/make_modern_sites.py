"""modern-sites-v1: polished, animated websites for Cide 4.8 (2026-11-08), continuing Cide 4.7.

The user wants Cide's pages to look like today's showcase sites (animated component galleries such as React Bits, big
enterprise product pages such as SAS Viya) and asked for 400+ example websites. Real pages are copyrighted and run to
hundreds of kilobytes of framework code, far past Cide's 4,096-token window, so none is copied. Every page here is written
from scratch in one small HTML file with no libraries, in the same visual language: 16 design styles (dark aurora, glass,
bento, enterprise, neon, editorial, brutalist...), 7 hero layouts (centered, product dashboard mockup, phone, code window,
emoji collage, stats, rotating words), headline effects (gradient, shine, blur-in, typewriter, decrypt, letter rise,
rotating word), card effects (mouse spotlight, tilt, glare, lift, glowing border), canvas backgrounds (particles,
constellation, snow), and sections such as a scrolling logo bar, bento grid, capability tabs, count-up stats, a
monthly/yearly pricing switch, a testimonial slider, a countdown, filterable projects and a donation picker. Each style x
hero x effect mix is its own design; the build prints how many distinct designs it used (well over 400).

Content comes from data/site_kinds.py (about 234 trainable kinds in 16 groups; the 26 HELD_OUT kinds and the 4 HELD_ASKS
wordings stay out of training and are only used for validation and kelus.site_kinds_eval). Replies say the kind of site
before its made-up name ("a modern SaaS website for an email marketing tool, which I named Sendwell"): Cide 4.7 picked a
name first and then wrote the wrong kind of site for "make me a SaaS website". Pages stay under ~3,600 tokens so they fit,
and a requested section or effect is always included.

    .venv/bin/python -I data/make_modern_sites.py     # writes data/modern-sites-v1.jsonl
"""
import collections
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'data'))
from make_site_kinds import (ASKED, DESCRIPTIONS, FAQS, HELD_ASKS, fitting_generic, NAMED_ASKS, NAMES, PERSONAL_NAMED, PLAIN_ASKS, ROLES,  # noqa: E402
                             WITH, article, sites)
from make_websites import check, contact  # noqa: E402
from site_kinds import HELD_OUT  # noqa: E402

TRAIN_EXAMPLES, VALIDATION_EXAMPLES = 6_000, 100
MAX_CHARACTERS = 7_400  # about 3,500 tokens at 2.1 characters per token

# id, words people use for it, dark, colors (bg, surface, text, muted, accent, accent2, border, text on accent), fonts, card, backdrop
STYLES = [
    ('midnight', ['dark', 'futuristic', 'sleek dark'], True, ('#07070d', '#11111b', '#ececf4', '#9a9ab0', '#7c5cff', '#22d3ee', '#23233a', '#ffffff'),
     ("'Inter', system-ui, sans-serif", "'Inter', system-ui, sans-serif"), 'glass', 'aurora'),
    ('obsidian', ['minimal dark', 'sleek', 'black and white'], True, ('#0a0a0a', '#141414', '#ededed', '#8f8f8f', '#ffffff', '#a3a3a3', '#262626', '#0a0a0a'),
     ("system-ui, sans-serif", "system-ui, sans-serif"), 'outline', 'grid'),
    ('enterprise', ['corporate', 'professional', 'enterprise'], False, ('#ffffff', '#f4f7fb', '#0b1f3a', '#51627a', '#0766d1', '#00a3a1', '#dde5ef', '#ffffff'),
     ("'Segoe UI', Roboto, sans-serif", "'Segoe UI', Roboto, sans-serif"), 'shadow', 'plain'),
    ('sunset glass', ['glassmorphism', 'colorful', 'glassy'], True, ('#2b1055', '#ffffff', '#ffffff', '#f1e4ff', '#ff7e5f', '#feb47b', '#ffffff44', '#2b1055'),
     ("'Poppins', system-ui, sans-serif", "'Poppins', system-ui, sans-serif"), 'glass', 'sunset'),
    ('bento', ['clean', 'modern', 'minimal'], False, ('#f6f6f3', '#ffffff', '#111111', '#5f5f5a', '#ff5a1f', '#ffb020', '#e7e7e2', '#ffffff'),
     ("system-ui, sans-serif", "system-ui, sans-serif"), 'shadow', 'plain'),
    ('neon', ['neon', 'cyberpunk', 'glowing'], True, ('#05010d', '#0e0820', '#f5f3ff', '#a59cc9', '#ff2bd6', '#00f0ff', '#2a1d4a', '#05010d'),
     ("'Space Grotesk', system-ui, sans-serif", "'Space Grotesk', system-ui, sans-serif"), 'outline', 'grid'),
    ('editorial', ['elegant', 'editorial', 'classy'], False, ('#faf7f2', '#ffffff', '#1a1a1a', '#5c5751', '#b4462b', '#1f4e5f', '#e6dfd3', '#ffffff'),
     ("Georgia, serif", "Georgia, 'Times New Roman', serif"), 'outline', 'plain'),
    ('pastel', ['playful', 'soft', 'friendly'], False, ('#fdf6ff', '#ffffff', '#2d1b3d', '#6e5a7e', '#8b5cf6', '#f472b6', '#efe3f7', '#ffffff'),
     ("'Nunito', system-ui, sans-serif", "'Nunito', system-ui, sans-serif"), 'shadow', 'mesh'),
    ('brutalist', ['bold', 'brutalist', 'loud'], False, ('#fffbe6', '#ffffff', '#000000', '#333333', '#ff4d00', '#2563eb', '#000000', '#ffffff'),
     ("'Arial Black', Arial, sans-serif", "'Arial Black', Arial, sans-serif"), 'brutal', 'plain'),
    ('terminal', ['hacker', 'developer style', 'terminal'], True, ('#0c0f0a', '#121810', '#c8f7c5', '#7fa37c', '#39ff14', '#00e0ff', '#1f2a1c', '#0c0f0a'),
     ("'JetBrains Mono', ui-monospace, monospace", "'JetBrains Mono', ui-monospace, monospace"), 'outline', 'dots'),
    ('forest', ['calm', 'natural', 'earthy'], True, ('#0f1f17', '#16291f', '#e6f2ea', '#9ebfa9', '#34d399', '#a3e635', '#24402f', '#0f1f17'),
     ("'Inter', system-ui, sans-serif", "Georgia, serif"), 'glass', 'aurora'),
    ('ocean', ['fresh', 'bright', 'airy'], False, ('#f0f7ff', '#ffffff', '#0a2540', '#4a6582', '#0ea5e9', '#6366f1', '#d8e8f7', '#ffffff'),
     ("'Inter', system-ui, sans-serif", "'Inter', system-ui, sans-serif"), 'shadow', 'mesh'),
    ('luxury', ['luxury', 'premium', 'high-end'], True, ('#0d0c0a', '#16140f', '#f3ede2', '#b3a993', '#d4af37', '#f5e6b3', '#2e2a20', '#0d0c0a'),
     ("'Helvetica Neue', Arial, sans-serif", "Didot, Georgia, serif"), 'outline', 'plain'),
    ('retro', ['retro', 'vintage', 'fun'], False, ('#fff1d6', '#fffaf0', '#2b1b0e', '#6b5440', '#e4572e', '#29335c', '#2b1b0e', '#ffffff'),
     ("'Trebuchet MS', sans-serif", "'Cooper Black', Georgia, serif"), 'brutal', 'dots'),
    ('aurora light', ['modern', 'sleek', 'gradient'], False, ('#ffffff', '#ffffff', '#0f172a', '#55627a', '#6366f1', '#ec4899', '#e6e8f0', '#ffffff'),
     ("'Inter', system-ui, sans-serif", "'Inter', system-ui, sans-serif"), 'glass', 'aurora'),
    ('slate', ['dark professional', 'techy', 'dark'], True, ('#0f172a', '#1e293b', '#e2e8f0', '#94a3b8', '#38bdf8', '#818cf8', '#334155', '#0f172a'),
     ("system-ui, sans-serif", "system-ui, sans-serif"), 'shadow', 'dots'),
]

CARDS = {
    'glass': 'background: color-mix(in srgb, var(--surface) 8%, transparent); backdrop-filter: blur(16px); border: 1px solid var(--border); border-radius: 18px; padding: 1.5rem;',
    'outline': 'background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 1.5rem;',
    'shadow': 'background: var(--surface); border-radius: 18px; padding: 1.5rem; box-shadow: 0 1px 2px rgba(0,0,0,.06), 0 12px 32px -12px rgba(0,0,0,.2);',
    'brutal': 'background: var(--surface); border: 2px solid var(--text); border-radius: 6px; padding: 1.5rem; box-shadow: 6px 6px 0 var(--text);',
}
LIGHT_GLASS = 'background: color-mix(in srgb, var(--surface) 70%, transparent); backdrop-filter: blur(16px); border: 1px solid var(--border); border-radius: 18px; padding: 1.5rem;'

BACKDROPS = {
    'aurora': ('a soft aurora glow', '''.hero { position: relative; isolation: isolate; }
.hero::before, .hero::after { content: ''; position: absolute; width: 34rem; height: 34rem; border-radius: 50%; filter: blur(90px); opacity: 0.35; z-index: -1; animation: drift 14s ease-in-out infinite alternate; }
.hero::before { background: var(--accent); top: -14rem; left: -8rem; }
.hero::after { background: var(--accent2); bottom: -16rem; right: -8rem; animation-delay: -7s; }
@keyframes drift { to { transform: translate(5rem, 3rem) scale(1.15); } }'''),
    'grid': ('a faint grid', 'body { background-image: linear-gradient(var(--border) 1px, transparent 1px), linear-gradient(90deg, var(--border) 1px, transparent 1px); background-size: 56px 56px; }'),
    'dots': ('a dotted background', 'body { background-image: radial-gradient(var(--border) 1.2px, transparent 1.2px); background-size: 22px 22px; }'),
    'mesh': ('a gradient mesh background', 'body { background: radial-gradient(at 15% 0%, color-mix(in srgb, var(--accent) 22%, transparent), transparent 45%), radial-gradient(at 85% 5%, color-mix(in srgb, var(--accent2) 22%, transparent), transparent 45%), var(--bg); }'),
    'sunset': ('a sunset gradient behind frosted glass cards', 'body { background: linear-gradient(135deg, #ff7e5f 0%, #b3456d 45%, #2b1055 100%) fixed; }'),
    'plain': ('', ''),
}

BASE = ''':root {{ --bg: {bg}; --surface: {surface}; --text: {text}; --muted: {muted}; --accent: {accent}; --accent2: {accent2}; --border: {border}; --on-accent: {on}; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: {font}; background: var(--bg); color: var(--text); line-height: 1.6; }}
a {{ color: inherit; text-decoration: none; }}
header {{ position: sticky; top: 0; z-index: 10; display: flex; justify-content: space-between; align-items: center; padding: 1rem 5%; backdrop-filter: blur(12px); border-bottom: 1px solid var(--border); }}
nav a {{ margin-left: 1.5rem; color: var(--muted); }}
section {{ padding: 4rem 5%; max-width: 1100px; margin: auto; }}
h1 {{ font-size: clamp(2.4rem, 6vw, 4.4rem); line-height: 1.05; letter-spacing: -0.03em; }}
h2 {{ font-size: clamp(1.7rem, 4vw, 2.5rem); }}{head}
.muted {{ color: var(--muted); }}
.btn {{ display: inline-block; padding: 0.8rem 1.4rem; border-radius: 999px; background: var(--accent); color: var(--on-accent); font-weight: 600; border: 0; cursor: pointer; transition: transform 0.2s; }}
.btn:hover {{ transform: translateY(-2px); }}
.btn.ghost {{ background: none; color: var(--text); border: 1px solid var(--border); }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 1.25rem; }}
.card {{ {card} }}
footer {{ text-align: center; padding: 2rem; color: var(--muted); }}'''

LOGOS = ['Lumora', 'Brightpath', 'Kestrel', 'Oakline', 'Vantage Labs', 'Mosaic', 'Quillon', 'Harborview', 'Pinecrest', 'Solace', 'Driftwood', 'Atlas Row',
         'Cobalt', 'Fernway', 'Halcyon', 'Ironbark', 'Kinetic', 'Larkspur', 'Nimbus', 'Orchard', 'Polaris', 'Redwood', 'Sable', 'Tidewater', 'Umbra', 'Wavelength']
PRESS = ['City Weekly', 'The Morning Post', 'Local Eats', 'Town Gazette', 'Weekend Guide', 'The Daily Table', 'Metro Life', 'Good Living', 'The Insider']
AUDIENCES = {'saas': ['small teams', 'freelancers', 'growing companies', 'remote teams'], 'ai': ['writers', 'marketers', 'students', 'creators'],
             'app': ['busy people', 'students', 'families', 'everyone'], 'agency': ['startups', 'brands', 'small businesses'],
             'personal': ['startups', 'product teams', 'curious people'], 'other': ['you', 'your family', 'your neighborhood', 'everyone']}
MORE_FEATURES = {
    'software': [('⚡', 'Fast by default', 'Pages load in under a second, even on slow networks.'), ('🔒', 'Secure', 'Encryption at rest and in transit, with daily backups.'),
                 ('🔗', 'Integrations', 'Connects to the tools your team already uses.'), ('📊', 'Live reports', 'See what is working with dashboards that update in real time.'),
                 ('🌍', 'Works everywhere', 'On the web, on your phone and offline.'), ('🤝', 'Real support', 'Talk to a real person, usually within the hour.')],
    'other': [('⭐', 'Loved locally', 'Hundreds of five-star reviews from our neighbors.'), ('🕒', 'Open late', 'Evening and weekend times that fit your week.'),
              ('💬', 'Easy to reach', 'Call, text or message us and get a quick answer.'), ('🌱', 'Done with care', 'Good materials, honest work and fair prices.'),
              ('🎁', 'Little extras', 'Thoughtful touches you will not find elsewhere.')],
}
EFFECT_LABELS = {'gradient': 'a gradient headline', 'shiny': 'a headline with a moving shine', 'blur': 'a headline that blurs in word by word',
                 'typewriter': 'a typing effect on the headline', 'decrypt': 'a headline that decodes from random letters', 'rise': 'letters that rise into place',
                 'rotate': 'a rotating word in the headline', 'plain': '', 'spotlight': 'cards that light up under the mouse', 'tilt': 'cards that tilt in 3D as you hover',
                 'glare': 'a glare that sweeps across cards on hover', 'lift': 'cards that lift on hover', 'glow': 'cards with a glowing gradient border',
                 'particles': 'floating particles in the background', 'constellation': 'a constellation of connected dots in the background',
                 'snow': 'gently falling dots in the background', 'reveal': 'sections that fade in as you scroll', 'magnet': 'a magnetic call-to-action button',
                 'spark': 'little sparks wherever you click', 'progress': 'a scroll progress bar', 'theme': 'a dark mode toggle'}
EFFECT_ASKS = {'gradient': ['a gradient headline', 'gradient text in the hero'], 'shiny': ['shiny animated headline text'],
               'blur': ['a blur-in animation on the headline'], 'typewriter': ['a typing effect on the headline', 'a typewriter headline'],
               'decrypt': ['a decrypting text effect on the headline', 'a scramble text effect'], 'rise': ['an animated letter-by-letter headline'],
               'rotate': ['rotating words in the headline'], 'spotlight': ['spotlight cards that glow under the mouse', 'a mouse spotlight effect on the cards'],
               'tilt': ['3D tilt cards', 'cards that tilt on hover'], 'glare': ['a glare hover effect on the cards'], 'lift': ['hover effects on the cards'],
               'glow': ['glowing card borders'], 'particles': ['a particle background', 'animated particles behind the page'],
               'constellation': ['a connected dots background animation'], 'snow': ['falling particles in the background'],
               'reveal': ['scroll animations', 'fade-in animations when scrolling'], 'magnet': ['a magnetic button'], 'spark': ['a click spark effect'],
               'progress': ['a scroll progress bar'], 'theme': ['a dark mode toggle'], 'marquee': ['a scrolling logo bar', 'an infinite logo marquee'],
               'counters': ['animated counters', 'stats that count up'], 'toggle': ['a monthly/yearly pricing switch', 'a pricing toggle'],
               'tabs': ['feature tabs', 'tabs for the features'], 'slider': ['a testimonial slider', 'a testimonials carousel'],
               'countdown': ['a countdown timer'], 'filter': ['filter buttons for the projects'], 'bento': ['a bento grid of features']}
SECTION_LABELS = {'logos': 'a scrolling logo bar', 'press': 'a scrolling "as seen in" bar', 'bento': 'a bento grid of features', 'features': 'feature cards',
                  'tabs': 'capability tabs', 'steps': 'how it works steps', 'stats': 'count-up stats', 'pricing': 'pricing with a monthly/yearly switch',
                  'quotes': 'testimonials', 'slider': 'a testimonial slider', 'faq': 'an FAQ', 'signup': 'an email signup that checks the address',
                  'menu': 'the menu with prices', 'hours': 'opening hours', 'products': 'products with a cart counter', 'projects': 'projects you can filter',
                  'countdown': 'a countdown', 'schedule': 'the schedule', 'tickets': 'ticket prices', 'donate': 'a donation picker with a progress bar',
                  'posts': 'the latest posts', 'prices': 'a price list', 'rooms': 'rooms and prices', 'contact': 'a contact form with validation'}
SECTION_ASKS = {'pricing': ['pricing', 'a pricing section'], 'quotes': ['testimonials', 'customer reviews'], 'faq': ['an FAQ', 'common questions'],
                'signup': ['an email signup', 'a newsletter signup'], 'contact': ['a contact form', 'a way to contact us'], 'steps': ['how it works', 'a how it works section'],
                'stats': ['some stats'], 'menu': ['the menu', 'a menu with prices'], 'hours': ['opening hours'], 'products': ['a product grid', 'products'],
                'projects': ['my projects', 'a projects gallery'], 'schedule': ['the schedule'], 'tickets': ['tickets'], 'donate': ['a donate section'],
                'posts': ['recent posts'], 'prices': ['prices'], 'rooms': ['rooms and prices'], 'features': ['a features section']}

# Sections per group: always, then optional ones (picked while the page has room).
PLAN = {'saas': (['bento|features|tabs', 'pricing'], ['logos', 'stats', 'steps', 'quotes|slider', 'faq', 'signup']),
        'ai': (['bento|features|tabs', 'pricing'], ['logos', 'stats', 'steps', 'quotes|slider', 'faq', 'signup']),
        'app': (['features|bento', 'pricing'], ['steps', 'stats', 'quotes|slider', 'faq', 'signup']),
        'agency': (['features|bento', 'projects'], ['logos', 'stats', 'steps', 'quotes|slider', 'contact']),
        'pro': (['features', 'prices'], ['stats', 'steps', 'quotes|slider', 'faq', 'contact']),
        'personal': (['projects'], ['features', 'stats', 'quotes|slider', 'contact']),
        'blog': (['posts'], ['features', 'signup', 'quotes']), 'media': (['posts'], ['stats', 'features', 'signup']),
        'food': (['menu', 'hours'], ['press', 'features', 'quotes|slider', 'faq', 'contact']),
        'retail': (['products'], ['press', 'features|bento', 'quotes|slider', 'faq', 'signup']),
        'health': (['features', 'prices'], ['stats', 'steps', 'hours', 'quotes|slider', 'faq', 'contact']),
        'education': (['features|bento', 'pricing'], ['stats', 'steps', 'quotes|slider', 'faq', 'contact']),
        'event': (['countdown', 'schedule|tickets'], ['schedule', 'tickets', 'features', 'faq', 'signup']),
        'nonprofit': (['stats', 'donate'], ['features', 'steps', 'quotes|slider', 'signup', 'contact']),
        'local': (['features', 'prices'], ['stats', 'steps', 'hours', 'quotes|slider', 'faq', 'contact']),
        'travel': (['rooms'], ['features|bento', 'quotes|slider', 'faq', 'contact'])}
ORDER = ['countdown', 'logos', 'press', 'stats', 'bento', 'features', 'tabs', 'projects', 'posts', 'menu', 'products', 'schedule', 'steps', 'pricing', 'prices',
         'rooms', 'tickets', 'hours', 'donate', 'quotes', 'slider', 'faq', 'signup', 'contact']
NAV = {'bento': 'Features', 'features': 'Features', 'tabs': 'Platform', 'steps': 'How it works', 'pricing': 'Pricing', 'quotes': 'Reviews', 'slider': 'Reviews',
       'faq': 'FAQ', 'menu': 'Menu', 'hours': 'Hours', 'products': 'Shop', 'projects': 'Work', 'schedule': 'Schedule', 'tickets': 'Tickets', 'donate': 'Donate',
       'posts': 'Latest', 'prices': 'Prices', 'rooms': 'Rooms', 'contact': 'Contact', 'signup': 'Join'}
SOFTWARE = ('saas', 'ai', 'app')

MODERN_ASKS = [
    'make me a modern {kind} website', 'Make a sleek, modern landing page for {a} {kind}.', 'build {a} {style} {kind} website with animations',
    'I want a {style} website for my {kind} with smooth animations.', 'Create {a} {kind} landing page that looks like a modern tech site.',
    'make {a} {kind} website that looks premium, with animated effects', 'Design a beautiful {style} homepage for {a} {kind}.',
    'make a really good looking {kind} site with cool hover effects', '{style} {kind} landing page, animated', 'Build a stunning website for my {kind}. Make it look modern.',
    'make {a} {kind} site with a {style} design and scroll animations', 'Give me a fancy animated landing page for {a} {kind}.',
    'can you make a {style} {kind} website that looks professional', 'Make a modern, animated one-page site for {a} {kind}.',
    'create a {style} looking website for {a} {kind}', 'build a polished landing page for my {kind}',
]
MODERN_NAMED = ['Make a modern website for my {kind} called {name}.', 'Build a {style} landing page for {name}, {a} {kind}.',
                'Design a sleek animated site for {name} ({kind}).', '{name} is {a} {kind}. Give it a modern website with animations.']


def a_kind(kind):
    """'an email marketing tool', 'HR software' (no article for a mass noun)."""
    return kind if kind.endswith(('software', 'equipment')) else f'{article(kind)} {kind}'


def js_string(text):
    return json.dumps(text, ensure_ascii=False)


def first_word_upper(text):
    return text[0].upper() + text[1:]


# ---------------------------------------------------------------- headline effects: (h1 html, css, js)
def headline(effect, site, rng):
    text = site['slogan']
    if effect == 'gradient':
        return f'<h1 class="gradient-text">{text}</h1>', '.gradient-text { background: linear-gradient(90deg, var(--accent), var(--accent2)); -webkit-background-clip: text; background-clip: text; color: transparent; }', ''
    if effect == 'shiny':
        return (f'<h1 class="shiny">{text}</h1>', '''.shiny { background: linear-gradient(110deg, var(--text) 40%, var(--accent2) 50%, var(--text) 60%); background-size: 250% 100%; -webkit-background-clip: text; background-clip: text; color: transparent; animation: shine 4s linear infinite; }
@keyframes shine { from { background-position: 100% 0; } to { background-position: -150% 0; } }''', '')
    if effect == 'blur':
        return (f'<h1 id="headline" class="blur-in">{text}</h1>', '''.blur-in span { display: inline-block; opacity: 0; filter: blur(10px); transform: translateY(8px); animation: unblur 0.7s forwards; }
@keyframes unblur { to { opacity: 1; filter: blur(0); transform: none; } }''', '''const headline = document.getElementById('headline');
headline.innerHTML = headline.textContent.split(' ').map((word, i) => `<span style="animation-delay: ${i * 0.08}s">${word}</span>`).join(' ');''')
    if effect == 'rise':
        return (f'<h1 id="headline" class="rise">{text}</h1>', '''.rise span { display: inline-block; white-space: pre; opacity: 0; transform: translateY(0.6em); animation: rise 0.5s forwards; }
@keyframes rise { to { opacity: 1; transform: none; } }''', '''const headline = document.getElementById('headline');
headline.innerHTML = [...headline.textContent].map((letter, i) => `<span style="animation-delay: ${i * 0.03}s">${letter}</span>`).join('');''')
    if effect == 'typewriter':
        return ('<h1><span id="typed"></span><span class="cursor">|</span></h1>', '''.cursor { color: var(--accent); animation: blink 1s steps(1) infinite; }
@keyframes blink { 50% { opacity: 0; } }''', f'''const fullText = {js_string(text)};
let typedLength = 0;
const typing = setInterval(() => {{
  typedLength++;
  document.getElementById('typed').textContent = fullText.slice(0, typedLength);
  if (typedLength >= fullText.length) clearInterval(typing);
}}, 55);''')
    if effect == 'decrypt':
        return (f'<h1 id="headline">{text}</h1>', '', '''const headline = document.getElementById('headline');
const finalText = headline.textContent;
const glyphs = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#%&';
let frame = 0;
const scramble = setInterval(() => {
  headline.textContent = [...finalText].map((ch, i) => (i < frame / 2 || ch === ' ') ? ch : glyphs[Math.floor(Math.random() * glyphs.length)]).join('');
  frame++;
  if (frame / 2 > finalText.length) clearInterval(scramble);
}, 30);''')
    if effect == 'rotate':
        words = AUDIENCES.get(site['group'], AUDIENCES['other'])
        words = rng.sample(words, min(3, len(words)))
        lead = rng.choice([f'{site["name"]} is made for', 'Built for', 'Made for'])
        return (f'<h1>{lead} <span id="rotating" class="accent-text">{words[0]}</span></h1>', '''.accent-text { color: var(--accent); display: inline-block; transition: opacity 0.3s, transform 0.3s; }
.accent-text.out { opacity: 0; transform: translateY(-0.3em); }''', f'''const words = {json.dumps(words)};
let wordIndex = 0;
const rotating = document.getElementById('rotating');
setInterval(() => {{
  rotating.classList.add('out');
  setTimeout(() => {{
    wordIndex = (wordIndex + 1) % words.length;
    rotating.textContent = words[wordIndex];
    rotating.classList.remove('out');
  }}, 300);
}}, 2200);''')
    return f'<h1>{text}</h1>', '', ''


# ---------------------------------------------------------------- card effects: (css, js)
CARD_EFFECTS = {
    'spotlight': ('''.spotlight { position: relative; overflow: hidden; }
.spotlight::before { content: ''; position: absolute; inset: 0; background: radial-gradient(280px circle at var(--x, 50%) var(--y, 50%), color-mix(in srgb, var(--accent) 25%, transparent), transparent 60%); opacity: 0; transition: opacity 0.3s; pointer-events: none; }
.spotlight:hover::before { opacity: 1; }''', '''document.querySelectorAll('.spotlight').forEach((card) => {
  card.addEventListener('mousemove', (event) => {
    const box = card.getBoundingClientRect();
    card.style.setProperty('--x', event.clientX - box.left + 'px');
    card.style.setProperty('--y', event.clientY - box.top + 'px');
  });
});'''),
    'tilt': ('.tilt { transition: transform 0.15s ease-out; will-change: transform; }', '''document.querySelectorAll('.tilt').forEach((card) => {
  card.addEventListener('mousemove', (event) => {
    const box = card.getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width - 0.5;
    const y = (event.clientY - box.top) / box.height - 0.5;
    card.style.transform = `perspective(700px) rotateX(${-y * 10}deg) rotateY(${x * 10}deg)`;
  });
  card.addEventListener('mouseleave', () => { card.style.transform = ''; });
});'''),
    'glare': ('''.glare { position: relative; overflow: hidden; }
.glare::after { content: ''; position: absolute; top: 0; left: -150%; width: 60%; height: 100%; background: linear-gradient(120deg, transparent, rgba(255, 255, 255, 0.35), transparent); transform: skewX(-20deg); transition: left 0.7s; }
.glare:hover::after { left: 150%; }''', ''),
    'lift': ('''.lift { transition: transform 0.25s, box-shadow 0.25s; }
.lift:hover { transform: translateY(-6px); box-shadow: 0 20px 40px -20px var(--accent); }''', ''),
    'glow': ('''.glow { position: relative; }
.glow::before { content: ''; position: absolute; inset: -1px; border-radius: inherit; padding: 1px; background: linear-gradient(135deg, var(--accent), transparent 45%, var(--accent2)); -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0); -webkit-mask-composite: xor; mask-composite: exclude; pointer-events: none; }''', ''),
}

CANVAS_CSS = '#bg-canvas { position: fixed; inset: 0; z-index: -1; opacity: 0.55; pointer-events: none; }'


def canvas_js(kind, color):
    move = {'particles': ('(Math.random() - 0.5) * 0.4', '(Math.random() - 0.5) * 0.4'), 'constellation': ('(Math.random() - 0.5) * 0.5', '(Math.random() - 0.5) * 0.5'),
            'snow': ('(Math.random() - 0.5) * 0.3', '0.3 + Math.random() * 0.7')}[kind]
    count = {'particles': 70, 'constellation': 55, 'snow': 90}[kind]
    lines = '''
  for (let i = 0; i < dots.length; i++) {
    for (let j = i + 1; j < dots.length; j++) {
      const dx = dots[i].x - dots[j].x, dy = dots[i].y - dots[j].y;
      if (dx * dx + dy * dy < 12000) {
        ctx.globalAlpha = 0.25;
        ctx.beginPath(); ctx.moveTo(dots[i].x, dots[i].y); ctx.lineTo(dots[j].x, dots[j].y); ctx.stroke();
        ctx.globalAlpha = 1;
      }
    }
  }''' if kind == 'constellation' else ''
    return f'''const canvas = document.getElementById('bg-canvas');
const ctx = canvas.getContext('2d');
let dots = [];
function resizeCanvas() {{
  canvas.width = innerWidth;
  canvas.height = innerHeight;
  dots = Array.from({{ length: {count} }}, () => ({{ x: Math.random() * canvas.width, y: Math.random() * canvas.height, vx: {move[0]}, vy: {move[1]} }}));
}}
function drawDots() {{
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = ctx.strokeStyle = '{color}';
  for (const d of dots) {{
    d.x = (d.x + d.vx + canvas.width) % canvas.width;
    d.y = (d.y + d.vy + canvas.height) % canvas.height;
    ctx.beginPath(); ctx.arc(d.x, d.y, 1.6, 0, Math.PI * 2); ctx.fill();
  }}{lines}
  requestAnimationFrame(drawDots);
}}
addEventListener('resize', resizeCanvas);
resizeCanvas();
drawDots();'''


EXTRAS = {
    'reveal': ('''.reveal { opacity: 0; transform: translateY(24px); transition: opacity 0.7s, transform 0.7s; }
.reveal.visible { opacity: 1; transform: none; }''', '''const revealObserver = new IntersectionObserver((entries) => {
  entries.forEach((entry) => {
    if (entry.isIntersecting) { entry.target.classList.add('visible'); revealObserver.unobserve(entry.target); }
  });
}, { threshold: 0.15 });
document.querySelectorAll('.reveal').forEach((el) => revealObserver.observe(el));'''),
    'magnet': ('.magnet { transition: transform 0.2s ease-out; }', '''document.querySelectorAll('.magnet').forEach((button) => {
  button.addEventListener('mousemove', (event) => {
    const box = button.getBoundingClientRect();
    button.style.transform = `translate(${(event.clientX - box.left - box.width / 2) * 0.3}px, ${(event.clientY - box.top - box.height / 2) * 0.3}px)`;
  });
  button.addEventListener('mouseleave', () => { button.style.transform = ''; });
});'''),
    'spark': ('''.spark { position: fixed; width: 2px; height: 10px; background: var(--accent); pointer-events: none; transform: rotate(var(--angle)) translateY(-6px); animation: spark 0.5s ease-out forwards; }
@keyframes spark { to { transform: rotate(var(--angle)) translateY(-28px); opacity: 0; } }''', '''document.addEventListener('click', (event) => {
  for (let i = 0; i < 8; i++) {
    const spark = document.createElement('span');
    spark.className = 'spark';
    spark.style.left = event.clientX + 'px';
    spark.style.top = event.clientY + 'px';
    spark.style.setProperty('--angle', i * 45 + 'deg');
    document.body.appendChild(spark);
    setTimeout(() => spark.remove(), 500);
  }
});'''),
    'progress': ('#progress { position: fixed; top: 0; left: 0; height: 3px; width: 0; background: linear-gradient(90deg, var(--accent), var(--accent2)); z-index: 20; }',
                 '''addEventListener('scroll', () => {
  const total = document.documentElement.scrollHeight - innerHeight;
  document.getElementById('progress').style.width = (total > 0 ? scrollY / total * 100 : 0) + '%';
});'''),
    'theme': ('''body.dark { --bg: #0b0b10; --surface: #16161d; --text: #ececf1; --muted: #9a9aa8; --border: #2a2a35; }
#theme-toggle { background: none; border: 1px solid var(--border); color: var(--text); border-radius: 999px; padding: 0.4rem 0.8rem; cursor: pointer; margin-left: 1rem; }''',
              '''const themeButton = document.getElementById('theme-toggle');
function applyTheme(dark) {
  document.body.classList.toggle('dark', dark);
  themeButton.textContent = dark ? '☀️' : '🌙';
}
applyTheme(localStorage.getItem('theme') === 'dark');
themeButton.addEventListener('click', () => {
  const dark = !document.body.classList.contains('dark');
  localStorage.setItem('theme', dark ? 'dark' : 'light');
  applyTheme(dark);
});'''),
}


# ---------------------------------------------------------------- hero layouts: (html, css)
def mockup(kind, site, rng):
    points, name = site['points'], site['name']
    if kind == 'dashboard':
        bars = ''.join(f'<i style="height: {h}%"></i>' for h in rng.sample(range(30, 100, 7), 7))
        k1, k2 = rng.choice(['+24%', '+18%', '+31%', '+12%']), rng.choice(['1,284', '3,920', '642', '12.4k'])
        return (f'''<div class="mockup card">
    <div class="dots"><b></b><b></b><b></b></div>
    <div class="kpis"><div><small>{points[0]}</small><strong>{k1}</strong></div><div><small>{points[1]}</small><strong>{k2}</strong></div></div>
    <div class="bars">{bars}</div>
  </div>''', '''.mockup { padding: 1rem; }
.dots b { display: inline-block; width: 10px; height: 10px; border-radius: 50%; background: var(--border); margin-right: 6px; }
.kpis { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; margin: 1rem 0; }
.kpis div { border: 1px solid var(--border); border-radius: 12px; padding: 0.75rem; }
.kpis small { display: block; color: var(--muted); }
.kpis strong { font-size: 1.5rem; }
.bars { display: flex; align-items: flex-end; gap: 8px; height: 140px; }
.bars i { flex: 1; border-radius: 6px 6px 0 0; background: linear-gradient(var(--accent), var(--accent2)); animation: grow 1s ease-out both; }
@keyframes grow { from { height: 0; } }''')
    if kind == 'phone':
        rows = ''.join(f'<div class="row-item"><span>{p}</span><b>✓</b></div>' for p in points)
        return (f'''<div class="phone">
    <div class="screen"><p class="logo">{site['icon']} {name}</p>{rows}</div>
  </div>''', '''.phone { width: 250px; margin: auto; padding: 12px; border-radius: 36px; background: var(--text); box-shadow: 0 30px 60px -30px var(--accent); animation: float 5s ease-in-out infinite; }
.screen { background: var(--bg); border-radius: 26px; padding: 1.25rem; min-height: 400px; }
.row-item { display: flex; justify-content: space-between; padding: 0.8rem; margin-top: 0.75rem; border-radius: 12px; border: 1px solid var(--border); }
.row-item b { color: var(--accent); }
@keyframes float { 50% { transform: translateY(-12px); } }''')
    if kind == 'code':
        slug = re.sub(r'[^a-z]', '', name.lower())[:12] or 'app'
        unit = site['extra'] if isinstance(site['extra'], str) else 'items'
        method = re.sub(r'[^a-z]', '', unit.lower()) or 'items'
        return (f'''<pre class="code card"><span class="c">// {points[0]}</span>
<span class="k">import</span> {{ {slug} }} <span class="k">from</span> <span class="s">'{slug}'</span>;

<span class="k">const</span> result = <span class="k">await</span> {slug}.{method}.list();
console.log(result.length, <span class="s">'{unit} ready'</span>);</pre>''', '''.code { font-family: ui-monospace, monospace; font-size: 0.9rem; overflow-x: auto; white-space: pre; }
.code .k { color: var(--accent); } .code .s { color: var(--accent2); } .code .c { color: var(--muted); }''')
    tiles = [site['icon']] + rng.sample(['✨', '⭐', '❤️', '🌿', '☀️', '🎉', '📍', '👋'], 3)
    labels = [site['name']] + list(points)
    cells = ''.join(f'<div class="tile"><span>{t}</span><small>{label}</small></div>' for t, label in zip(tiles, labels))
    return (f'<div class="collage">{cells}</div>', '''.collage { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
.tile { aspect-ratio: 1; border-radius: 20px; display: grid; place-items: center; text-align: center; padding: 1rem; background: linear-gradient(135deg, color-mix(in srgb, var(--accent) 30%, var(--surface)), color-mix(in srgb, var(--accent2) 30%, var(--surface))); }
.tile span { font-size: 3rem; } .tile small { display: block; font-weight: 600; }
.tile:nth-child(2) { transform: translateY(1.5rem); } .tile:nth-child(4) { transform: translateY(1.5rem); }''')


def hero(layout, h1, site, rng, first, second, cta, magnet):
    what = first_word_upper(site['kind'])
    low = lambda text: text[0].lower() + text[1:] if text[1:2].islower() else text
    p0, p1, p2 = site['points']
    listed = f"{p0}, {low(p1)}, {low(p2)}" if ' and ' in p1 + p2 else f"{p0}, {low(p1)} and {low(p2)}"
    sub = (f"Hi, I'm {site['name']}. {listed}." if site['group'] == 'personal' else f"{site['name']} is {a_kind(site['kind'])}. {listed}.")
    pill = f'<span class="pill">{rng.choice(["✨", "🚀", "●", "★", site["icon"]])} {what}</span>'
    buttons = f'<div class="actions"><a class="btn{" magnet" if magnet else ""}" href="#{first}">{cta}</a><a class="btn ghost" href="#{second}">{rng.choice(["Learn more", "See how it works", "Take a look", "Explore"])}</a></div>'
    css = '''.hero { padding-top: 6rem; padding-bottom: 5rem; }
.pill { display: inline-block; padding: 0.35rem 0.9rem; border-radius: 999px; border: 1px solid var(--border); color: var(--muted); font-size: 0.85rem; }
.lead { font-size: 1.2rem; max-width: 40rem; }
.actions { display: flex; gap: 0.75rem; flex-wrap: wrap; margin-top: 2rem; }'''
    if layout == 'center':
        css += '\n.hero.center { text-align: center; } .hero.center .lead { margin: auto; } .hero.center .actions { justify-content: center; }'
        return f'<section class="hero center">\n  {pill}\n  {h1}\n  <p class="lead muted">{sub}</p>\n  {buttons}\n</section>', css
    side, side_css = mockup(layout, site, rng)
    css += '\n.hero.split { display: grid; grid-template-columns: 1.1fr 1fr; gap: 3rem; align-items: center; }\n@media (max-width: 800px) { .hero.split { grid-template-columns: 1fr; } }\n' + side_css
    return f'<section class="hero split">\n  <div>\n  {pill}\n  {h1}\n  <p class="lead muted">{sub}</p>\n  {buttons}\n  </div>\n  {side}\n</section>', css


# ---------------------------------------------------------------- sections: (html, css, js)
def cls(effect, reveal):
    return ' '.join(x for x in ('card', effect, 'reveal' if reveal else '') if x)


def feature_items(site, rng, count):
    group = site['group']
    pool = DESCRIPTIONS.get(group, DESCRIPTIONS['other'])
    icons = rng.sample(['⚡', '🎯', '🧩', '🚀', '💡', '🛡️', '📈', '✨', '🔁', '🧭', '🌟', '🪄'], 3)
    items = [(icon, point, text) for icon, point, text in zip(icons, site['points'], rng.sample(pool, 3))]
    more = MORE_FEATURES['software' if group in SOFTWARE else 'other']
    return (items + rng.sample(more, max(0, count - 3)))[:count]


def features(site, rng, effect, reveal):
    title = {'software': ['Everything you need', 'Built for the way you work', f'Why teams pick {site["name"]}'],
             'other': ['What we do', 'Why people love us', f'Why {site["name"]}'], 'personal': ['What I do', 'Skills', 'How I can help']}[
        'software' if site['group'] in SOFTWARE else 'personal' if site['group'] == 'personal' else 'other']
    cards = '\n'.join(f'  <div class="{cls(effect, reveal)}"><span class="icon">{i}</span><h3>{t}</h3><p class="muted">{d}</p></div>' for i, t, d in feature_items(site, rng, 3))
    return f'<section id="features">\n<h2>{rng.choice(title)}</h2>\n<div class="grid">\n{cards}\n</div>\n</section>', '.icon { font-size: 1.8rem; }', ''


def bento(site, rng, effect, reveal):
    items = feature_items(site, rng, 5)
    sizes = ['big', '', '', 'wide', '']
    cards = '\n'.join(f'  <div class="{(cls(effect, reveal) + " " + s).strip()}"><span class="icon">{i}</span><h3>{t}</h3><p class="muted">{d}</p></div>'
                      for s, (i, t, d) in zip(sizes, items))
    css = '''.bento { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }
.bento .big { grid-row: span 2; } .bento .wide { grid-column: span 2; }
.icon { font-size: 1.8rem; }
@media (max-width: 760px) { .bento { grid-template-columns: 1fr; } .bento .big, .bento .wide { grid-row: auto; grid-column: auto; } }'''
    return f'<section id="features">\n<h2>{rng.choice(["Everything in one place", "Features", "Built to do more"])}</h2>\n<div class="bento">\n{cards}\n</div>\n</section>', css, ''


def tabs(site, rng, effect, reveal):
    pool = DESCRIPTIONS.get(site['group'], DESCRIPTIONS['other'])
    benefits = rng.sample(['Set up in minutes', 'No training needed', 'Works with your data', 'Scales as you grow', 'Clear reports', 'Role-based access',
                           'Audit history', 'Automatic backups'], 6)
    buttons = '\n'.join(f'  <button type="button" class="tab{" active" if i == 0 else ""}" data-tab="{i}">{p}</button>' for i, p in enumerate(site['points']))
    panels = '\n'.join(f'''<div class="{cls('', False)} panel" data-panel="{i}"{" hidden" if i else ""}>
  <h3>{p}</h3>
  <p class="muted">{pool[(i * 2) % len(pool)]}</p>
  <ul><li>{benefits[i * 2]}</li><li>{benefits[i * 2 + 1]}</li></ul>
</div>''' for i, p in enumerate(site['points']))
    css = '''.tabs { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 1rem; }
.tab { padding: 0.6rem 1.1rem; border-radius: 999px; border: 1px solid var(--border); background: none; color: var(--muted); cursor: pointer; }
.tab.active { background: var(--accent); color: var(--on-accent); border-color: var(--accent); }'''
    js = '''document.querySelectorAll('.tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t === tab));
    document.querySelectorAll('.panel').forEach((panel) => { panel.hidden = panel.dataset.panel !== tab.dataset.tab; });
  });
});'''
    title = rng.choice([f'One platform for {site["extra"] if isinstance(site["extra"], str) else "everything"}', f'What {site["name"]} does', 'Explore the platform'])
    return f'<section id="platform">\n<h2>{title}</h2>\n<div class="tabs">\n{buttons}\n</div>\n{panels}\n</section>', css, js


def marquee(names, label, section_id):
    spans = ''.join(f'<span>{n}</span>' for n in names)
    css = '''.marquee-label { text-align: center; color: var(--muted); }
.marquee { overflow: hidden; mask-image: linear-gradient(90deg, transparent, #000 15%, #000 85%, transparent); }
.track { display: flex; gap: 3rem; width: max-content; animation: scroll 25s linear infinite; }
.track span { font-weight: 700; font-size: 1.25rem; color: var(--muted); white-space: nowrap; }
@keyframes scroll { to { transform: translateX(-50%); } }'''
    return f'<section id="{section_id}" class="logos">\n  <p class="marquee-label">{label}</p>\n  <div class="marquee"><div class="track">{spans}{spans}</div></div>\n</section>', css, ''


def logos(site, rng, effect, reveal):
    who = {'saas': 'teams', 'ai': 'creators', 'agency': 'brands'}.get(site['group'], 'people')
    return marquee(rng.sample(LOGOS, 7), rng.choice([f'Trusted by {who} at', f'Loved by {who} at', 'Used every day at']), 'logos')


def press(site, rng, effect, reveal):
    return marquee(rng.sample(PRESS, 6), 'As seen in', 'press')


COUNTER_JS = '''const counterObserver = new IntersectionObserver((entries) => {
  entries.forEach((entry) => {
    if (!entry.isIntersecting) return;
    const el = entry.target;
    const target = Number(el.dataset.count);
    const start = performance.now();
    function tick(now) {
      const progress = Math.min((now - start) / 1500, 1);
      el.textContent = Math.round(target * (1 - Math.pow(1 - progress, 3))).toLocaleString() + (el.dataset.suffix || '');
      if (progress < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
    counterObserver.unobserve(el);
  });
}, { threshold: 0.5 });
document.querySelectorAll('[data-count]').forEach((el) => counterObserver.observe(el));'''


def stats(site, rng, effect, reveal):
    group, name = site['group'], site['name']
    if group == 'nonprofit':
        cells = [(rng.choice([1200, 3400, 8600, 15000]), '+', rng.choice(['people helped', 'families helped', 'meals shared'])),
                 (rng.choice([120, 250, 480]), '', 'volunteers'), (rng.choice([8, 12, 20]), '', 'years in our town')]
    elif group in SOFTWARE or group == 'education':
        cells = [(rng.choice([12000, 25000, 60000, 150000]), '+', 'teams use ' + name if group == 'saas' else 'people use ' + name),
                 (rng.choice([98, 99]), '%', 'say they would recommend it'), (rng.choice([40, 60, 120]), '+', 'countries')]
    else:
        cells = [(rng.choice([800, 2500, 5000, 12000]), '+', 'happy customers'), (rng.choice([96, 98, 99]), '%', 'five-star reviews'),
                 (rng.choice([5, 8, 12, 15, 20]), '', 'years in business')]
    items = '\n'.join(f'  <div class="stat{" reveal" if reveal else ""}"><strong data-count="{v}" data-suffix="{s}">0</strong><span class="muted">{label}</span></div>' for v, s, label in cells)
    css = '''.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; text-align: center; }
.stat strong { display: block; font-size: clamp(2rem, 5vw, 3rem); color: var(--accent); }'''
    return f'<section id="stats" class="stats">\n{items}\n</section>', css, COUNTER_JS


def steps(site, rng, effect, reveal):
    name, unit = site['name'], site['extra'] if isinstance(site['extra'], str) else None
    if site['group'] in SOFTWARE:
        lines = [('Sign up', f'Create your free {name} account in a minute.'), ('Set it up', f'Add your first {unit or "project"} or import what you have.'),
                 ('Grow', 'Invite your team and let it run.')]
    elif site['group'] == 'nonprofit':
        lines = [('Find a way to help', 'Volunteer, donate or spread the word.'), ('Join us', 'Pick a time that works for you.'), ('See the difference', 'We share what your help made possible.')]
    else:
        lines = [('Get in touch', 'Call, message or book online.'), ('We plan it', 'A clear plan and an honest price, before we start.'),
                 ('Enjoy', f'{name} takes care of the rest.')]
    items = '\n'.join(f'  <li class="{cls(effect, reveal)}"><b>{i + 1}</b><h3>{t}</h3><p class="muted">{d}</p></li>' for i, (t, d) in enumerate(lines))
    css = '''.steps { list-style: none; padding: 0; display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; }
.steps b { display: grid; place-items: center; width: 2.2rem; height: 2.2rem; border-radius: 50%; background: var(--accent); color: var(--on-accent); }'''
    return f'<section id="how">\n<h2>How it works</h2>\n<ol class="steps">\n{items}\n</ol>\n</section>', css, ''


def pricing(site, rng, effect, reveal):
    group, points = site['group'], site['points']
    unit = site['extra'] if isinstance(site['extra'], str) else 'projects'
    if group == 'app':
        tiers = [('Free', 0, [points[0], 'The basics, forever']), ('Premium', rng.choice([5, 7]), [points[0], points[1], points[2], 'No ads']),
                 ('Family', rng.choice([10, 12]), ['Everything in Premium', 'Up to 6 people'])]
    elif group == 'education':
        tiers = [('Starter', rng.choice([19, 29]), [points[0], 'Self-paced lessons']), ('Pro', rng.choice([49, 59]), [points[0], points[1], 'Live sessions']),
                 ('Team', rng.choice([99, 129]), ['Everything in Pro', points[2], 'Progress reports'])]
    else:
        pro, business = rng.choice([(9, 29), (12, 39), (15, 49), (19, 59), (29, 99)])
        tiers = [('Free', 0, [f'Up to {rng.choice([3, 5, 10])} {unit}', points[0], 'Email support']), ('Pro', pro, [f'Unlimited {unit}', points[1], 'Priority support']),
                 ('Business', business, ['Everything in Pro', points[2], 'Single sign-on'])]
    cards = []
    for i, (tier, price, items) in enumerate(tiers):
        rows = ''.join(f'<li>{x}</li>' for x in items)
        cards.append(f'''  <div class="{cls(effect if i == 1 else '', reveal)} plan{" featured" if i == 1 else ""}">
    <h3>{tier}</h3>
    <p class="price"><span class="amount" data-month="{price}" data-year="{round(price * 0.8)}">${price}</span><small>/mo</small></p>
    <ul>{rows}</ul>
    <a class="btn{"" if i == 1 else " ghost"}" href="#">{"Start free" if price == 0 else "Choose " + tier}</a>
  </div>''')
    css = '''.billing { display: flex; align-items: center; gap: 0.75rem; }
.switch { width: 48px; height: 26px; border-radius: 99px; border: 0; background: var(--border); position: relative; cursor: pointer; }
.switch::after { content: ''; position: absolute; top: 3px; left: 3px; width: 20px; height: 20px; border-radius: 50%; background: #fff; transition: 0.2s; }
.switch.on { background: var(--accent); } .switch.on::after { transform: translateX(22px); }
.price { font-size: 2.4rem; font-weight: 700; } .price small { font-size: 1rem; color: var(--muted); }
.featured { outline: 2px solid var(--accent); }'''
    js = '''const billingToggle = document.getElementById('billing-toggle');
billingToggle.addEventListener('click', () => {
  const yearly = billingToggle.classList.toggle('on');
  document.querySelectorAll('.amount').forEach((el) => { el.textContent = '$' + (yearly ? el.dataset.year : el.dataset.month); });
});'''
    cards = '\n'.join(cards)
    return (f'''<section id="pricing">
<h2>{rng.choice(["Simple pricing", "Pricing", "Plans for every team"])}</h2>
<div class="billing"><span>Monthly</span><button id="billing-toggle" class="switch" type="button" aria-label="Switch to yearly billing"></button><span>Yearly, save 20%</span></div>
<div class="grid">
{cards}
</div>
</section>''', css, js)


def plan_cards(title, section_id, rows, effect, reveal, button):
    cards = '\n'.join(f'  <div class="{cls(effect, reveal)}"><h3>{name}</h3><p class="price">{price}<small>{period}</small></p><p class="muted">{note}</p><a class="btn ghost" href="#">{button}</a></div>'
                      for name, price, period, note in rows)
    css = '.price { font-size: 2rem; font-weight: 700; margin: 0.5rem 0; } .price small { font-size: 1rem; color: var(--muted); }'
    return f'<section id="{section_id}">\n<h2>{title}</h2>\n<div class="grid">\n{cards}\n</div>\n</section>', css, ''


def tickets(site, rng, effect, reveal):
    general = rng.choice([15, 25, 35, 49, 99])
    rows = [('General', f'${general}', '', site['points'][0]), ('VIP', f'${general * 2 + 20}', '', f'Everything in General, plus {site["points"][1].lower()}'),
            ('Student', f'${max(5, general // 2)}', '', 'Bring your student ID')]
    return plan_cards('Tickets', 'tickets', rows, effect, reveal, 'Buy ticket')


def rooms(site, rng, effect, reveal):
    kind = site['kind']
    if 'hostel' in kind:
        names, base = ['Dorm bed', 'Private room', 'Group room'], rng.choice([25, 35])
    elif 'camp' in kind:
        names, base = ['Tent site', 'RV site', 'Cabin'], rng.choice([20, 30])
    elif any(w in kind for w in ('hotel', 'breakfast', 'rental', 'lodge', 'inn', 'resort')):
        names, base = ['Standard room', 'Deluxe room', 'Suite'], rng.choice([90, 120, 150])
    else:
        names, base = [site['points'][0], site['points'][1], 'Private trip'], rng.choice([40, 75, 120])
    per = '/night' if names[0] != site['points'][0] else '/person'
    notes = rng.sample(['Free Wi-Fi', 'Free cancellation', 'Breakfast included', 'Great views', site['points'][2]], 3)
    rows = [(n, f'${base * f}', per, note) for n, f, note in zip(names, (1, 2, 3), notes)]
    return plan_cards('Rooms and prices' if per == '/night' else 'Trips and prices', 'rooms', rows, effect, reveal, 'Book now')


def price_list(site, rng, effect, reveal, section_id='prices', title='Prices', items=None, prefix='from '):
    items = items or site['points']
    rows = '\n'.join(f'    <li><span>{item}</span><b>{prefix}${rng.choice([25, 40, 60, 75, 90, 120, 150])}</b></li>' for item in items)
    css = '''.price-list { list-style: none; padding: 0; margin: 0; }
.price-list li { display: flex; justify-content: space-between; gap: 1rem; padding: 0.9rem 0; border-bottom: 1px dashed var(--border); }'''
    return f'<section id="{section_id}">\n<h2>{title}</h2>\n<div class="{cls("", reveal)}">\n  <ul class="price-list">\n{rows}\n  </ul>\n</div>\n</section>', css, ''


def menu(site, rng, effect, reveal):
    prices = [rng.choice([4.5, 6, 7.5, 9, 11, 12.5, 14, 16, 18]) for _ in site['extra']]
    tag = '<span class="tag">Popular</span>'
    cards = '\n'.join(f'  <div class="{cls(effect, reveal)} dish"><h3>{item}</h3>{tag if i == 0 else ""}<b>${p:.2f}</b></div>'
                      for i, (item, p) in enumerate(zip(site['extra'], prices)))
    css = '''.dish { display: flex; justify-content: space-between; align-items: center; gap: 0.75rem; flex-wrap: wrap; }
.dish h3 { margin: 0; font-size: 1.1rem; } .dish b { color: var(--accent); }
.tag { font-size: 0.75rem; padding: 0.15rem 0.6rem; border-radius: 999px; background: var(--accent2); color: var(--bg); }'''
    return f'<section id="menu">\n<h2>Menu</h2>\n<div class="grid">\n{cards}\n</div>\n</section>', css, ''


def hours(site, rng, effect, reveal):
    days = ([('Monday to Thursday', '11am to 10pm'), ('Friday and Saturday', '11am to midnight'), ('Sunday', 'noon to 9pm')] if site['group'] == 'food'
            else [('Monday to Friday', '8am to 6pm'), ('Saturday', '9am to 2pm'), ('Sunday', 'closed')])
    rows = '\n'.join(f'    <li><span>{d}</span><b>{h}</b></li>' for d, h in days)
    css = '''.price-list { list-style: none; padding: 0; margin: 0; }
.price-list li { display: flex; justify-content: space-between; gap: 1rem; padding: 0.9rem 0; border-bottom: 1px dashed var(--border); }'''
    return f'<section id="hours">\n<h2>Opening hours</h2>\n<div class="{cls("", reveal)}">\n  <ul class="price-list">\n{rows}\n  </ul>\n</div>\n</section>', css, ''


def products(site, rng, effect, reveal):
    priced = [(item, rng.choice([12, 18, 24, 29, 35, 45, 60, 89])) for item in site['extra']]
    cards = '\n'.join(f'''  <div class="{cls(effect, reveal)} product">
    <div class="thumb">{site['icon']}</div>
    <h3>{n}</h3>
    <p><b>${p}</b></p>
    <button type="button" class="btn add-item">Add to cart</button>
  </div>''' for n, p in priced)
    css = '''.thumb { aspect-ratio: 4 / 3; border-radius: 14px; display: grid; place-items: center; font-size: 3rem; background: linear-gradient(135deg, color-mix(in srgb, var(--accent) 25%, var(--surface)), color-mix(in srgb, var(--accent2) 25%, var(--surface))); }
.cart { margin-left: 1.5rem; }'''
    js = '''let cartCount = 0;
document.querySelectorAll('.add-item').forEach((button) => {
  button.addEventListener('click', () => {
    cartCount++;
    document.getElementById('cart-count').textContent = cartCount;
    button.textContent = 'Added ✓';
    setTimeout(() => { button.textContent = 'Add to cart'; }, 1200);
  });
});'''
    return f'<section id="shop">\n<h2>{rng.choice(["Shop the collection", "Bestsellers", "New arrivals"])}</h2>\n<div class="grid">\n{cards}\n</div>\n</section>', css, js


def projects(site, rng, effect, reveal):
    tags = rng.choice([['Web', 'Mobile', 'Brand'], ['Design', 'Code'], ['Client', 'Personal']]) if site['group'] == 'personal' else ['Brand', 'Web', 'Campaign']
    items = site['extra'] if isinstance(site['extra'], list) else [f'{p} for {rng.choice(LOGOS)}' for p in site['points']]
    chips = ''.join(f'<button type="button" class="chip{" active" if t == "all" else ""}" data-filter="{t}">{t.title() if t == "all" else t}</button>' for t in ['all'] + tags)
    cards = '\n'.join(f'  <div class="{cls(effect, reveal)} project" data-tag="{tags[i % len(tags)]}"><div class="thumb"></div><h3>{item}</h3><p class="muted">{tags[i % len(tags)]}</p></div>'
                      for i, item in enumerate(items))
    css = '''.chips { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 1.25rem; }
.chip { padding: 0.45rem 1rem; border-radius: 999px; border: 1px solid var(--border); background: none; color: var(--muted); cursor: pointer; }
.chip.active { background: var(--text); color: var(--bg); }
.project .thumb { aspect-ratio: 16 / 10; border-radius: 12px; background: linear-gradient(135deg, var(--accent), var(--accent2)); }'''
    js = '''document.querySelectorAll('.chip').forEach((chip) => {
  chip.addEventListener('click', () => {
    document.querySelectorAll('.chip').forEach((c) => c.classList.toggle('active', c === chip));
    document.querySelectorAll('.project').forEach((p) => { p.hidden = chip.dataset.filter !== 'all' && p.dataset.tag !== chip.dataset.filter; });
  });
});'''
    return f'<section id="work">\n<h2>{rng.choice(["Selected work", "Projects", "Recent work"])}</h2>\n<div class="chips">{chips}</div>\n<div class="grid">\n{cards}\n</div>\n</section>', css, js


def posts(site, rng, effect, reveal):
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    m = rng.randrange(12)
    cards = '\n'.join(f'  <article class="{cls(effect, reveal)}"><p class="muted">{months[(m - i) % 12]} {rng.randint(1, 28)} · {rng.randint(3, 12)} min</p><h3>{t}</h3><a href="#">Read more →</a></article>'
                      for i, t in enumerate(site['extra']))
    return f'<section id="posts">\n<h2>{rng.choice(["Latest", "Fresh from the blog", "New this week"])}</h2>\n<div class="grid">\n{cards}\n</div>\n</section>', '', ''


def quotes(site, rng, effect, reveal):
    picked = quote_pool(site, rng, 3)
    cards = '\n'.join(f'  <blockquote class="{cls(effect, reveal)}"><p>“{q}”</p><cite class="muted">{p}, {r}</cite></blockquote>' for q, p, r in picked)
    return f'<section id="reviews">\n<h2>{rng.choice(["What people say", "Loved by our customers", "Kind words"])}</h2>\n<div class="grid">\n{cards}\n</div>\n</section>', 'blockquote { margin: 0; } cite { display: block; margin-top: 0.75rem; font-style: normal; }', ''


def quote_pool(site, rng, count):
    group, name, points = site['group'], site['name'], site['points']
    pool = ([f'{points[0]} saved us hours in the first week.', f'We tried three other tools. {name} is the one that stuck.', 'Setup took ten minutes and the whole team loved it.',
             f'I cannot imagine working without {name} now.'] if group in ('saas', 'ai') else
            [f'{name} is the first app I open every morning.', 'Simple, pretty, and it just works.', f'{points[0]} keeps me on track.'] if group == 'app' else
            [f'{name} made everything so easy. Highly recommend!', f'The {points[0].lower() if points[0][1:2].islower() else points[0]} was exactly what we needed.',
             'Friendly, fast and fair. We will be back.', 'Five stars, without a doubt.'])
    chosen = rng.sample(pool, min(count, len(pool)))
    return [(q, p, rng.choice(ROLES[group])) for q, p in zip(chosen, rng.sample(NAMES, len(chosen)))]


def slider(site, rng, effect, reveal):
    picked = quote_pool(site, rng, 3)
    slides = '\n'.join(f'  <blockquote class="slide"{" hidden" if i else ""}><p>“{q}”</p><cite class="muted">{p}, {r}</cite></blockquote>' for i, (q, p, r) in enumerate(picked))
    css = '''.slider { text-align: center; max-width: 42rem; margin: auto; }
.slide p { font-size: 1.4rem; } .slide { margin: 0; animation: fade 0.5s; } cite { font-style: normal; }
.slider-buttons { display: flex; justify-content: center; gap: 0.5rem; margin-top: 1rem; }
@keyframes fade { from { opacity: 0; } }'''
    js = '''const slides = document.querySelectorAll('.slide');
let slideIndex = 0;
function showSlide(n) {
  slideIndex = (n + slides.length) % slides.length;
  slides.forEach((slide, i) => { slide.hidden = i !== slideIndex; });
}
document.getElementById('prev-slide').addEventListener('click', () => showSlide(slideIndex - 1));
document.getElementById('next-slide').addEventListener('click', () => showSlide(slideIndex + 1));
setInterval(() => showSlide(slideIndex + 1), 6000);'''
    return (f'''<section id="reviews">
<h2>{rng.choice(["What people say", "Loved by our customers"])}</h2>
<div class="{cls(effect, reveal)} slider">
{slides}
  <div class="slider-buttons"><button id="prev-slide" type="button" class="btn ghost" aria-label="Previous">←</button><button id="next-slide" type="button" class="btn ghost" aria-label="Next">→</button></div>
</div>
</section>''', css, js)


def faq(site, rng, effect, reveal):
    pairs = FAQS.get(site['group'], FAQS['other'])
    pairs = rng.sample(pairs, min(3, len(pairs)))
    items = '\n'.join(f'  <details class="{cls("", reveal)}"><summary>{q}</summary><p class="muted">{a}</p></details>' for q, a in pairs)
    css = '''details { margin-bottom: 0.75rem; }
summary { cursor: pointer; font-weight: 600; list-style: none; display: flex; justify-content: space-between; }
summary::after { content: '+'; transition: transform 0.2s; } details[open] summary::after { transform: rotate(45deg); }'''
    return f'<section id="faq">\n<h2>{rng.choice(["Questions", "FAQ", "Good to know"])}</h2>\n{items}\n</section>', css, ''


def signup(site, rng, effect, reveal):
    group = site['group']
    title, button = {'saas': ('Start your free trial', 'Get started'), 'ai': ('Try it free today', 'Get started'), 'app': ('Get early access', 'Join'),
                     'blog': ('New posts in your inbox', 'Subscribe'), 'media': ('Never miss a new one', 'Subscribe'), 'event': ('Get updates', 'Notify me')}.get(group, ('Join our newsletter', 'Sign up'))
    css = '''.cta { text-align: center; padding: 3.5rem 2rem; border-radius: 28px; background: linear-gradient(135deg, var(--accent), var(--accent2)); color: var(--on-accent); }
.cta form { display: flex; gap: 0.5rem; justify-content: center; flex-wrap: wrap; margin-top: 1.25rem; }
.cta input { padding: 0.8rem 1rem; border-radius: 999px; border: 0; min-width: 16rem; }
.cta .btn { background: var(--text); color: var(--bg); }'''
    js = f'''document.getElementById('signup-form').addEventListener('submit', (event) => {{
  event.preventDefault();
  const email = document.getElementById('signup-email').value.trim();
  const note = document.getElementById('signup-note');
  if (!/^[^\\s@]+@[^\\s@]+\\.[^\\s@]+$/.test(email)) {{ note.textContent = 'Please enter a valid email address.'; return; }}
  note.textContent = {js_string("Thanks! Check your inbox for a message from " + site['name'] + ".")};
  event.target.reset();
}});'''
    return (f'''<section id="signup">
<div class="cta{" reveal" if reveal else ""}">
  <h2>{title}</h2>
  <p>{site['slogan']}.</p>
  <form id="signup-form" novalidate><input id="signup-email" type="email" placeholder="you@example.com" aria-label="Email address"><button class="btn" type="submit">{button}</button></form>
  <p id="signup-note"></p>
</div>
</section>''', css, js)


def countdown(site, rng, effect, reveal):
    date = f'2027-{rng.randint(3, 11):02d}-{rng.randint(1, 28):02d}T09:00:00'
    cells = ''.join(f'<div class="{cls("", False)}"><strong id="cd-{u}">0</strong><small>{u}</small></div>' for u in ('days', 'hours', 'minutes', 'seconds'))
    css = '''.countdown { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; text-align: center; }
.countdown strong { display: block; font-size: clamp(1.8rem, 5vw, 3rem); color: var(--accent); }'''
    js = f'''const eventDate = new Date('{date}');
function updateCountdown() {{
  const left = Math.max(0, eventDate - Date.now());
  document.getElementById('cd-days').textContent = Math.floor(left / 86400000);
  document.getElementById('cd-hours').textContent = Math.floor(left / 3600000) % 24;
  document.getElementById('cd-minutes').textContent = Math.floor(left / 60000) % 60;
  document.getElementById('cd-seconds').textContent = Math.floor(left / 1000) % 60;
}}
updateCountdown();
setInterval(updateCountdown, 1000);'''
    return f'<section id="countdown">\n<h2>{rng.choice(["Starts in", "The countdown is on", "See you in"])}</h2>\n<div class="countdown">{cells}</div>\n</section>', css, js


def schedule(site, rng, effect, reveal):
    rows = '\n'.join(f'  <li class="{cls("", reveal)}"><b>{x.split(" ", 1)[0]}</b> {x.split(" ", 1)[1] if " " in x else ""}</li>' for x in site['extra'])
    css = '''.timeline { list-style: none; padding: 0; border-left: 2px solid var(--accent); }
.timeline li { margin: 0 0 1rem 1.25rem; position: relative; }
.timeline li::before { content: ''; position: absolute; left: -1.95rem; top: 1.6rem; width: 12px; height: 12px; border-radius: 50%; background: var(--accent); }
.timeline b { color: var(--accent); margin-right: 0.5rem; }'''
    return f'<section id="schedule">\n<h2>Schedule</h2>\n<ol class="timeline">\n{rows}\n</ol>\n</section>', css, ''


def donate(site, rng, effect, reveal):
    amounts = rng.choice([(10, 25, 50, 100), (5, 20, 50, 100), (15, 30, 60, 120)])
    goal, raised = rng.choice([(10000, 6400), (25000, 17800), (50000, 31000)])
    buttons = ''.join(f'<button type="button" class="chip amount-btn{" active" if a == amounts[1] else ""}" data-amount="{a}">${a}</button>' for a in amounts)
    css = '''.chips { display: flex; gap: 0.5rem; flex-wrap: wrap; margin: 1rem 0; }
.chip { padding: 0.5rem 1.1rem; border-radius: 999px; border: 1px solid var(--border); background: none; color: var(--text); cursor: pointer; }
.chip.active { background: var(--accent); color: var(--on-accent); border-color: var(--accent); }
.bar { height: 12px; border-radius: 999px; background: var(--border); overflow: hidden; }
.bar i { display: block; height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); animation: fill 1.5s ease-out both; }
@keyframes fill { from { width: 0; } }'''
    js = f'''let amount = {amounts[1]};
document.querySelectorAll('.amount-btn').forEach((button) => {{
  button.addEventListener('click', () => {{
    amount = Number(button.dataset.amount);
    document.querySelectorAll('.amount-btn').forEach((b) => b.classList.toggle('active', b === button));
    document.getElementById('donate-button').textContent = 'Give $' + amount;
  }});
}});
document.getElementById('donate-button').addEventListener('click', () => {{
  document.getElementById('donate-note').textContent = 'Thank you! Your $' + amount + ' gift helps ' + {js_string(site['name'])} + '.';
}});'''
    return (f'''<section id="donate">
<div class="{cls(effect, reveal)}">
  <h2>Help {site['name']}</h2>
  <p class="muted">${raised:,} raised of our ${goal:,} goal this year.</p>
  <div class="bar"><i style="width: {round(raised / goal * 100)}%"></i></div>
  <div class="chips">{buttons}</div>
  <button id="donate-button" type="button" class="btn">Give ${amounts[1]}</button>
  <p id="donate-note"></p>
</div>
</section>''', css, js)


def contact_section(site, rng, effect, reveal):
    _, html, css, js = contact((site['name'], site['kind'], site['slogan'], site['points'], None, site['icon']), rng)
    html = html.replace('<section id="contact" class="card">', f'<section id="contact">\n<div class="{cls("", reveal)}">').replace('</section>', '</div>\n</section>')
    if site['group'] == 'personal':
        html = html.replace('Contact us', 'Say hello').replace('We will get back to you soon.', 'I will get back to you soon.')
    css += '\n#contact-form input, #contact-form textarea { border: 1px solid var(--border); background: transparent; color: var(--text); border-radius: 10px; }'
    return html, css, js


BUILDERS = {'logos': logos, 'press': press, 'bento': bento, 'features': features, 'tabs': tabs, 'steps': steps, 'stats': stats, 'pricing': pricing,
            'quotes': quotes, 'slider': slider, 'faq': faq, 'signup': signup, 'menu': menu, 'hours': hours, 'products': products, 'projects': projects,
            'countdown': countdown, 'schedule': schedule, 'tickets': tickets, 'donate': donate, 'posts': posts, 'prices': price_list, 'rooms': rooms,
            'contact': contact_section}
# Asking for an effect brings the section that shows it.
EFFECT_SECTION = {'marquee': 'logos', 'counters': 'stats', 'toggle': 'pricing', 'tabs': 'tabs', 'slider': 'slider', 'countdown': 'countdown',
                  'filter': 'projects', 'bento': 'bento'}


def design(site, rng):
    """Pick one design: style, hero, headline, cards, background and extras."""
    style = rng.choice(STYLES)
    group = site['group']
    layouts = (['center', 'dashboard', 'center', 'code'] if group in ('saas', 'ai') else ['center', 'phone'] if group == 'app'
               else ['center', 'collage'])
    return {'style': style, 'layout': rng.choice(layouts),
            'headline': rng.choice(['gradient', 'shiny', 'blur', 'typewriter', 'decrypt', 'rise', 'rotate', 'plain', 'gradient', 'blur']),
            'card': rng.choice(list(CARD_EFFECTS)), 'canvas': rng.choice(['particles', 'constellation', 'snow'] + [None] * 5),
            'extras': [x for x in ('reveal', 'magnet', 'spark', 'progress') if rng.random() < {'reveal': 0.6, 'magnet': 0.2, 'spark': 0.1, 'progress': 0.2}[x]]}


def section_id(html):
    found = re.search(r'<section id="([^"]+)"', html)
    return found.group(1) if found else None


def render(site, d, sections, rng):
    style_id, words, dark, (bg, surface, text, muted, accent, accent2, border, on), (font, head), card, backdrop = d['style']
    card_css = LIGHT_GLASS if card == 'glass' and not dark else CARDS[card]
    reveal = 'reveal' in d['extras']
    css = [BASE.format(bg=bg, surface=surface, text=text, muted=muted, accent=accent, accent2=accent2, border=border, on=on, font=font, card=card_css,
                    head='' if head == font else f'\nh1, h2, h3 {{ font-family: {head}; }}')]
    js = []
    if BACKDROPS[backdrop][1]:
        css.append(BACKDROPS[backdrop][1])
    first_id = {'pricing': 'pricing', 'signup': 'signup', 'products': 'shop', 'menu': 'menu', 'tickets': 'tickets', 'donate': 'donate', 'projects': 'work',
                'posts': 'posts', 'rooms': 'rooms', 'contact': 'contact', 'prices': 'prices'}
    cta_key = next((s for s in ('signup', 'pricing', 'products', 'menu', 'tickets', 'donate', 'projects', 'posts', 'rooms', 'contact', 'prices') if s in sections), None)
    cta = {'saas': 'Start free', 'ai': 'Try it free', 'app': 'Get the app', 'food': 'See the menu', 'retail': 'Shop now', 'event': 'Get tickets', 'nonprofit': 'Donate',
           'personal': 'See my work', 'blog': 'Start reading', 'media': 'Start here', 'travel': 'Book a stay'}.get(site['group'], rng.choice(['Get started', 'Book now', 'Get a quote']))
    built = [(key, *BUILDERS[key](site, rng, d['card'], reveal)) for key in sections]
    second = next((section_id(h) for k, h, _, _ in built if k not in ('logos', 'press', 'stats', 'countdown')), 'features')
    first = first_id.get(cta_key, second)
    h1, h1_css, h1_js = headline(d['headline'], site, rng)
    hero_html, hero_css = hero(d['layout'], h1, site, rng, first, second, cta, 'magnet' in d['extras'])
    css += [hero_css] + ([h1_css] if h1_css else [])
    js += [h1_js] if h1_js else []
    for _, _, part_css, part_js in built:
        for chunk in part_css.split('\n'):
            if chunk and chunk not in '\n'.join(css):
                css.append(chunk)
        if part_js and part_js not in js:
            js.append(part_js)
    card_css_fx, card_js = CARD_EFFECTS[d['card']]
    if re.search(r'class="[^"]*\b' + d['card'] + r'\b', ''.join(h for _, h, _, _ in built)):
        css.append(card_css_fx)
        js += [card_js] if card_js else []
    for extra in d['extras']:
        css.append(EXTRAS[extra][0])
        js.append(EXTRAS[extra][1])
    canvas = ''
    if d['canvas']:
        css.append(CANVAS_CSS)
        js.append(canvas_js(d['canvas'], accent if dark else accent2))
        canvas = '<canvas id="bg-canvas"></canvas>\n'
    nav = ''.join(f'<a href="#{section_id(h)}">{NAV[k]}</a>' for k, h, _, _ in built if k in NAV and section_id(h))
    nav = ''.join(re.findall(r'<a href="#[^"]+">[^<]+</a>', nav)[:4])
    cart = '<a class="cart" href="#shop">🛒 <span id="cart-count">0</span></a>' if 'products' in sections else ''
    theme = '<button id="theme-toggle" type="button" aria-label="Toggle dark mode">🌙</button>' if 'theme' in d['extras'] else ''
    progress = '<div id="progress"></div>\n' if 'progress' in d['extras'] else ''
    js.append("document.getElementById('year').textContent = new Date().getFullYear();")
    body = '\n'.join(h for _, h, _, _ in built)
    what = first_word_upper(site['kind'])
    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{site['name']} — {what}</title>
<style>
{chr(10).join(css)}
</style>
</head>
<body>
{progress}{canvas}<header>
  <a class="logo" href="#">{site['icon']} {site['name']}</a>
  <nav>{nav}{cart}{theme}</nav>
</header>
{hero_html}
{body}
<footer>&copy; <span id="year"></span> {site['name']} · {what}</footer>
<script>
{(chr(10) + chr(10)).join(js)}
</script>
</body>
</html>'''


def describe(site, d, sections):
    style_id, words, dark, *_, card, backdrop = d['style']
    shade = '' if 'dark' in words[0] or 'black' in words[0] else 'dark, ' if dark else 'light, '
    looks = [f"a {shade}{words[0]} style"]
    if BACKDROPS[backdrop][0]:
        looks.append(BACKDROPS[backdrop][0])
    looks += [EFFECT_LABELS[x] for x in (d['headline'], d['card'], d['canvas']) if x and EFFECT_LABELS.get(x)]
    looks += [EFFECT_LABELS[x] for x in d['extras']]
    hero_text = {'dashboard': 'a product dashboard mockup in the hero', 'phone': 'a phone mockup in the hero', 'code': 'a code window in the hero',
                 'collage': 'a tile collage in the hero', 'center': ''}[d['layout']]
    if hero_text:
        looks.insert(1, hero_text)
    parts = [SECTION_LABELS[s] for s in sections]
    joined = lambda xs: xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]
    return f"Design: {joined(looks)}. Sections: {joined(parts)}. Everything is in one HTML file with no libraries, and the colors are CSS variables in :root."


def pick_sections(site, rng, wanted):
    must, optional = PLAN[site['group']]
    choose = lambda slot: rng.choice(slot.split('|'))
    sections = [choose(s) for s in must] + [choose(s) for s in rng.sample(optional, min(len(optional), rng.choice([1, 1, 2, 2, 3])))]
    for w in wanted:
        if w == 'tabs' and site['group'] not in SOFTWARE:
            continue
        alternatives = {'slider': 'quotes', 'quotes': 'slider', 'bento': 'features', 'features': 'bento'}
        if alternatives.get(w) in sections:
            sections.remove(alternatives[w])
        if w not in sections:
            sections.append(w)
    sections = [s for s in dict.fromkeys(sections) if not (s in ('menu', 'products', 'posts', 'schedule') and not isinstance(site['extra'], list))]
    spare = [choose(s) for s in optional if not set(s.split('|')) & set(sections)]
    while len(sections) < 2 and spare:  # a landing page has a hero and at least two sections
        sections.append(spare.pop(rng.randrange(len(spare))))
    return sorted(sections, key=ORDER.index)


def joined_words(xs):
    return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]


def example(site, rng, split):
    group, kind = site['group'], site['kind']
    d = design(site, rng)
    style_word = rng.choice(d['style'][1])
    asked_effects, asked_sections = [], []
    roll = rng.random()
    plain = roll < 0.6 or split == 'validation'
    generic = fitting_generic(site)
    asked = (rng.choice(generic) if generic and rng.random() < 0.5 else kind) if plain else kind
    if split == 'validation':
        prompt = rng.choice(HELD_ASKS).format(kind=asked, a=article(asked))
    elif plain:
        template = rng.choice(MODERN_ASKS if rng.random() < 0.6 else PLAIN_ASKS)
        prompt = template.format(kind=asked, a=article(asked), style=style_word)
    elif group == 'personal':
        prompt = rng.choice(PERSONAL_NAMED).format(kind=kind, a=article(kind), name=site['name'])
    else:
        prompt = rng.choice(MODERN_NAMED + NAMED_ASKS).format(kind=kind, a=article(kind), name=site['name'], style=style_word)
    if split == 'train' and rng.random() < 0.35:  # ask for effects or sections by name
        options = [e for e in EFFECT_ASKS if not (e == 'tabs' and group not in SOFTWARE) and not (e == 'filter' and group not in ('personal', 'agency'))
                   and not (e == 'toggle' and group not in SOFTWARE + ('education',)) and not (e == 'countdown' and group != 'event')
                   and not (e == 'theme' and d['style'][2])]
        asked_effects = rng.sample(options, rng.choice([1, 1, 2]))
        section_pool = [s for s in SECTION_ASKS if s in PLAN[group][0] + [x for slot in PLAN[group][1] for x in slot.split('|')]]
        if section_pool and rng.random() < 0.5:
            asked_sections = rng.sample(section_pool, 1)
        words = [rng.choice(EFFECT_ASKS[e]) for e in asked_effects] + [rng.choice(SECTION_ASKS[s]) for s in asked_sections]
        prompt = prompt.rstrip('.?') + rng.choice(WITH).format(sections=joined_words(words))
        for e in asked_effects:
            if e in EFFECT_LABELS and e in ('gradient', 'shiny', 'blur', 'typewriter', 'decrypt', 'rise', 'rotate'):
                d['headline'] = e
            elif e in CARD_EFFECTS:
                d['card'] = e
            elif e in ('particles', 'constellation', 'snow'):
                d['canvas'] = e
            elif e in EXTRAS and e not in d['extras']:
                d['extras'].append(e)
    if rng.random() < 0.15:
        prompt = prompt.lower()
    wanted = [EFFECT_SECTION[e] for e in asked_effects if e in EFFECT_SECTION] + asked_sections
    sections = pick_sections(site, rng, wanted)
    while True:
        html = render(site, d, sections, rng)
        if group == 'personal':
            intro = f"Here is a modern {asked} website for a made-up person, {site['name']}. Swap in your own name, text and projects."
        elif plain and asked != kind:
            intro = rng.choice([f"Here is a modern {asked} website for {a_kind(kind)}, which I named {site['name']}. Change the name, text and colors to make it yours.",
                                f"This is {article(asked)} {asked} landing page for {a_kind(kind)} I called {site['name']}, in one HTML file.",
                                f"Here is {article(asked)} {asked} website. I made it for {a_kind(kind)} named {site['name']}; swap in your own product."])
        elif plain:
            intro = rng.choice([f"Here is a modern website for {a_kind(kind)}. I named it {site['name']}; change the name, text and colors to make it yours.",
                                f"This is a complete landing page for {a_kind(kind)}, using the made-up name {site['name']}."])
        else:
            intro = rng.choice([f"Here is a modern website for {site['name']}, {a_kind(kind)}.", f"Here's the full single-file site for {site['name']}, {a_kind(kind)}."])
        reply = f"{intro}\n\n```html\n{html}\n```\n\n{describe(site, d, sections)}"
        if len(prompt) + len(reply) <= MAX_CHARACTERS:
            break
        optional = [s for s in sections if s not in wanted and s not in PLAN[group][0] and s not in sum((x.split('|') for x in PLAN[group][0]), [])]
        if optional and len(sections) > 2:
            sections.remove(rng.choice(optional))
        elif d['canvas'] and d['canvas'] not in asked_effects:
            d['canvas'] = None
        elif any(x not in asked_effects for x in d['extras']):
            d['extras'].remove(next(x for x in d['extras'] if x not in asked_effects))
        else:
            return None
    if not check(html):
        raise ValueError(f'broken page for {kind}: {sections} {d["layout"]} {d["headline"]}')
    design_key = (d['style'][0], d['layout'], d['headline'], d['card'], d['canvas'] or '-', ','.join(sorted(d['extras'])))
    return {'split': split, 'family': 'website', 'source': 'make_modern_sites', 'language': 'html', 'group': group, 'kind': kind, 'asked': asked,
            'design': '|'.join(design_key), 'features': sections, 'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': reply}]}


def build(seed=2481):
    rng = random.Random(seed)
    every = sites()
    train = [s for s in every if s['kind'] not in HELD_OUT]
    held = [s for s in every if s['kind'] in HELD_OUT]
    rows = []
    for split, pool, wanted in (('train', train, TRAIN_EXAMPLES), ('validation', held, VALIDATION_EXAMPLES)):
        made, seen = 0, set()
        while made < wanted:
            site = rng.choice(pool)
            if split == 'train' and site['group'] not in SOFTWARE and rng.random() < 0.3:
                site = rng.choice([s for s in pool if s['group'] in SOFTWARE])
            row = example(site, rng, split)
            key = row and row['messages'][0]['content'] + row['messages'][1]['content']
            if row and key not in seen:
                seen.add(key)
                rows.append(row)
                made += 1
    return rows


if __name__ == '__main__':
    rows = build()
    destination = ROOT / 'data/modern-sites-v1.jsonl'
    destination.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    sizes = sorted(len(r['messages'][0]['content']) + len(r['messages'][1]['content']) for r in rows)
    train = [r for r in rows if r['split'] == 'train']
    designs = collections.Counter(r['design'] for r in train)
    looks = collections.Counter('|'.join(r['design'].split('|')[:4]) for r in train)
    print(f'{destination}: {len(train):,} training rows, {len(rows) - len(train)} validation; characters median {sizes[len(sizes) // 2]:,}, longest {sizes[-1]:,}')
    print(f'distinct designs: {len(designs):,} (style x hero x headline x cards alone: {len(looks):,}); kinds: {len({r["kind"] for r in train})}')
    print('groups:', dict(collections.Counter(r['group'] for r in train).most_common()))
