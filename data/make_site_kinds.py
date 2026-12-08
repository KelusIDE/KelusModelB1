"""site-kinds-v1: websites for many more kinds of sites, for Cide 4.7 (2026-11-08).

The user asked Cide 4.5 to "make me a SaaS website" and got a sign-up form: every website it trained on was one of 36
small-business themes (data/make_websites.py), and every request named the business. This file teaches the rest:
about 260 site types in 16 groups (data/site_kinds.py), asked for plainly ("make me a SaaS website", "dentist website",
"build a landing page for a ramen shop") or by name, sometimes listing sections ("with pricing and testimonials").
Pages get sections that fit the kind: stats, how-it-works steps and pricing plans for software, a menu and hours for a
restaurant, a cart for a shop, projects for a portfolio, a schedule and tickets for an event, and so on, all written
from the kind's own name, slogan and points, so the model learns to fill a page with text that fits the request.

Twenty-six kinds (site_kinds.HELD_OUT) and four wordings (HELD_ASKS) are never trained on; validation rows and
kelus.site_kinds_eval use them. Interactive parts reuse the checked scripts from make_websites.py (FAQ, contact form,
dark mode, cart) plus an email signup built the same way; `check` verifies tags and ids for every page.

    .venv/bin/python -I data/make_site_kinds.py     # writes data/site-kinds-v1.jsonl (Cide 4.7)
    .venv/bin/python -I data/make_site_kinds.py v2  # writes data/site-kinds-v2.jsonl (Cide 4.8: kind before name)
"""
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'data'))
from make_websites import BASE_CSS, FONTS, check, contact, dark_mode  # noqa: E402
from site_kinds import GENERIC, GROUPS, HELD_OUT  # noqa: E402

TRAIN_EXAMPLES, VALIDATION_EXAMPLES = 7_000, 104
MAX_CHARACTERS = 8_500

PALETTES = [('#f8fafc', '#ffffff', '#0f172a', '#4f46e5'), ('#fffaf5', '#ffffff', '#2b1d12', '#ea580c'), ('#f5fbf7', '#ffffff', '#14301f', '#16a34a'),
            ('#f7f5ff', '#ffffff', '#221a3d', '#7c3aed'), ('#fff7f9', '#ffffff', '#3a1424', '#e11d48'), ('#f4f9ff', '#ffffff', '#0b2540', '#0284c7'),
            ('#fefce8', '#ffffff', '#3a2f05', '#ca8a04'), ('#f6f6f4', '#ffffff', '#1c1917', '#0d9488'), ('#0b1020', '#151b2e', '#e5e9f5', '#6366f1'),
            ('#111111', '#1c1c1c', '#f5f5f5', '#f59e0b'), ('#0f1a14', '#18261e', '#e3f2e8', '#22c55e'), ('#140f1f', '#1f182e', '#efe9fb', '#a855f7'),
            ('#0f172a', '#1e293b', '#e2e8f0', '#38bdf8')]

PLAIN_ASKS = [
    'make me {a} {kind} website', 'Make me a website for {a} {kind}.', 'build {a} {kind} website', 'Build a website for my {kind}.', '{kind} website',
    '{kind} landing page', 'create a landing page for {a} {kind}', 'Create a modern website for {a} {kind}.', 'I need a website for my {kind}.',
    'code {a} {kind} website in html', 'Can you make a website for my {kind}?', 'Design a homepage for {a} {kind}.',
    'write {a} {kind} website with html css and js', 'make a nice looking {kind} site', 'website for {a} {kind}',
    'Give me a landing page for {a} {kind}.', 'I want a website for my {kind}, can you build it?', 'Make a one-page website for {a} {kind}.',
    'build me {a} {kind} homepage', 'can u make {a} {kind} website', 'Make {a} {kind} website in one HTML file.', 'Write the HTML for {a} {kind} website.',
]
# A person's site is asked for differently ("Maya Chen is a developer portfolio" is not English).
PERSONAL_NAMED = ['Make {a} {kind} website for {name}.', 'Build my {kind} site. My name is {name}.', 'Create {a} {kind} website for me, {name}.',
                  'I am {name}. Make me {a} {kind} website.']
NAMED_ASKS = [
    'Make a website for my {kind} called {name}.', 'Build a landing page for {name}, {a} {kind}.', 'Create a website for {name} ({kind}).',
    '{name} is {a} {kind}. Make its website.', 'make a site for {name}, my {kind}', 'Write a homepage for {name}, {a} {kind}.',
    'Code a one-page website for {a} {kind} named {name}.', 'Design a website for {name}. It is {a} {kind}.',
]
# Never trained on: validation rows and kelus.site_kinds_eval use these.
HELD_ASKS = ['I run {a} {kind}. Build me a website.', 'Put together a homepage for {a} {kind}.', 'could you make {a} {kind} a website?',
             'Need a site for my {kind}, please.']
WITH = [' with {sections}', ' with {sections}.', '. Include {sections}.', ', with {sections}', '. It needs {sections}.']

PERSONAL_INTROS = ['Here is {a} {asked} website. I used the placeholder name {name}; change the name, text and projects to make it yours.',
                   "Here's {a} {asked} site in one HTML file, filled in for a made-up person, {name}. Swap in your own name and work."]
PLAIN_INTROS = ['Here is a website for {a} {asked}. I called it {name}; change the name, text and colors to make it yours.',
                "Here's a complete one-page site for {a} {asked}, using the made-up name {name}. Save it as index.html and open it in a browser.",
                'This is a full landing page for {a} {asked} called {name}, with the CSS and JavaScript inside one HTML file.',
                'Here is {a} {asked} website in one HTML file. I used the name {name} as a placeholder.']
# Cide 4.7 named the site first and then wrote the wrong kind for "make me a SaaS website"; v2 says the kind first.
GENERIC_INTROS = ['Here is {a} {asked} website for {kind_phrase}, which I named {name}. Change the name, text and colors to make it yours.',
                  'This is {a} {asked} landing page for {kind_phrase} I called {name}, all in one HTML file.',
                  'Here is {a} {asked} website. I made it for {kind_phrase} named {name}; swap in your own details.']
NAMED_INTROS = ['Here is a complete website for {name}. Save it as index.html and open it in a browser.',
                "Here's the full single-file site for {name}, with the CSS and JavaScript inside.",
                "This is {name}'s website in one HTML file. Open it in a browser to try it."]

EXTRA_CSS = {
    'stats': '.stats { display: flex; justify-content: center; gap: 2rem; flex-wrap: wrap; text-align: center; padding: 0 1rem 2rem; }\n'
             '.stats strong { display: block; font-size: 1.6rem; color: var(--accent); }',
    'pricing': '.plans { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-bottom: 1rem; }\n'
               '.plan { background: var(--surface); border-radius: 12px; padding: 1.25rem; }\n.plan.featured { outline: 2px solid var(--accent); }\n'
               '.price { font-size: 2rem; font-weight: bold; margin: 0.5rem 0; }\n.price span { font-size: 1rem; font-weight: normal; }\n'
               '.badge { background: var(--accent); color: #fff; border-radius: 999px; padding: 0.1rem 0.6rem; font-size: 0.8rem; }',
    'list': '.menu-list { list-style: none; padding: 0; }\n.menu-list li { display: flex; justify-content: space-between; gap: 1rem; padding: 0.5rem 0; border-bottom: 1px dashed; }',
    'reviews': 'blockquote.card { margin: 0 0 1rem; }\ncite { display: block; margin-top: 0.5rem; opacity: 0.8; font-style: normal; }',
    'steps': '.steps li { margin: 0.5rem 0; }',
    'posts': '.date { opacity: 0.7; font-size: 0.9rem; }',
    'signup': '#signup-form { display: flex; gap: 0.5rem; flex-wrap: wrap; }\n#signup-email { flex: 1; min-width: 12rem; }\n.error { color: #dc2626; min-height: 1.2em; }',
    'faq': '.faq-question { width: 100%; text-align: left; margin-top: 0.5rem; }\n.faq-answer { margin: 0.5rem 0 0.5rem 0.5rem; }',
    'cart': '.menu { list-style: none; padding: 0; } .menu li { margin: 0.4rem 0; }',
}

NAMES = ['Ana G.', 'Ben T.', 'Chloe R.', 'David K.', 'Emeka O.', 'Fatima S.', 'Grace L.', 'Hiro M.', 'Isabel P.', 'Jamal W.', 'Kim N.', 'Laura B.',
         'Mateo F.', 'Nadia H.', 'Oliver J.', 'Priya D.', 'Quinn A.', 'Rosa V.', 'Sven E.', 'Tara C.', 'Umar Z.', 'Vera Y.', 'Wen X.', 'Yusuf I.', 'Zoe Q.']
ROLES = {'saas': ['Founder of a design studio', 'Operations manager', 'Freelance consultant', 'Team lead', 'Owner of a small shop'],
         'ai': ['Marketing manager', 'Student', 'Small business owner', 'Content creator'], 'app': ['Busy parent', 'College student', 'Nurse', 'Teacher'],
         'agency': ['Client', 'Founder of a startup', 'Shop owner'], 'pro': ['Client', 'Homeowner', 'Business owner'], 'personal': ['Client', 'Former teammate'],
         'blog': ['Reader', 'Longtime reader'], 'food': ['Regular customer', 'Local food lover', 'First-time visitor'],
         'retail': ['Happy customer', 'Verified buyer', 'Gift shopper'], 'health': ['Patient', 'Member', 'Parent'], 'education': ['Parent', 'Student', 'Former student'],
         'event': ["Last year's guest", 'Attendee'], 'nonprofit': ['Volunteer', 'Donor', 'Neighbor'], 'local': ['Homeowner', 'Customer', 'Neighbor'],
         'media': ['Listener', 'Subscriber', 'Fan'], 'travel': ['Guest', 'Traveler']}
DESCRIPTIONS = {
    'saas': ['Set it up in minutes, no training needed.', 'Works on every device your team uses.', 'Saves hours of busywork every week.',
             'Everything syncs automatically.', 'Built for small teams and big ones.', 'Your data is backed up every night.'],
    'app': ['Works offline and syncs when you are back online.', 'A clean design that is easy to use every day.', 'Free to start, with no ads.',
            'Gentle reminders keep you on track.', 'Your progress, saved on every device.'],
    'other': ['Friendly people who know their craft.', 'Fair prices with no surprises.', 'Loved by our neighbors.', 'Quick to book, easy to reach.',
              'Done right the first time.', 'Open to everyone, beginners included.'],
}
DESCRIPTIONS['ai'] = DESCRIPTIONS['saas']
FAQS = {
    'saas': [('Is there a free plan?', 'Yes. The Free plan stays free, and you can upgrade any time.'), ('Can I cancel anytime?', 'Yes. There are no contracts, and you can cancel in one click.'),
             ('Is my data safe?', 'Your data is encrypted and backed up every night.'), ('Can I import my old data?', 'Yes, from a spreadsheet or most popular tools.')],
    'app': [('Is it free?', 'Yes, the basic version is free. Premium unlocks everything.'), ('Does it work on Android?', 'Yes, on iPhone and Android.'),
            ('Can I use it offline?', 'Yes. It syncs when you are back online.')],
    'food': [('Do you take reservations?', 'Yes. Book online or give us a call.'), ('Do you have vegetarian options?', 'Yes, just ask and we will point them out.'),
             ('Do you deliver?', 'We deliver within five miles.')],
    'retail': [('How fast is shipping?', 'Most orders arrive in two to four days.'), ('Can I return something?', 'Yes, within 30 days, free of charge.'),
               ('Do you gift wrap?', 'Yes, just add a note at checkout.')],
    'event': [('Where is it?', 'Downtown, five minutes from the train station.'), ('Can I bring kids?', 'Yes, kids under 12 come free.'), ('Is there parking?', 'Yes, free parking next door.')],
    'personal': [('Are you available for work?', 'Yes, I am taking on new projects this month.'), ('How do we start?', 'Send me a message with what you need.')],
    'education': [('Do I need experience?', 'No. Beginners are welcome.'), ('How big are the classes?', 'Small, so everyone gets attention.'),
                  ('Can I try a class first?', 'Yes, your first class is free.')],
    'health': [('Are you taking new patients?', 'Yes, we welcome new patients.'), ('Do you take insurance?', 'We accept most plans. Call us to check yours.'),
               ('Can I book online?', 'Yes, use the form below.')],
    'nonprofit': [('How can I help?', 'Volunteer, donate or tell a friend.'), ('Where does my money go?', 'Straight to our programs.')],
    'travel': [('What time is check-in?', 'Check-in starts at 3 pm, check-out is at 11 am.'), ('Is breakfast included?', 'Yes, every morning.'), ('Can I cancel?', 'Free cancellation up to 48 hours before.')],
    'media': [('How often is there something new?', 'Every week.'), ('Is it free?', 'Yes, and always will be.')],
    'other': [('How do I book?', 'Call us or use the contact form.'), ('What does it cost?', 'See our prices, or ask for a free quote.'), ('Where are you?', 'Right in the middle of town.')],
}
for group in ('ai',):
    FAQS[group] = FAQS['saas']
LABELS = {'stats': 'a stats bar', 'features': 'the main features', 'how': 'a how it works section', 'pricing': 'pricing plans', 'reviews': 'customer reviews',
          'faq': 'an FAQ you can open and close', 'signup': 'an email signup that checks the address', 'contact': 'a contact form with validation',
          'menu': 'the menu with prices', 'hours': 'opening hours', 'products': 'products with a working cart', 'projects': 'a projects section',
          'about': 'an about section', 'posts': 'the latest posts', 'schedule': 'the schedule', 'donate': 'a donate section', 'dark_mode': 'a dark mode toggle',
          'prices': 'a price list', 'rooms': 'rooms and prices', 'tickets': 'ticket prices'}
ASKED = {'stats': ['some stats', 'a stats bar'], 'features': ['a features section', 'the main features'], 'how': ['a how it works section', 'steps showing how it works'],
         'pricing': ['a pricing table', 'pricing plans', 'pricing'], 'reviews': ['testimonials', 'customer reviews', 'reviews'], 'faq': ['an FAQ', 'a FAQ section', 'common questions'],
         'signup': ['an email signup', 'a sign up form', 'a signup box'], 'contact': ['a contact form', 'a way to contact us'], 'menu': ['the menu with prices', 'a menu'],
         'hours': ['opening hours', 'our hours'], 'products': ['a shop with a cart', 'products with add to cart buttons'], 'projects': ['my projects', 'a projects section'],
         'about': ['an about section', 'an about me section'], 'posts': ['recent posts', 'the latest posts'], 'schedule': ['the schedule', 'a schedule'],
         'donate': ['a donate section', 'a way to donate'], 'dark_mode': ['a dark mode toggle', 'dark mode'], 'prices': ['prices', 'a price list'],
         'rooms': ['rooms and prices', 'room prices'], 'tickets': ['ticket prices', 'tickets']}
# Sections a page of each group gets, then the ones a request may add.
PLAN = {'saas': ['stats?', 'features', 'how?', 'pricing', 'reviews', 'faq?', 'signup'], 'ai': ['stats?', 'features', 'how', 'pricing', 'reviews', 'faq?', 'signup'],
        'app': ['features', 'how', 'pricing', 'reviews', 'faq?', 'signup'], 'agency': ['features', 'pricing?', 'reviews', 'contact'],
        'pro': ['features', 'prices?', 'reviews', 'faq?', 'contact'], 'personal': ['about', 'projects', 'reviews?', 'contact'],
        'blog': ['posts', 'about?', 'signup?'], 'food': ['features', 'menu', 'hours', 'reviews?', 'faq?'], 'retail': ['features', 'products', 'reviews', 'faq?'],
        'health': ['features', 'prices?', 'hours', 'reviews?', 'contact'], 'education': ['features', 'pricing', 'reviews?', 'faq?', 'contact?'],
        'event': ['features', 'schedule', 'tickets', 'faq?'], 'nonprofit': ['features', 'donate', 'reviews?', 'contact'],
        'local': ['features', 'prices?', 'hours?', 'reviews', 'contact'], 'media': ['posts', 'features?', 'signup'], 'travel': ['features', 'rooms', 'reviews', 'contact?']}
EXTRA = {'saas': ['stats', 'how', 'faq', 'dark_mode', 'contact'], 'ai': ['stats', 'faq', 'dark_mode', 'contact'], 'app': ['pricing', 'faq', 'contact'],
         'agency': ['pricing', 'faq', 'stats'], 'pro': ['prices', 'faq'], 'personal': ['reviews', 'dark_mode', 'faq'], 'blog': ['about', 'signup', 'dark_mode'],
         'food': ['reviews', 'faq', 'contact'], 'retail': ['faq', 'contact', 'signup'], 'health': ['prices', 'reviews', 'faq'],
         'education': ['reviews', 'faq', 'contact'], 'event': ['faq', 'contact', 'signup'], 'nonprofit': ['reviews', 'faq', 'signup'],
         'local': ['prices', 'hours', 'faq'], 'media': ['features', 'about', 'dark_mode'], 'travel': ['contact', 'faq']}
ORDER = ['stats', 'about', 'features', 'how', 'projects', 'posts', 'menu', 'products', 'schedule', 'pricing', 'prices', 'rooms', 'tickets', 'hours',
         'donate', 'reviews', 'faq', 'signup', 'contact', 'dark_mode']


def article(text):
    word = text.split()[0]
    if word == 'SaaS':
        return 'a'
    if word.isalpha() and word.isupper() and len(word) <= 4:
        return 'an' if word[0] in 'AEFHILMNORSX' else 'a'
    if word[0].lower() in 'aeio' or (word[0] == 'u' and not word.startswith(('us', 'uni'))):
        return 'an'
    return 'a'


def low(text):
    return text[0].lower() + text[1:] if text[1:2].islower() else text


def money(value):
    return f'${value:,.2f}' if value % 1 else f'${value:,.0f}'


def stats(site, rng):
    group, name = site['group'], site['name']
    who = {'saas': 'teams', 'ai': 'people', 'app': 'people', 'agency': 'clients'}.get(group, 'customers')
    count = rng.choice([1200, 4800, 12000, 25000, 60000, 150000])
    second = (rng.choice(['99.9%', '99.95%']), 'uptime') if group in ('saas', 'ai') else (rng.choice(['4.7', '4.8', '4.9']) + ' ★', 'average rating')
    third = (rng.choice(['2 min', '5 min', '10 min']), 'to get started') if group in ('saas', 'ai', 'app') else (str(rng.choice([5, 8, 12, 15])) + ' years', 'in business')
    cells = '\n'.join(f'  <div><strong>{value}</strong><span>{label}</span></div>' for value, label in [(f'{count:,}+', f'{who} use {name}'), second, third])
    return f'<section class="stats">\n{cells}\n</section>', EXTRA_CSS['stats'], ''


def features(site, rng):
    pool = DESCRIPTIONS.get(site['group'], DESCRIPTIONS['other'])
    cards = '\n'.join(f'  <div class="card"><h3>{point}</h3><p>{text}</p></div>' for point, text in zip(site['points'], rng.sample(pool, 3)))
    title = {'agency': 'What we do', 'pro': 'Services', 'local': 'Services', 'health': 'Services', 'food': 'What we offer', 'retail': 'Why shop with us',
             'event': 'Highlights', 'nonprofit': 'What we do', 'education': 'What you get', 'travel': 'Highlights', 'media': 'What you get'}.get(site['group'], 'Features')
    return f'<h2>{title}</h2>\n<section id="features" class="features">\n{cards}\n</section>', '', ''


def how(site, rng):
    name, unit = site['name'], site['extra'] if isinstance(site['extra'], str) else 'items'
    lines = {'saas': [f'Create your free {name} account.', f'Add your first {unit}, or import them from a spreadsheet.', f'Invite your team and let {name} handle the rest.'],
             'app': [f'Download {name} for iPhone or Android.', f'Set up your first {unit} in under a minute.', 'Get gentle reminders and watch your progress grow.'],
             'ai': [f'Sign up and open {name} in your browser.', f'Tell {name} what you need, and it gets to work.', 'Review the result, tweak it and download it.']}
    steps = lines.get(site['group'], lines['saas'])
    items = '\n'.join(f'    <li>{step}</li>' for step in steps)
    return f'<section id="how" class="card">\n  <h2>How it works</h2>\n  <ol class="steps">\n{items}\n  </ol>\n</section>', EXTRA_CSS['steps'], ''


def plans_html(title, plans, period, featured=1, section_id='pricing'):
    cards = []
    for index, (tier, price, items, button) in enumerate(plans):
        badge = ' <span class="badge">Most popular</span>' if index == featured else ''
        rows = '\n'.join(f'      <li>{item}</li>' for item in items)
        tail = f'<span>{period}</span>' if period and price[0] == '$' else ''
        cards.append(f'''  <div class="plan{' featured' if index == featured else ''}">
    <h3>{tier}{badge}</h3>
    <p class="price">{price}{tail}</p>
    <ul>
{rows}
    </ul>
    <button type="button">{button}</button>
  </div>''')
    joined = '\n'.join(cards)
    return f'<section id="{section_id}">\n<h2>{title}</h2>\n<div class="plans">\n{joined}\n</div>\n</section>', EXTRA_CSS['pricing'], ''


def pricing(site, rng):
    group, points, name = site['group'], site['points'], site['name']
    unit = site['extra'] if isinstance(site['extra'], str) else 'projects'
    if group in ('saas', 'ai'):
        pro, business = rng.choice([(9, 29), (12, 39), (15, 49), (19, 59), (29, 99)])
        plans = [('Free', '$0', [f'Up to {rng.choice([3, 5, 10])} {unit}', points[0], 'Email support'], 'Start free'),
                 ('Pro', f'${pro}', [f'Unlimited {unit}', points[0], points[1], 'Priority support'], rng.choice(['Start free trial', 'Choose Pro'])),
                 ('Business', f'${business}', ['Everything in Pro', points[2], 'Single sign-on', 'A dedicated manager'], 'Contact sales')]
        return plans_html('Pricing', plans, '/month')
    if group == 'app':
        plans = [('Free', '$0', [points[0], 'The basics, forever'], 'Download free'),
                 ('Premium', rng.choice(['$4.99', '$6.99']), [points[0], points[1], points[2], 'No ads'], 'Go Premium'),
                 ('Family', rng.choice(['$9.99', '$12.99']), ['Everything in Premium', 'Up to 6 people'], 'Get Family')]
        return plans_html('Pricing', plans, '/month')
    if group == 'agency':
        plans = [('Starter', rng.choice(['$499', '$799']), [points[0], 'One round of changes'], 'Get started'),
                 ('Growth', rng.choice(['$1,499', '$2,499']), [points[0], points[1], 'Monthly report'], 'Book a call'),
                 ('Custom', "Let's talk", ['Everything we do', points[2], 'A dedicated team'], 'Get a quote')]
        return plans_html('Packages', plans, '')
    if group == 'education':
        plans = [('Single class', rng.choice(['$20', '$25', '$35']), ['Drop in any week', points[0]], 'Book a class'),
                 ('Monthly pass', rng.choice(['$79', '$90', '$120']), ['Unlimited classes', points[0], points[1]], 'Join monthly'),
                 ('Full term', rng.choice(['$240', '$299', '$360']), ['12 weeks', points[1], points[2]], 'Sign up')]
        return plans_html('Prices', plans, '')
    return prices(site, rng)


def tickets(site, rng):
    general = rng.choice([15, 20, 25, 35, 45])
    plans = [('General', f'${general}', [site['points'][0], 'Entry all day'], 'Buy ticket'),
             ('VIP', f'${general * 2 + 10}', ['Everything in General', site['points'][1], 'Front-row seats'], 'Buy VIP'),
             ('Student', f'${max(5, general - 10)}', ['Entry all day', 'Bring your student ID'], 'Buy ticket')]
    return plans_html('Tickets', plans, '', section_id='tickets')


def lodging(site):
    return any(word in site['kind'] for word in ('hotel', 'breakfast', 'hostel', 'rental', 'campground'))


def rooms(site, rng):
    kind, points = site['kind'], site['points']
    if 'hostel' in kind:
        names, period, base = ['Dorm bed', 'Private room', 'Group room'], '/night', rng.choice([25, 30, 35])
    elif 'campground' in kind:
        names, period, base = ['Tent site', 'RV site', 'Cabin'], '/night', rng.choice([20, 30])
    elif 'rental' in kind:
        names, period, base = ['Weeknight', 'Weekend night', 'Long weekend'], '', rng.choice([120, 150, 180])
    elif lodging(site):
        names, period, base = ['Standard room', 'Deluxe room', 'Suite'], '/night', rng.choice([90, 120, 150])
    else:
        names, period, base = [points[0], points[1], 'Private trip'], '/person', rng.choice([40, 75, 120])
    extras = rng.sample(['Free Wi-Fi', 'Free cancellation', 'Great views', 'Friendly staff', points[2]], 3)
    plans = [(label, f'${base * factor}', [extra], 'Book now') for label, factor, extra in zip(names, (1, 2, 3), extras)]
    return plans_html('Rooms and prices' if lodging(site) else 'Trips and prices', plans, period, section_id='rooms')


def prices(site, rng):
    rows = '\n'.join(f'    <li><span>{point}</span><strong>from {money(rng.choice([25, 40, 60, 75, 90, 120, 150]))}</strong></li>' for point in site['points'])
    return f'<section id="prices" class="card">\n  <h2>Prices</h2>\n  <ul class="menu-list">\n{rows}\n  </ul>\n</section>', EXTRA_CSS['list'], ''


def menu(site, rng):
    rows = '\n'.join(f'    <li><span>{item}</span><strong>{money(rng.choice([3.5, 4.5, 6, 7.5, 9, 11, 12.5, 14, 16, 18, 24]))}</strong></li>' for item in site['extra'])
    return f'<section id="menu" class="card">\n  <h2>Menu</h2>\n  <ul class="menu-list">\n{rows}\n  </ul>\n</section>', EXTRA_CSS['list'], ''


def hours(site, rng):
    days = (['Monday to Thursday: 11am to 10pm', 'Friday and Saturday: 11am to midnight', 'Sunday: noon to 9pm'] if site['group'] == 'food'
            else ['Monday to Friday: 8am to 6pm', 'Saturday: 9am to 2pm', 'Sunday: closed'])
    lines = '\n'.join(f'    <li><span>{day.split(": ")[0]}</span><strong>{day.split(": ")[1]}</strong></li>' for day in days)
    return f'<section id="hours" class="card">\n  <h2>Opening hours</h2>\n  <ul class="menu-list">\n{lines}\n  </ul>\n</section>', EXTRA_CSS['list'], ''


def reviews(site, rng):
    group, name, points = site['group'], site['name'], site['points']
    items = site['extra'] if isinstance(site['extra'], list) else points
    quotes = {'saas': [f'{points[0]} saved us hours in the first week.', f'We tried three other tools. {name} is the one that stuck.',
                       'Setup took ten minutes and the whole team loved it.', f'I cannot imagine running my business without {name} now.'],
              'app': [f'{name} is the first app I open every morning.', f'{points[0]} keeps me on track.', 'Simple, pretty, and it just works.',
                      f'I have tried a dozen apps like this. {name} is the best.'],
              'food': [f'The {low(items[0])} is the best in town.', 'Friendly staff and food that tastes like home.', f'We come back every week for the {low(items[1])}.'],
              'retail': [f'My {low(items[0])} arrived in two days and it is perfect.', 'Great quality and lovely packaging.', 'My new favorite shop.'],
              'personal': [f'{name.split()[0]} delivered on time, and the result was even better than we hoped.', f'Working with {name.split()[0]} was a pleasure from start to finish.'],
              'blog': ['I read every new post the day it comes out.', f'{name} taught me more than any book.'],
              'media': [f'{name} is the first thing I check every week.', 'Funny, smart and always worth the time.']}
    quotes['ai'] = quotes['saas']
    pool = quotes.get(group, [f'{name} made everything so easy. Highly recommend!', f'{points[0]} was exactly what we needed.',
                              'Friendly, fast and fair. We will be back.', 'Five stars, without a doubt.'])
    chosen = rng.sample(pool, min(len(pool), rng.choice([2, 3])))
    people = rng.sample(NAMES, len(chosen))
    cards = '\n'.join(f'  <blockquote class="card"><p>“{quote}”</p><cite>— {person}, {rng.choice(ROLES[group])}</cite></blockquote>' for quote, person in zip(chosen, people))
    return f'<section id="reviews">\n<h2>What people say</h2>\n<div class="features">\n{cards}\n</div>\n</section>', EXTRA_CSS['reviews'], ''


def faq(site, rng):
    group = site['group']
    pairs = FAQS.get(group, FAQS['other'])
    pairs = rng.sample(pairs, min(len(pairs), 3))
    items = '\n'.join(f'''  <div class="faq-item">
    <button type="button" class="faq-question">{q}</button>
    <p class="faq-answer" hidden>{a}</p>
  </div>''' for q, a in pairs)
    js = '''document.querySelectorAll('.faq-question').forEach((button) => {
  button.addEventListener('click', () => {
    const answer = button.nextElementSibling;
    answer.hidden = !answer.hidden;
  });
});'''
    return f'<section id="faq" class="card">\n  <h2>Questions</h2>\n{items}\n</section>', EXTRA_CSS['faq'], js


def signup(site, rng):
    group = site['group']
    title, button = {'saas': (rng.choice(['Start your free trial', 'Try it free for 14 days']), rng.choice(['Start free', 'Get started'])),
                     'ai': ('Try it free', rng.choice(['Get started', 'Try free'])), 'app': (rng.choice(['Get the app', 'Get early access']), 'Send me the link'),
                     'blog': ('Get new posts by email', 'Subscribe'), 'media': ('Never miss a new one', 'Subscribe')}.get(group, ('Join our newsletter', 'Sign up'))
    html = f'''<section id="signup" class="card">
  <h2>{title}</h2>
  <form id="signup-form" novalidate>
    <input id="signup-email" type="email" placeholder="you@example.com" aria-label="Email address">
    <button type="submit">{button}</button>
  </form>
  <p id="signup-error" class="error"></p>
  <p id="signup-thanks" hidden>Thanks! Check your inbox for a message from {site['name']}.</p>
</section>'''
    js = '''document.getElementById('signup-form').addEventListener('submit', (event) => {
  event.preventDefault();
  const email = document.getElementById('signup-email').value.trim();
  const error = document.getElementById('signup-error');
  if (!/^[^\\s@]+@[^\\s@]+\\.[^\\s@]+$/.test(email)) { error.textContent = 'Please enter a valid email address.'; return; }
  error.textContent = '';
  document.getElementById('signup-form').hidden = true;
  document.getElementById('signup-thanks').hidden = false;
});'''
    return html, EXTRA_CSS['signup'], js


def products(site, rng):
    priced = [(item, rng.choice([8, 12, 15, 18, 24, 29, 35, 45, 60, 89])) for item in site['extra']]
    items = '\n'.join(f'    <li>{name} — ${price:.2f} <button type="button" class="add-item" data-name="{name}" data-price="{price}">Add</button></li>' for name, price in priced)
    html = f'''<section id="shop" class="card">
  <h2>Shop</h2>
  <ul class="menu">
{items}
  </ul>
  <h3>Cart</h3>
  <ul id="cart"></ul>
  <p>Total: <strong id="cart-total">$0.00</strong></p>
  <button id="empty-cart" type="button" class="secondary">Empty cart</button>
</section>'''
    js = '''const cart = [];
function showCart() {
  const list = document.getElementById('cart');
  list.innerHTML = '';
  cart.forEach((item) => {
    const li = document.createElement('li');
    li.textContent = item.name + ' — $' + item.price.toFixed(2);
    list.appendChild(li);
  });
  const total = cart.reduce((sum, item) => sum + item.price, 0);
  document.getElementById('cart-total').textContent = '$' + total.toFixed(2);
}
document.querySelectorAll('.add-item').forEach((button) => {
  button.addEventListener('click', () => {
    cart.push({ name: button.dataset.name, price: parseFloat(button.dataset.price) });
    showCart();
  });
});
document.getElementById('empty-cart').addEventListener('click', () => { cart.length = 0; showCart(); });'''
    return html, EXTRA_CSS['cart'], js


def projects(site, rng):
    lines = ['Designed and built from scratch.', 'Started as a weekend experiment.', 'Shipped to real users.', 'A personal project I am proud of.', 'Built in two weeks with a small team.']
    cards = '\n'.join(f'  <div class="card"><h3>{item}</h3><p>{text}</p></div>' for item, text in zip(site['extra'], rng.sample(lines, 4)))
    return f'<section id="work">\n<h2>Projects</h2>\n<div class="features">\n{cards}\n</div>\n</section>', '', ''


def about(site, rng):
    if site['group'] == 'personal':
        text = f"<p>Hi, I'm {site['name']}. {site['slogan']}.</p>\n  <p>Skills: {', '.join(site['points'])}.</p>"
    else:
        text = f"<p>{site['name']} is {article(site['kind'])} {site['kind']}. {site['slogan']}.</p>"
    return f'<section id="about" class="card">\n  <h2>About</h2>\n  {text}\n</section>', '', ''


def posts(site, rng):
    kind = site['kind']
    title, link = next(((t, l) for key, t, l in [('podcast', 'Latest episodes', 'Listen'), ('YouTube', 'Latest videos', 'Watch'), ('Twitch', 'Stream schedule', 'Set a reminder'),
                                                  ('newsletter', 'Recent issues', 'Read'), ('radio', 'Shows', 'Tune in'), ('magazine', 'Latest stories', 'Read more'),
                                                  ('webcomic', 'Latest comics', 'Read'), ('film', 'Our films', 'Watch the trailer'), ('esports', 'Upcoming events', 'Details'),
                                                  ('choir', 'Concerts', 'Details')] if key in kind), ('Latest posts', 'Read more'))
    months = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
    month = rng.randrange(12)
    cards = '\n'.join(f'  <article class="card"><h3>{item}</h3><p class="date">{months[(month - i) % 12]} {rng.randint(1, 28)}</p><a href="#">{link}</a></article>'
                      for i, item in enumerate(site['extra']))
    return f'<section id="posts">\n<h2>{title}</h2>\n{cards}\n</section>', EXTRA_CSS['posts'], ''


def schedule(site, rng):
    rows = '\n'.join(f'    <li>{item}</li>' for item in site['extra'])
    return f'<section id="schedule" class="card">\n  <h2>Schedule</h2>\n  <ul class="menu-list">\n{rows}\n  </ul>\n</section>', EXTRA_CSS['list'], ''


def donate(site, rng):
    amounts = rng.choice([(10, 25, 50), (5, 20, 100), (15, 30, 60)])
    buttons = '\n'.join(f'    <button type="button">Give ${a}</button>' for a in amounts)
    return (f'<section id="donate" class="card">\n  <h2>Donate</h2>\n  <p>Every gift helps {site["name"]} keep going. {site["points"][0]} and more depend on people like you.</p>\n'
            f'  <div class="row">\n{buttons}\n  </div>\n</section>'), '', ''


def from_websites(feature):
    def build(site, rng):
        theme = (site['name'], site['kind'], site['slogan'], site['points'], site['colors'], site['icon'])
        _, html, css, js = feature(theme, rng)
        if site['group'] == 'personal':  # one person, not a business
            html = html.replace('Contact us', 'Contact me').replace('We will get back to you soon.', 'I will get back to you soon.')
        return html, css, js
    return build


BUILDERS = {'stats': stats, 'features': features, 'how': how, 'pricing': pricing, 'prices': prices, 'tickets': tickets, 'rooms': rooms, 'menu': menu,
            'hours': hours, 'reviews': reviews, 'faq': faq, 'signup': signup, 'products': products, 'projects': projects, 'about': about, 'posts': posts,
            'schedule': schedule, 'donate': donate, 'contact': from_websites(contact), 'dark_mode': from_websites(dark_mode)}
NAV = {'features': 'Features', 'how': 'How it works', 'pricing': 'Pricing', 'prices': 'Prices', 'tickets': 'Tickets', 'rooms': 'Rooms', 'menu': 'Menu',
       'hours': 'Hours', 'reviews': 'Reviews', 'faq': 'FAQ', 'signup': 'Sign up', 'products': 'Shop', 'projects': 'Projects', 'about': 'About',
       'posts': 'Posts', 'schedule': 'Schedule', 'donate': 'Donate', 'contact': 'Contact'}


def render(site, sections, rng):
    built = [(key, *BUILDERS[key](site, rng)) for key in sections]
    bg, surface, text, accent = site['colors']
    css = [BASE_CSS.format(bg=bg, surface=surface, text=text, accent=accent, font=rng.choice(FONTS)),
           '.eyebrow { text-transform: uppercase; letter-spacing: 0.1em; font-size: 0.8rem; opacity: 0.8; }']
    what = site['kind'][0].upper() + site['kind'][1:]  # pages say what they are, so text fits the request
    for _, _, part, _ in built:
        if part and part not in css:
            css.append(part)
    script = [js for _, _, _, js in built if js] + ["document.getElementById('year').textContent = new Date().getFullYear();"]
    anchors = [(key, re.search(r'<section id="([^"]+)"', html)) for key, html, _, _ in built if key in NAV]
    anchors = [(key, found.group(1)) for key, found in anchors if found][:5]
    label = lambda key: 'Trips' if key == 'rooms' and not lodging(site) else NAV[key]
    nav = ''.join(f'<a href="#{anchor}">{label(key)}</a>' for key, anchor in anchors)
    first = anchors[0][1] if anchors else 'features'
    cta = {'saas': 'Start free', 'ai': 'Try it free', 'app': 'Get the app', 'food': 'See the menu', 'retail': 'Shop now', 'event': 'Get tickets',
           'nonprofit': 'Get involved', 'personal': 'See my work', 'blog': 'Start reading', 'media': 'Start here'}.get(site['group'], rng.choice(['Get started', 'Learn more', 'Book now']))
    body = '\n'.join(html for _, html, _, _ in built if not html.startswith('<section class="stats">'))
    stats_html = next((html for key, html, _, _ in built if key == 'stats'), '')
    page = f'''<!DOCTYPE html>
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
<header>
  <span class="logo">{site['icon']} {site['name']}</span>
  <nav>{nav}</nav>
</header>
<section class="hero">
  <p class="eyebrow">{what}</p>
  <h1>{site['name']}</h1>
  <p>{site['slogan']}</p>
  <a href="#{first}"><button type="button">{cta}</button></a>
</section>
{stats_html + chr(10) if stats_html else ''}<main>
{body}
</main>
<footer>&copy; <span id="year"></span> {site['name']}</footer>
<script>
{(chr(10) + chr(10)).join(script)}
</script>
</body>
</html>'''
    return page


def sites():
    """Every site with its group and colors; colors cycle through the palettes so each kind keeps one look."""
    out = []
    for group, entries in GROUPS.items():
        for kind, name, slogan, points, icon, extra in entries:
            out.append({'group': group, 'kind': kind, 'name': name, 'slogan': slogan, 'points': points, 'icon': icon, 'extra': extra,
                        'colors': PALETTES[len(out) % len(PALETTES)]})
    return out


def phrase(keys, site, rng):
    words = [rng.choice(['trip prices', 'tour prices']) if key == 'rooms' and not lodging(site) else rng.choice(ASKED[key]) for key in keys]
    return words[0] if len(words) == 1 else ', '.join(words[:-1]) + ' and ' + words[-1]


def fitting_generic(site):
    """The group's broad words that really fit this kind (v2): a birthday party is an event, not a festival."""
    kind, words = site['kind'], GENERIC[site['group']]
    rules = {'conference': lambda: 'conference' in kind or kind in ('hackathon', 'product launch event'), 'festival': lambda: 'festival' in kind,
             'restaurant': lambda: any(w in kind for w in ('restaurant', 'steakhouse', 'burger', 'ramen', 'dumpling', 'house')),
             'café': lambda: 'café' in kind or kind in ('bubble tea shop', 'juice bar', 'donut shop', 'chocolate shop'),
             'clinic': lambda: kind in ('dentist', 'physical therapy clinic', 'veterinary clinic', 'chiropractor', 'optometrist', 'pediatrician', 'therapist'),
             'wellness business': lambda: kind in ('massage studio', 'nutritionist', 'pilates studio', 'spa', 'therapist', 'climbing gym', 'dance studio'),
             'health business': lambda: kind not in ('martial arts school', 'dance studio', 'climbing gym'),
             'school': lambda: 'school' in kind, 'learning center': lambda: kind in ('test prep center', 'math tutoring service', 'chess club', 'language school'),
             'education company': lambda: 'course' in kind or kind in ('math tutoring service', 'test prep center'),
             'vacation spot': lambda: kind in ('hotel', 'bed and breakfast', 'campground', 'ski resort', 'hostel', 'vacation rental'),
             'creator': lambda: kind in ('podcast', 'YouTube channel', 'Twitch streamer', 'newsletter', 'webcomic'),
             'media brand': lambda: kind in ('podcast', 'newsletter', 'radio station', 'magazine', 'film studio'),
             'brand': lambda: kind not in ('bookstore', 'record store', 'pharmacy', 'florist', 'hardware store')}
    return [w for w in words if w not in rules or rules[w]()]


def kind_phrase(kind):
    return kind if kind.endswith(('software', 'equipment')) else f'{article(kind)} {kind}'


def example(site, rng, split, kind_first=False):
    group = site['group']
    sections = [s.rstrip('?') for s in PLAN[group] if not s.endswith('?') or rng.random() < 0.5]
    asked_sections = []
    if rng.random() < 0.4:
        pool = [s.rstrip('?') for s in PLAN[group]] + EXTRA[group]
        asked_sections = rng.sample(sorted(set(pool)), rng.choice([1, 2, 2, 3]))
        sections = sorted(set(sections) | set(asked_sections), key=ORDER.index)
    plain = rng.random() < 0.6
    asked = (rng.choice(GENERIC[group]) if rng.random() < 0.4 else site['kind']) if plain else site['kind']
    if kind_first and asked != site['kind'] and asked not in fitting_generic(site):
        asked = rng.choice(fitting_generic(site) or [site['kind']])
    if split == 'validation':
        prompt = rng.choice(HELD_ASKS).format(kind=asked, a=article(asked))
    elif plain:
        prompt = rng.choice(PLAIN_ASKS).format(kind=asked, a=article(asked))
    else:
        prompt = rng.choice(PERSONAL_NAMED if group == 'personal' else NAMED_ASKS).format(kind=asked, a=article(asked), name=site['name'])
    if asked_sections:
        prompt = prompt.rstrip('.?') + rng.choice(WITH).format(sections=phrase(asked_sections, site, rng))
    if rng.random() < 0.2:
        prompt = prompt.lower()
    while True:
        html = render(site, sections, rng)
        intros = PERSONAL_INTROS if group == 'personal' else PLAIN_INTROS
        intro = (rng.choice(intros).format(a=article(asked), asked=asked, name=site['name']) if plain or split == 'validation'
                 else rng.choice(NAMED_INTROS).format(name=site['name']))
        if kind_first and (plain or split == 'validation') and asked != site['kind'] and group != 'personal':
            intro = rng.choice(GENERIC_INTROS).format(a=article(asked), asked=asked, kind_phrase=kind_phrase(site['kind']), name=site['name'])
        labels = (['a header with links'] + ['trips and prices' if s == 'rooms' and not lodging(site) else LABELS[s] for s in sections if s in LABELS]
                  + ['a footer'])
        outro = f"It has {', '.join(labels[:-1])} and {labels[-1]}. " + rng.choice(['Everything is in one file, so there is nothing else to install.',
                                                                                 'You can change the colors in the :root block at the top of the CSS.',
                                                                                 'Edit the text to make it yours.'])
        reply = f'{intro}\n\n```html\n{html}\n```\n\n{outro}'
        if len(prompt) + len(reply) <= MAX_CHARACTERS:
            break
        optional = [s for s in sections if s not in asked_sections and s not in ('features', 'menu', 'products', 'projects', 'posts', 'schedule', 'pricing')]
        if not optional:
            return None
        sections.remove(rng.choice(optional))
    if not check(html):
        raise ValueError(f'broken page for {site["kind"]}: {sections}')
    return {'split': split, 'family': 'website', 'source': 'make_site_kinds', 'language': 'html', 'group': group, 'kind': site['kind'],
            'asked': asked, 'features': sections, 'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': reply}]}


def build(seed=2471, kind_first=False):
    rng = random.Random(seed)
    every = sites()
    train = [s for s in every if s['kind'] not in HELD_OUT]
    held = [s for s in every if s['kind'] in HELD_OUT]
    assert len(held) == len(HELD_OUT), sorted(HELD_OUT - {s['kind'] for s in held})
    rows = []
    for split, pool, wanted in (('train', train, TRAIN_EXAMPLES), ('validation', held, VALIDATION_EXAMPLES)):
        made, seen = 0, set()
        while made < wanted:
            row = example(rng.choice(pool), rng, split, kind_first)
            key = row and row['messages'][0]['content'] + row['messages'][1]['content']
            if row and key not in seen:
                seen.add(key)
                rows.append(row)
                made += 1
    return rows


if __name__ == '__main__':
    v2 = 'v2' in sys.argv[1:]  # v2 (Cide 4.8): replies to a generic ask say the kind before the name
    rows = build(kind_first=v2)
    destination = ROOT / ('data/site-kinds-v2.jsonl' if v2 else 'data/site-kinds-v1.jsonl')
    destination.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    sizes = sorted(len(r['messages'][0]['content']) + len(r['messages'][1]['content']) for r in rows)
    train = [r for r in rows if r['split'] == 'train']
    print(f'{destination}: {len(train):,} training rows, {len(rows) - len(train)} validation; characters median {sizes[len(sizes) // 2]:,}, longest {sizes[-1]:,}')
