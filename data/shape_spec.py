"""How a request describes an object. A family asks its Spec for each size and option; the Spec decides whether the request
mentions it and keeps the words and the numbers in step. `held` selects wordings the training data never sees."""

WORDS = {
    'tall': {'train': ['{v} mm tall', '{v}mm tall', '{v} mm high', '{cm} cm tall', '{cm}cm tall', 'height {v} mm', '{v} millimeters tall', '{cm} centimeters tall', '{v}mm high', '{cm} cm high', 'about {v} mm tall', 'around {cm} cm tall', 'roughly {v} mm high', 'that is {v} mm tall', 'which is {cm} cm tall', '{v} mm height', 'at {cm} cm tall'],
             'held': ['standing {v} mm', 'about {cm} cm in height', '{v} mm in height'], 'adjectives': ('tall', 'short')},
    'wide': {'train': ['{v} mm wide', '{v}mm wide', '{v} mm across', '{v} mm diameter', 'diameter {v} mm', '{cm} cm wide', '{cm}cm across', 'width {v} mm', '{v}mm diameter', '{cm} cm across', 'about {v} mm wide', 'around {cm} cm wide', 'roughly {v} mm across', 'that is {v} mm wide', 'which is {cm} cm wide', '{v} mm width', 'at {cm} cm wide'],
             'held': ['{cm} cm in width', 'measuring {v} mm across', '{v} mm in diameter'], 'adjectives': ('wide', 'narrow')},
    'long': {'train': ['{v} mm long', '{v}mm long', '{cm} cm long', 'length {v} mm', '{v} millimeters long', '{cm}cm long', '{cm} centimeters long', 'about {v} mm long', 'around {cm} cm long', 'roughly {v} mm long', 'that is {v} mm long', 'which is {cm} cm long', '{v} mm length', 'at {cm} cm long'],
             'held': ['{cm} cm in length', 'measuring {v} mm long', '{v} mm in length'], 'adjectives': ('long', 'short')},
    'thick': {'train': ['{v} mm thick', '{v}mm thick', 'thickness {v} mm'], 'held': ['with a thickness of {v}mm'], 'adjectives': ('thick', 'thin')},
    'wall': {'train': ['with {v} mm walls', '{v} mm wall', 'wall thickness {v} mm', '{v}mm walls'], 'held': ['with walls {v}mm thick'], 'adjectives': None},
    'bore': {'train': ['with a {d} mm bore', 'with a {d} mm hole', '{d}mm shaft hole', '{d} mm bore', 'with a {d}mm center hole'], 'held': ['for a {d} mm axle'], 'adjectives': None},
}
# A measurement with no word for which way, used only where an object has a single overall size.
BARE = ['{v} mm', '{v}mm', '{cm} cm', '{cm}cm', '{v} millimeters', '{cm} centimeters', 'size {v} mm']
BIG = {'train': [('big', 1.5), ('large', 1.5), ('huge', 2), ('giant', 2.5)], 'held': [('oversized', 1.5), ('massive', 2)]}
SMALL = {'train': [('small', 0.6), ('little', 0.6), ('tiny', 0.35), ('mini', 0.5)], 'held': [('miniature', 0.5), ('wee', 0.5)]}
WORD_LIST = 'KANI CIDE KELUS SAM ALEX MIA LEO ZOE MAX EMMA NOAH LILY JACK ANNA OMAR MAYA LUCA NINA RYAN SARA TOM ELLA IVAN RUBY OTTER SEAL HOME OFFICE GARAGE TOOLS MOM DAD BOSS BASIL MINT TOMATO HELLO WELCOME OPEN LOVE HERO STAR KING TEAM CLUB BEST 2026 42 007'.split()
HELD_WORDS = 'DANA RIVER PEPPER THYME KITCHEN YUKI PABLO 1999'.split()
SAYS = {'train': ['that says {w}', 'with the text {w}', 'saying {w}', 'with {w} on it', 'with the name {w}', 'that reads {w}', 'with the word {w}', 'with "{w}" on it', 'with text "{w}"', 'that says "{w}"'],
        'held': ['printed with {w}', 'engraved {w}', 'labeled {w}']}


class Spec:
    def __init__(self, r, held=False):
        self.r, self.held = r, held
        self.adjectives, self.tails, self.asked, self.fit = [], [], {}, None

    def _say(self, phrase):
        (self.tails if phrase.split()[0] in ('with', 'without', 'on', 'and', 'for', 'no', 'that', 'saying', 'made', 'printed', 'engraved', 'labeled', 'standing', 'about', 'measuring', 'height', 'width', 'length', 'diameter', 'thickness', 'wall')
         or any(ch.isdigit() for ch in phrase) else self.adjectives).append(phrase)

    def pick(self, *options):
        """A choice the request does not mention: mostly the usual one, so programs stay predictable."""
        return options[0] if self.r.random() < 0.7 else self.r.choice(options)

    def _value(self, low, high, step):
        count = int(round((high - low) / step))
        value = low + step * self.r.randint(0, count)
        return round(value, 2)

    def _measure(self, label, value, bare=False):
        words = WORDS[label]['held' if self.held else 'train']
        phrase = self.r.choice(BARE if bare and not self.held and self.r.random() < 0.3 else words)
        cm = value / 10
        cm_text = str(int(cm)) if cm == int(cm) else f'{cm:g}'
        value_text = str(int(value)) if value == int(value) else f'{value:g}'
        double = value * 2
        self._say(phrase.format(v=value_text, cm=cm_text, d=str(int(double)) if double == int(double) else f'{double:g}'))
        self.asked[label] = value

    def size(self, label, low, high, step, words='default', **_):
        """One measurement of its own: usually the middle of the range unless the request says otherwise."""
        middle = low + step * round((high - low) / step / 2)
        adjectives = WORDS[label]['adjectives'] if words == 'default' else words
        roll = self.r.random()
        if roll < 0.45:
            value = self._value(low, high, step)
            self._measure(label, value)
            return value
        if roll < 0.62 and adjectives:
            quarter = max(1, int((high - low) / step / 4))
            if self.r.random() < 0.5:
                self._say(adjectives[0])
                return round(high - step * self.r.randint(0, quarter), 2)
            self._say(adjectives[1])
            return round(low + step * self.r.randint(0, quarter), 2)
        return round(middle, 2)

    def overall(self, label, low, high, step, words='default', **_):
        """The one size of a fixed-proportion object. The numbers stay the same and a `fit` line scales the whole thing."""
        base = low + step * round((high - low) / step / 2)
        axis = 'z' if label == 'tall' else 'xy'
        roll = self.r.random()
        if roll < 0.4:
            value = self._value(low, high, step)
            self._measure(label, value, bare=True)
            self.fit = (axis, value)
        elif roll < 0.55:
            self._adjective_scale(axis, base)
        return base

    def _adjective_scale(self, axis, base):
        table = (BIG if self.r.random() < 0.5 else SMALL)['held' if self.held else 'train']
        word, factor = self.r.choice(table)
        self.adjectives.append(word)
        self.fit = (axis, round(base * factor / 5) * 5 or 5)

    def scale(self, _=1):
        """Characters and animals are always drawn the same size in the program; a request for a size becomes `fit`."""
        roll = self.r.random()
        if roll < 0.35:
            label, axis = self.r.choice([('tall', 'z'), ('tall', 'z'), ('long', 'xy')])
            value = self._value(30, 200, 5)
            self._measure(label, value)
            self.fit = (axis, value)
        elif roll < 0.5:
            self._adjective_scale('z', 80)
        return 1

    def count(self, name, low, high, default, phrases, always=0.45):
        if phrases and self.r.random() < always:
            value = self.r.randint(low, high)
            self._say(self.r.choice(phrases).format(value))
            self.asked[name] = value
            return value
        return default

    def yes(self, name, chance, phrases):
        if self.r.random() < chance:
            self._say(self.r.choice(phrases))
            self.asked[name] = True
            return True
        return False

    def no(self, name, chance, phrases):
        if self.r.random() < chance:
            self._say(self.r.choice(phrases))
            self.asked[name] = False
            return True
        return False

    def choice(self, name, options, chance):
        """options: value -> words that ask for it, or None for the usual choice nobody needs to ask for."""
        named = [value for value, words in options.items() if words]
        default = next((value for value, words in options.items() if not words), None)
        if self.r.random() < chance or default is None:
            value = self.r.choice(named)
            self._say(self.r.choice(options[value]))
            self.asked[name] = value
            return value
        return default

    def text(self):
        word = self.r.choice(HELD_WORDS if self.held else WORD_LIST)
        phrases = SAYS['held' if self.held else 'train']
        self.tails.append(self.r.choice(phrases).format(w=word if self.r.random() < 0.6 else word.lower().capitalize()))
        self.asked['text'] = word
        return word

    def fit_line(self):
        if not self.fit:
            return []
        value = self.fit[1]
        return [f'fit {self.fit[0]} {int(value) if value == int(value) else value}']
