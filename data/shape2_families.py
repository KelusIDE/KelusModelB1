"""Kani Shape 2: painted shape programs (materials with PBR finishes) for game-ready .glb models.

Two sources, both written here (no outside data set or model):
  - every Shape 1 kind (data/shape_families.py), painted: its `# part` labels choose a material role (wheels rubber,
    windows glass, handles accent, ...) and the request's colour, if any, sets the main paint;
  - detailed game-asset kinds written with materials from the start (GAME below): cartoon vehicles with faces, props,
    food, nature and pickups, shaped from smooth soft blocks, lathes and eggs.
The language, including `mat`, `use` and `paint`, is described at the top of web/src/shape/engine.mjs.
Front is -Y, up is +Z (glTF export turns that into +Z forward, +Y up).
"""
import math
import re

from shape_families import FAMILIES, P, add, ball, cut, egg, flat, limb, minus, n, part, soft  # noqa: F401

# ------------------------------------------------------------------------------------------------ colours and finishes
# request word -> engine colour name (web/src/shape/engine.mjs COLORS)
COLOR_WORDS = {
    'red': 'red', 'blue': 'blue', 'green': 'green', 'yellow': 'yellow', 'orange': 'orange', 'purple': 'purple', 'pink': 'pink',
    'black': 'black', 'white': 'white', 'grey': 'grey', 'gray': 'gray', 'brown': 'brown', 'gold': 'gold', 'silver': 'silver',
    'teal': 'teal', 'cyan': 'cyan', 'navy': 'navy', 'navy blue': 'navy', 'dark blue': 'navy', 'light blue': 'sky', 'sky blue': 'sky',
    'maroon': 'maroon', 'lime': 'lime', 'lime green': 'lime', 'dark green': 'forest', 'forest green': 'forest', 'mint': 'mint',
    'lavender': 'lavender', 'violet': 'violet', 'magenta': 'magenta', 'beige': 'beige', 'cream': 'cream', 'crimson': 'crimson',
    'scarlet': 'scarlet', 'copper': 'copper', 'bronze': 'bronze', 'brass': 'brass', 'coral': 'coral', 'peach': 'peach',
    'tan': 'tan', 'olive': 'olive', 'charcoal': 'charcoal', 'ivory': 'ivory', 'rose': 'rose', 'amber': 'amber', 'emerald': 'emerald',
    'ruby': 'ruby', 'sapphire': 'sapphire', 'cobalt': 'cobalt', 'steel': 'steel', 'turquoise': 'teal', 'hot pink': 'magenta',
}
# request word -> (finish, colour or None)
FINISH_WORDS = {
    'shiny': ('gloss', None), 'glossy': ('gloss', None), 'matte': ('matte', None), 'metallic': ('metallic', None),
    'chrome': ('chrome', 'silver'), 'golden': ('metal', 'gold'), 'wooden': ('wood', 'wood'), 'plastic': ('plastic', None),
    'glass': ('glass', 'glass'), 'glowing': ('glow', None), 'rubber': ('rubber', None), 'stone': ('stone', 'stone'),
    'ceramic': ('ceramic', None), 'porcelain': ('ceramic', 'white'), 'metal': ('metal', 'steel'), 'iron': ('metal', 'iron'),
    'leather': ('leather', 'brown'), 'neon': ('glow', None), 'candy': ('gloss', None), 'satin': ('paint', None),
}


class Look:
    """What the request says about colour and finish, and the paint pots a program declares."""

    def __init__(self, r, color=None, finish=None, finish_color=None):
        self.r, self.color, self.finish, self.finish_color = r, color, finish, finish_color
        self.mats, self.order, self.current = {}, [], None

    def main(self, *choices):
        """The main colour: the asked one, else a pick from choices."""
        return self.color or self.finish_color or self.r.choice(choices)

    def main_finish(self, default):
        return self.finish or default

    def mat(self, name, color, finish, **extra):
        if name not in self.mats:
            self.mats[name] = (color, finish, extra)
            self.order.append(name)
        return name

    def use(self, name):
        if self.current == name:
            return []
        self.current = name
        return [f'use {name}']

    def header(self):
        out = []
        for name in self.order:
            color, finish, extra = self.mats[name]
            words = ['mat', name, color, finish] + [f'{k}={n(v) if not isinstance(v, str) else v}' for k, v in extra.items()]
            out.append(' '.join(words))
        return out


def contrast(r, main, *, light=('white', 'cream', 'yellow', 'gold'), dark=('navy', 'charcoal', 'black', 'maroon')):
    """An accent colour that stands out against the main one."""
    pale = {'white', 'cream', 'ivory', 'yellow', 'lemon', 'beige', 'sand', 'silver', 'sky', 'mint', 'lavender', 'peach', 'pink', 'snow', 'ice', 'glass', 'gold'}
    pool = [c for c in (dark if main in pale else light) if c != main]
    return r.choice(pool)


# ------------------------------------------------------------------------------------------------ painting Shape 1 kinds
ROLE_RULES = [
    ('tire', r'\b(tires?|tyres?|wheels?|tracks?|treads?)\b'),
    ('glass', r'\b(windows?|windshield|glass|lens(es)?|screen|porthole|visor|canopy glass|bulb)\b'),
    ('dark', r'\b(eyes?|pupils?|nostrils?|mouth|smile|holes?|slots?|pips?|spots|stripes? dark|buttons? dark|eyebrows?)\b'),
    ('metal', r'\b(hub|rims?|axles?|spokes?|bolts?|screws?|nuts?|hinges?|springs?|chains?|blades?|exhaust|nozzles?|engines?|gears?|teeth|pins?|rivets?|antennas?|barrel|muzzle|hook|clip|shaft|rod)\b'),
    ('roof', r'\b(roofs?|chimney|dome|spire|cap of tower|tiles?)\b'),
    ('door', r'\b(doors?|shutters?|gate|hatch)\b'),
    ('leaf', r'\b(leaves|leaf|canopy|crown|foliage|grass|bush(es)?|needles|petals?|blossoms?|flowers?)\b'),
    ('bark', r'\b(trunk|branch(es)?|stems?|stalks?|bark|logs?|twigs?)\b'),
    ('glow', r'\b(flames?|fire|lights?|lamps?|glow|candle flame|beam)\b'),
    ('water', r'\b(water|pond|pool|liquid)\b'),
    ('accent', r'\b(handles?|knobs?|grips?|straps?|lids?|caps?|buttons?|trim|stripes?|bands?|flags?|sails?|ribbons?|bows?|text|letters?|labels?|logos?|stars?|crest|emblem|guard|pommel|beak|bill|horns?|tail|fins|wings?|ears?|nose|tongue|collar|bell|hat|scarf)\b'),
    ('second', r'\b(base|stands?|foot|feet|legs?|pedestal|platform|plinth|frame|brackets?|posts?|poles?|mast|seat|cushion|body2|rails?|deck|hull bottom|belly|sole|socket|holder|tray|saucer|plate)\b'),
]
GROUP_LOOK = {
    # group: (main colours, main finish, second colours, second finish)
    'basic': (('red', 'blue', 'green', 'yellow', 'orange', 'purple', 'teal', 'pink', 'white'), 'gloss', ('white', 'grey'), 'gloss'),
    'animal': (('orange', 'brown', 'grey', 'white', 'tan', 'yellow', 'pink', 'black'), 'matte', ('cream', 'white', 'tan'), 'matte'),
    'building': (('cream', 'white', 'beige', 'sand', 'stone', 'tan'), 'paint', ('stone', 'slate', 'grey'), 'stone'),
    'character': (('blue', 'red', 'silver', 'green', 'yellow', 'purple', 'white'), 'plastic', ('grey', 'white', 'charcoal'), 'plastic'),
    'furniture': (('wood', 'oak', 'walnut', 'white', 'black', 'grey'), 'wood', ('walnut', 'charcoal', 'oak'), 'wood'),
    'game': (('white', 'black', 'red', 'blue', 'gold', 'ivory'), 'gloss', ('black', 'white', 'charcoal'), 'gloss'),
    'home': (('white', 'teal', 'blue', 'red', 'yellow', 'mint', 'pink', 'grey', 'cream'), 'ceramic', ('white', 'grey', 'charcoal'), 'plastic'),
    'mechanical': (('steel', 'iron', 'brass', 'copper', 'silver', 'bronze'), 'metal', ('iron', 'steel', 'charcoal'), 'metal'),
    'nature': (('green', 'leaf', 'grass', 'stone', 'brown', 'pink', 'yellow'), 'matte', ('bark', 'brown', 'stone'), 'matte'),
    'tag': (('red', 'blue', 'green', 'yellow', 'orange', 'purple', 'black', 'white', 'teal'), 'gloss', ('white', 'black'), 'gloss'),
    'tool': (('red', 'orange', 'yellow', 'blue', 'black', 'steel'), 'plastic', ('steel', 'iron', 'black'), 'metal'),
    'vehicle': (('red', 'blue', 'yellow', 'orange', 'green', 'white', 'black', 'silver', 'teal', 'purple'), 'gloss', ('white', 'grey', 'charcoal', 'black'), 'gloss'),
    'vessel': (('white', 'teal', 'blue', 'cream', 'terracotta', 'grey', 'mint', 'red', 'yellow', 'black'), 'ceramic', ('white', 'charcoal'), 'ceramic'),
    'weapon': (('steel', 'silver', 'iron'), 'metal', ('brown', 'walnut', 'black'), 'leather'),
    'wear': (('black', 'brown', 'navy', 'red', 'grey', 'white', 'tan'), 'fabric', ('black', 'tan', 'white'), 'leather'),
}
# kinds whose usual look is not their group's
KIND_LOOK = {
    'duck': ('yellow',), 'rubber_duck': ('yellow',), 'pig': ('pink',), 'frog': ('green', 'lime'), 'elephant': ('grey',), 'bear': ('brown', 'tan'),
    'penguin': ('black', 'charcoal'), 'turtle': ('green', 'olive'), 'fish': ('orange', 'blue', 'yellow'), 'bunny': ('white', 'grey', 'tan'),
    'rabbit': ('white', 'grey', 'tan'), 'snowman': ('snow',), 'tree': ('green', 'leaf', 'forest'), 'pine_tree': ('forest', 'green'),
    'cactus': ('green', 'forest'), 'rock': ('stone', 'grey', 'slate'), 'pumpkin': ('orange',), 'apple': ('red', 'green'),
    'strawberry': ('red',), 'mushroom': ('red', 'brown', 'tan'), 'heart': ('red', 'pink', 'crimson'), 'star': ('yellow', 'gold'),
    'moon': ('cream', 'yellow', 'silver'), 'lightning_bolt': ('yellow', 'gold'), 'robot': ('silver', 'steel', 'blue', 'white'),
    'chess_king': ('white', 'black', 'ivory'), 'chess_queen': ('white', 'black', 'ivory'), 'chess_pawn': ('white', 'black', 'ivory'),
    'coin': ('gold',), 'trophy': ('gold',), 'crown': ('gold',), 'ring': ('gold', 'silver'), 'key': ('brass', 'gold', 'silver'),
    'cloud': ('white', 'snow', 'sky'), 'owl': ('brown', 'tan'), 'whale': ('blue', 'navy', 'slate'), 'snail': ('tan', 'peach'),
    'dino': ('green', 'lime', 'teal'), 'sauropod': ('green', 'olive', 'teal'), 'dragon': ('green', 'red', 'purple', 'emerald'),
    'snake': ('green', 'lime', 'yellow'), 'octopus': ('purple', 'pink', 'coral'), 'mouse': ('grey', 'white', 'tan'), 'dog': ('brown', 'tan', 'white', 'black'),
    'cat': ('orange', 'grey', 'black', 'white'), 'ghost': ('white', 'snow'), 'skull': ('ivory', 'white'), 'gingerbread': ('brown', 'tan'),
    'monster': ('green', 'purple', 'blue', 'orange'), 'alien': ('lime', 'green', 'grey'), 'igloo': ('snow', 'ice'), 'tent': ('orange', 'green', 'red', 'yellow'),
    'lighthouse': ('white', 'red'), 'windmill': ('cream', 'white', 'wood'), 'temple': ('sand', 'stone', 'white'), 'castle': ('stone', 'grey', 'sand'),
    'tower': ('stone', 'grey'), 'skyscraper': ('steel', 'glass', 'slate'), 'bridge': ('red', 'steel', 'stone'), 'palm': ('leaf', 'green'),
    'flower': ('pink', 'red', 'yellow', 'violet', 'white'), 'leaf': ('green', 'leaf', 'orange'), 'gem': ('ruby', 'sapphire', 'emerald', 'violet'),
    'crystal': ('violet', 'cyan', 'pink'), 'pine': ('forest',), 'submarine': ('yellow', 'navy', 'red'), 'tank': ('olive', 'forest', 'tan'),
    'train': ('red', 'navy', 'forest', 'black'), 'bus': ('yellow', 'red', 'blue'), 'boat': ('white', 'red', 'blue', 'wood'),
    'medal': ('gold', 'silver', 'bronze'), 'pencil': ('yellow',), 'barrel': ('oak', 'wood'), 'teapot': ('white', 'teal', 'red', 'cream'),
    'pawn': ('white', 'black', 'ivory'), 'bishop': ('white', 'black', 'ivory'), 'rook': ('white', 'black', 'ivory'), 'queen': ('white', 'black', 'ivory'),
    'king': ('white', 'black', 'ivory'), 'knight': ('white', 'black', 'ivory'), 'die': ('white', 'red'), 'bell': ('gold', 'brass', 'silver'),
    'candle_holder': ('brass', 'silver', 'white'), 'hourglass': ('wood', 'brass'), 'axe': ('steel',), 'finger_ring': ('gold', 'silver'),
    'bracelet': ('gold', 'silver', 'teal', 'red'), 'spring': ('steel', 'silver'), 'propeller': ('steel', 'brass', 'red'),
}
METAL_COLORS = {'gold', 'silver', 'steel', 'iron', 'brass', 'copper', 'bronze'}


def role_of(label):
    for role, pattern in ROLE_RULES:
        if re.search(pattern, label):
            return role
    return 'main'


def paint_shape1(lines, kind, group, look, r):
    """A Shape 1 program with materials: the main paint follows the request, parts follow their labels."""
    main_choices, main_finish, second_choices, second_finish = GROUP_LOOK.get(group, GROUP_LOOK['basic'])
    main = look.main(*KIND_LOOK.get(kind, main_choices))
    finish = look.main_finish('metal' if main in METAL_COLORS and main_finish in ('gloss', 'plastic', 'paint', 'ceramic') else main_finish)
    if main == 'glass':
        finish = 'glass'
    second = r.choice([c for c in second_choices if c != main] or ['white'])
    pots = {
        'main': ('main', main, finish), 'second': ('base', second, second_finish), 'accent': ('accent', contrast(r, main), 'gloss'),
        'tire': ('rubber', 'black', 'rubber'), 'glass': ('glass', r.choice(['sky', 'glass', 'ice']), 'glass'),
        'dark': ('dark', 'black' if main not in ('black', 'charcoal') else 'white', 'gloss'), 'metal': ('metal', r.choice(['steel', 'silver']), 'metal'),
        'roof': ('roof', r.choice(['red', 'maroon', 'slate', 'brown', 'navy', 'forest']), 'matte'), 'door': ('door', r.choice(['walnut', 'wood', 'oak', 'red', 'navy']), 'wood'),
        'leaf': ('leaf', main if kind in ('tree', 'pine_tree', 'bush', 'plant') else r.choice(['leaf', 'green', 'forest', 'grass']), 'matte'),
        'bark': ('bark', r.choice(['bark', 'brown', 'walnut']), 'wood'), 'glow': ('glow', r.choice(['yellow', 'amber', 'orange', 'fire']), 'glow'),
        'water': ('water', 'water', 'glass'),
    }

    def declare(role):
        name, color, fin = pots[role]
        return look.mat(name, color, fin)
    head, body, current = [], [], None
    for i, line in enumerate(lines):
        if i == 0 and line.startswith('# '):
            head.append(line)
            continue
        if line.startswith('# '):
            body.append(line)
            name = declare(role_of(line[2:].strip().lower()))
            if current != name:
                body.append(f'use {name}')
                current = name
            continue
        if current is None and line.split()[0] in ('add', 'soft'):
            name = declare('main')
            body.append(f'use {name}')
            current = name
        body.append(line)
    return head + look.header() + body


# ------------------------------------------------------------------------------------------------ geometry helpers
def V(x, y, z):
    return (x, y, z)


def unit(x, y, z):
    length = math.sqrt(x * x + y * y + z * z) or 1
    return (x / length, y / length, z / length)


def along(c, d, distance):
    return (c[0] + d[0] * distance, c[1] + d[1] * distance, c[2] + d[2] * distance)


def face(look, center, radius, mood='happy', front=(0, -1, 0), eye_color='black', spread=0.42, height=0.25, size=1.0, mouth=True, brows=None):
    """Cartoon eyes (and brows and a mouth) on a round surface: center/radius of the head or nose, facing `front`."""
    fx, fy, fz = front
    side = (-fy, fx, 0) if abs(fz) < 0.9 else (1, 0, 0)  # sideways, horizontal
    out = []
    look.mat('eyewhite', 'white', 'gloss')
    look.mat('pupil', eye_color, 'gloss')
    look.mat('ink', 'black', 'gloss')
    eyes = []
    for sign in (-1, 1):
        d = unit(fx + side[0] * spread * sign, fy + side[1] * spread * sign, fz + height)
        eyes.append(d)
    out += look.use('eyewhite')
    for d in eyes:
        out.append(add('ball', radius * 0.24 * size, at=along(center, d, radius * 0.86)))
    out += look.use('pupil')
    for d in eyes:
        out.append(add('ball', radius * 0.13 * size, at=along(center, d, radius * 0.86 + radius * 0.16 * size)))
    out += look.use('ink')
    for d in eyes:
        out.append(add('ball', radius * 0.065 * size, at=along(center, d, radius * 0.86 + radius * 0.26 * size)))
    if brows is None:
        brows = mood == 'angry'
    if brows:
        for sign in (-1, 1):
            inner = unit(fx + side[0] * spread * 0.45 * sign, fy + side[1] * spread * 0.45 * sign, fz + height + (0.28 if mood != 'angry' else 0.2))
            outer = unit(fx + side[0] * spread * 1.45 * sign, fy + side[1] * spread * 1.45 * sign, fz + height + (0.28 if mood != 'angry' else 0.42))
            a, b = along(center, inner, radius * 1.03), along(center, outer, radius * 1.0)
            out.append(add('pipe', P(*a), P(*b), r=radius * 0.05))
    if mouth:
        d = unit(fx, fy, fz - 0.42)
        c = along(center, d, radius * 0.98)
        if mood == 'angry':
            out += look.use('eyewhite')
            out.append(f'paint egg {n(radius * 0.36)} {n(radius * 0.36)} {n(radius * 0.13)} at {n(c[0])} {n(c[1])} {n(c[2])}')
            out += look.use('ink')
            out.append(f'paint box {n(radius * 0.8)} {n(radius * 0.8)} {n(radius * 0.022)} at {n(c[0])} {n(c[1])} {n(c[2] - radius * 0.011)}')
        else:
            out += look.use('ink')
            a = along(center, unit(fx + side[0] * 0.3, fy + side[1] * 0.3, fz - 0.3), radius * 1.0)
            m = along(center, unit(fx, fy, fz - 0.45), radius * 1.0)
            b = along(center, unit(fx - side[0] * 0.3, fy - side[1] * 0.3, fz - 0.3), radius * 1.0)
            out.append(add('pipe', P(*a), P(*m), P(*b), r=radius * 0.04))
    return out


# ------------------------------------------------------------------------------------------------ detailed game kinds
GAME = {}


def game(*names, held=(), group='game asset'):
    def register(fn):
        GAME[fn.__name__] = {'fn': fn, 'names': names, 'held': held, 'group': group}
        return fn
    return register


MOODS = {'happy': ['happy', 'smiling', 'cute', 'friendly'], 'angry': ['angry', 'grumpy', 'mad', 'mean looking', 'fierce']}


def mood_of(s):
    return s.choice('mood', {'happy': MOODS['happy'], 'angry': MOODS['angry'], None: None}, 0.35) or s.r.choice(['happy', 'happy', 'angry'])


@game('cartoon plane', 'cartoon airplane', 'toy plane', 'propeller plane', 'prop plane', 'biplane', 'stunt plane', held=('cartoon aeroplane',), group='vehicle')
def cartoon_plane(s, look):
    L = 200
    R = 30
    zc = 62
    faces = s.yes('face', 0.45, ['with a face', 'with eyes', 'with a cartoon face']) or s.r.random() < 0.4
    mood = mood_of(s) if faces else None
    blades = s.count('blades', 2, 4, 2, ['with {} propeller blades', '{} blade propeller'], always=0.2)
    stripes = not s.no('stripes', 0.12, ['without stripes', 'no stripes', 'plain'])
    main = look.main('red', 'blue', 'yellow', 'orange', 'green', 'teal', 'purple', 'white', 'crimson')
    trim = contrast(s.r, main, light=('gold', 'white', 'yellow', 'cream'))
    yn = -0.36 * L  # nose centre
    tip = yn - R
    out = []
    look.mat('body', main, look.main_finish(s.r.choice(['metallic', 'gloss', 'metallic'])))
    if stripes:
        look.mat('stripe', trim, 'metallic')
    out += [part('fuselage')] + look.use('body') + soft(12, ball(R, at=(0, yn, zc)), limb((0, yn, zc), R * 0.97, (0, 0.5 * L, zc + 0.05 * L), R * 0.27))
    out += [part('wings'), add('egg', 0.58 * L, 0.17 * L, 5, at=(0, -0.12 * L, zc - R * 0.3))]
    out += [part('tail'), add('egg', 0.21 * L, 0.085 * L, 3.5, at=(0, 0.47 * L, zc + 0.05 * L)),
            add('egg', 3.5, 0.1 * L, 0.15 * L, rot=(-15, 0, 0), at=(0, 0.46 * L, zc + 0.11 * L))]
    if stripes:
        out += [part('stripes')] + look.use('stripe') + [
            f'paint cyl {n(R * 1.6)} {n(0.045 * L)} rot 90 0 0 at 0 {n(0.26 * L)} {n(zc)}',
            f'paint tube {n(R * 0.95)} {n(R * 0.72)} {n(R * 1.4)} rot 90 0 0 at 0 {n(yn - R * 0.2)} {n(zc)}',
            f'paint tube {n(R * 0.5)} {n(R * 0.3)} {n(R * 1.4)} rot 90 0 0 at 0 {n(yn - R * 0.2)} {n(zc)}',
            f'paint egg 3 {n(0.06 * L)} {n(0.035 * L)} rot -15 0 0 at 0 {n(0.46 * L)} {n(zc + 0.22 * L)}']
    look.mat('steel', 'silver', 'chrome')
    look.mat('prop', s.r.choice(['white', 'cream', 'silver']), 'gloss')
    out += [part('spinner')] + look.use('steel') + [add('cyl', R * 0.32, R * 0.5, top=R * 0.06, rot=(90, 0, 0), at=(0, tip + R * 0.15, zc))]
    out += [part('propeller')] + look.use('prop')
    for i in range(blades):
        angle = 180 * i / blades
        out.append(add('egg', R * 0.1, R * 0.16, R * 1.1, rot=(0, angle, 0), at=(0, tip - R * 0.12, zc)))
    out += look.use('body') + [f'paint ball {n(R * 0.24)} at 0 {n(tip - R * 0.12)} {n(zc + R * 1.0)}', f'paint ball {n(R * 0.24)} at 0 {n(tip - R * 0.12)} {n(zc - R * 1.0)}']
    look.mat('trim', 'charcoal', 'gloss')
    look.mat('seat', s.r.choice(['brown', 'tan', 'chocolate']), 'leather')
    out += [part('cockpit'), cut('ball', R * 0.5, at=(0, 0.02 * L, zc + R * 0.9))] + look.use('trim') + [add('ring', R * 0.5, R * 0.1, at=(0, 0.02 * L, zc + R * 0.86))]
    out += look.use('seat') + [add('egg', R * 0.4, R * 0.4, R * 0.32, at=(0, 0.04 * L, zc + R * 0.5))]
    if faces:
        out += [part('face')] + face(look, (0, yn, zc), R * 1.02, mood=mood, front=(0, -0.55, 0), spread=1.0, height=0.3, size=1.5, eye_color=s.r.choice(['violet', 'blue', 'black', 'green']))
    look.mat('tire', 'black', 'rubber')
    out += [part('landing gear')] + look.use('steel') + [add('pipe', P(R * 0.45, -0.12 * L, zc - R * 0.6), P(R * 0.85, -0.15 * L, zc - R * 1.6), r=2.4, mirror='x'),
                                                         add('egg', R * 0.22, R * 0.42, R * 0.34, at=(R * 0.85, -0.15 * L, zc - R * 1.65), mirror='x')]
    out += look.use('tire') + [add('cyl', R * 0.3, R * 0.2, rot=(0, 90, 0), at=(R * 0.86, -0.15 * L, R * 0.31), mirror='x')]
    return out


@game('cartoon car', 'toy car', 'cute car', 'little car', 'cartoon vehicle', 'beetle car', held=('cartoon automobile',), group='vehicle')
def cartoon_car(s, look):
    L, W, wr = 200, 110, 26
    faces = s.yes('face', 0.4, ['with a face', 'with eyes', 'with a cartoon face']) or s.r.random() < 0.35
    mood = mood_of(s) if faces else None
    main = look.main('red', 'blue', 'yellow', 'orange', 'green', 'teal', 'mint', 'pink', 'purple', 'white')
    look.mat('body', main, look.main_finish(s.r.choice(['gloss', 'metallic'])))
    look.mat('glass', s.r.choice(['sky', 'navy', 'charcoal', 'cyan']), 'gloss')  # tinted, opaque: a toy car's windows
    look.mat('tire', 'black', 'rubber')
    look.mat('hub', 'silver', 'chrome')
    out = [part('body')] + look.use('body') + [add('box', W, L, 46, round=18, at=(0, 0, 20)), add('egg', W * 0.42, L * 0.27, 36, at=(0, 12, 66))]
    if s.r.random() < 0.5:
        look.mat('stripe', contrast(s.r, main), 'gloss')
        out += [part('stripe')] + look.use('stripe') + [f'paint box 22 {n(L + 10)} 120 at 0 0 0'] + look.use('body')
    out += [part('wheel arches'), cut('cyl', wr + 5, W + 4, rot=(0, 90, 0), at=(-W / 2 - 2, -L * 0.3, wr)), cut('cyl', wr + 5, W + 4, rot=(0, 90, 0), at=(-W / 2 - 2, L * 0.3, wr))]
    out += [part('windows')] + look.use('glass') + [f'paint egg {n(W * 0.44)} {n(L * 0.29)} 18 at 0 12 86'] + look.use('body') + [f'paint box {n(W + 4)} 5 60 at 0 14 66']
    out += [part('wheels')] + look.use('tire') + [add('cyl', wr, 18, rot=(0, 90, 0), at=(W / 2 - 16, y, wr), mirror='x') for y in (-L * 0.3, L * 0.3)]
    out += look.use('hub') + [add('cyl', wr * 0.5, 4, top=wr * 0.35, rot=(0, 90, 0), at=(W / 2 + 1, y, wr), mirror='x') for y in (-L * 0.3, L * 0.3)]
    out += [part('bumpers'), add('box', W * 0.94, 10, 12, round=5, at=(0, -L / 2, 24)), add('box', W * 0.94, 10, 12, round=5, at=(0, L / 2, 24))]
    if faces:
        out += [part('face')] + face(look, (0, -L / 2 + 40, 44), 40, mood=mood, front=(0, -1, 0), spread=0.6, height=0.0, size=0.95)
    else:
        look.mat('light', s.r.choice(['lemon', 'cream', 'white']), 'glow')
        out += [part('headlights')] + look.use('light') + [add('ball', 10, at=(W * 0.3, -L / 2 + 2, 48), mirror='x')]
    return out


@game('rocket', 'cartoon rocket', 'space rocket', 'toy rocket', 'rocket ship', held=('retro rocket',), group='vehicle')
def rocket2(s, look):
    h, r = 260, 34
    fins = s.count('fins', 3, 4, s.pick(3, 4), ['with {} fins', '{} fins'], always=0.3)
    main = look.main('white', 'silver', 'red', 'cream', 'blue', 'yellow')
    trim = contrast(s.r, main, light=('red', 'blue', 'orange', 'teal'), dark=('red', 'navy', 'teal', 'orange'))
    look.mat('body', main, look.main_finish('gloss' if main not in ('silver',) else 'metallic'))
    look.mat('trim', trim, 'gloss')
    look.mat('glass', 'sky', 'glass')
    look.mat('metal', 'steel', 'metal')
    look.mat('flame', s.r.choice(['orange', 'fire', 'amber']), 'glow')
    out = [part('body')] + look.use('body') + [add('lathe', P(r * 0.75, 30), P(r, 70), P(r * 1.02, 150), P(r * 0.7, 220), P(0, h))]
    out += [part('nose')] + look.use('trim') + [f'paint cyl {n(r * 1.2)} {n(h * 0.2)} at 0 0 {n(h * 0.8)}', f'paint cyl {n(r * 1.2)} 10 at 0 0 120']
    out += [part('fins'), add('shape', P(0, 0), P(r * 1.25, -25), P(r * 1.15, 18), P(0, 70), 7, edge=2.5, rot=(90, 0, 0), at=(r * 0.62, 3.5, 22), around=fins)]
    out += [part('window')] + look.use('metal') + [add('ring', r * 0.3, r * 0.07, rot=(90, 0, 0), at=(0, -r * 0.98, 165))]
    out += look.use('glass') + [add('cyl', r * 0.27, 8, rot=(90, 0, 0), at=(0, -r * 0.8, 165))]
    out += [part('nozzle')] + look.use('metal') + [add('cyl', r * 0.55, 32, top=r * 0.75, rot=(180, 0, 0), at=(0, 0, 32))]
    if s.yes('flame', 0.3, ['with flames', 'blasting off', 'with a flame', 'launching']) or s.r.random() < 0.3:
        out += [part('flame')] + look.use('flame') + soft(6, egg(r * 0.5, r * 0.5, 30, at=(0, 0, -22)), ball(r * 0.3, at=(0, 0, -50)))
    return out


@game('treasure chest', 'chest', 'loot chest', 'pirate chest', 'wooden chest', held=('loot box',), group='prop')
def treasure_chest(s, look):
    W, D, H = 160, 100, 70
    open_ = s.yes('open', 0.25, ['open', 'opened', 'with the lid open', 'full of gold'])
    wood = look.main('wood', 'oak', 'walnut', 'brown')
    look.mat('wood', wood, look.main_finish('wood'))
    look.mat('band', s.r.choice(['iron', 'charcoal', 'gold', 'brass']), 'metal')
    look.mat('lock', 'gold', 'metal')
    out = look.use('wood')
    if open_:
        out += [part('lid'), add('box', W, 14, D * 0.6, round=5, at=(0, D / 2 + 3, H - 6))]
    else:  # a half round lid, cut before the box exists so the cut leaves the box alone
        out += [part('lid'), add('cyl', D / 2, W, rot=(0, 90, 0), at=(-W / 2, 0, H)), cut('box', W + 2, D + 2, D / 2, at=(0, 0, H - D / 2))]
    out += [part('box'), add('box', W, D, H, round=4)]
    if open_:
        out += [cut('box', W - 14, D - 14, H, at=(0, 0, 10))]
        look.mat('gold', 'gold', 'metal')
        out += [part('coins')] + look.use('gold') + [add('cyl', 9, 3, at=(x, y, z)) for x, y, z in ((-40, -10, 55), (-15, 12, 58), (10, -14, 60), (35, 8, 56), (0, 0, 62), (-28, 20, 54), (25, -22, 57))]
        out += soft(10, egg(68, 38, 22, at=(0, 0, 40)))
    out += [part('bands')] + look.use('band') + [f'paint box 12 {n(D + 30)} {n(H + D)} at {n(x)} 0 0' for x in (-W * 0.33, W * 0.33)]
    out += [part('lock')] + look.use('lock') + [add('box', 22, 8, 26, round=3, at=(0, -D / 2 - 2, H - 16))]
    return out


@game('barrel', 'wooden barrel', 'keg', 'oak barrel', 'wine barrel', held=('cask',), group='prop')
def barrel(s, look):
    h, r = 150, 52
    wood = look.main('oak', 'wood', 'walnut', 'brown', 'tan')
    look.mat('wood', wood, look.main_finish('wood'))
    look.mat('hoop', s.r.choice(['iron', 'charcoal', 'steel', 'brass']), 'metal')
    out = [part('staves')] + look.use('wood') + [add('lathe', P(r * 0.82, 0), P(r, h * 0.5), P(r * 0.82, h)), cut('cyl', r * 0.72, h, at=(0, 0, h - 6))]
    out += [part('hoops')] + look.use('hoop') + [f'paint cyl {n(r * 1.1)} 9 at 0 0 {n(z)}' for z in (h * 0.1, h * 0.3, h * 0.62, h * 0.82)]
    out += [part('lid')] + look.use('wood') + [add('cyl', r * 0.74, 4, at=(0, 0, h - 8))]
    return out


@game('wooden crate', 'crate', 'supply crate', 'box crate', held=('shipping crate',), group='prop')
def crate(s, look):
    a = 120
    wood = look.main('oak', 'wood', 'tan', 'sand')
    look.mat('wood', wood, look.main_finish('wood'))
    look.mat('frame', s.r.choice(['walnut', 'brown', 'chocolate']), 'wood')
    out = [part('box')] + look.use('wood') + [add('box', a, a, a)]
    out += [part('slats')] + [cut('box', a - 20, a + 2, 1.6, at=(0, 0, z)) for z in (a * 0.36, a * 0.66)]
    e = a / 2 - 4  # edge beams
    out += [part('frame')] + look.use('frame') + [add('box', a + 4, 12, 12, at=(0, e, z), mirror='y') for z in (0, a - 12)]
    out += [add('box', 12, a + 4, 12, at=(e, 0, z), mirror='x') for z in (0, a - 12)]
    out += [add('box', 12, 12, a, at=(e, e, 0), mirror='xy')]
    if s.yes('cross', 0.35, ['with a cross brace', 'with an x brace']) or s.r.random() < 0.4:
        span = (a - 24) * math.sqrt(2)  # corner to corner inside the frame, centred on the front face
        for angle in (45, -45):
            t = math.radians(angle)
            out.append(add('box', 10, 6, span, rot=(0, angle, 0), at=(-math.sin(t) * span / 2, -a / 2 - 1, a / 2 - math.cos(t) * span / 2)))
    return out


def keep(kind, *sizes, **kw):
    from shape_families import keep as k
    return k(kind, *sizes, **kw)


@game('sword', 'fantasy sword', 'knight sword', 'long sword', 'game sword', held=('broadsword',), group='weapon')
def sword(s, look):
    L = 300
    blade = look.main('silver', 'steel')
    look.mat('blade', blade, 'metal' if blade in METAL_COLORS else look.main_finish('gloss'))
    look.mat('guard', s.r.choice(['gold', 'brass', 'bronze', 'silver']), 'metal')
    look.mat('grip', s.r.choice(['brown', 'chocolate', 'maroon', 'navy', 'black']), 'leather')
    look.mat('gem', s.r.choice(['ruby', 'sapphire', 'emerald', 'violet']), 'gloss')
    out = [part('blade')] + look.use('blade') + [add('shape', P(-9, 0), P(9, 0), P(8, L * 0.6), P(0, L * 0.68), P(-8, L * 0.6), 5, edge=1.5, rot=(90, 0, 0), at=(0, 2.5, 80))]
    if s.r.random() < 0.3:
        out += [part('fuller')] + look.use('guard') + ['paint box 3 7 140 at 0 0 92']
    out += [part('guard')] + look.use('guard') + [add('egg', 42, 8, 7, at=(0, 0, 78)), add('ball', 8, at=(40, 0, 78), mirror='x')]
    out += [part('grip')] + look.use('grip') + [add('cyl', 7, 58, at=(0, 0, 20))]
    out += [f'cut ring 7.6 1.1 at 0 0 {n(z)}' for z in (28, 38, 48, 58, 68)]
    out += [part('pommel')] + look.use('guard') + [add('ball', 12, at=(0, 0, 14))]
    out += look.use('gem') + [add('ball', 6, at=(0, -9, 78)), add('ball', 6, at=(0, 9, 78))]
    return out


@game('shield', 'round shield', 'viking shield', 'knight shield', 'wooden shield', held=('buckler',), group='weapon')
def shield(s, look):
    r = 110
    main = look.main('red', 'blue', 'wood', 'oak', 'navy', 'green', 'crimson')
    look.mat('face', main, look.main_finish('wood' if main in ('wood', 'oak') else 'paint'))
    look.mat('rim', s.r.choice(['iron', 'steel', 'bronze', 'silver']), 'metal')
    look.mat('boss', s.r.choice(['gold', 'steel', 'bronze', 'brass']), 'metal')
    look.mat('paint2', contrast(s.r, main, light=('gold', 'white', 'yellow')), 'paint')
    out = [part('face')] + look.use('face') + [add('lathe', P(0, 0), P(r, 6), P(r, 14), P(0, 20), sharp=1)]
    pattern = s.r.choice(['cross', 'stripes', 'ring', 'none'])
    out += [part('pattern')] + look.use('paint2')
    if pattern == 'cross':
        out += [f'paint box {n(r * 2.2)} 30 40 at 0 0 0', f'paint box 30 {n(r * 2.2)} 40 at 0 0 0']
    elif pattern == 'stripes':
        out += [f'paint box 22 {n(r * 2.2)} 40 at {n(x)} 0 0' for x in (-r * 0.6, 0, r * 0.6)]
    elif pattern == 'ring':
        out += [f'paint tube {n(r * 0.7)} {n(r * 0.5)} 40 at 0 0 0']
    out += [part('rim')] + look.use('rim') + [add('ring', r, 6, at=(0, 0, 10))]
    out += [part('boss')] + look.use('boss') + [add('ball', r * 0.25, at=(0, 0, 14)), add('ball', 4.5, at=(r * 0.8, 0, 17), around=8)]
    return out


@game('potion', 'potion bottle', 'magic potion', 'health potion', 'mana potion', held=('elixir',), group='prop')
def potion(s, look):
    liquid = look.main('red', 'blue', 'green', 'purple', 'pink', 'cyan', 'lime', 'orange')
    look.mat('glass', s.r.choice(['glass', 'ice', 'sky']), 'glass')
    look.mat('liquid', liquid, 'glow' if s.yes('glow', 0.25, ['glowing', 'that glows']) else 'gloss')
    look.mat('cork', 'tan', 'wood')
    look.mat('label', s.r.choice(['cream', 'beige', 'ivory']), 'matte')
    shape = s.r.choice(['round', 'tall'])
    if shape == 'round':
        out = [part('liquid')] + look.use('liquid') + [add('ball', 44, at=(0, 0, 50)), keep('box', 200, 200, 60)]
        out += [part('bottle')] + look.use('glass') + [add('lathe', P(30, 0), P(52, 30), P(52, 70), P(18, 105), P(16, 130), wall=3)]
        out += [part('cork')] + look.use('cork') + [add('cyl', 15, 26, top=17, at=(0, 0, 118))]
    else:
        out = [part('liquid')] + look.use('liquid') + [add('cyl', 30, 85, at=(0, 0, 4))]
        out += [part('bottle')] + look.use('glass') + [add('lathe', P(34, 0), P(36, 90), P(16, 120), P(15, 150), wall=3)]
        out += [part('cork')] + look.use('cork') + [add('cyl', 14, 26, top=16, at=(0, 0, 138))]
        out += [part('label')] + look.use('label') + [add('tube', 37.5, 35, 34, at=(0, 0, 30))]
    return out


@game('mushroom', 'cartoon mushroom', 'toadstool', 'magic mushroom', 'red mushroom', held=('fairy mushroom',), group='nature')
def mushroom2(s, look):
    cap = look.main('red', 'crimson', 'orange', 'purple', 'blue', 'brown', 'pink')
    faces = s.yes('face', 0.3, ['with a face', 'with eyes', 'cute']) or s.r.random() < 0.3
    look.mat('cap', cap, look.main_finish('gloss'))
    look.mat('spots', 'white', 'matte')
    look.mat('stem', s.r.choice(['cream', 'ivory', 'beige']), 'matte')
    out = [part('stem')] + look.use('stem') + soft(8, egg(30, 30, 45, at=(0, 0, 40)), egg(36, 36, 14, at=(0, 0, 12)))
    out += [part('cap')] + look.use('cap') + [add('lathe', P(0, 70), P(80, 78), P(84, 92), P(60, 130), P(0, 145))]
    out += [part('spots')] + look.use('spots') + [f'paint ball 13 at {n(70 * math.cos(a))} {n(70 * math.sin(a))} {n(108)}' for a in [i * 2 * math.pi / 6 for i in range(6)]]
    out += ['paint ball 15 at 0 0 146', 'paint ball 11 at 40 0 132', 'paint ball 11 at -20 35 132']
    if faces:
        out += [part('face')] + face(look, (0, 0, 42), 31, mood='happy', front=(0, -1, 0), spread=0.45, height=0.15)
    return out


@game('cartoon tree', 'round tree', 'oak tree', 'tree', 'bushy tree', 'low poly tree', held=('leafy tree',), group='nature')
def tree2(s, look):
    leaves = look.main('green', 'leaf', 'forest', 'lime', 'grass')
    if s.yes('autumn', 0.15, ['autumn', 'in autumn', 'fall colored']):
        leaves = s.r.choice(['orange', 'amber', 'red', 'gold'])
    look.mat('leaves', leaves, look.main_finish('matte'))
    look.mat('bark', s.r.choice(['bark', 'brown', 'walnut']), 'wood')
    out = [part('trunk')] + look.use('bark') + soft(10, limb((0, 0, 0), 22, (0, 0, 100), 14), limb((0, 0, 75), 10, (35, 0, 120), 6), limb((0, 0, 85), 9, (-30, 10, 130), 5))
    blobs = [(0, 0, 160, 72), (58, 10, 135, 50), (-56, -5, 140, 52), (10, -52, 145, 48), (-10, 52, 150, 48), (0, 0, 210, 52)]
    out += [part('leaves')] + look.use('leaves') + soft(14, *[ball(r, at=(x, y, z)) for x, y, z, r in blobs])
    if s.yes('apples', 0.2, ['with apples', 'apple tree', 'with fruit']):
        look.mat('fruit', 'red', 'gloss')
        out += [part('fruit')] + look.use('fruit') + [add('ball', 8, at=p) for p in ((50, -45, 160), (-60, -30, 170), (20, -66, 190), (-30, 50, 140), (70, 20, 135))]
    return out


@game('pine tree', 'fir tree', 'christmas tree', 'evergreen tree', 'conifer', held=('spruce',), group='nature')
def pine2(s, look):
    leaves = look.main('forest', 'green', 'teal')
    xmas = s.yes('decorated', 0.25, ['decorated', 'with ornaments', 'with lights']) or 'christmas' in ' '.join(s.adjectives)
    look.mat('needles', leaves, look.main_finish('matte'))
    look.mat('bark', s.r.choice(['bark', 'brown']), 'wood')
    out = [part('trunk')] + look.use('bark') + [add('cyl', 16, 50)]
    out += [part('needles')] + look.use('needles') + [add('cyl', r, h, top=1, at=(0, 0, z)) for r, h, z in ((90, 100, 40), (72, 90, 95), (54, 80, 145), (36, 70, 190))]
    if xmas:
        look.mat('star', 'gold', 'glow')
        look.mat('bauble', s.r.choice(['red', 'gold', 'blue']), 'gloss')
        out += [part('star')] + look.use('star') + [add('star', 5, 22, 9, 8, rot=(90, 0, 0), at=(0, 4, 262))]
        out += [part('baubles')] + look.use('bauble') + [add('ball', 7, at=(70, 0, 60), around=6), add('ball', 6, at=(52, 0, 112), around=5), add('ball', 6, at=(36, 0, 160), around=4)]
    return out


@game('lantern', 'oil lantern', 'camping lantern', 'old lantern', held=('hurricane lamp',), group='prop')
def lantern(s, look):
    metal = look.main('charcoal', 'iron', 'brass', 'copper', 'black', 'red')
    look.mat('metal', metal, look.main_finish('metal' if metal in METAL_COLORS or metal == 'charcoal' else 'paint'))
    look.mat('glass', 'glass', 'glass')
    look.mat('flame', s.r.choice(['amber', 'orange', 'yellow']), 'glow')
    out = [part('base')] + look.use('metal') + [add('cyl', 48, 18, top=44), add('ring', 46, 3, at=(0, 0, 18))]
    out += [part('flame')] + look.use('flame') + soft(4, egg(10, 10, 18, at=(0, 0, 50)), ball(5, at=(0, 0, 66)))
    out += [part('glass')] + look.use('glass') + [add('tube', 36, 33, 70, at=(0, 0, 18))]
    out += [part('frame')] + look.use('metal') + [add('cyl', 4, 72, at=(37, 0, 18), around=4), add('cyl', 50, 10, top=30, at=(0, 0, 88)), add('cyl', 30, 16, top=14, at=(0, 0, 98))]
    out += [part('handle'), add('ring', 26, 3.5, rot=(90, 0, 0), at=(0, 0, 122)), cut('box', 80, 20, 30, at=(0, 0, 92))]
    return out


@game('crystal', 'crystal cluster', 'gem cluster', 'magic crystal', 'crystals', held=('geode',), group='prop')
def crystals(s, look):
    color = look.main('violet', 'cyan', 'pink', 'emerald', 'sapphire', 'ruby', 'lavender', 'mint')
    look.mat('crystal', color, look.main_finish(s.r.choice(['gloss', 'glow', 'gloss'])))
    look.mat('rock', s.r.choice(['stone', 'slate', 'grey']), 'stone')
    out = [part('rock')] + look.use('rock') + soft(8, egg(70, 55, 22, at=(0, 0, 12)), egg(40, 35, 18, at=(30, 10, 18)))
    out += [part('crystals')] + look.use('crystal')
    for x, y, h, tilt, r in ((0, 0, 140, 0, 20), (34, 10, 95, 22, 14), (-30, 12, 105, -20, 15), (10, -30, 85, 15, 12), (-18, -22, 70, -25, 11)):
        out.append(add('poly', 6, r, h, top=r * 0.15, rot=(tilt * 0.6, tilt, 0), at=(x, y, 10)))
    return out


@game('cartoon robot', 'robot', 'cute robot', 'toy robot', 'little robot', held=('robo buddy',), group='character')
def robot2(s, look):
    main = look.main('silver', 'white', 'blue', 'red', 'yellow', 'teal', 'orange')
    look.mat('body', main, look.main_finish('metallic' if main in ('silver',) else 'gloss'))
    look.mat('joint', s.r.choice(['charcoal', 'grey', 'black']), 'metal')
    look.mat('screen', 'navy', 'gloss')
    look.mat('lights', s.r.choice(['cyan', 'lime', 'amber', 'red']), 'glow')
    out = [part('legs')] + look.use('joint') + [add('cyl', 10, 40, at=(22, 0, 14), mirror='x')]
    out += look.use('body') + [add('box', 34, 46, 16, round=7, at=(22, -4, 0), mirror='x')]
    out += [part('body'), add('box', 92, 66, 78, round=16, at=(0, 0, 50))]
    out += [part('arms')] + look.use('joint') + [add('pipe', P(46, 0, 112), P(64, 0, 86), P(62, -8, 66), r=6, mirror='x')]
    out += look.use('body') + [add('ball', 13, at=(62, -8, 62), mirror='x')]
    out += [part('head'), add('box', 86, 64, 62, round=18, at=(0, 0, 132))]
    out += [part('screen')] + look.use('screen') + [f'paint box 66 10 40 at 0 -30 142']
    out += [part('eyes')] + look.use('lights') + [add('ball', 9, at=(16, -30, 162), mirror='x'), add('pipe', P(-12, -32, 150), P(0, -33, 147), P(12, -32, 150), r=2.6)]
    out += [part('antenna')] + look.use('joint') + [add('cyl', 3, 24, at=(0, 0, 192))] + look.use('lights') + [add('ball', 8, at=(0, 0, 218))]
    out += [part('chest light'), add('ball', 9, at=(0, -33, 100))]
    return out


@game('donut', 'doughnut', 'frosted donut', 'sprinkle donut', held=('glazed doughnut',), group='food')
def donut2(s, look):
    icing = look.main('pink', 'chocolate', 'white', 'mint', 'lavender', 'yellow', 'blue')
    look.mat('dough', s.r.choice(['tan', 'sand', 'peach']), 'matte')
    look.mat('icing', icing, look.main_finish('gloss'))
    out = [part('dough')] + look.use('dough') + [add('ring', 50, 24, at=(0, 0, 24))]
    out += [part('icing')] + look.use('icing') + soft(4, egg(77, 77, 14, at=(0, 0, 36)), minus(egg(32, 32, 30, at=(0, 0, 36))))
    if not s.no('sprinkles', 0.2, ['without sprinkles', 'plain']):
        out += [part('sprinkles')]
        r = s.r
        for color in ('yellow', 'cyan', 'scarlet', 'lime', 'white'):
            look.mat('s' + color, color, 'gloss')
            out += look.use('s' + color)
            for _ in range(4):
                a, rad = r.uniform(0, 2 * math.pi), r.uniform(36, 70)
                out.append(add('cyl', 2, 9, rot=(90, 0, round(r.uniform(0, 180))), at=(rad * math.cos(a), rad * math.sin(a), 46 + 4 * math.cos(rad / 15))))
    return out


@game('ice cream cone', 'ice cream', 'gelato', 'soft serve', held=('sundae cone',), group='food')
def ice_cream(s, look):
    scoops = s.count('scoops', 1, 3, s.pick(2, 1, 3), ['with {} scoops', '{} scoops'], always=0.4)
    flavor = look.main('pink', 'mint', 'cream', 'chocolate', 'lavender', 'peach', 'lemon')
    look.mat('cone', 'tan', 'matte')
    out = [part('cone')] + look.use('cone') + [add('cyl', 4, 120, top=38)]
    colors = [flavor] + [c for c in ('chocolate', 'mint', 'pink', 'cream', 'lemon') if c != flavor]
    z = 125
    for i in range(scoops):
        look.mat(f'scoop{i + 1}', colors[i], 'matte')
        out += [part(f'scoop {i + 1}')] + look.use(f'scoop{i + 1}') + soft(5, ball(42 - i * 3, at=(0, 0, z)), egg(46 - i * 3, 46 - i * 3, 12, at=(0, 0, z - 22)))
        z += 52 - i * 4
    if s.yes('cherry', 0.3, ['with a cherry', 'with a cherry on top']) or s.r.random() < 0.3:
        look.mat('cherry', 'red', 'gloss')
        out += [part('cherry')] + look.use('cherry') + [add('ball', 11, at=(0, 0, z - 6))]
    return out


@game('gold coin', 'coin', 'game coin', 'spinning coin', held=('token coin',), group='pickup')
def coin2(s, look):
    color = look.main('gold', 'silver', 'copper', 'bronze')
    look.mat('coin', color, look.main_finish('metal'))
    out = [part('coin')] + look.use('coin') + [add('cyl', 50, 10, rot=(90, 0, 0), at=(0, 5, 52)), add('ring', 48, 4, rot=(90, 0, 0), at=(0, 0, 52)),
                                               cut('cyl', 42, 2, rot=(90, 0, 0), at=(0, -3, 52)), cut('cyl', 42, 2, rot=(90, 0, 0), at=(0, 5, 52))]
    sym = s.r.choice(['star', 'text'])
    if sym == 'star':
        out += [add('star', 5, 28, 12, 7.5, rot=(90, 0, 0), at=(0, 3, 52))]
    else:
        out += [add('text', '"' + s.r.choice(['1', 'K', '5', 'X']) + '"', 46, 7.5, rot=(90, 0, 0), at=(0, 3, 52))]
    return out


@game('trophy', 'trophy cup', 'gold trophy', 'winner trophy', 'prize cup', held=('championship cup',), group='prop')
def trophy2(s, look):
    color = look.main('gold', 'silver', 'bronze')
    look.mat('cup', color, look.main_finish('metal'))
    look.mat('base', s.r.choice(['walnut', 'black', 'charcoal']), s.r.choice(['wood', 'gloss']))
    look.mat('plate', s.r.choice(['gold', 'silver']), 'metal')
    out = [part('base')] + look.use('base') + [add('box', 90, 90, 30, round=4), add('box', 70, 70, 20, round=3, at=(0, 0, 30))]
    out += [part('plate')] + look.use('plate') + [add('box', 50, 2, 14, at=(0, -45, 8))]
    out += [part('cup')] + look.use('cup') + [add('lathe', P(28, 50), P(8, 60), P(8, 85), P(20, 95), P(48, 120), P(56, 175), wall=3)]
    out += [part('handles'), add('ring', 22, 4.5, rot=(90, 0, 0), at=(56, 0, 145), mirror='x'), cut('box', 30, 20, 60, at=(40, 0, 110), mirror='x')]
    return out


@game('campfire', 'camp fire', 'bonfire', 'fire pit', held=('fireplace logs',), group='prop')
def campfire(s, look):
    look.mat('stone', s.r.choice(['stone', 'slate', 'grey']), 'stone')
    look.mat('log', s.r.choice(['bark', 'brown', 'walnut']), 'wood')
    flame = look.main('orange', 'fire', 'amber')
    look.mat('flame', flame, 'glow')
    look.mat('core', 'yellow', 'glow')
    out = [part('stones')] + look.use('stone') + [add('egg', 16, 13, 11, at=(70, 0, 8), around=10)]
    out += [part('logs')] + look.use('log') + [add('cyl', 11, 110, rot=(0, 80, a), at=(-50 * math.cos(math.radians(a)), -50 * math.sin(math.radians(a)), 10)) for a in (0, 120, 240)]
    out += [part('flames')] + look.use('flame') + soft(8, egg(30, 30, 40, at=(0, 0, 40)), egg(14, 14, 30, at=(14, 6, 78)), egg(12, 12, 26, at=(-14, -6, 72)), ball(8, at=(0, 0, 100)))
    out += [part('core')] + look.use('core') + soft(6, egg(16, 16, 22, at=(0, -10, 34)))
    return out


@game('cartoon helicopter', 'helicopter', 'toy helicopter', 'chopper', 'heli', held=('rescue helicopter',), group='vehicle')
def heli2(s, look):
    faces = s.yes('face', 0.35, ['with a face', 'with eyes']) or s.r.random() < 0.3
    main = look.main('red', 'yellow', 'blue', 'orange', 'green', 'white', 'teal')
    look.mat('body', main, look.main_finish('gloss'))
    look.mat('glass', s.r.choice(['sky', 'cyan', 'navy']), 'gloss')
    look.mat('rotor', s.r.choice(['charcoal', 'grey', 'black']), 'metal')
    look.mat('skid', 'silver', 'chrome')
    out = [part('body')] + look.use('body') + soft(16, ball(55, at=(0, -10, 75)), limb((0, 20, 80), 26, (0, 160, 100), 8))
    out += [part('tail fin'), add('egg', 3.5, 22, 30, rot=(-20, 0, 0), at=(0, 160, 118)), add('egg', 30, 14, 3, at=(0, 152, 100))]
    out += [part('window')] + look.use('glass') + ['paint egg 50 40 40 at 0 -50 92']
    out += [part('rotor')] + look.use('rotor') + [add('cyl', 6, 24, at=(0, -5, 125)), add('box', 300, 16, 4, round=2, at=(0, -5, 147)), add('box', 16, 300, 4, round=2, at=(0, -5, 147)),
                                                 add('cyl', 3, 10, rot=(0, 90, 0), at=(-2, 160, 125)), add('box', 4, 60, 8, round=2, at=(6, 160, 118))]
    out += [part('skids')] + look.use('skid') + [add('pipe', P(40, -70, 6), P(40, 50, 6), r=5, mirror='x'), add('pipe', P(25, -30, 40), P(40, -30, 8), r=3.5, mirror='x'), add('pipe', P(25, 20, 40), P(40, 20, 8), r=3.5, mirror='x')]
    if faces:
        out += [part('face')] + face(look, (0, -10, 75), 56, mood=mood_of(s), front=(0, -1, -0.15), spread=0.5, height=-0.05, size=0.9)
    return out


@game('tugboat', 'cartoon boat', 'toy boat', 'little boat', 'tug boat', held=('harbor boat',), group='vehicle')
def tugboat(s, look):
    main = look.main('red', 'blue', 'green', 'orange', 'navy', 'teal', 'yellow')
    look.mat('hull', main, look.main_finish('gloss'))
    look.mat('deck', s.r.choice(['white', 'cream']), 'paint')
    look.mat('cabin', s.r.choice(['white', 'cream', 'yellow']), 'paint')
    look.mat('stack', s.r.choice(['red', 'black', 'yellow', 'orange']), 'gloss')
    look.mat('window', 'navy', 'gloss')
    look.mat('tire', 'black', 'rubber')
    out = [part('hull')] + look.use('hull') + [add('shape', P(0, -110), P(55, -60), P(60, 70), P(40, 100), P(-40, 100), P(-60, 70), P(-55, -60), 50, taper=0.92, edge=10)]
    out += [part('deck')] + look.use('deck') + ['paint box 200 300 8 at 0 0 44']
    out += [part('cabin')] + look.use('cabin') + [add('box', 70, 80, 55, round=8, at=(0, 20, 48)), add('box', 80, 90, 8, round=4, at=(0, 20, 103))]
    out += [part('windows')] + look.use('window') + [f'paint box 14 100 16 at {n(x)} 20 76' for x in (-20, 0, 20)]
    out += [part('smokestack')] + look.use('stack') + [add('cyl', 14, 50, top=16, at=(0, 45, 108))]
    out += [part('bumpers')] + look.use('tire') + [add('ring', 12, 5, rot=(0, 90, 0), at=(58, y, 34), mirror='x') for y in (-40, 10, 60)]
    return out


@game('steam train', 'train engine', 'toy train', 'locomotive', 'cartoon train', held=('steam locomotive',), group='vehicle')
def train2(s, look):
    main = look.main('red', 'blue', 'green', 'navy', 'black', 'forest', 'maroon')
    faces = s.yes('face', 0.4, ['with a face', 'with a happy face']) or s.r.random() < 0.3
    look.mat('body', main, look.main_finish('gloss'))
    look.mat('trim', s.r.choice(['gold', 'brass']), 'metal')
    look.mat('black', 'charcoal', 'metal')
    look.mat('wheel', 'red' if main != 'red' else 'gold', 'paint')
    look.mat('roof', 'charcoal', 'gloss')
    out = [part('boiler')] + look.use('body') + [add('cyl', 34, 130, rot=(90, 0, 0), at=(0, 40, 72))]
    out += [part('bands')] + look.use('trim') + [f'paint cyl 37 5 rot 90 0 0 at 0 {n(y)} 72' for y in (25, -10, -45)]
    out += [part('cab')] + look.use('body') + [add('box', 90, 60, 90, round=6, at=(0, 70, 30))]
    out += look.use('roof') + [add('box', 100, 76, 8, round=4, at=(0, 70, 120))]
    look.mat('window', 'sky', 'gloss')
    out += look.use('window') + ['paint box 100 30 30 at 0 70 80']
    out += [part('chimney')] + look.use('black') + [add('cyl', 10, 40, top=16, at=(0, -60, 100))]
    out += [part('frame'), add('box', 80, 210, 14, at=(0, 10, 24)), add('cyl', 30, 14, rot=(90, 0, 0), at=(0, -92, 72))]
    out += [part('wheels')] + look.use('wheel') + [add('cyl', r, 10, rot=(0, 90, 0), at=(40, y, r), mirror='x') for y, r in ((-60, 20), (-15, 20), (50, 30))]
    if faces:
        out += [part('face')] + look.use('trim') + [add('cyl', 32, 4, rot=(90, 0, 0), at=(0, -92, 72))] + face(look, (0, -84, 72), 32, mood='happy', front=(0, -1, 0), spread=0.5, height=0.2)
    return out


@game('hot air balloon', 'air balloon', 'cartoon balloon', held=('balloon basket',), group='vehicle')
def balloon(s, look):
    a = look.main('red', 'blue', 'yellow', 'orange', 'purple', 'teal', 'pink')
    b = contrast(s.r, a, light=('white', 'yellow', 'cream'), dark=('red', 'navy', 'purple'))
    look.mat('cloth', a, look.main_finish('fabric'))
    look.mat('stripe', b, 'fabric')
    look.mat('basket', 'tan', 'wood')
    look.mat('rope', 'beige', 'fabric')
    out = [part('envelope')] + look.use('cloth') + [add('lathe', P(18, 150), P(70, 190), P(95, 250), P(90, 300), P(55, 345), P(0, 360))]
    out += [part('stripes')] + look.use('stripe') + [f'paint box 400 22 400 rot 0 0 {a_} at 0 0 0' for a_ in (0, 60, 120)]
    out += [part('ropes')] + look.use('rope') + [add('pipe', P(16, 0, 152), P(32, 0, 62), r=1.5, around=4)]
    out += [part('basket')] + look.use('basket') + [add('box', 70, 70, 50, round=6, at=(0, 0, 10)), cut('box', 60, 60, 50, at=(0, 0, 20))]
    return out


@game('cottage', 'cartoon house', 'little house', 'cozy house', 'village house', 'game house', held=('country cottage',), group='building')
def cottage(s, look):
    wall = look.main('cream', 'white', 'beige', 'peach', 'mint', 'sky', 'pink', 'yellow')
    look.mat('wall', wall, look.main_finish('paint'))
    look.mat('roof', s.r.choice(['red', 'maroon', 'slate', 'brown', 'navy', 'forest']), 'matte')
    look.mat('wood', s.r.choice(['walnut', 'wood', 'brown']), 'wood')
    look.mat('window', 'sky', 'glass')
    look.mat('brick', s.r.choice(['crimson', 'stone', 'brown']), 'stone')
    out = [part('walls')] + look.use('wall') + [add('box', 160, 120, 100, round=3)]
    out += [part('roof')] + look.use('roof') + [add('shape', P(-95, 0), P(95, 0), P(0, 80), 140, edge=4, rot=(90, 0, 0), at=(0, 70, 96))]
    out += [part('chimney')] + look.use('brick') + [add('box', 22, 22, 70, at=(45, 20, 120))]
    out += [part('door')] + look.use('wood') + [add('box', 34, 6, 60, round=2, at=(0, -60, 0)), add('cyl', 17, 6, rot=(90, 0, 0), at=(0, -57, 60))]
    out += look.use('brick') + [add('ball', 3, at=(10, -64, 32))]
    out += [part('windows')] + look.use('window') + [add('box', 30, 4, 30, at=(-50, -60, 45)), add('box', 30, 4, 30, at=(50, -60, 45))]
    out += look.use('wood') + [add('box', 36, 6, 4, at=(x, -61, z)) for x in (-50, 50) for z in (43, 75)] + [add('box', 4, 6, 30, at=(x, -61, 45)) for x in (-50, 50)]
    if s.yes('garden', 0.2, ['with a garden', 'with bushes', 'with flowers']):
        look.mat('bush', 'leaf', 'matte')
        out += [part('bushes')] + look.use('bush') + [add('ball', 18, at=(x, -72, 12)) for x in (-70, -35, 35, 70)]
    return out


@game('castle tower', 'tower', 'stone tower', 'fantasy tower', 'wizard tower', held=('watch tower',), group='building')
def tower2(s, look):
    stone = look.main('stone', 'grey', 'sand', 'slate', 'beige')
    look.mat('stone', stone, look.main_finish('stone'))
    look.mat('roof', s.r.choice(['navy', 'red', 'purple', 'slate', 'maroon']), 'matte')
    look.mat('wood', 'walnut', 'wood')
    look.mat('flag', s.r.choice(['red', 'gold', 'blue', 'green']), 'fabric')
    look.mat('window', 'charcoal', 'gloss')
    out = [part('tower')] + look.use('stone') + [add('cyl', 50, 200, top=46), add('cyl', 58, 20, at=(0, 0, 195))]
    out += [part('battlements'), cut('box', 20, 140, 14, at=(0, 0, 202), around=4)]
    out += [part('roof')] + look.use('roof') + [add('cyl', 56, 100, top=2, at=(0, 0, 215))]
    out += [part('flag')] + look.use('wood') + [add('cyl', 2, 50, at=(0, 0, 305))] + look.use('flag') + [add('shape', P(0, 0), P(30, 8), P(0, 16), 2, rot=(90, 0, 0), at=(2, 1, 336))]
    out += [part('door')] + look.use('wood') + [add('box', 30, 8, 44, at=(0, -48, 0)), add('cyl', 15, 8, rot=(90, 0, 0), at=(0, -44, 44))]
    out += [part('windows')] + look.use('window') + [f'paint box 10 30 26 at {n(48 * math.sin(math.radians(a)))} {n(-48 * math.cos(math.radians(a)))} {z} rot 0 0 {a}' for a, z in ((0, 120), (90, 90), (-90, 150), (180, 110))]
    return out


@game('snowman', 'cartoon snowman', 'snow man', 'frosty snowman', held=('snow figure',), group='character')
def snowman2(s, look):
    look.mat('snow', look.main('snow', 'white'), look.main_finish('matte'))
    look.mat('carrot', 'orange', 'matte')
    look.mat('coal', 'charcoal', 'matte')
    look.mat('scarf', s.r.choice(['red', 'blue', 'green', 'purple', 'teal']), 'fabric')
    look.mat('hat', 'black', 'gloss')
    out = [part('body')] + look.use('snow') + soft(6, ball(60, at=(0, 0, 55)), ball(44, at=(0, 0, 140)), ball(34, at=(0, 0, 205)))
    out += [part('nose')] + look.use('carrot') + [add('cyl', 6, 34, top=1, rot=(90, 0, 0), at=(0, -30, 205))]
    out += [part('eyes')] + look.use('coal') + [add('ball', 5, at=(13, -29, 217), mirror='x'), add('ball', 5, at=(0, -42, 160)), add('ball', 5, at=(0, -44, 135)), add('ball', 5.5, at=(0, -58, 70))]
    out += [part('mouth')] + [add('ball', 3, at=(x, -31.5, 193 + abs(x) * 0.25)) for x in (-12, -6, 0, 6, 12)]
    out += [part('scarf')] + look.use('scarf') + [add('ring', 30, 9, at=(0, 0, 178)), add('box', 18, 8, 50, round=3, at=(22, -24, 132))]
    if not s.no('hat', 0.2, ['without a hat', 'no hat']):
        out += [part('hat')] + look.use('hat') + [add('cyl', 40, 5, at=(0, 0, 232)), add('cyl', 26, 44, at=(0, 0, 236))] + look.use('scarf') + [add('cyl', 26.5, 8, at=(0, 0, 240))]
    look.mat('stick', 'bark', 'wood')
    out += [part('arms')] + look.use('stick') + [add('pipe', P(38, 0, 150), P(85, 0, 185), P(100, 0, 200), r=3.5, mirror='x')]
    return out


@game('rubber duck', 'rubber ducky', 'bath duck', 'toy duck', 'duckie', held=('squeaky duck',), group='animal')
def duck2(s, look):
    look.mat('body', look.main('yellow', 'lemon', 'pink', 'mint', 'sky', 'orange'), look.main_finish('gloss'))
    look.mat('beak', 'orange', 'gloss')
    out = [part('body')] + look.use('body') + soft(12, egg(60, 75, 40, at=(0, 10, 40)), limb((0, 70, 45), 18, (0, 92, 75), 6), ball(42, at=(0, -35, 110)))
    out += [part('beak')] + look.use('beak') + soft(4, egg(20, 18, 7, at=(0, -78, 104)), egg(18, 16, 5, at=(0, -74, 95)))
    out += [part('eyes')] + face(look, (0, -35, 110), 43, mood='happy', front=(0, -1, 0), spread=0.55, height=0.3, mouth=False)
    out += [part('wings')] + look.use('body') + [add('egg', 10, 36, 22, rot=(0, 15, 0), at=(58, 15, 55), mirror='x')]
    return out


@game('slime', 'slime monster', 'cute slime', 'blob monster', 'jelly slime', held=('goo monster',), group='character')
def slime(s, look):
    color = look.main('lime', 'cyan', 'pink', 'violet', 'mint', 'blue', 'green', 'orange')
    look.mat('jelly', color, look.main_finish('gloss'))
    out = [part('body')] + look.use('jelly') + soft(20, egg(80, 70, 45, at=(0, 0, 40)), ball(48, at=(0, 0, 80)), egg(30, 30, 10, at=(50, -30, 8)), egg(26, 26, 9, at=(-55, 20, 8)))
    out += [part('face')] + face(look, (0, 0, 75), 66, mood=s.r.choice(['happy', 'happy', 'angry']), front=(0, -1, 0), spread=0.45, height=0.1, size=0.9)
    if s.yes('crown', 0.15, ['with a crown', 'king slime']):
        look.mat('crown', 'gold', 'metal')
        out += [part('crown')] + look.use('crown') + [add('tube', 26, 23, 18, at=(0, 0, 124)), add('cyl', 6, 14, top=0.5, at=(22, 0, 138), around=5)]
    return out


@game('ghost', 'cartoon ghost', 'cute ghost', 'spooky ghost', 'boo ghost', held=('phantom',), group='character')
def ghost2(s, look):
    look.mat('sheet', look.main('white', 'snow', 'lavender', 'mint', 'sky'), look.main_finish(s.r.choice(['matte', 'glow'])))
    out = [part('body')] + look.use('sheet') + soft(14, ball(55, at=(0, 0, 130)), egg(58, 50, 60, at=(0, 0, 80)), egg(20, 20, 30, at=(40, 0, 30)), egg(20, 20, 30, at=(-40, 0, 30)), egg(20, 20, 30, at=(0, 30, 28)), egg(20, 20, 30, at=(0, -30, 32)),
                                               limb((45, -10, 100), 14, (80, -30, 120), 9), limb((-45, -10, 100), 14, (-80, -30, 115), 9))
    look.mat('mouth', 'charcoal', 'gloss')
    out += [part('face')] + look.use('mouth') + [add('egg', 9, 6, 13, at=(18, -48, 140), mirror='x'), add('egg', 13, 6, 16, at=(0, -50, 112))]
    return out


@game('cupcake', 'cartoon cupcake', 'muffin', 'frosted cupcake', held=('fairy cake',), group='food')
def cupcake2(s, look):
    frost = look.main('pink', 'white', 'chocolate', 'mint', 'lavender', 'peach', 'sky')
    look.mat('wrapper', s.r.choice(['sky', 'pink', 'mint', 'yellow', 'white', 'lavender']), 'paint')
    look.mat('cake', s.r.choice(['tan', 'chocolate', 'sand']), 'matte')
    look.mat('frosting', frost, look.main_finish('gloss'))
    look.mat('cherry', 'red', 'gloss')
    out = [part('wrapper')] + look.use('wrapper') + [add('cyl', 38, 55, top=50), cut('box', 4, 120, 50, at=(48, 0, 8), around=18)]
    out += [part('cake')] + look.use('cake') + [add('cyl', 46, 10, at=(0, 0, 52))]
    out += [part('frosting')] + look.use('frosting') + [add('lathe', P(52, 58), P(54, 70), P(44, 80), P(40, 90), P(30, 100), P(22, 112), P(8, 128), P(0, 132))]
    out += [part('cherry')] + look.use('cherry') + [add('ball', 12, at=(0, 0, 136))]
    return out


@game('burger', 'hamburger', 'cheeseburger', 'cartoon burger', held=('big burger',), group='food')
def burger(s, look):
    look.mat('bun', look.main('tan', 'sand', 'peach', 'amber'), look.main_finish('gloss'))
    look.mat('patty', 'chocolate', 'matte')
    look.mat('cheese', 'yellow', 'gloss')
    look.mat('lettuce', 'lime', 'matte')
    look.mat('tomato', 'red', 'gloss')
    look.mat('seed', 'cream', 'gloss')
    out = [part('bottom bun')] + look.use('bun') + [add('cyl', 60, 22, at=(0, 0, 0)), add('ring', 52, 8, at=(0, 0, 14))]
    out += [part('patty')] + look.use('patty') + [add('cyl', 64, 18, at=(0, 0, 24))]
    if not s.no('cheese', 0.15, ['without cheese', 'no cheese']):
        out += [part('cheese')] + look.use('cheese') + [add('box', 118, 118, 4, rot=(0, 0, 45), at=(0, 0, 41))]
    out += [part('lettuce')] + look.use('lettuce') + [add('cyl', 68, 5, at=(0, 0, 45)), add('ball', 10, at=(64, 0, 47), around=12)]
    out += [part('tomato')] + look.use('tomato') + [add('cyl', 58, 7, at=(0, 0, 50))]
    out += [part('top bun')] + look.use('bun') + [add('lathe', P(62, 57), P(64, 70), P(54, 92), P(30, 108), P(0, 112))]
    out += [part('seeds')] + look.use('seed') + [add('egg', 3, 5, 2, at=(x, y, z)) for x, y, z in ((0, 0, 112), (25, 10, 106), (-22, 18, 106), (10, -30, 104), (-30, -15, 103), (40, -20, 96), (-42, 20, 96))]
    return out


@game('heart pickup', 'heart', 'health heart', 'game heart', 'love heart', held=('extra life heart',), group='pickup')
def heart_pickup(s, look):
    look.mat('heart', look.main('red', 'crimson', 'pink', 'scarlet', 'ruby'), look.main_finish(s.r.choice(['gloss', 'glow', 'gloss'])))
    look.mat('shine', 'white', 'gloss')
    out = [part('heart')] + look.use('heart') + soft(10, ball(34, at=(-26, 0, 92)), ball(34, at=(26, 0, 92)), limb((-22, 0, 80), 30, (0, 0, 14), 6), limb((22, 0, 80), 30, (0, 0, 14), 6))
    out += [part('shine')] + look.use('shine') + ['paint egg 10 30 6 rot 0 -40 0 at -34 -24 106']
    return out


@game('star pickup', 'power star', 'game star', 'gold star', 'collectible star', held=('bonus star',), group='pickup')
def star_pickup(s, look):
    faces = s.yes('face', 0.4, ['with a face', 'with eyes']) or s.r.random() < 0.3
    look.mat('star', look.main('yellow', 'gold', 'amber', 'lemon'), look.main_finish(s.r.choice(['gloss', 'metallic', 'glow'])))
    out = [part('star')] + look.use('star') + [add('star', 5, 70, 32, 30, rot=(90, 0, 0), at=(0, 15, 70))]
    if faces:
        look.mat('ink', 'black', 'gloss')
        out += [part('eyes')] + look.use('ink') + [add('egg', 5, 4, 11, at=(12, -16, 78), mirror='x')]
    return out


@game('bomb', 'cartoon bomb', 'game bomb', 'round bomb', held=('cherry bomb',), group='prop')
def bomb(s, look):
    look.mat('shell', look.main('charcoal', 'black', 'navy', 'red'), look.main_finish('gloss'))
    look.mat('cap', 'silver', 'metal')
    look.mat('fuse', 'tan', 'fabric')
    look.mat('spark', 'amber', 'glow')
    out = [part('shell')] + look.use('shell') + [add('ball', 60, at=(0, 0, 60))]
    out += [part('cap')] + look.use('cap') + [add('cyl', 18, 16, at=(0, 0, 112))]
    out += [part('fuse')] + look.use('fuse') + [add('pipe', P(0, 0, 126), P(8, 0, 140), P(20, 0, 146), r=3.5)]
    out += [part('spark')] + look.use('spark') + [add('star', 6, 12, 5, 4, rot=(90, 0, 0), at=(22, 2, 148))]
    return out


@game('magic wand', 'wand', 'wizard wand', 'fairy wand', 'star wand', held=('magic staff',), group='weapon')
def wand(s, look):
    look.mat('stick', look.main('walnut', 'black', 'white', 'wood', 'purple', 'pink'), look.main_finish('gloss'))
    look.mat('tip', s.r.choice(['gold', 'yellow', 'cyan', 'pink', 'violet']), 'glow')
    look.mat('band', 'gold', 'metal')
    out = [part('stick')] + look.use('stick') + [add('cyl', 6, 220, top=4)]
    out += [part('bands')] + look.use('band') + [add('cyl', 7.5, 6, at=(0, 0, z)) for z in (40, 50, 60)]
    if s.r.random() < 0.5:
        out += [part('tip')] + look.use('tip') + [add('star', 5, 26, 11, 8, rot=(90, 0, 0), at=(0, 4, 238))]
    else:
        out += [part('tip')] + look.use('tip') + [add('ball', 12, at=(0, 0, 228))]
    return out


@game('battle axe', 'axe', 'viking axe', 'fantasy axe', 'game axe', held=('war axe',), group='weapon')
def axe2(s, look):
    look.mat('blade', look.main('steel', 'silver', 'iron'), look.main_finish('metal'))
    look.mat('handle', s.r.choice(['walnut', 'brown', 'wood']), 'wood')
    look.mat('wrap', s.r.choice(['maroon', 'black', 'tan']), 'leather')
    out = [part('handle')] + look.use('handle') + [add('cyl', 8, 260)]
    out += [part('grip')] + look.use('wrap') + [add('cyl', 9.5, 60, at=(0, 0, 10))]
    out += [part('blade')] + look.use('blade') + [add('shape', P(0, -14), P(70, -50), P(85, 0), P(70, 50), P(0, 14), 8, edge=2, rot=(90, 0, 0), at=(0, 4, 230)), add('box', 26, 20, 40, round=4, at=(0, 0, 212))]
    if s.r.random() < 0.5:
        out += [add('shape', P(0, -14), P(-50, -36), P(-62, 0), P(-50, 36), P(0, 14), 8, edge=2, rot=(90, 0, 0), at=(0, 4, 230))]
    return out


@game('potted cactus', 'cactus', 'cactus plant', 'desert cactus', 'cute cactus', held=('succulent pot',), group='nature')
def cactus2(s, look):
    look.mat('cactus', look.main('green', 'forest', 'lime', 'teal', 'olive'), look.main_finish('matte'))
    look.mat('pot', s.r.choice(['coral', 'orange', 'white', 'sky', 'pink', 'tan']), 'ceramic')
    look.mat('soil', 'chocolate', 'matte')
    look.mat('flower', s.r.choice(['pink', 'magenta', 'yellow', 'red']), 'gloss')
    out = [part('pot')] + look.use('pot') + [add('cyl', 40, 60, top=50), add('cyl', 54, 12, at=(0, 0, 58)), cut('cyl', 46, 20, at=(0, 0, 62))]
    out += [part('soil')] + look.use('soil') + [add('cyl', 47, 4, at=(0, 0, 64))]
    out += [part('cactus')] + look.use('cactus') + soft(8, limb((0, 0, 60), 26, (0, 0, 170), 24), limb((20, 0, 110), 12, (52, 0, 116), 11), limb((52, 0, 114), 11, (54, 0, 150), 10), limb((-20, 0, 95), 11, (-46, 0, 100), 10), limb((-46, 0, 98), 10, (-48, 0, 128), 9))
    if s.yes('flower', 0.3, ['with a flower', 'flowering', 'with a pink flower']) or s.r.random() < 0.3:
        out += [part('flower')] + look.use('flower') + [add('ball', 6, at=(8, 0, 195), around=5), add('ball', 5, at=(0, 0, 197))]
    return out


@game('signpost', 'wooden sign', 'sign post', 'direction sign', 'signboard', held=('trail sign',), group='prop')
def signpost(s, look):
    look.mat('wood', look.main('wood', 'oak', 'walnut', 'tan'), look.main_finish('wood'))
    look.mat('text', s.r.choice(['white', 'cream', 'charcoal']), 'paint')
    word = s.text() if s.r.random() < 0.6 else None
    out = [part('post')] + look.use('wood') + [add('box', 16, 16, 220, round=2)]
    out += [part('board'), add('shape', P(-60, -24), P(60, -24), P(80, 0), P(60, 24), P(-60, 24), 10, edge=2, rot=(90, 0, 0), at=(0, -8, 180))]
    if word:
        out += [part('text')] + look.use('text') + [add('text', f'"{word}"', min(18, 110 / max(len(word), 1)), 3, rot=(90, 0, 0), at=(0, -17, 180))]
    return out


@game('anvil', 'blacksmith anvil', 'iron anvil', 'forge anvil', held=('smithing anvil',), group='prop')
def anvil(s, look):
    look.mat('iron', look.main('iron', 'charcoal', 'steel', 'black'), look.main_finish('metal'))
    look.mat('stump', 'bark', 'wood')
    out = [part('stump')] + look.use('stump') + [add('cyl', 60, 70, top=56)]
    out += [part('anvil')] + look.use('iron') + [add('box', 80, 50, 18, round=3, at=(0, 0, 70)), add('box', 46, 34, 40, at=(0, 0, 86)), add('box', 120, 46, 26, round=3, at=(0, 0, 124)),
                                                add('shape', P(0, -22), P(60, -8), P(60, 8), P(0, 22), 26, taper=0.6, edge=3, at=(58, 0, 124))]
    return out


# ------------------------------------------------------------------------------------------------ a program for a row
def program(fn, s, look, kind_label):
    lines = fn(s, look)
    lines = [line for line in lines if line]
    return [f'# {kind_label}'] + look.header() + lines + s.fit_line()
