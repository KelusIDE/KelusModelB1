"""Every kind of object the shape model is taught to build: a function per kind that returns a shape program.

A family asks its Spec for sizes and options, and the Spec records how the request should describe them, so the words
in a training row always match the numbers in its program. Nothing here is copied from another model or data set.
The language itself is described at the top of web/src/shape/engine.mjs.
"""
import math

FAMILIES = {}


def family(*names, held=(), group='thing'):
    """names: what training requests may call it. held: names kept out of training, only for the test."""
    def register(fn):
        FAMILIES[fn.__name__] = {'fn': fn, 'names': names, 'held': held, 'group': group}
        return fn
    return register


def n(x):
    """A number as short as it can honestly be: whole or one decimal, half steps above 10 mm."""
    if isinstance(x, str):
        return x
    x = float(x)
    x = round(x * 2) / 2 if abs(x) >= 10 else round(x, 1)
    if x == 0:
        return '0'
    return str(int(x)) if x == int(x) else str(x)


def P(*values):
    return ','.join(n(v) for v in values)


def mods(at=None, rot=None, around=None, row=None, grid=None, mirror=None):
    out = []
    if rot is not None:
        out.append('rot ' + ' '.join(n(v) for v in rot))
    if at is not None:
        out.append('at ' + ' '.join(n(v) for v in at))
    if around is not None:
        out.append(f'around {around}')
    if row is not None:
        out.append(f'row {row[0]} ' + ' '.join(n(v) for v in row[1:]))
    if grid is not None:
        out.append(f'grid {grid[0]} {grid[1]} {n(grid[2])} {n(grid[3])}')
    if mirror is not None:
        out.append(f'mirror {mirror}')
    return out


def _line(verb, kind, *sizes, at=None, rot=None, around=None, row=None, grid=None, mirror=None, **options):
    words = [verb, kind] + [n(s) for s in sizes]
    words += [f'{key}={n(value)}' for key, value in options.items() if value is not None]
    words += mods(at, rot, around, row, grid, mirror)
    return ' '.join(words)


def add(kind, *sizes, **kw):
    return _line('add', kind, *sizes, **kw)


def cut(kind, *sizes, **kw):
    return _line('cut', kind, *sizes, **kw)


def keep(kind, *sizes, **kw):
    return _line('keep', kind, *sizes, **kw)


def soft(blend, *items):
    return [f'soft blend={n(blend)}'] + ['  ' + item for item in items] + ['end']


def ball(r, at=(0, 0, 0), mirror=None):
    return ' '.join(['ball', n(r)] + mods(at=at, mirror=mirror))


def egg(a, b, c, at=(0, 0, 0), rot=None, mirror=None):
    return ' '.join(['egg', n(a), n(b), n(c)] + mods(at=at, rot=rot, mirror=mirror))


def limb(a, ra, b, rb, mirror=None):
    return ' '.join(['limb', P(*a), n(ra), P(*b), n(rb)] + mods(mirror=mirror))


def minus(item):
    return 'minus ' + item


def part(name):
    return '# ' + name


def flat(*groups):
    out = []
    for group in groups:
        if group is None:
            continue
        if isinstance(group, str):
            out.append(group)
        else:
            out.extend(g for g in group if g is not None)
    return out


# ---- Plain solids

@family('cube', 'block', 'square block', 'dice shaped cube', group='basic')
def cube(s):
    a = s.overall('wide', 15, 80, 5, words=('big', 'small'))
    if s.yes('round', 0.3, ['with rounded edges', 'with soft rounded corners', 'with round edges']):
        return [add('box', a, a, a, round=round(a * 0.12, 1))]
    return [add('box', a, a, a)]


@family('sphere', 'ball', 'round ball', group='basic')
def sphere(s):
    d = s.overall('wide', 20, 100, 5, words=('big', 'small'), wide_words=('across', 'in diameter', 'wide'))
    return [add('ball', d / 2)]


@family('cylinder', 'round post', 'round peg', group='basic')
def cylinder(s):
    h = s.size('tall', 20, 120, 5)
    d = s.size('wide', 10, 60, 5)
    return [add('cyl', d / 2, h)]


@family('cone', 'pointy cone', group='basic')
def cone(s):
    h = s.size('tall', 30, 120, 5)
    d = s.size('wide', 20, 80, 5)
    return [add('cyl', d / 2, h, top=0)]


@family('pyramid', 'square pyramid', 'egyptian pyramid', group='basic')
def pyramid(s):
    h = s.size('tall', 30, 100, 5)
    a = s.size('wide', 40, 120, 5)
    steps = s.yes('steps', 0.3, ['with steps', 'made of stepped layers', 'stepped'])
    if steps:
        count = s.r.choice([4, 5, 6])
        return [add('box', a * (count - i) / count, a * (count - i) / count, h / count + 0.5, at=(0, 0, h / count * i)) for i in range(count)]
    return [add('poly', 4, a * 0.707, h, top=0, rot=(0, 0, 45))]


@family('torus', 'donut shape', 'ring shape', group='basic')
def torus(s):
    d = s.overall('wide', 40, 120, 5)
    thick = s.pick(0.12, 0.16, 0.2)
    return [add('ring', d * (0.5 - thick), d * thick)]


@family('hexagonal prism', 'hex prism', 'hexagon block', group='basic')
def hex_prism(s):
    h = s.size('tall', 10, 80, 5)
    d = s.size('wide', 20, 80, 5)
    return [add('poly', 6, d / 2, h)]


@family('triangular prism', 'triangle prism', 'wedge', group='basic')
def tri_prism(s):
    h = s.size('tall', 20, 80, 5)
    d = s.size('wide', 20, 80, 5)
    return [add('poly', 3, d / 2, h)]


@family('octahedron', 'eight sided die shape', group='basic')
def octahedron(s):
    d = s.overall('tall', 30, 80, 5)
    return [add('poly', 4, d / 2, d / 2, top=0, at=(0, 0, d / 2)), add('poly', 4, d / 2, d / 2, top=0, rot=(180, 0, 0), at=(0, 0, d / 2 + 0.2))]


@family('capsule', 'pill', 'pill shape', group='basic')
def capsule(s):
    h = s.size('long', 30, 100, 5)
    d = s.size('wide', 10, 40, 5)
    return [add('pipe', P(0, 0, d / 2), P(0, 0, h - d / 2), r=d / 2, sharp=1)]


@family('tube', 'pipe', 'hollow cylinder', 'hollow pipe', 'sleeve', group='basic')
def tube(s):
    h = s.size('long', 20, 150, 5)
    d = s.size('wide', 15, 80, 5)
    wall = s.size('wall', 1.5, 6, 0.5)
    return [add('tube', d / 2, d / 2 - wall, h)]


@family('star', 'five pointed star', 'flat star', 'star shape', group='basic')
def star(s):
    points = s.count('points', 4, 8, 5, ['with {} points', '{} pointed'])
    d = s.size('wide', 40, 120, 5)
    h = s.size('thick', 4, 20, 2)
    return [add('star', points, d / 2, d * 0.22, h)]


@family('heart', 'love heart', 'heart shape', 'flat heart', group='basic')
def heart(s):
    w = s.size('wide', 40, 100, 5)
    h = s.size('thick', 5, 20, 1)
    k = w / 2
    outline = [P(0, -k * 1.05), P(k * 0.55, -k * 0.45), P(k * 0.95, k * 0.1), P(k, k * 0.5), P(k * 0.75, k * 0.85), P(k * 0.4, k * 0.9), P(0, k * 0.55),
               P(-k * 0.4, k * 0.9), P(-k * 0.75, k * 0.85), P(-k, k * 0.5), P(-k * 0.95, k * 0.1), P(-k * 0.55, -k * 0.45)]
    return [add('shape', *outline, h, edge=k * 0.08)]


@family('arrow', 'arrow shape', 'flat arrow', group='basic')
def arrow(s):
    l = s.size('long', 50, 140, 5)
    w = s.size('wide', 20, 60, 5)
    h = s.size('thick', 4, 15, 1)
    outline = [P(0, w * 0.2), P(l * 0.62, w * 0.2), P(l * 0.62, w / 2), P(l, 0), P(l * 0.62, -w / 2), P(l * 0.62, -w * 0.2), P(0, -w * 0.2)]
    return [add('shape', *outline, h)]


@family('lightning bolt', 'thunderbolt', 'flash bolt', group='basic')
def bolt_flash(s):
    h = s.overall('thick', 5, 15, 1)
    k = s.scale(1)
    outline = [P(8 * k, 50 * k), P(-14 * k, 4 * k), P(0, 4 * k), P(-10 * k, -40 * k), P(16 * k, 12 * k), P(3 * k, 12 * k), P(18 * k, 50 * k)]
    return [add('shape', *outline, h)]


@family('crescent moon', 'moon', 'crescent', group='basic')
def moon(s):
    d = s.size('wide', 50, 120, 5)
    h = s.size('thick', 6, 24, 2)
    return [add('cyl', d / 2, h), cut('cyl', d * 0.42, h + 2, at=(d * 0.22, d * 0.06, -1))]


@family('spiral', 'spiral ramp', 'flat spiral', group='basic')
def spiral(s):
    turns = s.count('turns', 2, 5, 3, ['with {} turns', '{} turns'])
    r0 = s.overall('wide', 40, 100, 5) / 2
    bar = s.pick(2, 3)
    points = []
    steps = turns * 6
    for i in range(steps + 1):
        a = 2 * math.pi * i / 6
        radius = r0 * (i + 2) / (steps + 2)
        points.append(P(radius * math.cos(a), radius * math.sin(a), bar))
    return [add('pipe', *points, r=bar)]


@family('spring', 'coil spring', 'coil', 'helix', group='mechanical')
def spring(s):
    h = s.size('tall', 30, 100, 5)
    d = s.size('wide', 20, 60, 5)
    turns = s.count('turns', 3, 10, 6, ['with {} coils', 'with {} turns'])
    bar = s.pick(1.5, 2, 2.5)
    points = []
    per = 8
    for i in range(turns * per + 1):
        a = 2 * math.pi * i / per
        points.append(P((d / 2 - bar) * math.cos(a), (d / 2 - bar) * math.sin(a), bar + (h - 2 * bar) * i / (turns * per)))
    return [add('pipe', *points, r=bar)]


@family('torus knot', 'trefoil knot', 'pretzel knot', group='basic')
def knot(s):
    k = s.scale(1) * s.pick(15, 18, 22)
    bar = k * s.pick(0.3, 0.38)
    points = []
    for i in range(36):
        t = 2 * math.pi * i / 36
        points.append(P(k * (math.sin(t) + 2 * math.sin(2 * t)), k * (math.cos(t) - 2 * math.cos(2 * t)), k * (1.6 - math.sin(3 * t))))
    points.append(points[0])
    return [add('pipe', *points, r=bar)]


# ---- Things to drink and eat from

@family('mug', 'coffee mug', 'tea mug', 'cup with a handle', 'coffee cup', held=('cocoa mug', 'hot chocolate mug'), group='vessel')
def mug(s):
    h = s.size('tall', 70, 120, 5)
    d = s.size('wide', 60, 100, 5)
    wall = s.pick(3, 3.5, 4)
    r = d / 2
    style = s.choice('style', {'straight': None, 'tapered': ['tapered', 'with a tapered body'], 'round': ['round bellied', 'with a rounded belly']}, 0.25)
    body = {'straight': add('lathe', P(r, 0), P(r, h), sharp=1),
            'tapered': add('lathe', P(r * 0.8, 0), P(r, h), sharp=1),
            'round': add('lathe', P(r * 0.82, 0), P(r * 1.04, h * 0.35), P(r, h * 0.7), P(r * 0.9, h))}[style]
    top = {'straight': r, 'tapered': r, 'round': r * 0.9}[style]
    lines = [part('body'), body]
    if not s.no('handle', 0.08, ['without a handle', 'with no handle']):
        hand = s.pick(4.5, 5, 6)
        reach = r + h * 0.28
        lines += [part('handle'), add('pipe', P(r - 3, 0, h * 0.82), P(reach, 0, h * 0.72), P(reach, 0, h * 0.34), P(r - 3, 0, h * 0.22), r=hand)]
    lines += [part('hollow'), cut('lathe', P(top - wall - (r - top), wall), P(top - wall, wall + 5), P(top - wall, h + 1), sharp=1)]
    return lines


@family('cup', 'drinking cup', 'tumbler', 'plain cup', group='vessel')
def cup(s):
    h = s.size('tall', 60, 130, 5)
    d = s.size('wide', 50, 90, 5)
    r = d / 2
    return [add('lathe', P(r * 0.78, 0), P(r, h), sharp=1, wall=s.pick(2, 2.5, 3))]


@family('bowl', 'soup bowl', 'cereal bowl', 'mixing bowl', 'fruit bowl', held=('ramen bowl', 'salad bowl'), group='vessel')
def bowl(s):
    d = s.size('wide', 90, 220, 10, words=('wide', 'small'))
    h = s.size('tall', 35, 100, 5, words=('deep', 'shallow'))
    r = d / 2
    foot = s.yes('foot', 0.3, ['with a foot', 'on a small foot ring', 'with a base ring'])
    lines = [add('lathe', P(r * 0.42, 0), P(r * 0.75, h * 0.3), P(r * 0.95, h * 0.72), P(r, h), wall=s.pick(2.5, 3))]
    if foot:
        lines = [add('lathe', P(r * 0.42, 5), P(r * 0.75, h * 0.3 + 5), P(r * 0.95, h * 0.72 + 5), P(r, h + 5), wall=s.pick(2.5, 3)),
                 add('tube', r * 0.36, r * 0.28, 6)]
    return lines


@family('plate', 'dinner plate', 'dish', 'saucer', group='vessel')
def plate(s):
    d = s.overall('wide', 100, 260, 10, words=('big', 'small'))
    r = d / 2
    h = d * 0.1
    return [add('lathe', P(0, 0), P(r * 0.62, 0), P(r * 0.7, h * 0.2), P(r, h * 0.9), P(r, h), P(r - 3, h), P(r * 0.68, h * 0.32), P(r * 0.6, 3), P(0, 3), sharp=1)]


@family('vase', 'flower vase', 'tall vase', 'ceramic vase', held=('tulip vase', 'bud vase'), group='vessel')
def vase(s):
    h = s.size('tall', 100, 260, 10)
    d = s.size('wide', 60, 160, 10)
    r = d / 2
    wall = s.pick(2, 2.5, 3)
    style = s.choice('style', {'classic': None, 'gourd': ['gourd shaped', 'with two bulges', 'double bulb'], 'cone': ['flared', 'trumpet shaped', 'with a flared top'],
                               'twist': ['twisted', 'with a twist', 'spiral', 'swirled'], 'fluted': ['fluted', 'ribbed', 'with ribs', 'with fluted sides'],
                               'bulb': ['round', 'spherical', 'bulb shaped', 'ball shaped']}, 0.5)
    if style == 'classic':
        return [add('lathe', P(r * 0.55, 0), P(r, h * 0.3), P(r * 0.55, h * 0.72), P(r * 0.42, h * 0.84), P(r * 0.6, h), wall=wall)]
    if style == 'gourd':
        return [add('lathe', P(r * 0.6, 0), P(r, h * 0.25), P(r * 0.5, h * 0.52), P(r * 0.72, h * 0.72), P(r * 0.4, h * 0.92), P(r * 0.5, h), wall=wall)]
    if style == 'cone':
        return [add('lathe', P(r * 0.45, 0), P(r * 0.3, h * 0.3), P(r * 0.42, h * 0.65), P(r, h), wall=wall)]
    if style == 'bulb':
        return [add('lathe', P(r * 0.5, 0), P(r, h * 0.42), P(r * 0.6, h * 0.82), P(r * 0.34, h * 0.9), P(r * 0.44, h), wall=wall)]
    sides = s.count('sides', 5, 16, 8, ['with {} sides', '{} sided']) if style == 'twist' else s.count('ribs', 8, 24, 12, ['with {} ribs', 'with {} flutes'])
    twist = s.pick(60, 90, 120, 180) if style == 'twist' else 0
    points = []
    deep = 0.86 if style == 'fluted' else 0.8
    for i in range(sides * 2):
        a = math.pi * i / sides
        radius = r * (deep if i % 2 else 1)
        points.append(P(radius * math.cos(a), radius * math.sin(a)))
    options = {'twist': twist} if twist else {}
    taper = s.pick(0.75, 0.9, 1.1)
    inner = [P((r * (deep if i % 2 else 1) - wall * 1.2) * math.cos(math.pi * i / sides), (r * (deep if i % 2 else 1) - wall * 1.2) * math.sin(math.pi * i / sides)) for i in range(sides * 2)]
    return [add('shape', *points, h, taper=taper, **options), cut('shape', *inner, h, taper=taper, at=(0, 0, wall * 1.5), **options)]


@family('flower pot', 'planter', 'plant pot', 'succulent pot', 'pot for plants', held=('herb pot', 'seedling pot'), group='vessel')
def planter(s):
    h = s.size('tall', 50, 160, 10)
    d = s.size('wide', 60, 180, 10)
    r = d / 2
    wall = s.pick(2.5, 3)
    lines = [part('pot'), add('lathe', P(r * 0.72, 0), P(r * 0.97, h * 0.82), P(r, h * 0.82), P(r, h), sharp=1, wall=wall)]
    if not s.no('drain', 0.25, ['without drainage holes', 'with no drain holes', 'no drainage']):
        lines += [part('drain holes'), cut('cyl', 4, wall + 4, at=(0, 0, -1)), cut('cyl', 3, wall + 4, at=(r * 0.4, 0, -1), around=6)]
    if s.yes('saucer', 0.3, ['with a saucer', 'with a drip tray', 'and a saucer']):
        lines += [part('saucer'), add('lathe', P(r * 0.85, 0), P(r * 1.05, 10), sharp=1, wall=2, at=(r * 2.4, 0, 0))]
    return lines


@family('bottle', 'water bottle', 'glass bottle', 'wine bottle', group='vessel')
def bottle(s):
    h = s.size('tall', 120, 300, 10)
    d = s.size('wide', 50, 100, 5)
    r = d / 2
    return [add('lathe', P(r * 0.92, 0), P(r, h * 0.05), P(r, h * 0.56), P(r * 0.42, h * 0.76), P(r * 0.36, h * 0.94), P(r * 0.42, h * 0.95), P(r * 0.42, h), wall=s.pick(2, 2.5))]


@family('wine glass', 'goblet', 'chalice', 'champagne glass', group='vessel')
def goblet(s):
    h = s.size('tall', 110, 220, 10)
    d = s.size('wide', 50, 100, 5)
    r = d / 2
    stem = h * 0.48
    return [part('base and stem'), add('lathe', P(r * 0.8, 0), P(r * 0.7, 3), P(r * 0.14, h * 0.08), P(r * 0.1, stem * 0.7), P(r * 0.2, stem + 2), P(0, stem + 2)),
            part('bowl'), add('lathe', P(r * 0.15, stem), P(r * 0.8, stem + (h - stem) * 0.28), P(r, stem + (h - stem) * 0.62), P(r * 0.86, h), wall=2)]


@family('teapot', 'tea pot', group='vessel')
def teapot(s):
    k = s.scale(1)
    r = s.overall('wide', 100, 180, 10) / 2
    h = r * 1.3
    return [part('body'), add('lathe', P(r * 0.55, 0), P(r, h * 0.45), P(r * 0.62, h * 0.95), P(r * 0.5, h)),
            part('spout'), add('pipe', P(r * 0.7, 0, h * 0.28), P(r * 1.15, 0, h * 0.5), P(r * 1.4, 0, h * 0.95), r=r * 0.11),
            part('handle'), add('pipe', P(-r * 0.62, 0, h * 0.9), P(-r * 1.3, 0, h * 0.85), P(-r * 1.32, 0, h * 0.42), P(-r * 0.85, 0, h * 0.2), r=r * 0.09),
            part('hollow'), cut('lathe', P(r * 0.48, 3), P(r * 0.92, h * 0.45), P(r * 0.54, h * 0.92), P(r * 0.42, h + 1)), cut('pipe', P(r * 0.7, 0, h * 0.28), P(r * 1.15, 0, h * 0.5), P(r * 1.4, 0, h * 0.95), P(r * 1.5, 0, h * 1.2), r=r * 0.06),
            part('lid'), add('lathe', P(r * 0.53, h - 1), P(r * 0.3, h + r * 0.2), P(r * 0.06, h + r * 0.26), P(r * 0.1, h + r * 0.32), P(r * 0.14, h + r * 0.4), P(0, h + r * 0.44))]


@family('funnel', 'kitchen funnel', group='vessel')
def funnel(s):
    d = s.overall('wide', 60, 150, 10)
    h = d * 1.0
    r = d / 2
    return [add('lathe', P(r * 0.14, 0), P(r * 0.14, h * 0.45), P(r, h), sharp=1, wall=2),
            cut('cyl', r * 0.14 - 2, 4, at=(0, 0, -1))]


@family('bucket', 'pail', 'sand bucket', group='vessel')
def bucket(s):
    h = s.size('tall', 60, 160, 10)
    d = s.size('wide', 60, 160, 10)
    r = d / 2
    return [part('bucket'), add('lathe', P(r * 0.78, 0), P(r, h), sharp=1, wall=2.5),
            part('handle'), add('pipe', P(r, 0, h * 0.86), P(r * 0.9, 0, h * 1.2), P(0, 0, h * 1.5), P(-r * 0.9, 0, h * 1.2), P(-r, 0, h * 0.86), r=2)]


@family('barrel', 'wooden barrel', 'keg', group='vessel')
def barrel(s):
    h = s.overall('tall', 60, 160, 10)
    r = h * 0.38
    bands = [add('tube', r * (1.04 if abs(z - 0.5) < 0.3 else 0.95), r * 0.6, h * 0.05, at=(0, 0, h * z)) for z in (0.14, 0.33, 0.62, 0.81)]
    return [part('barrel'), add('lathe', P(r * 0.82, 0), P(r, h * 0.5), P(r * 0.82, h), wall=3), part('bands'), *bands]


@family('jar with a lid', 'storage jar', 'jar', group='vessel')
def jar(s):
    h = s.size('tall', 60, 160, 10)
    d = s.size('wide', 50, 120, 10)
    r = d / 2
    return [part('jar'), add('lathe', P(r * 0.9, 0), P(r, 6), P(r, h - 10), P(r * 0.82, h - 7), P(r * 0.82, h), sharp=1, wall=2.5),
            part('lid'), add('cyl', r + 1, 12, at=(r * 2.6, 0, 0)), cut('cyl', r * 0.82 + 0.3, 10, at=(r * 2.6, 0, 3)),
            add('ball', r * 0.2, at=(r * 2.6, 0, r * 0.1))]


@family('candle holder', 'candlestick', 'candle stand', group='home')
def candle_holder(s):
    h = s.size('tall', 60, 200, 10)
    d = s.size('wide', 50, 110, 10)
    r = d / 2
    return [add('lathe', P(r, 0), P(r, 3), P(r * 0.5, h * 0.1), P(r * 0.14, h * 0.2), P(r * 0.26, h * 0.42), P(r * 0.12, h * 0.6), P(r * 0.14, h * 0.8), P(r * 0.42, h * 0.9), P(r * 0.46, h), P(0, h)),
            cut('cyl', 11, 20, at=(0, 0, h - 16))]


@family('lamp shade', 'lampshade', 'pendant lamp shade', group='home')
def lamp_shade(s):
    h = s.size('tall', 80, 200, 10)
    d = s.size('wide', 100, 240, 10)
    r = d / 2
    holes = s.yes('holes', 0.5, ['with a pattern of holes', 'with cut out holes', 'with holes around it'])
    lines = [add('lathe', P(r, 0), P(r * 0.42, h * 0.95), sharp=1, wall=2), cut('cyl', r * 0.15, 20, at=(0, 0, h - 10))]
    if holes:
        lines += [cut('cyl', 3, r * 1.2, rot=(90, 0, 0), at=(0, r * 1.2, z), around=count) for z, count in ((h * 0.2, 18), (h * 0.42, 14), (h * 0.64, 10))]
    return lines


@family('bell', 'small bell', 'hand bell', group='home')
def bell(s):
    h = s.overall('tall', 50, 140, 10)
    r = h * 0.48
    return [part('bell'), add('lathe', P(r, 0), P(r * 0.68, h * 0.28), P(r * 0.52, h * 0.65), P(r * 0.26, h * 0.86), P(0, h * 0.86)),
            part('hollow'), cut('lathe', P(r * 0.94, -1), P(r * 0.62, h * 0.28), P(r * 0.46, h * 0.62), P(r * 0.2, h * 0.8), P(0, h * 0.8)),
            part('loop'), add('ring', r * 0.17, r * 0.05, rot=(90, 0, 0), at=(0, 0, h * 0.94)),
            part('clapper'), add('ball', r * 0.14, at=(0, 0, r * 0.3)), add('cyl', 1.5, h * 0.74, at=(0, 0, r * 0.2))]


@family('hourglass', 'sand timer', 'egg timer', group='home')
def hourglass(s):
    h = s.size('tall', 80, 200, 10)
    d = h * 0.5
    r = d / 2
    return [part('glass'), add('lathe', P(r * 0.82, h * 0.08), P(r * 0.8, h * 0.28), P(r * 0.1, h * 0.5), P(r * 0.8, h * 0.72), P(r * 0.82, h * 0.92)),
            part('ends'), add('cyl', r * 1.1, h * 0.08), add('cyl', r * 1.1, h * 0.08, at=(0, 0, h * 0.92)),
            part('posts'), add('cyl', r * 0.09, h, at=(r * 0.98, 0, 0), around=3)]


# ---- Games

def _chess(s, name, top):
    h = s.size('tall', 40, 110, 5)
    r = h * s.pick(0.24, 0.27)
    base = [P(r, 0), P(r, h * 0.05), P(r * 0.82, h * 0.1), P(r * 0.5, h * 0.17), P(r * 0.3, h * 0.3), P(r * 0.26, h * 0.55)]
    return [add('lathe', *base, P(r * 0.55, h * 0.6), P(r * 0.3, h * 0.64), *top(r, h))]


@family('chess pawn', 'pawn', 'chess pawn piece', group='game')
def pawn(s):
    return _chess(s, 'pawn', lambda r, h: [P(r * 0.5, h * 0.74), P(r * 0.55, h * 0.84), P(r * 0.3, h * 0.97), P(0, h)])


@family('chess bishop', 'bishop chess piece', group='game')
def bishop(s):
    h = s.overall('tall', 50, 110, 5)
    r = h * 0.24
    return [add('lathe', P(r, 0), P(r, h * 0.05), P(r * 0.82, h * 0.1), P(r * 0.5, h * 0.17), P(r * 0.28, h * 0.3), P(r * 0.24, h * 0.55), P(r * 0.55, h * 0.6), P(r * 0.3, h * 0.64),
                P(r * 0.48, h * 0.78), P(r * 0.3, h * 0.92), P(r * 0.1, h * 0.95), P(r * 0.14, h * 0.98), P(0, h)),
            cut('box', r * 0.14, r * 2, h * 0.14, rot=(0, 28, 0), at=(r * 0.2, 0, h * 0.78))]


@family('chess rook', 'rook', 'chess castle piece', group='game')
def rook(s):
    h = s.overall('tall', 40, 100, 5)
    r = h * 0.3
    return [add('lathe', P(r, 0), P(r, h * 0.06), P(r * 0.82, h * 0.12), P(r * 0.55, h * 0.2), P(r * 0.5, h * 0.66), P(r * 0.72, h * 0.72), P(r * 0.72, h), P(0, h), sharp=1),
            cut('cyl', r * 0.46, h * 0.1, at=(0, 0, h * 0.91)),
            cut('box', r * 2, r * 0.26, h * 0.14, at=(0, 0, h * 0.89), around=3)]


@family('chess queen', 'queen chess piece', group='game')
def queen(s):
    h = s.overall('tall', 60, 120, 5)
    r = h * 0.25
    lines = [add('lathe', P(r, 0), P(r, h * 0.05), P(r * 0.82, h * 0.1), P(r * 0.5, h * 0.17), P(r * 0.26, h * 0.32), P(r * 0.22, h * 0.6), P(r * 0.55, h * 0.64), P(r * 0.3, h * 0.68), P(r * 0.42, h * 0.8), P(r * 0.68, h * 0.92), P(r * 0.7, h * 0.94), P(0, h * 0.94)),
             cut('ball', r * 0.14, at=(r * 0.68, 0, h * 0.96), around=8),
             add('ball', r * 0.16, at=(0, 0, h * 0.97))]
    return lines


@family('chess king', 'king chess piece', group='game')
def king(s):
    h = s.overall('tall', 60, 130, 5)
    r = h * 0.24
    return [add('lathe', P(r, 0), P(r, h * 0.05), P(r * 0.82, h * 0.1), P(r * 0.5, h * 0.17), P(r * 0.26, h * 0.32), P(r * 0.22, h * 0.56), P(r * 0.55, h * 0.6), P(r * 0.3, h * 0.64), P(r * 0.42, h * 0.74), P(r * 0.6, h * 0.84), P(r * 0.56, h * 0.86), P(0, h * 0.86)),
            part('cross'), add('box', r * 0.2, r * 0.2, h * 0.16, at=(0, 0, h * 0.84)), add('box', r * 0.56, r * 0.2, h * 0.05, at=(0, 0, h * 0.92))]


@family('chess knight', 'horse chess piece', 'knight chess piece', group='game')
def knight(s):
    h = s.overall('tall', 50, 110, 5)
    r = h * 0.28
    return flat([part('base'), add('lathe', P(r, 0), P(r, h * 0.06), P(r * 0.82, h * 0.12), P(r * 0.6, h * 0.18), P(r * 0.55, h * 0.26), P(0, h * 0.26))],
                [part('horse head')],
                soft(h * 0.06, limb((0, 0, h * 0.25), r * 0.56, (-r * 0.15, 0, h * 0.62), r * 0.4),
                     limb((-r * 0.15, 0, h * 0.62), r * 0.38, (-r * 0.05, 0, h * 0.86), r * 0.34),
                     limb((-r * 0.05, 0, h * 0.86), r * 0.3, (r * 0.75, 0, h * 0.66), r * 0.17),
                     limb((-r * 0.5, 0, h * 0.42), r * 0.1, (-r * 0.45, 0, h * 0.92), r * 0.1),
                     limb((-r * 0.1, r * 0.2, h * 0.92), r * 0.08, (-r * 0.16, r * 0.14, h), r * 0.03, mirror='y'),
                     minus(ball(r * 0.06, at=(r * 0.2, r * 0.26, h * 0.82), mirror='y'))))


@family('die', 'dice', 'six sided die', 'd6', 'game dice', group='game')
def die(s):
    a = s.overall('wide', 12, 40, 2, words=('big', 'small'))
    dot = a * 0.09
    far = a * 0.26
    return [add('box', a, a, a, round=a * 0.14),
            part('one'), cut('ball', dot, at=(0, 0, a + dot * 0.3)),
            part('six'), cut('ball', dot, grid=(3, 2, far, far * 2), at=(0, 0, -dot * 0.3)),
            part('two'), cut('ball', dot, at=(a / 2 + dot * 0.3, far, a / 2 + far)), cut('ball', dot, at=(a / 2 + dot * 0.3, -far, a / 2 - far)),
            part('five'), cut('ball', dot, at=(-a / 2 - dot * 0.3, 0, a / 2)), cut('ball', dot, row=(2, 0, far * 2, 0), at=(-a / 2 - dot * 0.3, -far, a / 2 - far)),
            cut('ball', dot, row=(2, 0, far * 2, 0), at=(-a / 2 - dot * 0.3, -far, a / 2 + far)),
            part('three'), cut('ball', dot, row=(3, far, 0, far), at=(-far, a / 2 + dot * 0.3, a / 2 - far)),
            part('four'), cut('ball', dot, row=(2, far * 2, 0, 0), at=(-far, -a / 2 - dot * 0.3, a / 2 - far)), cut('ball', dot, row=(2, far * 2, 0, 0), at=(-far, -a / 2 - dot * 0.3, a / 2 + far))]


@family('spinning top', 'top toy', 'spin top', 'dreidel', group='game')
def spin_top(s):
    h = s.overall('tall', 40, 90, 5)
    r = h * 0.42
    return [add('lathe', P(0, 0), P(r * 0.1, h * 0.04), P(r * 0.8, h * 0.28), P(r, h * 0.4), P(r * 0.7, h * 0.55), P(r * 0.16, h * 0.62), P(r * 0.13, h * 0.95), P(r * 0.16, h), P(0, h))]


@family('yo-yo', 'yoyo', 'yo yo toy', group='game')
def yoyo(s):
    d = s.overall('wide', 40, 80, 5)
    r = d / 2
    w = r * 0.5
    return [add('lathe', P(r * 0.1, 0), P(r * 0.82, 0), P(r, w * 0.3), P(r, w * 0.9), P(r * 0.4, w), P(r * 0.16, w * 1.02), P(r * 0.16, w * 1.2), P(r * 0.4, w * 1.22), P(r, w * 1.32), P(r, w * 1.92), P(r * 0.82, w * 2.22), P(r * 0.1, w * 2.22), P(0, w * 2.22), sharp=1)]


@family('domino', 'domino tile', group='game')
def domino(s):
    a = s.count('left dots', 0, 3, 2, [])
    b = s.count('right dots', 0, 3, 3, [])
    l = s.overall('long', 30, 60, 5)
    w = l / 2
    t = l * 0.2
    lines = [add('box', l, w, t, round=l * 0.04), cut('box', 1, w * 0.76, 1.6, at=(0, 0, t - 1))]
    dots = {0: [], 1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)]}
    for shift, count in ((-l / 4, a), (l / 4, b)):
        for x, y in dots[count]:
            lines.append(cut('ball', l * 0.05, at=(shift + x * l * 0.12, y * l * 0.12, t)))
    return lines


@family('token', 'game coin', 'coin', 'poker chip', group='game')
def coin(s):
    d = s.overall('wide', 20, 50, 5)
    h = d * 0.12
    return [add('cyl', d / 2, h), add('tube', d / 2, d / 2 - 2, h + 1), add('star', 5, d * 0.28, d * 0.12, h + 1)]


# ---- Fasteners and machine parts

@family('gear', 'spur gear', 'cog', 'cogwheel', 'gear wheel', held=('toothed wheel', 'sprocket gear'), group='mechanical')
def gear(s):
    teeth = s.count('teeth', 8, 80, s.pick(16, 20, 24, 32), ['with {} teeth', '{} tooth', '{} teeth'], always=0.5)
    module = s.choice('module', {1: ['module 1', 'small teeth'], 1.5: ['module 1.5'], 2: ['module 2'], 3: ['module 3', 'big teeth']}, 0.2)
    h = s.size('thick', 4, 20, 1)
    bore = s.size('bore', 2, 8, 0.5, words=None)
    return [add('gear', teeth, module, h, bore=bore)]


@family('pulley', 'belt pulley', 'v pulley', group='mechanical')
def pulley(s):
    d = s.size('wide', 30, 100, 5)
    r = d / 2
    w = r * 0.5
    bore = s.size('bore', 2, 8, 0.5, words=None)
    return [add('lathe', P(r, 0), P(r, w * 0.2), P(r * 0.75, w / 2), P(r, w * 0.8), P(r, w), P(0, w), P(0, 0), sharp=1), cut('cyl', bore, w + 2, at=(0, 0, -1))]


@family('wheel', 'toy wheel', 'wheel with spokes', 'car wheel', group='mechanical')
def wheel(s):
    d = s.overall('wide', 30, 120, 5)
    r = d / 2
    w = r * 0.4
    spokes = s.count('spokes', 3, 12, 5, ['with {} spokes', '{} spokes'])
    return [part('tire'), add('tube', r, r * 0.72, w), part('hub'), add('cyl', r * 0.2, w), part('spokes'), add('box', r * 0.6, r * 0.14, w * 0.5, at=(r * 0.46, 0, w * 0.25), around=spokes),
            cut('cyl', max(r * 0.07, 1.5), w + 2, at=(0, 0, -1))]


@family('bolt', 'hex bolt', 'threaded bolt', 'machine screw', 'screw', group='mechanical')
def bolt(s):
    size = s.choice('thread', {3: ['m6'], 4: ['m8'], 5: ['m10'], 6: ['m12'], 8: ['m16']}, 0.5)
    l = s.overall('long', 15, 80, 5)
    head = size * 0.8
    return [part('head'), add('poly', 6, size * 2, head), part('thread'), add('screw', size, size * 0.35 + 0.5, l, at=(0, 0, head - 0.5))]


@family('hex nut', 'nut', 'bolt nut', group='mechanical')
def nut(s):
    size = s.choice('thread', {3: ['m6'], 4: ['m8'], 5: ['m10'], 6: ['m12'], 8: ['m16']}, 0.5)
    h = size * 1.6
    return [add('poly', 6, size * 2, h), cut('screw', size, size * 0.35 + 0.5, h + 2, at=(0, 0, -1))]


@family('washer', 'flat washer', 'spacer ring', group='mechanical')
def washer(s):
    d = s.size('wide', 10, 50, 2)
    bore = d * s.pick(0.3, 0.4, 0.5)
    h = s.size('thick', 1, 6, 0.5)
    return [add('tube', d / 2, bore / 2, h)]


@family('standoff', 'spacer', 'hex standoff', group='mechanical')
def standoff(s):
    h = s.size('tall', 5, 40, 5)
    d = s.size('wide', 6, 16, 1)
    return [add('poly', 6, d / 2, h), cut('cyl', d * 0.2, h + 2, at=(0, 0, -1))]


@family('ball bearing', 'bearing', 'roller bearing', group='mechanical')
def bearing(s):
    d = s.overall('wide', 22, 80, 2)
    r = d / 2
    h = d * 0.32
    balls = s.count('balls', 6, 14, 8, ['with {} balls'])
    mid = r * 0.66
    return [part('outer race'), add('tube', r, mid + r * 0.14, h), part('inner race'), add('tube', mid - r * 0.14, r * 0.3, h),
            part('balls'), add('ball', r * 0.2, at=(mid, 0, h / 2), around=balls),
            part('groove'), cut('ring', mid, r * 0.03, at=(0, 0, h + 0.5))]


@family('knob', 'control knob', 'volume knob', 'drawer knob', group='mechanical')
def knob(s):
    d = s.overall('wide', 15, 50, 5)
    r = d / 2
    h = r * 1.2
    grips = s.count('grips', 12, 36, 24, ['with {} grip ridges', '{} ridges'])
    return [add('cyl', r, h, top=r * 0.86), add('cyl', r * 1.2, 2), cut('cyl', r * 0.09, h, at=(r, 0, h * 0.2), around=grips), cut('box', r * 0.14, r * 0.6, 1, at=(r * 0.5, 0, h - 0.8)),
            cut('cyl', 3, h * 0.7, at=(0, 0, -1))]


@family('hook', 'wall hook', 'coat hook', 'towel hook', group='home')
def hook(s):
    h = s.overall('tall', 40, 110, 5)
    w = h * 0.3
    t = h * 0.08
    return [part('wall plate'), add('box', w, t, h, edge=w * 0.1, rot=(0, 0, 0)),
            part('hook'), add('pipe', P(0, 0, h * 0.5), P(0, h * 0.45, h * 0.42), P(0, h * 0.62, h * 0.26), P(0, h * 0.48, h * 0.1), P(0, h * 0.32, h * 0.17), r=t * 0.9),
            part('screw holes'), cut('cyl', w * 0.12, t * 3, rot=(90, 0, 0), at=(0, t * 1.5, h * 0.88)), cut('cyl', w * 0.12, t * 3, rot=(90, 0, 0), at=(0, t * 1.5, h * 0.12))]


@family('l bracket', 'angle bracket', 'corner bracket', 'shelf bracket', 'right angle bracket', held=('mounting angle',), group='mechanical')
def l_bracket(s):
    a = s.size('long', 30, 120, 5)
    w = s.size('wide', 15, 60, 5)
    t = s.size('thick', 3, 8, 1)
    holes = s.count('holes', 1, 4, 2, ['with {} holes on each side', '{} holes per side'])
    step = (a - t * 2) / (holes + 0.5)
    return [part('flat side'), add('box', a, w, t, at=(a / 2, 0, 0)), part('upright side'), add('box', t, w, a, at=(t / 2, 0, 0)),
            part('brace'), add('shape', P(t, 0), P(a * 0.5, 0), P(t, a * 0.5), max(t, 3), rot=(90, 0, 0), at=(0, max(t, 3) / 2, t - 0.2)),
            part('holes'), cut('cyl', 2.5, t + 2, at=(t * 2 + step * 0.9, w * 0.32, -1), row=(holes, step, 0, 0)), cut('cyl', 2.5, t + 2, at=(t * 2 + step * 0.9, -w * 0.32, -1), row=(holes, step, 0, 0)),
            cut('cyl', 2.5, t + 2, rot=(0, 90, 0), at=(-1, w * 0.32, t * 2 + step * 0.9), row=(holes, 0, 0, step)), cut('cyl', 2.5, t + 2, rot=(0, 90, 0), at=(-1, -w * 0.32, t * 2 + step * 0.9), row=(holes, 0, 0, step))]


@family('mounting plate', 'base plate', 'flat plate with holes', 'plate with holes', group='mechanical')
def mount_plate(s):
    w = s.size('long', 40, 180, 10)
    d = s.size('wide', 30, 120, 10)
    t = s.size('thick', 2, 10, 1)
    return [add('box', w, d, t, edge=min(w, d) * 0.08), cut('cyl', s.pick(2, 2.5, 3, 4), t + 2, at=(0, 0, -1), grid=(2, 2, w * 0.8, d * 0.75))]


@family('cable clip', 'wire clip', 'cord holder', 'cable holder', group='mechanical')
def cable_clip(s):
    d = s.overall('wide', 5, 16, 1)
    r = d / 2
    t = 2.5
    w = 12
    return [part('clip'), add('tube', r + t, r, w, rot=(90, 0, 0), at=(0, w / 2, r + t)), cut('box', r * 1.1, w + 2, r + t, at=(0, 0, r * 2 + t * 1.4)),
            part('base'), add('box', (r + t) * 3.2, w, t, edge=1.5), cut('cyl', 1.8, t + 2, at=((r + t) * 1.2, 0, -1), mirror='x'),
            cut('cyl', r, w + 2, rot=(90, 0, 0), at=(0, w / 2 + 1, r + t))]


@family('pipe clamp', 'tube clamp', 'hose clamp', group='mechanical')
def pipe_clamp(s):
    d = s.overall('wide', 10, 50, 2)
    r = d / 2
    t = 4
    w = s.pick(10, 12, 16)
    return [add('tube', r + t, r, w), add('box', 12, t, w, at=(r + t + 4, 2.5, 0)), add('box', 12, t, w, at=(r + t + 4, -2.5, 0)),
            cut('box', r * 2 + t * 4, 1, w + 2, at=(r + t * 2.5 + 3, 0, -1)),
            cut('cyl', 1.8, 12, rot=(90, 0, 0), at=(r + t + 6, 6, w / 2))]


@family('hinge', 'door hinge', 'butt hinge', group='mechanical')
def hinge(s):
    l = s.overall('long', 30, 90, 5)
    w = l * 0.7
    t = 3
    r = 4
    return [part('leaves'), add('box', w, l, t, edge=2, at=(0, 0, 0)), part('barrel'), add('cyl', r, l, rot=(90, 0, 0), at=(0, l / 2, t / 2 + 1)),
            part('knuckle gaps'), cut('cyl', r + 1, l / 5, rot=(90, 0, 0), at=(0, l * 0.3, t / 2 + 1), row=(2, 0, -l * 0.4, 0)),
            part('holes'), cut('cyl', 1.8, t + 2, at=(-w * 0.32, -l * 0.3, -1), row=(2, 0, l * 0.6, 0)), cut('cyl', 1.8, t + 2, at=(w * 0.32, -l * 0.3, -1), row=(2, 0, l * 0.6, 0))]


@family('chain link', 'chain', 'link of a chain', group='mechanical')
def chain(s):
    links = s.count('links', 1, 5, 3, ['with {} links', '{} links'])
    l = s.overall('long', 20, 60, 5)
    w = l * 0.6
    bar = l * 0.12
    lines = []
    for i in range(links):
        rot = 90 if i % 2 else 0
        points = [P(-l / 2 + w / 2, -w / 2 + bar, 0), P(l / 2 - w / 2, -w / 2 + bar, 0), P(l / 2 - bar, 0, 0), P(l / 2 - w / 2, w / 2 - bar, 0), P(-l / 2 + w / 2, w / 2 - bar, 0), P(-l / 2 + bar, 0, 0), P(-l / 2 + w / 2, -w / 2 + bar, 0)]
        lines.append(add('pipe', *points, r=bar, rot=(rot, 0, 0), at=((l - bar * 3) * i, 0, w / 2)))
    return lines


@family('propeller', 'fan blade', 'boat propeller', 'drone propeller', group='mechanical')
def propeller(s):
    d = s.overall('wide', 60, 200, 10)
    blades = s.count('blades', 2, 6, 3, ['with {} blades', '{} blades', '{} blade'], always=0.4)
    r = d / 2
    return [part('hub'), add('cyl', r * 0.14, r * 0.3),
            part('blades'), add('shape', P(r * 0.08, r * -0.08), P(r * 0.5, r * -0.2), P(r, r * -0.08), P(r, r * 0.02), P(r * 0.5, r * 0.08), P(r * 0.08, r * 0.08), r * 0.03, rot=(25, 0, 0), at=(0, 0, r * 0.14), around=blades),
            cut('cyl', max(1.5, r * 0.04), r * 0.4, at=(0, 0, -1))]


@family('heat sink', 'heatsink', 'cooling fins', group='mechanical')
def heatsink(s):
    w = s.size('wide', 20, 80, 5)
    h = s.size('tall', 10, 40, 5)
    fins = s.count('fins', 4, 12, 7, ['with {} fins', '{} fins'])
    gap = w / fins
    return [part('base'), add('box', w, w, 3), part('fins'), add('box', gap * 0.42, w, h, at=(-w / 2 + gap / 2, 0, 2.5), row=(fins, gap, 0, 0))]


@family('wrench', 'spanner', 'open end wrench', group='tool')
def wrench(s):
    l = s.overall('long', 60, 200, 10)
    w = l * 0.18
    t = l * 0.04
    return [part('handle'), add('box', l * 0.7, w * 0.55, t, edge=w * 0.1, at=(0, 0, 0)),
            part('head'), add('cyl', w * 0.8, t, at=(l * 0.42, 0, 0)), cut('poly', 6, w * 0.42, t + 2, at=(l * 0.42, 0, -1)), cut('box', w, w * 0.7, t + 2, at=(l * 0.42 + w * 0.5, 0, -1)),
            part('ring end'), add('cyl', w * 0.6, t, at=(-l * 0.4, 0, 0)), cut('poly', 6, w * 0.34, t + 2, at=(-l * 0.4, 0, -1))]


@family('hammer', 'claw hammer', 'toy hammer', group='tool')
def hammer(s):
    l = s.overall('long', 80, 240, 10)
    d = l * 0.1
    return [part('handle'), add('pipe', P(0, 0, 0), P(0, 0, l * 0.92), r=d * 0.32, sharp=1), part('head'), add('cyl', d * 0.55, l * 0.4, rot=(0, 90, 0), at=(-l * 0.2, 0, l * 0.9)),
            add('cyl', d * 0.65, l * 0.06, rot=(0, 90, 0), at=(-l * 0.24, 0, l * 0.9))]


@family('screwdriver', 'screw driver', group='tool')
def screwdriver(s):
    l = s.overall('long', 80, 220, 10)
    return [part('handle'), add('lathe', P(l * 0.05, 0), P(l * 0.07, l * 0.1), P(l * 0.06, l * 0.3), P(l * 0.04, l * 0.4), P(0, l * 0.4)), cut('cyl', l * 0.012, l * 0.32, at=(l * 0.075, 0, l * 0.02), around=8),
            part('shaft'), add('cyl', l * 0.016, l * 0.6, at=(0, 0, l * 0.39)), part('tip'), add('box', l * 0.05, l * 0.012, l * 0.05, at=(0, 0, l * 0.96))]


# ---- Desk and home

@family('box with a lid', 'storage box', 'box and lid', 'small box with lid', 'trinket box', held=('jewelry box',), group='home')
def box_lid(s):
    w = s.size('long', 40, 160, 10)
    d = s.size('wide', 40, 120, 10)
    h = s.size('tall', 20, 90, 5)
    t = s.pick(2, 2.5, 3)
    return [part('box'), add('box', w, d, h, edge=4), cut('box', w - t * 2, d - t * 2, h, edge=2, at=(0, 0, t)),
            part('lid'), add('box', w, d, t, edge=4, at=(0, d + 10, 0)), add('box', w - t * 2 - 0.5, d - t * 2 - 0.5, t + 3, edge=2, at=(0, d + 10, t - 0.5)),
            cut('box', w - t * 4, d - t * 4, t + 3, edge=1, at=(0, d + 10, t))]


@family('open box', 'box', 'container', 'open top box', 'bin', 'storage bin', group='home')
def open_box(s):
    w = s.size('long', 40, 200, 10)
    d = s.size('wide', 40, 150, 10)
    h = s.size('tall', 20, 120, 5)
    t = s.pick(2, 2.5, 3)
    return [add('box', w, d, h, edge=5), cut('box', w - t * 2, d - t * 2, h, edge=3, at=(0, 0, t))]


@family('tray', 'desk tray', 'serving tray', 'valet tray', 'catch all tray', group='home')
def tray(s):
    w = s.size('long', 80, 240, 10)
    d = s.size('wide', 60, 160, 10)
    h = s.size('tall', 10, 30, 5)
    return [add('box', w, d, h, edge=min(w, d) * 0.12), cut('box', w - 6, d - 6, h, edge=min(w, d) * 0.1, at=(0, 0, 2.5))]


@family('drawer organizer', 'desk organizer', 'compartment tray', 'divided tray', 'parts organizer', group='home')
def organizer(s):
    w = s.size('long', 100, 240, 10)
    d = s.size('wide', 60, 160, 10)
    h = s.size('tall', 20, 60, 5)
    nx = s.count('columns', 2, 5, 3, ['with {} columns', '{} columns'])
    ny = s.count('rows', 1, 4, 2, ['with {} rows', '{} rows'])
    t = 2.5
    cw = (w - t) / nx
    cd = (d - t) / ny
    return [add('box', w, d, h, edge=3), cut('box', cw - t, cd - t, h, edge=2, at=(0, 0, t), grid=(nx, ny, cw, cd))]


@family('pen holder', 'pencil holder', 'pencil cup', 'pen cup', 'desk cup', held=('marker holder',), group='home')
def pen_holder(s):
    h = s.size('tall', 70, 130, 5)
    d = s.size('wide', 60, 110, 10)
    style = s.choice('style', {'round': None, 'hex': ['hexagonal', 'six sided', 'hex'], 'slots': ['with slots', 'with cut out slots', 'slotted'], 'honeycomb': ['honeycomb', 'with honeycomb holes']}, 0.5)
    r = d / 2
    t = 2.5
    if style == 'hex':
        return [add('poly', 6, r, h), cut('poly', 6, r - t, h, at=(0, 0, t))]
    lines = [add('tube', r, r - t, h), add('cyl', r, t)]
    if style == 'slots':
        lines.append(cut('box', 8, r * 1.2, h * 0.6, at=(0, r, h * 0.2), around=6))
    if style == 'honeycomb':
        for level in range(4):
            lines.append(cut('poly', 6, h * 0.075, r * 1.2, rot=(90, 0, 0), at=(0, r * 1.2, h * (0.2 + level * 0.18)), around=8))
    return lines


def _stand(w, tall, t, lip, slot):
    l = tall * 0.8
    front = -l / 2
    lines = [part('base'), add('box', l, w, t, edge=2),
             part('front lip'), add('box', t, w, t + lip, at=(front + t / 2 + 1, 0, 0)),
             part('back rest'), add('shape', P(front + t * 2.6, 0), P(front + t * 3.8, 0), P(front + t * 3.8 + tall * 0.42, tall), P(front + t * 2.6 + tall * 0.42, tall), w, rot=(90, 0, 0), at=(0, w / 2, 0)),
             part('rear strut'), add('shape', P(front + t * 2.8 + tall * 0.25, tall * 0.6), P(front + t * 3.8 + tall * 0.25, tall * 0.6), P(l / 2, 0), P(l / 2 - t * 1.3, 0), w * 0.5, rot=(90, 0, 0), at=(0, w * 0.25, 0))]
    if slot:
        lines += [part('cable slot'), cut('box', t * 2, w * 0.3, t + lip + 2, at=(front + t * 1.2, 0, -1)), cut('box', tall * 0.12, w * 0.3, tall * 0.4, at=(front + t * 3.2 + tall * 0.1, 0, -1))]
    return lines


@family('phone stand', 'phone holder', 'desk phone stand', 'mobile stand', 'iphone stand', held=('smartphone dock', 'cellphone cradle'), group='home')
def phone_stand(s):
    w = s.size('wide', 60, 100, 5)
    tall = s.size('tall', 70, 120, 5)
    return _stand(w, tall, 6, 9, not s.no('slot', 0.2, ['without a cable slot', 'with no cable hole']))


@family('tablet stand', 'ipad stand', 'tablet holder', group='home')
def tablet_stand(s):
    w = s.size('wide', 100, 180, 10)
    tall = s.size('tall', 90, 150, 10)
    return _stand(w, tall, 8, 12, False)


@family('laptop stand', 'notebook riser', 'laptop riser', group='home')
def laptop_stand(s):
    w = s.size('wide', 180, 280, 10)
    h = s.size('tall', 60, 150, 10)
    t = 8
    return [part('sides'), add('shape', P(0, 0), P(w * 0.8, 0), P(w * 0.8, t), P(t * 3, h), P(0, h), t, rot=(90, 0, 0), at=(-w * 0.4, w * 0.4, 0), mirror='y'),
            part('crossbars'), add('box', t * 2, w * 0.82, t, at=(-w * 0.3, 0, 0)), add('box', t * 2, w * 0.82, t, at=(w * 0.2, 0, 0))]


@family('headphone stand', 'headset stand', 'headphone holder', group='home')
def headphone_stand(s):
    h = s.overall('tall', 180, 280, 10)
    return [part('base'), add('cyl', h * 0.28, 8, top=h * 0.24), part('post'), add('cyl', h * 0.04, h, top=h * 0.03),
            part('cradle'), add('pipe', P(-h * 0.2, 0, h * 0.94), P(-h * 0.1, 0, h * 1.02), P(h * 0.1, 0, h * 1.02), P(h * 0.2, 0, h * 0.94), r=h * 0.035)]


@family('coaster', 'drink coaster', 'cup coaster', 'coffee coaster', group='home')
def coaster(s):
    d = s.overall('wide', 70, 120, 5)
    style = s.choice('style', {'rings': None, 'star': ['with a star', 'star pattern'], 'hex': ['hexagonal', 'hexagon', 'six sided'], 'holes': ['with holes', 'with a pattern of holes']}, 0.5)
    r = d / 2
    t = 5
    if style == 'hex':
        return [add('poly', 6, r, t), cut('poly', 6, r - 4, 2, at=(0, 0, t - 1.5))]
    lines = [add('cyl', r, t), cut('cyl', r - 3, 2, at=(0, 0, t - 1.5))]
    if style == 'rings':
        lines += [add('tube', r * f + 1, r * f, 1.6, at=(0, 0, t - 2)) for f in (0.3, 0.55)]
    if style == 'star':
        lines.append(add('star', 6, r * 0.65, r * 0.28, 1.6, at=(0, 0, t - 2)))
    if style == 'holes':
        lines += [cut('cyl', r * 0.07, t + 2, at=(r * 0.3, 0, -1), around=6), cut('cyl', r * 0.07, t + 2, at=(r * 0.62, 0, -1), around=12)]
    return lines


@family('soap dish', 'soap holder', 'soap tray', group='home')
def soap_dish(s):
    w = s.overall('long', 90, 140, 10)
    d = w * 0.68
    h = 18
    return [add('box', w, d, h, edge=d * 0.3), cut('box', w - 6, d - 6, h, edge=d * 0.27, at=(0, 0, 3)),
            part('drain slots'), cut('box', w * 0.56, 3, 6, at=(0, -d * 0.24, -1), row=(5, 0, d * 0.12, 0))]


@family('bookend', 'book end', 'book stopper', group='home')
def bookend(s):
    h = s.overall('tall', 90, 180, 10)
    w = h * 0.7
    t = 5
    return [add('shape', P(0, 0), P(h * 0.8, 0), P(h * 0.8, t), P(t, t), P(t, h), P(0, h), w, rot=(90, 0, 0), at=(0, w / 2, 0)),
            part('brace'), add('shape', P(t, t), P(h * 0.55, t), P(t, h * 0.55), t, rot=(90, 0, 0), at=(-0.5, t / 2, 0))]


@family('shelf', 'wall shelf', 'small shelf', 'floating shelf', group='furniture')
def shelf(s):
    w = s.size('long', 120, 400, 20)
    d = s.size('wide', 60, 120, 10)
    t = 6
    return [part('board'), add('box', w, d, t, at=(0, 0, 40)), part('supports'),
            add('box', t, d, t, at=(w * 0.3, 0, 40), mirror='x'),
            add('box', t, t, 41, at=(w * 0.3, -d / 2 + t / 2, 0), mirror='x'),
            add('shape', P(0, 0), P(d * 0.7, 40), P(0, 40), t, rot=(90, 0, 90), at=(w * 0.3 - t / 2, -d / 2 + t, 0), mirror='x')]


@family('bookshelf', 'bookcase', 'shelving unit', group='furniture')
def bookshelf(s):
    h = s.size('tall', 120, 240, 20)
    w = s.size('wide', 80, 160, 10)
    d = w * 0.3
    shelves = s.count('shelves', 2, 6, 4, ['with {} shelves', '{} shelves', '{} shelf'], always=0.5)
    t = 4
    gap = (h - t) / shelves
    return [part('sides'), add('box', t, d, h, at=(w / 2 - t / 2, 0, 0), mirror='x'), part('back'), add('box', w, t * 0.5, h, at=(0, d / 2 - t * 0.25, 0)),
            part('shelves'), add('box', w - 1, d, t, row=(shelves + 1, 0, 0, gap), at=(0, 0, 0))]


@family('table', 'dining table', 'coffee table', 'small table', 'desk', held=('side table', 'writing desk'), group='furniture')
def table(s):
    w = s.size('long', 80, 200, 10)
    d = s.size('wide', 50, 100, 10)
    h = s.size('tall', 40, 90, 5)
    round_top = s.yes('round', 0.25, ['with a round top', 'round'])
    leg = max(w, d) * 0.05
    if round_top:
        return [part('top'), add('cyl', w / 2, 5, at=(0, 0, h - 5)), part('legs'), add('cyl', leg, h - 2, top=leg * 0.65, at=(w * 0.32, 0, 0), around=3 if w < 120 else 4)]
    return [part('top'), add('box', w, d, 5, edge=4, at=(0, 0, h - 5)), part('legs'), add('box', leg * 2, leg * 2, h - 2, edge=1, grid=(2, 2, w - leg * 3, d - leg * 3)),
            part('apron'), add('box', w - leg * 3, 3, 8, at=(0, d / 2 - leg * 1.5, h - 13), mirror='y'), add('box', 3, d - leg * 3, 8, at=(w / 2 - leg * 1.5, 0, h - 13), mirror='x')]


@family('chair', 'wooden chair', 'dining chair', 'toy chair', 'dollhouse chair', group='furniture')
def chair(s):
    h = s.overall('tall', 60, 140, 5)
    w = h * 0.45
    seat = h * 0.5
    leg = w * 0.1
    return [part('legs'), add('box', leg, leg, seat, grid=(2, 2, w - leg, w - leg)), part('seat'), add('box', w, w, w * 0.1, edge=w * 0.06, at=(0, 0, seat - 1)),
            part('back posts'), add('box', leg, leg, h - seat + 1, at=(w / 2 - leg / 2, w / 2 - leg / 2, seat - 1), mirror='x'),
            part('back rails'), add('box', w, leg * 0.6, h * 0.12, at=(0, w / 2 - leg / 2, h * 0.88)), add('box', w, leg * 0.6, h * 0.07, at=(0, w / 2 - leg / 2, h * 0.68))]


@family('stool', 'bar stool', 'three legged stool', 'milking stool', group='furniture')
def stool(s):
    h = s.overall('tall', 40, 110, 5)
    d = h * 0.5
    return [part('seat'), add('cyl', d / 2, d * 0.14, at=(0, 0, h - d * 0.14)),
            part('legs'), add('pipe', P(d * 0.34, 0, 2), P(d * 0.2, 0, h - 1), r=d * 0.05, sharp=1, around=3), part('ring'), add('ring', d * 0.3, d * 0.025, at=(0, 0, h * 0.42))]


@family('bench', 'park bench', 'garden bench', group='furniture')
def bench(s):
    w = s.overall('long', 100, 240, 10)
    h = w * 0.42
    d = w * 0.28
    return [part('legs'), add('box', 5, d, h * 0.5, at=(w * 0.38, 0, 0), mirror='x'), part('seat slats'), add('box', w, d * 0.28, 3, row=(3, 0, d * 0.33, 0), at=(0, -d * 0.33, h * 0.5 - 1)),
            part('back'), add('box', 5, 3, h * 0.6, at=(w * 0.38, d * 0.45, h * 0.5 - 1), mirror='x'), add('box', w, 3, h * 0.13, row=(2, 0, 0, h * 0.22), at=(0, d * 0.48, h * 0.72))]


@family('bed', 'toy bed', 'dollhouse bed', 'single bed', group='furniture')
def bed(s):
    l = s.overall('long', 80, 200, 10)
    w = l * 0.55
    return [part('frame'), add('box', l, w, l * 0.1, at=(0, 0, l * 0.06)), part('legs'), add('box', 6, 6, l * 0.07, grid=(2, 2, l - 8, w - 8)),
            part('mattress'), add('box', l - 6, w - 4, l * 0.1, round=l * 0.02, at=(0, 0, l * 0.14)),
            part('headboard'), add('box', l * 0.05, w, l * 0.36, edge=2, at=(-l / 2 + l * 0.025, 0, 0)),
            part('pillow'), add('egg', l * 0.1, w * 0.3, l * 0.03, at=(-l * 0.32, 0, l * 0.25))]


@family('sofa', 'couch', 'toy couch', 'dollhouse sofa', group='furniture')
def sofa(s):
    l = s.overall('long', 80, 220, 10)
    d = l * 0.42
    h = l * 0.4
    return [part('base'), add('box', l, d, h * 0.42, round=l * 0.03, at=(0, 0, h * 0.06)), part('back'), add('box', l, d * 0.25, h, round=l * 0.03, at=(0, d * 0.38, h * 0.04)),
            part('arms'), add('box', d * 0.22, d, h * 0.68, round=l * 0.03, at=(l / 2, 0, h * 0.04), mirror='x'),
            part('cushions'), add('box', l * 0.42, d * 0.68, h * 0.14, round=l * 0.02, at=(l * 0.215, -d * 0.1, h * 0.44), mirror='x'),
            part('feet'), add('cyl', l * 0.022, h * 0.1, grid=(2, 2, l * 0.92, d * 0.84))]


# ---- Tags, signs and small useful things

@family('keychain', 'key tag', 'key fob', 'keyring tag', 'name tag', held=('luggage tag',), group='tag')
def keychain(s):
    word = s.text()
    size = 10
    w = max(len(word) * size * 0.9 + 18, 36)
    d = size * 2.2
    t = 3
    return [part('tag'), add('box', w, d, t, edge=d * 0.3), part('ring hole'), cut('cyl', 2.5, t + 2, at=(-w / 2 + 6, 0, -1)), part('text'), add('text', f'"{word}"', size, 1.5, at=(4, 0, t - 0.2))]


@family('nameplate', 'desk name plate', 'name sign', 'door sign', 'sign', held=('office plaque',), group='tag')
def nameplate(s):
    word = s.text()
    size = 14
    w = max(len(word) * size * 0.9 + 16, 50)
    return [part('plate'), add('box', w, 6, size * 2.2, edge=1.5, at=(0, 0, 3)), part('foot'), add('box', w, 26, 4, edge=2),
            part('text'), add('text', f'"{word}"', size, 1.5, rot=(90, 0, 0), at=(0, -2.7, size * 1.1 + 3))]


@family('stamp', 'rubber stamp', 'letter stamp', group='tag')
def stamp(s):
    word = s.text()
    size = 12
    w = max(len(word) * size * 0.9 + 8, 30)
    return [part('handle'), add('lathe', P(8, 8), P(5, 18), P(6, 30), P(9, 38), P(0, 44), at=(0, 0, 0)), part('block'), add('box', w, size * 1.6, 9, edge=2),
            part('raised text'), add('text', f'"{word}"', size, 2, rot=(180, 0, 0), at=(0, 0, 0.5))]


@family('plant label', 'plant marker', 'garden marker', 'garden tag', group='tag')
def plant_label(s):
    word = s.text()
    size = 9
    w = max(len(word) * size * 0.9 + 12, 40)
    return [part('head'), add('box', w, size * 2, 2.5, edge=2, at=(0, 45, 0)), part('stake'), add('shape', P(-5, 36), P(5, 36), P(0, -30), 2.5), part('text'), add('text', f'"{word}"', size, 1, at=(0, 45, 2.3))]


@family('medal', 'medallion', 'winner medal', group='tag')
def medal(s):
    d = s.overall('wide', 40, 80, 5)
    r = d / 2
    return [part('disc'), add('cyl', r, 4), add('tube', r, r - 3, 5.5), add('star', 5, r * 0.62, r * 0.27, 6), part('loop'), add('ring', 5, 1.6, at=(0, r + 3, 2))]


@family('ruler', 'measuring ruler', 'straight edge', group='tag')
def ruler(s):
    l = s.overall('long', 100, 300, 50)
    w = 28
    return [add('box', l + 10, w, 3, edge=2), part('tick marks'), cut('box', 0.8, w * 0.32, 1, at=(-l / 2, w * 0.34, 2.3), row=(int(l // 10) + 1, 10, 0, 0)),
            cut('box', 0.6, w * 0.18, 1, at=(-l / 2 + 5, w * 0.41, 2.3), row=(int(l // 10), 10, 0, 0))]


@family('cookie cutter', 'biscuit cutter', group='home')
def cookie_cutter(s):
    style = s.choice('style', {'star': ['star', 'star shaped'], 'round': ['round', 'circle'], 'heart': ['heart', 'heart shaped']}, 1)
    d = s.overall('wide', 50, 100, 5)
    h = 18
    r = d / 2
    wall = 1.2
    if style == 'star':
        return [add('star', 5, r, r * 0.5, h), cut('star', 5, r - wall * 2.2, r * 0.5 - wall, h + 2, at=(0, 0, -1)), add('star', 5, r + 2, r * 0.5 + 2, 3)] + [cut('star', 5, r - wall * 2.2, r * 0.5 - wall, h + 2, at=(0, 0, -1))]
    if style == 'round':
        return [add('tube', r, r - wall, h), add('tube', r + 3, r - wall, 3)]
    k = r
    outline = [P(0, -k * 1.05), P(k * 0.55, -k * 0.45), P(k * 0.95, k * 0.1), P(k, k * 0.5), P(k * 0.75, k * 0.85), P(k * 0.4, k * 0.9), P(0, k * 0.55), P(-k * 0.4, k * 0.9), P(-k * 0.75, k * 0.85), P(-k, k * 0.5), P(-k * 0.95, k * 0.1), P(-k * 0.55, -k * 0.45)]
    inner = [P(0, -k * 0.93), P(k * 0.49, -k * 0.4), P(k * 0.88, k * 0.12), P(k * 0.92, k * 0.48), P(k * 0.71, k * 0.77), P(k * 0.42, k * 0.81), P(0, k * 0.42), P(-k * 0.42, k * 0.81), P(-k * 0.71, k * 0.77), P(-k * 0.92, k * 0.48), P(-k * 0.88, k * 0.12), P(-k * 0.49, -k * 0.4)]
    return [add('shape', *outline, h), cut('shape', *inner, h + 2, at=(0, 0, -1))]


@family('comb', 'hair comb', 'pocket comb', group='tag')
def comb(s):
    l = s.overall('long', 80, 180, 10)
    teeth = s.count('teeth', 12, 40, 24, ['with {} teeth'])
    gap = l / teeth
    return [part('spine'), add('box', l, 14, 3, edge=4, at=(0, 12, 0)), part('teeth'), add('box', gap * 0.5, 24, 3, at=(-l / 2 + gap / 2, -6, 0), row=(teeth, gap, 0, 0))]


@family('key', 'door key', 'old key', 'skeleton key', group='tag')
def key(s):
    l = s.overall('long', 50, 120, 5)
    t = 3
    return [part('bow'), add('tube', l * 0.2, l * 0.11, t, at=(-l * 0.32, 0, 0)), part('shaft'), add('box', l * 0.74, l * 0.08, t, at=(l * 0.16, 0, 0)),
            part('teeth'), add('box', l * 0.06, l * 0.16, t, at=(l * 0.46, -l * 0.08, 0)), add('box', l * 0.06, l * 0.11, t, at=(l * 0.34, -l * 0.06, 0)), add('box', l * 0.06, l * 0.13, t, at=(l * 0.22, -l * 0.07, 0))]


@family('pencil', 'wooden pencil', 'big pencil', group='tag')
def pencil(s):
    l = s.overall('long', 80, 200, 10)
    r = l * 0.045
    return [part('body'), add('poly', 6, r, l * 0.78, at=(0, 0, l * 0.08)), part('tip'), add('cyl', r, l * 0.16, top=0.5, at=(0, 0, l * 0.855)),
            part('eraser'), add('cyl', r * 0.86, l * 0.09), add('tube', r * 0.94, r * 0.5, l * 0.03, at=(0, 0, l * 0.06))]


@family('bracelet', 'bangle', 'wrist band', group='wear')
def bracelet(s):
    d = s.size('wide', 55, 80, 5)
    w = s.size('tall', 6, 25, 1)
    r = d / 2
    t = 2.5
    return [add('tube', r + t, r, w), cut('ring', r + t + 0.4, 0.9, at=(0, 0, w / 2))]


@family('finger ring', 'wedding ring', 'band ring', 'jewelry ring', group='wear')
def finger_ring(s):
    d = s.overall('wide', 15, 24, 1)
    r = d / 2
    style = s.choice('style', {'plain': None, 'gem': ['with a gem', 'with a diamond', 'with a stone'], 'twist': ['twisted', 'braided']}, 0.5)
    if style == 'twist':
        return [add('ring', r + 1, 1.1, at=(0, 0, 1.1)), add('pipe', *[P((r + 1) * math.cos(a * math.pi / 12), (r + 1) * math.sin(a * math.pi / 12), 1.4 + 0.9 * math.sin(a * math.pi * 6 / 12)) for a in range(25)], r=0.9)]
    lines = [add('tube', r + 1.8, r, 4)]
    if style == 'gem':
        lines += [part('setting'), add('cyl', 3, 3, rot=(-90, 0, 0), at=(0, r + 1, 2)), part('gem'), add('poly', 8, 3.4, 2.5, top=1.2, rot=(-90, 0, 0), at=(0, r + 3.5, 2))]
    return lines


@family('crown', 'king crown', 'queen crown', 'tiara', group='wear')
def crown(s):
    d = s.overall('wide', 40, 120, 10)
    r = d / 2
    h = r * 1.05
    points = s.count('points', 4, 10, 6, ['with {} points', '{} points', '{} pointed'])
    gems = s.yes('gems', 0.5, ['with gems', 'with jewels', 'with balls on the points'])
    w = math.pi * r / points
    lines = [part('band'), add('tube', r, r - 2.5, h),
             part('points'), cut('shape', P(-w, h + 1), P(w, h + 1), P(0, h * 0.42), r * 1.3, rot=(90, 0, 0), at=(0, r * 1.3, 0), around=points),
             part('rim'), add('ring', r - 1, 1.8, at=(0, 0, 1.8))]
    if gems:
        a = math.pi / 2 + math.pi / points
        lines += [part('gems'), add('ball', r * 0.07, at=(r * math.cos(a) * 0.97, r * math.sin(a) * 0.97, h), around=points)]
    return lines


@family('sword', 'toy sword', 'short sword', 'knight sword', 'katana', group='weapon')
def sword(s):
    l = s.overall('long', 100, 400, 20)
    w = l * 0.07
    t = max(l * 0.012, 2)
    return [part('blade'), add('shape', P(-w / 2, l * 0.24), P(w / 2, l * 0.24), P(w / 2, l * 0.9), P(0, l), P(-w / 2, l * 0.9), t),
            part('guard'), add('box', w * 3.4, l * 0.03, t * 2.4, edge=l * 0.008, at=(0, l * 0.235, -t * 0.7)),
            part('grip'), add('box', w * 0.5, l * 0.2, t * 1.8, edge=l * 0.005, at=(0, l * 0.125, -t * 0.4)),
            part('pommel'), add('ball', w * 0.5, at=(0, l * 0.02, t * 0.5))]


@family('shield', 'knight shield', 'round shield', 'viking shield', group='weapon')
def shield(s):
    w = s.overall('wide', 60, 180, 10)
    t = 4
    style = s.choice('style', {'heater': None, 'round': ['round', 'circular', 'viking']}, 0.4)
    if style == 'round':
        r = w / 2
        return [part('disc'), add('lathe', P(r, 0), P(r * 0.5, r * 0.09), P(0, r * 0.12)),
                part('rim'), add('tube', r + 1.5, r - 2, 3.5), part('boss'), add('ball', r * 0.16, at=(0, 0, r * 0.1)), part('rivets'), add('ball', r * 0.035, at=(r * 0.8, 0, 2.4), around=12)]
    k = w / 2
    outline = [P(-k, k), P(k, k), P(k, 0), P(k * 0.62, -k * 0.8), P(0, -k * 1.3), P(-k * 0.62, -k * 0.8), P(-k, 0)]
    inner = [P(-k * 0.86, k * 0.86), P(k * 0.86, k * 0.86), P(k * 0.86, 0), P(k * 0.52, -k * 0.7), P(0, -k * 1.12), P(-k * 0.52, -k * 0.7), P(-k * 0.86, 0)]
    return [part('plate'), add('shape', *outline, t), part('raised face'), add('shape', *inner, t + 1.5), part('cross'), add('box', k * 0.28, k * 1.9, t + 3, at=(0, -k * 0.13, 0)), add('box', k * 1.68, k * 0.28, t + 3, at=(0, k * 0.2, 0))]


@family('axe', 'battle axe', 'hatchet', group='weapon')
def axe(s):
    l = s.overall('long', 100, 300, 20)
    return [part('handle'), add('pipe', P(0, 0, 0), P(l * 0.02, 0, l * 0.5), P(0, 0, l), r=l * 0.022), part('blade'), add('shape', P(0, l * 0.74), P(l * 0.28, l * 0.64), P(l * 0.34, l * 0.82), P(l * 0.3, l * 0.98), P(0, l * 0.88), l * 0.025, rot=(90, 0, 0), at=(0, l * 0.0125, 0)),
            part('back spike'), add('shape', P(0, l * 0.78), P(-l * 0.14, l * 0.81), P(0, l * 0.86), l * 0.025, rot=(90, 0, 0), at=(0, l * 0.0125, 0))]


@family('trophy', 'winner cup', 'award cup', 'prize trophy', group='wear')
def trophy(s):
    h = s.overall('tall', 80, 240, 10)
    r = h * 0.2
    cup = h * 0.5
    return [part('base'), add('box', r * 1.6, r * 1.6, h * 0.06, edge=2), add('box', r * 1.2, r * 1.2, h * 0.06, edge=2, at=(0, 0, h * 0.055)),
            part('stem'), add('lathe', P(r * 0.42, h * 0.11), P(r * 0.14, h * 0.2), P(r * 0.1, h * 0.34), P(r * 0.3, h * 0.42), P(0, h * 0.44)),
            part('cup'), add('lathe', P(r * 0.2, h * 0.42), P(r * 0.85, h * 0.56), P(r, h * 0.78), P(r * 1.05, h), wall=2),
            part('handles'), add('pipe', P(r * 0.95, 0, h * 0.86), P(r * 1.55, 0, h * 0.8), P(r * 1.45, 0, h * 0.58), P(r * 0.72, 0, h * 0.52), r=r * 0.08, mirror='x')]


# ---- Nature

@family('pine tree', 'christmas tree', 'fir tree', 'evergreen tree', 'tree', group='nature')
def tree(s):
    h = s.overall('tall', 60, 240, 10)
    r = h * 0.3
    tiers = s.count('tiers', 2, 5, 3, ['with {} tiers', '{} layers'])
    lines = [part('trunk'), add('cyl', r * 0.2, h * 0.2), part('branches')]
    for i in range(tiers):
        low = h * 0.14 + (h * 0.5) * i / max(tiers - 1, 1) if tiers > 1 else h * 0.14
        width = r * (1 - 0.62 * i / tiers)
        top = h if i == tiers - 1 else low + h * 0.86 / tiers * 1.5
        lines.append(add('cyl', width, top - low, top=width * 0.28 if i < tiers - 1 else 0, at=(0, 0, low)))
    if s.yes('star', 0.25, ['with a star on top', 'with a star']):
        lines += [part('star'), add('star', 5, r * 0.22, r * 0.1, r * 0.06, rot=(90, 0, 0), at=(0, r * 0.03, h * 1.02))]
    return lines


@family('palm tree', 'coconut tree', group='nature')
def palm(s):
    h = s.overall('tall', 80, 240, 10)
    leaves = s.count('leaves', 5, 9, 7, ['with {} leaves', '{} fronds'])
    r = h * 0.05
    return [part('trunk'), add('pipe', P(0, 0, 0), P(h * 0.06, 0, h * 0.4), P(h * 0.03, 0, h * 0.82), r=r), part('base'), add('cyl', r * 1.8, r),
            part('leaves'), add('pipe', P(h * 0.03, 0, h * 0.82), P(h * 0.15, 0, h * 0.92), P(h * 0.3, 0, h * 0.85), P(h * 0.42, 0, h * 0.66), r=r * 0.5, around=leaves)]


@family('cactus', 'desert cactus', 'saguaro', group='nature')
def cactus(s):
    h = s.overall('tall', 50, 180, 10)
    r = h * 0.11
    lines = [part('pot'), add('lathe', P(r * 1.5, 0), P(r * 2, h * 0.2), sharp=1, wall=2), part('trunk'), add('pipe', P(0, 0, 3), P(0, 0, h - r), r=r, sharp=1), part('arms'),
             add('pipe', P(0, 0, h * 0.42), P(r * 1.7, 0, h * 0.45), P(r * 2, 0, h * 0.72), r=r * 0.62), add('pipe', P(0, 0, h * 0.56), P(-r * 1.7, 0, h * 0.6), P(-r * 2, 0, h * 0.86), r=r * 0.62)]
    return lines


@family('flower', 'daisy', 'simple flower', 'tulip', group='nature')
def flower(s):
    d = s.overall('wide', 40, 120, 5)
    petals = s.count('petals', 4, 12, 7, ['with {} petals', '{} petals'])
    r = d / 2
    stem = s.yes('stem', 0.4, ['with a stem', 'on a stem'])
    z = r * 2.6 if stem else 2
    lines = [part('petals'), add('egg', r * 0.42, r * 0.2, r * 0.1, at=(r * 0.58, 0, z), around=petals), part('center'), add('ball', r * 0.26, at=(0, 0, z))]
    if stem:
        lines += [part('stem'), add('pipe', P(0, 0, 0), P(r * 0.1, 0, z * 0.5), P(0, 0, z), r=r * 0.06), part('base'), add('cyl', r * 0.4, 3)]
    return lines


@family('mushroom', 'toadstool', 'fairy mushroom', group='nature')
def mushroom(s):
    h = s.overall('tall', 40, 130, 5)
    r = h * 0.48
    lines = [part('stem'), add('lathe', P(r * 0.44, 0), P(r * 0.3, h * 0.3), P(r * 0.34, h * 0.62), P(0, h * 0.62)),
             part('cap'), add('lathe', P(r, h * 0.56), P(r * 0.82, h * 0.78), P(r * 0.4, h * 0.97), P(0, h))]
    if s.yes('spots', 0.5, ['with spots', 'spotted', 'with dots']):
        lines += [part('spots'), add('ball', r * 0.1, at=(r * 0.78, 0, h * 0.72), around=7), add('ball', r * 0.09, at=(r * 0.4, 0, h * 0.92), around=5)]
    return lines


@family('apple', 'red apple', group='nature')
def apple(s):
    d = s.overall('wide', 40, 110, 5)
    r = d / 2
    h = d * 0.92
    return [part('fruit'), add('lathe', P(r * 0.18, h * 0.02), P(r * 0.62, 0), P(r * 0.98, h * 0.42), P(r * 0.9, h * 0.8), P(r * 0.5, h), P(0, h * 0.86)),
            cut('egg', r * 0.28, r * 0.28, h * 0.08, at=(0, 0, 0)),
            part('stem'), add('pipe', P(0, 0, h * 0.82), P(r * 0.1, 0, h * 1.14), r=r * 0.05), part('leaf'), add('egg', r * 0.32, r * 0.14, r * 0.03, rot=(0, -20, 0), at=(r * 0.34, 0, h * 1.03))]


@family('pumpkin', 'halloween pumpkin', 'jack o lantern', group='nature')
def pumpkin(s):
    d = s.overall('wide', 50, 150, 10)
    r = d / 2
    h = r * 1.5
    ribs = s.count('ribs', 8, 14, 10, ['with {} ribs'])
    lantern = s.yes('face', 0.35, ['with a carved face', 'with a scary face', 'carved'])
    lines = [part('ribs'), add('egg', r * 0.5, r * 0.46, h * 0.5, at=(r * 0.5, 0, h * 0.5), around=ribs),
             part('core'), add('egg', r * 0.8, r * 0.8, h * 0.46, at=(0, 0, h * 0.5)),
             part('stem'), add('pipe', P(0, 0, h * 0.92), P(r * 0.12, 0, h * 1.2), r=r * 0.1)]
    if lantern:
        lines += [part('face'), cut('poly', 3, r * 0.17, r, rot=(90, 0, 0), at=(r * 0.33, -r * 0.4, h * 0.65), mirror='x'), cut('poly', 3, r * 0.11, r, rot=(90, 0, 0), at=(0, -r * 0.4, h * 0.5)), cut('box', r * 0.8, r * 1.2, r * 0.16, at=(0, -r, h * 0.26))]
    return lines


@family('leaf', 'tree leaf', 'maple leaf', group='nature')
def leaf(s):
    l = s.overall('long', 50, 140, 5)
    t = 3
    outline = [P(0, 0), P(l * 0.28, l * 0.15), P(l * 0.34, l * 0.42), P(l * 0.22, l * 0.72), P(0, l), P(-l * 0.22, l * 0.72), P(-l * 0.34, l * 0.42), P(-l * 0.28, l * 0.15)]
    return [add('shape', *outline, t, edge=l * 0.02), part('stem'), add('pipe', P(0, -l * 0.18, t * 0.7), P(0, l * 0.8, t * 0.7), r=1.4, sharp=1),
            part('veins'), add('pipe', P(0, l * 0.26, t * 0.8), P(l * 0.22, l * 0.42, t * 0.8), r=0.8, sharp=1, mirror='x'), add('pipe', P(0, l * 0.5, t * 0.8), P(l * 0.18, l * 0.68, t * 0.8), r=0.8, sharp=1, mirror='x')]


@family('rock', 'stone', 'boulder', 'pebble', group='nature')
def rock(s):
    k = s.scale(1) * s.pick(14, 18, 22)
    r = s.r
    items = [egg(k * 1.3, k, k * 0.8, at=(0, 0, k * 0.7))]
    for i in range(5):
        a = r.random() * 6.28
        items.append(ball(k * (0.4 + r.random() * 0.3), at=(k * math.cos(a) * 0.8, k * math.sin(a) * 0.7, k * (0.4 + r.random() * 0.6))))
    return soft(k * 0.12, *items)


@family('cloud', 'fluffy cloud', group='nature')
def cloud(s):
    w = s.overall('long', 50, 160, 10)
    k = w / 6
    return soft(k * 0.35, ball(k * 1.1, at=(-k * 1.6, 0, k * 1.1)), ball(k * 1.6, at=(-k * 0.2, 0, k * 1.7)), ball(k * 1.3, at=(k * 1.4, 0, k * 1.4)), ball(k * 0.9, at=(k * 2.5, 0, k * 0.95)),
                egg(k * 2.9, k * 1.1, k * 0.8, at=(0, 0, k * 0.8)))


@family('diamond gem', 'diamond', 'gemstone', 'crystal gem', group='nature')
def gem(s):
    d = s.overall('wide', 20, 90, 5)
    r = d / 2
    h = r * 0.5
    sides = s.count('facets', 6, 16, 10, ['with {} facets'])
    return [part('crown'), add('poly', sides, r, h * 0.8, top=r * 0.58, at=(0, 0, r * 0.9)), part('pavilion'), add('poly', sides, r, r * 0.92, top=0.1, rot=(180, 0, 0), at=(0, 0, r * 0.92))]


@family('crystal cluster', 'crystals', 'quartz crystal', 'crystal', group='nature')
def crystal(s):
    h = s.overall('tall', 50, 150, 10)
    r = s.r
    lines = [part('rock base'), add('cyl', h * 0.32, h * 0.1, top=h * 0.26)]
    for i in range(s.pick(5, 6, 7)):
        a = i * 67
        tall = h * (0.5 + 0.5 * r.random()) if i else h
        width = tall * 0.13
        tilt = 0 if i == 0 else 8 + r.random() * 18
        lines += [add('poly', 6, width, tall * 0.8, rot=(0, tilt, a), at=(h * 0.03 * (i > 0) * math.cos(math.radians(a)), h * 0.03 * (i > 0) * math.sin(math.radians(a)), h * 0.05)) + '',
                  add('poly', 6, width, tall * 0.22, top=0, rot=(0, tilt, a), at=(tall * 0.8 * math.sin(math.radians(tilt)) * math.cos(math.radians(a)) + h * 0.03 * (i > 0) * math.cos(math.radians(a)),
                                                                                tall * 0.8 * math.sin(math.radians(tilt)) * math.sin(math.radians(a)) + h * 0.03 * (i > 0) * math.sin(math.radians(a)),
                                                                                tall * 0.8 * math.cos(math.radians(tilt)) + h * 0.05))]
    return lines


# ---- Buildings

@family('house', 'small house', 'cottage', 'toy house', group='building')
def house(s):
    w = s.overall('long', 50, 180, 10)
    d = w * 0.8
    h = w * 0.55
    roof = w * 0.45
    return [part('walls'), add('box', w, d, h), cut('box', w - 5, d - 5, h, at=(0, 0, 2.5)),
            part('roof'), add('shape', P(-d / 2 - 4, 0), P(d / 2 + 4, 0), P(0, roof), w + 8, rot=(90, 0, 90), at=(-w / 2 - 4, 0, h - 1)),
            part('door'), cut('box', w * 0.2, 8, h * 0.62, at=(0, -d / 2, 1)),
            part('windows'), cut('box', w * 0.16, 8, h * 0.28, at=(w * 0.3, -d / 2, h * 0.34), mirror='x'), cut('box', 8, d * 0.2, h * 0.28, at=(w / 2, 0, h * 0.34), mirror='x'),
            part('chimney'), add('box', w * 0.1, w * 0.1, roof * 0.9, at=(w * 0.26, d * 0.2, h + roof * 0.25))]


@family('castle', 'fort', 'toy castle', 'medieval castle', held=('fortress', 'stronghold'), group='building')
def castle(s):
    w = s.overall('wide', 80, 240, 10)
    h = w * 0.34
    towers = s.count('towers', 4, 4, 4, [])
    r = w * 0.12
    return [part('walls'), add('box', w, w, h, at=(0, 0, 0)), cut('box', w - 8, w - 8, h, at=(0, 0, 3)),
            part('battlements'), cut('box', w * 0.05, w + 2, h * 0.18, at=(-w * 0.36, 0, h * 0.84), row=(9, w * 0.09, 0, 0)), cut('box', w + 2, w * 0.05, h * 0.18, at=(0, -w * 0.36, h * 0.84), row=(9, 0, w * 0.09, 0)),
            part('towers'), add('cyl', r, h * 1.6, grid=(2, 2, w, w)), add('cyl', r * 1.2, h * 0.16, grid=(2, 2, w, w), at=(0, 0, h * 1.6)),
            part('tower roofs'), add('cyl', r * 1.25, h * 0.75, top=0, at=(0, 0, h * 1.75), grid=(2, 2, w, w)),
            part('gate'), add('box', w * 0.3, w * 0.1, h * 1.2, at=(0, -w / 2, 0)), cut('box', w * 0.18, w * 0.16, h * 0.55, at=(0, -w / 2, 1)), cut('cyl', w * 0.09, w * 0.16, rot=(90, 0, 0), at=(0, -w / 2 + w * 0.08, h * 0.55 + 1)),
            part('keep'), add('box', w * 0.4, w * 0.4, h * 1.7, at=(0, w * 0.1, 0)), add('poly', 4, w * 0.3, h * 0.7, top=0, rot=(0, 0, 45), at=(0, w * 0.1, h * 1.7))]


@family('tower', 'watch tower', 'castle tower', 'stone tower', group='building')
def tower(s):
    h = s.overall('tall', 80, 240, 10)
    r = h * 0.2
    return [part('tower'), add('cyl', r, h * 0.8, top=r * 0.85), part('top'), add('cyl', r * 1.15, h * 0.16, at=(0, 0, h * 0.8)),
            part('battlements'), cut('box', r * 0.36, r * 3, h * 0.08, at=(0, 0, h * 0.9), around=4), cut('cyl', r * 0.92, h * 0.1, at=(0, 0, h * 0.88)),
            part('door'), cut('box', r * 0.5, r, h * 0.2, at=(0, -r * 0.9, 0)), part('windows'), cut('box', r * 0.2, r * 2.4, h * 0.08, at=(0, 0, h * 0.45), around=3)]


@family('lighthouse', 'light house', group='building')
def lighthouse(s):
    h = s.overall('tall', 100, 280, 10)
    r = h * 0.14
    return [part('rock'), add('cyl', r * 1.8, h * 0.05, top=r * 1.5), part('tower'), add('cyl', r * 1.1, h * 0.72, top=r * 0.62, at=(0, 0, h * 0.04)),
            part('stripes'), add('tube', r * 0.98, r * 0.5, h * 0.06, at=(0, 0, h * 0.38)), add('tube', r * 0.86, r * 0.4, h * 0.06, at=(0, 0, h * 0.56)),
            part('gallery'), add('cyl', r * 0.86, h * 0.02, at=(0, 0, h * 0.76)), part('lantern'), add('poly', 8, r * 0.48, h * 0.1, at=(0, 0, h * 0.78)), part('roof'), add('cyl', r * 0.62, h * 0.12, top=0, at=(0, 0, h * 0.88)),
            part('door'), cut('box', r * 0.4, r * 0.6, h * 0.09, at=(0, -r * 1.05, h * 0.05))]


@family('windmill', 'old windmill', 'dutch windmill', group='building')
def windmill(s):
    h = s.overall('tall', 80, 220, 10)
    r = h * 0.2
    blades = 4
    return [part('tower'), add('cyl', r, h * 0.72, top=r * 0.62), part('cap'), add('cyl', r * 0.7, h * 0.14, top=0, at=(0, 0, h * 0.72)),
            part('axle'), add('cyl', r * 0.1, r * 1.2, rot=(90, 0, 0), at=(0, -r * 0.4, h * 0.72)),
            part('sails'), add('box', r * 0.34, 2.5, h * 0.4, rot=(0, 0, 0), at=(0, -r * 1.02, h * 0.74)),
            add('box', r * 0.34, 2.5, h * 0.4, rot=(0, 180, 0), at=(0, -r * 1.02, h * 0.74)), add('box', r * 0.34, 2.5, h * 0.4, rot=(0, 90, 0), at=(0, -r * 1.02, h * 0.72)), add('box', r * 0.34, 2.5, h * 0.4, rot=(0, -90, 0), at=(0, -r * 1.02, h * 0.72)),
            part('door'), cut('box', r * 0.4, r * 0.6, h * 0.14, at=(0, -r * 0.95, 0))]


@family('skyscraper', 'office tower', 'tall building', 'high rise', group='building')
def skyscraper(s):
    h = s.overall('tall', 100, 320, 20)
    w = h * 0.22
    floors = int(h // 12)
    return [part('lower'), add('box', w * 1.3, w * 1.3, h * 0.45), part('middle'), add('box', w, w, h * 0.36, at=(0, 0, h * 0.44)), part('upper'), add('box', w * 0.7, w * 0.7, h * 0.18, at=(0, 0, h * 0.79)), part('spire'), add('cyl', w * 0.08, h * 0.12, top=0.5, at=(0, 0, h * 0.96)),
            part('windows'), cut('box', w * 1.34, w * 0.9, 1.5, at=(0, 0, 8), row=(int(floors * 0.42), 0, 0, 12)), cut('box', w * 0.9, w * 1.34, 1.5, at=(0, 0, 8), row=(int(floors * 0.42), 0, 0, 12))]


@family('temple', 'greek temple', 'parthenon', group='building')
def temple(s):
    l = s.overall('long', 100, 240, 10)
    w = l * 0.6
    h = l * 0.3
    cols = s.count('columns', 4, 8, 6, ['with {} columns', '{} columns'])
    return [part('steps'), add('box', l, w, h * 0.05), add('box', l * 0.96, w * 0.94, h * 0.05, at=(0, 0, h * 0.045)), add('box', l * 0.92, w * 0.88, h * 0.05, at=(0, 0, h * 0.09)),
            part('columns'), add('cyl', l * 0.028, h * 0.7, top=l * 0.024, at=(-l * 0.4, -w * 0.36, h * 0.13), row=(cols, l * 0.8 / (cols - 1), 0, 0)), add('cyl', l * 0.028, h * 0.7, top=l * 0.024, at=(-l * 0.4, w * 0.36, h * 0.13), row=(cols, l * 0.8 / (cols - 1), 0, 0)),
            part('roof beam'), add('box', l * 0.92, w * 0.88, h * 0.1, at=(0, 0, h * 0.82)),
            part('roof'), add('shape', P(-w * 0.46, 0), P(w * 0.46, 0), P(0, h * 0.28), l * 0.94, rot=(90, 0, 90), at=(-l * 0.47, 0, h * 0.91))]


@family('igloo', 'ice house', 'snow house', group='building')
def igloo(s):
    d = s.overall('wide', 50, 160, 10)
    r = d / 2
    return [part('dome'), add('ball', r), keep('box', d * 3, d * 3, r), cut('ball', r * 0.88),
            part('entrance'), add('box', r * 0.6, r * 0.8, r * 0.45, at=(0, -r * 1.05, 0)), add('cyl', r * 0.3, r * 0.8, rot=(90, 0, 0), at=(0, -r * 0.65, r * 0.45)),
            cut('box', r * 0.38, r * 1.4, r * 0.35, at=(0, -r * 1, 0)), cut('cyl', r * 0.19, r * 1.4, rot=(90, 0, 0), at=(0, -r * 0.3, r * 0.35)),
            part('blocks'), cut('ring', r * 0.95, 0.7, at=(0, 0, r * 0.3)), cut('ring', r * 0.8, 0.7, at=(0, 0, r * 0.6)), cut('ring', r * 0.54, 0.7, at=(0, 0, r * 0.84)),
            part('floor'), add('cyl', r * 0.9, 2.5)]


@family('tent', 'camping tent', 'pup tent', group='building')
def tent(s):
    l = s.overall('long', 60, 200, 10)
    w = l * 0.75
    h = l * 0.6
    return [part('tent'), add('shape', P(-w / 2, 0), P(w / 2, 0), P(0, h), l, rot=(90, 0, 90), at=(-l / 2, 0, 0)), cut('shape', P(-w / 2 + 3, 0), P(w / 2 - 3, 0), P(0, h - 5), l - 6, rot=(90, 0, 90), at=(-l / 2 + 3, 0, 2)),
            part('door'), cut('shape', P(-w * 0.2, 0), P(w * 0.2, 0), P(0, h * 0.7), 8, rot=(90, 0, 90), at=(-l / 2 - 2, 0, 0)), part('floor'), add('box', l, w, 2)]


@family('bridge', 'arch bridge', 'stone bridge', group='building')
def bridge(s):
    l = s.overall('long', 100, 300, 20)
    w = l * 0.26
    h = l * 0.22
    arches = s.count('arches', 1, 5, 3, ['with {} arches', '{} arches', '{} arch'], always=0.5)
    gap = l / arches
    return [part('deck'), add('box', l, w, h), part('arches'), cut('cyl', gap * 0.36, w + 2, rot=(90, 0, 0), at=(-l / 2 + gap / 2, w / 2 + 1, h * 0.25), row=(arches, gap, 0, 0)), cut('box', gap * 0.72, w + 2, h * 0.3, at=(-l / 2 + gap / 2, 0, -0.5), row=(arches, gap, 0, 0)),
            part('railings'), add('box', l, w * 0.08, h * 0.28, at=(0, w * 0.46, h - 0.5), mirror='y')]


# ---- Vehicles

@family('rocket', 'space rocket', 'toy rocket', 'rocketship', held=('moon rocket',), group='vehicle')
def rocket(s):
    h = s.overall('tall', 80, 300, 20)
    r = h * 0.1
    fins = s.count('fins', 3, 6, s.pick(3, 4), ['with {} fins', '{} fins'], always=0.3)
    return [part('body'), add('lathe', P(r * 0.7, 0), P(r, h * 0.2), P(r, h * 0.6), P(r * 0.5, h * 0.9), P(0, h)),
            part('fins'), add('shape', P(0, 0), P(r * 1.2, -h * 0.05), P(r * 1.1, h * 0.04), P(0, h * 0.25), r * 0.14, rot=(90, 0, 0), at=(r * 0.7, r * 0.07, h * 0.05), around=fins),
            part('window'), add('ring', r * 0.24, r * 0.06, rot=(90, 0, 0), at=(0, -r * 0.98, h * 0.62)), cut('cyl', r * 0.2, r * 0.16, rot=(90, 0, 0), at=(0, -r * 0.88, h * 0.62)),
            part('nozzle'), add('cyl', r * 0.42, h * 0.05, top=r * 0.6, rot=(180, 0, 0), at=(0, 0, h * 0.01))]


@family('spaceship', 'space ship', 'star fighter', 'starship', 'sci fi ship', group='vehicle')
def spaceship(s):
    l = s.overall('long', 80, 300, 20)
    return flat([part('hull')], soft(l * 0.04, egg(l * 0.4, l * 0.1, l * 0.07, at=(0, 0, l * 0.1)), limb((l * 0.3, 0, l * 0.1), l * 0.06, (l * 0.5, 0, l * 0.1), l * 0.012), limb((-l * 0.2, 0, l * 0.1), l * 0.1, (-l * 0.42, 0, l * 0.1), l * 0.08)),
                [part('wings'), add('shape', P(l * 0.15, l * 0.05), P(-l * 0.3, l * 0.42), P(-l * 0.4, l * 0.42), P(-l * 0.25, l * 0.05), l * 0.018, at=(0, 0, l * 0.09), mirror='y'),
                 part('engines'), add('cyl', l * 0.04, l * 0.2, rot=(0, 90, 0), at=(-l * 0.5, l * 0.25, l * 0.09), mirror='y'),
                 part('cockpit'), add('egg', l * 0.1, l * 0.05, l * 0.035, at=(l * 0.16, 0, l * 0.16))])


@family('ufo', 'flying saucer', 'alien spaceship', group='vehicle')
def ufo(s):
    d = s.overall('wide', 60, 200, 10)
    r = d / 2
    return [part('saucer'), add('lathe', P(r * 0.5, 0), P(r, r * 0.16), P(r * 0.55, r * 0.32), P(0, r * 0.36)), part('dome'), add('ball', r * 0.36, at=(0, 0, r * 0.32)),
            part('lights'), add('ball', r * 0.06, at=(r * 0.84, 0, r * 0.13), around=8), part('legs'), add('cyl', r * 0.03, r * 0.2, top=r * 0.05, rot=(180, 0, 0), at=(r * 0.45, 0, r * 0.1), around=3)]


@family('airplane', 'plane', 'jet', 'toy plane', 'aeroplane', held=('passenger jet',), group='vehicle')
def airplane(s):
    l = s.overall('long', 80, 280, 20)
    r = l * 0.06
    return [part('body'), add('lathe', P(0, 0), P(r * 0.9, l * 0.1), P(r, l * 0.5), P(r * 0.7, l * 0.85), P(0, l), rot=(0, 90, 0), at=(-l / 2, 0, l * 0.1)),
            part('wings'), add('shape', P(l * 0.1, 0), P(-l * 0.1, 0), P(-l * 0.22, l * 0.5), P(-l * 0.14, l * 0.5), l * 0.02, at=(0, 0, l * 0.09), mirror='y'),
            part('tail'), add('shape', P(-l * 0.38, 0), P(-l * 0.46, 0), P(-l * 0.48, l * 0.18), P(-l * 0.43, l * 0.18), l * 0.012, at=(0, 0, l * 0.1), mirror='y'), add('shape', P(-l * 0.32, 0), P(-l * 0.46, 0), P(-l * 0.5, l * 0.2), P(-l * 0.44, l * 0.2), l * 0.015, rot=(90, 0, 0), at=(0, l * 0.0075, l * 0.13))]


@family('helicopter', 'chopper', 'toy helicopter', group='vehicle')
def helicopter(s):
    l = s.overall('long', 80, 240, 20)
    return flat([part('body')], soft(l * 0.04, egg(l * 0.26, l * 0.15, l * 0.15, at=(l * 0.12, 0, l * 0.22)), limb((0, 0, l * 0.24), l * 0.08, (-l * 0.5, 0, l * 0.28), l * 0.022)),
                [part('rotor'), add('cyl', l * 0.02, l * 0.1, at=(l * 0.08, 0, l * 0.36)), add('box', l * 0.85, l * 0.04, l * 0.012, at=(l * 0.08, 0, l * 0.45)), add('box', l * 0.04, l * 0.85, l * 0.012, at=(l * 0.08, 0, l * 0.45)),
                 part('tail rotor'), add('box', l * 0.02, l * 0.2, l * 0.012, rot=(90, 0, 0), at=(-l * 0.5, l * 0.025, l * 0.28)),
                 part('skids'), add('pipe', P(-l * 0.1, l * 0.15, 2), P(l * 0.34, l * 0.15, 2), r=l * 0.012, sharp=1, mirror='y'), add('box', l * 0.012, l * 0.3, l * 0.1, at=(l * 0.2, 0, 1)), add('box', l * 0.012, l * 0.3, l * 0.1, at=(0, 0, 1))])


@family('car', 'toy car', 'sports car', 'race car', group='vehicle')
def car(s):
    l = s.overall('long', 60, 220, 10)
    w = l * 0.45
    h = l * 0.2
    wheel_r = l * 0.1
    return [part('lower body'), add('box', l, w, h, round=l * 0.04, at=(0, 0, wheel_r * 0.8)),
            part('cabin'), add('shape', P(-l * 0.32, 0), P(l * 0.2, 0), P(l * 0.06, h * 0.9), P(-l * 0.2, h * 0.9), w * 0.84, rot=(90, 0, 0), at=(0, w * 0.42, wheel_r * 0.8 + h - 1)),
            part('windows'), cut('shape', P(-l * 0.27, 1), P(l * 0.14, 1), P(l * 0.03, h * 0.72), P(-l * 0.17, h * 0.72), w, rot=(90, 0, 0), at=(0, w / 2, wheel_r * 0.8 + h)),
            part('wheel arches'), cut('cyl', wheel_r * 1.15, w * 0.2, rot=(90, 0, 0), at=(l * 0.28, w / 2 + 1, wheel_r), mirror='xy'),
            part('wheels'), add('cyl', wheel_r, w * 0.96, rot=(90, 0, 0), at=(l * 0.28, w * 0.48, wheel_r), mirror='x'),
            part('hubs'), cut('cyl', wheel_r * 0.5, 1.5, rot=(90, 0, 0), at=(l * 0.28, w * 0.5, wheel_r), mirror='x')]


@family('truck', 'pickup truck', 'toy truck', 'lorry', group='vehicle')
def truck(s):
    l = s.overall('long', 80, 240, 10)
    w = l * 0.42
    h = l * 0.16
    wheel_r = l * 0.09
    return [part('chassis'), add('box', l, w, h, edge=2, at=(0, 0, wheel_r)),
            part('cab'), add('box', l * 0.3, w, l * 0.24, edge=3, at=(l * 0.34, 0, wheel_r + h - 1)), part('windshield'), cut('box', l * 0.06, w * 0.84, l * 0.1, at=(l * 0.48, 0, wheel_r + h + l * 0.1)), part('side windows'), cut('box', l * 0.16, w + 2, l * 0.1, at=(l * 0.34, 0, wheel_r + h + l * 0.1)),
            part('bed'), cut('box', l * 0.54, w * 0.84, h * 0.7, at=(-l * 0.18, 0, wheel_r + h * 0.4)),
            part('wheels'), add('cyl', wheel_r, w * 1.04, rot=(90, 0, 0), at=(l * 0.32, w * 0.52, wheel_r), mirror='x'), add('cyl', wheel_r * 0.5, w * 1.1, rot=(90, 0, 0), at=(l * 0.32, w * 0.55, wheel_r), mirror='x')]


@family('bus', 'school bus', 'toy bus', 'double decker bus', group='vehicle')
def bus(s):
    l = s.overall('long', 80, 240, 10)
    w = l * 0.32
    h = l * 0.32
    wheel_r = l * 0.07
    windows = s.count('windows', 4, 8, 6, ['with {} windows'])
    gap = l * 0.8 / windows
    return [part('body'), add('box', l, w, h, round=l * 0.03, at=(0, 0, wheel_r * 0.8)), part('windows'), cut('box', gap * 0.7, w + 2, h * 0.3, at=(-l * 0.42 + gap / 2, 0, wheel_r * 0.8 + h * 0.55), row=(windows, gap, 0, 0)),
            part('windshield'), cut('box', l * 0.05, w * 0.84, h * 0.34, at=(l * 0.49, 0, wheel_r * 0.8 + h * 0.5)), part('wheel arches'), cut('cyl', wheel_r * 1.15, w * 0.2, rot=(90, 0, 0), at=(l * 0.3, w / 2 + 1, wheel_r), mirror='xy'),
            part('wheels'), add('cyl', wheel_r, w * 0.96, rot=(90, 0, 0), at=(l * 0.3, w * 0.48, wheel_r), mirror='x')]


@family('train engine', 'steam train', 'steam locomotive', 'toy train', 'locomotive', group='vehicle')
def train(s):
    l = s.overall('long', 80, 240, 10)
    r = l * 0.13
    wheel_r = l * 0.08
    return [part('frame'), add('box', l, r * 1.8, l * 0.05, at=(0, 0, wheel_r)), part('boiler'), add('cyl', r, l * 0.62, rot=(0, 90, 0), at=(-l * 0.1, 0, wheel_r + r)),
            part('cab'), add('box', l * 0.3, r * 2, r * 2.6, at=(-l * 0.34, 0, wheel_r)), cut('box', l * 0.15, r * 2.4, r * 0.8, at=(-l * 0.34, 0, wheel_r + r * 1.4)), add('box', l * 0.36, r * 2.3, l * 0.03, at=(-l * 0.34, 0, wheel_r + r * 2.6)),
            part('funnel'), add('cyl', r * 0.3, r * 1.2, top=r * 0.48, at=(l * 0.32, 0, wheel_r + r * 1.8)), part('dome'), add('ball', r * 0.42, at=(l * 0.08, 0, wheel_r + r * 1.95)),
            part('wheels'), add('cyl', wheel_r, r * 1.9, rot=(90, 0, 0), at=(-l * 0.32, r * 0.95, wheel_r), row=(3, l * 0.28, 0, 0))]


@family('boat', 'row boat', 'small boat', 'toy boat', 'sailboat', 'sail boat', held=('dinghy',), group='vehicle')
def boat(s):
    l = s.overall('long', 80, 280, 10)
    w = l * 0.36
    h = l * 0.2
    sail = s.yes('sail', 0.5, ['with a sail', 'with a mast and sail'])
    k = w / 2
    outline = [P(l * 0.5, 0), P(l * 0.25, k * 0.85), P(-l * 0.1, k), P(-l * 0.5, k * 0.72), P(-l * 0.5, -k * 0.72), P(-l * 0.1, -k), P(l * 0.25, -k * 0.85)]
    inner = [P(l * 0.44, 0), P(l * 0.23, k * 0.74), P(-l * 0.1, k * 0.88), P(-l * 0.44, k * 0.6), P(-l * 0.44, -k * 0.6), P(-l * 0.1, -k * 0.88), P(l * 0.23, -k * 0.74)]
    lines = [part('hull'), add('shape', *outline, h, taper=1.0, edge=l * 0.02), cut('shape', *inner, h, at=(0, 0, h * 0.25)),
             part('keel shape'), cut('box', l * 1.3, w, h * 0.3, rot=(0, -4, 0), at=(l * 0.5, 0, -h * 0.3))]
    if sail:
        lines += [part('mast'), add('cyl', l * 0.012, l * 0.85, at=(l * 0.06, 0, h * 0.2)), part('sail'), add('shape', P(l * 0.04, h * 0.5), P(-l * 0.36, h * 0.5), P(l * 0.04, l * 0.85), l * 0.012, rot=(90, 0, 0), at=(0, l * 0.006, 0))]
    else:
        lines += [part('bench'), add('box', w * 0.08, w * 0.9, h * 0.1, at=(0, 0, h * 0.6))]
    return lines


@family('submarine', 'yellow submarine', 'toy submarine', group='vehicle')
def submarine(s):
    l = s.overall('long', 80, 280, 10)
    r = l * 0.14
    return [part('hull'), add('egg', l * 0.5, r, r, at=(0, 0, r)), part('tower'), add('box', l * 0.2, r * 0.8, r * 0.9, edge=r * 0.3, at=(l * 0.03, 0, r * 1.7)), part('periscope'), add('pipe', P(l * 0.05, 0, r * 2.4), P(l * 0.05, 0, r * 3.2), P(l * 0.1, 0, r * 3.2), r=r * 0.07, sharp=1),
            part('propeller'), add('box', r * 0.1, r * 1.2, r * 0.25, at=(-l * 0.5, 0, r * 0.88)), add('box', r * 0.1, r * 0.25, r * 1.2, at=(-l * 0.5, 0, r * 0.4)), part('portholes'), cut('cyl', r * 0.14, r * 0.3, rot=(90, 0, 0), at=(-l * 0.2, -r * 0.82, r * 1.1), row=(3, l * 0.2, 0, 0)), cut('cyl', r * 0.14, r * 0.3, rot=(-90, 0, 0), at=(-l * 0.2, r * 0.82, r * 1.1), row=(3, l * 0.2, 0, 0)),
            part('flat bottom'), cut('box', l * 1.2, r * 3, r * 0.2, at=(0, 0, -r * 0.1))]


@family('tank', 'army tank', 'toy tank', group='vehicle')
def tank(s):
    l = s.overall('long', 80, 240, 10)
    w = l * 0.56
    h = l * 0.13
    return [part('tracks'), add('box', l, w * 0.28, h * 1.3, round=h * 0.5, at=(0, w * 0.36, 0), mirror='y'), part('wheels'), cut('cyl', h * 0.32, w * 0.32, rot=(90, 0, 0), at=(-l * 0.36, w * 0.52, h * 0.65), row=(5, l * 0.18, 0, 0)), cut('cyl', h * 0.32, w * 0.32, rot=(90, 0, 0), at=(-l * 0.36, -w * 0.2, h * 0.65), row=(5, l * 0.18, 0, 0)),
            part('hull'), add('box', l * 0.92, w * 0.6, h * 1.3, edge=2, at=(0, 0, h * 0.5)), part('turret'), add('cyl', w * 0.3, h, top=w * 0.25, at=(0, 0, h * 1.75)), part('gun'), add('cyl', w * 0.05, l * 0.56, rot=(0, 90, 0), at=(w * 0.2, 0, h * 2.2))]


# ---- Animals and characters: a soft block plus eyes

def _eyes(x, y, z, r):
    return add('ball', r, at=(x, y, z), mirror='y')


def _cut_bottom(k):
    """A flat base for printing: everything below 1 mm goes."""
    return part('flat bottom'), cut('box', 400, 400, 20, at=(0, 0, -19))


@family('rubber duck', 'duck', 'duckling', 'bath duck', group='animal')
def duck(s):
    k = s.scale(1)
    return flat(soft(k * 5, egg(30 * k, 23 * k, 20 * k, at=(0, 0, 21 * k)), ball(15 * k, at=(19 * k, 0, 48 * k)), limb((-24 * k, 0, 26 * k), 12 * k, (-38 * k, 0, 40 * k), 3 * k),
                     egg(7 * k, 2 * k, 9 * k, rot=(0, 20, 0), at=(0, 22 * k, 26 * k), mirror='y')),
                [part('beak'), add('egg', 9 * k, 7 * k, 2.5 * k, at=(35 * k, 0, 46 * k)), part('eyes'), _eyes(29 * k, 8 * k, 54 * k, 2.2 * k)], _cut_bottom(k * 10))


@family('cat', 'kitten', 'sitting cat', 'kitty', held=('tabby',), group='animal')
def cat(s):
    k = s.scale(1)
    return flat(soft(k * 4, egg(19 * k, 17 * k, 24 * k, at=(0, 0, 24 * k)), ball(15 * k, at=(5 * k, 0, 54 * k)),
                     limb((-14 * k, 0, 6 * k), 5 * k, (-32 * k, 8 * k, 6 * k), 4 * k), limb((-32 * k, 8 * k, 6 * k), 4 * k, (-30 * k, 18 * k, 18 * k), 3 * k),
                     limb((13 * k, 6 * k, 5 * k), 5 * k, (13 * k, 6 * k, 28 * k), 5 * k, mirror='y'),
                     limb((4 * k, 9 * k, 64 * k), 5 * k, (3 * k, 11 * k, 75 * k), 1.2 * k, mirror='y'), egg(6 * k, 8 * k, 5 * k, at=(17 * k, 0, 49 * k))),
                [part('eyes'), _eyes(18 * k, 6 * k, 57 * k, 2.4 * k), part('nose'), add('ball', 1.6 * k, at=(23 * k, 0, 51 * k))], _cut_bottom(k * 10))


@family('dog', 'puppy', 'toy dog', 'doggo', group='animal')
def dog(s):
    k = s.scale(1)
    return flat(soft(k * 4, egg(26 * k, 15 * k, 15 * k, at=(0, 0, 30 * k)), ball(13 * k, at=(24 * k, 0, 50 * k)), egg(10 * k, 7 * k, 6 * k, at=(36 * k, 0, 46 * k)),
                     limb((16 * k, 9 * k, 25 * k), 5 * k, (16 * k, 9 * k, 4 * k), 4.5 * k, mirror='y'), limb((-16 * k, 9 * k, 25 * k), 6 * k, (-16 * k, 9 * k, 4 * k), 4.5 * k, mirror='y'),
                     limb((-24 * k, 0, 36 * k), 4 * k, (-38 * k, 0, 50 * k), 2 * k), limb((20 * k, 12 * k, 58 * k), 5 * k, (16 * k, 15 * k, 42 * k), 4 * k, mirror='y')),
                [part('eyes'), _eyes(33 * k, 6 * k, 55 * k, 2.2 * k), part('nose'), add('ball', 2.6 * k, at=(45 * k, 0, 48 * k))], _cut_bottom(k * 10))


@family('teddy bear', 'bear', 'cute bear', 'stuffed bear', held=('plush bear',), group='animal')
def bear(s):
    k = s.scale(1)
    return flat(soft(k * 3, egg(20 * k, 19 * k, 24 * k, at=(0, 0, 26 * k)), ball(17 * k, at=(2 * k, 0, 60 * k)), ball(6 * k, at=(0, 15 * k, 74 * k), mirror='y'), egg(8 * k, 7 * k, 6 * k, at=(16 * k, 0, 56 * k)),
                     limb((13 * k, 14 * k, 8 * k), 8 * k, (30 * k, 18 * k, 7 * k), 8 * k, mirror='y'), limb((6 * k, 17 * k, 40 * k), 6 * k, (18 * k, 25 * k, 26 * k), 6 * k, mirror='y'),
                     ball(7 * k, at=(14 * k, 0, 26 * k))),
                [part('eyes'), _eyes(16 * k, 7 * k, 65 * k, 2.2 * k), part('nose'), add('ball', 2.6 * k, at=(23 * k, 0, 58 * k))], _cut_bottom(k * 2))


@family('rabbit', 'bunny', 'easter bunny', 'hare', group='animal')
def rabbit(s):
    k = s.scale(1)
    return flat(soft(k * 4, egg(22 * k, 17 * k, 24 * k, at=(-3 * k, 0, 24 * k)), ball(13 * k, at=(10 * k, 0, 52 * k)), limb((6 * k, 5 * k, 62 * k), 4.5 * k, (0, 8 * k, 90 * k), 4 * k, mirror='y'),
                     limb((-9 * k, 13 * k, 7 * k), 7 * k, (13 * k, 16 * k, 5 * k), 5 * k, mirror='y'), limb((12 * k, 8 * k, 28 * k), 4 * k, (14 * k, 8 * k, 6 * k), 3.5 * k, mirror='y'), ball(6 * k, at=(-25 * k, 0, 16 * k))),
                [part('eyes'), _eyes(19 * k, 6 * k, 56 * k, 2 * k), part('nose'), add('ball', 1.6 * k, at=(23 * k, 0, 50 * k))], _cut_bottom(k * 2))


@family('pig', 'piggy', 'piggy bank', group='animal')
def pig(s):
    k = s.scale(1)
    return flat(soft(k * 4, egg(29 * k, 21 * k, 21 * k, at=(0, 0, 30 * k)), ball(14 * k, at=(24 * k, 0, 39 * k)), limb((32 * k, 0, 37 * k), 7 * k, (40 * k, 0, 36 * k), 7 * k), limb((16 * k, 11 * k, 16 * k), 5.5 * k, (16 * k, 11 * k, 3 * k), 5 * k, mirror='y'), limb((-15 * k, 11 * k, 16 * k), 5.5 * k, (-15 * k, 11 * k, 3 * k), 5 * k, mirror='y'),
                     limb((22 * k, 9 * k, 50 * k), 4 * k, (19 * k, 15 * k, 59 * k), 1.6 * k, mirror='y')),
                [part('tail'), add('pipe', P(-28 * k, 0, 36 * k), P(-33 * k, 0, 42 * k), P(-37 * k, 3 * k, 38 * k), P(-33 * k, 0, 36 * k), r=1.5 * k),
                 part('eyes'), _eyes(34 * k, 7 * k, 45 * k, 1.8 * k), part('nostrils'), cut('ball', 1.5 * k, at=(46.5 * k, 2.7 * k, 37 * k), mirror='y')], _cut_bottom(k * 10))


@family('frog', 'toad', 'tree frog', group='animal')
def frog(s):
    k = s.scale(1)
    return flat(soft(k * 4, egg(28 * k, 24 * k, 16 * k, at=(0, 0, 16 * k)), ball(9 * k, at=(17 * k, 11 * k, 31 * k), mirror='y'), egg(14 * k, 13 * k, 8 * k, at=(-14 * k, 26 * k, 8 * k), mirror='y'), limb((16 * k, 18 * k, 12 * k), 4 * k, (28 * k, 24 * k, 3 * k), 3 * k, mirror='y'), egg(9 * k, 7 * k, 2 * k, at=(-4 * k, 40 * k, 2 * k), mirror='y'), egg(7 * k, 5 * k, 2 * k, at=(30 * k, 27 * k, 2 * k), mirror='y')),
                [part('eyes'), _eyes(23 * k, 12 * k, 35 * k, 4 * k), part('mouth'), cut('ring', 27.2 * k, 1 * k, at=(0, 0, 14 * k))], _cut_bottom(k * 2))


@family('penguin', 'baby penguin', group='animal')
def penguin(s):
    k = s.scale(1)
    return flat(soft(k * 4, egg(20 * k, 20 * k, 30 * k, at=(0, 0, 30 * k)), ball(14 * k, at=(0, 0, 66 * k)), limb((0, 19 * k, 50 * k), 5 * k, (-3 * k, 27 * k, 24 * k), 2.5 * k, mirror='y'), egg(12 * k, 7 * k, 3 * k, at=(14 * k, 9 * k, 3 * k), mirror='y')),
                [part('beak'), add('cyl', 4 * k, 9 * k, top=0.5, rot=(0, 90, 0), at=(12 * k, 0, 64 * k)), part('eyes'), _eyes(11 * k, 6 * k, 71 * k, 2.2 * k)], _cut_bottom(k * 2))


@family('owl', 'barn owl', 'wise owl', group='animal')
def owl(s):
    k = s.scale(1)
    return flat(soft(k * 5, egg(22 * k, 21 * k, 30 * k, at=(0, 0, 30 * k)), ball(19 * k, at=(0, 0, 58 * k)), limb((3 * k, 12 * k, 72 * k), 5 * k, (0, 15 * k, 84 * k), 1.4 * k, mirror='y'), egg(6 * k, 5 * k, 22 * k, at=(-2 * k, 20 * k, 32 * k), mirror='y'), egg(7 * k, 6 * k, 3 * k, at=(14 * k, 9 * k, 2 * k), mirror='y')),
                [part('eye rings'), add('ball', 7.5 * k, at=(14 * k, 8 * k, 62 * k), mirror='y'), part('pupils'), add('ball', 3.5 * k, at=(19 * k, 8.5 * k, 63 * k), mirror='y'), part('beak'), add('cyl', 3 * k, 6 * k, top=0.5, rot=(0, 120, 0), at=(18 * k, 0, 54 * k))], _cut_bottom(k * 2))


@family('fish', 'goldfish', 'tropical fish', 'clownfish', group='animal')
def fish(s):
    k = s.scale(1)
    return flat(soft(k * 3, egg(30 * k, 10 * k, 19 * k, at=(0, 0, 24 * k)), limb((-26 * k, 0, 24 * k), 5 * k, (-48 * k, 0, 38 * k), 2 * k), limb((-26 * k, 0, 24 * k), 5 * k, (-48 * k, 0, 10 * k), 2 * k), limb((-44 * k, 0, 34 * k), 3 * k, (-46 * k, 0, 14 * k), 3 * k),
                     limb((0, 0, 40 * k), 4 * k, (-14 * k, 0, 48 * k), 1.5 * k), limb((6 * k, 8 * k, 18 * k), 2 * k, (-6 * k, 18 * k, 12 * k), 1 * k, mirror='y')),
                [part('eyes'), _eyes(18 * k, 8 * k, 30 * k, 2.8 * k), part('mouth'), cut('ball', 2.2 * k, at=(30 * k, 0, 22 * k)), part('stand'), add('cyl', 2 * k, 8 * k, at=(0, 0, 2 * k)), add('cyl', 11 * k, 2.5 * k)])


@family('whale', 'blue whale', 'cute whale', group='animal')
def whale(s):
    k = s.scale(1)
    return flat(soft(k * 5, egg(38 * k, 20 * k, 20 * k, at=(0, 0, 20 * k)), limb((-30 * k, 0, 22 * k), 11 * k, (-54 * k, 0, 32 * k), 3 * k), egg(9 * k, 13 * k, 2.4 * k, at=(-57 * k, 0, 35 * k), rot=(0, -20, 0)), limb((10 * k, 16 * k, 10 * k), 3 * k, (0, 34 * k, 6 * k), 1.5 * k, mirror='y')),
                [part('eyes'), _eyes(22 * k, 16 * k, 21 * k, 2.2 * k), part('blow spout'), add('pipe', P(8 * k, 0, 39 * k), P(8 * k, 0, 45 * k), P(4 * k, 0, 49 * k), r=1.5 * k), add('pipe', P(8 * k, 0, 45 * k), P(12 * k, 0, 49 * k), r=1.5 * k), part('flat bottom'), cut('box', 400, 400, 20, at=(0, 0, -19))])


@family('turtle', 'tortoise', 'sea turtle', group='animal')
def turtle(s):
    k = s.scale(1)
    lines = flat([part('shell'), add('lathe', P(34 * k, 8 * k), P(26 * k, 22 * k), P(12 * k, 30 * k), P(0, 32 * k)), add('tube', 35 * k, 12 * k, 4 * k, at=(0, 0, 6 * k))], [part('shell plates'), cut('cyl', 7 * k, 3 * k, rot=(0, 0, 0), at=(0, 0, 29.5 * k)), add('poly', 6, 7 * k, 2 * k, at=(0, 0, 30.5 * k)), add('poly', 6, 6 * k, 3 * k, at=(17 * k, 0, 24.5 * k), around=6)],
                 [part('body')], soft(k * 4, ball(9 * k, at=(38 * k, 0, 13 * k)), limb((24 * k, 0, 8 * k), 7 * k, (36 * k, 0, 12 * k), 6 * k), limb((20 * k, 20 * k, 6 * k), 5 * k, (28 * k, 30 * k, 3 * k), 3.5 * k, mirror='y'), limb((-20 * k, 20 * k, 6 * k), 5 * k, (-28 * k, 28 * k, 3 * k), 3.5 * k, mirror='y'), limb((-30 * k, 0, 7 * k), 4 * k, (-42 * k, 0, 4 * k), 1.5 * k)),
                 [part('eyes'), _eyes(44 * k, 5.5 * k, 16 * k, 1.8 * k)], _cut_bottom(k * 2))
    return lines


@family('snail', 'garden snail', group='animal')
def snail(s):
    k = s.scale(1)
    spiral_points = []
    for i in range(25):
        a = i * 0.52
        radius = (24 - i * 0.82) * k
        spiral_points.append(P(radius * math.cos(a) * 0.98, 0, 26 * k + radius * math.sin(a)))
    return flat(soft(k * 3, limb((-34 * k, 0, 2 * k), 2.5 * k, (28 * k, 0, 7 * k), 8 * k), limb((28 * k, 0, 7 * k), 8 * k, (36 * k, 0, 26 * k), 6 * k), limb((36 * k, 4 * k, 30 * k), 1.4 * k, (42 * k, 7 * k, 44 * k), 1.2 * k, mirror='y')),
                [part('shell'), add('egg', 26 * k, 16 * k, 26 * k, at=(0, 0, 28 * k)), part('spiral'), add('pipe', *spiral_points, r=2.6 * k), part('eyes'), _eyes(42 * k, 7 * k, 45 * k, 2.2 * k)], _cut_bottom(k * 2))


@family('elephant', 'baby elephant', 'toy elephant', group='animal')
def elephant(s):
    k = s.scale(1)
    trunk = [(32 * k, 0, 48 * k), (42 * k, 0, 38 * k), (46 * k, 0, 22 * k), (52 * k, 0, 14 * k)]
    return flat(soft(k * 4, egg(32 * k, 22 * k, 23 * k, at=(0, 0, 36 * k)), ball(17 * k, at=(26 * k, 0, 54 * k)), limb(trunk[0], 6.5 * k, trunk[1], 5 * k), limb(trunk[1], 5 * k, trunk[2], 3.5 * k), limb(trunk[2], 3.5 * k, trunk[3], 2.6 * k),
                     limb((18 * k, 13 * k, 24 * k), 8 * k, (18 * k, 13 * k, 4 * k), 8 * k, mirror='y'), limb((-18 * k, 13 * k, 24 * k), 8 * k, (-18 * k, 13 * k, 4 * k), 8 * k, mirror='y'),
                     egg(5 * k, 15 * k, 15 * k, at=(17 * k, 21 * k, 55 * k), mirror='y'), limb((-30 * k, 0, 42 * k), 2 * k, (-37 * k, 0, 22 * k), 1.5 * k)),
                [part('eyes'), _eyes(37 * k, 9 * k, 58 * k, 2.2 * k), part('tusks'), add('pipe', P(38 * k, 8 * k, 42 * k), P(46 * k, 10 * k, 36 * k), P(50 * k, 10 * k, 40 * k), r=1.6 * k, mirror='y')], _cut_bottom(k * 2))


@family('mouse', 'little mouse', 'toy mouse', group='animal')
def mouse(s):
    k = s.scale(1)
    return flat(soft(k * 3, egg(26 * k, 16 * k, 15 * k, at=(0, 0, 15 * k)), limb((16 * k, 0, 17 * k), 13 * k, (40 * k, 0, 9 * k), 2.5 * k), egg(3 * k, 10 * k, 10 * k, at=(17 * k, 14 * k, 30 * k), mirror='y')),
                [part('tail'), add('pipe', P(-24 * k, 0, 8 * k), P(-40 * k, 6 * k, 4 * k), P(-56 * k, -6 * k, 4 * k), P(-66 * k, 4 * k, 4 * k), r=1.4 * k), part('eyes'), _eyes(28 * k, 7 * k, 18 * k, 2 * k), part('nose'), add('ball', 2.4 * k, at=(42 * k, 0, 9 * k))], _cut_bottom(k * 2))


@family('dinosaur', 't rex', 'trex', 'toy dinosaur', held=('tyrannosaurus',), group='animal')
def dino(s):
    k = s.scale(1)
    return flat(soft(k * 4, egg(24 * k, 15 * k, 19 * k, rot=(0, -25, 0), at=(-4 * k, 0, 42 * k)), limb((6 * k, 0, 54 * k), 11 * k, (16 * k, 0, 72 * k), 9 * k), egg(17 * k, 10 * k, 11 * k, at=(26 * k, 0, 79 * k)), limb((-20 * k, 0, 36 * k), 12 * k, (-50 * k, 0, 16 * k), 5 * k), limb((-50 * k, 0, 16 * k), 5 * k, (-74 * k, 0, 8 * k), 1.5 * k),
                     limb((-6 * k, 12 * k, 34 * k), 9 * k, (-8 * k, 14 * k, 14 * k), 5 * k, mirror='y'), limb((-8 * k, 14 * k, 14 * k), 5 * k, (-3 * k, 14 * k, 4 * k), 4 * k, mirror='y'), egg(12 * k, 7 * k, 3.5 * k, at=(4 * k, 14 * k, 3 * k), mirror='y'), limb((14 * k, 12 * k, 52 * k), 3 * k, (26 * k, 14 * k, 44 * k), 2 * k, mirror='y')),
                [part('eyes'), _eyes(30 * k, 8 * k, 85 * k, 2.2 * k), part('mouth'), cut('box', 26 * k, 24 * k, 1.5 * k, at=(38 * k, 0, 75 * k)), part('spikes'), add('cyl', 3.5 * k, 8 * k, top=0.5, rot=(0, -30, 0), at=(-14 * k, 0, 55 * k), row=(4, -9 * k, 0, -8 * k))], _cut_bottom(k * 2))


@family('long neck dinosaur', 'brontosaurus', 'diplodocus', 'sauropod', group='animal')
def sauropod(s):
    k = s.scale(1)
    return flat(soft(k * 5, egg(30 * k, 18 * k, 19 * k, at=(0, 0, 36 * k)), limb((22 * k, 0, 42 * k), 12 * k, (42 * k, 0, 70 * k), 6 * k), limb((42 * k, 0, 70 * k), 6 * k, (50 * k, 0, 94 * k), 5 * k), egg(11 * k, 6 * k, 6 * k, at=(58 * k, 0, 97 * k)),
                     limb((-24 * k, 0, 36 * k), 11 * k, (-54 * k, 0, 18 * k), 4 * k), limb((-54 * k, 0, 18 * k), 4 * k, (-82 * k, 0, 9 * k), 1.4 * k),
                     limb((18 * k, 12 * k, 26 * k), 7 * k, (18 * k, 12 * k, 4 * k), 6.5 * k, mirror='y'), limb((-18 * k, 12 * k, 26 * k), 7 * k, (-18 * k, 12 * k, 4 * k), 6.5 * k, mirror='y')),
                [part('eyes'), _eyes(60 * k, 5 * k, 100 * k, 1.8 * k)], _cut_bottom(k * 2))


@family('dragon', 'baby dragon', 'cute dragon', 'fire dragon', 'wyvern', held=('drake figurine',), group='animal')
def dragon(s):
    k = s.scale(1)
    return flat(soft(k * 4, egg(23 * k, 15 * k, 20 * k, rot=(0, -20, 0), at=(0, 0, 30 * k)), limb((8 * k, 0, 42 * k), 10 * k, (16 * k, 0, 62 * k), 6.5 * k), limb((16 * k, 0, 62 * k), 6.5 * k, (20 * k, 0, 76 * k), 7 * k), egg(15 * k, 9 * k, 9 * k, at=(30 * k, 0, 82 * k)), limb((36 * k, 0, 79 * k), 6 * k, (44 * k, 0, 78 * k), 4.5 * k),
                     limb((-18 * k, 0, 24 * k), 10 * k, (-42 * k, 0, 12 * k), 5 * k), limb((-42 * k, 0, 12 * k), 5 * k, (-66 * k, 8 * k, 6 * k), 1.8 * k),
                     limb((-6 * k, 12 * k, 24 * k), 8 * k, (-2 * k, 14 * k, 6 * k), 5 * k, mirror='y'), egg(10 * k, 6 * k, 3 * k, at=(4 * k, 14 * k, 3 * k), mirror='y'), limb((12 * k, 9 * k, 28 * k), 4 * k, (19 * k, 9 * k, 7 * k), 3.5 * k, mirror='y'),
                     limb((26 * k, 6 * k, 88 * k), 2.6 * k, (16 * k, 9 * k, 102 * k), 0.8 * k, mirror='y')),
                [part('wings'), add('shape', P(-14 * k, 0), P(12 * k, 0), P(26 * k, 58 * k), P(12 * k, 44 * k), P(6 * k, 58 * k), P(-6 * k, 42 * k), P(-14 * k, 52 * k), P(-20 * k, 26 * k), 2.2 * k, rot=(62, 0, 0), at=(-2 * k, 8 * k, 42 * k), mirror='y'),
                 part('eyes'), _eyes(34 * k, 7 * k, 88 * k, 2 * k), part('tail spike'), add('poly', 4, 5 * k, 10 * k, top=0, rot=(0, -90, 0), at=(-65 * k, 8 * k, 6 * k)), part('back spikes'), add('cyl', 3 * k, 7 * k, top=0.4, rot=(0, -20, 0), at=(-2 * k, 0, 48 * k), row=(5, -7 * k, 0, -5 * k))], _cut_bottom(k * 2))


@family('snake', 'coiled snake', 'cobra', group='animal')
def snake(s):
    k = s.scale(1)
    points = []
    for i in range(30):
        a = i * 0.72
        radius = (26 - i * 0.58) * k
        points.append(P(radius * math.cos(a), radius * math.sin(a), (5 + i * 1.5) * k))
    x = float(points[-1].split(',')[0])
    y = float(points[-1].split(',')[1])
    return [part('body'), add('pipe', *points, r=5 * k), part('head'), add('egg', 9 * k, 6.5 * k, 4.5 * k, at=(x, y, 51 * k)), part('eyes'), add('ball', 1.4 * k, at=(x + 4 * k, y + 4 * k, 54 * k)), add('ball', 1.4 * k, at=(x + 4 * k, y - 4 * k, 54 * k))]


@family('octopus', 'cute octopus', 'squid', group='animal')
def octopus(s):
    k = s.scale(1)
    limbs = []
    for i in range(8):
        a = i * math.pi / 4
        c, d = math.cos(a), math.sin(a)
        limbs.append(limb((12 * k * c, 12 * k * d, 22 * k), 6.5 * k, (28 * k * c, 28 * k * d, 7 * k), 4.5 * k))
        limbs.append(limb((28 * k * c, 28 * k * d, 7 * k), 4.5 * k, (42 * k * math.cos(a + 0.45), 42 * k * math.sin(a + 0.45), 3 * k), 2.2 * k))
    return flat(soft(k * 4, egg(21 * k, 21 * k, 26 * k, at=(0, 0, 44 * k)), *limbs), [part('eyes'), add('ball', 4 * k, at=(17 * k, 8 * k, 41 * k), mirror='y'), part('mouth'), cut('ball', 2.4 * k, at=(21 * k, 0, 30 * k))], _cut_bottom(k * 2))


@family('snowman', 'frosty snowman', 'snow man', group='character')
def snowman(s):
    k = s.scale(1)
    balls = s.count('balls', 2, 3, 3, ['with {} snowballs'])
    hat = not s.no('hat', 0.2, ['without a hat', 'with no hat'])
    z = 20 * k
    lines = flat(soft(k * 3, ball(20 * k, at=(0, 0, 18 * k)), ball(14 * k, at=(0, 0, 46 * k)), ball(10 * k, at=(0, 0, 66 * k))) if balls == 3 else soft(k * 3, ball(20 * k, at=(0, 0, 18 * k)), ball(13 * k, at=(0, 0, 47 * k))),
                 [part('nose'), add('cyl', 2 * k, 10 * k, top=0.3, rot=(0, 90, 0), at=(9 * k, 0, (66 if balls == 3 else 47) * k)), part('eyes'), _eyes(8.5 * k, 4 * k, (70 if balls == 3 else 51) * k, 1.3 * k),
                  part('buttons'), add('ball', 1.4 * k, at=(14 * k if balls == 3 else 13 * k, 0, 44 * k if balls == 3 else 40 * k)), add('ball', 1.4 * k, at=(13 * k, 0, 50 * k if balls == 3 else 34 * k))])
    head = (66 if balls == 3 else 47) * k
    if hat:
        lines += [part('hat'), add('cyl', 12 * k, 1.5 * k, at=(0, 0, head + 7 * k)), add('cyl', 7 * k, 11 * k, at=(0, 0, head + 8 * k))]
    return flat(lines, _cut_bottom(k * 2))


@family('robot', 'toy robot', 'cute robot', 'droid', held=('android figure',), group='character')
def robot(s):
    h = s.overall('tall', 60, 240, 10)
    k = h / 100
    antenna = not s.no('antenna', 0.2, ['without an antenna', 'with no antenna'])
    lines = [part('feet'), add('box', 16 * k, 24 * k, 6 * k, round=2 * k, at=(11 * k, 2 * k, 0), mirror='x'), part('legs'), add('box', 9 * k, 9 * k, 16 * k, at=(11 * k, 0, 5 * k), mirror='x'),
             part('body'), add('box', 38 * k, 26 * k, 32 * k, edge=4 * k, at=(0, 0, 20 * k)), part('chest panel'), cut('box', 22 * k, 3 * k, 12 * k, at=(0, -13 * k, 36 * k)), add('ball', 2.4 * k, at=(-6 * k, -12 * k, 42 * k), row=(3, 6 * k, 0, 0)),
             part('arms'), add('pipe', P(22 * k, 0, 46 * k), P(29 * k, -4 * k, 34 * k), P(29 * k, -9 * k, 23 * k), r=4 * k, sharp=1, mirror='x'), add('ball', 6 * k, at=(29 * k, -9 * k, 20 * k), mirror='x'),
             part('neck'), add('cyl', 5 * k, 6 * k, at=(0, 0, 51 * k)), part('head'), add('box', 30 * k, 24 * k, 22 * k, edge=4 * k, at=(0, 0, 56 * k)), part('eyes'), cut('cyl', 4.5 * k, 3 * k, rot=(90, 0, 0), at=(7 * k, -10.5 * k, 69 * k), mirror='x'), add('ball', 2.5 * k, at=(7 * k, -10 * k, 69 * k), mirror='x'),
             part('mouth'), cut('box', 2 * k, 3 * k, 4 * k, at=(-6 * k, -12 * k, 59 * k), row=(5, 3 * k, 0, 0)), part('ears'), add('cyl', 3.5 * k, 3 * k, rot=(0, 90, 0), at=(15 * k, 0, 67 * k), mirror='x')]
    if antenna:
        lines += [part('antenna'), add('cyl', 1 * k, 12 * k, at=(0, 0, 77 * k)), add('ball', 3 * k, at=(0, 0, 90 * k))]
    return lines


@family('ghost', 'halloween ghost', 'spooky ghost', group='character')
def ghost(s):
    h = s.overall('tall', 50, 160, 10)
    k = h / 80
    return flat(soft(k * 4, egg(20 * k, 20 * k, 40 * k, at=(0, 0, 40 * k)), limb((0, 19 * k, 38 * k), 5 * k, (6 * k, 27 * k, 48 * k), 3 * k, mirror='y'), ball(9 * k, at=(0, 15 * k, 7 * k), mirror='y'), ball(9 * k, at=(14 * k, 0, 7 * k)), ball(9 * k, at=(-14 * k, 0, 7 * k)), ball(9 * k, at=(10 * k, 11 * k, 7 * k), mirror='y'), ball(9 * k, at=(-10 * k, 11 * k, 7 * k), mirror='y')),
                [part('eyes'), cut('egg', 3.5 * k, 3.5 * k, 5.5 * k, at=(18 * k, 6.5 * k, 58 * k), mirror='y'), part('mouth'), cut('egg', 4 * k, 4.5 * k, 5.5 * k, at=(20 * k, 0, 47 * k))], _cut_bottom(k * 2))


@family('alien', 'grey alien', 'martian', group='character')
def alien(s):
    h = s.overall('tall', 60, 180, 10)
    k = h / 100
    return flat(soft(k * 3, egg(18 * k, 15 * k, 22 * k, at=(0, 0, 66 * k)), limb((0, 0, 46 * k), 4 * k, (0, 0, 38 * k), 4 * k), egg(11 * k, 11 * k, 16 * k, at=(0, 0, 26 * k)), limb((0, 11 * k, 34 * k), 2.6 * k, (0, 24 * k, 18 * k), 2 * k, mirror='y'), limb((0, 6 * k, 14 * k), 3.4 * k, (0, 7 * k, 2 * k), 2.6 * k, mirror='y'), egg(7 * k, 4 * k, 2 * k, at=(4 * k, 7 * k, 2 * k), mirror='y')),
                [part('eyes'), cut('egg', 6 * k, 5 * k, 8 * k, rot=(0, 0, 18), at=(14 * k, 7 * k, 68 * k), mirror='y'), add('egg', 4.8 * k, 4 * k, 6.5 * k, rot=(0, 0, 18), at=(12 * k, 6.5 * k, 68 * k), mirror='y')], _cut_bottom(k * 2))


@family('skull', 'human skull', 'halloween skull', 'spooky skull', group='character')
def skull(s):
    h = s.overall('tall', 40, 140, 10)
    k = h / 60
    return flat(soft(k * 2.5, egg(25 * k, 21 * k, 20 * k, at=(-3 * k, 0, 40 * k)), egg(13 * k, 15 * k, 13 * k, at=(9 * k, 0, 25 * k)), egg(10 * k, 12 * k, 7 * k, at=(9 * k, 0, 11 * k)),
                     minus(ball(7.5 * k, at=(19 * k, 8.5 * k, 31 * k), mirror='y')), minus(egg(3.5 * k, 2.2 * k, 4.5 * k, at=(22 * k, 0, 21 * k)))),
                [part('mouth'), cut('box', 10 * k, 22 * k, 1.5 * k, at=(19 * k, 0, 13 * k)), part('teeth'), cut('box', 12 * k, 0.8 * k, 6 * k, at=(19 * k, -9 * k, 10 * k), row=(7, 0, 3 * k, 0))], _cut_bottom(k * 2))


@family('gingerbread man', 'cookie man', 'gingerbread person', group='character')
def gingerbread(s):
    h = s.overall('tall', 50, 160, 10)
    k = h / 100
    t = max(5 * k, 4)
    return [
        part('head'), add('cyl', 16 * k, t, at=(0, 50 * k, 0)), part('body'), add('box', 26 * k, 40 * k, t, edge=8 * k, at=(0, 18 * k, 0)),
        part('arms'), add('pipe', P(10 * k, 30 * k, t / 2), P(34 * k, 34 * k, t / 2), r=t * 0.6 + 5 * k * 0.6, sharp=1, mirror='x'), part('legs'), add('pipe', P(8 * k, 4 * k, t / 2), P(16 * k, -24 * k, t / 2), r=t * 0.6 + 6 * k * 0.6, sharp=1, mirror='x'),
        part('flatten'), keep('box', 200 * k, 200 * k, t),
        part('face'), add('ball', 2 * k, at=(5 * k, 54 * k, t), mirror='x'), add('ball', 2.2 * k, at=(0, 28 * k, t)), add('ball', 2.2 * k, at=(0, 16 * k, t))]


@family('monster', 'cute monster', 'little monster', group='character')
def monster(s):
    k = s.scale(1)
    return flat(soft(k * 5, egg(24 * k, 22 * k, 26 * k, at=(0, 0, 28 * k)), limb((0, 20 * k, 34 * k), 5 * k, (0, 32 * k, 14 * k), 4 * k, mirror='y'), limb((0, 11 * k, 10 * k), 7 * k, (4 * k, 12 * k, 3 * k), 6 * k, mirror='y'), limb((4 * k, 13 * k, 50 * k), 4 * k, (0, 19 * k, 66 * k), 1 * k, mirror='y')),
                [part('eye'), add('ball', 9 * k, at=(18 * k, 0, 36 * k)), add('ball', 4 * k, at=(25 * k, 0, 37 * k)), part('mouth'), cut('egg', 6 * k, 10 * k, 3.5 * k, at=(22 * k, 0, 18 * k)), part('teeth'), add('cyl', 1.6 * k, 4 * k, top=0.2, rot=(180, 0, 0), at=(21 * k, 5 * k, 22 * k), mirror='y')], _cut_bottom(k * 2))
