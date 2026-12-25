"""Offline GUI action labels. Dataset code is parsed as literals, never executed."""
import ast
import hashlib
import json
import math

ACTIONS = ('click', 'double_click', 'right_click', 'move', 'drag', 'type', 'key', 'scroll', 'wait', 'done', 'fail')
POINTED = {'click', 'double_click', 'right_click', 'move', 'drag', 'scroll'}
KEYS = {'ctrl', 'cmd', 'alt', 'shift', 'enter', 'tab', 'esc', 'space', 'backspace', 'delete',
        'up', 'down', 'left', 'right', 'home', 'end', 'pageup', 'pagedown'}


def point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError('Expected an x,y point')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in value):
        raise ValueError('Point must be finite and normalized to [0,1]')
    return list(map(float, value))


def validate(action):
    action = dict(action)
    kind = action.get('action')
    if kind not in ACTIONS:
        raise ValueError('Unsupported action')
    if kind in POINTED and 'point' in action:
        action['point'] = point(action['point'])
    elif kind in POINTED and kind != 'scroll':
        raise ValueError('Missing target point')
    if kind == 'drag':
        action['to'] = point(action['to'])
    if kind == 'type' and (not isinstance(action.get('text'), str) or len(action['text']) > 400):
        raise ValueError('Missing or excessive text')
    if kind == 'key':
        keys = action.get('keys')
        if not isinstance(keys, list) or not 1 <= len(keys) <= 5:
            raise ValueError('Invalid key combination')
        keys = [{'command': 'cmd', 'control': 'ctrl', 'return': 'enter', 'escape': 'esc', 'option': 'alt'}.get(str(k).lower(), str(k).lower()) for k in keys]
        if any(k not in KEYS and not (len(k) == 1 and k.isalnum()) and k not in {f'f{i}' for i in range(1, 13)} for k in keys):
            raise ValueError('Unknown key')
        action['keys'] = keys
    if kind == 'scroll':
        amount = action.get('amount')
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or not -100 <= amount <= 100:
            raise ValueError('Invalid scroll amount')
    if kind == 'wait':
        if not isinstance(action.get('seconds'), (int, float)) or not 0 <= action['seconds'] <= 10:
            raise ValueError('Invalid wait')
    if kind in ('done', 'fail') and (not isinstance(action.get('summary'), str) or not 1 <= len(action['summary']) <= 400):
        raise ValueError('A short summary is required')
    allowed = {'action'} | ({'point', 'to'} if kind == 'drag' else {'point'} if kind in POINTED else set())
    allowed |= {'type': {'text'}, 'key': {'keys'}, 'scroll': {'amount'}, 'wait': {'seconds'},
                'done': {'summary'}, 'fail': {'summary'}}.get(kind, set())
    if set(action) - allowed:
        raise ValueError('Unknown action fields')
    return action


def parse_pyautogui(code):
    """Convert a supported single AgentNet action from normalized PyAutoGUI labels."""
    tree = ast.parse(code.strip())
    if len(tree.body) == 2 and all(isinstance(v, ast.Expr) and isinstance(v.value, ast.Call) for v in tree.body):
        first = parse_pyautogui(ast.unparse(tree.body[0]))
        second = tree.body[1].value
        if first['action'] != 'move' or not isinstance(second.func, ast.Attribute) or not isinstance(second.func.value, ast.Name) or second.func.value.id != 'pyautogui':
            raise ValueError('Unsupported action sequence')
        if second.func.attr == 'scroll':
            action = parse_pyautogui(ast.unparse(tree.body[1]))
            action['point'] = first['point']
            return validate(action)
        if second.func.attr == 'dragTo' and not second.args and all(k.arg is not None for k in second.keywords):
            kw = {k.arg: ast.literal_eval(k.value) for k in second.keywords}
            if kw.get('button', 'left') != 'left':
                raise ValueError('Unsupported drag button')
            return validate(dict(action='drag', point=first['point'], to=[kw.get('x'), kw.get('y')]))
        raise ValueError('Unsupported action sequence')
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
        raise ValueError('Only one literal action is supported')
    call = tree.body[0].value
    if not isinstance(call, ast.Call):
        raise ValueError('Expected an action call')
    if (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
            and call.func.value.id == 'computer' and call.func.attr == 'terminate' and not call.args
            and all(k.arg == 'status' for k in call.keywords) and len(call.keywords) == 1):
        status = ast.literal_eval(call.keywords[0].value)
        if status not in ('success', 'failure'):
            raise ValueError('Unknown termination status')
        return validate(dict(action='done' if status == 'success' else 'fail', summary='Task completed' if status == 'success' else 'Cannot continue'))
    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == 'pyautogui':
        name = call.func.attr
    elif isinstance(call.func, ast.Name) and call.func.id in ('done', 'fail'):
        name = call.func.id
    else:
        raise ValueError('Unsupported action function')
    if any(k.arg is None for k in call.keywords):
        raise ValueError('Expanded arguments are not supported')
    args = [ast.literal_eval(a) for a in call.args]
    kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    if name in ('click', 'doubleClick', 'rightClick', 'moveTo'):
        x, y = kw.get('x', args[0] if args else None), kw.get('y', args[1] if len(args) > 1 else None)
        kind = {'click': 'click', 'doubleClick': 'double_click', 'rightClick': 'right_click', 'moveTo': 'move'}[name]
        if name == 'click' and kw.get('button') == 'right':
            kind = 'right_click'
        elif name == 'click' and kw.get('clicks', 1) == 2:
            kind = 'double_click'
        elif name == 'click' and (kw.get('button', 'left') != 'left' or kw.get('clicks', 1) != 1):
            raise ValueError('Unsupported mouse button or click count')
        return validate(dict(action=kind, point=[x, y]))
    if name in ('write', 'typewrite'):
        return validate(dict(action='type', text=kw.get('message', args[0] if args else None)))
    if name in ('hotkey', 'press'):
        keys = args if name == 'hotkey' else kw.get('keys', args[0] if args else [])
        return validate(dict(action='key', keys=keys if isinstance(keys, list) else [keys]))
    if name == 'scroll':
        action = dict(action='scroll', amount=-float(kw.get('clicks', args[0] if args else 0)))
        if 'x' in kw and 'y' in kw:
            action['point'] = [kw['x'], kw['y']]
        return validate(action)
    if name == 'sleep':
        return validate(dict(action='wait', seconds=args[0]))
    if name in ('done', 'fail'):
        return validate(dict(action=name, summary='Task completed' if name == 'done' else 'Cannot continue'))
    # keyDown/keyUp state is rejected, not silently relabeled as a full shortcut.
    raise ValueError('Unsupported action form')


def parse_step_drag(text):
    """This mirror's step_actions use a 0..1000 grid; only explicit four-point drags."""
    call = ast.parse(text.strip(), mode='eval').body
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != 'drag' or call.keywords or len(call.args) != 4:
        raise ValueError('Not an explicit drag label')
    values = [ast.literal_eval(a) / 1000 for a in call.args]
    return validate(dict(action='drag', point=values[:2], to=values[2:]))


def split_for(task_id):
    n = int(hashlib.sha256(str(task_id).encode()).hexdigest()[:8], 16) % 100
    return 'test' if n < 5 else 'validation' if n < 10 else 'train'


def prompt(instruction, history=()):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('An instruction is required')
    past = '\n'.join(history[-3:]) or '(none)'
    return f'Task: {instruction.strip()}\nPrevious actions: {past}\nNext action:'


def payload(action):
    return {k: v for k, v in action.items() if k not in ('action', 'point', 'to')}


def compact(action):
    return json.dumps(action, ensure_ascii=False, separators=(',', ':'))


def screen_action(kind, details, points):
    """Return the existing controller's 0..1000 schema, without executing anything."""
    if set(details) & {'action', 'point', 'to'}:
        raise ValueError('Payload cannot override predicted action or position')
    action = {'action': kind, **details}
    if kind in POINTED:
        action['point'] = point(points[0])
    if kind == 'drag':
        action['to'] = point(points[1])
    action = validate(action)
    for key in ('point', 'to'):
        if key in action:
            action[key] = [round(v * 1000) for v in action[key]]
    return action
