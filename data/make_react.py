"""react-v1: React for Cide 4.9 (2026-11-08), continuing Cide 4.8.

The user asked whether Cide codes only HTML or also React: Cide 4.8's data had 13 React rows in 20,695. Everything here is
written from scratch for this project (no copied components), as function components with hooks, the way a Vite React app
is laid out:
  - landing pages: App.jsx (data arrays, small components, an exported App) plus App.css, for the trainable kinds of
    data/site_kinds.py, with the Cide 4.8 looks (16 styles, headline effects as components: BlurText, Typewriter,
    RotatingText, DecryptedText; Card effects: spotlight, tilt, glow, lift; scroll reveal; particles canvas), sections as
    components with state (pricing switch, FAQ, review slider, project filter, cart count, donation picker, forms);
  - components: about 40 widgets (todo list, modal, dropdown, forms, fetch with AbortController, carousel, cart with
    useReducer, calculator, tic-tac-toe, quiz, sortable table, custom hooks, context...) and animated text and card
    effects; a fifth of them in TypeScript (.tsx);
  - follow-ups ("now save it to localStorage") answered with the whole updated component;
  - HTML-to-React conversions of small pages with scripts (class to className, scripts to state, lists to map);
  - short answers about React itself (useEffect, keys, controlled inputs...).
Every JSX/TSX block is parsed with esbuild (data/check_jsx.mjs; nothing runs) and checked for imported hooks and defined
components; CSS braces must balance. Held out for kelus.react_eval and validation only: the wordings in HELD_WRAPS and
REACT_PAGE_HELD, the 26 HELD_OUT kinds and HELD_ASKS of data/site_kinds.py, and six widget families (HELD_FAMILIES)
that never appear here.

    .venv/bin/python -I data/make_react.py     # writes data/react-v1.jsonl
"""
import collections
import json
from pathlib import Path
import random
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'data'))
from make_site_kinds import FAQS, HELD_ASKS, NAMES, ROLES, article, fitting_generic, sites  # noqa: E402
from make_modern_sites import AUDIENCES, BACKDROPS, LOGOS, PRESS, SOFTWARE, STYLES, a_kind, feature_items, quote_pool  # noqa: E402
from site_kinds import HELD_OUT  # noqa: E402

PAGES, COMPONENTS, FOLLOW_UPS, CONVERSIONS = 2_400, 4_300, 700, 500
VALIDATION_PAGES, VALIDATION_COMPONENTS = 40, 60
MAX_CHARACTERS = 8_000  # about 3,650 tokens with the Cide tokenizer (React runs about 2.2 characters a token)
TS_SHARE = 0.2

# Never in training: kelus/react_eval.py asks for these to see whether Cide can write a widget it has not seen.
HELD_FAMILIES = ['star rating', 'password strength meter', 'stopwatch', 'pagination', 'copy to clipboard button', 'character counter']
HELD_WRAPS = ['Write me {a} {thing} as a React function component.', 'How would I build {a} {thing} in React? Show the code.',
              'react: {thing}, please', 'Could you put together {a} {thing} using React and hooks?']
REACT_PAGE_HELD = ['Put together a React homepage for {a} {kind}.', 'I run {a} {kind}. Build me a website in React.',
                   'could you make {a} {kind} website with React?', 'Need a React site for my {kind}, please.']
WRAPS = ['make a {thing} in React', 'Make {a} {thing} component in React.', 'build {a} {thing} with React hooks', 'Can you write a React component for {a} {thing}?',
         'create {a} {thing} using react', 'I need {a} {thing} component (React).', 'react {thing} component', 'Write {a} {thing} in React.',
         'Show me how to build {a} {thing} in React.', 'make me {a} react {thing}', 'Build a reusable {thing} component in React.', 'How do I make {a} {thing} in React?',
         'give me the code for {a} {thing} in react', 'React hooks {thing}', 'I want {a} {thing} for my React app.']
TS_WRAPS = ['make {a} {thing} in React with TypeScript', 'Write {a} {thing} component in React + TypeScript.', 'build {a} typed {thing} component (React, TSX)',
            'React TypeScript {thing} component', 'Can you make {a} {thing} in TSX?', 'I need {a} {thing} in React using TypeScript.']
REACT_PAGE_ASKS = ['make a React landing page for {a} {kind}', 'Build {a} {kind} website in React.', 'make me {a} {kind} site using react',
                   'Create a modern React website for my {kind}.', 'react landing page for {a} {kind} with animations', 'Can you build {a} {kind} homepage as a React app?',
                   'I want my {kind} website in React with hooks.', 'Write a React app for {a} {kind} landing page.', 'make {a} {style} {kind} website in react',
                   'Build {a} {kind} landing page with React and CSS.', 'make a website for my {kind} in React', 'react website for {a} {kind}']
REACT_PAGE_NAMED = ['Make a React website for my {kind} called {name}.', 'Build a React landing page for {name}, {a} {kind}.',
                    '{name} is {a} {kind}. Make its website in React.', 'Create a {style} React site for {name} ({kind}).']
ACCENTS = ['#4f46e5', '#0ea5e9', '#16a34a', '#db2777', '#ea580c', '#7c3aed', '#0d9488', '#2563eb', '#e11d48']
HOOKS = ('useState', 'useEffect', 'useRef', 'useReducer', 'useMemo', 'useCallback', 'useContext', 'useLayoutEffect', 'createContext', 'useId')
TYPES = ('ChangeEvent', 'FormEvent', 'ReactNode', 'CSSProperties')  # React's own types; DOM listener events use the global types


# ---------------------------------------------------------------- writing code

def fill(template, **values):
    def put(match):
        if match.group(1) not in values:
            raise KeyError(match.group(1))
        return str(values[match.group(1)])
    return re.sub(r'«(\w+)»', put, template)


def typed(code, ts):
    """Keep the TypeScript-only parts ⟦...⟧ for .tsx, drop them for .jsx."""
    return re.sub(r'⟦(.*?)⟧', (lambda m: m.group(1)) if ts else (lambda m: ''), code, flags=re.S)


def js(value):
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return "'" + value.replace('\\', '\\\\').replace("'", "\\'") + "'"
    if isinstance(value, dict):
        return '{ ' + ', '.join(f'{k}: {js(v)}' for k, v in value.items()) + ' }'
    if isinstance(value, (list, tuple)):
        inner = [js(v) for v in value]
        if any(isinstance(v, dict) for v in value) or sum(map(len, inner)) > 90:
            return '[\n' + ''.join(f'  {x},\n' for x in inner) + ']'
        return '[' + ', '.join(inner) + ']'
    raise TypeError(value)


def const(name, value, ts_type=''):
    return f'const {name}{"⟦: " + ts_type + "⟧" if ts_type else ""} = {js(value)};'


def text(value):
    """Text that goes straight into JSX: no braces or angle brackets."""
    if re.search(r'[{}<>]', value):
        raise ValueError(value)
    return value


def imports(code, ts, css=None):
    hooks = [h for h in HOOKS if re.search(r'\b' + h + r'\b\s*[(<]', code)]
    types = [f'type {t}' for t in TYPES if ts and re.search(r'\b' + t + r'\b', code)]
    lines = [f"import {{ {', '.join(hooks + types)} }} from 'react';"] if hooks or types else []
    if css:
        lines.append(f"import './{css}';")
    return '\n'.join(lines)


def source(file, body, ts, css=False):
    ext = 'tsx' if ts else 'jsx'
    body = typed(body, ts).strip()
    head = imports(body, ts, f'{file}.css' if css else None)
    return f'// {file}.{ext}\n' + (head + '\n\n' if head else '') + body + '\n'


def css_block(file, css):
    return f'```css\n/* {file}.css */\n{css.strip()}\n```'


def slug(name):
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')


# ---------------------------------------------------------------- components
# Each family returns a dict: file, label (noun for the reply), thing (what was asked, details included), code, css, usage, how.

def counter(rng, opts):
    start, step = rng.choice([0, 0, 0, 10, 1]), rng.choice([1, 1, 1, 2, 5, 10])
    label = rng.choice(['Counter', 'Clicks', 'Score', 'Cups of coffee', 'Items in cart', 'Push-ups', 'Glasses of water'])
    limits = opts.get('limits')
    top = rng.choice([10, 20, 50, 100])
    low, high = (0, top) if limits else (None, None)
    start = min(max(start, low or 0), high) if limits else start
    if limits:
        moves = f'''  const min = {low};
  const max = {high};
  const decrement = () => setCount((c) => Math.max(min, c - step));
  const increment = () => setCount((c) => Math.min(max, c + step));'''
    else:
        moves = '''  const decrement = () => setCount((c) => c - step);
  const increment = () => setCount((c) => c + step);'''
    code = fill('''export default function Counter({ initial = «start», step = «step» }⟦: { initial?: number; step?: number }⟧) {
  const [count, setCount] = useState(initial);
«moves»

  return (
    <div className="counter">
      <h2>«label»</h2>
      <p className="count">{count}</p>
      <div className="buttons">
        <button type="button" onClick={decrement}«dmin» aria-label="Decrease">−</button>
        <button type="button" onClick={() => setCount(initial)}>Reset</button>
        <button type="button" onClick={increment}«dmax» aria-label="Increase">+</button>
      </div>
    </div>
  );
}''', start=start, step=step, moves=moves, label=label, dmin=' disabled={count <= min}' if limits else '', dmax=' disabled={count >= max}' if limits else '')
    css = fill('''.counter { display: inline-flex; flex-direction: column; align-items: center; gap: 0.5rem; padding: 1.5rem 2rem; border-radius: 16px; background: #f4f4f5; font-family: system-ui, sans-serif; }
.counter h2 { margin: 0; font-size: 1.1rem; color: #52525b; }
.count { margin: 0; font-size: 3rem; font-weight: 700; }
.buttons { display: flex; gap: 0.5rem; }
.buttons button { min-width: 3rem; padding: 0.5rem 0.9rem; border: 0; border-radius: 10px; background: «accent»; color: #fff; font-size: 1rem; cursor: pointer; }
.buttons button:disabled { opacity: 0.4; cursor: not-allowed; }''', accent=rng.choice(ACCENTS))
    thing = rng.choice(['counter', 'click counter', 'counter with plus and minus buttons'])
    if step > 1:
        thing = f'counter that goes up by {step}'
    if limits:
        thing = f'counter that stays between {low} and {high}'
    how = 'The count lives in state (`useState`), and the buttons use the updater form `setCount((c) => ...)`, so fast clicks never read a stale value.'
    if limits:
        how += f' `Math.max` and `Math.min` keep it between {low} and {high}, and each button is disabled at its limit.'
    return {'file': 'Counter', 'label': 'counter', 'thing': thing, 'code': code, 'css': css, 'usage': f'<Counter initial={{{start}}} step={{{step}}} />', 'how': how}


TASKS = ['Buy groceries', 'Walk the dog', 'Finish the report', 'Call the dentist', 'Water the plants', 'Book flights', 'Read a chapter', 'Pay rent',
         'Clean the kitchen', 'Reply to emails', 'Go for a run', 'Plan the weekend', 'Fix the bike', 'Bake bread']


def todo(rng, opts):
    storage, filters = opts.get('storage'), opts.get('filters')
    key = rng.choice(['todos', 'tasks', 'todo-list'])
    title = rng.choice(['My tasks', 'To do', 'Today', 'Task list', 'Things to do'])
    placeholder = rng.choice(['What needs doing?', 'Add a task…', 'New task'])
    tasks = rng.sample(TASKS, 2)
    parts = ['⟦type Todo = { id: number; text: string; done: boolean };\n⟧']
    if filters:
        parts.append("⟦type Filter = 'all' | 'active' | 'done';\n⟧")
    if storage:
        parts.append(fill('''function loadTodos()⟦: Todo[]⟧ {
  try {
    return JSON.parse(localStorage.getItem('«key»') ?? '[]');
  } catch {
    return [];
  }
}
''', key=key))
        init = 'loadTodos'
    else:
        parts.append(const('starting', [{'id': 1, 'text': tasks[0], 'done': False}, {'id': 2, 'text': tasks[1], 'done': True}], 'Todo[]') + '\n')
        init = 'starting'
    body = fill('''export default function TodoList() {
  const [todos, setTodos] = useState⟦<Todo[]>⟧(«init»);
  const [text, setText] = useState('');
«filter_state»«effect»
  function addTodo(event⟦: FormEvent<HTMLFormElement>⟧) {
    event.preventDefault();
    const trimmed = text.trim();
    if (!trimmed) return;
    setTodos([...todos, { id: Date.now(), text: trimmed, done: false }]);
    setText('');
  }

  function toggleTodo(id⟦: number⟧) {
    setTodos(todos.map((todo) => (todo.id === id ? { ...todo, done: !todo.done } : todo)));
  }

  function deleteTodo(id⟦: number⟧) {
    setTodos(todos.filter((todo) => todo.id !== id));
  }

«visible»  const left = todos.filter((todo) => !todo.done).length;

  return (
    <div className="todo">
      <h2>«title»</h2>
      <form onSubmit={addTodo}>
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder="«placeholder»" aria-label="New task" />
        <button type="submit">Add</button>
      </form>
«buttons»      <ul>
        {«list».map((todo) => (
          <li key={todo.id} className={todo.done ? 'done' : ''}>
            <label>
              <input type="checkbox" checked={todo.done} onChange={() => toggleTodo(todo.id)} />
              <span>{todo.text}</span>
            </label>
            <button type="button" onClick={() => deleteTodo(todo.id)} aria-label={`Delete ${todo.text}`}>×</button>
          </li>
        ))}
      </ul>
      <p className="left">{left} {left === 1 ? 'task' : 'tasks'} left</p>
    </div>
  );
}''', init=init, title=title, placeholder=placeholder,
        filter_state="  const [filter, setFilter] = useState⟦<Filter>⟧('all');\n" if filters else '',
        effect=fill('''
  useEffect(() => {
    localStorage.setItem('«key»', JSON.stringify(todos));
  }, [todos]);
''', key=key) if storage else '',
        visible="  const visible = todos.filter((todo) => (filter === 'all' ? true : filter === 'done' ? todo.done : !todo.done));\n" if filters else '',
        buttons='''      <div className="filters">
        {⟦(⟧['all', 'active', 'done']⟦ as Filter[])⟧.map((name) => (
          <button key={name} type="button" className={filter === name ? 'active' : ''} onClick={() => setFilter(name)}>
            {name[0].toUpperCase() + name.slice(1)}
          </button>
        ))}
      </div>
''' if filters else '', list='visible' if filters else 'todos')
    accent = rng.choice(ACCENTS)
    css = fill('''.todo { max-width: 420px; margin: 2rem auto; font-family: system-ui, sans-serif; }
.todo form { display: flex; gap: 0.5rem; }
.todo input:not([type='checkbox']) { flex: 1; padding: 0.6rem 0.8rem; border: 1px solid #d4d4d8; border-radius: 8px; }
.todo button { padding: 0.6rem 1rem; border: 0; border-radius: 8px; background: «accent»; color: #fff; cursor: pointer; }
.todo ul { list-style: none; padding: 0; }
.todo li { display: flex; justify-content: space-between; align-items: center; padding: 0.5rem 0; border-bottom: 1px solid #e4e4e7; }
.todo li button { background: none; color: #a1a1aa; font-size: 1.2rem; }
.todo li.done span { text-decoration: line-through; color: #a1a1aa; }
.left { color: #71717a; font-size: 0.9rem; }«filters_css»''', accent=accent, filters_css=fill('''
.filters { display: flex; gap: 0.4rem; margin-top: 0.75rem; }
.filters button { background: #f4f4f5; color: #3f3f46; }
.filters button.active { background: «accent»; color: #fff; }''', accent=accent) if filters else '')
    thing = rng.choice(['todo list', 'to-do app', 'task list', 'todo app'])
    if storage and filters:
        thing += ' that saves to localStorage and has all/active/done filters'
    elif storage:
        thing += rng.choice([' that saves to localStorage', ' that remembers tasks after a refresh'])
    elif filters:
        thing += ' with filters for all, active and done'
    how = 'The list is an array in state; adding, ticking and deleting each make a new array (`[...todos, item]`, `map`, `filter`) instead of changing the old one, and every item has a stable `key`.'
    if storage:
        how += f" Tasks load from localStorage once (a lazy initial state, `useState(loadTodos)`) and a `useEffect` saves them under '{key}' whenever they change."
    if filters:
        how += ' The filter is its own piece of state, and the visible list is worked out from it on each render.'
    return {'file': 'TodoList', 'label': 'todo list', 'thing': thing, 'code': ''.join(parts) + '\n' + body, 'css': css, 'usage': '<TodoList />', 'how': how}


def theme_toggle(rng, opts):
    code = '''function initialTheme()⟦: 'light' | 'dark'⟧ {
  const saved = localStorage.getItem('theme');
  if (saved === 'light' || saved === 'dark') return saved;
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

export default function ThemeToggle() {
  const [theme, setTheme] = useState(initialTheme);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem('theme', theme);
  }, [theme]);

  const next = theme === 'dark' ? 'light' : 'dark';
  return (
    <button type="button" className="theme-toggle" onClick={() => setTheme(next)} aria-label={`Switch to ${next} mode`}>
      {theme === 'dark' ? '☀️ Light' : '🌙 Dark'}
    </button>
  );
}'''
    dark_bg, dark_text = rng.choice([('#0f172a', '#e2e8f0'), ('#18181b', '#f4f4f5'), ('#111827', '#f9fafb')])
    css = f''':root {{ --bg: #ffffff; --text: #111827; --accent: {rng.choice(ACCENTS)}; }}
:root[data-theme='dark'] {{ --bg: {dark_bg}; --text: {dark_text}; }}
body {{ background: var(--bg); color: var(--text); transition: background 0.3s, color 0.3s; }}
.theme-toggle {{ padding: 0.5rem 1rem; border: 1px solid currentColor; border-radius: 999px; background: none; color: inherit; cursor: pointer; }}'''
    thing = rng.choice(['dark mode toggle', 'light/dark theme switch', 'dark mode button', 'theme toggle that remembers the choice'])
    how = ("The theme starts from the saved choice, or the system setting the first time (`prefers-color-scheme`). An effect writes it to "
           "`<html data-theme>` and localStorage, and the CSS variables in ThemeToggle.css switch colors for the whole page.")
    return {'file': 'ThemeToggle', 'label': 'dark mode toggle', 'thing': thing, 'code': code, 'css': css, 'usage': '<ThemeToggle />', 'how': how}


TAB_SETS = [
    [('profile', 'Profile', 'Your name, photo and bio.'), ('settings', 'Settings', 'Language, notifications and privacy.'), ('billing', 'Billing', 'Your plan, invoices and card.')],
    [('overview', 'Overview', 'A quick look at what it does and who it is for.'), ('specs', 'Specs', 'Size, weight, battery and materials.'), ('reviews', 'Reviews', '4.8 stars from 1,200 buyers.')],
    [('html', 'HTML', 'HTML gives a page its structure.'), ('css', 'CSS', 'CSS controls how the page looks.'), ('js', 'JavaScript', 'JavaScript makes the page interactive.')],
    [('monday', 'Monday', 'Yoga at 7am and spin at 6pm.'), ('tuesday', 'Tuesday', 'Strength at 7am and pilates at 6pm.'), ('wednesday', 'Wednesday', 'HIIT at 7am and yoga at 6pm.')],
    [('starters', 'Starters', 'Soup of the day, bruschetta and salads.'), ('mains', 'Mains', 'Pasta, grilled fish and the house burger.'), ('desserts', 'Desserts', 'Tiramisu, cheesecake and gelato.')],
]


def tabs(rng, opts):
    data = [{'id': i, 'label': l, 'content': c} for i, l, c in rng.choice(TAB_SETS)]
    code = const('tabs', data) + '''

export default function Tabs() {
  const [active, setActive] = useState(tabs[0].id);
  const current = tabs.find((tab) => tab.id === active) ?? tabs[0];

  return (
    <div className="tabs">
      <div role="tablist" className="tab-list">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            aria-selected={tab.id === active}
            className={tab.id === active ? 'active' : ''}
            onClick={() => setActive(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </div>
      <div role="tabpanel" className="tab-panel">
        <p>{current.content}</p>
      </div>
    </div>
  );
}'''
    css = fill('''.tabs { max-width: 520px; font-family: system-ui, sans-serif; }
.tab-list { display: flex; gap: 0.25rem; border-bottom: 1px solid #e4e4e7; }
.tab-list button { padding: 0.6rem 1rem; border: 0; border-bottom: 2px solid transparent; background: none; color: #71717a; cursor: pointer; }
.tab-list button.active { border-color: «accent»; color: #18181b; font-weight: 600; }
.tab-panel { padding: 1rem 0.25rem; }''', accent=rng.choice(ACCENTS))
    thing = rng.choice(['tabs', 'tab component', 'tabbed panel', 'set of tabs'])
    how = 'Only the id of the open tab is kept in state; the buttons come from the `tabs` array, and the panel shows whichever tab matches. `role="tab"` and `aria-selected` tell screen readers which tab is open.'
    return {'file': 'Tabs', 'label': 'tabs', 'thing': thing, 'code': code, 'css': css, 'usage': '<Tabs />', 'how': how}


def accordion(rng, opts):
    group = rng.choice(list(FAQS))
    pairs = rng.sample(FAQS[group], min(3, len(FAQS[group])))
    items = [{'question': q, 'answer': a} for q, a in pairs]
    multiple = opts.get('multiple')
    if multiple:
        state = '  const [open, setOpen] = useState⟦<number[]>⟧([]);\n\n  const toggle = (index⟦: number⟧) =>\n    setOpen(open.includes(index) ? open.filter((i) => i !== index) : [...open, index]);\n'
        is_open = 'open.includes(index)'
        click = 'toggle(index)'
    else:
        state = '  const [open, setOpen] = useState⟦<number | null>⟧(null);\n'
        is_open = 'open === index'
        click = 'setOpen(open === index ? null : index)'
    code = const('items', items) + fill('''

export default function Accordion() {
«state»
  return (
    <div className="accordion">
      {items.map((item, index) => (
        <div key={item.question} className={«is_open» ? 'item open' : 'item'}>
          <button type="button" aria-expanded={«is_open»} onClick={() => «click»}>
            {item.question}
            <span aria-hidden="true">{«is_open» ? '−' : '+'}</span>
          </button>
          {«is_open» && <p>{item.answer}</p>}
        </div>
      ))}
    </div>
  );
}''', state=state, is_open=is_open, click=click)
    css = '''.accordion { max-width: 560px; font-family: system-ui, sans-serif; }
.item { border-bottom: 1px solid #e4e4e7; }
.item button { width: 100%; display: flex; justify-content: space-between; padding: 1rem 0; border: 0; background: none; font-size: 1rem; font-weight: 600; text-align: left; cursor: pointer; }
.item p { margin: 0 0 1rem; color: #52525b; }'''
    thing = rng.choice(['FAQ accordion', 'accordion', 'collapsible FAQ section', 'accordion menu'])
    if multiple:
        thing += ' where several items can be open at once'
    how = ('The open items are a list of indexes in state, so several can be open at once.' if multiple else
           'Only the index of the open item is kept in state; clicking it again sets it back to `null`, so one item is open at a time.')
    how += ' `aria-expanded` tells screen readers whether each answer is showing.'
    return {'file': 'Accordion', 'label': 'accordion', 'thing': thing, 'code': code, 'css': css, 'usage': '<Accordion />', 'how': how}


def modal(rng, opts):
    title, body, button = rng.choice([('Delete this file?', 'This cannot be undone.', 'Delete file'), ('Welcome!', 'Thanks for signing up. Have a look around.', 'Open welcome'),
                                      ('Subscribe', 'Get one short email a week with our best articles.', 'Subscribe'), ('Settings', 'Choose how often we email you.', 'Open settings'),
                                      ('Terms of service', 'By continuing you agree to our terms.', 'Show terms')])
    code = fill('''function Modal({ open, onClose, title, children }⟦: { open: boolean; onClose: () => void; title: string; children: ReactNode }⟧) {
  useEffect(() => {
    if (!open) return;
    const onKey = (event⟦: KeyboardEvent⟧) => {
      if (event.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;
  return (
    <div className="backdrop" onClick={onClose}>
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="modal-title" onClick={(event) => event.stopPropagation()}>
        <h2 id="modal-title">{title}</h2>
        {children}
        <button type="button" className="close" onClick={onClose} aria-label="Close">×</button>
      </div>
    </div>
  );
}

export default function App() {
  const [open, setOpen] = useState(false);

  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>«button»</button>
      <Modal open={open} onClose={() => setOpen(false)} title="«title»">
        <p>«body»</p>
      </Modal>
    </>
  );
}''', title=title, body=body, button=button)
    css = '''.backdrop { position: fixed; inset: 0; display: grid; place-items: center; background: rgba(0, 0, 0, 0.5); animation: fade 0.2s; }
.modal { position: relative; width: min(90vw, 420px); padding: 1.5rem; border-radius: 14px; background: #fff; box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3); }
.close { position: absolute; top: 0.5rem; right: 0.75rem; border: 0; background: none; font-size: 1.5rem; cursor: pointer; }
@keyframes fade { from { opacity: 0; } }'''
    thing = rng.choice(['modal', 'modal dialog', 'popup modal', 'modal that closes with Escape'])
    how = ('`Modal` renders nothing while closed. When open, it closes on Escape (a keydown listener added in `useEffect` and removed in its cleanup), '
           'on the × button, or on a click on the dark backdrop; `stopPropagation` keeps clicks inside the box from closing it.')
    return {'file': 'Modal', 'label': 'modal', 'thing': thing, 'code': code, 'css': css, 'usage': None, 'how': how}


DROPDOWNS = [('Sort by', ['Newest', 'Oldest', 'Most popular', 'Price: low to high']), ('Language', ['English', 'Español', 'Français', 'Deutsch']),
             ('Country', ['Canada', 'Mexico', 'United States', 'Brazil']), ('Size', ['Small', 'Medium', 'Large', 'Extra large'])]


def dropdown(rng, opts):
    label, options = rng.choice(DROPDOWNS)
    code = const('options', options) + fill('''

export default function Dropdown() {
  const [open, setOpen] = useState(false);
  const [selected, setSelected] = useState(options[0]);
  const ref = useRef⟦<HTMLDivElement>⟧(null);

  useEffect(() => {
    function onPointerDown(event⟦: MouseEvent⟧) {
      if (ref.current && !ref.current.contains(event.target⟦ as Node⟧)) setOpen(false);
    }
    document.addEventListener('mousedown', onPointerDown);
    return () => document.removeEventListener('mousedown', onPointerDown);
  }, []);

  return (
    <div className="dropdown" ref={ref}>
      <span className="label">«label»</span>
      <button type="button" aria-haspopup="listbox" aria-expanded={open} onClick={() => setOpen(!open)}>
        {selected} ▾
      </button>
      {open && (
        <ul role="listbox">
          {options.map((option) => (
            <li key={option} role="option" aria-selected={option === selected}>
              <button
                type="button"
                onClick={() => {
                  setSelected(option);
                  setOpen(false);
                }}
              >
                {option}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}''', label=label)
    css = '''.dropdown { position: relative; display: inline-flex; align-items: center; gap: 0.5rem; font-family: system-ui, sans-serif; }
.dropdown > button { padding: 0.5rem 0.9rem; border: 1px solid #d4d4d8; border-radius: 8px; background: #fff; cursor: pointer; }
.dropdown ul { position: absolute; top: 110%; right: 0; min-width: 100%; margin: 0; padding: 0.25rem; list-style: none; background: #fff; border: 1px solid #e4e4e7; border-radius: 8px; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12); z-index: 10; }
.dropdown li button { width: 100%; padding: 0.5rem 0.75rem; border: 0; background: none; text-align: left; border-radius: 6px; cursor: pointer; }
.dropdown li button:hover { background: #f4f4f5; }'''
    thing = rng.choice(['dropdown menu', 'dropdown select', 'custom dropdown that closes when you click outside', 'dropdown'])
    how = ('`open` and `selected` are state. A `mousedown` listener on the document, added in `useEffect` and removed in its cleanup, '
           'closes the menu when the click lands outside the element held in `ref`.')
    return {'file': 'Dropdown', 'label': 'dropdown', 'thing': thing, 'code': code, 'css': css, 'usage': '<Dropdown />', 'how': how}


BRANDS = ['Northwind', 'Brightside', 'Pixelcraft', 'Greenleaf', 'Skyline', 'Lumen', 'Harbor', 'Atlas', 'Nova', 'Maple & Co.']
LINK_SETS = [['Home', 'About', 'Services', 'Contact'], ['Home', 'Features', 'Pricing', 'Blog'], ['Home', 'Menu', 'Reservations', 'Contact'],
             ['Home', 'Work', 'About', 'Contact'], ['Shop', 'New in', 'Sale', 'Help']]


def navbar(rng, opts):
    names = rng.choice(LINK_SETS)
    links = [{'href': '#' + slug(n), 'label': n} for n in names]
    code = const('links', links) + fill('''

export default function Navbar() {
  const [open, setOpen] = useState(false);

  return (
    <header className="navbar">
      <a href="#home" className="logo">«brand»</a>
      <button type="button" className="menu-button" aria-label="Toggle menu" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? '✕' : '☰'}
      </button>
      <nav className={open ? 'open' : ''}>
        {links.map((link) => (
          <a key={link.href} href={link.href} onClick={() => setOpen(false)}>
            {link.label}
          </a>
        ))}
      </nav>
    </header>
  );
}''', brand=rng.choice(BRANDS))
    css = fill('''.navbar { display: flex; justify-content: space-between; align-items: center; padding: 1rem 5%; background: «bg»; color: #fff; font-family: system-ui, sans-serif; }
.logo { font-weight: 700; color: inherit; text-decoration: none; }
.navbar nav { display: flex; gap: 1.5rem; }
.navbar nav a { color: inherit; text-decoration: none; opacity: 0.85; }
.menu-button { display: none; border: 0; background: none; color: inherit; font-size: 1.5rem; cursor: pointer; }
@media (max-width: 640px) {
  .menu-button { display: block; }
  .navbar { flex-wrap: wrap; }
  .navbar nav { display: none; width: 100%; flex-direction: column; gap: 0.75rem; padding-top: 1rem; }
  .navbar nav.open { display: flex; }
}''', bg=rng.choice(['#111827', '#1e1b4b', '#0f172a', '#064e3b', '#18181b']))
    thing = rng.choice(['responsive navbar with a hamburger menu', 'navbar', 'mobile menu with a hamburger button', 'navigation bar that collapses on phones'])
    how = 'On wide screens the links sit in a row. Under 640px the CSS hides them until the ☰ button sets `open`, and tapping a link closes the menu again.'
    return {'file': 'Navbar', 'label': 'navbar', 'thing': thing, 'code': code, 'css': css, 'usage': '<Navbar />', 'how': how}


EMAIL_RE = r'/^[^\s@]+@[^\s@]+\.[^\s@]+$/'


def form_css(rng, name):
    return fill('''.«name» { display: grid; gap: 0.75rem; max-width: 360px; font-family: system-ui, sans-serif; }
.«name» label { display: grid; gap: 0.3rem; font-weight: 600; }
.«name» input, .«name» textarea { padding: 0.6rem 0.75rem; border: 1px solid #d4d4d8; border-radius: 8px; font: inherit; font-weight: 400; }
.«name» button[type='submit'] { padding: 0.7rem; border: 0; border-radius: 8px; background: «accent»; color: #fff; font-weight: 600; cursor: pointer; }
.error { margin: 0; color: #dc2626; font-size: 0.9rem; }
.success { color: #16a34a; }''', name=name, accent=rng.choice(ACCENTS))


def login_form(rng, opts):
    show, minimum = opts.get('show'), rng.choice([6, 8])
    title = rng.choice(['Log in', 'Welcome back', 'Sign in'])
    password = ('''<span className="password">
          <input type={show ? 'text' : 'password'} value={password} onChange={(e) => setPassword(e.target.value)} />
          <button type="button" onClick={() => setShow(!show)}>
            {show ? 'Hide' : 'Show'}
          </button>
        </span>''' if show else "<input type=\"password\" value={password} onChange={(e) => setPassword(e.target.value)} />")
    code = fill('''⟦type Errors = { email?: string; password?: string };

⟧export default function LoginForm() {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
«show_state»  const [errors, setErrors] = useState⟦<Errors>⟧({});
  const [message, setMessage] = useState('');

  function handleSubmit(event⟦: FormEvent<HTMLFormElement>⟧) {
    event.preventDefault();
    const found⟦: Errors⟧ = {};
    if (!«re».test(email)) found.email = 'Enter a valid email address.';
    if (password.length < «min») found.password = 'Password must be at least «min» characters.';
    setErrors(found);
    setMessage(Object.keys(found).length === 0 ? `Welcome back, ${email}!` : '');
  }

  return (
    <form className="login" onSubmit={handleSubmit} noValidate>
      <h2>«title»</h2>
      <label>
        Email
        <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" />
      </label>
      {errors.email && <p className="error">{errors.email}</p>}
      <label>
        Password
        «password»
      </label>
      {errors.password && <p className="error">{errors.password}</p>}
      <button type="submit">Log in</button>
      {message && <p className="success">{message}</p>}
    </form>
  );
}''', show_state='  const [show, setShow] = useState(false);\n' if show else '', re=EMAIL_RE, min=minimum, title=title, password=password)
    css = form_css(rng, 'login') + ('\n.password { display: flex; gap: 0.4rem; }\n.password input { flex: 1; }\n.password button { border: 1px solid #d4d4d8; border-radius: 8px; background: #fff; cursor: pointer; }' if show else '')
    thing = rng.choice(['login form with validation', 'login form', 'sign in form that checks the email and password'])
    if show:
        thing += ' and a show password button'
    how = (f'Both fields are controlled inputs (their value comes from state). On submit the form checks the email shape and a minimum of {minimum} '
           'characters, shows an error under each bad field, and only greets the user when both pass. `noValidate` turns off the browser bubbles so these messages are the only ones.')
    if show:
        how += ' The Show button flips the input between `type="password"` and `type="text"`.'
    return {'file': 'LoginForm', 'label': 'login form', 'thing': thing, 'code': code, 'css': css, 'usage': '<LoginForm />', 'how': how}


def signup_form(rng, opts):
    code = fill('''⟦type Fields = { name: string; email: string; password: string; confirm: string };

⟧const empty = { name: '', email: '', password: '', confirm: '' };

function validate(values⟦: Fields⟧) {
  const errors⟦: Partial<Fields>⟧ = {};
  if (!values.name.trim()) errors.name = 'Please enter your name.';
  if (!«re».test(values.email)) errors.email = 'Enter a valid email address.';
  if (values.password.length < 8) errors.password = 'Use at least 8 characters.';
  if (values.confirm !== values.password) errors.confirm = 'The passwords do not match.';
  return errors;
}

export default function SignupForm() {
  const [values, setValues] = useState⟦<Fields>⟧(empty);
  const [errors, setErrors] = useState⟦<Partial<Fields>>⟧({});
  const [done, setDone] = useState(false);

  function update(event⟦: ChangeEvent<HTMLInputElement>⟧) {
    setValues({ ...values, [event.target.name]: event.target.value });
  }

  function handleSubmit(event⟦: FormEvent<HTMLFormElement>⟧) {
    event.preventDefault();
    const found = validate(values);
    setErrors(found);
    if (Object.keys(found).length === 0) setDone(true);
  }

  if (done) return <p className="success">Thanks, {values.name}! Check {values.email} to confirm your account.</p>;

  return (
    <form className="signup" onSubmit={handleSubmit} noValidate>
      <h2>«title»</h2>
      {⟦(⟧[
        ['name', 'Name', 'text'],
        ['email', 'Email', 'email'],
        ['password', 'Password', 'password'],
        ['confirm', 'Confirm password', 'password'],
      ]⟦ as const)⟧.map(([name, label, type]) => (
        <label key={name}>
          {label}
          <input name={name} type={type} value={values[name]} onChange={update} />
          {errors[name] && <span className="error">{errors[name]}</span>}
        </label>
      ))}
      <button type="submit">Create account</button>
    </form>
  );
}''', re=EMAIL_RE, title=rng.choice(['Create your account', 'Sign up', 'Join us']))
    thing = rng.choice(['signup form with validation', 'registration form', 'sign up form with password confirmation'])
    how = ('All four fields live in one state object, and a single `update` handler uses each input\'s `name` to change the right field. '
           '`validate` returns an error per bad field; the form only finishes when there are none.')
    return {'file': 'SignupForm', 'label': 'signup form', 'thing': thing, 'code': code, 'css': form_css(rng, 'signup'), 'usage': '<SignupForm />', 'how': how}


def contact_form(rng, opts):
    limit = rng.choice([300, 500, 1000])
    code = fill('''export default function ContactForm() {
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [message, setMessage] = useState('');
  const [status, setStatus] = useState('');

  function handleSubmit(event⟦: FormEvent<HTMLFormElement>⟧) {
    event.preventDefault();
    if (!name.trim() || !«re».test(email) || !message.trim()) {
      setStatus('Please fill in your name, a valid email and a message.');
      return;
    }
    setStatus(`Thanks, ${name}! We will reply to ${email} soon.`);
    setName('');
    setEmail('');
    setMessage('');
  }

  return (
    <form className="contact" onSubmit={handleSubmit} noValidate>
      <h2>«title»</h2>
      <label>
        Name
        <input value={name} onChange={(e) => setName(e.target.value)} />
      </label>
      <label>
        Email
        <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} />
      </label>
      <label>
        Message
        <textarea rows={5} maxLength={«limit»} value={message} onChange={(e) => setMessage(e.target.value)} />
      </label>
      <small>{message.length}/«limit»</small>
      <button type="submit">Send</button>
      {status && <p role="status">{status}</p>}
    </form>
  );
}''', re=EMAIL_RE, limit=limit, title=rng.choice(['Contact us', 'Get in touch', 'Send us a message']))
    thing = rng.choice(['contact form', 'contact form with validation', 'get in touch form'])
    how = (f'Each field is a controlled input. The message is capped at {limit} characters with `maxLength` and the count shows under it. '
           'In a real app, send the data to your server or an email service inside `handleSubmit`.')
    return {'file': 'ContactForm', 'label': 'contact form', 'thing': thing, 'code': code, 'css': form_css(rng, 'contact'), 'usage': '<ContactForm />', 'how': how}


SEARCH_THEMES = [
    ('fruits', 'fruit', ['Apple', 'Banana', 'Cherry', 'Grape', 'Kiwi', 'Lemon', 'Mango', 'Orange', 'Peach', 'Pear', 'Plum', 'Strawberry'], None),
    ('countries', 'country', ['Argentina', 'Australia', 'Brazil', 'Canada', 'Egypt', 'France', 'Germany', 'India', 'Japan', 'Kenya', 'Mexico', 'Norway', 'Spain'], None),
    ('languages', 'language', ['JavaScript', 'Python', 'TypeScript', 'Rust', 'Go', 'Java', 'Kotlin', 'Swift', 'Ruby', 'PHP', 'Elixir', 'Haskell'], None),
    ('books', 'book', [{'id': 1, 'title': 'The Hobbit', 'author': 'J. R. R. Tolkien'}, {'id': 2, 'title': 'Dune', 'author': 'Frank Herbert'},
                       {'id': 3, 'title': 'Beloved', 'author': 'Toni Morrison'}, {'id': 4, 'title': 'Emma', 'author': 'Jane Austen'},
                       {'id': 5, 'title': 'Kindred', 'author': 'Octavia E. Butler'}, {'id': 6, 'title': 'Matilda', 'author': 'Roald Dahl'}], ('title', 'author')),
    ('products', 'product', [{'id': 1, 'name': 'Desk lamp', 'price': 39}, {'id': 2, 'name': 'Office chair', 'price': 189}, {'id': 3, 'name': 'Standing desk', 'price': 449},
                             {'id': 4, 'name': 'Monitor arm', 'price': 79}, {'id': 5, 'name': 'Keyboard', 'price': 99}, {'id': 6, 'name': 'Desk mat', 'price': 25}], ('name', 'price')),
    ('people', 'person', [{'id': 1, 'name': 'Ana Gomez', 'role': 'Designer'}, {'id': 2, 'name': 'Ben Turner', 'role': 'Engineer'}, {'id': 3, 'name': 'Chloe Reyes', 'role': 'Product manager'},
                          {'id': 4, 'name': 'David Kim', 'role': 'Engineer'}, {'id': 5, 'name': 'Emeka Obi', 'role': 'Support'}, {'id': 6, 'name': 'Farah Ali', 'role': 'Marketing'}], ('name', 'role')),
]


def search_filter(rng, opts):
    plural, single, items, fields = rng.choice(SEARCH_THEMES)
    name = plural.upper()
    if fields is None:
        match, key, row = 'item', 'item', '{item}'
        ts_type = 'string[]'
    else:
        a, b = fields
        match = f'`${{item.{a}}} ${{item.{b}}}`'
        key = 'item.id'
        row = f'<strong>{{item.{a}}}</strong> <span>{"$" if b == "price" else ""}{{item.{b}}}</span>'
        ts_type = ''
    code = const(name, items, ts_type) + fill('''

export default function SearchList() {
  const [query, setQuery] = useState('');
  const needle = query.trim().toLowerCase();
  const results = «name».filter((item) => «match».toLowerCase().includes(needle));

  return (
    <div className="search">
      <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search «plural»…" aria-label="Search «plural»" />
      <p className="count">
        {results.length} of {«name».length} «plural»
      </p>
      <ul>
        {results.map((item) => (
          <li key={«key»}>«row»</li>
        ))}
      </ul>
      {results.length === 0 && <p className="empty">No «plural» match “{query}”.</p>}
    </div>
  );
}''', name=name, match=match, plural=plural, key=key, row=row)
    css = '''.search { max-width: 420px; font-family: system-ui, sans-serif; }
.search input { width: 100%; padding: 0.65rem 0.85rem; border: 1px solid #d4d4d8; border-radius: 10px; font-size: 1rem; }
.search ul { list-style: none; padding: 0; }
.search li { display: flex; justify-content: space-between; padding: 0.5rem 0; border-bottom: 1px solid #f4f4f5; }
.count, .empty { color: #71717a; font-size: 0.9rem; }'''
    thing = rng.choice([f'search bar that filters a list of {plural}', f'searchable list of {plural}', f'live search filter for {plural}', 'search filter list'])
    how = ('Only the text typed is kept in state. The filtered list is worked out on every render from the query, so it never gets out of step; '
           'both sides are lowercased, so the search ignores capital letters.')
    return {'file': 'SearchList', 'label': 'search filter', 'thing': thing, 'code': code, 'css': css, 'usage': '<SearchList />', 'how': how}


FETCHES = [
    ('users', 'https://jsonplaceholder.typicode.com/users', 'User', 'id: number; name: string; email: string', 'user',
     '<strong>{user.name}</strong> <span>{user.email}</span>', 'name'),
    ('posts', 'https://jsonplaceholder.typicode.com/posts?_limit=10', 'Post', 'id: number; title: string; body: string', 'post',
     '<h3>{post.title}</h3>\n            <p>{post.body}</p>', 'title'),
    ('todos', 'https://jsonplaceholder.typicode.com/todos?_limit=15', 'Todo', 'id: number; title: string; completed: boolean', 'todo',
     "{todo.completed ? '✅' : '⬜'} {todo.title}", 'title'),
    ('repos', 'https://api.github.com/users/«user»/repos', 'Repo', 'id: number; name: string; html_url: string; stargazers_count: number', 'repo',
     '<a href={repo.html_url}>{repo.name}</a> ★ {repo.stargazers_count}', 'name'),
]


def fetch_list(rng, opts, ts=False):
    plural, url, type_name, fields, single, row, field = rng.choice(FETCHES)
    user = rng.choice(['octocat', 'torvalds', 'gaearon', 'sindresorhus'])
    url = fill(url, user=user) if '«' in url else url
    search = opts.get('search')
    title = plural.capitalize()
    component = f'{title[:-1]}List' if plural != 'repos' else 'RepoList'
    error = 'err instanceof Error ? err.message : String(err)' if ts else 'err.message'
    code = fill('''⟦type «type» = { «fields» };

⟧export default function «component»() {
  const [«plural», set«title»] = useState⟦<«type»[]>⟧([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState⟦<string | null>⟧(null);
«search_state»
  useEffect(() => {
    const controller = new AbortController();

    async function load() {
      try {
        const response = await fetch('«url»', { signal: controller.signal });
        if (!response.ok) throw new Error(`Request failed with status ${response.status}`);
        set«title»(await response.json());
      } catch (err) {
        if (!controller.signal.aborted) setError(«error»);
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }

    load();
    return () => controller.abort();
  }, []);

  if (loading) return <p>Loading…</p>;
  if (error) return <p className="error">Could not load «plural»: {error}</p>;
«shown»
  return (
    <div className="list">
«search_input»      <ul>
        {«list».map((«single») => (
          <li key={«single».id}>
            «row»
          </li>
        ))}
      </ul>
    </div>
  );
}''', type=type_name, fields=fields, component=component, plural=plural, title=title, url=url, error=error, single=single, row=row,
        search_state="  const [query, setQuery] = useState('');\n" if search else '',
        shown=f"\n  const shown = {plural}.filter(({single}) => {single}.{field}.toLowerCase().includes(query.trim().toLowerCase()));\n" if search else '',
        search_input=f'      <input type="search" value={{query}} onChange={{(e) => setQuery(e.target.value)}} placeholder="Filter {plural}…" aria-label="Filter {plural}" />\n' if search else '',
        list='shown' if search else plural)
    css = '''.list { max-width: 560px; font-family: system-ui, sans-serif; }
.list ul { list-style: none; padding: 0; }
.list li { padding: 0.75rem 0; border-bottom: 1px solid #e4e4e7; }
.list input { width: 100%; padding: 0.6rem 0.8rem; border: 1px solid #d4d4d8; border-radius: 8px; }
.error { color: #dc2626; }'''
    thing = rng.choice([f'component that fetches {plural} from an API and lists them', f'list of {plural} loaded with fetch', f'fetch data in useEffect and show {plural}'])
    if plural == 'repos':
        thing = rng.choice([f'list of GitHub repos for {user}', f'component that shows {user}\'s GitHub repositories'])
    if search:
        thing += ' with a search box'
    how = ('The request runs once in `useEffect` (empty dependency list). Loading and error each have their own state, so the component always shows something sensible. '
           'The `AbortController` cancels the request if the component unmounts, and the `aborted` checks stop state updates after that.')
    if search:
        how += ' The search box filters the loaded list on each render.'
    return {'file': component, 'label': f'{plural} list', 'thing': thing, 'code': code, 'css': css, 'usage': f'<{component} />', 'how': how}


def countdown(rng, opts):
    if rng.random() < 0.5:
        event, date = rng.choice([('New Year', '2027-01-01T00:00:00'), ('the launch', f'2027-{rng.randint(2, 11):02d}-{rng.randint(1, 28):02d}T09:00:00'),
                                  ('the wedding', f'2027-{rng.randint(4, 9):02d}-{rng.randint(1, 28):02d}T15:00:00'), ('the sale', f'2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}T08:00:00')])
        code = fill('''const TARGET = new Date('«date»');

function timeLeft() {
  const ms = Math.max(0, TARGET.getTime() - Date.now());
  return {
    days: Math.floor(ms / 86400000),
    hours: Math.floor(ms / 3600000) % 24,
    minutes: Math.floor(ms / 60000) % 60,
    seconds: Math.floor(ms / 1000) % 60,
  };
}

export default function Countdown() {
  const [left, setLeft] = useState(timeLeft);

  useEffect(() => {
    const id = setInterval(() => setLeft(timeLeft()), 1000);
    return () => clearInterval(id);
  }, []);

  return (
    <div className="countdown" aria-label="Time until «event»">
      {Object.entries(left).map(([unit, value]) => (
        <div key={unit}>
          <strong>{String(value).padStart(2, '0')}</strong>
          <span>{unit}</span>
        </div>
      ))}
    </div>
  );
}''', date=date, event=event)
        thing = rng.choice([f'countdown to {event}', f'countdown timer until {date[:10]}', 'countdown with days, hours, minutes and seconds'])
        how = 'The time left is worked out from the target date each second, so it stays right even if a tick is late. The interval is cleared in the effect\'s cleanup.'
        usage, file = '<Countdown />', 'Countdown'
    else:
        minutes = rng.choice([1, 5, 10, 25])
        code = fill('''export default function Timer({ minutes = «minutes» }⟦: { minutes?: number }⟧) {
  const [left, setLeft] = useState(minutes * 60);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => {
      setLeft((s) => {
        if (s <= 1) {
          setRunning(false);
          return 0;
        }
        return s - 1;
      });
    }, 1000);
    return () => clearInterval(id);
  }, [running]);

  const mm = String(Math.floor(left / 60)).padStart(2, '0');
  const ss = String(left % 60).padStart(2, '0');

  return (
    <div className="timer">
      <p className="time">
        {mm}:{ss}
      </p>
      <button type="button" onClick={() => setRunning(!running)} disabled={left === 0}>
        {running ? 'Pause' : 'Start'}
      </button>
      <button
        type="button"
        onClick={() => {
          setRunning(false);
          setLeft(minutes * 60);
        }}
      >
        Reset
      </button>
    </div>
  );
}''', minutes=minutes)
        thing = rng.choice([f'{minutes} minute timer with start, pause and reset', f'countdown timer for {minutes} minutes', 'kitchen timer'] + (['pomodoro timer'] if minutes == 25 else []))
        how = 'The seconds left and whether it is running are state. The interval only exists while running; it is cleared on pause and in the cleanup, and it stops itself at zero.'
        usage, file = f'<Timer minutes={{{minutes}}} />', 'Timer'
    css = fill('''.countdown, .timer { display: flex; gap: 1rem; align-items: center; font-family: system-ui, sans-serif; }
.countdown div { display: grid; text-align: center; min-width: 4rem; padding: 0.75rem; border-radius: 12px; background: #f4f4f5; }
.countdown strong, .time { font-size: 2.2rem; font-variant-numeric: tabular-nums; }
.countdown span { color: #71717a; font-size: 0.8rem; text-transform: uppercase; }
.time { margin: 0; }
.timer button { padding: 0.5rem 1rem; border: 0; border-radius: 8px; background: «accent»; color: #fff; cursor: pointer; }''', accent=rng.choice(ACCENTS))
    return {'file': file, 'label': 'timer' if file == 'Timer' else 'countdown', 'thing': thing, 'code': code, 'css': css, 'usage': usage, 'how': how}


def carousel(rng, opts):
    seeds = rng.sample(['mountains', 'beach', 'city', 'forest', 'desert', 'lake', 'snow', 'bridge', 'garden', 'harbor'], rng.choice([3, 4, 5]))
    slides = [{'src': f'https://picsum.photos/seed/{s}/800/450', 'alt': s.capitalize()} for s in seeds]
    autoplay = opts.get('autoplay')
    delay = rng.choice([3000, 4000, 5000])
    code = const('slides', slides) + fill('''

export default function Carousel() {
  const [index, setIndex] = useState(0);
  const go = (step⟦: number⟧) => setIndex((i) => (i + step + slides.length) % slides.length);
«auto»
  return (
    <div className="carousel"«hover»>
      <img src={slides[index].src} alt={slides[index].alt} />
      <button type="button" className="arrow left" onClick={() => go(-1)} aria-label="Previous slide">‹</button>
      <button type="button" className="arrow right" onClick={() => go(1)} aria-label="Next slide">›</button>
      <div className="dots">
        {slides.map((slide, i) => (
          <button key={slide.src} type="button" className={i === index ? 'active' : ''} onClick={() => setIndex(i)} aria-label={`Show slide ${i + 1}`} />
        ))}
      </div>
    </div>
  );
}''', auto=fill('''  const [paused, setPaused] = useState(false);

  useEffect(() => {
    if (paused) return;
    const id = setInterval(() => go(1), «ms»);
    return () => clearInterval(id);
  }, [paused]);
''', ms=delay) if autoplay else '', hover=' onMouseEnter={() => setPaused(true)} onMouseLeave={() => setPaused(false)}' if autoplay else '')
    css = '''.carousel { position: relative; max-width: 800px; border-radius: 16px; overflow: hidden; }
.carousel img { display: block; width: 100%; aspect-ratio: 16 / 9; object-fit: cover; }
.arrow { position: absolute; top: 50%; transform: translateY(-50%); width: 2.5rem; height: 2.5rem; border: 0; border-radius: 50%; background: rgba(255, 255, 255, 0.8); font-size: 1.5rem; cursor: pointer; }
.arrow.left { left: 0.75rem; }
.arrow.right { right: 0.75rem; }
.dots { position: absolute; bottom: 0.75rem; width: 100%; display: flex; justify-content: center; gap: 0.4rem; }
.dots button { width: 0.6rem; height: 0.6rem; padding: 0; border: 0; border-radius: 50%; background: rgba(255, 255, 255, 0.5); cursor: pointer; }
.dots button.active { background: #fff; }'''
    thing = rng.choice(['image carousel', 'image slider', 'photo carousel with arrows and dots', 'slideshow'])
    if autoplay:
        thing += ' that plays by itself and pauses on hover'
    how = 'The slide number is the only state; `%` wraps it around at both ends. The arrows and dots just change it.'
    if autoplay:
        how += ' While the mouse is not over it, an interval moves to the next slide; the effect clears it when `paused` changes or the component unmounts.'
    return {'file': 'Carousel', 'label': 'image carousel', 'thing': thing, 'code': code, 'css': css, 'usage': '<Carousel />', 'how': how}


def toasts(rng, opts):
    ms = rng.choice([3000, 4000])
    code = fill('''⟦type Toast = { id: number; text: string; kind: 'success' | 'error' | 'info' };

⟧let nextId = 1;

export default function Toasts() {
  const [toasts, setToasts] = useState⟦<Toast[]>⟧([]);

  function show(text⟦: string⟧, kind⟦: Toast['kind']⟧) {
    const id = nextId++;
    setToasts((list) => [...list, { id, text, kind }]);
    setTimeout(() => dismiss(id), «ms»);
  }

  function dismiss(id⟦: number⟧) {
    setToasts((list) => list.filter((toast) => toast.id !== id));
  }

  return (
    <>
      <div className="actions">
        <button type="button" onClick={() => show('Saved!', 'success')}>Save</button>
        <button type="button" onClick={() => show('Something went wrong.', 'error')}>Fail</button>
        <button type="button" onClick={() => show('You have 3 new messages.', 'info')}>Notify</button>
      </div>
      <div className="toasts" aria-live="polite">
        {toasts.map((toast) => (
          <div key={toast.id} className={`toast ${toast.kind}`}>
            {toast.text}
            <button type="button" onClick={() => dismiss(toast.id)} aria-label="Dismiss">×</button>
          </div>
        ))}
      </div>
    </>
  );
}''', ms=ms)
    css = '''.toasts { position: fixed; right: 1rem; bottom: 1rem; display: grid; gap: 0.5rem; }
.toast { display: flex; gap: 1rem; align-items: center; padding: 0.75rem 1rem; border-radius: 10px; color: #fff; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.2); animation: slide 0.25s ease-out; }
.toast button { border: 0; background: none; color: inherit; font-size: 1.1rem; cursor: pointer; }
.toast.success { background: #16a34a; }
.toast.error { background: #dc2626; }
.toast.info { background: #2563eb; }
@keyframes slide { from { transform: translateY(1rem); opacity: 0; } }'''
    thing = rng.choice(['toast notifications', 'toast notification system', 'notifications that disappear after a few seconds'])
    how = f'Toasts are an array in state. `show` adds one with a unique id and sets a timer to remove it after {ms // 1000} seconds; the × button removes it sooner. `aria-live` makes screen readers read new ones.'
    return {'file': 'Toasts', 'label': 'toast system', 'thing': thing, 'code': code, 'css': css, 'usage': '<Toasts />', 'how': how}


def theme_context(rng, opts):
    code = '''⟦type Theme = 'light' | 'dark';
type ThemeValue = { theme: Theme; toggle: () => void };

⟧const ThemeContext = createContext⟦<ThemeValue | null>⟧(null);

export function ThemeProvider({ children }⟦: { children: ReactNode }⟧) {
  const [theme, setTheme] = useState⟦<Theme>⟧('light');
  const toggle = () => setTheme((t) => (t === 'light' ? 'dark' : 'light'));
  return <ThemeContext.Provider value={{ theme, toggle }}>{children}</ThemeContext.Provider>;
}

export function useTheme() {
  const value = useContext(ThemeContext);
  if (!value) throw new Error('useTheme must be used inside <ThemeProvider>');
  return value;
}

function ThemeButton() {
  const { theme, toggle } = useTheme();
  return (
    <button type="button" onClick={toggle}>
      Switch to {theme === 'light' ? 'dark' : 'light'}
    </button>
  );
}

function Page() {
  const { theme } = useTheme();
  return (
    <main className={`page ${theme}`}>
      <h1>The theme is {theme}</h1>
      <ThemeButton />
    </main>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <Page />
    </ThemeProvider>
  );
}'''
    css = '''.page { min-height: 100vh; padding: 2rem; font-family: system-ui, sans-serif; transition: background 0.3s, color 0.3s; }
.page.light { background: #fff; color: #111; }
.page.dark { background: #111827; color: #f9fafb; }'''
    thing = rng.choice(['theme context with useContext', 'React context for a light/dark theme', 'ThemeProvider and useTheme hook'])
    how = ('`ThemeProvider` holds the theme in state and shares it, with a `toggle` function, through context. Any component inside it calls `useTheme()` '
           'instead of receiving props through every level, and the hook throws a clear error if it is used outside the provider.')
    return {'file': 'ThemeContext', 'label': 'theme context', 'thing': thing, 'code': code, 'css': css, 'usage': None, 'how': how}


HOOK_KINDS = {
    'useLocalStorage': ('''export function useLocalStorage⟦<T>⟧(key⟦: string⟧, initial⟦: T⟧) {
  const [value, setValue] = useState⟦<T>⟧(() => {
    try {
      const saved = localStorage.getItem(key);
      return saved === null ? initial : JSON.parse(saved);
    } catch {
      return initial;
    }
  });

  useEffect(() => {
    localStorage.setItem(key, JSON.stringify(value));
  }, [key, value]);

  return [value, setValue]⟦ as const⟧;
}

export default function NameField() {
  const [name, setName] = useLocalStorage('name', '');
  return (
    <label>
      Your name
      <input value={name} onChange={(e) => setName(e.target.value)} />
    </label>
  );
}''', 'useLocalStorage hook', 'It works like `useState`, but reads the first value from localStorage and saves every change; the input keeps its text after a refresh.'),
    'useDebounce': ('''export function useDebounce⟦<T>⟧(value⟦: T⟧, delay = 400) {
  const [debounced, setDebounced] = useState(value);

  useEffect(() => {
    const id = setTimeout(() => setDebounced(value), delay);
    return () => clearTimeout(id);
  }, [value, delay]);

  return debounced;
}

export default function Search() {
  const [query, setQuery] = useState('');
  const debounced = useDebounce(query, 400);

  useEffect(() => {
    if (!debounced) return;
    console.log('Search for', debounced);
  }, [debounced]);

  return <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search…" />;
}''', 'useDebounce hook', 'The debounced value only changes once the input has been still for the delay: each keystroke clears the last timer. Put your API call in the effect that watches `debounced`.'),
    'useWindowSize': ('''export function useWindowSize() {
  const [size, setSize] = useState({ width: window.innerWidth, height: window.innerHeight });

  useEffect(() => {
    const onResize = () => setSize({ width: window.innerWidth, height: window.innerHeight });
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  return size;
}

export default function SizeBadge() {
  const { width, height } = useWindowSize();
  return (
    <p>
      {width} × {height} {width < 640 ? '(phone)' : '(desktop)'}
    </p>
  );
}''', 'useWindowSize hook', 'One resize listener is added when a component using the hook mounts and removed when it unmounts; every resize stores the new size and re-renders.'),
    'useFetch': ('''export function useFetch⟦<T>⟧(url⟦: string⟧) {
  const [data, setData] = useState⟦<T | null>⟧(null);
  const [error, setError] = useState⟦<string | null>⟧(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    fetch(url, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`Request failed with status ${response.status}`);
        return response.json();
      })
      .then((json) => setData(json))
      .catch((err) => {
        if (!controller.signal.aborted) setError(String(err.message ?? err));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [url]);

  return { data, error, loading };
}

export default function Quote() {
  const { data, error, loading } = useFetch⟦<{ id: number; title: string }>⟧('https://jsonplaceholder.typicode.com/posts/1');
  if (loading) return <p>Loading…</p>;
  if (error) return <p>Error: {error}</p>;
  return <h2>{data?.title}</h2>;
}''', 'useFetch hook', 'It returns `data`, `error` and `loading`, fetches again when the URL changes, and aborts the old request first so a slow answer never overwrites a newer one.'),
    'useToggle': ('''export function useToggle(initial = false) {
  const [on, setOn] = useState(initial);
  const toggle = useCallback(() => setOn((value) => !value), []);
  return [on, toggle]⟦ as const⟧;
}

export default function Spoiler() {
  const [open, toggle] = useToggle();
  return (
    <div>
      <button type="button" onClick={toggle}>{open ? 'Hide' : 'Show'} the answer</button>
      {open && <p>It was the butler.</p>}
    </div>
  );
}''', 'useToggle hook', '`toggle` is wrapped in `useCallback`, so it is the same function on every render and safe to pass to memoized children.'),
    'useOnClickOutside': ('''export function useOnClickOutside⟦<T extends HTMLElement>⟧(ref⟦: { current: T | null }⟧, handler⟦: () => void⟧) {
  useEffect(() => {
    function listener(event⟦: MouseEvent | TouchEvent⟧) {
      if (!ref.current || ref.current.contains(event.target⟦ as Node⟧)) return;
      handler();
    }
    document.addEventListener('mousedown', listener);
    document.addEventListener('touchstart', listener);
    return () => {
      document.removeEventListener('mousedown', listener);
      document.removeEventListener('touchstart', listener);
    };
  }, [ref, handler]);
}

export default function Menu() {
  const [open, setOpen] = useState(false);
  const ref = useRef⟦<HTMLDivElement>⟧(null);
  useOnClickOutside(ref, () => setOpen(false));
  return (
    <div ref={ref}>
      <button type="button" onClick={() => setOpen(!open)}>Menu</button>
      {open && <ul><li>Profile</li><li>Log out</li></ul>}
    </div>
  );
}''', 'useOnClickOutside hook', 'The hook listens for mouse and touch presses on the document and calls the handler only when the press is outside the referenced element.'),
    'useInterval': ('''export function useInterval(callback⟦: () => void⟧, delay⟦: number | null⟧) {
  const saved = useRef(callback);

  useEffect(() => {
    saved.current = callback;
  }, [callback]);

  useEffect(() => {
    if (delay === null) return;
    const id = setInterval(() => saved.current(), delay);
    return () => clearInterval(id);
  }, [delay]);
}

export default function Clock() {
  const [now, setNow] = useState(new Date());
  useInterval(() => setNow(new Date()), 1000);
  return <time>{now.toLocaleTimeString()}</time>;
}''', 'useInterval hook', 'The latest callback is kept in a ref, so the interval never calls an old function with stale state; pass `null` as the delay to pause it.'),
    'usePrevious': ('''export function usePrevious⟦<T>⟧(value⟦: T⟧) {
  const ref = useRef⟦<T | undefined>⟧(undefined);
  useEffect(() => {
    ref.current = value;
  }, [value]);
  return ref.current;
}

export default function Price({ amount }⟦: { amount: number }⟧) {
  const previous = usePrevious(amount);
  const trend = previous === undefined || previous === amount ? '' : amount > previous ? '▲' : '▼';
  return (
    <p>
      ${amount} {trend}
    </p>
  );
}''', 'usePrevious hook', 'A ref keeps the value from the last render; it is updated after rendering (in an effect), so during a render it still holds the old value.'),
}


def custom_hook(rng, opts):
    name = opts.get('hook') or rng.choice(list(HOOK_KINDS))
    code, label, how = HOOK_KINDS[name]
    thing = rng.choice([f'{name} hook', f'custom {name} hook', f'{name} custom hook with an example'])
    return {'file': name, 'label': label, 'thing': thing, 'code': code, 'css': '', 'usage': None, 'how': how}


def cart(rng, opts):
    shop = rng.choice([s for s in sites() if s['group'] == 'retail' and s['kind'] not in HELD_OUT])
    products = [{'id': i + 1, 'name': n, 'price': rng.choice([12, 18, 24, 29, 35, 45, 60])} for i, n in enumerate(shop['extra'])]
    code = const('PRODUCTS', products) + '''

⟦type Product = (typeof PRODUCTS)[number];
type Line = Product & { qty: number };
type Action = { type: 'add'; product: Product } | { type: 'remove'; id: number } | { type: 'change'; id: number; qty: number } | { type: 'clear' };

⟧function cartReducer(cart⟦: Line[]⟧, action⟦: Action⟧)⟦: Line[]⟧ {
  switch (action.type) {
    case 'add': {
      const found = cart.find((line) => line.id === action.product.id);
      if (found) return cart.map((line) => (line.id === action.product.id ? { ...line, qty: line.qty + 1 } : line));
      return [...cart, { ...action.product, qty: 1 }];
    }
    case 'remove':
      return cart.filter((line) => line.id !== action.id);
    case 'change':
      return action.qty <= 0 ? cart.filter((line) => line.id !== action.id) : cart.map((line) => (line.id === action.id ? { ...line, qty: action.qty } : line));
    case 'clear':
      return [];
    default:
      return cart;
  }
}

export default function Shop() {
  const [cart, dispatch] = useReducer(cartReducer, []);
  const total = cart.reduce((sum, line) => sum + line.price * line.qty, 0);

  return (
    <div className="shop">
      <ul className="products">
        {PRODUCTS.map((product) => (
          <li key={product.id}>
            <span>{product.name}</span>
            <b>${product.price}</b>
            <button type="button" onClick={() => dispatch({ type: 'add', product })}>Add</button>
          </li>
        ))}
      </ul>
      <aside className="cart">
        <h2>Cart</h2>
        {cart.length === 0 && <p>Your cart is empty.</p>}
        {cart.map((line) => (
          <div key={line.id} className="line">
            <span>{line.name}</span>
            <input type="number" min="0" value={line.qty} onChange={(e) => dispatch({ type: 'change', id: line.id, qty: Number(e.target.value) })} aria-label={`Quantity of ${line.name}`} />
            <button type="button" onClick={() => dispatch({ type: 'remove', id: line.id })} aria-label={`Remove ${line.name}`}>×</button>
          </div>
        ))}
        <p className="total">Total: ${total.toFixed(2)}</p>
        {cart.length > 0 && <button type="button" onClick={() => dispatch({ type: 'clear' })}>Clear cart</button>}
      </aside>
    </div>
  );
}'''
    css = '''.shop { display: grid; grid-template-columns: 2fr 1fr; gap: 2rem; font-family: system-ui, sans-serif; }
.products { list-style: none; padding: 0; }
.products li, .line { display: flex; gap: 0.75rem; align-items: center; justify-content: space-between; padding: 0.6rem 0; border-bottom: 1px solid #e4e4e7; }
.line input { width: 3.5rem; }
.cart { padding: 1rem; border-radius: 12px; background: #f4f4f5; }
.total { font-weight: 700; }
@media (max-width: 640px) { .shop { grid-template-columns: 1fr; } }'''
    thing = rng.choice(['shopping cart with useReducer', 'shopping cart', f'cart for a {shop["kind"]} with add, remove and quantities'])
    how = ('All cart changes go through `cartReducer`: adding a product twice raises its quantity, a quantity of 0 removes the line, and each action returns a new array. '
           'The total is worked out from the cart on every render, never stored separately.')
    return {'file': 'Shop', 'label': 'shopping cart', 'thing': thing, 'code': code, 'css': css, 'usage': None, 'how': how}


def calculator(rng, opts):
    code = r'''const KEYS = ['7', '8', '9', '÷', '4', '5', '6', '×', '1', '2', '3', '−', '0', '.', '=', '+'];

function calculate(a⟦: number⟧, b⟦: number⟧, op⟦: string⟧) {
  if (op === '+') return a + b;
  if (op === '−') return a - b;
  if (op === '×') return a * b;
  return b === 0 ? NaN : a / b;
}

function format(n⟦: number⟧) {
  return Number.isFinite(n) ? String(Number(n.toFixed(10))) : 'Error';
}

export default function Calculator() {
  const [display, setDisplay] = useState('0');
  const [stored, setStored] = useState⟦<number | null>⟧(null);
  const [operator, setOperator] = useState⟦<string | null>⟧(null);
  const [fresh, setFresh] = useState(true);

  function press(key⟦: string⟧) {
    if (/[0-9]/.test(key)) {
      setDisplay(fresh || display === '0' ? key : display + key);
      setFresh(false);
    } else if (key === '.') {
      if (fresh) setDisplay('0.');
      else if (!display.includes('.')) setDisplay(display + '.');
      setFresh(false);
    } else if (key === '=') {
      if (operator === null || stored === null) return;
      setDisplay(format(calculate(stored, parseFloat(display), operator)));
      setStored(null);
      setOperator(null);
      setFresh(true);
    } else {
      const value = parseFloat(display);
      const result = operator !== null && stored !== null && !fresh ? calculate(stored, value, operator) : value;
      setStored(result);
      setDisplay(format(result));
      setOperator(key);
      setFresh(true);
    }
  }

  function clear() {
    setDisplay('0');
    setStored(null);
    setOperator(null);
    setFresh(true);
  }

  return (
    <div className="calculator">
      <output>{display}</output>
      <button type="button" className="clear" onClick={clear}>C</button>
      {KEYS.map((key) => (
        <button key={key} type="button" className={/[0-9.]/.test(key) ? '' : 'op'} onClick={() => press(key)}>
          {key}
        </button>
      ))}
    </div>
  );
}'''
    css = fill('''.calculator { display: grid; grid-template-columns: repeat(4, 4rem); gap: 0.5rem; padding: 1rem; width: max-content; border-radius: 18px; background: #18181b; font-family: system-ui, sans-serif; }
.calculator output { grid-column: 1 / -1; padding: 0.5rem; color: #fff; font-size: 2.2rem; text-align: right; overflow: hidden; }
.calculator button { height: 4rem; border: 0; border-radius: 50%; background: #3f3f46; color: #fff; font-size: 1.3rem; cursor: pointer; }
.calculator .op { background: «accent»; }
.calculator .clear { grid-column: 1 / -1; border-radius: 999px; background: #a1a1aa; color: #18181b; }''', accent=rng.choice(ACCENTS))
    thing = rng.choice(['calculator', 'simple calculator', 'calculator app', 'basic calculator with + − × ÷'])
    how = ('It never uses `eval`: the display, the stored number and the operator are state, and `calculate` does the four operations. '
           'Pressing an operator twice in a row chains the sum (2 + 3 + shows 5), and dividing by zero shows Error.')
    return {'file': 'Calculator', 'label': 'calculator', 'thing': thing, 'code': code, 'css': css, 'usage': '<Calculator />', 'how': how}


def tictactoe(rng, opts):
    code = '''const LINES = [
  [0, 1, 2], [3, 4, 5], [6, 7, 8],
  [0, 3, 6], [1, 4, 7], [2, 5, 8],
  [0, 4, 8], [2, 4, 6],
];

⟦type Cell = 'X' | 'O' | null;

⟧function winner(board⟦: Cell[]⟧) {
  for (const [a, b, c] of LINES) {
    if (board[a] && board[a] === board[b] && board[a] === board[c]) return board[a];
  }
  return null;
}

export default function TicTacToe() {
  const [board, setBoard] = useState⟦<Cell[]>⟧(Array(9).fill(null));
  const [xNext, setXNext] = useState(true);
  const won = winner(board);
  const full = board.every(Boolean);

  function play(i⟦: number⟧) {
    if (board[i] || won) return;
    const next = board.slice();
    next[i] = xNext ? 'X' : 'O';
    setBoard(next);
    setXNext(!xNext);
  }

  const status = won ? `${won} wins!` : full ? "It's a draw." : `${xNext ? 'X' : 'O'} to play`;

  return (
    <div className="game">
      <p className="status">{status}</p>
      <div className="board">
        {board.map((cell, i) => (
          <button key={i} type="button" onClick={() => play(i)} aria-label={`Square ${i + 1}`}>
            {cell}
          </button>
        ))}
      </div>
      <button
        type="button"
        className="reset"
        onClick={() => {
          setBoard(Array(9).fill(null));
          setXNext(true);
        }}
      >
        New game
      </button>
    </div>
  );
}'''
    css = '''.game { display: grid; justify-items: center; gap: 1rem; font-family: system-ui, sans-serif; }
.board { display: grid; grid-template-columns: repeat(3, 5rem); gap: 0.4rem; }
.board button { height: 5rem; border: 0; border-radius: 12px; background: #e4e4e7; font-size: 2rem; font-weight: 700; cursor: pointer; }
.status { font-size: 1.2rem; font-weight: 600; }
.reset { padding: 0.5rem 1rem; border: 0; border-radius: 8px; background: #18181b; color: #fff; cursor: pointer; }'''
    thing = rng.choice(['tic-tac-toe game', 'tic tac toe', 'noughts and crosses game'])
    how = 'The board is an array of 9 cells in state. Each move copies it (`slice`) before changing a cell, the winner is worked out from the board on every render, and a full board with no winner is a draw.'
    return {'file': 'TicTacToe', 'label': 'tic-tac-toe game', 'thing': thing, 'code': code, 'css': css, 'usage': '<TicTacToe />', 'how': how}


QUIZ = [('What is the capital of France?', ['Berlin', 'Paris', 'Madrid', 'Rome'], 1), ('Which planet is the largest?', ['Mars', 'Earth', 'Jupiter', 'Venus'], 2),
        ('What is 7 × 8?', ['54', '56', '64', '48'], 1), ('How many continents are there?', ['5', '6', '7', '8'], 2),
        ('What gas do plants take in?', ['Oxygen', 'Carbon dioxide', 'Nitrogen', 'Helium'], 1), ('Which ocean is the largest?', ['Atlantic', 'Indian', 'Arctic', 'Pacific'], 3),
        ('What is H2O?', ['Salt', 'Water', 'Hydrogen', 'Air'], 1), ('How many sides does a hexagon have?', ['5', '6', '7', '8'], 1),
        ('Which is a mammal?', ['Shark', 'Dolphin', 'Trout', 'Octopus'], 1), ('What is the boiling point of water at sea level?', ['90°C', '100°C', '110°C', '120°C'], 1)]


def quiz(rng, opts):
    picked = rng.sample(QUIZ, rng.choice([3, 4, 5]))
    questions = [{'question': q, 'options': o, 'answer': a} for q, o, a in picked]
    code = const('QUESTIONS', questions) + '''

export default function Quiz() {
  const [current, setCurrent] = useState(0);
  const [score, setScore] = useState(0);
  const [picked, setPicked] = useState⟦<number | null>⟧(null);
  const finished = current === QUESTIONS.length;

  function choose(index⟦: number⟧) {
    if (picked !== null) return;
    setPicked(index);
    if (index === QUESTIONS[current].answer) setScore(score + 1);
  }

  function next() {
    setPicked(null);
    setCurrent(current + 1);
  }

  function restart() {
    setCurrent(0);
    setScore(0);
    setPicked(null);
  }

  if (finished) {
    return (
      <div className="quiz">
        <h2>You scored {score} out of {QUESTIONS.length}</h2>
        <button type="button" onClick={restart}>Play again</button>
      </div>
    );
  }

  const q = QUESTIONS[current];
  return (
    <div className="quiz">
      <p className="progress">Question {current + 1} of {QUESTIONS.length}</p>
      <h2>{q.question}</h2>
      <div className="options">
        {q.options.map((option, i) => (
          <button
            key={option}
            type="button"
            onClick={() => choose(i)}
            className={picked === null ? '' : i === q.answer ? 'right' : i === picked ? 'wrong' : ''}
          >
            {option}
          </button>
        ))}
      </div>
      {picked !== null && (
        <button type="button" className="next" onClick={next}>
          {current + 1 === QUESTIONS.length ? 'See score' : 'Next'}
        </button>
      )}
    </div>
  );
}'''
    css = '''.quiz { max-width: 480px; font-family: system-ui, sans-serif; }
.options { display: grid; gap: 0.5rem; }
.options button { padding: 0.75rem; border: 1px solid #d4d4d8; border-radius: 10px; background: #fff; text-align: left; cursor: pointer; }
.options .right { border-color: #16a34a; background: #dcfce7; }
.options .wrong { border-color: #dc2626; background: #fee2e2; }
.next, .quiz > button { margin-top: 1rem; padding: 0.6rem 1.2rem; border: 0; border-radius: 8px; background: #18181b; color: #fff; cursor: pointer; }
.progress { color: #71717a; }'''
    thing = rng.choice(['quiz app', 'multiple choice quiz', 'trivia quiz with a score'])
    how = 'The question number, the score and the picked answer are state. After a pick the right answer turns green (and a wrong pick red), then Next moves on; past the last question it shows the score.'
    return {'file': 'Quiz', 'label': 'quiz', 'thing': thing, 'code': code, 'css': css, 'usage': '<Quiz />', 'how': how}


def sortable_table(rng, opts):
    rows = rng.choice([
        ([{'id': 1, 'name': 'Ana', 'age': 34, 'city': 'Lisbon'}, {'id': 2, 'name': 'Ben', 'age': 28, 'city': 'Austin'}, {'id': 3, 'name': 'Chloe', 'age': 41, 'city': 'Lyon'},
          {'id': 4, 'name': 'David', 'age': 23, 'city': 'Seoul'}], [('name', 'Name'), ('age', 'Age'), ('city', 'City')]),
        ([{'id': 1, 'product': 'Lamp', 'price': 39, 'stock': 12}, {'id': 2, 'product': 'Chair', 'price': 189, 'stock': 3}, {'id': 3, 'product': 'Desk', 'price': 449, 'stock': 5},
          {'id': 4, 'product': 'Mat', 'price': 25, 'stock': 40}], [('product', 'Product'), ('price', 'Price'), ('stock', 'In stock')]),
        ([{'id': 1, 'team': 'Falcons', 'won': 9, 'lost': 3}, {'id': 2, 'team': 'Otters', 'won': 7, 'lost': 5}, {'id': 3, 'team': 'Wolves', 'won': 11, 'lost': 1},
          {'id': 4, 'team': 'Comets', 'won': 4, 'lost': 8}], [('team', 'Team'), ('won', 'Won'), ('lost', 'Lost')]),
    ])
    data, columns = rows
    first = columns[0][0]
    code = const('ROWS', data) + '\n' + const('COLUMNS', [{'key': k, 'label': l} for k, l in columns]) + fill('''

⟦type Row = (typeof ROWS)[number];
type Key = keyof Row;

⟧export default function SortableTable() {
  const [sortKey, setSortKey] = useState⟦<Key>⟧('«first»');
  const [ascending, setAscending] = useState(true);

  const sorted = useMemo(() => {
    return [...ROWS].sort((a, b) => {
      const x = a[sortKey];
      const y = b[sortKey];
      const order = typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y));
      return ascending ? order : -order;
    });
  }, [sortKey, ascending]);

  function sortBy(key⟦: Key⟧) {
    if (key === sortKey) setAscending(!ascending);
    else {
      setSortKey(key);
      setAscending(true);
    }
  }

  return (
    <table className="table">
      <thead>
        <tr>
          {COLUMNS.map((column) => (
            <th key={column.key} aria-sort={column.key === sortKey ? (ascending ? 'ascending' : 'descending') : 'none'}>
              <button type="button" onClick={() => sortBy(column.key⟦ as Key⟧)}>
                {column.label} {column.key === sortKey ? (ascending ? '▲' : '▼') : ''}
              </button>
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {sorted.map((row) => (
          <tr key={row.id}>
            {COLUMNS.map((column) => (
              <td key={column.key}>{row[column.key⟦ as Key⟧]}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}''', first=first)
    css = '''.table { border-collapse: collapse; min-width: 360px; font-family: system-ui, sans-serif; }
.table th, .table td { padding: 0.6rem 0.9rem; border-bottom: 1px solid #e4e4e7; text-align: left; }
.table th button { border: 0; background: none; font: inherit; font-weight: 700; cursor: pointer; }
.table tbody tr:hover { background: #f4f4f5; }'''
    thing = rng.choice(['sortable table', 'table you can sort by clicking the headers', 'data table with sorting'])
    how = ('The sort column and direction are state. `useMemo` sorts a copy of the rows (`[...ROWS]`, never the original) only when those change. '
           'Clicking the same header again flips the direction, and numbers sort as numbers, not as text.')
    return {'file': 'SortableTable', 'label': 'sortable table', 'thing': thing, 'code': code, 'css': css, 'usage': '<SortableTable />', 'how': how}


def weather_card(rng, opts):
    city, temp, sky = rng.choice([('Lisbon', 22, '☀️ Sunny'), ('Oslo', 4, '🌧️ Rain'), ('Tokyo', 17, '⛅ Cloudy'), ('Denver', -2, '❄️ Snow'), ('Cairo', 31, '☀️ Clear')])
    days = [{'day': d, 'high': temp + rng.randint(-3, 4), 'icon': rng.choice(['☀️', '⛅', '🌧️', '☁️'])} for d in ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']]
    code = const('FORECAST', days) + fill('''

const toF = (c⟦: number⟧) => Math.round((c * 9) / 5 + 32);

export default function WeatherCard() {
  const [celsius, setCelsius] = useState(true);
  const show = (c⟦: number⟧) => `${celsius ? c : toF(c)}°${celsius ? 'C' : 'F'}`;

  return (
    <div className="weather">
      <header>
        <h2>«city»</h2>
        <button type="button" onClick={() => setCelsius(!celsius)}>
          Show °{celsius ? 'F' : 'C'}
        </button>
      </header>
      <p className="now">{show(«temp»)}</p>
      <p>«sky»</p>
      <ul>
        {FORECAST.map((day) => (
          <li key={day.day}>
            <span>{day.day}</span>
            <span>{day.icon}</span>
            <b>{show(day.high)}</b>
          </li>
        ))}
      </ul>
    </div>
  );
}''', city=city, temp=temp, sky=sky)
    css = fill('''.weather { width: 300px; padding: 1.25rem; border-radius: 20px; background: linear-gradient(160deg, «a», «b»); color: #fff; font-family: system-ui, sans-serif; }
.weather header { display: flex; justify-content: space-between; align-items: center; }
.weather header button { border: 1px solid rgba(255, 255, 255, 0.6); border-radius: 999px; background: none; color: inherit; padding: 0.3rem 0.7rem; cursor: pointer; }
.now { margin: 0.5rem 0 0; font-size: 3rem; font-weight: 700; }
.weather ul { display: flex; justify-content: space-between; padding: 0; list-style: none; }
.weather li { display: grid; justify-items: center; gap: 0.2rem; font-size: 0.9rem; }''', a=rng.choice(['#38bdf8', '#6366f1', '#0ea5e9']), b=rng.choice(['#1e3a8a', '#312e81', '#0f172a']))
    thing = rng.choice(['weather card', f'weather widget for {city}', 'weather card with a °C/°F switch'])
    how = 'Temperatures are stored in Celsius; the unit switch is the only state and `show` converts when °F is picked. To use live weather, fetch it in a `useEffect` and keep it in state.'
    return {'file': 'WeatherCard', 'label': 'weather card', 'thing': thing, 'code': code, 'css': css, 'usage': '<WeatherCard />', 'how': how}


def file_preview(rng, opts):
    code = '''export default function ImageUpload() {
  const [file, setFile] = useState⟦<File | null>⟧(null);
  const [preview, setPreview] = useState('');

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  return (
    <div className="upload">
      <label className="drop">
        <input type="file" accept="image/*" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        {file ? 'Choose another image' : 'Choose an image'}
      </label>
      {file && (
        <figure>
          <img src={preview} alt={file.name} />
          <figcaption>
            {file.name} · {(file.size / 1024).toFixed(1)} KB
          </figcaption>
        </figure>
      )}
    </div>
  );
}'''
    css = '''.upload { max-width: 360px; font-family: system-ui, sans-serif; }
.drop { display: block; padding: 1.5rem; border: 2px dashed #a1a1aa; border-radius: 14px; text-align: center; cursor: pointer; }
.drop input { display: none; }
.upload img { width: 100%; border-radius: 12px; margin-top: 1rem; }
figcaption { color: #71717a; font-size: 0.9rem; }'''
    thing = rng.choice(['image upload with a preview', 'file input that previews the picked image', 'image uploader preview'])
    how = 'The picked file is state. An effect turns it into a temporary URL for the `<img>` and revokes that URL in its cleanup, so old previews do not leak memory. Nothing is uploaded until you send the file to a server.'
    return {'file': 'ImageUpload', 'label': 'image upload preview', 'thing': thing, 'code': code, 'css': css, 'usage': '<ImageUpload />', 'how': how}


def load_more(rng, opts):
    noun, page = rng.choice([('photos', 6), ('articles', 5), ('products', 8), ('comments', 5)]), rng.choice([4, 6])
    code = fill('''const ITEMS = Array.from({ length: «total» }, (_, i) => ({ id: i + 1, title: `«single» ${i + 1}` }));
const PAGE = «page»;

export default function LoadMore() {
  const [count, setCount] = useState(PAGE);
  const shown = ITEMS.slice(0, count);

  return (
    <div className="load-more">
      <ul>
        {shown.map((item) => (
          <li key={item.id}>{item.title}</li>
        ))}
      </ul>
      {count < ITEMS.length ? (
        <button type="button" onClick={() => setCount(count + PAGE)}>
          Load more ({ITEMS.length - count} left)
        </button>
      ) : (
        <p>That is everything.</p>
      )}
    </div>
  );
}''', total=page * rng.choice([3, 4, 5]), single=noun[0][:-1].capitalize(), page=page)
    css = '''.load-more { max-width: 420px; font-family: system-ui, sans-serif; }
.load-more ul { list-style: none; padding: 0; }
.load-more li { padding: 0.75rem; margin-bottom: 0.5rem; border-radius: 10px; background: #f4f4f5; }
.load-more button { width: 100%; padding: 0.7rem; border: 0; border-radius: 10px; background: #18181b; color: #fff; cursor: pointer; }'''
    thing = rng.choice([f'load more button for a list of {noun[0]}', f'list of {noun[0]} that shows more on click', 'load more pagination'])
    how = f'Only how many items to show is state; each click adds {page} more, and the button disappears once everything is visible. For a real API, fetch the next page in the click handler and append it.'
    return {'file': 'LoadMore', 'label': 'load more list', 'thing': thing, 'code': code, 'css': css, 'usage': '<LoadMore />', 'how': how}


def steps_form(rng, opts):
    code = '''const STEPS = ['Account', 'Profile', 'Confirm'];

export default function StepForm() {
  const [step, setStep] = useState(0);
  const [data, setData] = useState({ email: '', password: '', name: '', city: '' });
  const [sent, setSent] = useState(false);

  const set = (field⟦: keyof typeof data⟧) => (event⟦: ChangeEvent<HTMLInputElement>⟧) => setData({ ...data, [field]: event.target.value });
  const ready = step === 0 ? data.email.includes('@') && data.password.length >= 8 : step === 1 ? data.name.trim() !== '' : true;

  if (sent) return <p className="done">All set, {data.name}! Welcome aboard.</p>;

  return (
    <form
      className="steps"
      onSubmit={(event) => {
        event.preventDefault();
        if (step < STEPS.length - 1) setStep(step + 1);
        else setSent(true);
      }}
    >
      <ol className="progress">
        {STEPS.map((name, i) => (
          <li key={name} className={i <= step ? 'active' : ''}>
            {name}
          </li>
        ))}
      </ol>
      {step === 0 && (
        <>
          <input type="email" placeholder="Email" value={data.email} onChange={set('email')} />
          <input type="password" placeholder="Password (8+ characters)" value={data.password} onChange={set('password')} />
        </>
      )}
      {step === 1 && (
        <>
          <input placeholder="Full name" value={data.name} onChange={set('name')} />
          <input placeholder="City" value={data.city} onChange={set('city')} />
        </>
      )}
      {step === 2 && (
        <p>
          {data.name} · {data.email} {data.city && `· ${data.city}`}
        </p>
      )}
      <div className="buttons">
        {step > 0 && (
          <button type="button" onClick={() => setStep(step - 1)}>
            Back
          </button>
        )}
        <button type="submit" disabled={!ready}>
          {step === STEPS.length - 1 ? 'Finish' : 'Next'}
        </button>
      </div>
    </form>
  );
}'''
    css = '''.steps { display: grid; gap: 0.75rem; max-width: 380px; font-family: system-ui, sans-serif; }
.progress { display: flex; gap: 0.5rem; padding: 0; list-style: none; counter-reset: step; }
.progress li { flex: 1; padding-top: 0.5rem; border-top: 4px solid #e4e4e7; color: #a1a1aa; font-size: 0.85rem; }
.progress li.active { border-color: #4f46e5; color: #18181b; }
.steps input { padding: 0.6rem 0.75rem; border: 1px solid #d4d4d8; border-radius: 8px; }
.buttons { display: flex; justify-content: space-between; }
.buttons button { padding: 0.6rem 1.1rem; border: 0; border-radius: 8px; background: #4f46e5; color: #fff; cursor: pointer; }
.buttons button:disabled { opacity: 0.4; }'''
    thing = rng.choice(['multi-step form', 'step by step signup form with a progress bar', 'wizard form with next and back buttons'])
    how = 'The step number and one object with every field are state, so going Back keeps what was typed. Next stays disabled until the current step is filled in, and the bar marks the steps done so far.'
    return {'file': 'StepForm', 'label': 'multi-step form', 'thing': thing, 'code': code, 'css': css, 'usage': '<StepForm />', 'how': how}


# ---- animated effects, React Bits style but written here

SAMPLE_LINES = ['Build something people love', 'Ship faster than ever', 'Design that feels alive', 'Hello, world', 'Welcome to the future',
                'Make every pixel count', 'Ideas into products', 'Simple tools for busy people']


def effect(rng, opts):
    kind = opts.get('effect') or rng.choice(list(EFFECTS))
    return EFFECTS[kind](rng)


def blur_text(rng):
    tag, ref_type = rng.choice([('h1', 'HTMLHeadingElement'), ('h2', 'HTMLHeadingElement'), ('p', 'HTMLParagraphElement')])
    line = rng.choice(SAMPLE_LINES)
    code = fill('''export default function BlurText({ text, delay = «delay» }⟦: { text: string; delay?: number }⟧) {
  const ref = useRef⟦<«ref_type»>⟧(null);
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setVisible(true);
          observer.disconnect();
        }
      },
      { threshold: 0.2 },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  return (
    <«tag» ref={ref} className={visible ? 'blur-text visible' : 'blur-text'}>
      {text.split(' ').map((word, i) => (
        <span key={i} style={{ transitionDelay: `${i * delay}ms` }}>
          {word}&nbsp;
        </span>
      ))}
    </«tag»>
  );
}''', delay=rng.choice([80, 120, 150]), ref_type=ref_type, tag=tag)
    css = '''.blur-text span { display: inline-block; filter: blur(10px); opacity: 0; transform: translateY(-0.3em); transition: filter 0.7s, opacity 0.7s, transform 0.7s; }
.blur-text.visible span { filter: blur(0); opacity: 1; transform: none; }'''
    return {'file': 'BlurText', 'label': 'blur text animation', 'thing': rng.choice(['blur text animation', 'text that blurs in word by word', 'BlurText component']),
            'code': code, 'css': css, 'usage': f'<BlurText text="{line}" />',
            'how': 'Each word is its own span with a slightly longer `transitionDelay`. An IntersectionObserver adds the `visible` class the first time the text scrolls into view, and the CSS transition un-blurs the words one after another.'}


def shiny_text(rng):
    line = rng.choice(SAMPLE_LINES)
    code = '''export default function ShinyText({ text, speed = 3 }⟦: { text: string; speed?: number }⟧) {
  return (
    <span className="shiny-text" style={{ animationDuration: `${speed}s` }}>
      {text}
    </span>
  );
}'''
    base = rng.choice(['#a1a1aa', '#94a3b8', '#9ca3af'])
    css = f'''.shiny-text {{
  background: linear-gradient(110deg, {base} 40%, #ffffff 50%, {base} 60%);
  background-size: 200% 100%;
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
  animation: shine linear infinite;
}}
@keyframes shine {{ from {{ background-position: 100% 0; }} to {{ background-position: -100% 0; }} }}'''
    return {'file': 'ShinyText', 'label': 'shiny text effect', 'thing': rng.choice(['shiny text effect', 'text with a moving shine', 'ShinyText component']),
            'code': code, 'css': css, 'usage': f'<ShinyText text="{line}" speed={{3}} />',
            'how': 'A light stripe in a wide gradient is clipped to the letters (`background-clip: text`) and slides across with a CSS animation; the `speed` prop sets its duration.'}


def gradient_text(rng):
    colors = rng.choice([['#40ffaa', '#4079ff', '#40ffaa'], ['#ff7e5f', '#feb47b', '#ff7e5f'], ['#a855f7', '#ec4899', '#a855f7'], ['#22d3ee', '#818cf8', '#22d3ee']])
    line = rng.choice(SAMPLE_LINES)
    code = fill('''export default function GradientText({ children, colors = «colors», speed = 6 }⟦: { children: ReactNode; colors?: string[]; speed?: number }⟧) {
  return (
    <span
      className="gradient-text"
      style={{ backgroundImage: `linear-gradient(90deg, ${colors.join(', ')})`, animationDuration: `${speed}s` }}
    >
      {children}
    </span>
  );
}''', colors=js(colors))
    css = '''.gradient-text {
  background-size: 300% 100%;
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
  animation: gradient-move ease-in-out infinite alternate;
}
@keyframes gradient-move { from { background-position: 0% 50%; } to { background-position: 100% 50%; } }'''
    return {'file': 'GradientText', 'label': 'animated gradient text', 'thing': rng.choice(['animated gradient text', 'gradient text component', 'text with a moving gradient']),
            'code': code, 'css': css, 'usage': f'<GradientText>{line}</GradientText>',
            'how': 'The colors become a gradient three times wider than the text, clipped to the letters, and a CSS animation slides it back and forth.'}


def count_up(rng):
    end, suffix = rng.choice([(12000, '+'), (98, '%'), (2500, ''), (1000000, '+'), (365, ' days'), (40, 'k')])
    code = '''export default function CountUp({ end, duration = 2000, suffix = '' }⟦: { end: number; duration?: number; suffix?: string }⟧) {
  const ref = useRef⟦<HTMLSpanElement>⟧(null);
  const [value, setValue] = useState(0);

  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    let frame = 0;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      const start = performance.now();
      const tick = (now⟦: number⟧) => {
        const progress = Math.min(1, (now - start) / duration);
        setValue(Math.round(end * (1 - Math.pow(1 - progress, 3))));
        if (progress < 1) frame = requestAnimationFrame(tick);
      };
      frame = requestAnimationFrame(tick);
    });
    observer.observe(node);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [end, duration]);

  return (
    <span ref={ref} className="count-up">
      {value.toLocaleString()}
      {suffix}
    </span>
  );
}'''
    css = '.count-up { font-size: 3rem; font-weight: 800; font-variant-numeric: tabular-nums; }'
    return {'file': 'CountUp', 'label': 'count up animation', 'thing': rng.choice(['count up animation', 'number that counts up when it scrolls into view', 'animated counter for stats']),
            'code': code, 'css': css, 'usage': f'<CountUp end={{{end}}} suffix="{suffix}" />',
            'how': 'Nothing moves until the number scrolls into view. Then `requestAnimationFrame` steps it from 0 to `end` with an ease-out curve; the cleanup cancels the frame and the observer.'}


def spotlight_card(rng):
    color = rng.choice(['rgba(124, 92, 255, 0.25)', 'rgba(34, 211, 238, 0.25)', 'rgba(255, 255, 255, 0.15)', 'rgba(236, 72, 153, 0.25)'])
    code = fill('''export default function SpotlightCard({ children, color = '«color»' }⟦: { children: ReactNode; color?: string }⟧) {
  return (
    <div
      className="spotlight-card"
      style={{ '--spot': color }⟦ as CSSProperties⟧}
      onMouseMove={(event) => {
        const rect = event.currentTarget.getBoundingClientRect();
        event.currentTarget.style.setProperty('--x', `${event.clientX - rect.left}px`);
        event.currentTarget.style.setProperty('--y', `${event.clientY - rect.top}px`);
      }}
    >
      {children}
    </div>
  );
}''', color=color)
    css = '''.spotlight-card { position: relative; overflow: hidden; padding: 1.5rem; border: 1px solid #27272a; border-radius: 18px; background: #0a0a0a; color: #fafafa; }
.spotlight-card::before {
  content: '';
  position: absolute;
  inset: 0;
  background: radial-gradient(320px circle at var(--x, 50%) var(--y, 50%), var(--spot), transparent 60%);
  opacity: 0;
  transition: opacity 0.3s;
  pointer-events: none;
}
.spotlight-card:hover::before { opacity: 1; }'''
    return {'file': 'SpotlightCard', 'label': 'spotlight card', 'thing': rng.choice(['spotlight card that follows the mouse', 'card with a mouse spotlight effect', 'SpotlightCard component']),
            'code': code, 'css': css, 'usage': '<SpotlightCard><h3>Fast</h3><p>Loads in under a second.</p></SpotlightCard>',
            'how': 'The mouse position inside the card is written to the CSS variables `--x` and `--y`, and a radial gradient in `::before` is drawn there. Writing CSS variables skips React re-renders, so it stays smooth.'}


def tilt_card(rng):
    angle = rng.choice([8, 10, 12, 15])
    code = fill('''export default function TiltCard({ children, max = «angle» }⟦: { children: ReactNode; max?: number }⟧) {
  const [transform, setTransform] = useState('');

  return (
    <div
      className="tilt-card"
      style={{ transform }}
      onMouseMove={(event) => {
        const rect = event.currentTarget.getBoundingClientRect();
        const x = (event.clientX - rect.left) / rect.width - 0.5;
        const y = (event.clientY - rect.top) / rect.height - 0.5;
        setTransform(`perspective(700px) rotateX(${(-y * max).toFixed(1)}deg) rotateY(${(x * max).toFixed(1)}deg) scale(1.02)`);
      }}
      onMouseLeave={() => setTransform('')}
    >
      {children}
    </div>
  );
}''', angle=angle)
    css = '''.tilt-card { padding: 1.5rem; border-radius: 18px; background: linear-gradient(135deg, #1e1b4b, #312e81); color: #fff; transition: transform 0.15s ease-out; will-change: transform; }'''
    return {'file': 'TiltCard', 'label': '3D tilt card', 'thing': rng.choice(['3D tilt card', 'card that tilts toward the mouse', 'tilt on hover card']),
            'code': code, 'css': css, 'usage': '<TiltCard><h3>Pro plan</h3><p>$19/mo</p></TiltCard>',
            'how': f'The mouse position becomes a rotation of up to {angle} degrees on each axis, stored as a transform string in state; leaving the card resets it, and the CSS transition smooths both.'}


def magnet_button(rng):
    strength = rng.choice([0.3, 0.4, 0.5])
    code = fill('''export default function MagnetButton({ children, strength = «strength» }⟦: { children: ReactNode; strength?: number }⟧) {
  const [offset, setOffset] = useState({ x: 0, y: 0 });

  return (
    <button
      type="button"
      className="magnet"
      style={{ transform: `translate(${offset.x}px, ${offset.y}px)` }}
      onMouseMove={(event) => {
        const rect = event.currentTarget.getBoundingClientRect();
        setOffset({
          x: (event.clientX - rect.left - rect.width / 2) * strength,
          y: (event.clientY - rect.top - rect.height / 2) * strength,
        });
      }}
      onMouseLeave={() => setOffset({ x: 0, y: 0 })}
    >
      {children}
    </button>
  );
}''', strength=strength)
    css = fill('''.magnet { padding: 0.9rem 1.6rem; border: 0; border-radius: 999px; background: «accent»; color: #fff; font-weight: 600; cursor: pointer; transition: transform 0.2s ease-out; }''', accent=rng.choice(ACCENTS))
    return {'file': 'MagnetButton', 'label': 'magnetic button', 'thing': rng.choice(['magnetic button that follows the cursor', 'magnet button effect', 'button that pulls toward the mouse']),
            'code': code, 'css': css, 'usage': '<MagnetButton>Get started</MagnetButton>',
            'how': f'While the mouse is over it, the button moves {int(strength * 100)}% of the way toward the cursor; leaving puts it back, and the transition makes the pull feel springy.'}


def decrypted_text(rng):
    line = rng.choice(SAMPLE_LINES)
    code = '''const CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%&';

export default function DecryptedText({ text, speed = 40 }⟦: { text: string; speed?: number }⟧) {
  const [shown, setShown] = useState(text);

  useEffect(() => {
    let revealed = 0;
    const id = setInterval(() => {
      revealed += 1 / 3;
      setShown(
        text
          .split('')
          .map((ch, i) => (i < revealed || ch === ' ' ? ch : CHARS[Math.floor(Math.random() * CHARS.length)]))
          .join(''),
      );
      if (revealed >= text.length) clearInterval(id);
    }, speed);
    return () => clearInterval(id);
  }, [text, speed]);

  return (
    <span className="decrypted" aria-label={text}>
      {shown}
    </span>
  );
}'''
    css = '.decrypted { font-family: ui-monospace, monospace; letter-spacing: 0.05em; }'
    return {'file': 'DecryptedText', 'label': 'decrypted text effect', 'thing': rng.choice(['decrypted text effect', 'text that decodes from random letters', 'hacker text scramble effect']),
            'code': code, 'css': css, 'usage': f'<DecryptedText text="{line}" />',
            'how': 'Every tick shows the real letters up to `revealed` and random characters after it; three ticks reveal one letter. `aria-label` gives screen readers the real text instead of the scramble.'}


def typewriter(rng):
    words = rng.choice([['developers', 'designers', 'founders'], ['faster', 'simpler', 'together'], ['React', 'TypeScript', 'CSS'], ['ideas', 'apps', 'stories']])
    code = '''export default function Typewriter({ words, speed = 80, pause = 1500 }⟦: { words: string[]; speed?: number; pause?: number }⟧) {
  const [index, setIndex] = useState(0);
  const [length, setLength] = useState(0);
  const [deleting, setDeleting] = useState(false);
  const word = words[index % words.length];

  useEffect(() => {
    const done = !deleting && length === word.length;
    const id = setTimeout(
      () => {
        if (done) setDeleting(true);
        else if (deleting && length === 0) {
          setDeleting(false);
          setIndex((i) => i + 1);
        } else setLength((n) => n + (deleting ? -1 : 1));
      },
      done ? pause : deleting ? speed / 2 : speed,
    );
    return () => clearTimeout(id);
  }, [word, length, deleting, speed, pause]);

  return (
    <span className="typewriter">
      {word.slice(0, length)}
      <span className="caret" aria-hidden="true">|</span>
    </span>
  );
}'''
    css = '''.caret { margin-left: 2px; animation: blink 1s step-end infinite; }
@keyframes blink { 50% { opacity: 0; } }'''
    return {'file': 'Typewriter', 'label': 'typewriter effect', 'thing': rng.choice(['typewriter effect', 'typing animation that cycles through words', 'text type effect']),
            'code': code, 'css': css, 'usage': f'<h1>Built for <Typewriter words={{{js(words)}}} /></h1>',
            'how': 'One timeout at a time types or deletes a single letter; after a full word it waits `pause` ms, deletes it, then moves to the next word. Each effect run clears its own timeout.'}


def rotating_text(rng):
    words = rng.choice([['fast', 'simple', 'secure'], ['design', 'build', 'launch'], ['teams', 'creators', 'startups'], ['plan', 'track', 'ship']])
    code = '''export default function RotatingText({ words, interval = 2200 }⟦: { words: string[]; interval?: number }⟧) {
  const [index, setIndex] = useState(0);

  useEffect(() => {
    const id = setInterval(() => setIndex((i) => (i + 1) % words.length), interval);
    return () => clearInterval(id);
  }, [words.length, interval]);

  return (
    <span className="rotating-text">
      <span key={index} className="word">
        {words[index]}
      </span>
    </span>
  );
}'''
    css = '''.rotating-text { display: inline-block; overflow: hidden; vertical-align: bottom; }
.rotating-text .word { display: inline-block; animation: rise 0.45s ease-out; }
@keyframes rise { from { transform: translateY(100%); opacity: 0; } }'''
    return {'file': 'RotatingText', 'label': 'rotating text', 'thing': rng.choice(['rotating text that swaps words', 'rotating words animation', 'word rotator for a hero headline']),
            'code': code, 'css': css, 'usage': f'<h1>Make it <RotatingText words={{{js(words)}}} /></h1>',
            'how': 'An interval moves to the next word. Giving the word span `key={index}` makes React mount a new span each time, so the CSS entrance animation plays again.'}


def particles(rng):
    lines = rng.random() < 0.5
    color = rng.choice(['#a78bfa', '#38bdf8', '#f472b6', '#ffffff'])
    links = '''
      for (let i = 0; i < dots.length; i++) {
        for (let j = i + 1; j < dots.length; j++) {
          const dx = dots[i].x - dots[j].x;
          const dy = dots[i].y - dots[j].y;
          const dist = Math.hypot(dx, dy);
          if (dist < 120) {
            ctx.globalAlpha = 1 - dist / 120;
            ctx.beginPath();
            ctx.moveTo(dots[i].x, dots[i].y);
            ctx.lineTo(dots[j].x, dots[j].y);
            ctx.stroke();
          }
        }
      }
      ctx.globalAlpha = 1;''' if lines else ''
    code = fill('''export default function Particles({ count = «count», color = '«color»' }⟦: { count?: number; color?: string }⟧) {
  const ref = useRef⟦<HTMLCanvasElement>⟧(null);

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    let frame = 0;
    const resize = () => {
      canvas.width = canvas.offsetWidth;
      canvas.height = canvas.offsetHeight;
    };
    resize();
    window.addEventListener('resize', resize);
    const dots = Array.from({ length: count }, () => ({
      x: Math.random() * canvas.width,
      y: Math.random() * canvas.height,
      vx: (Math.random() - 0.5) * 0.6,
      vy: (Math.random() - 0.5) * 0.6,
      r: Math.random() * 2 + 1,
    }));

    const draw = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = color;
      ctx.strokeStyle = color;
      for (const d of dots) {
        d.x = (d.x + d.vx + canvas.width) % canvas.width;
        d.y = (d.y + d.vy + canvas.height) % canvas.height;
        ctx.beginPath();
        ctx.arc(d.x, d.y, d.r, 0, Math.PI * 2);
        ctx.fill();
      }«links»
      frame = requestAnimationFrame(draw);
    };
    draw();

    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener('resize', resize);
    };
  }, [count, color]);

  return <canvas ref={ref} className="particles" aria-hidden="true" />;
}''', count=rng.choice([40, 60, 80]), color=color, links=links)
    css = '.particles { position: fixed; inset: 0; width: 100%; height: 100%; z-index: -1; pointer-events: none; }'
    thing = rng.choice(['constellation background with lines between dots', 'connected dots background']) if lines else rng.choice(['particles background', 'animated particle background on a canvas', 'floating dots background'])
    return {'file': 'Particles', 'label': 'particles background', 'thing': thing, 'code': code, 'css': css, 'usage': '<Particles />',
            'how': 'The canvas is drawn in a `requestAnimationFrame` loop started in `useEffect`; the dots wrap around the edges' + (' and nearby dots are joined by fading lines' if lines else '') +
                   '. The cleanup stops the loop and the resize listener, so nothing keeps running after the component is gone.'}


def logo_marquee(rng):
    logos = rng.sample(LOGOS, 6)
    code = const('LOGOS', logos) + fill('''

export default function LogoMarquee({ speed = «speed» }⟦: { speed?: number }⟧) {
  return (
    <div className="marquee" aria-label="Our customers">
      <div className="track" style={{ animationDuration: `${speed}s` }}>
        {[...LOGOS, ...LOGOS].map((logo, i) => (
          <span key={i} aria-hidden={i >= LOGOS.length}>
            {logo}
          </span>
        ))}
      </div>
    </div>
  );
}''', speed=rng.choice([20, 25, 30]))
    css = '''.marquee { overflow: hidden; mask-image: linear-gradient(90deg, transparent, #000 10%, #000 90%, transparent); }
.track { display: flex; gap: 3rem; width: max-content; animation: scroll linear infinite; }
.marquee:hover .track { animation-play-state: paused; }
.track span { font-size: 1.3rem; font-weight: 700; opacity: 0.6; white-space: nowrap; }
@keyframes scroll { to { transform: translateX(-50%); } }'''
    return {'file': 'LogoMarquee', 'label': 'logo marquee', 'thing': rng.choice(['infinite logo marquee', 'scrolling logo bar', 'logo loop that scrolls forever']),
            'code': code, 'css': css, 'usage': '<LogoMarquee />',
            'how': 'The logos are rendered twice in one row and the row slides left by half its width, so the second copy lands exactly where the first began and the loop never jumps. Hovering pauses it.'}


def fade_in(rng):
    code = '''export default function FadeIn({ children, delay = 0 }⟦: { children: ReactNode; delay?: number }⟧) {
  const ref = useRef⟦<HTMLDivElement>⟧(null);
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setVisible(true);
          observer.disconnect();
        }
      },
      { threshold: 0.15 },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  return (
    <div ref={ref} className={visible ? 'fade-in visible' : 'fade-in'} style={{ transitionDelay: `${delay}ms` }}>
      {children}
    </div>
  );
}'''
    css = '''.fade-in { opacity: 0; transform: translateY(24px); transition: opacity 0.7s ease, transform 0.7s ease; }
.fade-in.visible { opacity: 1; transform: none; }
@media (prefers-reduced-motion: reduce) { .fade-in { opacity: 1; transform: none; transition: none; } }'''
    return {'file': 'FadeIn', 'label': 'fade in on scroll wrapper', 'thing': rng.choice(['fade in on scroll component', 'scroll reveal animation', 'component that animates in when it scrolls into view']),
            'code': code, 'css': css, 'usage': '<FadeIn delay={100}><h2>Features</h2></FadeIn>',
            'how': 'An IntersectionObserver flips `visible` once, the first time the block is 15% on screen, then stops watching. People who ask for reduced motion see it without the animation.'}


def glitch_text(rng):
    line = rng.choice(['GLITCH', 'ERROR 404', 'SYSTEM', 'CYBER', 'NEON'])
    code = '''export default function GlitchText({ text }⟦: { text: string }⟧) {
  return (
    <span className="glitch" data-text={text}>
      {text}
    </span>
  );
}'''
    css = '''.glitch { position: relative; display: inline-block; font-weight: 900; color: #fff; }
.glitch::before, .glitch::after { content: attr(data-text); position: absolute; inset: 0; }
.glitch::before { color: #ff00c8; animation: glitch 2s infinite linear alternate-reverse; clip-path: inset(0 0 55% 0); }
.glitch::after { color: #00fff9; animation: glitch 1.6s infinite linear alternate-reverse; clip-path: inset(55% 0 0 0); }
@keyframes glitch { 0% { transform: translate(0); } 20% { transform: translate(-3px, 2px); } 40% { transform: translate(3px, -1px); } 60% { transform: translate(-2px, -2px); } 80% { transform: translate(2px, 1px); } 100% { transform: translate(0); } }'''
    return {'file': 'GlitchText', 'label': 'glitch text effect', 'thing': rng.choice(['glitch text effect', 'cyberpunk glitch text', 'GlitchText component']),
            'code': code, 'css': css, 'usage': f'<GlitchText text="{line}" />',
            'how': 'Two copies of the text (`content: attr(data-text)`) sit on top of the real one in pink and cyan, each showing half the letters and jittering with its own animation. It is all CSS, so no state is needed.'}


def star_border(rng):
    color = rng.choice(['#22d3ee', '#a855f7', '#f472b6', '#facc15'])
    code = fill('''export default function StarBorder({ children, color = '«color»', speed = 4 }⟦: { children: ReactNode; color?: string; speed?: number }⟧) {
  return (
    <button type="button" className="star-border" style={{ '--glow': color, '--speed': `${speed}s` }⟦ as CSSProperties⟧}>
      <span>{children}</span>
    </button>
  );
}''', color=color)
    css = '''.star-border { position: relative; padding: 2px; border: 0; border-radius: 999px; overflow: hidden; background: #27272a; cursor: pointer; }
.star-border::before { content: ''; position: absolute; inset: -50%; background: conic-gradient(from 0deg, transparent 70%, var(--glow)); animation: spin var(--speed) linear infinite; }
.star-border span { position: relative; display: block; padding: 0.8rem 1.6rem; border-radius: 999px; background: #09090b; color: #fff; font-weight: 600; }
@keyframes spin { to { transform: rotate(1turn); } }'''
    return {'file': 'StarBorder', 'label': 'animated glowing border button', 'thing': rng.choice(['button with an animated glowing border', 'star border button', 'spinning gradient border']),
            'code': code, 'css': css, 'usage': '<StarBorder>Get started</StarBorder>',
            'how': 'A spinning conic gradient sits behind the button, and the dark inner span covers all of it except a 2px edge, so a bright spot travels around the border.'}


def click_spark(rng):
    color = rng.choice(['#facc15', '#f472b6', '#38bdf8', '#a3e635'])
    code = fill('''⟦type Spark = { id: number; x: number; y: number };

⟧export default function ClickSpark({ children, color = '«color»' }⟦: { children: ReactNode; color?: string }⟧) {
  const [sparks, setSparks] = useState⟦<Spark[]>⟧([]);
  const nextId = useRef(0);

  return (
    <div
      className="click-spark"
      onClick={(event) => {
        const rect = event.currentTarget.getBoundingClientRect();
        const spark = { id: nextId.current++, x: event.clientX - rect.left, y: event.clientY - rect.top };
        setSparks((list) => [...list, spark]);
        setTimeout(() => setSparks((list) => list.filter((s) => s.id !== spark.id)), 600);
      }}
    >
      {children}
      {sparks.map((spark) => (
        <span key={spark.id} className="spark" style={{ left: spark.x, top: spark.y, '--c': color }⟦ as CSSProperties⟧}>
          {Array.from({ length: 8 }, (_, i) => (
            <i key={i} style={{ transform: `rotate(${i * 45}deg)` }} />
          ))}
        </span>
      ))}
    </div>
  );
}''', color=color)
    css = '''.click-spark { position: relative; }
.spark { position: absolute; width: 0; height: 0; pointer-events: none; }
.spark i { position: absolute; left: -1px; width: 2px; height: 10px; background: var(--c); transform-origin: 50% 0; }
.spark i::after { content: ''; }
.spark i { animation: burst 0.6s ease-out forwards; }
@keyframes burst { from { opacity: 1; translate: 0 4px; } to { opacity: 0; translate: 0 22px; } }'''
    return {'file': 'ClickSpark', 'label': 'click spark effect', 'thing': rng.choice(['click spark effect', 'sparks where you click', 'click burst animation']),
            'code': code, 'css': css, 'usage': '<ClickSpark><main>…your page…</main></ClickSpark>',
            'how': 'Each click adds a spark (with an id from a ref counter) at the click position; its eight lines fly outward with a CSS animation and a timer removes the spark after 0.6 s.'}


EFFECTS = {'blur': blur_text, 'shiny': shiny_text, 'gradient': gradient_text, 'countup': count_up, 'spotlight': spotlight_card, 'tilt': tilt_card,
           'magnet': magnet_button, 'decrypt': decrypted_text, 'typewriter': typewriter, 'rotate': rotating_text, 'particles': particles,
           'marquee': logo_marquee, 'fade': fade_in, 'glitch': glitch_text, 'border': star_border, 'spark': click_spark}

# family: (builder, weight, options it can take for follow-ups, whether it has a TypeScript form)
FAMILIES = {
    'counter': (counter, 5, [('limits', ['Now stop it from going below 0 or above a maximum.', 'can you add a min and max so it stays in range?', 'Make it stop at a limit and disable the buttons there.'])]),
    'todo': (todo, 7, [('storage', ['Now make it save to localStorage.', 'can it remember the tasks after I refresh?', 'Make the todos persist in localStorage please']),
                       ('filters', ['Add filters for all, active and done.', 'can you add buttons to show only active or done tasks?', 'add an all/active/completed filter'])]),
    'theme': (theme_toggle, 3, []), 'tabs': (tabs, 3, []),
    'accordion': (accordion, 3, [('multiple', ['Let more than one item be open at a time.', 'can several answers be open at once?'])]),
    'modal': (modal, 4, []), 'dropdown': (dropdown, 3, []), 'navbar': (navbar, 4, []),
    'login': (login_form, 4, [('show', ['Add a show/hide password button.', 'can you add a button to show the password?', 'Add a toggle to reveal the password'])]),
    'signup': (signup_form, 3, []), 'contact': (contact_form, 3, []), 'search': (search_filter, 4, []),
    'fetch': (fetch_list, 5, [('search', ['Add a search box to filter the results.', 'can you add a filter input above the list?'])]),
    'countdown': (countdown, 3, []),
    'carousel': (carousel, 3, [('autoplay', ['Make it play by itself and pause when I hover.', 'add autoplay that stops on hover'])]),
    'toasts': (toasts, 2, []), 'context': (theme_context, 2, []), 'hook': (custom_hook, 5, []), 'cart': (cart, 3, []), 'calculator': (calculator, 3, []),
    'tictactoe': (tictactoe, 2, []), 'quiz': (quiz, 2, []), 'table': (sortable_table, 2, []), 'weather': (weather_card, 2, []), 'upload': (file_preview, 2, []),
    'loadmore': (load_more, 2, []), 'steps': (steps_form, 2, []), 'effect': (effect, 14, []),
}
INTROS = ['Here is {a} {label} component in React{ts}.', "Here's {a} {label} built with React hooks{ts}.", 'This is {a} {label} as a React function component{ts}.',
          'Here is a React {label}{ts}.']


def build_component(name, rng, opts, ts):
    builder = FAMILIES[name][0]
    spec = builder(rng, opts, ts) if builder is fetch_list else builder(rng, opts)
    return spec


def component_reply(spec, rng, ts, intro=None):
    code = source(spec['file'], spec['code'], ts, css=bool(spec['css']))
    ext = 'tsx' if ts else 'jsx'
    intro = intro or rng.choice(INTROS).format(a=article(spec['label']), label=spec['label'], ts=' with TypeScript' if ts else '')
    parts = [intro, f'```{ext}\n{code}```']
    if spec['css']:
        parts.append(css_block(spec['file'], spec['css']))
    tail = spec['how']
    if spec.get('usage'):
        tail += f" Use it like this: `{spec['usage']}`."
    parts.append(tail)
    return '\n\n'.join(parts), [(code, ext)]


def ask_for(thing, rng, ts, wraps=None):
    template = rng.choice(wraps or (TS_WRAPS if ts else WRAPS))
    prompt = template.format(a=article(thing), thing=thing)
    if rng.random() < 0.15:
        prompt = prompt.lower()
    return prompt


def component_row(rng, split):
    names, weights = zip(*[(n, f[1]) for n, f in FAMILIES.items()])
    name = rng.choices(names, weights)[0]
    ts = rng.random() < TS_SHARE
    opts = {}
    for option, _ in FAMILIES[name][2]:
        if rng.random() < 0.3:
            opts[option] = True
    spec = build_component(name, rng, opts, ts)
    prompt = ask_for(spec['thing'], rng, ts, [w + (' Use TypeScript.' if ts else '') for w in HELD_WRAPS] if split == 'validation' else None)
    reply, blocks = component_reply(spec, rng, ts)
    return {'split': split, 'family': 'react-component', 'kind': name, 'language': 'tsx' if ts else 'jsx',
            'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': reply}]}, blocks


def follow_up_row(rng):
    choices = [n for n, f in FAMILIES.items() if f[2]]
    name = rng.choice(choices)
    option, asks = rng.choice(FAMILIES[name][2])
    ts = rng.random() < TS_SHARE
    seed = rng.random()
    base = build_component(name, random.Random(seed), {}, ts)
    upgraded = build_component(name, random.Random(seed), {option: True}, ts)  # same choices, plus the option
    first, blocks = component_reply(base, rng, ts)
    second, more = component_reply(upgraded, rng, ts, intro=rng.choice(['Here is the updated component.', 'Done. Here is the whole component again with that change.',
                                                                        'Sure, here is the new version.']))
    messages = [{'role': 'user', 'content': ask_for(base['thing'], rng, ts)}, {'role': 'assistant', 'content': first},
                {'role': 'user', 'content': rng.choice(asks)}, {'role': 'assistant', 'content': second}]
    return {'split': 'train', 'family': 'react-follow-up', 'kind': f'{name}+{option}', 'language': 'tsx' if ts else 'jsx', 'messages': messages}, blocks + more


# ---------------------------------------------------------------- landing pages

PAGE_PLAN = {'saas': (['features', 'pricing'], ['logos', 'stats', 'steps', 'reviews|slider', 'faq', 'signup']),
             'ai': (['features', 'pricing'], ['logos', 'stats', 'steps', 'reviews|slider', 'faq', 'signup']),
             'app': (['features', 'pricing'], ['steps', 'stats', 'reviews|slider', 'faq', 'signup']),
             'agency': (['features', 'projects'], ['logos', 'stats', 'steps', 'reviews|slider', 'contact']),
             'pro': (['features', 'prices'], ['stats', 'steps', 'reviews', 'faq', 'contact']),
             'personal': (['projects'], ['features', 'stats', 'reviews', 'contact']),
             'blog': (['posts'], ['features', 'signup', 'reviews']), 'media': (['posts'], ['stats', 'features', 'signup']),
             'food': (['menu', 'hours'], ['features', 'reviews|slider', 'faq', 'contact']),
             'retail': (['products'], ['features', 'reviews|slider', 'faq', 'signup']),
             'health': (['features', 'prices'], ['stats', 'steps', 'hours', 'reviews', 'faq', 'contact']),
             'education': (['features', 'pricing'], ['stats', 'steps', 'reviews', 'faq', 'contact']),
             'event': (['countdown', 'schedule'], ['prices', 'features', 'faq', 'signup']),
             'nonprofit': (['stats', 'donate'], ['features', 'steps', 'reviews', 'signup', 'contact']),
             'local': (['features', 'prices'], ['stats', 'steps', 'hours', 'reviews', 'faq', 'contact']),
             'travel': (['prices'], ['features', 'reviews|slider', 'faq', 'contact'])}
PAGE_ORDER = ['countdown', 'logos', 'stats', 'features', 'projects', 'posts', 'menu', 'products', 'schedule', 'steps', 'pricing', 'prices', 'hours', 'donate',
              'reviews', 'slider', 'faq', 'signup', 'contact']
PAGE_NAV = {'features': 'Features', 'pricing': 'Pricing', 'steps': 'How it works', 'reviews': 'Reviews', 'slider': 'Reviews', 'faq': 'FAQ', 'signup': 'Join',
            'menu': 'Menu', 'hours': 'Hours', 'products': 'Shop', 'projects': 'Work', 'posts': 'Latest', 'schedule': 'Schedule', 'donate': 'Donate', 'prices': 'Prices',
            'contact': 'Contact', 'countdown': 'Countdown', 'stats': 'Impact'}
SECTION_WORDS = {'features': 'feature cards', 'pricing': 'pricing with a monthly/yearly switch', 'logos': 'a scrolling logo bar', 'stats': 'count-up stats',
                 'steps': 'how it works steps', 'reviews': 'reviews', 'slider': 'a review slider', 'faq': 'an FAQ accordion', 'signup': 'an email signup',
                 'menu': 'the menu with prices', 'hours': 'opening hours', 'products': 'products with a cart counter', 'projects': 'projects you can filter',
                 'posts': 'the latest posts', 'schedule': 'the schedule', 'donate': 'a donation picker', 'prices': 'prices', 'contact': 'a contact form',
                 'countdown': 'a countdown'}
HEADLINES = ['gradient', 'shiny', 'blur', 'typewriter', 'rotate', 'decrypt', 'plain', 'gradient', 'blur']
CARD_KINDS = ['spotlight', 'tilt', 'glow', 'lift', 'plain']


def page_card(kind):
    if kind == 'spotlight':
        return '''function Card({ children, className = '' }) {
  return (
    <div
      className={`card spotlight ${className}`}
      onMouseMove={(event) => {
        const rect = event.currentTarget.getBoundingClientRect();
        event.currentTarget.style.setProperty('--x', `${event.clientX - rect.left}px`);
        event.currentTarget.style.setProperty('--y', `${event.clientY - rect.top}px`);
      }}
    >
      {children}
    </div>
  );
}''', '''.spotlight { position: relative; overflow: hidden; }
.spotlight::before { content: ''; position: absolute; inset: 0; background: radial-gradient(260px circle at var(--x, 50%) var(--y, 50%), color-mix(in srgb, var(--accent) 22%, transparent), transparent 60%); opacity: 0; transition: opacity 0.3s; pointer-events: none; }
.spotlight:hover::before { opacity: 1; }'''
    if kind == 'tilt':
        return '''function Card({ children, className = '' }) {
  const [tilt, setTilt] = useState('');
  return (
    <div
      className={`card ${className}`}
      style={{ transform: tilt, transition: 'transform 0.15s' }}
      onMouseMove={(event) => {
        const rect = event.currentTarget.getBoundingClientRect();
        const x = (event.clientX - rect.left) / rect.width - 0.5;
        const y = (event.clientY - rect.top) / rect.height - 0.5;
        setTilt(`perspective(700px) rotateX(${(-y * 10).toFixed(1)}deg) rotateY(${(x * 10).toFixed(1)}deg)`);
      }}
      onMouseLeave={() => setTilt('')}
    >
      {children}
    </div>
  );
}''', ''
    css = {'glow': '.glow { transition: box-shadow 0.3s, border-color 0.3s; }\n.glow:hover { border-color: var(--accent); box-shadow: 0 0 28px color-mix(in srgb, var(--accent) 40%, transparent); }',
           'lift': '.lift { transition: transform 0.25s, box-shadow 0.25s; }\n.lift:hover { transform: translateY(-6px); box-shadow: 0 18px 40px -18px rgba(0, 0, 0, 0.35); }', 'plain': ''}[kind]
    extra = f' {kind}' if kind != 'plain' else ''
    return f'''function Card({{ children, className = '' }}) {{
  return <div className={{`card{extra} ${{className}}`}}>{{children}}</div>;
}}''', css


def page_section_wrapper(reveal):
    if reveal:
        return '''function Section({ id, title, children }) {
  const ref = useRef(null);
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        setVisible(true);
        observer.disconnect();
      }
    }, { threshold: 0.15 });
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);

  return (
    <section id={id} ref={ref} className={visible ? 'reveal visible' : 'reveal'}>
      <h2>{title}</h2>
      {children}
    </section>
  );
}''', '.reveal { opacity: 0; transform: translateY(28px); transition: opacity 0.7s, transform 0.7s; }\n.reveal.visible { opacity: 1; transform: none; }'
    return '''function Section({ id, title, children }) {
  return (
    <section id={id}>
      <h2>{title}</h2>
      {children}
    </section>
  );
}''', ''


def headline_parts(kind, site, rng):
    """(component code, css, JSX for the h1, extra constants)."""
    slogan = text(site['slogan'])
    group = site['group']
    words = rng.sample(AUDIENCES.get(group, AUDIENCES['other']), min(3, len(AUDIENCES.get(group, AUDIENCES['other']))))
    if kind == 'gradient':
        return '', '.gradient-text { background: linear-gradient(90deg, var(--accent), var(--accent2)); -webkit-background-clip: text; background-clip: text; color: transparent; }', f'<h1 className="gradient-text">{slogan}</h1>', ''
    if kind == 'shiny':
        return '', '''.shiny { background: linear-gradient(110deg, var(--text) 40%, var(--accent2) 50%, var(--text) 60%); background-size: 200% 100%; -webkit-background-clip: text; background-clip: text; color: transparent; animation: shine 4s linear infinite; }
@keyframes shine { to { background-position: -200% 0; } }''', f'<h1 className="shiny">{slogan}</h1>', ''
    if kind == 'blur':
        return '''function BlurText({ text }) {
  return (
    <h1 className="blur-text">
      {text.split(' ').map((word, i) => (
        <span key={i} style={{ animationDelay: `${i * 0.12}s` }}>
          {word}&nbsp;
        </span>
      ))}
    </h1>
  );
}''', '''.blur-text span { display: inline-block; animation: blur-in 0.8s both; }
@keyframes blur-in { from { filter: blur(12px); opacity: 0; transform: translateY(-0.3em); } }''', f'<BlurText text={{{js(slogan)}}} />', ''
    if kind == 'typewriter':
        return '''function Typewriter({ words }) {
  const [index, setIndex] = useState(0);
  const [length, setLength] = useState(0);
  const [deleting, setDeleting] = useState(false);
  const word = words[index % words.length];

  useEffect(() => {
    const done = !deleting && length === word.length;
    const id = setTimeout(() => {
      if (done) setDeleting(true);
      else if (deleting && length === 0) {
        setDeleting(false);
        setIndex((i) => i + 1);
      } else setLength((n) => n + (deleting ? -1 : 1));
    }, done ? 1400 : deleting ? 40 : 80);
    return () => clearTimeout(id);
  }, [word, length, deleting]);

  return <span className="typed">{word.slice(0, length)}</span>;
}''', '.typed { color: var(--accent); border-right: 3px solid var(--accent); padding-right: 4px; }', \
            f'<h1>\n            {rng.choice(["Made for", "Built for", "Loved by"])} <Typewriter words={{WORDS}} />\n          </h1>', const('WORDS', words)
    if kind == 'rotate':
        return '''function RotatingText({ words }) {
  const [index, setIndex] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setIndex((i) => (i + 1) % words.length), 2200);
    return () => clearInterval(id);
  }, [words.length]);
  return (
    <span key={index} className="rotating">
      {words[index]}
    </span>
  );
}''', '''.rotating { display: inline-block; color: var(--accent); animation: rise 0.45s ease-out; }
@keyframes rise { from { transform: translateY(60%); opacity: 0; } }''', \
            f'<h1>\n            {rng.choice(["Made for", "Built for", "Loved by"])} <RotatingText words={{WORDS}} />\n          </h1>', const('WORDS', words)
    if kind == 'decrypt':
        return '''const CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789';

function DecryptedText({ text }) {
  const [shown, setShown] = useState(text);
  useEffect(() => {
    let revealed = 0;
    const id = setInterval(() => {
      revealed += 0.5;
      setShown(text.split('').map((ch, i) => (i < revealed || ch === ' ' ? ch : CHARS[Math.floor(Math.random() * CHARS.length)])).join(''));
      if (revealed >= text.length) clearInterval(id);
    }, 35);
    return () => clearInterval(id);
  }, [text]);
  return <span aria-label={text}>{shown}</span>;
}''', '', f'<h1>\n            <DecryptedText text={{{js(slogan)}}} />\n          </h1>', ''
    return '', '', f'<h1>{slogan}</h1>', ''


def page_sections(site, rng):
    """Section name -> (data constants, component code, css, extra props)."""
    group, name, points = site['group'], site['name'], site['points']
    out = {}
    software = group in SOFTWARE
    feats = [{'icon': i, 'title': text(t), 'text': text(d)} for i, t, d in feature_items(site, rng, 3)]
    title = rng.choice({'software': ['Everything you need', 'Built for the way you work', f'Why teams pick {name}'],
                        'personal': ['What I do', 'Skills'], 'other': ['What we do', 'Why people love us', f'Why {name}']}[
        'software' if software else 'personal' if group == 'personal' else 'other'])
    out['features'] = (const('FEATURES', feats), f'''function Features() {{
  return (
    <Section id="features" title="{text(title)}">
      <div className="grid">
        {{FEATURES.map((feature) => (
          <Card key={{feature.title}}>
            <span className="icon">{{feature.icon}}</span>
            <h3>{{feature.title}}</h3>
            <p className="muted">{{feature.text}}</p>
          </Card>
        ))}}
      </div>
    </Section>
  );
}}''', '.icon { font-size: 1.8rem; }')
    unit = site['extra'] if isinstance(site['extra'], str) else 'projects'
    if group == 'app':
        tiers = [('Free', 0, [points[0], 'The basics, forever']), ('Premium', rng.choice([5, 7]), [points[0], points[1], points[2], 'No ads']), ('Family', rng.choice([10, 12]), ['Everything in Premium', 'Up to 6 people'])]
    elif group == 'education':
        tiers = [('Starter', rng.choice([19, 29]), [points[0], 'Self-paced lessons']), ('Pro', rng.choice([49, 59]), [points[0], points[1], 'Live sessions']), ('Team', rng.choice([99, 129]), ['Everything in Pro', points[2], 'Progress reports'])]
    else:
        pro, business = rng.choice([(9, 29), (12, 39), (15, 49), (19, 59), (29, 99)])
        tiers = [('Free', 0, [f'Up to {rng.choice([3, 5, 10])} {unit}', points[0], 'Email support']), ('Pro', pro, [f'Unlimited {unit}', points[1], 'Priority support']),
                 ('Business', business, ['Everything in Pro', points[2], 'Single sign-on'])]
    out['pricing'] = (const('PLANS', [{'name': t, 'monthly': p, 'features': [text(x) for x in f]} for t, p, f in tiers]), f'''function Pricing() {{
  const [yearly, setYearly] = useState(false);
  return (
    <Section id="pricing" title="{rng.choice(['Simple pricing', 'Pricing', 'Plans for every team'])}">
      <div className="billing">
        <span>Monthly</span>
        <button type="button" className={{yearly ? 'switch on' : 'switch'}} onClick={{() => setYearly(!yearly)}} aria-label="Switch to yearly billing" />
        <span>Yearly, save 20%</span>
      </div>
      <div className="grid">
        {{PLANS.map((plan, i) => (
          <Card key={{plan.name}} className={{i === 1 ? 'featured' : ''}}>
            <h3>{{plan.name}}</h3>
            <p className="price">
              ${{yearly ? Math.round(plan.monthly * 0.8) : plan.monthly}}
              <small>/mo</small>
            </p>
            <ul>
              {{plan.features.map((item) => (
                <li key={{item}}>{{item}}</li>
              ))}}
            </ul>
            <a className={{i === 1 ? 'btn' : 'btn ghost'}} href="#signup">
              {{plan.monthly === 0 ? 'Start free' : `Choose ${{plan.name}}`}}
            </a>
          </Card>
        ))}}
      </div>
    </Section>
  );
}}''', '''.billing { display: flex; align-items: center; gap: 0.75rem; margin-bottom: 1.25rem; }
.switch { width: 48px; height: 26px; border-radius: 99px; border: 0; background: var(--border); position: relative; cursor: pointer; }
.switch::after { content: ''; position: absolute; top: 3px; left: 3px; width: 20px; height: 20px; border-radius: 50%; background: #fff; transition: 0.2s; }
.switch.on { background: var(--accent); }
.switch.on::after { transform: translateX(22px); }
.price { font-size: 2.4rem; font-weight: 700; }
.price small { font-size: 1rem; color: var(--muted); }
.featured { outline: 2px solid var(--accent); }''')
    out['logos'] = (const('LOGOS', rng.sample(LOGOS if software or group == 'agency' else PRESS, 6)), '''function Logos() {
  return (
    <div className="marquee" aria-label="Trusted by">
      <div className="track">
        {[...LOGOS, ...LOGOS].map((logo, i) => (
          <span key={i}>{logo}</span>
        ))}
      </div>
    </div>
  );
}''', '''.marquee { overflow: hidden; padding: 1.5rem 0; mask-image: linear-gradient(90deg, transparent, #000 10%, #000 90%, transparent); }
.track { display: flex; gap: 3rem; width: max-content; animation: scroll 28s linear infinite; }
.track span { font-weight: 700; color: var(--muted); white-space: nowrap; }
@keyframes scroll { to { transform: translateX(-50%); } }''')
    stats = ([{'value': rng.choice([1200, 4800, 12000, 50000]), 'suffix': '+', 'label': rng.choice(['teams', 'customers', 'happy users'])},
              {'value': rng.choice([98, 99]), 'suffix': '%', 'label': 'uptime' if software else 'would recommend us'},
              {'value': rng.choice([24, 15, 40]), 'suffix': '', 'label': rng.choice(['countries', 'cities', 'awards'])}] if group != 'nonprofit' else
             [{'value': rng.choice([12000, 30000, 85000]), 'suffix': '+', 'label': 'people helped'}, {'value': rng.choice([300, 650, 1200]), 'suffix': '', 'label': 'volunteers'},
              {'value': rng.choice([92, 95]), 'suffix': '%', 'label': 'of donations go to programs'}])
    out['stats'] = (const('STATS', stats), '''function CountUp({ end, suffix }) {
  const ref = useRef(null);
  const [value, setValue] = useState(0);
  useEffect(() => {
    let frame = 0;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      const start = performance.now();
      const tick = (now) => {
        const t = Math.min(1, (now - start) / 1600);
        setValue(Math.round(end * (1 - Math.pow(1 - t, 3))));
        if (t < 1) frame = requestAnimationFrame(tick);
      };
      frame = requestAnimationFrame(tick);
    });
    observer.observe(ref.current);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [end]);
  return (
    <strong ref={ref}>
      {value.toLocaleString()}
      {suffix}
    </strong>
  );
}

function Stats() {
  return (
    <div className="stats">
      {STATS.map((stat) => (
        <div key={stat.label}>
          <CountUp end={stat.value} suffix={stat.suffix} />
          <span className="muted">{stat.label}</span>
        </div>
      ))}
    </div>
  );
}''', '''.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 1rem; padding: 2rem 5%; max-width: 1100px; margin: auto; text-align: center; }
.stats strong { display: block; font-size: 2.6rem; color: var(--accent); }''')
    step_items = {'saas': ['Sign up in a minute', f'Connect your {unit}', 'Invite your team'], 'ai': ['Describe what you need', 'Let the AI draft it', 'Edit and share']}.get(
        group, ['Tell us what you need', 'We plan it together', 'Enjoy the result'])
    out['steps'] = (const('STEPS', step_items), f'''function Steps() {{
  return (
    <Section id="how" title="How it works">
      <ol className="steps">
        {{STEPS.map((step, i) => (
          <li key={{step}}>
            <span>{{i + 1}}</span>
            {{step}}
          </li>
        ))}}
      </ol>
    </Section>
  );
}}''', '''.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; padding: 0; list-style: none; }
.steps li { display: flex; gap: 0.75rem; align-items: center; }
.steps span { display: grid; place-items: center; width: 2.2rem; height: 2.2rem; border-radius: 50%; background: var(--accent); color: var(--on-accent); font-weight: 700; }''')
    reviews = [{'quote': text(q), 'name': p, 'role': r} for q, p, r in quote_pool(site, rng, 3)]
    out['reviews'] = (const('REVIEWS', reviews), f'''function Reviews() {{
  return (
    <Section id="reviews" title="{rng.choice(['What people say', 'Loved by our customers', 'Kind words'])}">
      <div className="grid">
        {{REVIEWS.map((review) => (
          <Card key={{review.name}}>
            <p>“{{review.quote}}”</p>
            <p className="muted">
              {{review.name}}, {{review.role}}
            </p>
          </Card>
        ))}}
      </div>
    </Section>
  );
}}''', '')
    out['slider'] = (const('REVIEWS', reviews), f'''function Reviews() {{
  const [index, setIndex] = useState(0);
  useEffect(() => {{
    const id = setInterval(() => setIndex((i) => (i + 1) % REVIEWS.length), 6000);
    return () => clearInterval(id);
  }}, []);
  const review = REVIEWS[index];
  return (
    <Section id="reviews" title="{rng.choice(['What people say', 'Loved by our customers'])}">
      <Card className="slider">
        <p key={{index}} className="slide">“{{review.quote}}”</p>
        <p className="muted">
          {{review.name}}, {{review.role}}
        </p>
        <div className="dots">
          {{REVIEWS.map((r, i) => (
            <button key={{r.name}} type="button" className={{i === index ? 'active' : ''}} onClick={{() => setIndex(i)}} aria-label={{`Show review ${{i + 1}}`}} />
          ))}}
        </div>
      </Card>
    </Section>
  );
}}''', '''.slider { text-align: center; max-width: 42rem; margin: auto; }
.slide { font-size: 1.3rem; animation: fade 0.5s; }
.dots { display: flex; justify-content: center; gap: 0.4rem; }
.dots button { width: 10px; height: 10px; padding: 0; border: 0; border-radius: 50%; background: var(--border); cursor: pointer; }
.dots button.active { background: var(--accent); }
@keyframes fade { from { opacity: 0; } }''')
    faqs = FAQS.get(group, FAQS['other'])
    pairs = rng.sample(faqs, min(3, len(faqs)))
    out['faq'] = (const('QUESTIONS', [{'q': text(q), 'a': text(a)} for q, a in pairs]), f'''function Faq() {{
  const [open, setOpen] = useState(null);
  return (
    <Section id="faq" title="{rng.choice(['Questions', 'FAQ', 'Good to know'])}">
      {{QUESTIONS.map((item, i) => (
        <div key={{item.q}} className="faq-item">
          <button type="button" aria-expanded={{open === i}} onClick={{() => setOpen(open === i ? null : i)}}>
            {{item.q}}
            <span>{{open === i ? '−' : '+'}}</span>
          </button>
          {{open === i && <p className="muted">{{item.a}}</p>}}
        </div>
      ))}}
    </Section>
  );
}}''', '''.faq-item { border-bottom: 1px solid var(--border); }
.faq-item button { width: 100%; display: flex; justify-content: space-between; padding: 1rem 0; border: 0; background: none; color: inherit; font: inherit; font-weight: 600; text-align: left; cursor: pointer; }''')
    signup_title, button = {'saas': ('Start your free trial', 'Get started'), 'ai': ('Try it free today', 'Get started'), 'app': ('Get early access', 'Join'),
                            'blog': ('New posts in your inbox', 'Subscribe'), 'media': ('Never miss a new one', 'Subscribe'), 'event': ('Get updates', 'Notify me')}.get(group, ('Join our newsletter', 'Sign up'))
    out['signup'] = ('', fill('''function Signup() {
  const [email, setEmail] = useState('');
  const [note, setNote] = useState('');
  function handleSubmit(event) {
    event.preventDefault();
    if (!«re».test(email)) {
      setNote('Please enter a valid email address.');
      return;
    }
    setNote(«thanks»);
    setEmail('');
  }
  return (
    <section id="signup" className="cta">
      <h2>«title»</h2>
      <p>«slogan».</p>
      <form onSubmit={handleSubmit} noValidate>
        <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@example.com" aria-label="Email address" />
        <button className="btn" type="submit">«button»</button>
      </form>
      {note && <p role="status">{note}</p>}
    </section>
  );
}''', re=EMAIL_RE, thanks=js(f'Thanks! Check your inbox for a message from {name}.'), title=signup_title, slogan=text(site['slogan']), button=button),
        '''.cta { text-align: center; border-radius: 28px; background: linear-gradient(135deg, var(--accent), var(--accent2)); color: var(--on-accent); }
.cta form { display: flex; gap: 0.5rem; justify-content: center; flex-wrap: wrap; }
.cta input { padding: 0.8rem 1rem; border-radius: 999px; border: 0; min-width: 16rem; }
.cta .btn { background: var(--text); color: var(--bg); }''')
    if isinstance(site['extra'], list) and group == 'food':
        dishes = [{'name': text(d), 'price': rng.choice([4.5, 6, 7.5, 9, 11, 12.5, 14, 16, 18])} for d in site['extra']]
        out['menu'] = (const('MENU', dishes), '''function Menu() {
  return (
    <Section id="menu" title="Menu">
      <div className="grid">
        {MENU.map((dish, i) => (
          <Card key={dish.name} className="dish">
            <h3>{dish.name}</h3>
            {i === 0 && <span className="tag">Popular</span>}
            <b>${dish.price.toFixed(2)}</b>
          </Card>
        ))}
      </div>
    </Section>
  );
}''', '''.dish { display: flex; justify-content: space-between; align-items: center; gap: 0.75rem; flex-wrap: wrap; }
.dish h3 { margin: 0; font-size: 1.1rem; }
.dish b { color: var(--accent); }
.tag { font-size: 0.75rem; padding: 0.15rem 0.6rem; border-radius: 999px; background: var(--accent2); color: var(--bg); }''')
    days = ([('Monday to Thursday', '11am to 10pm'), ('Friday and Saturday', '11am to midnight'), ('Sunday', 'noon to 9pm')] if group == 'food'
            else [('Monday to Friday', '8am to 6pm'), ('Saturday', '9am to 2pm'), ('Sunday', 'closed')])
    out['hours'] = (const('HOURS', [{'days': d, 'time': t} for d, t in days]), '''function Hours() {
  return (
    <Section id="hours" title="Opening hours">
      <ul className="list">
        {HOURS.map((row) => (
          <li key={row.days}>
            <span>{row.days}</span>
            <b>{row.time}</b>
          </li>
        ))}
      </ul>
    </Section>
  );
}''', '''.list { list-style: none; padding: 0; margin: 0; }
.list li { display: flex; justify-content: space-between; gap: 1rem; padding: 0.9rem 0; border-bottom: 1px dashed var(--border); }''')
    if isinstance(site['extra'], list) and group == 'retail':
        products = [{'name': text(n), 'price': rng.choice([12, 18, 24, 29, 35, 45, 60, 89])} for n in site['extra']]
        out['products'] = (const('PRODUCTS', products), f'''function Products({{ onAdd }}) {{
  return (
    <Section id="shop" title="{rng.choice(['Shop the collection', 'Bestsellers', 'New arrivals'])}">
      <div className="grid">
        {{PRODUCTS.map((product) => (
          <Card key={{product.name}}>
            <div className="thumb">{site['icon']}</div>
            <h3>{{product.name}}</h3>
            <p>
              <b>${{product.price}}</b>
            </p>
            <button type="button" className="btn" onClick={{onAdd}}>
              Add to cart
            </button>
          </Card>
        ))}}
      </div>
    </Section>
  );
}}''', '''.thumb { aspect-ratio: 4 / 3; border-radius: 14px; display: grid; place-items: center; font-size: 3rem; background: linear-gradient(135deg, color-mix(in srgb, var(--accent) 25%, var(--surface)), color-mix(in srgb, var(--accent2) 25%, var(--surface))); }''')
    tags = rng.choice([['Web', 'Mobile', 'Brand'], ['Design', 'Code']]) if group == 'personal' else ['Brand', 'Web', 'Campaign']
    items = site['extra'] if isinstance(site['extra'], list) else [f'{p} for {rng.choice(LOGOS)}' for p in points]
    out['projects'] = (const('PROJECTS', [{'title': text(t), 'tag': tags[i % len(tags)]} for i, t in enumerate(items)]) + '\n' + const('TAGS', ['All'] + tags), f'''function Projects() {{
  const [filter, setFilter] = useState('All');
  const shown = PROJECTS.filter((project) => filter === 'All' || project.tag === filter);
  return (
    <Section id="work" title="{rng.choice(['Selected work', 'Projects', 'Recent work'])}">
      <div className="chips">
        {{TAGS.map((tag) => (
          <button key={{tag}} type="button" className={{tag === filter ? 'chip active' : 'chip'}} onClick={{() => setFilter(tag)}}>
            {{tag}}
          </button>
        ))}}
      </div>
      <div className="grid">
        {{shown.map((project) => (
          <Card key={{project.title}}>
            <div className="thumb" />
            <h3>{{project.title}}</h3>
            <p className="muted">{{project.tag}}</p>
          </Card>
        ))}}
      </div>
    </Section>
  );
}}''', '''.chips { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 1.25rem; }
.chip { padding: 0.45rem 1rem; border-radius: 999px; border: 1px solid var(--border); background: none; color: var(--muted); cursor: pointer; }
.chip.active { background: var(--text); color: var(--bg); }
.thumb { aspect-ratio: 16 / 10; border-radius: 12px; background: linear-gradient(135deg, var(--accent), var(--accent2)); }''')
    if isinstance(site['extra'], list) and group in ('blog', 'media'):
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        m = rng.randrange(12)
        out['posts'] = (const('POSTS', [{'title': text(t), 'date': f'{months[(m - i) % 12]} {rng.randint(1, 28)}', 'minutes': rng.randint(3, 12)} for i, t in enumerate(site['extra'])]), f'''function Posts() {{
  return (
    <Section id="posts" title="{rng.choice(['Latest', 'Fresh from the blog', 'New this week'])}">
      <div className="grid">
        {{POSTS.map((post) => (
          <Card key={{post.title}}>
            <p className="muted">
              {{post.date}} · {{post.minutes}} min
            </p>
            <h3>{{post.title}}</h3>
            <a href="#posts">Read more →</a>
          </Card>
        ))}}
      </div>
    </Section>
  );
}}''', '')
    if isinstance(site['extra'], list) and group == 'event':
        rows = [{'time': x.split(' ', 1)[0], 'title': text(x.split(' ', 1)[1] if ' ' in x else x)} for x in site['extra']]
        out['schedule'] = (const('SCHEDULE', rows), '''function Schedule() {
  return (
    <Section id="schedule" title="Schedule">
      <ol className="timeline">
        {SCHEDULE.map((item) => (
          <li key={item.time + item.title}>
            <b>{item.time}</b> {item.title}
          </li>
        ))}
      </ol>
    </Section>
  );
}''', '''.timeline { list-style: none; padding: 0; border-left: 2px solid var(--accent); }
.timeline li { margin: 0 0 1rem 1.25rem; }
.timeline b { color: var(--accent); margin-right: 0.5rem; }''')
        date = f'2027-{rng.randint(3, 11):02d}-{rng.randint(1, 28):02d}T09:00:00'
        out['countdown'] = (f"const EVENT_DATE = new Date('{date}');", '''function Countdown() {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);
  const left = Math.max(0, EVENT_DATE.getTime() - now);
  const parts = [
    ['days', Math.floor(left / 86400000)],
    ['hours', Math.floor(left / 3600000) % 24],
    ['minutes', Math.floor(left / 60000) % 60],
    ['seconds', Math.floor(left / 1000) % 60],
  ];
  return (
    <section id="countdown" className="countdown">
      {parts.map(([unit, value]) => (
        <div key={unit}>
          <strong>{value}</strong>
          <small>{unit}</small>
        </div>
      ))}
    </section>
  );
}''', '''.countdown { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; text-align: center; }
.countdown strong { display: block; font-size: clamp(1.8rem, 5vw, 3rem); color: var(--accent); }''')
    amounts = rng.choice([(10, 25, 50, 100), (5, 20, 50, 100), (15, 30, 60, 120)])
    goal, raised = rng.choice([(10000, 6400), (25000, 17800), (50000, 31000)])
    out['donate'] = (const('AMOUNTS', list(amounts)), fill('''function Donate() {
  const [amount, setAmount] = useState(«default»);
  const [thanks, setThanks] = useState(false);
  const raised = «raised»;
  const goal = «goal»;
  return (
    <Section id="donate" title="«title»">
      <p className="muted">
        ${raised.toLocaleString()} raised of ${goal.toLocaleString()}
      </p>
      <div className="bar">
        <i style={{ width: `${(raised / goal) * 100}%` }} />
      </div>
      <div className="chips">
        {AMOUNTS.map((value) => (
          <button key={value} type="button" className={value === amount ? 'chip active' : 'chip'} onClick={() => setAmount(value)}>
            ${value}
          </button>
        ))}
      </div>
      <button type="button" className="btn" onClick={() => setThanks(true)}>
        Donate ${amount}
      </button>
      {thanks && <p role="status">Thank you! Your ${amount} gift makes a real difference.</p>}
    </Section>
  );
}''', default=amounts[1], raised=raised, goal=goal, title=rng.choice(['Make a gift', 'Donate today', 'Help us reach our goal'])),
        '''.bar { height: 12px; border-radius: 999px; background: var(--border); overflow: hidden; }
.bar i { display: block; height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); }
.chips { display: flex; gap: 0.5rem; flex-wrap: wrap; margin: 1rem 0; }
.chip { padding: 0.5rem 1.1rem; border-radius: 999px; border: 1px solid var(--border); background: none; color: var(--text); cursor: pointer; }
.chip.active { background: var(--accent); color: var(--on-accent); border-color: var(--accent); }''')
    kind = site['kind']
    if group == 'event':
        general = rng.choice([15, 25, 35, 49])
        price_rows, price_title = [('General', general, points[0]), ('VIP', general * 2 + 20, f'Everything in General, plus {points[1].lower()}'), ('Student', max(5, general // 2), 'Bring your student ID')], 'Tickets'
        per = ''
    elif group == 'travel':
        names, base = (['Standard room', 'Deluxe room', 'Suite'], rng.choice([90, 120, 150])) if any(w in kind for w in ('hotel', 'breakfast', 'rental', 'lodge', 'inn', 'resort', 'hostel')) else ([points[0], points[1], 'Private trip'], rng.choice([40, 75, 120]))
        per = '/night' if names[0] == 'Standard room' else '/person'
        price_rows = [(n, base * f, note) for n, f, note in zip(names, (1, 2, 3), rng.sample(['Free Wi-Fi', 'Free cancellation', 'Breakfast included', 'Great views', points[2]], 3))]
        price_title = 'Rooms and prices' if per == '/night' else 'Trips and prices'
    else:
        price_rows, price_title, per = [(p, rng.choice([25, 40, 60, 75, 90, 120, 150]), 'from') for p in points], 'Prices', ''
    out['prices'] = (const('PRICES', [{'name': text(n), 'price': p, 'note': text(note)} for n, p, note in price_rows]), f'''function Prices() {{
  return (
    <Section id="prices" title="{price_title}">
      <ul className="list">
        {{PRICES.map((item) => (
          <li key={{item.name}}>
            <span>
              {{item.name}} <small className="muted">{{item.note}}</small>
            </span>
            <b>${{item.price}}{per}</b>
          </li>
        ))}}
      </ul>
    </Section>
  );
}}''', '''.list { list-style: none; padding: 0; margin: 0; }
.list li { display: flex; justify-content: space-between; gap: 1rem; padding: 0.9rem 0; border-bottom: 1px dashed var(--border); }''')
    out['contact'] = ('', fill('''function Contact() {
  const [form, setForm] = useState({ name: '', email: '', message: '' });
  const [status, setStatus] = useState('');
  const update = (event) => setForm({ ...form, [event.target.name]: event.target.value });
  function handleSubmit(event) {
    event.preventDefault();
    if (!form.name.trim() || !«re».test(form.email) || !form.message.trim()) {
      setStatus('Please fill in every field with a valid email.');
      return;
    }
    setStatus(`Thanks, ${form.name}! We will get back to you soon.`);
    setForm({ name: '', email: '', message: '' });
  }
  return (
    <Section id="contact" title="«title»">
      <form className="contact" onSubmit={handleSubmit} noValidate>
        <input name="name" placeholder="Your name" value={form.name} onChange={update} />
        <input name="email" type="email" placeholder="you@example.com" value={form.email} onChange={update} />
        <textarea name="message" rows={4} placeholder="How can we help?" value={form.message} onChange={update} />
        <button className="btn" type="submit">Send</button>
        {status && <p role="status">{status}</p>}
      </form>
    </Section>
  );
}''', re=EMAIL_RE, title=rng.choice(['Get in touch', 'Contact us', 'Say hello'])),
        '''.contact { display: grid; gap: 0.75rem; max-width: 32rem; }
.contact input, .contact textarea { padding: 0.8rem 1rem; border-radius: 12px; border: 1px solid var(--border); background: var(--surface); color: var(--text); font: inherit; }''')
    return out


PAGE_COMPONENT = {'features': 'Features', 'pricing': 'Pricing', 'logos': 'Logos', 'stats': 'Stats', 'steps': 'Steps', 'reviews': 'Reviews', 'slider': 'Reviews',
                  'faq': 'Faq', 'signup': 'Signup', 'menu': 'Menu', 'hours': 'Hours', 'products': 'Products', 'projects': 'Projects', 'posts': 'Posts',
                  'schedule': 'Schedule', 'countdown': 'Countdown', 'donate': 'Donate', 'prices': 'Prices', 'contact': 'Contact'}


def pick_page_sections(site, rng, available):
    must, optional = PAGE_PLAN[site['group']]
    choose = lambda slot: rng.choice([s for s in slot.split('|') if s in available] or [None])
    sections = [choose(s) for s in must] + [choose(s) for s in rng.sample(optional, min(len(optional), rng.choice([1, 2, 2, 3])))]
    sections = [s for s in dict.fromkeys(sections) if s]
    spare = [s for s in (choose(x) for x in optional) if s and s not in sections]
    while len(sections) < 2 and spare:
        sections.append(spare.pop(rng.randrange(len(spare))))
    return sorted(sections, key=PAGE_ORDER.index)


def render_page(site, d, sections, built):
    style_id, words, dark, (bg, surface, text_color, muted, accent, accent2, border, on), (font, head), card, backdrop = d['style']
    head_code, head_css, h1, head_const = d['headline_parts']
    card_code, card_css = page_card(d['card'])
    wrapper_code, wrapper_css = page_section_wrapper(d['reveal'])
    nav = [{'href': '#' + ({'reviews': 'reviews', 'slider': 'reviews', 'products': 'shop', 'projects': 'work', 'steps': 'how'}.get(s, s)), 'label': PAGE_NAV[s]}
           for s in sections if s in PAGE_NAV and s not in ('stats', 'logos', 'countdown')][:4]
    if len(nav) < 2:
        nav.append({'href': '#signup' if 'signup' in sections else '#contact' if 'contact' in sections else '#top', 'label': 'Contact' if 'contact' in sections else 'Join' if 'signup' in sections else 'Top'})
    cart = 'products' in sections
    consts = [const('NAV', nav)] + ([head_const] if head_const else []) + [built[s][0] for s in sections if built[s][0]]
    join_target = 'signup' if 'signup' in sections else 'contact' if 'contact' in sections else 'top'
    components = [c for c in (head_code, wrapper_code, card_code) if c] + [built[s][1].replace('href="#signup"', f'href="#{join_target}"') for s in sections]
    calls = []
    for s in sections:
        comp = PAGE_COMPONENT[s]
        calls.append(f'<{comp} onAdd={{() => setCart(cart + 1)}} />' if s == 'products' else f'<{comp} />')
    cta_target = 'pricing' if 'pricing' in sections else 'signup' if 'signup' in sections else 'contact' if 'contact' in sections else sections[0] if sections[0] not in ('stats', 'logos', 'countdown') else 'top'
    cta_target = {'reviews': 'reviews', 'slider': 'reviews', 'products': 'shop', 'projects': 'work', 'steps': 'how'}.get(cta_target, cta_target)
    cta = {'saas': 'Start free', 'ai': 'Try it free', 'app': 'Get the app', 'food': 'See the menu', 'retail': 'Shop now', 'nonprofit': 'Donate',
           'event': 'Get tickets', 'personal': 'See my work', 'agency': 'See our work', 'travel': 'Book a stay'}.get(site['group'], 'Get in touch')
    canvas = d['canvas']
    particles_code = '''function Particles() {
  const ref = useRef(null);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas.getContext('2d');
    let frame = 0;
    const resize = () => {
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
    };
    resize();
    window.addEventListener('resize', resize);
    const dots = Array.from({ length: 50 }, () => ({ x: Math.random() * canvas.width, y: Math.random() * canvas.height, vx: Math.random() - 0.5, vy: Math.random() - 0.5 }));
    const draw = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--accent');
      for (const d of dots) {
        d.x = (d.x + d.vx + canvas.width) % canvas.width;
        d.y = (d.y + d.vy + canvas.height) % canvas.height;
        ctx.fillRect(d.x, d.y, 2, 2);
      }
      frame = requestAnimationFrame(draw);
    };
    draw();
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener('resize', resize);
    };
  }, []);
  return <canvas ref={ref} className="particles" aria-hidden="true" />;
}'''
    if canvas:
        components.insert(0, particles_code)
    cart_span = '\n        <span className="cart">🛒 {cart}</span>' if cart else ''
    header = 'function Header({ cart }) {' if cart else 'function Header() {'
    header += f'''
  const [open, setOpen] = useState(false);
  return (
    <header>
      <a href="#top" className="logo">
        {site['icon']} {text(site['name'])}
      </a>
      <button type="button" className="menu-button" aria-label="Toggle menu" aria-expanded={{open}} onClick={{() => setOpen(!open)}}>
        ☰
      </button>
      <nav className={{open ? 'open' : ''}}>
        {{NAV.map((link) => (
          <a key={{link.href}} href={{link.href}} onClick={{() => setOpen(false)}}>
            {{link.label}}
          </a>
        ))}}{cart_span}
      </nav>
    </header>
  );
}}'''
    components.append(header)
    lead = text(rng_text(site))
    app = f'''export default function App() {{
{'  const [cart, setCart] = useState(0);' + chr(10) if cart else ''}  return (
    <>
{'      <Particles />' + chr(10) if canvas else ''}      <Header{' cart={cart}' if cart else ''} />
      <main id="top">
        <section className="hero">
          {h1}
          <p className="lead muted">{lead}</p>
          <a className="btn" href="#{cta_target}">
            {cta}
          </a>
        </section>
        {(chr(10) + '        ').join(calls)}
      </main>
      <footer>
        © {{new Date().getFullYear()}} {text(site['name'])}
      </footer>
    </>
  );
}}'''
    jsx = '\n\n'.join(consts) + '\n\n' + '\n\n'.join(components) + '\n\n' + app
    hooks = [h for h in HOOKS if re.search(r'\b' + h + r'\(', jsx)]
    code = '// App.jsx\n' + (f"import {{ {', '.join(hooks)} }} from 'react';\n" if hooks else '') + "import './App.css';\n\n" + jsx + '\n'
    card_rule = {'glass': f'background: color-mix(in srgb, var(--surface) {8 if dark else 70}%, transparent); backdrop-filter: blur(16px); border: 1px solid var(--border);',
                 'outline': 'background: var(--surface); border: 1px solid var(--border);', 'shadow': 'background: var(--surface); box-shadow: 0 12px 32px -12px rgba(0, 0, 0, 0.2);',
                 'brutal': 'background: var(--surface); border: 2px solid var(--text); box-shadow: 6px 6px 0 var(--text);'}[card]
    css = [f''':root {{ --bg: {bg}; --surface: {surface}; --text: {text_color}; --muted: {muted}; --accent: {accent}; --accent2: {accent2}; --border: {border}; --on-accent: {on}; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: {font}; background: var(--bg); color: var(--text); line-height: 1.6; }}
a {{ color: inherit; text-decoration: none; }}
header {{ position: sticky; top: 0; z-index: 10; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; padding: 1rem 5%; backdrop-filter: blur(12px); border-bottom: 1px solid var(--border); }}
nav {{ display: flex; gap: 1.5rem; color: var(--muted); }}
.menu-button {{ display: none; border: 0; background: none; color: inherit; font-size: 1.4rem; }}
@media (max-width: 640px) {{ .menu-button {{ display: block; }} nav {{ display: none; width: 100%; flex-direction: column; gap: 0.75rem; padding-top: 1rem; }} nav.open {{ display: flex; }} }}
section {{ padding: 4rem 5%; max-width: 1100px; margin: auto; }}
.hero {{ text-align: center; padding-top: 6rem; }}
h1 {{ font-size: clamp(2.4rem, 6vw, 4.2rem); line-height: 1.05; letter-spacing: -0.03em; margin: 0 0 1rem;{' font-family: ' + head + ';' if head != font else ''} }}
.muted {{ color: var(--muted); }}
.btn {{ display: inline-block; padding: 0.8rem 1.4rem; border-radius: 999px; border: 0; background: var(--accent); color: var(--on-accent); font-weight: 600; cursor: pointer; }}
.btn.ghost {{ background: none; color: var(--text); border: 1px solid var(--border); }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 1.25rem; }}
.card {{ {card_rule} border-radius: 18px; padding: 1.5rem; }}
footer {{ text-align: center; padding: 2rem; color: var(--muted); }}''']
    if BACKDROPS[backdrop][1]:
        css.append(BACKDROPS[backdrop][1])
    if canvas:
        css.append('.particles { position: fixed; inset: 0; z-index: -1; opacity: 0.5; pointer-events: none; }')
    if cart:
        css.append('.cart { font-weight: 600; color: var(--text); }')
    css += [c for c in (head_css, card_css, wrapper_css) if c]
    seen = set()
    for s in sections:
        piece = built[s][2]
        for rule in piece.split('\n'):
            if rule and rule not in seen:
                seen.add(rule)
                css.append(rule)
    return code, '\n'.join(css) + '\n'


def rng_text(site):
    group, kind = site['group'], site['kind']
    points = site['points']
    if group in SOFTWARE:
        return f'{points[0]}, {points[1].lower() if points[1][1:2].islower() else points[1]} and {points[2].lower() if points[2][1:2].islower() else points[2]}, all in one place.'
    return f'{a_kind(kind).capitalize()} with {points[0].lower() if points[0][1:2].islower() else points[0]} and {points[1].lower() if points[1][1:2].islower() else points[1]}.'


def page_row(site, rng, split):
    group, kind = site['group'], site['kind']
    style = rng.choice(STYLES)
    style_word = rng.choice(style[1])
    d = {'style': style, 'card': rng.choice(CARD_KINDS), 'reveal': rng.random() < 0.5, 'canvas': rng.random() < 0.15}
    d['headline'] = rng.choice(HEADLINES)
    d['headline_parts'] = headline_parts(d['headline'], site, rng)
    generic = fitting_generic(site)
    plain = rng.random() < 0.65 or split == 'validation'
    asked = (rng.choice(generic) if generic and rng.random() < 0.5 else kind) if plain else kind
    if split == 'validation':
        prompt = rng.choice(REACT_PAGE_HELD).format(kind=asked, a=article(asked))
    elif plain:
        prompt = rng.choice(REACT_PAGE_ASKS).format(kind=asked, a=article(asked), style=style_word)
    else:
        prompt = rng.choice(REACT_PAGE_NAMED).format(kind=kind, a=article(kind), name=site['name'], style=style_word)
    if rng.random() < 0.15:
        prompt = prompt.lower()
    built = page_sections(site, rng)
    sections = pick_page_sections(site, rng, built)
    while True:
        code, css = render_page(site, d, sections, built)
        if group == 'personal':
            intro = f"Here is a React {asked} website for a made-up person, {site['name']}. Swap in your own name, text and projects."
        elif plain and asked != kind:
            intro = rng.choice([f"Here is {article(asked)} {asked} website in React, for {a_kind(kind)} I named {site['name']}.",
                                f"This is a React landing page for {article(asked)} {asked}: {a_kind(kind)} called {site['name']}. Change the name and text to make it yours."])
        elif plain:
            intro = rng.choice([f"Here is a React landing page for {a_kind(kind)}. I named it {site['name']}; change the name, text and colors to make it yours.",
                                f"This is a React website for {a_kind(kind)}, using the made-up name {site['name']}."])
        else:
            intro = rng.choice([f"Here is a React website for {site['name']}, {a_kind(kind)}.", f"Here is {site['name']}'s landing page in React."])
        parts = [SECTION_WORDS[s] for s in sections]
        joined = parts[0] if len(parts) == 1 else ', '.join(parts[:-1]) + ' and ' + parts[-1]
        effects = {'gradient': 'a gradient headline', 'shiny': 'a shining headline', 'blur': 'a headline that blurs in word by word', 'typewriter': 'a typing headline',
                   'rotate': 'a rotating word in the headline', 'decrypt': 'a headline that decodes from random letters', 'plain': ''}[d['headline']]
        looks = [x for x in (effects, {'spotlight': 'cards with a mouse spotlight', 'tilt': 'cards that tilt toward the mouse', 'glow': 'cards that glow on hover',
                                       'lift': 'cards that lift on hover', 'plain': ''}[d['card']], 'sections that fade in on scroll' if d['reveal'] else '',
                                'a particles background' if d['canvas'] else '') if x]
        outro = (f"It has {joined}" + (f", with {', '.join(looks[:-1]) + ' and ' + looks[-1] if len(looks) > 1 else looks[0]}" if looks else '') +
                 '. Each section is its own component and the colors are CSS variables in App.css. To run it, create a Vite app with '
                 f"`npm create vite@latest {slug(site['name'])} -- --template react`, replace src/App.jsx and src/App.css with these files, then run `npm install` and `npm run dev`.")
        reply = f"{intro}\n\n```jsx\n{code}```\n\n```css\n/* App.css */\n{css}```\n\n{outro}"
        if len(prompt) + len(reply) <= MAX_CHARACTERS:
            break
        musts = [x for slot in PAGE_PLAN[group][0] for x in slot.split('|')]
        optional = [s for s in sections if s not in musts]
        if optional and len(sections) > 2:
            sections.remove(rng.choice(optional))
        elif d['canvas']:
            d['canvas'] = False
        elif d['reveal']:
            d['reveal'] = False
        elif d['card'] in ('spotlight', 'tilt'):
            d['card'] = 'plain'
        elif d['headline'] not in ('gradient', 'plain'):
            d['headline'] = 'gradient'
            d['headline_parts'] = headline_parts('gradient', site, rng)
        elif len(sections) > 1 and [s for s in sections if s not in musts[:1]]:
            sections.remove([s for s in sections if s not in musts[:1]][-1])
        else:
            return None, []
    return ({'split': split, 'family': 'react-page', 'kind': kind, 'group': group, 'asked': asked, 'language': 'jsx', 'features': sections,
             'design': f"{style[0]}|{d['headline']}|{d['card']}|{int(d['reveal'])}|{int(d['canvas'])}",
             'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': reply}]}, [(code, 'jsx')])


# ---------------------------------------------------------------- HTML to React

def conversion_row(rng):
    kind = rng.choice(['nav', 'counter', 'form', 'cards', 'tabs', 'modal', 'theme'])
    brand = rng.choice(BRANDS)
    if kind == 'nav':
        names = rng.choice(LINK_SETS)
        items = ''.join(f'\n    <li><a href="#{slug(n)}">{n}</a></li>' for n in names)
        html = f'''<nav class="nav">
  <a href="/" class="brand">{brand}</a>
  <button class="menu-btn" onclick="toggleMenu()">Menu</button>
  <ul id="menu" class="links">{items}
  </ul>
</nav>
<script>
  function toggleMenu() {{
    document.getElementById('menu').classList.toggle('open');
  }}
</script>'''
        code = source('Nav', const('links', [{'href': '#' + slug(n), 'label': n} for n in names]) + f'''

export default function Nav() {{
  const [open, setOpen] = useState(false);

  return (
    <nav className="nav">
      <a href="/" className="brand">{brand}</a>
      <button type="button" className="menu-btn" onClick={{() => setOpen(!open)}}>
        Menu
      </button>
      <ul className={{open ? 'links open' : 'links'}}>
        {{links.map((link) => (
          <li key={{link.href}}>
            <a href={{link.href}}>{{link.label}}</a>
          </li>
        ))}}
      </ul>
    </nav>
  );
}}''', False)
        notes = ['`class` becomes `className`.', 'The script that toggled a class on `#menu` becomes an `open` state; React adds the `open` class itself, so no `getElementById` is needed.',
                 'The repeated links come from an array with `map`, and each `<li>` gets a `key`.', '`onclick="toggleMenu()"` becomes `onClick={...}` with a function, not a string.']
    elif kind == 'counter':
        label = rng.choice(['Clicks', 'Likes', 'Score', 'Count'])
        html = f'''<div class="counter">
  <p>{label}: <span id="count">0</span></p>
  <button onclick="change(-1)">-</button>
  <button onclick="change(1)">+</button>
</div>
<script>
  let count = 0;
  function change(step) {{
    count += step;
    document.getElementById('count').textContent = count;
  }}
</script>'''
        code = source('Counter', f'''export default function Counter() {{
  const [count, setCount] = useState(0);
  const change = (step) => setCount((c) => c + step);

  return (
    <div className="counter">
      <p>
        {label}: <span>{{count}}</span>
      </p>
      <button type="button" onClick={{() => change(-1)}}>
        -
      </button>
      <button type="button" onClick={{() => change(1)}}>
        +
      </button>
    </div>
  );
}}''', False)
        notes = ['The global `count` variable becomes state, so React re-renders the number; there is no `textContent` to set by hand.',
                 '`onclick="change(1)"` becomes `onClick={() => change(1)}`: an arrow function, so `change` runs on the click and not during render.', '`class` becomes `className`.']
    elif kind == 'form':
        color = rng.choice(['#4f46e5', '#0f766e', '#be123c'])
        html = f'''<form class="signup" onsubmit="send(event)">
  <label for="email">Email</label>
  <input id="email" type="email" class="field" maxlength="80" required>
  <label for="msg">Message</label>
  <textarea id="msg" rows="4" class="field"></textarea>
  <button type="submit" style="background-color: {color}; margin-top: 12px">Send</button>
  <p id="note"></p>
</form>
<script>
  function send(event) {{
    event.preventDefault();
    document.getElementById('note').textContent = 'Thanks!';
  }}
</script>'''
        code = source('SignupForm', f'''export default function SignupForm() {{
  const [email, setEmail] = useState('');
  const [message, setMessage] = useState('');
  const [note, setNote] = useState('');

  function send(event) {{
    event.preventDefault();
    setNote('Thanks!');
  }}

  return (
    <form className="signup" onSubmit={{send}}>
      <label htmlFor="email">Email</label>
      <input id="email" type="email" className="field" maxLength={{80}} required value={{email}} onChange={{(e) => setEmail(e.target.value)}} />
      <label htmlFor="msg">Message</label>
      <textarea id="msg" rows={{4}} className="field" value={{message}} onChange={{(e) => setMessage(e.target.value)}} />
      <button type="submit" style={{{{ backgroundColor: '{color}', marginTop: 12 }}}}>
        Send
      </button>
      <p>{{note}}</p>
    </form>
  );
}}''', False)
        notes = ['`for` becomes `htmlFor` and `class` becomes `className`.', '`maxlength="80"` becomes `maxLength={80}` and `rows` takes a number.',
                 'The `style` string becomes an object with camelCase names: `{{ backgroundColor: ..., marginTop: 12 }}` (a plain number means pixels).',
                 '`<input>` and `<textarea>` must be closed (`/>`), and they are controlled by state.', 'The note is state instead of a `textContent` change.']
    elif kind == 'cards':
        people = rng.sample(NAMES, 3)
        role = rng.choice(['Designer', 'Engineer', 'Writer', 'Chef', 'Coach'])
        cards = ''.join(f'''
  <div class="card">
    <img src="https://i.pravatar.cc/120?u={slug(p)}" alt="{p}">
    <h3>{p}</h3><br>
    <p class="role">{role}</p>
  </div>''' for p in people)
        html = f'<div class="team">{cards}\n</div>'
        code = source('Team', const('team', [{'name': p, 'role': role, 'photo': f'https://i.pravatar.cc/120?u={slug(p)}'} for p in people]) + '''

export default function Team() {
  return (
    <div className="team">
      {team.map((person) => (
        <div key={person.name} className="card">
          <img src={person.photo} alt={person.name} />
          <h3>{person.name}</h3>
          <br />
          <p className="role">{person.role}</p>
        </div>
      ))}
    </div>
  );
}''', False)
        notes = ['The three copies of the card become one card inside `team.map(...)`, with a `key` for each person.',
                 '`<img>` and `<br>` must close themselves in JSX: `<img ... />`, `<br />`.', '`class` becomes `className`.']
    elif kind == 'tabs':
        tabs_ = rng.choice(TAB_SETS)
        buttons = ''.join(f'\n  <button onclick="showTab(\'{i}\')">{l}</button>' for i, l, _ in tabs_)
        panels = ''.join(f'\n<div id="{i}" class="panel"{" style=" + chr(34) + "display: none" + chr(34) if n else ""}>{c}</div>' for n, (i, l, c) in enumerate(tabs_))
        html = f'''<div class="tabs">{buttons}
</div>{panels}
<script>
  function showTab(id) {{
    document.querySelectorAll('.panel').forEach((p) => {{
      p.style.display = p.id === id ? 'block' : 'none';
    }});
  }}
</script>'''
        code = source('Tabs', const('tabs', [{'id': i, 'label': l, 'content': c} for i, l, c in tabs_]) + '''

export default function Tabs() {
  const [active, setActive] = useState(tabs[0].id);

  return (
    <>
      <div className="tabs">
        {tabs.map((tab) => (
          <button key={tab.id} type="button" onClick={() => setActive(tab.id)}>
            {tab.label}
          </button>
        ))}
      </div>
      {tabs
        .filter((tab) => tab.id === active)
        .map((tab) => (
          <div key={tab.id} className="panel">
            {tab.content}
          </div>
        ))}
    </>
  );
}''', False)
        notes = ['Instead of hiding panels with `style.display`, React keeps the open tab id in state and renders only that panel.',
                 'Buttons and panels come from one `tabs` array, so adding a tab is one new line.', 'Two sibling elements are wrapped in a fragment `<>...</>`, because a component returns one element.']
    elif kind == 'modal':
        html = f'''<button onclick="openModal()">Open</button>
<div id="modal" class="modal" hidden>
  <div class="box">
    <h2>Hello from {brand}</h2>
    <button onclick="closeModal()">Close</button>
  </div>
</div>
<script>
  function openModal() {{ document.getElementById('modal').hidden = false; }}
  function closeModal() {{ document.getElementById('modal').hidden = true; }}
</script>'''
        code = source('ModalDemo', f'''export default function ModalDemo() {{
  const [open, setOpen] = useState(false);

  return (
    <>
      <button type="button" onClick={{() => setOpen(true)}}>
        Open
      </button>
      {{open && (
        <div className="modal">
          <div className="box">
            <h2>Hello from {brand}</h2>
            <button type="button" onClick={{() => setOpen(false)}}>
              Close
            </button>
          </div>
        </div>
      )}}
    </>
  );
}}''', False)
        notes = ['The `hidden` attribute that the script flipped becomes an `open` state, and `{open && (...)}` renders the modal only when it is true.',
                 'The two global functions become `setOpen(true)` and `setOpen(false)`.', '`class` becomes `className`, and the parts are wrapped in a fragment.']
    else:
        html = '''<button id="theme" onclick="toggleTheme()">Dark mode</button>
<script>
  if (localStorage.getItem('theme') === 'dark') document.body.classList.add('dark');
  function toggleTheme() {
    const dark = document.body.classList.toggle('dark');
    localStorage.setItem('theme', dark ? 'dark' : 'light');
  }
</script>'''
        code = source('ThemeButton', '''export default function ThemeButton() {
  const [dark, setDark] = useState(() => localStorage.getItem('theme') === 'dark');

  useEffect(() => {
    document.body.classList.toggle('dark', dark);
    localStorage.setItem('theme', dark ? 'dark' : 'light');
  }, [dark]);

  return (
    <button type="button" onClick={() => setDark(!dark)}>
      {dark ? 'Light mode' : 'Dark mode'}
    </button>
  );
}''', False)
        notes = ['The saved theme becomes the starting state (read once with a function passed to `useState`).',
                 'Changing the page outside the component (the `<body>` class and localStorage) is a side effect, so it goes in `useEffect`, which runs whenever `dark` changes.',
                 'The button text now follows the state.']
    ask = rng.choice(['Convert this HTML to React:', 'turn this into a react component', 'Can you rewrite this in React with hooks?', 'make this html work in react',
                      'Convert to JSX please:', 'How would this look as a React component?'])
    prompt = f'{ask}\n\n```html\n{html}\n```'
    reply = (rng.choice(['Here it is as a React component:', 'Here is the React version:', 'Here is the same thing in React with hooks:']) +
             f'\n\n```jsx\n{code}```\n\nWhat changed:\n' + '\n'.join(f'- {n}' for n in notes))
    return {'split': 'train', 'family': 'react-convert', 'kind': kind, 'language': 'jsx',
            'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': reply}]}, [(code, 'jsx')]


# ---------------------------------------------------------------- questions about React

CONCEPTS = [
    (['What does useState do in React?', 'how does useState work', 'explain useState with an example'],
     '''`useState` gives a function component a value that survives re-renders. It returns the current value and a function to change it; calling that function stores the new value and React renders the component again.

```jsx
import { useState } from 'react';

export default function Toggle() {
  const [on, setOn] = useState(false);
  return <button onClick={() => setOn(!on)}>{on ? 'On' : 'Off'}</button>;
}
```

When the new value depends on the old one, pass a function: `setCount((c) => c + 1)`. Never change state in place (`count++`, `todos.push(...)`); make a new value and pass it to the setter.'''),
    (['What is useEffect for?', 'when does useEffect run', 'explain the useEffect dependency array'],
     '''`useEffect` runs code after React has updated the page: fetching data, timers, subscriptions, or changing things outside React such as `document.title`.

```jsx
useEffect(() => {
  const id = setInterval(() => setSeconds((s) => s + 1), 1000);
  return () => clearInterval(id); // cleanup
}, []);
```

The dependency array decides when it runs:
- no array: after every render;
- `[]`: once, after the first render;
- `[a, b]`: after the first render and whenever `a` or `b` changes.

The function you return is the cleanup. React calls it before the effect runs again and when the component unmounts, so timers and listeners do not pile up.'''),
    (['Why does React need a key in lists?', 'what is the key prop for', 'Warning: Each child in a list should have a unique "key" prop. how do I fix it?'],
     '''React uses `key` to tell list items apart between renders. With a stable key it can keep each item's state and DOM node when the list is reordered, filtered or added to.

```jsx
{todos.map((todo) => (
  <li key={todo.id}>{todo.text}</li>
))}
```

Use an id that belongs to the item. The array index only works for lists that never change order; otherwise typed text or checkboxes can jump to the wrong row.'''),
    (['What is the difference between props and state?', 'props vs state in react'],
     '''- **Props** come from the parent. The component reads them but never changes them.
- **State** belongs to the component. It changes with the setter from `useState`, and each change re-renders the component.

```jsx
function Greeting({ name }) {          // name is a prop
  const [waves, setWaves] = useState(0); // waves is state
  return <button onClick={() => setWaves(waves + 1)}>Hi {name} 👋 {waves}</button>;
}
```

If two components need the same changing value, keep it as state in their common parent and pass it down as props.'''),
    (['How do I pass data from a child component to its parent?', 'how to lift state up in react', 'child to parent communication react'],
     '''Keep the state in the parent and pass a function down; the child calls it with the data.

```jsx
function Parent() {
  const [color, setColor] = useState('blue');
  return (
    <>
      <p>Picked: {color}</p>
      <ColorPicker onPick={setColor} />
    </>
  );
}

function ColorPicker({ onPick }) {
  return ['red', 'green', 'blue'].map((c) => (
    <button key={c} onClick={() => onPick(c)}>{c}</button>
  ));
}
```

This is called lifting state up: the parent owns the value, and children report changes through callbacks.'''),
    (['What is a controlled input in React?', 'controlled vs uncontrolled components', 'why is my react input not typing'],
     '''A controlled input gets its value from state and reports every change:

```jsx
const [name, setName] = useState('');
<input value={name} onChange={(e) => setName(e.target.value)} />
```

If you set `value` without `onChange`, the input looks frozen, because React keeps putting the old value back. An uncontrolled input leaves the value in the DOM (`defaultValue`, read it later with a ref or `FormData`). Controlled inputs are easier to validate and reset; uncontrolled ones are fine for simple forms.'''),
    (['What is the difference between useMemo and useCallback?', 'when should I use useMemo', 'useCallback vs useMemo'],
     '''- `useMemo(() => value, deps)` remembers a computed **value** until a dependency changes.
- `useCallback(fn, deps)` remembers a **function** until a dependency changes. It is the same as `useMemo(() => fn, deps)`.

```jsx
const sorted = useMemo(() => [...items].sort(byPrice), [items]);
const handleSelect = useCallback((id) => setSelected(id), []);
```

Use them when a calculation is slow, or when a child wrapped in `memo` (or an effect) needs the same object or function between renders. For cheap work they add code without making anything faster.'''),
    (['How do I fetch data in React?', 'how to call an api in react', 'fetch data on page load react'],
     '''Fetch in `useEffect`, keep the result, loading and error in state, and cancel the request in the cleanup:

```jsx
const [users, setUsers] = useState([]);
const [error, setError] = useState(null);

useEffect(() => {
  const controller = new AbortController();
  fetch('https://jsonplaceholder.typicode.com/users', { signal: controller.signal })
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.statusText))))
    .then(setUsers)
    .catch((err) => {
      if (err.name !== 'AbortError') setError(err.message);
    });
  return () => controller.abort();
}, []);
```

For bigger apps a data library (TanStack Query, SWR) adds caching and retries.'''),
    (['What is JSX?', 'is jsx html', 'explain jsx'],
     '''JSX is a syntax that lets you write HTML-like markup inside JavaScript. A build tool turns it into function calls that create React elements.

Differences from HTML:
- `className` instead of `class`, `htmlFor` instead of `for`;
- every tag must close: `<img />`, `<br />`;
- `{ }` puts any JavaScript expression in: `<p>{user.name}</p>`;
- `style` takes an object: `style={{ marginTop: 8 }}`;
- events are camelCase and take functions: `onClick={handleClick}`;
- a component returns one element; wrap siblings in a fragment `<>...</>`.'''),
    (['Why does my useEffect run twice?', 'useEffect called twice in development', 'why is my api called two times in react'],
     '''In development, `<StrictMode>` mounts each component, unmounts it and mounts it again, so every effect runs twice. It does this on purpose to find effects without a proper cleanup. It does not happen in a production build.

The fix is a cleanup that undoes the effect, not removing StrictMode:

```jsx
useEffect(() => {
  const controller = new AbortController();
  fetch(url, { signal: controller.signal }).then(/* ... */);
  return () => controller.abort();
}, [url]);
```'''),
    (['How do I conditionally render in React?', 'show something only if a condition is true react', 'if else in jsx'],
     '''Use normal JavaScript inside `{ }`:

```jsx
{isLoggedIn ? <Dashboard /> : <Login />}   // either/or
{error && <p className="error">{error}</p>} // only when true
```

or return early from the component:

```jsx
if (loading) return <Spinner />;
```

Watch out for `{count && <Badge />}`: when `count` is 0, React prints a 0. Write `{count > 0 && <Badge />}` instead.'''),
    (['What is useRef used for?', 'useRef vs useState', 'how to focus an input in react'],
     '''`useRef` holds a value that survives re-renders **without** causing one when it changes. Two common uses:

1. Pointing at a DOM element:

```jsx
const inputRef = useRef(null);
<input ref={inputRef} />
<button onClick={() => inputRef.current.focus()}>Focus</button>
```

2. Keeping a mutable value, such as a timer id or the previous value.

If changing the value should update the screen, use state instead.'''),
    (['How do I avoid prop drilling in React?', 'what is react context', 'when should I use useContext'],
     '''When many levels of components only pass a prop down to reach a deep child, put the value in context instead:

```jsx
const UserContext = createContext(null);

function App() {
  const [user, setUser] = useState({ name: 'Ana' });
  return (
    <UserContext.Provider value={user}>
      <Layout />
    </UserContext.Provider>
  );
}

function Avatar() {
  const user = useContext(UserContext);
  return <span>{user.name}</span>;
}
```

Context suits values many components need (the user, theme, language). Every consumer re-renders when the value changes, so keep fast-changing data elsewhere.'''),
    (["Why doesn't state update right away after setState?", 'console.log shows the old state after setState', 'react state not updating immediately'],
     '''A setter does not change the variable you already have; it asks React for a new render, and the new value appears in that render.

```jsx
function handleClick() {
  setCount(count + 1);
  console.log(count); // still the old value
}
```

React also batches several updates into one render. When the next value depends on the previous one, use the updater form so each call sees the latest value:

```jsx
setCount((c) => c + 1);
setCount((c) => c + 1); // +2 in total
```'''),
    (['How do I start a new React project?', 'create a react app', 'what is the best way to make a react project in 2026'],
     '''Use Vite:

```bash
npm create vite@latest my-app -- --template react
cd my-app
npm install
npm run dev
```

Your components go in `src/` (start with `src/App.jsx`). Use `--template react-ts` for TypeScript. Create React App is no longer maintained, so avoid it for new projects. If you need routing and server rendering from the start, a framework such as Next.js or React Router is the other common choice.'''),
    (['How do I style components in React?', 'css in react', 'inline styles react'],
     '''The usual options:
- a CSS file imported into the component: `import './Card.css';` with `className="card"`;
- CSS Modules: `import styles from './Card.module.css';` then `className={styles.card}`, so class names cannot clash;
- inline styles as objects: `style={{ padding: 16, backgroundColor: 'white' }}`; good for values that change, such as a width from state;
- Tailwind CSS utility classes: `className="p-4 rounded-xl bg-white"`.

Use `className`, not `class`, whichever you pick.'''),
]


def concept_rows():
    rows = []
    for questions, answer in CONCEPTS:
        for q in questions:
            rows.append({'split': 'train', 'family': 'react-question', 'kind': questions[0], 'language': 'text',
                         'messages': [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': answer}]})
    return rows


# ---------------------------------------------------------------- checks

def check_blocks(blocks):
    """esbuild parse (no code runs) plus static checks; returns {index: error}."""
    lines = ''.join(json.dumps({'id': i, 'code': c, 'loader': ext}) + '\n' for i, (c, ext) in enumerate(blocks))
    done = subprocess.run(['node', str(ROOT / 'data/check_jsx.mjs')], input=lines, capture_output=True, text=True, check=True)
    errors = {}
    for line in done.stdout.splitlines():
        r = json.loads(line)
        if not r['ok']:
            errors[r['id']] = r['error']
    for i, (code, ext) in enumerate(blocks):
        problem = static_problem(code)
        if problem:
            errors.setdefault(i, problem)
    return errors


def static_problem(code):
    if '«' in code or '⟦' in code:
        return 'unfilled template'
    imported = set()
    for names in re.findall(r'import\s*\{([^}]*)\}\s*from\s*[\'"]react[\'"]', code):
        imported |= {n.strip().replace('type ', '') for n in names.split(',')}
    for hook in HOOKS:
        if re.search(r'(?<![.\w])' + hook + r'\s*[(<]', code) and hook not in imported and not re.search(r'function\s+' + hook + r'\b', code):
            return f'{hook} used but not imported'
    defined = set(re.findall(r'(?:function|const|class|let)\s+([A-Z]\w*)', code)) | imported
    for tag in set(re.findall(r'(?<![\w.])<([A-Z]\w*)[\s/>.]', code)):  # not TypeScript generics such as useRef<HTMLDivElement>
        if tag not in defined:
            return f'<{tag}> is not defined'
    if re.search(r'<[a-z][^>]*\sclass=', code) or re.search(r'\sonclick=', code) or re.search(r'<label[^>]*\sfor=', code):
        return 'HTML attribute in JSX'
    jsx_maps = len(re.findall(r'\.map\(\s*(?:\([^)]*\)|\w+)\s*=>\s*\(?\s*<', code))  # maps that return JSX
    if jsx_maps > len(re.findall(r'\bkey=', code)):
        return 'map without key'
    if 'export default' not in code:
        return 'no default export'
    return None


def css_balanced(css):
    return css.count('{') == css.count('}')


# ---------------------------------------------------------------- build

def build(seed=2491):
    rng = random.Random(seed)
    every = sites()
    train_sites = [s for s in every if s['kind'] not in HELD_OUT]
    held_sites = [s for s in every if s['kind'] in HELD_OUT]
    rows, blocks, owner = [], [], []
    seen = set()

    def add(row, row_blocks):
        if not row:
            return False
        key = json.dumps(row['messages'], ensure_ascii=False)
        if key in seen:
            return False
        seen.add(key)
        for b in row_blocks:
            blocks.append(b)
            owner.append(len(rows))
        rows.append(row)
        return True

    for split, pool, wanted in (('train', train_sites, PAGES), ('validation', held_sites, VALIDATION_PAGES)):
        made = 0
        while made < wanted:
            site = rng.choice(pool)
            if split == 'train' and site['group'] not in SOFTWARE and rng.random() < 0.3:
                site = rng.choice([s for s in pool if s['group'] in SOFTWARE])
            made += add(*page_row(site, rng, split))
    for split, wanted in (('train', COMPONENTS), ('validation', VALIDATION_COMPONENTS)):
        made = 0
        while made < wanted:
            made += add(*component_row(rng, split))
    made = 0
    while made < FOLLOW_UPS:
        made += add(*follow_up_row(rng))
    made = 0
    while made < CONVERSIONS:
        made += add(*conversion_row(rng))
    for row in concept_rows():
        add(row, [])
    errors = check_blocks(blocks)
    bad_rows = collections.defaultdict(list)
    for i, error in errors.items():
        bad_rows[owner[i]].append(error)
    for r in rows:
        for css in re.findall(r'```css\n(.*?)```', r['messages'][-1]['content'], re.S):
            if not css_balanced(css):
                bad_rows[rows.index(r)].append('unbalanced CSS')
    if bad_rows:
        sample = list(bad_rows.items())[:8]
        for i, errs in sample:
            print('BROKEN', rows[i]['family'], rows[i]['kind'], rows[i]['language'], errs[:2], file=sys.stderr)
        raise SystemExit(f'{len(bad_rows)} rows have broken code')
    return rows, len(blocks)


if __name__ == '__main__':
    rows, checked = build()
    destination = ROOT / 'data/react-v1.jsonl'
    line = lambda r: json.dumps(r, ensure_ascii=False).replace('\u2028', '\\u2028').replace('\u2029', '\\u2029') + '\n'
    destination.write_text(''.join(line(r) for r in rows), encoding='utf-8')
    train = [r for r in rows if r['split'] == 'train']
    sizes = sorted(sum(len(m['content']) for m in r['messages']) for r in rows)
    print(f'{destination}: {len(train):,} training rows, {len(rows) - len(train)} validation; {checked:,} code blocks parsed by esbuild, all fine')
    print(f'characters median {sizes[len(sizes) // 2]:,}, longest {sizes[-1]:,}')
    print('families:', dict(collections.Counter(r['family'] for r in train).most_common()))
    print('languages:', dict(collections.Counter(r['language'] for r in train).most_common()))
    print('widgets:', dict(collections.Counter(r['kind'] for r in train if r['family'] == 'react-component').most_common()))
    print('page designs:', len({r['design'] for r in train if r['family'] == 'react-page'}), 'kinds:', len({r['kind'] for r in train if r['family'] == 'react-page'}))
