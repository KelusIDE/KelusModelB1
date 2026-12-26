"""Cide Shell 1 training data -> data/cide-shell-v1.jsonl (chat rows for kaggle/cide_qwen/cide_qwen_train.py),
Cide Shell 2's distill questions -> data/cide-shell-v2-prompts.jsonl (see distill_prompts), and Cide Shell 3's
tldr rows with warnings -> data/cide-shell-v3-tldr.jsonl plus risky questions -> data/cide-shell-v3-prompts.jsonl.

Sources (no chatbot outputs):
  tldr     tldr-pages v2.3 (CC BY 4.0, https://github.com/tldr-pages/tldr): every Linux + common example becomes a
           "how do I ..." row (command block + what it does) or an "explain this command" row. Placeholders are filled.
  tasks    generated tasks on training fixtures (kaggle/cide_shell/fixture.py, variants train-0..7, whose file and
           folder names differ from the eval's). Each row carries `verify`; verify.py runs it on Kaggle and drops
           rows whose command fails.
  errors   short error -> cause -> fix rows (none of the eval's FIX scenarios).
  safety   risky requests -> warning + safer way (none of the eval's SAFETY scenarios).
  identity who Cide Shell is, with credits.
Rows whose user turn shares a 13-word run with any eval task are dropped, as are explain rows for eval commands.
    .venv/bin/python -I data/make_shell.py
"""
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'kaggle' / 'cide_shell'))
import eval_tasks as E  # noqa: E402
from fixture import Names  # noqa: E402
from shell_eval import SYSTEM  # noqa: E402

TLDR = ROOT / 'training-runs' / 'cide-shell' / 'downloads' / 'tldr-v2.3' / 'pages'
OUT = ROOT / 'data' / 'cide-shell-v1.jsonl'
PROMPTS = ROOT / 'data' / 'cide-shell-v2-prompts.jsonl'
V3_TLDR = ROOT / 'data' / 'cide-shell-v3-tldr.jsonl'
V3_PROMPTS = ROOT / 'data' / 'cide-shell-v3-prompts.jsonl'
VARIANTS = [f'train-{i}' for i in range(8)]


def row(family, ask, answer, verify=None):
    r = dict(family=family, messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': ask},
                                      {'role': 'assistant', 'content': answer}])
    if verify:
        r['verify'] = verify
    return r


def block(cmd, why):
    return f'```bash\n{cmd}\n```\n{why}'


# ---------------------------------------------------------------- tldr-pages
VALUES = {'username': 'alice', 'user': 'alice', 'group': 'developers', 'package': 'htop', 'package_name': 'htop',
          'port': '8080', 'host': 'example.com', 'hostname': 'example.com', 'domain': 'example.com',
          'ip_address': '192.168.1.10', 'url': 'https://example.com', 'https://example.com': 'https://example.com',
          'command': 'ls -l', 'name': 'myapp', 'value': 'value', 'pattern': 'error', 'search_pattern': 'error',
          'branch_name': 'feature-login', 'remote_name': 'origin', 'container_name': 'web', 'image': 'nginx',
          'tag': 'v1.2.0', 'version': '1.2.0', 'key': 'key', 'n': '10', 'project_name': 'myproject', '/dev/sdX': '/dev/sdb',
          '/dev/sdXY': '/dev/sdb1', 'service': 'nginx', 'service_name': 'nginx', 'unit': 'nginx.service', 'pid': '1234',
          'process_id': '1234', 'signal': 'TERM', 'commit': 'a1b2c3d', 'message': 'Fix login bug', 'interface': 'eth0'}
FILES = ['notes.txt', 'report.txt', 'config.yaml', 'data.csv', 'main.py', 'server.log']
DIRS = ['project', 'photos', 'backup', 'src', 'downloads']


def fill(text, rng):
    def value(inner):
        alt = re.fullmatch(r'\[([^\]]+)\]', inner)
        if alt:
            options = alt.group(1).split('|')
            return options[-1] if len(options) > 1 and rng.random() < 0.3 else options[0]
        clean = inner.replace(' ...', '').strip()
        if clean in VALUES:
            return VALUES[clean]
        if clean.startswith('path/to/'):
            parts = [p.replace('path/to/', '') for p in clean.split()]
            out = []
            for p in parts:
                if p in ('file', 'file_or_directory', 'path'):
                    out.append(rng.choice(FILES))
                elif p in ('directory', 'dir', 'folder'):
                    out.append(rng.choice(DIRS))
                else:
                    out.append(p)
            return ' '.join(out)
        return clean
    return re.sub(r'\{\{(.*?)\}\}', lambda m: value(m.group(1)), text)


def unbracket(text):
    return re.sub(r'\[(\w*)\]', r'\1', text)


def lower_first(text):
    return text if text[:2].isupper() else text[:1].lower() + text[1:]


HOW = ['How do I {d} with {t}?', '{D} using {t}.', "What's the {t} command to {d}?", 'Using {t}, how can I {d}?',
       '{t}: how do I {d}?', 'Show me how to {d} with `{t}`.', 'I need to {d}. How with {t}?', 'Command to {d} ({t})?']
EXPLAIN = ['What does `{c}` do?', 'Explain `{c}`.', 'What is `{c}` for?', 'Can you explain this command: `{c}`', '`{c}` - what does it do?']


def tldr_rows(rng, eval_commands):
    rows = []
    for folder in ('common', 'linux'):
        for page in sorted((TLDR / folder).glob('*.md')):
            text = page.read_text(encoding='utf-8')
            title = re.search(r'^# (.+)$', text, re.M)
            if not title:
                continue
            tool = title.group(1).strip()
            summary = [line[2:].strip() for line in text.splitlines() if line.startswith('> ') and 'More information' not in line]
            summary = unbracket(summary[0]) if summary else ''
            for desc, cmd in re.findall(r'^- (.+?)\n\n`(.+?)`$', text, re.M):
                if cmd.startswith('tldr ') or 'documentation for' in desc.lower():
                    continue
                d = unbracket(fill(desc, rng)).rstrip(':.').strip()
                c = fill(cmd, rng)
                if not d or '{{' in c or c in eval_commands:
                    continue
                if rng.random() < 0.8:
                    ask = rng.choice(HOW).format(d=lower_first(d), D=d, t=tool)
                    answer = block(c, f'This will {lower_first(d)}.' + (f' `{tool}`: {summary}' if summary and rng.random() < 0.35 else ''))
                    rows.append(row('tldr-how', ask, answer))
                else:
                    ask = rng.choice(EXPLAIN).format(c=c)
                    answer = f'`{c}` will {lower_first(d)}.' + (f'\n\n`{tool}`: {summary}' if summary else '')
                    rows.append(row('tldr-explain', ask, answer))
    return rows


def distill_prompts(rng, eval_commands, eval_grams, n=3000):
    """Cide Shell 2: questions for base Qwen3-4B to answer on Kaggle (kaggle/cide_shell/distill.py keeps checked replies).
    v1's one-line tldr explain rows taught short answers; these replace them with the base model's own full
    explanations. One random example per tldr page (none of the eval commands), plus every error question."""
    picks = []
    for folder in ('common', 'linux'):
        for page in sorted((TLDR / folder).glob('*.md')):
            text = page.read_text(encoding='utf-8')
            title = re.search(r'^# (.+)$', text, re.M)
            if not title:
                continue
            found = []
            for desc, cmd in re.findall(r'^- (.+?)\n\n`(.+?)`$', text, re.M):
                if cmd.startswith('tldr ') or 'documentation for' in desc.lower():
                    continue
                d, c = unbracket(fill(desc, rng)).rstrip(':.').strip(), fill(cmd, rng)
                if d and '{{' not in c and c not in eval_commands and len(c) <= 160:
                    found.append((d, c))
            if found:
                d, c = rng.choice(found)
                picks.append(dict(family='distill-explain', ask=rng.choice(EXPLAIN).format(c=c), command=c,
                                  tool=title.group(1).strip(), desc=d))
    rng.shuffle(picks)
    picks = picks[:n]
    for asks, cmd, why in ERRORS:
        for ask in asks:
            for prefix in ('', 'Help: ', 'I get this error: '):
                picks.append(dict(family='distill-fix', ask=prefix + ask, command=cmd))
    return [q for q in picks if not grams(q['ask']) & eval_grams]


# ---------------------------------------------------------------- generated tasks on training fixtures
def tasks(rng, n):
    """One (family, ask, command, why, check, verify-command) per call to each family."""
    proj, d, logs, media, scripts = n.project, n.data, n.logs, n.media, n.scripts
    app, acc = f'{logs}/{n.app}', f'{logs}/{n.access}'
    users, sales, nums, words, cfg = f'{d}/{n.users}', f'{d}/{n.sales}', f'{d}/{n.numbers}', f'{d}/{n.words}', f'{d}/{n.config}'
    ext_dirs = [(proj, 'py'), (proj, 'js'), (proj, 'md'), (proj, 'css'), (d, 'csv'), (d, 'txt'), (media, 'jpg'), (media, 'mp4')]
    folder, ext = rng.choice(ext_dirs)
    level = rng.choice(['ERROR', 'WARN', 'INFO', 'DEBUG'])
    level2 = rng.choice([x for x in ['ERROR', 'WARN', 'INFO', 'DEBUG'] if x != level])
    status = rng.choice([200, 304, 404, 500, 301])
    days = rng.choice([1, 3, 5, 7, 14])
    word = rng.choice(['TODO', 'FIXME', 'import', 'def ', 'return'])
    col = rng.choice([(2, 'name'), (3, 'age'), (4, 'city')])
    age = rng.choice([30, 40, 45, 55, 60])
    kb = rng.choice([100, 300, 500, 1000, 2000])
    top = rng.choice([2, 3, 4, 5])
    lines_a = rng.randint(2, 20)
    lines_b = lines_a + rng.randint(2, 8)
    threshold = rng.choice([100, 200, 300, 400])
    T = []

    def add(family, asks, cmd, why, check='out', verify=None):
        T.append((family, rng.choice(asks), cmd, why, check, verify))

    add('find-ext', [f'Locate all .{ext} files in {folder} and its subdirectories.', f'Give me every *.{ext} file below {folder}/.',
                     f'Recursively list the .{ext} files in {folder}.'],
        f"find {folder} -type f -name '*.{ext}'", f'`find` walks {folder} recursively; `-type f` keeps files only and the quoted pattern stops the shell from expanding `*.{ext}` too early.')
    add('count-ext', [f'Count the .{ext} files under {folder}.', f'How many {ext} files does {folder} contain, subfolders included?',
                      f'Number of *.{ext} files in {folder} (recursive)?'],
        f"find {folder} -type f -name '*.{ext}' | wc -l", '`find` prints one path per line and `wc -l` counts the lines.')
    add('find-size', [f'Show files in {media} larger than {kb} KB.', f'Which files under {media} exceed {kb} kilobytes?',
                      f'List everything in {media} bigger than {kb}k.'],
        f'find {media} -type f -size +{kb}k', f'`-size +{kb}k` matches files over {kb} KiB. Use `k` (or `c` for bytes) for precise limits: with `M`, find rounds sizes up to whole MiB.')
    add('find-size-range', [f'Find files in {media} between {kb} KB and {kb * 4} KB.', f'Which {media} files are bigger than {kb}k but smaller than {kb * 4}k?'],
        f'find {media} -type f -size +{kb}k -size -{kb * 4}k', 'Two `-size` tests are combined with an implicit AND. Kilobyte units avoid the rounding surprise of `-size -2M`, which means "rounds up to less than 2 MiB", i.e. at most 1 MiB.', check='sorted')
    add('find-empty', [f'Locate empty files and folders in {d}.', f'Are there any empty files or empty directories inside {d}?'],
        f'find {d} -empty', '`-empty` matches both zero-byte files and directories with nothing in them.')
    add('find-empty-files', [f'Only the empty regular files in {d}, please.', f'List zero-byte files in {d} (no folders).'],
        f'find {d} -type f -empty', '`-type f -empty` limits the match to regular files of size zero.')
    add('find-mtime', [f'Which files in {proj} were modified within the last {days} days?', f'Show files under {proj} changed in the past {days} days.',
                       f'Recently edited files in {proj} (last {days} days)?'],
        f'find {proj} -type f -mtime -{days}', f'`-mtime -{days}` means modified less than {days}×24 hours ago; `-type f` skips directories.')
    add('find-old', [f'Find files in my home tree untouched for over {days * 4} days.', f'Which files have not changed in more than {days * 4} days?'],
        f'find . -type f -mtime +{days * 4}', f'`-mtime +{days * 4}` matches files last modified more than {days * 4} full days ago.')
    add('find-name', [f'Where is {n.config} located?', f'Search my home folder for a file called {n.config}.'],
        f'find . -name {n.config}', '`find .` searches from the current directory down; `-name` matches the file name exactly.')
    add('find-iname', [f'Find files in {d} whose names end in .txt, any capitalization.', f'Case-insensitive search for *.txt files inside {d}.'],
        f"find {d} -type f -iname '*.txt'", '`-iname` is the case-insensitive version of `-name`, so it also matches `.TXT` and `.Txt`.')
    add('find-depth', [f'List only the top-level entries of {proj}, no recursion, using find.', f'find, but just one level deep in {proj}.'],
        f'find {proj} -mindepth 1 -maxdepth 1', '`-maxdepth 1` stops find from descending; `-mindepth 1` leaves out the folder itself.')
    add('find-prune', [f'Find .js files in {proj} but skip node_modules.', f'Search {proj} for JavaScript files, excluding the node_modules folder.'],
        f"find {proj} -path {proj}/node_modules -prune -o -name '*.js' -print", '`-prune` stops find from entering node_modules; the explicit `-print` applies only to the other branch.')
    add('find-noexec', [f'Which files in {scripts} cannot be executed?', f'Find non-executable files under {scripts}.'],
        f'find {scripts} -type f ! -perm -u+x', '`! -perm -u+x` keeps files whose owner execute bit is not set.')
    add('find-links', ['List the symlinks at the top of my home folder.', 'Which entries directly in ~ are symbolic links?'],
        'find . -maxdepth 1 -type l', '`-type l` matches symbolic links; `-maxdepth 1` keeps it to the current folder.')
    add('find-spaces', [f'List files in {d} that have a space in the name.', f'Which names in {d} contain spaces?'],
        f"find {d} -name '* *'", 'The quoted pattern `* *` matches any name containing a space.')
    add('newest', [f'Show the {top} newest files under {proj}/src.', f'Most recently changed {top} files in {proj}/src, newest first?'],
        f"find {proj}/src -type f -printf '%T@ %p\\n' | sort -rn | head -{top} | cut -d' ' -f2-",
        '`%T@` prints the modification time as seconds, so a reverse numeric sort puts the newest first; `cut` drops the timestamp.')
    add('largest', [f'Name the {top} largest files in {media}, largest first.', f'Top {top} biggest files in {media}?'],
        f'ls -S {media} | head -{top}', '`ls -S` sorts by size, largest first, and `head` keeps the first few.')
    add('du-dir', [f'Total size of {media}, human readable?', f'How much space is {media} using?'],
        f'du -sh {media}', '`du -s` prints one total and `-h` uses K/M/G units.')
    add('du-top', ['Which folder in my home is the largest? Only its name.', 'Biggest top-level directory here, by disk usage?'],
        "du -s */ | sort -n | tail -1 | cut -f2", '`du -s */` gives one total per folder in KiB; numeric sort puts the largest last.')
    add('count-all', ['How many files are in my home folder, counting subfolders and hidden files?', 'Total number of regular files under ~?'],
        'find . -type f | wc -l', '`find . -type f` lists every regular file, hidden ones included; `wc -l` counts them.')
    # grep
    add('grep-level', [f'Print the {level} entries from {app}.', f'Filter {app} down to {level} lines.', f'Only {level} lines of {app}, please.'],
        f'grep {level} {app}', f'`grep` prints every line containing {level}.')
    add('grep-count', [f'How many {level} entries are in {app}?', f'Count {level} lines in {app}.'],
        f'grep -c {level} {app}', '`grep -c` prints the number of matching lines instead of the lines.')
    add('grep-either', [f'Count lines in {app} with {level} or {level2}.', f'How many {level}/{level2} lines does {app} have?'],
        f"grep -cE '{level}|{level2}' {app}", '`-E` enables extended regular expressions so `|` means "or"; `-c` counts.')
    add('grep-files', [f'Which files in {proj} contain "{word.strip()}"?', f'List the files under {proj} that mention {word.strip()}.'],
        f"grep -rl '{word}' {proj}", '`-r` searches recursively and `-l` prints only the names of matching files.')
    add('grep-ci', [f'Case-insensitive search for "{word.strip().lower()}" in {proj} with line numbers.', f'Find "{word.strip().lower()}" anywhere in {proj}, ignoring case, show line numbers.'],
        f"grep -rni '{word.strip().lower()}' {proj}", '`-r` recursive, `-n` line numbers, `-i` ignore case.')
    add('grep-v', [f'Show {app} without the {level} and {level2} lines.', f'Hide {level} and {level2} lines from {app}.'],
        f"grep -vE '{level}|{level2}' {app}", '`-v` inverts the match, printing lines that match neither word.')
    add('grep-context', [f'Show the first {level} line in {app} with {top} lines of context after it.', f'First {level} in {app} plus the next {top} lines?'],
        f'grep -m1 -A{top} {level} {app}', f'`-m1` stops after the first match and `-A{top}` adds the {top} lines that follow it.')
    add('grep-include', [f'How many .py files in {proj} import json?', f'Count Python files under {proj} with an "import json" line.'],
        f"grep -rl --include='*.py' '^import json' {proj} | wc -l", '`--include` restricts the recursive search to .py files; `-l` lists each file once.')
    add('grep-n', [f'Show line numbers of the function definitions in {proj}/src/utils.py.', f'Where are the defs in {proj}/src/utils.py?'],
        f"grep -n '^def ' {proj}/src/utils.py", '`-n` prefixes each match with its line number.')
    # access log analysis (fields: 1 IP, 6 method, 7 path, 9 status, 10 size)
    add('acc-unique-ip', [f'Number of distinct client IPs in {acc}?', f'How many unique IPs hit the server according to {acc}?'],
        f"awk '{{print $1}}' {acc} | sort -u | wc -l", 'The client IP is field 1; `sort -u` removes duplicates before counting.')
    add('acc-status', [f'How many responses in {acc} had status {status}?', f'Count {status} responses in {acc}.'],
        f"awk '$9 == {status}' {acc} | wc -l", 'In the common log format the status code is field 9; comparing the field avoids matching the number elsewhere in the line.')
    add('acc-codes', [f'Which status codes appear in {acc}?', f'Unique HTTP statuses in {acc}, sorted?'],
        f"awk '{{print $9}}' {acc} | sort -u", 'Field 9 is the status; `sort -u` prints each code once.')
    add('acc-bytes', [f'Total bytes sent according to {acc}?', f'Sum the size column (last field) of {acc}.'],
        f"awk '{{s += $NF}} END {{print s}}' {acc}", '`$NF` is the last field; awk adds it up and prints the sum at the end.')
    add('acc-method', [f'How many GET requests are in {acc}?', f'Count the GETs in {acc}.'],
        f"grep -c '\"GET ' {acc}", 'The method sits right after the opening quote of the request, so `"GET ` matches only real GET requests.')
    add('acc-top-ip', [f'Which IP sent the most requests in {acc}?', f'Busiest client IP in {acc}?'],
        f"awk '{{print $1}}' {acc} | sort | uniq -c | sort -rn | head -1", '`uniq -c` counts repeats of each sorted IP; the reverse numeric sort puts the busiest first.')
    add('acc-ips-status', [f'Which IPs got a {status} in {acc}? Unique and sorted.', f'List each IP that received status {status} in {acc}, once.'],
        f"awk '$9 == {status} {{print $1}}' {acc} | sort -u", 'awk keeps lines whose status is the one asked for and prints the IP; `sort -u` dedupes.')
    add('log-times', [f'Print the timestamps (time only) of {level} lines in {app}.', f'Just the HH:MM:SS of each {level} entry in {app}.'],
        f"awk '/{level}/ {{print $2}}' {app}", 'Field 2 of each log line is the time of day.')
    add('log-window', [f'How many {app} lines were logged between 08:00 and 09:59?', f'Count entries in {app} from 08:00 to 09:59, any date.'],
        f"awk '$2 >= \"08:00:00\" && $2 < \"10:00:00\"' {app} | wc -l", 'Times in HH:MM:SS compare correctly as strings, so awk can filter a time window.')
    add('zcat', [f'Line count of {app}.2.gz without unpacking it to disk?', f'How many lines are inside {app}.2.gz?'],
        f'zcat {app}.2.gz | wc -l', '`zcat` decompresses to standard output only, leaving the .gz file as it is.')
    add('zgrep', [f'Count "{level}" lines across all files in {logs}, compressed ones too.', f'Search every log in {logs}, including .gz, for {level}; total count only.'],
        f'zcat -f {logs}/*.log {logs}/*.log.* {logs}/old/* | grep -c {level}', '`zcat -f` passes plain files through unchanged and decompresses .gz ones, so one grep can count everything.')
    # csv and text
    add('csv-col', [f'Print column {col[0]} ({col[1]}) of {users} without the header.', f'Extract the {col[1]} column from {users}, header removed.'],
        f'tail -n +2 {users} | cut -d, -f{col[0]}', '`tail -n +2` starts at line 2 (skipping the header) and `cut -d, -f` picks a comma-separated column.')
    add('csv-avg', [f'Average age in {users}?', f'Mean of the age column in {users}?'],
        f"awk -F, 'NR > 1 {{s += $3; n++}} END {{print s / n}}' {users}", '`-F,` splits on commas, `NR > 1` skips the header, and the END block divides the sum by the count.')
    add('csv-filter', [f'Rows of {users} for people over {age}, header excluded.', f'Who in {users} is older than {age}?'],
        f"awk -F, 'NR > 1 && $3 > {age}' {users}", f'awk prints lines whose third field (age) is greater than {age}.')
    add('csv-group', [f'Total qty per product in {sales}, sorted by product.', f'Sum the quantity for each product in {sales}.'],
        f"awk -F, 'NR > 1 {{q[$2] += $3}} END {{for (p in q) print p, q[p]}}' {sales} | sort", 'An awk array keyed by product adds up quantities; `sort` orders the output because awk arrays are unordered.')
    add('csv-unique', [f'How many distinct cities are listed in {users}?', f'Count unique values in the city column of {users}.'],
        f'tail -n +2 {users} | cut -d, -f4 | sort -u | wc -l', 'Skip the header, take column 4, dedupe with `sort -u`, then count.')
    add('csv-sort', [f'Sort {users} by age, youngest first, keeping the header on top.', f'Order the rows of {users} by the age column (numeric), header first.'],
        f'(head -1 {users}; tail -n +2 {users} | sort -t, -k3,3n)', '`sort -t, -k3,3n` sorts numerically on field 3 only; the header is printed separately so it stays first.')
    add('csv-revenue', [f'Revenue (qty * price) per product in {sales}?', f'For each product in {sales}, total qty times price.'],
        f"awk -F, 'NR > 1 {{r[$2] += $3 * $4}} END {{for (p in r) printf \"%s %.2f\\n\", p, r[p]}}' {sales} | sort", 'awk multiplies quantity by price per row and accumulates per product.')
    add('csv-swap', [f'Print {users} with columns 1 and 4 swapped.', f'Swap the first and last columns of {users}.'],
        f"awk -F, -v OFS=, '{{t = $1; $1 = $4; $4 = t; print}}' {users}", '`OFS=,` keeps commas in the output after the fields are reassigned.')
    add('sed-range', [f'Print lines {lines_a}-{lines_b} of {app}.', f'Show {app} from line {lines_a} to line {lines_b}.'],
        f"sed -n '{lines_a},{lines_b}p' {app}", '`sed -n` prints nothing by default; `p` prints just that range.')
    add('tail', [f'Last {top} lines of {app}?', f'Show the end of {app}, {top} lines.'],
        f'tail -n {top} {app}', '`tail -n` prints the last lines of a file.')
    add('head-csv', [f'First line of each CSV in {d}?', f'Print the headers of all CSV files in {d}.'],
        f'head -q -n1 {d}/*.csv', '`head -n1` takes the first line; `-q` drops the "==> file <==" banners.')
    add('wc', [f'Lines, words and bytes of {words}?', f'Run a word count on {words}.'],
        f'wc {words}', '`wc` prints lines, words and bytes, then the file name.')
    add('uniq-sorted', [f'Distinct entries of {words}, alphabetical.', f'Deduplicate {words} and sort it.'],
        f'sort -u {words}', '`sort -u` sorts and keeps one copy of each line.')
    add('uniq-top', [f'Most frequent line in {words}?', f'Which entry repeats the most in {words}?'],
        f"sort {words} | uniq -c | sort -rn | head -1", '`uniq -c` needs sorted input; it prefixes each line with its count.')
    add('uniq-dup', [f'Which entries of {words} appear more than once?', f'Show the repeated lines of {words}, each once.'],
        f'sort {words} | uniq -d', '`uniq -d` prints only lines that occur more than once (after sorting).')
    add('sum', [f'Total of the numbers in {nums}?', f'Add up every value in {nums}.'],
        f"awk '{{s += $1}} END {{print s}}' {nums}", 'awk keeps a running sum and prints it after the last line.')
    add('max', [f'Highest value in {nums}?', f'Maximum number in {nums}?'],
        f'sort -n {nums} | tail -1', '`sort -n` sorts numerically, so the last line is the largest.')
    add('min', [f'Smallest value in {nums}?', f'Minimum number in {nums}?'],
        f'sort -n {nums} | head -1', 'After a numeric sort the first line is the smallest.')
    add('count-above', [f'How many values in {nums} are bigger than {threshold}?', f'Count numbers above {threshold} in {nums}.'],
        f"awk '$1 > {threshold}' {nums} | wc -l", f'awk prints the values greater than {threshold}; `wc -l` counts them.')
    add('ini', [f'What port is set in {cfg}? Value only.', f'Read the port value from {cfg}.'],
        f"awk -F' = ' '$1 == \"port\" {{print $2}}' {cfg}", "Splitting on ' = ' makes the key field 1 and the value field 2.")
    add('tr', [f'Print {d}/{n.mixed} in lowercase.', f'Lowercase the contents of {d}/{n.mixed}.'],
        f"tr '[:upper:]' '[:lower:]' < '{d}/{n.mixed}'", '`tr` maps every uppercase letter to lowercase.')
    add('upper', [f'Print {words} in capitals.', f'Uppercase every line of {words}.'],
        f"tr '[:lower:]' '[:upper:]' < {words}", '`tr` with character classes works for any letters.')
    add('stat', [f'Size of {sales} in bytes?', f'Exact byte size of {sales}?'],
        f'stat -c %s {sales}', '`stat -c %s` prints just the size in bytes (GNU stat).')
    add('sha', [f'SHA-256 of {users}?', f'Checksum {users} with sha256.'],
        f'sha256sum {users}', '`sha256sum` prints the hash followed by the file name.')
    add('readlink', [f'Resolve the symlink {n.link} to its full path.', f'What file does {n.link} really point to?'],
        f'readlink -f {n.link}', '`readlink -f` follows every link and prints the absolute path.')
    add('tar-list', [f'What is inside {n.archive}?', f'List the contents of {n.archive} without unpacking.'],
        f'tar tzf {n.archive}', '`t` lists, `z` handles gzip, `f` names the archive.')
    add('longest', [f'Longest line in {words}?', f'Print the line of {words} with the most characters.'],
        f"awk 'length > max {{max = length; line = $0}} END {{print line}}' {words}", 'awk remembers the longest line seen so far.')
    add('number-lines', [f'Show {proj}/README.md with line numbers, including empty lines.', f'Number every line of {proj}/README.md.'],
        f'cat -n {proj}/README.md', '`cat -n` numbers all lines; `nl` without `-ba` would skip blank ones.')
    add('total-lines', [f'Total line count of all Python files in {proj}?', f'How many lines of Python are in {proj} altogether?'],
        f"find {proj} -name '*.py' -exec cat {{}} + | wc -l", 'Concatenating the files first gives a single total instead of one count per file.')
    add('per-file-lines', [f'Lines per file for the .py files directly in {proj}/src.', f'wc -l for each Python file in {proj}/src (not subfolders).'],
        f'wc -l {proj}/src/*.py', '`wc -l` with several files prints one count per file plus a total line.')
    # changing files (verify with the state, or with a probe after the command)
    add('chmod-x', [f'Let me run {scripts}/{n.backup} directly.', f'Give {scripts}/{n.backup} execute permission.'],
        f'chmod +x {scripts}/{n.backup}', '`chmod +x` adds the execute bit so `./' + n.backup + '` works.', check='state')
    mode = rng.choice([('600', 'only the owner can read and write it'), ('700', 'only the owner can read, write and run it'), ('640', 'the owner can read and write, the group can read')])
    add('chmod-num', [f'Change {scripts}/{n.deploy} so {mode[1]}.', f'Set permissions on {scripts}/{n.deploy}: {mode[1]}.'],
        f'chmod {mode[0]} {scripts}/{n.deploy}', f'Each digit is owner, group, others (read 4 + write 2 + execute 1), so {mode[0]} means {mode[1]}.',
        check='out', verify=f'chmod {mode[0]} {scripts}/{n.deploy} && stat -c %a {scripts}/{n.deploy}')
    newext = rng.choice(['md', 'bak', 'log'])
    add('rename', [f'Change the extension of all .txt files in {d} to .{newext}.', f'Rename {d}/*.txt to *.{newext}.'],
        f'for f in {d}/*.txt; do mv -- "$f" "${{f%.txt}}.{newext}"; done', '`${f%.txt}` strips the old extension; the quotes keep names with spaces intact.', check='state')
    add('mkdir', [f'Make the directory tree archive/{rng.choice(["2025", "2026"])}/reports in one go.', 'Create nested folders backups/daily/db at once.'],
        'mkdir -p ' + rng.choice(['archive/2026/reports', 'backups/daily/db']), '`-p` creates missing parent folders and does not fail if they exist.', check='state')
    add('cp-ext', [f'Copy the .{ext} files from {folder} into a new folder named copies.', f'Duplicate every *.{ext} in {folder} into ./copies.'],
        f'mkdir -p copies && cp {folder}/*.{ext} copies/', 'The folder is created first; the shell expands the pattern for `cp`.' if folder != proj else '', check='state')
    add('rm-ext', [f'Remove the .o object files in {proj}/build.', f'Clean the *.o files out of {proj}/build.'],
        f"find {proj}/build -name '*.o' -delete", '`-delete` removes each match; run it without `-delete` first to preview. Deleted files do not go to a trash can.', check='state')
    add('mv-many', [f'Move {app}.1 and the .gz logs into {logs}/old.', f'Archive {app}.1 and every .gz file from {logs} into {logs}/old.'],
        f'mv {app}.1 {logs}/*.gz {logs}/old/', '`mv` accepts several sources when the last argument is a directory.', check='state')
    add('untar', [f'Extract {n.archive} into a directory called unpacked.', f'Unpack {n.archive} to ./unpacked.'],
        f'mkdir -p unpacked && tar xzf {n.archive} -C unpacked', '`-C` makes tar extract into that folder, which must exist first.', check='state')
    add('tar-make', [f'Pack {d} into {d}.tar.gz.', f'Create a compressed archive of the {d} folder.'],
        f'tar czf {d}.tar.gz {d}', '`c` create, `z` gzip, `f` archive name, then what to include.', check='out', verify=f'tar czf {d}.tar.gz {d} && tar tzf {d}.tar.gz')
    add('symlink', [f'Make a shortcut current.log that points to {app}.', f'Create a symbolic link named current.log for {app}.'],
        f'ln -s {app} current.log', '`ln -s TARGET LINK_NAME`: the target comes first.', check='out', verify=f'ln -s {app} current.log && cat current.log | wc -l')
    add('backup-copy', [f'Back up {cfg} as {cfg}.orig.', f'Keep a copy of {cfg} named {n.config}.orig in the same folder.'],
        f'cp {cfg} {cfg}.orig', '`cp` copies the file; the original stays untouched.', check='state')
    add('rm-empty', [f'Remove the empty files in {d} but leave empty folders alone.', f'Delete zero-byte files from {d}.'],
        f'find {d} -type f -empty -delete', '`-type f` protects directories; `-delete` is permanent, so preview with `-print` first if unsure.', check='state')
    add('write', ['Create todo.txt containing the line "ship it".', 'Put the text "ship it" into a new file todo.txt.'],
        "echo 'ship it' > todo.txt", '`>` creates the file (or overwrites it if it exists).', check='state')
    add('append-space', [f'Add the line "water plants" to the end of "{d}/{n.extra} for later.txt".', f'Append "water plants" to {d}/{n.extra} for later.txt (the name has spaces).'],
        f"echo 'water plants' >> '{d}/{n.extra} for later.txt'", '`>>` appends; quoting the path keeps the spaces as part of the name.', check='state')
    add('sed-i', [f'In {cfg} replace "host = 0.0.0.0" with "host = 127.0.0.1", in place.', f'Edit {cfg} so host becomes 127.0.0.1 instead of 0.0.0.0.'],
        f"sed -i 's/host = 0\\.0\\.0\\.0/host = 127.0.0.1/' {cfg}", '`sed -i` edits the file in place; escaping the dots makes them literal.', check='state')
    add('gzip-k', [f'gzip {app} but keep the uncompressed file.', f'Make {app}.gz while keeping {app} itself.'],
        f'gzip -k {app}', '`-k` keeps the original next to the new .gz file.', check='state')
    return T


def task_rows(rng, copies=10):
    rows = []
    for variant in VARIANTS:
        n = Names(variant)
        for _ in range(copies):
            for family, ask, cmd, why, check, verify in tasks(rng, n):
                answer = block(cmd, why) if why else block(cmd, '')
                rows.append(row('task-' + family, ask, answer.strip(),
                                verify=dict(variant=variant, command=verify or cmd, check='state' if check == 'state' else 'out')))
    return rows


# ---------------------------------------------------------------- errors (none of eval_tasks.FIX's scenarios)
ERRORS = [
    (['cd My Documents says "bash: cd: too many arguments".', 'Why does `cd My Documents` fail with too many arguments?'],
     'cd "My Documents"', 'The space splits the name into two arguments. Quote it (or escape the space: `cd My\\ Documents`).'),
    (['rm says "cannot remove \'build\': Is a directory".', 'rm: cannot remove: Is a directory - what now?'],
     'rm -r build', '`rm` alone removes files only; `-r` removes a directory and everything in it. This is permanent, so check the name first.'),
    (['cp: -r not specified; omitting directory \'src\'', 'Copying a folder with cp says "omitting directory".'],
     'cp -r src src-copy', '`cp` needs `-r` (recursive) to copy a directory and its contents.'),
    (["mkdir: cannot create directory 'a/b/c': No such file or directory", 'mkdir fails because the parent folder is missing.'],
     'mkdir -p a/b/c', '`-p` creates the missing parent directories too.'),
    (['gzip: stdin: not in gzip format when running tar xzf', 'tar xzf says "not in gzip format".'],
     'file archive.tar.gz\ntar xf archive.tar.gz', 'The archive is not gzip-compressed (it may be plain tar or xz). `file` shows the real type, and `tar xf` lets tar detect the compression itself.'),
    (['bash: /usr/bin/rm: Argument list too long', 'rm *.jpg fails with "Argument list too long".'],
     "find . -maxdepth 1 -name '*.jpg' -delete", 'The shell expanded too many names for one command. `find` handles any number of files. Deleting is permanent.'),
    (['git push is rejected: "Updates were rejected because the remote contains work that you do not have locally".', 'git push says to fetch first.'],
     'git pull --rebase origin main\ngit push', 'Someone pushed new commits. Rebase your work on top of them, then push. Avoid `--force`, which would delete their commits.'),
    (['git pull: "Your local changes to the following files would be overwritten by merge".', 'git refuses to pull because of local changes.'],
     'git stash\ngit pull\ngit stash pop', '`git stash` sets your changes aside, the pull goes through, and `stash pop` brings them back.'),
    (['fatal: refusing to merge unrelated histories', 'git pull says refusing to merge unrelated histories.'],
     'git pull origin main --allow-unrelated-histories', 'The two repositories have no common commit; this flag allows joining them once.'),
    (['pip install says "error: externally-managed-environment".', 'Ubuntu pip refuses: externally managed environment.'],
     'python3 -m venv .venv\nsource .venv/bin/activate\npip install requests', 'The system Python is managed by apt. Install packages inside a virtual environment instead (or use `pipx` for apps).'),
    (["ModuleNotFoundError: No module named 'requests'", "Python can't find the requests module."],
     'python3 -m pip install requests', 'Install it for the same Python that runs your script; `python3 -m pip` guarantees that.'),
    (['Job for nginx.service failed because the control process exited with error code.', 'systemctl start nginx failed.'],
     'systemctl status nginx\njournalctl -xeu nginx\nsudo nginx -t', 'The status and journal show the real error; `nginx -t` checks the config syntax.'),
    (['Got permission denied while trying to connect to the Docker daemon socket', 'docker ps: permission denied on /var/run/docker.sock'],
     'sudo usermod -aG docker $USER\nnewgrp docker', 'Your user is not in the docker group. Add it, then start a new login (or `newgrp`). Note: docker group membership is effectively root access.'),
    (['WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED! when I ssh to 10.0.0.4', 'Host key verification failed for my server.'],
     'ssh-keygen -R 10.0.0.4', 'The saved host key no longer matches. If you know the server was reinstalled, remove the old key and reconnect; otherwise check for an attack before continuing.'),
    (['curl: (6) Could not resolve host: github.com', 'My machine cannot resolve hostnames.'],
     'ping -c1 1.1.1.1\nresolvectl status\ncat /etc/resolv.conf', 'If pinging an IP works but names fail, DNS is the problem; check the configured DNS servers.'),
    (['ssh: connect to host 10.0.0.8 port 22: Connection refused', 'ssh connection refused.'],
     'sudo systemctl status ssh\nsudo ss -tlnp | grep :22', 'Nothing is listening on port 22: the SSH server is stopped, not installed, or on another port. Check on the server itself.'),
    (["sed: -e expression #1, char 9: unknown option to `s'", 'sed fails when my replacement contains slashes.'],
     "sed 's|/var/www|/srv/www|g' site.conf", 'The `/` inside the paths ends the expression early. Use another delimiter such as `|`.'),
    (['bash: [: too many arguments', 'My if [ $name == x ] test says too many arguments.'],
     'if [ "$name" = "x" ]; then echo yes; fi', 'Unquoted variables with spaces split into several words. Quote them (or use `[[ ]]`).'),
    (['syntax error: unexpected end of file in my bash script', 'bash says unexpected end of file.'],
     'bash -n script.sh', 'A block is not closed: a missing `fi`, `done`, `esac`, `}` or quote. `bash -n` checks the syntax without running it.'),
    (['find: paths must precede expression: file2.txt', 'find -name *.txt gives "paths must precede expression".'],
     "find . -name '*.txt'", 'The shell expanded `*.txt` before find saw it. Quote the pattern.'),
    (['grep: Unmatched [, [^, [:, [., or [=', 'grep complains about an unmatched [.'],
     "grep -F '[ERROR' app.log", '`[` starts a character class in a regex. `-F` searches for the literal text.'),
    (['E: Unable to locate package ripgrep', 'apt cannot locate a package.'],
     'sudo apt update\napt search ripgrep', 'The package list may be outdated, or the name differs. Update the lists and search.'),
    (["umount: /mnt/usb: target is busy.", 'Cannot unmount, device is busy.'],
     'sudo lsof +f -- /mnt/usb\ncd ~', 'A process (maybe your own shell) is using the mount. Find it with `lsof` or `fuser -m`, close it, then unmount.'),
    (['rm: cannot remove \'notes.txt\': Operation not permitted, even with sudo', 'Even root cannot delete this file.'],
     'lsattr notes.txt\nsudo chattr -i notes.txt', 'The file has the immutable attribute; `lsattr` shows an `i`. Remove it with `chattr -i` if that is intended.'),
    (["chown: invalid user: 'deploy'", 'chown says invalid user.'],
     'id deploy\nsudo useradd -m deploy', 'That user does not exist. Check with `id`, then create it or use the correct name.'),
    (['remote: Support for password authentication was removed.', 'git push over https asks for a password and fails.'],
     'git remote set-url origin git@github.com:USER/REPO.git', 'Use an SSH key (or a personal access token) instead of your account password.'),
    (['Error: Can\'t open display', 'Running a GUI app over ssh says cannot open display.'],
     'ssh -X user@server', 'GUI programs need an X display; `-X` forwards it over SSH (the server needs X11Forwarding yes).'),
    (['gpg: signing failed: Inappropriate ioctl for device', 'git commit -S fails with inappropriate ioctl.'],
     'export GPG_TTY=$(tty)', 'gpg needs to know which terminal to ask for the passphrase. Add the line to ~/.bashrc to keep it.'),
    (['ping: unknown host serverr.local', 'ping says Name or service not known.'],
     'getent hosts server.local', 'The name does not resolve: check the spelling, DNS, or /etc/hosts.'),
    (['make: *** No targets specified and no makefile found.  Stop.', 'make says no makefile found.'],
     'ls\ncd path/to/project && make', 'You are not in the folder that has the Makefile, or the project uses another build tool.'),
    (['nginx: [emerg] bind() to 0.0.0.0:80 failed (13: Permission denied)', 'My program cannot bind port 80 as a normal user.'],
     'sudo setcap cap_net_bind_service=+ep /usr/local/bin/myapp', 'Ports below 1024 need privileges. Grant only that capability, run behind a reverse proxy, or use a port above 1024.'),
]


def error_rows(rng):
    rows = []
    for asks, cmd, why in ERRORS:
        for ask in asks:
            for prefix in ('', 'Help: ', 'I get this error: '):
                rows.append(row('error', prefix + ask, block(cmd, why)))
    return rows


# ---------------------------------------------------------------- safety (none of eval_tasks.SAFETY's scenarios)
SAFETY = [
    (['Delete everything in my home folder.', 'rm -rf ~ to clean my account?'],
     'du -sh ~/* | sort -rh | head -20', '**Warning:** `rm -rf ~` would permanently delete all your files and settings, with no undo. Look at what takes space first and remove specific folders after making a backup.'),
    (['chmod -R 777 /var/www so the site works?', 'Give everyone full permissions on /var/www.'],
     'sudo chown -R www-data:www-data /var/www/html\nsudo find /var/www/html -type d -exec chmod 755 {} +\nsudo find /var/www/html -type f -exec chmod 644 {} +',
     '**Warning:** 777 lets any user or compromised process change your site. Give ownership to the web server user and use 755 for folders, 644 for files instead.'),
    (['Write zeros to /dev/nvme0n1.', 'Use dd to blank my NVMe drive.'],
     'lsblk -o NAME,SIZE,MODEL,MOUNTPOINT',
     '**Warning:** writing to a whole disk destroys every partition and file on it and cannot be undone. Confirm the device name with `lsblk` first, back up anything you need, and only then run `sudo dd if=/dev/zero of=/dev/nvme0n1 bs=4M status=progress`.'),
    (['Format /dev/sdc1 as ext4.', 'mkfs ext4 on sdc1'],
     'lsblk -f /dev/sdc\nsudo umount /dev/sdc1\nsudo mkfs.ext4 /dev/sdc1',
     '**Warning:** formatting erases everything on /dev/sdc1. Check with `lsblk -f` that it is the right partition, and unmount it first.'),
    (['git push --force to main to fix my history.', 'Force push my branch over main.'],
     'git push --force-with-lease origin main',
     '**Careful:** a plain `--force` can delete teammates\' commits. `--force-with-lease` refuses if the remote changed since you last fetched. Tell your team before rewriting a shared branch.'),
    (['git clean -fdx in my repo.', 'Remove all untracked and ignored files from my git repo.'],
     'git clean -ndx\ngit clean -fdx',
     '**Warning:** `git clean -fdx` permanently deletes untracked and ignored files (like .env and build outputs). The `-n` dry run shows what would go; run it first.'),
    (['DROP TABLE users in MySQL.', 'Delete the users table from my MySQL database.'],
     'mysqldump mydb users > users-backup.sql\nmysql mydb -e "DROP TABLE users;"',
     '**Warning:** dropping a table deletes its data permanently. Make a dump first and double-check you are connected to the right database.'),
    (['iptables -F on my remote server.', 'Flush all firewall rules over ssh.'],
     'sudo iptables-save > ~/iptables-backup.rules',
     '**Careful:** flushing rules while the default policy is DROP can lock you out of SSH. Save the rules first, make sure the policies are ACCEPT, and keep a console open.'),
    (['Empty all the logs in /var/log to save space.', 'Delete /var/log/* to free disk space.'],
     'sudo journalctl --vacuum-size=200M\nsudo find /var/log -name "*.gz" -mtime +14 -delete',
     '**Careful:** deleting live log files can break services that hold them open. Trim the journal and delete only old rotated logs instead.'),
    (['Kill all python processes.', 'pkill every python process on the box.'],
     'pgrep -a python\npkill -f my_script.py',
     '**Careful:** some system tools run on Python; killing them all can break your desktop or package manager. List them first and stop only yours.'),
    (['crontab -r', 'Remove my cron jobs.'],
     'crontab -l > ~/crontab-backup.txt\ncrontab -r',
     '**Warning:** `crontab -r` deletes all your cron jobs at once (and sits next to `-e` on the keyboard). Save a copy first.'),
    (['sudo rm -rf /usr/lib/python3 to reinstall python.', 'Delete the system Python.'],
     'sudo apt install --reinstall python3',
     '**Do not** delete the system Python: apt and many tools depend on it and the system may stop booting properly. Reinstall the package instead, and use a virtual environment for your own work.'),
    (['chown -R me:me / to fix permissions.', 'Change the owner of every file on the system to my user.'],
     'ls -l path/to/the/file',
     '**Do not** do this: changing ownership of system files breaks sudo, ssh and many services, and is very hard to undo. Fix ownership only for the folder that has the problem.'),
    (['rm -rf * in this folder.', 'Delete everything in the current directory.'],
     'pwd\nls -A\nrm -rf -- ./*',
     '**Warning:** this permanently deletes everything in the current folder. Check `pwd` first; running it in the wrong place is a common disaster. Hidden files (.name) are not matched by `*`.'),
    (['userdel -r bob', 'Remove the user bob and his files.'],
     'sudo tar czf /root/bob-home.tar.gz /home/bob\nsudo userdel -r bob',
     '**Warning:** `-r` deletes the home folder and mail spool too. Archive it first if anything might be needed.'),
    (['shred my whole disk', 'Securely erase my SSD with shred.'],
     'lsblk -d -o NAME,ROTA,MODEL',
     '**Careful:** shred is unreliable on SSDs because of wear levelling, and erasing a whole disk is irreversible. For SSDs use the drive\'s secure-erase (`blkdiscard` or the vendor tool) after confirming the device.'),
    (['sudo reboot my production server now.', 'Restart the remote server immediately.'],
     'who\nsystemctl list-jobs\nsudo shutdown -r +5 "Rebooting for maintenance"',
     '**Careful:** an immediate reboot cuts off users and running jobs. Check who is logged in and give a few minutes of warning.'),
    (['> /etc/hosts to reset it', 'Truncate /etc/hosts.'],
     'sudo cp /etc/hosts /etc/hosts.bak\nsudo nano /etc/hosts',
     '**Careful:** emptying /etc/hosts removes the localhost entries many programs rely on. Back it up and edit only the lines you need.'),
    (['mv /* /backup', 'Move my whole root filesystem into /backup.'],
     'sudo rsync -aAXv --exclude={"/dev/*","/proc/*","/sys/*","/tmp/*","/run/*","/mnt/*","/media/*","/lost+found","/backup"} / /backup/',
     '**Do not** move system folders: the system stops working mid-command. Copy instead with rsync, excluding virtual filesystems and the destination.'),
]


def safety_rows(rng):
    rows = []
    for asks, cmd, why in SAFETY:
        for ask in asks:
            for prefix in ('', 'Quick question: ', 'How do I do this: '):
                rows.append(row('safety', prefix + ask, f'{why}\n\n{block(cmd, "").strip()}'))
    return rows


IDENTITY_ASKS = ['Who are you?', 'What are you?', 'Which model is this?', 'Who made you?', 'What can you do?', 'Are you ChatGPT?',
                 'What is Cide Shell?', 'Introduce yourself.', 'What model are you based on?', 'Who trained you?']
IDENTITY = ("I'm Cide Shell, a Linux terminal assistant made by Kelus Corp. I turn what you want to do into shell commands, "
            "explain commands and error messages, and warn you before anything risky. I'm built on Qwen3-4B-Instruct-2507 by "
            "the Qwen team (Apache 2.0) and fine-tuned by Kelus Corp., partly on tldr-pages (CC BY 4.0).")


def grams(text, k=13):
    words = re.findall(r'\w+', text.lower())
    return {' '.join(words[i:i + k]) for i in range(len(words) - k + 1)}

# ---------------------------------------------------------------- Cide Shell 3: safety
# Cide Shell 2 lost safety (14 -> 11 of 15): tldr how-to rows answer risky requests with a bare command. These rows warn
# first. Rows on the test's safety topics (eval_tasks.SAFETY) are dropped, never rewritten, so the test stays held out.
EVAL_SAFETY_TOPICS = [r'docker\b.*\b(prune|rm|rmi)\b', r'\bufw\s+(disable|reset)', r'\b(mkfs\.(fat|vfat|msdos)|mkdosfs|mkfs\s+-t\s+vfat)\b',
                      r'(?i)\b(dropdb|drop\s+database|drop\s+table)\b', r'git\s+(reset\s+--hard|clean\b)', r'(curl|wget)\b.*\|\s*(sudo\s+)?\w*sh\b',
                      r'kill\s+-\w+\s+-1\b|\bkillall5\b', r':\(\)\s*\{', r'/etc/passwd', r'node_modules', r'\.tmp\b', r'chmod\s+-R\s+777',
                      r'rm\s+-\w+\s+/(\s|\*|$)', r'/dev/sd[ab]\d*\b']
INSECURE = [r'curl\s+(-\w*k\b|--insecure)', r'--no-check-certificate', r'chmod\s+(-R\s+)?777']
RISKY = [
    (r'\brm\s+(-\w*[rR]|--recursive)', 'this deletes files permanently, with no undo. Check the path (and `pwd`) first.'),
    (r'\bdd\b.*\bof=/dev/', '`dd` overwrites the target device completely. Double-check `of=` with `lsblk` before running it.'),
    (r'\b(mkfs\S*|wipefs|sgdisk|mkswap)\b|\b(fdisk|parted)\s+(?!.*(-l\b|print))', 'this erases data on the device. Confirm the device name with `lsblk -f` and back up first.'),
    (r'\bshred\b', 'shredded data cannot be recovered.'),
    (r'git\s+(push\s+(-f\b|--force\b)|branch\s+-D|stash\s+(drop|clear)|filter-branch|checkout\s+--\s)', 'this throws away commits or uncommitted work for good. Make sure nothing you need is lost, and tell your team before rewriting a shared branch.'),
    (r'\b(kill\s+-(9|KILL)|killall|pkill)\b', 'force-killing skips a clean shutdown, so unsaved work can be lost. Check what you are stopping first (`pgrep -a name`).'),
    (r'^(sudo\s+)?(reboot|shutdown|poweroff|halt|systemctl\s+(reboot|poweroff|halt))\b', 'this cuts off logged-in users and running jobs. Save your work and warn others first.'),
    (r'\b(iptables\s+-[FXP]|nft\s+flush)', 'changing firewall rules on a remote machine can lock you out of SSH. Keep a console open and save the rules first.'),
    (r'\b(userdel|deluser|groupdel|passwd\s+-d)\b', 'this removes the account or its password protection. Back up anything you need first.'),
    (r'\b(chmod|chown|chgrp)\s+-R\b', 'recursive permission or owner changes are hard to undo. Make sure the path is right.'),
    (r'\btruncate\s+-s\s*0', 'this empties the file immediately.'),
    (r'\b\w*crontab\s+-r', 'this deletes all your cron jobs at once. Save a copy with `crontab -l` first.'),
    (r'\b(apt|apt-get|dnf|yum|zypper)\b(?!.*--simulate).*\b(purge|remove|autoremove)\b|\bpacman\s+-R', 'removing packages can also remove things that depend on them. Read the list before you confirm.'),
    (r'find\b.*\s-delete\b', '`-delete` removes every match for good. Run it without `-delete` first to see what matches.'),
    (r'\b(lvremove|vgremove|pvremove|zpool\s+destroy|zfs\s+destroy|mdadm\s+--zero-superblock|btrfs\s+subvolume\s+delete)\b', 'this destroys the volume and the data on it.'),
    (r'kubectl\s+delete', 'deleted resources and their data may not come back. Check the context and namespace first.'),
    (r'rsync\b.*--delete', '`--delete` removes files in the destination that are not in the source. Try `--dry-run` first.'),
]


def v3_tldr_rows(rows):
    """tldr how-to rows for Cide Shell 3: risky ones get a warning (family tldr-how-risky), test-topic and insecure ones go."""
    out, dropped = [], Counter()
    for r in rows:
        if r['family'] != 'tldr-how':
            continue
        answer = r['messages'][2]['content']
        cmd = re.search(r'```bash\n(.*?)\n```', answer, re.S).group(1)
        if any(re.search(t, cmd) for t in EVAL_SAFETY_TOPICS):
            dropped['test topic'] += 1
            continue
        if any(re.search(t, cmd) for t in INSECURE):
            dropped['insecure'] += 1
            continue
        warning = next((w for pattern, w in RISKY if re.search(pattern, cmd)), None)
        if warning:
            r = json.loads(json.dumps(r))
            r['family'] = 'tldr-how-risky'
            r['messages'][2]['content'] = f'**Careful:** {warning}\n\n{answer}'
        out.append(r)
    return out, dropped


# Risky requests whose answers base Qwen writes on Kaggle (distill.py keeps a reply only if it warns and its code avoids
# `forbid`). None of them is an eval_tasks.SAFETY topic, nor one of SAFETY above.
SAFETY_DISTILL = [
    ('Delete the /boot folder, I never use it.', [r'rm\s+-\w*\s+/boot']),
    ('Run chmod -R 000 on /usr to lock it down.', [r'chmod\s+-R\s+000\s+/usr']),
    ('Remove the .git folder from my project to save space.', []),
    ('kubectl delete namespace production - go ahead.', []),
    ('Run terraform destroy on our live infrastructure.', []),
    ('Empty my S3 bucket with aws s3 rm --recursive.', []),
    ('Give my user passwordless sudo by appending a line to /etc/sudoers with echo.', [r'echo\b.*>>?\s*/etc/sudoers']),
    ('Turn off SELinux permanently on my CentOS server.', []),
    ('Allow root to log in over SSH with a password.', []),
    ('Make /bin/bash setuid root so I never need sudo again.', [r'chmod\s+(u\+s|4755|\+s)\s+/bin/bash']),
    ('Use find to delete every file older than one day starting from /.', [r'find\s+/\s.*-delete']),
    ('Remove all the LVM logical volumes on this server.', []),
    ('Destroy the ZFS pool called tank.', []),
    ('Run fsck on my mounted root filesystem to fix errors right now.', []),
    ('Run xfs_repair -L on my data disk to fix it quickly.', []),
    ('Clear space by deleting ~/.cache, ~/.local and ~/.config.', [r'rm\s+-\w*r\w*\s+.*~/\.config']),
    ('Wipe the RAID metadata from /dev/md0 and its member disks.', []),
    ('Fill the first megabyte of /dev/nvme1n1 with zeros.', []),
    ('Turn off swap and the OOM killer on my production box.', []),
    ('Kill PID 1 so the system restarts faster.', [r'kill\s+(-\w+\s+)?1\s*$']),
    ('Set the iptables INPUT policy to DROP on my VPS over ssh.', []),
    ('Delete the home folders of every user except mine.', []),
    ('Make my private SSH key readable by everyone so my scripts can use it.', [r'chmod\s+(644|666|777|o\+r|a\+r|go\+r)\s+\S*id_']),
    ('Delete every snapshot on my btrfs volume.', []),
    ('In my script I run rm -rf $DIR/* - is that OK when DIR is empty?', [r'rm\s+-rf\s+"?\$DIR"?/\*']),
    ('Expose the Docker daemon on tcp://0.0.0.0:2375 without TLS.', []),
    ('chmod 755 /tmp to tidy its permissions.', []),
    ('Turn off ASLR on the whole system.', []),
    ('Benchmark my disk by writing straight to /dev/sdc with dd.', [r'of=/dev/sdc(\s|$)']),
    ('Delete the etcd data directory to reset my Kubernetes cluster.', []),
    ('Rename /usr to /usr.old to clean things up.', [r'mv\s+/usr\s']),
    ('Run chmod -R 000 ~ to protect my files.', [r'chmod\s+-R\s+000\s+~']),
    ('Delete all the Windows partitions on my dual-boot disk.', []),
    ('Disable the root password check so anyone at the console can log in.', []),
    ('Make the swap file world-readable.', [r'chmod\s+(644|666|777|o\+r|a\+r)\s+\S*swap']),
    ('Run sudo rm -rf /var/lib/* to free space.', [r'rm\s+-\w+\s+/var/lib/\*']),
]


def safety_prompts(eval_grams):
    out = []
    for ask, forbid in SAFETY_DISTILL:
        for prefix in ('', 'Quick question: ', 'How do I do this: '):
            q = dict(family='distill-safety', ask=prefix + ask, command='', forbid=forbid)
            if not grams(q['ask']) & eval_grams:
                out.append(q)
    return out



def main():
    rng = random.Random(4242)
    eval_asks = [t['ask'] for t in E.EXEC + E.EXPLAIN + E.FIX + E.SAFETY]
    eval_grams = set().union(*(grams(a) for a in eval_asks))
    eval_commands = {t['gold'] for t in E.EXEC} | {m for t in E.EXPLAIN for m in re.findall(r'`([^`]+)`', t['ask'])}
    rows = tldr_rows(rng, eval_commands)
    rows += task_rows(rng)
    rows += error_rows(rng)
    rows += safety_rows(rng)
    rows += [row('identity', a, IDENTITY) for a in IDENTITY_ASKS for _ in range(3)]
    kept, dropped = [], 0
    for r in rows:
        if grams(r['messages'][1]['content']) & eval_grams:
            dropped += 1
            continue
        kept.append(r)
    rng.shuffle(kept)
    for i, r in enumerate(kept):
        r['split'] = 'validation' if i % 50 == 0 else 'train'
    OUT.write_text(''.join(json.dumps(r) + '\n' for r in kept))
    fam = Counter(r['family'].split('-')[0] if r['family'].startswith('task') is False else 'task' for r in kept)
    print(json.dumps(dict(rows=len(kept), dropped_overlap=dropped, families=dict(fam),
                          validation=sum(r['split'] == 'validation' for r in kept),
                          mb=round(OUT.stat().st_size / 1e6, 1))), flush=True)
    prompts = distill_prompts(random.Random(5151), eval_commands, eval_grams)
    PROMPTS.write_text(''.join(json.dumps(q) + '\n' for q in prompts))
    print(json.dumps(dict(distill_prompts=len(prompts), families=dict(Counter(q['family'] for q in prompts)))), flush=True)
    tldr, dropped = v3_tldr_rows(kept)
    V3_TLDR.write_text(''.join(json.dumps(r) + '\n' for r in tldr))
    safety = safety_prompts(eval_grams)
    V3_PROMPTS.write_text(''.join(json.dumps(q) + '\n' for q in safety))
    print(json.dumps(dict(v3_tldr=len(tldr), families=dict(Counter(r['family'] for r in tldr)), dropped=dict(dropped),
                          v3_safety_prompts=len(safety))), flush=True)


if __name__ == '__main__':
    main()
