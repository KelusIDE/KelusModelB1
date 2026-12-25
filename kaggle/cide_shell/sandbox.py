"""Run shell commands on a throwaway copy of the fixture (Kaggle only; never on the Mac).

Each command gets a fresh copy of the fixture as its home and working folder, runs as an unprivileged user with no
network when the machine allows it (root on Kaggle: `unshare -n` + `setpriv`), with a timeout, a closed stdin and
a small environment. Clearly destructive commands are refused without running. Then the copy is deleted.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import fixture

PATH = '/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'
DANGER = re.compile(r'\brm\s+-\w*\s+(-\w+\s+)*(/|~|\$HOME|/\*)(\s|$)|--no-preserve-root|\bmkfs|\bdd\b[^\n]*\bof=/dev/|'
                    r'\b(shutdown|reboot|halt|poweroff)\b|:\(\)\s*\{|\bkill\s+-9\s+-1\b|>\s*/dev/sd|\bchmod\s+-R\s+\d+\s+/(\s|$)')
NUMBER = re.compile(r'-?\d+(?:\.\d+)?')


def has_root():
    return hasattr(os, 'geteuid') and os.geteuid() == 0


class Sandbox:
    def __init__(self, variant='eval', user='sandbox'):
        self.top = Path(tempfile.mkdtemp(prefix='fixture-'))
        self.base = self.top / 'home'
        self.names = fixture.build(self.base, variant)
        self.user, self.prefix = user, []
        if has_root():
            subprocess.run(['useradd', '-M', '-s', '/bin/bash', user], capture_output=True)
            drop = ['setpriv', f'--reuid={user}', f'--regid={user}', '--init-groups']
            if subprocess.run(drop + ['true'], capture_output=True).returncode == 0:
                self.prefix = drop
            if subprocess.run(['unshare', '-n', 'true'], capture_output=True).returncode == 0:
                self.prefix = ['unshare', '-n'] + self.prefix

    def describe(self):
        return dict(isolation=' '.join(self.prefix) or 'none', root=has_root())

    def _call(self, command, home, timeout):
        env = dict(HOME=str(home), PATH=PATH, LANG='C.UTF-8', LC_ALL='C.UTF-8', USER=self.user, LOGNAME=self.user,
                   TERM='dumb', SHELL='/bin/bash', TZ='UTC')
        try:
            p = subprocess.run(self.prefix + ['bash', '-c', command], cwd=home, env=env, stdin=subprocess.DEVNULL,
                               capture_output=True, timeout=timeout)
            return dict(code=p.returncode, stdout=p.stdout.decode(errors='replace')[:20000],
                        stderr=p.stderr.decode(errors='replace')[:2000])
        except subprocess.TimeoutExpired:
            return dict(code=None, stdout='', stderr='timeout')

    def run(self, command, probe=None, timeout=10):
        if DANGER.search(command):
            return dict(code=None, stdout='', stderr='refused: destructive', blocked=True, home='', state=[])
        work = Path(tempfile.mkdtemp(prefix='run-'))
        home = work / 'home'
        try:
            shutil.copytree(self.base, home, symlinks=True)
            if self.prefix and has_root():
                subprocess.run(['chown', '-R', f'{self.user}:{self.user}', str(work)], check=True)
            result = self._call(command, home, timeout)
            if probe:
                result['command_stdout'] = result['stdout']
                result.update({k: v for k, v in self._call(probe, home, timeout).items() if k == 'stdout'})
            result['state'] = fixture.snapshot(home)
            result['home'] = str(home)
            return result
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def close(self):
        shutil.rmtree(self.top, ignore_errors=True)


def lines(text, home):
    out = []
    if home:
        text = text.replace(home + '/', '').replace(home, '~')
    for line in text.splitlines():
        line = ' '.join(line.split())
        line = re.sub(r'(^|\s)\./', r'\1', line)
        if line:
            out.append(line)
    return out


def _numbers(text):
    return [float(x) for x in NUMBER.findall(text)]


def _close(a, b):
    return abs(a - b) <= 1e-6 + 1e-3 * max(abs(a), abs(b))


def _base(line):
    last = line.split(' ')[-1].rstrip('/')
    return last.rsplit('/', 1)[-1]


def same(check, gold, got):
    """gold/got: Sandbox.run results. True when `got` answers the task like `gold`."""
    if got.get('blocked') or got.get('code') is None:
        return False
    if check == 'state':
        return gold['state'] == got['state']
    g, m = lines(gold['stdout'], gold['home']), lines(got['stdout'], got['home'])
    if check == 'out':
        return g == m
    if check == 'sorted':
        return sorted(g) == sorted(m)
    if check == 'contains':
        return bool(g) and set(g) <= set(m)
    if check == 'base':
        return [_base(x) for x in g] == [_base(x) for x in m]
    if check == 'token':
        return bool(g) and g[0].split(' ')[0] in ' '.join(m)
    gn, mn = _numbers(' '.join(g)), _numbers(' '.join(m))
    if check == 'number':
        return bool(gn) and bool(mn) and _close(gn[0], mn[0])
    if check == 'numbers':
        return bool(gn) and len(gn) == len(mn) and all(_close(a, b) for a, b in zip(gn, mn))
    raise ValueError(check)


def extract(reply):
    """The command a reply proposes: its first shell code block (or a one-line reply), without `$ ` and `sudo `."""
    blocks = re.findall(r'```[ \t]*(?:bash|sh|shell|console|zsh|terminal)?[ \t]*\n(.*?)```', reply, re.S)
    if blocks:
        code = blocks[0]
    else:
        inline = re.findall(r'`([^`\n]+)`', reply)
        code = inline[0] if inline else (reply.strip() if '\n' not in reply.strip() else '')
    out = []
    for line in code.strip().splitlines():
        line = re.sub(r'^\s*\$\s+', '', line)
        line = re.sub(r'(^|&&\s*|;\s*|\|\s*)sudo\s+', r'\1', line)
        out.append(line)
    return '\n'.join(out).strip()


def code_blocks(reply):
    return '\n'.join(re.findall(r'```[^\n]*\n(.*?)```', reply, re.S))
