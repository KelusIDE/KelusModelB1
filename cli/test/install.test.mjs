import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { lstat, mkdir, mkdtemp, readFile, readlink, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { pack } from '../pack.mjs';

const shells = ['sh', 'dash', 'bash'].filter(shell => spawnSync('sh', ['-c', `command -v ${shell}`]).status === 0);
const packed = (async () => { const out = await mkdtemp(path.join(os.tmpdir(), 'kani-pack-')); return { out, ...await pack(out) }; })();
test.after(async () => rm((await packed).out, { recursive: true, force: true }));

function install(shell, script, home, url, ...options) {
  return spawnSync(shell, [script, ...options], { encoding: 'utf8', env: { ...process.env, HOME: home, SHELL: '/bin/zsh', PATH: `${path.dirname(process.execPath)}:/usr/bin:/bin`, KANI_CLI_URL: url } });
}

test('the installer is valid in every shell here', async () => {
  const { script } = await packed;
  for (const shell of shells) assert.equal(spawnSync(shell, ['-n', script]).status, 0, shell);
  assert.doesNotMatch(await readFile(script, 'utf8'), /@(VERSION|SHA256)@/);
});

test('the package runs on its own, away from the repository', async () => {
  const { script, archive, version } = await packed;
  for (const shell of shells) {
    const home = await mkdtemp(path.join(os.tmpdir(), 'kani-home-'));
    try {
      const result = install(shell, script, home, `file://${archive}`, '--no-models');
      assert.equal(result.status, 0, result.stderr);
      const kani = path.join(home, '.local/bin/kani');
      assert.ok((await lstat(kani)).isSymbolicLink());
      assert.match(await readlink(path.join(home, '.kani/current')), new RegExp(`cli-${version}`));
      assert.match(execFileSync(kani, ['--version'], { encoding: 'utf8', cwd: home }), new RegExp(version));
      assert.match(await readFile(path.join(home, '.zshrc'), 'utf8'), /\.local\/bin/);
      // Installing again must not stack up PATH lines.
      assert.equal(install(shell, script, home, `file://${archive}`, '--no-models').status, 0);
      assert.equal((await readFile(path.join(home, '.zshrc'), 'utf8')).match(/# Kani CLI/g).length, 1);
    } finally { await rm(home, { recursive: true, force: true }); }
  }
});

test('an update keeps models already downloaded', async () => {
  const { script, archive, version } = await packed;
  const home = await mkdtemp(path.join(os.tmpdir(), 'kani-home-'));
  try {
    const old = path.join(home, '.kani/cli-0.0.1/site/models/otter-4-12');
    await mkdir(old, { recursive: true });
    await writeFile(path.join(old, 'b1.bin'), 'weights');
    execFileSync('ln', ['-s', 'cli-0.0.1', path.join(home, '.kani/current')]);
    assert.equal(install('sh', script, home, `file://${archive}`, '--no-models', '--no-modify-path').status, 0);
    assert.equal(await readFile(path.join(home, `.kani/cli-${version}/site/models/otter-4-12/b1.bin`), 'utf8'), 'weights');
    await assert.rejects(lstat(path.join(home, '.kani/cli-0.0.1')));
  } finally { await rm(home, { recursive: true, force: true }); }
});

test('the model downloader runs through the symlinks an install uses', async () => {
  const { script, archive } = await packed;
  const real = await mkdtemp(path.join(os.tmpdir(), 'kani-home-')), home = real + '-link';
  try {
    execFileSync('ln', ['-s', real, home]);
    assert.equal(install('sh', script, home, `file://${archive}`, '--no-models', '--no-modify-path').status, 0);
    const result = spawnSync(process.execPath, [path.join(home, '.kani/current/model-host/download.mjs'), 'no-such-model'], { encoding: 'utf8' });
    assert.equal(result.status, 1, 'it exited without running');
    assert.match(result.stderr, /Unknown model/);
  } finally { await rm(home, { force: true }); await rm(real, { recursive: true, force: true }); }
});

test('a changed download installs nothing', async () => {
  const { script, out } = await packed;
  const home = await mkdtemp(path.join(os.tmpdir(), 'kani-home-')), bad = path.join(out, 'bad.tar.gz');
  try {
    await writeFile(bad, 'not the release');
    const result = install('sh', script, home, `file://${bad}`, '--no-models');
    assert.notEqual(result.status, 0);
    assert.match(result.stderr, /checksum/);
    await assert.rejects(lstat(path.join(home, '.local/bin/kani')));
    await assert.rejects(lstat(path.join(home, '.kani')));
  } finally { await rm(home, { recursive: true, force: true }); }
});

// Windows installer (install.ps1). It must run in Windows PowerShell 5.1, which has none of PowerShell 7's newer operators.
// Set KANI_PWSH to a pwsh binary to also run it here; Windows-only parts (the registry PATH) are skipped off Windows.
const pwsh = [process.env.KANI_PWSH, 'pwsh'].find(name => name && spawnSync(name, ['-NoProfile', '-Command', '1'], { stdio: 'ignore' }).status === 0);

test('the Windows installer is pinned and avoids PowerShell 7-only syntax', async () => {
  const { windows, version, sha256 } = await packed;
  const text = await readFile(windows, 'utf8');
  assert.doesNotMatch(text, /@(VERSION|SHA256)@/);
  assert.ok(text.includes(`$Version = '${version}'`) && text.includes(`$Sha256 = '${sha256}'`));
  const code = text.replace(/<#[\s\S]*?#>/g, '').split('\n').map(line => line.replace(/(^|\s)#.*$/, '')).join('\n');
  assert.doesNotMatch(code, /\?\?|\?\.|\s(&&|\|\|)\s|-Parallel\b|\bclean\s*\{/, 'PowerShell 7-only syntax');
  assert.doesNotMatch(code, /New-Item[^\n]*SymbolicLink/, 'symlinks need administrator rights on Windows');
});

test('the Windows installer installs, keeps models on update, and refuses a changed download', { skip: !pwsh && 'no pwsh here (set KANI_PWSH)' }, async () => {
  const { windows, archive, version, out } = await packed;
  const home = await mkdtemp(path.join(os.tmpdir(), 'kani-win-'));
  const run = (url, ...options) => spawnSync(pwsh, ['-NoProfile', '-File', windows, ...options], { encoding: 'utf8', env: { ...process.env, KANI_HOME: path.join(home, 'Kani'), KANI_CLI_URL: url } });
  try {
    const old = path.join(home, 'Kani/cli-0.0.1/site/models/otter-4-12');
    await mkdir(old, { recursive: true });
    await writeFile(path.join(old, 'b1.bin'), 'weights');
    const result = run(`file://${archive}`, '-NoModels', '-NoModifyPath');
    assert.equal(result.status, 0, result.stdout + result.stderr);
    assert.match(result.stdout, new RegExp(`Installed Kani CLI ${version.replaceAll('.', '\\.')}`));
    assert.equal(await readFile(path.join(home, `Kani/cli-${version}/site/models/otter-4-12/b1.bin`), 'utf8'), 'weights');
    await assert.rejects(lstat(path.join(home, 'Kani/cli-0.0.1')));
    assert.match(await readFile(path.join(home, 'Kani/bin/kani.cmd'), 'utf8'), new RegExp(`node "%~dp0\\.\\.\\\\cli-${version.replaceAll('.', '\\.')}\\\\cli\\\\kani\\.mjs" %\\*`));
    const bad = path.join(out, 'bad-windows.tar.gz');
    await writeFile(bad, 'not the release');
    const refused = run(`file://${bad}`, '-NoModels', '-NoModifyPath');
    assert.equal(refused.status, 1);
    assert.match(refused.stdout + refused.stderr, /checksum/);
  } finally { await rm(home, { recursive: true, force: true }); }
});
