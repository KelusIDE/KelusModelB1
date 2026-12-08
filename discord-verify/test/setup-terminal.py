import json
import os
import pty
import select
import subprocess
import tempfile
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
config = json.loads((root / 'wrangler.jsonc').read_text())['vars']

with tempfile.TemporaryDirectory(prefix='kelus-setup-test-') as folder:
    cli = Path(folder) / 'wrangler'
    cli.write_text('#!/bin/sh\ncase "$1" in\n--version) echo 4.107.0;;\nsecret) echo "[]";;\n*) exit 1;;\nesac\n')
    cli.chmod(0o700)
    loader = Path(folder) / 'mock.mjs'
    loader.write_text('const config = ' + json.dumps(config) + ';' + '''
globalThis.fetch = async (url, init) => {
  if (init.headers.Authorization !== 'Bot fixture.only.not-real') throw new Error('Incorrect token handling');
  if (url.endsWith(`/applications/${config.DISCORD_CLIENT_ID}/guilds/${config.DISCORD_GUILD_ID}/commands`)) {
    const body = JSON.parse(init.body);
    if (init.method !== 'POST' || body.name !== 'verify' || body.type !== 1) throw new Error('Incorrect command registration');
    return Response.json({id: '111111111111111111', ...body});
  }
  if (url.endsWith('/applications/@me')) return Response.json({id: config.DISCORD_CLIENT_ID, verify_key: 'a'.repeat(64), bot: {id: config.DISCORD_CLIENT_ID}});
  if (url.endsWith('/roles')) return Response.json([
    {id: config.DISCORD_GUILD_ID, name: '@everyone', permissions: '0', position: 0},
    {id: '987654321098765432', name: config.DISCORD_ROLE_NAME, permissions: '0', position: 1},
    {id: '222222222222222222', name: 'bot', permissions: '268435456', position: 2}
  ]);
  return Response.json({roles: ['222222222222222222']});
};
''')
    environment = {key: value for key, value in os.environ.items() if key != 'DISCORD_BOT_TOKEN'}
    for script, expected in (('configure.mjs', b'Discord OAuth2 client secret (hidden):'), ('register-command.mjs', b'Registered /verify')):
        for split in (False, True):
            master, slave = pty.openpty()
            process = subprocess.Popen(
                ['node', '--import', str(loader), str(root / 'scripts' / script)],
                stdin=slave, stdout=slave, stderr=slave,
                env={**environment, 'WRANGLER_BIN': str(cli)}, start_new_session=True,
            )
            os.close(slave)
            output = b''
            sent = passed = False
            deadline = time.monotonic() + 8
            try:
                while time.monotonic() < deadline:
                    if select.select([master], [], [], .1)[0]:
                        try:
                            output += os.read(master, 16384)
                        except OSError:
                            break
                    if not sent and b'Discord bot token (hidden):' in output:
                        fragments = (b'\x1b', b'[20', b'0~Bot fixture.only.not-real', b'\x1b[201~\r') if split else (b'\x1b[200~Bot fixture.only.not-real\x1b[201~\r',)
                        for fragment in fragments:
                            os.write(master, fragment)
                            time.sleep(.03)
                        sent = True
                    if expected in output:
                        passed = True
                        break
                assert passed, 'Hidden input did not reach the next prompt'
                assert b'fixture.only.not-real' not in output, 'Hidden input was echoed'
                print('PASS: ' + script + ' hidden bracketed paste, ' + ('split terminal chunks' if split else 'single terminal chunk'))
            finally:
                if process.poll() is None:
                    try:
                        process.terminate()
                    except ProcessLookupError:
                        pass
                process.wait()
                os.close(master)

    for token in ('Bot fixture.only.not-real', None):
        result = subprocess.run(
            ['node', '--import', str(loader), str(root / 'scripts/register-command.mjs')],
            input='', capture_output=True, text=True, timeout=8,
            env={**environment, **({'DISCORD_BOT_TOKEN': token} if token else {})},
        )
        output = result.stdout + result.stderr
        assert 'fixture.only.not-real' not in output, 'Token leaked into output'
        if token:
            assert result.returncode == 0 and 'Registered /verify' in output, output
            assert 'hidden' not in output, 'Environment token unexpectedly prompted'
            print('PASS: registration with environment token and no terminal')
        else:
            assert result.returncode != 0 and 'interactive terminal' in output, output
            print('PASS: missing token without terminal fails clearly')
