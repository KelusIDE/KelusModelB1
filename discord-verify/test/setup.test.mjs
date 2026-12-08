import { test } from 'node:test';
import assert from 'node:assert/strict';
import { discordRequest, normalizeBotToken } from '../scripts/discord-api.mjs';

test('setup accepts raw tokens and removes copied Bot prefixes and wrapping quotes', async () => {
  const token = 'fixture.only.not-a-real-token';
  for (const value of [token, '  ' + token + '  ', 'Bot ' + token, '"Bot ' + token + '"', "'" + token + "'"]) {
    assert.equal(normalizeBotToken(value), token);
    const result = await discordRequest('/applications/@me', value, async (url, options) => {
      assert.equal(url, 'https://discord.com/api/v10/applications/@me');
      assert.equal(options.headers.Authorization, 'Bot ' + token);
      return Response.json({ id: '1568489573259153468' });
    });
    assert.equal(result.id, '1568489573259153468');
  }
});

test('wrong credential types and broken pastes are rejected without a network request', async () => {
  for (const token of ['', '0x4AAAAA-fake-turnstile-key', 'Bearer fixture', 'broken token', 'broken\ntoken']) {
    await assert.rejects(discordRequest('/applications/@me', token, async () => {
      assert.fail('Invalid credential must not be sent.');
    }), /Discord bot token/);
  }
});

test('401 directs users to the bot token and never exposes credentials', async () => {
  const token = 'fixture.secret.not-real';
  await assert.rejects(discordRequest('/applications/@me', token, async () => new Response(null, { status: 401 })), error => {
    assert.match(error.message, /rejected the bot token \(401\)/);
    assert.match(error.message, /Bot → Token/);
    assert.doesNotMatch(error.message, /installed/);
    assert.ok(!error.message.includes(token));
    return true;
  });
});

test('guild access failures retain separate installation and permission guidance', async () => {
  for (const status of [403, 404]) await assert.rejects(discordRequest('/guilds/1554631820560044164/roles', 'fixture.only', async () => new Response(null, { status })), /installed in the Kelus server/);
});
