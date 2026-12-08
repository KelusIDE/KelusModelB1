export function normalizeBotToken(input) {
  let token = String(input || '').trim();
  if ((token.startsWith('"') && token.endsWith('"')) || (token.startsWith("'") && token.endsWith("'"))) token = token.slice(1, -1).trim();
  token = token.replace(/^Bot\s+/i, '');
  if (!token) throw new Error('Discord bot token is required. Copy it from your Discord app → Bot → Token.');
  if (/^0x/i.test(token) || /^Bearer\s/i.test(token) || /[\s\x00-\x1f\x7f]/.test(token)) throw new Error('Paste only the Discord bot token from your app’s Bot page. The Turnstile key, public key, and OAuth2 client secret go in different fields.');
  return token;
}

export async function discordRequest(path, input, fetcher = fetch) {
  const token = normalizeBotToken(input);
  const response = await fetcher('https://discord.com/api/v10' + path, { headers: { Authorization: 'Bot ' + token }, signal: AbortSignal.timeout(10000) });
  if (response.status === 401) throw new Error('Discord rejected the bot token (401). Open Discord Developer Portal → this app → Bot → Token and copy the current token. If you no longer have it, use Reset Token. Run setup again and enter it at “Discord bot token”. Keep it private; do not paste it in chat.');
  if (response.status === 403 || response.status === 404) throw new Error(`Discord ${path} returned ${response.status}. Check that this bot is installed in the Kelus server and has the required permissions.`);
  if (!response.ok) throw new Error(`Discord ${path} returned ${response.status}. Try again later.`);
  return response.json();
}
