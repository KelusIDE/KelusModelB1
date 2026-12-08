// XP kept by the Kelus Worker (D1), for the gateway bot on the Mac: it reports chat messages and reads XP for !xp,
// with the shared BOT_API_KEY. The Worker fixes the server and the XP amounts; the bot only says who wrote.

export class RemoteStore {
  constructor(base, key, fetcher = fetch) {
    this.base = base.replace(/\/$/, '');
    this.key = key;
    this.fetcher = fetcher;
  }

  async call(path, init = {}) {
    const response = await this.fetcher(this.base + path, {
      ...init,
      headers: { Authorization: 'Bearer ' + this.key, 'Content-Type': 'application/json' },
      signal: AbortSignal.timeout(8000),
    });
    if (!response.ok) throw new Error(`Kelus Worker ${path.split('?')[0]} answered ${response.status}`);
    return response.json();
  }

  award(_guild, user) {
    return this.call('/bot/award', { method: 'POST', body: JSON.stringify({ user }) });
  }

  xp(_guild, user) {
    return this.call('/bot/xp?user=' + encodeURIComponent(user));
  }

  top(_guild, limit = 10) {
    return this.call('/bot/top?limit=' + limit);
  }
}
