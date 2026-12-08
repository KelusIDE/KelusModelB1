CREATE TABLE IF NOT EXISTS verification_sessions (
  id TEXT PRIMARY KEY,
  uid TEXT NOT NULL,
  state_hash TEXT UNIQUE,
  verifier TEXT,
  expires INTEGER NOT NULL,
  discord_id TEXT,
  discord_name TEXT,
  status TEXT NOT NULL DEFAULT 'pending'
);
CREATE INDEX IF NOT EXISTS verification_expiry ON verification_sessions(expires);
CREATE TABLE IF NOT EXISTS account_links (
  uid TEXT PRIMARY KEY,
  discord_id TEXT NOT NULL UNIQUE,
  guild_id TEXT NOT NULL,
  verified_at INTEGER
);
-- Kelus bot (src/bot.js): the music playlist, chat XP and trivia answers
CREATE TABLE IF NOT EXISTS bot_songs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  guild TEXT NOT NULL,
  url TEXT NOT NULL,
  title TEXT,
  added_by TEXT,
  added_at INTEGER NOT NULL,
  UNIQUE (guild, url)
);
CREATE TABLE IF NOT EXISTS bot_xp (
  guild TEXT NOT NULL,
  user TEXT NOT NULL,
  xp INTEGER NOT NULL DEFAULT 0,
  messages INTEGER NOT NULL DEFAULT 0,
  last_at INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (guild, user)
);
CREATE TABLE IF NOT EXISTS bot_trivia (
  message TEXT NOT NULL,
  user TEXT NOT NULL,
  at INTEGER NOT NULL,
  PRIMARY KEY (message, user)
);
