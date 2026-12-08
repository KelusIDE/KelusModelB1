// Everything the bot remembers, in one SQLite file (node:sqlite, built into Node 22.13+): the music playlist, XP and
// trivia answers. The Kelus Worker keeps the same data in D1 (discord-verify/src/bot.js) with the same methods.
import { mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { MAX_SONGS } from './music.mjs';

export { MAX_SONGS };

export class Store {
  constructor(path) {
    if (path !== ':memory:') mkdirSync(dirname(path), { recursive: true });
    this.db = new DatabaseSync(path);
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      CREATE TABLE IF NOT EXISTS songs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        guild TEXT NOT NULL,
        url TEXT NOT NULL,
        title TEXT,
        added_by TEXT,
        added_at INTEGER NOT NULL,
        UNIQUE (guild, url)
      );
      CREATE TABLE IF NOT EXISTS xp (
        guild TEXT NOT NULL,
        user TEXT NOT NULL,
        xp INTEGER NOT NULL DEFAULT 0,
        messages INTEGER NOT NULL DEFAULT 0,
        last_at INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (guild, user)
      );
      CREATE TABLE IF NOT EXISTS trivia (
        message TEXT NOT NULL,
        user TEXT NOT NULL,
        at INTEGER NOT NULL,
        PRIMARY KEY (message, user)
      );`);
  }

  close() { this.db.close(); }

  // ------------------------------------------------------------------------------------------------ playlist
  songs(guild) {
    return this.db.prepare('SELECT url, title, added_by AS addedBy FROM songs WHERE guild = ? ORDER BY id').all(guild);
  }

  /** entries: [{ url, title }] -> { added, duplicates, full } (full: songs left out because the list is full). */
  addSongs(guild, entries, by, now = Date.now()) {
    const insert = this.db.prepare('INSERT OR IGNORE INTO songs (guild, url, title, added_by, added_at) VALUES (?, ?, ?, ?, ?)');
    let count = this.db.prepare('SELECT COUNT(*) AS n FROM songs WHERE guild = ?').get(guild).n;
    const result = { added: 0, duplicates: 0, full: 0 };
    this.db.exec('BEGIN');
    try {
      for (const { url, title } of entries) {
        if (count >= MAX_SONGS) { result.full++; continue; }
        if (insert.run(guild, url, title || null, by, now).changes) { result.added++; count++; } else result.duplicates++;
      }
      this.db.exec('COMMIT');
    } catch (error) {
      this.db.exec('ROLLBACK');
      throw error;
    }
    return result;
  }

  /** number: 1-based position as /playlist show lists it. Returns the removed song or null. */
  removeSong(guild, number) {
    const song = this.db.prepare('SELECT id, url, title FROM songs WHERE guild = ? ORDER BY id LIMIT 1 OFFSET ?').get(guild, number - 1);
    if (!song) return null;
    this.db.prepare('DELETE FROM songs WHERE id = ?').run(song.id);
    return { url: song.url, title: song.title };
  }

  clearSongs(guild) {
    return Number(this.db.prepare('DELETE FROM songs WHERE guild = ?').run(guild).changes);
  }

  // ------------------------------------------------------------------------------------------------------ XP
  /** A chat message: counts it, and adds `amount` XP if the person's last award was at least cooldownMs ago. */
  award(guild, user, amount, now = Date.now(), cooldownMs = 60_000) {
    const found = this.db.prepare('SELECT xp, messages, last_at AS lastAt FROM xp WHERE guild = ? AND user = ?').get(guild, user);
    const row = found || { xp: 0, messages: 0, lastAt: 0 };
    const awarded = !found || now - row.lastAt >= cooldownMs;
    const after = row.xp + (awarded ? amount : 0);
    this.db.prepare(`INSERT INTO xp (guild, user, xp, messages, last_at) VALUES (?, ?, ?, 1, ?)
      ON CONFLICT (guild, user) DO UPDATE SET xp = excluded.xp, messages = messages + 1, last_at = excluded.last_at`)
      .run(guild, user, after, awarded ? now : row.lastAt);
    return { awarded, before: row.xp, after };
  }

  /** { xp, messages, rank } (rank 1 = most XP; people with no XP yet share the last place). */
  xp(guild, user) {
    const row = this.db.prepare('SELECT xp, messages FROM xp WHERE guild = ? AND user = ?').get(guild, user) || { xp: 0, messages: 0 };
    const above = this.db.prepare('SELECT COUNT(*) AS n FROM xp WHERE guild = ? AND xp > ?').get(guild, row.xp).n;
    return { xp: row.xp, messages: row.messages, rank: above + 1 };
  }

  // --------------------------------------------------------------------------------------------------- trivia
  /** True the first time this person answers this question (a trivia message). */
  triviaAnswer(message, user, now = Date.now()) {
    return Number(this.db.prepare('INSERT OR IGNORE INTO trivia (message, user, at) VALUES (?, ?, ?)').run(message, user, now).changes) === 1;
  }

  /** True for the first right answer to this question only. */
  triviaWin(message, now = Date.now()) {
    return this.triviaAnswer(message, '*', now);
  }

  forgetTrivia(before) {
    this.db.prepare('DELETE FROM trivia WHERE at < ?').run(before);
  }

  top(guild, limit = 10) {
    return this.db.prepare('SELECT user, xp, messages FROM xp WHERE guild = ? AND xp > 0 ORDER BY xp DESC, user LIMIT ?').all(guild, limit);
  }
}
