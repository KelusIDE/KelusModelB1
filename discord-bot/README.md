# Kelus Discord bot

These are the Kelus bot's commands and chat features. The bot is the existing **Kelus** app, client 1568489573259153468.
The work is split between two places:

- **The Kelus Worker** (`../discord-verify`, https://discord.kelus.org) answers every slash command around the clock:
  `/verify`, `/playlist`, `/xp`, `/leaderboard` and the fun commands. It keeps the playlist, XP and trivia answers in D1
  (`bot_*` tables). The command logic lives in `src/` and the Worker imports it (`discord-verify/src/bot.js`).
- **This process** (`src/bot.mjs`, on the Mac) reads chat over the gateway using the Kelus bot token. It runs the spam
  guard, sends chat XP to the Worker (`/bot/award`, using `BOT_API_KEY`) and answers `!xp`, `!top` and `!help`.

When the Mac sleeps, slash commands keep working; the spam guard, XP for chatting and `!xp` stop until it wakes.

- 🎵 **`/playlist`**: `show` and `random` for everyone. `restock` (add links), `remove` and `clear` are for the server
  owner and members with an **Owner** or **Co-Owner** role. Role names ignore case, spaces, dashes and emoji. To use
  other names, set `STAFF_ROLES="Owner,Co-Owner,DJ"`.
- ⭐ **XP**: each message earns 15-25 XP, at most once a minute. Level *n* to *n*+1 costs 5n² + 50n + 100 XP.
  Commands: `!xp`, `!xp @someone`, `!top`, `!help`, `/xp` and `/leaderboard`. A level-up message is posted without pinging.
- 🛡️ **Anti-spam** gives a 1-minute timeout and deletes the spam messages. It triggers on either of these:
  - 3 messages within 30 seconds that use the same kind of words. Messages count as the same when they are 80% alike
    after case, stretched letters ("heyyyy") and punctuation are folded.
  - One word repeated 8 or more times, making up at least 70% of a message.

  The owner, co-owners and anyone with Manage Messages are exempt.
- 🎲 **Fun**: `/8ball` `/coinflip` `/roll` `/rps` `/choose` `/ship` `/rate` `/joke` `/fact` `/trivia` `/hug`
  `/highfive` `/poll` `/avatar` `/help`. In `/trivia`, the first correct button wins.

## Setup

Already done (2026-11-20): the `bot_*` tables, the Worker key (`npm run link`: `~/.config/kani/kelus-bot-api-key` plus
the Worker secret `BOT_API_KEY`), the Worker deploy and `npm run register`.

Left for the server owner:

1. Open the invite link that `npm run register` prints. It adds Manage Messages, Moderate Members, View Channels,
   Send Messages, Embed Links and Read Message History to the Kelus bot's role. Keep that role above `__Member__`.
2. In the Developer Portal, go to the Kelus app's **Bot** page and turn on **Message Content Intent**.
3. Save the token and start the bot:

   ```sh
   cd discord-bot
   npm install
   npm run token   # the Kelus bot token, at a hidden prompt; it goes into the macOS Keychain only
   npm run up      # also: npm run status | logs | down
   ```

   If you have to **Reset Token** to see it, answer `y` when `npm run token` asks. The script then gives the Worker the
   new token as well; `/verify` uses it to give the member role.

Without `BOT_API_KEY`, `src/bot.mjs` runs alone. It keeps its data in `data/bot.sqlite` and answers slash commands
itself, for an app with no Interactions Endpoint URL.

## Development

```sh
npm test
```

The tests cover the spam rules, XP and levels, the playlist and its permissions, trivia, `!xp`, and the slash command
definitions. They need no token or network.

## Ideas for later

- `/daily` coins and a small shop, for example for colour roles.
- Level roles: Level 5, 10 and 20 roles given automatically.
- `/ask`, which answers with Kani through the Kani API, using a server key.
- A music quiz that plays the start of a playlist song for people to guess. This needs voice and `@discordjs/voice`.
- `/suggest`, a suggestion box with 👍/👎 votes in a suggestions channel.
- Starboard: messages with 5 ⭐ are copied to #starboard.
- `/birthday` with a greeting on the day.
- A counting channel where the bot resets the count on a mistake.
- Welcome cards for new members.
- `/giveaway` with a timer and a random winner.
