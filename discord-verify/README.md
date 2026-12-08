# Kelus Discord verification

A small dark verification site and HTTP Discord bot at **https://discord.kelus.org**. Runs on Cloudflare Workers; no Mac process or Discord Gateway connection is needed.

`/verify` privately links a member to the site. They sign in with their existing Kelus Firebase account, authorize Discord’s `identify` scope, complete Turnstile, and receive the configured `__Member__` role. Opening the site directly works too. The app does not auto-join servers or read messages.

## Finish setup

The page, Worker, database, custom domain, and code are deployed. Verification stays disabled until real credentials and the role ID are configured. No live human-check/role assignment has been validated yet.

1. Open [your Discord app](https://discord.com/developers/applications/1568489573259153468). Under **OAuth2 → Redirects**, add `https://discord.kelus.org/oauth/discord/callback`.
2. Install the app in server `1554631820560044164` using [this bot installation link](https://discord.com/oauth2/authorize?client_id=1568489573259153468&scope=bot%20applications.commands&permissions=268435456&guild_id=1554631820560044164&disable_guild_select=true). This requests **Manage Roles**, not Administrator. Move its bot role above `__Member__`. Keep a public verification channel visible to everyone; restrict member channels to `__Member__`. Allow everyone **Use Application Commands** in the verification channel.
3. In the Cloudflare **account home** (outside the kelus.org zone), find **Turnstile** using the dashboard search. Click **Add widget**. Name: `Kelus Discord`. Hostname: `discord.kelus.org`. Mode: **Managed**. You can include `localhost` and `127.0.0.1` for local widget work; the production backend accepts only `discord.kelus.org`. Keep the sitekey and secret key for the terminal wizard below. You do not need a DNS record for Turnstile itself.
4. `discord.kelus.org` has already been added to Firebase project `kelus-ide` under **Authorized domains**, preserving the previous domains. Existing Kelus email/password accounts are reused. If changing the hostname later, update [Firebase Authentication settings](https://console.firebase.google.com/project/kelus-ide/authentication/settings) too.
5. Run the setup wizard below. Paste the Discord bot token, OAuth2 client secret and Turnstile secret **only into its hidden terminal prompts**. The wizard verifies the app, looks up the exact member role, checks the bot’s role hierarchy, stores secrets directly in Cloudflare, and redeploys. It never writes secrets into source or local files.

```sh
cd /Users/hashtagpro/Downloads/KelusModelB1/discord-verify
npm run setup
```

6. In Discord’s **General Information**, set **Interactions Endpoint URL** to `https://discord.kelus.org/interactions`. Save it after the wizard has deployed the app’s public signing key. Discord will test a signed ping.
7. Register the server’s `/verify` command. This adds or updates only that command:

```sh
npm run register
```

Paste the bot token at the hidden prompt and press Enter. It is not saved locally. For automation, an existing `DISCORD_BOT_TOKEN` environment variable is also supported.

The setup script uses the globally installed Wrangler next to Node (or an absolute `WRANGLER_BIN` outside the project). Cloudflare account: `11805ac04feb48f5e4fca59da7eda47b`, Worker: `kelus-discord`. It checks the target with `secret list` immediately before each secret write.

If setup reports **Discord 401**, the bot token was rejected. Open [the app’s Bot page](https://discord.com/developers/applications/1568489573259153468/bot) and copy its current **Token**. If you no longer have that token, use **Reset Token** and copy the new value; this invalidates the old token for other bot processes too. Run `npm run setup` again and enter it at the **Discord bot token** prompt. The **OAuth2 client secret** comes from the OAuth2 page, while the **Turnstile secret key** comes from Cloudflare; those are later, separate prompts. Never share any of these secrets in chat.

## Validate before opening the server

Run `/verify` and finish the real browser flow with a server member. Verify that the member role appears and that the success screen links back to the right server. In the browser’s Network panel, repeat the same `/api/verify` request using its already-used Turnstile token: it must return **403** and never grant another role. Do not share the request, Firebase ID token, cookies or headers. Then test a fresh token, an expired session and an account that has not joined the server. The bot must not show success when role assignment fails.

Until this is done, deployment and mocked integration tests are the only validated states. Turnstile keys, Discord dashboard settings and Firebase authorized domains require account setup.

## Development

```sh
npm test
npm run dev
npm run check
```

Node 22.13+ is needed for the SQLite-backed tests. The installed Wrangler’s local runtime supports `2026-07-08`, so the dev script overrides only the local compatibility date. Production uses the current compatibility date. Local dev uses a separate D1 database. Production authentication and role assignment require the HTTPS custom domain; no authentication bypass or test-key acceptance is enabled in production.

The self-hosted `public/firebase.js` SDK comes from `site/vendor/firebase.js` and retains its upstream licenses. The logo comes from `corp-site/public/img/kelus.png`. No root app dependencies or ongoing Kani development files were changed.

## Security and account links

The Worker verifies Firebase RS256 signatures, issuer, audience and expiry. Discord OAuth uses random single-use state, PKCE and a Secure/HttpOnly/SameSite=Lax host-only cookie. The callback stores only the Discord ID and display name; access tokens are discarded. Session expiry is 15 minutes, with hourly cleanup.

Turnstile is redeemed on the server and checked against `discord_verify` and the exact production hostname. Verification is rate-limited; concurrent role grants are locked. Guild and role IDs are server-configured. A browser cannot select an arbitrary member or role. Discord interactions require valid Ed25519 signatures and fresh timestamps. One Kelus account maps to one Discord account; a moderator must handle account changes.

To unlink an account, first remove its member role in Discord. Then remove its sessions and account-link row through an authorized D1 console using a bound account UID; do not accept arbitrary public unlink requests. Expired sessions are deleted automatically; account links remain until unlinked. Invocation request logs are disabled so OAuth callback query strings are not recorded by this Worker’s application logs.

Official references: [Turnstile validation](https://developers.cloudflare.com/turnstile/get-started/server-side-validation/), [Discord OAuth2](https://docs.discord.com/developers/topics/oauth2), [Discord interactions](https://docs.discord.com/developers/interactions/receiving-and-responding), [Worker custom domains](https://developers.cloudflare.com/workers/configuration/routing/custom-domains/).
