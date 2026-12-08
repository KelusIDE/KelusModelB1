# Kani API

Developers use Kani in their own apps with an `hpk-` key, through an OpenAI-style chat completions endpoint:

```sh
curl https://api.kelus.org/v1/chat/completions \
  -H "Authorization: Bearer $KANI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "kani-otter-4.12", "messages": [{"role": "user", "content": "hi"}]}'
```

Keys and the public docs: https://kani.kelus.org/developers/ (`site/developers/`). The gateway also answers at
https://kani-api.chatgpt-ai-5-2o2.workers.dev.

```
developer ──hpk- key──▶ gateway (Cloudflare Worker kani-api, D1 kani-api) ──Workers VPC + Tunnel, BACKEND_SECRET──▶ backend (Node, on a Kelus Mac)
key page (site/developers/) ──Firebase ID token──▶ gateway /v1/keys
```

| Part | Where | What it does |
|---|---|---|
| `gateway/` | Cloudflare Worker `kani-api` + D1 `kani-api` | Checks keys (stored only as SHA-256), 10 requests a minute per key, 300 a day per account, 3 keys per account; key management for signed-in Kelus accounts; forwards to the backend |
| `backend/` | A Kelus Mac (`mac-backend.sh`), reached only through the Tunnel | Runs the models in `models.json` with the website's engine (`site/b1.js`), one reply at a time, up to 8 waiting; local helpers, web search and places as in the app |
| `models.json` | both | The model list. Add a model here after exporting it to `site/models/<name>/` |
| `make_space.mjs` | | Copies the backend, the engine files and the int8 weights into one folder (also a Docker Space) |
| `mac-backend.sh` | | Runs that folder and `cloudflared` on a Mac as login services; `status`, `stop` |

Message text is never logged or stored; the backend logs model, source, token counts and time per request.
Web searches go from the backend through the search Worker (`search-worker/`), so the LangSearch key stays in
Cloudflare.

## Kani Plus ($5/month)

| | Visitor | Free account | Kani Plus |
|---|---|---|---|
| Web lookups in chat (search, places, weather) | 10 a day per IP | 30 a day | 500 a day |
| Kani API | none | 300 a day, 10 a minute per key | 5,000 a day, 60 a minute, ahead of free requests |

- `gateway/src/billing.js`: `GET /v1/billing` (plan, limits, today's use), `POST /v1/billing/checkout` (Stripe Checkout URL),
  `POST /v1/billing/portal` (Stripe's manage-billing page), `POST /v1/billing/webhook` (Stripe events; signature checked).
  Plans live in D1 table `plans`; the account stays Plus while Stripe says `active`, `trialing` or `past_due`.
- `../search-worker/src/lookups.js` counts web lookups in the same D1 database (`web_usage`): signed-in accounts by uid
  (the site sends the Firebase ID token), visitors by a daily keyed hash of the IP address.
- The backend's queue (`backend/server.mjs` `queue()`) starts Plus requests (`X-Kani-Priority: 1` from the gateway) first.
- Page: `site/plus/` (plans, sign-in, upgrade and manage buttons, billing terms). Also linked from the developers page
  and the chat's account panel.
- Setup, once: make a Stripe account, then `zsh api/stripe-setup.sh` (test key first, then the live key). It makes the
  product, the $5/month price, the billing-portal settings and the webhook, and stores the secrets with wrangler.
  Then `npx wrangler d1 execute kani-api --remote --file schema.sql` and deploy the gateway, the search Worker and the site.
  With `STRIPE_PRICE_PLUS` empty, everything works and the upgrade button is hidden.

## Test

```sh
cd api && node --test          # backend with the real Kani Seal 3 weights; gateway with D1 in node:sqlite
```

End to end on this Mac (wrangler's local runtime may need an older compatibility date):

```sh
KANI_BACKEND_SECRET=dev PORT=7861 node api/backend/server.mjs &
cd api/gateway && npx wrangler d1 execute kani-api --local --file schema.sql
npx wrangler dev --port 8789 --compatibility-date 2026-07-08 --var BACKEND_URL:http://127.0.0.1:7861 \
  --var BACKEND_SECRET:dev --var FIREBASE_AUTH_EMULATOR:true
```

`FIREBASE_AUTH_EMULATOR` accepts unsigned Auth-emulator tokens, and only on localhost: never set it on the deployed Worker.
The key page talks to a local gateway at `http://127.0.0.1:<port>/developers/?emulators&api=http://localhost:8789`.

## Deploy

The backend runs on a Mac, with no open port: it listens on 127.0.0.1:7861, and `cloudflared` carries the gateway's
requests in through the Cloudflare Tunnel `kani-api-backend`. The Workers VPC service `kani-api-backend`
(01a1b900-5084-7870-a389-03731151847c) points that tunnel at 127.0.0.1:7861 and is bound to the gateway as `BACKEND`,
so only the gateway can reach it. The API is offline while the Mac sleeps, is shut down or has no internet; the
gateway then answers 502 "Kani is offline right now".

1. Secrets, made once and kept outside the repo (chmod 600):
   - `~/.config/kani/backend-secret`: `openssl rand -hex 32`, also the gateway secret `BACKEND_SECRET`.
   - `~/.config/kani/tunnel-token`: the tunnel's token (Cloudflare API `GET /accounts/<id>/cfd_tunnel/<tunnel id>/token`).
2. Backend: `brew install node cloudflared`, then `zsh api/mac-backend.sh`. Run it again after changing `models.json`,
   `backend/` or the engine in `site/`: the services run a copy in `~/Library/Application Support/Kelus/kani-api-backend`.
   Logs in `~/Library/Logs/kani-api/`.
3. Gateway:
   ```sh
   cd api/gateway
   npx wrangler d1 execute kani-api --remote --file schema.sql
   npx wrangler secret put BACKEND_SECRET < ~/.config/kani/backend-secret
   npx wrangler deploy                                   # also serves https://api.kelus.org
   ```
4. Key page: `zsh site-src/deploy-pages.sh` publishes `site/developers/` with the site.

Another host instead of the Mac: build the folder with `node api/make_space.mjs OUT` (it has a Dockerfile), run it
with `KANI_BACKEND_SECRET`, drop `vpc_services` from `gateway/wrangler.jsonc` and set a `BACKEND_URL` var.
`deploy_space.py` uploads it as a Hugging Face Docker Space, which needs a paid Hugging Face plan.
