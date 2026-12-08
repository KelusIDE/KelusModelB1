# Kelus account email

The gateway (`gateway/src/email.js`) sends Kelus's own emails through Resend from `noreply@kelus.org`:

- `POST /v1/auth/email/code`: signed in; emails a 6-digit code to the address on the sign-in token, never one from the request.
- `POST /v1/auth/email/code/check`: signed in; checks the code and marks the Firebase account verified. A code works for 10 minutes and 5 tries, and only its keyed hash is stored.
- `POST /v1/auth/email/reset`: emails a password reset link, and answers the same whether or not the account exists.

Limits per day: 8 per account or email (one a minute), 20 per IP address, 80 overall.

Secrets, set with `wrangler secret put` and never kept in source, chat or logs:

- `RESEND_API_KEY`: a Sending access key for `kelus.org`.
- `FIREBASE_SERVICE_ACCOUNT`: JSON key of a service account limited to the Firebase Authentication Admin role.

Until both exist these routes answer 503, and the site says verification is unavailable. Tests: `node --test` in `api/`.
