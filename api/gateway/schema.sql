

CREATE TABLE IF NOT EXISTS api_keys (
  id TEXT PRIMARY KEY,
  hash TEXT NOT NULL UNIQUE,
  hint TEXT NOT NULL,
  owner TEXT NOT NULL,
  name TEXT NOT NULL,
  created INTEGER NOT NULL,
  last_used INTEGER,
  requests INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS api_keys_owner ON api_keys (owner);


CREATE TABLE IF NOT EXISTS api_usage (
  owner TEXT NOT NULL,
  day TEXT NOT NULL,
  requests INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (owner, day)
);

CREATE TABLE IF NOT EXISTS auth_email_limits (
  key TEXT NOT NULL,
  day TEXT NOT NULL,
  requests INTEGER NOT NULL DEFAULT 0,
  last_sent INTEGER NOT NULL,
  PRIMARY KEY (key, day)
);

CREATE TABLE IF NOT EXISTS auth_email_codes (
  uid TEXT PRIMARY KEY,
  email TEXT NOT NULL,
  hash TEXT NOT NULL,
  expires INTEGER NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0
);

-- Kani Plus (src/billing.js): one row per Kelus account that ever started a Stripe subscription.
CREATE TABLE IF NOT EXISTS plans (
  uid TEXT PRIMARY KEY,
  customer TEXT,
  subscription TEXT,
  status TEXT,
  period_end INTEGER,
  cancel_at_period_end INTEGER NOT NULL DEFAULT 0,
  updated INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS plans_customer ON plans (customer);

-- Stripe webhook event ids already handled (Stripe can send one more than once).
CREATE TABLE IF NOT EXISTS stripe_events (
  id TEXT PRIMARY KEY,
  type TEXT NOT NULL,
  received INTEGER NOT NULL
);

-- Web lookups (search, places, weather) a day, written by the search Worker "somewhat": who is "user:<uid>" for a
-- signed-in account, or "ip:<keyed hash of the address and day>" for a visitor who is not signed in.
CREATE TABLE IF NOT EXISTS web_usage (
  who TEXT NOT NULL,
  day TEXT NOT NULL,
  lookups INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (who, day)
);
