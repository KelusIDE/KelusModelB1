#!/bin/zsh
# One-time Stripe setup for Kani Plus (api/gateway/src/billing.js). Run it yourself after making a Stripe account:
#
#   zsh api/stripe-setup.sh            # asks for the Stripe secret key at a hidden prompt (sk_test_… first, then sk_live_…)
#
# It creates (or finds) the "Kani Plus" product and its $5/month price, the customer billing portal settings and the
# webhook to https://api.kelus.org/v1/billing/webhook, then stores STRIPE_SECRET_KEY and STRIPE_WEBHOOK_SECRET as Worker
# secrets (wrangler, from stdin) and writes the price and portal ids into api/gateway/wrangler.jsonc. The key never
# appears in a command line, a file or the output. Deploy afterwards: cd api/gateway && npx wrangler deploy.
set -euo pipefail
cd ${0:A:h}/gateway
print -n "Stripe secret key (hidden): "; read -rs KEY; print
[[ $KEY == sk_test_* || $KEY == sk_live_* || $KEY == rk_* ]] || { print "That does not look like a Stripe secret key."; exit 1; }
stripe() {  # stripe METHOD PATH [form fields...]: the key goes to curl on stdin, never in its arguments
  local method=$1 path=$2; shift 2
  local args=(); for f in "$@"; do args+=(--data-urlencode "$f"); done
  print -r -- "header = \"Authorization: Bearer $KEY\"" | curl -sS -K - -X $method "https://api.stripe.com/v1/$path" ${args[@]+"${args[@]}"}
}
field() { python3 -I -c "import json,sys; d=json.load(sys.stdin); e=d.get('error'); sys.exit('Stripe: '+e.get('message','error')) if e else print(eval('d'+sys.argv[1]))" "$1"; }

PRICE=$(stripe GET 'prices?lookup_keys[]=kani_plus_monthly&active=true' | field "['data'][0]['id'] if d['data'] else ''")
if [[ -z $PRICE ]]; then
  PRODUCT=$(stripe POST products 'name=Kani Plus' 'description=More web lookups in Kani chat and more Kani API requests a day.' | field "['id']")
  PRICE=$(stripe POST prices "product=$PRODUCT" unit_amount=500 currency=usd 'recurring[interval]=month' lookup_key=kani_plus_monthly | field "['id']")
  print "Made the Kani Plus price ($PRICE)."
else
  print "Found the Kani Plus price ($PRICE)."
fi
PORTAL=$(stripe POST billing_portal/configurations 'business_profile[headline]=Kani Plus by Kelus Corp.' \
  'features[invoice_history][enabled]=true' 'features[payment_method_update][enabled]=true' \
  'features[subscription_cancel][enabled]=true' 'features[subscription_cancel][mode]=at_period_end' \
  'default_return_url=https://kani.kelus.org/plus/' | field "['id']")
print "Made the billing portal settings ($PORTAL)."
HOOK=https://api.kelus.org/v1/billing/webhook
OLD=$(stripe GET 'webhook_endpoints?limit=100' | field "' '.join(e['id'] for e in d['data'] if e['url']=='$HOOK')")
for id in ${=OLD}; do stripe DELETE webhook_endpoints/$id > /dev/null; print "Replaced the old webhook $id."; done
stripe POST webhook_endpoints "url=$HOOK" 'enabled_events[]=checkout.session.completed' 'enabled_events[]=customer.subscription.created' \
  'enabled_events[]=customer.subscription.updated' 'enabled_events[]=customer.subscription.deleted' 'description=Kani Plus (kani-api Worker)' \
  | field "['secret']" | npx wrangler secret put STRIPE_WEBHOOK_SECRET > /dev/null
print -r -- "$KEY" | npx wrangler secret put STRIPE_SECRET_KEY > /dev/null
unset KEY
python3 -I - "$PRICE" "$PORTAL" <<'PY'
import re, sys
from pathlib import Path
p = Path('wrangler.jsonc'); s = p.read_text()
s = re.sub(r'"STRIPE_PRICE_PLUS": "[^"]*"', f'"STRIPE_PRICE_PLUS": "{sys.argv[1]}"', s)
s = re.sub(r'"STRIPE_PORTAL_CONFIG": "[^"]*"', f'"STRIPE_PORTAL_CONFIG": "{sys.argv[2]}"', s)
p.write_text(s)
PY
print "Stored STRIPE_SECRET_KEY and STRIPE_WEBHOOK_SECRET in the Worker and the ids in wrangler.jsonc."
print "Next: npx wrangler d1 execute kani-api --remote --file schema.sql, then npx wrangler deploy (gateway) and deploy search-worker."
