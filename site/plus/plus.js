// Kani Plus page: shows the signed-in account's plan and today's use (GET /v1/billing on the Kani API gateway), and
// sends it to Stripe to subscribe (POST /v1/billing/checkout) or to manage billing (POST /v1/billing/portal).
import { watchUser, signInEmail, signInWith, signOutUser, friendlyError } from '../account.js';

const API = location.hostname === '127.0.0.1' && new URLSearchParams(location.search).get('api') || 'https://api.kelus.org';
const $ = id => document.getElementById(id);
let user = null;

const status = (text, error = false) => { $('status').textContent = text; $('status').classList.toggle('error', error); };
const day = iso => new Date(iso).toLocaleDateString(undefined, { month: 'long', day: 'numeric', year: 'numeric' });

async function call(method, path) {
  const response = await fetch(API + path, { method, headers: { Authorization: `Bearer ${await user.getIdToken()}` } });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error?.message || `The billing service answered ${response.status}.`);
  return data;
}

async function refresh() {
  const data = await call('GET', '/v1/billing');
  const plus = data.plan === 'plus';
  $('plan-name').textContent = plus ? 'Kani Plus' : 'Free';
  $('plan-detail').textContent = plus
    ? (data.cancel_at_period_end ? `Ends on ${day(data.renews_at)}; you will not be charged again.` : data.renews_at ? `Renews on ${day(data.renews_at)}.` : '')
    : 'Upgrade for 500 web lookups and 5,000 API requests a day.';
  $('usage').textContent = `Today: ${data.today.web} of ${data.limits.web_daily} web lookups and ${data.today.api} of ${data.limits.api_daily.toLocaleString()} API requests used (resets 00:00 UTC).`;
  $('upgrade').hidden = plus || !data.can_upgrade;
  $('manage').hidden = !data.can_manage;
  if (!plus && !data.can_upgrade) status('Payments are not open yet. Check back soon.');
  return data;
}

// Back from Stripe: the webhook usually lands within seconds, so look again a few times.
async function afterCheckout() {
  for (let i = 0; i < 6; i++) {
    const data = await refresh().catch(() => null);
    if (data?.plan === 'plus') return;
    await new Promise(resolve => setTimeout(resolve, 2500));
  }
}

async function go(path, button) {
  button.disabled = true;
  status('Opening Stripe…');
  try { location.assign((await call('POST', path)).url); }
  catch (error) { status(error.message, true); button.disabled = false; }
}

watchUser(async current => {
  user = current;
  $('signed-out').hidden = Boolean(user);
  $('signed-in').hidden = !user;
  status('');
  if (!user) return;
  $('who').textContent = 'Signed in as ' + (user.email || 'your Kelus account');
  try {
    if (new URLSearchParams(location.search).has('done')) { $('thanks').hidden = false; await afterCheckout(); }
    else await refresh();
  } catch (error) { status(error.message, true); }
});

$('google').addEventListener('click', () => signInWith('google').catch(error => status(friendlyError(error), true)));
$('github').addEventListener('click', () => signInWith('github').catch(error => status(friendlyError(error), true)));
$('email-form').addEventListener('submit', event => {
  event.preventDefault();
  signInEmail($('email').value, $('password').value).catch(error => status(friendlyError(error), true));
});
$('sign-out').addEventListener('click', () => signOutUser());
$('upgrade').addEventListener('click', () => go('/v1/billing/checkout', $('upgrade')));
$('manage').addEventListener('click', () => go('/v1/billing/portal', $('manage')));
