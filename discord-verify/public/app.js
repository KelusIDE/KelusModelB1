import { initializeApp, getAuth, onAuthStateChanged, signInWithEmailAndPassword, GoogleAuthProvider, signInWithPopup, signOut } from './firebase.js';

const $ = id => document.getElementById(id);
let auth, config, discord, user, captcha = '', widget, captchaPromise, expiryTimer;
let busy = false, authGeneration = 0;
function message(text = '', positive = false) {
  $('message').textContent = text;
  $('message').hidden = !text;
  $('message').classList.toggle('positive', positive);
}
function setBusy(value, button) {
  busy = value;
  if (button) { button.disabled = value; button.setAttribute('aria-busy', String(value)); }
}
function resetCaptcha() {
  captcha = '';
  $('verify').disabled = true;
  if (widget !== undefined) window.turnstile?.reset(widget);
}
function clearCaptcha() {
  captcha = '';
  if (widget !== undefined) window.turnstile?.remove(widget);
  widget = undefined;
  $('human-widget').replaceChildren();
  $('verify').disabled = true;
}
function step(name, state) {
  $(name + '-step').className = 'step ' + state;
  $(name + '-step').querySelector('.step-number').textContent = state === 'complete' ? '✓' : { account: '1', discord: '2', human: '3' }[name];
  const label = $(name + '-state');
  label.textContent = state === 'complete' ? '✓' : state === 'active' ? 'Current' : '—';
  label.classList.toggle('lock-icon', state === 'locked');
  label.setAttribute('aria-label', state === 'complete' ? 'Complete' : state === 'active' ? 'Current step' : 'Locked');
}
function render(verified = false) {
  $('steps').hidden = verified;
  $('success').hidden = !verified;
  $('progress-fill').style.width = verified ? '100%' : discord ? '70%' : user ? '37%' : '6%';
  $('progress-fill').parentElement.setAttribute('aria-valuenow', String(verified ? 3 : discord ? 2 : user ? 1 : 0));
  step('account', user ? 'complete' : 'active');
  step('discord', discord ? 'complete' : user ? 'active' : 'locked');
  step('human', discord ? 'active' : 'locked');
  $('login-panel').hidden = Boolean(user);
  $('sign-out').hidden = !user;
  $('account-description').textContent = user ? (user.email || user.displayName || 'Kelus account signed in') : 'Use your existing Kelus account.';
  $('discord-panel').hidden = !user || Boolean(discord);
  $('disconnect').hidden = !discord;
  $('connect').disabled = !config?.ready;
  $('discord-description').textContent = discord ? discord.name : 'Confirm your Discord profile.';
  $('human-panel').hidden = !discord;
  if (config?.guildId) $('back-discord').href = 'https://discord.com/channels/' + config.guildId;
  if (discord && !verified) loadCaptcha().catch(() => message('The human check could not load. Allow challenges.cloudflare.com, then refresh this page.'));
}
async function api(path, data = {}) {
  if (!auth.currentUser) throw new Error('Sign in to Kelus first.');
  const response = await fetch(path, { method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + await auth.currentUser.getIdToken() }, body: JSON.stringify(data) });
  let result;
  try { result = await response.json(); } catch { throw new Error('Verification could not connect. Please try again.'); }
  if (!response.ok) { const error = new Error(result.error || 'Please try again.'); error.status = response.status; throw error; }
  return result;
}
async function loadCaptcha() {
  if (!config.ready || widget !== undefined) return;
  if (!captchaPromise) captchaPromise = new Promise((resolve, reject) => {
    if (typeof window.turnstile?.render === 'function') { resolve(); return; }
    window.kelusTurnstileReady = resolve;
    const script = document.createElement('script');
    script.src = 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit&onload=kelusTurnstileReady';
    script.async = true;
    script.onerror = () => { captchaPromise = undefined; reject(new Error('Could not load verification.')); };
    document.head.append(script);
  });
  await captchaPromise;
  if (!discord || widget !== undefined) return;
  widget = window.turnstile.render('#human-widget', {
    sitekey: config.sitekey, action: 'discord_verify', theme: 'dark', size: $('human-widget').clientWidth < 300 ? 'compact' : 'flexible',
    callback: token => { captcha = token; $('verify').disabled = !token || busy; },
    'expired-callback': resetCaptcha,
    'error-callback': () => { captcha = ''; $('verify').disabled = true; message('The human check needs another try. Refresh if it does not recover.'); }
  });
}
const authError = error => ({
  'auth/invalid-credential': 'That email and password don’t match. Please try again.',
  'auth/wrong-password': 'That email and password don’t match. Please try again.',
  'auth/user-not-found': 'That email and password don’t match. Please try again.',
  'auth/popup-blocked': 'Allow the sign-in popup, or use your email and password.',
  'auth/unauthorized-domain': 'Google sign-in is not enabled for this address yet. Use your email and password.',
  'auth/network-request-failed': 'Could not connect to Kelus sign-in. Check your connection.',
  'auth/too-many-requests': 'Too many sign-in attempts. Wait a little, then try again.'
}[error.code] || (error.code ? 'Sign-in could not finish. Please try again.' : error.message));

$('login-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (busy || !auth) return;
  message(); setBusy(true, $('sign-in'));
  try { await signInWithEmailAndPassword(auth, $('email').value.trim(), $('password').value); $('password').value = ''; }
  catch (error) { message(authError(error)); }
  finally { setBusy(false, $('sign-in')); }
});
$('google').addEventListener('click', async () => {
  if (busy || !auth) return;
  message(); setBusy(true, $('google'));
  try { await signInWithPopup(auth, new GoogleAuthProvider()); }
  catch (error) { if (error.code !== 'auth/popup-closed-by-user') message(authError(error)); }
  finally { setBusy(false, $('google')); }
});
$('sign-out').addEventListener('click', async () => {
  if (busy) return;
  setBusy(true, $('sign-out'));
  try { await api('/api/disconnect'); } catch {}
  try { await signOut(auth); message(); } catch (error) { message(authError(error)); }
  finally { setBusy(false, $('sign-out')); }
});
$('connect').addEventListener('click', async () => {
  if (busy || !config.ready) return;
  message(); setBusy(true, $('connect'));
  try {
    const result = await api('/api/connect');
    const target = new URL(result.url);
    if (target.origin !== 'https://discord.com' || target.pathname !== '/oauth2/authorize') throw new Error('Discord sign-in could not start.');
    window.location.assign(target.href);
  } catch (error) { message(error.message); setBusy(false, $('connect')); }
});
$('disconnect').addEventListener('click', async () => {
  if (busy) return;
  setBusy(true, $('disconnect')); message();
  try { await api('/api/disconnect'); discord = undefined; clearCaptcha(); render(); }
  catch (error) { message(error.message); }
  finally { setBusy(false, $('disconnect')); }
});
$('verify').addEventListener('click', async () => {
  if (!captcha || busy) return;
  message(); setBusy(true, $('verify'));
  try { const result = await api('/api/verify', { token: captcha }); if (result.verified !== true) throw new Error('Verification could not finish. Please try again.'); render(true); }
  catch (error) { message(error.message); if (error.status === 401) { discord = undefined; clearCaptcha(); render(); } }
  finally { busy = false; $('verify').setAttribute('aria-busy', 'false'); resetCaptcha(); }
});

async function start() {
  try {
    const response = await fetch('/api/config');
    if (!response.ok) throw new Error();
    config = await response.json();
    if (!config.ready) { $('setup-note').textContent = 'Verification opens soon. We’re finishing the server setup.'; $('setup-note').hidden = false; }
    const errors = { session: 'Your Discord connection expired. Connect it again to continue.', cancelled: 'Discord connection cancelled. You can try again when you’re ready.', discord: 'Discord could not finish connecting. Please try again.' };
    const params = new URLSearchParams(location.search);
    if (params.has('error')) message(errors[params.get('error')] || 'Please try connecting Discord again.');
    history.replaceState(null, '', '/');
    auth = getAuth(initializeApp(config.firebase));
    onAuthStateChanged(auth, async current => {
      const generation = ++authGeneration;
      clearTimeout(expiryTimer);
      user = current; discord = undefined; clearCaptcha(); render();
      if (!current || !config.ready) return;
      try {
        const result = await api('/api/session');
        if (generation !== authGeneration) return;
        discord = result.discord; render(result.verified);
        expiryTimer = setTimeout(() => { discord = undefined; clearCaptcha(); render(); message('Your verification session expired. Connect Discord again.'); }, Math.max(0, result.expires * 1000 - Date.now()));
      } catch (error) { if (generation === authGeneration && error.status !== 401) message(error.message); }
    });
  } catch { $('setup-note').textContent = 'Could not connect to verification. Please refresh in a moment.'; $('setup-note').hidden = false; $('sign-in').disabled = true; $('google').disabled = true; }
}
start();
