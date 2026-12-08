import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react';
import { CodeSlots, LatticeLoader, SpringCheck, SwipeRow } from './bits';
import { useToast } from './Toast';
import type { Account, SavedChat, User } from './engine';

function relativeTime(timestamp: SavedChat['updatedAt']) {
  if (!timestamp?.toDate) return 'saving…';
  const seconds = (Date.now() - timestamp.toDate().getTime()) / 1000;
  if (seconds < 60) return 'just now';
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`;
  return timestamp.toDate().toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

export function ChatList({ chats, current, onOpen, onDelete, className = '' }: {
  chats: SavedChat[]; current: string; onOpen: (chat: SavedChat) => void; onDelete: (chat: SavedChat) => Promise<boolean>; className?: string;
}) {
  const toast = useToast();
  const remove = async (chat: SavedChat) => { if (await onDelete(chat)) toast('Chat deleted'); };
  return (
    <ul className={`chat-list ${className}`}>
      {!chats.length && <li className="chat-empty">No saved chats yet. Send a message to start one.</li>}
      {chats.map(chat => (
        <li key={chat.id} aria-current={chat.id === current}>
          <SwipeRow height={54} radius={8} rowColor="var(--surface)" textColor="var(--ink)" actionColor="var(--danger)" drawerColor="var(--surface-2)" actionWidth={72} fullSwipe={false} label={chat.title || 'Untitled chat'}
            onAction={() => void remove(chat)}>
            <button className="chat-item" onClick={() => onOpen(chat)}>
              <span>{chat.title || 'Untitled chat'}</span><small>{relativeTime(chat.updatedAt)}</small>
            </button>
          </SwipeRow>
          <button className="chat-delete" aria-label={`Delete chat: ${chat.title || 'Untitled chat'}`} onClick={() => void remove(chat)}>×</button>
        </li>
      ))}
    </ul>
  );
}


// Asks for the 6-digit code from the email. Verifying is optional for now, so "Later" always works.
function VerifyCode({ account, email, autoSend, onDone, onLater }: { account: Account; email: string; autoSend: boolean; onDone: () => void; onLater: () => void }) {
  const [status, setStatus] = useState<'idle' | 'error' | 'success'>('idle');
  const [note, setNote] = useState({ text: '', error: false });
  const [busy, setBusy] = useState(autoSend ? 'Sending your code' : '');
  const [wait, setWait] = useState(0);
  const [sent, setSent] = useState(false);
  const started = useRef(false);

  const send = useCallback(async () => {
    setBusy('Sending your code');
    setNote({ text: '', error: false });
    try {
      await account.sendCode();
      setSent(true);
      setWait(60);
      setNote({ text: `We sent a code to ${email}. It works for 10 minutes. Check your spam folder too.`, error: false });
    } catch (error) { setNote({ text: account.friendlyError(error), error: true }); }
    setBusy('');
  }, [account, email]);

  useEffect(() => {
    if (autoSend && !started.current) { started.current = true; void send(); }
  }, [autoSend, send]);
  useEffect(() => {
    if (wait <= 0) return;
    const timer = setTimeout(() => setWait(left => left - 1), 1000);
    return () => clearTimeout(timer);
  }, [wait]);

  async function check(code: string) {
    setStatus('idle');
    setBusy('Checking your code');
    setNote({ text: '', error: false });
    try {
      await account.checkCode(code);
      setStatus('success');
      setNote({ text: 'Your Kelus account is verified.', error: false });
      setTimeout(onDone, 1500);
    } catch (error) {
      setStatus('error');
      setNote({ text: account.friendlyError(error), error: true });
    }
    setBusy('');
  }

  return (
    <div id="verify-view" className="animate-pop">
      <div className="eyebrow">Verify your Kelus account</div>
      <div className="verify-steps">
        <SpringCheck label="Kelus account created" checked disabled strike="none" doneOpacity={1} fontSize={13} boxSize={18} boxRadius={6} color="var(--ink)" fillColor="var(--brand-blue)" checkColor="#fff" />
        <SpringCheck label="Email verified" checked={status === 'success'} disabled strike="none" doneOpacity={1} fontSize={13} boxSize={18} boxRadius={6} color="var(--ink)" fillColor="var(--brand-blue)" checkColor="#fff" />
      </div>
      {status !== 'success' && <p className="dialog-copy">Your Kelus account is one sign-in for Kani, the Kelus IDE and everything else we make. Enter the 6-digit code we email to <strong>{email}</strong>.</p>}
      {(sent || autoSend) && <div className="verify-slots"><CodeSlots length={6} status={status} autoFocus disabled={!sent} onChange={() => { if (status === 'error') setStatus('idle'); }} onComplete={check}
        accentColor="var(--accent)" inkColor="var(--ink)" slotColor="var(--surface-2)" digitColor="var(--accent-ink)" dangerColor="var(--danger)" ariaLabel="6-digit code from the email" /></div>}
      <p id="verify-status" role="status" className={note.error ? 'error' : undefined}>{busy ? <LatticeLoader label={busy} showTimer={false} color="var(--brand-blue)" fontSize={12} cellSize={3} gap={1} /> : note.text}</p>
      {status !== 'success' && <div className="dialog-actions">
        <button type="button" id="send-code" disabled={wait > 0} onClick={() => void send()}>{wait > 0 ? `Send a new code (${wait}s)` : sent ? 'Send a new code' : 'Send code'}</button>
        <button type="button" id="verify-later" onClick={onLater}>Later</button>
      </div>}
    </div>
  );
}

export function AccountDialog({ open, onClose, account, user, chats, current, onOpenChat, onDeleteChat, onNewChat }: {
  open: boolean; onClose: () => void; account: Account | null; user: User | null; chats: SavedChat[]; current: string;
  onOpenChat: (chat: SavedChat) => void; onDeleteChat: (chat: SavedChat) => Promise<boolean>; onNewChat: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [status, setStatus] = useState({ text: '', error: false });
  const [justCreated, setJustCreated] = useState(false);
  const [settled, setSettled] = useState(false);
  // Password accounts prove their email with a code. Google and GitHub have already done that.
  const unverified = Boolean(user?.email && !user.emailVerified && user.providerData?.some(p => p.providerId === 'password') && !settled);

  useEffect(() => { setSettled(false); }, [user?.uid]);
  useEffect(() => {
    const element = dialog.current;
    if (!element) return;
    if (open && !element.open) { setStatus({ text: '', error: false }); element.showModal(); }
    if (!open && element.open) element.close();
  }, [open]);

  async function act(action: () => Promise<unknown>, success = '') {
    if (!account) return;
    setStatus({ text: 'Working…', error: false });
    try {
      await action();
      setStatus({ text: success, error: false });
      if (!success) onClose();
    } catch (error) { setStatus({ text: account.friendlyError(error), error: true }); }
  }

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const create = ((event.nativeEvent as SubmitEvent).submitter as HTMLButtonElement | null)?.dataset.mode === 'create';
    if (create) {
      setStatus({ text: 'Working…', error: false });
      account!.createAccount(email.trim(), password).then(() => { setStatus({ text: '', error: false }); setJustCreated(true); },
        error => setStatus({ text: account!.friendlyError(error), error: true }));
      return;
    }
    void act(() => account!.signInEmail(email.trim(), password));
  };
  const forgot = () => {
    if (!email.trim()) { setStatus({ text: 'Enter your email first.', error: true }); return; }
    void act(() => account!.resetPassword(email.trim()), 'If that email has a Kelus account, a reset link is on its way. Check your spam folder too.');
  };

  return (
    <dialog id="account-dialog" className="open:animate-pop backdrop:animate-fade" ref={dialog} aria-labelledby="account-title" onClose={onClose}
      onClick={event => { if (event.target === dialog.current) onClose(); }}>
      <div className="dialog-head"><h2 id="account-title">Kelus account</h2><button id="close-account" className="icon-button" aria-label="Close" onClick={onClose}>×</button></div>
      {!user ? (
        <div id="signed-out-view">
          <p className="dialog-copy">One account for the Kelus IDE and Kani. Signed-in chats are saved to your account and stay up to date on every device. The model itself always runs on this device.</p>
          <form id="email-form" onSubmit={submit}>
            <label>Email<input id="email" type="email" autoComplete="email" required value={email} onChange={event => setEmail(event.target.value)} /></label>
            <label>Password<input id="password" type="password" autoComplete="current-password" minLength={6} required value={password} onChange={event => setPassword(event.target.value)} /></label>
            <div className="dialog-actions"><button type="submit" className="primary" data-mode="signin">Sign in</button><button type="submit" data-mode="create">Create account</button></div>
            <button type="button" id="forgot" className="link" onClick={forgot}>Forgot password?</button>
          </form>
          <div className="divider"><span>or</span></div>
          <div className="providers">
            <button type="button" onClick={() => void act(() => account!.signInWith('google'))}>Continue with Google</button>
            <button type="button" onClick={() => void act(() => account!.signInWith('github'))}>Continue with GitHub</button>
          </div>
        </div>
      ) : (
        <div id="signed-in-view">
          <p className="dialog-copy">Signed in as <strong id="account-email">{user.email || user.displayName || 'your account'}</strong></p>
          {unverified && account && <VerifyCode account={account} email={user.email!} autoSend={justCreated} onDone={() => { setSettled(true); setJustCreated(false); }} onLater={() => { setJustCreated(false); onClose(); }} />}
          <PlanLine user={user} />
          <div className="eyebrow">Saved chats</div>
          <ChatList className="dialog-list" chats={chats} current={current} onOpen={chat => { onOpenChat(chat); onClose(); }} onDelete={onDeleteChat} />
          <div className="dialog-actions">
            <button type="button" id="dialog-new-chat" onClick={() => { onNewChat(); onClose(); }}>New conversation</button>
            <button type="button" id="sign-out" onClick={() => void act(() => account!.signOutUser())}>Sign out</button>
          </div>
        </div>
      )}
      <p id="auth-status" role="status" className={status.error ? 'error' : undefined}>{status.text}</p>
    </dialog>
  );
}

interface Billing { plan: 'free' | 'plus'; renews_at: string | null; cancel_at_period_end: boolean; limits: { web_daily: number; api_daily: number }; today: { web: number; api: number } }

// The account's plan and today's web lookups (search, places, weather), from the Kani API gateway, with a link to
// the Kani Plus page (site/plus/) to upgrade or manage billing.
function PlanLine({ user }: { user: User }) {
  const [billing, setBilling] = useState<Billing | null>(null);
  useEffect(() => {
    let live = true;
    void (async () => {
      try {
        const response = await fetch('https://api.kelus.org/v1/billing', { headers: { Authorization: `Bearer ${await user.getIdToken()}` } });
        if (response.ok && live) setBilling(await response.json());
      } catch { /* offline: the line just stays hidden */ }
    })();
    return () => { live = false; };
  }, [user]);
  if (!billing) return null;
  const plus = billing.plan === 'plus';
  return (
    <p className="dialog-copy plan-line">
      <strong>{plus ? 'Kani Plus' : 'Free plan'}</strong> · {billing.today.web} of {billing.limits.web_daily} web lookups today ·{' '}
      <a href="/plus/">{plus ? 'Manage' : 'Get Kani Plus ($5/month)'}</a>
    </p>
  );
}
