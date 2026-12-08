


import {
  initializeApp, getAuth, onAuthStateChanged, signInWithEmailAndPassword, createUserWithEmailAndPassword,
  sendPasswordResetEmail, signInWithPopup, signOut, GoogleAuthProvider, GithubAuthProvider, connectAuthEmulator,
  getFirestore, collection, doc, setDoc, deleteDoc, onSnapshot, query, orderBy, limit, serverTimestamp, connectFirestoreEmulator,
} from './vendor/firebase.js';

const app = initializeApp({ apiKey: 'AIzaSyBakQH8Zk7_Wkh-r7fqEW6FEjqLb-hQfdI', authDomain: 'kelus-ide.firebaseapp.com', projectId: 'kelus-ide' });
const auth = getAuth(app), db = getFirestore(app);

if (location.hostname === '127.0.0.1' && new URLSearchParams(location.search).has('emulators')) {
  connectAuthEmulator(auth, 'http://127.0.0.1:9099', { disableWarnings: true });
  connectFirestoreEmulator(db, '127.0.0.1', 8080);
}
export const MAX_SAVED_MESSAGES = 200;

export const watchUser = callback => onAuthStateChanged(auth, callback);
export const signInEmail = (email, password) => signInWithEmailAndPassword(auth, email, password);
export const createAccount = (email, password) => createUserWithEmailAndPassword(auth, email, password);

// Kelus's own emails (6-digit codes, password resets) go through the API gateway and Resend.
const EMAIL_API = (location.hostname === '127.0.0.1' && new URLSearchParams(location.search).has('emulators') ? 'http://127.0.0.1:8787' : 'https://kani-api.chatgpt-ai-5-2o2.workers.dev') + '/v1/auth/email/';
async function emailRequest(path, body, token) {
  const response = await fetch(EMAIL_API + path, { method: 'POST', body: JSON.stringify(body),
    headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) } });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new Error(data.error?.message || 'Kelus email is not available right now.'), { status: response.status, reason: data.error?.code });
  return data;
}
export const sendCode = async () => emailRequest('code', {}, await auth.currentUser.getIdToken());
export async function checkCode(code) {
  await emailRequest('code/check', { code }, await auth.currentUser.getIdToken());
  await auth.currentUser.reload();
  await auth.currentUser.getIdToken(true);
}
// If our email is down, Firebase can still send a reset link of its own.
export const resetPassword = email => emailRequest('reset', { email }).catch(error => {
  if (error.status >= 500 || !error.status) return sendPasswordResetEmail(auth, email);
  throw error;
});
export const signInWith = provider => signInWithPopup(auth, provider === 'github' ? new GithubAuthProvider() : new GoogleAuthProvider());
export const signOutUser = () => signOut(auth);

const chats = uid => collection(db, 'users', uid, 'b1Chats');


export function watchChats(uid, callback, onError) {
  return onSnapshot(query(chats(uid), orderBy('updatedAt', 'desc'), limit(50)), snapshot => {
    callback(snapshot.docs.map(item => ({ id: item.id, pending: item.metadata.hasPendingWrites, ...item.data({ serverTimestamps: 'estimate' }) })));
  }, onError);
}

export function saveChat(uid, id, messages, { created, model = 'b1-v3' }) {
  const first = messages.find(message => message.role === 'user')?.content.trim().replace(/\s+/g, ' ') || 'New chat';
  const title = first.length > 60 ? first.slice(0, 59) + '…' : first;
  const stored = messages.slice(-MAX_SAVED_MESSAGES).map(({ role, content, source }) => source ? { role, content, source } : { role, content });
  return setDoc(doc(chats(uid), id), {
    title, messages: stored, model: String(model).slice(0, 40), updatedAt: serverTimestamp(), ...(created ? {} : { createdAt: serverTimestamp() }),
  }, { merge: true });
}

export const deleteChat = (uid, id) => deleteDoc(doc(chats(uid), id));

const MESSAGES = {
  'auth/invalid-credential': 'Email or password is incorrect.',
  'auth/invalid-email': 'Enter a valid email address.',
  'auth/missing-password': 'Enter your password.',
  'auth/weak-password': 'Use a password with at least 6 characters.',
  'auth/email-already-in-use': 'An account with this email already exists. Sign in instead.',
  'auth/too-many-requests': 'Too many attempts. Wait a moment and try again.',
  'auth/popup-closed-by-user': 'Sign-in window was closed.',
  'auth/popup-blocked': 'The browser blocked the sign-in window. Allow pop-ups for this site.',
  'auth/unauthorized-domain': 'Google and GitHub sign-in are not enabled for this site yet. Use email instead.',
  'auth/account-exists-with-different-credential': 'This email already uses another sign-in method.',
  'auth/network-request-failed': 'Network error. Check your connection.',
  'permission-denied': 'Saving was refused. Sign in again.',
};
export const friendlyError = error => MESSAGES[error?.code] || error?.message || 'Something went wrong.';
