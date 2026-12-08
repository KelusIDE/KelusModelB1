import { lazy, Suspense } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import { ToastProvider } from './Toast';
import { ThemeProvider, applyStoredMode } from './theme';
import './tailwind.css';
import './styles.css';

applyStoredMode();
const Train = lazy(() => import('./Train'));
const Images = lazy(() => import('./Images'));
const training = location.pathname === '/train' || location.pathname.startsWith('/train/');
const images = location.pathname === '/images' || location.pathname.startsWith('/images/');
createRoot(document.getElementById('root')!).render(<ThemeProvider><ToastProvider>{images ? <Suspense fallback={<p>Opening image studio…</p>}><Images /></Suspense> : training ? <Suspense fallback={<p>Opening your workshop…</p>}><Train /></Suspense> : <App />}</ToastProvider></ThemeProvider>);
