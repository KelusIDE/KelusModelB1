import { createContext, useCallback, useContext, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { SwipeToast } from './bits';

const ToastContext = createContext<(title: string) => void>(() => {});
export const useToast = () => useContext(ToastContext);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toast, setToast] = useState<{ id: number; title: string } | null>(null);
  const show = useCallback((title: string) => setToast({ id: Date.now(), title }), []);
  // An open modal dialog sits in the browser's top layer, so a toast has to go inside it to be seen.
  const host = toast && (document.querySelector('dialog[open]') ?? document.body);
  return (
    <ToastContext.Provider value={show}>
      {children}
      {toast && host && createPortal(<SwipeToast key={toast.id} title={toast.title} open duration={2600} width={300} background="var(--ink)" color="var(--bg)"
        fuseColor="var(--brand-blue)" onClose={() => setToast(null)} />, host)}
    </ToastContext.Provider>
  );
}
