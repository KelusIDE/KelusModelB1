import type { ReactNode } from 'react';
import AnimatedContent from '@/components/AnimatedContent';
import { SlingButton } from './bits';
import { Icon } from './Brand';
import { useMedia } from './useMedia';

export function Entrance({ children, className, delay = 0, stagger = 0 }: {
  children: ReactNode; className?: string; delay?: number; stagger?: number;
}) {
  const quiet = useMedia('(prefers-reduced-motion: reduce)');
  if (quiet) return <div className={className}>{children}</div>;
  return <AnimatedContent className={className} trigger="mount" distance={16} duration={0.6}
    initialOpacity={1} delay={delay} stagger={stagger}>{children}</AnimatedContent>;
}

export function SendButton({ disabled, onSend }: { disabled: boolean; onSend: () => void }) {
  const quiet = useMedia('(prefers-reduced-motion: reduce)');
  if (disabled || quiet) return <button id="send" type="submit" aria-label="Send message" disabled={disabled}><Icon name="arrow" /></button>;
  return <SlingButton size={38} padColor="var(--accent)" iconColor="var(--accent-ink)" accentColor="var(--accent)" wellColor="var(--surface-2)" bandColor="var(--line-strong)"
    ariaLabel="Send message" onSend={onSend} particles={10} maxPull={110}><Icon name="arrow" /></SlingButton>;
}
