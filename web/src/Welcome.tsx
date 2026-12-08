import type { ReactNode } from 'react';
import BlurText from '@/components/BlurText';
import DotGrid from '@/components/DotGrid';
import Magnet from '@/components/Magnet';
import { Icon } from './Brand';
import { Entrance } from './SiteMotion';
import { useMedia } from './useMedia';
import { useTheme } from './theme';

const SUGGESTIONS = [
  { label: 'Write some code', prompt: 'Write a Python function to reverse a string.' },
  { label: 'Explain an idea', prompt: 'Explain what a variable is with a simple example.' },
  { label: 'Search the web', prompt: 'Search the web for interesting facts about octopuses.' },
];

export const SHAPE_SUGGESTIONS = [
  { label: 'A mug', prompt: 'a mug with a handle' },
  { label: 'A gear', prompt: 'a gear with 20 teeth' },
  { label: 'A cute dragon', prompt: 'a cute dragon' },
];

export function Welcome({ disabled, onPick, composer, suggestions = SUGGESTIONS }: { disabled: boolean; onPick: (prompt: string) => void; composer: ReactNode; suggestions?: { label: string; prompt: string }[] }) {
  const quiet = useMedia('(prefers-reduced-motion: reduce)');
  const wide = useMedia('(min-width: 900px)');
  const pointer = useMedia('(hover: hover) and (pointer: fine)');
  const { resolved, palette } = useTheme();
  return (
    <section id="welcome" aria-labelledby="welcome-title">
      {wide && !quiet && <div className="welcome-ambient" aria-hidden="true"><DotGrid dotSize={1.8} gap={25}
        baseColor={resolved === 'light' ? '#9da9a0' : '#73809b'} activeColor={palette.accent}
        proximity={90} strength={0.65} glow={0} clickShock={false} intro dpr={1} /></div>}
      <h1 id="welcome-title">{quiet ? 'What can I help with?' : <BlurText as="span" text="What can I help with?" trigger="load" className="justify-center" delay={90} stepDuration={0.4} />}</h1>
      <Entrance delay={0.08}>{composer}</Entrance>
      <Entrance className="suggestions" delay={0.18} stagger={0.09}>
        {suggestions.map(item => <Magnet key={item.label} wrapperClassName="suggestion-magnet" padding={16}
          disabled={disabled || quiet || !pointer} maxOffset={4} magnetStrength={9} tilt={2}>
          <button className="transition-[scale] active:scale-95" data-prompt={item.prompt} disabled={disabled} onClick={() => onPick(item.prompt)}>{item.label}<Icon name="diagonal" /></button>
        </Magnet>)}
      </Entrance>
    </section>
  );
}
