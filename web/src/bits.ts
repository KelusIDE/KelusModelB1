// React Bits components are plain JavaScript, so TypeScript would treat every prop without a default as required.
import type { ComponentType, ReactNode } from 'react';
import CodeSlotsJs from '@/components/CodeSlots';
import LatticeLoaderJs from '@/components/LatticeLoader';
import PeekRatingJs from '@/components/PeekRating';
import SlingButtonJs from '@/components/SlingButton';
import SpringCheckJs from '@/components/SpringCheck';
import SwipeRowJs from '@/components/SwipeRow';
import SwipeToastJs from '@/components/SwipeToast';
import ThoughtLineJs from '@/components/ThoughtLine';

type Bit = ComponentType<Record<string, unknown> & { children?: ReactNode; className?: string }>;
export const CodeSlots = CodeSlotsJs as unknown as Bit;
export const LatticeLoader = LatticeLoaderJs as unknown as Bit;
export const PeekRating = PeekRatingJs as unknown as Bit;
export const SlingButton = SlingButtonJs as unknown as Bit;
export const SpringCheck = SpringCheckJs as unknown as Bit;
export const SwipeRow = SwipeRowJs as unknown as Bit;
export const SwipeToast = SwipeToastJs as unknown as Bit;
export const ThoughtLine = ThoughtLineJs as unknown as Bit;
