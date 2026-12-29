import type { CodeLanguage, Difficulty, TrackId } from '@shared/types';

export interface TrackStyle {
  id: TrackId;
  label: string;
  shortLabel: string;
  hex: string;
  badge: string;
  badgeActive: string;
  border: string;
  borderHover: string;
  glow: string;
  text: string;
  dot: string;
  surfaceTint: string;
}

export const TRACK_ORDER: TrackId[] = ['cuda', 'triton', 'pytorch', 'math', 'quant', 'hft'];

export const TRACK_STYLES: Record<TrackId, TrackStyle> = {
  cuda: {
    id: 'cuda',
    label: 'CUDA C++',
    shortLabel: 'CUDA',
    hex: '#10b981',
    badge: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/25',
    badgeActive: 'bg-emerald-500/20 text-emerald-200 border-emerald-400/60 shadow-[0_0_16px_rgba(16,185,129,0.22)]',
    border: 'border-emerald-500/30',
    borderHover: 'hover:border-emerald-400/60',
    glow: 'shadow-[0_0_24px_rgba(16,185,129,0.12)]',
    text: 'text-emerald-400',
    dot: 'bg-emerald-400',
    surfaceTint: 'from-emerald-500/10 via-transparent to-transparent',
  },
  triton: {
    id: 'triton',
    label: 'OpenAI Triton',
    shortLabel: 'Triton',
    hex: '#06b6d4',
    badge: 'bg-cyan-500/10 text-cyan-300 border-cyan-500/25',
    badgeActive: 'bg-cyan-500/20 text-cyan-200 border-cyan-400/60 shadow-[0_0_16px_rgba(6,182,212,0.22)]',
    border: 'border-cyan-500/30',
    borderHover: 'hover:border-cyan-400/60',
    glow: 'shadow-[0_0_24px_rgba(6,182,212,0.12)]',
    text: 'text-cyan-400',
    dot: 'bg-cyan-400',
    surfaceTint: 'from-cyan-500/10 via-transparent to-transparent',
  },
  pytorch: {
    id: 'pytorch',
    label: 'PyTorch Internals',
    shortLabel: 'PyTorch',
    hex: '#f97316',
    badge: 'bg-orange-500/10 text-orange-300 border-orange-500/25',
    badgeActive: 'bg-orange-500/20 text-orange-200 border-orange-400/60 shadow-[0_0_16px_rgba(249,115,22,0.22)]',
    border: 'border-orange-500/30',
    borderHover: 'hover:border-orange-400/60',
    glow: 'shadow-[0_0_24px_rgba(249,115,22,0.12)]',
    text: 'text-orange-400',
    dot: 'bg-orange-400',
    surfaceTint: 'from-orange-500/10 via-transparent to-transparent',
  },
  math: {
    id: 'math',
    label: 'Math Foundations',
    shortLabel: 'Math',
    hex: '#38bdf8',
    badge: 'bg-sky-500/10 text-sky-300 border-sky-500/25',
    badgeActive: 'bg-sky-500/20 text-sky-200 border-sky-400/60 shadow-[0_0_16px_rgba(56,189,248,0.22)]',
    border: 'border-sky-500/30',
    borderHover: 'hover:border-sky-400/60',
    glow: 'shadow-[0_0_24px_rgba(56,189,248,0.12)]',
    text: 'text-sky-400',
    dot: 'bg-sky-400',
    surfaceTint: 'from-sky-500/10 via-transparent to-transparent',
  },
  quant: {
    id: 'quant',
    label: 'Quant Research',
    shortLabel: 'Quant',
    hex: '#8b5cf6',
    badge: 'bg-violet-500/10 text-violet-300 border-violet-500/25',
    badgeActive: 'bg-violet-500/20 text-violet-200 border-violet-400/60 shadow-[0_0_16px_rgba(139,92,246,0.22)]',
    border: 'border-violet-500/30',
    borderHover: 'hover:border-violet-400/60',
    glow: 'shadow-[0_0_24px_rgba(139,92,246,0.12)]',
    text: 'text-violet-400',
    dot: 'bg-violet-400',
    surfaceTint: 'from-violet-500/10 via-transparent to-transparent',
  },
  hft: {
    id: 'hft',
    label: 'HFT Systems',
    shortLabel: 'HFT',
    hex: '#f43f5e',
    badge: 'bg-rose-500/10 text-rose-300 border-rose-500/25',
    badgeActive: 'bg-rose-500/20 text-rose-200 border-rose-400/60 shadow-[0_0_16px_rgba(244,63,94,0.22)]',
    border: 'border-rose-500/30',
    borderHover: 'hover:border-rose-400/60',
    glow: 'shadow-[0_0_24px_rgba(244,63,94,0.12)]',
    text: 'text-rose-400',
    dot: 'bg-rose-400',
    surfaceTint: 'from-rose-500/10 via-transparent to-transparent',
  },
};

export const DIFFICULTY_META: Record<Difficulty, { label: string; className: string }> = {
  foundations: {
    label: 'Foundations',
    className: 'bg-sky-500/10 text-sky-300 border-sky-500/20',
  },
  intermediate: {
    label: 'Intermediate',
    className: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/20',
  },
  advanced: {
    label: 'Advanced',
    className: 'bg-amber-500/10 text-amber-300 border-amber-500/20',
  },
  frontier: {
    label: 'Frontier',
    className: 'bg-rose-500/10 text-rose-300 border-rose-500/25',
  },
};

export const TIER_META: Record<1 | 2 | 3 | 4 | 5, { title: string; subtitle: string }> = {
  1: {
    title: 'Foundations',
    subtitle: 'Thread indexing, strides, memory layout & numerical essentials',
  },
  2: {
    title: 'Memory & Stability',
    subtitle: 'Coalescing, shared memory, bank conflicts & online numerics',
  },
  3: {
    title: 'Parallel Primitives',
    subtitle: 'Warp reductions, prefix scans, Triton blocks & factor math',
  },
  4: {
    title: 'High-Throughput Kernels & HFT',
    subtitle: 'Tiled GEMM, lock-free queues, orderbook engines & Monte Carlo',
  },
  5: {
    title: 'Frontier Fused Kernels',
    subtitle: 'Flash-style fusion, custom autograd & ultra-low-latency pipelines',
  },
};

export function getLanguageLabel(language: CodeLanguage, track: TrackId): string {
  if (language === 'cuda') return 'CUDA C++';
  if (language === 'cpp') return 'C++20';
  if (track === 'triton') return 'Triton Python';
  if (track === 'pytorch') return 'PyTorch Python';
  return 'Python 3';
}

export function getExecutionModeLabel(mode: string): string {
  switch (mode) {
    case 'cpp-gpp-local':
      return 'g++ C++20';
    case 'python-local':
      return 'Python 3';
    case 'cuda-static-analyzer':
      return 'CUDA Static Analyzer';
    case 'triton-static-analyzer':
      return 'Triton Analyzer';
    case 'cuda-semantic-verifier':
      return 'CUDA Sim + Semantic Verifier';
    case 'triton-semantic-verifier':
      return 'Triton Sim + Semantic Verifier';
    default:
      return mode;
  }
}

export function formatMMSS(totalSeconds: number): string {
  const clamped = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function formatMinutesLabel(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  if (mins < 60) return `${mins}m`;
  const hrs = Math.floor(mins / 60);
  const rem = mins % 60;
  return rem > 0 ? `${hrs}h ${rem}m` : `${hrs}h`;
}

export function formatTimestamp(iso: string): string {
  try {
    const d = new Date(iso);
    return d.toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return iso;
  }
}
