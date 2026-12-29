import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  Box,
  CheckCircle2,
  Clock,
  Flame,
  Lock,
  Plus,
  Search,
  Sigma,
  Sparkles,
  Target,
  Trash2,
  TrendingUp,
  Zap,
} from 'lucide-react';
import type { ProblemDefinition, ProblemProgress, TrackId, UserStats } from '@shared/types';
import { TRACK_META, getRecommendedNextProblems } from '@shared/curriculum';
import { DIFFICULTY_META, TIER_META, TRACK_ORDER, TRACK_STYLES } from './trackTheme';

interface SkillTreeViewProps {
  problems: ProblemDefinition[];
  progress: Record<string, ProblemProgress>;
  stats: UserStats;
  activeCommitment: { problemId: string; date: string } | null;
  onSelectProblem: (problemId: string) => void;
  onOpenCustomModal: () => void;
  onDeleteCustomProblem: (id: string) => Promise<void>;
}

type StatusFilter = 'all' | 'ready' | 'in_progress' | 'completed';

interface EdgeSegment {
  id: string;
  from: string;
  to: string;
  path: string;
  satisfied: boolean;
}

export function SkillTreeView({
  problems,
  progress,
  stats,
  activeCommitment,
  onSelectProblem,
  onOpenCustomModal,
  onDeleteCustomProblem,
}: SkillTreeViewProps) {
  const [trackFilter, setTrackFilter] = useState<'all' | TrackId>('all');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');
  const [search, setSearch] = useState('');
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const dagContainerRef = useRef<HTMLDivElement>(null);
  const nodeRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [edges, setEdges] = useState<EdgeSegment[]>([]);
  const [svgSize, setSvgSize] = useState({ width: 0, height: 0 });

  const problemMap = useMemo(() => {
    const map = new Map<string, ProblemDefinition>();
    for (const p of problems) map.set(p.id, p);
    return map;
  }, [problems]);

  const completedIds = useMemo(() => {
    const set = new Set<string>();
    for (const [id, entry] of Object.entries(progress)) {
      if (entry.status === 'completed') set.add(id);
    }
    return set;
  }, [progress]);

  const unlockedMap = useMemo(() => {
    const map = new Map<string, boolean>();
    for (const p of problems) {
      const ok = p.prerequisites.every((pre) => completedIds.has(pre));
      map.set(p.id, ok);
    }
    return map;
  }, [problems, completedIds]);

  const dependentsMap = useMemo(() => {
    const map = new Map<string, string[]>();
    for (const p of problems) {
      for (const pre of p.prerequisites) {
        const list = map.get(pre) ?? [];
        list.push(p.id);
        map.set(pre, list);
      }
    }
    return map;
  }, [problems]);

  const recommended = useMemo(
    () => getRecommendedNextProblems(completedIds, problems, 3),
    [completedIds, problems]
  );

  const committedProblem = useMemo(() => {
    if (!activeCommitment) return null;
    return problemMap.get(activeCommitment.problemId) ?? null;
  }, [activeCommitment, problemMap]);

  const trackStats = useMemo(() => {
    const out = new Map<TrackId, { total: number; done: number }>();
    for (const id of TRACK_ORDER) out.set(id, { total: 0, done: 0 });
    for (const p of problems) {
      const entry = out.get(p.track) ?? { total: 0, done: 0 };
      entry.total += 1;
      if (completedIds.has(p.id)) entry.done += 1;
      out.set(p.track, entry);
    }
    return out;
  }, [problems, completedIds]);

  const filteredProblems = useMemo(() => {
    const q = search.trim().toLowerCase();
    return problems.filter((p) => {
      if (trackFilter !== 'all' && p.track !== trackFilter) return false;
      const status = progress[p.id]?.status ?? 'not_started';
      const unlocked = unlockedMap.get(p.id) ?? false;
      if (statusFilter === 'completed' && status !== 'completed') return false;
      if (statusFilter === 'in_progress' && status !== 'in_progress') return false;
      if (statusFilter === 'ready' && (status === 'completed' || !unlocked)) return false;

      if (q) {
        const haystack = [
          p.title,
          p.tagline,
          p.track,
          p.slug,
          p.extensions.quant ?? '',
          p.extensions.hft ?? '',
          p.extensions.math ?? '',
        ]
          .join(' ')
          .toLowerCase();
        if (!haystack.includes(q)) return false;
      }
      return true;
    });
  }, [problems, trackFilter, statusFilter, search, progress, unlockedMap]);

  const tiers = useMemo(() => {
    const buckets: Record<1 | 2 | 3 | 4 | 5, ProblemDefinition[]> = {
      1: [],
      2: [],
      3: [],
      4: [],
      5: [],
    };
    for (const p of filteredProblems) {
      buckets[p.tier].push(p);
    }
    return ([1, 2, 3, 4, 5] as const).map((tier) => ({
      tier,
      meta: TIER_META[tier],
      items: buckets[tier],
      totalInTier: problems.filter((p) => p.tier === tier).length,
      doneInTier: problems.filter((p) => p.tier === tier && completedIds.has(p.id)).length,
    }));
  }, [filteredProblems, problems, completedIds]);

  // Highlighted upstream prereqs & downstream dependents when hovering a card
  const highlightedRelations = useMemo(() => {
    const prereqs = new Set<string>();
    const dependents = new Set<string>();
    if (!hoveredId) return { prereqs, dependents };

    const active = problemMap.get(hoveredId);
    if (active) {
      for (const pre of active.prerequisites) prereqs.add(pre);
    }
    for (const dep of dependentsMap.get(hoveredId) ?? []) {
      dependents.add(dep);
    }
    return { prereqs, dependents };
  }, [hoveredId, problemMap, dependentsMap]);

  // Measure DOM nodes to render crisp Bezier DAG dependency edges
  useLayoutEffect(() => {
    const computeEdges = () => {
      const container = dagContainerRef.current;
      if (!container) return;
      const cRect = container.getBoundingClientRect();
      if (cRect.width === 0 || cRect.height === 0) return;

      const visibleIds = new Set(filteredProblems.map((p) => p.id));
      const nextEdges: EdgeSegment[] = [];

      for (const p of filteredProblems) {
        const toEl = nodeRefs.current[p.id];
        if (!toEl) continue;
        const toRect = toEl.getBoundingClientRect();
        const x2 = toRect.left - cRect.left + toRect.width / 2;
        const y2 = toRect.top - cRect.top;

        for (const preId of p.prerequisites) {
          if (!visibleIds.has(preId)) continue;
          const fromEl = nodeRefs.current[preId];
          if (!fromEl) continue;
          const fromRect = fromEl.getBoundingClientRect();
          const x1 = fromRect.left - cRect.left + fromRect.width / 2;
          const y1 = fromRect.top - cRect.top + fromRect.height;

          const dy = Math.max(28, Math.abs(y2 - y1) * 0.48);
          const path = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${x1.toFixed(1)} ${(y1 + dy).toFixed(1)}, ${x2.toFixed(1)} ${(y2 - dy).toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
          nextEdges.push({
            id: `${preId}->${p.id}`,
            from: preId,
            to: p.id,
            path,
            satisfied: completedIds.has(preId),
          });
        }
      }

      setSvgSize({ width: cRect.width, height: cRect.height });
      setEdges(nextEdges);
    };

    computeEdges();
    const raf = requestAnimationFrame(computeEdges);

    const observer = new ResizeObserver(computeEdges);
    if (dagContainerRef.current) observer.observe(dagContainerRef.current);
    window.addEventListener('resize', computeEdges);

    return () => {
      cancelAnimationFrame(raf);
      observer.disconnect();
      window.removeEventListener('resize', computeEdges);
    };
  }, [filteredProblems, completedIds]);

  // Also recompute edges after fonts/layout settle
  useEffect(() => {
    const t = window.setTimeout(() => {
      window.dispatchEvent(new Event('resize'));
    }, 120);
    return () => window.clearTimeout(t);
  }, []);

  const totalPct =
    problems.length > 0 ? Math.round((completedIds.size / problems.length) * 100) : 0;

  return (
    <div className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 space-y-6">
      {/* Hero Daily Lock-In Banner */}
      <section className="relative overflow-hidden rounded-3xl border border-slate-800/90 bg-gradient-to-br from-[#0b1120] via-[#090d16] to-[#0a1219] p-6 shadow-2xl shadow-black/40">
        {/* Decorative ambient glow + grid */}
        <div className="pointer-events-none absolute -left-24 -top-24 h-72 w-72 rounded-full bg-emerald-500/10 blur-3xl" />
        <div className="pointer-events-none absolute -right-24 -bottom-24 h-72 w-72 rounded-full bg-cyan-500/10 blur-3xl" />
        <div
          className="pointer-events-none absolute inset-0 opacity-[0.04]"
          style={{
            backgroundImage:
              'linear-gradient(to right, #94a3b8 1px, transparent 1px), linear-gradient(to bottom, #94a3b8 1px, transparent 1px)',
            backgroundSize: '36px 36px',
          }}
        />

        <div className="relative z-10 flex flex-col gap-6 lg:flex-row lg:items-start lg:justify-between">
          <div className="max-w-xl space-y-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 font-mono text-[11px] font-semibold uppercase tracking-wider text-emerald-300">
                <Target className="h-3 w-3" />
                Daily Lock-In
              </span>
              {stats.todayGoalMet ? (
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 font-mono text-[11px] text-emerald-200">
                  <CheckCircle2 className="h-3 w-3" />
                  Quota Secured Today
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/35 bg-amber-500/10 px-2.5 py-1 font-mono text-[11px] text-amber-300">
                  <Flame className="h-3 w-3" />
                  {Math.max(0, stats.dailyGoalMinutes - Math.floor(stats.todaySeconds / 60))}m left · Coach Armed
                </span>
              )}
            </div>

            <h1 className="text-2xl font-extrabold tracking-tight text-slate-50 sm:text-3xl">
              Master low-level GPU kernels, math, and{' '}
              <span className="bg-gradient-to-r from-emerald-400 via-cyan-300 to-violet-400 bg-clip-text text-transparent">
                ultra-low-latency systems
              </span>
            </h1>

            <p className="text-sm leading-relaxed text-slate-400">
              Every problem unlocks the next tier across CUDA, Triton, PyTorch internals, Quant Research, and HFT — paired with live KaTeX derivations and interactive 3D hardware intuition.
            </p>

            {/* Quick progress strip */}
            <div className="flex flex-wrap items-center gap-5 pt-1">
              <div>
                <div className="font-mono text-xl font-bold text-slate-100">
                  {completedIds.size}
                  <span className="text-sm font-normal text-slate-500"> / {problems.length}</span>
                </div>
                <div className="text-[11px] text-slate-500">Kernels Completed ({totalPct}%)</div>
              </div>
              <div className="h-8 w-px bg-slate-800" />
              <div>
                <div className="flex items-center gap-1 font-mono text-xl font-bold text-amber-300">
                  <Flame className="h-4 w-4 fill-amber-400/80 text-amber-400" />
                  {stats.currentStreak}d
                </div>
                <div className="text-[11px] text-slate-500">Active Streak</div>
              </div>
              <div className="h-8 w-px bg-slate-800" />
              <div>
                <div className="font-mono text-xl font-bold text-cyan-300">
                  {stats.totalPracticeMinutes}m
                </div>
                <div className="text-[11px] text-slate-500">Deep Practice</div>
              </div>
            </div>
          </div>

          {/* Recommended Next Problems + Telegram commitment */}
          <div className="w-full lg:max-w-[540px] space-y-2.5">
            {committedProblem && (
              <div className="flex items-center justify-between gap-3 rounded-2xl border border-rose-500/40 bg-gradient-to-r from-rose-950/45 to-slate-900/70 p-3.5 shadow-[0_0_24px_rgba(244,63,94,0.14)]">
                <div className="min-w-0">
                  <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-rose-300">
                    <Sparkles className="h-3 w-3" />
                    Telegram Poll Commitment ({activeCommitment?.date})
                  </div>
                  <div className="truncate text-sm font-semibold text-slate-100">
                    {committedProblem.title}
                  </div>
                  <div className="truncate text-xs text-slate-400">{committedProblem.tagline}</div>
                </div>
                <button
                  type="button"
                  onClick={() => onSelectProblem(committedProblem.id)}
                  className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-rose-400/50 bg-rose-500/20 px-3.5 py-2 text-xs font-semibold text-rose-100 transition hover:bg-rose-500/30"
                >
                  Launch
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            )}

            <div className="text-[10px] font-mono font-semibold uppercase tracking-wider text-slate-500">
              Recommended Next Up
            </div>

            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
              {recommended.map((p) => {
                const st = TRACK_STYLES[p.track];
                const isCommitted = committedProblem?.id === p.id;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => onSelectProblem(p.id)}
                    className={`group flex flex-col justify-between rounded-2xl border bg-slate-900/65 p-3.5 text-left backdrop-blur-sm transition hover:-translate-y-0.5 hover:bg-slate-900/90 ${
                      isCommitted ? 'border-rose-500/50' : `${st.border} ${st.borderHover}`
                    }`}
                  >
                    <div>
                      <div className="mb-2 flex items-center justify-between gap-1.5">
                        <span className={`rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${st.badge}`}>
                          {st.shortLabel}
                        </span>
                        <span className="font-mono text-[10px] text-slate-500">
                          T{p.tier} · {p.estimatedMinutes}m
                        </span>
                      </div>
                      <h3 className="line-clamp-2 text-xs font-semibold leading-snug text-slate-100 group-hover:text-white">
                        {p.title}
                      </h3>
                    </div>
                    <div className={`mt-3 inline-flex items-center gap-1 text-[11px] font-semibold ${st.text}`}>
                      <span>Launch Problem</span>
                      <ArrowRight className="h-3 w-3 transition-transform group-hover:translate-x-0.5" />
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {/* Filters & Toolbar */}
      <section className="flex flex-col gap-3 rounded-2xl border border-slate-800/80 bg-slate-900/50 p-3.5 backdrop-blur-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Track filter pills */}
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => setTrackFilter('all')}
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                trackFilter === 'all'
                  ? 'border-slate-500/60 bg-slate-800 text-slate-100 shadow-sm'
                  : 'border-slate-800 bg-slate-950/50 text-slate-400 hover:border-slate-700 hover:text-slate-200'
              }`}
            >
              <span>All Tracks</span>
              <span className="font-mono text-[10px] text-slate-400">
                {completedIds.size}/{problems.length}
              </span>
            </button>

            {TRACK_ORDER.map((id) => {
              const st = TRACK_STYLES[id];
              const meta = TRACK_META[id];
              const counts = trackStats.get(id) ?? { total: 0, done: 0 };
              const active = trackFilter === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setTrackFilter(id)}
                  title={meta?.description}
                  className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? st.badgeActive
                      : 'border-slate-800 bg-slate-950/50 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                  }`}
                >
                  <span className={`h-1.5 w-1.5 rounded-full ${st.dot}`} />
                  <span>{meta?.shortLabel ?? st.shortLabel}</span>
                  <span className="font-mono text-[10px] opacity-75">
                    {counts.done}/{counts.total}
                  </span>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={onOpenCustomModal}
            className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-3.5 py-1.5 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25"
          >
            <Plus className="h-3.5 w-3.5" />
            Add Custom Problem
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {/* Search box */}
          <div className="relative min-w-[220px] flex-1">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search kernels, CUDA, Triton, HFT, math concepts..."
              className="w-full rounded-xl border border-slate-800 bg-slate-950/80 py-2 pl-9 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500/50 focus:outline-none"
            />
          </div>

          {/* Status filter */}
          <div className="flex items-center rounded-xl border border-slate-800 bg-slate-950/70 p-0.5">
            {(
              [
                { id: 'all', label: 'All' },
                { id: 'ready', label: 'Unlocked' },
                { id: 'in_progress', label: 'In Progress' },
                { id: 'completed', label: 'Completed' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setStatusFilter(opt.id)}
                className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                  statusFilter === opt.id
                    ? 'bg-slate-800 text-slate-100'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Hover relationship hint bar */}
      <div className="flex items-center justify-between px-1 text-[11px] text-slate-500">
        <div className="flex flex-wrap items-center gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            Completed
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 animate-pulse rounded-full bg-cyan-400" />
            In Progress
          </span>
          <span className="inline-flex items-center gap-1.5">
            <Zap className="h-3 w-3 text-sky-400" />
            Unlocked &amp; Ready
          </span>
          <span className="inline-flex items-center gap-1.5">
            <Lock className="h-3 w-3 text-slate-500" />
            Locked (still inspectable)
          </span>
        </div>
        <span className="hidden sm:inline font-mono text-[10px]">
          Hover any node to trace prerequisite &amp; unlock paths
        </span>
      </div>

      {/* Tiered Progression DAG */}
      <div ref={dagContainerRef} className="relative space-y-8 pb-8">
        {/* SVG dependency connectors */}
        {svgSize.width > 0 && edges.length > 0 && (
          <svg
            width={svgSize.width}
            height={svgSize.height}
            className="pointer-events-none absolute inset-0 z-0 hidden md:block"
          >
            {edges.map((edge) => {
              const isRelated =
                hoveredId !== null && (edge.from === hoveredId || edge.to === hoveredId);
              const isDimmed = hoveredId !== null && !isRelated;
              let stroke = edge.satisfied ? '#10b981' : '#334155';
              let opacity = edge.satisfied ? 0.34 : 0.28;
              let width = 1.4;
              if (isRelated) {
                stroke = edge.to === hoveredId ? '#38bdf8' : '#10b981';
                opacity = 0.92;
                width = 2.4;
              } else if (isDimmed) {
                opacity = 0.08;
              }
              return (
                <path
                  key={edge.id}
                  d={edge.path}
                  fill="none"
                  stroke={stroke}
                  strokeWidth={width}
                  strokeOpacity={opacity}
                  strokeDasharray={edge.satisfied || isRelated ? undefined : '4 5'}
                  className="transition-all duration-200"
                />
              );
            })}
          </svg>
        )}

        {tiers.every((t) => t.items.length === 0) ? (
          <div className="rounded-2xl border border-slate-800/80 bg-slate-900/40 p-12 text-center">
            <p className="text-sm text-slate-300">No problems match your current filters.</p>
            <button
              type="button"
              onClick={() => {
                setTrackFilter('all');
                setStatusFilter('all');
                setSearch('');
              }}
              className="mt-3 rounded-xl border border-slate-700 bg-slate-800 px-3.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
            >
              Reset Filters
            </button>
          </div>
        ) : (
          tiers.map(({ tier, meta, items, totalInTier, doneInTier }) => {
            if (items.length === 0) return null;
            const tierPct = totalInTier > 0 ? Math.round((doneInTier / totalInTier) * 100) : 0;

            return (
              <section key={tier} className="relative z-10 space-y-3">
                {/* Tier Header */}
                <div className="flex flex-wrap items-end justify-between gap-3 border-b border-slate-800/80 pb-2.5">
                  <div className="flex items-center gap-3">
                    <span className="inline-flex h-8 w-8 items-center justify-center rounded-xl border border-slate-700/80 bg-slate-900 font-mono text-xs font-bold text-cyan-300">
                      T{tier}
                    </span>
                    <div>
                      <h2 className="text-sm font-bold tracking-tight text-slate-100">
                        Tier {tier} — {meta.title}
                      </h2>
                      <p className="text-xs text-slate-500">{meta.subtitle}</p>
                    </div>
                  </div>
                  <div className="flex items-center gap-2.5">
                    <span className="font-mono text-[11px] text-slate-400">
                      {doneInTier}/{totalInTier} mastered
                    </span>
                    <div className="h-1.5 w-24 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-emerald-400 transition-all duration-500"
                        style={{ width: `${tierPct}%` }}
                      />
                    </div>
                  </div>
                </div>

                {/* Tier node cards */}
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
                  {items.map((p) => {
                    const st = TRACK_STYLES[p.track];
                    const diff = DIFFICULTY_META[p.difficulty];
                    const entry = progress[p.id];
                    const status = entry?.status ?? 'not_started';
                    const isCompleted = status === 'completed';
                    const isInProgress = status === 'in_progress';
                    const isUnlocked = unlockedMap.get(p.id) ?? true;
                    const isCommitted = committedProblem?.id === p.id;

                    const isHovered = hoveredId === p.id;
                    const isHighlightedPrereq = highlightedRelations.prereqs.has(p.id);
                    const isHighlightedDep = highlightedRelations.dependents.has(p.id);
                    const isDimmed =
                      hoveredId !== null && !isHovered && !isHighlightedPrereq && !isHighlightedDep;

                    let cardStateClass = `border-slate-800/90 bg-slate-900/65 hover:bg-slate-900/95 ${st.borderHover}`;
                    if (isCompleted) {
                      cardStateClass =
                        'border-emerald-500/45 bg-emerald-950/20 hover:border-emerald-400/75 hover:bg-emerald-950/30';
                    } else if (isInProgress) {
                      cardStateClass =
                        'border-cyan-500/50 bg-cyan-950/20 hover:border-cyan-400/80 shadow-[0_0_20px_rgba(6,182,212,0.1)]';
                    } else if (!isUnlocked) {
                      cardStateClass =
                        'border-slate-800/70 bg-slate-950/55 opacity-80 hover:opacity-100 hover:border-slate-700';
                    }

                    if (isHighlightedPrereq) {
                      cardStateClass += ' ring-2 ring-sky-400/65 border-sky-400/70';
                    } else if (isHighlightedDep) {
                      cardStateClass += ' ring-2 ring-emerald-400/60 border-emerald-400/70';
                    } else if (isCommitted) {
                      cardStateClass += ' ring-1 ring-rose-500/60';
                    }

                    return (
                      <div
                        key={p.id}
                        className={`group/card relative transition-opacity duration-200 ${
                          isDimmed ? 'opacity-45' : 'opacity-100'
                        }`}
                      >
                        <button
                          ref={(el) => {
                            nodeRefs.current[p.id] = el;
                          }}
                          type="button"
                          onMouseEnter={() => setHoveredId(p.id)}
                          onMouseLeave={() => setHoveredId(null)}
                          onFocus={() => setHoveredId(p.id)}
                          onBlur={() => setHoveredId(null)}
                          onClick={() => onSelectProblem(p.id)}
                          className={`group relative flex h-full w-full flex-col justify-between overflow-hidden rounded-2xl border p-4 text-left backdrop-blur-sm transition-all duration-200 hover:-translate-y-0.5 ${cardStateClass}`}
                        >
                          {/* Subtle track gradient corner */}
                          <div
                            className={`pointer-events-none absolute inset-x-0 top-0 h-16 bg-gradient-to-b ${st.surfaceTint} opacity-70`}
                          />

                          <div className="relative z-10">
                            {/* Top row: Track pill, custom badge, status icon */}
                            <div className="mb-2.5 flex items-center justify-between gap-2">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span
                                  className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide ${st.badge}`}
                                >
                                  <span className={`h-1.5 w-1.5 rounded-full ${st.dot}`} />
                                  {st.shortLabel}
                                </span>
                                <span
                                  className={`rounded-md border px-1.5 py-0.5 text-[10px] font-medium ${diff.className}`}
                                >
                                  {diff.label}
                                </span>
                                {p.isCustom && (
                                  <span className="rounded-md border border-fuchsia-500/30 bg-fuchsia-500/10 px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase text-fuchsia-300">
                                    Custom
                                  </span>
                                )}
                              </div>

                              <span className="shrink-0">
                                {isCompleted ? (
                                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                                ) : isInProgress ? (
                                  <span className="relative flex h-3.5 w-3.5">
                                    <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-cyan-400 opacity-55" />
                                    <span className="relative inline-flex h-3.5 w-3.5 rounded-full bg-cyan-400" />
                                  </span>
                                ) : isUnlocked ? (
                                  <Zap className="h-4 w-4 text-sky-400/90" />
                                ) : (
                                  <Lock className="h-4 w-4 text-slate-500" />
                                )}
                              </span>
                            </div>

                            {/* Title & tagline */}
                            <h3 className="text-sm font-bold leading-snug text-slate-100 group-hover:text-white">
                              {p.title}
                            </h3>
                            <p className="mt-1 line-clamp-2 text-xs leading-relaxed text-slate-400">
                              {p.tagline}
                            </p>

                            {/* Prerequisite chips */}
                            {p.prerequisites.length > 0 && (
                              <div className="mt-3 flex flex-wrap gap-1">
                                {p.prerequisites.map((preId) => {
                                  const pre = problemMap.get(preId);
                                  const done = completedIds.has(preId);
                                  return (
                                    <span
                                      key={preId}
                                      className={`inline-flex max-w-full items-center gap-1 rounded-md border px-1.5 py-0.5 font-mono text-[9px] ${
                                        done
                                          ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                                          : 'border-slate-800 bg-slate-950/70 text-slate-500'
                                      }`}
                                    >
                                      {done ? '✓' : '○'}
                                      <span className="max-w-[120px] truncate">
                                        {pre?.title ?? preId}
                                      </span>
                                    </span>
                                  );
                                })}
                              </div>
                            )}
                          </div>

                          {/* Bottom metadata row */}
                          <div className="relative z-10 mt-3.5 flex items-center justify-between gap-2 border-t border-slate-800/70 pt-2.5">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span
                                title={`3D Scene: ${p.scene3D.title}`}
                                className="inline-flex items-center gap-1 rounded-md border border-cyan-500/20 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[9px] text-cyan-300"
                              >
                                <Box className="h-2.5 w-2.5" />
                                3D
                              </span>
                              {p.mathFormulas.length > 0 && (
                                <span
                                  title={`${p.mathFormulas.length} KaTeX equation(s)`}
                                  className="inline-flex items-center gap-0.5 rounded-md border border-sky-500/20 bg-sky-500/10 px-1.5 py-0.5 font-mono text-[9px] text-sky-300"
                                >
                                  <Sigma className="h-2.5 w-2.5" />
                                  {p.mathFormulas.length}
                                </span>
                              )}
                              {p.extensions.quant && (
                                <span
                                  title="Includes Quant Research extension"
                                  className="inline-flex items-center gap-0.5 rounded-md border border-violet-500/20 bg-violet-500/10 px-1.5 py-0.5 font-mono text-[9px] text-violet-300"
                                >
                                  <TrendingUp className="h-2.5 w-2.5" />Q
                                </span>
                              )}
                              {p.extensions.hft && (
                                <span
                                  title="Includes HFT Systems extension"
                                  className="rounded-md border border-rose-500/20 bg-rose-500/10 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-rose-300"
                                >
                                  HFT
                                </span>
                              )}
                            </div>

                            <span className="inline-flex shrink-0 items-center gap-1 font-mono text-[10px] text-slate-400">
                              <Clock className="h-2.5 w-2.5" />
                              {p.estimatedMinutes}m
                            </span>
                          </div>
                        </button>

                        {/* Optional delete button for custom problems */}
                        {p.isCustom && (
                          <button
                            type="button"
                            disabled={deletingId === p.id}
                            onClick={async (e) => {
                              e.stopPropagation();
                              if (!window.confirm(`Delete custom problem "${p.title}"?`)) return;
                              try {
                                setDeletingId(p.id);
                                await onDeleteCustomProblem(p.id);
                              } finally {
                                setDeletingId(null);
                              }
                            }}
                            title="Delete custom problem"
                            className="absolute right-2.5 top-2.5 z-20 rounded-lg border border-slate-800 bg-slate-950/90 p-1.5 text-slate-500 opacity-0 transition hover:border-rose-500/40 hover:text-rose-300 group-hover/card:opacity-100 focus:opacity-100"
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        )}
                      </div>
                    );
                  })}
                </div>
              </section>
            );
          })
        )}
      </div>
    </div>
  );
}
