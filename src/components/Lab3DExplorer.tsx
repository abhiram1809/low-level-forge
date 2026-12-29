import { useMemo, useState } from 'react';
import { ArrowRight, Box, CheckCircle2, Grid, Maximize2, Sparkles } from 'lucide-react';
import type { ProblemDefinition, ProblemProgress, Scene3DSpec, Scene3DType } from '@shared/types';
import { SCENE_3D_CATALOG, Scene3DViewport } from '@/components/visualizer3d';
import { TRACK_STYLES } from './trackTheme';

interface Lab3DExplorerProps {
  problems: ProblemDefinition[];
  progress: Record<string, ProblemProgress>;
  onSelectProblem: (problemId: string) => void;
}

export function Lab3DExplorer({ problems, progress, onSelectProblem }: Lab3DExplorerProps) {
  const [selectedType, setSelectedType] = useState<Scene3DType>(
    SCENE_3D_CATALOG[0]?.type ?? 'thread-grid-3d'
  );
  const [viewMode, setViewMode] = useState<'stage' | 'grid'>('stage');

  const problemsByScene = useMemo(() => {
    const map = new Map<Scene3DType, ProblemDefinition[]>();
    for (const p of problems) {
      const list = map.get(p.scene3D.type) ?? [];
      list.push(p);
      map.set(p.scene3D.type, list);
    }
    return map;
  }, [problems]);

  const activeCatalogItem =
    SCENE_3D_CATALOG.find((item) => item.type === selectedType) ?? SCENE_3D_CATALOG[0];

  const activeSpec: Scene3DSpec | null = activeCatalogItem
    ? {
        type: activeCatalogItem.type,
        title: activeCatalogItem.label,
        subtitle: activeCatalogItem.description,
        defaultParams: activeCatalogItem.defaultParams,
        annotations: activeCatalogItem.annotations,
      }
    : null;

  const linkedProblems = activeCatalogItem
    ? (problemsByScene.get(activeCatalogItem.type) ?? [])
    : [];

  return (
    <div className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-1.5 inline-flex items-center gap-1.5 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
            <Box className="h-3 w-3" />
            Interactive Three.js Engine · {SCENE_3D_CATALOG.length} Scenes
          </div>
          <h1 className="text-2xl font-extrabold tracking-tight text-slate-50">
            3D Understanding Lab
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Build visceral spatial intuition for thread grids, memory hierarchies, tiled GEMM, warp shuffles, Triton blocks, tensor strides, orderbooks, and Monte Carlo paths.
          </p>
        </div>

        <div className="flex items-center rounded-xl border border-slate-800 bg-slate-900/70 p-0.5">
          <button
            type="button"
            onClick={() => setViewMode('stage')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
              viewMode === 'stage'
                ? 'bg-slate-800 text-cyan-200'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Maximize2 className="h-3.5 w-3.5" />
            Focus Stage
          </button>
          <button
            type="button"
            onClick={() => setViewMode('grid')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
              viewMode === 'grid'
                ? 'bg-slate-800 text-cyan-200'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Grid className="h-3.5 w-3.5" />
            All {SCENE_3D_CATALOG.length} Scenes
          </button>
        </div>
      </div>

      {viewMode === 'stage' && activeSpec && activeCatalogItem ? (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Scene selector rail */}
          <div className="space-y-2 lg:col-span-3">
            {SCENE_3D_CATALOG.map((item, idx) => {
              const active = item.type === selectedType;
              const count = (problemsByScene.get(item.type) ?? []).length;
              return (
                <button
                  key={item.type}
                  type="button"
                  onClick={() => setSelectedType(item.type)}
                  className={`w-full rounded-2xl border p-3.5 text-left transition ${
                    active
                      ? 'border-cyan-500/55 bg-cyan-950/25 shadow-[0_0_20px_rgba(6,182,212,0.14)]'
                      : 'border-slate-800/80 bg-slate-900/55 hover:border-slate-700 hover:bg-slate-900/90'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[10px] font-semibold text-cyan-400">
                      0{idx + 1} · {item.type}
                    </span>
                    <span className="rounded-md border border-slate-800 bg-slate-950/70 px-1.5 py-0.5 font-mono text-[9px] text-slate-400">
                      {count} lab{count === 1 ? '' : 's'}
                    </span>
                  </div>
                  <div className="mt-1 text-sm font-semibold text-slate-100">{item.label}</div>
                  <p className="mt-0.5 line-clamp-2 text-[11px] text-slate-400">
                    {item.description}
                  </p>
                </button>
              );
            })}
          </div>

          {/* Main 3D viewport + linked problems */}
          <div className="space-y-4 lg:col-span-9">
            <div className="overflow-hidden rounded-3xl border border-slate-800/90 bg-[#080c15] shadow-2xl">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-5 py-3.5">
                <div>
                  <h2 className="text-base font-bold text-slate-100">{activeCatalogItem.label}</h2>
                  <p className="text-xs text-slate-400">{activeCatalogItem.description}</p>
                </div>
                <span className="rounded-lg border border-cyan-500/25 bg-cyan-500/10 px-2.5 py-1 font-mono text-[10px] text-cyan-300">
                  Drag to Orbit · Scroll to Zoom
                </span>
              </div>

              <div className="h-[460px] w-full bg-[#060911]">
                <Scene3DViewport spec={activeSpec} className="h-full w-full" />
              </div>

              {activeCatalogItem.annotations.length > 0 && (
                <div className="grid grid-cols-1 gap-2.5 border-t border-slate-800/80 bg-slate-950/50 p-4 sm:grid-cols-2 lg:grid-cols-3">
                  {activeCatalogItem.annotations.map((ann, idx) => (
                    <div
                      key={idx}
                      className="rounded-xl border border-slate-800/80 bg-slate-900/60 p-3"
                    >
                      <div className="flex items-center gap-2">
                        <span
                          className="h-2 w-2 rounded-full"
                          style={{ backgroundColor: ann.color ?? '#06b6d4' }}
                        />
                        <span className="text-xs font-semibold text-slate-100">{ann.label}</span>
                      </div>
                      <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                        {ann.detail}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Problems linked to this 3D scene */}
            <div className="rounded-2xl border border-slate-800/80 bg-slate-900/50 p-4">
              <div className="mb-3 flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-emerald-400" />
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Curriculum Problems Using {activeCatalogItem.label} ({linkedProblems.length})
                </h3>
              </div>

              {linkedProblems.length === 0 ? (
                <p className="text-xs text-slate-500">
                  No problems currently link to this 3D model. Create a custom problem to attach it.
                </p>
              ) : (
                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                  {linkedProblems.map((p) => {
                    const st = TRACK_STYLES[p.track];
                    const done = progress[p.id]?.status === 'completed';
                    return (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => onSelectProblem(p.id)}
                        className={`group flex flex-col justify-between rounded-xl border bg-slate-950/70 p-3.5 text-left transition hover:-translate-y-0.5 ${
                          done ? 'border-emerald-500/40' : `${st.border} ${st.borderHover}`
                        }`}
                      >
                        <div>
                          <div className="mb-1.5 flex items-center justify-between gap-2">
                            <span
                              className={`rounded-md border px-1.5 py-0.5 font-mono text-[9px] font-semibold ${st.badge}`}
                            >
                              {st.shortLabel} · T{p.tier}
                            </span>
                            {done && <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />}
                          </div>
                          <div className="text-xs font-semibold text-slate-100">{p.title}</div>
                          <p className="mt-0.5 line-clamp-2 text-[11px] text-slate-400">
                            {p.tagline}
                          </p>
                        </div>
                        <div className={`mt-2.5 inline-flex items-center gap-1 text-[11px] font-semibold ${st.text}`}>
                          Open Workbench
                          <ArrowRight className="h-3 w-3 transition-transform group-hover:translate-x-0.5" />
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        </div>
      ) : (
        /* Side-by-side compact catalog grid */
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          {SCENE_3D_CATALOG.map((item) => {
            const spec: Scene3DSpec = {
              type: item.type,
              title: item.label,
              subtitle: item.description,
              defaultParams: item.defaultParams,
              annotations: item.annotations,
            };
            const linked = problemsByScene.get(item.type) ?? [];
            return (
              <div
                key={item.type}
                className="overflow-hidden rounded-2xl border border-slate-800/80 bg-[#080c15] shadow-xl"
              >
                <div className="flex items-start justify-between gap-3 border-b border-slate-800/80 px-4 py-3">
                  <div className="min-w-0">
                    <h3 className="text-sm font-bold text-slate-100">{item.label}</h3>
                    <p className="mt-0.5 line-clamp-1 text-xs text-slate-400">{item.description}</p>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setSelectedType(item.type);
                      setViewMode('stage');
                    }}
                    className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-2.5 py-1 text-[11px] font-medium text-cyan-300 transition hover:bg-cyan-500/20"
                  >
                    <Maximize2 className="h-3 w-3" />
                    Expand
                  </button>
                </div>

                <div className="h-[260px] w-full bg-[#060911]">
                  <Scene3DViewport spec={spec} compact className="h-full w-full" />
                </div>

                <div className="flex flex-wrap items-center gap-1.5 border-t border-slate-800/80 bg-slate-950/60 px-4 py-2.5">
                  <span className="mr-1 font-mono text-[10px] uppercase tracking-wider text-slate-500">
                    Problems:
                  </span>
                  {linked.length === 0 ? (
                    <span className="text-[11px] text-slate-500">None linked yet</span>
                  ) : (
                    linked.slice(0, 4).map((p) => {
                      const st = TRACK_STYLES[p.track];
                      return (
                        <button
                          key={p.id}
                          type="button"
                          onClick={() => onSelectProblem(p.id)}
                          className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[10px] font-medium transition hover:brightness-125 ${st.badge}`}
                        >
                          <span className="max-w-[160px] truncate">{p.title}</span>
                        </button>
                      );
                    })
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
