import { useEffect, useMemo, useState } from 'react';
import {
  Box,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
  Sliders,
  Sparkles,
} from 'lucide-react';
import type { ProblemDefinition, Scene3DType } from '@shared/types';

interface InteractiveLearningAnimProps {
  problem: ProblemDefinition;
  onOpen3DLab: () => void;
}

interface SliderSpec {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  format?: (v: number) => string;
}

const SLIDER_CONFIGS: Record<Scene3DType, { title: string; sliders: SliderSpec[]; defaults: Record<string, number> }> = {
  'thread-grid-3d': {
    title: 'Animated Thread Indexing & Bounds Guard',
    defaults: { gridDim: 3, blockDim: 6, arrayN: 15 },
    sliders: [
      { key: 'gridDim', label: 'gridDim.x', min: 1, max: 4, step: 1 },
      { key: 'blockDim', label: 'blockDim.x', min: 4, max: 10, step: 1 },
      { key: 'arrayN', label: 'Array N', min: 6, max: 36, step: 1 },
    ],
  },
  'memory-hierarchy-3d': {
    title: 'Animated 32-Bank Shared Memory Conflict Simulator',
    defaults: { stride: 2, activeLanes: 16 },
    sliders: [
      {
        key: 'stride',
        label: 'Access Stride',
        min: 1,
        max: 33,
        step: 1,
        format: (v) => (v === 33 ? '33 (padded!)' : `${v}`),
      },
      { key: 'activeLanes', label: 'Warp Threads', min: 8, max: 32, step: 4 },
    ],
  },
  'tiled-matmul-3d': {
    title: 'Animated Tiled GEMM (Shared Memory Reuse)',
    defaults: { matrixN: 6, tileSize: 2 },
    sliders: [
      { key: 'matrixN', label: 'Matrix N×N', min: 4, max: 8, step: 2 },
      { key: 'tileSize', label: 'TILE_DIM', min: 2, max: 4, step: 2 },
    ],
  },
  'warp-reduction-3d': {
    title: 'Animated Warp Shuffle Tree / Butterfly Reduction',
    defaults: { width: 16, mode: 0 },
    sliders: [
      { key: 'width', label: 'Lanes', min: 8, max: 16, step: 8 },
      {
        key: 'mode',
        label: 'Pattern',
        min: 0,
        max: 1,
        step: 1,
        format: (v) => (v === 0 ? 'Tree Reduce' : 'Butterfly All-Reduce'),
      },
    ],
  },
  'triton-blocks-3d': {
    title: 'Animated Triton Program-IDs, Masks & Online Softmax',
    defaults: { totalN: 20, blockSize: 8, temperature: 1.0 },
    sliders: [
      { key: 'totalN', label: 'Vector N', min: 10, max: 28, step: 1 },
      { key: 'blockSize', label: 'BLOCK_SIZE', min: 4, max: 12, step: 4 },
      {
        key: 'temperature',
        label: 'Logit Scale',
        min: 0.4,
        max: 2.4,
        step: 0.2,
        format: (v) => `${v.toFixed(1)}x`,
      },
    ],
  },
  'tensor-strides-3d': {
    title: 'Animated Logical Tensor → 1D Physical RAM Stride Mapper',
    defaults: { rows: 3, cols: 4, layout: 0 },
    sliders: [
      { key: 'rows', label: 'Rows', min: 2, max: 4, step: 1 },
      { key: 'cols', label: 'Cols', min: 3, max: 5, step: 1 },
      {
        key: 'layout',
        label: 'View',
        min: 0,
        max: 2,
        step: 1,
        format: (v) => (v === 0 ? 'Contiguous' : v === 1 ? 'Transpose (.T)' : 'Slice (::2)'),
      },
    ],
  },
  'orderbook-depth-3d': {
    title: 'Animated Lock-Free SPSC Ring Buffer & LOB Sweep',
    defaults: { capacity: 8, burst: 2, sweepLevels: 2 },
    sliders: [
      { key: 'capacity', label: 'Ring Slots', min: 6, max: 12, step: 2 },
      { key: 'burst', label: 'Producer Burst', min: 1, max: 4, step: 1 },
      { key: 'sweepLevels', label: 'Sweep Depth', min: 1, max: 4, step: 1 },
    ],
  },
  'monte-carlo-paths-3d': {
    title: 'Animated Parallel GBM Monte Carlo & Payoff Convergence',
    defaults: { vol: 0.25, drift: 0.05, strike: 105, numPaths: 14 },
    sliders: [
      {
        key: 'vol',
        label: 'Volatility σ',
        min: 0.1,
        max: 0.6,
        step: 0.05,
        format: (v) => `${Math.round(v * 100)}%`,
      },
      {
        key: 'drift',
        label: 'Drift r',
        min: 0,
        max: 0.15,
        step: 0.01,
        format: (v) => `${Math.round(v * 100)}%`,
      },
      { key: 'strike', label: 'Strike K', min: 80, max: 130, step: 5, format: (v) => `$${v}` },
      { key: 'numPaths', label: 'GPU Threads', min: 6, max: 20, step: 2 },
    ],
  },
};

function seededNoise(seed: number): number {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
  return x - Math.floor(x);
}

function gaussianFromSeed(seed: number): number {
  const u1 = Math.max(1e-6, seededNoise(seed));
  const u2 = seededNoise(seed + 101.7);
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function InteractiveLearningAnim({
  problem,
  onOpen3DLab,
}: InteractiveLearningAnimProps) {
  const sceneType = problem.scene3D.type;
  const config = SLIDER_CONFIGS[sceneType];

  const [params, setParams] = useState<Record<string, number>>(() => ({
    ...config.defaults,
  }));
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState<0.5 | 1 | 2>(1);
  const [tick, setTick] = useState(0);

  // Reset sliders when switching to another problem
  useEffect(() => {
    setParams({ ...SLIDER_CONFIGS[problem.scene3D.type].defaults });
    setTick(0);
    setPlaying(true);
  }, [problem.id, problem.scene3D.type]);

  // Animation heartbeat
  useEffect(() => {
    if (!playing) return;
    const ms = Math.round(780 / speed);
    const id = window.setInterval(() => {
      setTick((t) => (t + 1) % 10000);
    }, ms);
    return () => window.clearInterval(id);
  }, [playing, speed]);

  const setParam = (key: string, value: number) => {
    setParams((prev) => ({ ...prev, [key]: value }));
  };

  const handleReset = () => {
    setParams({ ...config.defaults });
    setTick(0);
  };

  return (
    <div className="overflow-hidden rounded-2xl border border-cyan-500/30 bg-[#090f1d] shadow-[0_0_28px_rgba(6,182,212,0.08)]">
      {/* Header bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 bg-[#0b1222] px-4 py-2.5">
        <div className="flex items-center gap-2 min-w-0">
          <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-lg border border-cyan-500/35 bg-cyan-500/15 text-cyan-300">
            <Sparkles className="h-3.5 w-3.5" />
          </span>
          <div className="min-w-0">
            <div className="truncate text-xs font-bold text-slate-100">
              {config.title}
            </div>
            <div className="font-mono text-[10px] text-slate-400">
              Live parameter animation · drag sliders to see hardware/math behavior change
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setPlaying((p) => !p)}
            title={playing ? 'Pause animation' : 'Play animation'}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-white"
          >
            {playing ? <Pause className="h-3 w-3 text-cyan-300" /> : <Play className="h-3 w-3 text-emerald-300" />}
            <span>{playing ? 'Pause' : 'Play'}</span>
          </button>

          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setTick((t) => t + 1);
            }}
            title="Step forward"
            className="inline-flex items-center rounded-lg border border-slate-800 bg-slate-900 p-1 text-slate-300 transition hover:border-slate-700 hover:text-white"
          >
            <SkipForward className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={() => setSpeed((s) => (s === 0.5 ? 1 : s === 1 ? 2 : 0.5))}
            title="Cycle playback speed"
            className="rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 font-mono text-[10px] font-semibold text-slate-300 hover:border-slate-700 hover:text-white"
          >
            {speed}x
          </button>

          <button
            type="button"
            onClick={handleReset}
            title="Reset parameters"
            className="rounded-lg border border-slate-800 bg-slate-900 p-1 text-slate-400 hover:border-slate-700 hover:text-white"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={onOpen3DLab}
            className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-[11px] font-semibold text-cyan-200 transition hover:bg-cyan-500/25"
          >
            <Box className="h-3 w-3" />
            <span>3D View</span>
          </button>
        </div>
      </div>

      {/* Animated SVG Canvas */}
      <div className="p-4">
        {sceneType === 'thread-grid-3d' && <ThreadGridAnim params={params} tick={tick} />}
        {sceneType === 'memory-hierarchy-3d' && <BankConflictAnim params={params} tick={tick} />}
        {sceneType === 'tiled-matmul-3d' && <TiledMatmulAnim params={params} tick={tick} />}
        {sceneType === 'warp-reduction-3d' && <WarpReductionAnim params={params} tick={tick} />}
        {sceneType === 'triton-blocks-3d' && <TritonBlocksAnim params={params} tick={tick} />}
        {sceneType === 'tensor-strides-3d' && <TensorStridesAnim params={params} tick={tick} />}
        {sceneType === 'orderbook-depth-3d' && <RingBufferLobAnim params={params} tick={tick} />}
        {sceneType === 'monte-carlo-paths-3d' && <MonteCarloAnim params={params} tick={tick} />}
      </div>

      {/* Interactive Variable Parameter Sliders */}
      <div className="border-t border-slate-800/80 bg-[#070b15] px-4 py-3">
        <div className="mb-2 flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          <Sliders className="h-3 w-3 text-cyan-400" />
          <span>Interactive Parameters</span>
        </div>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          {config.sliders.map((slider) => {
            const val = params[slider.key] ?? config.defaults[slider.key];
            return (
              <label key={slider.key} className="block space-y-1">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-mono text-slate-300">{slider.label}</span>
                  <span className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[10px] font-bold text-cyan-300">
                    {slider.format ? slider.format(val) : val}
                  </span>
                </div>
                <input
                  type="range"
                  min={slider.min}
                  max={slider.max}
                  step={slider.step}
                  value={val}
                  onChange={(e) => setParam(slider.key, Number(e.target.value))}
                  className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-800 accent-cyan-400"
                />
              </label>
            );
          })}
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * 1. CUDA Thread Indexing & Bounds Guard
 * ========================================================================== */
function ThreadGridAnim({ params, tick }: { params: Record<string, number>; tick: number }) {
  const gridDim = Math.round(params.gridDim ?? 3);
  const blockDim = Math.round(params.blockDim ?? 6);
  const arrayN = Math.round(params.arrayN ?? 15);
  const totalThreads = gridDim * blockDim;
  const activeGid = tick % totalThreads;
  const activeBlock = Math.floor(activeGid / blockDim);
  const activeTid = activeGid % blockDim;
  const inBounds = activeGid < arrayN;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono text-[11px]">
        <span className="text-slate-300">
          gid = <span className="text-cyan-300">{activeBlock}</span> ×{' '}
          <span className="text-violet-300">{blockDim}</span> +{' '}
          <span className="text-emerald-300">{activeTid}</span> ={' '}
          <strong className={inBounds ? 'text-emerald-300' : 'text-rose-400'}>{activeGid}</strong>
        </span>
        <span
          className={`rounded-md px-2 py-0.5 text-[10px] font-bold ${
            inBounds
              ? 'bg-emerald-500/15 text-emerald-300'
              : 'bg-rose-500/15 text-rose-300'
          }`}
        >
          {inBounds ? `gid < ${arrayN} → COMPUTE C[${activeGid}]` : `gid >= ${arrayN} → GUARDED (NO-OP)`}
        </span>
      </div>

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        {Array.from({ length: gridDim }, (_, b) => (
          <div
            key={b}
            className={`rounded-xl border p-2.5 transition-all ${
              b === activeBlock
                ? 'border-cyan-400/60 bg-cyan-950/20 shadow-[0_0_16px_rgba(34,211,238,0.12)]'
                : 'border-slate-800 bg-slate-950/50'
            }`}
          >
            <div className="mb-1.5 flex items-center justify-between font-mono text-[10px]">
              <span className="font-semibold text-cyan-300">blockIdx.x = {b}</span>
              <span className="text-slate-500">
                gids {b * blockDim}..{(b + 1) * blockDim - 1}
              </span>
            </div>
            <div className="flex flex-wrap gap-1">
              {Array.from({ length: blockDim }, (_, t) => {
                const gid = b * blockDim + t;
                const valid = gid < arrayN;
                const isActive = gid === activeGid;
                return (
                  <div
                    key={t}
                    className={`flex h-7 w-7 flex-col items-center justify-center rounded-md border font-mono text-[9px] transition-all duration-200 ${
                      isActive
                        ? valid
                          ? 'scale-110 border-emerald-300 bg-emerald-500/35 text-white shadow-[0_0_12px_rgba(16,185,129,0.7)]'
                          : 'scale-110 border-rose-300 bg-rose-500/35 text-white shadow-[0_0_12px_rgba(244,63,94,0.7)]'
                        : valid
                          ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                          : 'border-rose-500/25 bg-rose-950/30 text-rose-400/75 line-through'
                    }`}
                    title={`blockIdx.x=${b}, threadIdx.x=${t}, gid=${gid}`}
                  >
                    <span>{gid}</span>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>

      <div className="flex flex-wrap gap-3 font-mono text-[10px] text-slate-400">
        <span>
          Launched: <strong className="text-slate-200">{totalThreads}</strong> threads
        </span>
        <span>
          Active: <strong className="text-emerald-300">{Math.min(arrayN, totalThreads)}</strong>
        </span>
        <span>
          Masked OOB: <strong className="text-rose-300">{Math.max(0, totalThreads - arrayN)}</strong>
        </span>
        <span>
          Efficiency:{' '}
          <strong className="text-cyan-300">
            {Math.round((Math.min(arrayN, totalThreads) / Math.max(1, totalThreads)) * 100)}%
          </strong>
        </span>
      </div>
    </div>
  );
}

/* ============================================================================
 * 2. Shared Memory 32-Bank Conflict Animator
 * ========================================================================== */
function BankConflictAnim({ params, tick }: { params: Record<string, number>; tick: number }) {
  const stride = Math.round(params.stride ?? 2);
  const activeLanes = Math.round(params.activeLanes ?? 16);
  const activeThread = tick % activeLanes;

  const bankHits = useMemo(() => {
    const counts = new Array<number>(32).fill(0);
    for (let t = 0; t < activeLanes; t++) {
      const bank = (t * stride) % 32;
      counts[bank]++;
    }
    return counts;
  }, [stride, activeLanes]);

  const maxWay = Math.max(1, ...bankHits);
  const activeBank = (activeThread * stride) % 32;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono text-[11px]">
        <span className="text-slate-300">
          Thread <strong className="text-cyan-300">t={activeThread}</strong> → addr{' '}
          <strong className="text-slate-100">{activeThread * stride}</strong> → Bank{' '}
          <strong className={bankHits[activeBank] > 1 ? 'text-rose-400' : 'text-emerald-300'}>
            #{activeBank}
          </strong>
        </span>
        <span
          className={`rounded-md px-2 py-0.5 text-[10px] font-bold ${
            maxWay === 1
              ? 'bg-emerald-500/15 text-emerald-300'
              : maxWay <= 4
                ? 'bg-amber-500/15 text-amber-300'
                : 'bg-rose-500/20 text-rose-300'
          }`}
        >
          {maxWay === 1
            ? 'CONFLICT-FREE (100% SMEM BW)'
            : `${maxWay}-WAY BANK CONFLICT (${Math.round(100 / maxWay)}% BW)`}
        </span>
      </div>

      {/* 32 Shared Memory Banks */}
      <div className="grid grid-cols-8 gap-1 sm:grid-cols-16">
        {bankHits.map((hits, b) => {
          const isCurrent = b === activeBank;
          const conflict = hits > 1;
          return (
            <div
              key={b}
              className={`flex flex-col items-center rounded-lg border px-1 py-1.5 font-mono transition-all duration-200 ${
                isCurrent
                  ? conflict
                    ? 'scale-105 border-rose-300 bg-rose-500/35 text-white shadow-[0_0_12px_rgba(244,63,94,0.6)]'
                    : 'scale-105 border-emerald-300 bg-emerald-500/35 text-white shadow-[0_0_12px_rgba(16,185,129,0.6)]'
                  : conflict
                    ? 'border-rose-500/45 bg-rose-500/15 text-rose-200'
                    : hits === 1
                      ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                      : 'border-slate-800/80 bg-slate-950/40 text-slate-600'
              }`}
            >
              <span className="text-[8px] opacity-75">B{b}</span>
              <span className="text-[11px] font-bold">{hits > 0 ? `${hits}×` : '·'}</span>
            </div>
          );
        })}
      </div>

      <p className="font-mono text-[10px] text-slate-400">
        Try <strong className="text-rose-300">stride = 32</strong> (worst-case all threads collide on Bank 0), then bump to{' '}
        <strong className="text-emerald-300">stride = 33</strong> (the classic <code className="text-cyan-300">TILE_DIM + 1</code> padding fix!).
      </p>
    </div>
  );
}

/* ============================================================================
 * 3. Tiled Matrix Multiplication (C = A × B)
 * ========================================================================== */
function TiledMatmulAnim({ params, tick }: { params: Record<string, number>; tick: number }) {
  const N = Math.round(params.matrixN ?? 6);
  const T = Math.min(N, Math.round(params.tileSize ?? 2));
  const numTiles = Math.max(1, Math.ceil(N / T));
  const phaseK = tick % numTiles;
  const targetTileRow = Math.floor(tick / numTiles) % numTiles;
  const targetTileCol = Math.floor(tick / (numTiles * numTiles)) % numTiles;

  const naiveLoads = 2 * N * N * N;
  const tiledLoads = Math.round(naiveLoads / T);

  const renderGrid = (
    label: string,
    accent: string,
    isHighlighted: (r: number, c: number) => boolean
  ) => (
    <div className="flex flex-col items-center gap-1.5">
      <span className={`font-mono text-[10px] font-bold ${accent}`}>{label}</span>
      <div
        className="grid gap-0.5 rounded-lg border border-slate-800 bg-slate-950 p-1.5"
        style={{ gridTemplateColumns: `repeat(${N}, minmax(0, 1fr))` }}
      >
        {Array.from({ length: N * N }, (_, idx) => {
          const r = Math.floor(idx / N);
          const c = idx % N;
          const active = isHighlighted(r, c);
          return (
            <div
              key={idx}
              className={`h-3.5 w-3.5 rounded-[2px] transition-all duration-200 ${
                active ? accent.replace('text-', 'bg-') + ' shadow-sm scale-105' : 'bg-slate-800/80'
              }`}
            />
          );
        })}
      </div>
    </div>
  );

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono text-[11px]">
        <span className="text-slate-300">
          C tile <strong className="text-emerald-300">({targetTileRow},{targetTileCol})</strong> · Phase{' '}
          <strong className="text-cyan-300">
            k={phaseK + 1}/{numTiles}
          </strong>
        </span>
        <span className="rounded-md bg-emerald-500/15 px-2 py-0.5 text-[10px] font-bold text-emerald-300">
          HBM Traffic ↓ {T}× ({naiveLoads} → {tiledLoads} loads)
        </span>
      </div>

      <div className="flex flex-wrap items-center justify-around gap-3 py-1">
        {renderGrid(
          'A (HBM → As)',
          'text-cyan-400',
          (r, c) =>
            r >= targetTileRow * T &&
            r < (targetTileRow + 1) * T &&
            c >= phaseK * T &&
            c < (phaseK + 1) * T
        )}
        <span className="font-mono text-lg font-bold text-slate-500">×</span>
        {renderGrid(
          'B (HBM → Bs)',
          'text-violet-400',
          (r, c) =>
            r >= phaseK * T &&
            r < (phaseK + 1) * T &&
            c >= targetTileCol * T &&
            c < (targetTileCol + 1) * T
        )}
        <span className="font-mono text-lg font-bold text-slate-500">=</span>
        {renderGrid(
          'C (Accumulate)',
          'text-emerald-400',
          (r, c) =>
            r >= targetTileRow * T &&
            r < (targetTileRow + 1) * T &&
            c >= targetTileCol * T &&
            c < (targetTileCol + 1) * T
        )}
      </div>
    </div>
  );
}

/* ============================================================================
 * 4. Warp Shuffle Reduction / Butterfly All-Reduce
 * ========================================================================== */
function WarpReductionAnim({ params, tick }: { params: Record<string, number>; tick: number }) {
  const width = Math.round(params.width ?? 16);
  const mode = Math.round(params.mode ?? 0); // 0 = tree, 1 = butterfly
  const totalSteps = Math.round(Math.log2(width));
  const step = tick % (totalSteps + 1);

  const values = useMemo(() => {
    const arr = Array.from({ length: width }, (_, i) => i + 1);
    for (let s = 0; s < step; s++) {
      const offset = width >> (s + 1);
      const next = [...arr];
      if (mode === 0) {
        for (let i = 0; i < offset; i++) next[i] = arr[i] + arr[i + offset];
      } else {
        for (let i = 0; i < width; i++) next[i] = arr[i] + arr[i ^ offset];
      }
      for (let i = 0; i < width; i++) arr[i] = next[i];
    }
    return arr;
  }, [width, step, mode]);

  const currentOffset = step < totalSteps ? width >> (step + 1) : 0;
  const activeCount = mode === 1 ? width : step === 0 ? width : width >> step;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono text-[11px]">
        <span className="text-slate-300">
          Step <strong className="text-cyan-300">{step}/{totalSteps}</strong> ·{' '}
          {currentOffset > 0
            ? mode === 0
              ? `__shfl_down_sync(mask, val, ${currentOffset})`
              : `__shfl_xor_sync(mask, val, ${currentOffset})`
            : `Result = ${values[0]} in O(log₂ ${width}) steps!`}
        </span>
        <span className="rounded-md bg-violet-500/15 px-2 py-0.5 text-[10px] font-bold text-violet-300">
          Active Lanes: {activeCount}/{width}
        </span>
      </div>

      <div className="grid grid-cols-8 gap-1.5">
        {values.map((val, lane) => {
          const isActive = mode === 1 || lane < activeCount;
          const isReceiver = currentOffset > 0 && (mode === 1 || lane < currentOffset);
          return (
            <div
              key={lane}
              className={`flex flex-col items-center rounded-lg border py-1.5 font-mono transition-all duration-300 ${
                step === totalSteps && (mode === 1 || lane === 0)
                  ? 'border-emerald-400 bg-emerald-500/25 text-emerald-100 shadow-[0_0_12px_rgba(16,185,129,0.4)]'
                  : isReceiver
                    ? 'border-cyan-400/60 bg-cyan-500/15 text-cyan-100'
                    : isActive
                      ? 'border-violet-500/40 bg-violet-500/10 text-violet-200'
                      : 'border-slate-800/60 bg-slate-950/30 text-slate-600 opacity-45'
              }`}
            >
              <span className="text-[8px] opacity-70">L{lane}</span>
              <span className="text-[11px] font-bold">{val}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ============================================================================
 * 5. Triton Program-ID Blocks, Masks & Online Softmax
 * ========================================================================== */
function TritonBlocksAnim({ params, tick }: { params: Record<string, number>; tick: number }) {
  const totalN = Math.round(params.totalN ?? 20);
  const blockSize = Math.round(params.blockSize ?? 8);
  const temp = params.temperature ?? 1.0;
  const numPids = Math.ceil(totalN / blockSize);
  const activePid = tick % numPids;

  // Compute running online softmax stats up through activePid
  const { runningMax, runningSum } = useMemo(() => {
    let m = -Infinity;
    let l = 0;
    const limit = Math.min(totalN, (activePid + 1) * blockSize);
    for (let i = 0; i < limit; i++) {
      const x = (Math.sin(i * 0.7) * 2.2 + 0.5) * temp;
      const mNew = Math.max(m, x);
      l = l * Math.exp(m - mNew) + Math.exp(x - mNew);
      m = mNew;
    }
    return { runningMax: m, runningSum: l };
  }, [totalN, blockSize, activePid, temp]);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono text-[11px]">
        <span className="text-slate-300">
          <strong className="text-cyan-300">pid = {activePid}</strong> · offsets ={' '}
          {activePid * blockSize}..{(activePid + 1) * blockSize - 1}
        </span>
        <span className="rounded-md bg-cyan-500/15 px-2 py-0.5 text-[10px] font-bold text-cyan-200">
          SRAM Online: m={runningMax.toFixed(2)}, ℓ={runningSum.toFixed(2)}
        </span>
      </div>

      <div className="space-y-2">
        {Array.from({ length: numPids }, (_, pid) => {
          const isCurrent = pid === activePid;
          return (
            <div
              key={pid}
              className={`flex items-center gap-2 rounded-xl border px-2.5 py-2 transition-all ${
                isCurrent
                  ? 'border-cyan-400/60 bg-cyan-950/25'
                  : 'border-slate-800/80 bg-slate-950/40 opacity-75'
              }`}
            >
              <span className="w-12 shrink-0 font-mono text-[10px] font-bold text-cyan-300">
                pid={pid}
              </span>
              <div className="flex flex-1 flex-wrap gap-1">
                {Array.from({ length: blockSize }, (_, lane) => {
                  const idx = pid * blockSize + lane;
                  const mask = idx < totalN;
                  return (
                    <div
                      key={lane}
                      className={`flex h-6 min-w-[26px] items-center justify-center rounded border font-mono text-[9px] ${
                        mask
                          ? isCurrent
                            ? 'border-cyan-300 bg-cyan-500/30 text-white'
                            : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                          : 'border-amber-500/35 bg-amber-950/35 text-amber-300/80'
                      }`}
                    >
                      {mask ? idx : 'MSK'}
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ============================================================================
 * 6. PyTorch Logical Tensor -> 1D Physical RAM Strides
 * ========================================================================== */
function TensorStridesAnim({ params, tick }: { params: Record<string, number>; tick: number }) {
  const rows = Math.round(params.rows ?? 3);
  const cols = Math.round(params.cols ?? 4);
  const layout = Math.round(params.layout ?? 0); // 0 contiguous, 1 transpose, 2 slice(::2)

  const logicalRows = layout === 1 ? cols : rows;
  const logicalCols = layout === 1 ? rows : layout === 2 ? Math.ceil(cols / 2) : cols;
  const stride0 = layout === 1 ? 1 : cols;
  const stride1 = layout === 1 ? cols : layout === 2 ? 2 : 1;

  const totalLogical = logicalRows * logicalCols;
  const stepIdx = tick % totalLogical;
  const curR = Math.floor(stepIdx / logicalCols);
  const curC = stepIdx % logicalCols;
  const physAddr = curR * stride0 + curC * stride1;
  const isContiguous = layout === 0;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono text-[11px]">
        <span className="text-slate-300">
          T[{curR},{curC}] → RAM[
          <strong className="text-orange-300">
            {curR}×{stride0} + {curC}×{stride1} = {physAddr}
          </strong>
          ]
        </span>
        <span
          className={`rounded-md px-2 py-0.5 text-[10px] font-bold ${
            isContiguous
              ? 'bg-emerald-500/15 text-emerald-300'
              : 'bg-amber-500/15 text-amber-300'
          }`}
        >
          stride=({stride0}, {stride1}) · {isContiguous ? 'Contiguous' : 'Non-Contiguous (O(1) view)'}
        </span>
      </div>

      {/* Logical 2D Grid */}
      <div className="flex flex-col items-center gap-2">
        <div
          className="grid gap-1"
          style={{ gridTemplateColumns: `repeat(${logicalCols}, minmax(0, 1fr))` }}
        >
          {Array.from({ length: totalLogical }, (_, idx) => {
            const r = Math.floor(idx / logicalCols);
            const c = idx % logicalCols;
            const addr = r * stride0 + c * stride1;
            const active = r === curR && c === curC;
            return (
              <div
                key={idx}
                className={`flex h-8 w-12 items-center justify-center rounded-lg border font-mono text-[10px] transition-all ${
                  active
                    ? 'scale-105 border-orange-300 bg-orange-500/35 text-white shadow-[0_0_12px_rgba(249,115,22,0.5)]'
                    : 'border-slate-700 bg-slate-900 text-slate-300'
                }`}
              >
                [{r},{c}]→{addr}
              </div>
            );
          })}
        </div>

        <span className="font-mono text-[10px] text-slate-500">↓ 1D Physical RAM Storage ↓</span>

        {/* 1D Physical RAM Strip */}
        <div className="flex flex-wrap justify-center gap-1">
          {Array.from({ length: rows * cols }, (_, mem) => {
            const active = mem === physAddr;
            return (
              <div
                key={mem}
                className={`flex h-7 w-7 items-center justify-center rounded border font-mono text-[10px] transition-all ${
                  active
                    ? 'scale-110 border-cyan-300 bg-cyan-500/35 font-bold text-white shadow-[0_0_12px_rgba(6,182,212,0.65)]'
                    : 'border-slate-800 bg-slate-950 text-slate-400'
                }`}
              >
                {mem}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * 7. HFT Lock-Free SPSC Ring Buffer & LOB Sweep
 * ========================================================================== */
function RingBufferLobAnim({ params, tick }: { params: Record<string, number>; tick: number }) {
  const cap = Math.round(params.capacity ?? 8);
  const burst = Math.round(params.burst ?? 2);
  const sweepLevels = Math.round(params.sweepLevels ?? 2);

  const head = (tick * burst) % cap;
  const tail = Math.floor(tick * Math.max(1, burst - 0.5)) % cap;
  const occupied = (head - tail + cap) % cap;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono text-[11px]">
        <span className="text-slate-300">
          <strong className="text-emerald-300">head={head}</strong> (Release) ·{' '}
          <strong className="text-rose-300">tail={tail}</strong> (Acquire) · Fill {occupied}/{cap}
        </span>
        <span className="rounded-md bg-rose-500/15 px-2 py-0.5 text-[10px] font-bold text-rose-200">
          alignas(64) · 0 False Sharing · Sweep {sweepLevels}L
        </span>
      </div>

      {/* Ring Slots */}
      <div className="flex flex-wrap justify-center gap-1.5">
        {Array.from({ length: cap }, (_, slot) => {
          const isHead = slot === head;
          const isTail = slot === tail;
          const inQueue =
            head >= tail ? slot >= tail && slot < head : slot >= tail || slot < head;
          return (
            <div
              key={slot}
              className={`flex h-11 w-11 flex-col items-center justify-center rounded-xl border font-mono transition-all duration-200 ${
                isHead
                  ? 'scale-105 border-emerald-400 bg-emerald-500/25 text-emerald-100'
                  : isTail
                    ? 'scale-105 border-rose-400 bg-rose-500/25 text-rose-100'
                    : inQueue
                      ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-200'
                      : 'border-slate-800 bg-slate-950/60 text-slate-600'
              }`}
            >
              <span className="text-[9px]">[{slot}]</span>
              <span className="text-[9px] font-bold">
                {isHead ? 'PROD' : isTail ? 'CONS' : inQueue ? 'ORD' : '·'}
              </span>
            </div>
          );
        })}
      </div>

      {/* Mini LOB depth bars */}
      <div className="grid grid-cols-2 gap-2 font-mono text-[10px]">
        <div className="space-y-1 rounded-xl border border-emerald-500/20 bg-emerald-950/15 p-2">
          <div className="text-emerald-300 font-bold">BIDS (Price-Time)</div>
          {[0, 1, 2, 3].map((lvl) => {
            const pct = Math.max(15, 85 - lvl * 18 - ((tick + lvl) % 3) * 8);
            return (
              <div key={lvl} className="flex items-center gap-2">
                <span className="w-12 text-slate-400">{(100 - lvl * 0.05).toFixed(2)}</span>
                <div className="h-2 flex-1 rounded bg-slate-900 overflow-hidden">
                  <div
                    className="h-full bg-emerald-400/75 transition-all duration-300"
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
        <div className="space-y-1 rounded-xl border border-rose-500/20 bg-rose-950/15 p-2">
          <div className="text-rose-300 font-bold">ASKS (Swept: {sweepLevels})</div>
          {[0, 1, 2, 3].map((lvl) => {
            const swept = lvl < sweepLevels && tick % 2 === 1;
            const pct = swept ? 10 : Math.max(20, 75 - lvl * 14);
            return (
              <div key={lvl} className="flex items-center gap-2">
                <span className="w-12 text-slate-400">{(100.05 + lvl * 0.05).toFixed(2)}</span>
                <div className="h-2 flex-1 rounded bg-slate-900 overflow-hidden">
                  <div
                    className={`h-full transition-all duration-300 ${
                      swept ? 'bg-amber-400' : 'bg-rose-400/75'
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * 8. Quant Monte Carlo GBM Parallel Paths
 * ========================================================================== */
function MonteCarloAnim({ params, tick }: { params: Record<string, number>; tick: number }) {
  const vol = params.vol ?? 0.25;
  const drift = params.drift ?? 0.05;
  const strike = params.strike ?? 105;
  const numPaths = Math.round(params.numPaths ?? 14);
  const steps = 16;
  const revealStep = (tick % steps) + 1;

  const { paths, callPrice, itmPct } = useMemo(() => {
    const dt = 1 / steps;
    const out: Array<{ points: number[]; itm: boolean }> = [];
    let payoffSum = 0;
    let itmCount = 0;

    for (let p = 0; p < numPaths; p++) {
      let s = 100;
      const pts = [s];
      for (let t = 1; t <= steps; t++) {
        const z = gaussianFromSeed(p * 37 + t * 13);
        s = s * Math.exp((drift - 0.5 * vol * vol) * dt + vol * Math.sqrt(dt) * z);
        pts.push(s);
      }
      const terminal = pts[pts.length - 1];
      const payoff = Math.max(0, terminal - strike);
      payoffSum += payoff;
      if (terminal > strike) itmCount++;
      out.push({ points: pts, itm: terminal > strike });
    }
    const discounted = (payoffSum / numPaths) * Math.exp(-drift);
    return {
      paths: out,
      callPrice: discounted,
      itmPct: Math.round((itmCount / numPaths) * 100),
    };
  }, [vol, drift, strike, numPaths]);

  const width = 420;
  const height = 148;
  const minP = 55;
  const maxP = 165;
  const mapY = (price: number) =>
    height - 12 - ((Math.max(minP, Math.min(maxP, price)) - minP) / (maxP - minP)) * (height - 24);
  const strikeY = mapY(strike);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono text-[11px]">
        <span className="text-slate-300">
          Est. Call <strong className="text-emerald-300">${callPrice.toFixed(2)}</strong> · ITM{' '}
          <strong className="text-violet-300">{itmPct}%</strong>
        </span>
        <span className="rounded-md bg-violet-500/15 px-2 py-0.5 text-[10px] font-bold text-violet-200">
          t = {(revealStep / steps).toFixed(2)}y · {numPaths} parallel threads
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full rounded-xl border border-slate-800/80 bg-[#050811]"
      >
        {/* Strike Line */}
        <line
          x1={10}
          x2={width - 10}
          y1={strikeY}
          y2={strikeY}
          stroke="#f59e0b"
          strokeWidth="1.2"
          strokeDasharray="4 4"
        />
        <text x={width - 56} y={strikeY - 4} fill="#fbbf24" fontSize="9" fontFamily="monospace">
          K=${strike}
        </text>

        {/* Animated Paths */}
        {paths.map((path, idx) => {
          const slice = path.points.slice(0, revealStep + 1);
          const d = slice
            .map((price, stepIdx) => {
              const x = 14 + (stepIdx / steps) * (width - 28);
              const y = mapY(price);
              return `${stepIdx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
            })
            .join(' ');
          return (
            <path
              key={idx}
              d={d}
              fill="none"
              stroke={path.itm ? '#34d399' : '#818cf8'}
              strokeWidth={path.itm ? 1.5 : 1.1}
              opacity={path.itm ? 0.85 : 0.45}
            />
          );
        })}
      </svg>
    </div>
  );
}
