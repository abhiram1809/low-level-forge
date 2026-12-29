import { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  ChevronDown,
  Clock,
  EyeOff,
  Flame,
  Pause,
  Play,
  Trophy,
} from 'lucide-react';
import type { DailyActivity, UserStats } from '@shared/types';
import { CoachAvatar } from './CoachAvatar';
import { formatMMSS } from './trackTheme';

const IDLE_PAUSE_SECONDS = 120; // 2 minutes with zero mouse/click/key/scroll activity
const IDLE_WARN_SECONDS = 90;

type AutoPauseReason = 'tab' | 'blur' | 'idle' | null;

interface DailyTimerWidgetProps {
  stats: UserStats;
  activeProblemId?: string;
  onFlushTick: (seconds: number, problemId?: string) => void;
  onRunningChange?: (running: boolean) => void;
}

export function ActivityHeatmap({
  days,
  dailyGoalMinutes,
  compact = false,
}: {
  days: DailyActivity[];
  dailyGoalMinutes: number;
  compact?: boolean;
}) {
  const goalSeconds = Math.max(60, dailyGoalMinutes * 60);

  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-slate-500">
        <span>Last 14 Days</span>
        <span>Target: {dailyGoalMinutes}m / day</span>
      </div>
      <div className={`grid grid-cols-14 ${compact ? 'gap-1' : 'gap-1.5'}`}>
        {days.slice(-14).map((day) => {
          const ratio = Math.min(1, day.practiceSeconds / goalSeconds);
          const mins = Math.round(day.practiceSeconds / 60);
          let tone = 'bg-slate-800/80 border-slate-700/40';
          if (day.goalMet) {
            tone =
              'bg-emerald-500/80 border-emerald-400/70 shadow-[0_0_8px_rgba(16,185,129,0.35)]';
          } else if (ratio >= 0.5) {
            tone = 'bg-cyan-500/50 border-cyan-400/40';
          } else if (ratio > 0 || day.problemsCompleted > 0) {
            tone = 'bg-emerald-900/70 border-emerald-700/50';
          }
          return (
            <div
              key={day.date}
              title={`${day.date}: ${mins}m · ${day.problemsCompleted} solved${day.goalMet ? ' (Goal Met)' : ''}`}
              className={`group relative rounded-[4px] border transition-transform hover:scale-110 ${
                compact ? 'h-5' : 'h-6'
              } ${tone}`}
            />
          );
        })}
      </div>
      <div className="mt-1.5 flex items-center justify-between text-[10px] text-slate-500">
        <span className="font-mono">{days[Math.max(0, days.length - 14)]?.date.slice(5) ?? ''}</span>
        <div className="flex items-center gap-1.5">
          <span>0m</span>
          <span className="h-2 w-2 rounded-[2px] bg-slate-800" />
          <span className="h-2 w-2 rounded-[2px] bg-emerald-900/80" />
          <span className="h-2 w-2 rounded-[2px] bg-cyan-500/60" />
          <span className="h-2 w-2 rounded-[2px] bg-emerald-500" />
          <span>{dailyGoalMinutes}m+</span>
        </div>
        <span className="font-mono">Today</span>
      </div>
    </div>
  );
}

export function DailyTimerWidget({
  stats,
  activeProblemId,
  onFlushTick,
  onRunningChange,
}: DailyTimerWidgetProps) {
  const [running, setRunning] = useState(false);
  const [localPendingSeconds, setLocalPendingSeconds] = useState(0);
  const [popoverOpen, setPopoverOpen] = useState(false);
  const [pauseReason, setPauseReason] = useState<AutoPauseReason>(null);
  const [idleSeconds, setIdleSeconds] = useState(0);

  const pendingRef = useRef(0);
  const lastActivityRef = useRef(Date.now());
  const problemIdRef = useRef<string | undefined>(activeProblemId);
  const flushRef = useRef(onFlushTick);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    problemIdRef.current = activeProblemId;
  }, [activeProblemId]);

  useEffect(() => {
    flushRef.current = onFlushTick;
  }, [onFlushTick]);

  useEffect(() => {
    onRunningChange?.(running);
  }, [running, onRunningChange]);

  const flushPending = () => {
    const secs = pendingRef.current;
    if (secs > 0) {
      pendingRef.current = 0;
      setLocalPendingSeconds(0);
      flushRef.current(secs, problemIdRef.current);
    }
  };

  // Close popover on outside click or Escape
  useEffect(() => {
    if (!popoverOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setPopoverOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPopoverOpen(false);
    };
    window.addEventListener('mousedown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('mousedown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [popoverOpen]);

  // Track user activity + auto-pause immediately on tab switch / window blur or after 2m inactivity
  useEffect(() => {
    if (!running) {
      setIdleSeconds(0);
      return;
    }

    lastActivityRef.current = Date.now();
    setIdleSeconds(0);

    const markActive = () => {
      lastActivityRef.current = Date.now();
    };

    const autoPause = (reason: Exclude<AutoPauseReason, null>) => {
      setRunning(false);
      setPauseReason(reason);
      setIdleSeconds(0);
      const secs = pendingRef.current;
      if (secs > 0) {
        pendingRef.current = 0;
        setLocalPendingSeconds(0);
        flushRef.current(secs, problemIdRef.current);
      }
    };

    const handleVisibility = () => {
      if (document.hidden) {
        autoPause('tab');
      }
    };

    const handleBlur = () => {
      autoPause('blur');
    };

    const activityEvents: Array<keyof WindowEventMap> = [
      'mousemove',
      'mousedown',
      'click',
      'pointerdown',
      'keydown',
      'wheel',
      'touchstart',
    ];
    for (const ev of activityEvents) {
      window.addEventListener(ev, markActive, { passive: true });
    }
    document.addEventListener('visibilitychange', handleVisibility);
    window.addEventListener('blur', handleBlur);

    // Local 1s tick + 15s backend flush + inactivity guard
    const id = window.setInterval(() => {
      if (document.hidden || !document.hasFocus()) {
        autoPause(document.hidden ? 'tab' : 'blur');
        return;
      }

      const idle = Math.floor((Date.now() - lastActivityRef.current) / 1000);
      setIdleSeconds(idle);
      if (idle >= IDLE_PAUSE_SECONDS) {
        autoPause('idle');
        return;
      }

      pendingRef.current += 1;
      setLocalPendingSeconds(pendingRef.current);
      if (pendingRef.current >= 15) {
        const secs = pendingRef.current;
        pendingRef.current = 0;
        setLocalPendingSeconds(0);
        flushRef.current(secs, problemIdRef.current);
      }
    }, 1000);

    return () => {
      window.clearInterval(id);
      for (const ev of activityEvents) {
        window.removeEventListener(ev, markActive);
      }
      document.removeEventListener('visibilitychange', handleVisibility);
      window.removeEventListener('blur', handleBlur);
    };
  }, [running]);

  // Flush on unmount / tab close
  useEffect(() => {
    const handleUnload = () => {
      if (pendingRef.current > 0) {
        const secs = pendingRef.current;
        pendingRef.current = 0;
        try {
          const blob = new Blob(
            [JSON.stringify({ seconds: secs, problemId: problemIdRef.current })],
            { type: 'application/json' }
          );
          navigator.sendBeacon?.('/api/session/tick', blob);
        } catch {
          flushRef.current(secs, problemIdRef.current);
        }
      }
    };
    window.addEventListener('beforeunload', handleUnload);
    return () => {
      window.removeEventListener('beforeunload', handleUnload);
      if (pendingRef.current > 0) {
        const secs = pendingRef.current;
        pendingRef.current = 0;
        flushRef.current(secs, problemIdRef.current);
      }
    };
  }, []);

  const toggleRunning = () => {
    if (running) {
      setRunning(false);
      setPauseReason(null);
      flushPending();
    } else {
      lastActivityRef.current = Date.now();
      setIdleSeconds(0);
      setPauseReason(null);
      setRunning(true);
    }
  };

  const pauseReasonLabel =
    pauseReason === 'tab'
      ? 'Tab switched'
      : pauseReason === 'blur'
        ? 'Window left'
        : pauseReason === 'idle'
          ? 'No activity (2m)'
          : null;

  const idleCountdown =
    running && idleSeconds >= IDLE_WARN_SECONDS
      ? Math.max(0, IDLE_PAUSE_SECONDS - idleSeconds)
      : null;

  const displaySeconds = stats.todaySeconds + localPendingSeconds;
  const goalMinutes = stats.dailyGoalMinutes || 30;
  const goalSeconds = goalMinutes * 60;
  const progress = Math.min(1, displaySeconds / goalSeconds);
  const goalMet = stats.todayGoalMet || displaySeconds >= goalSeconds;

  const size = 34;
  const strokeWidth = 3;
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - progress);

  return (
    <div ref={containerRef} className="relative flex items-center gap-2">
      {/* Compact timer pill */}
      <div
        className={`flex items-center gap-2 rounded-xl border px-2 py-1 transition-all ${
          goalMet
            ? 'border-emerald-500/40 bg-emerald-950/35 shadow-[0_0_20px_rgba(16,185,129,0.16)]'
            : running
              ? 'border-cyan-500/45 bg-slate-900/90 shadow-[0_0_18px_rgba(6,182,212,0.16)]'
              : 'border-slate-800/90 bg-slate-900/70'
        }`}
      >
        {/* SVG progress ring */}
        <button
          type="button"
          onClick={() => setPopoverOpen((prev) => !prev)}
          title="View 14-day practice heatmap & stats"
          className="relative flex h-[34px] w-[34px] shrink-0 items-center justify-center rounded-full focus:outline-none"
        >
          <svg width={size} height={size} className="-rotate-90">
            <circle
              cx={size / 2}
              cy={size / 2}
              r={radius}
              fill="none"
              stroke="#1e293b"
              strokeWidth={strokeWidth}
            />
            <circle
              cx={size / 2}
              cy={size / 2}
              r={radius}
              fill="none"
              stroke={goalMet ? '#10b981' : running ? '#06b6d4' : '#38bdf8'}
              strokeWidth={strokeWidth}
              strokeLinecap="round"
              strokeDasharray={circumference}
              strokeDashoffset={dashOffset}
              className="transition-all duration-500"
            />
          </svg>
          <span className="absolute inset-0 flex items-center justify-center">
            {goalMet ? (
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <span className="font-mono text-[9px] font-bold text-slate-200">
                {Math.round(progress * 100)}%
              </span>
            )}
          </span>
        </button>

        {/* Time readout + goal */}
        <button
          type="button"
          onClick={() => setPopoverOpen((prev) => !prev)}
          className="hidden flex-col items-start text-left sm:flex"
        >
          <div className="flex items-center gap-1.5">
            <span
              className={`font-mono text-xs font-semibold tabular-nums ${
                goalMet ? 'text-emerald-300' : running ? 'text-cyan-200' : 'text-slate-100'
              }`}
            >
              {formatMMSS(displaySeconds)}
            </span>
            <span className="font-mono text-[10px] text-slate-500">/ {goalMinutes}:00</span>
          </div>
          <div className="flex items-center gap-2 text-[10px] text-slate-400">
            <span className="inline-flex items-center gap-0.5 text-amber-300">
              <Flame className="h-2.5 w-2.5 fill-amber-400/80 text-amber-400" />
              <span className="font-mono font-semibold">{stats.currentStreak}d</span>
            </span>
            <span className="text-slate-600">•</span>
            <span className="font-mono">
              {stats.todayProblemsCompleted} done
            </span>
          </div>
        </button>

        {/* Start / Pause focus button */}
        <button
          type="button"
          onClick={toggleRunning}
          className={`inline-flex h-7 items-center gap-1 rounded-lg border px-2.5 text-[11px] font-semibold transition ${
            running
              ? idleCountdown !== null
                ? 'border-rose-500/50 bg-rose-500/20 text-rose-200 animate-pulse'
                : 'border-amber-500/40 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25'
              : pauseReason
                ? 'border-amber-400/50 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25'
                : goalMet
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25'
                  : 'border-cyan-500/40 bg-cyan-500/15 text-cyan-200 hover:bg-cyan-500/25'
          }`}
          title={
            running
              ? 'Pause focus session & flush time (auto-pauses on tab switch or 2m inactivity)'
              : pauseReasonLabel
                ? `Auto-paused (${pauseReasonLabel}) — click to resume Focus Mode`
                : 'Start 30m daily focus timer'
          }
        >
          {running ? (
            <>
              <Pause className="h-3 w-3 fill-current" />
              <span className="hidden md:inline">
                {idleCountdown !== null ? `Idle ${idleCountdown}s` : 'Pause'}
              </span>
            </>
          ) : (
            <>
              <Play className="h-3 w-3 fill-current" />
              <span className="hidden md:inline">
                {pauseReason ? 'Resume' : 'Focus'}
              </span>
            </>
          )}
        </button>

        {pauseReasonLabel && !running && (
          <span
            title={`Focus Mode auto-paused: ${pauseReasonLabel}`}
            className="hidden items-center gap-1 rounded-md border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[9.5px] font-medium text-amber-300 xl:inline-flex"
          >
            <EyeOff className="h-2.5 w-2.5" />
            {pauseReasonLabel}
          </span>
        )}

        {/* Expand heatmap trigger */}
        <button
          type="button"
          onClick={() => setPopoverOpen((prev) => !prev)}
          aria-label="Toggle discipline stats"
          className="flex h-6 w-5 items-center justify-center rounded-md text-slate-500 transition hover:bg-slate-800 hover:text-slate-200"
        >
          <ChevronDown
            className={`h-3.5 w-3.5 transition-transform ${popoverOpen ? 'rotate-180' : ''}`}
          />
        </button>
      </div>

      {/* Expandable discipline popover */}
      {popoverOpen && (
        <div className="absolute right-0 top-[calc(100%+10px)] z-50 w-80 rounded-2xl border border-slate-700/80 bg-[#0b101b]/95 p-4 shadow-2xl shadow-black/70 backdrop-blur-xl">
          <div className="mb-3 flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <CoachAvatar mood={goalMet ? 'calm' : 'brutal'} size={36} className="shrink-0" />
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Daily Discipline Engine
                </h3>
                <p className="text-[11px] text-slate-500">
                  {goalMet
                    ? 'Goal locked in. Coach Luna stands down.'
                    : `${Math.max(0, Math.ceil((goalSeconds - displaySeconds) / 60))}m remaining to lock today.`}
                </p>
              </div>
            </div>
            <span
              className={`shrink-0 rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                goalMet
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                  : 'border-rose-500/35 bg-rose-500/10 text-rose-300'
              }`}
            >
              {goalMet ? 'Locked In' : 'Armed'}
            </span>
          </div>

          {pauseReasonLabel && !running && (
            <div className="mb-3 flex items-center justify-between gap-2 rounded-xl border border-amber-500/35 bg-amber-950/30 px-3 py-2 text-[11px] text-amber-200">
              <span className="inline-flex items-center gap-1.5">
                <EyeOff className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                Auto-paused ({pauseReasonLabel})
              </span>
              <button
                type="button"
                onClick={toggleRunning}
                className="rounded-md border border-amber-400/50 bg-amber-500/20 px-2 py-0.5 font-semibold text-amber-100 hover:bg-amber-500/30"
              >
                Resume
              </button>
            </div>
          )}

          <div className="mb-3.5 grid grid-cols-3 gap-2">
            <div className="rounded-xl border border-slate-800/80 bg-slate-900/60 p-2.5">
              <div className="flex items-center gap-1 text-[10px] text-slate-400">
                <Flame className="h-3 w-3 text-amber-400" />
                <span>Streak</span>
              </div>
              <div className="mt-1 font-mono text-base font-bold text-slate-100">
                {stats.currentStreak}d
              </div>
              <div className="font-mono text-[9px] text-slate-500">
                Best {stats.longestStreak}d
              </div>
            </div>
            <div className="rounded-xl border border-slate-800/80 bg-slate-900/60 p-2.5">
              <div className="flex items-center gap-1 text-[10px] text-slate-400">
                <Trophy className="h-3 w-3 text-emerald-400" />
                <span>Solved</span>
              </div>
              <div className="mt-1 font-mono text-base font-bold text-slate-100">
                {stats.totalProblemsCompleted}
              </div>
              <div className="font-mono text-[9px] text-slate-500">
                {stats.todayProblemsCompleted} today
              </div>
            </div>
            <div className="rounded-xl border border-slate-800/80 bg-slate-900/60 p-2.5">
              <div className="flex items-center gap-1 text-[10px] text-slate-400">
                <Clock className="h-3 w-3 text-cyan-400" />
                <span>Total</span>
              </div>
              <div className="mt-1 font-mono text-base font-bold text-slate-100">
                {stats.totalPracticeMinutes}m
              </div>
              <div className="font-mono text-[9px] text-slate-500">all time</div>
            </div>
          </div>

          <ActivityHeatmap
            days={stats.recentDays}
            dailyGoalMinutes={goalMinutes}
            compact
          />

          <div className="mt-3 flex items-center justify-between border-t border-slate-800/80 pt-2.5 text-[10px] text-slate-500">
            <span>Auto-pauses on tab switch or 2m idle</span>
            {localPendingSeconds > 0 && (
              <span className="font-mono text-cyan-400">+{localPendingSeconds}s buffered</span>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
