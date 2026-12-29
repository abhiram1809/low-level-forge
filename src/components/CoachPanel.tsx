import { useEffect, useState } from 'react';
import {
  ArrowRight,
  Bot,
  Check,
  CheckCircle2,
  Copy,
  Flame,
  Loader2,
  RefreshCw,
  Save,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Terminal,
} from 'lucide-react';
import type {
  CoachConfig,
  CoachLogEntry,
  CoachPollPayload,
  ProblemDefinition,
  UserStats,
} from '@shared/types';
import type { CoachConfigUpdate, HealthResponse } from '@/lib/api';
import { ActivityHeatmap } from './DailyTimerWidget';
import { CoachAvatar, type CoachMood } from './CoachAvatar';
import { formatTimestamp } from './trackTheme';

interface CoachPanelProps {
  stats: UserStats;
  health: HealthResponse | null;
  config: CoachConfig | null;
  logs: CoachLogEntry[];
  schedulerInstalled: boolean;
  problems: ProblemDefinition[];
  isOffline: boolean;
  onRefresh: () => Promise<void>;
  onSaveConfig: (payload: CoachConfigUpdate) => Promise<void>;
  onTriggerCoach: (options: {
    dryRun?: boolean;
    force?: boolean;
  }) => Promise<{ result: CoachPollPayload; log: CoachLogEntry }>;
  onSyncTelegram: () => Promise<{
    synced: number;
    latestVote: string | null;
    committedProblemId: string | null;
  }>;
  onSelectProblem: (problemId: string) => void;
}

const INSTALL_CMD = './coach/install-scheduler.sh --install';
const CRON_FALLBACK = '*/30 * * * * cd /path/to/low-level-forge && npm run coach:run >> data/coach.log 2>&1';

export function CoachPanel({
  stats,
  health,
  config,
  logs,
  schedulerInstalled,
  problems,
  isOffline,
  onRefresh,
  onSaveConfig,
  onTriggerCoach,
  onSyncTelegram,
  onSelectProblem,
}: CoachPanelProps) {
  const [telegramBotToken, setTelegramBotToken] = useState('');
  const [telegramChatId, setTelegramChatId] = useState(config?.telegramChatId ?? '');
  const [codexModel, setCodexModel] = useState(config?.codexModel ?? 'gpt-6-luna');
  const [minDailyMinutes, setMinDailyMinutes] = useState(config?.minDailyMinutes ?? 30);
  const [cooldownHours, setCooldownHours] = useState(config?.cooldownHours ?? 6);
  const [maxDailyAlerts, setMaxDailyAlerts] = useState(config?.maxDailyAlerts ?? 2);
  const [snoozeHours, setSnoozeHours] = useState(config?.snoozeHours ?? 4);
  const [intensity, setIntensity] = useState<'firm' | 'strict' | 'brutal'>(
    config?.intensity ?? 'strict'
  );
  const [pollAnonymous, setPollAnonymous] = useState(config?.pollAnonymous ?? false);

  const [saving, setSaving] = useState(false);
  const [runningAction, setRunningAction] = useState<'dry' | 'live' | 'sync' | null>(null);
  const [previewPayload, setPreviewPayload] = useState<CoachPollPayload | null>(null);
  const [copiedKey, setCopiedKey] = useState<'systemd' | 'cron' | null>(null);
  const [selectedVoteIdx, setSelectedVoteIdx] = useState<number | null>(null);

  useEffect(() => {
    if (!config) return;
    setTelegramChatId(config.telegramChatId);
    setCodexModel(config.codexModel || 'gpt-6-luna');
    setMinDailyMinutes(config.minDailyMinutes || 30);
    setCooldownHours(config.cooldownHours || 6);
    setMaxDailyAlerts(config.maxDailyAlerts || 2);
    setSnoozeHours(config.snoozeHours || 4);
    setIntensity(config.intensity || 'strict');
    setPollAnonymous(Boolean(config.pollAnonymous));
  }, [config]);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const payload: CoachConfigUpdate = {
        telegramChatId: telegramChatId.trim(),
        codexModel: codexModel.trim() || 'gpt-6-luna',
        minDailyMinutes: Math.max(5, Math.min(240, Number(minDailyMinutes) || 30)),
        cooldownHours: Math.max(0.5, Math.min(48, Number(cooldownHours) || 6)),
        maxDailyAlerts: Math.max(1, Math.min(10, Math.round(Number(maxDailyAlerts) || 2))),
        snoozeHours: Math.max(1, Math.min(12, Number(snoozeHours) || 4)),
        intensity,
        pollAnonymous,
      };
      if (telegramBotToken.trim().length > 0) {
        payload.telegramBotToken = telegramBotToken.trim();
      }
      await onSaveConfig(payload);
      setTelegramBotToken('');
    } finally {
      setSaving(false);
    }
  };

  const handleDryRun = async () => {
    setRunningAction('dry');
    setSelectedVoteIdx(null);
    try {
      const res = await onTriggerCoach({ dryRun: true, force: true });
      setPreviewPayload(res.result);
    } finally {
      setRunningAction(null);
    }
  };

  const handleSendLive = async () => {
    setRunningAction('live');
    setSelectedVoteIdx(null);
    try {
      const res = await onTriggerCoach({ dryRun: false, force: true });
      setPreviewPayload(res.result);
    } finally {
      setRunningAction(null);
    }
  };

  const handleSync = async () => {
    setRunningAction('sync');
    try {
      await onSyncTelegram();
    } finally {
      setRunningAction(null);
    }
  };

  const copyText = (key: 'systemd' | 'cron', value: string) => {
    navigator.clipboard?.writeText(value).catch(() => {});
    setCopiedKey(key);
    window.setTimeout(() => setCopiedKey(null), 1600);
  };

  const fallbackPreviewFromLogs = !previewPayload && logs.length > 0 ? logs[0] : null;
  const activePreview: CoachPollPayload | null = previewPayload
    ? previewPayload
    : fallbackPreviewFromLogs && fallbackPreviewFromLogs.pollQuestion
      ? {
          headline:
            fallbackPreviewFromLogs.status === 'dry_run'
              ? 'Latest Dry-Run Preview'
              : 'Latest Dispatched Check-In',
          roastMessage: fallbackPreviewFromLogs.messageText,
          pollQuestion: fallbackPreviewFromLogs.pollQuestion,
          pollOptions: fallbackPreviewFromLogs.pollOptions,
          recommendedProblemIds: [],
          generatedBy:
            fallbackPreviewFromLogs.modelUsed.includes('luna') ||
            fallbackPreviewFromLogs.modelUsed.includes('codex')
              ? 'codex-gpt-6-luna'
              : 'fallback',
        }
      : null;

  const statusBadgeClass = (status: CoachLogEntry['status']) => {
    switch (status) {
      case 'sent':
        return 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300';
      case 'dry_run':
        return 'border-cyan-500/35 bg-cyan-500/15 text-cyan-300';
      case 'skipped_done':
        return 'border-sky-500/35 bg-sky-500/15 text-sky-300';
      case 'skipped_cooldown':
      case 'skipped_daily_cap':
      case 'skipped_window':
        return 'border-amber-500/35 bg-amber-500/15 text-amber-300';
      case 'skipped_snoozed':
        return 'border-violet-500/35 bg-violet-500/15 text-violet-300';
      case 'error':
      default:
        return 'border-rose-500/35 bg-rose-500/15 text-rose-300';
    }
  };

  const nowHour = new Date().getHours();
  const nowMin = new Date().getMinutes();
  const isPastEscalationTime = nowHour > 22 || (nowHour === 22 && nowMin >= 30);
  const coachMood: CoachMood = stats.todayGoalMet
    ? 'calm'
    : stats.todayProblemsCompleted === 0 && isPastEscalationTime
      ? 'furious'
      : intensity === 'brutal'
        ? 'brutal'
        : 'strict';

  return (
    <div className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex items-start gap-4">
          <div className="shrink-0 drop-shadow-[0_0_20px_rgba(244,63,94,0.28)]">
            <CoachAvatar mood={coachMood} size={64} />
          </div>
          <div>
            <div className="mb-1.5 inline-flex items-center gap-1.5 rounded-full border border-rose-500/30 bg-rose-500/10 px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-rose-300">
              <Bot className="h-3 w-3" />
              Coach Luna ({codexModel || 'gpt-6-luna'}) · 12 PM · 9 PM · 10:30 PM Fury
            </div>
            <h1 className="text-2xl font-extrabold tracking-tight text-slate-50">
              Strict Coach HQ
            </h1>
            <p className="mt-1 text-sm text-slate-400">
              Automated laptop daemon that checks your daily practice at <strong className="text-slate-200">12:00 PM</strong> (with &ldquo;Later today&rdquo; deferral) and <strong className="text-slate-200">9:00 PM</strong>, plus a furious <strong className="text-rose-300">10:30 PM</strong> escalation if 0 problems are submitted.
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => void onRefresh()}
          disabled={isOffline}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900/70 px-3.5 py-2 text-xs font-medium text-slate-300 transition hover:border-slate-700 hover:text-white disabled:opacity-50"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh Status
        </button>
      </div>

      {/* Top Status Strip */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div
          className={`rounded-2xl border p-4 ${
            stats.todayGoalMet
              ? 'border-emerald-500/40 bg-emerald-950/20 shadow-[0_0_24px_rgba(16,185,129,0.1)]'
              : 'border-rose-500/45 bg-rose-950/20 shadow-[0_0_24px_rgba(244,63,94,0.12)]'
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Today&apos;s Goal Status
            </span>
            {stats.todayGoalMet ? (
              <ShieldCheck className="h-4 w-4 text-emerald-400" />
            ) : (
              <ShieldAlert className="h-4 w-4 text-rose-400" />
            )}
          </div>
          <div
            className={`mt-2 font-mono text-sm font-bold ${
              stats.todayGoalMet ? 'text-emerald-300' : 'text-rose-300'
            }`}
          >
            {stats.todayGoalMet ? 'LOCKED IN' : 'UNFINISHED — COACH ARMED'}
          </div>
          <div className="mt-1 text-xs text-slate-400">
            {Math.floor(stats.todaySeconds / 60)}m / {stats.dailyGoalMinutes}m ·{' '}
            {stats.todayProblemsCompleted} solved today
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Current Streak
            </span>
            <Flame className="h-4 w-4 fill-amber-400/75 text-amber-400" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold text-amber-300">
            {stats.currentStreak} day{stats.currentStreak === 1 ? '' : 's'}
          </div>
          <div className="mt-1 text-xs text-slate-400">
            Longest streak: {stats.longestStreak}d · {stats.totalProblemsCompleted} total solved
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Systemd Laptop Scheduler
            </span>
            <Terminal
              className={`h-4 w-4 ${schedulerInstalled ? 'text-emerald-400' : 'text-slate-500'}`}
            />
          </div>
          <div
            className={`mt-2 font-mono text-sm font-bold ${
              schedulerInstalled ? 'text-emerald-300' : 'text-amber-300'
            }`}
          >
            {schedulerInstalled ? 'Installed & Active' : 'Not Installed'}
          </div>
          <div className="mt-1 text-xs text-slate-400">
            {schedulerInstalled
              ? 'Fires automatically when laptop is awake.'
              : 'Run the setup command below to arm auto-trigger.'}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Runtime Engines
            </span>
            <Sparkles className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-2 flex flex-wrap gap-1.5 font-mono text-[10px]">
            <span
              className={`rounded-md border px-2 py-0.5 ${
                health?.codexAvailable
                  ? 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300'
                  : 'border-amber-500/30 bg-amber-500/10 text-amber-300'
              }`}
            >
              Codex {health?.codexAvailable ? 'ON' : 'Fallback'}
            </span>
            <span
              className={`rounded-md border px-2 py-0.5 ${
                health?.gppAvailable
                  ? 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300'
                  : 'border-slate-700 bg-slate-800 text-slate-400'
              }`}
            >
              g++ {health?.gppAvailable ? 'ON' : 'OFF'}
            </span>
            <span
              className={`rounded-md border px-2 py-0.5 ${
                health?.pythonAvailable
                  ? 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300'
                  : 'border-slate-700 bg-slate-800 text-slate-400'
              }`}
            >
              Py3 {health?.pythonAvailable ? 'ON' : 'OFF'}
            </span>
          </div>
          <div className="mt-1.5 text-xs text-slate-400">
            Bot token:{' '}
            <span
              className={
                config?.telegramBotTokenConfigured ? 'text-emerald-300' : 'text-amber-300'
              }
            >
              {config?.telegramBotTokenConfigured ? 'Configured' : 'Missing'}
            </span>
          </div>
        </div>
      </div>

      {/* Main 2-column grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Config form + Setup card */}
        <div className="space-y-5 lg:col-span-7">
          <form
            onSubmit={handleSave}
            className="rounded-3xl border border-slate-800/80 bg-slate-900/55 p-5 backdrop-blur-sm space-y-4"
          >
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-bold text-slate-100">
                Telegram &amp; Codex Configuration
              </h2>
              {config?.telegramBotTokenConfigured && (
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-[10px] text-emerald-300">
                  <CheckCircle2 className="h-3 w-3" />
                  Token Saved
                </span>
              )}
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div className="sm:col-span-2">
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Telegram Bot Token
                </label>
                <input
                  type="password"
                  value={telegramBotToken}
                  onChange={(e) => setTelegramBotToken(e.target.value)}
                  placeholder={
                    config?.telegramBotTokenConfigured
                      ? '•••••••••••••••• (configured — leave blank to keep existing)'
                      : '123456789:AAH... from @BotFather'
                  }
                  className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3.5 py-2.5 font-mono text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500/60 focus:outline-none"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Telegram Chat / Polling ID
                </label>
                <input
                  type="text"
                  value={telegramChatId}
                  onChange={(e) => setTelegramChatId(e.target.value)}
                  placeholder="e.g., 123456789 or -100..."
                  className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3.5 py-2.5 font-mono text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500/60 focus:outline-none"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Codex Model
                </label>
                <input
                  type="text"
                  value={codexModel}
                  onChange={(e) => setCodexModel(e.target.value)}
                  placeholder="gpt-6-luna"
                  className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3.5 py-2.5 font-mono text-xs text-cyan-200 placeholder-slate-500 focus:border-cyan-500/60 focus:outline-none"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Daily Minimum Minutes
                </label>
                <input
                  type="number"
                  min={5}
                  max={240}
                  value={minDailyMinutes}
                  onChange={(e) => setMinDailyMinutes(Number(e.target.value))}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3.5 py-2 font-mono text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Cooldown Hours Between Pings
                </label>
                <input
                  type="number"
                  min={0.5}
                  max={48}
                  step={0.5}
                  value={cooldownHours}
                  onChange={(e) => setCooldownHours(Number(e.target.value))}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3.5 py-2 font-mono text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Max Alerts Per Day
                </label>
                <input
                  type="number"
                  min={1}
                  max={10}
                  step={1}
                  value={maxDailyAlerts}
                  onChange={(e) => setMaxDailyAlerts(Number(e.target.value))}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3.5 py-2 font-mono text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  &ldquo;Later Today&rdquo; Snooze (Hours)
                </label>
                <input
                  type="number"
                  min={1}
                  max={12}
                  step={0.5}
                  value={snoozeHours}
                  onChange={(e) => setSnoozeHours(Number(e.target.value))}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3.5 py-2 font-mono text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-4 pt-1">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Coach Intensity
                </label>
                <div className="flex items-center gap-1.5">
                  {(
                    [
                      { id: 'firm', label: 'Firm', cls: 'border-sky-400/60 bg-sky-500/20 text-sky-200' },
                      { id: 'strict', label: 'Strict', cls: 'border-amber-400/60 bg-amber-500/20 text-amber-200' },
                      { id: 'brutal', label: 'Brutal', cls: 'border-rose-400/60 bg-rose-500/20 text-rose-200' },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setIntensity(opt.id)}
                      className={`rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
                        intensity === opt.id
                          ? opt.cls
                          : 'border-slate-800 bg-slate-950/70 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={pollAnonymous}
                  onChange={(e) => setPollAnonymous(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-700 bg-slate-950 text-cyan-500 focus:ring-0"
                />
                Anonymous Telegram polls
              </label>
            </div>

            <div className="flex justify-end border-t border-slate-800/80 pt-3.5">
              <button
                type="submit"
                disabled={saving || isOffline}
                className="inline-flex items-center gap-1.5 rounded-xl border border-cyan-400/50 bg-cyan-500/20 px-4 py-2 text-xs font-semibold text-cyan-100 transition hover:bg-cyan-500/30 disabled:opacity-50"
              >
                {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
                {saving ? 'Saving…' : 'Save Configuration'}
              </button>
            </div>
          </form>

          {/* 14-day heatmap summary */}
          <div className="rounded-3xl border border-slate-800/80 bg-slate-900/50 p-5">
            <ActivityHeatmap days={stats.recentDays} dailyGoalMinutes={stats.dailyGoalMinutes} />
          </div>

          {/* Laptop Auto-Trigger Setup Card */}
          <div className="rounded-3xl border border-slate-800/80 bg-slate-900/55 p-5 space-y-3.5">
            <div>
              <h3 className="text-sm font-bold text-slate-100">
                Laptop Auto-Trigger Setup (systemd user timer)
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-400">
                Whenever your laptop boots or wakes up and today&apos;s {stats.dailyGoalMinutes}-minute goal isn&apos;t met yet, the scheduler runs{' '}
                <code className="font-mono text-slate-300">coach/strict_coach.mjs</code> to invoke Codex{' '}
                <code className="font-mono text-cyan-300">{codexModel || 'gpt-6-luna'}</code> and fire your Telegram poll.
              </p>
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-slate-500">
                <span>Recommended One-Liner</span>
                <button
                  type="button"
                  onClick={() => copyText('systemd', INSTALL_CMD)}
                  className="inline-flex items-center gap-1 text-cyan-400 hover:text-cyan-300"
                >
                  {copiedKey === 'systemd' ? (
                    <>
                      <Check className="h-3 w-3" /> Copied
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" /> Copy
                    </>
                  )}
                </button>
              </div>
              <pre className="overflow-x-auto rounded-xl border border-slate-800 bg-[#05080f] px-3.5 py-2.5 font-mono text-xs text-emerald-300">
                {INSTALL_CMD}
              </pre>
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-slate-500">
                <span>Crontab Alternative</span>
                <button
                  type="button"
                  onClick={() => copyText('cron', CRON_FALLBACK)}
                  className="inline-flex items-center gap-1 text-cyan-400 hover:text-cyan-300"
                >
                  {copiedKey === 'cron' ? (
                    <>
                      <Check className="h-3 w-3" /> Copied
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" /> Copy
                    </>
                  )}
                </button>
              </div>
              <pre className="overflow-x-auto rounded-xl border border-slate-800 bg-[#05080f] px-3.5 py-2 font-mono text-[10px] text-slate-400">
                {CRON_FALLBACK}
              </pre>
            </div>
          </div>
        </div>

        {/* Right: Live actions + Realistic Telegram Phone Preview */}
        <div className="space-y-5 lg:col-span-5">
          {/* Action buttons */}
          <div className="rounded-3xl border border-slate-800/80 bg-slate-900/55 p-4 space-y-2.5">
            <h2 className="text-xs font-mono font-semibold uppercase tracking-wider text-slate-400">
              Live Coach Actions
            </h2>

            <button
              type="button"
              onClick={handleDryRun}
              disabled={runningAction !== null || isOffline}
              className="flex w-full items-center justify-center gap-2 rounded-xl border border-cyan-400/50 bg-cyan-500/15 px-4 py-2.5 text-xs font-semibold text-cyan-100 transition hover:bg-cyan-500/25 disabled:opacity-50"
            >
              {runningAction === 'dry' ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Sparkles className="h-4 w-4 text-cyan-300" />
              )}
              Preview Coach Roast &amp; Poll (Dry Run)
            </button>

            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <button
                type="button"
                onClick={handleSendLive}
                disabled={runningAction !== null || isOffline}
                className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-rose-500/45 bg-rose-500/15 px-3 py-2 text-xs font-semibold text-rose-100 transition hover:bg-rose-500/25 disabled:opacity-50"
              >
                {runningAction === 'live' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Send className="h-3.5 w-3.5" />
                )}
                Send Live Poll Now
              </button>

              <button
                type="button"
                onClick={handleSync}
                disabled={runningAction !== null || isOffline}
                className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-3 py-2 text-xs font-semibold text-emerald-100 transition hover:bg-emerald-500/25 disabled:opacity-50"
              >
                {runningAction === 'sync' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <RefreshCw className="h-3.5 w-3.5" />
                )}
                Sync Telegram Votes
              </button>
            </div>
          </div>

          {/* Realistic Telegram Phone / Chat Preview */}
          <div className="overflow-hidden rounded-[2rem] border border-slate-700/80 bg-[#0b141e] shadow-2xl shadow-black/60">
            {/* Telegram Header Bar */}
            <div className="flex items-center justify-between border-b border-slate-800/80 bg-[#17212b] px-4 py-3">
              <div className="flex items-center gap-3">
                <CoachAvatar mood={coachMood} size={38} className="shrink-0" />
                <div>
                  <div className="text-xs font-bold text-slate-100">
                    Coach Luna
                  </div>
                  <div className="text-[10px] text-sky-400">
                    bot · {activePreview?.generatedBy ?? codexModel ?? 'gpt-6-luna'}
                  </div>
                </div>
              </div>
              <span className="rounded-full bg-slate-900/70 px-2 py-0.5 font-mono text-[9px] uppercase text-slate-400">
                Preview
              </span>
            </div>

            {/* Chat Canvas */}
            <div className="space-y-3 p-4 min-h-[300px] bg-[radial-gradient(circle_at_top_right,rgba(14,165,233,0.08),transparent_55%)]">
              {activePreview ? (
                <>
                  {/* Roast message bubble */}
                  <div className="max-w-[92%] rounded-2xl rounded-tl-sm bg-[#182533] p-3.5 shadow-md space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-amber-300">
                        {activePreview.headline}
                      </span>
                      <span className="rounded bg-slate-900/80 px-1.5 py-0.5 font-mono text-[9px] text-cyan-300">
                        {activePreview.generatedBy}
                      </span>
                    </div>
                    <p className="whitespace-pre-line text-xs leading-relaxed text-slate-200">
                      {activePreview.roastMessage}
                    </p>
                  </div>

                  {/* Interactive Telegram Poll Card */}
                  <div className="max-w-[92%] rounded-2xl rounded-tl-sm bg-[#182533] p-3.5 shadow-md space-y-2.5 border border-sky-500/20">
                    <div className="flex items-center justify-between text-[10px] font-medium text-sky-400">
                      <span>{pollAnonymous ? 'Anonymous Poll' : 'Poll'}</span>
                      <span className="font-mono text-slate-500">1 tap commits today</span>
                    </div>
                    <div className="text-xs font-bold leading-snug text-slate-100">
                      {activePreview.pollQuestion}
                    </div>
                    <div className="space-y-1.5">
                      {activePreview.pollOptions.map((option, idx) => {
                        const selected = selectedVoteIdx === idx;
                        return (
                          <button
                            key={idx}
                            type="button"
                            onClick={() => setSelectedVoteIdx(idx)}
                            className={`flex w-full items-center gap-2.5 rounded-xl border px-3 py-2 text-left text-xs transition ${
                              selected
                                ? 'border-sky-400/70 bg-sky-500/20 text-sky-100'
                                : 'border-slate-700/70 bg-[#101a24] text-slate-200 hover:border-sky-500/40'
                            }`}
                          >
                            <span
                              className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-full border ${
                                selected
                                  ? 'border-sky-400 bg-sky-400 text-slate-950'
                                  : 'border-slate-600'
                              }`}
                            >
                              {selected && <Check className="h-2.5 w-2.5 stroke-[3]" />}
                            </span>
                            <span>{option}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Quick jump recommended problems from payload */}
                  {activePreview.recommendedProblemIds.length > 0 && (
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      {activePreview.recommendedProblemIds.map((pid) => {
                        const prob = problems.find((p) => p.id === pid);
                        if (!prob) return null;
                        return (
                          <button
                            key={pid}
                            type="button"
                            onClick={() => onSelectProblem(pid)}
                            className="inline-flex items-center gap-1 rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-1 text-[10px] font-medium text-emerald-200 hover:bg-emerald-500/25"
                          >
                            <span className="max-w-[160px] truncate">{prob.title}</span>
                            <ArrowRight className="h-2.5 w-2.5" />
                          </button>
                        );
                      })}
                    </div>
                  )}
                </>
              ) : (
                <div className="flex h-64 flex-col items-center justify-center text-center space-y-2">
                  <Bot className="h-8 w-8 text-slate-600" />
                  <p className="max-w-[240px] text-xs text-slate-400">
                    Click <strong className="text-cyan-300">Preview Coach Roast &amp; Poll</strong> above to see exactly what Codex{' '}
                    <code className="font-mono text-slate-300">{codexModel || 'gpt-6-luna'}</code> will send you on Telegram.
                  </p>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Dispatch History Table */}
      <section className="overflow-hidden rounded-3xl border border-slate-800/80 bg-slate-900/50">
        <div className="flex items-center justify-between border-b border-slate-800/80 px-5 py-3.5">
          <h2 className="text-sm font-bold text-slate-100">
            Coach Dispatch History ({logs.length})
          </h2>
          <span className="font-mono text-[10px] text-slate-500">
            Recent cron, manual &amp; dry-run events
          </span>
        </div>

        {logs.length === 0 ? (
          <div className="p-8 text-center text-xs text-slate-500">
            No coach events logged yet. Run a dry-run preview to test your setup!
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800/80 bg-slate-950/60 font-mono text-[10px] uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">Timestamp</th>
                  <th className="px-4 py-2.5">Trigger</th>
                  <th className="px-4 py-2.5">Model</th>
                  <th className="px-4 py-2.5">Status</th>
                  <th className="px-4 py-2.5">Poll Question</th>
                  <th className="px-4 py-2.5">Telegram Vote</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {logs.map((log) => (
                  <tr key={log.id} className="transition hover:bg-slate-900/70">
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-[11px] text-slate-400">
                      {formatTimestamp(log.sentAt)}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-[10px] uppercase text-slate-300">
                      {log.triggerType}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-[11px] text-cyan-300">
                      {log.modelUsed}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <span
                        className={`inline-flex rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold ${statusBadgeClass(
                          log.status
                        )}`}
                      >
                        {log.status}
                      </span>
                    </td>
                    <td className="max-w-[300px] px-4 py-3 text-slate-200">
                      <div className="truncate">{log.pollQuestion ?? '—'}</div>
                      {log.errorDetail && (
                        <div className="mt-0.5 truncate font-mono text-[10px] text-rose-400">
                          {log.errorDetail}
                        </div>
                      )}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      {log.userVoteOption ? (
                        <span className="inline-flex items-center gap-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                          <CheckCircle2 className="h-3 w-3" />
                          {log.userVoteOption}
                        </span>
                      ) : (
                        <span className="text-[11px] text-slate-500">Pending</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
