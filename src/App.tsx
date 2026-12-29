import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bot,
  Box,
  CheckCircle2,
  Code2,
  Cpu,
  GitBranch,
  RefreshCw,
  X,
  XCircle,
} from 'lucide-react';
import type {
  CodeRunResult,
  CoachConfig,
  CoachLogEntry,
  CoachPollPayload,
  ProblemDefinition,
  ProblemProgress,
  UserStats,
} from '@shared/types';
import { getRecommendedNextProblems } from '@shared/curriculum';
import {
  api,
  type CoachConfigUpdate,
  type HealthResponse,
  getLocalFallbackProblems,
  getLocalFallbackState,
  runLocalFallbackStaticCheck,
  saveLocalProgress,
  saveLocalTick,
} from '@/lib/api';
import { DailyTimerWidget } from '@/components/DailyTimerWidget';
import { SkillTreeView } from '@/components/SkillTreeView';
import { ProblemWorkspace } from '@/components/ProblemWorkspace';
import { Lab3DExplorer } from '@/components/Lab3DExplorer';
import { CoachPanel } from '@/components/CoachPanel';
import { CustomProblemModal } from '@/components/CustomProblemModal';
import { CoachAvatar } from '@/components/CoachAvatar';
import { ForgeLogo } from '@/components/ForgeLogo';

type NavTab = 'dag' | 'workbench' | 'lab3d' | 'coach';

interface ToastMessage {
  id: number;
  tone: 'success' | 'error' | 'info';
  text: string;
}

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('dag');
  const [problems, setProblems] = useState<ProblemDefinition[]>(() =>
    getLocalFallbackProblems()
  );
  const [stats, setStats] = useState<UserStats>(() => getLocalFallbackState().stats);
  const [progress, setProgress] = useState<Record<string, ProblemProgress>>(
    () => getLocalFallbackState().progress
  );
  const [activeCommitment, setActiveCommitment] = useState<{
    problemId: string;
    date: string;
  } | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [coachConfig, setCoachConfig] = useState<CoachConfig | null>(null);
  const [coachLogs, setCoachLogs] = useState<CoachLogEntry[]>([]);
  const [schedulerInstalled, setSchedulerInstalled] = useState(false);

  const [activeProblemId, setActiveProblemId] = useState<string | null>(null);
  const [isOffline, setIsOffline] = useState(false);
  const [customModalOpen, setCustomModalOpen] = useState(false);
  const [loadingInitial, setLoadingInitial] = useState(true);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const toastIdRef = useRef(0);

  const pushToast = useCallback((tone: ToastMessage['tone'], text: string) => {
    const id = ++toastIdRef.current;
    setToasts((prev) => [...prev.slice(-3), { id, tone, text }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4200);
  }, []);

  const hydrateAll = useCallback(async (showOfflineToast = false) => {
    try {
      const [healthRes, problemsRes, stateRes] = await Promise.all([
        api.health(),
        api.getProblems(),
        api.getState(),
      ]);

      setHealth(healthRes);
      setProblems(problemsRes.problems);
      setStats(stateRes.stats);
      setProgress(stateRes.progress);
      setActiveCommitment(stateRes.activeCommitment);
      setIsOffline(false);

      // Load coach status independently so a coach route failure won't mark core offline
      try {
        const coachRes = await api.getCoachStatus();
        setCoachConfig(coachRes.config);
        setCoachLogs(coachRes.logs);
        setSchedulerInstalled(coachRes.schedulerInstalled);
      } catch {
        // Keep previous coach state if endpoint unavailable
      }
    } catch {
      setIsOffline(true);
      if (showOfflineToast) {
        pushToast('info', 'Backend API offline — running in local browser fallback mode.');
      }
    } finally {
      setLoadingInitial(false);
    }
  }, [pushToast]);

  useEffect(() => {
    void hydrateAll(false);
  }, [hydrateAll]);

  const completedIds = useMemo(() => {
    const set = new Set<string>();
    for (const [id, entry] of Object.entries(progress)) {
      if (entry.status === 'completed') set.add(id);
    }
    return set;
  }, [progress]);

  const activeProblem = useMemo(() => {
    if (activeProblemId) {
      const match = problems.find((p) => p.id === activeProblemId);
      if (match) return match;
    }
    if (activeCommitment) {
      const committed = problems.find((p) => p.id === activeCommitment.problemId);
      if (committed) return committed;
    }
    return getRecommendedNextProblems(completedIds, problems, 1)[0] ?? problems[0] ?? null;
  }, [activeProblemId, activeCommitment, problems, completedIds]);

  const handleSelectProblem = useCallback((problemId: string) => {
    setActiveProblemId(problemId);
    setActiveTab('workbench');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  const handleFlushTick = useCallback(
    async (seconds: number, problemId?: string) => {
      if (seconds <= 0) return;
      if (isOffline) {
        setStats(saveLocalTick(seconds));
        return;
      }
      try {
        const res = await api.tickSession(seconds, problemId);
        setStats(res.stats);
      } catch {
        setIsOffline(true);
        setStats(saveLocalTick(seconds));
      }
    },
    [isOffline]
  );

  const handleSaveProgress = useCallback(
    async (
      problemId: string,
      payload: { code?: string; status?: ProblemProgress['status']; notes?: string }
    ) => {
      const prevStatus = progress[problemId]?.status;
      if (isOffline) {
        const local = saveLocalProgress(problemId, payload);
        setProgress((prev) => ({ ...prev, [problemId]: local.progress }));
        setStats(local.stats);
        if (payload.status === 'completed' && prevStatus !== 'completed') {
          pushToast('success', 'Problem marked completed (saved locally).');
        }
        return;
      }

      try {
        const res = await api.updateProgress(problemId, payload);
        setProgress((prev) => ({ ...prev, [problemId]: res.progress }));
        setStats(res.stats);
        if (payload.status === 'completed' && prevStatus !== 'completed') {
          const title = problems.find((p) => p.id === problemId)?.title ?? 'Problem';
          pushToast('success', `Locked in: ${title} completed!`);
        }
      } catch (err) {
        setIsOffline(true);
        const local = saveLocalProgress(problemId, payload);
        setProgress((prev) => ({ ...prev, [problemId]: local.progress }));
        setStats(local.stats);
        pushToast(
          'error',
          err instanceof Error ? `${err.message} — saved locally.` : 'Saved locally (offline).'
        );
      }
    },
    [isOffline, problems, progress, pushToast]
  );

  const handleRunCode = useCallback(
    async (problemId: string, code: string): Promise<CodeRunResult> => {
      const prob = problems.find((p) => p.id === problemId);
      if (isOffline && prob) {
        const res = runLocalFallbackStaticCheck(prob, code);
        pushToast(
          res.passed ? 'success' : 'info',
          res.passed ? 'Static fallback checks passed!' : 'Some static checks need attention.'
        );
        return res;
      }

      try {
        const res = await api.runProblem(problemId, code);
        if (res.passed) {
          pushToast('success', `Verification passed in ${res.durationMs}ms!`);
        } else {
          pushToast('info', 'Verification finished — review checks or submit directly.');
        }
        return res;
      } catch (err) {
        if (prob) {
          setIsOffline(true);
          const fallback = runLocalFallbackStaticCheck(prob, code);
          pushToast('info', 'Backend unreachable — ran local static fallback checks.');
          return fallback;
        }
        throw err;
      }
    },
    [isOffline, problems, pushToast]
  );

  const handleSubmitCode = useCallback(
    async (
      problemId: string,
      code: string,
      forceComplete = false
    ): Promise<CodeRunResult> => {
      const prob = problems.find((p) => p.id === problemId);
      const title = prob?.title ?? 'Problem';
      if (isOffline) {
        const local = saveLocalProgress(problemId, { code, status: 'completed' });
        setProgress((prev) => ({ ...prev, [problemId]: local.progress }));
        setStats(local.stats);
        pushToast('success', `Submitted "${title}" (saved locally).`);
        return {
          passed: true,
          executionMode:
            prob?.language === 'cuda' ? 'cuda-semantic-verifier' : 'python-local',
          stdout: 'Submitted offline and marked completed.',
          stderr: '',
          durationMs: 1,
          checks: [{ name: 'Submitted', passed: true, detail: 'Saved locally.' }],
        };
      }

      const res = await api.submitProblem(problemId, code, forceComplete);
      setProgress((prev) => ({ ...prev, [problemId]: res.progress }));
      setStats(res.stats);
      if (res.progress.status === 'completed') {
        pushToast('success', `Submitted & locked in: ${title} completed!`);
      } else {
        pushToast('info', 'Submission checked — see feedback below (or Submit Anyway).');
      }
      return res.runResult;
    },
    [isOffline, problems, pushToast]
  );

  const handleCreateCustomProblem = useCallback(
    async (payload: Omit<ProblemDefinition, 'isCustom'>) => {
      if (isOffline) {
        const created: ProblemDefinition = { ...payload, isCustom: true };
        setProblems((prev) => {
          const next = [...prev, created];
          try {
            localStorage.setItem(
              'llf_custom_problems_v1',
              JSON.stringify(next.filter((p) => p.isCustom))
            );
          } catch {
            // ignore
          }
          return next;
        });
        pushToast('success', `Created "${created.title}" locally.`);
        return;
      }

      const res = await api.createCustomProblem(payload);
      setProblems((prev) => [...prev, res.problem]);
      pushToast('success', `Added "${res.problem.title}" to your DAG.`);
    },
    [isOffline, pushToast]
  );

  const handleDeleteCustomProblem = useCallback(
    async (id: string) => {
      if (!isOffline) {
        await api.deleteCustomProblem(id);
      }
      setProblems((prev) => {
        const next = prev.filter((p) => p.id !== id);
        if (isOffline) {
          try {
            localStorage.setItem(
              'llf_custom_problems_v1',
              JSON.stringify(next.filter((p) => p.isCustom))
            );
          } catch {
            // ignore
          }
        }
        return next;
      });
      if (activeProblemId === id) setActiveProblemId(null);
      pushToast('info', 'Custom problem removed.');
    },
    [activeProblemId, isOffline, pushToast]
  );

  const handleRefreshCoach = useCallback(async () => {
    try {
      const coachRes = await api.getCoachStatus();
      setCoachConfig(coachRes.config);
      setCoachLogs(coachRes.logs);
      setSchedulerInstalled(coachRes.schedulerInstalled);
      pushToast('info', 'Coach status refreshed.');
    } catch (err) {
      pushToast('error', err instanceof Error ? err.message : 'Failed to refresh coach status.');
    }
  }, [pushToast]);

  const handleSaveCoachConfig = useCallback(
    async (payload: CoachConfigUpdate) => {
      try {
        const res = await api.updateCoachConfig(payload);
        setCoachConfig(res.config);
        setStats((prev) => ({
          ...prev,
          dailyGoalMinutes: res.config.minDailyMinutes || prev.dailyGoalMinutes,
        }));
        pushToast('success', 'Strict Coach configuration saved.');
      } catch (err) {
        pushToast('error', err instanceof Error ? err.message : 'Failed to save coach config.');
        throw err;
      }
    },
    [pushToast]
  );

  const handleTriggerCoach = useCallback(
    async (options: {
      dryRun?: boolean;
      force?: boolean;
    }): Promise<{ result: CoachPollPayload; log: CoachLogEntry }> => {
      try {
        const res = await api.triggerCoach(options);
        setCoachLogs((prev) => [res.log, ...prev]);
        pushToast(
          options.dryRun ? 'info' : 'success',
          options.dryRun
            ? `Dry-run preview generated (${res.result.generatedBy}).`
            : 'Live Telegram roast & poll dispatched!'
        );
        return res;
      } catch (err) {
        pushToast('error', err instanceof Error ? err.message : 'Coach trigger failed.');
        throw err;
      }
    },
    [pushToast]
  );

  const handleSyncTelegram = useCallback(async () => {
    try {
      const res = await api.syncTelegram();
      if (res.committedProblemId) {
        setActiveCommitment({
          problemId: res.committedProblemId,
          date: stats.todayDate,
        });
      }
      await handleRefreshCoach();
      pushToast(
        'success',
        res.latestVote
          ? `Synced ${res.synced} update(s). Latest vote: "${res.latestVote}"`
          : `Synced ${res.synced} Telegram update(s).`
      );
      return res;
    } catch (err) {
      pushToast('error', err instanceof Error ? err.message : 'Telegram sync failed.');
      throw err;
    }
  }, [handleRefreshCoach, pushToast, stats.todayDate]);

  const navItems: Array<{
    id: NavTab;
    label: string;
    shortLabel: string;
    icon: typeof GitBranch;
    badge?: string;
  }> = [
    { id: 'dag', label: 'Curriculum DAG', shortLabel: 'DAG', icon: GitBranch },
    { id: 'workbench', label: 'Workbench', shortLabel: 'Code', icon: Code2 },
    { id: 'lab3d', label: '3D Lab', shortLabel: '3D', icon: Box },
    {
      id: 'coach',
      label: 'Strict Coach HQ',
      shortLabel: 'Coach',
      icon: Bot,
      badge: stats.todayGoalMet ? undefined : '!',
    },
  ];

  return (
    <div className="min-h-screen bg-[#07090f] text-slate-100 flex flex-col">
      {/* Sticky Top Navigation Bar */}
      <header className="sticky top-0 z-40 h-[61px] border-b border-slate-800/85 bg-[#07090f]/90 backdrop-blur-xl">
        <div className="mx-auto flex h-full max-w-[1600px] items-center justify-between gap-3 px-4">
          {/* Brand */}
          <button
            type="button"
            onClick={() => setActiveTab('dag')}
            className="flex shrink-0 items-center gap-2.5 text-left group"
          >
            <div className="relative flex h-9 w-9 items-center justify-center rounded-xl transition-transform duration-200 group-hover:scale-105 drop-shadow-[0_0_14px_rgba(16,185,129,0.28)]">
              <ForgeLogo size={36} />
            </div>
            <div className="hidden sm:block leading-tight">
              <div className="flex items-center gap-1.5">
                <span className="text-sm font-extrabold tracking-tight text-slate-50">
                  Low-Level Forge
                </span>
                <span
                  title={isOffline ? 'Backend offline (local fallback)' : 'Backend API connected'}
                  className={`h-1.5 w-1.5 rounded-full ${
                    loadingInitial
                      ? 'bg-amber-400 animate-pulse'
                      : isOffline
                        ? 'bg-rose-400'
                        : 'bg-emerald-400 shadow-[0_0_8px_rgba(16,185,129,0.8)]'
                  }`}
                />
              </div>
              <div className="font-mono text-[10px] text-slate-500">
                CUDA · Triton · PyTorch · Quant · HFT
              </div>
            </div>
          </button>

          {/* Center Nav Tabs */}
          <nav className="flex items-center gap-1 rounded-xl border border-slate-800/90 bg-slate-900/65 p-1">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`relative inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition sm:px-3 ${
                    active
                      ? 'bg-slate-800 text-slate-50 shadow-sm ring-1 ring-slate-700/80'
                      : 'text-slate-400 hover:bg-slate-800/50 hover:text-slate-200'
                  }`}
                >
                  {item.id === 'coach' ? (
                    <CoachAvatar
                      mood={stats.todayGoalMet ? 'calm' : 'brutal'}
                      size={18}
                      className="shrink-0"
                    />
                  ) : (
                    <Icon
                      className={`h-3.5 w-3.5 ${
                        active
                          ? item.id === 'lab3d'
                            ? 'text-cyan-400'
                            : 'text-emerald-400'
                          : ''
                      }`}
                    />
                  )}
                  <span className="hidden md:inline">{item.label}</span>
                  <span className="md:hidden">{item.shortLabel}</span>
                  {item.badge && (
                    <span className="inline-flex h-4 w-4 items-center justify-center rounded-full bg-rose-500/25 font-mono text-[9px] font-bold text-rose-300 ring-1 ring-rose-500/40">
                      {item.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          {/* Right Daily Discipline Timer Ring */}
          <div className="shrink-0">
            <DailyTimerWidget
              stats={stats}
              activeProblemId={activeTab === 'workbench' ? activeProblem?.id : undefined}
              onFlushTick={handleFlushTick}
            />
          </div>
        </div>
      </header>

      {/* Offline fallback banner */}
      {isOffline && (
        <div className="border-b border-amber-500/30 bg-amber-950/35 px-4 py-2 text-xs text-amber-200">
          <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" />
              <span>
                Backend API unreachable — displaying built-in curriculum with local browser persistence. Static checks remain active.
              </span>
            </div>
            <button
              type="button"
              onClick={() => void hydrateAll(true)}
              className="inline-flex items-center gap-1 rounded-lg border border-amber-400/40 bg-amber-500/15 px-2.5 py-1 text-[11px] font-semibold text-amber-100 hover:bg-amber-500/25"
            >
              <RefreshCw className="h-3 w-3" />
              Retry Sync
            </button>
          </div>
        </div>
      )}

      {/* Main Content */}
      <main className="flex-1">
        {activeTab === 'dag' && (
          <SkillTreeView
            problems={problems}
            progress={progress}
            stats={stats}
            activeCommitment={activeCommitment}
            onSelectProblem={handleSelectProblem}
            onOpenCustomModal={() => setCustomModalOpen(true)}
            onDeleteCustomProblem={handleDeleteCustomProblem}
          />
        )}

        {activeTab === 'workbench' && activeProblem && (
          <ProblemWorkspace
            problem={activeProblem}
            allProblems={problems}
            progress={progress}
            isOffline={isOffline}
            onBack={() => setActiveTab('dag')}
            onSelectProblem={handleSelectProblem}
            onSaveProgress={handleSaveProgress}
            onRunCode={handleRunCode}
            onSubmitCode={handleSubmitCode}
          />
        )}

        {activeTab === 'lab3d' && (
          <Lab3DExplorer
            problems={problems}
            progress={progress}
            onSelectProblem={handleSelectProblem}
          />
        )}

        {activeTab === 'coach' && (
          <CoachPanel
            stats={stats}
            health={health}
            config={coachConfig}
            logs={coachLogs}
            schedulerInstalled={schedulerInstalled}
            problems={problems}
            isOffline={isOffline}
            onRefresh={handleRefreshCoach}
            onSaveConfig={handleSaveCoachConfig}
            onTriggerCoach={handleTriggerCoach}
            onSyncTelegram={handleSyncTelegram}
            onSelectProblem={handleSelectProblem}
          />
        )}
      </main>

      {/* Custom Problem Modal */}
      <CustomProblemModal
        open={customModalOpen}
        existingProblems={problems}
        onClose={() => setCustomModalOpen(false)}
        onCreate={handleCreateCustomProblem}
      />

      {/* Toast Stack */}
      {toasts.length > 0 && (
        <div className="pointer-events-none fixed bottom-4 right-4 z-50 flex flex-col gap-2 w-80 max-w-[calc(100vw-2rem)]">
          {toasts.map((toast) => (
            <div
              key={toast.id}
              className={`pointer-events-auto flex items-start justify-between gap-2.5 rounded-xl border px-3.5 py-2.5 text-xs shadow-2xl backdrop-blur-xl transition-all ${
                toast.tone === 'success'
                  ? 'border-emerald-500/45 bg-emerald-950/90 text-emerald-100'
                  : toast.tone === 'error'
                    ? 'border-rose-500/45 bg-rose-950/90 text-rose-100'
                    : 'border-cyan-500/40 bg-slate-900/95 text-slate-100'
              }`}
            >
              <div className="flex items-start gap-2 min-w-0">
                {toast.tone === 'success' ? (
                  <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                ) : toast.tone === 'error' ? (
                  <XCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
                ) : (
                  <Cpu className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cyan-400" />
                )}
                <span className="leading-snug">{toast.text}</span>
              </div>
              <button
                type="button"
                onClick={() => setToasts((prev) => prev.filter((t) => t.id !== toast.id))}
                className="shrink-0 text-slate-400 hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default App;
