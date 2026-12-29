import type {
  CodeRunResult,
  CoachConfig,
  CoachLogEntry,
  CoachPollPayload,
  DailyActivity,
  ProblemDefinition,
  ProblemProgress,
  SocraticTurnRequest,
  SocraticTurnResponse,
  UserStats,
} from '@shared/types';
import { CURRICULUM } from '@shared/curriculum';

export interface HealthResponse {
  ok: boolean;
  codexAvailable: boolean;
  gppAvailable: boolean;
  pythonAvailable: boolean;
}

export interface StateResponse {
  stats: UserStats;
  progress: Record<string, ProblemProgress>;
  activeCommitment: { problemId: string; date: string } | null;
}

export interface CoachStatusResponse {
  config: CoachConfig;
  logs: CoachLogEntry[];
  schedulerInstalled: boolean;
}

export interface CoachConfigUpdate {
  telegramBotToken?: string;
  telegramChatId?: string;
  codexModel?: string;
  minDailyMinutes?: number;
  cooldownHours?: number;
  maxDailyAlerts?: number;
  snoozeHours?: number;
  intensity?: 'firm' | 'strict' | 'brutal';
  pollAnonymous?: boolean;
}

export interface ProgressUpdatePayload {
  code?: string;
  status?: ProblemProgress['status'];
  notes?: string;
  addSeconds?: number;
}

export interface SyncTelegramResponse {
  synced: number;
  latestVote: string | null;
  committedProblemId: string | null;
}

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

const LOCAL_CUSTOM_PROBLEMS_KEY = 'llf_custom_problems_v1';
const LOCAL_PROGRESS_KEY = 'llf_progress_v1';
const LOCAL_SECONDS_KEY = 'llf_today_seconds_v1';

function getLocalDateKey(date = new Date()): string {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, '0');
  const d = String(date.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

function readStorage<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

function writeStorage<T>(key: string, value: T): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Ignore storage quota errors in fallback mode
  }
}

export function buildLocalFallbackStats(
  progress: Record<string, ProblemProgress>,
  dailyGoalMinutes = 30
): UserStats {
  const todayDate = getLocalDateKey();
  const savedSeconds = readStorage<{ date: string; seconds: number }>(LOCAL_SECONDS_KEY, {
    date: todayDate,
    seconds: 0,
  });
  const todaySeconds = savedSeconds.date === todayDate ? savedSeconds.seconds : 0;

  const completedEntries = Object.values(progress).filter((p) => p.status === 'completed');
  const todayProblemsCompleted = completedEntries.filter(
    (p) => p.completedAt && p.completedAt.startsWith(todayDate)
  ).length;
  const totalPracticeSeconds = Object.values(progress).reduce(
    (sum, p) => sum + (p.timeSpentSeconds || 0),
    0
  );

  const recentDays: DailyActivity[] = [];
  for (let i = 13; i >= 0; i--) {
    const dt = new Date();
    dt.setDate(dt.getDate() - i);
    const key = getLocalDateKey(dt);
    const isToday = key === todayDate;
    const secs = isToday ? todaySeconds : 0;
    const done = completedEntries.filter((p) => p.completedAt?.startsWith(key)).length;
    recentDays.push({
      date: key,
      practiceSeconds: secs,
      problemsCompleted: done,
      goalMet: secs >= dailyGoalMinutes * 60 || done > 0,
      committedProblemId: null,
    });
  }

  const todayGoalMet = todaySeconds >= dailyGoalMinutes * 60 || todayProblemsCompleted > 0;
  return {
    todayDate,
    todaySeconds,
    todayProblemsCompleted,
    dailyGoalMinutes,
    todayGoalMet,
    currentStreak: todayGoalMet ? 1 : 0,
    longestStreak: todayGoalMet ? 1 : 0,
    totalProblemsCompleted: completedEntries.length,
    totalPracticeMinutes: Math.round(Math.max(totalPracticeSeconds, todaySeconds) / 60),
    recentDays,
  };
}

export function getLocalFallbackProblems(): ProblemDefinition[] {
  const custom = readStorage<ProblemDefinition[]>(LOCAL_CUSTOM_PROBLEMS_KEY, []);
  return [...CURRICULUM, ...custom];
}

export function getLocalFallbackState(): StateResponse {
  const progress = readStorage<Record<string, ProblemProgress>>(LOCAL_PROGRESS_KEY, {});
  return {
    stats: buildLocalFallbackStats(progress),
    progress,
    activeCommitment: null,
  };
}

export function saveLocalProgress(
  problemId: string,
  payload: ProgressUpdatePayload
): { progress: ProblemProgress; stats: UserStats } {
  const all = readStorage<Record<string, ProblemProgress>>(LOCAL_PROGRESS_KEY, {});
  const existing: ProblemProgress = all[problemId] ?? {
    problemId,
    status: 'not_started',
    completedAt: null,
    timeSpentSeconds: 0,
    lastCode: null,
    attempts: 0,
    notes: '',
  };

  const nextStatus = payload.status ?? existing.status;
  const updated: ProblemProgress = {
    ...existing,
    status: nextStatus,
    completedAt:
      nextStatus === 'completed'
        ? existing.completedAt ?? new Date().toISOString()
        : payload.status
          ? null
          : existing.completedAt,
    lastCode: payload.code !== undefined ? payload.code : existing.lastCode,
    notes: payload.notes !== undefined ? payload.notes : existing.notes,
    timeSpentSeconds: existing.timeSpentSeconds + (payload.addSeconds ?? 0),
  };

  all[problemId] = updated;
  writeStorage(LOCAL_PROGRESS_KEY, all);
  return {
    progress: updated,
    stats: buildLocalFallbackStats(all),
  };
}

export function saveLocalTick(seconds: number): UserStats {
  const todayDate = getLocalDateKey();
  const prev = readStorage<{ date: string; seconds: number }>(LOCAL_SECONDS_KEY, {
    date: todayDate,
    seconds: 0,
  });
  const total = (prev.date === todayDate ? prev.seconds : 0) + Math.max(0, Math.round(seconds));
  writeStorage(LOCAL_SECONDS_KEY, { date: todayDate, seconds: total });
  const progress = readStorage<Record<string, ProblemProgress>>(LOCAL_PROGRESS_KEY, {});
  return buildLocalFallbackStats(progress);
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), 15000);
  try {
    const res = await fetch(url, {
      ...init,
      headers: {
        'Content-Type': 'application/json',
        ...(init?.headers ?? {}),
      },
      signal: controller.signal,
    });
    if (!res.ok) {
      let msg = `Request failed (${res.status})`;
      try {
        const body = (await res.json()) as { error?: string; message?: string };
        msg = body.error || body.message || msg;
      } catch {
        // Ignore JSON parse errors on error response
      }
      throw new ApiError(msg, res.status);
    }
    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof Error && err.name === 'AbortError') {
      throw new ApiError('Request timed out — backend API may be busy or offline.', 0);
    }
    throw new ApiError(
      err instanceof Error ? err.message : 'Unable to reach backend API.',
      0
    );
  } finally {
    window.clearTimeout(timeoutId);
  }
}

export const api = {
  async health(): Promise<HealthResponse> {
    return fetchJson<HealthResponse>('/api/health');
  },

  async getProblems(): Promise<{ problems: ProblemDefinition[] }> {
    return fetchJson<{ problems: ProblemDefinition[] }>('/api/problems');
  },

  async createCustomProblem(
    payload: Omit<ProblemDefinition, 'isCustom'>
  ): Promise<{ problem: ProblemDefinition }> {
    return fetchJson<{ problem: ProblemDefinition }>('/api/problems/custom', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  async deleteCustomProblem(id: string): Promise<{ ok: true }> {
    return fetchJson<{ ok: true }>(`/api/problems/custom/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
  },

  async getState(): Promise<StateResponse> {
    return fetchJson<StateResponse>('/api/state');
  },

  async tickSession(seconds: number, problemId?: string): Promise<{ stats: UserStats }> {
    return fetchJson<{ stats: UserStats }>('/api/session/tick', {
      method: 'POST',
      body: JSON.stringify({ seconds, problemId }),
    });
  },

  async updateProgress(
    problemId: string,
    payload: ProgressUpdatePayload
  ): Promise<{ progress: ProblemProgress; stats: UserStats }> {
    return fetchJson<{ progress: ProblemProgress; stats: UserStats }>(
      `/api/progress/${encodeURIComponent(problemId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      }
    );
  },

  async runProblem(problemId: string, code: string): Promise<CodeRunResult> {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 45_000);
    try {
      const res = await fetch(`/api/problem/${encodeURIComponent(problemId)}/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code }),
        signal: controller.signal,
      });
      if (!res.ok) {
        const text = await res.text().catch(() => res.statusText);
        throw new ApiError(text || `HTTP ${res.status}`, res.status);
      }
      return (await res.json()) as CodeRunResult;
    } finally {
      window.clearTimeout(timer);
    }
  },

  async submitProblem(
    problemId: string,
    code: string,
    forceComplete = false
  ): Promise<{ progress: ProblemProgress; stats: UserStats; runResult: CodeRunResult }> {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 45_000);
    try {
      const res = await fetch(`/api/problem/${encodeURIComponent(problemId)}/submit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code, forceComplete }),
        signal: controller.signal,
      });
      if (!res.ok) {
        const text = await res.text().catch(() => res.statusText);
        throw new ApiError(text || `HTTP ${res.status}`, res.status);
      }
      return (await res.json()) as {
        progress: ProblemProgress;
        stats: UserStats;
        runResult: CodeRunResult;
      };
    } finally {
      window.clearTimeout(timer);
    }
  },

  async socraticTurn(
    problemId: string,
    payload: SocraticTurnRequest
  ): Promise<SocraticTurnResponse> {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 45_000);
    try {
      const res = await fetch(`/api/problem/${encodeURIComponent(problemId)}/socratic`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      if (!res.ok) {
        const text = await res.text().catch(() => res.statusText);
        throw new ApiError(text || `HTTP ${res.status}`, res.status);
      }
      return (await res.json()) as SocraticTurnResponse;
    } finally {
      window.clearTimeout(timer);
    }
  },

  async getCoachStatus(): Promise<CoachStatusResponse> {
    return fetchJson<CoachStatusResponse>('/api/coach/status');
  },

  async updateCoachConfig(payload: CoachConfigUpdate): Promise<{ config: CoachConfig }> {
    return fetchJson<{ config: CoachConfig }>('/api/coach/config', {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
  },

  async triggerCoach(options: {
    dryRun?: boolean;
    force?: boolean;
  }): Promise<{ result: CoachPollPayload; log: CoachLogEntry }> {
    return fetchJson<{ result: CoachPollPayload; log: CoachLogEntry }>('/api/coach/trigger', {
      method: 'POST',
      body: JSON.stringify(options),
    });
  },

  async syncTelegram(): Promise<SyncTelegramResponse> {
    return fetchJson<SyncTelegramResponse>('/api/coach/sync-telegram', {
      method: 'POST',
    });
  },
};

export function runLocalFallbackStaticCheck(
  problem: ProblemDefinition,
  code: string
): CodeRunResult {
  const start = performance.now();
  const checks = problem.testCases.map((tc) => {
    const missingRequired: string[] = [];
    for (const pattern of tc.requiredPatterns ?? []) {
      try {
        if (!new RegExp(pattern, 'm').test(code)) {
          missingRequired.push(pattern);
        }
      } catch {
        // Ignore invalid regex
      }
    }
    const hitForbidden: string[] = [];
    for (const pattern of tc.forbiddenPatterns ?? []) {
      try {
        if (new RegExp(pattern, 'm').test(code)) {
          hitForbidden.push(pattern);
        }
      } catch {
        // Ignore invalid regex
      }
    }
    const passed = missingRequired.length === 0 && hitForbidden.length === 0;
    let detail = tc.description;
    if (!passed) {
      const parts: string[] = [];
      if (missingRequired.length > 0) parts.push(`Missing pattern: ${missingRequired.join(', ')}`);
      if (hitForbidden.length > 0) parts.push(`Remove placeholder: ${hitForbidden.join(', ')}`);
      detail = parts.join(' · ');
    }
    return { name: tc.name, passed, detail };
  });

  if (checks.length === 0) {
    const hasCode = code.trim().length > 20;
    checks.push({
      name: 'Non-empty implementation',
      passed: hasCode,
      detail: hasCode
        ? 'Code present. Start the backend server for full compiler/Python verification.'
        : 'Add more implementation code before running checks.',
    });
  }

  const passed = checks.every((c) => c.passed);
  const executionMode: CodeRunResult['executionMode'] =
    problem.language === 'cuda'
      ? 'cuda-static-analyzer'
      : problem.language === 'cpp'
        ? 'cpp-gpp-local'
        : problem.track === 'triton'
          ? 'triton-static-analyzer'
          : 'python-local';

  return {
    passed,
    executionMode,
    stdout: passed
      ? 'Offline fallback static checks passed. Start the backend server (`npm run dev:server`) for live Python/C++20 execution.'
      : 'Offline fallback static checks reported missing or placeholder patterns.',
    stderr: '',
    durationMs: Math.max(1, Math.round(performance.now() - start)),
    checks,
  };
}
