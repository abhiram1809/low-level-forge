import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { DatabaseSync } from 'node:sqlite';
import dotenv from 'dotenv';
import type {
  CodeRunResult,
  CoachConfig,
  CoachLogEntry,
  DailyActivity,
  ProblemDefinition,
  ProblemProgress,
  UserStats,
} from '../shared/types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const PROJECT_ROOT = path.resolve(__dirname, '..');
export const DATA_DIR = path.join(PROJECT_ROOT, 'data');
export const DB_PATH = path.join(DATA_DIR, 'forge.db');
export const ENV_PATH = path.join(PROJECT_ROOT, '.env');

fs.mkdirSync(DATA_DIR, { recursive: true });

export const db = new DatabaseSync(DB_PATH);

// Enable WAL for safe concurrent reads/writes from Express server and standalone coach script
db.exec('PRAGMA journal_mode = WAL;');
db.exec('PRAGMA busy_timeout = 5000;');

db.exec(`
  CREATE TABLE IF NOT EXISTS problem_progress (
    problem_id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'not_started',
    completed_at TEXT,
    time_spent_seconds INTEGER NOT NULL DEFAULT 0,
    last_code TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
  );

  CREATE TABLE IF NOT EXISTS daily_activity (
    date TEXT PRIMARY KEY,
    practice_seconds INTEGER NOT NULL DEFAULT 0,
    problems_completed INTEGER NOT NULL DEFAULT 0,
    committed_problem_id TEXT
  );

  CREATE TABLE IF NOT EXISTS custom_problems (
    id TEXT PRIMARY KEY,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
  );

  CREATE TABLE IF NOT EXISTS coach_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sent_at TEXT NOT NULL,
    trigger_type TEXT NOT NULL,
    model_used TEXT NOT NULL,
    status TEXT NOT NULL,
    message_text TEXT NOT NULL,
    poll_question TEXT,
    poll_options_json TEXT NOT NULL DEFAULT '[]',
    telegram_message_id TEXT,
    telegram_poll_id TEXT,
    user_vote_option TEXT,
    error_detail TEXT
  );

  CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
  );

  CREATE TABLE IF NOT EXISTS verification_cache (
    cache_key TEXT PRIMARY KEY,
    problem_id TEXT NOT NULL,
    execution_mode TEXT NOT NULL,
    model_used TEXT NOT NULL,
    code_sha256 TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
  );
`);

function readDotEnvMap(): Record<string, string> {
  if (!fs.existsSync(ENV_PATH)) {
    return {};
  }
  try {
    return dotenv.parse(fs.readFileSync(ENV_PATH, 'utf8'));
  } catch {
    return {};
  }
}

export function getLocalDateString(date: Date = new Date(), timeZone?: string): string {
  const tz = timeZone || getConfiguredTimezone();
  try {
    const formatter = new Intl.DateTimeFormat('en-CA', {
      timeZone: tz,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
    });
    return formatter.format(date);
  } catch {
    const y = date.getFullYear();
    const m = String(date.getMonth() + 1).padStart(2, '0');
    const d = String(date.getDate()).padStart(2, '0');
    return `${y}-${m}-${d}`;
  }
}

function addDaysToDateString(dateStr: string, days: number): string {
  const [y, m, d] = dateStr.split('-').map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d));
  dt.setUTCDate(dt.getUTCDate() + days);
  const yy = dt.getUTCFullYear();
  const mm = String(dt.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(dt.getUTCDate()).padStart(2, '0');
  return `${yy}-${mm}-${dd}`;
}

export function getSetting(key: string): string | undefined {
  const row = db.prepare('SELECT value FROM settings WHERE key = ?').get(key) as
    | { value: string }
    | undefined;
  return row?.value;
}

export function setSetting(key: string, value: string): void {
  db.prepare(
    `INSERT INTO settings (key, value, updated_at)
     VALUES (?, ?, datetime('now'))
     ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = datetime('now')`
  ).run(key, value);
}

export function getConfiguredTimezone(): string {
  const envMap = readDotEnvMap();
  return (
    getSetting('coach_timezone') ||
    envMap.COACH_TIMEZONE ||
    process.env.COACH_TIMEZONE ||
    Intl.DateTimeFormat().resolvedOptions().timeZone ||
    'UTC'
  );
}

export function getRawTelegramBotToken(): string {
  const envMap = readDotEnvMap();
  return envMap.TELEGRAM_BOT_TOKEN || process.env.TELEGRAM_BOT_TOKEN || '';
}

export function getCoachConfig(): CoachConfig {
  const envMap = readDotEnvMap();
  const rawToken = envMap.TELEGRAM_BOT_TOKEN || process.env.TELEGRAM_BOT_TOKEN || '';
  const chatId =
    getSetting('telegram_chat_id') ??
    envMap.TELEGRAM_CHAT_ID ??
    process.env.TELEGRAM_CHAT_ID ??
    '';
  const codexModel =
    getSetting('codex_model') ||
    envMap.CODEX_MODEL ||
    process.env.CODEX_MODEL ||
    'gpt-6-luna';
  const minDailyMinutes = Number(
    getSetting('min_daily_minutes') ||
      envMap.COACH_MIN_DAILY_MINUTES ||
      process.env.COACH_MIN_DAILY_MINUTES ||
      30
  );
  const cooldownHours = Number(
    getSetting('cooldown_hours') ||
      envMap.COACH_COOLDOWN_HOURS ||
      process.env.COACH_COOLDOWN_HOURS ||
      6
  );
  const maxDailyAlerts = Number(
    getSetting('max_daily_alerts') ||
      envMap.COACH_MAX_DAILY_ALERTS ||
      process.env.COACH_MAX_DAILY_ALERTS ||
      2
  );
  const snoozeHours = Number(
    getSetting('snooze_hours') ||
      envMap.COACH_SNOOZE_HOURS ||
      process.env.COACH_SNOOZE_HOURS ||
      4
  );
  const intensityRaw =
    getSetting('intensity') ||
    envMap.COACH_INTENSITY ||
    process.env.COACH_INTENSITY ||
    'brutal';
  const intensity: CoachConfig['intensity'] =
    intensityRaw === 'firm' || intensityRaw === 'strict' || intensityRaw === 'brutal'
      ? intensityRaw
      : 'brutal';
  const anonRaw =
    getSetting('poll_anonymous') ??
    envMap.COACH_POLL_ANONYMOUS ??
    process.env.COACH_POLL_ANONYMOUS ??
    'false';

  return {
    telegramBotTokenConfigured: rawToken.trim().length > 0,
    telegramChatId: chatId.trim(),
    codexModel: codexModel.trim() || 'gpt-6-luna',
    minDailyMinutes: Number.isFinite(minDailyMinutes) && minDailyMinutes > 0 ? minDailyMinutes : 30,
    cooldownHours: Number.isFinite(cooldownHours) && cooldownHours >= 0 ? cooldownHours : 6,
    maxDailyAlerts: Number.isFinite(maxDailyAlerts) && maxDailyAlerts >= 1 ? Math.round(maxDailyAlerts) : 2,
    snoozeHours: Number.isFinite(snoozeHours) && snoozeHours >= 1 ? snoozeHours : 4,
    intensity,
    pollAnonymous: anonRaw === 'true' || anonRaw === '1',
  };
}

function updateEnvFile(updates: Record<string, string>): void {
  const existing = fs.existsSync(ENV_PATH) ? fs.readFileSync(ENV_PATH, 'utf8') : '';
  const lines = existing ? existing.split(/\r?\n/) : [];
  const handled = new Set<string>();

  const nextLines = lines.map((line) => {
    const match = line.match(/^\s*([A-Z0-9_]+)\s*=/);
    if (!match) return line;
    const key = match[1];
    if (Object.prototype.hasOwnProperty.call(updates, key)) {
      handled.add(key);
      return `${key}=${formatEnvValue(updates[key])}`;
    }
    return line;
  });

  for (const [key, value] of Object.entries(updates)) {
    if (!handled.has(key)) {
      nextLines.push(`${key}=${formatEnvValue(value)}`);
    }
  }

  fs.writeFileSync(ENV_PATH, `${nextLines.join('\n').replace(/\n+$/, '')}\n`, 'utf8');
  for (const [key, value] of Object.entries(updates)) {
    process.env[key] = value;
  }
}

function formatEnvValue(value: string): string {
  if (/[\s#"']/.test(value)) {
    return JSON.stringify(value);
  }
  return value;
}

export interface CoachConfigPatch {
  telegramBotToken?: string;
  telegramChatId?: string;
  codexModel?: string;
  minDailyMinutes?: number;
  cooldownHours?: number;
  maxDailyAlerts?: number;
  snoozeHours?: number;
  intensity?: CoachConfig['intensity'];
  pollAnonymous?: boolean;
}

export function updateCoachConfig(patch: CoachConfigPatch): CoachConfig {
  const envUpdates: Record<string, string> = {};

  // Only overwrite bot token when explicitly provided as a non-empty string
  if (typeof patch.telegramBotToken === 'string' && patch.telegramBotToken.trim().length > 0) {
    envUpdates.TELEGRAM_BOT_TOKEN = patch.telegramBotToken.trim();
  }
  if (typeof patch.telegramChatId === 'string') {
    const cleaned = patch.telegramChatId.trim();
    setSetting('telegram_chat_id', cleaned);
    envUpdates.TELEGRAM_CHAT_ID = cleaned;
  }
  if (typeof patch.codexModel === 'string' && patch.codexModel.trim().length > 0) {
    const cleaned = patch.codexModel.trim();
    setSetting('codex_model', cleaned);
    envUpdates.CODEX_MODEL = cleaned;
  }
  if (typeof patch.minDailyMinutes === 'number' && Number.isFinite(patch.minDailyMinutes)) {
    const clamped = Math.max(5, Math.min(480, Math.round(patch.minDailyMinutes)));
    setSetting('min_daily_minutes', String(clamped));
    envUpdates.COACH_MIN_DAILY_MINUTES = String(clamped);
  }
  if (typeof patch.cooldownHours === 'number' && Number.isFinite(patch.cooldownHours)) {
    const clamped = Math.max(0, Math.min(24, Number(patch.cooldownHours)));
    setSetting('cooldown_hours', String(clamped));
    envUpdates.COACH_COOLDOWN_HOURS = String(clamped);
  }
  if (typeof patch.maxDailyAlerts === 'number' && Number.isFinite(patch.maxDailyAlerts)) {
    const clamped = Math.max(1, Math.min(10, Math.round(patch.maxDailyAlerts)));
    setSetting('max_daily_alerts', String(clamped));
    envUpdates.COACH_MAX_DAILY_ALERTS = String(clamped);
  }
  if (typeof patch.snoozeHours === 'number' && Number.isFinite(patch.snoozeHours)) {
    const clamped = Math.max(1, Math.min(12, Number(patch.snoozeHours)));
    setSetting('snooze_hours', String(clamped));
    envUpdates.COACH_SNOOZE_HOURS = String(clamped);
  }
  if (patch.intensity === 'firm' || patch.intensity === 'strict' || patch.intensity === 'brutal') {
    setSetting('intensity', patch.intensity);
    envUpdates.COACH_INTENSITY = patch.intensity;
  }
  if (typeof patch.pollAnonymous === 'boolean') {
    setSetting('poll_anonymous', String(patch.pollAnonymous));
    envUpdates.COACH_POLL_ANONYMOUS = String(patch.pollAnonymous);
  }

  if (Object.keys(envUpdates).length > 0) {
    updateEnvFile(envUpdates);
  }

  return getCoachConfig();
}

export function getAllProgress(): Record<string, ProblemProgress> {
  const rows = db.prepare('SELECT * FROM problem_progress').all() as Array<{
    problem_id: string;
    status: ProblemProgress['status'];
    completed_at: string | null;
    time_spent_seconds: number;
    last_code: string | null;
    attempts: number;
    notes: string;
  }>;

  const map: Record<string, ProblemProgress> = {};
  for (const r of rows) {
    map[r.problem_id] = {
      problemId: r.problem_id,
      status: r.status,
      completedAt: r.completed_at,
      timeSpentSeconds: r.time_spent_seconds,
      lastCode: r.last_code,
      attempts: r.attempts,
      notes: r.notes,
    };
  }
  return map;
}

export function getProgressById(problemId: string): ProblemProgress {
  const row = db
    .prepare('SELECT * FROM problem_progress WHERE problem_id = ?')
    .get(problemId) as
    | {
        problem_id: string;
        status: ProblemProgress['status'];
        completed_at: string | null;
        time_spent_seconds: number;
        last_code: string | null;
        attempts: number;
        notes: string;
      }
    | undefined;

  if (!row) {
    return {
      problemId,
      status: 'not_started',
      completedAt: null,
      timeSpentSeconds: 0,
      lastCode: null,
      attempts: 0,
      notes: '',
    };
  }

  return {
    problemId: row.problem_id,
    status: row.status,
    completedAt: row.completed_at,
    timeSpentSeconds: row.time_spent_seconds,
    lastCode: row.last_code,
    attempts: row.attempts,
    notes: row.notes,
  };
}

function ensureTodayRow(dateStr: string): void {
  db.prepare(
    `INSERT INTO daily_activity (date, practice_seconds, problems_completed)
     VALUES (?, 0, 0)
     ON CONFLICT(date) DO NOTHING`
  ).run(dateStr);
}

export function recordSessionTick(seconds: number, problemId?: string): void {
  const delta = Math.max(0, Math.min(3600, Math.round(seconds)));
  if (delta === 0) return;

  const today = getLocalDateString();
  ensureTodayRow(today);
  db.prepare(
    'UPDATE daily_activity SET practice_seconds = practice_seconds + ? WHERE date = ?'
  ).run(delta, today);

  if (problemId) {
    const existing = getProgressById(problemId);
    const nextStatus = existing.status === 'not_started' ? 'in_progress' : existing.status;
    db.prepare(
      `INSERT INTO problem_progress (problem_id, status, completed_at, time_spent_seconds, last_code, attempts, notes, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
       ON CONFLICT(problem_id) DO UPDATE SET
         status = excluded.status,
         time_spent_seconds = problem_progress.time_spent_seconds + excluded.time_spent_seconds,
         updated_at = datetime('now')`
    ).run(
      problemId,
      nextStatus,
      existing.completedAt,
      delta,
      existing.lastCode,
      existing.attempts,
      existing.notes
    );
  }
}

export function updateProblemProgress(
  problemId: string,
  patch: {
    code?: string;
    status?: ProblemProgress['status'];
    notes?: string;
    addSeconds?: number;
    incrementAttempts?: boolean;
  }
): ProblemProgress {
  const prev = getProgressById(problemId);
  const nextStatus = patch.status ?? prev.status;
  const newlyCompleted = nextStatus === 'completed' && prev.status !== 'completed';
  const nextCompletedAt =
    nextStatus === 'completed'
      ? prev.completedAt ?? new Date().toISOString()
      : null;
  const addSec =
    typeof patch.addSeconds === 'number' && Number.isFinite(patch.addSeconds)
      ? Math.max(0, Math.min(7200, Math.round(patch.addSeconds)))
      : 0;
  const nextTime = prev.timeSpentSeconds + addSec;
  const nextCode = patch.code !== undefined ? patch.code : prev.lastCode;
  const nextNotes = patch.notes !== undefined ? patch.notes : prev.notes;
  const nextAttempts = prev.attempts + (patch.incrementAttempts ? 1 : 0);

  db.prepare(
    `INSERT INTO problem_progress (problem_id, status, completed_at, time_spent_seconds, last_code, attempts, notes, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
     ON CONFLICT(problem_id) DO UPDATE SET
       status = excluded.status,
       completed_at = excluded.completed_at,
       time_spent_seconds = excluded.time_spent_seconds,
       last_code = excluded.last_code,
       attempts = excluded.attempts,
       notes = excluded.notes,
       updated_at = datetime('now')`
  ).run(problemId, nextStatus, nextCompletedAt, nextTime, nextCode, nextAttempts, nextNotes);

  const today = getLocalDateString();
  if (newlyCompleted || addSec > 0) {
    ensureTodayRow(today);
    db.prepare(
      `UPDATE daily_activity
       SET practice_seconds = practice_seconds + ?,
           problems_completed = problems_completed + ?
       WHERE date = ?`
    ).run(addSec, newlyCompleted ? 1 : 0, today);
  }

  return getProgressById(problemId);
}

export function getActiveCommitment(): { problemId: string; date: string } | null {
  const today = getLocalDateString();
  const row = db
    .prepare(
      `SELECT date, committed_problem_id
       FROM daily_activity
       WHERE committed_problem_id IS NOT NULL
         AND date >= ?
       ORDER BY date DESC
       LIMIT 1`
    )
    .get(addDaysToDateString(today, -1)) as
    | { date: string; committed_problem_id: string }
    | undefined;

  if (!row) return null;
  return { problemId: row.committed_problem_id, date: row.date };
}

export function getUserStats(): UserStats {
  const config = getCoachConfig();
  const minSeconds = config.minDailyMinutes * 60;
  const today = getLocalDateString();

  const dailyRows = db
    .prepare('SELECT date, practice_seconds, problems_completed, committed_problem_id FROM daily_activity ORDER BY date ASC')
    .all() as Array<{
    date: string;
    practice_seconds: number;
    problems_completed: number;
    committed_problem_id: string | null;
  }>;

  const dailyMap = new Map<string, DailyActivity>();
  let totalPracticeSeconds = 0;
  for (const r of dailyRows) {
    totalPracticeSeconds += r.practice_seconds;
    dailyMap.set(r.date, {
      date: r.date,
      practiceSeconds: r.practice_seconds,
      problemsCompleted: r.problems_completed,
      goalMet: r.practice_seconds >= minSeconds || r.problems_completed > 0,
      committedProblemId: r.committed_problem_id,
    });
  }

  const todayEntry = dailyMap.get(today) ?? {
    date: today,
    practiceSeconds: 0,
    problemsCompleted: 0,
    goalMet: false,
    committedProblemId: null,
  };

  // Recent 14 days (oldest -> newest)
  const recentDays: DailyActivity[] = [];
  for (let i = 13; i >= 0; i--) {
    const d = addDaysToDateString(today, -i);
    recentDays.push(
      dailyMap.get(d) ?? {
        date: d,
        practiceSeconds: 0,
        problemsCompleted: 0,
        goalMet: false,
        committedProblemId: null,
      }
    );
  }

  // Current streak: start from today if goal met, otherwise check yesterday (grace period until end of day)
  let currentStreak = 0;
  let cursor = todayEntry.goalMet ? today : addDaysToDateString(today, -1);
  while (dailyMap.get(cursor)?.goalMet) {
    currentStreak += 1;
    cursor = addDaysToDateString(cursor, -1);
  }

  // Longest streak across all recorded days
  let longestStreak = 0;
  let run = 0;
  let prevDate: string | null = null;
  for (const r of dailyRows) {
    const met = r.practice_seconds >= minSeconds || r.problems_completed > 0;
    if (!met) {
      run = 0;
      prevDate = r.date;
      continue;
    }
    if (prevDate && addDaysToDateString(prevDate, 1) === r.date) {
      run += 1;
    } else {
      run = 1;
    }
    if (run > longestStreak) longestStreak = run;
    prevDate = r.date;
  }

  const completedRow = db
    .prepare("SELECT COUNT(*) as cnt FROM problem_progress WHERE status = 'completed'")
    .get() as { cnt: number };

  return {
    todayDate: today,
    todaySeconds: todayEntry.practiceSeconds,
    todayProblemsCompleted: todayEntry.problemsCompleted,
    dailyGoalMinutes: config.minDailyMinutes,
    todayGoalMet: todayEntry.goalMet,
    currentStreak,
    longestStreak,
    totalProblemsCompleted: completedRow?.cnt ?? 0,
    totalPracticeMinutes: Math.round(totalPracticeSeconds / 60),
    recentDays,
  };
}

export function getCustomProblems(): ProblemDefinition[] {
  const rows = db
    .prepare('SELECT data_json FROM custom_problems ORDER BY created_at DESC')
    .all() as Array<{ data_json: string }>;

  const list: ProblemDefinition[] = [];
  for (const r of rows) {
    try {
      const parsed = JSON.parse(r.data_json) as ProblemDefinition;
      list.push({ ...parsed, isCustom: true });
    } catch {
      // skip malformed record
    }
  }
  return list;
}

export function saveCustomProblem(problem: ProblemDefinition): ProblemDefinition {
  const normalized: ProblemDefinition = { ...problem, isCustom: true };
  db.prepare(
    `INSERT INTO custom_problems (id, data_json, created_at)
     VALUES (?, ?, datetime('now'))
     ON CONFLICT(id) DO UPDATE SET data_json = excluded.data_json`
  ).run(normalized.id, JSON.stringify(normalized));
  return normalized;
}

export function deleteCustomProblem(id: string): boolean {
  const result = db.prepare('DELETE FROM custom_problems WHERE id = ?').run(id);
  return Number(result.changes) > 0;
}

export function getCoachLogs(limit = 30): CoachLogEntry[] {
  const rows = db
    .prepare('SELECT * FROM coach_logs ORDER BY id DESC LIMIT ?')
    .all(limit) as Array<{
    id: number;
    sent_at: string;
    trigger_type: CoachLogEntry['triggerType'];
    model_used: string;
    status: CoachLogEntry['status'];
    message_text: string;
    poll_question: string | null;
    poll_options_json: string;
    telegram_message_id: string | null;
    telegram_poll_id: string | null;
    user_vote_option: string | null;
    error_detail: string | null;
  }>;

  return rows.map((r) => {
    let pollOptions: string[] = [];
    try {
      const parsed = JSON.parse(r.poll_options_json);
      if (Array.isArray(parsed)) pollOptions = parsed.map(String);
    } catch {
      pollOptions = [];
    }
    return {
      id: r.id,
      sentAt: r.sent_at,
      triggerType: r.trigger_type,
      modelUsed: r.model_used,
      status: r.status,
      messageText: r.message_text,
      pollQuestion: r.poll_question,
      pollOptions,
      telegramMessageId: r.telegram_message_id,
      telegramPollId: r.telegram_poll_id,
      userVoteOption: r.user_vote_option,
      errorDetail: r.error_detail,
    };
  });
}

export function insertCoachLog(entry: Omit<CoachLogEntry, 'id'>): CoachLogEntry {
  const res = db
    .prepare(
      `INSERT INTO coach_logs (
        sent_at, trigger_type, model_used, status, message_text,
        poll_question, poll_options_json, telegram_message_id, telegram_poll_id,
        user_vote_option, error_detail
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    )
    .run(
      entry.sentAt,
      entry.triggerType,
      entry.modelUsed,
      entry.status,
      entry.messageText,
      entry.pollQuestion,
      JSON.stringify(entry.pollOptions ?? []),
      entry.telegramMessageId,
      entry.telegramPollId,
      entry.userVoteOption,
      entry.errorDetail
    );

  return {
    id: Number(res.lastInsertRowid),
    ...entry,
  };
}

function buildVerificationCacheKey(
  problemId: string,
  executionMode: string,
  modelUsed: string,
  codeSha256: string
): string {
  return `${problemId}::${executionMode}::${modelUsed}::${codeSha256}`;
}

export function getCachedVerification(
  problemId: string,
  executionMode: string,
  modelUsed: string,
  codeSha256: string
): CodeRunResult | null {
  const key = buildVerificationCacheKey(problemId, executionMode, modelUsed, codeSha256);
  const row = db
    .prepare('SELECT result_json FROM verification_cache WHERE cache_key = ?')
    .get(key) as { result_json: string } | undefined;
  if (!row) return null;
  try {
    return JSON.parse(row.result_json) as CodeRunResult;
  } catch {
    return null;
  }
}

export function setCachedVerification(
  problemId: string,
  executionMode: string,
  modelUsed: string,
  codeSha256: string,
  result: CodeRunResult
): void {
  const key = buildVerificationCacheKey(problemId, executionMode, modelUsed, codeSha256);
  db.prepare(
    `INSERT INTO verification_cache (
      cache_key, problem_id, execution_mode, model_used, code_sha256, result_json, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
    ON CONFLICT(cache_key) DO UPDATE SET
      result_json = excluded.result_json,
      created_at = datetime('now')`
  ).run(key, problemId, executionMode, modelUsed, codeSha256, JSON.stringify(result));
}
