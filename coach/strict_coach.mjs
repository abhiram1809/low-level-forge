#!/usr/bin/env node
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');
const DATA_DIR = path.join(PROJECT_ROOT, 'data');
const DB_PATH = path.join(DATA_DIR, 'forge.db');
const ENV_PATH = path.join(PROJECT_ROOT, '.env');
const SCHEMA_PATH = path.join(__dirname, 'poll-schema.json');

fs.mkdirSync(DATA_DIR, { recursive: true });

function loadConfig() {
  const fileEnv = fs.existsSync(ENV_PATH) ? dotenv.parse(fs.readFileSync(ENV_PATH, 'utf8')) : {};
  const merged = { ...fileEnv, ...process.env };
  // Prefer fresh .env values for keys that UI may update while server is running
  const pick = (key, fallback = '') => {
    const fromFile = fileEnv[key];
    if (typeof fromFile === 'string' && fromFile.length > 0) return fromFile.trim();
    const fromProc = merged[key];
    if (typeof fromProc === 'string' && fromProc.length > 0) return fromProc.trim();
    return fallback;
  };

  return {
    telegramBotToken: pick('TELEGRAM_BOT_TOKEN', ''),
    telegramChatId: pick('TELEGRAM_CHAT_ID', ''),
    codexBin: pick('CODEX_BIN', 'codex'),
    codexModel: pick('CODEX_MODEL', 'gpt-6-luna'),
    minDailyMinutes: Number(pick('COACH_MIN_DAILY_MINUTES', '30')) || 30,
    maxDailyAlerts: Number(pick('COACH_MAX_DAILY_ALERTS', '2')) || 2,
    cooldownHours: Number(pick('COACH_COOLDOWN_HOURS', '6')),
    snoozeHours: Number(pick('COACH_SNOOZE_HOURS', '4')) || 4,
    intensity: pick('COACH_INTENSITY', 'brutal'),
    timeZone: pick('COACH_TIMEZONE', Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'),
    pollAnonymous: ['true', '1'].includes(pick('COACH_POLL_ANONYMOUS', 'false').toLowerCase()),
  };
}

function openDb() {
  const db = new DatabaseSync(DB_PATH);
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
  `);
  return db;
}

function getEffectiveConfig(db) {
  const cfg = loadConfig();
  const rows = db.prepare('SELECT key, value FROM settings').all();
  const map = Object.fromEntries(rows.map((r) => [r.key, r.value]));
  if (map.telegram_chat_id !== undefined && map.telegram_chat_id !== '') {
    cfg.telegramChatId = map.telegram_chat_id;
  }
  if (map.codex_model) cfg.codexModel = map.codex_model;
  if (map.min_daily_minutes) cfg.minDailyMinutes = Number(map.min_daily_minutes) || cfg.minDailyMinutes;
  if (map.max_daily_alerts) {
    const n = Number(map.max_daily_alerts);
    if (Number.isFinite(n) && n >= 1) cfg.maxDailyAlerts = Math.min(10, Math.round(n));
  }
  if (map.cooldown_hours !== undefined && map.cooldown_hours !== '') {
    const n = Number(map.cooldown_hours);
    if (Number.isFinite(n) && n >= 0) cfg.cooldownHours = n;
  }
  if (map.snooze_hours !== undefined && map.snooze_hours !== '') {
    const n = Number(map.snooze_hours);
    if (Number.isFinite(n) && n >= 1) cfg.snoozeHours = Math.min(12, n);
  }
  if (map.intensity && ['firm', 'strict', 'brutal'].includes(map.intensity)) {
    cfg.intensity = map.intensity;
  }
  if (map.poll_anonymous !== undefined) {
    cfg.pollAnonymous = map.poll_anonymous === 'true' || map.poll_anonymous === '1';
  }
  if (!Number.isFinite(cfg.cooldownHours) || cfg.cooldownHours < 0) cfg.cooldownHours = 6;
  if (!Number.isFinite(cfg.maxDailyAlerts) || cfg.maxDailyAlerts < 1) cfg.maxDailyAlerts = 2;
  if (!Number.isFinite(cfg.snoozeHours) || cfg.snoozeHours < 1) cfg.snoozeHours = 4;
  return cfg;
}

function getDbSetting(db, key) {
  const row = db.prepare('SELECT value FROM settings WHERE key = ?').get(key);
  return row ? row.value : null;
}

function setDbSetting(db, key, value) {
  db.prepare(
    `INSERT INTO settings (key, value, updated_at)
     VALUES (?, ?, datetime('now'))
     ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = datetime('now')`
  ).run(key, String(value));
}

function formatLocalTime(date, timeZone) {
  try {
    return new Intl.DateTimeFormat('en-US', {
      timeZone,
      hour: '2-digit',
      minute: '2-digit',
      hour12: true,
    }).format(date);
  } catch {
    return date.toTimeString().slice(0, 5);
  }
}

function getLocalMinutesSinceMidnight(date, timeZone) {
  try {
    const parts = new Intl.DateTimeFormat('en-US', {
      timeZone,
      hour: '2-digit',
      minute: '2-digit',
      hourCycle: 'h23',
    }).formatToParts(date);
    const h = Number(parts.find((p) => p.type === 'hour')?.value ?? '0');
    const m = Number(parts.find((p) => p.type === 'minute')?.value ?? '0');
    return h * 60 + m;
  } catch {
    return date.getHours() * 60 + date.getMinutes();
  }
}

function resolveCurrentSlot(date, timeZone) {
  const mins = getLocalMinutesSinceMidnight(date, timeZone);
  if (mins < 12 * 60) return 'before_noon';      // < 12:00 PM
  if (mins < 21 * 60) return 'noon';             // 12:00 PM - 8:59 PM (Alert 1/2)
  if (mins < 22 * 60 + 30) return 'evening';     // 9:00 PM - 10:29 PM (Alert 2/2)
  return 'escalation';                           // 10:30 PM - 11:59 PM (Fury Escalation if 0 submissions)
}

function computeSnoozeUntilEvening(hours, timeZone) {
  // When user clicks "Later today" on the 12 PM alert, defer until 9:00 PM today (or requested hours if custom /later Xh, capped at 9:00 PM today)
  const now = new Date();
  const today = getLocalDateString(now, timeZone);
  const nowMins = getLocalMinutesSinceMidnight(now, timeZone);
  const eveningTargetMins = 21 * 60; // 9:00 PM

  if (hours == null) {
    const deltaMins = Math.max(30, eveningTargetMins - nowMins);
    return new Date(now.getTime() + deltaMins * 60 * 1000);
  }

  const requestedMs = now.getTime() + Math.max(0.5, Math.min(9, hours)) * 60 * 60 * 1000;
  let candidate = new Date(requestedMs);
  if (
    getLocalDateString(candidate, timeZone) !== today ||
    getLocalMinutesSinceMidnight(candidate, timeZone) > eveningTargetMins
  ) {
    const deltaMins = Math.max(30, eveningTargetMins - nowMins);
    candidate = new Date(now.getTime() + deltaMins * 60 * 1000);
  }
  return candidate;
}

function isLaterTodayOption(text) {
  return /\b(later today|do it later|remind me|snooze|postpone)\b/i.test(String(text || ''));
}

function getLocalDateString(date = new Date(), timeZone = 'UTC') {
  try {
    return new Intl.DateTimeFormat('en-CA', {
      timeZone,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
    }).format(date);
  } catch {
    const y = date.getFullYear();
    const m = String(date.getMonth() + 1).padStart(2, '0');
    const d = String(date.getDate()).padStart(2, '0');
    return `${y}-${m}-${d}`;
  }
}

function addDays(dateStr, delta) {
  const [y, m, d] = dateStr.split('-').map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d));
  dt.setUTCDate(dt.getUTCDate() + delta);
  return `${dt.getUTCFullYear()}-${String(dt.getUTCMonth() + 1).padStart(2, '0')}-${String(
    dt.getUTCDate()
  ).padStart(2, '0')}`;
}

async function loadCurriculumHelpers() {
  const mod = await import('../shared/curriculum.ts');
  return {
    CURRICULUM: mod.CURRICULUM,
    TRACK_META: mod.TRACK_META,
    getRecommendedNextProblems: mod.getRecommendedNextProblems,
  };
}

function buildSnapshot(db, cfg, curriculum, getRecommendedNextProblems) {
  const today = getLocalDateString(new Date(), cfg.timeZone);
  const minSeconds = cfg.minDailyMinutes * 60;

  const dailyRows = db
    .prepare('SELECT date, practice_seconds, problems_completed FROM daily_activity ORDER BY date ASC')
    .all();
  const dailyMap = new Map(dailyRows.map((r) => [r.date, r]));
  const todayRow = dailyMap.get(today) || { practice_seconds: 0, problems_completed: 0 };
  const goalMet = todayRow.practice_seconds >= minSeconds || todayRow.problems_completed > 0;

  let currentStreak = 0;
  let cursor = goalMet ? today : addDays(today, -1);
  while (true) {
    const row = dailyMap.get(cursor);
    if (!row || !(row.practice_seconds >= minSeconds || row.problems_completed > 0)) break;
    currentStreak += 1;
    cursor = addDays(cursor, -1);
  }

  const completedRows = db
    .prepare("SELECT problem_id, completed_at FROM problem_progress WHERE status = 'completed'")
    .all();
  const completedIds = new Set(completedRows.map((r) => r.problem_id));

  const customRows = db.prepare('SELECT data_json FROM custom_problems').all();
  const customProblems = [];
  for (const r of customRows) {
    try {
      customProblems.push(JSON.parse(r.data_json));
    } catch {
      // ignore invalid
    }
  }

  const allProblems = [...curriculum, ...customProblems];
  const problemById = new Map(allProblems.map((p) => [p.id, p]));
  const todayCompletedIds = completedRows
    .filter((r) => r.completed_at && getLocalDateString(new Date(r.completed_at), cfg.timeZone) === today)
    .map((r) => r.problem_id);
  const todayCompletedTitles = todayCompletedIds
    .map((id) => problemById.get(id)?.title || id);
  const todayProblemsCompleted = Math.max(todayRow.problems_completed, todayCompletedIds.length);
  const effectiveGoalMet = todayRow.practice_seconds >= minSeconds || todayProblemsCompleted > 0;
  const recommended = getRecommendedNextProblems(completedIds, allProblems, 3);

  return {
    today,
    todayMinutes: Math.round((todayRow.practice_seconds / 60) * 10) / 10,
    todaySeconds: todayRow.practice_seconds,
    todayProblemsCompleted,
    todayCompletedTitles,
    goalMet: effectiveGoalMet,
    currentStreak,
    totalCompleted: completedIds.size,
    totalProblems: allProblems.length,
    recommended,
    allProblems,
  };
}

function truncate(str, maxLen) {
  const s = String(str ?? '').trim().replace(/\s+/g, ' ');
  return s.length <= maxLen ? s : `${s.slice(0, Math.max(0, maxLen - 1)).trimEnd()}…`;
}

function buildFallbackPayload(snapshot, cfg, alertContext) {
  const picks = snapshot.recommended.slice(0, 3);
  const pickList = picks
    .map((p) => `• [${p.track.toUpperCase()} T${p.tier}] ${p.title} (~${p.estimatedMinutes}m)`)
    .join('\n');

  const first = picks[0];
  const { slot, alertNumber, maxDailyAlerts, allowSnooze, snoozedEarlierToday } = alertContext;
  const alreadySubmittedToday = snapshot.todayProblemsCompleted > 0;
  const isEscalation = slot === 'escalation' && !alreadySubmittedToday;
  const alertTag = alreadySubmittedToday
    ? 'BONUS ROUND CHECK-IN'
    : isEscalation
      ? '10:30 PM FINAL ESCALATION'
      : slot === 'evening'
        ? `9:00 PM · Alert ${alertNumber}/${maxDailyAlerts}`
        : `12:00 PM · Alert ${alertNumber}/${maxDailyAlerts}`;

  const solvedTodayList =
    snapshot.todayCompletedTitles && snapshot.todayCompletedTitles.length > 0
      ? snapshot.todayCompletedTitles.join(', ')
      : `${snapshot.todayProblemsCompleted} problem(s)`;

  const headline = alreadySubmittedToday
    ? `LOCKED IN (${snapshot.todayProblemsCompleted} submitted · ${snapshot.todayMinutes}m) — Ready for a bonus rep?`
    : isEscalation
      ? `10:30 PM AND ZERO SUBMISSIONS TODAY. UNACCEPTABLE.`
      : snoozedEarlierToday
        ? `9:00 PM (${alertTag}): You promised "later today" — ${snapshot.todayMinutes}/${cfg.minDailyMinutes}m logged.`
        : cfg.intensity === 'brutal'
          ? `ZERO EXCUSES (${alertTag}): ${snapshot.todayMinutes}/${cfg.minDailyMinutes} min logged today.`
          : `Daily Forging Check (${alertTag}): ${snapshot.todayMinutes}/${cfg.minDailyMinutes} min logged today.`;

  const roastLines = alreadySubmittedToday
    ? [
        `Respect — you already submitted ${solvedTodayList} today and logged ${snapshot.todayMinutes}/${cfg.minDailyMinutes} min (${snapshot.currentStreak}d streak, ${snapshot.totalCompleted}/${snapshot.totalProblems} total solved).`,
        `Today's floor is cleared, so no scolding — but the people pulling top quant & GPU infra comps don't stop at the minimum. Queue up your next unlocked target or stack a bonus rep:\n${pickList}`,
      ]
    : isEscalation
    ? [
        `IT IS PAST 10:30 PM AND YOU STILL HAVE ZERO SUBMISSIONS TODAY. You blew past the 12:00 PM check-in AND you ignored the 9:00 PM warning. Streak: ${snapshot.currentStreak}d. Solved: ${snapshot.totalCompleted}/${snapshot.totalProblems}.`,
        `Are you actually serious about getting rich building CUDA, Triton, and HFT systems, or are you just cosplaying as an engineer? Every single night you end with 0 submissions is another day you stay broke while disciplined engineers take the seats you want.`,
        `Close every other tab RIGHT NOW and submit ONE problem before midnight:\n${pickList}`,
      ]
    : snoozedEarlierToday
      ? [
          `At noon you told me you'd do it later today. It's 9:00 PM — "later" is RIGHT NOW (${alertTag}). ${snapshot.todayMinutes}/${cfg.minDailyMinutes} min logged, 0 submissions.`,
          `If there is still no submission by 10:30 PM, I am coming back furious. Pick one and ship it now:\n${pickList}`,
        ]
      : cfg.intensity === 'firm'
      ? [
          `You're sitting at ${snapshot.todayMinutes}/${cfg.minDailyMinutes} min today with a ${snapshot.currentStreak}-day streak (${snapshot.totalCompleted}/${snapshot.totalProblems} solved).`,
          `Pick one unlocked problem and knock it out now${allowSnooze ? ` (or vote "Later today" to push to the 9:00 PM alert)` : ' — 10:30 PM escalation triggers if nothing is submitted'}:\n${pickList}`,
        ]
      : cfg.intensity === 'strict'
      ? [
          `You haven't shipped a single problem today (${snapshot.todayMinutes}/${cfg.minDailyMinutes} min). Streak: ${snapshot.currentStreak}d. Solved: ${snapshot.totalCompleted}/${snapshot.totalProblems}.`,
          `Top AI infra & quant engineers don't skip 30 minutes of deliberate reps. Lock in on one right now:\n${pickList}`,
        ]
      : [
          `Wake up (${alertTag}). ${snapshot.todayMinutes}/${cfg.minDailyMinutes} minutes logged today, 0 submissions. Streak: ${snapshot.currentStreak}d. Solved: ${snapshot.totalCompleted}/${snapshot.totalProblems}.`,
          `You haven't done a problem today — get your ass on it. You are broke right now and you need to be rich: the quant/AI-infra engineers pulling $500k+ mastering CUDA, Triton, and lock-free HFT don't skip 30 minutes because they "didn't feel like it."`,
          `Stop scrolling and pick your next kill${allowSnooze ? ' (or tell me "Later today" to defer to 9:00 PM tonight)' : ' — submit before 10:30 PM or face maximum fury'}:\n${pickList}`,
        ];

  const pollOptions = picks.map((p) =>
    truncate(`${p.track.toUpperCase()}: ${p.title} (${p.estimatedMinutes}m)`, 100)
  );
  if (allowSnooze && !alreadySubmittedToday) {
    pollOptions.push('Later today — remind me tonight (9:00 PM)');
  }
  pollOptions.push(
    alreadySubmittedToday
      ? 'Call it a win today — pick up tomorrow'
      : isEscalation
        ? 'Admit I wasted the entire day (0 submissions)'
        : cfg.intensity === 'brutal'
          ? 'Stay broke & make excuses today'
          : 'Skip today and break my streak'
  );

  return {
    headline,
    roastMessage: roastLines.join('\n\n'),
    pollQuestion: truncate(
      alreadySubmittedToday
        ? `Goal locked (${snapshot.todayProblemsCompleted} solved · ${snapshot.todayMinutes}m). Stacking a bonus problem or queueing tomorrow's?`
        : isEscalation
          ? `10:30 PM — ZERO SUBMISSIONS. Which problem are you submitting BEFORE MIDNIGHT?`
          : first
            ? `[${alertTag}] ${snapshot.todayMinutes}/${cfg.minDailyMinutes}m today. Which kernel are you shipping${allowSnooze ? ' (or pushing to 9:00 PM)' : ' right now'}?`
            : `[${alertTag}] Zero reps logged today. What are you locking in on?`,
      300
    ),
    pollOptions: pollOptions.slice(0, 5),
    recommendedProblemIds: picks.map((p) => p.id),
    generatedBy: 'fallback',
  };
}

function buildCodexPrompt(snapshot, cfg, alertContext) {
  const { slot, alertNumber, maxDailyAlerts, allowSnooze, snoozedEarlierToday } = alertContext;
  const alreadySubmittedToday = snapshot.todayProblemsCompleted > 0;
  const isEscalation = slot === 'escalation' && !alreadySubmittedToday;
  const solvedTodayText =
    snapshot.todayCompletedTitles && snapshot.todayCompletedTitles.length > 0
      ? snapshot.todayCompletedTitles.join(', ')
      : 'none yet';

  const toneGuide = alreadySubmittedToday
    ? 'Sharp, high-standards performance coach doing a manual check-in AFTER the user already completed today\'s submission! Be strictly factual: acknowledge their actual solved problem(s) and logged minutes today (NEVER falsely claim they have 0 submissions or missed today!), give brief earned respect, and challenge them to either stack a bonus problem or lock in tomorrow\'s target.'
    : isEscalation
      ? 'MAXIMUM FURY / REALLY, REALLY MAD accountability coach! It is past 10:30 PM and the user has ZERO submissions all day after ignoring both the 12:00 PM and 9:00 PM alerts. Be visibly furious, sharp, cutting, zero patience, zero sympathy — chew them out for throwing away an entire day while staying broke instead of mastering CUDA/Triton/Quant/HFT, and demand they submit ONE problem before midnight right now!'
      : {
          firm: 'Direct, focused, no fluff accountability coach.',
          strict: 'Blunt, demanding engineering mentor who does not tolerate excuses.',
          brutal:
            'Ruthless, uncompromising, darkly funny strict performance coach. Explicitly channel the energy of: "you haven\'t done a problem today, get your ass on it, you are poor right now you need to be rich — quant/AI infra engineers who master CUDA/Triton/HFT don\'t skip 30 minutes."',
        }[cfg.intensity] || 'Ruthless strict performance coach.';

  const optionsText = snapshot.recommended
    .map(
      (p, i) =>
        `${i + 1}. id="${p.id}" | track=${p.track.toUpperCase()} | tier=${p.tier} | est=${p.estimatedMinutes}m | title="${p.title}" | tagline="${p.tagline}"`
    )
    .join('\n');

  const effectiveAllowSnooze = allowSnooze && !alreadySubmittedToday;
  const slotInstruction = alreadySubmittedToday
    ? `This is a MANUAL BONUS CHECK-IN — the user ALREADY submitted ${snapshot.todayProblemsCompleted} problem(s) today (${solvedTodayText}) and logged ${snapshot.todayMinutes} minutes! DO NOT say they have zero submissions or missed today. Include 4 pollOptions: the 3 next unlocked problems (with track + est. minutes) followed by "Call it a win today — queue next for tomorrow".`
    : isEscalation
      ? `This is the 10:30 PM NUCLEAR ESCALATION — ZERO SUBMISSIONS TODAY! There is NO "later today" option. Include exactly 4 pollOptions: the 3 unlocked problems (with track + est. minutes) followed by 1 devastating shame option (e.g. "Admit I wasted today with 0 submissions").`
      : effectiveAllowSnooze
        ? `This is the 12:00 PM Afternoon Check-In (Alert ${alertNumber} of ${maxDailyAlerts}). The user is allowed ONE deferral to tonight's 9:00 PM alert. Include 5 pollOptions: the 3 unlocked problems (with track + est. minutes), then EXACTLY "Later today — remind me tonight (9:00 PM)", then 1 brutal shame option (e.g. "Stay broke & make excuses today").`
        : `This is the 9:00 PM Evening Check-In (Alert ${alertNumber} of ${maxDailyAlerts}).${
            snoozedEarlierToday
              ? ' The user deferred the 12:00 PM alert saying they would do it later today — call them out directly for procrastinating all day and remind them "later" is NOW!'
              : ''
          } Warn them explicitly that if there is still no submission by 10:30 PM you are coming back furious. Do NOT include any "later today" option. Include exactly 4 pollOptions: the 3 unlocked problems (with track + est. minutes) followed by 1 brutal shame option.`;

  return [
    `You are the strict Telegram accountability coach (GPT-6 Luna) for Low-Level Forge (a CUDA, Triton, PyTorch Internals, Quant, HFT, and Math training lab).`,
    `Tone: ${toneGuide}`,
    ``,
    `FACTUAL GROUND TRUTH — NEVER CONTRADICT THESE NUMBERS:`,
    `- Date: ${snapshot.today}`,
    `- Schedule slot: ${alreadySubmittedToday ? 'MANUAL CHECK-IN (TODAY GOAL ALREADY MET!)' : isEscalation ? '10:30 PM NO-SUBMISSION FURY ESCALATION' : slot === 'evening' ? '9:00 PM Evening Alert (2/2)' : '12:00 PM Noon Alert (1/2)'}`,
    `- User deferred 12:00 PM alert to tonight: ${snoozedEarlierToday ? 'YES (debt is due NOW!)' : 'No'}`,
    `- Today's practice logged: ${snapshot.todayMinutes} / ${cfg.minDailyMinutes} minutes`,
    `- Problems submitted/completed today: ${snapshot.todayProblemsCompleted} (${solvedTodayText})`,
    `- Current streak: ${snapshot.currentStreak} days`,
    `- Overall progress: ${snapshot.totalCompleted} / ${snapshot.totalProblems} problems solved`,
    ``,
    `Next unlocked problems in the DAG (pick from these exact IDs):`,
    optionsText || '(No unlocked problems remaining — congratulate on finishing!)',
    ``,
    `Alert & Poll Rules:`,
    slotInstruction,
    ``,
    `Generate a JSON response matching the output schema with:`,
    `1. headline: punchy 1-line callout strictly matching the factual numbers above (${alreadySubmittedToday ? `celebrate ${snapshot.todayProblemsCompleted} submission(s) & ${snapshot.todayMinutes}m and tease bonus round` : isEscalation ? '10:30 PM ZERO SUBMISSIONS' : slot === 'evening' ? '9:00 PM Alert 2/2' : '12:00 PM Alert 1/2'}).`,
    `2. roastMessage: sharp, motivating${alreadySubmittedToday ? ', high-standards bonus-round' : isEscalation ? ', genuinely furious' : ', ruthless'} paragraph referencing their exact status and naming at least two of the next unlocked problems above.`,
    `3. pollQuestion: punchy Telegram poll question (<= 250 chars).`,
    `4. pollOptions: ${effectiveAllowSnooze ? '5' : '4'} crisp options (each <= 100 chars) following the Alert & Poll Rules above.`,
    `5. recommendedProblemIds: array of the 3 exact problem IDs matching options 1-3 in order.`,
    `Do NOT use markdown code fences. Return pure schema-compliant JSON only.`,
  ].join('\n');
}

function invokeCodexHeadless(prompt, cfg) {
  return new Promise((resolve, reject) => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llf-coach-'));
    const outFile = path.join(tmpDir, 'out.json');
    const args = [
      'exec',
      '-m',
      cfg.codexModel,
      '--ephemeral',
      '--skip-git-repo-check',
      '-s',
      'read-only',
      '--output-schema',
      SCHEMA_PATH,
      '-o',
      outFile,
      '-',
    ];

    const child = spawn(cfg.codexBin, args, {
      cwd: PROJECT_ROOT,
      stdio: ['pipe', 'pipe', 'pipe'],
      env: {
        ...process.env,
        PATH: `${process.env.PATH || ''}:${path.join(os.homedir(), '.npm-global', 'bin')}:/usr/local/bin:/usr/bin`,
      },
    });

    let stderr = '';
    let settled = false;
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        child.kill('SIGTERM');
        fs.rmSync(tmpDir, { recursive: true, force: true });
        reject(new Error('codex exec timed out after 60s'));
      }
    }, 60_000);

    child.stderr.on('data', (chunk) => {
      stderr += String(chunk);
    });

    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      fs.rmSync(tmpDir, { recursive: true, force: true });
      reject(err);
    });

    child.on('close', (code) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      try {
        if (code !== 0) {
          throw new Error(`codex exited ${code}: ${stderr.trim().slice(0, 300)}`);
        }
        if (!fs.existsSync(outFile)) {
          throw new Error('codex did not write output file');
        }
        const raw = fs.readFileSync(outFile, 'utf8').trim();
        const parsed = JSON.parse(raw);
        if (
          typeof parsed.headline !== 'string' ||
          typeof parsed.roastMessage !== 'string' ||
          typeof parsed.pollQuestion !== 'string' ||
          !Array.isArray(parsed.pollOptions) ||
          parsed.pollOptions.length < 3
        ) {
          throw new Error('codex output failed schema validation');
        }
        resolve({
          headline: truncate(parsed.headline, 140),
          roastMessage: String(parsed.roastMessage).trim().slice(0, 1200),
          pollQuestion: truncate(parsed.pollQuestion, 300),
          pollOptions: parsed.pollOptions.slice(0, 5).map((opt) => truncate(opt, 100)),
          recommendedProblemIds: Array.isArray(parsed.recommendedProblemIds)
            ? parsed.recommendedProblemIds.map(String).slice(0, 4)
            : [],
          generatedBy: 'codex-gpt-6-luna',
        });
      } catch (err) {
        reject(err);
      } finally {
        fs.rmSync(tmpDir, { recursive: true, force: true });
      }
    });

    child.stdin.write(prompt);
    child.stdin.end();
  });
}

function insertCoachLog(db, entry) {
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
      JSON.stringify(entry.pollOptions || []),
      entry.telegramMessageId,
      entry.telegramPollId,
      entry.userVoteOption,
      entry.errorDetail
    );
  return { id: Number(res.lastInsertRowid), ...entry };
}

async function telegramPost(token, method, payload) {
  const res = await fetch(`https://api.telegram.org/bot${token}/${method}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(`Telegram ${method} failed: ${data.description || res.statusText}`);
  }
  return data.result;
}

export async function runStrictCoach(options = {}) {
  const dryRun = Boolean(options.dryRun);
  const force = Boolean(options.force);
  const requestedSlot =
    options.slot === 'noon' || options.slot === 'evening' || options.slot === 'escalation'
      ? options.slot
      : null;
  const triggerType = options.triggerType || (dryRun ? 'dry-run' : 'cron');

  const db = openDb();
  try {
    const cfg = getEffectiveConfig(db);

    // Sync Telegram poll votes & "/later" messages first so snoozes are always honored before alerting
    if (!dryRun && cfg.telegramBotToken) {
      try {
        await syncTelegramVotesInternal(db, cfg);
      } catch {
        // Don't block local coach run if getUpdates momentarily fails
      }
    }

    const { CURRICULUM, getRecommendedNextProblems } = await loadCurriculumHelpers();
    const snapshot = buildSnapshot(db, cfg, CURRICULUM, getRecommendedNextProblems);
    const now = new Date();
    const nowIso = now.toISOString();
    const naturalSlot = resolveCurrentSlot(now, cfg.timeZone);
    const slot = requestedSlot || (naturalSlot === 'before_noon' ? (force ? 'noon' : 'before_noon') : naturalSlot);

    const snoozeDate = getDbSetting(db, 'coach_snooze_date');
    const snoozeUntilIso = getDbSetting(db, 'coach_snooze_until');
    const snoozedUsedDate = getDbSetting(db, 'coach_snooze_used_date');
    const snoozedEarlierToday = snoozedUsedDate === snapshot.today;

    const noonSentToday = getDbSetting(db, 'coach_slot_noon_date') === snapshot.today;
    const eveningSentToday = getDbSetting(db, 'coach_slot_evening_date') === snapshot.today;
    const escalationSentToday = getDbSetting(db, 'coach_slot_escalation_date') === snapshot.today;

    // 1. Before 12:00 PM — don't fire yet (first daily check is 12:00 PM)
    if (!force && !dryRun && slot === 'before_noon') {
      const msg = `Before 12:00 PM check-in window (${formatLocalTime(now, cfg.timeZone)}). Holding Alert #1 until noon.`;
      const log = insertCoachLog(db, {
        sentAt: nowIso,
        triggerType,
        modelUsed: cfg.codexModel,
        status: 'skipped_window',
        messageText: msg,
        pollQuestion: null,
        pollOptions: [],
        telegramMessageId: null,
        telegramPollId: null,
        userVoteOption: null,
        errorDetail: null,
      });
      return {
        result: {
          headline: 'Waiting for 12:00 PM check-in',
          roastMessage: msg,
          pollQuestion: '',
          pollOptions: [],
          recommendedProblemIds: [],
          generatedBy: 'fallback',
        },
        log,
      };
    }

    // 2. Check completion:
    //    - 12 PM & 9 PM skip if goalMet (30m+ OR >=1 problem submitted)
    //    - 10:30 PM escalation specifically checks whether a submission was completed today!
    const doneForSlot =
      slot === 'escalation' ? snapshot.todayProblemsCompleted > 0 : snapshot.goalMet;
    if (doneForSlot && !force) {
      const msg = `Done for today (${snapshot.todayProblemsCompleted} submission(s), ${snapshot.todayMinutes}/${cfg.minDailyMinutes} min). Skipping ${slot} alert.`;
      const log = insertCoachLog(db, {
        sentAt: nowIso,
        triggerType,
        modelUsed: cfg.codexModel,
        status: 'skipped_done',
        messageText: msg,
        pollQuestion: null,
        pollOptions: [],
        telegramMessageId: null,
        telegramPollId: null,
        userVoteOption: null,
        errorDetail: null,
      });
      return {
        result: {
          headline: 'Daily goal already met',
          roastMessage: msg,
          pollQuestion: '',
          pollOptions: [],
          recommendedProblemIds: [],
          generatedBy: 'fallback',
        },
        log,
      };
    }

    // 3. Enforce per-slot once-per-day lock (12 PM once, 9 PM once, 10:30 PM fury escalation once)
    const slotAlreadySent =
      (slot === 'noon' && noonSentToday) ||
      (slot === 'evening' && eveningSentToday) ||
      (slot === 'escalation' && escalationSentToday);

    if (!force && !dryRun && slotAlreadySent) {
      const msg = `Slot '${slot}' already dispatched today (${snapshot.today}). Skipping duplicate alert.`;
      const log = insertCoachLog(db, {
        sentAt: nowIso,
        triggerType,
        modelUsed: cfg.codexModel,
        status: 'skipped_daily_cap',
        messageText: msg,
        pollQuestion: null,
        pollOptions: [],
        telegramMessageId: null,
        telegramPollId: null,
        userVoteOption: null,
        errorDetail: null,
      });
      return {
        result: {
          headline: `Slot '${slot}' already sent today`,
          roastMessage: msg,
          pollQuestion: '',
          pollOptions: [],
          recommendedProblemIds: [],
          generatedBy: 'fallback',
        },
        log,
      };
    }

    // 4. Honor user's "Later today" deferral during the afternoon window (expires automatically at 9:00 PM / escalation!)
    if (
      !force &&
      !dryRun &&
      slot === 'noon' &&
      snoozeDate === snapshot.today &&
      snoozeUntilIso &&
      Date.now() < Date.parse(snoozeUntilIso)
    ) {
      const untilLabel = formatLocalTime(new Date(snoozeUntilIso), cfg.timeZone);
      const msg = `Deferred by user until ${untilLabel} today — holding until tonight's 9:00 PM alert.`;
      const log = insertCoachLog(db, {
        sentAt: nowIso,
        triggerType,
        modelUsed: cfg.codexModel,
        status: 'skipped_snoozed',
        messageText: msg,
        pollQuestion: null,
        pollOptions: [],
        telegramMessageId: null,
        telegramPollId: null,
        userVoteOption: null,
        errorDetail: null,
      });
      return {
        result: {
          headline: `Snoozed until ${untilLabel} today`,
          roastMessage: msg,
          pollQuestion: '',
          pollOptions: [],
          recommendedProblemIds: [],
          generatedBy: 'fallback',
        },
        log,
      };
    }

    // Determine alert context for prompt & poll options
    const alertNumber = slot === 'noon' ? 1 : 2;
    const allowSnooze = slot === 'noon' && !snoozedEarlierToday;
    const alertContext = {
      slot,
      alertNumber,
      maxDailyAlerts: cfg.maxDailyAlerts,
      allowSnooze,
      snoozedEarlierToday,
    };

    // Generate strict coach message & poll via Codex GPT-6 Luna headless, with clean fallback
    let payload;
    let codexError = null;
    try {
      const prompt = buildCodexPrompt(snapshot, cfg, alertContext);
      payload = await invokeCodexHeadless(prompt, cfg);
    } catch (err) {
      codexError = err instanceof Error ? err.message : String(err);
      payload = buildFallbackPayload(snapshot, cfg, alertContext);
    }

    // Guarantee 12:00 PM alert always includes "Later today — remind me tonight (9:00 PM)" and 9 PM / 10:30 PM never do
    if (allowSnooze && !payload.pollOptions.some((o) => isLaterTodayOption(o))) {
      const snoozeOpt = 'Later today — remind me tonight (9:00 PM)';
      if (payload.pollOptions.length >= 5) {
        payload.pollOptions.splice(3, 0, snoozeOpt);
        payload.pollOptions = payload.pollOptions.slice(0, 5);
      } else {
        payload.pollOptions.splice(Math.max(1, payload.pollOptions.length - 1), 0, snoozeOpt);
      }
    } else if (!allowSnooze) {
      payload.pollOptions = payload.pollOptions.filter((o) => !isLaterTodayOption(o));
    }

    // Clear snooze once we reach evening / escalation
    if (slot === 'evening' || slot === 'escalation') {
      setDbSetting(db, 'coach_snooze_until', '');
    }

    const fullMessageText = `${payload.headline}\n\n${payload.roastMessage}`;

    if (dryRun || !cfg.telegramBotToken || !cfg.telegramChatId) {
      const reason = dryRun
        ? codexError
          ? `Dry-run (${slot}; codex fallback used: ${codexError})`
          : `Dry-run (${slot})`
        : `Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in .env (logged as dry_run).${codexError ? ` Codex note: ${codexError}` : ''}`;

      const log = insertCoachLog(db, {
        sentAt: nowIso,
        triggerType,
        modelUsed: payload.generatedBy === 'codex-gpt-6-luna' ? cfg.codexModel : 'fallback',
        status: 'dry_run',
        messageText: fullMessageText,
        pollQuestion: payload.pollQuestion,
        pollOptions: payload.pollOptions,
        telegramMessageId: null,
        telegramPollId: null,
        userVoteOption: null,
        errorDetail: reason,
      });
      return { result: payload, log };
    }

    // Send live Telegram message + interactive poll
    try {
      const msgRes = await telegramPost(cfg.telegramBotToken, 'sendMessage', {
        chat_id: cfg.telegramChatId,
        text: fullMessageText,
      });

      const pollRes = await telegramPost(cfg.telegramBotToken, 'sendPoll', {
        chat_id: cfg.telegramChatId,
        question: truncate(payload.pollQuestion, 300),
        options: payload.pollOptions.slice(0, 5).map((o) => truncate(o, 100)),
        is_anonymous: cfg.pollAnonymous,
        allows_multiple_answers: false,
      });

      // Record that this daily slot has been sent so it never duplicates
      if (slot === 'noon') setDbSetting(db, 'coach_slot_noon_date', snapshot.today);
      if (slot === 'evening') setDbSetting(db, 'coach_slot_evening_date', snapshot.today);
      if (slot === 'escalation') setDbSetting(db, 'coach_slot_escalation_date', snapshot.today);

      const log = insertCoachLog(db, {
        sentAt: nowIso,
        triggerType,
        modelUsed: payload.generatedBy === 'codex-gpt-6-luna' ? cfg.codexModel : 'fallback',
        status: 'sent',
        messageText: fullMessageText,
        pollQuestion: payload.pollQuestion,
        pollOptions: payload.pollOptions,
        telegramMessageId: msgRes?.message_id != null ? String(msgRes.message_id) : null,
        telegramPollId: pollRes?.poll?.id != null ? String(pollRes.poll.id) : null,
        userVoteOption: null,
        errorDetail: codexError ? `Codex fallback used: ${codexError}` : null,
      });
      return { result: payload, log };
    } catch (tgErr) {
      const errMsg = tgErr instanceof Error ? tgErr.message : String(tgErr);
      const log = insertCoachLog(db, {
        sentAt: nowIso,
        triggerType,
        modelUsed: payload.generatedBy === 'codex-gpt-6-luna' ? cfg.codexModel : 'fallback',
        status: 'error',
        messageText: fullMessageText,
        pollQuestion: payload.pollQuestion,
        pollOptions: payload.pollOptions,
        telegramMessageId: null,
        telegramPollId: null,
        userVoteOption: null,
        errorDetail: errMsg,
      });
      return { result: payload, log };
    }
  } finally {
    db.close();
  }
}

async function syncTelegramVotesInternal(db, cfg) {
  if (!cfg.telegramBotToken) {
    return { synced: 0, latestVote: null, committedProblemId: null };
  }

  const res = await fetch(`https://api.telegram.org/bot${cfg.telegramBotToken}/getUpdates?timeout=0`);
  const data = await res.json();
  if (!res.ok || !data.ok || !Array.isArray(data.result)) {
    throw new Error(`Telegram getUpdates failed: ${data.description || res.statusText}`);
  }

  const { CURRICULUM } = await loadCurriculumHelpers();
  const customRows = db.prepare('SELECT data_json FROM custom_problems').all();
  const allProblems = [...CURRICULUM];
  for (const r of customRows) {
    try {
      allProblems.push(JSON.parse(r.data_json));
    } catch {
      // ignore
    }
  }

  const pollRows = db
    .prepare('SELECT id, telegram_poll_id, poll_options_json FROM coach_logs WHERE telegram_poll_id IS NOT NULL ORDER BY id DESC LIMIT 30')
    .all();
  const pollMap = new Map(pollRows.map((r) => [r.telegram_poll_id, r]));

  let synced = 0;
  let latestVote = null;
  let committedProblemId = null;

  const today = getLocalDateString(new Date(), cfg.timeZone);
  const lastAckPollId = getDbSetting(db, 'coach_snooze_ack_poll_id') || '';
  const lastMsgUpdateId = Number(getDbSetting(db, 'coach_last_msg_update_id') || '0');
  let maxMsgUpdateId = lastMsgUpdateId;

  for (const update of data.result) {
    // A) Handle poll answers (including "Later today" deferral!)
    const pa = update.poll_answer;
    if (pa && pa.poll_id && Array.isArray(pa.option_ids) && pa.option_ids.length > 0) {
      const pollId = String(pa.poll_id);
      const row = pollMap.get(pollId);
      if (row) {
        let options = [];
        try {
          options = JSON.parse(row.poll_options_json);
        } catch {
          options = [];
        }
        const chosenIdx = pa.option_ids[0];
        const chosenText = options[chosenIdx] ?? `Option ${chosenIdx + 1}`;

        db.prepare('UPDATE coach_logs SET user_vote_option = ? WHERE id = ?').run(chosenText, row.id);
        synced += 1;
        latestVote = chosenText;

        if (isLaterTodayOption(chosenText)) {
          if (lastAckPollId !== pollId) {
            const snoozeUntil = computeSnoozeUntilEvening(null, cfg.timeZone);
            setDbSetting(db, 'coach_snooze_date', today);
            setDbSetting(db, 'coach_snooze_until', snoozeUntil.toISOString());
            setDbSetting(db, 'coach_snooze_used_date', today);
            setDbSetting(db, 'coach_snooze_ack_poll_id', pollId);

            if (cfg.telegramChatId) {
              const untilLabel = formatLocalTime(snoozeUntil, cfg.timeZone);
              await telegramPost(cfg.telegramBotToken, 'sendMessage', {
                chat_id: cfg.telegramChatId,
                text: `Copy that — deferred until ${untilLabel} tonight. If there's still no submission by 10:30 PM, expect zero mercy.`,
              }).catch(() => {});
            }
          }
          continue;
        }

        // Match option text back to a problem id
        const lower = chosenText.toLowerCase();
        const matched = allProblems.find(
          (p) =>
            lower.includes(p.id.toLowerCase()) ||
            lower.includes(p.title.toLowerCase().slice(0, 20))
        );
        if (matched) {
          committedProblemId = matched.id;
          db.prepare(
            `INSERT INTO daily_activity (date, practice_seconds, problems_completed, committed_problem_id)
             VALUES (?, 0, 0, ?)
             ON CONFLICT(date) DO UPDATE SET committed_problem_id = excluded.committed_problem_id`
          ).run(today, matched.id);
        }
      }
      continue;
    }

    // B) Handle direct Telegram chat replies like "/later", "later today", "later 2h", "snooze 3h"
    const msg = update.message;
    const updateId = Number(update.update_id || 0);
    if (
      msg &&
      typeof msg.text === 'string' &&
      updateId > lastMsgUpdateId &&
      (!cfg.telegramChatId || String(msg.chat?.id) === String(cfg.telegramChatId))
    ) {
      maxMsgUpdateId = Math.max(maxMsgUpdateId, updateId);
      const text = msg.text.trim();
      const laterMatch = text.match(/^(?:\/?later|\/?snooze|do it later|remind me later)(?:\s+today)?(?:\s+(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|m|min|mins)?)?$/i);
      if (laterMatch) {
        let hours = null;
        if (laterMatch[1]) {
          const val = Number(laterMatch[1]);
          const unit = (laterMatch[2] || 'h').toLowerCase();
          if (Number.isFinite(val) && val > 0) {
            hours = unit.startsWith('m') ? val / 60 : val;
          }
        }
        const snoozeUntil = computeSnoozeUntilEvening(hours, cfg.timeZone);
        setDbSetting(db, 'coach_snooze_date', today);
        setDbSetting(db, 'coach_snooze_until', snoozeUntil.toISOString());
        setDbSetting(db, 'coach_snooze_used_date', today);
        synced += 1;
        latestVote = `Deferred until ${formatLocalTime(snoozeUntil, cfg.timeZone)} today`;

        if (cfg.telegramChatId) {
          const untilLabel = formatLocalTime(snoozeUntil, cfg.timeZone);
          await telegramPost(cfg.telegramBotToken, 'sendMessage', {
            chat_id: cfg.telegramChatId,
            text: `Locked in — I'll hit you back at ${untilLabel} tonight. Get a submission in before 10:30 PM or I'm coming back furious.`,
          }).catch(() => {});
        }
      }
    }
  }

  if (maxMsgUpdateId > lastMsgUpdateId) {
    setDbSetting(db, 'coach_last_msg_update_id', String(maxMsgUpdateId));
  }

  return { synced, latestVote, committedProblemId };
}

export async function syncTelegramVotes() {
  const db = openDb();
  try {
    const cfg = getEffectiveConfig(db);
    return await syncTelegramVotesInternal(db, cfg);
  } finally {
    db.close();
  }
}

// Standalone CLI entrypoint
if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  const argv = process.argv.slice(2);
  const args = new Set(argv);
  const isSyncOnly = args.has('--sync-only');
  const dryRun = args.has('--dry-run');
  const force = args.has('--force');
  const jsonOut = args.has('--json');
  const slotArg = argv.find((a) => a.startsWith('--slot='))?.slice('--slot='.length) || null;

  (async () => {
    if (isSyncOnly) {
      const syncRes = await syncTelegramVotes();
      console.log(jsonOut ? JSON.stringify(syncRes, null, 2) : `[coach:sync] synced=${syncRes.synced} vote=${syncRes.latestVote ?? 'none'} problem=${syncRes.committedProblemId ?? 'none'}`);
      return;
    }

    const { result, log } = await runStrictCoach({
      dryRun,
      force,
      slot: slotArg,
      triggerType: dryRun ? 'dry-run' : 'cron',
    });

    if (jsonOut) {
      console.log(JSON.stringify({ result, log }, null, 2));
      return;
    }

    console.log(`[coach] status=${log.status} model=${log.modelUsed} generatedBy=${result.generatedBy}`);
    console.log(`\n${result.headline}\n\n${result.roastMessage}\n`);
    if (result.pollQuestion) {
      console.log(`POLL: ${result.pollQuestion}`);
      result.pollOptions.forEach((opt, i) => console.log(`  [${i + 1}] ${opt}`));
    }
    if (log.errorDetail) {
      console.log(`\n[note] ${log.errorDetail}`);
    }
  })().catch((err) => {
    console.error('[coach] fatal error:', err);
    process.exit(1);
  });
}
