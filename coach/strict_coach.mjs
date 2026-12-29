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
    cooldownHours: Number(pick('COACH_COOLDOWN_HOURS', '3')),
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
  if (map.cooldown_hours !== undefined && map.cooldown_hours !== '') {
    const n = Number(map.cooldown_hours);
    if (Number.isFinite(n) && n >= 0) cfg.cooldownHours = n;
  }
  if (map.intensity && ['firm', 'strict', 'brutal'].includes(map.intensity)) {
    cfg.intensity = map.intensity;
  }
  if (map.poll_anonymous !== undefined) {
    cfg.pollAnonymous = map.poll_anonymous === 'true' || map.poll_anonymous === '1';
  }
  if (!Number.isFinite(cfg.cooldownHours) || cfg.cooldownHours < 0) cfg.cooldownHours = 3;
  return cfg;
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
    .prepare("SELECT problem_id FROM problem_progress WHERE status = 'completed'")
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
  const recommended = getRecommendedNextProblems(completedIds, allProblems, 3);

  return {
    today,
    todayMinutes: Math.round((todayRow.practice_seconds / 60) * 10) / 10,
    todaySeconds: todayRow.practice_seconds,
    todayProblemsCompleted: todayRow.problems_completed,
    goalMet,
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

function buildFallbackPayload(snapshot, cfg) {
  const picks = snapshot.recommended.slice(0, 3);
  const pickList = picks
    .map((p) => `• [${p.track.toUpperCase()} T${p.tier}] ${p.title} (~${p.estimatedMinutes}m)`)
    .join('\n');

  const first = picks[0];
  const headline =
    cfg.intensity === 'brutal'
      ? `ZERO EXCUSES: ${snapshot.todayMinutes}/${cfg.minDailyMinutes} min logged today.`
      : `Daily Forging Check: ${snapshot.todayMinutes}/${cfg.minDailyMinutes} min logged today.`;

  const roastLines =
    cfg.intensity === 'firm'
      ? [
          `You're sitting at ${snapshot.todayMinutes}/${cfg.minDailyMinutes} min today with a ${snapshot.currentStreak}-day streak (${snapshot.totalCompleted}/${snapshot.totalProblems} solved).`,
          `Pick one unlocked problem and knock it out now:\n${pickList}`,
        ]
      : cfg.intensity === 'strict'
      ? [
          `You haven't shipped a single problem today (${snapshot.todayMinutes}/${cfg.minDailyMinutes} min). Streak: ${snapshot.currentStreak}d. Solved: ${snapshot.totalCompleted}/${snapshot.totalProblems}.`,
          `Top AI infra & quant engineers don't skip 30 minutes of deliberate reps. Lock in on one right now:\n${pickList}`,
        ]
      : [
          `Wake up. ${snapshot.todayMinutes}/${cfg.minDailyMinutes} minutes logged today. Streak: ${snapshot.currentStreak}d. Solved: ${snapshot.totalCompleted}/${snapshot.totalProblems}.`,
          `You haven't done a problem today — get your ass on it. You are broke right now and you need to be rich: the quant/AI-infra engineers pulling $500k+ mastering CUDA, Triton, and lock-free HFT don't skip 30 minutes because they "didn't feel like it."`,
          `Stop scrolling and pick your next kill:\n${pickList}`,
        ];

  const pollOptions = picks.map((p) =>
    truncate(`${p.track.toUpperCase()}: ${p.title} (${p.estimatedMinutes}m)`, 100)
  );
  pollOptions.push(
    cfg.intensity === 'brutal'
      ? 'Stay broke & make excuses today'
      : 'Skip today and break my streak'
  );

  return {
    headline,
    roastMessage: roastLines.join('\n\n'),
    pollQuestion: truncate(
      first
        ? `No problem done yet (${snapshot.todayMinutes}/${cfg.minDailyMinutes}m). Which kernel are you shipping right now?`
        : `Zero reps logged today. What are you locking in on?`,
      300
    ),
    pollOptions: pollOptions.slice(0, 5),
    recommendedProblemIds: picks.map((p) => p.id),
    generatedBy: 'fallback',
  };
}

function buildCodexPrompt(snapshot, cfg) {
  const toneGuide = {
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

  return [
    `You are the strict Telegram accountability coach for Low-Level Forge (a CUDA, Triton, PyTorch Internals, Quant, HFT, and Math training lab).`,
    `Tone: ${toneGuide}`,
    ``,
    `User status snapshot (${snapshot.today}):`,
    `- Today's practice logged: ${snapshot.todayMinutes} / ${cfg.minDailyMinutes} minutes`,
    `- Problems completed today: ${snapshot.todayProblemsCompleted}`,
    `- Current streak: ${snapshot.currentStreak} days`,
    `- Overall progress: ${snapshot.totalCompleted} / ${snapshot.totalProblems} problems solved`,
    ``,
    `Next unlocked problems in the DAG (pick from these exact IDs):`,
    optionsText || '(No unlocked problems remaining — congratulate on finishing!)',
    ``,
    `Generate a JSON response matching the output schema with:`,
    `1. headline: punchy 1-line callout referencing today's missed minutes (${snapshot.todayMinutes}/${cfg.minDailyMinutes}m).`,
    `2. roastMessage: sharp, ruthless, motivating paragraph naming at least two of the exact unlocked problems above and why skipping hurts their career/income.`,
    `3. pollQuestion: punchy Telegram poll question (<= 250 chars).`,
    `4. pollOptions: exactly 4 crisp options (each <= 100 chars): the 3 unlocked problems (with track + est. minutes) followed by 1 brutal shame option (e.g. "Stay broke & make excuses today").`,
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
  const triggerType = options.triggerType || (dryRun ? 'dry-run' : 'cron');

  const db = openDb();
  try {
    const cfg = getEffectiveConfig(db);
    const { CURRICULUM, getRecommendedNextProblems } = await loadCurriculumHelpers();
    const snapshot = buildSnapshot(db, cfg, CURRICULUM, getRecommendedNextProblems);
    const nowIso = new Date().toISOString();

    // Check daily goal completion
    if (snapshot.goalMet && !force) {
      const msg = `Goal met today (${snapshot.todayMinutes}/${cfg.minDailyMinutes} min, ${snapshot.todayProblemsCompleted} solved). Skipping nudge.`;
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

    // Check cooldown since last sent log
    if (!force && !dryRun && cfg.cooldownHours > 0) {
      const lastSent = db
        .prepare("SELECT sent_at FROM coach_logs WHERE status = 'sent' ORDER BY id DESC LIMIT 1")
        .get();
      if (lastSent?.sent_at) {
        const elapsedHours = (Date.now() - Date.parse(lastSent.sent_at)) / (1000 * 60 * 60);
        if (elapsedHours < cfg.cooldownHours) {
          const msg = `Cooldown active (${elapsedHours.toFixed(1)}h < ${cfg.cooldownHours}h). Skipping nudge.`;
          const log = insertCoachLog(db, {
            sentAt: nowIso,
            triggerType,
            modelUsed: cfg.codexModel,
            status: 'skipped_cooldown',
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
              headline: 'Cooldown active',
              roastMessage: msg,
              pollQuestion: '',
              pollOptions: [],
              recommendedProblemIds: [],
              generatedBy: 'fallback',
            },
            log,
          };
        }
      }
    }

    // Generate strict coach message & poll via Codex GPT-6 Luna headless, with clean fallback
    let payload;
    let codexError = null;
    try {
      const prompt = buildCodexPrompt(snapshot, cfg);
      payload = await invokeCodexHeadless(prompt, cfg);
    } catch (err) {
      codexError = err instanceof Error ? err.message : String(err);
      payload = buildFallbackPayload(snapshot, cfg);
    }

    const fullMessageText = `${payload.headline}\n\n${payload.roastMessage}`;

    if (dryRun || !cfg.telegramBotToken || !cfg.telegramChatId) {
      const reason = dryRun
        ? codexError
          ? `Dry-run (codex fallback used: ${codexError})`
          : null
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

export async function syncTelegramVotes() {
  const db = openDb();
  try {
    const cfg = getEffectiveConfig(db);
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

    for (const update of data.result) {
      const pa = update.poll_answer;
      if (!pa || !pa.poll_id || !Array.isArray(pa.option_ids) || pa.option_ids.length === 0) {
        continue;
      }
      const row = pollMap.get(String(pa.poll_id));
      if (!row) continue;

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

    return { synced, latestVote, committedProblemId };
  } finally {
    db.close();
  }
}

// Standalone CLI entrypoint
if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  const args = new Set(process.argv.slice(2));
  const isSyncOnly = args.has('--sync-only');
  const dryRun = args.has('--dry-run');
  const force = args.has('--force');
  const jsonOut = args.has('--json');

  (async () => {
    if (isSyncOnly) {
      const syncRes = await syncTelegramVotes();
      console.log(jsonOut ? JSON.stringify(syncRes, null, 2) : `[coach:sync] synced=${syncRes.synced} vote=${syncRes.latestVote ?? 'none'} problem=${syncRes.committedProblemId ?? 'none'}`);
      return;
    }

    const { result, log } = await runStrictCoach({
      dryRun,
      force,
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
