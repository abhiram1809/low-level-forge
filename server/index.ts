import 'dotenv/config';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import cors from 'cors';
import express from 'express';
import { CURRICULUM, getProblemById } from '../shared/curriculum.ts';
import type {
  ProblemDefinition,
  ProblemProgress,
  SocraticTurnRequest,
} from '../shared/types.ts';
import {
  deleteCustomProblem,
  getActiveCommitment,
  getAllProgress,
  getCoachConfig,
  getCoachLogs,
  getCustomProblems,
  getProgressById,
  getUserStats,
  recordSessionTick,
  saveCustomProblem,
  updateCoachConfig,
  updateProblemProgress,
} from './db.ts';
import { detectToolAvailability, runProblemCode } from './runner.ts';
import { handleSocraticTurn } from './socratic.ts';

// @ts-expect-error ESM coach script without declaration file
import { runStrictCoach, syncTelegramVotes } from '../coach/strict_coach.mjs';

const app = express();
app.use(cors());
app.use(express.json({ limit: '2mb' }));

const PORT = Number(process.env.PORT || 4310);

function getAllProblems(): ProblemDefinition[] {
  return [...CURRICULUM, ...getCustomProblems()];
}

function isSchedulerInstalled(): boolean {
  const timerPath = path.join(
    os.homedir(),
    '.config',
    'systemd',
    'user',
    'low-level-forge-coach.timer'
  );
  return fs.existsSync(timerPath);
}

app.get('/api/health', async (_req, res) => {
  const tools = await detectToolAvailability();
  res.json({
    ok: true,
    codexAvailable: tools.codexAvailable,
    gppAvailable: tools.gppAvailable,
    pythonAvailable: tools.pythonAvailable,
  });
});

app.get('/api/problems', (_req, res) => {
  res.json({ problems: getAllProblems() });
});

app.post('/api/problems/custom', (req, res) => {
  const body = req.body as Partial<ProblemDefinition> | undefined;
  if (!body?.title || !body.track || !body.language) {
    res.status(400).json({ error: 'title, track, and language are required' });
    return;
  }

  const slug = (body.slug || body.title)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48);
  const id = body.id?.trim() || `custom-${slug}-${Date.now().toString(36)}`;

  const problem: ProblemDefinition = {
    id,
    slug: slug || id,
    title: body.title.trim(),
    track: body.track,
    tier: body.tier ?? 1,
    difficulty: body.difficulty ?? 'foundations',
    estimatedMinutes: Number(body.estimatedMinutes) > 0 ? Number(body.estimatedMinutes) : 30,
    prerequisites: Array.isArray(body.prerequisites) ? body.prerequisites : [],
    tagline: body.tagline?.trim() || 'Custom practice problem.',
    problemStatement: body.problemStatement?.trim() || 'Solve the problem defined below.',
    whyItMatters: body.whyItMatters?.trim() || 'Custom low-level systems drill.',
    mathFormulas: Array.isArray(body.mathFormulas) ? body.mathFormulas : [],
    scene3D: body.scene3D ?? {
      type: 'thread-grid-3d',
      title: body.title.trim(),
      subtitle: 'Interactive visualizer sandbox',
      defaultParams: { blocks: 4, threadsPerBlock: 32, arrayLength: 112 },
      annotations: [],
    },
    language: body.language,
    starterCode: body.starterCode ?? '// TODO: Write your solution here\n',
    referenceSolution: body.referenceSolution ?? body.starterCode ?? '',
    hints: Array.isArray(body.hints) ? body.hints : ['Break the kernel down into indexing, math, and boundary checks.'],
    testCases: Array.isArray(body.testCases) && body.testCases.length > 0
      ? body.testCases
      : [
          {
            id: 'custom-complete',
            name: 'No remaining TODOs',
            description: 'Ensures placeholder TODO markers are removed.',
            forbiddenPatterns: ['TODO'],
          },
        ],
    extensions: body.extensions ?? {},
    isCustom: true,
  };

  const saved = saveCustomProblem(problem);
  res.status(201).json({ problem: saved });
});

app.delete('/api/problems/custom/:id', (req, res) => {
  const deleted = deleteCustomProblem(req.params.id);
  if (!deleted) {
    res.status(404).json({ error: 'Custom problem not found' });
    return;
  }
  res.json({ ok: true });
});

app.get('/api/state', (_req, res) => {
  res.json({
    stats: getUserStats(),
    progress: getAllProgress(),
    activeCommitment: getActiveCommitment(),
  });
});

app.post('/api/session/tick', (req, res) => {
  const body = req.body as { seconds?: number; problemId?: string } | undefined;
  const seconds = Number(body?.seconds ?? 0);
  if (!Number.isFinite(seconds) || seconds < 0) {
    res.status(400).json({ error: 'seconds must be a non-negative number' });
    return;
  }
  recordSessionTick(seconds, body?.problemId);
  res.json({ stats: getUserStats() });
});

app.put('/api/progress/:problemId', (req, res) => {
  const problemId = req.params.problemId;
  const body = req.body as {
    code?: string;
    status?: ProblemProgress['status'];
    notes?: string;
    addSeconds?: number;
  };
  const progress = updateProblemProgress(problemId, {
    code: body?.code,
    status: body?.status,
    notes: body?.notes,
    addSeconds: body?.addSeconds,
  });
  res.json({ progress, stats: getUserStats() });
});

app.post('/api/problem/:problemId/run', async (req, res) => {
  const problem = getProblemById(req.params.problemId, getCustomProblems());
  if (!problem) {
    res.status(404).json({ error: 'Problem not found' });
    return;
  }
  const code = typeof req.body?.code === 'string' ? req.body.code : '';
  const result = await runProblemCode(code, problem);

  const prev = getProgressById(problem.id);
  const nextStatus = result.passed
    ? 'completed'
    : prev.status === 'completed'
    ? 'completed'
    : 'in_progress';

  updateProblemProgress(problem.id, {
    code,
    status: nextStatus,
    incrementAttempts: true,
  });

  res.json(result);
});

app.post('/api/problem/:problemId/submit', async (req, res) => {
  const problem = getProblemById(req.params.problemId, getCustomProblems());
  if (!problem) {
    res.status(404).json({ error: 'Problem not found' });
    return;
  }
  const code = typeof req.body?.code === 'string' ? req.body.code : '';
  const forceComplete = Boolean(req.body?.forceComplete);

  const runResult = forceComplete
    ? {
        passed: true,
        executionMode:
          problem.language === 'cuda'
            ? ('cuda-semantic-verifier' as const)
            : problem.language === 'cpp'
              ? ('cpp-gpp-local' as const)
              : problem.track === 'triton'
                ? ('triton-semantic-verifier' as const)
                : ('python-local' as const),
        stdout: 'Submitted directly and marked completed (self-verified on non-CUDA hardware).',
        stderr: '',
        durationMs: 1,
        checks: [
          {
            name: 'Direct Submission',
            passed: true,
            detail: 'Solution saved to local SQLite database and marked completed.',
          },
        ],
      }
    : await runProblemCode(code, problem);

  const prev = getProgressById(problem.id);
  const nextStatus =
    forceComplete || runResult.passed
      ? 'completed'
      : prev.status === 'completed'
        ? 'completed'
        : 'in_progress';

  const progress = updateProblemProgress(problem.id, {
    code,
    status: nextStatus,
    incrementAttempts: true,
  });

  res.json({
    progress,
    stats: getUserStats(),
    runResult,
  });
});

app.post('/api/problem/:problemId/socratic', async (req, res) => {
  const problem = getProblemById(req.params.problemId, getCustomProblems());
  if (!problem) {
    res.status(404).json({ error: 'Problem not found' });
    return;
  }
  try {
    const body = req.body as SocraticTurnRequest;
    const result = await handleSocraticTurn(problem, {
      ...body,
      problemId: problem.id,
    });
    res.json(result);
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    res.status(500).json({ error: msg });
  }
});

app.get('/api/coach/status', (_req, res) => {
  res.json({
    config: getCoachConfig(),
    logs: getCoachLogs(30),
    schedulerInstalled: isSchedulerInstalled(),
  });
});

app.put('/api/coach/config', (req, res) => {
  const body = req.body ?? {};
  const config = updateCoachConfig({
    telegramBotToken: body.telegramBotToken,
    telegramChatId: body.telegramChatId,
    codexModel: body.codexModel,
    minDailyMinutes: body.minDailyMinutes !== undefined ? Number(body.minDailyMinutes) : undefined,
    cooldownHours: body.cooldownHours !== undefined ? Number(body.cooldownHours) : undefined,
    maxDailyAlerts: body.maxDailyAlerts !== undefined ? Number(body.maxDailyAlerts) : undefined,
    snoozeHours: body.snoozeHours !== undefined ? Number(body.snoozeHours) : undefined,
    intensity: body.intensity,
    pollAnonymous: body.pollAnonymous,
  });
  res.json({ config });
});

app.post('/api/coach/trigger', async (req, res) => {
  try {
    const dryRun = Boolean(req.body?.dryRun);
    const force = Boolean(req.body?.force);
    const outcome = await runStrictCoach({
      dryRun,
      force,
      triggerType: dryRun ? 'dry-run' : 'manual',
    });
    res.json({ result: outcome.result, log: outcome.log });
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    res.status(500).json({ error: msg });
  }
});

app.post('/api/coach/sync-telegram', async (_req, res) => {
  try {
    const syncResult = await syncTelegramVotes();
    res.json(syncResult);
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    res.status(500).json({ error: msg });
  }
});

app.listen(PORT, () => {
  console.log(`[low-level-forge] API listening on http://localhost:${PORT}`);
});
