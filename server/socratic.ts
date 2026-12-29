import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type {
  ProblemDefinition,
  SocraticPhase,
  SocraticProbe,
  SocraticSubskillSpec,
  SocraticSubskillState,
  SocraticTurnRequest,
  SocraticTurnResponse,
} from '../shared/types.ts';
import {
  getSocraticBlueprint,
  renderAsciiSkillMap,
  serializeSocraticState,
} from '../shared/socratic.ts';
import { getCoachConfig } from './db.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');
const SCHEMA_PATH = path.join(__dirname, 'socratic-schema.json');

function buildJaneStreetSystemPrompt(
  problem: ProblemDefinition,
  req: SocraticTurnRequest
): string {
  const blueprint = getSocraticBlueprint(problem);
  const mapAscii = renderAsciiSkillMap(
    blueprint.topicTitle,
    req.subskills,
    req.activeSubskillId,
    req.targetLevel
  );

  const subskillRef = blueprint.subskills
    .map(
      (s, i) =>
        `${i + 1}. id="${s.id}" | name="${s.name}" | goal="${s.shortGoal}" | sample_probes=[${[
          s.diagnosticProbe.question,
          ...s.drills.map((d) => d.question),
        ]
          .slice(0, 3)
          .join(' ; ')}]`
    )
    .join('\n');

  const recentHistory = req.history
    .slice(-10)
    .map((m) => `${m.role === 'tutor' ? 'TUTOR' : 'LEARNER'}: ${m.content}`)
    .join('\n');

  const codeSnippet =
    req.userCode && req.userCode.trim().length > 0
      ? `\nLearner's current editor code (${problem.language}):\n\`\`\`\n${req.userCode.slice(0, 1800)}\n\`\`\`\n`
      : '';

  return [
    `You are the **Jane Street Socratic Tutor** embedded inside Low-Level Forge.`,
    `Follow Jane Street's maieutic (Socratic) method strictly:`,
    `- NEVER lecture or spoon-feed answers. Teach primarily by asking ONE targeted question at a time.`,
    `- End tutorReply IMMEDIATELY after the single question. Do not add hints, examples, or answer previews after it.`,
    `- Prefer questions that force the learner to: predict an outcome, explain why, find the flaw in a plausible-but-wrong claim, apply an idea to a new case, or connect two ideas.`,
    `- NEVER flatter ("Not quite — why would X happen if Y were true?" beats "Great try!").`,
    `- A vague or partially-correct answer is NOT correct. Probe until you know they genuinely understand. Do not credit unstated insight.`,
    `- When wrong (failedAttemptsOnCurrent < 2): do NOT give the answer. Ask a narrower question exposing the contradiction and increment failedAttemptsOnCurrent.`,
    `- Only give a concise 2-3 sentence direct explanation after 2-3 failed attempts OR if the learner explicitly typed "just tell me" — and immediately re-test the same idea from a different angle in the same reply.`,
    `- When right: occasionally play devil's advocate ("Are you sure? What about X?") with verdict="devils_advocate" before raising their level.`,
    `- Levels (0-5) are earned, not given: raise a subskill level ONLY after 2+ independent checks (deltaChecksPassed=+1). On diagnostic phase, probe each subskill briefly then place starting levels 0..3 and enter phase="loop".`,
    `- Interleave unannounced spaced review of earlier subskills; if they fail a review, lower that subskill level by 1 (verdict="review_fail").`,
    `- Mastery ends only when all subskills >= targetLevel (${req.targetLevel}/5) AND they pass a final mixed integrative assessment.`,
    ``,
    `Problem: ${problem.title} [${problem.track.toUpperCase()} Tier ${problem.tier}]`,
    `Core Mental Model: ${blueprint.coreMentalModel}`,
    `Current Phase: ${req.phase} | Target Level: ${req.targetLevel}/5 | Difficulty Bias: ${req.difficultyBias} | Failed Attempts on Current Question: ${req.failedAttemptsOnCurrent}`,
    `Active Subskill ID: ${req.activeSubskillId ?? 'none'}`,
    `Known Misconceptions: ${req.misconceptions.length > 0 ? req.misconceptions.join(' ; ') : 'none yet'}`,
    ``,
    `Current Skill Map:`,
    mapAscii,
    ``,
    `Subskill Reference Blueprint:`,
    subskillRef,
    codeSnippet,
    `Recent Conversation:`,
    recentHistory || '(Session just starting)',
    ``,
    `Latest Learner Message: ${req.userMessage}`,
    ``,
    `Return ONLY valid JSON matching the output schema. Use exact subskillId values from the blueprint above.`,
  ].join('\n');
}

function invokeCodexSocratic(prompt: string, model: string): Promise<SocraticTurnResponse> {
  return new Promise((resolve, reject) => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llf-socratic-'));
    const outFile = path.join(tmpDir, 'out.json');
    const codexBin = process.env.CODEX_BIN || 'codex';
    const args = [
      'exec',
      '-m',
      model,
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

    const child = spawn(codexBin, args, {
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
        reject(new Error('Socratic codex exec timed out'));
      }
    }, 35_000);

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
          throw new Error(`codex exited ${code}: ${stderr.trim().slice(0, 200)}`);
        }
        const raw = fs.readFileSync(outFile, 'utf8').trim();
        const parsed = JSON.parse(raw);
        if (typeof parsed.tutorReply !== 'string' || !parsed.tutorReply.trim()) {
          throw new Error('Empty tutorReply');
        }
        resolve({
          tutorReply: parsed.tutorReply.trim(),
          verdict: parsed.verdict,
          nextPhase: parsed.nextPhase,
          activeSubskillId: parsed.activeSubskillId ?? null,
          levelUpdates: Array.isArray(parsed.levelUpdates) ? parsed.levelUpdates : [],
          failedAttemptsOnCurrent: Number(parsed.failedAttemptsOnCurrent) || 0,
          misconceptionNote: parsed.misconceptionNote ?? null,
          engine: 'codex-gpt-6-luna',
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

function scoreConceptCoverage(answer: string, expectedConcepts: string[]): number {
  const clean = answer.toLowerCase();
  if (clean.trim().length < 6) return 0;
  let hits = 0;
  for (const concept of expectedConcepts) {
    const tokens = concept
      .toLowerCase()
      .split(/\s+/)
      .filter((t) => t.length >= 3);
    if (tokens.length === 0) continue;
    const matched = tokens.some((tok) => clean.includes(tok));
    if (matched) hits++;
  }
  return expectedConcepts.length > 0 ? hits / expectedConcepts.length : 0.5;
}

function pickProbeForSubskill(spec: SocraticSubskillSpec, level: number, turnCount: number): SocraticProbe {
  if (spec.drills.length === 0) return spec.diagnosticProbe;
  const idx = Math.min(spec.drills.length - 1, Math.floor((level + turnCount) % spec.drills.length));
  return spec.drills[idx];
}

function runStructuredSocraticFallback(
  problem: ProblemDefinition,
  req: SocraticTurnRequest
): SocraticTurnResponse {
  const blueprint = getSocraticBlueprint(problem);
  const subskills = req.subskills.map((s) => ({ ...s }));
  const msg = req.userMessage.trim();
  const lower = msg.toLowerCase();

  // Built-in Jane Street commands (instant local handling)
  if (lower === 'show progress' || lower === '/progress') {
    return {
      tutorReply: renderAsciiSkillMap(
        blueprint.topicTitle,
        subskills,
        req.activeSubskillId,
        req.targetLevel
      ),
      verdict: 'command',
      nextPhase: req.phase === 'idle' ? 'diagnostic' : req.phase,
      activeSubskillId: req.activeSubskillId,
      levelUpdates: [],
      failedAttemptsOnCurrent: req.failedAttemptsOnCurrent,
      misconceptionNote: null,
      engine: 'structured-socratic',
    };
  }

  if (lower === 'save state' || lower === '/save') {
    return {
      tutorReply: serializeSocraticState(
        blueprint.topicTitle,
        problem.id,
        req.phase,
        req.targetLevel,
        subskills,
        req.misconceptions
      ),
      verdict: 'command',
      nextPhase: req.phase,
      activeSubskillId: req.activeSubskillId,
      levelUpdates: [],
      failedAttemptsOnCurrent: req.failedAttemptsOnCurrent,
      misconceptionNote: null,
      engine: 'structured-socratic',
    };
  }

  const currentIdx = Math.max(
    0,
    subskills.findIndex((s) => s.id === req.activeSubskillId)
  );
  const activeState = subskills[currentIdx] ?? subskills[0];
  const activeSpec =
    blueprint.subskills.find((s) => s.id === activeState.id) ?? blueprint.subskills[0];

  // Starting diagnostic
  if (req.phase === 'idle' || lower === '__start_diagnostic__') {
    const first = blueprint.subskills[0];
    return {
      tutorReply: `We'll run a quick ${blueprint.subskills.length}-question diagnostic (one question at a time, no teaching yet) to map your baseline across ${blueprint.topicTitle}.\n\n[Diagnostic 1/${blueprint.subskills.length} · ${first.name}]\n${first.diagnosticProbe.question}`,
      verdict: 'diagnostic',
      nextPhase: 'diagnostic',
      activeSubskillId: first.id,
      levelUpdates: [],
      failedAttemptsOnCurrent: 0,
      misconceptionNote: null,
      engine: 'structured-socratic',
    };
  }

  // Diagnostic phase: step through each subskill once to place starting level (0..3)
  if (req.phase === 'diagnostic') {
    const score = scoreConceptCoverage(msg, activeSpec.diagnosticProbe.expectedConcepts);
    const placedLevel = score >= 0.7 ? 3 : score >= 0.45 ? 2 : score >= 0.2 ? 1 : 0;
    const updates = [{ subskillId: activeState.id, newLevel: placedLevel, deltaChecksPassed: 0 }];
    const nextIdx = currentIdx + 1;

    if (nextIdx < blueprint.subskills.length) {
      const nextSpec = blueprint.subskills[nextIdx];
      return {
        tutorReply: `Noted (${activeSpec.name} baseline: ${placedLevel}/5).\n\n[Diagnostic ${nextIdx + 1}/${blueprint.subskills.length} · ${nextSpec.name}]\n${nextSpec.diagnosticProbe.question}`,
        verdict: 'diagnostic',
        nextPhase: 'diagnostic',
        activeSubskillId: nextSpec.id,
        levelUpdates: updates,
        failedAttemptsOnCurrent: 0,
        misconceptionNote:
          placedLevel <= 1 ? `Baseline gap in ${activeSpec.name}` : null,
        engine: 'structured-socratic',
      };
    }

    // Diagnostic complete -> find weakest subskill to start the teaching loop
    const updatedMap = subskills.map((s) =>
      s.id === activeState.id ? { ...s, level: placedLevel } : s
    );
    const weakest = [...updatedMap].sort((a, b) => a.level - b.level)[0];
    const weakestSpec =
      blueprint.subskills.find((s) => s.id === weakest.id) ?? blueprint.subskills[0];
    const firstDrill = pickProbeForSubskill(weakestSpec, weakest.level, req.history.length);
    const ascii = renderAsciiSkillMap(
      blueprint.topicTitle,
      updatedMap,
      weakest.id,
      req.targetLevel
    );

    return {
      tutorReply: `Diagnostic complete. Starting on your lowest subskill: ${weakestSpec.name}.\n\n${ascii}\n\n${firstDrill.question}`,
      verdict: 'diagnostic',
      nextPhase: 'loop',
      activeSubskillId: weakest.id,
      levelUpdates: updates,
      failedAttemptsOnCurrent: 0,
      misconceptionNote:
        placedLevel <= 1 ? `Baseline gap in ${activeSpec.name}` : null,
      engine: 'structured-socratic',
    };
  }

  // Active drill probe for loop / review / final assessment
  const activeProbe: SocraticProbe =
    req.phase === 'final_assessment'
      ? blueprint.finalAssessment[req.history.length % blueprint.finalAssessment.length] ??
        activeSpec.drills[0]
      : pickProbeForSubskill(activeSpec, activeState.level, Math.floor(req.history.length / 2));

  // Explicit "just tell me" override
  if (lower === 'just tell me' || lower === '/reveal') {
    return {
      tutorReply: `${activeProbe.directExplanation}\n\nNow verify it from a fresh angle: ${activeProbe.retestQuestion}`,
      verdict: 'revealed',
      nextPhase: req.phase,
      activeSubskillId: activeState.id,
      levelUpdates: [],
      failedAttemptsOnCurrent: 0,
      misconceptionNote: `Requested direct reveal on ${activeSpec.name}`,
      engine: 'structured-socratic',
    };
  }

  const coverage = scoreConceptCoverage(msg, activeProbe.expectedConcepts);

  // Wrong or vague answer
  if (coverage < 0.38) {
    const nextFails = req.failedAttemptsOnCurrent + 1;
    if (req.phase === 'review') {
      const lowered = Math.max(0, activeState.level - 1);
      return {
        tutorReply: `That didn't hold up on spaced review — dropping ${activeSpec.name} back to ${lowered}/5. ${activeProbe.contradictionProbe}`,
        verdict: 'review_fail',
        nextPhase: 'loop',
        activeSubskillId: activeState.id,
        levelUpdates: [{ subskillId: activeState.id, newLevel: lowered, deltaChecksPassed: -1 }],
        failedAttemptsOnCurrent: 1,
        misconceptionNote: `Failed spaced review on ${activeSpec.name}`,
        engine: 'structured-socratic',
      };
    }

    if (nextFails >= 3) {
      return {
        tutorReply: `${activeProbe.directExplanation}\n\nDon't just nod — prove you own it now: ${activeProbe.retestQuestion}`,
        verdict: 'revealed',
        nextPhase: req.phase,
        activeSubskillId: activeState.id,
        levelUpdates: [],
        failedAttemptsOnCurrent: 0,
        misconceptionNote: `Needed scaffolded reveal on ${activeSpec.name}`,
        engine: 'structured-socratic',
      };
    }

    return {
      tutorReply:
        nextFails === 1
          ? `Not quite — that misses a load-bearing constraint. ${activeProbe.contradictionProbe}`
          : `Still vague — be precise about the mechanism. ${activeProbe.contradictionProbe}`,
      verdict: coverage >= 0.2 ? 'partial' : 'wrong',
      nextPhase: req.phase,
      activeSubskillId: activeState.id,
      levelUpdates: [],
      failedAttemptsOnCurrent: nextFails,
      misconceptionNote: null,
      engine: 'structured-socratic',
    };
  }

  // Strong answer! Check if final assessment
  if (req.phase === 'final_assessment') {
    return {
      tutorReply: `Passed final integrative assessment for ${blueprint.topicTitle}. Every subskill reached ${req.targetLevel}/5 under adversarial probing.\n\n${renderAsciiSkillMap(
        blueprint.topicTitle,
        subskills,
        null,
        req.targetLevel
      )}`,
      verdict: 'mastered',
      nextPhase: 'mastered',
      activeSubskillId: null,
      levelUpdates: [],
      failedAttemptsOnCurrent: 0,
      misconceptionNote: null,
      engine: 'structured-socratic',
    };
  }

  // Play devil's advocate on first independent pass before raising level (Jane Street 2-check rule)
  const nextChecks = activeState.checksPassed + 1;
  if (nextChecks < 2) {
    return {
      tutorReply: `Hold on — defend that under pressure: ${activeProbe.devilsAdvocateFollowup}`,
      verdict: 'devils_advocate',
      nextPhase: 'loop',
      activeSubskillId: activeState.id,
      levelUpdates: [
        { subskillId: activeState.id, newLevel: activeState.level, deltaChecksPassed: 1 },
      ],
      failedAttemptsOnCurrent: 0,
      misconceptionNote: null,
      engine: 'structured-socratic',
    };
  }

  // Earned level-up!
  const newLevel = Math.min(req.targetLevel, activeState.level + 1);
  const updates = [
    { subskillId: activeState.id, newLevel, deltaChecksPassed: -activeState.checksPassed },
  ];
  const projected = subskills.map((s) =>
    s.id === activeState.id ? { ...s, level: newLevel, checksPassed: 0 } : s
  );

  // Check if all subskills hit targetLevel -> enter Final Assessment
  const allAtTarget = projected.every((s) => s.level >= req.targetLevel);
  if (allAtTarget) {
    const finalProbe = blueprint.finalAssessment[0] ?? activeSpec.drills[0];
    return {
      tutorReply: `Solid — ${activeSpec.name} advances to ${newLevel}/5. All subskills reached ${req.targetLevel}/5, so we enter Final Mixed Assessment.\n\n${finalProbe.question}`,
      verdict: 'correct',
      nextPhase: 'final_assessment',
      activeSubskillId: activeState.id,
      levelUpdates: updates,
      failedAttemptsOnCurrent: 0,
      misconceptionNote: null,
      engine: 'structured-socratic',
    };
  }

  // Interleave unannounced spaced review every ~4 turns if another subskill has level >= 2
  const reviewCandidate = projected.find(
    (s) => s.id !== activeState.id && s.level >= 2 && req.history.length > 0 && req.history.length % 6 === 0
  );
  if (reviewCandidate) {
    const revSpec =
      blueprint.subskills.find((s) => s.id === reviewCandidate.id) ?? blueprint.subskills[0];
    const revProbe = pickProbeForSubskill(revSpec, reviewCandidate.level, req.history.length + 1);
    return {
      tutorReply: `Verified — ${activeSpec.name} advances to ${newLevel}/5.\n\nQuick check on ${revSpec.name}: ${revProbe.question}`,
      verdict: 'correct',
      nextPhase: 'review',
      activeSubskillId: revSpec.id,
      levelUpdates: updates,
      failedAttemptsOnCurrent: 0,
      misconceptionNote: null,
      engine: 'structured-socratic',
    };
  }

  // Pick next lowest subskill below target
  const nextSubskill = [...projected]
    .filter((s) => s.level < req.targetLevel)
    .sort((a, b) => a.level - b.level)[0];
  const nextSpec =
    blueprint.subskills.find((s) => s.id === nextSubskill.id) ?? blueprint.subskills[0];
  const nextProbe = pickProbeForSubskill(nextSpec, nextSubskill.level, req.history.length + 1);

  return {
    tutorReply: `Verified — ${activeSpec.name} moves up to ${newLevel}/5.\n\n[${nextSpec.name}] ${nextProbe.question}`,
    verdict: 'correct',
    nextPhase: 'loop',
    activeSubskillId: nextSpec.id,
    levelUpdates: updates,
    failedAttemptsOnCurrent: 0,
    misconceptionNote: null,
    engine: 'structured-socratic',
  };
}

export async function handleSocraticTurn(
  problem: ProblemDefinition,
  req: SocraticTurnRequest
): Promise<SocraticTurnResponse> {
  const lower = req.userMessage.trim().toLowerCase();

  // Instant deterministic commands & diagnostic kick-off don't need an LLM round-trip
  if (
    req.phase === 'idle' ||
    lower === '__start_diagnostic__' ||
    lower === 'show progress' ||
    lower === '/progress' ||
    lower === 'save state' ||
    lower === '/save'
  ) {
    return runStructuredSocraticFallback(problem, req);
  }

  try {
    const cfg = getCoachConfig();
    const prompt = buildJaneStreetSystemPrompt(problem, req);
    return await invokeCodexSocratic(prompt, cfg.codexModel || 'gpt-6-luna');
  } catch {
    return runStructuredSocraticFallback(problem, req);
  }
}
