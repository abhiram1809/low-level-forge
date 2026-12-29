import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Award,
  Brain,
  Check,
  Code2,
  Copy,
  Flame,
  GraduationCap,
  HelpCircle,
  Loader2,
  RotateCcw,
  Save,
  Send,
  ShieldAlert,
  Sparkles,
  Upload,
} from 'lucide-react';
import type {
  ProblemDefinition,
  SocraticMessage,
  SocraticPhase,
  SocraticSubskillState,
  SocraticTurnRequest,
  SocraticTurnResponse,
} from '@shared/types';
import {
  SOCRATIC_LEVEL_LABELS,
  getSocraticBlueprint,
  parseSocraticState,
  renderAsciiSkillMap,
  serializeSocraticState,
} from '@shared/socratic';
import { api } from '@/lib/api';

interface SocraticTutorPanelProps {
  problem: ProblemDefinition;
  editorCode: string;
  isOffline: boolean;
}

interface PersistedSocraticSession {
  phase: SocraticPhase;
  targetLevel: 4 | 5;
  difficultyBias: 'easier' | 'normal' | 'harder';
  activeSubskillId: string | null;
  failedAttemptsOnCurrent: number;
  subskills: SocraticSubskillState[];
  messages: SocraticMessage[];
  misconceptions: string[];
  lastEngine: 'codex-gpt-6-luna' | 'structured-socratic';
}

function storageKey(problemId: string): string {
  return `llf_socratic_v1_${problemId}`;
}

function createInitialSession(problem: ProblemDefinition): PersistedSocraticSession {
  const bp = getSocraticBlueprint(problem);
  return {
    phase: 'idle',
    targetLevel: 4,
    difficultyBias: 'normal',
    activeSubskillId: bp.subskills[0]?.id ?? null,
    failedAttemptsOnCurrent: 0,
    subskills: bp.subskills.map((s) => ({
      id: s.id,
      name: s.name,
      level: 0,
      checksPassed: 0,
      lastTestedTurn: 0,
    })),
    messages: [],
    misconceptions: [],
    lastEngine: 'structured-socratic',
  };
}

function loadSession(problem: ProblemDefinition): PersistedSocraticSession {
  try {
    const raw = localStorage.getItem(storageKey(problem.id));
    if (!raw) return createInitialSession(problem);
    const parsed = JSON.parse(raw) as Partial<PersistedSocraticSession>;
    const base = createInitialSession(problem);
    if (!Array.isArray(parsed.subskills) || parsed.subskills.length === 0) return base;
    return {
      ...base,
      ...parsed,
      subskills: parsed.subskills,
      messages: Array.isArray(parsed.messages) ? parsed.messages : [],
      misconceptions: Array.isArray(parsed.misconceptions) ? parsed.misconceptions : [],
    };
  } catch {
    return createInitialSession(problem);
  }
}

function scoreLocalAnswer(answer: string, expectedConcepts: string[]): number {
  const clean = answer.toLowerCase();
  if (clean.trim().length < 6) return 0;
  let hits = 0;
  for (const concept of expectedConcepts) {
    const toks = concept
      .toLowerCase()
      .split(/\s+/)
      .filter((t) => t.length >= 3);
    if (toks.length > 0 && toks.some((t) => clean.includes(t))) hits++;
  }
  return expectedConcepts.length > 0 ? hits / expectedConcepts.length : 0.5;
}

function runBrowserOfflineFallback(
  problem: ProblemDefinition,
  req: SocraticTurnRequest
): SocraticTurnResponse {
  const bp = getSocraticBlueprint(problem);
  const subskills = req.subskills.map((s) => ({ ...s }));
  const lower = req.userMessage.trim().toLowerCase();

  if (lower === 'show progress' || lower === '/progress') {
    return {
      tutorReply: renderAsciiSkillMap(bp.topicTitle, subskills, req.activeSubskillId, req.targetLevel),
      verdict: 'command',
      nextPhase: req.phase,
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
        bp.topicTitle,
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
  const activeSpec = bp.subskills.find((s) => s.id === activeState.id) ?? bp.subskills[0];

  if (req.phase === 'idle' || lower === '__start_diagnostic__') {
    const first = bp.subskills[0];
    return {
      tutorReply: `Starting Jane Street Socratic diagnostic (${bp.subskills.length} probing questions, one at a time — no lecturing until baseline is mapped).\n\n[Diagnostic 1/${bp.subskills.length} · ${first.name}]\n${first.diagnosticProbe.question}`,
      verdict: 'diagnostic',
      nextPhase: 'diagnostic',
      activeSubskillId: first.id,
      levelUpdates: [],
      failedAttemptsOnCurrent: 0,
      misconceptionNote: null,
      engine: 'structured-socratic',
    };
  }

  if (req.phase === 'diagnostic') {
    const score = scoreLocalAnswer(req.userMessage, activeSpec.diagnosticProbe.expectedConcepts);
    const placed = score >= 0.7 ? 3 : score >= 0.45 ? 2 : score >= 0.2 ? 1 : 0;
    const updates = [{ subskillId: activeState.id, newLevel: placed, deltaChecksPassed: 0 }];
    const nextIdx = currentIdx + 1;
    if (nextIdx < bp.subskills.length) {
      const nextSpec = bp.subskills[nextIdx];
      return {
        tutorReply: `Recorded (${activeSpec.name}: ${placed}/5).\n\n[Diagnostic ${nextIdx + 1}/${bp.subskills.length} · ${nextSpec.name}]\n${nextSpec.diagnosticProbe.question}`,
        verdict: 'diagnostic',
        nextPhase: 'diagnostic',
        activeSubskillId: nextSpec.id,
        levelUpdates: updates,
        failedAttemptsOnCurrent: 0,
        misconceptionNote: placed <= 1 ? `Diagnostic gap in ${activeSpec.name}` : null,
        engine: 'structured-socratic',
      };
    }

    const updated = subskills.map((s) => (s.id === activeState.id ? { ...s, level: placed } : s));
    const weakest = [...updated].sort((a, b) => a.level - b.level)[0];
    const wSpec = bp.subskills.find((s) => s.id === weakest.id) ?? bp.subskills[0];
    const drill = wSpec.drills[0] ?? wSpec.diagnosticProbe;
    return {
      tutorReply: `Diagnostic complete. Starting on your weakest subskill (${wSpec.name}).\n\n${renderAsciiSkillMap(
        bp.topicTitle,
        updated,
        weakest.id,
        req.targetLevel
      )}\n\n${drill.question}`,
      verdict: 'diagnostic',
      nextPhase: 'loop',
      activeSubskillId: weakest.id,
      levelUpdates: updates,
      failedAttemptsOnCurrent: 0,
      misconceptionNote: placed <= 1 ? `Diagnostic gap in ${activeSpec.name}` : null,
      engine: 'structured-socratic',
    };
  }

  const probe =
    req.phase === 'final_assessment'
      ? bp.finalAssessment[req.history.length % bp.finalAssessment.length] ?? activeSpec.drills[0]
      : activeSpec.drills[(activeState.level + Math.floor(req.history.length / 2)) % activeSpec.drills.length] ??
        activeSpec.diagnosticProbe;

  if (lower === 'just tell me' || lower === '/reveal') {
    return {
      tutorReply: `${probe.directExplanation}\n\nRe-test from another angle: ${probe.retestQuestion}`,
      verdict: 'revealed',
      nextPhase: req.phase,
      activeSubskillId: activeState.id,
      levelUpdates: [],
      failedAttemptsOnCurrent: 0,
      misconceptionNote: `Used 'just tell me' on ${activeSpec.name}`,
      engine: 'structured-socratic',
    };
  }

  const score = scoreLocalAnswer(req.userMessage, probe.expectedConcepts);
  if (score < 0.38) {
    const fails = req.failedAttemptsOnCurrent + 1;
    if (fails >= 3) {
      return {
        tutorReply: `${probe.directExplanation}\n\nNow prove you own it: ${probe.retestQuestion}`,
        verdict: 'revealed',
        nextPhase: req.phase,
        activeSubskillId: activeState.id,
        levelUpdates: [],
        failedAttemptsOnCurrent: 0,
        misconceptionNote: `Needed reveal on ${activeSpec.name}`,
        engine: 'structured-socratic',
      };
    }
    return {
      tutorReply: `Not quite — probe the exact constraint. ${probe.contradictionProbe}`,
      verdict: score >= 0.2 ? 'partial' : 'wrong',
      nextPhase: req.phase,
      activeSubskillId: activeState.id,
      levelUpdates: [],
      failedAttemptsOnCurrent: fails,
      misconceptionNote: null,
      engine: 'structured-socratic',
    };
  }

  if (req.phase === 'final_assessment') {
    return {
      tutorReply: `Mastery confirmed on ${bp.topicTitle}. Final skill map:\n\n${renderAsciiSkillMap(
        bp.topicTitle,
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

  if (activeState.checksPassed + 1 < 2) {
    return {
      tutorReply: `Defend that under pressure: ${probe.devilsAdvocateFollowup}`,
      verdict: 'devils_advocate',
      nextPhase: 'loop',
      activeSubskillId: activeState.id,
      levelUpdates: [{ subskillId: activeState.id, newLevel: activeState.level, deltaChecksPassed: 1 }],
      failedAttemptsOnCurrent: 0,
      misconceptionNote: null,
      engine: 'structured-socratic',
    };
  }

  const nextLevel = Math.min(req.targetLevel, activeState.level + 1);
  const projected = subskills.map((s) =>
    s.id === activeState.id ? { ...s, level: nextLevel, checksPassed: 0 } : s
  );
  const updates = [{ subskillId: activeState.id, newLevel: nextLevel, deltaChecksPassed: -activeState.checksPassed }];

  if (projected.every((s) => s.level >= req.targetLevel)) {
    const fp = bp.finalAssessment[0] ?? activeSpec.drills[0];
    return {
      tutorReply: `Verified — ${activeSpec.name} reaches ${nextLevel}/5. All subskills hit target; entering Final Mixed Assessment.\n\n${fp.question}`,
      verdict: 'correct',
      nextPhase: 'final_assessment',
      activeSubskillId: activeState.id,
      levelUpdates: updates,
      failedAttemptsOnCurrent: 0,
      misconceptionNote: null,
      engine: 'structured-socratic',
    };
  }

  const nextSub = [...projected]
    .filter((s) => s.level < req.targetLevel)
    .sort((a, b) => a.level - b.level)[0];
  const nSpec = bp.subskills.find((s) => s.id === nextSub.id) ?? bp.subskills[0];
  const nProbe = nSpec.drills[nextSub.level % nSpec.drills.length] ?? nSpec.diagnosticProbe;

  return {
    tutorReply: `Verified — ${activeSpec.name} moves to ${nextLevel}/5.\n\n[${nSpec.name}] ${nProbe.question}`,
    verdict: 'correct',
    nextPhase: 'loop',
    activeSubskillId: nextSub.id,
    levelUpdates: updates,
    failedAttemptsOnCurrent: 0,
    misconceptionNote: null,
    engine: 'structured-socratic',
  };
}

export function SocraticTutorPanel({
  problem,
  editorCode,
  isOffline,
}: SocraticTutorPanelProps) {
  const blueprint = useMemo(() => getSocraticBlueprint(problem), [problem]);
  const [session, setSession] = useState<PersistedSocraticSession>(() => loadSession(problem));
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [includeCode, setIncludeCode] = useState(false);
  const [showAsciiMap, setShowAsciiMap] = useState(false);
  const [showRules, setShowRules] = useState(false);
  const [showResumeBox, setShowResumeBox] = useState(false);
  const [resumeDraft, setResumeDraft] = useState('');
  const [copiedState, setCopiedState] = useState(false);

  const feedEndRef = useRef<HTMLDivElement>(null);

  // Reload session when switching problems
  useEffect(() => {
    setSession(loadSession(problem));
    setInput('');
    setShowResumeBox(false);
  }, [problem]);

  // Persist session to localStorage
  useEffect(() => {
    try {
      localStorage.setItem(storageKey(problem.id), JSON.stringify(session));
    } catch {
      // ignore storage errors
    }
  }, [problem.id, session]);

  useEffect(() => {
    feedEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [session.messages.length, loading]);

  const overallPct = useMemo(() => {
    const totalPossible = session.subskills.length * 5;
    if (totalPossible === 0) return 0;
    const sum = session.subskills.reduce((acc, s) => acc + s.level, 0);
    return Math.round((sum / totalPossible) * 100);
  }, [session.subskills]);

  const asciiMap = useMemo(
    () =>
      renderAsciiSkillMap(
        blueprint.topicTitle,
        session.subskills,
        session.activeSubskillId,
        session.targetLevel
      ),
    [blueprint.topicTitle, session.subskills, session.activeSubskillId, session.targetLevel]
  );

  const sendMessage = async (rawText: string, displayUserText?: string) => {
    const trimmed = rawText.trim();
    if (!trimmed || loading) return;

    // Handle "harder" / "easier" commands locally + inform tutor
    const lower = trimmed.toLowerCase();
    let nextBias = session.difficultyBias;
    if (lower === 'harder') nextBias = 'harder';
    if (lower === 'easier') nextBias = 'easier';

    // Handle "resume from:" inline
    if (lower.startsWith('resume from:')) {
      const parsed = parseSocraticState(trimmed.slice('resume from:'.length), session.subskills);
      if (parsed) {
        const nextFocus =
          [...parsed.subskills].sort((a, b) => a.level - b.level)[0]?.id ??
          session.subskills[0]?.id ??
          null;
        setSession((prev) => ({
          ...prev,
          phase: parsed.phase === 'idle' ? 'loop' : parsed.phase,
          targetLevel: parsed.targetLevel,
          subskills: parsed.subskills,
          misconceptions: parsed.misconceptions,
          activeSubskillId: nextFocus,
          messages: [
            ...prev.messages,
            {
              id: `sys-${Date.now()}`,
              role: 'system',
              content: `Restored Socratic state from snapshot. Continuing focus on subskill "${nextFocus}".`,
              timestamp: new Date().toISOString(),
              verdict: 'command',
            },
          ],
        }));
        setInput('');
        return;
      }
    }

    const userMsgObj: SocraticMessage | null =
      trimmed === '__start_diagnostic__'
        ? null
        : {
            id: `u-${Date.now()}`,
            role: 'user',
            content: displayUserText ?? trimmed,
            timestamp: new Date().toISOString(),
          };

    const nextMessages = userMsgObj ? [...session.messages, userMsgObj] : session.messages;
    if (userMsgObj) {
      setSession((prev) => ({
        ...prev,
        difficultyBias: nextBias,
        messages: nextMessages,
      }));
    }
    setInput('');
    setLoading(true);

    const requestPayload: SocraticTurnRequest = {
      problemId: problem.id,
      userMessage: trimmed,
      phase: session.phase,
      targetLevel: session.targetLevel,
      difficultyBias: nextBias,
      activeSubskillId: session.activeSubskillId,
      failedAttemptsOnCurrent: session.failedAttemptsOnCurrent,
      subskills: session.subskills,
      history: nextMessages
        .filter((m): m is SocraticMessage & { role: 'tutor' | 'user' } => m.role !== 'system')
        .slice(-12)
        .map((m) => ({ role: m.role, content: m.content })),
      userCode: includeCode ? editorCode : undefined,
      misconceptions: session.misconceptions,
    };

    try {
      let response: SocraticTurnResponse;
      if (isOffline) {
        response = runBrowserOfflineFallback(problem, requestPayload);
      } else {
        try {
          response = await api.socraticTurn(problem.id, requestPayload);
        } catch {
          response = runBrowserOfflineFallback(problem, requestPayload);
        }
      }

      setSession((prev) => {
        const updatedSubskills = prev.subskills.map((s) => {
          const upd = response.levelUpdates.find((u) => u.subskillId === s.id);
          if (!upd) return s;
          return {
            ...s,
            level: Math.max(0, Math.min(5, upd.newLevel)),
            checksPassed: Math.max(0, s.checksPassed + (upd.deltaChecksPassed ?? 0)),
            lastTestedTurn: prev.messages.length + 1,
          };
        });

        const nextMisconceptions =
          response.misconceptionNote && !prev.misconceptions.includes(response.misconceptionNote)
            ? [...prev.misconceptions.slice(-7), response.misconceptionNote]
            : prev.misconceptions;

        const tutorMsg: SocraticMessage = {
          id: `t-${Date.now()}`,
          role: 'tutor',
          content: response.tutorReply,
          timestamp: new Date().toISOString(),
          verdict: response.verdict,
          subskillId: response.activeSubskillId ?? undefined,
        };

        return {
          ...prev,
          phase: response.nextPhase,
          difficultyBias: nextBias,
          activeSubskillId: response.activeSubskillId,
          failedAttemptsOnCurrent: response.failedAttemptsOnCurrent,
          subskills: updatedSubskills,
          misconceptions: nextMisconceptions,
          lastEngine: response.engine,
          messages: [...nextMessages, tutorMsg],
        };
      });
    } finally {
      setLoading(false);
    }
  };

  const handleCopySaveState = () => {
    const serialized = serializeSocraticState(
      blueprint.topicTitle,
      problem.id,
      session.phase,
      session.targetLevel,
      session.subskills,
      session.misconceptions
    );
    navigator.clipboard?.writeText(serialized).catch(() => {});
    setCopiedState(true);
    window.setTimeout(() => setCopiedState(false), 1800);
    void sendMessage('save state');
  };

  const handleResumeApply = () => {
    if (!resumeDraft.trim()) return;
    void sendMessage(`resume from:\n${resumeDraft.trim()}`);
    setResumeDraft('');
    setShowResumeBox(false);
  };

  const handleReset = () => {
    if (
      session.messages.length > 0 &&
      !window.confirm('Reset your Socratic skill map and dialogue for this problem?')
    ) {
      return;
    }
    setSession(createInitialSession(problem));
  };

  const phaseBadge = () => {
    switch (session.phase) {
      case 'diagnostic':
        return 'border-amber-500/40 bg-amber-500/15 text-amber-300';
      case 'loop':
        return 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300';
      case 'review':
        return 'border-violet-500/40 bg-violet-500/15 text-violet-300';
      case 'final_assessment':
        return 'border-rose-500/40 bg-rose-500/15 text-rose-300';
      case 'mastered':
        return 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300';
      default:
        return 'border-slate-700 bg-slate-900 text-slate-400';
    }
  };

  const verdictBadge = (verdict?: SocraticMessage['verdict']) => {
    switch (verdict) {
      case 'correct':
        return { label: 'Verified', cls: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300' };
      case 'devils_advocate':
        return { label: "Devil's Advocate", cls: 'border-amber-500/40 bg-amber-500/15 text-amber-300' };
      case 'partial':
        return { label: 'Vague · Probe Deeper', cls: 'border-amber-500/40 bg-amber-500/15 text-amber-200' };
      case 'wrong':
        return { label: 'Contradiction Probe', cls: 'border-rose-500/40 bg-rose-500/15 text-rose-300' };
      case 'review_fail':
        return { label: 'Spaced Review Drop', cls: 'border-rose-500/45 bg-rose-500/20 text-rose-200' };
      case 'revealed':
        return { label: 'Revealed + Re-Test', cls: 'border-violet-500/40 bg-violet-500/15 text-violet-200' };
      case 'mastered':
        return { label: 'Mastered', cls: 'border-emerald-400/60 bg-emerald-500/25 text-emerald-100' };
      case 'diagnostic':
        return { label: 'Diagnostic', cls: 'border-sky-500/40 bg-sky-500/15 text-sky-300' };
      default:
        return null;
    }
  };

  return (
    <div className="flex h-full flex-col bg-[#070a12]">
      {/* Top Skill Map Header */}
      <div className="border-b border-slate-800/80 bg-[#090e1a] p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="flex h-7 w-7 items-center justify-center rounded-lg border border-amber-500/40 bg-amber-500/15 text-amber-300">
              <GraduationCap className="h-4 w-4" />
            </span>
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-xs font-bold text-slate-100">
                  Jane Street Socratic Tutor
                </h3>
                <span className={`rounded-full border px-2 py-0.5 font-mono text-[9px] font-semibold uppercase ${phaseBadge()}`}>
                  {session.phase.replace('_', ' ')}
                </span>
              </div>
              <p className="font-mono text-[10px] text-slate-400">
                No lecturing · 1 question at a time · 0–5 mastery · spaced review
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() =>
                setSession((prev) => ({
                  ...prev,
                  targetLevel: prev.targetLevel === 4 ? 5 : 4,
                }))
              }
              title="Toggle target mastery threshold (4/5 Independent vs 5/5 Full Edge-Case Mastery)"
              className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-[10px] font-semibold text-amber-200 hover:border-amber-500/50"
            >
              Target: {session.targetLevel}/5
            </button>
            <button
              type="button"
              onClick={() => setShowAsciiMap((v) => !v)}
              className={`rounded-lg border px-2 py-1 font-mono text-[10px] transition ${
                showAsciiMap
                  ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-200'
                  : 'border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200'
              }`}
            >
              ASCII
            </button>
            <button
              type="button"
              onClick={() => setShowRules((v) => !v)}
              title="Jane Street pedagogy rules"
              className="rounded-lg border border-slate-800 bg-slate-900 p-1 text-slate-400 hover:text-slate-200"
            >
              <HelpCircle className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={handleReset}
              title="Reset Socratic session"
              className="rounded-lg border border-slate-800 bg-slate-900 p-1 text-slate-400 hover:text-rose-300"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Collapsible Jane Street Pedagogy Rules */}
        {showRules && (
          <div className="rounded-xl border border-amber-500/25 bg-amber-950/15 p-3 text-[11px] leading-relaxed text-slate-300 space-y-1">
            <div className="font-mono text-[10px] font-bold uppercase tracking-wider text-amber-300">
              Jane Street Maieutic Protocol
            </div>
            <ul className="list-disc pl-4 space-y-0.5 text-slate-300">
              <li><strong>Diagnostic first:</strong> 4 probing questions place your 0–5 baseline before any teaching.</li>
              <li><strong>Earned levels:</strong> Advancing requires 2+ independent checks (including devil&apos;s-advocate defense).</li>
              <li><strong>No flattery or spoon-feeding:</strong> Wrong/vague answers trigger narrower contradiction probes; direct reveal only after 2–3 failed tries or <code className="text-amber-200">just tell me</code>.</li>
              <li><strong>Spaced review:</strong> Earlier subskills get re-tested unannounced; failing drops your level.</li>
              <li><strong>Final mixed assessment:</strong> Unlocks only when every subskill hits {session.targetLevel}/5.</li>
            </ul>
          </div>
        )}

        {/* Skill Map (Visual or Jane Street ASCII block bars) */}
        {showAsciiMap ? (
          <pre className="overflow-x-auto rounded-xl border border-slate-800 bg-[#050810] p-3 font-mono text-[10.5px] leading-relaxed text-emerald-300">
            {asciiMap}
          </pre>
        ) : (
          <div className="rounded-xl border border-slate-800/80 bg-[#060a14] p-3 space-y-2">
            <div className="flex items-center justify-between font-mono text-[10px]">
              <span className="text-slate-400">
                Subskill Mastery Map · <span className="text-slate-200">{blueprint.topicTitle}</span>
              </span>
              <span className="font-bold text-emerald-300">{overallPct}% overall</span>
            </div>

            <div className="space-y-1.5">
              {session.subskills.map((sub) => {
                const isFocus = sub.id === session.activeSubskillId && session.phase !== 'idle';
                const reachedTarget = sub.level >= session.targetLevel;
                const filled = sub.level * 2;
                const asciiBar = `${'█'.repeat(filled)}${'░'.repeat(10 - filled)}`;
                return (
                  <div
                    key={sub.id}
                    className={`flex items-center justify-between gap-2 rounded-lg px-2 py-1 text-[11px] transition ${
                      isFocus ? 'bg-cyan-500/10 ring-1 ring-cyan-500/35' : ''
                    }`}
                  >
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span
                        className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                          reachedTarget
                            ? 'bg-emerald-400'
                            : isFocus
                              ? 'bg-cyan-400 animate-pulse'
                              : 'bg-slate-600'
                        }`}
                      />
                      <span className="truncate font-medium text-slate-200">{sub.name}</span>
                      {isFocus && (
                        <span className="shrink-0 font-mono text-[9px] text-cyan-300">
                          ← focus
                        </span>
                      )}
                    </div>
                    <div className="flex shrink-0 items-center gap-2 font-mono text-[10px]">
                      <span
                        className={
                          reachedTarget
                            ? 'text-emerald-400'
                            : sub.level >= 2
                              ? 'text-cyan-400'
                              : 'text-slate-500'
                        }
                      >
                        [{asciiBar}]
                      </span>
                      <span className="w-6 text-right font-bold text-slate-200">
                        {sub.level}/5
                      </span>
                      <span className="hidden w-28 truncate text-right text-[9px] text-slate-500 xl:inline">
                        {SOCRATIC_LEVEL_LABELS[sub.level] ?? ''}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Main Conversation Area */}
      <div className="flex-1 overflow-y-auto p-4 space-y-3">
        {session.phase === 'idle' && session.messages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center max-w-md mx-auto space-y-4 py-6">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-amber-500/40 bg-amber-500/15 text-amber-300 shadow-[0_0_24px_rgba(245,158,11,0.16)]">
              <Brain className="h-6 w-6" />
            </div>

            <div className="space-y-1.5">
              <h4 className="text-sm font-bold text-slate-100">
                Want to actually master {problem.title}?
              </h4>
              <p className="text-xs leading-relaxed text-slate-400">
                {blueprint.coreMentalModel}
              </p>
              <p className="text-[11px] text-slate-500">
                Zero lecturing. The tutor starts with {blueprint.subskills.length} diagnostic probes (one question at a time), maps your 0–5 subskills, plays devil&apos;s advocate, and drills until you pass final assessment.
              </p>
            </div>

            <div className="flex flex-wrap items-center justify-center gap-2">
              <button
                type="button"
                onClick={() => void sendMessage('__start_diagnostic__')}
                disabled={loading}
                className="inline-flex items-center gap-1.5 rounded-xl border border-amber-400/60 bg-amber-500/20 px-4 py-2 text-xs font-bold text-amber-100 shadow-[0_0_20px_rgba(245,158,11,0.18)] transition hover:bg-amber-500/30"
              >
                <Sparkles className="h-3.5 w-3.5" />
                Start Diagnostic ({blueprint.subskills.length} Probes)
              </button>

              <button
                type="button"
                onClick={() => setShowResumeBox((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-300 hover:border-slate-600 hover:text-white"
              >
                <Upload className="h-3.5 w-3.5" />
                Resume Saved State
              </button>
            </div>

            {showResumeBox && (
              <div className="w-full space-y-2 rounded-xl border border-slate-800 bg-slate-950/80 p-3 text-left">
                <label className="block font-mono text-[10px] uppercase text-slate-400">
                  Paste Jane Street `save state` block
                </label>
                <textarea
                  rows={4}
                  value={resumeDraft}
                  onChange={(e) => setResumeDraft(e.target.value)}
                  placeholder="SOCRATIC_STATE v1 ..."
                  className="w-full rounded-lg border border-slate-800 bg-[#05080f] p-2 font-mono text-[11px] text-slate-200 focus:border-cyan-500/50 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={handleResumeApply}
                  className="rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/25"
                >
                  Restore &amp; Continue
                </button>
              </div>
            )}
          </div>
        ) : (
          <>
            {session.messages.map((msg) => {
              const badge = msg.role === 'tutor' ? verdictBadge(msg.verdict) : null;
              return (
                <div
                  key={msg.id}
                  className={`flex flex-col ${
                    msg.role === 'user' ? 'items-end' : 'items-start'
                  }`}
                >
                  <div
                    className={`max-w-[92%] rounded-2xl border px-3.5 py-2.5 text-xs leading-relaxed ${
                      msg.role === 'user'
                        ? 'border-cyan-500/35 bg-cyan-950/35 text-cyan-50'
                        : msg.role === 'system'
                          ? 'border-slate-700 bg-slate-900/70 font-mono text-[11px] text-slate-300'
                          : 'border-slate-800 bg-slate-900/80 text-slate-100'
                    }`}
                  >
                    {msg.role === 'tutor' && (
                      <div className="mb-1.5 flex flex-wrap items-center gap-1.5">
                        <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-amber-300">
                          Socratic Tutor
                        </span>
                        {badge && (
                          <span
                            className={`rounded-full border px-2 py-0.2 font-mono text-[9px] font-semibold ${badge.cls}`}
                          >
                            {badge.label}
                          </span>
                        )}
                      </div>
                    )}
                    <div className="whitespace-pre-wrap font-sans">{msg.content}</div>
                  </div>
                </div>
              );
            })}

            {loading && (
              <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs text-amber-200 w-fit">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>Evaluating reasoning strictly…</span>
              </div>
            )}

            {session.phase === 'mastered' && (
              <div className="rounded-2xl border border-emerald-500/45 bg-emerald-950/30 p-3.5 flex items-center gap-3">
                <Award className="h-6 w-6 shrink-0 text-emerald-400" />
                <div className="text-xs text-emerald-100">
                  <strong>Mastery Certified!</strong> You cleared every subskill to {session.targetLevel}/5 and passed the final mixed assessment.
                </div>
              </div>
            )}

            <div ref={feedEndRef} />
          </>
        )}
      </div>

      {/* Quick Commands + Answer Input */}
      {session.phase !== 'idle' && (
        <div className="border-t border-slate-800/80 bg-[#090e1a] p-3 space-y-2">
          {/* Built-in Jane Street command chips */}
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex flex-wrap items-center gap-1">
              <button
                type="button"
                onClick={() => void sendMessage('show progress')}
                disabled={loading}
                className="rounded-md border border-slate-800 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-300 hover:border-slate-700 hover:text-white"
              >
                show progress
              </button>
              <button
                type="button"
                onClick={() => void sendMessage('harder')}
                disabled={loading}
                className={`rounded-md border px-2 py-0.5 font-mono text-[10px] ${
                  session.difficultyBias === 'harder'
                    ? 'border-rose-500/40 bg-rose-500/15 text-rose-200'
                    : 'border-slate-800 bg-slate-900 text-slate-300 hover:text-white'
                }`}
              >
                harder
              </button>
              <button
                type="button"
                onClick={() => void sendMessage('easier')}
                disabled={loading}
                className={`rounded-md border px-2 py-0.5 font-mono text-[10px] ${
                  session.difficultyBias === 'easier'
                    ? 'border-sky-500/40 bg-sky-500/15 text-sky-200'
                    : 'border-slate-800 bg-slate-900 text-slate-300 hover:text-white'
                }`}
              >
                easier
              </button>
              <button
                type="button"
                onClick={() => void sendMessage('just tell me')}
                disabled={loading}
                className="inline-flex items-center gap-1 rounded-md border border-violet-500/35 bg-violet-500/10 px-2 py-0.5 font-mono text-[10px] text-violet-200 hover:bg-violet-500/20"
              >
                <ShieldAlert className="h-2.5 w-2.5" />
                just tell me
              </button>
              <button
                type="button"
                onClick={handleCopySaveState}
                disabled={loading}
                className="inline-flex items-center gap-1 rounded-md border border-slate-800 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-300 hover:text-white"
              >
                {copiedState ? (
                  <>
                    <Check className="h-2.5 w-2.5 text-emerald-400" />
                    copied
                  </>
                ) : (
                  <>
                    <Save className="h-2.5 w-2.5" />
                    save state
                  </>
                )}
              </button>
            </div>

            <label className="inline-flex cursor-pointer items-center gap-1.5 font-mono text-[10px] text-slate-400 hover:text-slate-200">
              <input
                type="checkbox"
                checked={includeCode}
                onChange={(e) => setIncludeCode(e.target.checked)}
                className="rounded border-slate-700 bg-slate-900 accent-cyan-400"
              />
              <Code2 className="h-3 w-3 text-cyan-400" />
              <span>Grill my code</span>
            </label>
          </div>

          {/* Input box */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void sendMessage(input);
            }}
            className="flex items-end gap-2"
          >
            <textarea
              rows={2}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  void sendMessage(input);
                }
              }}
              placeholder="Reason out loud, predict the outcome, or defend your answer… (Enter to submit)"
              className="flex-1 resize-none rounded-xl border border-slate-800 bg-[#050811] px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-amber-500/50 focus:outline-none"
            />
            <button
              type="submit"
              disabled={loading || !input.trim()}
              className="inline-flex h-10 items-center justify-center gap-1.5 rounded-xl border border-amber-400/50 bg-amber-500/20 px-3.5 text-xs font-bold text-amber-100 transition hover:bg-amber-500/30 disabled:opacity-45"
            >
              <Send className="h-3.5 w-3.5" />
            </button>
          </form>

          <div className="flex items-center justify-between font-mono text-[9.5px] text-slate-500">
            <span>
              Engine:{' '}
              <strong className="text-slate-300">
                {session.lastEngine === 'codex-gpt-6-luna'
                  ? 'Codex GPT-6 Luna (Live Jane Street Socratic)'
                  : 'Structured Jane Street Socratic Engine'}
              </strong>
            </span>
            {session.misconceptions.length > 0 && (
              <span className="inline-flex items-center gap-1 text-amber-400/80">
                <AlertTriangle className="h-2.5 w-2.5" />
                {session.misconceptions.length} tracked gap(s)
              </span>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
