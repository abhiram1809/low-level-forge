import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  BookOpen,
  Box,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Code2,
  Copy,
  Eye,
  EyeOff,
  GitBranch,
  GraduationCap,
  Lightbulb,
  Loader2,
  Play,
  RotateCcw,
  Save,
  Send,
  Sigma,
  Sparkles,
  Terminal,
  TrendingUp,
  XCircle,
  Zap,
} from 'lucide-react';
import type { CodeRunResult, ProblemDefinition, ProblemProgress } from '@shared/types';
import { getLearningGuide } from '@shared/guides';
import { Scene3DViewport } from '@/components/visualizer3d';
import { CodeEditor, EditorThemePicker } from './CodeEditor';
import {
  type EditorThemeId,
  loadStoredEditorTheme,
  saveStoredEditorTheme,
} from './editorThemes';
import { InteractiveLearningAnim } from './InteractiveLearningAnim';
import { LearningGuideSection } from './LearningGuideSection';
import { MathBlock } from './MathBlock';
import { SocraticTutorPanel } from './SocraticTutorPanel';
import {
  DIFFICULTY_META,
  TRACK_STYLES,
  formatMinutesLabel,
  getExecutionModeLabel,
  getLanguageLabel,
} from './trackTheme';

interface ProblemWorkspaceProps {
  problem: ProblemDefinition;
  allProblems: ProblemDefinition[];
  progress: Record<string, ProblemProgress>;
  isOffline: boolean;
  onBack: () => void;
  onSelectProblem: (problemId: string) => void;
  onSaveProgress: (
    problemId: string,
    payload: { code?: string; status?: ProblemProgress['status']; notes?: string }
  ) => Promise<void>;
  onRunCode: (problemId: string, code: string) => Promise<CodeRunResult>;
  onSubmitCode: (
    problemId: string,
    code: string,
    forceComplete?: boolean
  ) => Promise<CodeRunResult>;
}

type LeftTab = 'brief' | '3d' | 'socratic' | 'notes';

export function ProblemWorkspace({
  problem,
  allProblems,
  progress,
  isOffline,
  onBack,
  onSelectProblem,
  onSaveProgress,
  onRunCode,
  onSubmitCode,
}: ProblemWorkspaceProps) {
  const entry = progress[problem.id];
  const initialCode = entry?.lastCode ?? problem.starterCode;

  const [leftTab, setLeftTab] = useState<LeftTab>('brief');
  const [code, setCode] = useState(initialCode);
  const [notes, setNotes] = useState(entry?.notes ?? '');
  const [saveState, setSaveState] = useState<'idle' | 'saving' | 'saved' | 'error'>('idle');
  const [notesSaveState, setNotesSaveState] = useState<'idle' | 'saving' | 'saved'>('idle');
  const [showSolution, setShowSolution] = useState(false);
  const [solutionCopied, setSolutionCopied] = useState(false);
  const [revealedHints, setRevealedHints] = useState(0);
  const [running, setRunning] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [runResult, setRunResult] = useState<CodeRunResult | null>(null);
  const [consoleOpen, setConsoleOpen] = useState(true);
  const [consoleTab, setConsoleTab] = useState<'checks' | 'output'>('checks');
  const [splitPct, setSplitPct] = useState(46);
  const [editorTheme, setEditorTheme] = useState<EditorThemeId>(() => loadStoredEditorTheme());

  const splitContainerRef = useRef<HTMLDivElement>(null);
  const isDraggingRef = useRef(false);
  const lastSavedCodeRef = useRef(initialCode);
  const activeProblemIdRef = useRef(problem.id);

  // Sync local state when switching problems
  useEffect(() => {
    activeProblemIdRef.current = problem.id;
    const nextEntry = progress[problem.id];
    const nextCode = nextEntry?.lastCode ?? problem.starterCode;
    setCode(nextCode);
    lastSavedCodeRef.current = nextCode;
    setNotes(nextEntry?.notes ?? '');
    setShowSolution(false);
    setRevealedHints(0);
    setRunResult(null);
    setSaveState('idle');
    setNotesSaveState('idle');
    setConsoleTab('checks');
    // Intentionally reset only when problem.id changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [problem.id]);

  // Debounced code auto-save (900ms)
  useEffect(() => {
    if (showSolution) return;
    if (code === lastSavedCodeRef.current) return;
    setSaveState('saving');
    const targetId = problem.id;
    const snapshot = code;
    const timer = window.setTimeout(async () => {
      try {
        await onSaveProgress(targetId, {
          code: snapshot,
          status:
            progress[targetId]?.status === 'completed' ? 'completed' : 'in_progress',
        });
        if (activeProblemIdRef.current === targetId) {
          lastSavedCodeRef.current = snapshot;
          setSaveState('saved');
        }
      } catch {
        if (activeProblemIdRef.current === targetId) {
          setSaveState('error');
        }
      }
    }, 900);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [code, problem.id, showSolution]);

  // Draggable split divider (desktop)
  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!isDraggingRef.current || !splitContainerRef.current) return;
      const rect = splitContainerRef.current.getBoundingClientRect();
      const next = ((e.clientX - rect.left) / rect.width) * 100;
      setSplitPct(Math.max(30, Math.min(68, next)));
    };
    const onUp = () => {
      isDraggingRef.current = false;
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, []);

  const startDragSplit = () => {
    isDraggingRef.current = true;
    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';
  };

  const problemMap = useMemo(() => {
    const map = new Map<string, ProblemDefinition>();
    for (const p of allProblems) map.set(p.id, p);
    return map;
  }, [allProblems]);

  const prerequisiteProblems = useMemo(
    () =>
      problem.prerequisites
        .map((id) => problemMap.get(id))
        .filter((p): p is ProblemDefinition => Boolean(p)),
    [problem.prerequisites, problemMap]
  );

  const unlockedDependents = useMemo(
    () => allProblems.filter((p) => p.prerequisites.includes(problem.id)),
    [allProblems, problem.id]
  );

  const st = TRACK_STYLES[problem.track];
  const diff = DIFFICULTY_META[problem.difficulty];
  const status = entry?.status ?? 'not_started';
  const isCompleted = status === 'completed';

  const displayedCode = showSolution ? problem.referenceSolution : code;
  const indentUnit = problem.language === 'python' ? '    ' : '  ';

  const handleThemeChange = (next: EditorThemeId) => {
    setEditorTheme(next);
    saveStoredEditorTheme(next);
  };

  const handleRun = async () => {
    const codeToRun = code;
    setRunning(true);
    setConsoleOpen(true);
    setConsoleTab('checks');
    try {
      // Flush code before running
      if (codeToRun !== lastSavedCodeRef.current) {
        onSaveProgress(problem.id, {
          code: codeToRun,
          status: isCompleted ? 'completed' : 'in_progress',
        }).catch(() => {});
        lastSavedCodeRef.current = codeToRun;
      }
      const res = await onRunCode(problem.id, codeToRun);
      setRunResult(res);
    } catch (err) {
      setRunResult({
        passed: false,
        executionMode:
          problem.language === 'cuda'
            ? 'cuda-static-analyzer'
            : problem.language === 'cpp'
              ? 'cpp-gpp-local'
              : 'python-local',
        stdout: '',
        stderr: err instanceof Error ? err.message : 'Execution failed.',
        durationMs: 0,
        checks: [
          {
            name: 'Runner Error',
            passed: false,
            detail: err instanceof Error ? err.message : 'Could not run verification.',
          },
        ],
      });
    } finally {
      setRunning(false);
    }
  };

  const handleSubmit = async (forceComplete = false) => {
    const codeToSubmit = code;
    setSubmitting(true);
    setConsoleOpen(true);
    setConsoleTab('checks');
    try {
      const res = await onSubmitCode(problem.id, codeToSubmit, forceComplete);
      lastSavedCodeRef.current = codeToSubmit;
      setSaveState('saved');
      setRunResult(res);
    } catch (err) {
      setRunResult({
        passed: false,
        executionMode:
          problem.language === 'cuda'
            ? 'cuda-semantic-verifier'
            : problem.language === 'cpp'
              ? 'cpp-gpp-local'
              : 'python-local',
        stdout: '',
        stderr: err instanceof Error ? err.message : 'Submission failed.',
        durationMs: 0,
        checks: [
          {
            name: 'Submit Error',
            passed: false,
            detail: err instanceof Error ? err.message : 'Could not submit solution.',
          },
        ],
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleToggleComplete = async () => {
    const nextStatus: ProblemProgress['status'] = isCompleted ? 'in_progress' : 'completed';
    await onSaveProgress(problem.id, {
      code,
      status: nextStatus,
    });
    lastSavedCodeRef.current = code;
    setSaveState('saved');
  };

  const handleSaveNotes = async () => {
    setNotesSaveState('saving');
    try {
      await onSaveProgress(problem.id, { notes });
      setNotesSaveState('saved');
      window.setTimeout(() => setNotesSaveState('idle'), 1800);
    } catch {
      setNotesSaveState('idle');
    }
  };

  const handleResetStarter = () => {
    if (
      code !== problem.starterCode &&
      !window.confirm('Reset your editor back to the starter template?')
    ) {
      return;
    }
    setShowSolution(false);
    setCode(problem.starterCode);
  };

  const hasExtensions = Boolean(
    problem.extensions.quant || problem.extensions.hft || problem.extensions.math
  );
  const learningGuide = useMemo(() => getLearningGuide(problem), [problem]);

  return (
    <div className="flex h-[calc(100vh-61px)] min-h-[640px] flex-col bg-[#07090f]">
      {/* Top Breadcrumb Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 bg-[#090d16]/95 px-4 py-2.5 backdrop-blur-sm">
        <div className="flex flex-wrap items-center gap-2.5 min-w-0">
          <button
            type="button"
            onClick={onBack}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 text-xs font-medium text-slate-300 transition hover:border-slate-700 hover:text-white"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>Skill Tree</span>
          </button>

          <span className="text-slate-700">/</span>

          <span
            className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold uppercase ${st.badge}`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${st.dot}`} />
            {st.shortLabel}
          </span>

          <h1 className="truncate text-sm font-bold text-slate-100">{problem.title}</h1>

          <span className="hidden rounded-md border border-slate-800 bg-slate-900/60 px-2 py-0.5 font-mono text-[10px] text-slate-400 sm:inline">
            Tier {problem.tier}
          </span>
          <span className={`hidden rounded-md border px-2 py-0.5 text-[10px] font-medium md:inline ${diff.className}`}>
            {diff.label}
          </span>
          <span className="hidden items-center gap-1 font-mono text-[11px] text-slate-400 lg:inline-flex">
            <Clock className="h-3 w-3" />
            {problem.estimatedMinutes}m est
          </span>
          {entry && entry.timeSpentSeconds > 0 && (
            <span className="hidden items-center gap-1 font-mono text-[11px] text-cyan-400 xl:inline-flex">
              · {formatMinutesLabel(entry.timeSpentSeconds)} logged
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[10px] font-semibold uppercase ${
              isCompleted
                ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                : status === 'in_progress'
                  ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300'
                  : 'border-slate-700 bg-slate-900 text-slate-400'
            }`}
          >
            {isCompleted ? (
              <>
                <CheckCircle2 className="h-3 w-3" />
                Completed
              </>
            ) : status === 'in_progress' ? (
              <>
                <Zap className="h-3 w-3" />
                In Progress
              </>
            ) : (
              'Ready'
            )}
          </span>

          <button
            type="button"
            onClick={handleToggleComplete}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-semibold transition ${
              isCompleted
                ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200 hover:bg-slate-900 hover:border-slate-700 hover:text-slate-300'
                : 'border-emerald-400/50 bg-emerald-500/20 text-emerald-100 hover:bg-emerald-500/30 shadow-[0_0_16px_rgba(16,185,129,0.16)]'
            }`}
          >
            <CheckCircle2 className="h-3.5 w-3.5" />
            {isCompleted ? 'Completed' : 'Mark Complete'}
          </button>
        </div>
      </div>

      {/* Main Split-Pane Studio */}
      <div
        ref={splitContainerRef}
        className="flex flex-1 flex-col overflow-hidden lg:flex-row"
      >
        {/* LEFT PANE */}
        <div
          className="flex min-h-[340px] flex-col overflow-hidden border-b border-slate-800/80 lg:min-h-0 lg:border-b-0"
          style={{ flexBasis: `${splitPct}%`, flexShrink: 0 }}
        >
          {/* Segmented Tabs */}
          <div className="flex items-center gap-1 border-b border-slate-800/80 bg-[#090d16] px-3 py-2">
            {(
              [
                { id: 'brief', label: 'Brief & Math', icon: BookOpen },
                { id: '3d', label: '3D Lab', icon: Box },
                { id: 'socratic', label: 'Socratic Tutor', icon: GraduationCap },
                { id: 'notes', label: 'Graph & Notes', icon: GitBranch },
              ] as const
            ).map((tab) => {
              const Icon = tab.icon;
              const active = leftTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setLeftTab(tab.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? 'border border-slate-700 bg-slate-800/90 text-slate-100 shadow-sm'
                      : 'border border-transparent text-slate-400 hover:bg-slate-900 hover:text-slate-200'
                  }`}
                >
                  <Icon
                    className={`h-3.5 w-3.5 ${
                      active && tab.id === '3d'
                        ? 'text-cyan-400'
                        : active && tab.id === 'socratic'
                          ? 'text-amber-400'
                          : active
                            ? st.text
                            : ''
                    }`}
                  />
                  <span>{tab.label}</span>
                  {tab.id === 'brief' && problem.mathFormulas.length > 0 && (
                    <span className="rounded bg-sky-500/15 px-1 font-mono text-[9px] text-sky-300">
                      {problem.mathFormulas.length}
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          {/* Left Tab Content */}
          <div className="flex-1 overflow-y-auto bg-[#070a12]">
            {leftTab === 'brief' && (
              <div className="space-y-5 p-5">
                {/* Headline & tagline */}
                <div>
                  <p className={`font-mono text-[11px] font-semibold uppercase tracking-wider ${st.text}`}>
                    {problem.tagline}
                  </p>
                  <h2 className="mt-1 text-lg font-bold text-slate-50">{problem.title}</h2>
                </div>

                {/* Human-Graspable Intuition ("Start With Real Life") + LeetCode-Style Worked Examples */}
                <LearningGuideSection guide={learningGuide} track={problem.track} />

                {/* Exact Specification / Problem Brief */}
                <div className="rounded-2xl border border-slate-800/80 bg-slate-900/50 p-4 space-y-2">
                  <h3 className="text-[11px] font-mono font-semibold uppercase tracking-wider text-slate-400">
                    Exact Specification
                  </h3>
                  <p className="whitespace-pre-line text-[13px] leading-relaxed text-slate-200">
                    {problem.problemStatement}
                  </p>
                </div>

                {/* Why It Matters */}
                <div className={`rounded-2xl border bg-gradient-to-br ${st.surfaceTint} ${st.border} p-4 space-y-1.5`}>
                  <div className={`flex items-center gap-1.5 text-[11px] font-mono font-semibold uppercase tracking-wider ${st.text}`}>
                    <Sparkles className="h-3.5 w-3.5" />
                    Why This Matters in Production
                  </div>
                  <p className="text-[13px] leading-relaxed text-slate-300">
                    {problem.whyItMatters}
                  </p>
                </div>

                {/* Embedded Interactive Learning Animation with Live Parameter Sliders */}
                <InteractiveLearningAnim
                  problem={problem}
                  onOpen3DLab={() => setLeftTab('3d')}
                />

                {/* Jane Street Socratic Tutor Quick-Launch Card */}
                <button
                  type="button"
                  onClick={() => setLeftTab('socratic')}
                  className="flex w-full items-center justify-between gap-3 rounded-2xl border border-amber-500/30 bg-amber-950/15 p-3.5 text-left transition hover:border-amber-400/60 hover:bg-amber-950/30"
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-amber-500/35 bg-amber-500/15 text-amber-300">
                      <GraduationCap className="h-4.5 w-4.5" />
                    </span>
                    <div className="min-w-0">
                      <div className="text-xs font-semibold text-amber-200">
                        Jane Street Socratic Tutor — 0→5 Mastery Drill
                      </div>
                      <div className="truncate text-[11px] text-slate-400">
                        Diagnostic placement, one question at a time, devil&apos;s advocate &amp; spaced review — no spoon-feeding.
                      </div>
                    </div>
                  </div>
                  <ArrowRight className="h-4 w-4 shrink-0 text-amber-400" />
                </button>

                {/* KaTeX Math Equations */}
                {problem.mathFormulas.length > 0 && (
                  <div className="space-y-2.5">
                    <div className="flex items-center gap-2">
                      <Sigma className="h-4 w-4 text-sky-400" />
                      <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-slate-300">
                        Mathematical Foundations
                      </h3>
                    </div>
                    <div className="space-y-2.5">
                      {problem.mathFormulas.map((formula, idx) => (
                        <MathBlock
                          key={idx}
                          label={formula.label}
                          latex={formula.latex}
                          explanation={formula.explanation}
                        />
                      ))}
                    </div>
                  </div>
                )}

                {/* Quant / HFT / Math Expansion Bridges */}
                {hasExtensions && (
                  <div className="space-y-2.5">
                    <div className="flex items-center gap-2">
                      <TrendingUp className="h-4 w-4 text-violet-400" />
                      <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-slate-300">
                        Expansion Bridges — Scale Beyond the Kernel
                      </h3>
                    </div>
                    <div className="grid grid-cols-1 gap-2.5">
                      {problem.extensions.quant && (
                        <div className="rounded-xl border border-violet-500/25 bg-violet-950/15 p-3.5">
                          <div className="mb-1 font-mono text-[10px] font-semibold uppercase tracking-wider text-violet-300">
                            Quant Research Bridge
                          </div>
                          <p className="text-xs leading-relaxed text-slate-300">
                            {problem.extensions.quant}
                          </p>
                        </div>
                      )}
                      {problem.extensions.hft && (
                        <div className="rounded-xl border border-rose-500/25 bg-rose-950/15 p-3.5">
                          <div className="mb-1 font-mono text-[10px] font-semibold uppercase tracking-wider text-rose-300">
                            HFT Systems Bridge
                          </div>
                          <p className="text-xs leading-relaxed text-slate-300">
                            {problem.extensions.hft}
                          </p>
                        </div>
                      )}
                      {problem.extensions.math && (
                        <div className="rounded-xl border border-sky-500/25 bg-sky-950/15 p-3.5">
                          <div className="mb-1 font-mono text-[10px] font-semibold uppercase tracking-wider text-sky-300">
                            Deeper Math Bridge
                          </div>
                          <p className="text-xs leading-relaxed text-slate-300">
                            {problem.extensions.math}
                          </p>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* Progressive Collapsible Hints */}
                {problem.hints.length > 0 && (
                  <div className="rounded-2xl border border-amber-500/25 bg-amber-950/10 p-4 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 text-xs font-semibold text-amber-300">
                        <Lightbulb className="h-4 w-4" />
                        <span>
                          Progressive Hints ({revealedHints} / {problem.hints.length})
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5">
                        {revealedHints < problem.hints.length && (
                          <button
                            type="button"
                            onClick={() => setRevealedHints((n) => n + 1)}
                            className="rounded-lg border border-amber-500/35 bg-amber-500/15 px-2.5 py-1 text-[11px] font-medium text-amber-200 transition hover:bg-amber-500/25"
                          >
                            Reveal Next Hint
                          </button>
                        )}
                        {revealedHints > 0 && (
                          <button
                            type="button"
                            onClick={() => setRevealedHints(0)}
                            className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-400 hover:text-slate-200"
                          >
                            Hide
                          </button>
                        )}
                      </div>
                    </div>

                    {revealedHints === 0 ? (
                      <p className="text-xs text-slate-400">
                        Try reasoning through the indexing and math first. Reveal hints one at a time if stuck.
                      </p>
                    ) : (
                      <div className="space-y-2">
                        {problem.hints.slice(0, revealedHints).map((hint, i) => (
                          <div
                            key={i}
                            className="rounded-xl border border-amber-500/20 bg-slate-950/60 px-3 py-2 text-xs leading-relaxed text-slate-200"
                          >
                            <span className="mr-1.5 font-mono text-[10px] font-bold text-amber-400">
                              H{i + 1}:
                            </span>
                            {hint}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {leftTab === '3d' && (
              <div className="flex h-full flex-col p-4 space-y-3">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-bold text-slate-100">{problem.scene3D.title}</h3>
                    <p className="text-xs text-slate-400">{problem.scene3D.subtitle}</p>
                  </div>
                  <span className="shrink-0 rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
                    {problem.scene3D.type}
                  </span>
                </div>

                <div className="min-h-[380px] flex-1 overflow-hidden rounded-2xl border border-slate-800 bg-[#05080f]">
                  <Scene3DViewport spec={problem.scene3D} className="h-full w-full" />
                </div>

                {problem.scene3D.annotations.length > 0 && (
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {problem.scene3D.annotations.map((ann, idx) => (
                      <div
                        key={idx}
                        className="rounded-xl border border-slate-800/80 bg-slate-900/55 p-2.5"
                      >
                        <div className="flex items-center gap-1.5">
                          <span
                            className="h-2 w-2 shrink-0 rounded-full"
                            style={{ backgroundColor: ann.color ?? '#06b6d4' }}
                          />
                          <span className="text-[11px] font-semibold text-slate-200">
                            {ann.label}
                          </span>
                        </div>
                        <p className="mt-1 text-[11px] text-slate-400">{ann.detail}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {leftTab === 'socratic' && (
              <SocraticTutorPanel
                problem={problem}
                editorCode={code}
                isOffline={isOffline}
              />
            )}

            {leftTab === 'notes' && (
              <div className="space-y-5 p-5">
                {/* Prerequisites */}
                <div className="space-y-2">
                  <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-slate-400">
                    Prerequisites ({prerequisiteProblems.length})
                  </h3>
                  {prerequisiteProblems.length === 0 ? (
                    <p className="rounded-xl border border-slate-800/80 bg-slate-900/40 px-3.5 py-2.5 text-xs text-slate-400">
                      Entry-level node — no prerequisites required.
                    </p>
                  ) : (
                    <div className="space-y-2">
                      {prerequisiteProblems.map((pre) => {
                        const pst = TRACK_STYLES[pre.track];
                        const done = progress[pre.id]?.status === 'completed';
                        return (
                          <button
                            key={pre.id}
                            type="button"
                            onClick={() => onSelectProblem(pre.id)}
                            className="flex w-full items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/55 px-3.5 py-2.5 text-left transition hover:border-slate-700 hover:bg-slate-900"
                          >
                            <div className="flex items-center gap-2.5 min-w-0">
                              {done ? (
                                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                              ) : (
                                <span className={`h-2.5 w-2.5 shrink-0 rounded-full ${pst.dot}`} />
                              )}
                              <div className="min-w-0">
                                <div className="truncate text-xs font-semibold text-slate-100">
                                  {pre.title}
                                </div>
                                <div className="font-mono text-[10px] text-slate-500">
                                  {pst.shortLabel} · Tier {pre.tier}
                                </div>
                              </div>
                            </div>
                            <ArrowRight className="h-3.5 w-3.5 shrink-0 text-slate-500" />
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Unlocks */}
                <div className="space-y-2">
                  <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-slate-400">
                    Unlocks Downstream ({unlockedDependents.length})
                  </h3>
                  {unlockedDependents.length === 0 ? (
                    <p className="rounded-xl border border-slate-800/80 bg-slate-900/40 px-3.5 py-2.5 text-xs text-slate-400">
                      Terminal frontier node — keep extending with your own custom problems!
                    </p>
                  ) : (
                    <div className="space-y-2">
                      {unlockedDependents.map((dep) => {
                        const dst = TRACK_STYLES[dep.track];
                        const done = progress[dep.id]?.status === 'completed';
                        return (
                          <button
                            key={dep.id}
                            type="button"
                            onClick={() => onSelectProblem(dep.id)}
                            className="flex w-full items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/55 px-3.5 py-2.5 text-left transition hover:border-slate-700 hover:bg-slate-900"
                          >
                            <div className="flex items-center gap-2.5 min-w-0">
                              {done ? (
                                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                              ) : (
                                <span className={`h-2.5 w-2.5 shrink-0 rounded-full ${dst.dot}`} />
                              )}
                              <div className="min-w-0">
                                <div className="truncate text-xs font-semibold text-slate-100">
                                  {dep.title}
                                </div>
                                <div className="font-mono text-[10px] text-slate-500">
                                  {dst.shortLabel} · Tier {dep.tier} · {dep.estimatedMinutes}m
                                </div>
                              </div>
                            </div>
                            <ArrowRight className="h-3.5 w-3.5 shrink-0 text-slate-500" />
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Personal Engineering Notes */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-slate-400">
                      Personal Engineering Notes
                    </h3>
                    <button
                      type="button"
                      onClick={handleSaveNotes}
                      disabled={notesSaveState === 'saving'}
                      className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/35 bg-cyan-500/15 px-2.5 py-1 text-[11px] font-medium text-cyan-200 transition hover:bg-cyan-500/25 disabled:opacity-50"
                    >
                      <Save className="h-3 w-3" />
                      {notesSaveState === 'saving'
                        ? 'Saving...'
                        : notesSaveState === 'saved'
                          ? 'Saved!'
                          : 'Save Notes'}
                    </button>
                  </div>
                  <textarea
                    rows={8}
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    placeholder="Write memory throughput calculations, roofline notes, bank-conflict gotchas, benchmark numbers (GB/s, TFLOP/s, p99 ns)..."
                    className="w-full rounded-2xl border border-slate-800 bg-[#05080f] p-3.5 font-mono text-xs leading-relaxed text-slate-200 placeholder-slate-600 focus:border-cyan-500/50 focus:outline-none"
                  />
                  <p className="text-[11px] text-slate-500">
                    {isOffline
                      ? 'Stored locally while backend is offline.'
                      : 'Persisted to your local SQLite workbench database.'}
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Draggable Split Divider (desktop only) */}
        <div
          onMouseDown={startDragSplit}
          title="Drag to resize panes"
          className="hidden w-1.5 shrink-0 cursor-col-resize items-center justify-center bg-slate-900/90 transition-colors hover:bg-cyan-500/40 lg:flex"
        >
          <div className="h-10 w-0.5 rounded-full bg-slate-700" />
        </div>

        {/* RIGHT PANE: Code Editor & Verification Console */}
        <div className="flex min-h-[420px] flex-1 flex-col overflow-hidden bg-[#060911]">
          {/* Editor Header */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 bg-[#090d16] px-3.5 py-2">
            <div className="flex items-center gap-2.5">
              <span className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold ${st.badge}`}>
                <Code2 className="h-3 w-3" />
                {getLanguageLabel(problem.language, problem.track)}
              </span>

              <span className="font-mono text-[10px] text-slate-500">
                {saveState === 'saving'
                  ? 'Saving…'
                  : saveState === 'saved'
                    ? isOffline
                      ? 'Saved locally'
                      : 'Saved'
                    : saveState === 'error'
                      ? 'Save error'
                      : 'Auto-save on'}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <EditorThemePicker themeId={editorTheme} onChange={handleThemeChange} />

              <button
                type="button"
                onClick={handleResetStarter}
                title="Reset editor to starter template"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1 text-[11px] text-slate-300 transition hover:border-slate-700 hover:text-white"
              >
                <RotateCcw className="h-3 w-3" />
                <span className="hidden sm:inline">Reset</span>
              </button>

              <button
                type="button"
                onClick={() => setShowSolution((prev) => !prev)}
                className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-medium transition ${
                  showSolution
                    ? 'border-violet-500/50 bg-violet-500/20 text-violet-200'
                    : 'border-slate-800 bg-slate-900/80 text-slate-300 hover:border-slate-700 hover:text-white'
                }`}
              >
                {showSolution ? <EyeOff className="h-3 w-3" /> : <Eye className="h-3 w-3" />}
                <span>{showSolution ? 'Hide Solution' : 'Solution'}</span>
              </button>

              <button
                type="button"
                onClick={handleRun}
                disabled={running || submitting || showSolution}
                className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-400/50 bg-cyan-500/15 px-3 py-1 text-xs font-semibold text-cyan-100 transition hover:bg-cyan-500/25 disabled:opacity-50"
                title="Run / Simulate & Verify (Shortcut: Cmd/Ctrl + Enter)"
              >
                {running ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Play className="h-3 w-3 fill-current" />
                )}
                <span>{running ? 'Verifying…' : 'Run & Verify'}</span>
                <kbd className="hidden rounded bg-cyan-950/80 px-1 py-0.2 font-mono text-[9px] text-cyan-300 md:inline">
                  ⌘↵
                </kbd>
              </button>

              <button
                type="button"
                onClick={() => void handleSubmit(false)}
                disabled={running || submitting || showSolution}
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/60 bg-emerald-500/25 px-3 py-1 text-xs font-bold text-emerald-50 shadow-[0_0_16px_rgba(16,185,129,0.2)] transition hover:bg-emerald-500/35 disabled:opacity-50"
                title="Verify & submit solution to backend"
              >
                {submitting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Send className="h-3 w-3" />
                )}
                <span>{submitting ? 'Submitting…' : 'Submit'}</span>
              </button>
            </div>
          </div>

          {/* Reference Solution Banner */}
          {showSolution && (
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-violet-500/30 bg-violet-950/35 px-4 py-2">
              <span className="text-xs font-medium text-violet-200">
                Viewing Reference Solution (read-only) — your working draft is preserved.
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    navigator.clipboard?.writeText(problem.referenceSolution).catch(() => {});
                    setSolutionCopied(true);
                    window.setTimeout(() => setSolutionCopied(false), 1600);
                  }}
                  className="inline-flex items-center gap-1 rounded-md border border-violet-500/40 bg-violet-500/15 px-2 py-0.5 text-[11px] text-violet-100 hover:bg-violet-500/25"
                >
                  {solutionCopied ? (
                    <>
                      <CheckCircle2 className="h-3 w-3 text-emerald-300" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" />
                      Copy
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => setShowSolution(false)}
                  className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-0.5 text-[11px] text-slate-200 hover:bg-slate-800"
                >
                  Back to My Code
                </button>
              </div>
            </div>
          )}

          {/* Syntax-Highlighted Code Editor (Monokai default + Theme Picker) */}
          <CodeEditor
            value={displayedCode}
            language={problem.language}
            themeId={editorTheme}
            readOnly={showSolution}
            indentUnit={indentUnit}
            onChange={setCode}
            onRunShortcut={() => {
              void handleRun();
            }}
          />

          {/* Bottom Console / Verification Drawer */}
          <div
            className={`flex flex-col border-t border-slate-800/90 bg-[#090d16] transition-all ${
              consoleOpen ? 'h-[235px]' : 'h-[38px]'
            }`}
          >
            {/* Console bar */}
            <div className="flex h-[38px] shrink-0 items-center justify-between border-b border-slate-800/70 px-3.5">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setConsoleOpen((o) => !o)}
                  className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-300 hover:text-white"
                >
                  <Terminal className="h-3.5 w-3.5 text-cyan-400" />
                  <span>Verification Console</span>
                  {consoleOpen ? (
                    <ChevronDown className="h-3.5 w-3.5 text-slate-500" />
                  ) : (
                    <ChevronUp className="h-3.5 w-3.5 text-slate-500" />
                  )}
                </button>

                {runResult && (
                  <>
                    <span
                      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold ${
                        runResult.passed
                          ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                          : 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                      }`}
                    >
                      {runResult.passed ? (
                        <CheckCircle2 className="h-2.5 w-2.5" />
                      ) : (
                        <XCircle className="h-2.5 w-2.5" />
                      )}
                      {runResult.passed ? 'PASS' : 'FAILED'}
                    </span>
                    <span className="hidden rounded-md border border-slate-800 bg-slate-950 px-2 py-0.5 font-mono text-[10px] text-cyan-300 sm:inline">
                      {getExecutionModeLabel(runResult.executionMode)}
                    </span>
                    <span className="font-mono text-[10px] text-slate-500">
                      {runResult.durationMs}ms
                    </span>
                  </>
                )}
              </div>

              {runResult && consoleOpen && (
                <div className="flex items-center rounded-lg border border-slate-800 bg-slate-950/70 p-0.5">
                  <button
                    type="button"
                    onClick={() => setConsoleTab('checks')}
                    className={`rounded px-2 py-0.5 text-[10px] font-medium ${
                      consoleTab === 'checks'
                        ? 'bg-slate-800 text-slate-100'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Checks ({runResult.checks.length})
                  </button>
                  <button
                    type="button"
                    onClick={() => setConsoleTab('output')}
                    className={`rounded px-2 py-0.5 text-[10px] font-medium ${
                      consoleTab === 'output'
                        ? 'bg-slate-800 text-slate-100'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    stdout / stderr
                  </button>
                </div>
              )}
            </div>

            {consoleOpen && (
              <div className="flex-1 overflow-y-auto p-3.5">
                {running || submitting ? (
                  <div className="flex h-full items-center justify-center gap-2 text-xs text-cyan-300">
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>
                      {submitting
                        ? 'Submitting & verifying solution…'
                        : problem.language === 'cuda' || problem.track === 'triton'
                          ? 'Simulating & semantically verifying kernel (AMD/no-nvcc mode)…'
                          : 'Running checks via local verifier…'}
                    </span>
                  </div>
                ) : !runResult ? (
                  <div className="flex h-full flex-col items-center justify-center gap-1.5 text-center text-xs text-slate-500">
                    <span>
                      Press <strong className="text-slate-300">Run &amp; Verify</strong> (or{' '}
                      <kbd className="rounded border border-slate-800 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                        ⌘ / Ctrl + Enter
                      </kbd>
                      ) to check your solution.
                    </span>
                    <span className="font-mono text-[10px]">
                      {problem.testCases.length} verification check(s) configured
                    </span>
                  </div>
                ) : consoleTab === 'checks' ? (
                  <div className="space-y-2.5">
                    {runResult.passed && !isCompleted && (
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/45 bg-emerald-950/35 px-3.5 py-2.5 shadow-[0_0_24px_rgba(16,185,129,0.16)]">
                        <div className="flex items-center gap-2 text-xs font-semibold text-emerald-200">
                          <Sparkles className="h-4 w-4 text-emerald-400" />
                          <span>All checks passed! Lock in your progress and advance the DAG.</span>
                        </div>
                        <button
                          type="button"
                          onClick={handleToggleComplete}
                          className="inline-flex items-center gap-1 rounded-lg border border-emerald-400/60 bg-emerald-500/25 px-3 py-1 text-xs font-bold text-emerald-100 hover:bg-emerald-500/35"
                        >
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          Mark Problem Completed
                        </button>
                      </div>
                    )}

                    {!runResult.passed && !isCompleted && (
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-500/35 bg-amber-950/20 px-3.5 py-2">
                        <span className="text-[11px] text-amber-200">
                          On AMD / no-CUDA hardware and confident your solution is right?
                        </span>
                        <button
                          type="button"
                          onClick={() => void handleSubmit(true)}
                          disabled={submitting}
                          className="inline-flex items-center gap-1 rounded-lg border border-amber-400/50 bg-amber-500/20 px-2.5 py-1 text-[11px] font-semibold text-amber-100 hover:bg-amber-500/30"
                        >
                          <Send className="h-3 w-3" />
                          Submit Anyway &amp; Mark Complete
                        </button>
                      </div>
                    )}

                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                      {runResult.checks.map((chk, idx) => (
                        <div
                          key={idx}
                          className={`rounded-xl border px-3 py-2 ${
                            chk.passed
                              ? 'border-emerald-500/25 bg-emerald-950/15'
                              : 'border-rose-500/30 bg-rose-950/15'
                          }`}
                        >
                          <div className="flex items-center gap-1.5">
                            {chk.passed ? (
                              <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                            ) : (
                              <XCircle className="h-3.5 w-3.5 shrink-0 text-rose-400" />
                            )}
                            <span className="text-xs font-semibold text-slate-100">
                              {chk.name}
                            </span>
                          </div>
                          <p className="mt-1 font-mono text-[10px] leading-relaxed text-slate-400">
                            {chk.detail}
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : (
                  <div className="space-y-2.5 font-mono text-[11px]">
                    {runResult.stdout && (
                      <div>
                        <div className="mb-1 text-[10px] uppercase tracking-wider text-emerald-400">
                          stdout
                        </div>
                        <pre className="whitespace-pre-wrap rounded-xl border border-slate-800 bg-[#05080f] p-3 text-slate-200">
                          {runResult.stdout}
                        </pre>
                      </div>
                    )}
                    {runResult.stderr && (
                      <div>
                        <div className="mb-1 text-[10px] uppercase tracking-wider text-rose-400">
                          stderr
                        </div>
                        <pre className="whitespace-pre-wrap rounded-xl border border-rose-500/25 bg-rose-950/15 p-3 text-rose-200">
                          {runResult.stderr}
                        </pre>
                      </div>
                    )}
                    {!runResult.stdout && !runResult.stderr && (
                      <div className="text-slate-500">No console output emitted.</div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
