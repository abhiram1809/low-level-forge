// Canonical shared contracts for Low-Level Forge
// Used by Frontend UI, 3D Visualizer Suite (Astra), Backend API & Coach (Helium)

export type TrackId = 'cuda' | 'triton' | 'pytorch' | 'quant' | 'hft' | 'math';

export type Difficulty = 'foundations' | 'intermediate' | 'advanced' | 'frontier';

export type CodeLanguage = 'cuda' | 'python' | 'cpp';

export type Scene3DType =
  | 'thread-grid-3d'
  | 'memory-hierarchy-3d'
  | 'tiled-matmul-3d'
  | 'warp-reduction-3d'
  | 'triton-blocks-3d'
  | 'tensor-strides-3d'
  | 'orderbook-depth-3d'
  | 'monte-carlo-paths-3d';

export interface MathFormula {
  label: string;
  latex: string;
  explanation: string;
}

export interface Scene3DAnnotation {
  label: string;
  detail: string;
  color?: string;
}

export interface Scene3DSpec {
  type: Scene3DType;
  title: string;
  subtitle: string;
  defaultParams: Record<string, number>;
  annotations: Scene3DAnnotation[];
}

export interface ProblemTestCase {
  id: string;
  name: string;
  description: string;
  /** Regex patterns checked during static/structural verification for CUDA/Triton */
  requiredPatterns?: string[];
  /** Forbidden patterns (e.g. leaving TODO placeholders) */
  forbiddenPatterns?: string[];
  /** Optional runnable verification snippet for Python/C++ local execution */
  verificationCode?: string;
}

export interface ProblemExtensions {
  quant?: string;
  hft?: string;
  math?: string;
}

export interface ProblemIntuition {
  /** Sharp eye-opener headline, e.g. "Why Typing [33] Instead of [32] Makes a GPU 32× Faster" */
  hookTitle: string;
  /** 1-2 sentences naming the completely reasonable assumption a beginner naturally walks in with */
  newbieAssumption: string;
  /** 3-5 blunt, zero-assumption sentences explaining what the hardware / C / Python / math literally does underneath (no hidden prerequisites!) */
  whatActuallyHappens: string;
  /** Concrete Case A (Naive/Broken) vs Case B (The Trick) step-by-step number trace + the explicit payoff (speedup / memory / correctness) */
  howTheTrickWorks: string;
  /** 3-4 short plain-English steps summarizing what to implement before touching code */
  mentalModelSteps: string[];
}

export interface ProblemWorkedExample {
  /** e.g. "Example 1 — Core happy path" or "Example 2 — Edge case: uneven last micro-batch" */
  title: string;
  kind: 'core' | 'edge_case';
  /** Clean LeetCode-style concrete Input block matching exact function/kernel arguments */
  input: string;
  /** Clean LeetCode-style concrete Output block matching exact return value / buffer */
  output: string;
  /** Crisp step-by-step reasoning showing why Input produces Output */
  explanation: string;
}

export interface ProblemLearningGuide {
  problemId: string;
  intuition: ProblemIntuition;
  /** 2-3 LeetCode-style examples (1 core + 1-2 tricky edge cases — deliberately leaving some hidden traps for the learner) */
  examples: ProblemWorkedExample[];
  /** 1 short teaser prompt nudging the learner to think about an unshown edge case */
  thinkAbout: string;
}

export interface ProblemDefinition {
  id: string;
  slug: string;
  title: string;
  track: TrackId;
  tier: 1 | 2 | 3 | 4 | 5;
  difficulty: Difficulty;
  estimatedMinutes: number;
  prerequisites: string[];
  tagline: string;
  problemStatement: string;
  whyItMatters: string;
  mathFormulas: MathFormula[];
  scene3D: Scene3DSpec;
  language: CodeLanguage;
  starterCode: string;
  referenceSolution: string;
  hints: string[];
  testCases: ProblemTestCase[];
  extensions: ProblemExtensions;
  isCustom?: boolean;
}

export interface ProblemProgress {
  problemId: string;
  status: 'not_started' | 'in_progress' | 'completed';
  completedAt: string | null;
  timeSpentSeconds: number;
  lastCode: string | null;
  attempts: number;
  notes: string;
}

export interface DailyActivity {
  date: string; // YYYY-MM-DD in local timezone
  practiceSeconds: number;
  problemsCompleted: number;
  goalMet: boolean;
  committedProblemId: string | null;
}

export interface UserStats {
  todayDate: string;
  todaySeconds: number;
  todayProblemsCompleted: number;
  dailyGoalMinutes: number;
  todayGoalMet: boolean;
  currentStreak: number;
  longestStreak: number;
  totalProblemsCompleted: number;
  totalPracticeMinutes: number;
  recentDays: DailyActivity[];
}

export interface CoachConfig {
  telegramBotTokenConfigured: boolean;
  telegramChatId: string;
  codexModel: string;
  minDailyMinutes: number;
  cooldownHours: number;
  maxDailyAlerts: number;
  snoozeHours: number;
  intensity: 'firm' | 'strict' | 'brutal';
  pollAnonymous: boolean;
}

export interface CoachPollPayload {
  headline: string;
  roastMessage: string;
  pollQuestion: string;
  pollOptions: string[];
  recommendedProblemIds: string[];
  generatedBy: 'codex-gpt-6-luna' | 'fallback';
}

export interface CoachLogEntry {
  id: number;
  sentAt: string;
  triggerType: 'cron' | 'manual' | 'dry-run';
  modelUsed: string;
  status:
    | 'sent'
    | 'dry_run'
    | 'skipped_done'
    | 'skipped_cooldown'
    | 'skipped_daily_cap'
    | 'skipped_snoozed'
    | 'skipped_window'
    | 'error';
  messageText: string;
  pollQuestion: string | null;
  pollOptions: string[];
  telegramMessageId: string | null;
  telegramPollId: string | null;
  userVoteOption: string | null;
  errorDetail: string | null;
}

export interface CodeRunResult {
  passed: boolean;
  executionMode:
    | 'python-local'
    | 'cpp-gpp-local'
    | 'cuda-static-analyzer'
    | 'triton-static-analyzer'
    | 'cuda-semantic-verifier'
    | 'triton-semantic-verifier';
  stdout: string;
  stderr: string;
  durationMs: number;
  checks: Array<{
    name: string;
    passed: boolean;
    detail: string;
  }>;
}

// ============================================================================
// Jane Street Socratic Tutor Types (Maieutic Mastery & 0-5 Skill Map)
// ============================================================================

export type SocraticPhase =
  | 'idle'
  | 'diagnostic'
  | 'loop'
  | 'review'
  | 'final_assessment'
  | 'mastered';

export type SocraticQuestionKind =
  | 'diagnostic'
  | 'predict'
  | 'explain_why'
  | 'find_flaw'
  | 'apply'
  | 'devils_advocate'
  | 'spaced_review'
  | 'final_integrative';

export interface SocraticProbe {
  id: string;
  kind: SocraticQuestionKind;
  question: string;
  /** Keywords / core conceptual anchors expected in a strong answer */
  expectedConcepts: string[];
  /** Narrower follow-up question that exposes contradiction without spoon-feeding */
  contradictionProbe: string;
  /** Devil's advocate pushback to test conviction even when right */
  devilsAdvocateFollowup: string;
  /** Direct concise explanation revealed ONLY on 'just tell me' or after 2-3 failed attempts */
  directExplanation: string;
  /** Re-test question from a different angle after a direct reveal */
  retestQuestion: string;
}

export interface SocraticSubskillSpec {
  id: string;
  name: string;
  shortGoal: string;
  diagnosticProbe: SocraticProbe;
  drills: SocraticProbe[];
}

export interface SocraticProblemBlueprint {
  problemId: string;
  topicTitle: string;
  coreMentalModel: string;
  subskills: SocraticSubskillSpec[];
  finalAssessment: SocraticProbe[];
}

export interface SocraticSubskillState {
  id: string;
  name: string;
  level: number; // 0..5 per Jane Street scale
  checksPassed: number; // requires 2+ independent checks to advance
  lastTestedTurn: number;
}

export interface SocraticMessage {
  id: string;
  role: 'tutor' | 'user' | 'system';
  content: string;
  timestamp: string;
  verdict?:
    | 'diagnostic'
    | 'correct'
    | 'devils_advocate'
    | 'partial'
    | 'wrong'
    | 'revealed'
    | 'review_fail'
    | 'mastered'
    | 'command';
  subskillId?: string;
}

export interface SocraticTurnRequest {
  problemId: string;
  userMessage: string;
  phase: SocraticPhase;
  targetLevel: 4 | 5;
  difficultyBias: 'easier' | 'normal' | 'harder';
  activeSubskillId: string | null;
  failedAttemptsOnCurrent: number;
  subskills: SocraticSubskillState[];
  history: Array<{ role: 'tutor' | 'user'; content: string }>;
  userCode?: string;
  misconceptions: string[];
}

export interface SocraticTurnResponse {
  tutorReply: string;
  verdict: NonNullable<SocraticMessage['verdict']>;
  nextPhase: SocraticPhase;
  activeSubskillId: string | null;
  levelUpdates: Array<{ subskillId: string; newLevel: number; deltaChecksPassed?: number }>;
  failedAttemptsOnCurrent: number;
  misconceptionNote: string | null;
  engine: 'codex-gpt-6-luna' | 'structured-socratic';
}

