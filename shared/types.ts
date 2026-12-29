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
  executionMode: 'python-local' | 'cpp-gpp-local' | 'cuda-static-analyzer' | 'triton-static-analyzer';
  stdout: string;
  stderr: string;
  durationMs: number;
  checks: Array<{
    name: string;
    passed: boolean;
    detail: string;
  }>;
}
