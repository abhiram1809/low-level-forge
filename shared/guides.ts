import type { ProblemDefinition, ProblemLearningGuide } from './types.ts';
import { GUIDES_PYTORCH_CORE } from './guides-pytorch-core.ts';
import { GUIDES_PYTORCH_INFERENCE } from './guides-pytorch-inference.ts';
import { GUIDES_MATH_QUANT_HFT } from './guides-math-quant-hft.ts';
import { GUIDES_TRITON } from './guides-triton.ts';
import { GUIDES_CUDA } from './guides-cuda.ts';

export const LEARNING_GUIDES: Record<string, ProblemLearningGuide> = {
  ...GUIDES_PYTORCH_CORE,
  ...GUIDES_PYTORCH_INFERENCE,
  ...GUIDES_MATH_QUANT_HFT,
  ...GUIDES_TRITON,
  ...GUIDES_CUDA,
};

export function getLearningGuide(problem: ProblemDefinition): ProblemLearningGuide {
  const existing = LEARNING_GUIDES[problem.id];
  if (existing) return existing;

  // Clean fallback for user-created custom problems
  return {
    problemId: problem.id,
    intuition: {
      hookTitle: `What Actually Happens Underneath: ${problem.title}`,
      newbieAssumption:
        'You might assume the straightforward textbook formula or default hardware behavior handles this cleanly out of the box.',
      whatActuallyHappens: problem.whyItMatters,
      howTheTrickWorks:
        'Trace a tiny 4-element input by hand: compare what the naive approach reads, writes, or loses numerically against the structured algorithm — then watch how one small layout or math change removes the bottleneck.',
      mentalModelSteps: [
        'Write down a tiny 2-to-4 element hand example before touching the editor.',
        'Track exact shapes, indices, and invariants each step must preserve.',
        'Implement the minimal clean version first, then verify boundary inputs.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Trace a tiny hand input first',
        kind: 'core',
        input: 'Start with a minimal valid input matching the starter signature.',
        output: 'Compute the expected value by hand and compare with your first test run.',
        explanation: problem.tagline,
      },
    ],
    thinkAbout:
      'What is the smallest boundary input (length 0, length 1, or non-divisible chunk size) that could break a naive implementation?',
  };
}
