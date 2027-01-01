import React, { useState } from 'react';
import {
  Brain,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Cpu,
  FlaskConical,
  HelpCircle,
  Lightbulb,
  Sparkles,
  Zap,
} from 'lucide-react';
import type { ProblemLearningGuide, TrackId } from '@shared/types';
import { TRACK_STYLES } from './trackTheme';

interface LearningGuideSectionProps {
  guide: ProblemLearningGuide;
  track: TrackId;
}

export const LearningGuideSection: React.FC<LearningGuideSectionProps> = ({
  guide,
  track,
}) => {
  const st = TRACK_STYLES[track];
  const [intuitionOpen, setIntuitionOpen] = useState(true);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);

  const handleCopyInput = (idx: number, text: string) => {
    navigator.clipboard?.writeText(text).catch(() => {});
    setCopiedIdx(idx);
    window.setTimeout(() => {
      setCopiedIdx((curr) => (curr === idx ? null : curr));
    }, 1500);
  };

  return (
    <div className="space-y-4">
      {/* 1. Zero-Assumption Eye-Opener Guide */}
      <div className="overflow-hidden rounded-2xl border border-indigo-500/25 bg-gradient-to-br from-indigo-950/25 via-slate-900/70 to-slate-950/85">
        <button
          type="button"
          onClick={() => setIntuitionOpen((v) => !v)}
          className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition hover:bg-indigo-500/5"
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-indigo-400/30 bg-indigo-500/15 text-indigo-300">
              <Sparkles className="h-4 w-4" />
            </span>
            <div className="min-w-0">
              <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-indigo-300">
                Zero-Assumption Breakdown · Why This Actually Matters
              </div>
              <h3 className="truncate text-sm font-bold text-slate-100">
                {guide.intuition.hookTitle}
              </h3>
            </div>
          </div>
          <span className="shrink-0 text-slate-400">
            {intuitionOpen ? (
              <ChevronUp className="h-4 w-4" />
            ) : (
              <ChevronDown className="h-4 w-4" />
            )}
          </span>
        </button>

        {intuitionOpen && (
          <div className="space-y-3 border-t border-indigo-500/15 px-4 pb-4 pt-3.5">
            {/* Step 1: What You'd Naturally Assume */}
            <div className="rounded-xl border border-amber-500/25 bg-amber-950/15 px-3.5 py-2.5">
              <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-amber-300">
                <Lightbulb className="h-3 w-3" />
                <span>What You&apos;d Naturally Assume</span>
              </div>
              <p className="text-[12.5px] leading-relaxed text-slate-200">
                {guide.intuition.newbieAssumption}
              </p>
            </div>

            {/* Step 2: What Actually Happens Underneath */}
            <div className="rounded-xl border-l-2 border-rose-400/80 bg-slate-950/70 px-3.5 py-3">
              <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-rose-300">
                <Cpu className="h-3 w-3" />
                <span>What Actually Happens Underneath (No Magic)</span>
              </div>
              <p className="whitespace-pre-line text-[12.5px] leading-relaxed text-slate-200">
                {guide.intuition.whatActuallyHappens}
              </p>
            </div>

            {/* Step 3: How the Trick Fixes It & Why It Pays Off */}
            <div className={`rounded-xl border bg-gradient-to-br ${st.surfaceTint} ${st.border} px-3.5 py-3`}>
              <div className={`mb-1 flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider ${st.text}`}>
                <Zap className="h-3 w-3" />
                <span>How the Trick Fixes It — And the Real Payoff</span>
              </div>
              <p className="whitespace-pre-line text-[12.5px] leading-relaxed text-slate-200">
                {guide.intuition.howTheTrickWorks}
              </p>
            </div>

            {/* 3-4 Plain-English Mental Model Steps */}
            {guide.intuition.mentalModelSteps.length > 0 && (
              <div className="space-y-2 pt-0.5">
                <div className="flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  <Brain className="h-3 w-3 text-cyan-400" />
                  <span>Your Blueprint Before Coding</span>
                </div>
                <ol className="space-y-1.5">
                  {guide.intuition.mentalModelSteps.map((step, i) => (
                    <li
                      key={i}
                      className="flex items-start gap-2.5 rounded-lg border border-slate-800/70 bg-slate-900/45 px-3 py-2 text-xs leading-relaxed text-slate-200"
                    >
                      <span className="mt-0.5 flex h-4.5 w-4.5 shrink-0 items-center justify-center rounded-md border border-cyan-500/30 bg-cyan-500/10 font-mono text-[10px] font-bold text-cyan-300">
                        {i + 1}
                      </span>
                      <span>{step}</span>
                    </li>
                  ))}
                </ol>
              </div>
            )}
          </div>
        )}
      </div>

      {/* 2. LeetCode-Style Worked Examples (Input -> Output -> Explanation) */}
      {guide.examples.length > 0 && (
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <FlaskConical className="h-4 w-4 text-emerald-400" />
              <h3 className="font-mono text-xs font-semibold uppercase tracking-wider text-slate-200">
                Worked Examples
              </h3>
            </div>
            <span className="font-mono text-[10px] text-slate-500">
              {guide.examples.length} traced · hidden edge cases remain in tests
            </span>
          </div>

          <div className="space-y-3">
            {guide.examples.map((ex, idx) => {
              const isEdge = ex.kind === 'edge_case';
              return (
                <div
                  key={idx}
                  className={`overflow-hidden rounded-2xl border ${
                    isEdge
                      ? 'border-amber-500/25 bg-amber-950/10'
                      : 'border-slate-800/90 bg-slate-900/55'
                  }`}
                >
                  {/* Example Header */}
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/70 bg-slate-950/50 px-3.5 py-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className={`shrink-0 rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                          isEdge
                            ? 'border-amber-500/35 bg-amber-500/15 text-amber-300'
                            : 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300'
                        }`}
                      >
                        {isEdge ? 'Edge Case' : 'Core'}
                      </span>
                      <span className="truncate text-xs font-semibold text-slate-100">
                        {ex.title}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleCopyInput(idx, ex.input)}
                      className="inline-flex items-center gap-1 rounded-md border border-slate-800 bg-slate-900/80 px-2 py-0.5 font-mono text-[10px] text-slate-400 transition hover:border-slate-700 hover:text-slate-200"
                      title="Copy example input"
                    >
                      {copiedIdx === idx ? (
                        <>
                          <Check className="h-3 w-3 text-emerald-400" />
                          <span className="text-emerald-300">Copied</span>
                        </>
                      ) : (
                        <>
                          <Copy className="h-3 w-3" />
                          <span>Copy Input</span>
                        </>
                      )}
                    </button>
                  </div>

                  {/* Input / Output / Explanation Body */}
                  <div className="space-y-2.5 p-3.5">
                    <div className="grid grid-cols-1 gap-2">
                      <div>
                        <div className="mb-1 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                          Input
                        </div>
                        <pre className="overflow-x-auto rounded-lg border border-slate-800/80 bg-[#060911] px-3 py-2 font-mono text-[11.5px] leading-relaxed text-sky-200">
                          {ex.input}
                        </pre>
                      </div>
                      <div>
                        <div className="mb-1 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                          Output
                        </div>
                        <pre className="overflow-x-auto rounded-lg border border-slate-800/80 bg-[#060911] px-3 py-2 font-mono text-[11.5px] leading-relaxed text-emerald-300">
                          {ex.output}
                        </pre>
                      </div>
                    </div>

                    <div className="rounded-lg border border-slate-800/60 bg-slate-950/45 px-3 py-2">
                      <div className="mb-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                        Explanation
                      </div>
                      <p className="whitespace-pre-line text-xs leading-relaxed text-slate-300">
                        {ex.explanation}
                      </p>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Teaser for unshown edge cases so learner still thinks */}
          {guide.thinkAbout && (
            <div className="flex items-start gap-2.5 rounded-xl border border-violet-500/25 bg-violet-950/15 px-3.5 py-2.5">
              <HelpCircle className="mt-0.5 h-4 w-4 shrink-0 text-violet-300" />
              <div className="text-xs leading-relaxed text-slate-300">
                <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-violet-300">
                  Think Before You Code:{' '}
                </span>
                {guide.thinkAbout}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
