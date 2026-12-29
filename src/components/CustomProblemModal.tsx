import { useEffect, useState } from 'react';
import { Box, Plus, Trash2, X } from 'lucide-react';
import type {
  CodeLanguage,
  Difficulty,
  MathFormula,
  ProblemDefinition,
  Scene3DType,
  TrackId,
} from '@shared/types';
import { SCENE_3D_CATALOG } from '@/components/visualizer3d';
import { MathBlock } from './MathBlock';
import { TRACK_ORDER, TRACK_STYLES } from './trackTheme';

interface CustomProblemModalProps {
  open: boolean;
  existingProblems: ProblemDefinition[];
  onClose: () => void;
  onCreate: (problem: Omit<ProblemDefinition, 'isCustom'>) => Promise<void>;
}

const DEFAULT_STARTER_BY_LANG: Record<CodeLanguage, string> = {
  cuda: `#include <cuda_runtime.h>\n\n__global__ void custom_kernel(const float* in, float* out, int n) {\n    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n    if (idx < n) {\n        // TODO: implement kernel\n        out[idx] = in[idx];\n    }\n}\n`,
  python: `import numpy as np\n\ndef solve(x):\n    # TODO: implement function\n    return x\n`,
  cpp: `#include <vector>\n#include <iostream>\n\nint main() {\n    // TODO: implement low-latency C++20 routine\n    std::cout << "ok\\n";\n    return 0;\n}\n`,
};

function slugify(value: string): string {
  return value
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
}

export function CustomProblemModal({
  open,
  existingProblems,
  onClose,
  onCreate,
}: CustomProblemModalProps) {
  const [title, setTitle] = useState('');
  const [track, setTrack] = useState<TrackId>('cuda');
  const [tier, setTier] = useState<1 | 2 | 3 | 4 | 5>(2);
  const [difficulty, setDifficulty] = useState<Difficulty>('intermediate');
  const [estimatedMinutes, setEstimatedMinutes] = useState(30);
  const [language, setLanguage] = useState<CodeLanguage>('cuda');
  const [sceneType, setSceneType] = useState<Scene3DType>(
    SCENE_3D_CATALOG[0]?.type ?? 'thread-grid-3d'
  );
  const [prerequisites, setPrerequisites] = useState<string[]>([]);
  const [tagline, setTagline] = useState('');
  const [problemStatement, setProblemStatement] = useState('');
  const [whyItMatters, setWhyItMatters] = useState('');
  const [formulas, setFormulas] = useState<MathFormula[]>([
    { label: 'Core Identity', latex: 'y_i = \\sum_{j} W_{ij} x_j', explanation: '' },
  ]);
  const [starterCode, setStarterCode] = useState(DEFAULT_STARTER_BY_LANG.cuda);
  const [referenceSolution, setReferenceSolution] = useState('');
  const [quantNote, setQuantNote] = useState('');
  const [hftNote, setHftNote] = useState('');
  const [mathNote, setMathNote] = useState('');
  const [hintsText, setHintsText] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const selectedScene =
    SCENE_3D_CATALOG.find((s) => s.type === sceneType) ?? SCENE_3D_CATALOG[0];

  const togglePrereq = (id: string) => {
    setPrerequisites((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const handleLanguageChange = (next: CodeLanguage) => {
    const prevDefault = DEFAULT_STARTER_BY_LANG[language];
    setLanguage(next);
    if (!starterCode.trim() || starterCode === prevDefault) {
      setStarterCode(DEFAULT_STARTER_BY_LANG[next]);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (!title.trim()) {
      setError('Problem title is required.');
      return;
    }
    if (!problemStatement.trim()) {
      setError('Add a short problem statement.');
      return;
    }

    const baseSlug = slugify(title) || `custom-${Date.now()}`;
    const id = `custom-${baseSlug}-${Date.now().toString(36).slice(-4)}`;
    const validFormulas = formulas
      .filter((f) => f.latex.trim().length > 0)
      .map((f) => ({
        label: f.label.trim() || 'Formula',
        latex: f.latex.trim(),
        explanation: f.explanation.trim(),
      }));

    const payload: Omit<ProblemDefinition, 'isCustom'> = {
      id,
      slug: baseSlug,
      title: title.trim(),
      track,
      tier,
      difficulty,
      estimatedMinutes: Math.max(5, Math.min(240, Number(estimatedMinutes) || 30)),
      prerequisites,
      tagline: tagline.trim() || `Custom ${TRACK_STYLES[track].label} engineering drill.`,
      problemStatement: problemStatement.trim(),
      whyItMatters:
        whyItMatters.trim() ||
        'Built as part of your personal Low-Level Forge progression backlog.',
      mathFormulas: validFormulas,
      scene3D: {
        type: selectedScene?.type ?? 'thread-grid-3d',
        title: selectedScene?.label ?? '3D Kernel Visualizer',
        subtitle: selectedScene?.description ?? 'Interactive spatial mapping for this problem.',
        defaultParams: { ...(selectedScene?.defaultParams ?? {}) },
        annotations: [...(selectedScene?.annotations ?? [])],
      },
      language,
      starterCode: starterCode.trim() || DEFAULT_STARTER_BY_LANG[language],
      referenceSolution: referenceSolution.trim() || starterCode.trim(),
      hints: hintsText
        .split('\n')
        .map((line) => line.trim())
        .filter(Boolean),
      testCases: [
        {
          id: 'impl-check',
          name: 'Implementation Complete',
          description: 'Remove TODO placeholders and provide a working implementation.',
          forbiddenPatterns: ['TODO'],
        },
      ],
      extensions: {
        quant: quantNote.trim() || undefined,
        hft: hftNote.trim() || undefined,
        math: mathNote.trim() || undefined,
      },
    };

    try {
      setSubmitting(true);
      await onCreate(payload);
      // Reset core fields for next creation
      setTitle('');
      setTagline('');
      setProblemStatement('');
      setWhyItMatters('');
      setPrerequisites([]);
      setQuantNote('');
      setHftNote('');
      setMathNote('');
      setHintsText('');
      setReferenceSolution('');
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create custom problem.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="relative flex max-h-[90vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-slate-700/80 bg-[#0b101b] shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-800/80 px-6 py-4">
          <div>
            <h2 className="text-lg font-bold text-slate-100">Add Custom Forge Problem</h2>
            <p className="text-xs text-slate-400">
              Extend your skill DAG with any CUDA, Triton, PyTorch, Math, Quant, or HFT drill.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-800 bg-slate-900/70 p-2 text-slate-400 transition hover:border-slate-700 hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Scrollable body */}
        <form id="custom-problem-form" onSubmit={handleSubmit} className="overflow-y-auto px-6 py-5 space-y-5">
          {error && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-950/35 px-4 py-2.5 text-xs text-rose-200">
              {error}
            </div>
          )}

          {/* Core metadata */}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="md:col-span-2">
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Problem Title *
              </label>
              <input
                type="text"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="e.g., Bank-Conflict-Free Shared Memory Transpose"
                className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-cyan-500/60 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">Track</label>
              <div className="flex flex-wrap gap-1.5">
                {TRACK_ORDER.map((id) => {
                  const st = TRACK_STYLES[id];
                  const active = track === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => {
                        setTrack(id);
                        if (id === 'cuda') handleLanguageChange('cuda');
                        else if (id === 'hft') handleLanguageChange('cpp');
                        else handleLanguageChange('python');
                      }}
                      className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                        active ? st.badgeActive : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {st.shortLabel}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">Tier</label>
                <select
                  value={tier}
                  onChange={(e) => setTier(Number(e.target.value) as 1 | 2 | 3 | 4 | 5)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-2.5 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
                >
                  {[1, 2, 3, 4, 5].map((t) => (
                    <option key={t} value={t}>
                      Tier {t}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">Difficulty</label>
                <select
                  value={difficulty}
                  onChange={(e) => setDifficulty(e.target.value as Difficulty)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-2.5 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
                >
                  <option value="foundations">Foundations</option>
                  <option value="intermediate">Intermediate</option>
                  <option value="advanced">Advanced</option>
                  <option value="frontier">Frontier</option>
                </select>
              </div>
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">Est. Min</label>
                <input
                  type="number"
                  min={5}
                  max={240}
                  value={estimatedMinutes}
                  onChange={(e) => setEstimatedMinutes(Number(e.target.value))}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-2.5 py-2 font-mono text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
                />
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">Language</label>
              <select
                value={language}
                onChange={(e) => handleLanguageChange(e.target.value as CodeLanguage)}
                className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
              >
                <option value="cuda">CUDA C++ (.cu)</option>
                <option value="python">Python / Triton / PyTorch (.py)</option>
                <option value="cpp">C++20 Low-Latency (.cpp)</option>
              </select>
            </div>

            <div>
              <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-300">
                <Box className="h-3.5 w-3.5 text-cyan-400" />
                <span>Linked 3D Visualization</span>
              </label>
              <select
                value={sceneType}
                onChange={(e) => setSceneType(e.target.value as Scene3DType)}
                className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
              >
                {SCENE_3D_CATALOG.map((scene) => (
                  <option key={scene.type} value={scene.type}>
                    {scene.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Prerequisites */}
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Prerequisites ({prerequisites.length} selected)
            </label>
            <div className="flex max-h-28 flex-wrap gap-1.5 overflow-y-auto rounded-xl border border-slate-800/80 bg-slate-950/50 p-2.5">
              {existingProblems.map((p) => {
                const selected = prerequisites.includes(p.id);
                const st = TRACK_STYLES[p.track];
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => togglePrereq(p.id)}
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-2 py-1 text-[11px] transition ${
                      selected
                        ? st.badgeActive
                        : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                    }`}
                  >
                    <span className={`h-1.5 w-1.5 rounded-full ${st.dot}`} />
                    <span className="max-w-[180px] truncate">{p.title}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Descriptions */}
          <div className="space-y-3">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">Tagline</label>
              <input
                type="text"
                value={tagline}
                onChange={(e) => setTagline(e.target.value)}
                placeholder="One-line engineering hook shown on the skill tree node"
                className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3.5 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500/60 focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Problem Statement *
                </label>
                <textarea
                  rows={4}
                  value={problemStatement}
                  onChange={(e) => setProblemStatement(e.target.value)}
                  placeholder="Describe inputs, outputs, invariants, and performance goals..."
                  className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500/60 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Why It Matters
                </label>
                <textarea
                  rows={4}
                  value={whyItMatters}
                  onChange={(e) => setWhyItMatters(e.target.value)}
                  placeholder="Memory bandwidth, latency budget, numerical stability, or production impact..."
                  className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500/60 focus:outline-none"
                />
              </div>
            </div>
          </div>

          {/* LaTeX formulas */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <label className="text-xs font-medium text-slate-300">
                LaTeX Math Equations (live preview)
              </label>
              <button
                type="button"
                onClick={() =>
                  setFormulas((prev) => [...prev, { label: '', latex: '', explanation: '' }])
                }
                className="inline-flex items-center gap-1 rounded-lg border border-sky-500/30 bg-sky-500/10 px-2.5 py-1 text-[11px] font-medium text-sky-300 transition hover:bg-sky-500/20"
              >
                <Plus className="h-3 w-3" />
                Add Equation
              </button>
            </div>

            {formulas.map((f, idx) => (
              <div
                key={idx}
                className="space-y-2 rounded-xl border border-slate-800/80 bg-slate-950/45 p-3"
              >
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    value={f.label}
                    onChange={(e) =>
                      setFormulas((prev) =>
                        prev.map((item, i) => (i === idx ? { ...item, label: e.target.value } : item))
                      )
                    }
                    placeholder="Label (e.g., Arithmetic Intensity)"
                    className="w-48 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 text-xs text-slate-100 focus:border-sky-500/60 focus:outline-none"
                  />
                  <input
                    type="text"
                    value={f.latex}
                    onChange={(e) =>
                      setFormulas((prev) =>
                        prev.map((item, i) => (i === idx ? { ...item, latex: e.target.value } : item))
                      )
                    }
                    placeholder="LaTeX expression..."
                    className="flex-1 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 font-mono text-xs text-sky-200 focus:border-sky-500/60 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => setFormulas((prev) => prev.filter((_, i) => i !== idx))}
                    className="rounded-lg p-1.5 text-slate-500 hover:bg-rose-500/15 hover:text-rose-300"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
                <input
                  type="text"
                  value={f.explanation}
                  onChange={(e) =>
                    setFormulas((prev) =>
                      prev.map((item, i) =>
                        i === idx ? { ...item, explanation: e.target.value } : item
                      )
                    )
                  }
                  placeholder="Short intuition or derivation note"
                  className="w-full rounded-lg border border-slate-800 bg-slate-900/60 px-2.5 py-1.5 text-xs text-slate-300 focus:border-sky-500/60 focus:outline-none"
                />
                {f.latex.trim() && (
                  <MathBlock
                    latex={f.latex}
                    label={f.label || `Preview #${idx + 1}`}
                    compact
                  />
                )}
              </div>
            ))}
          </div>

          {/* Code */}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Starter Code
              </label>
              <textarea
                rows={7}
                value={starterCode}
                onChange={(e) => setStarterCode(e.target.value)}
                className="code-editor w-full rounded-xl border border-slate-800 bg-[#060911] p-3 text-xs text-slate-200 focus:border-cyan-500/60 focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Reference Solution (optional)
              </label>
              <textarea
                rows={7}
                value={referenceSolution}
                onChange={(e) => setReferenceSolution(e.target.value)}
                placeholder="Paste a clean reference implementation for self-review..."
                className="code-editor w-full rounded-xl border border-slate-800 bg-[#060911] p-3 text-xs text-slate-200 placeholder-slate-600 focus:border-cyan-500/60 focus:outline-none"
              />
            </div>
          </div>

          {/* Extensions + Hints */}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-violet-300">
                Quant Research Bridge
              </label>
              <textarea
                rows={2}
                value={quantNote}
                onChange={(e) => setQuantNote(e.target.value)}
                placeholder="Factor modeling, covariance, Monte Carlo..."
                className="w-full rounded-xl border border-violet-500/20 bg-violet-950/15 px-3 py-2 text-xs text-slate-200 placeholder-slate-500 focus:border-violet-400/50 focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-rose-300">
                HFT Systems Bridge
              </label>
              <textarea
                rows={2}
                value={hftNote}
                onChange={(e) => setHftNote(e.target.value)}
                placeholder="Cache lines, tail latency, orderbooks..."
                className="w-full rounded-xl border border-rose-500/20 bg-rose-950/15 px-3 py-2 text-xs text-slate-200 placeholder-slate-500 focus:border-rose-400/50 focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-sky-300">
                Deeper Math Bridge
              </label>
              <textarea
                rows={2}
                value={mathNote}
                onChange={(e) => setMathNote(e.target.value)}
                placeholder="Linear algebra, measure theory, PDEs..."
                className="w-full rounded-xl border border-sky-500/20 bg-sky-950/15 px-3 py-2 text-xs text-slate-200 placeholder-slate-500 focus:border-sky-400/50 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Hints (one per line)
            </label>
            <textarea
              rows={2}
              value={hintsText}
              onChange={(e) => setHintsText(e.target.value)}
              placeholder="Check thread bounds before indexing shared memory.&#10;Pad shared tile width by +1 to eliminate 32-way bank conflicts."
              className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3 py-2 text-xs text-slate-200 placeholder-slate-500 focus:border-cyan-500/60 focus:outline-none"
            />
          </div>
        </form>

        {/* Footer */}
        <div className="flex items-center justify-end gap-2.5 border-t border-slate-800/80 bg-[#080c15] px-6 py-3.5">
          <button
            type="button"
            onClick={onClose}
            className="rounded-xl border border-slate-800 bg-slate-900 px-4 py-2 text-xs font-medium text-slate-300 transition hover:border-slate-700 hover:text-slate-100"
          >
            Cancel
          </button>
          <button
            type="submit"
            form="custom-problem-form"
            disabled={submitting}
            className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-400/50 bg-emerald-500/20 px-4 py-2 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/30 disabled:opacity-50"
          >
            <Plus className="h-3.5 w-3.5" />
            {submitting ? 'Saving...' : 'Create Problem'}
          </button>
        </div>
      </div>
    </div>
  );
}
