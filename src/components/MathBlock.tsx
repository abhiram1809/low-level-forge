import { useMemo, useState } from 'react';
import katex from 'katex';
import { Check, Copy, Sigma } from 'lucide-react';

interface MathBlockProps {
  latex: string;
  label?: string;
  explanation?: string;
  accentClass?: string;
  compact?: boolean;
}

export function MathBlock({
  latex,
  label,
  explanation,
  accentClass = 'border-sky-500/25',
  compact = false,
}: MathBlockProps) {
  const [copied, setCopied] = useState(false);

  const rendered = useMemo(() => {
    try {
      const html = katex.renderToString(latex, {
        displayMode: true,
        throwOnError: false,
        strict: 'ignore',
        trust: false,
      });
      return { html, error: false };
    } catch {
      return { html: '', error: true };
    }
  }, [latex]);

  const handleCopy = () => {
    navigator.clipboard?.writeText(latex).catch(() => {});
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1600);
  };

  return (
    <div
      className={`group rounded-xl border bg-[#0a0f1a]/90 transition-colors ${accentClass} ${
        compact ? 'p-3' : 'p-4'
      }`}
    >
      <div className="mb-2 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-sky-500/15 text-sky-400">
            <Sigma className="h-3 w-3" />
          </span>
          <span className="truncate font-mono text-[11px] font-semibold uppercase tracking-wider text-sky-300/90">
            {label ?? 'Equation'}
          </span>
        </div>
        <button
          type="button"
          onClick={handleCopy}
          title="Copy LaTeX"
          className="inline-flex items-center gap-1 rounded-md border border-slate-800 bg-slate-900/70 px-2 py-0.5 font-mono text-[10px] text-slate-400 opacity-75 transition hover:border-slate-700 hover:text-slate-200 group-hover:opacity-100"
        >
          {copied ? (
            <>
              <Check className="h-2.5 w-2.5 text-emerald-400" />
              <span className="text-emerald-300">Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-2.5 w-2.5" />
              <span>TeX</span>
            </>
          )}
        </button>
      </div>

      <div className="overflow-x-auto rounded-lg border border-slate-800/70 bg-[#060911] px-3 py-2">
        {rendered.error ? (
          <code className="text-xs text-rose-300">{latex}</code>
        ) : (
          <div
            className="min-w-fit text-center"
            dangerouslySetInnerHTML={{ __html: rendered.html }}
          />
        )}
      </div>

      {explanation && (
        <p className="mt-2.5 text-xs leading-relaxed text-slate-400">{explanation}</p>
      )}
    </div>
  );
}

export function InlineMath({ latex, className = '' }: { latex: string; className?: string }) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(latex, {
        displayMode: false,
        throwOnError: false,
        strict: 'ignore',
        trust: false,
      });
    } catch {
      return '';
    }
  }, [latex]);

  if (!html) {
    return <code className={`font-mono text-xs text-sky-300 ${className}`}>{latex}</code>;
  }

  return (
    <span
      className={`inline-block align-middle ${className}`}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
