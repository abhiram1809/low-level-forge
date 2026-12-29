import { useMemo, useRef, useState } from 'react';
import { ChevronDown, Palette } from 'lucide-react';
import type { CodeLanguage } from '@shared/types';
import {
  EDITOR_THEMES,
  EDITOR_THEME_LIST,
  type EditorTheme,
  type EditorThemeId,
  type TokenType,
  tokenizeCode,
} from './editorThemes';

interface CodeEditorProps {
  value: string;
  language: CodeLanguage;
  themeId: EditorThemeId;
  readOnly?: boolean;
  indentUnit: string;
  onChange: (next: string) => void;
  onRunShortcut: () => void;
}

function getTokenColor(type: TokenType, theme: EditorTheme): string {
  switch (type) {
    case 'comment':
      return theme.comment;
    case 'string':
      return theme.string;
    case 'keyword':
      return theme.keyword;
    case 'qualifier':
      return theme.qualifier;
    case 'type':
      return theme.type;
    case 'func':
      return theme.func;
    case 'number':
      return theme.number;
    case 'operator':
      return theme.operator;
    case 'decorator':
      return theme.decorator;
    default:
      return theme.text;
  }
}

export function CodeEditor({
  value,
  language,
  themeId,
  readOnly = false,
  indentUnit,
  onChange,
  onRunShortcut,
}: CodeEditorProps) {
  const theme = EDITOR_THEMES[themeId] ?? EDITOR_THEMES.monokai;
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const preRef = useRef<HTMLPreElement>(null);
  const gutterRef = useRef<HTMLDivElement>(null);
  const [activeLine, setActiveLine] = useState(1);

  const tokens = useMemo(() => tokenizeCode(value, language), [value, language]);

  const lineCount = useMemo(
    () => Math.max(14, value.split('\n').length),
    [value]
  );

  const updateCursorLine = (target: HTMLTextAreaElement) => {
    const pos = target.selectionStart ?? 0;
    let line = 1;
    for (let i = 0; i < pos; i++) {
      if (target.value.charCodeAt(i) === 10) line++;
    }
    setActiveLine(line);
  };

  const syncScroll = (target: HTMLTextAreaElement) => {
    if (preRef.current) {
      preRef.current.scrollTop = target.scrollTop;
      preRef.current.scrollLeft = target.scrollLeft;
    }
    if (gutterRef.current) {
      gutterRef.current.scrollTop = target.scrollTop;
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      if (!readOnly) onRunShortcut();
      return;
    }

    if (e.key === 'Tab' && !readOnly) {
      e.preventDefault();
      const target = e.currentTarget;
      const start = target.selectionStart;
      const end = target.selectionEnd;

      if (e.shiftKey) {
        const lineStart = value.lastIndexOf('\n', start - 1) + 1;
        const linePrefix = value.slice(lineStart, lineStart + indentUnit.length);
        if (linePrefix === indentUnit) {
          const nextCode =
            value.slice(0, lineStart) + value.slice(lineStart + indentUnit.length);
          onChange(nextCode);
          requestAnimationFrame(() => {
            target.selectionStart = Math.max(lineStart, start - indentUnit.length);
            target.selectionEnd = Math.max(lineStart, end - indentUnit.length);
            updateCursorLine(target);
          });
        }
      } else {
        const nextCode = value.slice(0, start) + indentUnit + value.slice(end);
        onChange(nextCode);
        requestAnimationFrame(() => {
          target.selectionStart = target.selectionEnd = start + indentUnit.length;
          updateCursorLine(target);
        });
      }
    }
  };

  const sharedTypography: React.CSSProperties = {
    fontFamily: "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace",
    fontSize: '13px',
    lineHeight: '21px',
    tabSize: indentUnit.length,
    letterSpacing: '0px',
  };

  return (
    <div
      className="relative flex flex-1 overflow-hidden"
      style={{ backgroundColor: theme.bg }}
    >
      {/* Synchronized Line Numbers Gutter */}
      <div
        ref={gutterRef}
        aria-hidden="true"
        className="select-none overflow-hidden py-3 pr-3 pl-2.5 text-right"
        style={{
          ...sharedTypography,
          minWidth: '3.25rem',
          backgroundColor: theme.gutterBg,
          borderRight: `1px solid ${theme.gutterBorder}`,
        }}
      >
        {Array.from({ length: lineCount }, (_, idx) => {
          const num = idx + 1;
          const isCurrent = num === activeLine && !readOnly;
          return (
            <div
              key={num}
              style={{
                color: isCurrent ? theme.gutterActiveText : theme.gutterText,
                fontWeight: isCurrent ? 600 : 400,
              }}
            >
              {num}
            </div>
          );
        })}
      </div>

      {/* Layered Highlight Pre + Interactive Textarea */}
      <div className="relative flex-1 overflow-hidden">
        {/* Highlighted code layer */}
        <pre
          ref={preRef}
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 m-0 overflow-hidden whitespace-pre p-3"
          style={{
            ...sharedTypography,
            color: theme.text,
            backgroundColor: 'transparent',
          }}
        >
          <code>
            {tokens.map((tok, idx) => (
              <span
                key={idx}
                style={{
                  color: getTokenColor(tok.type, theme),
                  fontStyle: tok.type === 'comment' || tok.type === 'type' ? 'italic' : 'normal',
                }}
              >
                {tok.text}
              </span>
            ))}
            {/* Trailing newline ensures last blank line renders identical height */}
            {value.endsWith('\n') ? '\n ' : '\n'}
          </code>
        </pre>

        {/* Editable transparent textarea */}
        <textarea
          ref={textareaRef}
          value={value}
          readOnly={readOnly}
          spellCheck={false}
          autoCapitalize="off"
          autoComplete="off"
          autoCorrect="off"
          wrap="off"
          onChange={(e) => {
            if (!readOnly) {
              onChange(e.target.value);
              updateCursorLine(e.currentTarget);
            }
          }}
          onKeyDown={handleKeyDown}
          onKeyUp={(e) => updateCursorLine(e.currentTarget)}
          onClick={(e) => updateCursorLine(e.currentTarget)}
          onScroll={(e) => syncScroll(e.currentTarget)}
          className="code-editor relative z-10 h-full w-full resize-none overflow-auto whitespace-pre bg-transparent p-3 focus:outline-none"
          style={{
            ...sharedTypography,
            color: 'transparent',
            WebkitTextFillColor: 'transparent',
            caretColor: theme.caret,
          }}
        />
      </div>
    </div>
  );
}

interface EditorThemePickerProps {
  themeId: EditorThemeId;
  onChange: (next: EditorThemeId) => void;
}

export function EditorThemePicker({ themeId, onChange }: EditorThemePickerProps) {
  const [open, setOpen] = useState(false);
  const current = EDITOR_THEMES[themeId] ?? EDITOR_THEMES.monokai;

  return (
    <div className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        title="Switch editor color theme"
        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/90 px-2.5 py-1 text-[11px] font-medium text-slate-200 transition hover:border-slate-700 hover:text-white"
      >
        <Palette className="h-3 w-3 text-amber-300" />
        <span className="hidden sm:inline">{current.name}</span>
        <span className="flex items-center gap-0.5">
          {current.swatches.slice(1).map((hex, i) => (
            <span
              key={i}
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: hex }}
            />
          ))}
        </span>
        <ChevronDown className="h-3 w-3 text-slate-500" />
      </button>

      {open && (
        <>
          <div
            className="fixed inset-0 z-30"
            onClick={() => setOpen(false)}
          />
          <div className="absolute right-0 top-full z-40 mt-1.5 w-48 overflow-hidden rounded-xl border border-slate-700/90 bg-[#0b101d] p-1 shadow-2xl">
            <div className="px-2.5 py-1 font-mono text-[9px] font-semibold uppercase tracking-wider text-slate-500">
              Editor Theme
            </div>
            {EDITOR_THEME_LIST.map((t) => {
              const selected = t.id === current.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => {
                    onChange(t.id);
                    setOpen(false);
                  }}
                  className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left text-xs transition ${
                    selected
                      ? 'bg-slate-800 text-white font-semibold'
                      : 'text-slate-300 hover:bg-slate-800/60 hover:text-white'
                  }`}
                >
                  <span>{t.name}</span>
                  <span className="flex items-center gap-1">
                    {t.swatches.map((hex, idx) => (
                      <span
                        key={idx}
                        className="h-2.5 w-2.5 rounded-full ring-1 ring-white/15"
                        style={{ backgroundColor: hex }}
                      />
                    ))}
                  </span>
                </button>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
