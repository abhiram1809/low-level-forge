import type { CodeLanguage } from '@shared/types';

export type EditorThemeId =
  | 'monokai'
  | 'dracula'
  | 'tokyo-night'
  | 'one-dark'
  | 'gruvbox'
  | 'nord';

export interface EditorTheme {
  id: EditorThemeId;
  name: string;
  bg: string;
  gutterBg: string;
  gutterBorder: string;
  gutterText: string;
  gutterActiveText: string;
  activeLineBg: string;
  selectionBg: string;
  caret: string;
  text: string;
  comment: string;
  keyword: string;
  qualifier: string;
  type: string;
  func: string;
  string: string;
  number: string;
  operator: string;
  decorator: string;
  swatches: [string, string, string, string];
}

export const EDITOR_THEMES: Record<EditorThemeId, EditorTheme> = {
  monokai: {
    id: 'monokai',
    name: 'Monokai',
    bg: '#272822',
    gutterBg: '#20211c',
    gutterBorder: '#383a30',
    gutterText: '#75715e',
    gutterActiveText: '#f8f8f2',
    activeLineBg: 'rgba(255, 255, 255, 0.05)',
    selectionBg: '#49483e',
    caret: '#f8f8f0',
    text: '#f8f8f2',
    comment: '#75715e',
    keyword: '#f92672',
    qualifier: '#fd971f',
    type: '#66d9ef',
    func: '#a6e22e',
    string: '#e6db74',
    number: '#ae81ff',
    operator: '#f92672',
    decorator: '#a6e22e',
    swatches: ['#272822', '#f92672', '#a6e22e', '#66d9ef'],
  },
  dracula: {
    id: 'dracula',
    name: 'Dracula',
    bg: '#282a36',
    gutterBg: '#21222c',
    gutterBorder: '#383b4d',
    gutterText: '#6272a4',
    gutterActiveText: '#f8f8f2',
    activeLineBg: 'rgba(68, 71, 90, 0.45)',
    selectionBg: '#44475a',
    caret: '#f8f8f2',
    text: '#f8f8f2',
    comment: '#6272a4',
    keyword: '#ff79c6',
    qualifier: '#ffb86c',
    type: '#8be9fd',
    func: '#50fa7b',
    string: '#f1fa8c',
    number: '#bd93f9',
    operator: '#ff79c6',
    decorator: '#50fa7b',
    swatches: ['#282a36', '#ff79c6', '#50fa7b', '#8be9fd'],
  },
  'tokyo-night': {
    id: 'tokyo-night',
    name: 'Tokyo Night',
    bg: '#1a1b26',
    gutterBg: '#16161e',
    gutterBorder: '#292e42',
    gutterText: '#565f89',
    gutterActiveText: '#c0caf5',
    activeLineBg: 'rgba(41, 46, 66, 0.5)',
    selectionBg: '#33467c',
    caret: '#c0caf5',
    text: '#c0caf5',
    comment: '#565f89',
    keyword: '#bb9af7',
    qualifier: '#f7768e',
    type: '#2ac3de',
    func: '#7aa2f7',
    string: '#9ece6a',
    number: '#ff9e64',
    operator: '#89ddff',
    decorator: '#e0af68',
    swatches: ['#1a1b26', '#bb9af7', '#7aa2f7', '#9ece6a'],
  },
  'one-dark': {
    id: 'one-dark',
    name: 'One Dark Pro',
    bg: '#282c34',
    gutterBg: '#21252b',
    gutterBorder: '#353b45',
    gutterText: '#636d83',
    gutterActiveText: '#abb2bf',
    activeLineBg: 'rgba(44, 49, 60, 0.7)',
    selectionBg: '#3e4451',
    caret: '#528bff',
    text: '#abb2bf',
    comment: '#5c6370',
    keyword: '#c678dd',
    qualifier: '#e06c75',
    type: '#e5c07b',
    func: '#61afef',
    string: '#98c379',
    number: '#d19a66',
    operator: '#56b6c2',
    decorator: '#e5c07b',
    swatches: ['#282c34', '#c678dd', '#61afef', '#98c379'],
  },
  gruvbox: {
    id: 'gruvbox',
    name: 'Gruvbox Dark',
    bg: '#282828',
    gutterBg: '#1d2021',
    gutterBorder: '#3c3836',
    gutterText: '#7c6f64',
    gutterActiveText: '#ebdbb2',
    activeLineBg: 'rgba(60, 56, 54, 0.55)',
    selectionBg: '#504945',
    caret: '#ebdbb2',
    text: '#ebdbb2',
    comment: '#928374',
    keyword: '#fb4934',
    qualifier: '#fe8019',
    type: '#83a598',
    func: '#b8bb26',
    string: '#fabd2f',
    number: '#d3869b',
    operator: '#fe8019',
    decorator: '#b8bb26',
    swatches: ['#282828', '#fb4934', '#b8bb26', '#fabd2f'],
  },
  nord: {
    id: 'nord',
    name: 'Nord',
    bg: '#2e3440',
    gutterBg: '#272c36',
    gutterBorder: '#3b4252',
    gutterText: '#616e88',
    gutterActiveText: '#d8dee9',
    activeLineBg: 'rgba(59, 66, 82, 0.6)',
    selectionBg: '#434c5e',
    caret: '#88c0d0',
    text: '#d8dee9',
    comment: '#616e88',
    keyword: '#81a1c1',
    qualifier: '#d08770',
    type: '#8fbcbb',
    func: '#88c0d0',
    string: '#a3be8c',
    number: '#b48ead',
    operator: '#81a1c1',
    decorator: '#ebcb8b',
    swatches: ['#2e3440', '#81a1c1', '#88c0d0', '#a3be8c'],
  },
};

export const EDITOR_THEME_LIST: EditorTheme[] = Object.values(EDITOR_THEMES);

export const DEFAULT_EDITOR_THEME: EditorThemeId = 'monokai';

const THEME_STORAGE_KEY = 'llf_editor_theme_v1';

export function loadStoredEditorTheme(): EditorThemeId {
  try {
    const raw = localStorage.getItem(THEME_STORAGE_KEY);
    if (raw && raw in EDITOR_THEMES) return raw as EditorThemeId;
  } catch {
    // ignore storage errors
  }
  return DEFAULT_EDITOR_THEME;
}

export function saveStoredEditorTheme(themeId: EditorThemeId): void {
  try {
    localStorage.setItem(THEME_STORAGE_KEY, themeId);
  } catch {
    // ignore storage errors
  }
}

export type TokenType =
  | 'plain'
  | 'comment'
  | 'string'
  | 'keyword'
  | 'qualifier'
  | 'type'
  | 'func'
  | 'number'
  | 'operator'
  | 'decorator';

export interface CodeToken {
  type: TokenType;
  text: string;
}

const PY_KEYWORDS = new Set([
  'and', 'as', 'assert', 'async', 'await', 'break', 'class', 'continue',
  'def', 'del', 'elif', 'else', 'except', 'finally', 'for', 'from',
  'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal', 'not',
  'or', 'pass', 'raise', 'return', 'try', 'while', 'with', 'yield',
  'True', 'False', 'None',
]);

const PY_QUALIFIERS = new Set([
  'self', 'cls', 'ctx', 'tl', 'triton', 'torch', 'math',
]);

const PY_TYPES = new Set([
  'int', 'float', 'bool', 'str', 'list', 'dict', 'tuple', 'set',
  'bytes', 'object', 'Tensor', 'constexpr', 'float16', 'float32',
  'bfloat16', 'int32', 'int64', 'uint32', 'Function', 'Any', 'Optional',
]);

const CPP_KEYWORDS = new Set([
  'alignas', 'alignof', 'and', 'auto', 'break', 'case', 'catch', 'class',
  'const', 'constexpr', 'consteval', 'continue', 'default', 'delete', 'do',
  'else', 'enum', 'explicit', 'extern', 'false', 'for', 'friend', 'goto',
  'if', 'inline', 'mutable', 'namespace', 'new', 'noexcept', 'nullptr',
  'operator', 'private', 'protected', 'public', 'register', 'return',
  'sizeof', 'static', 'static_assert', 'static_cast', 'reinterpret_cast',
  'struct', 'switch', 'template', 'this', 'throw', 'true', 'try', 'typedef',
  'typename', 'union', 'using', 'virtual', 'volatile', 'while',
]);

const CUDA_QUALIFIERS = new Set([
  '__global__', '__device__', '__host__', '__shared__', '__constant__',
  '__restrict__', '__forceinline__', '__launch_bounds__', '__align__',
  'threadIdx', 'blockIdx', 'blockDim', 'gridDim', 'warpSize',
  '__syncthreads', '__syncwarp', '__shfl_down_sync', '__shfl_xor_sync',
  '__shfl_sync', '__ballot_sync', 'atomicAdd', 'atomicMax', 'atomicCAS',
  'cudaMalloc', 'cudaMemcpy', 'cudaFree', 'cudaDeviceSynchronize',
  'cudaMemcpyHostToDevice', 'cudaMemcpyDeviceToHost', 'std',
]);

const CPP_TYPES = new Set([
  'void', 'bool', 'char', 'short', 'int', 'long', 'float', 'double',
  'signed', 'unsigned', 'size_t', 'ptrdiff_t', 'int8_t', 'uint8_t',
  'int16_t', 'uint16_t', 'int32_t', 'uint32_t', 'int64_t', 'uint64_t',
  'half', 'half2', 'float2', 'float4', 'dim3', 'cudaError_t',
  'vector', 'array', 'atomic', 'map', 'unordered_map', 'deque', 'string',
  'memory_order_acquire', 'memory_order_release', 'memory_order_relaxed',
  'Tensor', 'at', 'c10',
]);

export function tokenizeCode(code: string, language: CodeLanguage): CodeToken[] {
  const isPython = language === 'python';
  const keywords = isPython ? PY_KEYWORDS : CPP_KEYWORDS;
  const qualifiers = isPython ? PY_QUALIFIERS : CUDA_QUALIFIERS;
  const types = isPython ? PY_TYPES : CPP_TYPES;

  const tokens: CodeToken[] = [];
  const len = code.length;
  let i = 0;

  const push = (type: TokenType, text: string) => {
    if (!text) return;
    const prev = tokens[tokens.length - 1];
    if (prev && prev.type === type) {
      prev.text += text;
    } else {
      tokens.push({ type, text });
    }
  };

  while (i < len) {
    const ch = code[i];

    // Comments
    if (isPython && ch === '#') {
      let end = code.indexOf('\n', i);
      if (end === -1) end = len;
      push('comment', code.slice(i, end));
      i = end;
      continue;
    }

    if (!isPython && ch === '/' && code[i + 1] === '/') {
      let end = code.indexOf('\n', i);
      if (end === -1) end = len;
      push('comment', code.slice(i, end));
      i = end;
      continue;
    }

    if (!isPython && ch === '/' && code[i + 1] === '*') {
      let end = code.indexOf('*/', i + 2);
      end = end === -1 ? len : end + 2;
      push('comment', code.slice(i, end));
      i = end;
      continue;
    }

    // C++ / CUDA preprocessor directives at line start
    if (!isPython && ch === '#' && (i === 0 || code[i - 1] === '\n' || /^\s+$/.test(code.slice(code.lastIndexOf('\n', i - 1) + 1, i)))) {
      let j = i + 1;
      while (j < len && /[a-zA-Z_]/.test(code[j])) j++;
      push('decorator', code.slice(i, j));
      i = j;
      continue;
    }

    // Python decorators (@triton.jit)
    if (isPython && ch === '@') {
      let j = i + 1;
      while (j < len && /[a-zA-Z0-9_.]/.test(code[j])) j++;
      if (j > i + 1) {
        push('decorator', code.slice(i, j));
        i = j;
        continue;
      }
    }

    // Python triple-quoted strings
    if (
      isPython &&
      ((ch === '"' && code[i + 1] === '"' && code[i + 2] === '"') ||
        (ch === "'" && code[i + 1] === "'" && code[i + 2] === "'"))
    ) {
      const delim = code.slice(i, i + 3);
      let end = code.indexOf(delim, i + 3);
      end = end === -1 ? len : end + 3;
      push('string', code.slice(i, end));
      i = end;
      continue;
    }

    // Strings & chars
    if (ch === '"' || ch === "'") {
      const quote = ch;
      let j = i + 1;
      while (j < len && code[j] !== quote && code[j] !== '\n') {
        if (code[j] === '\\') j++;
        j++;
      }
      if (j < len && code[j] === quote) j++;
      push('string', code.slice(i, j));
      i = j;
      continue;
    }

    // Numbers (hex, float, scientific, suffixes like 1.0f, 32u)
    if (/[0-9]/.test(ch) || (ch === '.' && /[0-9]/.test(code[i + 1] || ''))) {
      let j = i;
      if (ch === '0' && (code[i + 1] === 'x' || code[i + 1] === 'X')) {
        j += 2;
        while (j < len && /[0-9a-fA-F_uUlL]/.test(code[j])) j++;
      } else {
        while (j < len && /[0-9._]/.test(code[j])) j++;
        if (j < len && (code[j] === 'e' || code[j] === 'E')) {
          j++;
          if (j < len && (code[j] === '+' || code[j] === '-')) j++;
          while (j < len && /[0-9_]/.test(code[j])) j++;
        }
        while (j < len && /[fFuUlL]/.test(code[j])) j++;
      }
      push('number', code.slice(i, j));
      i = j;
      continue;
    }

    // Identifiers
    if (/[a-zA-Z_]/.test(ch)) {
      let j = i + 1;
      while (j < len && /[a-zA-Z0-9_]/.test(code[j])) j++;
      const word = code.slice(i, j);

      // Peek ahead for function call `foo(`
      let k = j;
      while (k < len && (code[k] === ' ' || code[k] === '\t')) k++;
      const isCall = code[k] === '(';

      if (qualifiers.has(word)) {
        push('qualifier', word);
      } else if (keywords.has(word)) {
        push('keyword', word);
      } else if (types.has(word)) {
        push('type', word);
      } else if (isCall) {
        push('func', word);
      } else if (/^[A-Z][A-Z0-9_]{1,}$/.test(word)) {
        // UPPER_SNAKE_CASE constants / macros (BLOCK_SIZE, TILE_DIM)
        push('number', word);
      } else {
        push('plain', word);
      }
      i = j;
      continue;
    }

    // Operators
    if (/[+\-*/%=!<>&|^~?:]/.test(ch)) {
      push('operator', ch);
      i++;
      continue;
    }

    push('plain', ch);
    i++;
  }

  return tokens;
}
