import { execFile, spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import type { CodeRunResult, ProblemDefinition } from '../shared/types.ts';
import {
  getCachedVerification,
  getCoachConfig,
  setCachedVerification,
} from './db.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');
const VERIFY_SCHEMA_PATH = path.join(__dirname, 'verify-schema.json');

const execFileAsync = promisify(execFile);
const RUN_TIMEOUT_MS = 5000;

function sha256Exact(code: string): string {
  return crypto.createHash('sha256').update(code, 'utf8').digest('hex');
}

function stripComments(code: string, isPython: boolean): string {
  if (isPython) {
    return code.replace(/#[^\n]*/g, '');
  }
  return code
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/\/\/[^\n]*/g, '');
}

function invokeSemanticVerifier(
  code: string,
  problem: ProblemDefinition,
  mode: 'cuda-semantic-verifier' | 'triton-semantic-verifier'
): Promise<{
  passed: boolean;
  summary: string;
  simulatedTrace: string;
  checks: CodeRunResult['checks'];
  optimizationTips: string[];
}> {
  return new Promise((resolve, reject) => {
    const cfg = getCoachConfig();
    const model = cfg.codexModel || 'gpt-6-luna';
    const codexBin = process.env.CODEX_BIN || 'codex';
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llf-verify-'));
    const outFile = path.join(tmpDir, 'out.json');

    const prompt = [
      `You are a strict GPU kernel simulator & semantic code verifier for Low-Level Forge (running on an AMD/CPU laptop without nvcc/CUDA hardware).`,
      `Evaluate whether the learner's submission is FUNCTIONALLY CORRECT for the problem below.`,
      ``,
      `IMPORTANT FAIRNESS RULES:`,
      `- Judge SEMANTIC correctness, NOT stylistic match to the reference solution.`,
      `- Ignore leftover "// TODO" or "# TODO" comments if the learner actually implemented the logic below them.`,
      `- Equivalent valid implementations MUST PASS! For example:`,
      `  * Computing idx via intermediate vars (int block = blockIdx.x; int idx = block*threads + thread;) is 100% equivalent to blockIdx.x * blockDim.x + threadIdx.x.`,
      `  * Guarding via "if (idx >= n) return;" is 100% equivalent to "if (idx < n) { ... }".`,
      `  * Computing ceiling division via "n % threads == 0 ? n/threads : n/threads + 1" is 100% equivalent to "(n + threads - 1) / threads" for n > 0.`,
      `- FAIL ONLY if there is an actual bug, missing required operation, race condition (e.g. missing __syncthreads()), out-of-bounds memory access, unimplemented placeholder body, or syntax error.`,
      `- Put minor style/perf improvements (like avoiding modulo or handling n < 0) into optimizationTips WITHOUT failing functionally correct code (unless the spec explicitly requires it).`,
      ``,
      `Problem: ${problem.title} [${problem.track.toUpperCase()} · ${problem.language}]`,
      `Specification:\n${problem.problemStatement}`,
      ``,
      `Expected Criteria:\n${problem.testCases.map((t, i) => `${i + 1}. ${t.name}: ${t.description}`).join('\n')}`,
      ``,
      `Reference Solution (for semantic comparison only — do not require exact syntax match):\n\`\`\`\n${problem.referenceSolution}\n\`\`\``,
      ``,
      `Learner Submission:\n\`\`\`\n${code}\n\`\`\``,
      ``,
      `Mentally simulate the learner's kernel over edge cases (e.g. n=0, n=1, n=256, n=257, non-tile-multiples), verify every requirement, and return ONLY valid JSON matching the schema.`,
    ].join('\n');

    const args = [
      'exec',
      '-m',
      model,
      '--ephemeral',
      '--skip-git-repo-check',
      '-s',
      'read-only',
      '--output-schema',
      VERIFY_SCHEMA_PATH,
      '-o',
      outFile,
      '-',
    ];

    const child = spawn(codexBin, args, {
      cwd: PROJECT_ROOT,
      stdio: ['pipe', 'pipe', 'pipe'],
      env: {
        ...process.env,
        PATH: `${process.env.PATH || ''}:${path.join(os.homedir(), '.npm-global', 'bin')}:/usr/local/bin:/usr/bin`,
      },
    });

    let stderr = '';
    let settled = false;
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        child.kill('SIGTERM');
        fs.rmSync(tmpDir, { recursive: true, force: true });
        reject(new Error(`${mode} timed out`));
      }
    }, 35_000);

    child.stderr.on('data', (chunk) => {
      stderr += String(chunk);
    });

    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      fs.rmSync(tmpDir, { recursive: true, force: true });
      reject(err);
    });

    child.on('close', (exitCode) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      try {
        if (exitCode !== 0) {
          throw new Error(`codex exited ${exitCode}: ${stderr.trim().slice(0, 200)}`);
        }
        const parsed = JSON.parse(fs.readFileSync(outFile, 'utf8').trim());
        resolve({
          passed: Boolean(parsed.passed),
          summary: String(parsed.summary || ''),
          simulatedTrace: String(parsed.simulatedTrace || ''),
          checks: Array.isArray(parsed.checks) ? parsed.checks : [],
          optimizationTips: Array.isArray(parsed.optimizationTips) ? parsed.optimizationTips : [],
        });
      } catch (err) {
        reject(err);
      } finally {
        fs.rmSync(tmpDir, { recursive: true, force: true });
      }
    });

    child.stdin.write(prompt);
    child.stdin.end();
  });
}

function hasCommand(cmd: string): Promise<boolean> {
  return execFileAsync('which', [cmd], { timeout: 2000 })
    .then(() => true)
    .catch(() => false);
}

export async function detectToolAvailability(): Promise<{
  codexAvailable: boolean;
  gppAvailable: boolean;
  pythonAvailable: boolean;
  nvccAvailable: boolean;
}> {
  const [codexAvailable, gppAvailable, pythonAvailable, nvccAvailable] = await Promise.all([
    hasCommand(process.env.CODEX_BIN || 'codex'),
    hasCommand('g++'),
    hasCommand('python3'),
    hasCommand('nvcc'),
  ]);
  return { codexAvailable, gppAvailable, pythonAvailable, nvccAvailable };
}

function checkBalancedDelimiters(code: string): { ok: boolean; detail: string } {
  const stack: string[] = [];
  const pairs: Record<string, string> = { ')': '(', ']': '[', '}': '{' };
  let inSingle = false;
  let inDouble = false;
  let inLineComment = false;
  let inBlockComment = false;

  for (let i = 0; i < code.length; i++) {
    const ch = code[i];
    const next = code[i + 1];

    if (inLineComment) {
      if (ch === '\n') inLineComment = false;
      continue;
    }
    if (inBlockComment) {
      if (ch === '*' && next === '/') {
        inBlockComment = false;
        i++;
      }
      continue;
    }
    if (inSingle) {
      if (ch === '\\') {
        i++;
        continue;
      }
      if (ch === "'") inSingle = false;
      continue;
    }
    if (inDouble) {
      if (ch === '\\') {
        i++;
        continue;
      }
      if (ch === '"') inDouble = false;
      continue;
    }

    if (ch === '/' && next === '/') {
      inLineComment = true;
      i++;
      continue;
    }
    if (ch === '/' && next === '*') {
      inBlockComment = true;
      i++;
      continue;
    }
    if (ch === "'") {
      inSingle = true;
      continue;
    }
    if (ch === '"') {
      inDouble = true;
      continue;
    }

    if (ch === '(' || ch === '[' || ch === '{') {
      stack.push(ch);
    } else if (ch === ')' || ch === ']' || ch === '}') {
      if (stack.length === 0 || stack[stack.length - 1] !== pairs[ch]) {
        return { ok: false, detail: `Unmatched '${ch}' near character offset ${i}` };
      }
      stack.pop();
    }
  }

  if (stack.length > 0) {
    return { ok: false, detail: `Unclosed '${stack[stack.length - 1]}' delimiter` };
  }
  return { ok: true, detail: 'Braces, brackets, and parentheses are balanced' };
}

function evaluatePatternTestCases(
  code: string,
  problem: ProblemDefinition
): CodeRunResult['checks'] {
  const isPython = problem.language === 'python';
  const stripped = stripComments(code, isPython);
  const starterStripped = stripComments(problem.starterCode, isPython).replace(/\s+/g, '');
  const userSubstantiallyModified =
    stripped.replace(/\s+/g, '') !== starterStripped && stripped.trim().length > 25;

  const checks: CodeRunResult['checks'] = [];

  for (const tc of problem.testCases) {
    const missing: string[] = [];
    const forbiddenFound: string[] = [];

    for (const pattern of tc.requiredPatterns ?? []) {
      try {
        const re = new RegExp(pattern, 'm');
        if (!re.test(code)) {
          missing.push(pattern);
        }
      } catch {
        if (!code.includes(pattern)) missing.push(pattern);
      }
    }

    for (const pattern of tc.forbiddenPatterns ?? []) {
      // Don't fail just because the learner kept TODO comments when real code was written
      const targetCode = /TODO/i.test(pattern) && userSubstantiallyModified ? stripped : code;
      try {
        const re = new RegExp(pattern, 'm');
        if (re.test(targetCode)) {
          forbiddenFound.push(pattern);
        }
      } catch {
        if (targetCode.includes(pattern)) forbiddenFound.push(pattern);
      }
    }

    const passed = missing.length === 0 && forbiddenFound.length === 0;
    let detail = tc.description;
    if (!passed) {
      const parts: string[] = [];
      if (missing.length > 0) parts.push(`Missing pattern(s): ${missing.join(', ')}`);
      if (forbiddenFound.length > 0) parts.push(`Remove forbidden pattern(s): ${forbiddenFound.join(', ')}`);
      detail = parts.join(' | ');
    }

    checks.push({ name: tc.name, passed, detail });
  }

  if (checks.length === 0) {
    const hasTodo = /\bTODO\b/.test(code);
    checks.push({
      name: 'Implementation complete',
      passed: !hasTodo && code.trim().length > 20,
      detail: hasTodo ? 'Remove remaining TODO placeholders.' : 'Basic implementation check passed.',
    });
  }

  return checks;
}

async function runPythonStaticAnalysis(
  code: string,
  problem: ProblemDefinition,
  startMs: number,
  reason: string
): Promise<CodeRunResult> {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llf-run-'));
  let syntaxOk = true;
  let syntaxErr = '';

  try {
    const scriptPath = path.join(tmpDir, 'kernel.py');
    fs.writeFileSync(scriptPath, code, 'utf8');
    await execFileAsync('python3', ['-m', 'py_compile', scriptPath], {
      timeout: RUN_TIMEOUT_MS,
    });
  } catch (err: unknown) {
    syntaxOk = false;
    const e = err as { stderr?: string; message?: string };
    syntaxErr = (e.stderr || e.message || 'Python syntax error').trim();
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }

  if (syntaxOk) {
    const model = getCoachConfig().codexModel || 'gpt-6-luna';
    const codeHash = sha256Exact(code);
    const cached = getCachedVerification(problem.id, 'triton-semantic-verifier', model, codeHash);
    if (cached) {
      return {
        ...cached,
        durationMs: Math.max(1, Date.now() - startMs),
        stdout: `[Cached Luna Verification · exact byte-for-byte SHA-256 ${codeHash.slice(0, 12)}]\n\n${cached.stdout}`,
      };
    }

    try {
      const sem = await invokeSemanticVerifier(code, problem, 'triton-semantic-verifier');
      const checks: CodeRunResult['checks'] = [
        { name: 'Python syntax (py_compile)', passed: true, detail: 'Valid Python syntax.' },
        ...sem.checks,
      ];
      const tipsBlock =
        sem.optimizationTips.length > 0
          ? `\n\nPerformance / Edge-Case Notes:\n${sem.optimizationTips.map((t) => `• ${t}`).join('\n')}`
          : '';
      const result: CodeRunResult = {
        passed: sem.passed && checks.every((c) => c.passed),
        executionMode: 'triton-semantic-verifier',
        stdout: `${reason}\n\n[Simulated Kernel Trace]\n${sem.simulatedTrace}\n\nSummary: ${sem.summary}${tipsBlock}`,
        stderr: '',
        durationMs: Date.now() - startMs,
        checks,
      };
      setCachedVerification(problem.id, 'triton-semantic-verifier', model, codeHash, result);
      return result;
    } catch {
      // Fall through to static analyzer
    }
  }

  const checks: CodeRunResult['checks'] = [
    {
      name: 'Python syntax (py_compile)',
      passed: syntaxOk,
      detail: syntaxOk ? 'Valid Python syntax.' : syntaxErr,
    },
    ...evaluatePatternTestCases(code, problem),
  ];

  const passed = checks.every((c) => c.passed);
  const summaryLines = checks.map((c) => `[${c.passed ? 'PASS' : 'FAIL'}] ${c.name}: ${c.detail}`);

  return {
    passed,
    executionMode: 'triton-static-analyzer',
    stdout: `${reason}\n\n${summaryLines.join('\n')}`,
    stderr: syntaxOk ? '' : syntaxErr,
    durationMs: Date.now() - startMs,
    checks,
  };
}

async function runPythonLocal(code: string, problem: ProblemDefinition): Promise<CodeRunResult> {
  const startMs = Date.now();
  const needsTriton = problem.track === 'triton' || /^\s*(?:import|from)\s+triton\b/m.test(code);
  const needsTorch = /^\s*(?:import|from)\s+torch\b/m.test(code);

  if (needsTriton || needsTorch) {
    const checkMod = needsTriton ? 'triton' : 'torch';
    const available = await execFileAsync('python3', ['-c', `import ${checkMod}`], { timeout: 2500 })
      .then(() => true)
      .catch(() => false);
    if (!available) {
      return runPythonStaticAnalysis(
        code,
        problem,
        startMs,
        `Note: '${checkMod}' is not installed locally; running Triton/PyTorch static kernel analyzer + py_compile syntax check.`
      );
    }
  }

  const runnableTests = problem.testCases.filter((tc) => Boolean(tc.verificationCode?.trim()));
  if (runnableTests.length === 0) {
    return runPythonStaticAnalysis(
      code,
      problem,
      startMs,
      'No runtime harness attached to this problem; running static structural analyzer + py_compile.'
    );
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llf-run-'));
  try {
    const scriptPath = path.join(tmpDir, 'solution.py');
    const testsJson = JSON.stringify(
      runnableTests.map((t) => ({ name: t.name, desc: t.description, code: t.verificationCode ?? '' }))
    );

    const harness = [
      code,
      '',
      'import json as _llf_json, traceback as _llf_tb',
      `_llf_tests = _llf_json.loads(${JSON.stringify(testsJson)})`,
      'for _llf_t in _llf_tests:',
      '    try:',
      '        exec(_llf_t["code"], globals())',
      '        print("LLF_CHECK:" + _llf_json.dumps({"name": _llf_t["name"], "passed": True, "detail": _llf_t["desc"]}))',
      '    except Exception as _llf_exc:',
      '        _llf_msg = f"{type(_llf_exc).__name__}: {_llf_exc}"',
      '        print("LLF_CHECK:" + _llf_json.dumps({"name": _llf_t["name"], "passed": False, "detail": _llf_msg}))',
      '',
    ].join('\n');

    fs.writeFileSync(scriptPath, harness, 'utf8');

    const { stdout, stderr } = await execFileAsync('python3', [scriptPath], {
      timeout: RUN_TIMEOUT_MS,
      maxBuffer: 1024 * 1024,
    });

    const checks: CodeRunResult['checks'] = [];
    const userStdout: string[] = [];
    for (const line of stdout.split('\n')) {
      if (line.startsWith('LLF_CHECK:')) {
        try {
          checks.push(JSON.parse(line.slice('LLF_CHECK:'.length)));
        } catch {
          userStdout.push(line);
        }
      } else if (line.length > 0) {
        userStdout.push(line);
      }
    }

    const passed = checks.length > 0 && checks.every((c) => c.passed);
    const formatted = checks.map((c) => `[${c.passed ? 'PASS' : 'FAIL'}] ${c.name} — ${c.detail}`);
    return {
      passed,
      executionMode: 'python-local',
      stdout: [...userStdout, ...formatted].join('\n'),
      stderr: stderr.trim(),
      durationMs: Date.now() - startMs,
      checks,
    };
  } catch (err: unknown) {
    const e = err as { stdout?: string; stderr?: string; message?: string; killed?: boolean };
    const stderr = e.killed
      ? `Execution timed out after ${RUN_TIMEOUT_MS}ms.`
      : (e.stderr || e.message || 'Python execution failed').trim();
    return {
      passed: false,
      executionMode: 'python-local',
      stdout: (e.stdout || '').trim(),
      stderr,
      durationMs: Date.now() - startMs,
      checks: [
        {
          name: 'Python execution',
          passed: false,
          detail: stderr.split('\n').slice(-2).join(' | '),
        },
      ],
    };
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

async function runCudaStaticAnalysis(
  code: string,
  problem: ProblemDefinition,
  startMs: number
): Promise<CodeRunResult> {
  const nvccAvailable = await hasCommand('nvcc');
  let compilerOk = true;
  let compilerNote = 'nvcc not detected locally; running deep CUDA/ATen static kernel analyzer.';
  let compilerStderr = '';

  if (nvccAvailable && !code.includes('<torch/extension.h>')) {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llf-run-'));
    try {
      const cuPath = path.join(tmpDir, 'kernel.cu');
      fs.writeFileSync(cuPath, code, 'utf8');
      await execFileAsync('nvcc', ['-c', cuPath, '-o', path.join(tmpDir, 'kernel.o')], {
        timeout: RUN_TIMEOUT_MS,
      });
      compilerNote = 'nvcc compilation check passed.';
    } catch (err: unknown) {
      compilerOk = false;
      const e = err as { stderr?: string; message?: string };
      compilerStderr = (e.stderr || e.message || 'nvcc compile failed').trim();
      compilerNote = 'nvcc reported compilation errors.';
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }

  const balance = checkBalancedDelimiters(code);

  // When nvcc isn't available locally (e.g. AMD/CPU laptop), run semantic simulation verifier via Codex GPT-6 Luna
  if (!nvccAvailable && balance.ok) {
    const model = getCoachConfig().codexModel || 'gpt-6-luna';
    const codeHash = sha256Exact(code);
    const cached = getCachedVerification(problem.id, 'cuda-semantic-verifier', model, codeHash);
    if (cached) {
      return {
        ...cached,
        durationMs: Math.max(1, Date.now() - startMs),
        stdout: `[Cached Luna Verification · exact byte-for-byte SHA-256 ${codeHash.slice(0, 12)}]\n\n${cached.stdout}`,
      };
    }

    try {
      const sem = await invokeSemanticVerifier(code, problem, 'cuda-semantic-verifier');
      const checks: CodeRunResult['checks'] = [
        { name: 'Delimiter & syntax balance', passed: true, detail: balance.detail },
        ...sem.checks,
      ];
      const tipsBlock =
        sem.optimizationTips.length > 0
          ? `\n\nGPU Architect Notes:\n${sem.optimizationTips.map((t) => `• ${t}`).join('\n')}`
          : '';
      const result: CodeRunResult = {
        passed: sem.passed && checks.every((c) => c.passed),
        executionMode: 'cuda-semantic-verifier',
        stdout: `No local nvcc (AMD/CPU mode) — ran semantic CUDA kernel simulator.\n\n[Simulated Execution Trace]\n${sem.simulatedTrace}\n\nSummary: ${sem.summary}${tipsBlock}`,
        stderr: '',
        durationMs: Date.now() - startMs,
        checks,
      };
      setCachedVerification(problem.id, 'cuda-semantic-verifier', model, codeHash, result);
      return result;
    } catch {
      // Fall back to pattern checks below
    }
  }

  const patternChecks = evaluatePatternTestCases(code, problem);

  const checks: CodeRunResult['checks'] = [
    ...(nvccAvailable && !code.includes('<torch/extension.h>')
      ? [{ name: 'nvcc compilation', passed: compilerOk, detail: compilerOk ? 'Compiled cleanly with nvcc.' : compilerStderr }]
      : []),
    { name: 'Delimiter & syntax balance', passed: balance.ok, detail: balance.detail },
    ...patternChecks,
  ];

  const passed = checks.every((c) => c.passed);
  const summaryLines = checks.map((c) => `[${c.passed ? 'PASS' : 'FAIL'}] ${c.name}: ${c.detail}`);

  return {
    passed,
    executionMode: 'cuda-static-analyzer',
    stdout: `${compilerNote}\n\n${summaryLines.join('\n')}`,
    stderr: compilerStderr,
    durationMs: Date.now() - startMs,
    checks,
  };
}

async function runCppLocal(code: string, problem: ProblemDefinition): Promise<CodeRunResult> {
  const startMs = Date.now();
  if (
    code.includes('<torch/extension.h>') ||
    code.includes('<ATen/') ||
    code.includes('<cuda_runtime.h>')
  ) {
    return runCudaStaticAnalysis(code, problem, startMs);
  }

  const runnableTests = problem.testCases.filter((tc) => Boolean(tc.verificationCode?.trim()));
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llf-run-'));
  try {
    const srcPath = path.join(tmpDir, 'main.cpp');
    const binPath = path.join(tmpDir, 'main');

    const testBlocks = runnableTests.map(
      (t, idx) => `
  {
    auto _llf_tc_${idx} = [&]() -> int {
${t.verificationCode ?? ''}
      return 0;
    };
    int _llf_rc = _llf_tc_${idx}();
    std::cout << "LLF_CHECK:" << (${idx}) << ":" << (_llf_rc == 0 ? 1 : 0) << ":" << _llf_rc << "\\n";
  }`
    );

    const harness = [
      '#include <iostream>',
      '#include <thread>',
      '#include <cmath>',
      '#include <cstdint>',
      '#include <atomic>',
      code,
      '',
      'int main() {',
      ...testBlocks,
      '  return 0;',
      '}',
      '',
    ].join('\n');

    fs.writeFileSync(srcPath, harness, 'utf8');

    try {
      await execFileAsync('g++', ['-O2', '-std=c++20', '-pthread', srcPath, '-o', binPath], {
        timeout: 10000,
        maxBuffer: 1024 * 1024,
      });
    } catch (compileErr: unknown) {
      const e = compileErr as { stderr?: string; message?: string };
      const errText = (e.stderr || e.message || 'g++ compilation failed').trim();
      return {
        passed: false,
        executionMode: 'cpp-gpp-local',
        stdout: '',
        stderr: errText,
        durationMs: Date.now() - startMs,
        checks: [
          {
            name: 'C++20 Compilation (g++)',
            passed: false,
            detail: errText.split('\n').slice(0, 4).join(' | '),
          },
        ],
      };
    }

    const { stdout, stderr } = await execFileAsync(binPath, [], {
      timeout: RUN_TIMEOUT_MS,
      maxBuffer: 1024 * 1024,
    });

    const checks: CodeRunResult['checks'] = [];
    const userStdout: string[] = [];
    for (const line of stdout.split('\n')) {
      const match = line.match(/^LLF_CHECK:(\d+):([01]):(-?\d+)$/);
      if (match) {
        const idx = Number(match[1]);
        const ok = match[2] === '1';
        const rc = Number(match[3]);
        const tc = runnableTests[idx];
        checks.push({
          name: tc ? tc.name : `Check ${idx + 1}`,
          passed: ok,
          detail: ok
            ? tc?.description || 'Passed'
            : `Test assertion failed (return code ${rc})`,
        });
      } else if (line.length > 0) {
        userStdout.push(line);
      }
    }

    const passed = checks.length > 0 && checks.every((c) => c.passed);
    const formatted = checks.map((c) => `[${c.passed ? 'PASS' : 'FAIL'}] ${c.name} — ${c.detail}`);
    return {
      passed,
      executionMode: 'cpp-gpp-local',
      stdout: [...userStdout, ...formatted].join('\n'),
      stderr: stderr.trim(),
      durationMs: Date.now() - startMs,
      checks,
    };
  } catch (err: unknown) {
    const e = err as { stdout?: string; stderr?: string; message?: string; killed?: boolean };
    const stderr = e.killed
      ? `Binary execution timed out after ${RUN_TIMEOUT_MS}ms.`
      : (e.stderr || e.message || 'C++ execution failed').trim();
    return {
      passed: false,
      executionMode: 'cpp-gpp-local',
      stdout: (e.stdout || '').trim(),
      stderr,
      durationMs: Date.now() - startMs,
      checks: [
        {
          name: 'C++20 Runtime Execution',
          passed: false,
          detail: stderr,
        },
      ],
    };
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

export async function runProblemCode(
  code: string,
  problem: ProblemDefinition
): Promise<CodeRunResult> {
  if (problem.language === 'python') {
    return runPythonLocal(code, problem);
  }
  if (problem.language === 'cpp') {
    return runCppLocal(code, problem);
  }
  return runCudaStaticAnalysis(code, problem, Date.now());
}
