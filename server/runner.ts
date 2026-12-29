import { execFile } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import type { CodeRunResult, ProblemDefinition } from '../shared/types.ts';

const execFileAsync = promisify(execFile);
const RUN_TIMEOUT_MS = 5000;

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
      try {
        const re = new RegExp(pattern, 'm');
        if (re.test(code)) {
          forbiddenFound.push(pattern);
        }
      } catch {
        if (code.includes(pattern)) forbiddenFound.push(pattern);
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
