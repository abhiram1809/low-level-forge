<p align="center">
  <img src="public/logo.svg" alt="Low-Level Forge Logo" width="84" height="84" />
</p>

# Low-Level Forge

An interactive daily practice workbench for building deep low-level engineering mastery across **CUDA**, **Triton**, **PyTorch Internals**, **Mathematical Foundations**, **Quant Research**, and **HFT Systems** — complete with a **Jane Street Socratic Tutor section on every problem (0–5 mastery skill map, diagnostic probes, devil's advocate & spaced review)**, **embedded interactive parameter-driven learning animations**, **8 interactive Three.js 3D visualizers**, a **syntax-highlighted code editor (Monokai default + 5 themes)**, **KaTeX mathematical derivations**, a **30-minute daily discipline tracker**, and a **headless Codex (`gpt-6-luna`) Telegram strict coach** (2 alerts/day with "Later today" deferral on Alert #1).

---

## Quick Start

```bash
git clone https://github.com/abhiram1809/low-level-forge.git
cd low-level-forge
npm install
cp .env.example .env
npm run dev
```

- **Frontend Workbench:** http://localhost:5173
- **Local API Server:** http://localhost:4310

---

## Curriculum Progression (70 Built-In Problems + Custom Builder)

Problems are organized as a **5-tier Prerequisite DAG** so foundational primitives compound into frontier systems:

| Track | Count | Examples | Local Execution / Verification |
| --- | --- | --- | --- |
| **CUDA** | 15 | 1D Vector Add -> Fused Bias+GELU+Residual -> 2D/3D Halo Stencils -> Coalesced Transpose -> Warp Reduction & Cosine Sim -> Blelloch Scan -> Privatized Histogram -> Tiled GEMM -> `float4` RMSNorm -> Fused Softmax -> INT4 GEMV -> Blockwise FP8 GEMM -> Causal FlashAttention | `nvcc` (if installed) + Luna semantic simulator & SHA-256 cache |
| **Triton** | 13 | Vector Add -> Stateless Philox Dropout -> Fused LayerNorm & Backward -> SRAM Softmax -> SwiGLU -> RoPE -> L2-Swizzled & Split-K MatMul -> Online Cross-Entropy -> FlashAttention -> PagedAttention -> Grouped MoE GEMM | `py_compile` + Luna semantic simulator & SHA-256 cache |
| **PyTorch** | 26 | Strided Views -> Zero-Stride Broadcast & `im2col` Conv2d -> Custom Autograd RMSNorm -> **4 Real-World PyTorch Debugging Labs** (Split-Batch Grad Accum, Validation Mode Leakage, Dead Residual Convs, Causal MHA Future Leakage) -> Beam Search & Top-k/Top-p Sampling -> Causal GQA -> Paged & Radix Prefix KV-Cache -> Speculative Decoding -> Continuous Batching, Chunked Prefill & Disaggregated Serving -> Group-Wise INT4 Quantization -> Prefill/Decode Roofline & TTFT/TPOT/ITL Telemetry -> Top-K & Expert-Parallel MoE -> Gradient Checkpointing -> C++/ATen Dispatcher -> DeepSeek MLA -> Megatron Tensor-Parallel MLP | Local Python 3 unit test runner / static check |
| **Math** | 6 | LogSumExp -> Welford/Chan Variance -> Online Softmax -> Reverse Autodiff & JVPs -> Cholesky SPD -> Preconditioned Conjugate Gradient | Local Python 3 unit test runner |
| **Quant** | 5 | Black-Scholes Greeks & IV -> Kelly & Markowitz Shrinkage -> Kalman Stat-Arb -> Antithetic Monte Carlo GBM -> Heston Stochastic Volatility MC | Local Python 3 & `g++ -O2 -std=c++20` |
| **HFT** | 5 | Lock-Free SPSC Ring Buffer -> Intrusive Slab Pool Allocator -> Zero-Copy Big-Endian ITCH Parser -> L2/L3 LOB Matching Engine -> Microprice & Avellaneda-Stoikov Quoter | Local `g++ -O2 -std=c++20 -pthread` |

You can expand the curriculum anytime via **+ Add Custom Problem** in the UI (including custom LaTeX formulas, 3D scene selection, prerequisites, and Quant/HFT/Math notes).

---

## 3D Understanding Lab (Three.js)

Every problem links to an interactive 3D visualizer with OrbitControls, animation playback, live parameter sliders, and raycast hover telemetry:

1. `thread-grid-3d` — CUDA Grid -> Blocks -> Warps -> Threads & global ID mapping
2. `memory-hierarchy-3d` — Registers, 32 Shared Memory Banks (with live stride bank-conflict detection), L1/L2, HBM
3. `tiled-matmul-3d` — Tiled GEMM (`C = A × B`) shared-memory staging and outer-product accumulation
4. `warp-reduction-3d` — 32-lane tree reduction & butterfly shuffle arcs (`stride = 16 -> 1`)
5. `triton-blocks-3d` — Triton `tl.program_id` SPMD blocks, boundary masks & fused SRAM pipeline
6. `tensor-strides-3d` — 3D logical PyTorch tensor mapped to 1D contiguous/transposed/strided physical RAM
7. `orderbook-depth-3d` — HFT Bid/Ask LOB depth surface + 64B cache-line aligned lock-free ring buffer
8. `monte-carlo-paths-3d` — Parallel GPU Geometric Brownian Motion price paths, strike plane & terminal payoff histogram

---

## Jane Street Socratic Tutor (Built Into Every Problem)

Translated from Jane Street's [`socratic-tutor`](https://github.com/janestreet/agent_skills) maieutic pedagogy, every single one of the **70 built-in problems** (plus synthesized blueprints for custom problems) includes a dedicated **Socratic Tutor** tab (**980** handcrafted domain probes total):

- **Diagnostic Placement (0–5):** 4 probing questions (one at a time, zero lecturing) establish your baseline per subskill.
- **Unicode Skill Map (`█`/`░`):** Live 0–5 progress map (`0 unaware` → `4 independent` → `5 teach it / edge cases`), toggleable between `4/5` and `5/5` target mastery.
- **Strict Maieutic Loop:** Never spoon-feeds or flatters — asks narrower contradiction probes when wrong, plays devil's advocate when right, requires 2+ independent checks per level-up, interleaves unannounced spaced reviews (dropping a level on failure), and unlocks a **Final Mixed Assessment** once all subskills reach target.
- **Built-In Commands:** `show progress`, `harder`, `easier`, `just tell me` (single-question reveal + immediate re-test), `save state`, `resume from:`, plus an optional **Grill my code** switch to critique your live editor kernel via headless Codex `gpt-6-luna` (with full offline structured fallback).

---

## Headless Codex (`gpt-6-luna`) Strict Telegram Coach

Whenever your laptop runs and you haven't submitted a problem today, `coach/strict_coach.mjs` checks `data/forge.db`, invokes headless `codex exec -m gpt-6-luna --output-schema coach/poll-schema.json`, and runs a strict 3-slot daily schedule:

- **12:00 PM (Alert 1/2 — Afternoon Check-In):** Includes `"Later today — remind me tonight (9:00 PM)"` in the Telegram poll (and accepts `/later` replies) to defer to tonight.
- **9:00 PM (Alert 2/2 — Evening Final Call):** Calls you out if you deferred at noon and warns you about the 10:30 PM escalation.
- **10:30 PM (No-Submission Fury Escalation):** Fires **only if you still have 0 submissions today**, triggering maximum-fury GPT-6 Luna mode! (Auto-skips completely once you submit a problem.)

### 1. Configure Telegram Credentials
Either edit `.env` directly:
```bash
TELEGRAM_BOT_TOKEN=123456:ABC-your-bot-token
TELEGRAM_CHAT_ID=your-chat-id
CODEX_MODEL=gpt-6-luna
COACH_MIN_DAILY_MINUTES=30
COACH_MAX_DAILY_ALERTS=2
COACH_COOLDOWN_HOURS=6
COACH_SNOOZE_HOURS=4
```
Or configure them inside the **Strict Coach HQ** tab in the web UI.

### 2. Test Without Sending (Dry Run)
```bash
npm run coach:dry-run
```

### 3. Send a Live Check / Sync Poll Votes
```bash
npm run coach:run
npm run coach:sync
```

### 4. Auto-Run Whenever Laptop Is On (Systemd User Timer / Cron)
Preview the unit files and crontab fallback:
```bash
./coach/install-scheduler.sh --print-only
```
Install and enable the persistent systemd user timer (`OnBootSec=3min`, checks every 30m with `Persistent=true`, enforcing max 2 alerts/day + snooze-until-later-today):
```bash
./coach/install-scheduler.sh --install
```
