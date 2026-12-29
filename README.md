<p align="center">
  <img src="public/logo.svg" alt="Low-Level Forge Logo" width="84" height="84" />
</p>

# Low-Level Forge

An interactive daily practice workbench for building deep low-level engineering mastery across **CUDA**, **Triton**, **PyTorch Internals**, **Mathematical Foundations**, **Quant Research**, and **HFT Systems** — complete with **embedded interactive parameter-driven learning animations**, **8 interactive Three.js 3D visualizers**, a **syntax-highlighted code editor (Monokai default + 5 themes)**, **KaTeX mathematical derivations**, a **30-minute daily discipline tracker**, and a **headless Codex (`gpt-6-luna`) Telegram strict coach** that polls you whenever your laptop is running and you haven't practiced today.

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

## Curriculum Progression (19 Built-In Problems + Custom Builder)

Problems are organized as a **5-tier Prerequisite DAG** so foundational primitives compound into frontier systems:

| Track | Examples | Local Execution / Verification |
| --- | --- | --- |
| **CUDA** (5) | 1D Vector Add -> Coalesced Transpose (Bank Conflicts) -> Warp `__shfl_down_sync` Reduction -> Tiled GEMM -> Online Fused Softmax | `nvcc` (if installed) + CUDA kernel static analyzer |
| **Triton** (4) | `tl.program_id` Vector Add -> Row-Wise SRAM Softmax -> L2-Swizzled Tiled MatMul -> FlashAttention Forward | `py_compile` + Triton structural analyzer |
| **PyTorch** (3) | Strided Memory & `as_strided` Views -> Custom `autograd.Function` RMSNorm -> C++/ATen Dispatcher Extension | Local Python 3 execution / static check |
| **Math** (3) | LogSumExp Numerical Stability -> Single-Pass Online Softmax -> Reverse-Mode Autodiff & JVPs | Local Python 3 unit test runner |
| **Quant** (2) | Black-Scholes Greeks & Newton-Raphson IV -> Antithetic Monte Carlo GBM Option Pricer | Local Python 3 & `g++ -O2 -std=c++20` |
| **HFT** (2) | Cache-Line Aligned Lock-Free SPSC Ring Buffer -> L2/L3 Price-Time Priority Limit Order Book | Local `g++ -O2 -std=c++20 -pthread` |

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

## Headless Codex (`gpt-6-luna`) Strict Telegram Coach

Whenever your laptop runs and you haven't logged **>= 30 minutes** or **completed a problem** today, `coach/strict_coach.mjs` checks `data/forge.db`, invokes headless `codex exec -m gpt-6-luna --output-schema coach/poll-schema.json`, and sends a ruthless motivational callout + an interactive Telegram poll listing your actual next unlocked problems.

### 1. Configure Telegram Credentials
Either edit `.env` directly:
```bash
TELEGRAM_BOT_TOKEN=123456:ABC-your-bot-token
TELEGRAM_CHAT_ID=your-chat-id
CODEX_MODEL=gpt-6-luna
COACH_MIN_DAILY_MINUTES=30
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
Install and enable the persistent systemd user timer (`OnBootSec=3min`, `09:30 / 13:30 / 18:30 / 21:30`, `OnUnitActiveSec=3h`, `Persistent=true`):
```bash
./coach/install-scheduler.sh --install
```
