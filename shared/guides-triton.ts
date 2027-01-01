import type { ProblemLearningGuide } from './types.ts';

export const GUIDES_TRITON: Record<string, ProblemLearningGuide> = {
  'triton-vec-add': {
    problemId: 'triton-vec-add',
    intuition: {
      hookTitle:
        'Why Forgetting One Boolean Mask Lets a 6-Element Add Corrupt Neighboring Memory',
      newbieAssumption:
        "You'd naturally think: 'If my array only has 6 numbers, Triton will only run 6 additions and safely stop at index 5 — why do I have to pass a `mask` myself?'",
      whatActuallyHappens:
        'A GPU does not execute one Python loop iteration per element; it launches groups of parallel programs, and Triton forces every program’s chunk size (`BLOCK_SIZE`) to be a power of 2 (like 4, 8, 128, or 1024) because hardware vector loads and tree reductions split evenly in half. So when `n_elements = 6` and `BLOCK_SIZE = 4`, Triton still builds 4 lanes (`[4, 5, 6, 7]`) for program #1 — it does NOT know or care that your tensor ended at index 5. Every `tl.load` and `tl.store` just adds your offset to a raw base memory address (`x_ptr + 6`, `out_ptr + 7`), so an unmasked lane blindly reads garbage or overwrites whatever unrelated tensor happens to sit right after your array in GPU memory (HBM).',
      howTheTrickWorks:
        'Compare `x = [1, 2, 3, 4, 5, 6]`, `y = [10, 20, 30, 40, 50, 60]`, `n_elements = 6`, `BLOCK_SIZE = 4` on `pid = 1` (offsets `[4, 5, 6, 7]`):\n' +
        '• Case A (No mask — broken): lanes 6 and 7 hit `x_ptr + 6`, `y_ptr + 7`, and `out_ptr + 6..7` directly — either silently corrupting an adjacent tensor’s bytes or crashing with an illegal memory access.\n' +
        '• Case B (Explicit `mask = offsets < 6`): Triton computes `[True, True, False, False]` and compiles the loads/store into predicated GPU instructions. Hardware physically disables lanes 6 and 7, so only indices 4 and 5 touch HBM and `out[4:6] = [55, 66]`.\n' +
        '• Payoff: Full contiguous vector bandwidth (neighboring lanes loaded in one wide memory burst) across every full block, zero wasted array padding in HBM, and guaranteed memory safety on arbitrary non-power-of-2 sizes.',
      mentalModelSteps: [
        'Read this program’s chunk ID with `tl.program_id(axis=0)`.',
        'Build the contiguous index vector `pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`.',
        'Build the boolean bounds guard `mask = offsets < n_elements` to catch the partial tail block.',
        'Pass `mask=mask` on BOTH `tl.load` calls AND the `tl.store` call so extra lanes never touch HBM.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Full-tile alignment (no tail)',
        kind: 'core',
        input: [
          'x = [1, 2, 3, 4, 5, 6, 7, 8]',
          'y = [10, 20, 30, 40, 50, 60, 70, 80]',
          'n_elements = 8, BLOCK_SIZE = 4',
          'grid = (cdiv(8, 4),) = (2,)  # pid ∈ {0, 1}',
        ].join('\n'),
        output: [
          'pid = 0:',
          '  offsets = [0, 1, 2, 3], mask = [True, True, True, True]',
          '  x = [1, 2, 3, 4], y = [10, 20, 30, 40] -> out[0:4] = [11, 22, 33, 44]',
          'pid = 1:',
          '  offsets = [4, 5, 6, 7], mask = [True, True, True, True]',
          '  x = [5, 6, 7, 8], y = [50, 60, 70, 80] -> out[4:8] = [55, 66, 77, 88]',
          'final out = [11, 22, 33, 44, 55, 66, 77, 88]',
        ].join('\n'),
        explanation:
          'Because `n_elements` is an exact multiple of `BLOCK_SIZE`, every lane in both programs satisfies `offsets < 8`. Both programs run independently in parallel with coalesced vector loads and stores.',
      },
      {
        title: 'Example 2 — Partial tail block masking',
        kind: 'edge_case',
        input: [
          'x = [2, 4, 6, 8, 10, 12]',
          'y = [1, 1, 1, 1, 3, 5]',
          'n_elements = 6, BLOCK_SIZE = 4',
          'grid = (cdiv(6, 4),) = (2,)  # pid ∈ {0, 1}',
        ].join('\n'),
        output: [
          'pid = 0:',
          '  offsets = [0, 1, 2, 3], mask = [True, True, True, True]',
          '  out[0:4] = [3, 5, 7, 9]',
          'pid = 1:',
          '  offsets = [4, 5, 6, 7], mask = [True, True, False, False]',
          '  loads only indices 4, 5 (lanes 6, 7 skipped) -> out[4:6] = [13, 17]',
          'final out = [3, 5, 7, 9, 13, 17]',
        ].join('\n'),
        explanation:
          'Triton requires `BLOCK_SIZE` to be a power of 2, so `pid = 1` still constructs 4 lanes `[4, 5, 6, 7]`. The boolean mask suppresses both the loads and the store for lanes 6 and 7, preventing illegal memory access past index 5.',
      },
    ],
    thinkAbout:
      'If you remember `mask=mask` on both `tl.load` calls but forget it on `tl.store`, why can your kernel silently corrupt an unrelated tensor sitting right next to `out_ptr` in memory?',
  },

  'triton-fused-softmax': {
    problemId: 'triton-fused-softmax',
    intuition: {
      hookTitle:
        'Why Padding With 0.0 Instead of -inf Silently Ruins Softmax (and Why Fusion Beats 5 HBM Trips)',
      newbieAssumption:
        "You'd naturally think: 'If a row only has 2 real numbers and my Triton block holds 4 slots, just fill the 2 leftover slots with `0.0`! And PyTorch already runs `softmax` on the GPU — why would one Triton kernel be any faster?'",
      whatActuallyHappens:
        'Two dumb hardware/math rules collide here. First, GPU main memory (HBM) is ~20× slower than tiny on-chip memory (SRAM/registers): eager PyTorch executes `max`, `subtract`, `exp`, `sum`, and `divide` as separate kernels, reading and writing the entire row to slow HBM over and over between steps because it does not automatically keep intermediate vectors on-chip across ops. Second, `tl.load` defaults to `other=0.0` for masked lanes — and `exp(0.0) = 1.0`, NOT `0.0`! So padding unused slots with `0.0` literally injects fake votes of weight `1.0` into your softmax denominator.',
      howTheTrickWorks:
        'Take a 2-element row `[0.0, 0.0]` loaded into a `BLOCK_SIZE = 4` Triton block:\n' +
        '• Case A (Naive `other=0.0` — silently broken): loaded row is `[0, 0, 0, 0]`, so `exp([0, 0, 0, 0]) = [1, 1, 1, 1]` and denominator = `4.0`. The real outputs become `[0.25, 0.25]` — WRONG (they only sum to `0.5` because half the probability mass leaked into fake padding!).\n' +
        '• Case B (Fused kernel + `other=-float("inf")`): loaded row is `[0, 0, -inf, -inf]`, so `exp([0, 0, -inf, -inf]) = [1, 1, 0, 0]` and denominator = `2.0`. Real outputs are `[0.5, 0.5]` — EXACT!\n' +
        '• Payoff: Correct masking with zero bias, plus collapsing `max`, `sub`, `exp`, `sum`, and `div` into 1 HBM read and 1 HBM write per row — typically 3–5× faster than eager PyTorch on LLM attention and classifier heads.',
      mentalModelSteps: [
        'Jump to this program’s row via `row_idx * input_row_stride` (handling non-contiguous tensors safely).',
        'Load the row once with `mask=col_offsets < n_cols` and `other=-float("inf")` so padding vanishes inside `exp`.',
        'Keep the row in SRAM/registers: subtract `tl.max(row, axis=0)`, take `tl.exp`, and divide by `tl.sum`.',
        'Write the normalized row back once to `output_row_stride` with `mask=mask`.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Single contiguous row',
        kind: 'core',
        input: [
          'row_idx = 0, n_cols = 4, BLOCK_SIZE = 4',
          'input_row_stride = 4, output_row_stride = 4',
          'input[0] = [1.0, 2.0, 3.0, 4.0]',
        ].join('\n'),
        output: [
          'col_offsets = [0, 1, 2, 3], mask = [True, True, True, True]',
          'row_max = 4.0 -> row_minus_max = [-3.0, -2.0, -1.0, 0.0]',
          'numerator = exp(row_minus_max) = [0.0498, 0.1353, 0.3679, 1.0000]',
          'denominator = 1.5530',
          'output[0] = [0.0321, 0.0871, 0.2369, 0.6439]',
        ].join('\n'),
        explanation:
          'Subtracting `4.0` shifts the largest entry to `0.0`, so `exp(0.0) = 1.0` and all intermediate values stay safely inside `(0, 1]`. Every operation finishes in on-chip registers before the single store.',
      },
      {
        title: 'Example 2 — Strided row with -inf tail masking',
        kind: 'edge_case',
        input: [
          'row_idx = 1, n_cols = 3, BLOCK_SIZE = 4',
          'input_row_stride = 5, output_row_stride = 3',
          'input flat row 1 starts at offset 5: [2.0, 4.0, 2.0, 99.0, 99.0]',
          '(elements at stride indices 3, 4 are padding outside n_cols = 3)',
        ].join('\n'),
        output: [
          'col_offsets = [0, 1, 2, 3], mask = [True, True, True, False]',
          'loaded row (other=-inf) = [2.0, 4.0, 2.0, -inf]',
          'row_max = 4.0 -> numerator = [0.1353, 1.0000, 0.1353, 0.0000]',
          'denominator = 1.2707',
          'output[row 1] at offset 3 = [0.1065, 0.7870, 0.1065]',
          '(wrong other=0.0 would give denom = 1.2890 and output [0.1050, 0.7758, 0.1050])',
        ].join('\n'),
        explanation:
          'Because `input_row_stride = 5`, row 1 starts at element 5, not 3. Masking lane 3 with `-inf` keeps its `exp` term strictly `0.0`, whereas the default `other=0.0` would sneak `exp(-4.0) = 0.0183` into the denominator and bias every output probability.',
      },
    ],
    thinkAbout:
      'What happens in your kernel if an entire row is masked out (every valid column holds `-float("inf")`), and why does `row - tl.max(row, axis=0)` produce `NaN` in that case?',
  },

  'triton-tiled-matmul': {
    problemId: 'triton-tiled-matmul',
    intuition: {
      hookTitle:
        'Why Simply Reordering Block IDs (L2 Swizzling) Cuts GPU Memory Traffic Dramatically',
      newbieAssumption:
        "You'd naturally think: 'Every output tile `(pid_m, pid_n)` does the exact same math and loads the same amount of `A` and `B` — so the order in which the GPU runs the tiles can't possibly affect speed!'",
      whatActuallyHappens:
        'A GPU runs many programs at the same time across its cores (SMs), and all of them share one fast on-chip L2 cache sitting in front of slow main GPU memory (HBM). The GPU hardware scheduler assigns `pid = 0, 1, 2, ...` blindly in order — it does NOT understand 2D matrix geometry. If you map `pid` row-by-row across a wide matrix, the concurrent wave of programs grabs 1 row tile of `A` but dozens of brand-new column tiles of `B`, blowing past L2 cache capacity so `B` gets evicted and re-read from slow HBM over and over on every subsequent row.',
      howTheTrickWorks:
        'Compare launching 64 concurrent output tiles on a large matrix:\n' +
        '• Case A (Naive row-major `1 × 64` strip): programs `(0, 0), (0, 1), ..., (0, 63)` share just 1 tile of `A`, but pull **64 different tiles of `B`** = **65 unique tiles** fetched from HBM in one wave (thrashing L2 before row 1 starts!).\n' +
        '• Case B (L2-swizzled `GROUP_SIZE_M = 8` → `8 × 8` square): the same 64 programs compute rows `0..7` × cols `0..7`, touching only **8 tiles of `A` + 8 tiles of `B` = 16 unique tiles** from HBM. Every single loaded tile is immediately reused 8× from L2!\n' +
        '• Payoff: `65 / 16 ≈ 4×` fewer unique tile fetches in that wave (with zero extra arithmetic), keeping Tensor Cores fed near cuBLAS speed instead of stalling on HBM.',
      mentalModelSteps: [
        'Swizzle 1D `pid` into an L2-friendly `(pid_m, pid_n)` super-tile coordinate using `GROUP_SIZE_M`.',
        'Build 2D pointer grids for the first `K` slice of `A` (`[BLOCK_M, BLOCK_K]`) and `B` (`[BLOCK_K, BLOCK_N]`), and zero an FP32 accumulator.',
        'Loop over `K` in `BLOCK_SIZE_K` steps: load masked tiles, accumulate on Tensor Cores with `tl.dot(a, b, accumulator)`, and advance pointers.',
        'Cast the finished FP32 accumulator to `fp16` once and store it to `C` with a 2D `(M, N)` bounds mask.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Grouped PID swizzle and 2×2 tile accumulation',
        kind: 'core',
        input: [
          'M = 4, N = 4, K = 4',
          'BLOCK_SIZE_M = 2, BLOCK_SIZE_N = 2, BLOCK_SIZE_K = 2, GROUP_SIZE_M = 2',
          'A = [[1, 2, 3, 4], [5, 6, 7, 8], [1, 0, 2, 1], [0, 1, 1, 2]]',
          'B = [[1, 0, 2, 1], [0, 1, 1, 0], [2, 1, 0, 1], [1, 2, 1, 0]]',
        ].join('\n'),
        output: [
          'num_pid_m = 2, num_pid_n = 2, num_pid_in_group = 4',
          'swizzled order: pid 0 -> (0,0), pid 1 -> (1,0), pid 2 -> (0,1), pid 3 -> (1,1)',
          'Trace pid = 1 (pid_m = 1, pid_n = 0 -> rows 2..3, cols 0..1):',
          '  k = 0: [[1,0],[0,1]] @ [[1,0],[0,1]] = [[1, 0], [0, 1]]',
          '  k = 1: [[2,1],[1,2]] @ [[2,1],[1,2]] = [[5, 4], [4, 5]]',
          '  acc = [[6, 4], [4, 6]] -> C[2:4, 0:2] = [[6, 4], [4, 6]]',
        ].join('\n'),
        explanation:
          'Notice how `pid = 0` and `pid = 1` both share column tile `pid_n = 0` of `B` in L2 before moving on to `pid_n = 1`, while keeping row tiles `0` and `1` of `A` hot as well. On large matrices, `GROUP_SIZE_M = 8` dramatically cuts HBM reads of `B`.',
      },
      {
        title: 'Example 2 — Odd matrix dimensions with K and C masks',
        kind: 'edge_case',
        input: [
          'M = 3, N = 3, K = 3',
          'BLOCK_SIZE_M = 2, BLOCK_SIZE_N = 2, BLOCK_SIZE_K = 2, GROUP_SIZE_M = 2',
          'A = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]',
          'B = [[1, 0, 1], [0, 1, 2], [2, 1, 0]]',
        ].join('\n'),
        output: [
          'Trace pid = 3 (pid_m = 1, pid_n = 1 -> offs_cm = [2, 3], offs_cn = [2, 3]):',
          '  k = 0: K_rem = 3 -> mask = [True, True]; partial acc[0,0] = 7*1 + 8*2 = 23',
          '  k = 1: K_rem = 1 -> offs_k < 1 is [True, False] (other=0.0); adds 9*0 = 0',
          '  c_mask = (offs_cm[:, None] < 3) & (offs_cn[None, :] < 3)',
          '         = [[True, False], [False, False]]',
          '  writes only C[2, 2] = 23 (row 3 and col 3 skipped)',
        ].join('\n'),
        explanation:
          'On the final `K` step, `K - k * BLOCK_SIZE_K = 1`, so lane 1 along `K` is masked with `other=0.0` so it contributes zero to the dot product. At the epilogue, `c_mask` ensures only the valid top-left corner of the `[2, 2]` output tile hits HBM.',
      },
    ],
    thinkAbout:
      'In the reference kernel, `offs_am` and `offs_bn` wrap modulo `M` and `N` instead of masking out-of-bounds rows/cols of `A` and `B` during `tl.load`. Why is `c_mask` on `tl.store` still mandatory even after that trick—and what goes wrong if `M == 0`?',
  },

  'triton-flash-attention': {
    problemId: 'triton-flash-attention',
    intuition: {
      hookTitle:
        "Why Attention Doesn't Need an N² Score Matrix in GPU Memory",
      newbieAssumption:
        "You'd naturally think: 'To compute `softmax(QKᵀ) @ V`, you HAVE to compute the entire `N × N` score matrix `QKᵀ` first — how could you possibly normalize a row before you've seen the biggest score at the end?'",
      whatActuallyHappens:
        'Standard eager attention literally writes the entire `N × N` score table and probability table to slow GPU memory (HBM), even though those huge grids are only temporary stepping stones to `Out`. For long prompts, `N²` explodes fast: at `N = 32,768` tokens, 32 heads, and 2-byte FP16, just ONE score matrix takes `32 × 32,768² × 2 = 64 GiB` — crashing the GPU before the math even finishes. The mathematical escape hatch is simple: exponentials obey `e^(x - m_new) = e^(x - m_old) × e^(m_old - m_new)`. So whenever a later tile reveals a larger max `m_new`, you do NOT need to re-read old tiles from HBM — just multiply your old running sum and output accumulator by one correction factor `alpha = exp(m_old - m_new)`!',
      howTheTrickWorks:
        'Trace 1 query `Q = [1, 0]` streaming 2 keys `K = [[1, 0], [2, 0]]` with values `V = [10, 20]`:\n' +
        '• Case A (Naive full attention): builds the full `[N, N]` `QKᵀ` matrix in HBM (`64 GiB` at `N = 32,768, H = 32, FP16`), reads it back for `softmax`, writes `P` to HBM, then reads `P` back for `P @ V`.\n' +
        '• Case B (Online FlashAttention, 1 tile at a time in SRAM):\n' +
        '  – Tile 1 (`qk = 1, v = 10`): `m = 1`, `l = exp(1-1) = 1.0`, `acc = 1.0 × 10 = 10.0`.\n' +
        '  – Tile 2 (`qk = 2, v = 20`): `m_new = 2`, `alpha = exp(1 - 2) = 0.3679`. Rescale old state: `l = 1.0 × 0.3679 + exp(2-2) = 1.3679`, `acc = 10.0 × 0.3679 + 1.0 × 20 = 23.6788`.\n' +
        '  – Final divide: `23.6788 / 1.3679 = 17.3106` — **EXACT** match to full softmax `(0.2689×10 + 0.7311×20 = 17.3106)`!\n' +
        '• Payoff: HBM memory drops from `O(N²)` to `O(N)` (making long contexts fit at all) and skips writing/reading `QKᵀ`, giving 2–4× faster attention.',
      mentalModelSteps: [
        'Load one `Q` tile into SRAM/registers once and initialize `m_i = -inf`, `l_i = 0`, and `acc = 0`.',
        'Stream `K, V` tiles: compute scaled `qk` scores and mask invalid key columns to `-float("inf")`.',
        'Update `m_ij = max(m_i, rowmax(qk))`, rescale old `l_i` and `acc` by `alpha = exp(m_i - m_ij)`, and add `p @ v`.',
        'Divide `acc / l_i[:, None]` exactly once after the loop finishes and write `Out` to HBM.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Streaming two KV tiles with online rescaling',
        kind: 'core',
        input: [
          'off_b = 0, start_m = 0, N_CTX = 4, sm_scale = 1.0',
          'BLOCK_M = 2, BLOCK_N = 2, HEAD_DIM = 2',
          'Q = [[1, 0], [0, 1]]',
          'K = [[1, 0], [0, 1], [2, 0], [0, 2]]',
          'V = [[10, 0], [0, 10], [20, 0], [0, 20]]',
        ].join('\n'),
        output: [
          'start_n = 0 (K[0:2], V[0:2]):',
          '  qk = [[1, 0], [0, 1]], m_ij = [1, 1], alpha = [0, 0]',
          '  p = [[1.0000, 0.3679], [0.3679, 1.0000]]',
          '  l_i = [1.3679, 1.3679], acc = [[10.0000, 3.6788], [3.6788, 10.0000]]',
          'start_n = 2 (K[2:4], V[2:4]):',
          '  qk = [[2, 0], [0, 2]], m_ij = [2, 2], alpha = [0.3679, 0.3679]',
          '  p = [[1.0000, 0.1353], [0.1353, 1.0000]]',
          '  l_i = [1.6386, 1.6386], acc = [[23.6788, 4.0601], [4.0601, 23.6788]]',
          'Out = acc / l_i[:, None] = [[14.4511, 2.4778], [2.4778, 14.4511]]',
        ].join('\n'),
        explanation:
          'When tile 2 lifts the running row max from `1` to `2`, multiplying the old `l_i` and `acc` by `alpha = exp(1 - 2) = 0.3679` retroactively corrects every term from tile 1. The final result matches full `softmax(QKᵀ)V` exactly without ever forming a `4×4` score matrix.',
      },
      {
        title: 'Example 2 — Partial last KV block masked to -inf',
        kind: 'edge_case',
        input: [
          'Same Q, K, V as Example 1, except N_CTX = 3',
          'BLOCK_M = 2, BLOCK_N = 2, HEAD_DIM = 2, sm_scale = 1.0',
        ].join('\n'),
        output: [
          'start_n = 0: l_i = [1.3679, 1.3679], acc = [[10.0000, 3.6788], [3.6788, 10.0000]]',
          'start_n = 2 (cols = [2, 3], mask = [True, False]):',
          '  qk after tl.where = [[2.0, -inf], [0.0, -inf]]',
          '  m_ij = [2.0, 1.0], alpha = [0.3679, 1.0000]',
          '  p = [[1.0000, 0.0000], [0.3679, 0.0000]]',
          '  l_i = [1.5032, 1.7358], acc = [[23.6788, 1.3534], [11.0364, 10.0000]]',
          'Out = [[15.7521, 0.9003], [6.3582, 5.7612]]',
        ].join('\n'),
        explanation:
          'Even though `k` and `v` load `0.0` in padded column 3, `qk` must still be explicitly masked to `-float("inf")` via `tl.where`. Otherwise `exp(0.0 - m_ij)` would assign nonzero probability to a nonexistent key token. Note row 1 keeps `m_ij = 1.0` and `alpha = 1.0` because tile 2 had no higher score for it.',
      },
    ],
    thinkAbout:
      'In causal self-attention (where token `i` may only attend to keys `j <= i`), which `start_n` loop iterations can you skip outright without even loading `K` or `V`—and why must `p` be cast to `v.dtype` before calling `tl.dot(p.to(v.dtype), v, acc)`?',
  },

  'triton-fused-layernorm': {
    problemId: 'triton-fused-layernorm',
    intuition: {
      hookTitle:
        'Why Subtracting Mean From Masked Padding Silently Corrupts LayerNorm Variance',
      newbieAssumption:
        "You'd naturally think: 'I already passed `other=0.0` to `tl.load`, so the masked padding slots are zero and won't affect my mean OR my variance — right?'",
      whatActuallyHappens:
        'Masking with `other=0.0` protects the mean, because adding `0.0` changes nothing as long as you divide by the true width `N` (not `BLOCK_SIZE`). The silent trap springs on the very next line: `x - mean` runs across ALL `BLOCK_SIZE` lanes, including the masked ones! Subtracting `mean = 3.0` from a padded `0.0` instantly turns that "harmless" zero into `-3.0`, and squaring it injects `+9.0` straight into your variance sum. Meanwhile, eager PyTorch LayerNorm does not fuse these steps into one on-chip stay, paying multiple slow HBM round-trips for mean, variance, normalization, and `x * w + b`.',
      howTheTrickWorks:
        'Trace a 3-element row `[1.0, 2.0, 6.0]` inside `BLOCK_SIZE = 4` (`mask = [T, T, T, F]`, `eps = 0`):\n' +
        '• Loaded row with `other=0.0`: `[1, 2, 6, 0]` → `mean = (1 + 2 + 6 + 0) / 3 = 3.0` (clean).\n' +
        '• Case A (Naive `x - mean` without re-masking — broken): centered row is `[-2, -1, 3, -3]`. Squaring gives `[4, 1, 9, 9]`, sum = `23`, `var = 23 / 3 = 7.6667`, `rstd = 0.3612` — **WRONG by 22%!**\n' +
        '• Case B (Re-mask with `tl.where(mask, x - mean, 0.0)`): centered row is `[-2, -1, 3, 0]`. Squares `[4, 1, 9, 0]`, sum = `14`, `var = 14 / 3 = 4.6667`, `rstd = 0.4629` — **EXACT!**\n' +
        '• Payoff: Exact variance on non-power-of-2 hidden dims, plus fusing mean, variance, `tl.rsqrt`, and affine scale/bias into 1 HBM round-trip while emitting tiny `mean`/`rstd` scalars for free for the backward pass.',
      mentalModelSteps: [
        'Load the row masked with `other=0.0` and upcast to `tl.float32` so sums do not lose precision.',
        'Sum the row and divide by true width `N` (never `BLOCK_SIZE`) to compute `mean`.',
        'Wrap centering in `tl.where(mask, x - mean, 0.0)` before squaring so padding adds zero to variance.',
        'Compute `rstd = tl.rsqrt(var + eps)`, save `(mean, rstd)`, apply `* w + b`, and store `y` masked.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Exact row normalization and affine scale',
        kind: 'core',
        input: [
          'row = 0, N = 4, BLOCK_SIZE = 4, stride = 4, eps = 0.0',
          'x[0] = [2.0, 2.0, 6.0, 6.0]',
          'w = [1.0, 2.0, 1.0, 2.0], b = [0.0, 1.0, 0.0, 1.0]',
        ].join('\n'),
        output: [
          'mean = (2 + 2 + 6 + 6) / 4 = 4.0',
          'x_centered = [-2.0, -2.0, 2.0, 2.0]',
          'var = (4 + 4 + 4 + 4) / 4 = 4.0, rstd = rsqrt(4.0) = 0.5',
          'saved: mean_ptr[0] = 4.0, rstd_ptr[0] = 0.5',
          'y[0] = x_centered * 0.5 * w + b = [-1.0, -1.0, 1.0, 3.0]',
        ].join('\n'),
        explanation:
          'Using `tl.rsqrt(var + eps)` replaces four divisions with one reciprocal square root plus multiplies. Notice how `mean` and `rstd` are scalar outputs (one pair per row) that feed directly into the LayerNorm backward kernel.',
      },
      {
        title: 'Example 2 — Non-power-of-two width (poisoned variance trap)',
        kind: 'edge_case',
        input: [
          'row = 0, N = 3, BLOCK_SIZE = 4, stride = 5, eps = 0.0',
          'x[0, 0:3] = [1.0, 2.0, 6.0] (cols 3, 4 outside N)',
          'w = [1.0, 1.0, 1.0], b = [0.0, 0.0, 0.0]',
        ].join('\n'),
        output: [
          'mask = [True, True, True, False]',
          'x loaded = [1.0, 2.0, 6.0, 0.0] -> mean = 9.0 / 3 = 3.0',
          'x_centered = tl.where(mask, x - 3.0, 0.0) = [-2.0, -1.0, 3.0, 0.0]',
          'var = (4 + 1 + 9 + 0) / 3 = 4.6667 -> rstd = 0.4629',
          '(forgetting tl.where puts -3.0 in lane 3 -> var = 23/3 = 7.6667, rstd = 0.3612!)',
        ].join('\n'),
        explanation:
          'Even though `tl.load(..., other=0.0)` kept `mean` clean, subtracting `mean = 3.0` immediately turned the masked lane into `-3.0`. Wrapping `x - mean` in `tl.where(mask, x - mean, 0.0)` is essential so the fake lane adds `0` to the squared variance sum.',
      },
    ],
    thinkAbout:
      'What happens to `var` and `tl.rsqrt(var + eps)` when a row is perfectly constant (e.g., `[5.0, 5.0, 5.0]`), and why is `eps` non-negotiable for FP16/BF16 training stability?',
  },

  'triton-rope-kernel': {
    problemId: 'triton-rope-kernel',
    intuition: {
      hookTitle:
        'Why Eager PyTorch RoPE Pays ~3–4× More HBM Traffic Than Two Multiplies Actually Cost',
      newbieAssumption:
        "You'd naturally think: 'RoPE is just slicing a vector in half, negating one half, concatenating, and multiplying by `cos`/`sin` — those are tiny simple ops, so eager PyTorch should be instant!'",
      whatActuallyHappens:
        'Every elementwise op in eager PyTorch launches its own GPU kernel and writes its full intermediate tensor back to slow GPU memory (HBM) because PyTorch executes eagerly line-by-line without fusing them. So for a simple 2D rotation — literally `y0 = x0 * cos - x1 * sin` and `y1 = x0 * sin + x1 * cos` — eager PyTorch bounces the giant Q and K head tensors in and out of HBM across slice/negate, concat, two multiplies, and an add. On modern GPUs, reading and writing memory is vastly slower than multiplying two floats, so your GPU spends almost the entire time waiting on HBM wires instead of doing math.',
      howTheTrickWorks:
        'Rotate 1 pair `(x0, x1) = (3.0, 4.0)` by 90° (`cos = 0.0, sin = 1.0`):\n' +
        '• Case A (Eager PyTorch): launches separate kernels to build `[-x1, x0]` (`[-4, 3]`), compute `x * cos` (`[0, 0]`), compute `rot * sin` (`[-4, 3]`), and add them — allocating temporary buffers and pushing Q/K through HBM multiple times.\n' +
        '• Case B (Fused Triton): maps `row_idx` to its shared token position via `pos_idx = row_idx // n_heads` (so all heads reuse the same L2-cached `cos`/`sin` row!), loads `x0 = 3` and `x1 = 4` once into registers, computes `y0 = 3×0 - 4×1 = -4` and `y1 = 3×1 + 4×0 = 3` (length stays `√((-4)² + 3²) = 5`), and stores once.\n' +
        '• Payoff: Cuts Q/K memory traffic down to literally 1 HBM read + 1 HBM write per Transformer layer with zero intermediate buffers allocated.',
      mentalModelSteps: [
        'Map flattened `(position, head)` index to `pos_idx = row_idx // n_heads` so all heads share one `cos`/`sin` row.',
        'Load `x0` (`offs`), `x1` (`half_dim + offs`), `cos`, and `sin` in FP32 with `mask = offs < half_dim`.',
        'Compute the 2D rotation directly in registers: `y0 = x0 * cos - x1 * sin`, `y1 = x0 * sin + x1 * cos`.',
        'Store `y0` and `y1` back to their halves once with `mask=mask`.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Shared position table across multiple heads',
        kind: 'core',
        input: [
          'n_heads = 2, head_dim = 4 (half_dim = 2), BLOCK_SIZE = 2',
          'stride_xr = 4, stride_cr = 2, row_idx = 2',
          'x[row 2] = [3.0, 5.0, 4.0, 6.0]  # x0=[3,5], x1=[4,6]',
          'cos[pos 1] = [0.0, 1.0], sin[pos 1] = [1.0, 0.0]',
        ].join('\n'),
        output: [
          'pos_idx = 2 // 2 = 1',
          'y0 = [3*0 - 4*1, 5*1 - 6*0] = [-4.0, 5.0]',
          'y1 = [3*1 + 4*0, 5*0 + 6*1] = [3.0, 6.0]',
          'out[row 2] = [-4.0, 5.0, 3.0, 6.0]',
        ].join('\n'),
        explanation:
          'Pair 0 rotates by 90° (`cos=0, sin=1`), turning `(3, 4)` into `(-4, 3)` with identical length `5`. Pair 1 rotates by 0° (`cos=1, sin=0`), staying `(5, 6)`. Both `row_idx = 2` and `row_idx = 3` share `cos[1]`/`sin[1]` automatically.',
      },
      {
        title: 'Example 2 — Non-power-of-two half_dim tail masking',
        kind: 'edge_case',
        input: [
          'n_heads = 2, head_dim = 6 (half_dim = 3), BLOCK_SIZE = 4',
          'stride_xr = 6, stride_cr = 3, row_idx = 3',
          'x[row 3] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]',
          'cos[pos 1] = [0.0, 1.0, 0.0], sin[pos 1] = [1.0, 0.0, -1.0]',
        ].join('\n'),
        output: [
          'pos_idx = 3 // 2 = 1',
          'offs = [0, 1, 2, 3], mask = [True, True, True, False]',
          'x0 = [1, 2, 3, (0)], x1 = [4, 5, 6, (0)]',
          'y0 = [-4.0, 2.0, 6.0], y1 = [1.0, 5.0, -3.0]  (lane 3 skipped)',
          'out[row 3] = [-4.0, 2.0, 6.0, 1.0, 5.0, -3.0]',
        ].join('\n'),
        explanation:
          'Because `half_dim = 3` is not a power of 2, `BLOCK_SIZE = 4` leaves lane 3 out of bounds on both halves. Without `mask=mask` on `x0`, lane 3 would illegally read into `x1[0]`; without it on `x1`, it would read into row 4!',
      },
    ],
    thinkAbout:
      'Why is it completely safe to run this kernel in-place (`out_ptr == x_ptr`), and what silently breaks if a caller passes an odd `head_dim`?',
  },

  'triton-cross-entropy': {
    problemId: 'triton-cross-entropy',
    intuition: {
      hookTitle:
        'Why Computing Loss on a 128k-Word Vocabulary Eats 8.4 GB of VRAM — Unless You Stream It Twice',
      newbieAssumption:
        "You'd naturally think: 'To get the cross-entropy gradient `probs - one_hot(target)`, I have to compute and save the full softmax probability matrix `probs` first — what else could I possibly subtract `1` from?'",
      whatActuallyHappens:
        'In modern LLMs like Llama-3, the vocabulary is huge (`V = 128,256` tokens). For a batch of `B = 16,384` tokens, storing the intermediate FP32 probability table `[B, V]` costs `16,384 × 128,256 × 4 bytes ≈ 8.4 GB` of GPU memory (HBM) — just for numbers you immediately throw away after one subtraction! You don’t need to save a single probability: softmax only depends on ONE scalar per row, `lse = log(sum(exp(x)))`, because `prob[j] = exp(x[j] - lse)`. Recomputing `exp` in registers on a second streaming pass is almost free because modern GPUs compute math ~20× faster than they haul gigabytes across HBM.',
      howTheTrickWorks:
        'Trace 1 row `logits = [1.0, 2.0, 3.0, 1.0]`, `target = 2`, chunk size `BLOCK_SIZE = 2`:\n' +
        '• Case A (Naive eager PyTorch): allocates and writes the entire `[B, V]` probability matrix to HBM (**8.4 GB** for `B=16,384, V=128,256` FP32), reads it back to compute loss, then reads it again for `dlogits`.\n' +
        '• Case B (2-pass online Triton):\n' +
        '  – Pass 1 keeps just 2 scalars `(m_i, d_i)` in registers: chunk `[1, 2]` → `m=2, d=e⁻¹+e⁰=1.3679`; chunk `[3, 1]` → `m=3, d=1.3679×e⁻¹+e⁰+e⁻²=1.6386` → `lse = 3 + ln(1.6386) = 3.4938`, `loss = 3.4938 - 3.0 = 0.4938`.\n' +
        '  – Pass 2 re-streams logits, computes `exp(x - 3.4938) - 1[j==2]` on the fly, and writes `dlogits = [0.0826, 0.2245, -0.3897, 0.0826]` straight out.\n' +
        '• Payoff: Probability buffer drops from **8.4 GB (`O(B×V)`) to 64 KB (`O(B)` scalars)** and fused forward+backward runs ~4× faster.',
      mentalModelSteps: [
        'Load this row’s scalar `target` index and initialize `m_i = -inf`, `d_i = 0.0` in registers.',
        'Pass 1: stream vocab chunks, update `m_new = max(m_i, max(x))`, and rescale `d_i` to track exact online sum.',
        'Compute `lse = m_i + tl.log(d_i)` and store scalar `loss = lse - x_target`.',
        'Pass 2: re-stream logits, compute `(exp(x - lse) - one_hot(target)) * grad_scale` in registers, and store `dlogits` masked.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Two-chunk online LSE and fused logit gradient',
        kind: 'core',
        input: [
          'row_idx = 0, V = 4, BLOCK_SIZE = 2, stride_lr = 4, stride_dr = 4',
          'logits[0] = [1.0, 2.0, 3.0, 1.0], target = 2, grad_scale = 1.0',
        ].join('\n'),
        output: [
          'Pass 1:',
          '  start = 0 ([1.0, 2.0]): m_i = 2.0, d_i = exp(-1) + exp(0) = 1.3679',
          '  start = 2 ([3.0, 1.0]): m_new = 3.0, d_i = 1.3679*exp(-1) + exp(0) + exp(-2) = 1.6386',
          '  lse = 3.0 + ln(1.6386) = 3.4938',
          '  loss = lse - logits[2] = 3.4938 - 3.0 = 0.4938',
          'Pass 2 (dlogits = (exp(x - lse) - 1[j==2]) * 1.0):',
          '  dlogits[0] = [0.0826, 0.2245, -0.3897, 0.0826]',
        ].join('\n'),
        explanation:
          'When chunk 1 uncovers a larger logit (`3.0 > 2.0`), multiplying `d_i` by `exp(2.0 - 3.0)` keeps the running sum exact. Notice the gradients sum to `0.0` (`0.0826 + 0.2245 - 0.3897 + 0.0826 = 0`) without ever storing probabilities in HBM.',
      },
      {
        title: 'Example 2 — Non-multiple vocab tail and scaled gradient',
        kind: 'edge_case',
        input: [
          'row_idx = 0, V = 3, BLOCK_SIZE = 2, stride_lr = 3, stride_dr = 3',
          'logits[0] = [0.0, 2.0, 0.0], target = 1, grad_scale = 0.5',
        ].join('\n'),
        output: [
          'Pass 1:',
          '  start = 0 ([0.0, 2.0]): m_i = 2.0, d_i = 1.1353',
          '  start = 2 ([0.0, -inf]): m_new = 2.0, d_i = 1.1353 + 0.1353 + 0.0 = 1.2707',
          '  lse = 2.0 + ln(1.2707) = 2.2395, loss = 2.2395 - 2.0 = 0.2395',
          'Pass 2 (grad_scale = 0.5, mask = [True, False] on chunk 1):',
          '  dlogits[0] = [0.0533, -0.1065, 0.0533]',
        ].join('\n'),
        explanation:
          'Masking column 3 with `-inf` ensures `exp(-inf - 2.0) = 0.0`, leaving `d_i` untouched, while `mask=mask` on `tl.store` avoids writing past `V = 3`. Passing `grad_scale = 1 / B` fuses mean-loss backward scaling right into the epilogue.',
      },
    ],
    thinkAbout:
      'What crashes or produces garbage if `targets[row_idx]` equals the padding sentinel `-100` (common in masked language modeling), and where must you guard against it?',
  },

  'triton-paged-attention': {
    problemId: 'triton-paged-attention',
    intuition: {
      hookTitle:
        'Why Contiguous KV Caches Throw Away Most of Your GPU Memory (and How a 2-Integer Table Fixes It)',
      newbieAssumption:
        "You'd naturally think: 'Just allocate one big contiguous `[batch, max_seq_len, heads, head_dim]` array for the KV cache — GPUs love contiguous arrays, so why add an extra indirection table?'",
      whatActuallyHappens:
        'In LLM serving, you don’t know in advance how long a user’s reply will be, so a contiguous KV cache has to reserve `max_seq_len` slots for EVERY active request upfront to keep them from colliding as they grow. Most slots sit empty while blocking other users from fitting in GPU memory (HBM). PagedAttention copies the exact virtual-memory trick from operating systems: chop KV memory into tiny fixed-size pages (`PAGE_SIZE` tokens each), grab whichever physical page is free anywhere in HBM, and keep a tiny `block_tables` list mapping `logical_page → physical_page`. Because Triton gathers one whole `[PAGE_SIZE, HEAD_DIM]` page per loop step, reading scattered pages stays fast inside each page.',
      howTheTrickWorks:
        'Compare 3 active requests with `max_seq_len = 4,096` and current lengths `128, 256, 300` (684 real tokens total):\n' +
        '• Case A (Contiguous pre-allocation): reserves `3 × 4,096 = 12,288` token slots in HBM — **94.4% wasted** (`11,604` empty slots!) capping your serving batch size.\n' +
        '• Case B (PagedAttention, e.g. `PAGE_SIZE = 2`, `seq_len = 3`, `block_tables[0] = [1, 3]`): reads logical page 0 from physical block `1`, then jumps straight to physical block `3` for token 2. Physical slot 1 of block `3` still holds stale `[99, 99]` garbage from an earlier dead request, so `tok_mask = [True, False]` sets its `qk` score to `-inf` → `exp(-inf) = 0.0` (zero leak!).\n' +
        '• Payoff: Memory waste shrinks from up to 94% down to at most `PAGE_SIZE - 1` tokens per request (near-zero waste), enabling dramatically larger serving batches and shared prompt prefix pages.',
      mentalModelSteps: [
        'Load query vector `q` and scalar `seq_len`, initializing online softmax state `m_i = -inf`, `l_i = 0`, `acc = 0`.',
        'Loop `logical_blk` from `0` to `cdiv(seq_len, PAGE_SIZE) - 1`, looking up `phys_blk` in `block_tables_ptr`.',
        'Gather K/V from `phys_blk`, mask tail slots where `tok_offs >= seq_len` with `tok_mask`, and set invalid `qk` scores to `-inf`.',
        'Rescale `l_i` and `acc` by `alpha = exp(m_i - m_new)`, accumulate weighted values, and store `acc / l_i`.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Non-contiguous physical KV page lookup',
        kind: 'core',
        input: [
          'seq_idx = 0, head_idx = 0, PAGE_SIZE = 2, HEAD_DIM = 2, scale = 1.0',
          'seq_len = 4 (num_blocks = 2), block_tables[0] = [2, 0]',
          'q = [1.0, 0.0]',
          'k_cache[blk 2] = [[1, 0], [0, 1]], v_cache[blk 2] = [[4, 2], [0, 8]]',
          'k_cache[blk 0] = [[2, 0], [0, 0]], v_cache[blk 0] = [[10, 0], [2, 2]]',
        ].join('\n'),
        output: [
          'logical_blk = 0 -> phys_blk = 2:',
          '  qk = [1.0, 0.0], m_new = 1.0, alpha = 0.0, p = [1.0000, 0.3679]',
          '  l_i = 1.3679, acc = [4.0000, 4.9430]',
          'logical_blk = 1 -> phys_blk = 0:',
          '  qk = [2.0, 0.0], m_new = 2.0, alpha = 0.3679, p = [1.0000, 0.1353]',
          '  l_i = 1.6386, acc = [11.7422, 2.0891]',
          'out = acc / l_i = [7.1662, 1.2750]',
        ].join('\n'),
        explanation:
          'Even though logical pages 0 and 1 live in reversed, non-adjacent physical blocks (`2` then `0`), the kernel attends over them identically to a contiguous KV cache by translating `logical_blk -> phys_blk` on each iteration.',
      },
      {
        title: 'Example 2 — Partial final page containing stale cache data',
        kind: 'edge_case',
        input: [
          'seq_idx = 0, head_idx = 0, PAGE_SIZE = 2, HEAD_DIM = 2, scale = 1.0',
          'seq_len = 3 (num_blocks = 2), block_tables[0] = [1, 3]',
          'q = [1.0, 0.0]',
          'k_cache[blk 1] = [[1, 0], [0, 1]], v_cache[blk 1] = [[2, 6], [0, 4]]',
          'k_cache[blk 3] = [[1, 0], [99, 99]], v_cache[blk 3] = [[10, 0], [99, 99]]',
        ].join('\n'),
        output: [
          'logical_blk = 0 -> phys_blk = 1 (tok_offs = [0, 1], mask = [True, True]):',
          '  qk = [1.0, 0.0], m_new = 1.0, l_i = 1.3679, acc = [2.0000, 7.4715]',
          'logical_blk = 1 -> phys_blk = 3 (tok_offs = [2, 3], mask = [True, False]):',
          '  slot 1 masked to -inf -> qk = [1.0, -inf], p = [1.0000, 0.0000]',
          '  m_new = 1.0, alpha = 1.0000, l_i = 2.3679, acc = [12.0000, 7.4715]',
          'out = acc / l_i = [5.0678, 3.1554]',
        ].join('\n'),
        explanation:
          'Physical block 3 still holds stale `[99, 99]` garbage in its unused second slot from an earlier request. Masking both the KV loads with `tok_mask[:, None]` and the `qk` logits with `-float("inf")` completely neutralizes the unallocated slot.',
      },
    ],
    thinkAbout:
      'What does `out = acc / l_i` return if a request somehow enters the kernel with `seq_len == 0`—and how does a serving engine keep all SMs busy when `batch_size = 1` with a 64k-token KV cache?',
  },

  'triton-dropout-philox': {
    problemId: 'triton-dropout-philox',
    intuition: {
      hookTitle:
        'Why Storing a Dropout Mask Wastes Gigabytes When a Seed Costs 8 Bytes',
      newbieAssumption:
        "You'd naturally think: 'During dropout, the backward pass has to drop the exact same random neurons as the forward pass — so you obviously have to save a boolean keep-mask tensor in memory!'" ,
      whatActuallyHappens:
        'If you run a stateful random generator (like `rand()` stepping forward one call at a time), the output depends on thread execution order — which is nondeterministic on a GPU — so you would be forced to save the entire mask in slow HBM memory. Standard eager dropout does exactly that: writes a 1-byte mask for every activation element in forward and reads it back in backward. A counter-based PRNG (Philox4x32, called via `tl.rand(seed, offsets)`) works like a pure math hash instead: plug in the exact same `(seed, index)` in ANY order on ANY GPU core, and it spits out the exact same random float directly in registers with zero memory reads.',
      howTheTrickWorks:
        'Consider dropout on `N = 1 billion` activations (`x = [2, 4, 6, 8]`, `p = 0.5`, `seed = 42`):\n' +
        '• Case A (Saved HBM mask): forward reads `x`, writes `out`, AND writes a **1 GB** boolean mask to HBM (3 memory passes instead of 2) — pinning gigabytes of VRAM across every Transformer layer just so backward can read that 1 GB back.\n' +
        '• Case B (Stateless `tl.rand(seed, offsets)`): saves only the **8-byte** scalar `seed`. Forward hashes `(42, [0, 1, 2, 3])` in registers → `[0.72, 0.31, 0.85, 0.12]` → `keep = [T, F, T, F]` → `out = [4.0, 0.0, 12.0, 0.0]` (doubled by `1/(1-0.5)` so `E[out] = x`). Backward calls `tl.rand(42, offsets)` again and reproduces `[T, F, T, F]` identically!\n' +
        '• Payoff: Mask memory shrinks from **1 GB (`N` bytes) to 8 bytes**, cutting forward HBM passes from 3 down to 2 and eliminating the backward mask read altogether.',
      mentalModelSteps: [
        'Compute `offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` and `mask = offsets < n_elements`.',
        'Load `x` masked in FP32 and hash deterministic `U(0, 1)` numbers in registers via `tl.rand(seed, offsets)`.',
        'Build `keep = random > p` and apply inverted dropout `tl.where(keep, x / (1.0 - p), 0.0)`.',
        'Store `out` with `mask=mask` — no mask array is ever allocated or written to HBM.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Stateless inverted dropout scaling',
        kind: 'core',
        input: [
          'n_elements = 4, BLOCK_SIZE = 4, p = 0.5, seed = 42',
          'x = [2.0, 4.0, 6.0, 8.0]',
          'illustrative tl.rand(42, [0, 1, 2, 3]) = [0.72, 0.31, 0.85, 0.12]',
        ].join('\n'),
        output: [
          'offsets = [0, 1, 2, 3], mask = [True, True, True, True]',
          'keep = (random > 0.5) = [True, False, True, False]',
          'scale = 1 / (1.0 - 0.5) = 2.0',
          'out = [4.0, 0.0, 12.0, 0.0]',
        ].join('\n'),
        explanation:
          'Surviving activations are doubled so the expected sum stays unbiased (`E[out] = x`), letting evaluation mode become a pure no-op. (The exact floats from Philox4x32 depend on the seed and Triton version, so values above are illustrative `U(0, 1)` samples.)',
      },
      {
        title: 'Example 2 — Partial tail block with non-half drop rate',
        kind: 'edge_case',
        input: [
          'n_elements = 5, BLOCK_SIZE = 4, p = 0.25, seed = 7',
          'x[4:5] = [3.0]  (pid = 1 owns offsets [4, 5, 6, 7])',
          'illustrative tl.rand(7, [4, 5, 6, 7]) = [0.60, 0.10, 0.90, 0.40]',
        ].join('\n'),
        output: [
          'pid = 1: offsets = [4, 5, 6, 7], mask = [True, False, False, False]',
          'loaded x = [3.0, 0.0, 0.0, 0.0]',
          'keep = [True, False, True, True]',
          'scaled lane 4 = 3.0 / (1.0 - 0.25) = 4.0',
          'tl.store writes only out[4] = 4.0 (lanes 5, 6, 7 masked off)',
        ].join('\n'),
        explanation:
          'Each lane still produces its own deterministic `tl.rand` value from its global offset index, independent of block size or scheduling order. The boundary mask ensures only valid index 4 is written back to `out_ptr`.',
      },
    ],
    thinkAbout:
      'What happens when `p == 1.0` (division by `1.0 - p = 0.0`), and what sneaky bug happens if you pass the exact same `seed` to two consecutive dropout layers with the same tensor length?',
  },

  'triton-swiglu-fused': {
    problemId: 'triton-swiglu-fused',
    intuition: {
      hookTitle:
        'Why `F.silu(gate) * up` Hits Slow GPU Memory 5 Times Instead of 3',
      newbieAssumption:
        "You'd naturally think: 'It's just one line of PyTorch — `F.silu(gate) * up` — surely PyTorch multiplies it right away without writing a whole extra copy of `silu(gate)` to GPU RAM?'" ,
      whatActuallyHappens:
        'Eager PyTorch executes one function call at a time and immediately forgets what comes next. So `F.silu(gate)` launches Kernel #1, computes the activation, and flushes the entire `[B, S, d_ff]` tensor out to slow GPU main memory (HBM) — even though in Llama, Mistral, Gemma, and Qwen, `d_ff` is 4×–14× wider than the model hidden size! Then `* up` launches Kernel #2, drags that exact same giant tensor right back from HBM, multiplies by `up`, and writes `out` to HBM. Because simple elementwise math takes almost no GPU cycles, runtime is completely dominated by those wasted HBM trips.',
      howTheTrickWorks:
        'Assume `gate`, `up`, and `out` are each **100 MB** (`gate = 2.0, up = 3.0`):\n' +
        '• Case A (Eager PyTorch, 2 separate kernels):\n' +
        '  – Kernel 1 (`F.silu(gate)`): read `gate` (100 MB) + write temp `silu_gate` (100 MB) = **200 MB**.\n' +
        '  – Kernel 2 (`silu_gate * up`): read `silu_gate` (100 MB) + read `up` (100 MB) + write `out` (100 MB) = **300 MB**.\n' +
        '  – Total: **500 MB (5 tensor passes)** + a 100 MB temp buffer!\n' +
        '• Case B (Fused Triton, 1 kernel): read `gate` (100 MB) + read `up` (100 MB), compute `2.0 × sigmoid(2.0) × 3.0 = 5.2848` inside registers, write `out` (100 MB) = **300 MB (3 tensor passes)**, 0 temp buffer.\n' +
        '• Payoff: `500 / 300 = 1.67×` ideal speedup and eliminates gigabytes of intermediate MLP activation memory.',
      mentalModelSteps: [
        'Compute `offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` and `mask = offsets < n_elements`.',
        'Load `gate` and `up` once with `other=0.0` and cast both to `tl.float32`.',
        'Compute `silu_gate = gate * tl.sigmoid(gate)` and `out = silu_gate * up` purely inside registers.',
        'Store `out` once with `mask=mask` — `silu_gate` never touches HBM.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — In-register SiLU gating across positive, zero, and negative gates',
        kind: 'core',
        input: [
          'n_elements = 4, BLOCK_SIZE = 4',
          'gate = [0.0, 2.0, -2.0, 1.0]',
          'up   = [5.0, 3.0,  4.0, 2.0]',
        ].join('\n'),
        output: [
          'sigmoid(gate) = [0.5000, 0.8808, 0.1192, 0.7311]',
          'silu_gate     = [0.0000, 1.7616, -0.2384, 0.7311]',
          'out = silu_gate * up = [0.0000, 5.2848, -0.9536, 1.4621]',
        ].join('\n'),
        explanation:
          'Unlike ReLU, SiLU allows a small smooth negative lobe (`gate = -2.0 -> silu = -0.2384`), and neither `sigmoid(gate)` nor `silu_gate` ever leaves the GPU registers.',
      },
      {
        title: 'Example 2 — Tail element masking on final partial block',
        kind: 'edge_case',
        input: [
          'n_elements = 5, BLOCK_SIZE = 4',
          'pid = 1 owns offsets [4, 5, 6, 7]',
          'gate[4] = 0.0, up[4] = 7.0',
        ].join('\n'),
        output: [
          'mask = [True, False, False, False]',
          'gate loaded = [0.0, 0.0, 0.0, 0.0], up loaded = [7.0, 0.0, 0.0, 0.0]',
          'silu_gate[0] = 0.0 * 0.5 = 0.0 -> out[4] = 0.0',
          'tl.store writes only out[4] (indices 5, 6, 7 skipped)',
        ].join('\n'),
        explanation:
          'Both input loads and the single fused output store share `mask = offsets < n_elements`, so arbitrary MLP hidden widths (even non-multiples of `BLOCK_SIZE`) run cleanly without padding HBM buffers.',
      },
    ],
    thinkAbout:
      'Why does computing `gate / (1.0 + tl.exp(-gate))` risk producing `NaN` when `gate = -1000.0`, whereas `gate * tl.sigmoid(gate)` stays safe in FP32?',
  },

  'triton-layernorm-backward': {
    problemId: 'triton-layernorm-backward',
    intuition: {
      hookTitle:
        'Why LayerNorm Backward Doesn’t Need to Save the Huge Normalized Matrix `x_hat`',
      newbieAssumption:
        "You'd naturally think: 'Backward needs the normalized values `x_hat` from forward, so I should save the entire `[M, N]` matrix `x_hat` — AND wait, why isn't `dx` just `dy * w * rstd`?'" ,
      whatActuallyHappens:
        'First, memory: in a 96-layer Transformer (`M = 16,384, N = 4,096`, FP16), saving `x_hat` takes `128 MiB × 96 = 12 GiB` of GPU VRAM just to avoid doing one subtraction and multiply! Yet `x_hat = (x - mean) * rstd` can be recomputed inside fast registers in one line from `x` and just two scalars per row (`mean`, `rstd`). Second, math: because LayerNorm forces every row to have mean `0` and variance `1`, pushing raw inputs along the constant vector (shifting the mean) or radially along `x_hat` (scaling the variance) gets immediately erased — so the true chain rule subtracts out those two projected components `c1` and `c2` before scaling by `rstd`.',
      howTheTrickWorks:
        'Check 1 row `x = [2, 2, 6, 6]`, `mean = 4.0`, `rstd = 0.5`, `w = [1, 1, 1, 1]`, `dy = [1, 2, 3, 4]`:\n' +
        '• Case A (Save `x_hat` + naive `dx`): wastes **12 GiB** of VRAM across 96 layers (vs. `128 KiB` per layer for `(mean, rstd)` — **1,024× larger**!). Worse, naive `rstd * w * dy = [0.5, 1.0, 1.5, 2.0]` ignores the mean/variance coupling — completely wrong gradient!\n' +
        '• Case B (Recompute `x_hat` in SRAM + project out `c1, c2`):\n' +
        '  – `x_hat = [-1, -1, 1, 1]`, `wdy = [1, 2, 3, 4]`.\n' +
        '  – `c1 = sum(wdy * x_hat) / 4 = 1.0`, `c2 = sum(wdy) / 4 = 2.5`.\n' +
        '  – `dx = 0.5 * (wdy - (x_hat * 1.0 + 2.5)) = [-0.25, 0.25, -0.25, 0.25]` (check: `sum(dx) = 0` and `dot(dx, x_hat) = 0` — **exact!**).\n' +
        '• Payoff: Eliminates the `12 GiB` saved `x_hat` tensor (`1,024×` smaller state!) and fuses `dx`, `dw`, and `db` into a single pass using `tl.atomic_add` across rows.',
      mentalModelSteps: [
        'Load row `x`, upstream gradient `dy`, weight `w`, and the two cached scalars `mean`, `rstd`.',
        'Recompute `x_hat = tl.where(mask, (x - mean) * rstd, 0.0)` and `wdy = dy * w` inside SRAM/registers.',
        'Reduce `c1 = sum(wdy * x_hat) / N` and `c2 = sum(wdy) / N`, then store `dx = rstd * (wdy - (x_hat * c1 + c2))`.',
        'Accumulate masked `dy * x_hat` into `dw_ptr` and `dy` into `db_ptr` using `tl.atomic_add`.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Orthogonal gradient projection (exact integers/halves)',
        kind: 'core',
        input: [
          'row = 0, N = 4, BLOCK_SIZE = 4, stride = 4',
          'x = [2.0, 2.0, 6.0, 6.0], mean = 4.0, rstd = 0.5',
          'w = [1.0, 1.0, 1.0, 1.0], dy = [1.0, 2.0, 3.0, 4.0]',
        ].join('\n'),
        output: [
          'x_hat = [-1.0, -1.0, 1.0, 1.0], wdy = [1.0, 2.0, 3.0, 4.0]',
          'c1 = sum([-1, -2, 3, 4]) / 4 = 1.0',
          'c2 = sum([1, 2, 3, 4]) / 4 = 2.5',
          'dx = 0.5 * (wdy - (x_hat * 1.0 + 2.5)) = [-0.25, 0.25, -0.25, 0.25]',
          'partial_dw = dy * x_hat = [-1.0, -2.0, 3.0, 4.0], partial_db = [1.0, 2.0, 3.0, 4.0]',
        ].join('\n'),
        explanation:
          'Notice the built-in mathematical sanity check: `sum(dx) = 0.0` (no average shift) and `dot(dx, x_hat) = 0.0` (no radial spread stretch). Every intermediate vector stays inside registers.',
      },
      {
        title: 'Example 2 — Masked tail width and multi-row atomic accumulation',
        kind: 'edge_case',
        input: [
          'M = 2 rows, N = 3, BLOCK_SIZE = 4, stride = 5, w = [1.0, 1.0, 1.0]',
          'row 0: x = [1, 4, 4], mean = 3.0, rstd = 0.7071, dy = [1, 2, 0]',
          'row 1: x = [2, 2, 5], mean = 3.0, rstd = 0.7071, dy = [0, 1, 2]',
          'dw_ptr = [0, 0, 0], db_ptr = [0, 0, 0]  (pre-zeroed)',
        ].join('\n'),
        output: [
          'mask = [True, True, True, False]  (lane 3 forced to 0.0 via tl.where)',
          'row 0: x_hat = [-1.4142, 0.7071, 0.7071], c1 = 0.0, c2 = 1.0',
          '  dx[0] = [0.0, 0.7071, -0.7071], partial_dw[0] = [-1.4142, 1.4142, 0.0]',
          'row 1: x_hat = [-0.7071, -0.7071, 1.4142], partial_dw[1] = [0.0, -0.7071, 2.8284]',
          'after both rows atomic_add:',
          '  dw = [-1.4142, 0.7071, 2.8284], db = [1.0, 3.0, 2.0]',
        ].join('\n'),
        explanation:
          'Without `tl.where(mask, (x - mean) * rstd, 0.0)`, lane 3 would carry `-mean * rstd = -2.1213` into `c1` and contaminate `dx`. Passing `mask=mask` on both `tl.atomic_add` calls also prevents atomic writes past column 2.',
      },
    ],
    thinkAbout:
      'What happens if you forget to zero-initialize `dw_ptr` and `db_ptr` before launch, and why does `tl.atomic_add` become a bottleneck when `M = 32,768` token rows collide on the same `N` addresses?',
  },

  'triton-split-k-matmul': {
    problemId: 'triton-split-k-matmul',
    intuition: {
      hookTitle:
        'Why a 2D MatMul Leaves 75% of an H100 Completely Idle During LLM Decode',
      newbieAssumption:
        "You'd naturally think: 'A 2D matrix multiply already runs every output tile `(pid_m, pid_n)` in parallel — isn't that enough to keep the whole GPU busy?'",
      whatActuallyHappens:
        'A GPU like an H100 has 132 independent processor blocks (SMs), and each Triton program runs on 1 SM. During LLM decode or small-batch projections, `M` is tiny while `K` is huge (`M=16, N=4096, K=16384`). A standard 2D tiled GEMM only creates one program per output tile — so there simply are NOT enough output tiles to give all 132 SMs work! Those few active SMs then have to loop slowly through all `K = 16,384` elements one slice at a time while most of the GPU sits dark waiting for them. Because addition is associative, you can slice the `K` loop itself across a 3rd grid axis (`pid_k`) so extra SMs help compute partial sums at the same time.',
      howTheTrickWorks:
        'Take skinny LLM decode shape `M = 16, N = 4096, K = 16384` with tile `16 × 128` on an H100 (132 SMs):\n' +
        '• Case A (Standard 2D grid): launches `cdiv(16, 16) × cdiv(4096, 128) = 1 × 32 =` **32 blocks** — leaving **100 of 132 SMs (75.8%) completely idle** while 32 SMs grind through all `K = 16,384`!\n' +
        '• Case B (Split-K 3D grid, `SPLIT_K = 8`): launches `1 × 32 × 8 =` **256 blocks**, filling every SM! Each `pid_k` sums just `K / 8 = 2,048` elements locally (e.g., dot `[1,2,3,4, 1,0,2,1] · [1,0,1,2, 1,0,1,2]`: split 0 gets `12`, split 1 gets `5`), then safely combines into pre-zeroed `C` via `tl.atomic_add` (`12 + 5 = 17`).\n' +
        '• Payoff: Boosts active GPU parallelism by **8×–16×**, unlocking near-peak HBM bandwidth on skinny decode shapes (note: disable Split-K on large-`M` MatMuls that already saturate all SMs, to avoid atomic overhead).',
      mentalModelSteps: [
        'Read `(pid_m, pid_n, pid_k)` from grid axes `(0, 1, 2)` of the 3D launch.',
        'Compute `BLOCK_K`-aligned `k_per_split` and slice `[k_start, k_end)`; return early if `k_start >= K`.',
        'Loop `k` across `[k_start, k_end)` in `BLOCK_K` steps, accumulating `tl.dot(a, b, acc)` in FP32.',
        'Combine the partial tile into pre-zeroed `C` using `tl.atomic_add` guarded by `c_mask`.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Splitting K = 8 across two parallel workers',
        kind: 'core',
        input: [
          'M = 2, N = 2, K = 8, BLOCK_M = 2, BLOCK_N = 2, BLOCK_K = 2, SPLIT_K = 2',
          'grid = (1, 1, 2)  # pid_m = 0, pid_n = 0, pid_k ∈ {0, 1}',
          'A = [[1,2,3,4, 1,0,2,1], [0,1,2,1, 3,1,0,2]]',
          'B = [[1,0],[0,1],[1,1],[2,0], [1,2],[0,1],[1,0],[2,1]]',
        ].join('\n'),
        output: [
          'k_per_split = cdiv(cdiv(8, 2), 2) * 2 = 4',
          'pid_k = 0 ([k_start=0, k_end=4)): partial acc = [[12, 5], [4, 3]]',
          'pid_k = 1 ([k_start=4, k_end=8)): partial acc = [[5, 3], [7, 9]]',
          'atomic_add into zero-initialized C -> C = [[17, 8], [11, 12]]',
        ].join('\n'),
        explanation:
          'Because matrix-multiply summation along `K` is associative, both `pid_k` workers compute independent partial sums in parallel and add them into the same output tile, doubling active SM parallelism.',
      },
      {
        title: 'Example 2 — Excess SPLIT_K with early return and tail K mask',
        kind: 'edge_case',
        input: [
          'K = 5, BLOCK_K = 2, SPLIT_K = 4',
          '(same grid axis 2 has pid_k ∈ {0, 1, 2, 3})',
        ].join('\n'),
        output: [
          'k_per_split = cdiv(cdiv(5, 4), 2) * 2 = 1 * 2 = 2',
          'pid_k = 0: k_start = 0, k_end = 2 -> processes k ∈ [0, 2)',
          'pid_k = 1: k_start = 2, k_end = 4 -> processes k ∈ [2, 4)',
          'pid_k = 2: k_start = 4, k_end = 5 -> masks k = 5 off with other=0.0',
          'pid_k = 3: k_start = 6 >= K (5) -> returns early (zero atomics issued)',
        ].join('\n'),
        explanation:
          'Rounding `k_per_split` up to a multiple of `BLOCK_K` ensures only one split (`pid_k = 2`) hits a partial tail along `K`. Guarding `if k_start >= K: return` lets extra splits exit cleanly without touching global memory.',
      },
    ],
    thinkAbout:
      'Why is issuing `tl.atomic_add` directly into an `FP16`/`BF16` output tensor risky compared to reducing into `FP32`—and when can increasing `SPLIT_K` actually make a large-`M` MatMul slower?',
  },

  'triton-grouped-matmul-moe': {
    problemId: 'triton-grouped-matmul-moe',
    intuition: {
      hookTitle:
        'Why Launching Separate MatMuls for Every MoE Expert Wastes GPU Waves (and How 1 Persistent Kernel Fixes It)',
      newbieAssumption:
        "You'd naturally think: 'If an MoE layer has 8 experts with different numbers of routed tokens, just loop in Python and call `matmul(A_g, B_g)` 8 times — the GPU finishes each one in microseconds anyway!'",
      whatActuallyHappens:
        'In sparse MoE LLMs (Mixtral, DeepSeek-V3, Qwen-MoE), token routing sends wildly uneven batches to 8–256 experts. Launching one separate GPU kernel per expert pays CPU dispatch overhead `E` times per layer AND inserts an invisible tail-wave gap after every single expert: if Expert 1 only has 1 tile left, the remaining SMs sit completely idle waiting for Expert 1’s launch to drain before Expert 2 can start. A persistent kernel flips this around: launch EXACTLY `NUM_SM` long-lived workers ONCE, put all experts’ tiles on a single virtual index line (`last_problem_end`), and let each worker read per-expert pointer/size metadata and hop directly from Expert `g` to Expert `g+1` with zero relaunch gap.',
      howTheTrickWorks:
        'Trace 2 experts on `NUM_SM = 2`: Expert 0 has 2 tiles (`[0, 2)`), Expert 1 has 1 tile (`[2, 3)`):\n' +
        '• Case A (2 separate kernel launches): Launch 1 runs Expert 0’s 2 tiles on SM 0 & SM 1 → full barrier + CPU launch gap → Launch 2 runs Expert 1’s 1 tile on SM 0 while **SM 1 sits idle**! (With 256 experts, you pay that launch + drain tax 256× per layer!)\n' +
        '• Case B (1 persistent grid `(NUM_SM,)`): Worker 0 starts at `tile_idx = 0` (Expert 0), steps `tile_idx += 2` → claims `tile_idx = 2` (Expert 1) seamlessly; Worker 1 claims `tile_idx = 1` (Expert 0), steps to `3 >= 3` and exits. If an expert gets `gm = 0` tokens, `num_tiles = 0`, so its loop range `[end, end)` is skipped without dereferencing any pointer!\n' +
        '• Payoff: Eliminates `E - 1` kernel launch overheads per MoE layer and packs uneven expert tiles back-to-back with zero inter-expert gaps.',
      mentalModelSteps: [
        'Start each persistent worker at `tile_idx = tl.program_id(0)` and `last_problem_end = 0`.',
        'Loop over experts `g`, compute `num_tiles`, and enter the `while` loop only while `tile_idx` falls in `[last_problem_end, last_problem_end + num_tiles)`.',
        'Load that expert’s pointers (cast to `tl.pointer_type(tl.float16)`) and strides, run masked FP32 `tl.dot`, and store.',
        'Step `tile_idx += NUM_SM` inside the `while` loop, then advance `last_problem_end += num_tiles` after it.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Persistent SM workers spanning two expert groups',
        kind: 'core',
        input: [
          'NUM_SM = 2, num_groups = 2, BLOCK_M = 2, BLOCK_N = 2, BLOCK_K = 2',
          'Expert 0: (M=2, N=4, K=2), A0=[[1,2],[3,4]], B0=[[1,0,2,1],[0,1,1,2]]',
          'Expert 1: (M=2, N=2, K=2), A1=[[2,1],[0,3]], B1=[[1,2],[3,0]]',
        ].join('\n'),
        output: [
          'Expert 0 -> 1×2 = 2 tiles (global indices [0, 2))',
          'Expert 1 -> 1×1 = 1 tile  (global indices [2, 3))',
          'Worker pid = 0:',
          '  g=0: claims tile_idx=0 -> (0,0) -> writes C0[:, 0:2] = [[1, 2], [3, 4]], tile_idx=2',
          '  g=1: claims tile_idx=2 -> (0,0) -> writes C1 = [[5, 4], [9, 0]], tile_idx=4',
          'Worker pid = 1:',
          '  g=0: claims tile_idx=1 -> (0,1) -> writes C0[:, 2:4] = [[4, 5], [10, 11]], tile_idx=3',
          '  g=1: tile_idx=3 >= 3 -> exits immediately',
        ].join('\n'),
        explanation:
          'All 3 tiles across 2 differently shaped experts finish in a single kernel launch. Worker 0 smoothly transitions from Expert 0 into Expert 1 with zero inter-expert barrier or relaunch gap.',
      },
      {
        title: 'Example 2 — Zero-token MoE expert and odd row tail',
        kind: 'edge_case',
        input: [
          'NUM_SM = 2, num_groups = 3, BLOCK_M = 2, BLOCK_N = 2, BLOCK_K = 2',
          'group_sizes = [(2, 2, 2), (0, 2, 2), (3, 2, 2)]',
          '(Expert 1 received zero routed tokens; Expert 2 has an odd row M = 3)',
        ].join('\n'),
        output: [
          'g = 0: num_tiles = 1 -> global range [0, 1)',
          'g = 1: gm = 0 -> num_m_tiles = 0, num_tiles = 0 -> range [1, 1) (skipped!)',
          'g = 2: gm = 3 -> num_m_tiles = 2, num_tiles = 2 -> global range [1, 3)',
          'Worker pid = 0: runs g=0 tile 0, skips g=1, runs g=2 tile 2 (masks row 3 off)',
          'Worker pid = 1: skips g=0 and g=1, runs g=2 tile 1 (rows 0..1)',
        ].join('\n'),
        explanation:
          'Because `num_tiles == 0` when `gm == 0`, the `while` condition `tile_idx >= last_problem_end and tile_idx < last_problem_end` is immediately false—zero pointers are dereferenced for the empty expert, avoiding illegal memory loads.',
      },
    ],
    thinkAbout:
      'In the reference kernel, `a_ptr`, `b_ptr`, `c_ptr`, and `(lda, ldb, ldc)` are reloaded on every iteration of the `while` loop—what happens to load balance when one hot expert receives 90% of tokens, and what simple tweak saves redundant metadata loads?',
  },
};
