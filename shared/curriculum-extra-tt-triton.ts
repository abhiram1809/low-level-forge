import type { ProblemDefinition } from './types.ts';

export const EXTRA_TT_TRITON_PROBLEMS: ProblemDefinition[] = [
  // ===========================================================================
  // 1. triton-dropout-philox (Tier 2, intermediate)
  // ===========================================================================
  {
    id: 'triton-dropout-philox',
    slug: 'triton-dropout-philox',
    title: 'Seeded Stateless Inverted Dropout Kernel (Philox PRNG)',
    track: 'triton',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 30,
    prerequisites: ['triton-vec-add'],
    tagline: 'Generate reproducible Philox dropout masks on-the-fly in registers without materializing an [N] mask tensor in HBM.',
    problemStatement:
      'Implement a `@triton.jit` kernel `philox_dropout_kernel` that performs stateless inverted dropout over a contiguous ' +
      'flattened tensor of `n_elements` values. Each Triton program handles a `BLOCK_SIZE` tile starting at `pid * BLOCK_SIZE`, ' +
      'loads `x` with boundary mask `offsets < n_elements` in FP32, generates uniform random numbers in `[0, 1)` directly in ' +
      'registers using `tl.rand(seed, offsets)` (Philox4x32 counter-based PRNG), forms the boolean keep mask `random > p`, ' +
      'applies inverted dropout scaling `tl.where(keep, x / (1.0 - p), 0.0)`, and writes the result masked to `out_ptr`. ' +
      'Never allocate or read a separate `[N]` mask buffer in global memory.',
    whyItMatters:
      'Standard eager dropout writes a full `[N]` boolean/byte mask tensor to HBM during forward and reads it back during backward—' +
      'tripling memory traffic and pinning gigabytes of activations across Transformer layers. Counter-based Philox PRNG reproduces the ' +
      'exact same mask in backward purely from the scalar `(seed, offsets)` pair at virtually zero memory cost.',
    mathFormulas: [
      {
        label: 'Inverted Dropout Estimator',
        latex: 'y_i = \\begin{cases} \\dfrac{x_i}{1 - p}, & u_i > p \\\\ 0, & u_i \\le p \\end{cases}, \\quad u_i \\sim \\mathcal{U}(0, 1)',
        explanation: 'Scaling surviving activations by 1 / (1 - p) during training keeps the test-time forward pass an identity operation.',
      },
      {
        label: 'Unbiased Expectation & Variance Inflation',
        latex: '\\mathbb{E}[y_i] = (1 - p) \\cdot \\frac{x_i}{1 - p} = x_i, \\quad \\operatorname{Var}(y_i) = \\frac{p}{1 - p} x_i^2',
        explanation: 'Dropout preserves the expected activation magnitude while injecting multiplicative Bernoulli noise proportional to p / (1 - p).',
      },
      {
        label: 'HBM Traffic Savings (Forward + Backward)',
        latex: '\\text{Traffic}_{\\text{stateless}} = 2N \\cdot b \\text{ vs. } \\text{Traffic}_{\\text{mask}} = 2N \\cdot b + N \\cdot 1\\text{B}',
        explanation: 'For FP16 activations (b = 2 bytes), eliminating the 1-byte boolean mask cuts forward HBM traffic by 33% and removes mask storage across all layers.',
      },
    ],
    scene3D: {
      type: 'triton-blocks-3d',
      title: 'Stateless Philox Dropout Blocks',
      subtitle: 'Each Triton program synthesizes its own dropout mask in registers from (seed, offsets).',
      defaultParams: { numPrograms: 4, blockSize: 16, tailValid: 12 },
      annotations: [
        { label: 'tl.rand(seed, offsets)', detail: 'Counter-based Philox PRNG produces deterministic U(0,1) lanes', color: '#06b6d4' },
        { label: 'Zero HBM Mask', detail: 'Backward recomputes identical mask from scalar seed alone', color: '#a855f7' },
        { label: 'Inverted Scaling', detail: 'Surviving lanes divide by (1 - p) to stay unbiased at eval', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import triton
import triton.language as tl

@triton.jit
def philox_dropout_kernel(
    x_ptr, out_ptr, n_elements, p, seed,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    # TODO: Generate stateless uniform floats in [0, 1) from seed and offsets
    # TODO: Build boolean keep mask against drop probability p
    # TODO: Apply inverted scaling with tl.where and store masked output to out_ptr
`,
    referenceSolution: `import triton
import triton.language as tl

@triton.jit
def philox_dropout_kernel(
    x_ptr, out_ptr, n_elements, p, seed,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    random = tl.rand(seed, offsets)
    keep = random > p
    out = tl.where(keep, x / (1.0 - p), 0.0)

    tl.store(out_ptr + offsets, out, mask=mask)
`,
    hints: [
      'Call `random = tl.rand(seed, offsets)` directly inside the kernel—because Philox is counter-based, every element index produces a deterministic float independent of block scheduling order.',
      'Build the boolean keep predicate with `keep = random > p` (not `>=` or `<`, which flips the drop probability when `p = 0.0`).',
      'Use `out = tl.where(keep, x / (1.0 - p), 0.0)` and write back with `tl.store(out_ptr + offsets, out, mask=mask)`.',
    ],
    testCases: [
      {
        id: 'drop-philox-rng',
        name: 'Stateless Philox RNG call',
        description: 'Generates deterministic uniform values on-the-fly with tl.rand(seed, offsets).',
        requiredPatterns: ['tl\\.rand\\s*\\(\\s*seed\\s*,\\s*offsets\\s*\\)'],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'drop-keep-mask',
        name: 'Bernoulli keep predicate',
        description: 'Thresholds generated random numbers against p and selects lanes with tl.where.',
        requiredPatterns: ['random\\s*>\\s*p', 'tl\\.where\\s*\\(\\s*keep'],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'drop-inverted-store',
        name: 'Inverted scaling & masked store',
        description: 'Scales kept elements by x / (1.0 - p) and writes out_ptr with boundary mask.',
        requiredPatterns: ['x\\s*/\\s*\\(\\s*1\\.0\\s*-\\s*p\\s*\\)', 'tl\\.store\\([\\s\\S]*out_ptr[\\s\\S]*mask\\s*=\\s*mask'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Deterministic counter-based Philox streams enable reproducible antithetic Monte Carlo path simulation without cross-thread RNG synchronization.',
      hft: 'Stateless hash-based PRNG lets low-latency execution simulators replay identical randomized queue-tie-breaking orders from a single 64-bit seed.',
      math: 'Derive the exact backward gradient `dL/dx` and show that multiplying `dy` by the same `tl.where(keep, 1 / (1 - p), 0)` mask reuses `(seed, offsets)` with zero saved mask memory.',
    },
  },

  // ===========================================================================
  // 2. triton-swiglu-fused (Tier 3, advanced)
  // ===========================================================================
  {
    id: 'triton-swiglu-fused',
    slug: 'triton-swiglu-fused',
    title: 'Fused SwiGLU Gated MLP Activation Kernel',
    track: 'triton',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 35,
    prerequisites: ['triton-vec-add', 'triton-fused-layernorm'],
    tagline: 'Fuse SiLU gating and elementwise up-projection multiply inside FP32 registers to eliminate intermediate HBM writes.',
    problemStatement:
      'Implement a `@triton.jit` kernel `swiglu_fwd_kernel` computing the SwiGLU gated activation ' +
      '`out = (gate * sigmoid(gate)) * up` over flattened tensors of `n_elements` values. Each program processes a ' +
      '`BLOCK_SIZE` tile using boundary mask `offsets < n_elements`, loads both `gate` and `up` tensors and upcasts them ' +
      'to `tl.float32`, computes `silu_gate = gate * tl.sigmoid(gate)` strictly in registers, multiplies by `up`, ' +
      'and stores the final result once to `out_ptr` with `mask=mask`—never materializing `sigmoid(gate)` or `silu(gate)` in HBM.',
    whyItMatters:
      'SwiGLU powers the feed-forward MLP blocks in Llama, Mistral, Gemma, and Qwen. Eager PyTorch executes `F.silu(gate) * up` ' +
      'as two separate memory-bound kernels—writing and re-reading the entire intermediate hidden tensor `[B, S, d_ff]` (often 4×–14× wider than model dim). ' +
      'Fusing them cuts HBM traffic from 5 tensor passes down to 3 (a 1.67× ideal speedup) and saves gigabytes of intermediate buffers.',
    mathFormulas: [
      {
        label: 'SwiGLU Gated Activation',
        latex: '\\operatorname{SwiGLU}(g, u) = \\operatorname{SiLU}(g) \\odot u = \\left(g \\cdot \\sigma(g)\\right) \\odot u',
        explanation: 'Modulates the linear up-projection u with a smooth, self-gated Swish/SiLU activation on the gate branch g.',
      },
      {
        label: 'Kernel Fusion Memory Traffic Ratio',
        latex: '\\frac{\\text{Bytes}_{\\text{unfused}}}{\\text{Bytes}_{\\text{fused}}} = \\frac{2N \\text{ (SiLU)} + 3N \\text{ (mul)}}{3N \\text{ (fused)}} = \\frac{5}{3} \\approx 1.67\\times',
        explanation: 'Eliminates writing silu(g) to HBM and reading it back solely for the elementwise multiply with u.',
      },
      {
        label: 'Exact Forward-Backward Recompute Synergy',
        latex: '\\frac{\\partial \\mathcal{L}}{\\partial g} = \\frac{\\partial \\mathcal{L}}{\\partial y} \\cdot u \\cdot \\sigma(g)\\bigl(1 + g(1 - \\sigma(g))\\bigr), \\quad \\frac{\\partial \\mathcal{L}}{\\partial u} = \\frac{\\partial \\mathcal{L}}{\\partial y} \\cdot g\\sigma(g)',
        explanation: 'Evaluating sigmoid(g) in FP32 prevents catastrophic cancellation in the backward derivative for large negative gates.',
      },
    ],
    scene3D: {
      type: 'triton-blocks-3d',
      title: 'Fused SwiGLU Register Pipeline',
      subtitle: 'Reads gate and up once, evaluates SiLU in FP32 registers, and emits out in a single HBM store.',
      defaultParams: { numPrograms: 4, blockSize: 16, tailValid: 12 },
      annotations: [
        { label: 'Dual Masked Loads', detail: 'Coalesced reads for gate and up upcast to tl.float32', color: '#06b6d4' },
        { label: 'FP32 SiLU in Registers', detail: 'gate * tl.sigmoid(gate) avoids intermediate HBM round-trip', color: '#a855f7' },
        { label: 'Single HBM Store', detail: 'Writes silu_gate * up once with tail boundary masking', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import triton
import triton.language as tl

@triton.jit
def swiglu_fwd_kernel(
    gate_ptr, up_ptr, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # TODO: Load gate and up tiles with mask=mask and cast to tl.float32
    # TODO: Compute the FP32 SiLU activation on gate in registers
    # TODO: Multiply the gated activation by up and store once to out_ptr with mask=mask
    pass
`,
    referenceSolution: `import triton
import triton.language as tl

@triton.jit
def swiglu_fwd_kernel(
    gate_ptr, up_ptr, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    silu_gate = gate * tl.sigmoid(gate)
    out = silu_gate * up

    tl.store(out_ptr + offsets, out, mask=mask)
`,
    hints: [
      'Load both inputs using `mask=mask, other=0.0` and immediately convert via `.to(tl.float32)` so BF16/FP16 activations do not lose precision inside `exp(-gate)`.',
      'Compute `silu_gate = gate * tl.sigmoid(gate)`—Triton lowers `tl.sigmoid` to a fast reciprocal exponential in registers without spilling to SRAM/HBM.',
      'Multiply `out = silu_gate * up` and issue a single `tl.store(out_ptr + offsets, out, mask=mask)`.',
    ],
    testCases: [
      {
        id: 'swiglu-masked-loads',
        name: 'Masked FP32 dual loads',
        description: 'Loads gate_ptr and up_ptr with boundary mask and casts to tl.float32.',
        requiredPatterns: ['tl\\.load\\([\\s\\S]*gate_ptr[\\s\\S]*mask\\s*=\\s*mask', 'tl\\.load\\([\\s\\S]*up_ptr[\\s\\S]*mask\\s*=\\s*mask', 'tl\\.float32'],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'swiglu-silu-math',
        name: 'In-register SiLU computation',
        description: 'Computes silu_gate = gate * tl.sigmoid(gate) without intermediate tensors.',
        requiredPatterns: ['tl\\.sigmoid\\s*\\(\\s*gate\\s*\\)', 'gate\\s*\\*\\s*tl\\.sigmoid'],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'swiglu-fused-store',
        name: 'Fused gated multiply & masked store',
        description: 'Multiplies silu_gate by up and writes out_ptr once with mask=mask.',
        requiredPatterns: ['silu_gate\\s*\\*\\s*up', 'tl\\.store\\([\\s\\S]*out_ptr[\\s\\S]*mask\\s*=\\s*mask'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Gated linear units mirror regime-conditional alpha blending where a smooth logistic probability gate modulates an unconstrained return forecast.',
      hft: 'In serving workloads where `gate` and `up` are produced by a single fused GEMM `[B, S, 2 * d_ff]`, stride directly across the two halves of the contiguous output tensor to eliminate a `torch.chunk` copy.',
      math: 'Analyze when `sigmoid(gate)` saturates in FP16 vs FP32 and verify whether `gate * tl.sigmoid(gate)` can produce `NaN` for `gate = -1000.0` (note `0 * inf` hazard if implemented naively as `gate / (1 + exp(-gate))`).',
    },
  },

  // ===========================================================================
  // 3. triton-layernorm-backward (Tier 4, advanced)
  // ===========================================================================
  {
    id: 'triton-layernorm-backward',
    slug: 'triton-layernorm-backward',
    title: 'Fused LayerNorm Backward (dx, dgamma, dbeta) Kernel',
    track: 'triton',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 45,
    prerequisites: ['triton-fused-layernorm'],
    tagline: 'Recompute normalized activations in SRAM from saved (mean, rstd) and fuse dx with atomic dgamma/dbeta accumulation.',
    problemStatement:
      'Implement a `@triton.jit` kernel `layernorm_bwd_kernel` computing the backward gradients `(dx, dgamma, dbeta)` for an `(M, N)` ' +
      'LayerNorm layer. Each program handles one row (`row = tl.program_id(0)`), loads `x`, upstream gradient `dy`, affine weight `w`, ' +
      'and the cached per-row scalars `mean` and `rstd`. Recompute `x_hat = (x - mean) * rstd` strictly in SRAM (zeroing masked lanes via `tl.where`), ' +
      'compute masked `wdy = dy * w`, reduce the two projection scalars `c1 = tl.sum(wdy * x_hat, axis=0) / N` and `c2 = tl.sum(wdy, axis=0) / N`, ' +
      'store the input gradient `dx = rstd * (wdy - (x_hat * c1 + c2))`, and accumulate partial parameter gradients ' +
      '`partial_dw = dy * x_hat` and `partial_db = dy` into `dw_ptr` and `db_ptr` using `tl.atomic_add`.',
    whyItMatters:
      'Saving normalized activations `x_hat` for every LayerNorm across a 96-layer Transformer consumes enormous VRAM. ' +
      'Recomputing `x_hat` inside registers from the tiny `(mean, rstd)` scalars—and fusing `dx`, `dgamma`, and `dbeta` into a single pass—' +
      'eliminates extra memory reads while maximizing arithmetic reuse in SRAM.',
    mathFormulas: [
      {
        label: 'Recomputed Normalized Input & Weighted Upstream Grad',
        latex: '\\hat{x}_j = (x_j - \\mu) \\cdot r, \\quad \\tilde{g}_j = \\frac{\\partial \\mathcal{L}}{\\partial y_j} \\gamma_j, \\quad r = (\\sigma^2 + \\varepsilon)^{-1/2}',
        explanation: 'Rebuilds x_hat in registers from saved scalar row stats (μ, r) rather than storing a full [M, N] buffer.',
      },
      {
        label: 'LayerNorm Vector-Jacobian Product (dx)',
        latex: 'c_1 = \\frac{1}{N}\\sum_{j=1}^{N} \\tilde{g}_j \\hat{x}_j, \\quad c_2 = \\frac{1}{N}\\sum_{j=1}^{N} \\tilde{g}_j, \\quad \\frac{\\partial \\mathcal{L}}{\\partial x_j} = r\\bigl(\\tilde{g}_j - (\\hat{x}_j c_1 + c_2)\\bigr)',
        explanation: 'Projects weighted upstream gradients orthogonally onto the zero-mean, constant-variance tangent space.',
      },
      {
        label: 'Affine Parameter Gradients (dgamma, dbeta)',
        latex: '\\frac{\\partial \\mathcal{L}}{\\partial \\gamma_j} = \\sum_{m=1}^{M} \\frac{\\partial \\mathcal{L}}{\\partial y_{m,j}} \\hat{x}_{m,j}, \\quad \\frac{\\partial \\mathcal{L}}{\\partial \\beta_j} = \\sum_{m=1}^{M} \\frac{\\partial \\mathcal{L}}{\\partial y_{m,j}}',
        explanation: 'Reduces across all M token rows via atomic accumulation (or two-stage lock-free partial buffers in production).',
      },
    ],
    scene3D: {
      type: 'triton-blocks-3d',
      title: 'Fused LayerNorm Backward Pass',
      subtitle: 'Recomputes x_hat on chip, projects dx via (c1, c2), and atomically accumulates dw/db.',
      defaultParams: { numPrograms: 4, blockSize: 16, tailValid: 12 },
      annotations: [
        { label: 'SRAM x_hat Recompute', detail: 'Reuses saved (mean, rstd) scalars instead of reading x_hat from HBM', color: '#06b6d4' },
        { label: 'c1 & c2 Projections', detail: 'Two row reductions subtract mean & radial gradient components', color: '#a855f7' },
        { label: 'tl.atomic_add dw/db', detail: 'Accumulates per-row parameter gradients across M programs', color: '#f59e0b' },
      ],
    },
    language: 'python',
    starterCode: `import triton
import triton.language as tl

@triton.jit
def layernorm_bwd_kernel(
    dx_ptr, dw_ptr, db_ptr,
    dy_ptr, x_ptr, w_ptr, mean_ptr, rstd_ptr,
    stride, N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + row).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)

    # TODO: Recompute masked x_hat = (x - mean) * rstd and wdy = dy * w
    # TODO: Reduce c1 = sum(wdy * x_hat) / N and c2 = sum(wdy) / N
    # TODO: Compute dx = rstd * (wdy - (x_hat * c1 + c2)) and store masked to dx_ptr
    # TODO: Accumulate partial dw = dy * x_hat and db = dy via tl.atomic_add
`,
    referenceSolution: `import triton
import triton.language as tl

@triton.jit
def layernorm_bwd_kernel(
    dx_ptr, dw_ptr, db_ptr,
    dy_ptr, x_ptr, w_ptr, mean_ptr, rstd_ptr,
    stride, N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + row).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)

    x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
    wdy = tl.where(mask, dy * w, 0.0)

    c1 = tl.sum(wdy * x_hat, axis=0) / N
    c2 = tl.sum(wdy, axis=0) / N
    dx = rstd * (wdy - (x_hat * c1 + c2))
    tl.store(dx_ptr + row * stride + cols, dx, mask=mask)

    partial_dw = dy * x_hat
    partial_db = tl.where(mask, dy, 0.0)
    tl.atomic_add(dw_ptr + cols, partial_dw, mask=mask)
    tl.atomic_add(db_ptr + cols, partial_db, mask=mask)
`,
    hints: [
      'Always wrap `(x - mean) * rstd` inside `tl.where(mask, (x - mean) * rstd, 0.0)`—otherwise masked lanes carry `-mean * rstd` into `c1` and `dw`!',
      'Divide both `c1` and `c2` by the true feature width `N` (NOT `BLOCK_SIZE`) so non-power-of-two hidden sizes produce exact gradients.',
      'Remember `dw_ptr` and `db_ptr` must be zero-initialized before launch when using `tl.atomic_add`; pass `mask=mask` on both atomic updates.',
    ],
    testCases: [
      {
        id: 'lnbwd-xhat-recompute',
        name: 'SRAM x_hat recomputation',
        description: 'Recomputes masked x_hat from cached mean and rstd scalars.',
        requiredPatterns: ['tl\\.where\\(\\s*mask\\s*,\\s*\\(\\s*x\\s*-\\s*mean\\s*\\)\\s*\\*\\s*rstd\\s*,\\s*0\\.0\\s*\\)'],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'lnbwd-c1-c2-dx',
        name: 'Projected dx gradient formula',
        description: 'Computes c1, c2 divided by N and stores dx = rstd * (wdy - (x_hat * c1 + c2)).',
        requiredPatterns: [
          'tl\\.sum\\(\\s*wdy\\s*\\*\\s*x_hat\\s*,\\s*axis\\s*=\\s*0\\s*\\)\\s*/\\s*N',
          'tl\\.sum\\(\\s*wdy\\s*,\\s*axis\\s*=\\s*0\\s*\\)\\s*/\\s*N',
          'rstd\\s*\\*\\s*\\(\\s*wdy\\s*-\\s*\\(\\s*x_hat\\s*\\*\\s*c1\\s*\\+\\s*c2\\s*\\)\\s*\\)',
        ],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'lnbwd-atomic-params',
        name: 'Masked atomic dgamma/dbeta accumulation',
        description: 'Accumulates partial dw and db into dw_ptr and db_ptr via tl.atomic_add.',
        requiredPatterns: ['tl\\.atomic_add\\(\\s*dw_ptr', 'tl\\.atomic_add\\(\\s*db_ptr', 'mask\\s*=\\s*mask'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Verify that `sum(dx) ≈ 0` and `dot(dx, x_hat) ≈ 0` for every row—a built-in geometric sanity check for custom normalization VJPs in factor-neutralization networks.',
      hft: 'At huge batch sizes (`M = 16k+`), replace global `tl.atomic_add` contention with Triton’s lock-free two-stage reduction (group partials into `GROUP_SIZE` rows, then run a tiny final sum kernel).',
      math: 'Show mathematically that subtracting `c2` removes the component of `wdy` parallel to `1`, and subtracting `x_hat * c1` removes the component parallel to `x_hat`, matching the Riemannian gradient on the unit hypersphere intersection.',
    },
  },

  // ===========================================================================
  // 4. triton-split-k-matmul (Tier 4, advanced)
  // ===========================================================================
  {
    id: 'triton-split-k-matmul',
    slug: 'triton-split-k-matmul',
    title: 'Split-K Parallel Reduction MatMul Kernel',
    track: 'triton',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 45,
    prerequisites: ['triton-tiled-matmul'],
    tagline: 'Partition the K contraction axis across a 3D grid and atomically reduce partial tl.dot tiles to saturate SMs on skinny GEMMs.',
    problemStatement:
      'Implement a `@triton.jit` kernel `split_k_matmul_kernel` computing `C = A @ B` for skinny decode shapes ' +
      '(such as `M=16, N=4096, K=16384`) where a standard 2D output-tiled grid launches too few programs to fill all GPU SMs. ' +
      'Launch a 3D grid `(cdiv(M, BLOCK_M), cdiv(N, BLOCK_N), SPLIT_K)`. Extract `pid_m`, `pid_n`, and `pid_k = tl.program_id(2)`, ' +
      'partition `K` into `BLOCK_K`-aligned contiguous ranges `[k_start, k_end)` across `SPLIT_K` programs, accumulate local ' +
      '`tl.dot(a, b, acc)` tiles in FP32, and reduce each split’s partial `[BLOCK_M, BLOCK_N]` tile into zero-initialized `C` ' +
      'using `tl.atomic_add`.',
    whyItMatters:
      'For LLM decode or small-batch projections with `M=16, N=4096, K=16384` and tile `16×128`, a 2D GEMM launches only 32 blocks—' +
      'leaving 75% of an H100 (132 SMs) completely idle! Splitting `K` across 8 or 16 programs boosts active parallelism by 8×–16× ' +
      'and unlocks near-peak HBM bandwidth on skinny shapes.',
    mathFormulas: [
      {
        label: 'Split-K Contraction Decomposition',
        latex: 'C_{i,j} = \\sum_{s=0}^{S_K - 1} \\left( \\sum_{k \\in \\mathcal{K}_s} A_{i,k} B_{k,j} \\right), \\quad \\bigsqcup_{s=0}^{S_K - 1} \\mathcal{K}_s = [0, K)',
        explanation: 'Matrix multiplication along K is strictly associative, allowing disjoint K slices to accumulate independently in parallel.',
      },
      {
        label: 'SM Wave Saturation Check',
        latex: 'G_{2D} = \\lceil M / B_M \\rceil \\cdot \\lceil N / B_N \\rceil, \\quad G_{3D} = G_{2D} \\cdot S_K',
        explanation: 'For M=16, N=4096, B_M=16, B_N=128: G_2D = 32 blocks (24% of 132 SMs), whereas S_K = 8 gives G_3D = 256 blocks.',
      },
      {
        label: 'Aligned Split Chunk Sizing',
        latex: 'k_{\\text{chunk}} = \\left\\lceil \\frac{\\lceil K / S_K \\rceil}{B_K} \\right\\rceil B_K',
        explanation: 'Aligning each split boundary to BLOCK_K ensures only the very last active split can encounter a partial K tail.',
      },
    ],
    scene3D: {
      type: 'tiled-matmul-3d',
      title: 'Split-K 3D Grid Decomposition',
      subtitle: 'Multiple programs share one (pid_m, pid_n) output tile by partitioning the K axis.',
      defaultParams: { m: 16, n: 64, k: 128, tileSize: 16, activeTileK: 4 },
      annotations: [
        { label: 'pid_k = program_id(2)', detail: '3rd grid axis splits contraction K across SPLIT_K workers', color: '#f59e0b' },
        { label: 'FP32 Local Accumulator', detail: 'Each split runs tiled tl.dot on its disjoint [k_start, k_end)', color: '#06b6d4' },
        { label: 'tl.atomic_add to C', detail: 'Merges partial tiles into zero-initialized output buffer', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import triton
import triton.language as tl

@triton.jit
def split_k_matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    # TODO: Read pid_k = tl.program_id(2) and compute BLOCK_K-aligned k_start, k_end for this split
    # TODO: Return early if k_start >= K

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # TODO: Loop k in steps of BLOCK_K over this split range, load masked A/B tiles, and accumulate tl.dot

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    # TODO: Reduce partial acc into zero-initialized C via tl.atomic_add with mask=c_mask
`,
    referenceSolution: `import triton
import triton.language as tl

@triton.jit
def split_k_matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    k_per_split = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)
    if k_start >= K:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(k_start, k_end, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        b_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.atomic_add(c_ptrs, acc, mask=c_mask)
`,
    hints: [
      'Compute `k_per_split = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K` so every split starts on a `BLOCK_K`-aligned boundary.',
      'Guard `if k_start >= K: return` so excess splits (when `K` is small relative to `SPLIT_K * BLOCK_K`) do not issue unnecessary atomics.',
      'Accumulate in FP32 and finish with `tl.atomic_add(c_ptrs, acc, mask=c_mask)` into a pre-zeroed FP32 output buffer `C`.',
    ],
    testCases: [
      {
        id: 'splitk-3d-pid',
        name: '3D Split-K grid indexing',
        description: 'Reads pid_k = tl.program_id(2) and aligns K chunks to SPLIT_K.',
        requiredPatterns: ['tl\\.program_id\\(\\s*2\\s*\\)', 'SPLIT_K', 'k_per_split'],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'splitk-partition-dot',
        name: 'Partitioned K-loop & tl.dot',
        description: 'Loops over [k_start, k_end) in BLOCK_K steps with masked loads and tl.dot(a, b, acc).',
        requiredPatterns: ['range\\(\\s*k_start\\s*,\\s*k_end\\s*,\\s*BLOCK_K\\s*\\)', 'tl\\.dot\\(\\s*a\\s*,\\s*b\\s*,\\s*acc\\s*\\)'],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'splitk-atomic-reduce',
        name: 'Atomic partial-tile reduction',
        description: 'Reduces partial FP32 accumulator into C via masked tl.atomic_add.',
        requiredPatterns: ['tl\\.atomic_add\\(\\s*c_ptrs\\s*,\\s*acc\\s*,\\s*mask\\s*=\\s*c_mask\\s*\\)'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Exact same Split-K reduction accelerates multi-factor risk covariance projections `B^T B` when the number of factors is tiny (16) and the asset universe is huge (16,384+).',
      hft: 'Compare atomic Split-K (single kernel, requires pre-zeroed FP32 `C` and non-deterministic addition order) vs two-stage Stream-K / workspace reduction (deterministic, zero-free Epilogue, supports FP16/BF16 output).',
      math: 'Analyze floating-point non-determinism under concurrent `tl.atomic_add`: explain why BF16 atomic reduction suffers catastrophic rounding drift compared to FP32 partial buffers.',
    },
  },

  // ===========================================================================
  // 5. triton-grouped-matmul-moe (Tier 5, frontier)
  // ===========================================================================
  {
    id: 'triton-grouped-matmul-moe',
    slug: 'triton-grouped-matmul-moe',
    title: 'Persistent Grouped GEMM Kernel for Mixture-of-Experts (MoE)',
    track: 'triton',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 50,
    prerequisites: ['triton-tiled-matmul', 'triton-split-k-matmul'],
    tagline: 'Execute E heterogeneous expert GEMMs in one persistent Triton kernel using metadata pointer arrays to eliminate launch bottlenecks.',
    problemStatement:
      'Implement a persistent `@triton.jit` kernel `grouped_matmul_moe_kernel` that computes `E = num_groups` independent ' +
      'matrix multiplications `C_g = A_g @ B_g` with heterogeneous expert shapes `(M_g, N_g, K_g)` packed in `group_sizes` ' +
      '(`int32` `[E, 3]`), row strides `(lda, ldb, ldc)` in `group_lds` (`int32` `[E, 3]`), and device base pointers in ' +
      '`group_a_ptrs`, `group_b_ptrs`, and `group_c_ptrs` (`int64` `[E]`). Launch a fixed persistent grid `(NUM_SM,)` matching ' +
      'GPU SM count. Each worker tracks its global `tile_idx = tl.program_id(0)` and `last_problem_end = 0`, scans each expert group ' +
      'in order, claims tiles falling in `[last_problem_end, last_problem_end + num_tiles)` via a `while` loop, loads the expert’s ' +
      'typed base pointers (`tl.load(...).to(tl.pointer_type(tl.float16))`), runs tiled `tl.dot(a, b, acc)` in FP32 with full boundary masks, ' +
      'stores `acc.to(tl.float16)` to `c_ptr`, and advances `tile_idx += NUM_SM`.',
    whyItMatters:
      'In sparse Mixture-of-Experts LLMs (Mixtral, DeepSeek-V3, Qwen-MoE), token routing sends uneven batches to 8–256 experts. ' +
      'Launching `E` separate CUDA/Triton GEMMs pays massive CPU launch latency and leaves tail waves idling across SMs. ' +
      'A single persistent grouped GEMM schedules tiles across all experts seamlessly with zero inter-expert gaps.',
    mathFormulas: [
      {
        label: 'Grouped Heterogeneous GEMM Set',
        latex: 'C^{(g)} = A^{(g)} B^{(g)}, \\quad A^{(g)} \\in \\mathbb{R}^{M_g \\times K_g}, \\; B^{(g)} \\in \\mathbb{R}^{K_g \\times N_g}, \\quad g \\in \\{0, \\dots, E-1\\}',
        explanation: 'Each expert receives a dynamically routed token count M_g, so launching identical static tiles wastes compute or requires padding.',
      },
      {
        label: 'Global-to-Local Persistent Tile Mapping',
        latex: '\\ell_g = \\sum_{i=0}^{g-1} \\left\\lceil \\frac{M_i}{B_M} \\right\\rceil \\left\\lceil \\frac{N_i}{B_N} \\right\\rceil, \\quad \\text{local} = t - \\ell_g, \\quad (t_m, t_n) = \\bigl(\\lfloor \\text{local} / T_N \\rfloor, \\; \\text{local} \\bmod T_N\\bigr)',
        explanation: 'Flattens all expert output tiles onto a single virtual index line strided by NUM_SM for gap-free persistent scheduling.',
      },
      {
        label: 'Tail-Wave Amortization',
        latex: '\\text{Idle}_{\\text{grouped}} \\le 1 \\text{ wave total} \\ll \\sum_{g=0}^{E-1} \\text{Idle}_{g}',
        explanation: 'Replaces E separate tail waves (one per expert launch) with at most a single small tail wave across the entire MoE layer.',
      },
    ],
    scene3D: {
      type: 'tiled-matmul-3d',
      title: 'Persistent MoE Grouped GEMM Scheduler',
      subtitle: 'NUM_SM workers sweep continuously across variable-sized expert output tiles from a single launch.',
      defaultParams: { m: 32, n: 64, k: 64, tileSize: 16, activeTileK: 3 },
      annotations: [
        { label: 'Metadata Pointer Table', detail: 'Reads per-expert (A, B, C) base ptrs, shapes, and strides', color: '#f59e0b' },
        { label: 'Persistent while Loop', detail: 'Each SM claims tile_idx += NUM_SM across group boundaries', color: '#a855f7' },
        { label: 'Masked FP32 tl.dot', detail: 'Heterogeneous expert tails handled cleanly inside one kernel', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import triton
import triton.language as tl

@triton.jit
def grouped_matmul_moe_kernel(
    group_a_ptrs, group_b_ptrs, group_c_ptrs,
    group_sizes, group_lds, num_groups,
    NUM_SM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    last_problem_end = 0

    for g in range(num_groups):
        gm = tl.load(group_sizes + g * 3)
        gn = tl.load(group_sizes + g * 3 + 1)
        gk = tl.load(group_sizes + g * 3 + 2)
        num_m_tiles = tl.cdiv(gm, BLOCK_M)
        num_n_tiles = tl.cdiv(gn, BLOCK_N)
        num_tiles = num_m_tiles * num_n_tiles

        # TODO: While tile_idx lies inside [last_problem_end, last_problem_end + num_tiles):
        #   1. Load expert a_ptr, b_ptr, c_ptr cast to float16 pointers along with lda, ldb, ldc
        #   2. Map the group-relative tile index to (tile_m, tile_n) coordinates
        #   3. Run masked K-loop with FP32 tl.dot accumulation and store float16 output
        #   4. Advance tile_idx by NUM_SM

        last_problem_end += num_tiles
`,
    referenceSolution: `import triton
import triton.language as tl

@triton.jit
def grouped_matmul_moe_kernel(
    group_a_ptrs, group_b_ptrs, group_c_ptrs,
    group_sizes, group_lds, num_groups,
    NUM_SM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    last_problem_end = 0

    for g in range(num_groups):
        gm = tl.load(group_sizes + g * 3)
        gn = tl.load(group_sizes + g * 3 + 1)
        gk = tl.load(group_sizes + g * 3 + 2)
        num_m_tiles = tl.cdiv(gm, BLOCK_M)
        num_n_tiles = tl.cdiv(gn, BLOCK_N)
        num_tiles = num_m_tiles * num_n_tiles

        while tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
            a_ptr = tl.load(group_a_ptrs + g).to(tl.pointer_type(tl.float16))
            b_ptr = tl.load(group_b_ptrs + g).to(tl.pointer_type(tl.float16))
            c_ptr = tl.load(group_c_ptrs + g).to(tl.pointer_type(tl.float16))
            lda = tl.load(group_lds + g * 3)
            ldb = tl.load(group_lds + g * 3 + 1)
            ldc = tl.load(group_lds + g * 3 + 2)

            local_tile = tile_idx - last_problem_end
            tile_m = local_tile // num_n_tiles
            tile_n = local_tile % num_n_tiles

            offs_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

            for k in range(0, gk, BLOCK_K):
                offs_k = k + tl.arange(0, BLOCK_K)
                a_ptrs = a_ptr + offs_m[:, None] * lda + offs_k[None, :]
                b_ptrs = b_ptr + offs_k[:, None] * ldb + offs_n[None, :]
                a_mask = (offs_m[:, None] < gm) & (offs_k[None, :] < gk)
                b_mask = (offs_k[:, None] < gk) & (offs_n[None, :] < gn)
                a = tl.load(a_ptrs, mask=a_mask, other=0.0)
                b = tl.load(b_ptrs, mask=b_mask, other=0.0)
                acc = tl.dot(a, b, acc)

            c_ptrs = c_ptr + offs_m[:, None] * ldc + offs_n[None, :]
            c_mask = (offs_m[:, None] < gm) & (offs_n[None, :] < gn)
            tl.store(c_ptrs, acc.to(tl.float16), mask=c_mask)

            tile_idx += NUM_SM

        last_problem_end += num_tiles
`,
    hints: [
      'Use `while tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:`—a single persistent SM may execute zero, one, or many tiles of the same expert before stepping into the next group.',
      'Cast raw `int64` addresses loaded from `group_a_ptrs`, `group_b_ptrs`, and `group_c_ptrs` via `.to(tl.pointer_type(tl.float16))` before adding element offsets.',
      'Notice empty experts (`gm == 0`): `num_tiles == 0`, so the `while` condition is immediately false and the persistent kernel skips empty experts with zero wasted MMA work!',
    ],
    testCases: [
      {
        id: 'moe-metadata-loop',
        name: 'Expert metadata scan loop',
        description: 'Iterates over num_groups reading group_sizes, tracking last_problem_end, and computing local_tile.',
        requiredPatterns: ['for\\s+g\\s+in\\s+range\\(\\s*num_groups\\s*\\)', 'group_sizes', 'local_tile\\s*=\\s*tile_idx\\s*-\\s*last_problem_end'],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'moe-persistent-dispatch',
        name: 'Persistent tile claiming & pointer load',
        description: 'Claims tiles in while loop, casts expert pointers to pointer_type(float16), and increments tile_idx += NUM_SM.',
        requiredPatterns: [
          'while\\s+tile_idx\\s*>=\\s*last_problem_end',
          'tl\\.pointer_type\\(\\s*tl\\.float16\\s*\\)',
          'tile_idx\\s*\\+=\\s*NUM_SM',
        ],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'moe-tiled-dot-store',
        name: 'Masked expert tl.dot & store',
        description: 'Accumulates masked K tiles via tl.dot(a, b, acc) and stores acc.to(tl.float16) masked to c_ptr.',
        requiredPatterns: [
          'tl\\.dot\\(\\s*a\\s*,\\s*b\\s*,\\s*acc\\s*\\)',
          'tl\\.store\\([\\s\\S]*c_ptrs[\\s\\S]*tl\\.float16[\\s\\S]*mask\\s*=\\s*c_mask',
        ],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Heterogeneous grouped GEMM lets multi-strategy quantitative portfolios execute per-sector or per-regime factor regressions of wildly different universe sizes in a single GPU launch.',
      hft: 'Hoist `a_ptr`, `b_ptr`, `c_ptr`, and `(lda, ldb, ldc)` loads above the `while` loop (or cache them in registers) and add TMA descriptors (`tl.make_block_ptr`) on Hopper H100 to saturate Tensor Cores past 750 TFLOPS.',
      math: 'Analyze load imbalance when Zipfian token routing assigns 70% of tokens to one hot expert: explain how adding L2-swizzled tile order or auxiliary load-balancing loss eliminates hot-expert stragglers.',
    },
  },
];
