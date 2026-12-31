import type { SocraticProblemBlueprint } from './types.ts';

export const EXTRA_TT_TRITON_SOCRATIC: Record<string, SocraticProblemBlueprint> = {
  // ===========================================================================
  // 1. triton-dropout-philox (4 subskills x 3 + 2 final = 14 probes)
  // ===========================================================================
  'triton-dropout-philox': {
    problemId: 'triton-dropout-philox',
    topicTitle: 'Seeded Stateless Inverted Dropout Kernel (Philox PRNG)',
    coreMentalModel:
      'Counter-based Philox PRNG turns a scalar `(seed, offsets)` pair into deterministic uniform floats inside registers, eliminating the `[N]` HBM mask buffer in both forward and backward passes while inverted scaling keeps test-time activations unbiased.',
    subskills: [
      {
        id: 'philox-stateless-rng',
        name: 'Stateless Counter-Based Philox PRNG',
        shortGoal: 'Generate reproducible per-element random draws from `(seed, offsets)` without storing a mask or mutating global RNG state.',
        diagnosticProbe: {
          id: 'tdp-rng-diag',
          kind: 'diagnostic',
          question:
            'Why does passing `(seed, offsets)` to `tl.rand` allow the backward pass to reproduce the exact same dropout mask without saving an `[N]` mask buffer in HBM?',
          expectedConcepts: ['counter-based', 'deterministic', 'pure function', 'seed', 'offsets', 'recompute'],
          contradictionProbe:
            'If GPU thread blocks execute in a completely different random order during backward than during forward, would a counter-based function of `(seed, offsets)` change its output?',
          devilsAdvocateFollowup:
            'What happens if you accidentally pass `tl.arange(0, BLOCK_SIZE)` instead of global `offsets` as the counter argument to `tl.rand`?',
          directExplanation:
            'Philox is a pure, stateless bijection mapping `(seed, offset)` directly to uniform floats. Because every element has a fixed global offset independent of block scheduling order, backward regenerates identical masks from the scalar `seed` with zero HBM mask storage.',
          retestQuestion:
            'If two consecutive layers in the same forward pass reuse the exact same `seed` value on equal-sized tensors, what statistical flaw occurs?',
        },
        drills: [
          {
            id: 'tdp-rng-d1',
            kind: 'find_flaw',
            question:
              'A developer computes `random = tl.rand(seed, tl.arange(0, BLOCK_SIZE))` inside `philox_dropout_kernel`. What subtle statistical artifact appears across blocks?',
            expectedConcepts: ['identical mask', 'repeat', 'correlated', 'block_size', 'offset', 'pid'],
            contradictionProbe:
              'Compare the second argument passed to `tl.rand` in program `pid = 0` versus program `pid = 1`—are they different?',
            devilsAdvocateFollowup:
              'Why might the empirical global drop rate still look close to `p` even while every single block drops the exact same relative columns?',
            directExplanation:
              'Passing block-local `tl.arange(0, BLOCK_SIZE)` feeds identical counters to every program, causing the exact same dropout pattern to repeat every `BLOCK_SIZE` elements across the entire tensor. Global `offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` ensures independent draws.',
            retestQuestion:
              'For a 2D tensor with `n_elements` across a grid of `cdiv(n_elements, BLOCK_SIZE)` programs, how many unique Philox counters are evaluated?',
          },
          {
            id: 'tdp-rng-d2',
            kind: 'explain_why',
            question:
              'Why is a stateful PRNG (mutating a global seed buffer in HBM on every draw) fundamentally poorly suited to massively parallel GPU dropout?',
            expectedConcepts: ['race', 'serialization', 'atomic', 'nondeterministic', 'scheduling', 'latency'],
            contradictionProbe:
              'If 10,000 warps race to increment and read one shared RNG state word in global memory, what happens to both throughput and mask reproducibility?',
            devilsAdvocateFollowup:
              'Could you avoid the single-word bottleneck by giving each warp its own state—and why is stateless Philox still strictly better for autograd?',
            directExplanation:
              'Stateful RNG requires sequential dependencies or atomic contention and depends on warp execution order, destroying reproducibility between forward and backward. Stateless Philox needs zero state storage, zero synchronization, and reproduces masks on demand.',
            retestQuestion:
              'How should the host wrapper update `seed` between successive training steps so every batch sees fresh dropout masks?',
          },
        ],
      },
      {
        id: 'inverted-scaling-math',
        name: 'Inverted Dropout Scaling & Unbiasedness',
        shortGoal: 'Derive why surviving elements scale by `1 / (1 - p)` during training and verify variance and edge cases.',
        diagnosticProbe: {
          id: 'tdp-inv-diag',
          kind: 'diagnostic',
          question:
            'Why does inverted dropout divide surviving elements by `(1.0 - p)` during training instead of multiplying all elements by `(1.0 - p)` at inference time?',
          expectedConcepts: ['expectation', 'unbiased', 'identity', 'inference', 'latency', 'eval'],
          contradictionProbe:
            'If a Bernoulli keep indicator `k` has `P(k = 1) = 1 - p`, what is `E[k * x / (1 - p)]`?',
          devilsAdvocateFollowup:
            'Wait—what happens to the variance `Var(y)` when `p = 0.5` compared to `p = 0.1`?',
          directExplanation:
            'Scaling kept activations by `1 / (1 - p)` guarantees `E[y] = x` during training so evaluation/inference runs completely unmodified with zero extra scaling ops. Variance grows as `(p / (1 - p)) * x^2`, which increases gradient noise sharply as `p` approaches 1.',
          retestQuestion:
            'When `p = 0.2` and `x = 4.0`, what exact value does a surviving lane output?',
        },
        drills: [
          {
            id: 'tdp-inv-d1',
            kind: 'predict',
            question:
              'Suppose `p = 0.0`. Compare `keep = random > p` versus `keep = random >= p` when `tl.rand` emits `0.0` exactly—which predicate preserves all elements?',
            expectedConcepts: ['random >= p', '0.0', 'drop', 'edge case', 'strict', 'uniform'],
            contradictionProbe:
              'Since `tl.rand` returns values in the half-open interval `[0, 1)`, what happens to an element whose draw equals `0.0` under `random > 0.0`?',
            devilsAdvocateFollowup:
              'In practice for FP32, how rare is `random == 0.0`—and why do production kernels still short-circuit `if p == 0.0: return x` on the host?',
            directExplanation:
              'Under `random > 0.0`, an exact `0.0` draw evaluates False and gets dropped (~1 in `2^23` chance in FP32). Short-circuiting `p == 0.0` on the host skips the entire kernel launch and guarantees zero dropped elements and zero HBM traffic.',
            retestQuestion:
              'What numerical catastrophe happens inside `tl.where(keep, x / (1.0 - p), 0.0)` when `p = 1.0`?',
          },
          {
            id: 'tdp-inv-d2',
            kind: 'find_flaw',
            question:
              'If a student accidentally writes `scale = 1.0 / (1.0 - p)` and passes `p = 1.0`, why does `tl.where(keep, x * scale, 0.0)` still risk `NaN` if they compute `0.0 * inf` before selecting?',
            expectedConcepts: ['inf', 'nan', 'division by zero', '0 * inf', 'branchless', 'guard'],
            contradictionProbe:
              'Remember `tl.where(cond, a, b)` evaluates both `a` and `b` eagerly on SIMD lanes—Wait: if `keep` is False for every lane, which branch does `tl.where` select?',
            devilsAdvocateFollowup:
              'What if a lane happened to draw `random == 1.0`? And even better, why should the host handle `p == 1.0` with `torch.zeros_like(x)`?',
            directExplanation:
              'At `p = 1.0`, `1.0 - p = 0.0` produces `+inf`; evaluating `x * inf` gives `NaN` wherever `x == 0.0`. Handling `p == 1.0` on the host returns exact zeros in one memset without risking division-by-zero traps or wasted RNG compute.',
            retestQuestion:
              'Does computing `scale = 1.0 / (1.0 - p)` once before `tl.where` differ mathematically from `x / (1.0 - p)` in FP32?',
          },
        ],
      },
      {
        id: 'hbm-traffic-fusion',
        name: 'Memory-Traffic & Bandwidth Analysis',
        shortGoal: 'Quantify exact HBM bytes moved and explain why stateless dropout beats materialized masks.',
        diagnosticProbe: {
          id: 'tdp-bw-diag',
          kind: 'diagnostic',
          question:
            'For an FP16 tensor of `N = 10^8` elements, how many bytes of HBM traffic does stateless `philox_dropout_kernel` save during forward + backward compared to storing a 1-byte boolean mask?',
          expectedConcepts: ['200 mb', '100 mb', 'mask', 'forward', 'backward', 'hbm'],
          contradictionProbe:
            'How many times is the 1-byte mask tensor touched across forward (write) and backward (read)?',
          devilsAdvocateFollowup:
            'Wait—if Philox runs 10 rounds of integer multiplies/rotates per 4 floats, why does it still finish in roughly the exact same time as a plain `memcpy`?',
          directExplanation:
            'Writing the 1-byte mask in forward (100 MB) and reading it in backward (100 MB) adds 200 MB of HBM traffic on top of `4 * 200 MB = 800 MB` of activation traffic—a 25% total traffic jump (33% in forward alone). Because H100 ALU throughput dwarfs HBM bandwidth, Philox rounds execute completely hidden behind memory latency.',
          retestQuestion:
            'On a GPU with 3.35 TB/s HBM bandwidth and 67 TFLOPS FP32, roughly how many integer/FP32 ALU ops per FP16 byte read are effectively free?',
        },
        drills: [
          {
            id: 'tdp-bw-d1',
            kind: 'apply',
            question:
              'How can you combine `philox_dropout_kernel` with a preceding residual add `y = x + dropout(residual)` in a single Triton kernel to save even more bandwidth?',
            expectedConcepts: ['residual', 'fuse', 'single pass', 'hbm', 'register', 'load'],
            contradictionProbe:
              'Compare loading/storing `residual` twice (dropout kernel, then add kernel) versus keeping `tl.where(keep, r / (1 - p), 0.0)` inside registers and adding `x` before storing?',
            devilsAdvocateFollowup:
              'Does fusing the residual add change how backward computes gradients for `x` and `residual`?',
            directExplanation:
              'Loading `x` and `r`, applying stateless Philox dropout to `r` in registers, and storing `x + r_drop` eliminates writing and re-reading the intermediate `r_drop` tensor—cutting HBM traffic from 5N elements down to 3N elements. In backward, `dx = dy` directly and `dr` reuses the exact same `(seed, offsets)` mask.',
            retestQuestion:
              'In `y = x + dropout(residual)`, which tensors need to be saved for backward?',
          },
          {
            id: 'tdp-bw-d2',
            kind: 'predict',
            question:
              'If `BLOCK_SIZE = 1024` and `n_elements = 1000`, what does `tl.load` do on the 24 tail lanes, and why must `tl.store` also pass `mask=mask`?',
            expectedConcepts: ['other=0.0', 'out of bounds', 'segfault', 'corrupt', 'tail', 'mask'],
            contradictionProbe:
              'Even though `tl.rand(seed, offsets)` computes safely on indices `1000..1023`, what happens if `tl.store(out_ptr + offsets, out)` omits `mask=mask`?',
            devilsAdvocateFollowup:
              'Does masking `tl.load` with `mask=mask` prevent out-of-bounds memory faults even when `n_elements` is not a multiple of 4 or 32?',
            directExplanation:
              'Masked `tl.load` suppresses illegal loads on lanes `1000..1023` and injects `other=0.0`. Omitting `mask=mask` on `tl.store` writes 24 floats past the end of `out_ptr`, causing silent heap corruption or CUDA illegal-memory-access crashes.',
            retestQuestion:
              'Why can `tl.rand(seed, offsets)` execute on the 24 masked tail lanes without risking a memory fault?',
          },
        ],
      },
      {
        id: 'autograd-precision',
        name: 'Mixed Precision & Autograd Backward Synergy',
        shortGoal: 'Handle FP16/BF16 precision safely and reconstruct the exact backward gradient.',
        diagnosticProbe: {
          id: 'tdp-ap-diag',
          kind: 'diagnostic',
          question:
            'Why is `x.to(tl.float32)` recommended before computing `x / (1.0 - p)` for BF16 or FP16 inputs?',
          expectedConcepts: ['precision', 'rounding', 'fp32', 'bf16', 'underflow', 'overflow'],
          contradictionProbe:
            'With only 7 mantissa bits in BF16, how accurately does `1.0 / (1.0 - 0.1) = 1.111111...` round before multiplying `x`?',
          devilsAdvocateFollowup:
            'If `x` is stored in BF16 in HBM and cast back on store, does computing the divide in FP32 add any HBM bandwidth cost?',
          directExplanation:
            'BF16/FP16 mantissas round `1 / (1 - p)` coarsely and amplify error when `p` is large (say `0.9 -> scale = 10`). Upcasting in registers to FP32 preserves full precision at zero extra HBM traffic because the load and store widths stay 2 bytes.',
          retestQuestion:
            'What happens if `x` is FP16 with a value near `65000` and `p = 0.5`—when does overflow strike?',
        },
        drills: [
          {
            id: 'tdp-ap-d1',
            kind: 'apply',
            question:
              'Write the exact two-line backward formula inside a Triton kernel using `dy`, `seed`, `offsets`, and `p`—what differs from the forward kernel?',
            expectedConcepts: ['dy', 'same seed', 'same offsets', 'tl.rand', 'tl.where', 'identical'],
            contradictionProbe:
              'Is the derivative of `y = tl.where(keep, x / (1 - p), 0)` with respect to `x` equal to `tl.where(keep, 1 / (1 - p), 0)`?',
            devilsAdvocateFollowup:
              'Wait—what if `dy` is scaled by the exact same kernel `philox_dropout_kernel(dy, dx, n_elements, p, seed)`?',
            directExplanation:
              'Dropout is linear in `x` once the mask is fixed, so the backward pass is literally the exact same kernel invoked on `dy` with the exact same `(seed, offsets, p)`. No separate backward kernel logic is needed at all.',
            retestQuestion:
              'When using PyTorch `torch.autograd.Function`, what single scalar integer must `ctx` save between forward and backward?',
          },
          {
            id: 'tdp-ap-d2',
            kind: 'explain_why',
            question:
              'Why is Philox4x32 especially well-aligned with vectorized GPU execution compared to scalar Mersenne Twister?',
            expectedConcepts: ['4 outputs', 'register', 'counter', 'low footprint', 'ilp', 'vectorized'],
            contradictionProbe:
              'How many 32-bit state words does Mersenne Twister hold per thread versus Philox4x32?',
            devilsAdvocateFollowup:
              'When a Triton program calls `tl.rand(seed, offsets)`, how does the compiler map 4-wide Philox outputs to contiguous offsets?',
            directExplanation:
              'Mersenne Twister needs ~624 words (~2.5 KB) of state per generator, crushing GPU register occupancy. Philox4x32 uses just a handful of registers and emits 4 independent 32-bit uniform values per call, matching 128-bit GPU vector lanes.',
            retestQuestion:
              'Which Triton helper lets you request 4 independent random tensors from one Philox call directly (`tl.randint4x`)?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'tdp-final-1',
        kind: 'final_integrative',
        question:
          'A colleague replaces `philox_dropout_kernel` with a naive kernel that writes a boolean `mask` tensor in forward and passes `tl.arange(0, BLOCK_SIZE)` to `tl.rand` during debugging—diagnose both the memory regression and the statistical bug?',
        expectedConcepts: ['hbm', 'mask buffer', 'correlated', 'repeating', 'global offsets', 'stateless'],
        contradictionProbe:
          'How much extra HBM traffic does the materialized mask add for FP16 activations across forward and backward?',
        devilsAdvocateFollowup:
          'If both forward and backward use `tl.arange(0, BLOCK_SIZE)` with the same seed, why do gradients still match finite differences even though the dropout pattern is broken?',
        directExplanation:
          'First, writing and re-reading an `[N]` byte mask adds 50% extra bytes per FP16 tensor in forward (33% of total forward traffic) and wastes VRAM across all saved layers. Second, passing block-local `tl.arange` repeats the exact same drop mask every `BLOCK_SIZE` elements, creating periodic correlations across neurons—even though finite-difference checks still pass because the broken mask is consistent between forward and backward!',
        retestQuestion:
          'What unit test catches repeating per-block masks immediately even when mean and variance look right?',
      },
      {
        id: 'tdp-final-2',
        kind: 'final_integrative',
        question:
          'Explain why `philox_dropout_kernel` achieves near-100% HBM bandwidth utilization on modern GPUs AND how backward recomputation works seamlessly even under activation checkpointing and arbitrary `BLOCK_SIZE` retuning?',
        expectedConcepts: ['memory-bound', 'counter-based', 'block_size invariant', 'offset', 'seed', 'recompute'],
        contradictionProbe:
          'Suppose forward ran with `BLOCK_SIZE = 1024` and backward retuned to `BLOCK_SIZE = 256`—does element index `517` receive the same `offsets` value in `tl.rand(seed, offsets)`?',
        devilsAdvocateFollowup:
          'Wait—what breaks that invariance if a programmer passes `(seed, pid)` into `tl.rand` instead of `(seed, offsets)`?',
        directExplanation:
          'Philox executes entirely in registers while hidden behind HBM read/write latency, keeping the kernel purely memory-bound at peak bandwidth. Because `tl.rand(seed, offsets)` depends strictly on global element index `offsets` (never `pid` or `BLOCK_SIZE`), forward, backward, and recomputed checkpoint passes agree bit-for-bit regardless of launch tiling or scheduling order.',
        retestQuestion:
          'Why does `triton.autotune` over `BLOCK_SIZE` remain mathematically safe for `philox_dropout_kernel`?',
      },
    ],
  },

  // ===========================================================================
  // 2. triton-swiglu-fused (4 subskills x 3 + 2 final = 14 probes)
  // ===========================================================================
  'triton-swiglu-fused': {
    problemId: 'triton-swiglu-fused',
    topicTitle: 'Fused SwiGLU Gated MLP Activation Kernel',
    coreMentalModel:
      'Loading `gate` and `up` once, evaluating `gate * tl.sigmoid(gate) * up` strictly inside FP32 registers, and storing once eliminates the intermediate `silu(gate)` HBM round-trip—cutting memory traffic from 5N down to 3N.',
    subskills: [
      {
        id: 'swiglu-traffic-model',
        name: 'Kernel Fusion & HBM Traffic Analysis',
        shortGoal: 'Count exact read/write passes for unfused vs fused SwiGLU and compute the theoretical speedup.',
        diagnosticProbe: {
          id: 'tsw-tm-diag',
          kind: 'diagnostic',
          question:
            'Why does eager PyTorch `F.silu(gate) * up` hit HBM for `5N` elements while fused `swiglu_fwd_kernel` moves only `3N` elements?',
          expectedConcepts: ['5n', '3n', 'intermediate', 'write', 'read', 'round-trip'],
          contradictionProbe:
            'List every HBM read and write issued by the two separate kernels `tmp = F.silu(gate)` and `out = tmp * up`?',
          devilsAdvocateFollowup:
            'If `tmp` happens to be small enough to stay resident in the GPU L2 cache (e.g., tiny batch size), does the fused kernel still win?',
          directExplanation:
            'Unfused `F.silu(gate)` reads `gate` and writes `tmp` (`2N`); then `tmp * up` reads `tmp` and `up` and writes `out` (`3N`), totaling `5N`. Fusing them keeps `silu_gate` in registers, reading `gate` and `up` and writing `out` once (`3N`, a `1.67×` ideal speedup) while also cutting launch overhead in half.',
          retestQuestion:
            'If `gate` and `up` are 4096×14336 BF16 tensors (a Llama-3 8B MLP layer at `B*S = 4096`), how many megabytes does eliminating `tmp` save in forward alone?',
        },
        drills: [
          {
            id: 'tsw-tm-d1',
            kind: 'predict',
            question:
              'When `gate` and `up` are contiguous rows concatenated into one `[B, S, 2 * d_ff]` GEMM output, what extra kernel does naive `gate, up = x.chunk(2, dim=-1)` trigger if inputs are later forced contiguous?',
            expectedConcepts: ['copy', 'strided', 'non-contiguous', 'bandwidth', 'view', '2 * d_ff'],
            contradictionProbe:
              'Is `x[:, :, :d_ff]` contiguous in memory when the last dimension has stride 1 and length `2 * d_ff`?',
            devilsAdvocateFollowup:
              'How can `swiglu_fwd_kernel` read both halves of a `[M, 2 * d_ff]` tensor directly without any copy kernel?',
            directExplanation:
              'Slicing the last dimension yields non-contiguous rows with row stride `2 * d_ff`. Calling `.contiguous()` allocates and copies both halves across HBM. Instead, index `row * 2 * d_ff + col` for `gate` and `row * 2 * d_ff + d_ff + col` for `up` directly inside the Triton kernel!',
            retestQuestion:
              'On a 2D `[M, 2 * d_ff]` matrix, how do you map `pid` when `d_ff` is not a multiple of `BLOCK_SIZE`?',
          },
          {
            id: 'tsw-tm-d2',
            kind: 'explain_why',
            question:
              'Why is SwiGLU forward purely memory-bandwidth-bound on modern GPUs rather than compute-bound?',
            expectedConcepts: ['arithmetic intensity', 'flops/byte', 'bandwidth', 'ridge point', 'sigmoid', 'elementwise'],
            contradictionProbe:
              'Estimate the FLOPs performed per element (`sigmoid` + 2 multiplies) versus the 6 bytes of BF16 HBM traffic (`gate`, `up`, `out`)?',
            devilsAdvocateFollowup:
              'Does replacing `tl.sigmoid(gate)` with a slower `1 / (1 + tl.exp(-gate))` noticeably change wall-clock time on an H100?',
            directExplanation:
              'SwiGLU performs roughly 5–6 FLOPs per 6 bytes moved (~1 FLOP/byte in BF16), orders of magnitude below the H100’s ~295 FLOP/byte Tensor Core ridge point (and even well below its FP32 CUDA-core ridge point). Memory bandwidth dominates total runtime.',
            retestQuestion:
              'In Llama MLP blocks (`gate_proj`, `up_proj`, `swiglu`, `down_proj`), which operation actually dominates total FLOPs and which wastes disproportionate HBM bandwidth?',
          },
        ],
      },
      {
        id: 'silu-numerical-stability',
        name: 'FP32 Numerical Stability of SiLU',
        shortGoal: 'Prevent overflow, NaN, and precision loss in `gate * sigmoid(gate)` for extreme logits.',
        diagnosticProbe: {
          id: 'tsw-ns-diag',
          kind: 'diagnostic',
          question:
            'What happens at `gate = -1000.0` if someone implements SiLU naively as `gate / (1.0 + tl.exp(-gate))` in FP32?',
          expectedConcepts: ['overflow', 'inf', '0', 'exp(1000)', 'fp32', 'safe'],
          contradictionProbe:
            'Compute `-gate = +1000.0` and check `exp(1000.0)` in IEEE-754 FP32 (max finite value `~3.4e38`, i.e., `exp(88.7)`)?',
          devilsAdvocateFollowup:
            'Wait—does `-1000.0 / (1.0 + inf)` evaluate to `-0.0`, and what happens at `gate = -inf`?',
          directExplanation:
            '`exp(1000.0)` overflows to `+inf`. For finite `-1000.0`, `-1000.0 / inf = -0.0`, which looks lucky—but if `gate = -inf`, `-inf / inf` produces `NaN`! Standard `tl.sigmoid` (or branching on sign) handles large negative values cleanly and preserves precision without silent overflow traps.',
          retestQuestion:
            'How does rewriting `sigmoid(x)` as `exp(x) / (1 + exp(x))` for `x < 0` eliminate overflow for every negative float down to `-inf`?',
        },
        drills: [
          {
            id: 'tsw-ns-d1',
            kind: 'explain_why',
            question:
              'Why do we upcast `gate` and `up` via `.to(tl.float32)` before calling `tl.sigmoid(gate)` and multiplying?',
            expectedConcepts: ['fp32', 'mantissa', 'rounding', 'bf16', 'overflow', 'exp'],
            contradictionProbe:
              'What is the maximum value of FP16 (`65504`), and at what negative value does `exp(-gate)` overflow in FP16?',
            devilsAdvocateFollowup:
              'Since `exp(11.1) > 65504`, how easily can real LLM MLP pre-activations exceed `|gate| > 11.1` in FP16?',
            directExplanation:
              'LLM hidden activations routinely hit magnitudes of `15–50`, which instantly overflows `exp(-gate)` in FP16 (`exp(11.1) > 65504`). Upcasting to FP32 in registers guarantees safe exponent range and sharp 23-bit mantissa accuracy at zero HBM cost.',
            retestQuestion:
              'Why does BF16 avoid early exponent overflow compared to FP16 yet still benefit from FP32 computation inside `tl.sigmoid`?',
          },
          {
            id: 'tsw-ns-d2',
            kind: 'predict',
            question:
              'Evaluate `SwiGLU(gate, up)` asymptotically as `gate -> -inf`, `gate = 0`, and `gate -> +inf`?',
            expectedConcepts: ['0', 'linear', 'up', 'gate * up', 'smooth', 'negative'],
            contradictionProbe:
              'At `gate = -1.278`, does `SiLU(gate)` stay strictly positive like ReLU or dip slightly negative?',
            devilsAdvocateFollowup:
              'Why is that small smooth negative dip helpful for optimization compared to ReLU’s hard zero dead-zone?',
            directExplanation:
              'As `gate -> -inf`, `SiLU(gate) -> 0`; at `gate = 0`, `SiLU(0) = 0` with slope `0.5`; as `gate -> +inf`, `SiLU(gate) ≈ gate` so `SwiGLU ≈ gate * up` (a smooth bilinear gate). Unlike ReLU, SiLU stays non-monotonic and differentiable everywhere, avoiding dead neurons.',
            retestQuestion:
              'At `gate = 0.0`, what is the exact derivative of `SiLU(gate)` with respect to `gate`?',
          },
        ],
      },
      {
        id: 'boundary-masking-swiglu',
        name: 'Vectorized Coalescing & Boundary Masking',
        shortGoal: 'Ensure aligned coalesced loads and safe tail masking across arbitrary tensor lengths.',
        diagnosticProbe: {
          id: 'tsw-bm-diag',
          kind: 'diagnostic',
          question:
            'Why can `swiglu_fwd_kernel` flatten arbitrary `[B, S, d_ff]` contiguous tensors into a single 1D launch of `n_elements` values?',
          expectedConcepts: ['contiguous', 'elementwise', '1d', 'no reduction', 'coalesced', 'stride'],
          contradictionProbe:
            'Does computing `out[b, s, j]` depend on any neighboring element `j + 1` or `s + 1`?',
          devilsAdvocateFollowup:
            'When does flattening to 1D break silently—give one concrete PyTorch tensor layout where you must pass 2D strides instead?',
          directExplanation:
            'Because SwiGLU is purely elementwise with zero cross-element reduction, contiguous 3D tensors behave identically to 1D arrays, maximizing coalesced tile utilization with zero tail padding wasted per row. Flattening breaks immediately if `gate` or `up` is transposed, sliced, or non-contiguous.',
          retestQuestion:
            'In `swiglu_fwd_kernel`, what happens if `gate` is contiguous and `up` is a column-sliced view with non-unit stride?',
        },
        drills: [
          {
            id: 'tsw-bm-d1',
            kind: 'find_flaw',
            question:
              'If a student passes `mask=mask` on `gate` and `up` loads but forgets `other=0.0`, what happens on tail lanes—and could `NaN` still leak anywhere?',
            expectedConcepts: ['uninitialized', 'zero', 'garbage', 'tail', 'store', 'mask'],
            contradictionProbe:
              'If `tl.load` omits `other=0.0`, Triton leaves masked lanes undefined/zero depending on backend—does `tl.store(..., mask=mask)` protect memory anyway?',
            devilsAdvocateFollowup:
              'Why is passing `other=0.0` explicitly still good defensive hygiene when someone later adds a diagnostic `tl.sum` or fuses a reduction?',
            directExplanation:
              'Even though `tl.store(..., mask=mask)` prevents out-of-bounds writes, omitting `other=0.0` can leave stale/garbage values in masked registers. Passing `other=0.0` explicitly keeps SIMD lanes clean and prevents surprises if the kernel is later fused with a reduction.',
            retestQuestion:
              'For a `BLOCK_SIZE = 1024` launch on `n_elements = 1025`, how many Triton programs execute and how many lanes in the second program are masked off?',
          },
          {
            id: 'tsw-bm-d2',
            kind: 'apply',
            question:
              'How should the host compute the Triton launch grid for `swiglu_fwd_kernel` given `n_elements` and `BLOCK_SIZE`?',
            expectedConcepts: ['cdiv', 'triton.cdiv', 'ceiling', 'grid', 'tuple', '1d'],
            contradictionProbe:
              'If you mistakenly use floor division `(n_elements // BLOCK_SIZE,)`, which elements of `out` are never written?',
            devilsAdvocateFollowup:
              'For huge tensors (`n_elements = 2^31 + 1`), what integer overflow risk exists in `offsets = pid * BLOCK_SIZE + tl.arange(...)`?',
            directExplanation:
              'Always launch `grid = (triton.cdiv(n_elements, BLOCK_SIZE),)` so the final partial tile runs. For multi-billion-element tensors exceeding `2^31 - 1`, cast `pid` to `tl.int64` (`pid.to(tl.int64) * BLOCK_SIZE`) to prevent signed 32-bit pointer-offset wraparound.',
            retestQuestion:
              'What happens in Python/Triton if you accidentally pass `grid = (triton.cdiv(...))` without the trailing comma?',
          },
        ],
      },
      {
        id: 'swiglu-backward-fusion',
        name: 'Fused Backward & Checkpointing Trade-Offs',
        shortGoal: 'Derive the exact backward gradients and reason about saving `(gate, up)` vs saving `silu(gate)`.',
        diagnosticProbe: {
          id: 'tsw-bw-diag',
          kind: 'diagnostic',
          question:
            'In SwiGLU backward given upstream `dy`, `gate`, and `up`, derive the exact expressions for `d_gate` and `d_up` using `s = sigmoid(gate)`?',
          expectedConcepts: ['dy * gate * s', 'd_up', 'd_gate', '1 + gate', '1 - s', 'chain rule'],
          contradictionProbe:
            'Differentiate `f(g) = g * s(g)` using the product rule and the identity `s\'(g) = s(g) * (1 - s(g))`?',
          devilsAdvocateFollowup:
            'Why can a fused backward kernel compute BOTH `d_gate` and `d_up` in a single pass with `5N` total HBM traffic?',
          directExplanation:
            '`d_up = dy * gate * s`, and `d_gate = dy * up * s * (1 + gate * (1 - s))`. One fused backward kernel loads `(dy, gate, up)`, recomputes `s` in registers, and writes `(d_gate, d_up)`—moving just `5N` elements instead of launching 5+ eager kernels.',
          retestQuestion:
            'If you also overwrite `gate` and `up` in-place with `d_gate` and `d_up` (as Liger-Kernel does), how much peak activation VRAM do you save during backward?',
        },
        drills: [
          {
            id: 'tsw-bw-d1',
            kind: 'explain_why',
            question:
              'Why is recomputing `sigmoid(gate)` during backward strictly cheaper than saving `silu_gate` from forward?',
            expectedConcepts: ['memory', 'vram', 'bandwidth', 'recompute', 'cheap', 'saved tensor'],
            contradictionProbe:
              'Compare storing `silu_gate` across 32 Transformer layers versus evaluating one register `tl.sigmoid(gate)` from already-loaded `gate`?',
            devilsAdvocateFollowup:
              'If you already MUST save `gate` and `up` for backward, does saving `silu_gate` avoid loading `gate`?',
            directExplanation:
              'Backward needs `gate` anyway to evaluate `1 + gate * (1 - s)` for `d_gate`. Saving `silu_gate` wastes an entire extra `[B, S, d_ff]` tensor of VRAM AND HBM bandwidth just to skip a nearly free register sigmoid.',
            retestQuestion:
              'Between `(gate, up)` and `(gate, up, out)`, why is `out` NOT needed at all during SwiGLU backward?',
          },
          {
            id: 'tsw-bw-d2',
            kind: 'apply',
            question:
              'How do you fuse `SwiGLU` directly into the **epilogue** of the preceding `gate`/`up` matrix multiplication, and what practical constraint blocks naive fusion?',
            expectedConcepts: ['epilogue', 'two gemms', 'split', 'register', 'tile', 'concatenate'],
            contradictionProbe:
              'If `gate = x @ W_gate` and `up = x @ W_up` run as two separate GEMMs, can the epilogue of `W_gate` multiply by `up` without reading `up` from HBM?',
            devilsAdvocateFollowup:
              'What happens if a single GEMM computes `[gate, up]` by interleaving output tiles so both halves land in registers at the same time?',
            directExplanation:
              'In a fused epilogue, each thread block needs matching `(gate, up)` tile coordinates in registers simultaneously—either by scheduling paired `W_gate`/`W_up` tiles inside one GEMM (loading `x` once!) and applying SwiGLU before storing, or reading the smaller projection from HBM. Paired GEMM + epilogue drops `out` traffic completely.',
            retestQuestion:
              'When fusing SwiGLU into a paired `x @ [W_gate, W_up]` GEMM epilogue, how many times is input `x` read from HBM compared to two separate GEMMs?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'tsw-final-1',
        kind: 'final_integrative',
        question:
          'You benchmark fused `swiglu_fwd_kernel` on an FP16 Llama-3 MLP hidden tensor (`[4096, 14336]`) and see only `1.05×` speedup over `F.silu(gate) * up` despite expecting `~1.67×`—list three concrete causes to check first?',
        expectedConcepts: ['l2 cache', 'non-contiguous', 'fp32 cast', 'dtype', 'bandwidth', 'block_size'],
        contradictionProbe:
          'If your Triton kernel forgot `.to(gate_dtype)` and wrote FP32 `out` instead of FP16 `out`, how many bytes moved in fused vs unfused?',
        devilsAdvocateFollowup:
          'Quantify the traffic when `out` accidentally stays FP32 (`4N` write instead of `2N` write): does it completely wipe out the `5/3` fusion win?',
        directExplanation:
          'Three primary culprits: (1) Storing FP32 `out` (`4B`) instead of casting back to FP16 (`2B`) changes fused traffic from `6B` to `8B` per element vs unfused `10B`, slashing the ceiling from `1.67×` to `1.25×`! (2) Non-contiguous `gate`/`up` views causing uncoalesced strided reads or hidden copies. (3) Suboptimal `BLOCK_SIZE`/`num_warps` or small tensors already fitting in L2 cache.',
        retestQuestion:
          'How do you compute effective HBM GB/s from measured kernel milliseconds for a fused FP16 SwiGLU kernel?',
      },
      {
        id: 'tsw-final-2',
        kind: 'final_integrative',
        question:
          'Walk through the complete forward + backward memory savings of replacing eager `F.silu(gate) * up` with fused Triton SwiGLU forward and fused in-place SwiGLU backward in a 32-layer Transformer training run?',
        expectedConcepts: ['intermediate', 'silu', '5n', '3n', 'in-place', 'vram', 'bandwidth'],
        contradictionProbe:
          'How many `[B, S, d_ff]` tensors stay alive between forward and backward per layer with fused recompute + in-place grads?',
        devilsAdvocateFollowup:
          'Does overwriting `gate` and `up` in-place break PyTorch autograd if `gate` or `up` is also used by a skip connection or another consumer?',
        directExplanation:
          'Forward drops traffic from `5N` to `3N` and avoids allocating/saving `silu_gate` entirely across all 32 layers. Backward loads `(dy, gate, up)`, recomputes `sigmoid(gate)` in FP32 registers, and writes `(d_gate, d_up)`—cutting backward from 5+ kernels to 1 (`5N` traffic). Overwriting `(gate, up)` in-place further eliminates two `[B, S, d_ff]` allocations, provided neither tensor is aliased elsewhere in the autograd graph.',
        retestQuestion:
          'Why should you verify `d_gate` and `d_up` with a finite-difference or FP64 PyTorch reference on both `gate = -50.0` and `gate = +50.0`?',
      },
    ],
  },

  // ===========================================================================
  // 3. triton-layernorm-backward (4 subskills x 3 + 2 final = 14 probes)
  // ===========================================================================
  'triton-layernorm-backward': {
    problemId: 'triton-layernorm-backward',
    topicTitle: 'Fused LayerNorm Backward (dx, dgamma, dbeta) Kernel',
    coreMentalModel:
      'LayerNorm backward recomputes `x_hat = (x - mean) * rstd` inside SRAM from saved scalar stats, projects `dy * w` orthogonally via `(c1, c2)` to emit exact `dx`, and accumulates `dgamma`/`dbeta` across rows without ever storing `[M, N]` normalized activations.',
    subskills: [
      {
        id: 'lnbwd-vjp-derivation',
        name: 'LayerNorm Backward VJP & Tangent Projection',
        shortGoal: 'Explain geometrically why `dx = rstd * (wdy - (x_hat * c1 + c2))` subtracts two row projections.',
        diagnosticProbe: {
          id: 'tlnb-vjp-diag',
          kind: 'diagnostic',
          question:
            'In `dx = rstd * (wdy - (x_hat * c1 + c2))`, what do the scalar terms `c2 = sum(wdy) / N` and `c1 = sum(wdy * x_hat) / N` subtract geometrically from `wdy`?',
          expectedConcepts: ['mean', 'radial', 'orthogonal', 'constant', 'variance', 'projection'],
          contradictionProbe:
            'Compute `sum(dx)` and `dot(dx, x_hat)` for any row—what two exact scalar values must they equal?',
          devilsAdvocateFollowup:
            'Wait—if you drop the `x_hat * c1` term, which normalization layer’s backward gradient do you leave behind (Wait: RMSNorm drops `c2`, what happens if you drop `c1`)?',
          directExplanation:
            '`c2` subtracts the mean component (parallel to `1`) because shifting `x` by a constant leaves LayerNorm invariant. `x_hat * c1` subtracts the radial component (parallel to `x_hat`) because scaling `x - mean` leaves LayerNorm invariant. Together they project `wdy` orthogonally onto the tangent space of the zero-mean, constant-variance sphere.',
          retestQuestion:
            'Compare the backward equation of RMSNorm against LayerNorm—which scalar projection (`c1` or `c2`) disappears in RMSNorm?',
        },
        drills: [
          {
            id: 'tlnb-vjp-d1',
            kind: 'predict',
            question:
              'If upstream `wdy` is a constant vector `[5.0, 5.0, ..., 5.0]` along a row, what exact values do `c1`, `c2`, and `dx` take?',
            expectedConcepts: ['c2 = 5', 'c1 = 0', 'dx = 0', 'mean', 'invariant', 'zero'],
            contradictionProbe:
              'Since `sum(x_hat) = 0`, evaluate `c1 = sum(5.0 * x_hat) / N` and `c2 = sum(5.0) / N`?',
            devilsAdvocateFollowup:
              'Why is `dx = 0` physically obvious when upstream gradient pushes every normalized output equally upward?',
            directExplanation:
              'Because `x_hat` has zero mean, `c1 = 0` and `c2 = 5.0`, leaving `wdy - c2 = 0` and therefore `dx = 0` everywhere! LayerNorm outputs lie on a zero-mean constraint surface, so a uniform shift gradient has zero component allowed to move `x`.',
            retestQuestion:
              'What happens to `dx` if instead `wdy` is strictly proportional to `x_hat` (i.e., `wdy = alpha * x_hat`)?',
          },
          {
            id: 'tlnb-vjp-d2',
            kind: 'explain_why',
            question:
              'Why does multiplying by `rstd` at the end amplify gradients wildly when an input row has near-constant values (very small variance)?',
            expectedConcepts: ['rstd', '1/std', 'eps', 'explode', 'small variance', 'scale'],
            contradictionProbe:
              'If all values in a row differ by `1e-4` and `eps = 1e-5`, roughly how large is `rstd = 1 / sqrt(var + eps)`?',
            devilsAdvocateFollowup:
              'Notice `dx` does NOT shrink with `x` even though `wdy` is scaled—how does `eps` bound the worst-case gradient norm?',
            directExplanation:
              'Because `rstd = (var + eps)^(-1/2)`, a near-constant row makes `rstd` approach `eps^(-1/2)` (~316 for `eps = 1e-5`), scaling perpendicular gradient components enormously. That `eps` clamp prevents exact division by zero and caps the maximum Jacobian singular value.',
            retestQuestion:
              'Why must the backward kernel use the EXACT same `eps` embedded in the saved `rstd` from forward?',
          },
        ],
      },
      {
        id: 'lnbwd-sram-recompute',
        name: 'SRAM Recomputation & Masking Exactness',
        shortGoal: 'Recompute `x_hat` without storing it in HBM and prevent masked padding lanes from polluting `c1`, `c2`, `dw`, or `db`.',
        diagnosticProbe: {
          id: 'tlnb-rm-diag',
          kind: 'diagnostic',
          question:
            'In `layernorm_bwd_kernel`, even though `x` is loaded with `other=0.0`, why MUST we write `x_hat = tl.where(mask, (x - mean) * rstd, 0.0)` instead of just `(x - mean) * rstd`?',
          expectedConcepts: ['-mean * rstd', 'masked lane', 'c1', 'pollution', 'zero', 'tl.where'],
          contradictionProbe:
            'On a padded lane (`cols >= N`) where `x = 0.0` and `mean = 3.0`, what value does `(x - mean) * rstd` evaluate to?',
          devilsAdvocateFollowup:
            'If `wdy` is already `0.0` on masked lanes, does `wdy * x_hat` still evaluate to `0.0`—and why can `x_hat` still corrupt `dx` or `partial_dw` if someone inspects unmasked lanes?',
          directExplanation:
            'Subtracting `mean` turns zero-padded tail lanes into `-mean * rstd`! Zeroing `x_hat` explicitly via `tl.where(mask, ..., 0.0)` guarantees masked lanes stay identically `0.0` in `c1`, `dx`, and `partial_dw`, eliminating NaN/inf leaks (e.g., if `dy` or `w` ever holds garbage on invalid lanes).',
          retestQuestion:
            'What happens to `c1` and `c2` if a student accidentally divides `tl.sum(...)` by `BLOCK_SIZE` instead of `N` when `N = 768` and `BLOCK_SIZE = 1024`?',
        },
        drills: [
          {
            id: 'tlnb-rm-d1',
            kind: 'find_flaw',
            question:
              'A developer forgets `other=0.0` on `dy` and leaves `tl.where` off `partial_db = dy`, then calls `tl.atomic_add(db_ptr + cols, partial_db, mask=mask)`. Is memory safe, and what is cleaner?',
            expectedConcepts: ['mask=mask', 'memory safe', 'tl.where', 'other=0.0', 'clean', 'consistency'],
            contradictionProbe:
              'Does `tl.atomic_add(db_ptr + cols, partial_db, mask=mask)` write to global memory for lanes where `mask` is False?',
            devilsAdvocateFollowup:
              'Wait—if `tl.atomic_add` masks the write, what breaks if `dy` omitted `mask=mask` on the `tl.load`?',
            directExplanation:
              'Masking `tl.atomic_add` prevents out-of-bounds global writes, but omitting `mask=mask` on `tl.load` reads out-of-bounds memory immediately (illegal access/crash). Passing both `mask=mask, other=0.0` on loads and `tl.where` before reductions keeps both memory and arithmetic airtight.',
            retestQuestion:
              'For a 1-row LayerNorm backward test with `N = 768` and `BLOCK_SIZE = 1024`, how many valid elements contribute to `c1` and `c2`?',
          },
          {
            id: 'tlnb-rm-d2',
            kind: 'explain_why',
            question:
              'Why is recomputing `x_hat` from saved `(mean, rstd)` strictly better than saving `x_hat` from the forward pass during LLM training?',
            expectedConcepts: ['vram', 'bandwidth', 'recompute', 'hbm', 'scalars', 'free'],
            contradictionProbe:
              'For `[B*S = 16384, N = 4096]` in BF16, compare the byte size of `x_hat` versus saving `(mean, rstd)` in FP32?',
            devilsAdvocateFollowup:
              'Since backward must read `x` anyway? Wait—does forward save `x` for other layers or solely for LayerNorm backward?',
            directExplanation:
              'Saving `x_hat` costs `134 MB` per LayerNorm (vs just `128 KB` for `(mean, rstd)`—a 1000× reduction!). Recomputing `(x - mean) * rstd` in registers costs 2 FLOPs per element, completely hidden behind HBM load latency.',
            retestQuestion:
              'If the LayerNorm input `x` is overwritten in-place after forward, what breaks in `layernorm_bwd_kernel`?',
          },
        ],
      },
      {
        id: 'lnbwd-atomic-contention',
        name: 'Atomic Contention & Two-Stage Reductions',
        shortGoal: 'Diagnose `tl.atomic_add` bottlenecks on `dw`/`db` and design Triton’s lock-free two-stage alternative.',
        diagnosticProbe: {
          id: 'tlnb-ac-diag',
          kind: 'diagnostic',
          question:
            'When `M = 32,768` token rows run concurrently in `layernorm_bwd_kernel`, why does every program calling `tl.atomic_add(dw_ptr + cols, ...)` hurt throughput severely?',
          expectedConcepts: ['contention', 'l2 cache', 'serialize', 'atomic', '32768', 'latency'],
          contradictionProbe:
            'How many concurrent programs try to read-modify-write the exact same `dw_ptr[j]` address in L2?',
          devilsAdvocateFollowup:
            'And beyond speed, why do floating-point `tl.atomic_add` updates produce slightly different `dw` values from run to run?',
          directExplanation:
            'Thousands of active CTAs hammer the exact same `N`-element `dw` and `db` cache lines in L2, serializing atomic read-modify-writes and creating severe tail stalls. Because FP32 addition is non-associative, arbitrary arrival order also introduces nondeterministic rounding across runs.',
          retestQuestion:
            'How do Triton’s official LayerNorm backward kernels reduce `M = 32,768` rows down to `dw` and `db` with far fewer atomic collisions?',
        },
        drills: [
          {
            id: 'tlnb-ac-d1',
            kind: 'apply',
            question:
              'Describe Triton’s two-stage lock-free `(dw, db)` reduction using `GROUP_SIZE_M` (e.g. `64` or `128`) partial buffers?',
            expectedConcepts: ['partial buffer', 'lock-free', 'group_size', 'stage 1', 'stage 2', 'zero'],
            contradictionProbe:
              'If Stage 1 accumulates into row `pid % GROUP_SIZE_M` of a `[GROUP_SIZE_M, N]` scratch buffer, how many atomic collisions hit each bin instead of `M`?',
            devilsAdvocateFollowup:
              'Even better: if you use spin-locks (`tl.atomic_xchg`) to let only one CTA touch each scratch row at a time, can you accumulate locally in registers/plain stores?',
            directExplanation:
              'Stage 1 allocates `[GROUP_SIZE_M, N]` partial buffers (`group = pid % GROUP_SIZE_M`) and accumulates into `partial_dw[group, :]`, cutting contention by `GROUP_SIZE_M×` (or eliminating atomics altogether via per-group loops / locks). Stage 2 launches a tiny reduction kernel summing the `GROUP_SIZE_M` rows into final `dw` and `db`.',
            retestQuestion:
              'What happens if a developer launches `layernorm_bwd_kernel` without calling `.zero_()` on `dw` and `db` beforehand?',
          },
          {
            id: 'tlnb-ac-d2',
            kind: 'explain_why',
            question:
              'Why must `dw_ptr` and `db_ptr` be allocated in `tl.float32` during `tl.atomic_add` even when model weights `w` are trained in BF16?',
            expectedConcepts: ['precision', 'rounding', 'fp32', 'bf16', 'accumulation', 'small gradient'],
            contradictionProbe:
              'Suppose `dw[j]` already holds `1.0` in BF16 and 5,000 rows each add `1e-4`—what happens to `1.0 + 1e-4` in BF16?',
            devilsAdvocateFollowup:
              'Does BF16 even have fast hardware `atomicAdd` on older Ampere GPUs compared to FP32?',
            directExplanation:
              'In BF16 (7 mantissa bits, ulp `≈ 0.0078` at `1.0`), adding `1e-4` rounds straight back to `1.0`, completely erasing the gradient across thousands of rows! Accumulating in FP32 preserves small per-row gradients accurately and leverages native hardware FP32 atomics.',
            retestQuestion:
              'After all `M` rows finish FP32 atomic accumulation into `dw_fp32`, when is it safe to cast back to BF16?',
          },
        ],
      },
      {
        id: 'lnbwd-wide-rows',
        name: 'Scaling Beyond Single-Block Row Widths',
        shortGoal: 'Adapt `layernorm_bwd_kernel` when hidden dimension `N` exceeds `BLOCK_SIZE` or VRAM registers.',
        diagnosticProbe: {
          id: 'tlnb-wr-diag',
          kind: 'diagnostic',
          question:
            'What fails if a model has hidden dimension `N = 65,536` and you try to run `layernorm_bwd_kernel` with `BLOCK_SIZE = 65536` in a single Triton tile?',
          expectedConcepts: ['register spill', 'sram', 'occupancy', 'limit', 'loop', 'chunk'],
          contradictionProbe:
            'How many bytes do `x`, `dy`, `w`, `x_hat`, and `wdy` occupy simultaneously in FP32 when `BLOCK_SIZE = 65536`?',
          devilsAdvocateFollowup:
            'Because `c1` and `c2` depend on the entire row sum, how many streaming passes over a row are needed in a chunked backward kernel?',
          directExplanation:
            'Five live FP32 vectors of length 65,536 consume `> 1.25 MB` per program—blowing past the SM’s 256 KB register file and causing severe local-memory spills (or compile failure). Chunking the row in `BLOCK_SIZE` tiles takes two passes: Pass 1 accumulates scalar `(c1, c2)`, and Pass 2 computes `dx` and accumulates `dw`/`db`.',
          retestQuestion:
            'In the chunked two-pass version, why can `partial_dw` and `partial_db` be accumulated during Pass 1 alongside `(c1, c2)`?',
        },
        drills: [
          {
            id: 'tlnb-wr-d1',
            kind: 'predict',
            question:
              'In the 2-pass wide-row LayerNorm backward kernel, does Pass 1 need to store `x_hat` to HBM so Pass 2 can read it?',
            expectedConcepts: ['no', 'recompute', 'pass 2', 'mean', 'rstd', 'registers'],
            contradictionProbe:
              'What happens if Pass 2 simply reloads `x` and recomputes `(x - mean) * rstd` inside registers?',
            devilsAdvocateFollowup:
              'Which hardware cache typically holds the entire `N = 65,536` row (`256 KB` in FP32) between Pass 1 and Pass 2 automatically?',
            directExplanation:
              'No! Recomputing `x_hat` inside Pass 2 keeps memory usage at O(1) per row, and on modern GPUs a single row usually fits directly in the multi-megabyte L2 cache between Pass 1 and Pass 2—making the reload practically free.',
            retestQuestion:
              'What if a user asks why `layernorm_bwd_kernel` uses `stride` instead of `N` when indexing `x_ptr + row * stride + cols`?',
          },
          {
            id: 'tlnb-wr-d2',
            kind: 'apply',
            question:
              'How do you adapt `layernorm_bwd_kernel` to support optional `bias` and `weight` being `None` (`elementwise_affine=False`)?',
            expectedConcepts: ['tl.constexpr', 'has_weight', '1.0', 'skip', 'db', 'dw'],
            contradictionProbe:
              'When `weight` is `None`, what effective value does `w` take inside `wdy = dy * w`?',
            devilsAdvocateFollowup:
              'Why is passing `HAS_WEIGHT: tl.constexpr` strictly faster than checking a runtime boolean or loading a tensor of ones?',
            directExplanation:
              'Use `HAS_AFFINE: tl.constexpr` so Triton dead-code-eliminates loading `w_ptr` and executing `tl.atomic_add` for `dw_ptr`/`db_ptr` at compile time, setting `wdy = dy` directly and eliminating all weight bandwidth and atomic overhead.',
            retestQuestion:
              'If `elementwise_affine=False`, are `c1` and `c2` still required to compute `dx`?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'tlnb-final-1',
        kind: 'final_integrative',
        question:
          'Your `layernorm_bwd_kernel` produces exact `dx` for `N = 1024`, slightly wrong `dx` for `N = 768`, and `dw` that grows larger on every training step—diagnose both bugs immediately?',
        expectedConcepts: ['block_size', 'n', 'zero', 'atomic_add', 'mask', 'stale'],
        contradictionProbe:
          'Why did dividing `c1` and `c2` by `BLOCK_SIZE` pass silently when `N = 1024` yet fail when `N = 768`?',
        devilsAdvocateFollowup:
          'And what happens to `dw` and `db` across training steps when the host allocates `torch.empty` instead of `torch.zeros` before `tl.atomic_add`?',
        directExplanation:
          'Bug 1: Dividing `c1`/`c2` by `BLOCK_SIZE` (`1024`) matches `N` only when `N == BLOCK_SIZE`; for `N = 768`, both projections shrink by `768 / 1024 = 0.75×`, breaking `dx` (also verify `tl.where(mask, (x - mean) * rstd, 0.0)`). Bug 2: `tl.atomic_add` adds onto existing buffer contents—if `dw`/`db` aren’t freshly zeroed every backward call, gradients accumulate endlessly across steps (or start from garbage memory)!',
        retestQuestion:
          'Give two independent numerical checks on a single row of `dx` that instantly catch a wrong `c1` or `c2` divisor?',
      },
      {
        id: 'tlnb-final-2',
        kind: 'final_integrative',
        question:
          'Design a production-ready upgrade path from single-kernel `layernorm_bwd_kernel` to handle `M = 65,536` rows and `N = 8,192` in BF16 without atomic contention, rounding drift, or register spills?',
        expectedConcepts: ['two-stage', 'fp32', 'partial buffer', 'chunked', 'recompute', 'lock-free'],
        contradictionProbe:
          'Explain how separating `dx` emission from final `dw`/`db` reduction solves BOTH atomic contention and BF16 rounding drift simultaneously?',
        devilsAdvocateFollowup:
          'Does Triton’s two-stage reduction require saving the full `[M, N]` `x_hat` tensor anywhere in HBM?',
        directExplanation:
          'Keep `x_hat` strictly recomputed from scalar `(mean, rstd)` in FP32. Split the backward into: (1) Stage 1 launching a fixed `GROUP_SIZE` of persistent workers over chunked rows, computing exact `dx` and accumulating FP32 `partial_dw`/`partial_db` into `[GROUP_SIZE, N]` scratch buffers (dramatically reducing or removing atomic contention via row-group partitioning); and (2) Stage 2 summing the `GROUP_SIZE` rows in FP32 before casting final `(dw, db)` to BF16.',
        retestQuestion:
          'What test tolerance and reference dtype should you compare custom BF16 LayerNorm backward kernels against?',
      },
    ],
  },

  // ===========================================================================
  // 4. triton-split-k-matmul (4 subskills x 3 + 2 final = 14 probes)
  // ===========================================================================
  'triton-split-k-matmul': {
    problemId: 'triton-split-k-matmul',
    topicTitle: 'Split-K Parallel Reduction MatMul Kernel',
    coreMentalModel:
      'For skinny matrix multiplications where `M * N` produces too few output tiles to fill all GPU SMs, Split-K partitions the contraction axis `K` across a 3rd grid axis `pid_k = tl.program_id(2)`, accumulating disjoint FP32 `tl.dot` tiles and merging them into zero-initialized `C` via `tl.atomic_add`.',
    subskills: [
      {
        id: 'splitk-occupancy-diagnosis',
        name: 'Skinny GEMM Under-Occupancy Diagnosis',
        shortGoal: 'Identify when a 2D GEMM leaves SMs idle and calculate the optimal `SPLIT_K` factor.',
        diagnosticProbe: {
          id: 'tsk-od-diag',
          kind: 'diagnostic',
          question:
            'For decode shape `M=16, N=4096, K=16384` with tile `(BLOCK_M=16, BLOCK_N=128)` on a 132-SM GPU, why does a standard 2D GEMM run far below peak speed—and how does `SPLIT_K = 8` fix it?',
          expectedConcepts: ['32', '132', 'idle', 'occupancy', '256', 'parallel'],
          contradictionProbe:
            'Compute `cdiv(16, 16) * cdiv(4096, 128)` and compare the number of launched blocks against 132 SMs?',
          devilsAdvocateFollowup:
            'Wait—if `SPLIT_K = 8` gives 256 blocks on 132 SMs, why might `SPLIT_K = 128` (4096 blocks) actually run SLOWER than `SPLIT_K = 8`?',
          directExplanation:
            'The 2D grid launches only `1 * 32 = 32` blocks, leaving 100 of 132 SMs (~76%) completely idle while each active SM serially sweeps `K = 16384`. Setting `SPLIT_K = 8` creates `256` blocks (~2 waves across 132 SMs), saturating HBM bandwidth without triggering excessive atomic contention on `C`.',
          retestQuestion:
            'For a large prefill shape `M=4096, N=4096, K=4096` with tile `128×128`, should you enable `SPLIT_K > 1`?',
        },
        drills: [
          {
            id: 'tsk-od-d1',
            kind: 'predict',
            question:
              'When `M=16, N=4096, K=16384` and `SPLIT_K = 8`, how many times is each element of weight matrix `B` (`[K, N]`) read from HBM compared to `SPLIT_K = 1`?',
            expectedConcepts: ['once', '1x', 'disjoint', 'no extra b', 'weight', 'a reread'],
            contradictionProbe:
              'Since each of the 8 splits reads a disjoint `[K/8, N]` slice of `B`, does `B` get duplicated across splits?',
            devilsAdvocateFollowup:
              'Which two tensors DO incur extra memory traffic when `SPLIT_K` increases from `1` to `8`?',
            directExplanation:
              'Every element of the massive `[16384, 4096]` matrix `B` is still read EXACTLY once because splits partition `K` disjointly! The overhead falls solely on re-reading the tiny `[16, 16384]` input `A` (which fits in L2!) across `N` tiles and issuing `8×` more partial writes/atomics into the tiny `[16, 4096]` matrix `C`.',
            retestQuestion:
              'Why is Split-K far less profitable if `M` and `N` are huge (`M=8192, N=8192`) and `K=128`?',
          },
          {
            id: 'tsk-od-d2',
            kind: 'explain_why',
            question:
              'How does `SPLIT_K` affect wave quantization on a 132-SM GPU—compare `SPLIT_K = 4` vs `SPLIT_K = 5` for 32 output tiles?',
            expectedConcepts: ['128', '160', 'wave quantization', 'tail wave', 'sm', 'utilization'],
            contradictionProbe:
              'Compute `32 * 4 = 128` versus `32 * 5 = 160` blocks mapped onto 132 SMs?',
            devilsAdvocateFollowup:
              'Even though `SPLIT_K = 5` launches more total blocks, why might it finish nearly 2× slower than `SPLIT_K = 4`?',
            directExplanation:
              '`SPLIT_K = 4` launches 128 blocks—just under 132 SMs—finishing in **1 full wave** (97% SM fill). `SPLIT_K = 5` launches 160 blocks: 132 run in Wave 1 and 28 stragglers force an entire Wave 2 (~79% of SMs idle!), crushing efficiency. Picking `SPLIT_K` to match clean multiples of SM count avoids tail-wave cliffs.',
            retestQuestion:
              'How does Stream-K avoid the rigid integer `SPLIT_K` wave-quantization cliff?',
          },
        ],
      },
      {
        id: 'splitk-alignment-bounds',
        name: 'Aligned K-Partitioning & Empty Splits',
        shortGoal: 'Partition arbitrary `K` cleanly into `BLOCK_K`-aligned chunks and safely handle excess splits.',
        diagnosticProbe: {
          id: 'tsk-ab-diag',
          kind: 'diagnostic',
          question:
            'Why do we compute `k_per_split = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K` instead of simply `k_per_split = tl.cdiv(K, SPLIT_K)`?',
          expectedConcepts: ['aligned', 'block_k', 'boundary', 'partial', 'overlap', 'mask'],
          contradictionProbe:
            'Suppose `K = 100`, `SPLIT_K = 4`, and `BLOCK_K = 32`. With unaligned `k_per_split = 25`, trace `k_start` and `k_end` for `pid_k = 0` with `range(0, 25, 32)` and `offs_k < K`?',
          devilsAdvocateFollowup:
            'Catch that subtle double-counting bug: in `pid_k = 0`, `offs_k` runs `0..31` and `a_mask` checks `offs_k < K` (`100`) instead of `offs_k < k_end` (`25`), so which elements get added twice by `pid_k = 1`?',
          directExplanation:
            'Aligning `k_per_split` to a multiple of `BLOCK_K` ensures every interior split ends cleanly on a `BLOCK_K` boundary! Without alignment, `range(k_start, k_end, BLOCK_K)` plus mask `offs_k < K` reads past `k_end` into the next split’s range and **double-counts** those K elements in `tl.atomic_add`!',
          retestQuestion:
            'If you wanted unaligned `k_per_split` instead, what exact upper bound would `a_mask` and `b_mask` have to check?',
        },
        drills: [
          {
            id: 'tsk-ab-d1',
            kind: 'predict',
            question:
              'Trace `k_per_split`, `k_start`, and `k_end` for `K = 100`, `BLOCK_K = 32`, `SPLIT_K = 8` across `pid_k = 0..7`?',
            expectedConcepts: ['32', '0..32', '32..64', '64..96', '96..100', 'early return'],
            contradictionProbe:
              'Evaluate `tl.cdiv(100, 8) = 13`, then `tl.cdiv(13, 32) * 32 = 32`. For which `pid_k` values is `k_start >= K`?',
            devilsAdvocateFollowup:
              'What happens on `pid_k = 4..7` without `if k_start >= K: return`—do they corrupt `C` or merely waste atomic traffic?',
            directExplanation:
              '`k_per_split = 32`, so splits `0, 1, 2, 3` cover `[0, 32)`, `[32, 64)`, `[64, 96)`, and `[96, 100)`. Splits `4..7` have `k_start >= 100` and return immediately without touching `C`. Without the early return, they wouldn’t corrupt math (they’d add `0.0`), but they would emit useless `tl.atomic_add` traffic.',
            retestQuestion:
              'Why is it safe for `if k_start >= K: return` to exit the entire program without causing a barrier deadlock?',
          },
          {
            id: 'tsk-ab-d2',
            kind: 'find_flaw',
            question:
              'A programmer checks `k_start = pid_k * k_per_split` and forgets `k_end = tl.minimum(k_start + k_per_split, K)`. Does the masked loop stay correct or crash?',
            expectedConcepts: ['safe', 'extra iteration', 'redundant', 'wasted', '0.0', 'k_end'],
            contradictionProbe:
              'With `offs_k < K` in `a_mask`/`b_mask`, what values load on any iteration where `k >= K`?',
            devilsAdvocateFollowup:
              'Why should you still clamp with `tl.minimum(..., K)` even though `a_mask` prevents illegal memory access?',
            directExplanation:
              'Masking prevents crashes and wrong math, but without `tl.minimum(..., K)` the final active split can waste an extra loop iteration running `tl.dot` on all-zero masked tiles. Clamping `k_end` avoids wasted instructions and loads.',
            retestQuestion:
              'When `pid_k = 0` starts at `0`, compare contiguous Split-K vs interleaved Split-K (`k = pid_k * BLOCK_K` stepping by `SPLIT_K * BLOCK_K`) for L2 cache prefetching?',
          },
        ],
      },
      {
        id: 'splitk-atomic-reduction',
        name: 'Atomic Reduction & Floating-Point Precision',
        shortGoal: 'Ensure correct pre-zeroing, FP32 accumulation, and understand atomic determinism trade-offs.',
        diagnosticProbe: {
          id: 'tsk-ar-diag',
          kind: 'diagnostic',
          question:
            'Why must output buffer `C` be FP32 and zero-initialized before launching `split_k_matmul_kernel` with `tl.atomic_add`?',
          expectedConcepts: ['zero', 'atomic_add', 'fp32', 'rounding', 'accumulate', 'contention'],
          contradictionProbe:
            'What happens to `C` if you allocate it with `torch.empty((M, N), device="cuda", dtype=torch.float32)` instead of `torch.zeros`?',
          devilsAdvocateFollowup:
            'Why do partial sums reduced atomically in BF16 suffer much worse accuracy drift than FP32—even when the inputs `A` and `B` are BF16?',
          directExplanation:
            '`tl.atomic_add` reads and adds onto whatever already sits in `C`, so `torch.empty` leaves garbage summed into every tile! Using FP32 for both `acc` and `C` prevents catastrophic rounding drift across `SPLIT_K` non-deterministic additions and avoids slow/unsupported BF16/FP16 atomics on many GPUs.',
          retestQuestion:
            'How do you avoid paying a separate `cudaMemset` kernel on `C` in production Split-K GEMMs?',
        },
        drills: [
          {
            id: 'tsk-ar-d1',
            kind: 'explain_why',
            question:
              'Why can two consecutive runs of `split_k_matmul_kernel` produce slightly different last-bit outputs for the exact same inputs `A` and `B`?',
            expectedConcepts: ['non-associative', 'floating point', 'atomic', 'order', 'nondeterministic', 'rounding'],
            contradictionProbe:
              'Is IEEE-754 floating-point addition `(a + b) + c == a + (b + c)` always exact?',
            devilsAdvocateFollowup:
              'When does that tiny nondeterminism matter in practice (think RL/LLM eval reproducibility or gradient checking)?',
            directExplanation:
              'Because the `SPLIT_K` programs race to issue `tl.atomic_add`, additions land in arbitrary arrival order. Since FP32 addition is non-associative, different summation orders change least-significant rounding bits—violating strict bit-reproducibility tests.',
            retestQuestion:
              'How does writing partials into a `[SPLIT_K, M, N]` workspace buffer and summing sequentially in Stage 2 restore 100% deterministic outputs?',
          },
          {
            id: 'tsk-ar-d2',
            kind: 'apply',
            question:
              'How do you safely apply a **ReLU or bias epilogue** with Split-K—can you apply `tl.maximum(acc, 0.0)` before `tl.atomic_add`?',
            expectedConcepts: ['cannot', 'nonlinear', 'wrong', 'before reduce', 'after reduce', 'bias'],
            contradictionProbe:
              'Test with two splits: partial sum 1 is `+5.0` and partial sum 2 is `-6.0`. Compare `relu(5) + relu(-6)` versus `relu(5 + (-6))`?',
            devilsAdvocateFollowup:
              'What about adding a linear `bias` vector—if you added `bias` before `tl.atomic_add` on every split, what wrong value would `C` contain?',
            directExplanation:
              'Nonlinearities like ReLU/GELU/SiLU do NOT commute with summation (`relu(a) + relu(b) != relu(a + b)`), and adding `bias` inside every split adds it `SPLIT_K` times! Epilogues must run ONCE after all splits finish reducing (in a Stage 2 reduction kernel or via last-split semaphore).',
            retestQuestion:
              'Which epilogue operation IS linear and safe to apply inside each split before `tl.atomic_add` (e.g., scalar `alpha`)?',
          },
        ],
      },
      {
        id: 'splitk-vs-streamk',
        name: 'Split-K vs Two-Stage Reduction vs Stream-K',
        shortGoal: 'Compare single-kernel atomic Split-K against workspace reduction and Stream-K load balancing.',
        diagnosticProbe: {
          id: 'tsk-sv-diag',
          kind: 'diagnostic',
          question:
            'Compare single-kernel atomic Split-K (zero-initialized `C` + `tl.atomic_add`) against two-stage workspace Split-K (write `[SPLIT_K, M, N]` then sum): when does each win?',
          expectedConcepts: ['atomic', 'workspace', 'memset', 'epilogue', 'deterministic', 'overhead'],
          contradictionProbe:
            'For `M=16, N=4096, SPLIT_K=8`, how big is the `[8, 16, 4096]` FP32 workspace buffer (`2 MB`) compared to the `128 MB` weight matrix `B`?',
          devilsAdvocateFollowup:
            'Which method wins if `M=16, N=4096` needs a fused `bias + SiLU` epilogue in BF16 without launching a 3rd kernel?',
          directExplanation:
            'Atomic Split-K uses one kernel (plus a fast memset) and minimal extra memory, shining for tiny `C` when determinism and nonlinear epilogues aren’t needed. Two-stage workspace Split-K writes a tiny `[SPLIT_K, M, N]` partial buffer, fuses reduction + bias/activation + BF16 cast in Stage 2, and guarantees 100% deterministic output.',
          retestQuestion:
            'What extra synchronization trick lets Triton’s **Stream-K** keep both single-kernel launch AND zero-free epilogues without atomics on `C`?',
        },
        drills: [
          {
            id: 'tsk-sv-d1',
            kind: 'explain_why',
            question:
              'Why is **grouped/swizzled M-N tile ordering** usually skipped in skinny Split-K (`M=16, N=4096`) compared to square GEMMs?',
            expectedConcepts: ['1 row', 'm=16', 'no reuse', 'l2', 'b read once', 'overhead'],
            contradictionProbe:
              'When `M = 16` and `BLOCK_M = 16`, how many distinct `M`-tile indices exist?',
            devilsAdvocateFollowup:
              'Conversely, if `M = 256` and `N = 2048` with `SPLIT_K = 4`, could grouping tiles along `M` still boost L2 reuse of `B`?',
            directExplanation:
              'When `BLOCK_M >= M`, there is only ONE `M`-tile row—every `B` column tile is used once per split, so 2D L2 swizzling adds index math without creating any new reuse. Once `M` spans multiple tiles, grouping helps reuse `B` slices across `M` tiles inside L2.',
            retestQuestion:
              'What tile shape (`BLOCK_M × BLOCK_N`) wastes the least Tensor Core compute on `M = 16, N = 4096, K = 16384`?',
          },
          {
            id: 'tsk-sv-d2',
            kind: 'apply',
            question:
              'How do you adapt `split_k_matmul_kernel` to handle a **batched** decode matmul `[B, M, K] @ [B, K, N]` without extra kernels?',
            expectedConcepts: ['pid_b', 'batch', 'stride', 'grid', 'merge', 'offset'],
            contradictionProbe:
              'Triton supports at most 3 grid dimensions `(x, y, z)`—if `z` is already `SPLIT_K`, where do you encode the batch index `pid_b`?',
            devilsAdvocateFollowup:
              'Wait—if batch size `B = 16` and `M = 16, N = 4096`, do you even need `SPLIT_K > 1` anymore?',
            directExplanation:
              'Flatten two axes—for example `grid = (cdiv(M, BM) * cdiv(N, BN), B, SPLIT_K)`—recovering `(pid_m, pid_n)` via `//` and `%` and indexing `a_ptr`, `b_ptr`, `c_ptr` by `pid_b * stride_b`. When `B * G_2D` already exceeds SM count, drop `SPLIT_K` back to `1` to eliminate atomic overhead.',
            retestQuestion:
              'Which rule of thumb decides whether to keep `SPLIT_K = 1` for a batched GEMM?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'tsk-final-1',
        kind: 'final_integrative',
        question:
          'A student implements `split_k_matmul_kernel` with `k_per_split = tl.cdiv(K, SPLIT_K)`, `a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)`, and `torch.empty` for `C`—diagnose both silent correctness bugs and explain why `K = 16384, SPLIT_K = 8, BLOCK_K = 64` accidentally passed?',
        expectedConcepts: ['double-count', 'aligned', 'block_k', 'torch.empty', 'zero', 'atomic_add'],
        contradictionProbe:
          'Why did `K = 16384, SPLIT_K = 8, BLOCK_K = 64` land cleanly on `k_per_split = 2048` (an exact multiple of 64) and hide the unaligned overlap bug?',
        devilsAdvocateFollowup:
          'Construct the smallest `(K, SPLIT_K, BLOCK_K)` test triple that triggers double-counting immediately?',
        directExplanation:
          'Bug 1: Unaligned `k_per_split` lets `range(k_start, k_end, BLOCK_K)` step past `k_end` while `offs_k < K` fails to stop it, **double-counting** elements overlapping the next split (hidden whenever `K / SPLIT_K` divides evenly by `BLOCK_K`, e.g. `2048 % 64 == 0`, caught instantly by `K=100, SPLIT_K=4, BLOCK_K=32`). Bug 2: `torch.empty` leaves uninitialized garbage in `C` that `tl.atomic_add` accumulates onto instead of starting from `0.0`.',
        retestQuestion:
          'How do you fix Bug 1 even if you are forbidden from aligning `k_per_split` to `BLOCK_K`?',
      },
      {
        id: 'tsk-final-2',
        kind: 'final_integrative',
        question:
          'Given `M=16, N=4096, K=16384` in BF16 on an H100 (132 SMs, 3.35 TB/s HBM) and a required fused `bias + GeLU` epilogue, recommend the complete `SPLIT_K` configuration, workspace precision, and Stage 2 launch—justifying memory traffic and wave count?',
        expectedConcepts: ['split_k', 'wave', 'fp32', 'workspace', 'epilogue', 'determinism', 'bandwidth'],
        contradictionProbe:
          'Check `32 * SPLIT_K` against multiples of 132 SMs: which value between 4 and 8 hits nearly 1 or 2 full waves?',
        devilsAdvocateFollowup:
          'Show why the `~134 MB` weight matrix `B` dominates total runtime compared to the tiny `2 MB` FP32 partial buffer?',
        directExplanation:
          'Use `BLOCK_M=16, BLOCK_N=128` (32 output tiles) and `SPLIT_K = 4` (128 blocks, ~1 full wave) or `SPLIT_K = 8` (256 blocks, ~2 waves) with **two-stage workspace reduction**: Stage 1 streams `B` once (`134 MB`) and writes FP32 partials `[SPLIT_K, 16, 4096]` (`1–2 MB`). Stage 2 sums across `SPLIT_K` in FP32, applies `bias + GeLU` once, and casts to BF16—delivering deterministic outputs, zero atomic contention, and a valid nonlinear epilogue at `<2%` extra HBM cost.',
        retestQuestion:
          'Compute the ideal minimum runtime in microseconds for reading `134 MB` of BF16 weights at 3.35 TB/s HBM bandwidth?',
      },
    ],
  },

  // ===========================================================================
  // 5. triton-grouped-matmul-moe (4 subskills x 3 + 2 final = 14 probes)
  // ===========================================================================
  'triton-grouped-matmul-moe': {
    problemId: 'triton-grouped-matmul-moe',
    topicTitle: 'Persistent Grouped GEMM Kernel for Mixture-of-Experts (MoE)',
    coreMentalModel:
      'A single persistent Triton grid of `NUM_SM` workers walks a metadata table of `(A_g, B_g, C_g)` base pointers and heterogeneous `(M_g, N_g, K_g)` shapes, claiming global tiles continuously across all `E` experts to eliminate `E` serial launch gaps and tail waves.',
    subskills: [
      {
        id: 'moe-persistent-grid',
        name: 'Persistent Scheduling & Global-to-Local Tile Map',
        shortGoal: 'Map a flat persistent `tile_idx += NUM_SM` stream across variable-sized expert tile counts.',
        diagnosticProbe: {
          id: 'tmoe-pg-diag',
          kind: 'diagnostic',
          question:
            'Why does `grouped_matmul_moe_kernel` launch a fixed grid `(NUM_SM,)` with a `while` loop (`tile_idx += NUM_SM`) instead of launching `E` separate Triton kernels?',
          expectedConcepts: ['launch overhead', 'tail wave', 'persistent', 'single kernel', 'idle', 'sm'],
          contradictionProbe:
            'In a 64-expert MoE layer where each expert only owns 3–8 output tiles, how many SMs sit idle on each of the 64 separate launches?',
          devilsAdvocateFollowup:
            'Wait—what happens if an expert has `M_g = 0` tokens routed to it during one batch; does the persistent `while` loop hang or skip cleanly?',
          directExplanation:
            'Launching 64 tiny GEMMs incurs massive CPU dispatch latency, kernel teardown overhead, and 64 independent tail waves wasting most of the GPU. One persistent grid keeps all `NUM_SM` SMs busy pulling tiles continuously across expert boundaries; empty experts (`gm == 0`) yield `num_tiles == 0`, so the `while` loop skips them instantaneously.',
          retestQuestion:
            'Suppose `expert 0` has `6` tiles, `expert 1` has `10` tiles, and `expert 2` has `4` tiles (`num_n_tiles = 2` for expert 1): which expert and `(tile_m, tile_n)` does `tile_idx = 11` execute?',
        },
        drills: [
          {
            id: 'tmoe-pg-d1',
            kind: 'predict',
            question:
              'Given `last_problem_end = 100`, `num_m_tiles = 3`, `num_n_tiles = 4`, and `tile_idx = 109`, compute `local_tile`, `tile_m`, and `tile_n`?',
            expectedConcepts: ['local_tile = 9', 'tile_m = 2', 'tile_n = 1', 'modulo', 'division'],
            contradictionProbe:
              'Compute `9 // num_n_tiles` and `9 % num_n_tiles` with `num_n_tiles = 4`?',
            devilsAdvocateFollowup:
              'What happens if a developer accidentally divides and mods by `num_m_tiles` (`3`) instead of `num_n_tiles` (`4`)?',
            directExplanation:
              '`local_tile = 109 - 100 = 9`; `tile_m = 9 // 4 = 2` and `tile_n = 9 % 4 = 1`. Dividing/modding by `num_m_tiles` produces out-of-range coordinates or skips/duplicates output tiles for every non-square expert!',
            retestQuestion:
              'If `NUM_SM = 4` and `expert 0` has `10` tiles (`0..9`), trace the exact sequence of `tile_idx` values executed by worker `pid = 1` inside `expert 0`?',
          },
          {
            id: 'tmoe-pg-d2',
            kind: 'find_flaw',
            question:
              'A developer writes `if tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:` instead of `while`. When does the kernel silently drop output tiles?',
            expectedConcepts: ['missing tiles', 'more than num_sm', 'while', 'drop', 'incomplete', 'loop'],
            contradictionProbe:
              'Suppose `NUM_SM = 132` and a single hot expert has `num_tiles = 300`—how many tiles does an `if` execute per worker?',
            devilsAdvocateFollowup:
              'Even when total tiles `< NUM_SM` in a tiny unit test, why does the `if` bug pass unit tests silently?',
            directExplanation:
              'An `if` claims at most ONE tile per expert per SM. Whenever any single expert has more than `NUM_SM` tiles, tiles `last_problem_end + NUM_SM .. end` are silently dropped (leaving garbage in `C_g`). A `while` loop lets each SM execute as many tiles as needed from the same expert!',
            retestQuestion:
              'After the `while` loop exits for group `g`, what must happen to `last_problem_end` before group `g + 1` starts?',
          },
        ],
      },
      {
        id: 'moe-metadata-pointers',
        name: 'Metadata Arrays & Pointer-of-Pointers Casting',
        shortGoal: 'Safely decode heterogeneous `(A, B, C)` `int64` base addresses, shapes, and leading dimensions on device.',
        diagnosticProbe: {
          id: 'tmoe-mp-diag',
          kind: 'diagnostic',
          question:
            'Why does `grouped_matmul_moe_kernel` load raw addresses from `group_a_ptrs` and cast them with `.to(tl.pointer_type(tl.float16))` instead of accepting `E` separate tensor arguments?',
          expectedConcepts: ['dynamic', 'signature', 'pointer_type', 'int64', 'variable e', 'metadata'],
          contradictionProbe:
            'Could a single compiled `@triton.jit` kernel accept a Python list of `E = 64` or `E = 256` separate tensor pointers cleanly without recompiling for every `E`?',
          devilsAdvocateFollowup:
            'What catastrophic bug happens if the host passes `int32` instead of `int64` inside `group_a_ptrs` on a GPU with >4 GB VRAM?',
          directExplanation:
            'Device pointer tables decouple the kernel signature from the number of experts `E`, allowing one compiled binary to dispatch 8 or 256 heterogeneous experts without host recompilation or unrolled argument limits. Always store pointers as 64-bit `int64`—32-bit addresses truncate virtual pointers above 4 GB!',
          retestQuestion:
            'How do you construct `group_a_ptrs` on the host in PyTorch from a list of CUDA tensors `[a0, a1, ...]`?',
        },
        drills: [
          {
            id: 'tmoe-mp-d1',
            kind: 'explain_why',
            question:
              'Why must `group_lds` store `[lda, ldb, ldc]` independently per expert rather than assuming `lda == gk` and `ldb == gn`?',
            expectedConcepts: ['stride', 'padding', 'aligned', 'view', 'non-contiguous', 'submatrix'],
            contradictionProbe:
              'Suppose expert matrices are padded to 16-byte/128-byte aligned leading dimensions or sliced out of a packed buffer—does `K_g` still equal the row stride?',
            devilsAdvocateFollowup:
              'In `a_ptrs = a_ptr + offs_m[:, None] * lda + offs_k[None, :]`, what memory layout (`row-major` vs `col-major`) is assumed for `A`?',
            directExplanation:
              'Packed buffers, alignment padding, or sliced views frequently have `stride_row > logical_cols`. Passing explicit per-expert `[lda, ldb, ldc]` handles arbitrary padding and slices cleanly while keeping row-major unit stride along the inner `offs_k` / `offs_n` axis.',
            retestQuestion:
              'What single change to `b_ptrs` supports column-major weight matrices `B_g` (e.g., `nn.Linear` weights stored as `[N_g, K_g]`)?',
          },
          {
            id: 'tmoe-mp-d2',
            kind: 'apply',
            question:
              'Notice our reference kernel reloads `a_ptr`, `b_ptr`, `c_ptr`, and `lda/ldb/ldc` inside the `while` loop—what cheap optimization hoists them out without changing correctness?',
            expectedConcepts: ['hoist', 'outside while', 'guard', 'register', 'redundant load', 'cache'],
            contradictionProbe:
              'For a given expert `g`, do `a_ptr`, `lda`, or `num_n_tiles` ever change between two tiles executed by the same SM inside the `while` loop?',
            devilsAdvocateFollowup:
              'Even better: if an expert has `0` matching tiles on this SM, should we check `if tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:` before loading its pointers?',
            directExplanation:
              'Pointer and stride metadata are loop-invariant for expert `g`! Loading them once on entry (after confirming this SM owns at least one tile of group `g`) avoids re-issuing identical global loads on every claimed tile.',
            retestQuestion:
              'What metadata scan bottleneck appears when `E = 256` experts and `NUM_SM = 132` workers all read `group_sizes` linearly on every kernel call?',
          },
        ],
      },
      {
        id: 'moe-heterogeneous-masking',
        name: 'Heterogeneous Expert Shapes & Precision',
        shortGoal: 'Mask variable `(M_g, N_g, K_g)` boundaries accurately and maintain FP32 Tensor Core accumulation.',
        diagnosticProbe: {
          id: 'tmoe-hm-diag',
          kind: 'diagnostic',
          question:
            'In `grouped_matmul_moe_kernel`, why can `gm`, `gn`, and `gk` all require simultaneous boundary masks even if every expert weight matrix `B_g` has fixed `(N, K)`?',
          expectedConcepts: ['dynamic', 'routed tokens', 'm_g', 'partial tile', 'other=0.0', 'corrupt'],
          contradictionProbe:
            'Token routing sends an arbitrary integer count `M_g` (like `7`, `19`, or `131`) to each expert—is `M_g` guaranteed to be divisible by `BLOCK_M = 64`?',
          devilsAdvocateFollowup:
            'If `tl.load` masks `a` and `b` with `other=0.0`, why is `c_mask = (offs_m[:, None] < gm) & (offs_n[None, :] < gn)` STILL mandatory on `tl.store`?',
          directExplanation:
            'Dynamic MoE token routing produces uneven `M_g` counts rarely divisible by `BLOCK_M`, and general grouped GEMMs also allow arbitrary `N_g, K_g`. Masking loads injects safe zeros into partial MMA tiles, while `c_mask` prevents writing out-of-bounds rows/columns into the next expert’s contiguous `C` buffer!',
          retestQuestion:
            'What happens to `expert g+1`’s outputs if `expert g` omits `offs_m[:, None] < gm` on `c_mask` inside a packed activation tensor?',
        },
        drills: [
          {
            id: 'tmoe-hm-d1',
            kind: 'explain_why',
            question:
              'Why do we accumulate `acc = tl.dot(a, b, acc)` in `tl.float32` and cast `acc.to(tl.float16)` only once during `tl.store`?',
            expectedConcepts: ['precision', 'overflow', 'fp16', 'underflow', 'tensor core', 'epilogue'],
            contradictionProbe:
              'What happens during a deep `K = 8192` dot product if partial sums accumulate in FP16 (max `65504`, 10 mantissa bits)?',
            devilsAdvocateFollowup:
              'On modern Tensor Cores (Ampere/Hopper), does accumulating FP16×FP16 into FP32 cost extra HBM bandwidth compared to FP16 accumulation?',
            directExplanation:
              'Long FP16 accumulations lose small terms and overflow easily (`>65504`). Hardware Tensor Cores natively support FP16 inputs -> FP32 accumulation at peak throughput and zero extra HBM cost; casting once at the epilogue keeps final stores compact.',
            retestQuestion:
              'Why is it safe for `acc` to reset to `tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)` inside the `while` loop rather than before `for g`?',
          },
          {
            id: 'tmoe-hm-d2',
            kind: 'find_flaw',
            question:
              'A student allocates `acc = tl.zeros(...)` ONCE before the `while` loop instead of inside it. What happens when SM 0 processes two tiles back-to-back?',
            expectedConcepts: ['stale', 'bleed', 'accumulate', 'wrong', 'tile 2', 'reset'],
            contradictionProbe:
              'On tile 2, does `tl.dot(a, b, acc)` overwrite `acc` or add onto tile 1’s finished output?',
            devilsAdvocateFollowup:
              'Why would this catastrophic bug stay completely invisible on a tiny test where total tiles `<= NUM_SM`?',
            directExplanation:
              '`tl.dot(a, b, acc)` accumulates into `acc`, so moving `tl.zeros` outside the `while` loop adds tile 1’s finished output straight into tile 2—completely corrupting every tile beyond the first wave! Tiny tests with `<= NUM_SM` tiles never execute a second loop iteration, hiding the bug.',
            retestQuestion:
              'What minimal grid test (`total_tiles = NUM_SM + 1`) catches persistent accumulator reset bugs immediately?',
          },
        ],
      },
      {
        id: 'moe-load-imbalance',
        name: 'Zipfian Routing Imbalance & Hopper Scaling',
        shortGoal: 'Analyze real MoE skew, TMA descriptors, and token-permutation layouts.',
        diagnosticProbe: {
          id: 'tmoe-li-diag',
          kind: 'diagnostic',
          question:
            'Suppose Zipfian routing sends 70% of all tokens to Expert 0 and 1–2 tokens to Experts 1..63—how does our persistent kernel still handle it, and what bottleneck remains?',
          expectedConcepts: ['hot expert', 'load imbalance', 'tail', 'padding', 'waste', 'compute'],
          contradictionProbe:
            'If Expert 1 receives just `M_1 = 2` tokens and `BLOCK_M = 64`, what fraction of Tensor Core M-dimension lanes perform useful work?',
          devilsAdvocateFollowup:
            'Wait—if Expert 0 has 1000 tiles while others have 2 tiles, how does the persistent loop distribute Expert 0’s 1000 tiles across all SMs?',
          directExplanation:
            'Persistent scheduling naturally spreads Expert 0’s 1000 tiles evenly across ALL `NUM_SM` workers (so no single SM gets stuck with Expert 0 alone!). However, tiny experts (`M_g = 2`) still suffer severe `BLOCK_M = 64` tile under-utilization (~3% efficiency), which is why production MoE frameworks combine auxiliary load-balancing loss with adaptive smaller `BLOCK_M` or capacity-factor routing.',
          retestQuestion:
            'Why do real MoE systems (DeepSeek, Mixtral) also sort/permute routed tokens contiguously by expert ID before calling grouped GEMM?',
        },
        drills: [
          {
            id: 'tmoe-li-d1',
            kind: 'explain_why',
            question:
              'How does switching from manual masked pointer math to Hopper TMA descriptors (`tl.make_block_ptr` / tensor descriptors) boost persistent grouped GEMM throughput?',
            expectedConcepts: ['tma', 'async', 'hardware', 'bounds check', 'register', 'prefetch'],
            contradictionProbe:
              'In our manual kernel, how many integer registers and ALU instructions compute `a_ptrs`, `b_ptrs`, `a_mask`, and `b_mask` inside the inner K-loop?',
            devilsAdvocateFollowup:
              'Why is issuing an out-of-bounds TMA load safe on Hopper without manual predicate masks inside the K-loop?',
            directExplanation:
              'Hopper’s Tensor Memory Accelerator offloads 2D address arithmetic, hardware zero-fill boundary checking, and asynchronous global-to-shared copies out of SM warps—freeing registers for deeper double/triple buffering and pushing Tensor Core utilization well past 750+ TFLOPS.',
            retestQuestion:
              'What happens when you also **software-pipeline** (`num_stages=3` or `4`) inside `for k in range(0, gk, BLOCK_K)`?',
          },
          {
            id: 'tmoe-li-d2',
            kind: 'apply',
            question:
              'In our `grouped_matmul_moe_kernel`, `tile_idx` advances across groups linearly, so all experts use row-major `(tile_m, tile_n)` order—how can you add **L2-cache swizzling** inside each expert?',
            expectedConcepts: ['group_size_m', 'swizzle', 'l2', 'reuse', 'local_tile', 'num_pid_in_group'],
            contradictionProbe:
              'When `tile_m` varies rapidly across consecutive SMs while `tile_n` stays grouped, which matrix (`A_g` or `B_g`) gets reused across L2?',
            devilsAdvocateFollowup:
              'For very skinny experts (`M_g <= BLOCK_M`), does L2 swizzling help or simply add extra division math?',
            directExplanation:
              'Compute `group_id = local_tile // (GROUP_M * num_n_tiles)` inside the `while` loop to remap `(tile_m, tile_n)` into rectangular L2-friendly super-tiles—boosting reuse of both `A_g` and `B_g` weights inside L2 for large experts (`M_g >> BLOCK_M`). Skip it for skinny experts where only 1 `M` tile exists.',
            retestQuestion:
              'If all `E` experts share the same fixed `N` and `K` while only `M_g` varies, what extra simplification removes `group_a_ptrs`, `group_b_ptrs`, and `group_c_ptrs`?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'tmoe-final-1',
        kind: 'final_integrative',
        question:
          'You test `grouped_matmul_moe_kernel` with `E = 4` experts having shapes `M = [16, 0, 200, 35]`, `N = [128, 128, 128, 128]`, `K = [64, 64, 64, 64]` on `NUM_SM = 4` with `BLOCK_M = 64, BLOCK_N = 64`—trace `last_problem_end` and `num_tiles` per expert, AND catch what happens if `while` was mistakenly `if` or `acc` wasn’t reset inside `while`?',
        expectedConcepts: ['0', '2', '8', '2', 'last_problem_end', 'reset acc', 'while'],
        contradictionProbe:
          'Compute `num_m_tiles = cdiv(M_g, 64)` and `num_n_tiles = cdiv(128, 64) = 2` for each of the 4 experts `[16, 0, 200, 35]`?',
        devilsAdvocateFollowup:
          'Total tiles across all 4 experts is `2 + 0 + 8 + 2 = 12` on `NUM_SM = 4`—how many tiles does each worker execute, and how many fail if `if` or outer `acc` is used?',
        directExplanation:
          'Tile counts: Expert 0 -> `1*2 = 2` (`[0, 2)`), Expert 1 -> `0*2 = 0` (`[2, 2)`, skipped immediately!), Expert 2 -> `4*2 = 8` (`[2, 10)`), Expert 3 -> `1*2 = 2` (`[10, 12)`). With `NUM_SM = 4`, each worker handles 3 tiles total (2 inside Expert 2 alone!). An `if` silently drops half of Expert 2’s tiles; keeping `acc = tl.zeros(...)` outside `while` corrupts every worker’s 2nd and 3rd tiles by summing previous tile results into them.',
        retestQuestion:
          'Which worker (`pid = 0..3`) executes `Expert 3`’s two tiles `[10, 12)`?',
      },
      {
        id: 'tmoe-final-2',
        kind: 'final_integrative',
        question:
          'Compare launching `E = 64` separate `split_k_matmul_kernel` calls versus one persistent `grouped_matmul_moe_kernel` for a Mixtral/DeepSeek MoE layer: explain the latency, tail-wave, pointer-table, and load-balancing trade-offs?',
        expectedConcepts: ['launch latency', 'tail wave', 'persistent', 'metadata', 'imbalance', 'contiguous'],
        contradictionProbe:
          'If each of 64 experts wastes an average of half an SM wave on launch/teardown, how many full SM-waves of compute disappear compared to a single grouped launch?',
        devilsAdvocateFollowup:
          'What one scenario (e.g., `E = 2`, tiny `M_g`, giant `K_g = 32768`) could actually favor Split-K over standard grouped GEMM?',
        directExplanation:
          '64 separate launches pay `64×` host dispatch latency plus 64 independent tail waves wasting massive SM capacity. Persistent grouped GEMM amortizes everything into one kernel launch and at most one tail wave globally, handling variable `(M_g, N_g, K_g)` via `int64` pointer tables and dynamic masking. The rare exception is very few experts (`E = 1–2`) with skinny `M` and huge `K`, where total `M×N` tiles `< NUM_SM` and Split-K is still needed to fill the GPU.',
        retestQuestion:
          'How could you combine BOTH techniques—Split-K AND grouped GEMM—for a decode MoE batch where `E = 8`, `M_g = 1`, and `K = 16384`?',
      },
    ],
  },
};
