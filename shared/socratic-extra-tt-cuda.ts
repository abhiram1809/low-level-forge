import type { SocraticProblemBlueprint } from './types.ts';

export const EXTRA_TT_CUDA_SOCRATIC: Record<string, SocraticProblemBlueprint> = {
  // ===========================================================================
  // 1. cuda-fused-bias-gelu-residual
  // ===========================================================================
  'cuda-fused-bias-gelu-residual': {
    problemId: 'cuda-fused-bias-gelu-residual',
    topicTitle: 'Fused Bias + Fast Tanh-GELU + Residual Add Kernel',
    coreMentalModel:
      'Because bias add, GELU, and residual add are purely pointwise operations with high HBM-to-FLOP ratios, fusing them into one coalesced 2D kernel keeps intermediates strictly in registers and halves global memory traffic.',
    subskills: [
      {
        id: 'memory-fusion',
        name: 'HBM Traffic & Arithmetic Intensity',
        shortGoal: 'Quantify why fusing pointwise epilogue stages eliminates redundant HBM round-trips.',
        diagnosticProbe: {
          id: 'fbgr-mf-diag',
          kind: 'diagnostic',
          question:
            'If bias add, GELU, and residual add run as three separate kernels on an `[M, N]` FP32 tensor, how many `[M, N]` HBM transfers occur compared to one fused kernel?',
          expectedConcepts: ['6', '3', '2x', 'hbm', 'bandwidth', 'intermediate'],
          contradictionProbe:
            'Trace every kernel individually: how many reads and writes of size `M * N` does each of the three unfused kernels issue to HBM?',
          devilsAdvocateFollowup:
            'Wait—if the tensor is tiny enough to fit completely inside the GPU L2 cache, does kernel fusion still help performance?',
          directExplanation:
            'Unfused, bias add (1R+1W), GELU (1R+1W), and residual add (2R+1W—actually 7 transfers total including residual, or 6 ignoring residual read) write and re-read intermediates in HBM. Fusing reads `x` and `residual` and writes `out` once (3 transfers), cutting HBM traffic by more than half while eliminating two kernel launches.',
          retestQuestion:
            'How many bytes per output element does the fused FP32 kernel move from HBM (ignoring the tiny `bias[N]` vector)?',
        },
        drills: [
          {
            id: 'fbgr-mf-d1',
            kind: 'explain_why',
            question:
              'Why is a fused bias+GELU+residual kernel still almost certainly memory-bandwidth bound on an H100 despite computing `tanhf` and a cubic polynomial?',
            expectedConcepts: ['arithmetic intensity', 'ridge point', 'sfu', 'bandwidth', 'flops', 'bytes'],
            contradictionProbe:
              'Compare roughly ~10–15 FLOPs per element against H100 peak FLOPs/byte (over 200 FLOPs/byte for FP32/FP16)—which ceiling hits first?',
            devilsAdvocateFollowup:
              'Could `tanhf` latency ever turn the kernel compute-bound if it compiled to a long software sequence instead of an SFU instruction?',
            directExplanation:
              'Moving 12 bytes per FP32 element (read `x`, read `residual`, write `out`) with ~12 FLOPs gives an arithmetic intensity near 1 FLOP/byte, far below modern GPU ridge points. Unless `tanhf` expands into slow multi-branch emulation, HBM bandwidth dominates runtime.',
            retestQuestion:
              'What happens to the arithmetic intensity of this epilogue if tensors are stored in BF16 (2 bytes) instead of FP32 (4 bytes)?',
          },
          {
            id: 'fbgr-mf-d2',
            kind: 'apply',
            question:
              'Why can `bias[col]` safely be read directly from global memory without staging it in `__shared__` memory first?',
            expectedConcepts: ['l1', 'l2', 'cache', 'broadcast', 'coalesced', 'reuse'],
            contradictionProbe:
              'When 32 consecutive threads in a warp load `bias[col..col+31]` for row 0, where does the hardware cache line sit when row 1 accesses those same columns?',
            devilsAdvocateFollowup:
              'When `cols` is huge (say 65,536 floats = 256 KB), is `bias` still hot in L1 on each SM, or does it rely on L2?',
            directExplanation:
              'Adjacent threads access contiguous `bias[col]` entries (coalesced single cache-line fetch), and every row shares the same columns so L1/L2 caches automatically serve repeated reads with negligible overhead and no `__syncthreads()` cost.',
            retestQuestion:
              'What qualifier can you add to `const float* bias` (alongside `__restrict__`) to encourage read-only cache routing?',
          },
        ],
      },
      {
        id: 'coalescing-indexing',
        name: '2D Coalesced Mapping & Bounds Safety',
        shortGoal: 'Map `threadIdx.x` to columns for coalesced access and guard partial tail tiles cleanly.',
        diagnosticProbe: {
          id: 'fbgr-ci-diag',
          kind: 'diagnostic',
          question:
            'Why do we map `threadIdx.x` to `col` and `threadIdx.y` to `row` instead of mapping `threadIdx.x` to `row` on a row-major `[rows, cols]` matrix?',
          expectedConcepts: ['coalesced', 'stride', 'cache line', 'warp', 'row-major', 'contiguous'],
          contradictionProbe:
            'If lane 0 and lane 1 of a warp have the same `col` and consecutive `row` values, how many floats apart are their addresses in memory?',
          devilsAdvocateFollowup:
            'What if the matrix were column-major instead of row-major—which index should `threadIdx.x` drive then?',
          directExplanation:
            'In row-major layout, `idx = row * cols + col` varies by stride 1 along `col` and stride `cols` along `row`. Mapping `threadIdx.x` to `col` makes consecutive warp lanes hit consecutive addresses inside the same 128-byte cache line for full memory coalescing.',
          retestQuestion:
            'If `cols = 1024`, how many separate 128-byte cache-line transactions does a single warp trigger when `threadIdx.x` maps to `row` instead of `col`?',
        },
        drills: [
          {
            id: 'fbgr-ci-d1',
            kind: 'find_flaw',
            question:
              'What bug occurs if you flatten the index with `int idx = blockIdx.x * blockDim.x + threadIdx.x; int col = idx % cols;` instead of a 2D grid?',
            expectedConcepts: ['modulo', 'division', 'slow', 'latency', 'register', 'grid'],
            contradictionProbe:
              'On a GPU SM, how does the cost of a 32-bit integer modulo (`% cols`) compare to a single `blockIdx.y * blockDim.y + threadIdx.y`?',
            devilsAdvocateFollowup:
              'When could a 1D grid actually be preferred over a 2D grid—for instance if `cols` is a power of two or very small (like `cols = 3`)?',
            directExplanation:
              'A runtime integer modulo compiles to a slow multi-instruction sequence. A 2D grid directly gives `col` and `row` with one multiply-add and avoids wasted threads only if block dims align well; for tiny `cols`, a 1D grid avoids idle padding lanes along X.',
            retestQuestion:
              'If `cols = 7` and `blockDim.x = 32`, roughly what fraction of threads in each warp get masked off by `col < cols` in a 2D grid?',
          },
          {
            id: 'fbgr-ci-d2',
            kind: 'predict',
            question:
              'Why must the bounds check verify both `row < rows` AND `col < cols` rather than only checking `row * cols + col < rows * cols`?',
            expectedConcepts: ['wrap', 'out of bounds', 'bias', 'col >= cols', 'invalid', 'corrupt'],
            contradictionProbe:
              'Suppose `rows = 10, cols = 10`, `row = 0`, and `col = 12`: what does `idx = 0 * 10 + 12` evaluate to, and is `idx < 100` true even though `bias[12]` is out of bounds?',
            devilsAdvocateFollowup:
              'Even if `bias[12]` didn’t segfault, what value would `x[12]` (which belongs to row 1, col 2) get added to?',
            directExplanation:
              'If `col >= cols` on an earlier row, `row * cols + col` wraps into the next row and passes `idx < rows * cols`, silently corrupting another row’s output while reading out-of-bounds from `bias[col]`. Checking `row < rows && col < cols` prevents both errors.',
            retestQuestion:
              'Which exact index array would read illegally first on `(row = 0, col = cols + 1)` when `rows > 1`?',
          },
        ],
      },
      {
        id: 'gelu-approx',
        name: 'Fast Tanh-GELU Numerics',
        shortGoal: 'Understand the cubic tanh approximation, its constants, and numerical edge cases.',
        diagnosticProbe: {
          id: 'fbgr-ga-diag',
          kind: 'diagnostic',
          question:
            'Why do production Transformer kernels frequently approximate exact `erf`-based GELU with `0.5 * u * (1 + tanhf(0.7978845608f * (u + 0.044715f * u^3)))`?',
          expectedConcepts: ['erf', 'tanh', 'fast', 'sfu', 'polynomial', 'accuracy'],
          contradictionProbe:
            'Where do the two magic constants `0.7978845608f` and `0.044715f` come from mathematically?',
          devilsAdvocateFollowup:
            'If `u = 100.0f` (a huge positive outlier), what happens inside `0.044715f * u * u * u` and `tanhf(inner)`—could it produce `NaN`?',
          directExplanation:
            'The constant `0.7978845608f` is `sqrt(2/pi)`, matching the slope and curvature of the Gaussian CDF near 0 using a cheap cubic polynomial inside `tanhf` (which maps smoothly to fast hardware approximations like `tanh.approx.f32`). Exact `erff` is typically slower while tanh-GELU stays within ~1e-3.',
          retestQuestion:
            'For `u = -10.0f` and `u = +10.0f`, what values do `tanhf(inner)` and `gelu(u)` converge toward?',
        },
        drills: [
          {
            id: 'fbgr-ga-d1',
            kind: 'predict',
            question:
              'What happens in FP16 (half precision) if a large outlier like `u = 50.0f` computes `u * u * u` directly in FP16 before calling `tanh`?',
            expectedConcepts: ['overflow', 'fp16', '65504', 'inf', 'nan', 'fp32'],
            contradictionProbe:
              'How does `50^3 = 125,000` compare against the maximum finite IEEE FP16 value (`65,504`)?',
            devilsAdvocateFollowup:
              'Even if `tanh(+inf)` returns `+1.0`, what happens if the compiler fuses or multiplies `0.5 * u * ...` after an intermediate `NaN` or `Inf` in a derivative/backward pass?',
            directExplanation:
              'In FP16, `u^3` overflows to `+inf` once `|u| > ~40.3` (since `40.4^3 > 65504`). Keeping the intermediate `u` and polynomial evaluation in FP32 completely eliminates overflow while adding negligible cost in a memory-bound kernel.',
            retestQuestion:
              'At roughly what magnitude `|u|` does `0.044715f * u^3` exceed FP16 max value `65504`?',
          },
          {
            id: 'fbgr-ga-d2',
            kind: 'find_flaw',
            question:
              'A learner writes `0.5 * u * (1.0 + tanh(0.7978845608 * (u + 0.044715 * u * u * u)))` without `f` suffixes or `tanhf`—why does kernel throughput collapse?',
            expectedConcepts: ['fp64', 'double', 'promotion', 'slow', 'register', 'tanhf'],
            contradictionProbe:
              'In C++/CUDA, what is the type of a floating-point literal like `0.5` or `0.7978845608` without an `f` suffix?',
            devilsAdvocateFollowup:
              'Does the compiler always demote `double` math back to `float`, or does it emit FP64 instructions across the entire expression?',
            directExplanation:
              'Unsuffixed literals have type `double`, silently promoting the entire expression to FP64 and calling double-precision `tanh`. On consumer and inference GPUs, FP64 throughput is 1/32 to 1/64 of FP32 and consumes twice the registers, crushing occupancy and speed.',
            retestQuestion:
              'Which exact compiler flag in `nvcc` warns about accidental FP64 promotion inside kernels?',
          },
        ],
      },
      {
        id: 'vectorization-ptx',
        name: 'Vectorized Loads & Fast Epilogue Tuning',
        shortGoal: 'Reason about float4 vectorization, alignment constraints, and hardware tanh.approx.f32.',
        diagnosticProbe: {
          id: 'fbgr-vp-diag',
          kind: 'diagnostic',
          question:
            'When `cols` is a multiple of 4 and buffers are 16-byte aligned, why does processing a `float4` per thread often beat scalar `float` loads?',
          expectedConcepts: ['float4', '128-bit', 'ld.global.v4', 'instruction', 'bandwidth', 'alignment'],
          contradictionProbe:
            'Compare the number of load/store instructions issued by a warp to move 512 bytes using `float` vs `float4`?',
          devilsAdvocateFollowup:
            'What happens if a tensor slice starts at an odd element offset (`cols % 4 != 0`) and you blindly `reinterpret_cast<const float4*>`?',
          directExplanation:
            '`float4` emits single 128-bit `LDG.E.128` / `STG.E.128` instructions, cutting instruction issue overhead by 4× and saturating HBM controllers with fewer in-flight warps. Misaligned pointers trigger an illegal misaligned-address fault, so a scalar tail or alignment check is mandatory.',
          retestQuestion:
            'Why does `bias[col]` also need a 16-byte alignment check before casting to `const float4*`?',
        },
        drills: [
          {
            id: 'fbgr-vp-d1',
            kind: 'apply',
            question:
              'Why is residual addition (`residual[idx] + gelu`) safer to fuse after the nonlinearity rather than before `bias` add?',
            expectedConcepts: ['order', 'non-linear', 'pre-norm', 'gelu', 'math', 'different'],
            contradictionProbe:
              'Does `GELU(x + b + r)` equal `r + GELU(x + b)` for arbitrary inputs?',
            devilsAdvocateFollowup:
              'In a Transformer block with residual dropout or scaling, where does the residual connection connect relative to the MLP output projection?',
            directExplanation:
              'GELU is nonlinear, so changing the order produces a completely different mathematical function. The residual skip must preserve the identity path around the nonlinear MLP transformation (`r + GELU(x + b)`), allowing unimpeded gradient flow.',
            retestQuestion:
              'If you also had to fuse `out[idx] = residual[idx] + alpha * gelu(u)`, how many extra HBM bytes would that add?',
          },
          {
            id: 'fbgr-vp-d2',
            kind: 'explain_why',
            question:
              'How does `__restrict__` on `x`, `bias`, `residual`, and `out` help `nvcc` generate better code for this fused kernel?',
            expectedConcepts: ['aliasing', 'restrict', 'load', 'cache', 'reorder', 'ldg'],
            contradictionProbe:
              'Without `__restrict__`, could `out[idx] = ...` theoretically overwrite a value in `bias` or `x` that the compiler wants to cache or schedule early?',
            devilsAdvocateFollowup:
              'What happens if a caller violates the `__restrict__` contract by passing `out == x` for an in-place fused update?',
            directExplanation:
              '`__restrict__` promises the compiler that pointers do not alias, enabling read-only cache loads (`LDG.E.CONSTANT`/L1 read-only path), aggressive instruction reordering, and register reuse. In-place calls (`out == x` and `out == residual`?) remain safe only when `out[idx]` is written strictly after all reads of `x[idx]`/`residual[idx]` and never aliases `bias`.',
            retestQuestion:
              'Why is passing `out == x` safe for an elementwise read-then-write kernel, whereas passing `out == bias` breaks row 1+?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'fbgr-final-1',
        kind: 'final_integrative',
        question:
          'You benchmark your fused kernel with `cols = 4096, rows = 8192` in FP32 on an HBM3 GPU offering 3 TB/s peak bandwidth—roughly what minimum runtime floor do you predict from the roofline?',
        expectedConcepts: ['3', '4096', '8192', '4 bytes', '1.3', 'roofline', 'bandwidth'],
        contradictionProbe:
          'Compute total bytes moved: `3 * rows * cols * 4 bytes`, then divide by `3e12 bytes/s` (wait—check if your calculation includes `bias` too)?',
        devilsAdvocateFollowup:
          'If your measured runtime is 4× slower than that roofline floor, what are the top two bugs you check first (`threadIdx.x` mapping, FP64 promotion)?',
        directExplanation:
          'Total bytes ≈ `3 × 8192 × 4096 × 4 B ≈ 402.6 MB` (plus tiny 16 KB bias). At 3 TB/s, the theoretical roofline floor is `~0.134 ms` (around `0.15–0.18 ms` at ~75–85% sustained HBM efficiency). Running 4× slower usually points to uncoalesced row-major indexing or accidental FP64 `tanh` promotion.',
        retestQuestion:
          'What measured effective bandwidth (GB/s) should a well-tuned fused epilogue achieve relative to a pure `cudaMemcpyDeviceToDevice` peak?',
      },
      {
        id: 'fbgr-final-2',
        kind: 'final_integrative',
        question:
          'Suppose `x` comes from a preceding matrix multiplication (`GEMM`), so `bias + GELU + residual` is a classic epilogue—when is fusing it into the GEMM kernel itself better than running your standalone fused kernel?',
        expectedConcepts: ['epilogue', 'register', 'gemm', 'accumulator', 'hbm', 'write'],
        contradictionProbe:
          'If the GEMM writes `C` to HBM and your standalone kernel immediately reads `C` back from HBM, how many extra `[M, N]` round-trips remain?',
        devilsAdvocateFollowup:
          'Why might a standalone fused kernel still be chosen in practice over a custom fused GEMM epilogue when tuning across rapidly changing activation functions?',
        directExplanation:
          'Fusing bias+GELU+residual directly into the GEMM epilogue keeps `C` in registers and eliminates another `2× MN` HBM round-trip (read+write of `x`). However, custom GEMM epilogues are hard to maintain across architectures and split-K reductions, so standalone fused epilogues remain common when modularity or split-K outputs are required.',
        retestQuestion:
          'Why can you NOT naively apply GELU inside each partial tile of a split-K GEMM before the final K-slices are summed?',
      },
    ],
  },

  // ===========================================================================
  // 2. cuda-cosine-similarity
  // ===========================================================================
  'cuda-cosine-similarity': {
    problemId: 'cuda-cosine-similarity',
    topicTitle: 'Fused Single-Pass Warp Cosine Similarity Kernel',
    coreMentalModel:
      'One block streams each `(a[row], b[row])` pair once from HBM, accumulating `(ab, aa, bb)` simultaneously in registers, folds all three via warp shuffles plus a tiny shared-memory stage, and normalizes safely with separate `rsqrtf` calls.',
    subskills: [
      {
        id: 'single-pass-accum',
        name: 'Single-Pass Triple Accumulation',
        shortGoal: 'Fuse dot product and both squared norms into one coalesced strided loop.',
        diagnosticProbe: {
          id: 'cos-spa-diag',
          kind: 'diagnostic',
          question:
            'How does fusing `ab`, `aa`, and `bb` into a single `for (j = threadIdx.x; j < dim; j += BLOCK_SIZE)` loop affect HBM traffic compared to three separate reductions?',
          expectedConcepts: ['3x', 'single pass', 'hbm', 'bandwidth', 'register', 'reuse'],
          contradictionProbe:
            'Count how many times each element `a_row[j]` and `b_row[j]` is loaded from HBM in the unfused (dot, norm_a, norm_b) pipeline vs the fused loop?',
          devilsAdvocateFollowup:
            'Does keeping three FP32 accumulators (`ab`, `aa`, `bb`) instead of one increase register pressure enough to hurt occupancy?',
          directExplanation:
            'Fusing reads each element of `a` and `b` exactly once instead of twice per vector (dot reads `a,b`; norm_a reads `a`; norm_b reads `b` = 4 array reads vs 2 array reads, cutting HBM traffic in half). Two extra FP32 registers are negligible and yield zero occupancy loss.',
          retestQuestion:
            'If `dim = 128` and `rows = 1,000,000`, why is launching one 256-thread block per row wasteful compared to assigning one warp per row?',
        },
        drills: [
          {
            id: 'cos-spa-d1',
            kind: 'predict',
            question:
              'When `dim = 4096` and `BLOCK_SIZE = 256`, how many loop iterations does each thread execute and are warp accesses coalesced?',
            expectedConcepts: ['16', 'coalesced', 'stride', '256', 'adjacent', 'cache line'],
            contradictionProbe:
              'On iteration 0, which indices of `a_row` do lanes `0..31` of warp 0 load simultaneously?',
            devilsAdvocateFollowup:
              'What happens to coalescing if each thread instead took a contiguous chunk `a_row[tid*16 .. tid*16+15]`?',
            directExplanation:
              'Each thread runs `4096 / 256 = 16` iterations. Because consecutive lanes read `a_row[j]` with stride 1 (`j = lane + k*256`), every warp load is 100% coalesced across a single 128-byte cache line. Contiguous per-thread chunks would stride by 16 floats between lanes and shatter coalescing.',
            retestQuestion:
              'If you want contiguous per-thread chunks AND coalescing, what vector type or pattern bridges them?',
          },
          {
            id: 'cos-spa-d2',
            kind: 'apply',
            question:
              'Why is `static_cast<size_t>(row) * dim` important when computing the row pointer offset `a + offset`?',
            expectedConcepts: ['overflow', 'int32', '64-bit', 'size_t', '2^31', 'large'],
            contradictionProbe:
              'Suppose `rows = 1,000,000` and `dim = 4096`—does `row * dim` fit inside a signed 32-bit `int`?',
            devilsAdvocateFollowup:
              'If `row * dim` overflows silently into a negative 32-bit integer, what happens on the pointer arithmetic `a + offset`?',
            directExplanation:
              'Signed 32-bit `int` overflows at `2.14e9` elements (~8.5 GB of FP32). Casting `row` to `size_t` before multiplying forces 64-bit pointer offset math, preventing silent wraparound and out-of-bounds memory corruption on large embedding tables.',
            retestQuestion:
              'Why does `static_cast<size_t>(row * dim)` fail to fix the overflow even though it casts to `size_t`?',
          },
        ],
      },
      {
        id: 'warp-shuffle-tree',
        name: 'Warp Shuffle & Two-Stage Reduction',
        shortGoal: 'Reduce three accumulators with `__shfl_down_sync` and minimal shared memory.',
        diagnosticProbe: {
          id: 'cos-wst-diag',
          kind: 'diagnostic',
          question:
            'In `warp_reduce_sum`, why does `__shfl_down_sync(0xffffffff, val, offset)` require only 5 loop iterations for a 32-thread warp?',
          expectedConcepts: ['log2', '16', '8', '4', '2', '1', 'tree'],
          contradictionProbe:
            'After offsets `16`, `8`, `4`, `2`, and `1`, which lane holds the sum of all 32 original values?',
          devilsAdvocateFollowup:
            'What breaks if you call `__shfl_down_sync(0xffffffff, val, offset)` inside an `if (j < dim)` branch where only some lanes of the warp are active?',
          directExplanation:
            'Halving `offset` from 16 down to 1 forms a binary reduction tree of depth `log2(32) = 5`, accumulating the full warp sum in lane 0 directly through registers. Calling with full mask `0xffffffff` inside a divergent branch causes undefined behavior/deadlock on Volta+ because inactive lanes do not participate.',
          retestQuestion:
            'Why is it safe for `dim = 10` (less than 32) to call `warp_reduce_sum` AFTER the loop when inactive threads still hold `0.0f`?',
        },
        drills: [
          {
            id: 'cos-wst-d1',
            kind: 'find_flaw',
            question:
              'A developer writes `if (lane == 0) s_ab[warp_id] = ab;` and forgets `if (lane < NUM_WARPS)` when loading `s_ab[lane]` in warp 0—what happens?',
            expectedConcepts: ['out of bounds', 'shared memory', 'num_warps', 'garbage', 'zero'],
            contradictionProbe:
              'With `BLOCK_SIZE = 256`, `NUM_WARPS = 8`, yet warp 0 has 32 lanes (`lane = 0..31`)—what do lanes `8..31` read?',
            devilsAdvocateFollowup:
              'Even if shared memory happened to be zero-padded, why would reading past `s_ab[NUM_WARPS - 1]` risk reading into `s_aa` instead?',
            directExplanation:
              'Lanes `8..31` read out-of-bounds past `s_ab[8]`, silently ingesting elements from adjacent shared arrays (`s_aa`, `s_bb`) or garbage memory and completely corrupting the reduced dot product. Guarding with `(lane < NUM_WARPS) ? s_ab[lane] : 0.0f` feeds the additive identity `0.0f` safely.',
            retestQuestion:
              'If you instead zero-initialized an array of size 32, would `__shfl_down_sync` still need all 32 lanes in warp 0 to execute?',
          },
          {
            id: 'cos-wst-d2',
            kind: 'explain_why',
            question:
              'Why is `__syncthreads()` strictly required between writing `s_ab[warp_id]` and having warp 0 read `s_ab[lane]`, yet NOT required inside `warp_reduce_sum`?',
            expectedConcepts: ['warp', 'cross-warp', 'lockstep', 'sync', 'shared memory', 'visibility'],
            contradictionProbe:
              'Can warp 0 finish its loop and begin reading `s_ab[7]` before warp 7 has even stored its result to shared memory?',
            devilsAdvocateFollowup:
              'On Volta+ independent thread scheduling, what ensures intra-warp ordering inside `__shfl_down_sync` without calling `__syncwarp()`?',
            directExplanation:
              'Different warps execute asynchronously across SM warp schedulers, so `__syncthreads()` is mandatory to guarantee all 8 warps finished writing shared memory before warp 0 reads it. Inside a single warp, `__shfl_down_sync(0xffffffff, ...)` acts as an implicit intra-warp synchronization barrier across participating lanes.',
            retestQuestion:
              'Could you omit the second barrier inside the `if (warp_id == 0)` final combine? Why or why not?',
          },
        ],
      },
      {
        id: 'rsqrt-numerics',
        name: 'Overflow-Safe rsqrtf & Zero Vectors',
        shortGoal: 'Combine norms using separate `rsqrtf` calls and handle zero/tiny vectors without NaN or overflow.',
        diagnosticProbe: {
          id: 'cos-rn-diag',
          kind: 'diagnostic',
          question:
            'Why is computing `sum_aa * rsqrtf(sum_aa) * sum_bb * rsqrtf(sum_bb)` safer than `rsqrtf(sum_aa * sum_bb)` when inputs have huge magnitudes like `1e12`?',
          expectedConcepts: ['overflow', 'fp32', '3.4e38', 'rsqrtf', 'inf', 'nan'],
          contradictionProbe:
            'If `||a||_2 = 1e12` and `||b||_2 = 1e12`, what are `sum_aa`, `sum_bb`, and `sum_aa * sum_bb` compared to FP32 max (`3.4e38`)?',
          devilsAdvocateFollowup:
            'What happens at the opposite extreme when `||a||_2 = 1e-12` and `sum_aa * sum_bb` underflows to subnormal or `0.0f`?',
          directExplanation:
            'When `||a|| = ||b|| = 1e12`, `sum_aa = 1e24` and `sum_bb = 1e24`, so their product `sum_aa * sum_bb = 1e48` overflows FP32 to `+inf`, collapsing the cosine similarity to `0`! Taking `rsqrtf` separately keeps intermediate magnitudes bounded inside FP32 range.',
          retestQuestion:
            'What happens if `sum_aa == 0.0f` and you evaluate `sum_aa * rsqrtf(sum_aa)` without the `sum_aa > 0.0f` guard?',
        },
        drills: [
          {
            id: 'cos-rn-d1',
            kind: 'predict',
            question:
              'What IEEE-754 value does `0.0f * rsqrtf(0.0f)` produce if you forget the `sum_aa > 0.0f` guard?',
            expectedConcepts: ['nan', '0 * inf', 'indeterminate', 'guard', 'rsqrtf'],
            contradictionProbe:
              'What does `rsqrtf(0.0f)` return, and what is `0.0f * INFINITY` in IEEE-754 floating point?',
            devilsAdvocateFollowup:
              'If a batch has 1,000 normal rows and 1 zero-padded row, how does a single `NaN` output affect downstream loss or ranking?',
            directExplanation:
              '`rsqrtf(0.0f)` returns `+INFINITY`, and `0.0f * INFINITY` produces `NaN`. One zero-padded embedding row would poison downstream losses and sorting unless guarded with `(sum_aa > 0.0f && sum_bb > 0.0f) ? ... : 0.0f`.',
            retestQuestion:
              'For a zero vector `a = 0` and unit vector `b`, what does `sum_ab / (0.0f + eps)` return with the guard in place?',
          },
          {
            id: 'cos-rn-d2',
            kind: 'explain_why',
            question:
              'Why is `eps` added to `norm_prod` (`sum_ab / (norm_prod + eps)`) rather than computing `sum_ab * rsqrtf(sum_aa + eps) * rsqrtf(sum_bb + eps)` when testing against an exact formula?',
            expectedConcepts: ['definition', 'exact', 'small norm', 'eps', 'denominator', 'bias'],
            contradictionProbe:
              'Evaluate both formulas for tiny vectors where `||a|| = ||b|| = 1e-4` and `eps = 1e-6`: how strongly do they differ?',
            devilsAdvocateFollowup:
              'Why does PyTorch `F.cosine_similarity` actually use `max(||a|| * ||b||, eps)` instead of `||a|| * ||b|| + eps`?',
            directExplanation:
              'Adding `eps` inside each `sqrt(aa + eps)` scales the effective epsilon differently than adding `eps` to the norm product, especially for small norms (`1e-4`). Using `norm_prod + eps` matches the specification directly while PyTorch clamps `max(norm_prod, eps)` so normal vectors suffer zero bias.',
            retestQuestion:
              'For unit vectors `||a|| = ||b|| = 1` with `eps = 1e-8`, how large is the bias introduced by `+ eps` in the denominator?',
          },
        ],
      },
      {
        id: 'granularity-scaling',
        name: 'Block vs. Warp Granularity & Vectorization',
        shortGoal: 'Choose optimal thread-group granularity based on embedding dimension `dim`.',
        diagnosticProbe: {
          id: 'cos-gs-diag',
          kind: 'diagnostic',
          question:
            'Our kernel launches 256 threads per row—why does that underperform severely when scoring millions of short 64-D embeddings?',
          expectedConcepts: ['idle', 'occupancy', 'warp', 'overhead', 'syncthreads', 'dim'],
          contradictionProbe:
            'When `dim = 64` and `BLOCK_SIZE = 256`, how many threads in every block execute zero iterations of the main loop?',
          devilsAdvocateFollowup:
            'If you switch to 1 warp (32 threads) per row for `dim = 64`, do you still need shared memory or `__syncthreads()` at all?',
          directExplanation:
            'With 256 threads and `dim = 64`, 75% of the block (6 of 8 warps) sits completely idle while still paying block launch, shared-memory write, and `__syncthreads()` overhead. Assigning one warp per row removes shared memory and barriers entirely while keeping all 32 lanes busy.',
          retestQuestion:
            'At roughly what dimension `dim` does switching from 1 warp per row to 1 multi-warp block per row start paying off?',
        },
        drills: [
          {
            id: 'cos-gs-d1',
            kind: 'apply',
            question:
              'Why can adding `float4` loads inside the `j` loop further improve cosine similarity on `dim = 1536` or `4096` embeddings?',
            expectedConcepts: ['float4', '128-bit', 'coalesced', 'instruction', 'ilp', 'bandwidth'],
            contradictionProbe:
              'How many global memory load instructions are saved per row when loading 4 floats per instruction instead of 1?',
            devilsAdvocateFollowup:
              'What condition on `a_row`, `b_row`, and `dim` must hold before safely casting them to `const float4*`?',
            directExplanation:
              'Vectorized `float4` loads issue 128-bit transactions, cutting load instruction counts by 4× and boosting instruction-level parallelism (ILP) so fewer warps are needed to hide HBM latency. You must ensure 16-byte row alignment (`dim % 4 == 0`) or handle the scalar tail elements.',
            retestQuestion:
              'If a model uses 1024-D embeddings (`1024 * 4 = 4096` bytes per row), is every row automatically 16-byte aligned when the base pointer is aligned?',
          },
          {
            id: 'cos-gs-d2',
            kind: 'predict',
            question:
              'What happens to the final cosine similarity value if a row’s `dim` is so large that sequential accumulation loses small increments in FP32?',
            expectedConcepts: ['rounding', 'precision', 'catastrophic', 'parallel', 'tree', 'kahan'],
            contradictionProbe:
              'How does summing 1,000,000 numbers sequentially in one variable compare to summing 256 partial sums of ~3,900 numbers each and combining via a binary tree?',
            devilsAdvocateFollowup:
              'Why does parallel warp/block reduction naturally improve floating-point summation accuracy over a naive CPU `for` loop?',
            directExplanation:
              'A single running sum grows much larger than individual terms, truncating low mantissa bits. Splitting across 256 thread accumulators and folding with a binary tree (pairwise summation) bounds error growth to `O(log N)` instead of `O(N)`—much better than naive sequential accumulation.',
            retestQuestion:
              'For extreme dynamic ranges where one huge outlier dominates `aa`, why is FP64 accumulation or block scaling sometimes used?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'cos-final-1',
        kind: 'final_integrative',
        question:
          'You compare your fused cosine similarity kernel against a reference that launches `dot`, `norm(a)`, and `norm(b)` separately for `rows = 100,000, dim = 4096` FP32—predict the theoretical speedup and explain any residual gap?',
        expectedConcepts: ['2x', 'hbm', 'bandwidth', 'cache', 'launch', 'reduction'],
        contradictionProbe:
          'Count exact HBM reads of `[rows, dim]`: unfused `dot` reads `a+b`, `norm(a)` reads `a`, `norm(b)` reads `b` (4 matrix reads); fused reads `a+b` (2 matrix reads). Wait—what about writing the three intermediate `[rows]` vectors?',
        devilsAdvocateFollowup:
          'If `rows = 100,000, dim = 4096` is larger than L2 cache (3.2 GB total), can L2 save the unfused kernels from re-reading `a` and `b`?',
        directExplanation:
          'Because 3.2 GB dwarfs L2 cache, the unfused pipeline reads `a` and `b` twice from HBM (4 matrix reads = ~6.4 GB) plus 2 extra kernel launches, whereas the fused kernel reads `a` and `b` once (2 matrix reads = ~3.2 GB), yielding nearly a **2× speedup**.',
        retestQuestion:
          'What happens to the speedup if you only test `rows = 16, dim = 256` where everything stays resident inside L2?',
      },
      {
        id: 'cos-final-2',
        kind: 'final_integrative',
        question:
          'A teammate modifies your kernel to handle a tail condition by putting `if (threadIdx.x >= dim) return;` before `warp_reduce_sum`—trace the exact failure modes on `dim = 10`?',
        expectedConcepts: ['deadlock', 'syncthreads', 'shfl_down_sync', 'undefined', 'barrier', 'mask'],
        contradictionProbe:
          'With `dim = 10`, which threads execute `return;` and which ones remain to call `__shfl_down_sync(0xffffffff, ...)` and `__syncthreads()`?',
        devilsAdvocateFollowup:
          'Why might that buggy kernel accidentally pass on a single old Pascal GPU or lucky test case yet hang forever on Volta/Ampere/Hopper?',
        directExplanation:
          'Threads `10..255` exit early, violating both the full-warp mask `0xffffffff` in `__shfl_down_sync` (undefined behavior/hang on independent thread scheduling) and the block-wide `__syncthreads()` barrier (guaranteed deadlock). Every thread must stay alive with `0.0f` accumulators until after all reductions and barriers.',
        retestQuestion:
          'Which exact guard pattern lets inactive threads stay safe without exiting before barriers?',
      },
    ],
  },

  // ===========================================================================
  // 3. cuda-conv3d-tiled
  // ===========================================================================
  'cuda-conv3d-tiled': {
    problemId: 'cuda-conv3d-tiled',
    topicTitle: '3D Volumetric Convolution with Shared-Memory Halo Tiling',
    coreMentalModel:
      'Cubic volume-to-surface reuse makes 3D halo tiling dramatically stronger than 2D stencils: 512 threads cooperatively fill a 10×10×10 shared cube (including edges and corners) once, then evaluate all 27 taps from on-chip memory.',
    subskills: [
      {
        id: '3d-halo-ratio',
        name: '3D Halo Reuse & Tile Sizing',
        shortGoal: 'Compute cubic halo overhead and shared-memory footprint for 3D thread blocks.',
        diagnosticProbe: {
          id: 'c3d-hr-diag',
          kind: 'diagnostic',
          question:
            'For an `8×8×8` output tile with a 3×3×3 kernel (`R = 1`), how many floats live in the shared halo cube versus naive uncached global reads?',
          expectedConcepts: ['1000', '512', '27', '13.8', 'reuse', 'halo'],
          contradictionProbe:
            'What are `SMEM^3 = (8 + 2)^3` and `27 * 8^3` raw neighborhood reads when compared directly?',
          devilsAdvocateFollowup:
            'Why can’t we simply increase `TILE` from 8 to 16 (`16×16×16`) inside one CUDA thread block?',
          directExplanation:
            'The padded tile is `10×10×10 = 1,000` floats (4 KB), compared to `27 × 512 = 13,824` uncached reads—a ~13.8× theoretical traffic cut! A `16×16×16` block would require 4,096 threads, exceeding CUDA’s hard limit of 1,024 threads per block.',
          retestQuestion:
            'If you keep `blockDim = (8, 8, 8)` = 512 threads, how can you still compute a `16×16×16` output tile to boost reuse even further?',
        },
        drills: [
          {
            id: 'c3d-hr-d1',
            kind: 'predict',
            question:
              'Why is shared-memory halo staging a much bigger win for a 3D 3×3×3 conv than for a 2D 5-point stencil?',
            expectedConcepts: ['27', '5', 'cubic', 'reuse', 'l1', 'capacity'],
            contradictionProbe:
              'How does the amortization ratio `27 / (1000 / 512) ≈ 13.8x` in 3D compare against `5 / (324 / 256) ≈ 3.95x` in 2D?',
            devilsAdvocateFollowup:
              'Which hardware resource also thrashes faster on 3D volumes than on 2D images when relying only on L1 cache?',
            directExplanation:
              'A 3D neighborhood touches 27 voxels across 3 separate memory planes separated by stride `H * W`, easily exceeding L1 cache capacity and causing conflict misses. Staging 1,000 floats explicitly in shared memory captures ~13.8× reuse deterministically with only 4 KB.',
            retestQuestion:
              'For a `5×5×5` kernel (`R = 2`) with an `8×8×8` tile, what is `SMEM` and how many KB of FP32 shared memory does the tile consume?',
          },
          {
            id: 'c3d-hr-d2',
            kind: 'apply',
            question:
              'Why does a full 3×3×3 convolution require loading the 8 corner and 12 edge halo regions of the 10×10×10 cube, unlike a 7-point 3D cross stencil?',
            expectedConcepts: ['diagonal', 'corner', 'edge', '27', 'cross', '7-point'],
            contradictionProbe:
              'Check thread `(tx = 0, ty = 0, tz = 0)` on filter offset `(kx = 0, ky = 0, kz = 0)`: which shared-memory cell does it read?',
            devilsAdvocateFollowup:
              'Out of the 488 halo voxels in the 10×10×10 cube, how many are face cells vs edge+corner cells?',
            directExplanation:
              'A 7-point cross stencil only reads axis-aligned neighbors (`±1` along one axis at a time), skipping edges and corners. A full 3×3×3 convolution includes diagonal offsets like `(-1, -1, -1)`, so thread `(0,0,0)` reads `tile[0][0][0]`—all 6 faces (384), 12 edges (96), and 8 corners (8) are required.',
            retestQuestion:
              'Double-check the shell sum: `512 + 384 + 96 + 8`—does it equal `1000`?',
          },
        ],
      },
      {
        id: 'cooperative-loader',
        name: 'Flat Cooperative Halo Loading',
        shortGoal: 'Fill arbitrary `SMEM³` cubes cleanly using a strided 1D loop over `tid` without branch divergence.',
        diagnosticProbe: {
          id: 'c3d-cl-diag',
          kind: 'diagnostic',
          question:
            'Why is a flat strided loop `for (i = tid; i < SMEM_SIZE; i += NUM_THREADS)` cleaner and safer for loading a 10×10×10 halo cube than writing 26 separate `if` branches for faces, edges, and corners?',
          expectedConcepts: ['divergence', 'corner', 'edge', 'bug', 'uniform', 'simple'],
          contradictionProbe:
            'With 512 threads and 1,000 halo+interior voxels, how many loop iterations does each thread run?',
          devilsAdvocateFollowup:
            'What tiny trade-off does the flat modulo unpacking (`i / 100`, `i % 10`) pay compared to hardcoding bitshifts for power-of-2 sizes?',
          directExplanation:
            'Every thread executes at most 2 iterations (`1000 / 512`), eliminating 26 brittle divergent `if` branches covering faces, 12 edges, and 8 corners. It is drastically harder to miss a corner cell and keeps all warp lanes active uniformly on iteration 1.',
          retestQuestion:
            'On iteration 2 of `for (i = tid; i < 1000; i += 512)`, which `tid` range stays active and which sits idle?',
        },
        drills: [
          {
            id: 'c3d-cl-d1',
            kind: 'find_flaw',
            question:
              'A learner writes `gz = base_z + sz;` (forgetting `- R`) inside the cooperative halo loader—how does the output volume look?',
            expectedConcepts: ['shift', 'offset', '1 voxel', 'halo', 'misaligned', 'wrong'],
            contradictionProbe:
              'When `tx = 0, ty = 0, tz = 0` computes `tile[0 + 1][0 + 1][0 + 1]`, which global voxel should sit inside `tile[1][1][1]`?',
            devilsAdvocateFollowup:
              'Could a constant all-ones input volume completely hide this missing `- R` bug on interior voxels?',
            directExplanation:
              'Without `- R`, `tile[0][0][0]` loads `(base_z, base_y, base_x)` instead of `(base_z - 1, base_y - 1, base_x - 1)`, shifting the entire convolved output by `(+1, +1, +1)` voxels! Testing with a delta impulse at a known coordinate exposes the shift immediately.',
            retestQuestion:
              'With `load_zero_padded_3d`, what exact `(gz, gy, gx)` coordinate maps to `tile[0][0][0]` for block `(0, 0, 0)`?',
          },
          {
            id: 'c3d-cl-d2',
            kind: 'predict',
            question:
              'Trace the integer unpacking when `i = 347` and `SMEM = 10`—what `(sz, sy, sx)` indices are written?',
            expectedConcepts: ['3', '4', '7', 'sz', 'sy', 'sx'],
            contradictionProbe:
              'What do `347 / 100`, `(347 % 100) / 10`, and `(347 % 100) % 10` evaluate to?',
            devilsAdvocateFollowup:
              'Which coordinate (`sx`, `sy`, or `sz`) changes by 1 between adjacent threads `tid` and `tid + 1`—and why does that matter for global memory coalescing?',
            directExplanation:
              '`sz = 3`, `sy = 4`, `sx = 7`. Because `sx` varies fastest with `tid`, consecutive lanes load contiguous X voxels along `W`, preserving global memory coalescing during the halo fill (wrapping every 10 voxels).',
            retestQuestion:
              'Why is a `10`-wide X-row still slightly misaligned with 32-lane warps, and how does L1 cache cushion the extra sector requests?',
          },
        ],
      },
      {
        id: '3d-indexing-filter',
        name: 'Output Coordinates & 27-Tap Filter Loop',
        shortGoal: 'Verify exact offset cancellation between `tile[tz + kz]` and `kernel[kz, ky, kx]`.',
        diagnosticProbe: {
          id: 'c3d-if-diag',
          kind: 'diagnostic',
          question:
            'Why does reading `tile[tz + kz][ty + ky][tx + kx]` for `kz, ky, kx in [0, 2]` hit the exact 3×3×3 neighborhood centered at `(oz, oy, ox)`?',
          expectedConcepts: ['r = 1', 'cancel', 'tz + 1', 'offset', 'center', 'zero'],
          contradictionProbe:
            'Plug in the center tap `(kz = 1, ky = 1, kx = 1)`: which shared-memory cell is read, and which global voxel was loaded there?',
          devilsAdvocateFollowup:
            'If you generalized the kernel to `5×5×5` (`R = 2`), does `tile[tz + kz]` for `kz in [0, 4]` still cancel cleanly?',
          directExplanation:
            'The center voxel lives at `tile[tz + R][ty + R][tx + R]`, and the filter offset is `kz - R`. Those `+R` and `-R` cancel identically (`(tz + R) + (kz - R) = tz + kz`), matching any radius `R` as long as `kz` runs from `0` to `2 * R`!',
          retestQuestion:
            'Which tap of `kernel[27]` multiplies `tile[tz + 1][ty + 1][tx + 1]` in row-major `[kz, ky, kx]` order?',
        },
        drills: [
          {
            id: 'c3d-if-d1',
            kind: 'find_flaw',
            question:
              'What happens if a volume has dimension `W = 10` (not a multiple of `TILE = 8`) and you put `if (ox >= W || oy >= H || oz >= D) return;` BEFORE the halo load loop?',
            expectedConcepts: ['deadlock', 'syncthreads', 'missing halo', 'partial block', 'boundary'],
            contradictionProbe:
              'If block `x = 1` covers `ox = 8..15` and threads `tx >= 2` return early, what happens to the `1000`-cell cooperative loader and `__syncthreads()`?',
            devilsAdvocateFollowup:
              'Even if `__syncthreads()` didn’t deadlock, which shared-memory indices would never get loaded by the exited threads?',
            directExplanation:
              'Early returning exits threads before participating in the cooperative halo loader (leaving huge holes of uninitialized garbage in `tile`) AND before `__syncthreads()` (causing a block deadlock). Only the final convolution compute and store should be guarded by `if (ox < W && oy < H && oz < D)`.',
            retestQuestion:
              'What value does `load_zero_padded_3d` write into `tile` for those out-of-bounds global coordinates?',
          },
          {
            id: 'c3d-if-d2',
            kind: 'apply',
            question:
              'In `out[(static_cast<size_t>(oz) * H + oy) * W + ox]`, why is the spatial plane stride `H * W` and why do we cast `oz` to `size_t`?',
            expectedConcepts: ['stride', 'plane', 'overflow', 'size_t', 'row-major', '3d'],
            contradictionProbe:
              'If a medical CT volume is `1024 × 1024 × 1024` (Wait—check `2048 × 1024 × 1024`), does the linear index fit in a signed 32-bit `int`?',
            devilsAdvocateFollowup:
              'Why is putting `ox` as `threadIdx.x` (stride 1) and `oz` as `threadIdx.z` (stride `H*W`) critical for both reads and writes?',
            directExplanation:
              'In `[D, H, W]` layout, stepping `oz` skips an entire `H × W` slice, and large 3D volumes routinely exceed `2^31` elements. Casting to `size_t` prevents overflow, while mapping `threadIdx.x` to `ox` keeps output writes fully coalesced along `W`.',
            retestQuestion:
              'What happens to output coalescing if you swapped `threadIdx.x` with `threadIdx.z`?',
          },
        ],
      },
      {
        id: 'constant-bank-opt',
        name: 'Constant Memory, Register Tiling & 2.5D Streaming',
        shortGoal: 'Optimize weight broadcasts and scale beyond `TILE = 8` limits.',
        diagnosticProbe: {
          id: 'c3d-cb-diag',
          kind: 'diagnostic',
          question:
            'Why is storing the 27-float `kernel` array in `__constant__` memory especially effective for `conv3d_tiled_kernel`?',
          expectedConcepts: ['broadcast', 'constant', 'cache', 'uniform', 'warp', '27'],
          contradictionProbe:
            'Inside the inner `kz, ky, kx` loop, do all 32 lanes of a warp read the exact same index `kernel[(kz*3+ky)*3+kx]` simultaneously?',
          devilsAdvocateFollowup:
            'When would `__constant__` memory hurt instead of help—for instance, if every thread indexed a different element dynamically?',
          directExplanation:
            'Every lane executes the unrolled tap loop in lockstep and reads the exact same filter weight address at the same instant—the textbook case for the GPU constant cache’s single-cycle broadcast. Divergent indices across a warp serialize constant-cache reads, so `__constant__` only excels for uniform broadcasts.',
          retestQuestion:
            'Since the entire `kernel` is only 27 floats (108 bytes), what is another way to eliminate repeated global loads?',
        },
        drills: [
          {
            id: 'c3d-cb-d1',
            kind: 'explain_why',
            question:
              'How does 2.5D streaming (sliding a 2D XY shared tile along the Z axis in registers) reduce shared memory usage for large 3D volumes?',
            expectedConcepts: ['2d', 'z axis', 'register', 'sliding', 'halo', 'shared memory'],
            contradictionProbe:
              'At any given Z slice `oz`, how many XY planes (`z-1`, `z`, `z+1`) do you need simultaneously in memory?',
            devilsAdvocateFollowup:
              'Does 2.5D streaming also reduce redundant Z-halo global loads across consecutive output slices?',
            directExplanation:
              'By iterating `oz` inside the thread block and keeping `prev_xy`, `curr_xy`, `next_xy` planes moving in registers/shared memory, each Z-plane is fetched from global memory only once (amortizing Z-halo overhead almost to zero) while cutting shared memory from `O(T^3)` to `O(T^2)`.',
            retestQuestion:
              'How many `TILE × TILE` XY planes must stay alive in shared memory when streaming a `R = 1` 3D conv along Z?',
          },
          {
            id: 'c3d-cb-d2',
            kind: 'predict',
            question:
              'Does `tile[tz + kz][ty + ky][tx + kx]` suffer shared-memory bank conflicts when `SMEM = 10`?',
            expectedConcepts: ['bank conflict', 'stride', '32', 'warp', 'broadcast', 'even'],
            contradictionProbe:
              'Across lanes `tx = 0..7` in the same `(tz, ty)` row, are addresses contiguous (banks `0..7`), and what bank offset separates `ty = 0` from `ty = 1` (`stride = 10`)?',
            devilsAdvocateFollowup:
              'With 32 banks and row stride `10`, check `gcd(10, 32)`—does lane `(tx=0, ty=0)` share a bank with `(tx=0, ty=16)`?',
            directExplanation:
              'A warp spans 4 rows of 8 floats (`tx=0..7`, `ty=0..3`): banks are `0..7`, `10..17`, `20..27`, `30..31, 0..5`! Because `30..31, 0..5` wraps onto banks `0..5` from `ty=0`, a 2-way bank conflict occurs on columns `tx=2..7`! Padding `SMEM` X-stride to `11` or `13` avoids wrapping.',
            retestQuestion:
              'Compute the bank indices for `(ty=3, tx=2)` with stride `10` vs stride `11` modulo 32?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'c3d-final-1',
        kind: 'final_integrative',
        question:
          'You profile `conv3d_tiled_kernel` on a `128×128×128` volume and verify it matches PyTorch `F.conv3d` everywhere except along a thin 1-voxel shell on the outer faces of the volume—what two things do you check first?',
        expectedConcepts: ['zero-padding', 'boundary', 'halo', 'r', 'load_zero_padded_3d', 'out of bounds'],
        contradictionProbe:
          'What distinguishes a bug in global boundary clamping/zero-padding from a bug in the block-to-block internal halo seams?',
        devilsAdvocateFollowup:
          'If internal seams at `x = 8, 16, 24` match PyTorch exactly while `x = 0` and `x = 127` differ, could `__syncthreads()` be the culprit?',
        directExplanation:
          'Exact agreement on internal block seams proves the cooperative loader, offset math, and `__syncthreads()` are right. Errors isolated to the volume’s outer faces point directly to `load_zero_padded_3d` (e.g., `<=` vs `<`, or clamping instead of zero-padding, or inverted axis bound `H`/`W`/`D`).',
        retestQuestion:
          'What quick synthetic input test distinguishes a swapped `H`/`W` boundary check in one run?',
      },
      {
        id: 'c3d-final-2',
        kind: 'final_integrative',
        question:
          'Compute the total shared memory (bytes) and minimum number of blocks launched for a `64×128×128` volume with `TILE = 8`, `R = 1`—is this kernel limited by shared memory capacity?',
        expectedConcepts: ['4 kb', '4000', '8192', 'occupancy', 'register', 'threads'],
        contradictionProbe:
          'With `grid = (128/8, 128/8, 64/8) = (16, 16, 8)` and `smem_per_block = 1000 * 4 bytes`, how does `4 KB × 4 blocks/SM` compare against `100+ KB` SMEM per SM?',
        devilsAdvocateFollowup:
          'If shared memory only uses 16 KB out of 100+ KB per SM, which limit actually caps occupancy at 4 active blocks per SM?',
        directExplanation:
          'Grid size is `16 × 16 × 8 = 2,048` blocks, each needing only `1,000 × 4 = 4,000` bytes (4 KB) of shared memory. With 512 threads/block and a typical 2,048 threads/SM ceiling, only 4 blocks (16 KB SMEM) can reside per SM—so thread/block limit (or registers), NOT shared memory, limits occupancy.',
        retestQuestion:
          'How much would occupancy change if you accidentally declared `double tile[10][10][10]` instead of `float`?',
      },
    ],
  },

  // ===========================================================================
  // 4. cuda-fp8-blockwise-gemm
  // ===========================================================================
  'cuda-fp8-blockwise-gemm': {
    problemId: 'cuda-fp8-blockwise-gemm',
    topicTitle: 'Blockwise FP8 (E4M3) Scaled Tiled GEMM Kernel',
    coreMentalModel:
      'Blockwise FP8 GEMM keeps raw 1-byte E4M3FN tiles in shared memory (4× smaller), decodes values to FP32 in registers inside the inner loop, and applies per-tile `(s_a * s_b)` scaling once per K-tile using two-level FP32 accumulation.',
    subskills: [
      {
        id: 'e4m3-encoding',
        name: 'FP8 E4M3FN Bit Format & Decoding',
        shortGoal: 'Decode sign, bias-7 exponent, subnormals, and the NaN sentinel accurately.',
        diagnosticProbe: {
          id: 'fp8-enc-diag',
          kind: 'diagnostic',
          question:
            'In OCP FP8 E4M3FN (`1` sign, `4` exponent, `3` mantissa, bias `7`), what makes the bit pattern `exp = 15, mant = 7` special and what is the largest finite positive value?',
          expectedConcepts: ['nan', '448', '1.75', '256', 'no inf', 'bias 7'],
          contradictionProbe:
            'In standard IEEE floats, the max exponent reserves all patterns for `Inf`/`NaN`; in E4M3FN (FN = Finite Numbers), which pattern is reserved for `NaN`?',
          devilsAdvocateFollowup:
            'Compute `(1 + 6/8) * 2^(15 - 7)` for `(exp=15, mant=6)`—why did the spec sacrifice `Inf` to reach `448`?',
          directExplanation:
            'E4M3FN sacrifices `±Inf` so only `(exp=15, mant=7)` encodes `NaN`. That frees `(exp=15, mant=0..6)` for finite numbers up to `1.75 × 2^8 = 448.0`, giving crucial extra dynamic range for quantized weights and activations.',
          retestQuestion:
            'What exact decimal value does the E4M3FN byte `0x01` (sign=0, exp=0, mant=1) represent?',
        },
        drills: [
          {
            id: 'fp8-enc-d1',
            kind: 'predict',
            question:
              'Why does the subnormal branch compute `ldexpf(static_cast<float>(mant), -9)` instead of `-6` or `-7`?',
            expectedConcepts: ['subnormal', '2^-6', '1/8', 'mant', '2^-9', '0.00195'],
            contradictionProbe:
              'What exponent do you get by combining the subnormal unbiased exponent (`1 - bias = -6`) with dividing the 3-bit integer mantissa by `2^3 = 8` (`2^-3`)?',
            devilsAdvocateFollowup:
              'Does `ldexpf(0.0f, -9)` give exact `+0.0f` when `mant = 0`—and what about `0x80` (`sign = 1, exp = 0, mant = 0`)?',
            directExplanation:
              'Subnormal values equal `(mant / 8) × 2^(1 - 7) = mant × 2^-3 × 2^-6 = mant × 2^-9`. Thus `mant = 1` gives `1/512 ≈ 0.001953`, smoothly connecting `0` to the smallest normal (`1.0 × 2^-6 = 1/64 = 8/512`).',
            retestQuestion:
              'At the subnormal-normal boundary, how does the largest subnormal (`exp=0, mant=7`) compare against the smallest normal (`exp=1, mant=0`)?',
          },
          {
            id: 'fp8-enc-d2',
            kind: 'find_flaw',
            question:
              'Someone skips the subnormal `if (exp == 0u)` check and decodes `bits = 0x00` using the normal formula `ldexpf(1.0f + 0, 0 - 7)`—what breaks?',
            expectedConcepts: ['zero', 'padding', 'corrupt', '0.0078', '1/128', 'bias'],
            contradictionProbe:
              'What non-zero float does `(1.0f + 0.0f) * 2^-7` return for our zero-padded boundary tile byte `0u`?',
            devilsAdvocateFollowup:
              'If a tile pads out-of-bounds `K` elements with `0u`, how does decoding `0u` as `1/128` poison every output row of `C`?',
            directExplanation:
              'Without the `exp == 0u` branch, the zero byte `0x00` decodes to `1/128 = 0.0078125f` instead of `0.0f`! Every zero value and every out-of-bounds padded tile entry becomes non-zero garbage, corrupting the entire GEMM output.',
            retestQuestion:
              'Why is treating `0u` as exact `0.0f` critical for non-multiple-of-16 matrix shapes `(M, N, K)`?',
          },
        ],
      },
      {
        id: 'blockwise-scaling',
        name: 'Blockwise vs. Per-Tensor Scaling',
        shortGoal: 'Understand why fine-grained block scales preserve FP8 precision under outliers.',
        diagnosticProbe: {
          id: 'fp8-bs-diag',
          kind: 'diagnostic',
          question:
            'Why do frontier LLMs like DeepSeek-V3 prefer blockwise (`1×128` activation, `128×128` weight) FP8 scaling over a single per-tensor scale?',
          expectedConcepts: ['outlier', 'dynamic range', 'clipping', 'underflow', 'precision', 'local'],
          contradictionProbe:
            'Suppose one element in a tensor is `400.0` while 99.9% of elements sit near `0.1`—after dividing by a single per-tensor scale to fit `448`, where do the `0.1` values land relative to the E4M3 subnormal range?',
          devilsAdvocateFollowup:
            'What metadata memory overhead do blockwise scales add compared to storing the weights in FP8 (1 byte/element)?',
          directExplanation:
            'A single outlier stretches the per-tensor scale so small normal values collapse into subnormals or round straight to zero! Blockwise scaling isolates outliers inside their local tile so surrounding tiles keep full E4M3 exponent+mantissa resolution, while adding only `4 / (128*128)` ≈ 0.02% metadata for weight tiles.',
          retestQuestion:
            'Compute the scale-metadata overhead (bytes per element) for `1×16` activation tiles vs `1×128` activation tiles using FP32 scales?',
        },
        drills: [
          {
            id: 'fp8-bs-d1',
            kind: 'explain_why',
            question:
              'Why are `s_a[ty]` (per-row) and `s_b` (per-tile) stored separately in `__shared__` memory instead of pre-multiplying `As` and `Bs` into FP32 before entering shared memory?',
            expectedConcepts: ['4x', 'shared memory', 'footprint', 'bandwidth', 'occupancy', 'register'],
            contradictionProbe:
              'How does `sizeof(uint8_t) * 2 * TILE * TILE` compare against `sizeof(float) * 2 * TILE * TILE` for `TILE = 16` (or `TILE = 128`)?',
            devilsAdvocateFollowup:
              'Does hoisting `s_a[ty] * s_b` outside the `k = 0..TILE-1` loop change the math if every element inside the block shares those two scales?',
            directExplanation:
              'Staging raw `uint8_t` bytes cuts shared-memory footprint and HBM-to-SMEM traffic by 4×, preserving occupancy for larger tiles. Because `s_a[ty]` and `s_b` are constant across `k = 0..TILE-1`, factoring them out of the inner loop yields identical math with 16× fewer scale multiplications.',
            retestQuestion:
              'Check distributive law: when is `sum_k (s_a * a_k)(s_b * b_k)` mathematically distinct from `(s_a * s_b) * sum_k (a_k * b_k)` in floating point?',
          },
          {
            id: 'fp8-bs-d2',
            kind: 'apply',
            question:
              'In `fp8_blockwise_gemm_kernel`, why does thread `(tx == 0)` load `s_a[ty]` while only `(ty == 0 && tx == 0)` loads `s_b`?',
            expectedConcepts: ['per-row', 'per-block', 'broadcast', 'shared', 'redundant', 'tile'],
            contradictionProbe:
              'How many distinct activation scales `s_a` exist inside one `16×16` output tile versus distinct weight scales `s_b`?',
            devilsAdvocateFollowup:
              'If all 16 threads in row `ty` wrote `s_a[ty]` simultaneously, would it break correctness or just waste redundant memory stores?',
            directExplanation:
              'Activation scaling is `1 × TILE` (one scale per row `ty`, so 16 floats total across the tile), whereas weight scaling is `TILE × TILE` (one scalar `s_b` shared by the entire tile). Guarding writes avoids redundant shared-memory transactions before the barrier.',
            retestQuestion:
              'Which global index into `A_scales` would change if you switched from `1×16` activation scaling to `16×16` block activation scaling?',
          },
        ],
      },
      {
        id: 'two-level-accum',
        name: 'Two-Level FP32 Accumulation & Precision',
        shortGoal: 'Explain why accumulating `tile_acc` per K-tile before rescaling prevents precision loss.',
        diagnosticProbe: {
          id: 'fp8-tla-diag',
          kind: 'diagnostic',
          question:
            'Why do we accumulate each K-tile into a fresh `tile_acc = 0.0f` and fold `acc = fmaf(tile_acc, s_a[ty] * s_b, acc)` instead of scaling inside the inner `k` loop?',
          expectedConcepts: ['wgmma', 'precision', 'promotion', 'fma', 'scale', 'overflow'],
          contradictionProbe:
            'What happens on Hopper Tensor Cores if you try to multiply by arbitrary FP32 scales inside a fixed-point/low-bit internal `wgmma` accumulator?',
          devilsAdvocateFollowup:
            'Even in pure FP32 software CUDA cores, how many multiplications per output element does hoisting `s_a[ty] * s_b` out of the `TILE = 16` loop eliminate?',
          directExplanation:
            'Factoring `s_a * s_b` outside the `k` loop removes 15 redundant multiplications per K-tile on CUDA cores AND mirrors the exact two-level accumulation required on Hopper Tensor Cores—where `wgmma`’s ~14-bit internal accumulator must be promoted to a true FP32 `acc` once per block scale.',
          retestQuestion:
            'What precision disaster happens on Hopper FP8 GEMM if you accumulate 100 K-tiles inside `wgmma` without promoting to FP32?',
        },
        drills: [
          {
            id: 'fp8-tla-d1',
            kind: 'predict',
            question:
              'What bug occurs if you forget to reset `float tile_acc = 0.0f;` inside the `for (int t = 0; t < num_k_tiles; ++t)` loop?',
            expectedConcepts: ['double count', 'stale', 'previous tile', 'scale', 'wrong', 'accumulate'],
            contradictionProbe:
              'Trace `t = 0` and `t = 1` when `tile_acc` persists across iterations: what scale factor multiplies tile 0’s dot product during iteration `t = 1`?',
            devilsAdvocateFollowup:
              'Why is it safe for `acc` to live outside the `t` loop while `tile_acc` MUST reset inside it?',
            directExplanation:
              'If `tile_acc` isn’t reset, tile 0’s raw sum stays in `tile_acc`, gets multiplied again by tile 1’s completely unrelated scale `s_a[1] * s_b[1]`, and gets added a second time into `acc`! Only the already-scaled `acc` accumulates across tiles.',
            retestQuestion:
              'If `num_k_tiles = 4`, how many times would tile 0’s dot product wrongly be added into `acc`?',
          },
          {
            id: 'fp8-tla-d2',
            kind: 'explain_why',
            question:
              'When `s_a[ty] = 1e-6` and `s_b = 1e-6`, what is the risk of multiplying `s_a * s_b` in FP16 vs FP32 inside `fmaf(tile_acc, s_a[ty] * s_b, acc)`?',
            expectedConcepts: ['underflow', 'fp16', 'subnormal', 'zero', 'fp32', 'exponent'],
            contradictionProbe:
              'How does `1e-6 * 1e-6 = 1e-12` compare against the smallest representable positive FP16 subnormal (`~5.96e-8`)?',
            devilsAdvocateFollowup:
              'Even when both scales individually fit in FP16, why can their product vanish to zero?',
            directExplanation:
              '`1e-12` is 50,000× smaller than the smallest FP16 subnormal (`5.96e-8`), so multiplying scales in FP16 flushes to exact zero! Keeping `A_scales`, `B_scales`, and `s_a * s_b` in FP32 (range down to `~1e-38`) preserves tiny gradients and weights safely.',
            retestQuestion:
              'What happens to `s_a * s_b` in FP32 if both scales are `1e-22`?',
          },
        ],
      },
      {
        id: 'tiling-barriers',
        name: 'Double Barriers & Byte-Tile Boundaries',
        shortGoal: 'Maintain barrier correctness and avoid out-of-bounds reads on partial matrix tiles.',
        diagnosticProbe: {
          id: 'fp8-tb-diag',
          kind: 'diagnostic',
          question:
            'Why are BOTH `__syncthreads()` barriers inside the K-tile loop mandatory in `fp8_blockwise_gemm_kernel`?',
          expectedConcepts: ['race', 'raw', 'war', 'overwrite', 'barrier', 'next tile'],
          contradictionProbe:
            'What exact race condition occurs if you remove only the SECOND `__syncthreads()` at the end of the `t` loop?',
          devilsAdvocateFollowup:
            'Could you eliminate one barrier per iteration by double-buffering `As[2][TILE][TILE]` and `Bs[2][TILE][TILE]`?',
          directExplanation:
            'The first barrier prevents a Read-After-Write (RAW) hazard (reading `As/Bs/s_a/s_b` before all threads finish loading). The second barrier prevents a Write-After-Read (WAR) hazard (fast warps loading tile `t+1` and overwriting shared memory before slow warps finish tile `t`).',
          retestQuestion:
            'In a double-buffered kernel using `As[2]`, how many `__syncthreads()` barriers remain per K-tile iteration?',
        },
        drills: [
          {
            id: 'fp8-tb-d1',
            kind: 'find_flaw',
            question:
              'What happens to `s_a[ty]` if a partial-M tile loads `A_scales[row * num_k_tiles + t]` without the `if (row < M)` guard?',
            expectedConcepts: ['out of bounds', 'segfault', 'illegal', 'partial', 'guard', 'row'],
            contradictionProbe:
              'Suppose `M = 18` and `TILE = 16`: block `y = 1` covers rows `16..31`. What does thread `(ty = 5, tx = 0)` read?',
            devilsAdvocateFollowup:
              'Why is guarding the `C[row * N + col] = acc;` write still required even when `As`, `Bs`, and `s_a` are safely zero-padded?',
            directExplanation:
              'Rows `18..31` exceed `A_scales` height `M = 18`, triggering an illegal global memory read (`cudaErrorIllegalAddress`). Guarding `s_a[ty] = (row < M) ? ... : 0.0f;` protects the scale load while letting all threads reach `__syncthreads()`, and guarding `C` prevents illegal writes.',
            retestQuestion:
              'Why does `s_b = B_scales[t * num_n_tiles + blockIdx.x]` NOT need a `col < N` guard?',
          },
          {
            id: 'fp8-tb-d2',
            kind: 'apply',
            question:
              'What happens to shared-memory bank conflicts when 16 threads read `uint8_t As[ty][k]` and `Bs[k][tx]` inside the inner loop?',
            expectedConcepts: ['byte', 'broadcast', 'bank', '32-bit', 'smem', 'conflict'],
            contradictionProbe:
              'In `As[ty][k]`, all 16 threads share the same `ty` and `k` (a broadcast)—how many banks does `Bs[k][tx]` touch across `tx = 0..15` (16 consecutive bytes)?',
            devilsAdvocateFollowup:
              'Why do production FP8 Tensor Core kernels swizzle shared-memory layouts and issue 128-bit `cp.async` loads instead of scalar 1-byte loads?',
            directExplanation:
              '`As[ty][k]` is a uniform broadcast across `tx` (zero conflicts), and `Bs[k][tx]` reads 16 consecutive bytes falling inside just 4 banks (served without conflict by the shared-memory sub-bank broadcast unit). However, scalar 1-byte `LDG.U8` severely limits HBM throughput compared to 128-bit vectorized `uint4`/`cp.async` tile loads.',
            retestQuestion:
              'How many FP8 elements fit inside a single 128-bit `uint4` vectorized global load?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'fp8-final-1',
        kind: 'final_integrative',
        question:
          'You benchmark your software FP8 kernel against an FP32 tiled GEMM of the exact same `TILE = 16`—it uses 4× less HBM memory for `A` and `B`, yet runs slower in compute-bound shapes; why?',
        expectedConcepts: ['decode', 'ldexpf', 'software', 'tensor core', 'instruction', 'overhead'],
        contradictionProbe:
          'How many extra instructions execute per inner `k` iteration in `fp8_e4m3_to_float` compared to a single FP32 `fmaf(As[ty][k], Bs[k][tx], acc)`?',
        devilsAdvocateFollowup:
          'What hardware unit on Hopper/Blackwell eliminates that software decode penalty and unlocks a true 2×–4× speedup over FP16/FP32?',
        directExplanation:
          'Each inner step calls software `fp8_e4m3_to_float` twice (bit-shifts, branches, `ldexpf`), blowing up instruction count 10×+ on a compute-bound tiled GEMM! Real speedups require either **weight-only memory-bound GEMV** (where HBM bytes dominate) or **native FP8 Tensor Cores** (`mma`/`wgmma`) that decode in hardware.',
        retestQuestion:
          'When `M = 1` (LLM decode batch size 1 GEMV), why can software FP8 dequantization actually beat FP16 even without FP8 Tensor Cores?',
      },
      {
        id: 'fp8-final-2',
        kind: 'final_integrative',
        question:
          'How do you modify `fp8_blockwise_gemm_kernel` if `A` uses `1×128` activation scales while `B` uses `128×128` weight scales and `TILE = 16`?',
        expectedConcepts: ['t / 8', 'shift', 'scale index', 'block', 'shared', 'tile_acc'],
        contradictionProbe:
          'How many `TILE = 16` K-tiles share the exact same `128`-wide block scale (`128 / 16 = 8`)?',
        devilsAdvocateFollowup:
          'If you keep `tile_acc` resetting every 16 elements vs every 128 elements, does the numerical result still match?',
        directExplanation:
          'Since `128 = 8 × 16`, compute `int k_blk = t / 8;` and `int n_blk = (blockIdx.x * TILE) / 128;`, indexing `A_scales[row * num_k_blks + k_blk]` and `B_scales[k_blk * num_n_blks + n_blk]`. You only need to reload `s_a` and `s_b` (and promote `tile_acc` into `acc`) every 8th iteration when `t % 8 == 0`!',
        retestQuestion:
          'What happens if `N` is not a multiple of 128 and two adjacent `16×16` blocks share one partial `128×128` weight scale?',
      },
    ],
  },

  // ===========================================================================
  // 5. cuda-causal-flash-attention
  // ===========================================================================
  'cuda-causal-flash-attention': {
    problemId: 'cuda-causal-flash-attention',
    topicTitle: 'Causal FlashAttention Forward Kernel in CUDA',
    coreMentalModel:
      'FlashAttention keeps Q tiles pinned in SRAM, loops over K/V tiles while breaking immediately on strictly future causal tiles, masks diagonal tiles to `-INFINITY`, and maintains an exact online `(m, l, O)` softmax state in registers without ever materializing `N × N` in HBM.',
    subskills: [
      {
        id: 'causal-tile-skip',
        name: 'Causal Masking & Early Tile Skipping',
        shortGoal: 'Distinguish full-skip, diagonal-masked, and unmasked causal KV tiles accurately.',
        diagnosticProbe: {
          id: 'cfa-cts-diag',
          kind: 'diagnostic',
          question:
            'For a query block spanning `[q_tile_start, q_tile_end]` and a KV tile spanning `[kv_tile_start, kv_tile_start + BC - 1]`, what three causal regimes exist and when can we `break;`?',
          expectedConcepts: ['future', 'diagonal', 'past', 'break', 'skip', 'kv_tile_start > q_tile_end'],
          contradictionProbe:
            'Check the condition `kv_tile_start > q_tile_end`: could ANY query row inside this block attend to ANY key in this KV tile or any later KV tile?',
          devilsAdvocateFollowup:
            'For a KV tile that sits strictly in the past (`kv_tile_start + BC - 1 <= q_tile_start`), can you skip the per-element `k_idx > q_idx` mask branch?',
          directExplanation:
            '1) **Past** (`kv_end <= q_tile_start`): zero masking needed. 2) **Diagonal** (tiles overlap): per-element `k_idx > q_idx` mask required. 3) **Future** (`kv_tile_start > q_tile_end`): every key in this and all later tiles is masked out, so `break;` skips ~50% of total work immediately!',
          retestQuestion:
            'Suppose `BR = BC = 16` and `seq_len = 64`: for `blockIdx.x = 1` (queries `16..31`), which KV tile indices are past, diagonal, and skipped?',
        },
        drills: [
          {
            id: 'cfa-cts-d1',
            kind: 'predict',
            question:
              'Why is it completely deadlock-free to call `if (kv_tile_start > q_tile_end) break;` before `__syncthreads()` inside the KV loop?',
            expectedConcepts: ['uniform', 'block', 'all threads', 'deadlock', 'syncthreads', 'same'],
            contradictionProbe:
              'Do `kv_tile_start` and `q_tile_end` (`blockIdx.x * BR + BR - 1`) depend on `threadIdx.x`, or are they identical for every thread in the block?',
            devilsAdvocateFollowup:
              'What fatal bug would happen if you instead wrote `if (kv_tile_start > q_idx) break;` using each thread’s own `q_idx`?',
            directExplanation:
              'Both `kv_tile_start` and `q_tile_end` are block-uniform constants, so either ALL threads break together or NONE do—zero barrier divergence. Using per-thread `q_idx` would let early rows exit the loop while later rows wait forever at `__syncthreads()`.',
            retestQuestion:
              'Check the diagonal tile where `q_idx = 16` and `q_idx = 31` share KV tile `16..31`: why must `q_idx = 16` still wait at `__syncthreads()` even after masking `17..31`?',
          },
          {
            id: 'cfa-cts-d2',
            kind: 'find_flaw',
            question:
              'A developer writes `if (k_idx > q_idx) scores[j] = 0.0f;` instead of `-INFINITY`—how badly does that corrupt causal attention?',
            expectedConcepts: ['exp(0)', '1.0', 'leak', 'future', 'softmax', 'weight'],
            contradictionProbe:
              'What is `expf(0.0f)` inside the softmax denominator and numerator, versus `expf(-INFINITY)`?',
            devilsAdvocateFollowup:
              'If future scores are negative (say `-2.0`), setting masked entries to `0.0f` actually gives future tokens MORE attention weight than valid past tokens—why?',
            directExplanation:
              'Setting masked logits to `0.0f` gives `exp(0) = 1.0`, leaking massive probability mass onto forbidden future tokens (often dominating negative valid logits)! Only `-INFINITY` maps to `exp(-INFINITY) = 0.0f` cleanly.',
            retestQuestion:
              'Even before computing `expf`, why must masked entries NOT pollute the running maximum `m_tile`?',
          },
        ],
      },
      {
        id: 'online-softmax',
        name: 'Online Softmax (m, l, O) Rescaling',
        shortGoal: 'Prove and apply the exact rescaling factor `alpha = expf(m_i - m_new)` across streaming KV tiles.',
        diagnosticProbe: {
          id: 'cfa-os-diag',
          kind: 'diagnostic',
          question:
            'When a new KV tile reveals a larger maximum logit `m_new > m_i`, how must the running denominator `l_i` and output accumulator `o_acc[d]` be updated so they remain exact?',
          expectedConcepts: ['alpha', 'exp(m_i - m_new)', 'multiply', 'rescale', 'denominator', 'numerator'],
          contradictionProbe:
            'Suppose tile 0 accumulated `l_0 = sum e^(s - m_0)` and `o_0 = sum e^(s - m_0) v`: what happens when you multiply both by `e^(m_0 - m_new)`?',
          devilsAdvocateFollowup:
            'Why do we defer dividing by `l_i` until after the entire KV loop instead of normalizing `o_acc` on every tile (like FlashAttention-1 vs FlashAttention-2)?',
          directExplanation:
            'Multiplying both `l_i` and `o_acc[d]` by `alpha = expf(m_i - m_new)` re-bases every earlier term from `e^(s - m_i)` to `e^(s - m_new)` identically! Deferring the `1 / l_i` division until the very end (FlashAttention-2 style) saves extra multiplications and divisions inside every KV tile.',
          retestQuestion:
            'When `m_tile <= m_i`, what is `m_new` and what value does `alpha = expf(m_i - m_new)` evaluate to?',
        },
        drills: [
          {
            id: 'cfa-os-d1',
            kind: 'find_flaw',
            question:
              'If a learner updates `l_new = alpha * l_i + sum_p` correctly yet forgets `o_acc[d] *= alpha`, which KV tiles get corrupted?',
            expectedConcepts: ['previous', 'earlier', 'stale', 'm_i', 'wrong scale', 'explode'],
            contradictionProbe:
              'When `m_new` jumps up by `+10`, how does the unrescaled numerator `e^(s - m_old)` mismatch the shrunk denominator `e^(-10)`?',
            devilsAdvocateFollowup:
              'Could a test with monotonic decreasing scores (`m_tile <= m_i` on every tile) pass silently despite that missing `o_acc[d] *= alpha`?',
            directExplanation:
              'Without `o_acc[d] *= alpha`, earlier KV tiles stay scaled by the old `e^(-m_old)` while the denominator shifts to `e^(-m_new)`, massively distorting (or overflowing) their relative weight! And yes—if tile 0 happened to contain the global max, `alpha = 1` every step and hides the bug.',
            retestQuestion:
              'What simple 2-tile synthetic test guarantees `m_tile > m_i` on tile 1 to catch a missing `o_acc *= alpha`?',
          },
          {
            id: 'cfa-os-d2',
            kind: 'predict',
            question:
              'Why is guarding `if (m_tile > -INFINITY)` and `alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new)` essential for numerical safety?',
            expectedConcepts: ['nan', '-inf', 'subtract', 'first tile', 'indeterminate', 'empty'],
            contradictionProbe:
              'On the very first KV tile (`m_i == -INFINITY`), what does `expf(-INFINITY - m_new)` return when `m_new` is finite vs when `m_new == -INFINITY`?',
            devilsAdvocateFollowup:
              'Even though a valid causal row `q_idx >= 0` always sees key `k_idx = 0`, when could a row ever hit `m_tile == -INFINITY`?',
            directExplanation:
              'If both `m_i` and `m_new` are `-INFINITY` (e.g., an all-masked tile or custom prefix mask), `(-INFINITY) - (-INFINITY)` evaluates to **`NaN`**! Guarding `m_tile > -INFINITY` skips empty tiles completely, and setting `alpha = 0.0f` when `m_i == -INFINITY` cleanly initializes the first valid tile.',
            retestQuestion:
              'Verify `expf(-INFINITY - 3.5f)` in IEEE-754 floating point—does it return `0.0f` or `NaN`?',
          },
        ],
      },
      {
        id: 'sram-memory-layout',
        name: 'SRAM Footprint & O(N) HBM Memory',
        shortGoal: 'Verify why FlashAttention eliminates `O(N²)` HBM allocations and quantify shared-memory pressure.',
        diagnosticProbe: {
          id: 'cfa-sm-diag',
          kind: 'diagnostic',
          question:
            'What is the exact shared-memory size (`Qs + Ks + Vs`) of our kernel (`BR = BC = 16, HEAD_DIM = 32`) in FP32, and how does it contrast with storing `scores[N, N]` in HBM for `N = 32,768`?',
          expectedConcepts: ['6 kb', '6144', '4 gb', 'o(n)', 'o(n^2)', 'sram'],
          contradictionProbe:
            'How does `3 * 16 * 32 * 4 bytes` for our shared memory compare to `32768 * 32768 * 4 bytes` for one head’s FP32 attention matrix?',
          devilsAdvocateFollowup:
            'Does the `o_acc[HEAD_DIM]` register array scale with sequence length `N` or only with `HEAD_DIM`?',
          directExplanation:
            'Our three shared tiles total just `3 × 16 × 32 × 4 B = 6,144 B` (6 KB), and `o_acc[32]` sits in 32 registers regardless of `N`! Materializing `S` for `N = 32,768` takes **4 GB per head** in HBM—FlashAttention drops memory from `O(N²)` to `O(N)`.',
          retestQuestion:
            'If `HEAD_DIM` grows from `32` to `128`, what happens to both shared-memory size and per-thread `o_acc` register pressure?',
        },
        drills: [
          {
            id: 'cfa-sm-d1',
            kind: 'explain_why',
            question:
              'Why is the trailing `__syncthreads()` at the end of the KV loop placed outside `if (q_idx < seq_len)`?',
            expectedConcepts: ['war', 'overwrite', 'deadlock', 'tail block', 'barrier', 'ks vs'],
            contradictionProbe:
              'In the last Q block where `seq_len = 20` (`q_idx = 20..31` are out of bounds), what happens if `__syncthreads()` sits inside `if (q_idx < seq_len)`?',
            devilsAdvocateFollowup:
              'Even when `seq_len` is an exact multiple of 16, why is that trailing `__syncthreads()` still mandatory before loading the next KV tile?',
            directExplanation:
              'Placing `__syncthreads()` inside `if (q_idx < seq_len)` deadlocks tail blocks because out-of-bounds threads skip the barrier. Keeping it outside ensures every thread finishes reading `Ks/Vs` before any thread overwrites them on the next KV tile iteration (preventing WAR hazards).',
            retestQuestion:
              'Notice `Qs` is never overwritten inside the loop—does `Qs` need a separate `__syncthreads()` after loading when each thread only reads its own row `Qs[ty][d]`?',
          },
          {
            id: 'cfa-sm-d2',
            kind: 'apply',
            question:
              'Look at `Ks[ty][d] = K[k_idx_load * HEAD_DIM + d]` with `blockDim.x = BR = 16`—why is that global memory load pattern suboptimal on a real GPU?',
            expectedConcepts: ['half warp', 'coalescing', 'stride', 'head_dim', '2d', 'occupancy'],
            contradictionProbe:
              'Between lane `ty = 0` and lane `ty = 1`, how many floats apart are `K[0 * 32 + d]` and `K[1 * 32 + d]` in memory?',
            devilsAdvocateFollowup:
              'How does launching at least 128 threads (4 warps) and loading along `d` (`threadIdx.x` maps to `HEAD_DIM`) transform memory coalescing?',
            directExplanation:
              'With 16 threads per block, half of every 32-lane warp is unutilized, and each lane reads stride `HEAD_DIM = 32` floats apart (uncoalesced!). Mapping consecutive threads along `d` (`HEAD_DIM`) with 4+ warps per block achieves full coalescing and high SM occupancy.',
            retestQuestion:
              'In FlashAttention-2, how are threads within a warp organized to cooperatively compute one `Q K^T` row with Tensor Cores?',
          },
        ],
      },
      {
        id: 'scaling-load-balance',
        name: 'Scaling Factor & Causal Load Balancing',
        shortGoal: 'Verify attention scaling placement and address causal triangle SM skew.',
        diagnosticProbe: {
          id: 'cfa-slb-diag',
          kind: 'diagnostic',
          question:
            'In causal attention, why does launching `blockIdx.x = q_tile` cause severe SM tail-effect load imbalance across the GPU?',
          expectedConcepts: ['triangle', 'imbalance', 'work', 'tail', 'early', 'late', 'schedule'],
          contradictionProbe:
            'How many KV tiles does `blockIdx.x = 0` process (1 KV tile) compared to the last block `blockIdx.x = N/BR - 1` (`N/BR` KV tiles)?',
          devilsAdvocateFollowup:
            'If SMs pull blocks sequentially from `0` to `num_blocks - 1`, which blocks end up running lonely at the very end of the wave?',
          directExplanation:
            'Early Q blocks only visit 1 KV tile while the final Q block visits all `N/BR` tiles—an `N/BR ×` work imbalance! Scheduling **longest (last) Q blocks first** (reverse order) or pairing heavy+light rows lets the tail fill evenly with short blocks.',
          retestQuestion:
            'Roughly how much idle wave time can launching heavy causal Q blocks first shave off compared to ascending order?',
        },
        drills: [
          {
            id: 'cfa-slb-d1',
            kind: 'apply',
            question:
              'Why is multiplying by `scale = 1 / sqrt(HEAD_DIM)` required before softmax (and can you swap `expf` for `exp2f` using `scale * log2(e)`)?',
            expectedConcepts: ['variance', 'saturate', 'gradient', 'exp2f', 'log2', 'fast'],
            contradictionProbe:
              'If `q` and `k` have independent unit-variance entries, what is the variance of their dot product `sum_{d=1}^{D} q_d k_d`?',
            devilsAdvocateFollowup:
              'Does folding `log2(e)` into `scale` and calling hardware `exp2f` (`ex2.approx.f32`) change the softmax output mathematically?',
            directExplanation:
              'The dot product variance grows linearly with `D`, so without `1/sqrt(D)` softmax saturates into one-hot spikes with vanishing gradients. Because `e^x = 2^(x * log2(e))`, folding `log2(e)` into `scale` replaces slower `expf` with native single-instruction `exp2f` (`ex2.approx.f32`).',
            retestQuestion:
              'If you multiply `scores` by `log2(e)`, do you also need to adjust `m_i` and `m_new`—or do they live in the same scaled domain?',
          },
          {
            id: 'cfa-slb-d2',
            kind: 'explain_why',
            question:
              'Why does FlashAttention-2 swap the outer/inner loop order compared to FlashAttention-1 (making Q outer and KV inner)?',
            expectedConcepts: ['q outer', 'kv inner', 'o_acc', 'register', 'atomic', 'hbm'],
            contradictionProbe:
              'If KV were the outer loop and Q were inner, what would have to happen to `O`, `m`, and `l` after every inner Q tile step?',
            devilsAdvocateFollowup:
              'In parallel across thread blocks, which loop choice avoids cross-block synchronization or HBM read-modify-write of `O`?',
            directExplanation:
              'With Q as the outer parallel axis (one block owns fixed query rows across all KV tiles), `(m_i, l_i, o_acc)` live permanently in on-chip registers and `O` is written to HBM exactly **once**. Putting KV outer forces writing/re-reading intermediate `O, m, l` to HBM on every KV tile.',
            retestQuestion:
              'When decode sequence length is tiny (`q_len = 1`) and KV cache is huge (`kv_len = 128k`), why does Flash-Decoding split across the KV loop anyway?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'cfa-final-1',
        kind: 'final_integrative',
        question:
          'You implement causal FlashAttention for `seq_len = 256, BR = BC = 16` and compare outputs against PyTorch: query rows `0..15` match to `1e-6`, while query rows `16..255` are completely wrong—what exact class of bug is this?',
        expectedConcepts: ['online', 'rescale', 'alpha', 'm_i', 'second tile', 'syncthreads', 'overwrite'],
        contradictionProbe:
          'How many KV tiles do query rows `0..15` visit (`1`), versus query rows `16..255` (`2` or more)?',
        devilsAdvocateFollowup:
          'Which two culprits stay completely invisible on 1 KV tile (`rows 0..15`) and explode immediately on tile 2+ (`rows 16..255`)?',
        directExplanation:
          'Rows `0..15` only ever visit **one** KV tile (breaking immediately after tile 0), so they never test multi-tile state updates or `Ks/Vs` reuse! Passing tile 0 while failing rows `16+` immediately isolates either (1) broken online softmax rescaling (`alpha`, `o_acc *= alpha`, `m_i`/`l_i` update), or (2) a missing trailing `__syncthreads()` before overwriting `Ks/Vs`.',
        retestQuestion:
          'What about a missing `m_i = m_new;` update at the bottom of the tile loop—would rows `0..15` pass that bug too?',
      },
      {
        id: 'cfa-final-2',
        kind: 'final_integrative',
        question:
          'Explain how combining early causal tile skipping (`kv_tile_start > q_tile_end`), FlashAttention’s `O(N)` HBM footprint, and online softmax rescaling allows modern LLMs to scale smoothly from 4K to 128K context?',
        expectedConcepts: ['o(n)', 'o(n^2)', '2x', 'sram', 'hbm', 'online', 'skip'],
        contradictionProbe:
          'How do memory usage and FLOPs change as `N` grows 32× (from 4K to 128K) in standard attention vs causal FlashAttention?',
        devilsAdvocateFollowup:
          'Does FlashAttention make attention `O(N)` **compute** time, or strictly `O(N)` **memory** while keeping compute `O(N²)`?',
        directExplanation:
          'FlashAttention keeps compute `O(N²)` (cut in ~half by early causal tile skipping!), while online `(m, l, O)` rescaling fuses QKᵀ/mask/softmax/PV inside SRAM so HBM memory drops **1024×** at 32× longer context (`O(N²)` → `O(N)`). Avoiding HBM materialization removes the hard memory wall and accelerates inference dramatically.',
        retestQuestion:
          'Which architectural change (like sliding-window or linear attention) is needed to make attention **compute** sub-quadratic as well?',
      },
    ],
  },
};
