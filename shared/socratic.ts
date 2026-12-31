import type {
  ProblemDefinition,
  SocraticPhase,
  SocraticProblemBlueprint,
  SocraticSubskillSpec,
  SocraticSubskillState,
} from './types.ts';
import { EXTRA_GPU_SOCRATIC } from './socratic-extra-gpu.ts';
import { EXTRA_SYS_SOCRATIC } from './socratic-extra-sys.ts';
import { EXTRA_QUANT_HFT_SOCRATIC } from './socratic-extra-quant-hft.ts';
import { EXTRA_TT_CUDA_SOCRATIC } from './socratic-extra-tt-cuda.ts';
import { EXTRA_TT_TRITON_SOCRATIC } from './socratic-extra-tt-triton.ts';
import { EXTRA_TT_PYTORCH_SOCRATIC } from './socratic-extra-tt-pytorch.ts';
import { EXTRA_TT_PAYWALL_SERVING_SOCRATIC } from './socratic-extra-tt-paywall-serving.ts';
import { EXTRA_TT_PAYWALL_QUANT_SOCRATIC } from './socratic-extra-tt-paywall-quant.ts';
import { EXTRA_TT_PAYWALL_DEBUG_SOCRATIC } from './socratic-extra-tt-paywall-debug.ts';

export const SOCRATIC_LEVEL_LABELS: Record<number, string> = {
  0: 'unaware',
  1: 'heard of it',
  2: 'can follow along',
  3: 'can do with help',
  4: 'can do independently',
  5: 'can teach it / edge cases',
};

const VALID_PHASES: ReadonlySet<SocraticPhase> = new Set([
  'idle',
  'diagnostic',
  'loop',
  'review',
  'final_assessment',
  'mastered',
]);

export const SOCRATIC_BLUEPRINTS: Record<string, SocraticProblemBlueprint> = {
  // ===========================================================================
  // TRACK 1: CUDA KERNELS
  // ===========================================================================
  'cuda-vec-add': {
    problemId: 'cuda-vec-add',
    topicTitle: '1D Vector Addition & Global Thread Indexing',
    coreMentalModel:
      'A 1D SIMT launch maps each thread uniquely to a contiguous array element for coalesced 128B warp transactions, guards the tail block with idx < n, and stays strictly HBM-bandwidth-bound.',
    subskills: [
      {
        id: 'global-index',
        name: '1D Global Thread Indexing',
        shortGoal: 'Derive a unique bijection from (blockIdx.x, blockDim.x, threadIdx.x) to array element index.',
        diagnosticProbe: {
          id: 'cva-gi-diag',
          kind: 'diagnostic',
          question:
            'In a 1D CUDA grid where each block has 256 threads, what exact expression maps thread 7 of block 3 to its unique global array index?',
          expectedConcepts: ['blockidx.x', 'blockdim.x', 'threadidx.x', '775', '3 * 256 + 7'],
          contradictionProbe:
            'If block 0 occupies indices 0 through 255 and block 1 occupies 256 through 511, which offset marks the start of block 3?',
          devilsAdvocateFollowup:
            'Wait—what happens to uniqueness if you launch 2 blocks of 256 threads and accidentally write `blockIdx.x * gridDim.x + threadIdx.x` instead?',
          directExplanation:
            'The global 1D index is `blockIdx.x * blockDim.x + threadIdx.x`. Each block owns a contiguous slice of `blockDim.x` elements, so block 3 starts at `3 * 256 = 768` and thread 7 lands on index `775`.',
          retestQuestion:
            'If you launch 5 blocks of 128 threads each, which thread and block coordinates map to element index 390?',
        },
        drills: [
          {
            id: 'cva-gi-d1',
            kind: 'find_flaw',
            question:
              'A colleague replaces `blockDim.x` with `gridDim.x` in the indexing formula and says their unit test with `n = 16`, 4 blocks, 4 threads still passes—why will that silently corrupt data at `n = 1000`?',
            expectedConcepts: ['square', 'collision', 'overlap', 'griddim.x != blockdim.x', 'stride'],
            contradictionProbe:
              'When `gridDim.x` equals 4 and `blockDim.x` equals 256, what global index do `(block 0, thread 4)` and `(block 1, thread 0)` both compute?',
            devilsAdvocateFollowup:
              'If threads only overwrite `c[idx]` with identical values during a deterministic test, how would you prove two blocks collided in memory?',
            directExplanation:
              'Using `gridDim.x` instead of `blockDim.x` only works accidentally when `gridDim.x == blockDim.x`. Whenever `gridDim.x < blockDim.x`, adjacent blocks overlap on the same indices; whenever `gridDim.x > blockDim.x`, gaps are skipped and out-of-bounds memory is overwritten.',
            retestQuestion:
              'With 2 blocks of 128 threads and the buggy `blockIdx.x * gridDim.x + threadIdx.x` formula, what is the maximum index actually written out of 256 elements?',
          },
          {
            id: 'cva-gi-d2',
            kind: 'predict',
            question:
              'If a single vector has 10 billion floats (exceeding 32-bit signed `int` max), what happens to `int idx = blockIdx.x * blockDim.x + threadIdx.x`?',
            expectedConcepts: ['overflow', 'int', 'negative', 'size_t', 'int64_t', 'signed'],
            contradictionProbe:
              'What sign does a 32-bit signed integer wrap to once `blockIdx.x * blockDim.x` exceeds 2,147,483,647?',
            devilsAdvocateFollowup:
              'If you change `idx` to `size_t idx = blockIdx.x * blockDim.x + threadIdx.x` without casting `blockIdx.x`, did you actually fix the overflow?',
            directExplanation:
              'In 32-bit signed arithmetic, `blockIdx.x * blockDim.x` overflows past `2^31 - 1` into negative numbers, bypassing `idx < n` and triggering illegal memory accesses. Casting `static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x` promotes the multiply to 64-bit before overflow can occur.',
            retestQuestion:
              'Why does `(size_t)(blockIdx.x * blockDim.x)` still fail for huge grids while `(size_t)blockIdx.x * blockDim.x` succeeds?',
          },
        ],
      },
      {
        id: 'bounds-guard',
        name: 'Tail Block Bounds Guarding',
        shortGoal: 'Prevent illegal memory accesses and reason about warp divergence on partial tail blocks.',
        diagnosticProbe: {
          id: 'cva-bg-diag',
          kind: 'diagnostic',
          question:
            'If `n = 1000` and `blockDim.x = 256`, how many threads execute with `idx >= n` and what happens without `if (idx < n)`?',
          expectedConcepts: ['24', 'out of bounds', 'tail', 'corrupt', 'illegal memory access', 'segfault'],
          contradictionProbe:
            'With 4 blocks of 256 threads, how many total threads are launched compared to `n = 1000`?',
          devilsAdvocateFollowup:
            'Wait—if your kernel ran without crashing on `n = 1000` because the allocator rounded the buffer up, why is omitting `if (idx < n)` still a critical bug?',
          directExplanation:
            'Four blocks launch 1024 threads, leaving 24 tail threads with `idx >= 1000`. Without `if (idx < n)`, those threads read garbage and overwrite adjacent memory or trigger a CUDA illegal memory access.',
          retestQuestion:
            'Which specific block index and warp index inside that block experience branch divergence when `n = 1000` and `blockDim.x = 256`?',
        },
        drills: [
          {
            id: 'cva-bg-d1',
            kind: 'explain_why',
            question:
              'Why is the warp divergence caused by `if (idx < n)` practically free for large vectors like `n = 10,000,000`?',
            expectedConcepts: ['only one warp', 'tail', 'uniform', 'predicat', 'negligible'],
            contradictionProbe:
              'Out of 312,500 warps launched for 10 million elements, how many warps contain a mix of `idx < n` and `idx >= n` threads?',
            devilsAdvocateFollowup:
              'What if a single warp executes `if (idx < n)` where half the lanes take the branch—does the SM pay a double-pass cost for that one warp?',
            directExplanation:
              'Only the single final partial warp has mixed predicate values; every other warp executes uniformly along the true branch (or is entirely off). Thus divergence affects at most 1 out of hundreds of thousands of warps, and NVCC typically emits simple predicated load/store instructions.',
            retestQuestion:
              'At what value of `n` relative to `blockDim.x` does tail-warp inefficiency actually dominate total runtime?',
          },
          {
            id: 'cva-bg-d2',
            kind: 'find_flaw',
            question:
              'A developer writes `float sum = a[idx] + b[idx]; if (idx < n) c[idx] = sum;` to "keep loads outside the branch"—why is that still unsafe?',
            expectedConcepts: ['out of bounds load', 'read', 'fault', 'illegal', 'page'],
            contradictionProbe:
              'Can reading past the end of a CUDA allocation trigger a GPU page fault even if you never write the result back?',
            devilsAdvocateFollowup:
              'Even if an out-of-bounds read happens to hit mapped memory today, what breaks when you run under `compute-sanitizer` or on a smaller exact-size slice?',
            directExplanation:
              'Unguarded reads from `a[idx]` and `b[idx]` still issue illegal global memory transactions when `idx >= n`. They can trigger MMU page faults immediately and violate memory safety under `compute-sanitizer`, so loads and stores must both live inside `if (idx < n)`.',
            retestQuestion:
              'How does `if (idx >= n) return;` compare with wrapping the body in `if (idx < n)` when a later line in the same kernel calls `__syncthreads()`?',
          },
        ],
      },
      {
        id: 'ceiling-grid',
        name: 'Ceiling Grid Sizing & Edge Cases',
        shortGoal: 'Compute exact grid dimensions without truncating tail elements or overflowing arithmetic.',
        diagnosticProbe: {
          id: 'cva-cg-diag',
          kind: 'diagnostic',
          question:
            'Why does `(n + threads - 1) / threads` launch the exact right number of blocks for both exact multiples of `threads` and non-multiples?',
          expectedConcepts: ['ceiling', 'truncat', 'remainder', 'floor', 'exact multiple'],
          contradictionProbe:
            'Plug `n = 256` and `threads = 256` into `n / threads + 1` versus `(n + threads - 1) / threads`—which one launches a wasted empty block?',
          devilsAdvocateFollowup:
            'Wait—what does `(n + threads - 1) / threads` evaluate to when `n = 0` or `n = INT_MAX`?',
          directExplanation:
            'Adding `threads - 1` leaves exact multiples in the same integer quotient bucket after floor division, while bumping any nonzero remainder `1..threads-1` up by exactly 1. Thus it computes `ceil(n / threads)` with zero wasted blocks.',
          retestQuestion:
            'Rewrite integer ceiling division for positive `n` and `threads` so that `n + threads - 1` can never overflow `int`?',
        },
        drills: [
          {
            id: 'cva-cg-d1',
            kind: 'apply',
            question:
              'Given `n = 0`, why should `launch_vec_add` return early before executing `vec_add_kernel<<<blocks, threads>>>`?',
            expectedConcepts: ['invalid configuration', 'zero blocks', 'launch error', 'guard', 'empty'],
            contradictionProbe:
              'What CUDA runtime error does launching a kernel with `gridDim.x == 0` produce?',
            devilsAdvocateFollowup:
              'Suppose `n = 0` is guaranteed impossible by your caller, so you omit `if (n <= 0) return;`—what happens the first time someone passes an empty sliced PyTorch tensor?',
            directExplanation:
              'CUDA forbids launching a grid with dimension `0` and sets `cudaErrorInvalidConfiguration`. Checking `if (n <= 0) return;` makes the host wrapper safe for empty tensors and avoids a spurious runtime failure.',
            retestQuestion:
              'What happens if `n` is negative and you omit `if (n <= 0) return;` before computing `(n + 255) / 256`?',
          },
          {
            id: 'cva-cg-d2',
            kind: 'predict',
            question:
              'What is the difference in computed `blocks` between `1 + ((n - 1) / threads)` and `(n + threads - 1) / threads` when `n = INT_MAX` and `threads = 256`?',
            expectedConcepts: ['overflow', 'negative', 'wrap', 'safe', 'int_max'],
            contradictionProbe:
              'In 32-bit signed math, does `INT_MAX + 255` stay positive?',
            devilsAdvocateFollowup:
              'When does `1 + ((n - 1) / threads)` itself break down if you forget to guard `n == 0`?',
            directExplanation:
              'At `n = INT_MAX`, `n + threads - 1` overflows signed 32-bit `int` to a negative value, producing a negative block count and a launch error. Writing `1 + ((n - 1) / threads)` (after guarding `n <= 0`) avoids that overflow completely.',
            retestQuestion:
              'Does `cudaLaunchKernel` cap `gridDim.x` itself—what happens on compute capability 8.x if `blocks` exceeds `2^31 - 1`?',
          },
        ],
      },
      {
        id: 'bandwidth-roofline',
        name: 'Coalescing & Memory-Bound Roofline',
        shortGoal: 'Prove vec_add is memory-bandwidth-bound via arithmetic intensity and explain warp coalescing.',
        diagnosticProbe: {
          id: 'cva-br-diag',
          kind: 'diagnostic',
          question:
            'How many bytes move across global memory per element in fp32 `vec_add`, and what is its exact arithmetic intensity in FLOP/byte?',
          expectedConcepts: ['12 bytes', '2 reads', '1 write', '1/12', '0.083', 'memory-bound'],
          contradictionProbe:
            'For `c[i] = a[i] + b[i]`, count how many fp32 arrays are read, how many are written, and how many floating-point ops occur per element?',
          devilsAdvocateFollowup:
            'If a GPU delivers 1,000 GB/s of HBM bandwidth and 40 TFLOP/s of fp32 compute, roughly what percentage of peak FLOP/s can `vec_add` ever reach?',
          directExplanation:
            'Each element reads 4B from `a`, reads 4B from `b`, and writes 4B to `c` (12 bytes total) for just 1 fp32 add, giving arithmetic intensity `1/12 ≈ 0.083 FLOP/byte`. Because modern GPU ridge points are ~20–60 FLOP/byte, `vec_add` is overwhelmingly memory-bandwidth-bound.',
          retestQuestion:
            'If `a`, `b`, and `c` are changed from `float` (4B) to `half` (2B), how does the arithmetic intensity of `vec_add` change?',
        },
        drills: [
          {
            id: 'cva-br-d1',
            kind: 'explain_why',
            question:
              'Why does mapping `threadIdx.x` to consecutive array indices let a 32-thread warp load `a[idx]` in a single 128-byte coalesced transaction?',
            expectedConcepts: ['32 threads', '4 bytes', '128', 'contiguous', 'cache line', 'sector'],
            contradictionProbe:
              'What happens to the number of global memory cache-line transactions if each thread instead reads `a[idx * 32]`?',
            devilsAdvocateFollowup:
              'If the base pointer `a` is shifted by 4 bytes from a 128B boundary, does a single warp still touch only one 128B cache line?',
            directExplanation:
              'Thirty-two threads reading consecutive 4-byte floats cover a contiguous 128-byte span—matching one aligned GPU L1/L2 cache line (four 32B sectors). The memory controller merges all 32 requests into minimal bus transactions instead of issuing up to 32 separate cache-line fetches.',
            retestQuestion:
              'For a warp reading `a[idx * 2]` (stride 2 floats), how many 32-byte memory sectors are transferred compared to stride 1?',
          },
          {
            id: 'cva-br-d2',
            kind: 'explain_why',
            question:
              'What compiler guarantee does adding `__restrict__` to `a`, `b`, and `c` give NVCC in `vec_add_kernel`?',
            expectedConcepts: ['no aliasing', 'overlap', 'read-only', 'cache', 'reorder', 'ldg'],
            contradictionProbe:
              'Without `__restrict__`, could a caller legally pass `c == a + 1` so writing `c[i]` changes what another thread reads from `a`?',
            devilsAdvocateFollowup:
              'If someone actually calls `vec_add_kernel(d_a, d_a, d_a, n)` to compute `a += a` in-place while `__restrict__` is declared, is that valid C++?',
            directExplanation:
              '`__restrict__` promises pointers do not alias each other, allowing NVCC to schedule independent loads freely and route `const __restrict__` inputs through the read-only data cache (`__ldg`). Passing overlapping buffers violates that promise and causes undefined behavior.',
            retestQuestion:
              'Why is passing `d_a` for both `a` and `b` safe conceptually for `c[i] = a[i] + b[i]` even if it technically breaks strict `__restrict__` rules?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'cva-final-1',
        kind: 'final_integrative',
        question:
          'You profile `vec_add_kernel` on an unaligned tensor slice of length `n = 10,000,003` and only hit 48% of peak HBM bandwidth—what two changes would you check first across indexing, vectorization, and memory alignment?',
        expectedConcepts: ['float4', 'vectoriz', 'alignment', '128', 'coalesc', 'tail', 'sector'],
        contradictionProbe:
          'If each thread issues a 4B load instead of a 16B `float4` load, how many more load instructions and address calculations must the warp scheduler issue for the same bytes?',
        devilsAdvocateFollowup:
          'Wait—if you cast `a` to `float4*` on an unaligned tensor slice offset by 1 float, what happens at hardware execution time?',
        directExplanation:
          'First check pointer alignment (unaligned bases split every warp into extra 32B sectors and break `float4` vectorized loads), then vectorize aligned interior elements as `float4` (16B per thread, reducing instruction issue pressure) while handling the misaligned head/tail scalar elements with bounds guards.',
        retestQuestion:
          'On a slice of `n = 10,000,003` elements using `float4` loads, how should you process the final 3 elements without out-of-bounds memory accesses?',
      },
      {
        id: 'cva-final-2',
        kind: 'final_integrative',
        question:
          'Suppose a benchmark runs `vec_add` for `n = 1024` elements on a GPU vs CPU SIMD—why can the GPU lose by 10x even though its HBM bandwidth is 20x higher?',
        expectedConcepts: ['launch overhead', 'latency', 'pcie', 'occupancy', 'microsecond', 'kernel launch'],
        contradictionProbe:
          'How long does `1024 * 12` bytes take to read at 2 TB/s compared to the ~3–5 µs fixed latency of launching a CUDA kernel?',
        devilsAdvocateFollowup:
          'Does using `cudaGraph` or persistent kernels change the break-even size if the data still has to be copied over PCIe?',
        directExplanation:
          'At `n = 1024`, data transfer takes only ~6 nanoseconds of HBM time, which is dwarfed by ~3–5 µs of CUDA kernel launch latency (plus any PCIe host-device copy) and massive GPU under-occupancy (just 4 blocks on 100+ SMs). CPU L1 cache and AVX-512 finish in nanoseconds.',
        retestQuestion:
          'Roughly how large does `n` need to be before kernel compute/bandwidth time exceeds a 5 µs launch overhead on a 2 TB/s GPU?',
      },
    ],
  },

  'cuda-coalesced-transpose': {
    problemId: 'cuda-coalesced-transpose',
    topicTitle: 'Shared Memory Matrix Transpose & Bank Conflict Elimination',
    coreMentalModel:
      'Staging a 32×32 tile through padded `__shared__ float tile[32][33]` decouples row-major global reads from row-major global writes while turning column reads into conflict-free mod-32 bank bijections.',
    subskills: [
      {
        id: 'global-coalescing',
        name: 'Dual-Side Global Coalescing',
        shortGoal: 'Keep warp threads contiguous in global memory during both input loads and transposed output stores.',
        diagnosticProbe: {
          id: 'cct-gc-diag',
          kind: 'diagnostic',
          question:
            'In a naive transpose `out[x * rows + y] = in[y * cols + x]`, why does one side stay coalesced while the other side wastes memory bandwidth?',
          expectedConcepts: ['coalesc', 'stride', 'threadidx.x', 'rows', 'column', 'cache line', 'sector'],
          contradictionProbe:
            'As `threadIdx.x` increments by 1 within a warp, by how many floats does `in[y * cols + x]` jump versus `out[x * rows + y]`?',
          devilsAdvocateFollowup:
            'If `rows = 1024`, how many distinct 32-byte memory sectors does a single warp touch when writing `out[x * rows + y]`?',
          directExplanation:
            'Adjacent threads along `threadIdx.x` access consecutive elements in `in[y * cols + x]` (stride 1, coalesced), but jump by `rows` elements in `out[x * rows + y]` (strided across 32 different cache lines/sectors), destroying store efficiency.',
          retestQuestion:
            'If you flip the naive kernel so stores are coalesced (`out[y * rows + x] = in[x * cols + y]`), why is it still much slower than a shared-memory tiled transpose?',
        },
        drills: [
          {
            id: 'cct-gc-d1',
            kind: 'explain_why',
            question:
              'In the tiled transpose, why must `x_out = blockIdx.y * TILE + threadIdx.x` swap `blockIdx.x` and `blockIdx.y` while leaving `threadIdx.x` on the output column axis?',
            expectedConcepts: ['contiguous', 'row-major', 'coalesc', 'threadidx.x', 'transposed block'],
            contradictionProbe:
              'If you kept `x_out = blockIdx.x * TILE + threadIdx.x` and wrote `out[x_out * rows + y_out]`, which thread coordinate would vary fastest in global memory?',
            devilsAdvocateFollowup:
              'When `blockIdx.x` and `blockIdx.y` are swapped for output coordinates, what happens to the shape of the launch grid for a non-square `4096 × 1024` matrix?',
            directExplanation:
              'Swapping `blockIdx.x`/`blockIdx.y` moves the block to its transposed destination tile in `out`, while keeping `threadIdx.x` on the fast-changing column index `x_out` guarantees warp writes are stride-1 coalesced in row-major memory.',
            retestQuestion:
              'For an `R × C` matrix with `TILE = 32`, what exact `gridDim.x` and `gridDim.y` should you launch so every input tile and transposed output tile is covered?',
          },
          {
            id: 'cct-gc-d2',
            kind: 'find_flaw',
            question:
              'A programmer stages data into shared memory and then writes `out[x * rows + y] = tile[threadIdx.y][threadIdx.x]`—what did they miss?',
            expectedConcepts: ['same coordinates', 'uncoalesced', 'did not swap', 'blockidx', 'bank'],
            contradictionProbe:
              'Inside the store line `out[x * rows + y]`, is the stride between consecutive `threadIdx.x` lanes equal to 1 or `rows`?',
            devilsAdvocateFollowup:
              'Wait—does that kernel still produce the mathematically correct transposed matrix even though it loses the performance benefit?',
            directExplanation:
              'It produces the right answer, but by failing to swap `blockIdx.x`/`blockIdx.y` and index `tile[threadIdx.x][threadIdx.y]`, it writes with stride `rows` and remains just as uncoalesced as the naive kernel.',
            retestQuestion:
              'Which exact pair of indices—on `tile` and on `out`—turns the store phase back into stride-1 coalesced writes?',
          },
        ],
      },
      {
        id: 'bank-conflicts',
        name: 'Shared Memory Bank-Conflict Arithmetic',
        shortGoal: 'Prove mod-32 bank conflict elimination via +1 padding and handle wider element types.',
        diagnosticProbe: {
          id: 'cct-bc-diag',
          kind: 'diagnostic',
          question:
            'With 32 shared-memory banks (4 bytes wide), how many ways do threads conflict when a warp reads column `0` of `__shared__ float tile[32][32]` via `tile[threadIdx.x][0]`?',
          expectedConcepts: ['32-way', 'bank 0', 'stride 32', 'mod 32', 'serial'],
          contradictionProbe:
            'What is `(r * 32 + 0) mod 32` for every row `r` from 0 to 31?',
          devilsAdvocateFollowup:
            'When `threadIdx.y` varies across a warp instead of `threadIdx.x` (Wait: in a 32×32 block, which coordinate varies across lanes 0..31 of a single warp)?',
          directExplanation:
            'Because row stride is 32 floats, `(r * 32 + c) mod 32 == c` for every row `r`. All 32 lanes of a warp hit the exact same bank, causing a 32-way bank conflict that serializes the read into 32 separate cycles.',
          retestQuestion:
            'How many ways of bank conflict would occur if the tile were `__shared__ float tile[32][34]` instead of `[32][33]`?',
        },
        drills: [
          {
            id: 'cct-bc-d1',
            kind: 'explain_why',
            question:
              'Can you prove in one line of modular arithmetic why `__shared__ float tile[32][33]` completely eliminates column bank conflicts for a 32-thread warp?',
            expectedConcepts: ['33', '1 mod 32', 'gcd', 'coprime', 'bijection', 'distinct'],
            contradictionProbe:
              'As `r` steps from `0` to `31`, what sequence of residues does `(r * 33 + c) mod 32` trace out?',
            devilsAdvocateFollowup:
              'Would padding by `+3` (`[32][35]`) also eliminate all 32-way conflicts, and why do people still prefer `+1`?',
            directExplanation:
              'Because `33 ≡ 1 (mod 32)` (and `gcd(33, 32) = 1`), stepping down a column increments the bank index by `1 mod 32`, forming a bijection from lanes `0..31` to banks `0..31`. Any odd padding also gives `gcd(stride, 32) = 1`, while `+1` minimizes wasted shared memory.',
            retestQuestion:
              'Why does padding by `+2` (`[32][34]`) fail to reach zero conflicts for 32-bit floats?',
          },
          {
            id: 'cct-bc-d2',
            kind: 'predict',
            question:
              'If you switch `tile` from `float` (4B) to `double` (8B) and keep `[32][33]`, how does bank conflict behavior change?',
            expectedConcepts: ['64-bit', '8 bytes', 'two-phase', 'double', 'stride', '33'],
            contradictionProbe:
              'In 64-bit shared memory mode on modern NVIDIA GPUs, how many bytes wide is each bank access per phase across a 16-lane half-warp?',
            devilsAdvocateFollowup:
              'Wait—what if you transpose `float4` (16B) elements instead: does `+1` padding eliminate conflicts in the same way?',
            directExplanation:
              'Modern GPUs support 8-byte bank modes that serve 64-bit accesses in two conflict-free phases, and `33` remains coprime to 32. However, for 16-byte `float4` structs, each element spans 4 consecutive banks and padding math must align to the 128B transaction width.',
            retestQuestion:
              'When using a block of `32 × 8` threads to transpose a `32 × 32` tile with a 4-iteration loop, does `tile[32][33]` still prevent bank conflicts on every iteration?',
          },
        ],
      },
      {
        id: 'sync-correctness',
        name: 'Barrier Synchronization & Hazards',
        shortGoal: 'Place `__syncthreads()` safely outside divergent control flow to eliminate RAW/WAR races.',
        diagnosticProbe: {
          id: 'cct-sc-diag',
          kind: 'diagnostic',
          question:
            'If you remove `__syncthreads()` between writing `tile[ty][tx]` and reading `tile[tx][ty]`, why can a 32×32 block return corrupted values even though all threads belong to the same block?',
          expectedConcepts: ['warp', 'independent', 'raw', 'race', 'stale', 'uninitialized'],
          contradictionProbe:
            'In a 32×32 block there are 32 warps—are all 32 warps guaranteed to run in lockstep on the SM?',
          devilsAdvocateFollowup:
            'If you shrink the block to a single warp (`32 × 1`), could you skip `__syncthreads()` safely?',
          directExplanation:
            'Warps execute asynchronously and independently. Without `__syncthreads()`, a fast warp can read `tile[tx][ty]` written by another warp before that slower warp has stored into shared memory, causing a read-after-write race.',
          retestQuestion:
            'Why does a single 32×32 transpose without a loop need only one `__syncthreads()`, whereas a looping transpose reusing `tile` needs two?',
        },
        drills: [
          {
            id: 'cct-sc-d1',
            kind: 'find_flaw',
            question:
              'A student puts `__syncthreads()` inside `if (x < cols && y < rows) { tile[ty][tx] = in[...]; __syncthreads(); }`—what happens on the right/bottom edge tiles of a `500 × 500` matrix?',
            expectedConcepts: ['deadlock', 'hang', 'undefined behavior', 'uniform', 'barrier', 'divergent'],
            contradictionProbe:
              'On a partial edge tile, do the threads with `x >= cols` ever reach that `__syncthreads()` barrier?',
            devilsAdvocateFollowup:
              'If the matrix happens to be `512 × 512`, why does this deadlock bug stay completely invisible during testing?',
            directExplanation:
              '`__syncthreads()` requires every non-exited thread in the CTA to execute the same barrier. Putting it inside a per-thread bounds guard causes deadlock or undefined behavior on partial tiles where some threads skip the `if` branch.',
            retestQuestion:
              'Where exactly must the `if (x < cols && y < rows)` guard close relative to `__syncthreads()`?',
          },
          {
            id: 'cct-sc-d2',
            kind: 'predict',
            question:
              'Suppose a `32 × 8` block loops 4 times with `for (int j = 0; j < TILE; j += 8)` using a single `tile[32][33]` to process multiple rows per block—what breaks if there is no `__syncthreads()` at the end of the loop body?',
            expectedConcepts: ['war', 'overwrite', 'race', 'next iteration', 'stale'],
            contradictionProbe:
              'When warp 0 finishes reading `tile` for the first tile and starts loading the next iteration, what might warp 7 still be reading?',
            devilsAdvocateFollowup:
              'How could you fix the hazard by double-buffering `tile` instead of adding a second barrier?',
            directExplanation:
              'Without a trailing barrier (or separate buffer), fast warps advance to loading the next tile and overwrite `tile[ty][tx]` while slow warps are still reading the previous tile—a write-after-read (WAR) race.',
            retestQuestion:
              'If you load an entire `32 × 32` tile using a `32 × 8` block (each thread loads 4 rows) and only read it once after the load loop finishes, how many `__syncthreads()` calls do you actually need?',
          },
        ],
      },
      {
        id: 'boundary-swizzle',
        name: 'Non-Square Bounds & Diagonal Partitioning',
        shortGoal: 'Verify distinct load/store bounds on rectangular matrices and reason about L2 partition camping.',
        diagnosticProbe: {
          id: 'cct-bs-diag',
          kind: 'diagnostic',
          question:
            'For a rectangular matrix with `rows = 100` and `cols = 500`, why must the load guard check `(x < cols && y < rows)` while the store guard checks `(x_out < rows && y_out < cols)`?',
          expectedConcepts: ['swapped', 'dimensions', 'cols x rows', 'rows x cols', 'out of bounds'],
          contradictionProbe:
            'In the output matrix `out` of shape `cols × rows`, what is the valid range of column index `x_out`?',
          devilsAdvocateFollowup:
            'If someone reuses `if (x < cols && y < rows)` for the store phase, which exact elements of a `100 × 500` matrix get dropped or corrupted?',
          directExplanation:
            'The input is `rows × cols` (`y` in `[0, rows)`, `x` in `[0, cols)`), while the transposed output is `cols × rows` (`y_out` in `[0, cols)`, `x_out` in `[0, rows)`). Reusing the input guard skips valid transposed cells and writes past row/column bounds.',
          retestQuestion:
            'When `x = 120, y = 10` is a valid load position in a `100 × 500` matrix, what are its exact output `(y_out, x_out)` coordinates after the block swap?',
        },
        drills: [
          {
            id: 'cct-bs-d1',
            kind: 'apply',
            question:
              'Given `rows = 100`, `cols = 500`, and `TILE = 32`, is it ever possible for a thread to skip the load guard yet still execute a valid store guard?',
            expectedConcepts: ['yes', 'transposed coordinate', 'different cell', 'x_out', 'y_out'],
            contradictionProbe:
              'Can you compare the cell loaded at `tile[threadIdx.y][threadIdx.x]` with the cell stored from `tile[threadIdx.x][threadIdx.y]` inside a partial corner tile?',
            devilsAdvocateFollowup:
              'Does that mean you can read an uninitialized garbage float from `tile[threadIdx.x][threadIdx.y]` when the store guard passes?',
            directExplanation:
              'Yes! Within a partial tile, thread `(ty, tx)` loads cell `(ty, tx)` but stores cell `(tx, ty)`, so a thread out-of-bounds during the load can still be responsible for storing a valid element loaded by thread `(tx, ty)`. That is why load and store guards must be independent.',
            retestQuestion:
              'If a thread loads nothing because `(x, y)` is out of bounds, which thread guaranteed that `tile[tx][ty]` was properly populated before the store?',
          },
          {
            id: 'cct-bs-d2',
            kind: 'explain_why',
            question:
              'On large power-of-2 square matrices (e.g., `4096 × 4096`), why can a coalesced conflict-free shared-memory transpose still drop bandwidth unless block scheduling is swizzled diagonally?',
            expectedConcepts: ['partition camping', 'dram', 'l2', 'channel', 'power of two', 'swizzle'],
            contradictionProbe:
              'When consecutive blocks along `blockIdx.x` write to transposed columns of a power-of-2 stride matrix, which DRAM/L2 memory partitions do they all hit simultaneously?',
            devilsAdvocateFollowup:
              'If you keep the exact same kernel body and only remap `blockIdx.x` and `blockIdx.y` diagonally, why does effective HBM throughput jump?',
            directExplanation:
              'Power-of-2 matrix strides alias rows in the same column onto the same DRAM/L2 memory controller partitions ("partition camping"), causing queueing stalls. Diagonal block coordinate remapping spreads simultaneous reads and writes evenly across all memory partitions.',
            retestQuestion:
              'Can you write the intuition for why a matrix of width `4096` suffers worse partition camping than a matrix of width `4097`?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'cct-final-1',
        kind: 'final_integrative',
        question:
          'You change `TILE` from `32` to `16` and keep `__shared__ float tile[16][17]`—is `tile[tx][ty]` still completely bank-conflict-free for a 32-thread warp spanning 2 rows of 16 threads each?',
        expectedConcepts: ['2-way', 'conflict', 'lane 0', 'lane 31', '15 * 17 + 1', 'mod 32', 'two rows'],
        contradictionProbe:
          'Can you check `(r * 17 + c) mod 32` for lane 0 (`r=0, c=0`) versus lane 31 (`r=15, c=1`)?',
        devilsAdvocateFollowup:
          'What about global memory coalescing when `TILE = 16` instead of `32`—does a 32-thread warp still fetch one contiguous 128-byte row?',
        directExplanation:
          'Surprisingly, no—it has a 2-way bank conflict between lane 0 (`r=0, c=0 -> bank 0`) and lane 31 (`r=15, c=1 -> 15*17 + 1 = 256 ≡ 0 mod 32`). Globally, a 32-thread warp also splits across two disjoint 64-byte rows (still aligned to two 32B sectors each, so coalescing stays decent, though `TILE = 32` is cleaner).',
        retestQuestion:
          'What padding width `P` in `tile[16][P]` avoids a collision between `c=0` (`r=0..15`) and `c=1` (`r=0..15`)?',
      },
      {
        id: 'cct-final-2',
        kind: 'final_integrative',
        question:
          'A teammate writes a non-square transpose of shape `(R, C)` with `tile[32][33]`, one `__syncthreads()`, and passes all tests on square `128 × 128` inputs—which two distinct bugs could still hide until tested on `(R=100, C=500)`?',
        expectedConcepts: ['swapped bounds', 'grid dimensions', 'deadlock', 'syncthreads inside if', 'x_out', 'y_out'],
        contradictionProbe:
          'Which assumptions are accidentally true whenever `R == C` and `R % 32 == 0`?',
        devilsAdvocateFollowup:
          'Which of those bugs triggers a silent wrong answer versus an infinite GPU hang?',
        directExplanation:
          'Square multiples of 32 hide (1) swapped `gridDim.x`/`gridDim.y`, (2) unswapped `rows`/`cols` in the output bounds check, (3) `out[y_out * cols + x_out]` instead of `out[y_out * rows + x_out]`, and (4) placing `__syncthreads()` inside a bounds guard (which hangs/deadlocks on partial tiles).',
        retestQuestion:
          'Can you design the smallest single test shape `(R, C)` that simultaneously catches all four of those bugs?',
      },
    ],
  },

  'cuda-warp-reduce': {
    problemId: 'cuda-warp-reduce',
    topicTitle: 'Warp-Level Parallel Reduction with __shfl_down_sync',
    coreMentalModel:
      'Five register-to-register butterfly shuffle steps (16, 8, 4, 2, 1) fold a 32-lane warp into lane 0 with zero shared memory; only warp leaders touch SMEM before warp 0 finishes the block reduction.',
    subskills: [
      {
        id: 'warp-shuffle-mechanics',
        name: 'Warp Shuffle Down Mechanics',
        shortGoal: 'Trace register exchange across offsets 16 -> 8 -> 4 -> 2 -> 1 and identify where the valid sum lives.',
        diagnosticProbe: {
          id: 'cwr-ws-diag',
          kind: 'diagnostic',
          question:
            'After running `__shfl_down_sync(0xffffffff, val, offset)` for `offset = 16, 8, 4, 2, 1`, which lane(s) hold the complete sum of all 32 lanes?',
          expectedConcepts: ['lane 0', 'only lane 0', 'partial', 'upper lanes'],
          contradictionProbe:
            'In step `offset = 16`, lane 17 reads from lane `17 + 16 = 33`, which does not exist—what happens to lane 17’s value?',
          devilsAdvocateFollowup:
            'If every thread in the warp needs the total sum (not just lane 0), which single intrinsic change eliminates broadcasting through shared memory?',
          directExplanation:
            'Only lane 0 holds the exact sum of all 32 lanes. Upper lanes clamp/retain their own value when `lane + offset >= 32` and therefore hold incomplete partials. To leave the total in every lane, use `__shfl_xor_sync` (butterfly all-reduce) instead.',
          retestQuestion:
            'After just the first two iterations (`offset = 16`, then `offset = 8`), which source lanes have been summed into lane 0?',
        },
        drills: [
          {
            id: 'cwr-ws-d1',
            kind: 'predict',
            question:
              'If every lane starts with `val = 1.0f`, what exact values do lane 0 and lane 16 hold right after `offset = 16`, and then after all 5 steps complete?',
            expectedConcepts: ['2', '1', '32', '16', 'upper half'],
            contradictionProbe:
              'At `offset = 16`, lane 0 adds lane 16, while lane 16 tries to read nonexistent lane 32 (so it keeps its own value)—what does lane 16 hold after all 5 steps?',
            devilsAdvocateFollowup:
              'Wait—what happens if you run the loop starting at `offset = 32` instead of `offset = 16`?',
            directExplanation:
              'After `offset = 16`, lane 0 holds `2.0f` while lane 16 retains `1.0f`. After all 5 steps, lane 0 holds the complete sum `32.0f`, while lane 16 has summed only lanes `16..31` (`16.0f`) because it can never read past lane 31.',
            retestQuestion:
              'With `offset = 16, 8, 4, 2, 1`, why can you also run the loop in reverse order (`1, 2, 4, 8, 16`) and still get the exact sum in lane 0?',
          },
          {
            id: 'cwr-ws-d2',
            kind: 'explain_why',
            question:
              'Why is a 5-step register shuffle reduction faster than a classic 5-step shared-memory tree reduction inside a block?',
            expectedConcepts: ['register', 'shared memory', 'syncthreads', 'barrier', 'bank', 'latency'],
            contradictionProbe:
              'In a classic shared-memory tree reduction, how many shared-memory reads/writes and `__syncthreads()` barriers occur inside the warp-reduction phase?',
            devilsAdvocateFollowup:
              'When does a warp-shuffle reduction NOT save any shared memory traffic at all?',
            directExplanation:
              'Warp shuffles exchange values directly between thread registers inside the warp in a few cycles without touching shared-memory banks or executing `__syncthreads()` barriers. Only the single warp-leader partial per 32 threads ever hits SMEM.',
            retestQuestion:
              'If a block has 1024 threads (32 warps), how many shared-memory writes occur in the shuffle-based block reduction versus a naive shared-memory tree?',
          },
        ],
      },
      {
        id: 'mask-and-divergence',
        name: 'Active Mask & Divergence Safety',
        shortGoal: 'Keep warp shuffles deadlock-free under Volta+ Independent Thread Scheduling and pad inactive lanes.',
        diagnosticProbe: {
          id: 'cwr-md-diag',
          kind: 'diagnostic',
          question:
            'Why does putting `if (idx < n) { val = warp_reduce_sum(val); }` hang or produce undefined behavior on the tail warp under Volta+ GPUs?',
          expectedConcepts: ['0xffffffff', 'mask', 'deadlock', 'hang', 'uniform', 'independent thread scheduling'],
          contradictionProbe:
            'When `mask` is `0xffffffff`, which lanes does `__shfl_down_sync` wait for before proceeding?',
          devilsAdvocateFollowup:
            'If you change the mask from `0xffffffff` to `__activemask()` inside that branch, why might your sum still be subtly wrong if inactive lanes were skipped before loading?',
          directExplanation:
            'With `0xffffffff`, hardware expects all 32 lanes to converge on the shuffle instruction. Under Volta+ Independent Thread Scheduling, placing it inside a lane-divergent `if (idx < n)` violates the mask contract and can deadlock or read stale lane values.',
          retestQuestion:
            'How do you initialize `val` for out-of-bounds lanes so all 32 lanes can safely enter `warp_reduce_sum` uniformly?',
        },
        drills: [
          {
            id: 'cwr-md-d1',
            kind: 'find_flaw',
            question:
              'For a warp-level `max` reduction instead of `sum`, a developer copies `float val = (idx < n) ? in[idx] : 0.0f;`—on what input array does this silently return the wrong answer?',
            expectedConcepts: ['negative', 'identity', '-infinity', '-flt_max', '0.0f'],
            contradictionProbe:
              'What does `max(-5.0f, -2.0f, 0.0f)` evaluate to when every real element in the tail block is negative?',
            devilsAdvocateFollowup:
              'What is the neutral identity element for a product reduction or bitwise AND reduction?',
            directExplanation:
              'Out-of-bounds lanes must be padded with the reduction’s identity element: `0.0f` for sum, `-INFINITY` for max, `+INFINITY` for min. Padding a max reduction with `0.0f` corrupts any input whose true maximum is negative.',
            retestQuestion:
              'If you implement `block_reduce_min`, what exact sentinel value must replace `0.0f` for inactive lanes?',
          },
          {
            id: 'cwr-md-d2',
            kind: 'explain_why',
            question:
              'Why is a partial warp’s `lane + offset` read safe even if you only intend to use lane 0’s answer when all lanes participate with identity `0.0f`?',
            expectedConcepts: ['uniform', 'identity', '0.0f', 'defined', 'participate'],
            contradictionProbe:
              'If all 32 lanes execute `__shfl_down_sync(0xffffffff, ...)` with out-of-bounds lanes holding `0.0f`, can adding `0.0f` alter the sum in lane 0?',
            devilsAdvocateFollowup:
              'Wait—what if one out-of-bounds lane accidentally contained an uninitialized `NaN` instead of `0.0f`?',
            directExplanation:
              'Because all 32 lanes converge on the shuffle and out-of-bounds lanes hold the exact additive identity `0.0f`, every lane’s value is well-defined and never introduces `NaN` or corrupts lane 0. Even a single uninitialized `NaN` propagates into lane 0.',
            retestQuestion:
              'If `0.0f * x` is used instead of a ternary guard to zero out `in[idx]` when `idx >= n`, why can that still fail?',
          },
        ],
      },
      {
        id: 'two-level-hierarchy',
        name: 'Two-Level Block Reduction Handoff',
        shortGoal: 'Compose warp partials into a block sum cleanly using `warp_sums[32]` and warp 0.',
        diagnosticProbe: {
          id: 'cwr-tl-diag',
          kind: 'diagnostic',
          question:
            'Why is `float warp_sums[32]` always large enough for ANY legal CUDA thread block size?',
          expectedConcepts: ['1024', '32 warps', 'blockdim.x', 'maximum', '32 * 32'],
          contradictionProbe:
            'What is the maximum number of threads allowed in a single CUDA thread block across all NVIDIA architectures?',
          devilsAdvocateFollowup:
            'If a block only has `blockDim.x = 128` (4 warps), what lives inside `warp_sums[4..31]` when warp 0 runs the final reduction?',
          directExplanation:
            'CUDA caps threads per block at 1024, which is at most `1024 / 32 = 32` warps. Therefore `warp_sums[32]` holds every possible warp leader, and a single second warp-shuffle in warp 0 always finishes the block.',
          retestQuestion:
            'If `blockDim.x` is not a multiple of 32 (say `blockDim.x = 100`), how many warps are active and what is `(blockDim.x + 31) >> 5`?',
        },
        drills: [
          {
            id: 'cwr-tl-d1',
            kind: 'find_flaw',
            question:
              'In the second phase, a student writes `val = warp_sums[lane]; if (warp_id == 0) val = warp_reduce_sum(val);` without checking `tid < num_warps`—what goes wrong when `blockDim.x = 256`?',
            expectedConcepts: ['uninitialized', 'garbage', 'nan', '8 warps', 'zero pad', 'num_warps'],
            contradictionProbe:
              'When `blockDim.x = 256` (8 warps), which entries of `warp_sums[0..31]` were actually written by lane 0 of each warp?',
            devilsAdvocateFollowup:
              'Why is it safe for lanes `8..31` of warp 0 to execute `warp_reduce_sum` once they are explicitly loaded as `0.0f`?',
            directExplanation:
              'Only `warp_sums[0..7]` are initialized; lanes `8..31` read uninitialized shared memory (garbage or `NaN`), corrupting the final sum. Guarding `(tid < num_warps) ? warp_sums[lane] : 0.0f` zero-pads unused slots cleanly.',
            retestQuestion:
              'If you zero-initialize `warp_sums[tid] = 0.0f` before the kernel instead, would you still need `__syncthreads()` before warp 0 reads it?',
          },
          {
            id: 'cwr-tl-d2',
            kind: 'find_flaw',
            question:
              'Why does omitting `if (lane == 0)` and letting all 32 lanes of a warp write `warp_sums[warp_id] = val` introduce both a race and wrong value?',
            expectedConcepts: ['only lane 0', 'overwrite', 'non-deterministic', 'partial', 'race'],
            contradictionProbe:
              'Remember earlier: do lanes `1..31` hold the complete warp sum after `__shfl_down_sync`?',
            devilsAdvocateFollowup:
              'Even if all 32 lanes held the same value via `__shfl_xor_sync`, why is having all 32 lanes write `warp_sums[warp_id]` still worse than `if (lane == 0)`?',
            directExplanation:
              'Lanes `1..31` hold incomplete partial sums, so letting them write `warp_sums[warp_id]` creates a write-write race that overwrites lane 0’s true total with garbage. Even with identical values, redundant writes serialize traffic to one SMEM bank.',
            retestQuestion:
              'Why does `if (tid == 0) atomicAdd(out, val);` at the very end avoid that same problem when flushing to global memory?',
          },
        ],
      },
      {
        id: 'atomics-and-precision',
        name: 'Atomic Contention & Floating-Point Accuracy',
        shortGoal: 'Minimize global atomic traffic and explain non-associative floating-point error bounds.',
        diagnosticProbe: {
          id: 'cwr-ap-diag',
          kind: 'diagnostic',
          question:
            'Why do we reduce down to one `atomicAdd` per block instead of calling `atomicAdd(out, in[idx])` directly from every thread?',
          expectedConcepts: ['contention', 'serial', 'memory controller', 'throughput', 'grid size'],
          contradictionProbe:
            'If 10 million threads all execute `atomicAdd` on the single address `out[0]`, how many additions can complete concurrently on that cache line?',
          devilsAdvocateFollowup:
            'When `gridDim.x` itself is huge (say 500,000 blocks), could block-level `atomicAdd` still become a bottleneck, and what grid-stride trick cuts it to a constant?',
          directExplanation:
            'All atomics targeting a single address serialize on the L2 cache slice owning `out[0]`. Folding each block first reduces atomic traffic by `blockDim.x` (256–1024×), and a grid-stride loop caps blocks near SM occupancy.',
          retestQuestion:
            'What must the host do to `out[0]` before launching `block_reduce_sum_kernel` on every call?',
        },
        drills: [
          {
            id: 'cwr-ap-d1',
            kind: 'explain_why',
            question:
              'Why can running `block_reduce_sum_kernel` twice on the exact same fp32 input array return slightly different least-significant bits?',
            expectedConcepts: ['non-associative', 'atomicadd', 'order', 'block scheduling', 'rounding', 'nondeterministic'],
            contradictionProbe:
              'In IEEE-754 fp32, is `(a + b) + c` always bit-identical to `a + (b + c)`?',
            devilsAdvocateFollowup:
              'How would you make a multi-block GPU sum reduction 100% bit-deterministic across runs?',
            directExplanation:
              'Floating-point addition is non-associative, and blocks reach `atomicAdd(out, val)` in nondeterministic hardware scheduling order. For bit-deterministic output, write one partial sum per block to an array and run a fixed-order second reduction kernel.',
            retestQuestion:
              'Why does pairwise tree reduction usually have dramatically lower numerical error (`O(ε√log N)`) than sequential summation (`O(εN)`)?',
          },
          {
            id: 'cwr-ap-d2',
            kind: 'predict',
            question:
              'Suppose you sum `1e8` copies of `1.0f` sequentially on CPU in fp32 versus with a GPU warp/block tree reduction—which answer is closer to `100,000,000.0` and why?',
            expectedConcepts: ['tree', '16,777,216', '2^24', 'mantissa', 'stagnat', 'precision', 'gpu'],
            contradictionProbe:
              'In IEEE-754 fp32 (24 bits of significand), what does `16777216.0f + 1.0f` evaluate to?',
            devilsAdvocateFollowup:
              'Does a tree reduction stay exact if every block still feeds into a single sequential `atomicAdd` in fp32?',
            directExplanation:
              'A sequential fp32 sum stalls completely at `2^24 = 16,777,216.0f` because `1.0f` drops below half an ULP! Tree reduction sums roughly equal magnitudes together, preserving accuracy far beyond `2^24`—unless you accumulate the final block sums in fp64 or Kahan summation.',
            retestQuestion:
              'If you run a grid-stride loop inside each thread before reducing, how does accumulating into a `double` register fix the `1.0f` stagnation bug for fp32 inputs?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'cwr-final-1',
        kind: 'final_integrative',
        question:
          'How do you adapt `block_reduce_sum_kernel` to compute both `sum` and `max` of a vector containing arbitrary negative numbers in a single global memory pass without deadlocking partial warps?',
        expectedConcepts: ['pair', 'identity', '-infinity', '0.0f', 'uniform', 'shfl_down_sync', 'two reductions'],
        contradictionProbe:
          'What distinct identity value must lane padding use for the `sum` component versus the `max` component when `idx >= n`?',
        devilsAdvocateFollowup:
          'If you need to flush both `max` and `sum` globally across blocks, why can’t you safely use `atomicAdd` for the max—and what happens when `atomicMax` is called on raw float bits for negative numbers?',
        directExplanation:
          'Load each element once uniformly, pad out-of-bounds lanes with `(sum=0.0f, max=-INFINITY)`, shuffle both fields down with `0xffffffff`, hand off per-warp pairs via SMEM, and reduce in warp 0. Globally, `atomicMax` requires an ordered-int bit flip for negative floats or a CAS loop (`atomicCAS`).',
        retestQuestion:
          'Why does interpreting negative IEEE-754 float bits directly as signed `int` invert their ordering under `atomicMax`?',
      },
      {
        id: 'cwr-final-2',
        kind: 'final_integrative',
        question:
          'You profile `block_reduce_sum_kernel` on 100M floats and launch 390,625 blocks of 256 threads, seeing heavy L2 atomic stalls—what single structural change cuts atomic calls by ~1000× while improving load latency hiding?',
        expectedConcepts: ['grid-stride', 'fixed grid', 'occupancy', 'register', 'loop', 'ilp'],
        contradictionProbe:
          'If each thread sums 256 elements in a register loop before invoking `warp_reduce_sum`, how many blocks need to launch?',
        devilsAdvocateFollowup:
          'At what point does shrinking the grid too far actually hurt bandwidth by leaving SMs idle?',
        directExplanation:
          'Use a grid-stride loop sized to saturate GPU occupancy (e.g. a few blocks per SM, ~500–2000 blocks total). Each thread accumulates many elements into registers (hiding HBM latency with ILP) before a single warp/block reduction and `atomicAdd`, slashes atomic traffic by ~1000×.',
        retestQuestion:
          'In a grid-stride loop with `stride = gridDim.x * blockDim.x`, why does every warp access remain fully coalesced on every loop iteration?',
      },
    ],
  },

  'cuda-tiled-gemm': {
    problemId: 'cuda-tiled-gemm',
    topicTitle: 'Shared-Memory Tiled Matrix Multiplication (SGEMM)',
    coreMentalModel:
      'Looping over K in TILE×TILE chunks cached in SRAM turns naive global-memory GEMM into an arithmetic-intensity-boosted kernel (T/4 FLOP/byte), guarded by two `__syncthreads()` barriers per K-tile.',
    subskills: [
      {
        id: 'tile-arithmetic-intensity',
        name: 'Tiling & Arithmetic Intensity Boost',
        shortGoal: 'Derive the exact factor-of-T data reuse and compute arithmetic intensity from SRAM tiling.',
        diagnosticProbe: {
          id: 'ctg-ai-diag',
          kind: 'diagnostic',
          question:
            'In naive global-memory SGEMM, each thread loads 2 floats (8B) per FMA (2 FLOPs)—how does caching a `T × T` tile in shared memory transform FLOP/byte?',
          expectedConcepts: ['t/4', 'reuse', 't times', '2 * t^3', '8 * t^2', 'compute-bound'],
          contradictionProbe:
            'In one K-tile phase of size `T`, how many total FMAs execute across the `T × T` threads versus how many floats are loaded into `As` and `Bs` combined?',
          devilsAdvocateFollowup:
            'If larger `TILE` always increases arithmetic intensity, why can’t you just set `TILE = 128` with one output element per thread?',
          directExplanation:
            'One K-tile performs `2 * T^3` FLOPs (`T^2` outputs × `T` multiply-adds) while loading `2 * T^2` floats (`8 * T^2` bytes), yielding `T / 4` FLOP/byte—a `T×` reuse boost over naive GEMM (`0.25` FLOP/byte). Block thread limits (1024) and SMEM capacity cap `TILE` at 32 for 1-element-per-thread kernels.',
          retestQuestion:
            'To exceed an RTX 4090 ridge point of ~50 FLOP/byte, what minimum effective tile reuse factor `T` would a kernel need?',
        },
        drills: [
          {
            id: 'ctg-ai-d1',
            kind: 'predict',
            question:
              'Between `TILE = 16` and `TILE = 32`, how much does total global-memory read traffic drop for multiplying two `2048 × 2048` matrices?',
            expectedConcepts: ['2x', 'half', 'halves', 'inverse', 'reuse'],
            contradictionProbe:
              'Global loads of `A` and `B` scale inversely with `TILE`—when `TILE` doubles from 16 to 32, how many times is each element of `A` loaded across the whole grid?',
            devilsAdvocateFollowup:
              'Why might `TILE = 32` (1024 threads/block) sometimes run SLOWER than `TILE = 16` (256 threads/block) on an SM with limited registers?',
            directExplanation:
              'Doubling `TILE` from 16 to 32 halves total global-memory read traffic (2× fewer redundant loads of `A` and `B`). However, 1024 threads/block can reduce occupancy flexibility or hit register/SMEM limits, making multi-output register tiling (`16×16` threads computing `64×64` outputs) strictly superior.',
            retestQuestion:
              'For a `16 × 16` thread block computing a `64 × 64` output tile (4×4 outputs per thread), how many FLOPs occur per shared-memory load of `As` and `Bs`?',
          },
          {
            id: 'ctg-ai-d2',
            kind: 'explain_why',
            question:
              'Why does `float acc = 0.0f` stay in a per-thread register across all `num_tiles` iterations instead of writing `C[row * N + col] += ...` inside the K-loop?',
            expectedConcepts: ['register', 'hbm', 'write', 'bandwidth', 'round-trip', 'accumulator'],
            contradictionProbe:
              'If you wrote to `C` inside the K-loop for `K = 4096, TILE = 16`, how many extra global read-modify-write trips would every output element incur?',
            devilsAdvocateFollowup:
              'When using `Split-K` parallelization across blocks, why do you temporarily give up writing `C` only once?',
            directExplanation:
              'Keeping `acc` in a thread-private register performs zero HBM traffic during the K-loop; `C` is written exactly once after all tiles finish. Updating `C` per tile would add `2 * (K / TILE)` wasted global memory transfers per output.',
            retestQuestion:
              'How many bytes of global traffic does writing `C` cost relative to loading `A` and `B` when `M = N = K = 4096` and `TILE = 32`?',
          },
        ],
      },
      {
        id: 'cooperative-loading',
        name: 'Cooperative Tile Loading & Zero-Padding',
        shortGoal: 'Map coalesced global loads into As/Bs and zero-pad non-multiple dimensions cleanly.',
        diagnosticProbe: {
          id: 'ctg-cl-diag',
          kind: 'diagnostic',
          question:
            'Why must out-of-bounds threads store `0.0f` into `As[ty][tx]` and `Bs[ty][tx]` instead of simply skipping the write?',
          expectedConcepts: ['zero', '0.0f', 'uninitialized', 'garbage', 'nan', 'inner loop', 'dot product'],
          contradictionProbe:
            'The inner dot product always loops `k = 0..TILE-1`—if thread `(ty, tx)` skipped writing `Bs[k][tx]` when `b_row >= K`, what value would another thread read and multiply?',
          devilsAdvocateFollowup:
            'If `A` happens to contain `INFINITY` or `NaN` in a padded column—wait, why wouldn’t that happen if we pad with `0.0f` before reading?',
          directExplanation:
            'The inner loop sums all `TILE` entries unconditionally. Skipping the load leaves stale/uninitialized shared-memory values (possibly `NaN`) that corrupt valid output threads in the same row or column. Explicit `0.0f` padding guarantees out-of-bounds terms contribute zero.',
          retestQuestion:
            'If you check `if (k < K - t * TILE)` inside the inner loop instead of zero-padding, why is zero-padding during the load usually faster?',
        },
        drills: [
          {
            id: 'ctg-cl-d1',
            kind: 'explain_why',
            question:
              'In `As[ty][tx] = A[row * K + a_col]` and `Bs[ty][tx] = B[b_row * N + col]`, are both global loads coalesced along `threadIdx.x`?',
            expectedConcepts: ['yes', 'coalesced', 'threadidx.x', 'stride 1', 'a_col', 'col'],
            contradictionProbe:
              'As `threadIdx.x` increments by 1, by how many floats do `a_col = t * TILE + threadIdx.x` and `col = blockIdx.x * TILE + threadIdx.x` each advance?',
            devilsAdvocateFollowup:
              'What happens to coalescing of `A` if `A` is stored column-major instead of row-major while keeping the exact same load indexing?',
            directExplanation:
              'Yes—both `a_col` and `col` increment by 1 with `threadIdx.x`, giving stride-1 contiguous global loads for both `As` and `Bs` in row-major layout.',
            retestQuestion:
              'If matrix `B` were pre-transposed (`B^T` stored `N × K` row-major), how would you change the `Bs` load index to keep it coalesced?',
          },
          {
            id: 'ctg-cl-d2',
            kind: 'find_flaw',
            question:
              'A developer writes `int num_tiles = K / TILE;` for `M = N = K = 50` with `TILE = 16`—which exact elements of `C` become silently wrong?',
            expectedConcepts: ['tail', '48', '49', 'truncated', 'all', 'every element', 'missing'],
            contradictionProbe:
              'With `50 / 16 = 3`, what is the maximum `k` index ever multiplied into the dot product for ANY output element `C[row, col]`?',
            devilsAdvocateFollowup:
              'Wait—does that mean EVERY element of `C` is wrong, or only the last 2 rows and columns?',
            directExplanation:
              'Integer division gives `num_tiles = 3`, dropping columns `k = 48` and `49` across the entire reduction! Every single element of `C`—not just the edge rows/columns—is silently missing those last two inner-product terms.',
            retestQuestion:
              'What expression replaces `K / TILE`, and what bounds check stops tile `t = 3` from reading past `K = 50`?',
          },
        ],
      },
      {
        id: 'double-barrier-hazards',
        name: 'Double Barrier RAW/WAR Safety',
        shortGoal: 'Justify both `__syncthreads()` barriers per K-tile iteration and trace exact failure modes if either is removed.',
        diagnosticProbe: {
          id: 'ctg-db-diag',
          kind: 'diagnostic',
          question:
            'Why does the K-tile loop in tiled SGEMM strictly require TWO `__syncthreads()` barriers per iteration rather than just one?',
          expectedConcepts: ['raw', 'war', 'load before read', 'read before overwrite', 'next iteration', 'two'],
          contradictionProbe:
            'Label the two hazards between warp A and warp B: one happens inside iteration `t`, and the other happens across the boundary from iteration `t` to `t+1`—what are they?',
          devilsAdvocateFollowup:
            'If you remove only the SECOND `__syncthreads()` and run with `TILE = 16` on a small `64 × 64` matrix, why might your test occasionally pass by pure luck?',
          directExplanation:
            'The first barrier prevents RAW hazards (ensuring all threads finish loading `As`/`Bs` before anyone reads them). The second prevents WAR hazards (ensuring slow warps finish reading iteration `t`’s tiles before fast warps loop around and overwrite them for iteration `t+1`).',
          retestQuestion:
            'How does allocating two alternating sets of tiles (`As[2][TILE][TILE]`, `Bs[2][TILE][TILE]`) allow you to eliminate the second barrier per iteration?',
        },
        drills: [
          {
            id: 'ctg-db-d1',
            kind: 'find_flaw',
            question:
              'A student tries to optimize tiled SGEMM by adding `if (row >= M || col >= N) return;` at the top of the kernel—what catastrophic bug does this introduce?',
            expectedConcepts: ['deadlock', 'missing load', 'barrier', 'other threads', 'bs', 'as'],
            contradictionProbe:
              'Suppose thread `(ty, tx)` has `row >= M` so it returns early—does the rest of the block still need that thread to load an element of `Bs` for valid threads?',
            devilsAdvocateFollowup:
              'Even if you only guard `C[row * N + col] = acc` at the very end, why is exiting early before the K-loop doubly broken?',
            directExplanation:
              'Returning early causes both (1) missing cooperative loads into `As`/`Bs` that valid threads inside the same tile still depend on, and (2) barrier mismatch/deadlock at `__syncthreads()`. Only the final store `C[row * N + col] = acc` may be guarded.',
            retestQuestion:
              'On a `17 × 17 × 17` matrix with `TILE = 16`, why must thread `(row=17, col=0)` stay alive for the entire K-loop even though it writes nothing to `C`?',
          },
          {
            id: 'ctg-db-d2',
            kind: 'predict',
            question:
              'With double-buffered async copies (`cp.async` into `As[t%2]`), why do we overlap loading tile `t+1` with computing tile `t`?',
            expectedConcepts: ['latency hiding', 'overlap', 'pipeline', 'hbm', 'stall', 'double buffer'],
            contradictionProbe:
              'In single-buffered SGEMM, are the math units (CUDA/Tensor Cores) doing useful work while warps wait for global loads of tile `t` to arrive?',
            devilsAdvocateFollowup:
              'What is the cost of double-buffering (or multi-stage software pipelining) in terms of SMEM usage and SM occupancy?',
            directExplanation:
              'Software pipelining overlaps HBM load latency of tile `t+1` with ALU/Tensor Core execution on tile `t`, hiding memory stalls. The tradeoff is 2× (or N×) shared memory per block, which can limit concurrent CTAs per SM.',
            retestQuestion:
              'With 2-stage double buffering, how many tiles ahead are in flight at once, and what happens to `num_stages` if SRAM runs out?',
          },
        ],
      },
      {
        id: 'smem-banks-and-register-blocking',
        name: 'SMEM Broadcasts & Register Blocking',
        shortGoal: 'Analyze shared-memory bank conflicts inside the inner dot product and scale to 2D register tiles.',
        diagnosticProbe: {
          id: 'ctg-sb-diag',
          kind: 'diagnostic',
          question:
            'During `acc += As[threadIdx.y][k] * Bs[k][threadIdx.x]` with `TILE = 32`, do either the `As` read or the `Bs` read suffer shared-memory bank conflicts?',
          expectedConcepts: ['no', 'conflict-free', 'broadcast', 'distinct banks', 'same address'],
          contradictionProbe:
            'For a single warp (where `threadIdx.y` is constant and `threadIdx.x` runs `0..31`), how many distinct addresses are requested from `As[ty][k]` versus `Bs[k][tx]`?',
          devilsAdvocateFollowup:
            'Wait—what happens to `As[ty][k]` if `TILE = 16` so a single 32-thread warp spans two different values of `threadIdx.y`?',
          directExplanation:
            'For `TILE = 32`, `threadIdx.y` is constant within a warp, so all 32 lanes read the exact same address `As[ty][k]` (hardware multicast/broadcast: 0 conflicts) and 32 consecutive banks `Bs[k][0..31]` (0 conflicts)!',
          retestQuestion:
            'With `TILE = 16` (2 rows per warp), how many distinct addresses of `As[ty][k]` are requested by one warp in a single `k` step?',
        },
        drills: [
          {
            id: 'ctg-sb-d1',
            kind: 'explain_why',
            question:
              'Why is 2D register blocking (each thread computes an `8 × 8` micro-tile of `C`) the next big leap after basic shared-memory tiling?',
            expectedConcepts: ['smem bandwidth', 'register', 'reuse', 'fma', 'outer product', 'instruction'],
            contradictionProbe:
              'In basic `1 × 1` tiled SGEMM, how many shared-memory loads (`lds`) must execute for every single FMA (`ffma`) instruction?',
            devilsAdvocateFollowup:
              'If you load an 8-element column of `As` and an 8-element row of `Bs` into registers, how many FMAs do those 16 SMEM loads feed?',
            directExplanation:
              'Basic tiled SGEMM executes 2 SMEM loads per 1 FMA, bottlenecking on shared-memory bandwidth. Loading an `8`-vector from `As` and an `8`-vector from `Bs` performs an outer product of `64` FMAs from just `16` SMEM loads—an `8×` drop in SMEM pressure!',
            retestQuestion:
              'What hardware resource limit eventually prevents you from growing each thread’s micro-tile from `8 × 8` to `32 × 32`?',
          },
          {
            id: 'ctg-sb-d2',
            kind: 'apply',
            question:
              'What does `#pragma unroll` above `for (int k = 0; k < TILE; ++k)` accomplish inside the inner loop?',
            expectedConcepts: ['branch overhead', 'constant offset', 'ilp', 'pipeline', 'instruction'],
            contradictionProbe:
              'Without unrolling, how many loop-counter increments, comparisons, and branches run for every 16 multiply-adds?',
            devilsAdvocateFollowup:
              'When can over-aggressive loop unrolling actually hurt performance?',
            directExplanation:
              'Unrolling eliminates loop branch/counter overhead, turns `k` into compile-time constant shared-memory offsets, and lets NVCC interleave independent `As`/`Bs` loads with FMAs to boost instruction-level parallelism.',
            retestQuestion:
              'What is the key risk of putting `#pragma unroll` on the outer `num_tiles` loop instead of the fixed `TILE` inner loop?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ctg-final-1',
        kind: 'final_integrative',
        question:
          'You test tiled SGEMM on `M=100, N=70, K=50` with `TILE=16`—what exact invariants must hold on (a) `num_tiles`, (b) `As`/`Bs` padding, (c) `__syncthreads()` count, and (d) the final `C` store guard to guarantee zero bugs and zero deadlocks?',
        expectedConcepts: ['ceil', '0.0f', 'two', 'syncthreads', 'no early return', 'row < m', 'col < n'],
        contradictionProbe:
          'Which single thread coordinate mistake turns a non-square `M != N != K` test into an out-of-bounds read even when `num_tiles` is rounded up?',
        devilsAdvocateFollowup:
          'If `C` is accidentally written using `row * K + col` instead of `row * N + col`, why does every square test pass?',
        directExplanation:
          'Use `num_tiles = (K + TILE - 1) / TILE`, load `As` guarded by `(row < M && a_col < K)` else `0.0f` and `Bs` guarded by `(b_row < K && col < N)` else `0.0f`, keep ALL threads alive through both `__syncthreads()` barriers per K-tile, and guard only the final `C[row * N + col] = acc` write with `(row < M && col < N)`.',
        retestQuestion:
          'On `M=100, N=70, K=50`, which exact `t` iteration triggers the zero-padding branch on `As` even for `row = 0`?',
      },
      {
        id: 'ctg-final-2',
        kind: 'final_integrative',
        question:
          'Your tiled SGEMM runs correctly with `TILE = 32` but achieves only ~15% of GPU peak fp32 FLOP/s—what is the primary bottleneck and what combination of techniques bridges the gap to cuBLAS?',
        expectedConcepts: ['smem bandwidth', 'register blocking', 'double buffering', 'tensor core', 'bank', 'vectoriz'],
        contradictionProbe:
          'With 1 output element per thread, how does the ratio of SMEM loads to FMAs compare to the GPU’s SMEM-bandwidth-to-FLOP ratio?',
        devilsAdvocateFollowup:
          'If you add double buffering before adding register blocking, does it relieve the SMEM-load bottleneck?',
        directExplanation:
          'Basic tiled SGEMM is limited by 2 SMEM loads per FMA (low register reuse), single-buffered global-load stalls, and lack of vectorized (`float4`) loads. Bridging toward cuBLAS requires 2D register tiling (outer products), `float4` coalesced loads, software-pipelined async double buffering (`cp.async`), and bank-conflict-free layouts (or Tensor Cores).',
        retestQuestion:
          'Between `float4` global loads, 2D register tiling, and swizzled SMEM, which optimization directly multiplies FMAs per shared-memory load?',
      },
    ],
  },

  'cuda-fused-softmax': {
    problemId: 'cuda-fused-softmax',
    topicTitle: 'Online Block-Wise Fused Softmax Kernel',
    coreMentalModel:
      'Viewing `(m, d)` as a commutative monoid under Milakov-Gimelshein rescaling lets threads, warps, and blocks reduce max and sum-of-exp in a single HBM read pass—shrinking softmax to 2 total memory passes.',
    subskills: [
      {
        id: 'online-md-monoid',
        name: 'Online (m, d) Monoid & NaN Guard',
        shortGoal: 'Apply the associative merge rule cleanly and eliminate `(-inf) - (-inf) = NaN`.',
        diagnosticProbe: {
          id: 'cfs-mm-diag',
          kind: 'diagnostic',
          question:
            'Given two partial chunk summaries `(m1, d1)` and `(m2, d2)`, what exact formula merges them into a single exact `(m, d)` summary?',
          expectedConcepts: ['max', 'm1 - m', 'm2 - m', 'exp', 'd1', 'd2', 'rescale'],
          contradictionProbe:
            'If chunk 1 had max `m1 = 10` and chunk 2 had max `m2 = 12`, by what exact factor must `d1` be multiplied so every exponent shifts from `-10` to `-12`?',
          devilsAdvocateFollowup:
            'Wait—what happens in IEEE-754 floating point when you plug `a = {-inf, 0}` and `b = {-inf, 0}` straight into `a.d * expf(a.m - m)`?',
          directExplanation:
            '`m = fmaxf(a.m, b.m)` and `d = a.d * expf(a.m - m) + b.d * expf(b.m - m)`. Because `exp(x - m1) * exp(m1 - m) == exp(x - m)`, the merge is exact, associative, and commutative—provided you guard `m == -INFINITY` so `0 * exp(NaN)` never produces `NaN`.',
          retestQuestion:
            'If a single empty lane holds `{-INFINITY, 0.0f}` and merges with `{5.0f, 3.2f}`, what does `0.0f * expf(-INFINITY - 5.0f)` evaluate to?',
        },
        drills: [
          {
            id: 'cfs-mm-d1',
            kind: 'find_flaw',
            question:
              'A programmer writes `if (a.m == b.m) return {a.m, a.d + b.d};` and forgets to check for `-INFINITY` when `a.m != b.m`—wait, what happens for BOTH `{-inf, 0}` vs `{-inf, 0}` AND `{-inf, 0}` vs `{10, 1}`?',
            expectedConcepts: ['both -inf', 'nan', '0', 'safe', 'exp(-inf)', 'guard'],
            contradictionProbe:
              'Can you evaluate `-INFINITY - 10.0f` versus `-INFINITY - (-INFINITY)` in IEEE-754 arithmetic?',
            devilsAdvocateFollowup:
              'What happens if a whole row in a masked attention matrix consists purely of `-INFINITY`?',
            directExplanation:
              'When both are `-inf`, `a.m - m` is `NaN` unless explicitly bypassed (`if (isinf(m) && m < 0.0f) d = 0.0f` or `a.m == b.m` short-circuit). For `{-inf, 0}` merged with `{10, 1}`, `-inf - 10 = -inf`, `expf(-inf) = 0`, so `0 * 0 = 0` is safe—though checking `if (a.d == 0.0f) return b` also saves two `expf` calls.',
            retestQuestion:
              'Why is guarding `if (a.d == 0.0f) return b; if (b.d == 0.0f) return a;` strictly cleaner and faster than only checking `isinf(m)`?',
          },
          {
            id: 'cfs-mm-d2',
            kind: 'explain_why',
            question:
              'Why must `(m, d)` be merged together rather than reducing `m` first and keeping old `d` values untouched?',
            expectedConcepts: ['different reference', 'baseline', 'scale', 'exponent', 'mismatch'],
            contradictionProbe:
              'Thread 0 accumulated `d0 = sum(exp(x - 100))` while thread 1 accumulated `d1 = sum(exp(x - 102))`—can you add `d0 + d1` meaningfully?',
            devilsAdvocateFollowup:
              'What mathematical property of `combine_md` guarantees that reducing in a binary warp tree matches a left-to-right sequential scan?',
            directExplanation:
              'Adding denominators computed relative to different maxima mixes incompatible exponential scales. Merging `(m, d)` jointly rescales each side into the shared baseline `max(m1, m2)`—and associativity guarantees the tree matches the sequential pass.',
            retestQuestion:
              'Can you verify in one line of algebra that `combine_md(combine_md(A, B), C)` yields the exact same `(m, d)` as `combine_md(A, combine_md(B, C))`?',
          },
        ],
      },
      {
        id: 'warp-pair-shuffle',
        name: 'Warp-Level Pair Shuffle',
        shortGoal: 'Shuffle both fields of an `MD` struct cleanly without divergence or mismatched partner fields.',
        diagnosticProbe: {
          id: 'cfs-wp-diag',
          kind: 'diagnostic',
          question:
            'Inside `warp_reduce_md`, why must we shuffle BOTH `val.m` AND `val.d` from the exact same `offset` before calling `combine_md(val, other)`?',
          expectedConcepts: ['pair', 'same lane', 'corresponding', 'consistent', '0xffffffff'],
          contradictionProbe:
            'If `other.m` came from lane `i + 8` and `other.d` came from an unshuffled register, what baseline would `other.d` actually correspond to?',
          devilsAdvocateFollowup:
            'In CUDA, what happens if `cols < 32` (so lanes `cols..31` never enter the strided loop at all)?',
          directExplanation:
            '`other.m` and `other.d` form one atomic summary belonging to the partner lane `lane + offset`. Both must be shuffled with `__shfl_down_sync(0xffffffff, ...)` so `combine_md` rescales the matching denominator. When `cols < 32`, inactive lanes keep the identity `{-INFINITY, 0.0f}` and merge harmlessly.',
          retestQuestion:
            'Can `__shfl_down_sync` accept a `struct MD` directly, or must you shuffle its 32-bit fields separately (or pack into 64-bit)?',
        },
        drills: [
          {
            id: 'cfs-wp-d1',
            kind: 'find_flaw',
            question:
              'A developer writes `float other_m = __shfl_down_sync(0xffffffff, val.m, offset);` and then puts `other.d = __shfl_down_sync(...)` inside `if (other_m > -INFINITY)`—what goes wrong?',
            expectedConcepts: ['deadlock', 'divergent', '0xffffffff', 'mask', 'hang'],
            contradictionProbe:
              'If lane 0 receives `other_m = 5.0f` and lane 20 receives `other_m = -INFINITY`, do both lanes reach the second `__shfl_down_sync(0xffffffff, ...)`?',
            devilsAdvocateFollowup:
              'How would you skip calling `expf` on empty lanes without breaking the uniform shuffle mask?',
            directExplanation:
              'Placing the second shuffle inside a lane-divergent branch violates the `0xffffffff` full-warp mask and risks deadlock/UB. Always execute both shuffles unconditionally across all 32 lanes, then branch inside `combine_md` if desired.',
            retestQuestion:
              'Why is branching on `a.d == 0.0f` inside `combine_md` completely safe when `__shfl_down_sync` itself sits outside that branch?',
          },
          {
            id: 'cfs-wp-d2',
            kind: 'predict',
            question:
              'When `cols = 4096` and `blockDim.x = 256`, how many `expf` calls happen per element in the per-thread online loop versus a classic 3-pass softmax?',
            expectedConcepts: ['1', '2', 'more expf', 'rescaling', 'tradeoff', 'hbm'],
            contradictionProbe:
              'When a thread processes elements in increasing order (worst case for running max), how many times does `m_new > local.m` trigger a rescaling `expf`?',
            devilsAdvocateFollowup:
              'If the online loop can do extra `expf` calls in the worst case, why is online fused softmax STILL faster on GPUs?',
            directExplanation:
              'In the worst case (strictly increasing row), each iteration runs 2 `expf` calls (one for `local.d * expf(m - m_new)` and one for `expf(v - m_new)`), vs 1 `expf` in 3-pass softmax—and 1 `expf` in the write pass either way. Because softmax is heavily HBM-bandwidth-bound, eliminating one full HBM read pass easily outweighs extra ALU `expf` ops.',
            retestQuestion:
              'How does `if (v <= local.m)` cut the worst-case vs average-case rescaling `expf` calls during the thread-local strided scan?',
          },
        ],
      },
      {
        id: 'block-handoff-and-broadcast',
        name: 'Block Broadcast & Fast Normalization',
        shortGoal: 'Distribute final row stats cleanly across all threads and minimize division instructions.',
        diagnosticProbe: {
          id: 'cfs-bh-diag',
          kind: 'diagnostic',
          question:
            'Why does `online_softmax_kernel` store `row_md` into `__shared__` memory followed by a second `__syncthreads()` before writing `row_y[i]`?',
          expectedConcepts: ['broadcast', 'all warps', 'visible', 'race', 'only lane 0'],
          contradictionProbe:
            'After warp 0 finishes `warp_reduce_md(w)`, which thread(s) in the entire block know the final `(m_row, d_row)`?',
          devilsAdvocateFollowup:
            'If a block has only 1 warp (`blockDim.x == 32`), how can you skip shared memory and both `__syncthreads()` barriers completely?',
          directExplanation:
            'Only thread 0 holds the finalized block-wide `row_md`. Writing it to `__shared__` and synchronizing broadcasts it safely to all other warps before they run the normalization output loop.',
          retestQuestion:
            'Why is reading `row_md.m` and `row_md.d` by every thread in a warp simultaneously bank-conflict-free?',
        },
        drills: [
          {
            id: 'cfs-bh-d1',
            kind: 'explain_why',
            question:
              'Why hoist `float inv_d = 1.0f / row_md.d;` outside the normalization loop instead of computing `expf(row_x[i] - m_final) / row_md.d` inside?',
            expectedConcepts: ['reciprocal', 'multiply', 'division', 'latency', 'register', 'throughput'],
            contradictionProbe:
              'How does the throughput and latency of a single fp32 multiply compare to a full fp32 IEEE division on a GPU SFU?',
            devilsAdvocateFollowup:
              'Could replacing `/ row_md.d` with `* (1.0f / row_md.d)` ever cause overflow/underflow in `inv_d` itself if `row_md.d` is valid?',
            directExplanation:
              'For any non-empty row, `1.0 <= row_md.d <= cols`, so `1.0f / row_md.d` is strictly well-behaved in `(0, 1]`. Hoisting it replaces `cols / blockDim.x` slow fp32 divisions per thread with a single division plus fast fp32 multiplies.',
            retestQuestion:
              'If you are only keeping the row in registers for `cols <= 1024`, how does caching `row_x[i]` in registers eliminate the second HBM read entirely?',
          },
          {
            id: 'cfs-bh-d2',
            kind: 'apply',
            question:
              'Suppose `row_x` has a massive length `cols = 65536` and `blockDim.x = 256`—why is `expf(row_x[i] - m_final)` also safe using hardware fast-math `__expf` (or `exp2f((x - m) * log2e)`)?',
            expectedConcepts: ['sfu', 'exp2', 'log2e', 'fast', 'accuracy', 'underflow', 'base 2'],
            contradictionProbe:
              'In NVIDIA PTX hardware, what base exponential instruction does the Special Function Unit (SFU) natively execute?',
            devilsAdvocateFollowup:
              'If `exp2f` is slightly less accurate than `expf`, why is softmax output error still tiny for normalized probabilities?',
            directExplanation:
              'GPU SFUs natively compute base-2 `ex2.approx.f32`, so `expf` lowers to scaling by `log2(e)` plus `ex2`. Calling `__expf` or `exp2f((x - m) * 1.44269504f)` avoids extra range-reduction instructions while keeping softmax error well inside fp32/bf16 tolerance.',
            retestQuestion:
              'Why must you still multiply `x` and `m` by `log2(e)` AFTER subtracting `x - m` rather than computing `x * log2e - m * log2e`?',
          },
        ],
      },
      {
        id: 'hbm-traffic-and-stability',
        name: 'HBM Pass Analysis & Edge Cases',
        shortGoal: 'Quantify exact HBM traffic savings and handle degenerate rows safely.',
        diagnosticProbe: {
          id: 'cfs-ht-diag',
          kind: 'diagnostic',
          question:
            'Counting reads and writes of a row of length `N`, how many HBM passes does online fused softmax make compared to naive 3-pass safe softmax?',
          expectedConcepts: ['2 reads', '1 write', '3n', '2n', '4n', '5n', 'fewer'],
          contradictionProbe:
            'In online softmax, how many times is `row_x` read from HBM, and how many times is `row_y` written?',
          devilsAdvocateFollowup:
            'Wait—if `row_x` fits completely in the SM’s L1/L2 cache during pass 1, how many DRAM (HBM) reads actually happen during pass 2?',
          directExplanation:
            'Online softmax does 1 pass to read `x` for `(m, d)` plus 1 pass reading `x` and writing `y` (3N bytes/elem traffic—or 2N HBM if `x` hits L1/L2 cache!). Naive 3-pass safe softmax reads `x` twice (max + sum) and reads/writes again (4N+), while unfused PyTorch eager reads/writes 5–6 intermediate tensors.',
          retestQuestion:
            'Why can a 1-block-per-row kernel under-utilize the GPU when `rows = 8` and `cols = 65536`?',
        },
        drills: [
          {
            id: 'cfs-ht-d1',
            kind: 'predict',
            question:
              'What happens to `online_softmax_kernel` when an entire row consists of `-INFINITY` (e.g., a fully masked causal attention row)?',
            expectedConcepts: ['d = 0', 'division by zero', 'inf', 'nan', '0/0'],
            contradictionProbe:
              'Can you trace `row_md = {-INFINITY, 0.0f}` into `inv_d = 1.0f / row_md.d` and `expf(-INFINITY - (-INFINITY))`?',
            devilsAdvocateFollowup:
              'In FlashAttention causal/padded masking, how do you guard a fully-masked row so gradients stay finite (`0.0f`) instead of `NaN`?',
            directExplanation:
              'With an all-`-inf` row, `row_md.d == 0.0f`, `inv_d` becomes `+inf`, and `expf(-inf - (-inf))` becomes `NaN`. Guarding `if (row_md.d == 0.0f)` to write `0.0f` prevents `NaN` propagation into downstream layers.',
            retestQuestion:
              'What happens if a single element in a row is `+INFINITY` while all others are finite?',
          },
          {
            id: 'cfs-ht-d2',
            kind: 'explain_why',
            question:
              'Why is shifting by `m_final` guaranteed to prevent `expf` overflow even if inputs contain `+1e20`?',
            expectedConcepts: ['<= 0', 'range', '0, 1', 'max', 'at least one 1'],
            contradictionProbe:
              'For any finite maximum `m_final = max_i x_i`, what is the upper bound on `x_i - m_final`?',
            devilsAdvocateFollowup:
              'What happens to `x_i = +1e20` and `x_j = +1e20 - 100` in fp32—does subtracting `m_final` still preserve precision for `x_j`?',
            directExplanation:
              'Every `x_i - m_final <= 0`, so `expf(x_i - m_final)` lies strictly in `(0, 1]` and at least one term equals `1.0f` (preventing overflow AND total underflow). Note that extreme floats like `1e20` lose precision in `x_j = 1e20 - 100` before softmax even runs due to fp32 spacing (~1e13).',
            retestQuestion:
              'If `x = [10000.0, 10000.0]` in fp16, why can casting to fp32 for subtraction still be necessary when `x` approaches fp16 max (`65504`)?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'cfs-final-1',
        kind: 'final_integrative',
        question:
          'You run `online_softmax_kernel` on `(rows=4096, cols=13)` with `blockDim.x = 256` and notice it is 8× slower than expected—which hardware resources are wasted and how would you redesign the launch mapping?',
        expectedConcepts: ['inactive threads', 'wasted warps', 'one row per warp', 'sub-warp', 'occupancy', 'register'],
        contradictionProbe:
          'When `cols = 13` and `blockDim.x = 256`, how many threads in each block do real work on the row versus padding `{-inf, 0}`?',
        devilsAdvocateFollowup:
          'If you map 1 warp per row (32 threads) or multiple rows per warp, which shared-memory allocations and `__syncthreads()` barriers disappear completely?',
        directExplanation:
          '243 out of 256 threads per block (95%) sit idle shuffling `{-inf, 0}` and still paying two block-wide `__syncthreads()` barriers! Switch to 1 warp per row (or sub-warp packed rows): zero SMEM, zero `__syncthreads()`, pure register shuffle reduction, and massively higher throughput.',
        retestQuestion:
          'For `cols = 13`, how many lanes of a single 32-thread warp are sufficient to hold one row in registers, and how many `__shfl_down_sync` steps does it need?',
      },
      {
        id: 'cfs-final-2',
        kind: 'final_integrative',
        question:
          'Can you explain how the `MD` struct in `cuda-fused-softmax` generalizes directly to FlashAttention’s online forward pass without ever materializing an `N × N` attention matrix in HBM?',
        expectedConcepts: ['running output', 'alpha', 'exp(m_old - m_new)', 'rescale', 'monoid', 'v tile', 'sram'],
        contradictionProbe:
          'If each KV block contributes `sum(exp(s - m_block) * V)`, what extra state field joins `(m, d)` inside the associative state?',
        devilsAdvocateFollowup:
          'Why do you only divide the running output vector `O` by `d` once after all KV blocks finish?',
        directExplanation:
          'Extend `(m, d)` to `(m, d, O)` where `O` accumulates the unnormalized weighted sum of `V` vectors. Merging a new KV block rescales BOTH `d` and `O` by `alpha = exp(m_old - m_new)`, keeping `QK^T` entirely in SRAM and dividing `O / d` once at the very end.',
        retestQuestion:
          'Does the `(m, d, O)` merge rule remain associative across independent KV-block splits (enabling FlashDecoding across multiple SMs)?',
      },
    ],
  },

  // ===========================================================================
  // TRACK 2: OPENAI TRITON
  // ===========================================================================
  'triton-vec-add': {
    problemId: 'triton-vec-add',
    topicTitle: 'Triton 1D Vector Add, tl.program_id & Boundary Masking',
    coreMentalModel:
      'Triton shifts mental abstraction from individual threads to whole power-of-two blocks (`tl.program_id`, `tl.arange`), automatically compiling coalesced vectorized loads while requiring explicit masks on tail blocks.',
    subskills: [
      {
        id: 'spmd-program-model',
        name: 'SPMD Block Model & constexpr',
        shortGoal: 'Map Triton’s block-level SPMD model onto CUDA concepts and explain `tl.constexpr` specialization.',
        diagnosticProbe: {
          id: 'tva-sp-diag',
          kind: 'diagnostic',
          question:
            'How does `tl.program_id(axis=0)` in Triton differ conceptually from `threadIdx.x` in CUDA?',
          expectedConcepts: ['block', 'cta', 'blockidx.x', 'vector', 'tile', 'whole block'],
          contradictionProbe:
            'In Triton, do you write explicit loops over `threadIdx.x` or operate on an entire vector/tile of `BLOCK_SIZE` elements at once?',
          devilsAdvocateFollowup:
            'If `tl.program_id(0)` corresponds to CUDA’s `blockIdx.x`, who decides which hardware lane executes which element of `tl.arange(0, BLOCK_SIZE)`?',
          directExplanation:
            '`tl.program_id(axis=0)` identifies the whole program instance (analogous to CUDA’s `blockIdx.x`), not an individual thread. Inside a program, operations apply to whole `BLOCK_SIZE` tiles, and Triton’s compiler maps lanes across warps automatically.',
          retestQuestion:
            'If you launch `grid = (triton.cdiv(n, 1024),)` with `BLOCK_SIZE = 1024` and `num_warps = 4` (128 threads), roughly how many elements does each CUDA thread process?',
        },
        drills: [
          {
            id: 'tva-sp-d1',
            kind: 'explain_why',
            question:
              'Why must `BLOCK_SIZE` be annotated as `tl.constexpr` and chosen as a power of 2 in Triton?',
            expectedConcepts: ['compile-time', 'power of two', 'arange', 'reduction', 'vectoriz', 'warp'],
            contradictionProbe:
              'What does Triton’s compiler do if you try to pass a runtime variable `n` into `tl.arange(0, n)`?',
            devilsAdvocateFollowup:
              'What happens to Python startup latency if you benchmark 50 different `BLOCK_SIZE` values in one run?',
            directExplanation:
              'Triton requires compile-time constant power-of-2 shapes for `tl.arange` and tensor tiles so it can statically emit register layouts, warp vectorization, and binary-tree reductions. Each distinct `tl.constexpr` value triggers a separate JIT compilation.',
            retestQuestion:
              'Why does changing `n_elements` at runtime NOT trigger recompilation, while changing `BLOCK_SIZE` from 512 to 1024 does?',
          },
          {
            id: 'tva-sp-d2',
            kind: 'predict',
            question:
              'If you remove `tl.constexpr` from `BLOCK_SIZE` in the kernel signature, what happens when the kernel is compiled?',
            expectedConcepts: ['compile error', 'type error', 'constexpr', 'arange', 'static'],
            contradictionProbe:
              'Can Triton determine the register allocation size of `tl.arange(0, BLOCK_SIZE)` if `BLOCK_SIZE` is a runtime integer?',
            devilsAdvocateFollowup:
              'What other kinds of parameters (besides tile sizes) should you mark `tl.constexpr` to unlock dead-code elimination inside a Triton kernel?',
            directExplanation:
              'Compilation fails because `tl.arange(0, end)` requires a compile-time constant power-of-2 integer. Marking tile dimensions and boolean flags (like `IS_CAUSAL`) as `tl.constexpr` lets Triton specialize shapes and strip unused branches at compile time.',
            retestQuestion:
              'How does `tl.constexpr` help optimize a FlashAttention kernel that supports both causal and non-causal modes?',
          },
        ],
      },
      {
        id: 'pointer-arithmetic-vectors',
        name: 'Vectorized Pointer Arithmetic',
        shortGoal: 'Construct contiguous offset vectors with `tl.arange` and understand compiler vectorization.',
        diagnosticProbe: {
          id: 'tva-pa-diag',
          kind: 'diagnostic',
          question:
            'In `x = tl.load(x_ptr + offsets, mask=mask)`, what type and shape is `x_ptr + offsets` inside Triton?',
          expectedConcepts: ['vector', 'block', 'pointers', 'block_size', '1d tensor'],
          contradictionProbe:
            'In Python/Triton, is `x_ptr + (pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE))` a single scalar pointer or a 1D block of `BLOCK_SIZE` pointers?',
          devilsAdvocateFollowup:
            'If `offsets` are contiguous with stride 1, how does Triton turn those `BLOCK_SIZE` scalar pointers into wide `ld.global.v4.f32` instructions?',
          directExplanation:
            '`x_ptr + offsets` is a 1D block of `BLOCK_SIZE` typed memory pointers. When Triton’s contiguity analysis proves offsets are unit-stride and aligned, it automatically lowers loads and stores to wide vectorized PTX instructions.',
          retestQuestion:
            'Why does adding `tl.max_contiguous` or `tl.multiple_of` hint sometimes unlock wider vector loads when pointer offsets come from modulo math?',
        },
        drills: [
          {
            id: 'tva-pa-d1',
            kind: 'find_flaw',
            question:
              'A user writes `offsets = pid * BLOCK_SIZE` (forgetting `+ tl.arange(0, BLOCK_SIZE)`)—what does `tl.load(x_ptr + offsets)` actually compute?',
            expectedConcepts: ['scalar', 'single element', 'wrong', 'broadcast', 'same element'],
            contradictionProbe:
              'Without `tl.arange`, how many distinct memory addresses does each Triton program load?',
            devilsAdvocateFollowup:
              'Why might Python not even throw a syntax error if you forget `tl.arange`?',
            directExplanation:
              'It compiles silently as a valid scalar load! Every program reads and writes only the single element at `pid * BLOCK_SIZE`, leaving all other `BLOCK_SIZE - 1` elements untouched.',
            retestQuestion:
              'What shape does `offsets < n_elements` evaluate to when `tl.arange(0, BLOCK_SIZE)` is included vs omitted?',
          },
          {
            id: 'tva-pa-d2',
            kind: 'predict',
            question:
              'If `x_ptr` points to a non-contiguous slice with stride 2 (`x[::2]`), what happens to memory efficiency when you pass `x_ptr + offsets` directly vs multiplying by stride?',
            expectedConcepts: ['wrong elements', 'silent bug', 'contiguous assumption', 'uncoalesced', 'stride'],
            contradictionProbe:
              'In `x_ptr + offsets`, does Triton inspect PyTorch’s `.stride()` metadata automatically?',
            devilsAdvocateFollowup:
              'Once you multiply `offsets * stride`, how does stride 2 affect vectorized 128-bit load width?',
            directExplanation:
              'Triton receives only raw base pointers, so omitting the stride reads the wrong interleaved elements! With an explicit `stride`, it reads the right values, but non-unit stride prevents contiguous `v4` vector coalescing and roughly halves sector efficiency.',
            retestQuestion:
              'How should the kernel signature change to safely support non-contiguous 1D input tensors?',
          },
        ],
      },
      {
        id: 'predicated-masking',
        name: 'Predicated Load & Store Masking',
        shortGoal: 'Enforce memory safety on tail blocks using `mask=` and understand `other=` defaults.',
        diagnosticProbe: {
          id: 'tva-pm-diag',
          kind: 'diagnostic',
          question:
            'If `n_elements = 1000` and `BLOCK_SIZE = 1024`, why is passing `mask=mask` to `tl.store` just as critical as passing it to `tl.load`?',
          expectedConcepts: ['out of bounds write', 'corrupt', 'segfault', '24', 'predicated', 'illegal'],
          contradictionProbe:
            'What happens to the 24 lanes where `offsets >= 1000` if `tl.store(out_ptr + offsets, output)` omits `mask=mask`?',
          devilsAdvocateFollowup:
            'If `out = torch.empty_like(x)` happens to be aligned to a 512-byte slab, why might the corruption stay hidden in unit tests?',
          directExplanation:
            'Without `mask=mask`, the final 24 lanes execute unpredicated stores past the end of `out`, silently corrupting adjacent GPU allocations or crashing with an illegal memory access. Allocator padding can mask the bug until a different tensor size hits the page boundary.',
          retestQuestion:
            'If you omit `other=` on a masked `tl.load`, what value should you assume those masked lanes contain if you later reduce over the vector?',
        },
        drills: [
          {
            id: 'tva-pm-d1',
            kind: 'find_flaw',
            question:
              'A developer computes `tl.sum(tl.load(x_ptr + offsets, mask=mask))` without specifying `other=0.0`—is that safe?',
            expectedConcepts: ['other', 'default 0', 'safe? no', 'explicit', 'undefined', 'poison', 'garbage'],
            contradictionProbe:
              'Never rely on implicit defaults for out-of-range reduction lanes—what happens to `tl.max` or `tl.min` if masked lanes default to `0.0`?',
            devilsAdvocateFollowup:
              'Even though Triton currently zeroes masked lanes when `other` is omitted on some backends, why should reduction kernels ALWAYS pass `other=` explicitly?',
            directExplanation:
              'For `tl.sum`, Triton defaults omitted `other` to `0`, whereas for `tl.max` or `tl.min`, `0` corrupts all-negative or all-positive arrays! Passing `other=0.0` (or `-float("inf")` / `float("inf")`) explicitly documents the monoid identity and prevents subtle bugs.',
            retestQuestion:
              'What exact `other=` value must you pass to `tl.load` when computing a product reduction across a masked tail block?',
          },
          {
            id: 'tva-pm-d2',
            kind: 'explain_why',
            question:
              'How does Triton’s `mask=offsets < n_elements` compile down to PTX hardware instructions without launching an expensive divergent branch?',
            expectedConcepts: ['predicate', '@p', 'predicated', 'load', 'store', 'register'],
            contradictionProbe:
              'Do PTX `ld.global` and `st.global` support per-thread predicate guards (`@%p ld.global...`) directly in hardware?',
            devilsAdvocateFollowup:
              'In `vec_add`, is there a performance win from adding an `if pid < full_blocks:` unmasked fast path?',
            directExplanation:
              'PTX natively predicates memory instructions (`@%p ld.global`, `@%p st.global`), so masked lanes simply suppress their memory transaction cleanly with zero warp divergence penalty.',
            retestQuestion:
              'Why is a masked tail load safe for `offsets = 1023` when `n_elements = 1000` even though pointer `x_ptr + 1023` points past the tensor?',
          },
        ],
      },
      {
        id: 'launch-grid-and-cdiv',
        name: 'Launch Grid & Block-Size Tuning',
        shortGoal: 'Launch exact grids with `triton.cdiv` and balance occupancy against overhead.',
        diagnosticProbe: {
          id: 'tva-lg-diag',
          kind: 'diagnostic',
          question:
            'How do you define the launch grid lambda in Triton so `vec_add_kernel` covers every element of a length-`n` tensor with `BLOCK_SIZE`?',
          expectedConcepts: ['triton.cdiv', 'lambda meta', 'ceiling', 'tuple', 'meta['],
          contradictionProbe:
            'What does `triton.cdiv(n, BLOCK_SIZE)` return when `n = 1025` and `BLOCK_SIZE = 1024`?',
          devilsAdvocateFollowup:
            'Why does Triton accept a `lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)` instead of requiring a fixed tuple?',
          directExplanation:
            'Pass `grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)`. Using a lambda lets `@triton.autotune` vary `BLOCK_SIZE` across configs while automatically resizing the launch grid.',
          retestQuestion:
            'What subtle bug occurs if someone writes `grid = (n // BLOCK_SIZE,)` instead of `triton.cdiv(n, BLOCK_SIZE)`?',
        },
        drills: [
          {
            id: 'tva-lg-d1',
            kind: 'predict',
            question:
              'If you test `BLOCK_SIZE = 64` vs `BLOCK_SIZE = 1024` vs `BLOCK_SIZE = 65536` on a 10M-element vector add, why does performance peak in the middle?',
            expectedConcepts: ['launch', 'register spill', 'occupancy', 'overhead', 'scheduling', 'sweet spot'],
            contradictionProbe:
              'What happens to per-thread register pressure at `BLOCK_SIZE = 65536`, and what happens to CTA scheduling overhead at `BLOCK_SIZE = 64`?',
            devilsAdvocateFollowup:
              'Why is a power-of-2 `BLOCK_SIZE` around 512–4096 typically optimal for pure 1D elementwise kernels?',
            directExplanation:
              'Tiny blocks (`64`) flood the scheduler with excess CTAs and launch overhead. Huge blocks (`65536`) blow out registers per thread, causing register spills to local memory and reducing SM occupancy. Medium blocks (`512–4096`) saturate HBM cleanly.',
            retestQuestion:
              'When `BLOCK_SIZE = 4096` and `n = 1000`, how many wasted masked lanes run, and does that hurt bandwidth much?',
          },
          {
            id: 'tva-lg-d2',
            kind: 'explain_why',
            question:
              'Why does `@triton.jit` still have a tiny Python dispatch overhead on very small tensors compared to raw C++/CUDA?',
            expectedConcepts: ['python', 'wrapper', 'launch overhead', 'cache lookup', 'microsecond'],
            contradictionProbe:
              'What work must Triton’s Python runtime perform every time you call `kernel[grid](...)` even after JIT compilation finishes?',
            devilsAdvocateFollowup:
              'How does `torch.compile` or CUDA Graphs hide that Python launch overhead in inference loops?',
            directExplanation:
              'Every call traverses Python wrapper glue, specialization-key hashing, and driver launch dispatch (~10–25 µs)—more than a raw C++ `<<<...>>>` launch (~3–5 µs). CUDA Graphs replay captured launches from C++/GPU without touching Python.',
            retestQuestion:
              'What happens if you benchmark a Triton kernel without calling `torch.cuda.synchronize()` or `triton.testing.do_bench()`?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'tva-final-1',
        kind: 'final_integrative',
        question:
          'You adapt `vec_add_kernel` into a fused `axpby` kernel (`out = alpha * x + beta * y`) for two non-contiguous 1D tensors of odd length `n = 5003`—what exact checks and parameters prevent silent bugs?',
        expectedConcepts: ['stride', 'mask', 'cdiv', 'tl.constexpr', 'alpha', 'beta', 'offsets'],
        contradictionProbe:
          'If `x` has stride 2 and `y` has stride 1, can you reuse a single `x_ptr + offsets` pointer pattern for both inputs?',
        devilsAdvocateFollowup:
          'Why is fusing `alpha * x + beta * y` inside one Triton kernel faster than calling PyTorch `alpha * x + beta * y` eagerly?',
        directExplanation:
          'Pass `stride_x`, `stride_y`, and `stride_out` explicitly, compute logical `offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` with `mask = offsets < n`, load `x_ptr + offsets * stride_x` and `y_ptr + offsets * stride_y` masked, store `out_ptr + offsets * stride_out` masked, and launch with `triton.cdiv(n, BLOCK_SIZE)`. Fusion removes intermediate HBM writes/reads.',
        retestQuestion:
          'Can you compare the HBM bytes moved by unfused PyTorch `(alpha * x) + (beta * y)` versus one fused Triton kernel?',
      },
      {
        id: 'tva-final-2',
        kind: 'final_integrative',
        question:
          'You run `vec_add_kernel` on an empty tensor (`n = 0`) and on a tensor with `n = 1` using `BLOCK_SIZE = 1024`—what happens if you trace `grid`, `mask`, `tl.load`, and `tl.store` for both cases?',
        expectedConcepts: ['grid 0', 'noop', 'mask', '1 true', '1023 false', 'safe'],
        contradictionProbe:
          'What does `triton.cdiv(0, 1024)` evaluate to, and how many programs launch for `n = 0`?',
        devilsAdvocateFollowup:
          'For `n = 1`, how many lanes actually touch global memory under PTX predication?',
        directExplanation:
          'For `n = 0`, `triton.cdiv(0, 1024) == 0`, so callers should guard `if n == 0: return out` (some runtimes reject empty grids). For `n = 1`, 1 program launches where only lane 0 has `mask == True`; the remaining 1023 lanes are predicated off safely.',
        retestQuestion:
          'What happens in `vec_add_kernel` if `x` is `fp16` and `y` is `fp32`?',
      },
    ],
  },

  'triton-fused-softmax': {
    problemId: 'triton-fused-softmax',
    topicTitle: 'Row-Wise Fused Softmax in SRAM',
    coreMentalModel:
      'Loading one entire row into on-chip registers/SRAM with `other=-float("inf")` lets Triton fuse max, subtract, exp, sum, and divide into a single HBM round-trip.',
    subskills: [
      {
        id: 'stride-aware-addressing',
        name: 'Stride-Aware Row Addressing',
        shortGoal: 'Index input and output rows cleanly using runtime row strides instead of assuming contiguous `n_cols`.',
        diagnosticProbe: {
          id: 'tfs-sa-diag',
          kind: 'diagnostic',
          question:
            'Why does `softmax_kernel` take BOTH `input_row_stride` and `output_row_stride` instead of multiplying `row_idx * n_cols`?',
          expectedConcepts: ['non-contiguous', 'stride', 'padding', 'slice', 'view', 'different layout'],
          contradictionProbe:
            'If `input` is a sliced view `x[:, :500]` of a `(1024, 1024)` matrix while `output` is freshly allocated as `(1024, 500)`, what are their two row strides?',
          devilsAdvocateFollowup:
            'Wait—what if `input` is transposed (`stride(1) != 1`) so elements along a row are NOT contiguous?',
          directExplanation:
            'Sliced or padded tensors have `row_stride > n_cols`, and input/output tensors often have different layouts. Passing explicit `input_row_stride` and `output_row_stride` handles slices and views with zero `.contiguous()` copy.',
          retestQuestion:
            'When `input` has shape `(B, N)` with `stride(0) = 2048` and `N = 1000`, which exact bytes are read by program `row_idx = 3`?',
        },
        drills: [
          {
            id: 'tfs-sa-d1',
            kind: 'find_flaw',
            question:
              'A developer writes `row_start_ptr = input_ptr + row_idx * input_row_stride` and forgets to check `input.stride(1) == 1`—what breaks on `x.T`?',
            expectedConcepts: ['col_offsets', 'stride 1', 'wrong elements', 'silent bug', 'input_col_stride'],
            contradictionProbe:
              'When `input` is transposed, does `input_ptr + row_idx * stride(0) + tl.arange(0, B)` step along the row or down the column?',
            devilsAdvocateFollowup:
              'If you add `input_col_stride` to the kernel, why does a column-major row still run much slower than a row-major row?',
            directExplanation:
              'Assuming `col_offsets` has stride 1 silently reads the wrong addresses on transposed tensors where `stride(1) != 1`. Adding `input_col_stride` fixes correctness, though non-unit column stride breaks coalescing.',
            retestQuestion:
              'How do you guard against that bug on the Python host wrapper before launching `softmax_kernel`?',
          },
          {
            id: 'tfs-sa-d2',
            kind: 'apply',
            question:
              'For a 3D tensor of shape `(B, H, N)` being softmaxed over the last dimension `N`, how do you launch `softmax_kernel` without rewriting the kernel?',
            expectedConcepts: ['reshape', 'view', '2d', 'b * h', 'n_rows', 'contiguous'],
            contradictionProbe:
              'If the tensor is contiguous on the `(B, H)` dims, how many independent rows of length `N` exist?',
            devilsAdvocateFollowup:
              'When does `x.view(-1, N)` fail on a sliced 3D tensor and require either a 2D launch grid or `.contiguous()`?',
            directExplanation:
              'If contiguous, reshape to `(B * H, N)` and launch `n_rows = B * H` programs. If `(B, H)` are non-contiguous views, either pass a 2D grid `(H, B)` with `batch_stride` and `head_stride`, or materialize `.contiguous()`.',
            retestQuestion:
              'Can you write the pointer expression for a 2D launch grid `(program_id(0)=h, program_id(1)=b)` accessing row `(b, h, :)`?',
          },
        ],
      },
      {
        id: 'inf-mask-semantics',
        name: 'Negative-Infinity Mask Semantics',
        shortGoal: 'Choose exact identity fill values for masked loads and predict behavior on degenerate rows.',
        diagnosticProbe: {
          id: 'tfs-im-diag',
          kind: 'diagnostic',
          question:
            'In `tl.load(input_ptrs, mask=mask, other=-float("inf"))`, what exact wrong denominator do you get if you omit `other=-float("inf")` when `n_cols = 1000` and `BLOCK_SIZE = 1024`?',
          expectedConcepts: ['0.0', 'exp(0)', '1', '24', 'corrupt', 'too large', 'max'],
          contradictionProbe:
            'When `other` defaults to `0.0` and all 1000 real logits are negative, what does `tl.max(row, axis=0)` return—and what does `exp(0 - 0)` add for each of the 24 padded lanes?',
          devilsAdvocateFollowup:
            'Even if all 1000 real logits equal `5.0`, how much error do the 24 padded `0.0` entries inject into `tl.sum(tl.exp(row - max))`?',
          directExplanation:
            'Without `other=-float("inf")`, the 24 padded lanes load `0.0`, adding `24 * exp(0 - m)` to the denominator (and corrupting `tl.max` to `0.0` if all real logits are negative!). With `-inf`, `exp(-inf - m) = 0.0` cleanly.',
          retestQuestion:
            'What happens to the masked lanes during `tl.store(..., softmax_output, mask=mask)`—could `0.0 / denominator` ever overwrite valid memory?',
        },
        drills: [
          {
            id: 'tfs-im-d1',
            kind: 'predict',
            question:
              'If a valid row happens to be `[100.0, 100.0, -inf, -inf]` with `n_cols = 4`, what does `softmax_kernel` output for all four entries?',
            expectedConcepts: ['0.5', '0.5', '0.0', '0.0', 'exact'],
            contradictionProbe:
              'Can you compute `max = 100.0`, then `row - max = [0.0, 0.0, -inf, -inf]`, then `exp` and normalize?',
            devilsAdvocateFollowup:
              'Now replace `[100.0, 100.0]` with `[-inf, -inf]` so ALL 4 entries are `-inf`—what exact value appears in every output lane?',
            directExplanation:
              'For `[100, 100, -inf, -inf]`, the outputs are `[0.5, 0.5, 0.0, 0.0]`. If every element is `-inf`, `max = -inf`, `row - max = NaN`, and the entire output row turns into `NaN`.',
            retestQuestion:
              'How does `tl.where(denominator == 0, ...)` or clamping `max` protect against an all-`-inf` attention row?',
          },
          {
            id: 'tfs-im-d2',
            kind: 'find_flaw',
            question:
              'A user loads `other=-1e9` instead of `other=-float("inf")` for fp16 inputs—what goes wrong?',
            expectedConcepts: ['fp16', 'overflow', '-inf', '65504', 'cast', 'saturate'],
            contradictionProbe:
              'What is the largest finite magnitude representable in IEEE-754 fp16?',
            devilsAdvocateFollowup:
              'And if they use `other=-1e4` in fp16 to stay finite, when does `-1e4` still fail to mask out a real logit?',
            directExplanation:
              '`-1e9` overflows fp16 (max ~`65504`), silently converting to `-inf` anyway or failing type checks. Using `-float("inf")` directly is exact across fp16, bf16, and fp32 without magic constants.',
            retestQuestion:
              'If a row contains a real fp16 logit of `-1000.0` and another logit of `-1001.0`, what does `-1e4` do compared to `-inf`?',
          },
        ],
      },
      {
        id: 'sram-kernel-fusion',
        name: 'SRAM Fusion & Numerical Precision',
        shortGoal: 'Quantify HBM bandwidth savings vs eager PyTorch and enforce fp32 accumulation.',
        diagnosticProbe: {
          id: 'tfs-sf-diag',
          kind: 'diagnostic',
          question:
            'Why is row-wise Triton fused softmax commonly 3–5× faster than PyTorch eager `torch.exp(x - x.max()) / sum(...)` on the exact same GPU?',
          expectedConcepts: ['hbm', 'memory traffic', 'sram', 'fusion', 'round-trip', '5', '2'],
          contradictionProbe:
            'Can you count the global HBM read/write trips for `m = max(x)`, `s = x - m`, `e = exp(s)`, `d = sum(e)`, and `y = e / d` when each runs as a separate kernel?',
          devilsAdvocateFollowup:
            'Since the Triton kernel executes the exact same arithmetic ops (`max`, `sub`, `exp`, `sum`, `div`), where does the entire speedup come from?',
          directExplanation:
            'Unfused eager mode launches 5 separate kernels that bounce intermediate tensors back and forth to HBM (~5–8× `N` transfers) plus launch overhead. Triton fuses all 5 ops inside on-chip SRAM/registers for just 1 HBM read + 1 HBM write (`2N` total).',
          retestQuestion:
            'If a single row has `n_cols = 4096` in fp16 (8 KB), does it easily fit in a single SM’s register file/SRAM?',
        },
        drills: [
          {
            id: 'tfs-sf-d1',
            kind: 'explain_why',
            question:
              'Why should you cast `row = tl.load(...).to(tl.float32)` inside the kernel when inputs are `fp16` or `bf16`?',
            expectedConcepts: ['precision', 'rounding', 'accumulation', 'sum', 'bf16', 'mantissa', 'overflow'],
            contradictionProbe:
              '`bf16` has only 7 bits of mantissa (~0.8% relative precision)—what happens when summing 4096 terms of `exp(x - m)` directly in `bf16`?',
            devilsAdvocateFollowup:
              'If you accumulate `tl.sum` in `fp32` inside registers, how much extra HBM bandwidth does that cost?',
            directExplanation:
              'Summing thousands of exponentials in `fp16`/`bf16` loses huge accuracy (bf16 has only 7 mantissa bits and fp16 risks overflow/underflow). Casting to `tl.float32` inside SRAM costs zero extra HBM traffic and restores accurate normalization before casting back on store.',
            retestQuestion:
              'In `bf16` vs `fp16`, which format is more prone to exponent overflow and which is more prone to mantissa precision loss during softmax?',
          },
          {
            id: 'tfs-sf-d2',
            kind: 'predict',
            question:
              'Compare `tl.math.exp` vs `tl.exp2(row_minus_max * 1.44269504)` in Triton—why do high-performance attention kernels prefer `exp2`?',
            expectedConcepts: ['sfu', 'native', 'ex2', 'faster', 'fma', 'log2e'],
            contradictionProbe:
              'Which exponential base does NVIDIA hardware execute natively in a single SFU instruction?',
            devilsAdvocateFollowup:
              'In FlashAttention, why do they multiply `sm_scale` by `log2(e)` ONCE before the loop instead of multiplying inside every tile?',
            directExplanation:
              'GPUs execute base-2 `ex2.approx` natively, so fusing `* log2(e)` into the pre-softmax scale removes a multiply per element across the entire attention matrix.',
            retestQuestion:
              'If you compute `tl.exp2(x * log2e - m * log2e)`, is it numerically better to multiply `(x - m) * log2e` instead?',
          },
        ],
      },
      {
        id: 'block-sizing-and-occupancy',
        name: 'Row Sizing, Spilling & Online Fallback',
        shortGoal: 'Choose `BLOCK_SIZE = next_power_of_2(n_cols)` and know when a single-block row kernel must switch to online looping.',
        diagnosticProbe: {
          id: 'tfs-bs-diag',
          kind: 'diagnostic',
          question:
            'If `n_cols = 5000`, what does `triton.next_power_of_2(n_cols)` return, and how many masked wasted lanes sit in SRAM?',
          expectedConcepts: ['8192', '3192', '39%', 'wasted', 'register'],
          contradictionProbe:
            'What is the smallest power of 2 strictly greater than or equal to 5000?',
          devilsAdvocateFollowup:
            'What happens to register usage and speed when `n_cols = 65537` forces `BLOCK_SIZE = 131072`?',
          directExplanation:
            '`next_power_of_2(5000) == 8192`, wasting `3192` lanes (39% of the block’s registers!). For huge `n_cols` like `65537`, a single-tile load spills registers catastrophically—requiring an online looping softmax over fixed chunks instead.',
          retestQuestion:
            'At roughly what row width `n_cols` should you switch from single-pass SRAM softmax to a two-pass or online looped softmax?',
        },
        drills: [
          {
            id: 'tfs-bs-d1',
            kind: 'explain_why',
            question:
              'How does Triton’s `num_warps` parameter interact with `BLOCK_SIZE` when running row-wise softmax?',
            expectedConcepts: ['elements per thread', 'registers', 'reduction', 'occupancy', 'parallel'],
            contradictionProbe:
              'With `BLOCK_SIZE = 4096`, compare `num_warps = 1` (32 threads) vs `num_warps = 8` (256 threads) in elements held per thread and cross-warp shuffle cost?',
            devilsAdvocateFollowup:
              'Why does setting `num_warps = 32` (1024 threads) for a tiny `BLOCK_SIZE = 128` row actually hurt speed?',
            directExplanation:
              '`num_warps` controls how many threads split the `BLOCK_SIZE` row. Too few warps forces too many elements/registers per thread (risking spills); too many warps wastes idle threads and adds inter-warp reduction overhead via shared memory.',
            retestQuestion:
              'If a single program uses 128 KB of registers on a 256 KB register file SM, how many programs can execute concurrently on that SM?',
          },
          {
            id: 'tfs-bs-d2',
            kind: 'apply',
            question:
              'How do you modify `softmax_kernel` into a persistent/grid-loop kernel when `n_rows = 100,000` exceeds optimal SM wave count?',
            expectedConcepts: ['for row_idx in range', 'num_programs', 'stride', 'persistent', 'wave'],
            contradictionProbe:
              'Instead of launching 100,000 separate programs, what loop header lets `num_sms * occupancy` persistent programs process every row?',
            devilsAdvocateFollowup:
              'Does persistent looping eliminate any HBM traffic, or does it primarily reduce scheduling/tail-wave quantization overhead?',
            directExplanation:
              'Loop `for row_idx in tl.range(row_start, n_rows, row_step):` across a fixed grid sized to SM occupancy (`num_sms * programs_per_sm`). This eliminates tail-wave quantization and repeated CTA launch/teardown overhead.',
            retestQuestion:
              'What happens to load balance if you instead split `n_rows` statically into contiguous chunks without checking divisibility?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'tfs-final-1',
        kind: 'final_integrative',
        question:
          'You write a Triton fused softmax for LLM vocab logits `(B=32, V=128256)` in `bf16`—why does the naive single-load `BLOCK_SIZE = next_power_of_2(V)` kernel crash or crawl, and how do you redesign it?',
        expectedConcepts: ['262144', 'register spill', 'online softmax', 'loop', 'fp32', 'chunk'],
        contradictionProbe:
          'Can you calculate `next_power_of_2(128256)` and how many bytes of `fp32` registers one row occupies?',
        devilsAdvocateFollowup:
          'Once you switch to an online chunked loop of `BLOCK_SIZE = 4096`, how many HBM passes over the logit row do you make and what mask value protects the tail chunk?',
        directExplanation:
          '`next_power_of_2(128256) == 262,144` floats (~1 MB per row in fp32!), blowing past every SM’s register file and spilling heavily to local memory. Redesign it as a 2-pass online softmax looping `col_start` in chunks of `BLOCK_SIZE = 4096`, casting to `fp32`, masking tails with `-inf`, keeping `(m, d)` online, then normalizing in pass 2.',
        retestQuestion:
          'In that chunked 128k-vocab softmax, why must the `fp32` `(m, d)` accumulator still be updated across every chunk before the final division?',
      },
      {
        id: 'tfs-final-2',
        kind: 'final_integrative',
        question:
          'If you fuse causal masking (`col > row`) into `softmax_kernel` for a square attention matrix, what exact line prevents masked future keys from leaking probability mass or producing `NaN`?',
        expectedConcepts: ['tl.where', 'col_offsets <= row_idx', '-inf', 'before tl.max', 'both masks'],
        contradictionProbe:
          'Should the causal mask `col_offsets <= row_idx` be applied BEFORE `tl.max(row, axis=0)` or AFTER `tl.exp(...)`?',
        devilsAdvocateFollowup:
          'What happens for `row_idx = 0` when you combine the causal mask with `mask = col_offsets < n_cols`?',
        directExplanation:
          'Apply `mask = (col_offsets < n_cols) & (col_offsets <= row_idx)` in `tl.load(..., other=-float("inf"))` (or `tl.where` before `tl.max`). Applying it after `tl.max` corrupts `row_max` whenever a future masked logit is larger than all past logits. For `row_idx = 0`, column 0 remains valid so softmax outputs `[1, 0, ...]`.',
        retestQuestion:
          'If you instead zeroed masked probabilities after `tl.exp` without renormalizing, what would the row sum equal?',
      },
    ],
  },

  'triton-tiled-matmul': {
    problemId: 'triton-tiled-matmul',
    topicTitle: 'L2-Swizzled Tiled MatMul with tl.dot',
    coreMentalModel:
      'Grouping CTAs via `GROUP_SIZE_M` turns row-major L2 thrashing into super-tile reuse, while 2D pointer blocks feed `tl.dot(a, b, accumulator)` on Tensor Cores with `fp32` accumulation.',
    subskills: [
      {
        id: 'l2-swizzling-math',
        name: 'L2-Swizzled PID Grouping',
        shortGoal: 'Derive grouped `(pid_m, pid_n)` coordinates and explain why super-tile scheduling multiplies L2 hit rate.',
        diagnosticProbe: {
          id: 'tmm-l2-diag',
          kind: 'diagnostic',
          question:
            'When computing a `10 × 10` grid of output tiles (`M/BM = 10, N/BN = 10`), why does naive row-major launch order thrash the L2 cache compared to `GROUP_SIZE_M = 4`?',
          expectedConcepts: ['l2', 'reuse', 'super-tile', 'columns of b', 'simultaneous', 'cache'],
          contradictionProbe:
            'Suppose 9 CTAs run simultaneously on the GPU: compare which distinct `A` and `B` tiles are loaded by `(0,0)..(0,8)` (row-major) versus a `3 × 3` grouped super-tile?',
          devilsAdvocateFollowup:
            'If row-major `(0,0)..(0,8)` reuses 1 row tile of `A` 9 times while loading 9 tiles of `B`, how many unique tiles total (`A + B`) are loaded vs a `3 × 3` super-tile?',
          directExplanation:
            'Nine row-major CTAs load `1 + 9 = 10` unique `A/B` tile slices (zero reuse of `B`!). A `3 × 3` grouped super-tile loads only `3 + 3 = 6` unique slices for the same 9 outputs, dramatically boosting L2 cache hit rate and cutting HBM bandwidth demand.',
          retestQuestion:
            'For `16` concurrent CTAs, how many unique tile slices are loaded in a `1 × 16` row strip versus a `4 × 4` swizzled group?',
        },
        drills: [
          {
            id: 'tmm-l2-d1',
            kind: 'find_flaw',
            question:
              'A programmer simplifies `group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)` down to just `GROUP_SIZE_M`—what breaks when `num_pid_m = 10` and `GROUP_SIZE_M = 4`?',
            expectedConcepts: ['last group', 'out of bounds', 'tail group', '2', 'pid_m >= num_pid_m', 'missing'],
            contradictionProbe:
              'In the final group (`group_id = 2`, `first_pid_m = 8`), how many valid row blocks actually remain?',
            devilsAdvocateFollowup:
              'What happens to the tiles `(pid_m=8..9, pid_n=0..9)` if `pid_m` computes mod 4 instead of mod 2?',
            directExplanation:
              'The final group has only `10 - 8 = 2` remaining rows, not 4. Without clamping `group_size_m`, `pid_m` spills into invalid indices `10` and `11` while skipping valid `(pid_m, pid_n)` pairs in the last two rows!',
            retestQuestion:
              'Can you verify that when `num_pid_m = 10, num_pid_n = 5, GROUP_SIZE_M = 4`, the final `pid = 49` maps to `(pid_m=9, pid_n=4)`?',
          },
          {
            id: 'tmm-l2-d2',
            kind: 'predict',
            question:
              'If `GROUP_SIZE_M = 1`, what exact scheduling order does the swizzling formula degenerate to?',
            expectedConcepts: ['row-major', 'naive', 'pid_m = pid // num_pid_n', 'pid_n = pid % num_pid_n'],
            contradictionProbe:
              'Can you substitute `GROUP_SIZE_M = 1` into `num_pid_in_group = 1 * num_pid_n` and `group_size_m = 1`?',
            devilsAdvocateFollowup:
              'Wait—what about the extreme opposite where `GROUP_SIZE_M = num_pid_m`?',
            directExplanation:
              '`GROUP_SIZE_M = 1` degenerates exactly to naive row-major order (`pid_m = pid // num_pid_n`, `pid_n = pid % num_pid_n`). Setting `GROUP_SIZE_M = num_pid_m` degenerates to pure column-major order.',
            retestQuestion:
              'When `M` is very small (`M = 128`) and `N` is huge (`N = 16384`), would you pick a large or small `GROUP_SIZE_M`?',
          },
        ],
      },
      {
        id: '2d-pointer-broadcasting',
        name: '2D Pointer Blocks & Broadcasting',
        shortGoal: 'Construct strided 2D tile pointers via `[:, None]` and `[None, :]` and advance them cleanly along K.',
        diagnosticProbe: {
          id: 'tmm-2d-diag',
          kind: 'diagnostic',
          question:
            'In `a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)`, what is the exact shape of `a_ptrs` and why are `None` axes required?',
          expectedConcepts: ['broadcast', 'block_size_m', 'block_size_k', '2d', 'outer sum'],
          contradictionProbe:
            'What would happen if you wrote `offs_am * stride_am + offs_k * stride_ak` without `[:, None]` and `[None, :]`?',
          devilsAdvocateFollowup:
            'Why does passing `stride_am, stride_ak, stride_bk, stride_bn` let the exact same Triton kernel multiply `A @ B.T` with zero transpose copy?',
          directExplanation:
            '`offs_am[:, None]` has shape `(BM, 1)` and `offs_k[None, :]` has shape `(1, BK)`, so adding them broadcasts into a 2D `(BM, BK)` pointer tile. Explicit strides support row-major, column-major, or transposed views with zero copies.',
          retestQuestion:
            'What happens inside `a_ptrs += BLOCK_SIZE_K * stride_ak` on iteration `k` of the K-loop?',
        },
        drills: [
          {
            id: 'tmm-2d-d1',
            kind: 'find_flaw',
            question:
              'A developer writes `offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)` WITHOUT `% M`—if `a` is masked only on K (`offs_k < K - k * BLOCK_SIZE_K`), what breaks on the last row block?',
            expectedConcepts: ['out of bounds', 'row', 'segfault', 'illegal', 'modulo'],
            contradictionProbe:
              'When `M = 100` and `BLOCK_SIZE_M = 64`, `offs_am` for `pid_m = 1` runs from `64` to `127`—are rows `100..127` masked out if only `K` is masked?',
            devilsAdvocateFollowup:
              'Why is `% M` safe for reading `A` even though wrapped rows load duplicate values from rows `0..27`?',
            directExplanation:
              'Without `% M` (or an explicit `M` mask on `tl.load`), rows `100..127` trigger illegal global memory reads! Wrapping `% M` guarantees valid reads, and the final `c_mask` discards those dummy output rows on store.',
            retestQuestion:
              'Can you safely use `% M` on `c_ptrs` during `tl.store` too, or would that destroy the output matrix?',
          },
          {
            id: 'tmm-2d-d2',
            kind: 'explain_why',
            question:
              'Why does Triton’s reference matmul wrap `offs_am % M` on loads instead of writing a 2D load mask `(offs_am[:, None] < M) & (offs_k[None, :] < K - k*BK)`?',
            expectedConcepts: ['hint', 'instruction', 'contiguity', 'aligned', 'predicate', 'faster', 'k-loop'],
            contradictionProbe:
              'If `K` is already evenly divisible by `BLOCK_SIZE_K`, what check disappears inside the hot K-loop?',
            devilsAdvocateFollowup:
              'When `M = 1` (a vector-matrix product), could `% M` cause weird address wrapping that hurts cache line reuse?',
            directExplanation:
              'Keeping `% M` outside the K-loop eliminates the row predicate inside every K-iteration and lets `offs_am` stay strictly valid for `EVEN_K` specialization. And if `M = 1`, `% 1` simply broadcasts row 0 harmlessly (though GEMV needs a different kernel for efficiency).',
            retestQuestion:
              'Why do production Triton matmul kernels specialize with `EVEN_K: tl.constexpr` to skip the K mask completely inside the loop?',
          },
        ],
      },
      {
        id: 'tensor-core-accumulation',
        name: 'Tensor Core tl.dot & fp32 Accumulator',
        shortGoal: 'Leverage `tl.dot` safely with `fp32` accumulation and understand Tensor Core dtype/shape constraints.',
        diagnosticProbe: {
          id: 'tmm-tc-diag',
          kind: 'diagnostic',
          question:
            'Why does `matmul_kernel` initialize `accumulator = tl.zeros(..., dtype=tl.float32)` when inputs `a` and `b` are `fp16`?',
          expectedConcepts: ['overflow', 'rounding', 'catastrophic', 'precision', 'tensor core', 'large k'],
          contradictionProbe:
            'If you accumulate `K = 8192` products of `fp16` numbers around `1.0` directly in `fp16`, what happens to small terms added once the partial sum crosses `2048.0`?',
          devilsAdvocateFollowup:
            'If `tl.dot` accumulates into `fp32`, does it run slower than `fp16` accumulation on Ampere/Hopper Tensor Cores?',
          directExplanation:
            'Large K-reductions quickly overflow `fp16` (`65504`) or lose mantissa precision (spacing at `2048` is `1.0`!). Hardware Tensor Cores accumulate `fp16 × fp16 + fp32` natively at full speed in registers, so `fp32` accumulation costs virtually nothing extra.',
          retestQuestion:
            'When should you cast `accumulator` back to `fp16`—inside the K-loop or once right before `tl.store`?',
        },
        drills: [
          {
            id: 'tmm-tc-d1',
            kind: 'find_flaw',
            question:
              'A programmer writes `accumulator += tl.dot(a, b)` with `fp16` inputs instead of `accumulator = tl.dot(a, b, accumulator)`—what subtlety happens on older Triton versions or registers?',
            expectedConcepts: ['acc=', 'fuse', 'extra register', 'mma', 'output dtype', 'in-place'],
            contradictionProbe:
              'Does `tl.dot(a, b, acc)` map directly to the single fused `MMA` accumulator instruction `D = A*B + C`?',
            devilsAdvocateFollowup:
              'What happens if `a` is `fp32` and `b` is `fp16` when you call `tl.dot(a, b, acc)`?',
            directExplanation:
              'Passing `acc` directly into `tl.dot(a, b, acc)` fuses the multiply-add directly into the hardware MMA accumulator registers without materializing a separate temporary tile. Both operands `a` and `b` must also share the same dtype.',
            retestQuestion:
              'What happens to `tl.dot` on `fp32` inputs if `input_precision` defaults to `"tf32"` vs `"ieee"`?',
          },
          {
            id: 'tmm-tc-d2',
            kind: 'predict',
            question:
              'What minimum dimension requirement does `tl.dot` impose on `(BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K)`?',
            expectedConcepts: ['16', 'tensor core', 'mma', 'minimum', 'power of two'],
            contradictionProbe:
              'Try setting `BLOCK_SIZE_M = 8` for a small skinny matmul with `tl.dot`—does Tensor Core MMA accept an `8 × 8` tile directly?',
            devilsAdvocateFollowup:
              'If `M = 4` (decode batch size 4), how do you still run `tl.dot` without wasting 75% of compute—or do you switch to a GEMV kernel?',
            directExplanation:
              '`tl.dot` requires `M, N, K >= 16` (powers of 2) to lower cleanly to hardware Tensor Core MMA instructions (`16×16×16` / `wgmma`). For tiny `M` like LLM token decode (`M = 1..8`), padding wastes compute and memory-bound GEMV/split-K kernels win.',
            retestQuestion:
              'Why is LLM decode (`M = 1`) memory-bandwidth-bound on weights even when `K = N = 8192`?',
          },
        ],
      },
      {
        id: 'masking-and-epilogue',
        name: 'K-Tail Masking & Fused Epilogues',
        shortGoal: 'Mask tail K-elements with `0.0`, mask 2D stores cleanly, and fuse post-matmul ops before writing HBM.',
        diagnosticProbe: {
          id: 'tmm-me-diag',
          kind: 'diagnostic',
          question:
            'Inside the K-loop, why is `other=0.0` mandatory on both `tl.load(a_ptrs, ...)` and `tl.load(b_ptrs, ...)` when `K` is not a multiple of `BLOCK_SIZE_K`?',
          expectedConcepts: ['zero', 'dot product', 'garbage', 'nan', 'identity', 'contribute 0'],
          contradictionProbe:
            'What happens to `tl.dot(a, b)` if lane `k = 50` (past `K = 49`) contains garbage or `NaN` inside `a` or `b`?',
          devilsAdvocateFollowup:
            'If `a` is masked with `0.0`, why can you still NOT skip masking `b` when computing `0.0 * b`?',
          directExplanation:
            'Even if `a` contains `0.0`, an unmasked `b` could read garbage, `NaN`, or trigger an illegal memory access—and `0.0 * NaN == NaN`! Both `a` and `b` must be masked with `other=0.0` on the tail K-iteration.',
          retestQuestion:
            'Why does masking `b_ptrs` use `offs_k[:, None] < K - k * BLOCK_SIZE_K` instead of `offs_k[None, :]`?',
        },
        drills: [
          {
            id: 'tmm-me-d1',
            kind: 'explain_why',
            question:
              'Why is fusing `+ bias` or `relu` / `gelu` into the epilogue right before `tl.store(c_ptrs, c, mask=c_mask)` almost free in Triton?',
            expectedConcepts: ['already in registers', 'hbm', 'round-trip', 'memory-bound', 'fusion'],
            contradictionProbe:
              'Can you compare the HBM traffic of writing `C`, launching a separate `activation(C)` kernel that reads and writes `C`, versus running `relu` in registers before `tl.store`?',
            devilsAdvocateFollowup:
              'Should a bias addition happen while `accumulator` is still `fp32` or after casting `c` to `fp16`?',
            directExplanation:
              'The output tile is already sitting in registers! Running bias/activation before `tl.store` avoids an entire extra HBM read+write pass of `M × N` elements and an extra kernel launch. Do it in `fp32` before the final cast to `fp16` for maximum accuracy.',
            retestQuestion:
              'In `c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)`, what bug happens if you write `and` instead of `&` in Triton?',
          },
          {
            id: 'tmm-me-d2',
            kind: 'predict',
            question:
              'What happens on `c_ptrs` if `K = 0` (empty inner dimension)?',
            expectedConcepts: ['loop skips', 'zeros', 'stores 0', 'valid'],
            contradictionProbe:
              'Trace `for k in range(0, tl.cdiv(0, BLOCK_SIZE_K))`—what value remains in `accumulator` before `tl.store`?',
            devilsAdvocateFollowup:
              'Is writing zeros for an empty inner dimension `K = 0` the mathematically exact result of a matrix product?',
            directExplanation:
              'The K-loop executes 0 times, `accumulator` stays `tl.zeros(...)`, and the kernel cleanly stores an exact `M × N` zero matrix.',
            retestQuestion:
              'What happens instead if `M = 0` or `N = 0` when launching the grid?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'tmm-final-1',
        kind: 'final_integrative',
        question:
          'You add L2 swizzling (`GROUP_SIZE_M = 8`) to `matmul_kernel` and benchmark a square `4096 × 4096` fp16 matmul with odd `K = 4095`—which exact performance knob and correctness guard matter most?',
        expectedConcepts: ['num_stages', 'k mask', 'other=0.0', 'group_size_m', 'even_k', 'fp32', 'c_mask'],
        contradictionProbe:
          'Which optimization breaks immediately if `K = 4095` is assumed divisible by `BLOCK_SIZE_K = 64`?',
        devilsAdvocateFollowup:
          'Why does increasing `num_stages` from 1 to 3–4 often matter even MORE than `GROUP_SIZE_M` on Ampere/Hopper?',
        directExplanation:
          'Correctness hinges on `offs_k < K - k * BLOCK_SIZE_K` with `other=0.0` on both `a` and `b`, clamped `group_size_m`, `fp32` `tl.dot` accumulation, and 2D `c_mask` on store. For speed, `num_stages = 3..4` software-pipelines async global->SMEM copies alongside Tensor Core `mma` while `GROUP_SIZE_M = 8` keeps L2 hot.',
        retestQuestion:
          'What happens if you crank `num_stages` too high (e.g., `num_stages = 8`) on a GPU with limited shared memory per SM?',
      },
      {
        id: 'tmm-final-2',
        kind: 'final_integrative',
        question:
          'Explain how to compute `C = A @ B^T` with `matmul_kernel` without ever allocating a transposed copy of `B`—which exact stride arguments change?',
        expectedConcepts: ['stride_bk', 'stride_bn', 'swap', 'zero-copy', 'view', 'coalesc'],
        contradictionProbe:
          'If `B` has shape `(N, K)` row-major (`stride=(K, 1)`), what are `B.T.stride(0)` and `B.T.stride(1)`?',
        devilsAdvocateFollowup:
          'Does `matmul_kernel` even care if `stride_bk == 1` and `stride_bn == K`, or does Triton automatically adapt shared-memory loading?',
        directExplanation:
          'Simply pass `B.stride(1)` as `stride_bk` and `B.stride(0)` as `stride_bn` (i.e. `b_t.stride(0), b_t.stride(1)`). Triton handles non-unit strides natively, adjusting global-to-SMEM coalescing along the contiguous `K` dimension (`stride_bk = 1`) with zero copy!',
        retestQuestion:
          'Why is `stride_bk = 1` often great for Tensor Core `ldmatrix` loads in `fp16`?',
      },
    ],
  },

  'triton-flash-attention': {
    problemId: 'triton-flash-attention',
    topicTitle: 'FlashAttention Forward Pass with Online Rescaling',
    coreMentalModel:
      'Pin `Q` in registers/SRAM and stream `K, V` blocks through an online `(m_i, l_i, acc)` rescaling loop so the `O(N^2)` attention matrix never leaves on-chip memory.',
    subskills: [
      {
        id: 'io-complexity-bottleneck',
        name: 'IO Complexity & SRAM Pinning',
        shortGoal: 'Derive why FlashAttention cuts HBM traffic from `O(N^2)` to `O(N^2 d / M_SRAM)` and pin `Q` in SRAM.',
        diagnosticProbe: {
          id: 'tfa-io-diag',
          kind: 'diagnostic',
          question:
            'Why is standard attention `softmax(Q K^T / sqrt(d)) V` slow and memory-hungry at sequence length `N = 32768`, even though `N^2 d` FLOPs still run fast on Tensor Cores?',
          expectedConcepts: ['hbm', 'o(n^2)', 'materialize', 'sram', 'bandwidth', 'memory'],
          contradictionProbe:
            'In `fp16` with `batch=8, heads=32, N=32768`, how many gigabytes does the materialized `QK^T` matrix occupy?',
          devilsAdvocateFollowup:
            'FlashAttention actually does extra FLOPs (rescaling + recomputation in backward)—how can doing MORE FLOPs be 3× faster?',
          directExplanation:
            'Standard attention writes/reads the `O(N^2)` attention matrix (`batch*heads*N^2*2` bytes = 512 GB at N=32k!) to/from slow HBM across matmul, mask, softmax, dropout, and V-matmul. Pinning `Q` in SRAM and streaming `K, V` tiles cuts HBM traffic to `O(N^2 d / M_SRAM)` and memory to `O(N)`.',
          retestQuestion:
            'Which loop sits on the OUTSIDE in FlashAttention-2 (and why): `Q` blocks or `K/V` blocks?',
        },
        drills: [
          {
            id: 'tfa-io-d1',
            kind: 'explain_why',
            question:
              'Why does FlashAttention-2 parallelize across `Q` blocks (keeping `Q` and `acc` pinned in registers) instead of FlashAttention-1’s outer `K/V` loop?',
            expectedConcepts: ['no atomic', 'no hbm write', 'acc in registers', 'parallel', 'outer q'],
            contradictionProbe:
              'If different CTAs owned different `K/V` blocks instead of different `Q` blocks, what would they have to read/write in HBM on every iteration?',
            devilsAdvocateFollowup:
              'When `batch * heads * (N / BLOCK_M)` is tiny (e.g., decoding 1 query token over a 128k KV cache!), why do we flip back and split `K/V` (FlashDecoding)?',
            directExplanation:
              'Pinning `Q` per program lets `O_i` (`acc`) stay in registers for the entire loop and write to HBM only once—zero cross-block reduction! FlashDecoding splits `K/V` only when `Q` has too few blocks to fill all SMs.',
            retestQuestion:
              'In `flash_attn_fwd_kernel`, how many times is `q` loaded from HBM versus `k` and `v`?',
          },
          {
            id: 'tfa-io-d2',
            kind: 'predict',
            question:
              'If `HEAD_DIM = 128` in `fp16` and `BLOCK_M = 128, BLOCK_N = 64`, roughly how many KB of SRAM hold `q`, `k`, `v`, and `fp32 acc`?',
            expectedConcepts: ['kb', '32', '64', 'register', 'sram', 'capacity'],
            contradictionProbe:
              'Can you compute `128 * 128 * 2B` for `q`, `64 * 128 * 2B` each for `k` and `v`, and `128 * 128 * 4B` for `acc`?',
            devilsAdvocateFollowup:
              'What happens when `HEAD_DIM` jumps to `512`—why can’t you keep `BLOCK_M = 128` with the same GPU register budget?',
            directExplanation:
              '`q` is 32 KB, `k` + `v` are 16 KB + 16 KB = 32 KB, and `fp32 acc` is 64 KB—128 KB total, fitting comfortably on modern Hopper/Ampere SMs. At `HEAD_DIM = 512`, `acc` alone quadruples to 256 KB, forcing smaller `BLOCK_M`/`BLOCK_N`.',
            retestQuestion:
              'Why is `acc` stored in `fp32` (4B) instead of `fp16` (2B) even though `Q, K, V, Out` are `fp16`?',
          },
        ],
      },
      {
        id: 'online-rescaling-loop',
        name: 'Online Rescaling Loop Invariant',
        shortGoal: 'Maintain exact `(m_i, l_i, acc)` invariants across streaming `K, V` blocks with `alpha = exp(m_i - m_ij)`.',
        diagnosticProbe: {
          id: 'tfa-or-diag',
          kind: 'diagnostic',
          question:
            'When a new `K, V` tile produces a larger row max `m_ij > m_i`, by what exact factor must both `l_i` and `acc` be multiplied before adding the new tile’s contribution?',
          expectedConcepts: ['alpha', 'exp(m_i - m_ij)', 'm_i - m_ij', 'both', 'before'],
          contradictionProbe:
            'If `acc` previously held `sum_old exp(qk_old - m_i) * V_old`, multiply it by `exp(m_i - m_ij)` and simplify the exponent?',
          devilsAdvocateFollowup:
            'What happens to the output if you forget to rescale `acc` by `alpha[:, None]` while still rescaling `l_i` by `alpha`?',
          directExplanation:
            'Multiply both `l_i` and `acc` by `alpha = tl.exp(m_i - m_ij)` before adding `tl.sum(p, 1)` and `tl.dot(p, v)`. That re-bases every previous KV block’s weights from `m_i` to `m_ij` identically.',
          retestQuestion:
            'On the very first KV tile (`m_i = -inf`), what do `m_i - m_ij` and `alpha` evaluate to assuming at least one finite score?',
        },
        drills: [
          {
            id: 'tfa-or-d1',
            kind: 'find_flaw',
            question:
              'A developer computes `acc = tl.dot(p.to(v.dtype), v, acc)` FIRST and multiplies `acc = acc * alpha[:, None]` AFTER—what exact corruption occurs?',
            expectedConcepts: ['wrongly rescales new tile', 'double scale', 'new p', 'before', 'order'],
            contradictionProbe:
              'Is the new tile `p = exp(qk - m_ij)` already computed relative to `m_ij`, or relative to the old `m_i`?',
            devilsAdvocateFollowup:
              'When does that bug accidentally stay invisible during a small unit test?',
            directExplanation:
              'Multiplying after `tl.dot` wrongly shrinks the brand-new `p @ V` contribution (already scaled to `m_ij`!) by `alpha`, severely under-weighting whichever KV block happened to follow a new maximum. It only hides when `m_ij == m_i` (`alpha == 1`).',
            retestQuestion:
              'Can you write the exact 4-line update order for `l_i`, `acc`, and `m_i` once `qk`, `m_ij`, `p`, and `alpha` are computed?',
          },
          {
            id: 'tfa-or-d2',
            kind: 'explain_why',
            question:
              'Why is `alpha[:, None]` broadcast with `[:, None]` when scaling `acc`, while `l_i * alpha` uses 1D `alpha`?',
            expectedConcepts: ['shape', 'block_m', 'head_dim', 'broadcast', '2d', '1d'],
            contradictionProbe:
              'What are the exact shapes of `alpha`, `l_i`, and `acc` inside the kernel?',
            devilsAdvocateFollowup:
              'Does every feature dimension `d` in row `i` share the same softmax denominator and therefore the same `alpha[i]`?',
            directExplanation:
              '`alpha` and `l_i` are both 1D `(BLOCK_M,)` vectors (one max/sum per query row). `acc` is 2D `(BLOCK_M, HEAD_DIM)`, so `alpha[:, None]` expands to `(BLOCK_M, 1)` to scale every head dimension of query row `i` equally.',
            retestQuestion:
              'What shape error occurs if you accidentally write `acc * alpha[None, :]` when `BLOCK_M == HEAD_DIM`?',
          },
        ],
      },
      {
        id: 'single-final-normalization',
        name: 'Deferred Normalization & Tensor Core Dtype',
        shortGoal: 'Explain FlashAttention-2’s single post-loop division and safe `p.to(v.dtype)` casting.',
        diagnosticProbe: {
          id: 'tfa-sn-diag',
          kind: 'diagnostic',
          question:
            'How does deferring `acc = acc / l_i[:, None]` to once after the KV loop improve on FlashAttention-1’s per-iteration normalization?',
          expectedConcepts: ['once', 'avoid', 'division', 'non-matmul', 'flops', 'round-trip', 'fa2'],
          contradictionProbe:
            'In FlashAttention-1, every KV iteration multiplied `acc` by `l_old`, rescaled by `alpha`, added `p @ V`, and divided by `l_new`—how many extra vector ops did that add per tile?',
          devilsAdvocateFollowup:
            'Wait—could leaving `acc` unnormalized across 10,000 KV tiles ever cause `acc` itself to overflow `fp32`?',
          directExplanation:
            'Each `p = exp(qk - m_ij) <= 1.0`, so `acc` grows at most as `O(N * max|V|)`—far inside `fp32` range (`3.4e38`). Deferring division to once after the loop cuts non-matmul vector ops dramatically so Tensor Cores stay saturated.',
          retestQuestion:
            'If `O` is later needed for the FlashAttention backward pass, what single scalar per query row must the forward pass also save to HBM (instead of the `N × N` matrix)?',
        },
        drills: [
          {
            id: 'tfa-sn-d1',
            kind: 'explain_why',
            question:
              'Why do we cast `p.to(v.dtype)` right before `tl.dot(p.to(v.dtype), v, acc)`?',
            expectedConcepts: ['dtype match', 'fp16', 'bf16', 'tensor core', 'fp32', 'mma'],
            contradictionProbe:
              'What dtype is `p = tl.exp(qk - m_ij[:, None])` versus `v` when inputs are `fp16` or `bf16`?',
            devilsAdvocateFollowup:
              'Even though `p` is cast to `fp16`/`bf16` for Tensor Core multiply, what dtype remains in `acc`?',
            directExplanation:
              'Because `m_i` and `qk` are `fp32`, `p` is `fp32` while `v` is `fp16`/`bf16`. Casting `p.to(v.dtype)` satisfies `tl.dot`’s matching-operand rule and runs the multiply on Tensor Cores while keeping accumulation in `fp32`.',
            retestQuestion:
              'Even if casting `p ∈ [0, 1]` to `fp16` avoids overflow, what precision problem can affect very small attention weights?',
          },
          {
            id: 'tfa-sn-d2',
            kind: 'predict',
            question:
              'If you keep `m_i` in `fp32` and store the log-sum-exp `lse = m_i + tl.log(l_i)` per query row at the end, how does the backward pass avoid storing `QK^T`?',
            expectedConcepts: ['recompute', 'lse', 'softmax', 'exp(qk - lse)', 'backward', 'o(n)'],
            contradictionProbe:
              'Given `q`, `k`, and the scalar `lse_i = m_i + log(l_i)` for row `i`, how do you reconstruct exact `p_ij` inside the backward kernel?',
            devilsAdvocateFollowup:
              'Why is recomputing `p_ij = exp(q_i · k_j - lse_i)` in SRAM faster than reading `p_ij` back from HBM?',
            directExplanation:
              'Saving only the `O(N)` vector `lse = m_i + log(l_i)` lets the backward kernel recompute `p_ij = exp(qk - lse_i)` on the fly inside SRAM in a single step—avoiding storing/reading the giant `O(N^2)` attention matrix in HBM.',
            retestQuestion:
              'In `p_ij = exp(qk - lse_i)`, can `qk - lse_i` ever exceed `0`?',
          },
        ],
      },
      {
        id: 'masking-and-causality',
        name: 'Tail Masking, Causal Skipping & Stability',
        shortGoal: 'Mask tail keys safely with `-inf`, guard fully-masked blocks, and skip upper-triangle causal tiles.',
        diagnosticProbe: {
          id: 'tfa-mc-diag',
          kind: 'diagnostic',
          question:
            'In `qk = tl.where(cols[None, :] < N_CTX, qk, -float("inf"))`, why is masking `qk` still necessary even though `k` and `v` were already loaded with `other=0.0`?',
          expectedConcepts: ['exp(0)', '1', 'contaminat', 'denominator', 'l_i', 'padded keys'],
          contradictionProbe:
            'When a padded `k` row is loaded as all zeros (`0.0`), what dot product `q · k` does it produce—and what is `exp(0.0 - m)`?',
          devilsAdvocateFollowup:
            'If `v` is also `0.0` for that padded key, `p * v = 0`, so why does the final output `acc / l_i` STILL come out completely wrong?',
          directExplanation:
            'Zero-padded `k` produces `qk = 0.0`, whose exponential `exp(0 - m)` is nonzero and inflates the denominator `l_i` (AND can even hijack `m_ij` when real scores are negative!). Masking `qk` to `-inf` drives `p = 0.0` cleanly.',
          retestQuestion:
            'What happens if a padded `v` value happened to be `NaN` even after `p` is masked to `0.0`?',
        },
        drills: [
          {
            id: 'tfa-mc-d1',
            kind: 'apply',
            question:
              'For causal autoregressive attention (token `m` can only attend to `n <= m`), how do you skip half the KV loop iterations and which single block still needs an elementwise mask?',
            expectedConcepts: ['hi = (start_m + 1) * block_m', 'diagonal', 'half', 'upper triangle', 'on-diagonal'],
            contradictionProbe:
              'For a query block covering rows `[start_m * BM, (start_m + 1) * BM)`, which `start_n` key blocks are strictly in the future and can be skipped completely?',
            devilsAdvocateFollowup:
              'For the strictly earlier off-diagonal blocks (`start_n + BN <= start_m * BM`), do you even need to evaluate `tl.where(offs_m[:, None] >= cols[None, :], ...)`?',
            directExplanation:
              'Run the unmasked loop up to `hi = start_m * BLOCK_M`, skipping all strictly-future blocks completely (halving FLOPs!). Only the diagonal band of blocks overlapping `[start_m * BM, (start_m + 1) * BM)` needs the elementwise causal mask `offs_m[:, None] >= cols[None, :]`.',
            retestQuestion:
              'If you split the kernel into an unmasked prefix loop and a masked diagonal loop, what load-imbalance issue appears across `start_m = 0` vs `start_m = num_m - 1`?',
          },
          {
            id: 'tfa-mc-d2',
            kind: 'find_flaw',
            question:
              'In causal/sliding-window attention, a single block gets completely masked to `-inf`—what happens if you trace `m_ij = max(-inf, -inf)` and `alpha = exp(-inf - (-inf))`?',
            expectedConcepts: ['nan', '-inf - (-inf)', '0/0', 'guard', 'tl.where'],
            contradictionProbe:
              'What exact IEEE-754 value does `exp((-inf) - (-inf))` produce?',
            devilsAdvocateFollowup:
              'How does `tl.where(m_ij == -float("inf"), 0.0, ...)` prevent that `NaN` from infecting `acc`?',
            directExplanation:
              'When an entire row is masked, `m_ij == -inf`, turning `qk - m_ij` and `m_i - m_ij` into `NaN`, which poisons `l_i` and `acc` permanently for all later KV blocks. Clamping `m_ij` or guarding `alpha` / `p` with `tl.where` fixes it.',
            retestQuestion:
              'Why is a sliding-window attention mask even more likely to trigger an all-`-inf` tile than pure causal attention?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'tfa-final-1',
        kind: 'final_integrative',
        question:
          'You implement `flash_attn_fwd_kernel` and get exact matches on `N_CTX = 1024`, then test `N_CTX = 1000` with `BLOCK_M = 64, BLOCK_N = 64` and suddenly see ~5% error on EVERY row—which exact line is missing?',
        expectedConcepts: ['qk mask', 'cols < n_ctx', '-inf', 'denominator', 'l_i', 'padded k'],
        contradictionProbe:
          'Why did `N_CTX = 1024` pass cleanly while `N_CTX = 1000` corrupted even row 0?',
        devilsAdvocateFollowup:
          'Wait—if you masked `k` and `v` loads with `other=0.0`, why did every single query row still suffer ~5% shrinkage?',
        directExplanation:
          'The missing line is `qk = tl.where(cols[None, :] < N_CTX, qk, -float("inf"))`! With `N_CTX = 1000`, the last KV tile has 24 zero-padded keys whose `qk = 0.0` add `24 * exp(0 - m)` into every row’s denominator `l_i`, uniformly shrinking all outputs.',
        retestQuestion:
          'How do you verify via a one-line assertion on `l_i` that padded keys never leaked into the softmax?',
      },
      {
        id: 'tfa-final-2',
        kind: 'final_integrative',
        question:
          'Can you design a single change to `flash_attn_fwd_kernel` to support **multi-head causal attention** with **GQA** (32 query heads sharing 8 KV heads) at near-zero extra memory cost?',
        expectedConcepts: ['off_h // group', 'kv_head', 'stride', 'causal', 'zero-copy', 'broadcast'],
        contradictionProbe:
          'If query head `off_h` is read from `program_id(1)`, which KV head index owns it when `group_size = 32 // 8 = 4`?',
        devilsAdvocateFollowup:
          'Should you call `.repeat_interleave(4, dim=1)` on `K` and `V` before launching, or handle the mapping inside the kernel?',
        directExplanation:
          'Compute `off_kv_h = off_h // group_size` inside the kernel to index `K` and `V` pointers directly (zero copy, zero 4× HBM bloat!), and split the KV loop into an unmasked prefix up to `start_m * BLOCK_M` plus a masked diagonal block.',
        retestQuestion:
          'In GQA decoding, how does sharing 1 KV head across 4 Q heads change the arithmetic intensity of attention?',
      },
    ],
  },

  // ===========================================================================
  // TRACK 3: PYTORCH LOW-LEVEL INTERNALS
  // ===========================================================================
  'pytorch-strides-views': {
    problemId: 'pytorch-strides-views',
    topicTitle: 'Strided Memory Layouts, as_strided & Zero-Copy Views',
    coreMentalModel:
      'Every tensor is a lightweight header `(storage*, offset, shape, strides)` over a 1D flat buffer; `transpose`, slicing, and `as_strided` mutate only that metadata with zero byte copies.',
    subskills: [
      {
        id: 'storage-metadata-model',
        name: 'Flat Storage & Offset-Stride Addressing',
        shortGoal: 'Map multi-dimensional tensor indices to flat storage offsets and reason about view aliasing.',
        diagnosticProbe: {
          id: 'psv-sm-diag',
          kind: 'diagnostic',
          question:
            'Given a `StridedTensor` with `offset = 3`, `shape = (2, 4)`, and `strides = (10, 2)`, which exact flat storage index does `get(1, 3)` access?',
          expectedConcepts: ['19', 'offset + i * s', 'dot product', '3 + 10 + 6'],
          contradictionProbe:
            'Can you plug `i = (1, 3)` and `strides = (10, 2)` into `offset + sum(i_k * s_k)`?',
          devilsAdvocateFollowup:
            'Can two completely different logical coordinates `(i0, i1)` in a valid `StridedTensor` legally map to the exact same flat storage index?',
          directExplanation:
            '`addr = 3 + 1 * 10 + 3 * 2 = 19`. Every element read is simply the storage offset plus the dot product of the index tuple and stride tuple—and zero-stride broadcasting or overlapping `as_strided` views deliberately alias multiple logical indices to one address.',
          retestQuestion:
            'If a broadcasted tensor has `strides = (0, 1)`, what happens to all rows when you mutate `t.set(42, 0, 2)`?',
        },
        drills: [
          {
            id: 'psv-sm-d1',
            kind: 'predict',
            question:
              'You create `v = t.transpose(0, 1)` and execute `v.set(999, 0, 2)`—what is `t.get(2, 0)` afterward and why?',
            expectedConcepts: ['999', 'same data', 'alias', 'zero-copy', 'shared storage'],
            contradictionProbe:
              'Does `transpose(0, 1)` allocate a new backing `data` buffer or point to `self.data`?',
            devilsAdvocateFollowup:
              'Why is in-place mutation of a zero-copy view dangerous inside PyTorch autograd?',
            directExplanation:
              '`t.get(2, 0)` immediately returns `999` because `v` and `t` alias the exact same backing storage buffer. Only `shape` and `strides` were swapped—which is also why PyTorch’s autograd version counter flags in-place edits on views needed for backward.',
            retestQuestion:
              'If you want `v` to be independent of future mutations to `t`, what operation breaks storage aliasing?',
          },
          {
            id: 'psv-sm-d2',
            kind: 'explain_why',
            question:
              'Why must negative indices be either explicitly rejected or normalized before running `addr = offset + sum(i * s)`?',
            expectedConcepts: ['bounds', 'python wrap', 'wrong element', 'silent', 'indexerror'],
            contradictionProbe:
              'In Python, does `self.data[-1]` raise an error or silently read from the end of the underlying storage array?',
            devilsAdvocateFollowup:
              'Even with valid non-negative indices `0 <= i_k < shape[k]`, can a crafted `as_strided` call still read past the end of `data`?',
            directExplanation:
              'Python lists wrap negative indices silently to the end of `data` instead of faulting, corrupting lookups. Checking `0 <= i < dim` catches logical out-of-bounds, while `as_strided` must also verify `max_addr < len(data)` to avoid buffer over-reads.',
            retestQuestion:
              'Can you write the exact maximum flat storage offset touched by a non-empty `StridedTensor` with positive strides?',
          },
        ],
      },
      {
        id: 'contiguous-stride-invariant',
        name: 'Contiguous Strides & Singleton Dimensions',
        shortGoal: 'Compute row-major strides right-to-left and handle size-1 and size-0 edge cases accurately.',
        diagnosticProbe: {
          id: 'psv-cs-diag',
          kind: 'diagnostic',
          question:
            'What exact row-major contiguous stride tuple corresponds to shape `(2, 3, 4)`?',
          expectedConcepts: ['12, 4, 1', 'right to left', 'cumulative product', 'row-major'],
          contradictionProbe:
            'When stepping from `(0, 0, 0)` to `(0, 1, 0)` versus `(0, 0, 0)` to `(1, 0, 0)` in row-major order, how many elements does each step skip?',
          devilsAdvocateFollowup:
            'If a tensor has shape `(1, 4)` and strides `(999, 1)`, does PyTorch consider `is_contiguous()` to be `True` or `False`?',
          directExplanation:
            'Walking right-to-left: `s[2] = 1`, `s[1] = 1 * 4 = 4`, `s[0] = 4 * 3 = 12`, giving `(12, 4, 1)`. And `(1, 4)` with stride `(999, 1)` IS contiguous because the size-1 dimension can never be incremented (`i_0` is always `0`).',
          retestQuestion:
            'What does `is_contiguous()` return for shape `(3, 1, 4)` with strides `(4, 999, 1)` versus `(8, 999, 1)`?',
        },
        drills: [
          {
            id: 'psv-cs-d1',
            kind: 'find_flaw',
            question:
              'A student writes `is_contiguous()` by checking `self.strides == compute_contiguous_strides(self.shape)`—on which valid contiguous tensor does that disagree with PyTorch?',
            expectedConcepts: ['singleton', 'size 1', 'size 0', 'ignored', 'empty'],
            contradictionProbe:
              'Can you test shape `(1, 4)` with strides `(999, 1)` and shape `(0, 4)` with strides `(100, 1)`?',
            devilsAdvocateFollowup:
              'Does `expected` get multiplied by `size` when `size == 1` in the right-to-left scan?',
            directExplanation:
              'Exact tuple equality falsely rejects tensors with arbitrary strides on size-1 dimensions (e.g. `(1, 4)` with `(999, 1)`) and zero-element tensors (`size == 0`). Skipping `size == 1` and returning `True` for `size == 0` matches PyTorch’s exact rule.',
            retestQuestion:
              'If a tensor has shape `(2, 1, 3)` and strides `(3, 99, 1)`, walk the loop from right to left showing `expected` at every step?',
          },
          {
            id: 'psv-cs-d2',
            kind: 'predict',
            question:
              'After `t` of shape `(1, 5)` is transposed to `(5, 1)`, is `t.transpose(0, 1).is_contiguous()` `True` or `False`?',
            expectedConcepts: ['true', 'singleton', '1d', 'size 1', 'contiguous'],
            contradictionProbe:
              'What are the shape and strides of `(1, 5)` after swapping dim 0 and dim 1?',
            devilsAdvocateFollowup:
              'In general, when does transposing two dimensions `(d0, d1)` of a contiguous tensor keep it contiguous?',
            directExplanation:
              'It remains `True`! Its new shape is `(5, 1)` and strides are `(1, 5)`: skipping the trailing singleton leaves dim 0 with stride `1 == expected`. In general, swapping dimensions stays contiguous whenever at least one of the two dimensions has size `<= 1` (or both have size 1).',
            retestQuestion:
              'Does `t.transpose(0, 1).transpose(0, 1)` restore `is_contiguous() == True` for a `(3, 4)` tensor?',
          },
        ],
      },
      {
        id: 'zero-copy-views',
        name: 'Zero-Copy Transpose & Overlapping as_strided',
        shortGoal: 'Construct sliding windows and lagged matrices with `as_strided` and recognize aliasing hazards.',
        diagnosticProbe: {
          id: 'psv-zc-diag',
          kind: 'diagnostic',
          question:
            'Given a 1D price series of length `T`, what exact `(new_shape, new_strides)` passed to `as_strided` creates all overlapping rolling windows of length `W` with zero copy?',
          expectedConcepts: ['t - w + 1', 'w', '(1, 1)', 'overlap', 'window'],
          contradictionProbe:
            'Moving down one row advances the window start by how many elements, and moving right one column inside a window advances by how many elements?',
          devilsAdvocateFollowup:
            'If you pass that `(T - W + 1, W)` strided window directly to a CUDA/C++ kernel expecting contiguous input, what silent bug can happen?',
          directExplanation:
            '`new_shape = (T - W + 1, W)` and `new_strides = (1, 1)`. Stepping either row or column advances by 1 element in flat storage, yielding a zero-copy lag matrix—which is non-contiguous (`stride(0) = 1 != W`), so naive kernels assuming contiguous `row * W + col` will read garbage.',
          retestQuestion:
            'How do you change `new_strides` so the rolling windows step forward by stride `2` (non-adjacent windows of width `W`)?',
        },
        drills: [
          {
            id: 'psv-zc-d1',
            kind: 'find_flaw',
            question:
              'A quant uses `win = seq.as_strided((T - W + 1, W), (1, 1))` and then normalizes it in-place with `win -= mean_per_row`—why do the normalized rows become corrupted?',
            expectedConcepts: ['overlapping', 'alias', 'mutate', 'overwrite', 'same element', 'twice'],
            contradictionProbe:
              'Does `seq[2]` appear in row 0, row 1, and row 2 of `win` simultaneously?',
            devilsAdvocateFollowup:
              'Which exact property makes `as_strided` safe for read-only forward kernels yet dangerous for in-place writes?',
            directExplanation:
              'Overlapping windows alias the same backing elements across multiple rows! Subtracting row 0’s mean mutates `seq[2]` before row 1 and row 2 use it, corrupting every subsequent row. Overlapping views must be treated strictly as read-only (or cloned first).',
            retestQuestion:
              'What about PyTorch’s `expand` (stride `0`): why does in-place addition into an expanded tensor fail or misbehave?',
          },
          {
            id: 'psv-zc-d2',
            kind: 'apply',
            question:
              'How do you extract the main diagonal of a contiguous `N × N` matrix using a single zero-copy `as_strided` call?',
            expectedConcepts: ['(n,)', '(n + 1,)', 'stride', 'zero-copy'],
            contradictionProbe:
              'In flat row-major storage of an `N × N` matrix, how many elements separate `A[0, 0]`, `A[1, 1]`, and `A[2, 2]`?',
            devilsAdvocateFollowup:
              'How would you extract the first super-diagonal (`A[0, 1], A[1, 2], ...`) using `new_offset`?',
            directExplanation:
              'Call `A.as_strided((N,), (N + 1,), new_offset=0)`. Moving down 1 row skips `N` elements and moving right 1 column adds `1`, totaling stride `N + 1`. For the super-diagonal, use `new_shape=(N - 1,)`, `new_strides=(N + 1,)`, `new_offset=1`.',
            retestQuestion:
              'What exact `(new_shape, new_strides, new_offset)` extracts the anti-diagonal (`A[0, N-1], A[1, N-2], ...`)?',
          },
        ],
      },
      {
        id: 'memory-hierarchy-impact',
        name: 'Stride Order & Hardware Cache Efficiency',
        shortGoal: 'Connect inner-loop stride directly to CPU 64B cache lines and GPU 128B warp coalescing.',
        diagnosticProbe: {
          id: 'psv-mh-diag',
          kind: 'diagnostic',
          question:
            'Why is summing a contiguous `(4096, 4096)` float32 tensor along `dim=1` (inner dimension) dramatically faster than summing along `dim=0` (or after `.T`)?',
          expectedConcepts: ['cache line', 'stride 1', 'spatial locality', 'coalesc', '64b', '128b'],
          contradictionProbe:
            'When you read consecutive elements along `dim=1`, how many bytes jump between loads compared to jumping along `dim=0` (`4096 * 4 = 16 KB`)?',
          devilsAdvocateFollowup:
            'When you call `.contiguous()` on a transposed tensor before feeding it to a CUDA kernel, when is that extra copy actually faster overall?',
          directExplanation:
            'Inner-dimension (`stride = 1`) access uses every byte of each fetched 64B CPU cache line / 128B GPU warp sector and engages hardware prefetchers. Stride `16 KB` misses cache on every single element and destroys coalescing.',
          retestQuestion:
            'How does `channels_last` (`NHWC`) memory format change the stride tuple of a 4D `(N, C, H, W)` tensor without changing its logical shape?',
        },
        drills: [
          {
            id: 'psv-mh-d1',
            kind: 'explain_why',
            question:
              'Why does `torch.matmul(A, B.T)` NOT trigger a costly `.contiguous()` copy even though `B.T` has `is_contiguous() == False`?',
            expectedConcepts: ['blas', 'cublas', 'trans', 'flag', 'stride', 'hardware', 'gemm'],
            contradictionProbe:
              'What layout flags (`transa`, `transb`) do BLAS/cuBLAS GEMM kernels natively accept?',
            devilsAdvocateFollowup:
              'Contrast that with calling `B.T.view(-1)`—why does `view` throw a `RuntimeError` while `reshape` silently allocates a copy?',
            directExplanation:
              'cuBLAS/BLAS GEMM kernels accept transposed stride layouts natively (`OP_T`) and adjust shared-memory loading internally with zero copy. In contrast, `.view(-1)` refuses non-contiguous inputs because a 1D flat view cannot express a single stride across rows.',
            retestQuestion:
              'When CAN `.view(-1)` succeed on a non-contiguous tensor without copying?',
          },
          {
            id: 'psv-mh-d2',
            kind: 'predict',
            question:
              'On a `(1024, 1024)` tensor, compare the memory allocated by `x.transpose(0, 1)` vs `x.transpose(0, 1).contiguous()`?',
            expectedConcepts: ['0 bytes', '4 mb', 'copy', 'storage', 'header'],
            contradictionProbe:
              'How many bytes does a `1024 × 1024` fp32 buffer consume versus updating a tiny shape/stride metadata header?',
            devilsAdvocateFollowup:
              'If you run `x.T.contiguous()` inside a tight training loop, why might profiling blame the wrong line?',
            directExplanation:
              '`x.transpose(0, 1)` allocates 0 extra backing bytes (O(1) metadata swap), whereas `.contiguous()` allocates a brand-new `1024 * 1024 * 4 = 4 MB` buffer and runs an O(N^2) copy kernel.',
            retestQuestion:
              'Why is a permute/transpose right before a Linear layer free if the next op is `matmul`, yet expensive if the next op is an elementwise custom kernel expecting contiguous pointers?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'psv-final-1',
        kind: 'final_integrative',
        question:
          'You receive a 3D tensor `x` of shape `(2, 3, 4)` created by slicing and permuting—how do you tell solely from `(shape, strides)` whether `x.view(-1)` can succeed without copying?',
        expectedConcepts: ['contiguous', 'merge', 'size == 1', 'expected stride', 'right to left', 'no copy'],
        contradictionProbe:
          'What condition must hold between adjacent non-singleton dimensions `d` and `d+1` so their indices collapse into one constant stride?',
        devilsAdvocateFollowup:
          'Consider shape `(2, 3, 4)` with strides `(24, 8, 2)`—is `is_contiguous()` `True`, and can `view(-1)` STILL succeed with a single stride `2`?',
        directExplanation:
          'A tensor can be flattened into 1D with zero copy whenever `s[k] == s[k+1] * shape[k+1]` for all non-singleton dimensions (allowing a non-unit innermost stride `s[-1] = 2`, though PyTorch’s `.view(-1)` strictly requires `is_contiguous()` or mergeable dimensions). For `(2, 3, 4)` with `(24, 8, 2)`, `24 = 8*3` and `8 = 2*4`, so it represents a single constant-stride-2 sequence even though `is_contiguous()` is `False`!',
        retestQuestion:
          'Given shape `(2, 3, 4)` and strides `(4, 8, 1)`, which two dimensions are actually stored adjacent in flat memory?',
      },
      {
        id: 'psv-final-2',
        kind: 'final_integrative',
        question:
          'A quant builds a zero-copy rolling covariance pipeline using `as_strided((T - W + 1, W), (1, 1))`, then runs an in-place z-score normalization—what are BOTH the correctness bug and the performance pitfall?',
        expectedConcepts: ['aliasing', 'overwrite', 'overlap', 'non-contiguous', 'copy', 'read-only'],
        contradictionProbe:
          'What happens to overlapping elements when row 0 is modified in place, and what happens to memory usage if downstream ops call `.contiguous()`?',
        devilsAdvocateFollowup:
          'How would you get fast rolling variance/covariance without materializing the `T × W` matrix at all?',
        directExplanation:
          'Correctness bug: overlapping rows alias the same storage, so in-place normalization corrupts later windows. Performance pitfall: calling `.contiguous()` or matrix-multiplying a materialized `(T-W+1, W)` copy multiplies memory by `W×`! Use online/prefix-sum sliding window updates (`O(T)`) or fused read-only Triton/CUDA kernels.',
        retestQuestion:
          'Using Welford/sliding-window sums, how many bytes of working state do you need to maintain a rolling mean of window `W` over `T = 1,000,000` prices?',
      },
    ],
  },

  'pytorch-custom-autograd': {
    problemId: 'pytorch-custom-autograd',
    topicTitle: 'Custom Autograd Function for Numerically Stable RMSNorm',
    coreMentalModel:
      'Saving only `(x, weight, inv_rms)` (one scalar per row) lets RMSNorm’s exact VJP decompose into a scaled upstream gradient minus its radial projection onto `x`, eliminating LayerNorm’s mean-centering pass.',
    subskills: [
      {
        id: 'rmsnorm-forward-contract',
        name: 'RMSNorm Forward & Saved Context',
        shortGoal: 'Compute `inv_rms` safely with `eps` and save minimal tensors for backward.',
        diagnosticProbe: {
          id: 'pca-rf-diag',
          kind: 'diagnostic',
          question:
            'In `RMSNormFunction.forward`, why do we save only the 1D scalar `inv_rms` per row instead of also saving the full `(B, D)` normalized tensor `x_hat = x * inv_rms`?',
          expectedConcepts: ['memory', 'recompute', 'bandwidth', '1 scalar', 'b * d', 'cheap'],
          contradictionProbe:
            'Can you compare the bytes saved for `inv_rms` (`B` floats) versus `x_hat` (`B * D` floats) when `D = 4096`?',
          devilsAdvocateFollowup:
            'Why is recomputing `x_hat = x * inv_rms` during backward strictly cheaper on modern GPUs than reading saved `x_hat` back from HBM?',
          directExplanation:
            'Saving `x_hat` doubles activation memory and HBM traffic (`B * D` floats). Saving just `inv_rms` (`B` floats—4096× smaller!) lets backward recompute `x[b][j] * inv_rms[b]` in a single register multiply while reading `x` anyway.',
          retestQuestion:
            'What happens to `inv_rms` if an entire input row is all zeros (`[0, 0, 0, 0]`) and you accidentally set `eps = 0.0`?',
        },
        drills: [
          {
            id: 'pca-rf-d1',
            kind: 'explain_why',
            question:
              'Why do modern LLMs (LLaMA, Mistral, Qwen) prefer RMSNorm over LayerNorm at the systems level?',
            expectedConcepts: ['no mean', 'one reduction', 'variance', 'bandwidth', 'faster', 'shift'],
            contradictionProbe:
              'Can you count the per-row reductions required by LayerNorm (mean AND variance) versus RMSNorm (mean square only)?',
            devilsAdvocateFollowup:
              'Does removing mean-centering change the mathematical property that RMSNorm outputs are invariant to positive rescaling `x -> c * x` (for `c > 0`, `eps ≈ 0`)?',
            directExplanation:
              'RMSNorm drops mean subtraction and bias, cutting one reduction pass and one intermediate shift while preserving scale invariance (`RMSNorm(c·x) = RMSNorm(x)` for `c > 0` as `eps -> 0`).',
            retestQuestion:
              'Can you check whether `RMSNorm(-x)` equals `-RMSNorm(x)` (odd symmetry) when `eps > 0`?',
          },
          {
            id: 'pca-rf-d2',
            kind: 'find_flaw',
            question:
              'A developer computes `r = 1.0 / math.sqrt(mean(row^2)) + eps` (putting `+ eps` OUTSIDE the square root)—what fails when `row = [0, 0, 0, 0]`?',
            expectedConcepts: ['division by zero', 'inside sqrt', 'inf', 'zerodivisionerror', 'nan'],
            contradictionProbe:
              'Can you evaluate `1.0 / sqrt(0.0) + 1e-6` versus `1.0 / sqrt(0.0 + 1e-6)`?',
            devilsAdvocateFollowup:
              'Even when `row` is tiny but nonzero (`1e-20`), what happens to the derivative `∂r/∂x` when `eps` sits outside the square root?',
            directExplanation:
              'Putting `eps` outside the square root leaves `1.0 / 0.0` unguarded—crashing or returning `inf`/`NaN` on zero vectors, and letting gradients explode for tiny inputs. `eps` must sit inside `sqrt(ms + eps)` to bound both `r` and `∂r/∂x`.',
            retestQuestion:
              'With `eps = 1e-6`, what is the maximum possible value of `inv_rms` for ANY real vector `x`?',
          },
        ],
      },
      {
        id: 'analytical-vjp-derivation',
        name: 'Analytical VJP & Spherical Orthogonality',
        shortGoal: 'Derive the exact radial correction term in `grad_x` and verify `⟨grad_x, x⟩ = 0` for `eps = 0, w = 1`.',
        diagnosticProbe: {
          id: 'pca-av-diag',
          kind: 'diagnostic',
          question:
            'In `grad_x[i] = r * (g_scaled[i] - (r^2 / D) * x[i] * dot(g_scaled, x))`, where does that negative second term come from conceptually?',
          expectedConcepts: ['chain rule', 'r depends on x', 'radial', 'norm', 'derivative of r', 'projection'],
          contradictionProbe:
            'If `r` were treated as a constant independent of `x`, what would `∂(x_i * r * w_i) / ∂x_i` be?',
          devilsAdvocateFollowup:
            'Set `eps = 0` and `weight = [1, 1, ..., 1]`, then compute the dot product `⟨grad_x, x⟩`—what number do you get and what does it mean geometrically?',
          directExplanation:
            'The first term `r * g_scaled[i]` treats `r` as constant; the second term differentiates through `r(x) = (mean(x^2) + eps)^(-1/2)` via the chain rule. When `eps = 0, w = 1`, `⟨grad_x, x⟩ == 0` identically—because RMSNorm projects `x` onto the hypersphere of radius `√D`, so its gradient is orthogonal to the radius!',
          retestQuestion:
            'Why does adding a small `eps > 0` make `⟨grad_x, x⟩` slightly nonzero rather than identically `0`?',
        },
        drills: [
          {
            id: 'pca-av-d1',
            kind: 'find_flaw',
            question:
              'A programmer forgets to multiply by `weight` when computing `g_scaled = grad_output` inside `grad_x`—which exact case still passes their unit test?',
            expectedConcepts: ['weight = 1', 'ones', 'all ones', 'default init', 'hidden bug'],
            contradictionProbe:
              'At initialization, what values does a PyTorch `RMSNorm.weight` parameter normally hold?',
            devilsAdvocateFollowup:
              'When testing a custom autograd function with finite differences, why should you always pick random non-uniform `x`, `weight`, AND `grad_output`?',
            directExplanation:
              'RMSNorm initializes `weight` to all `1.0`s! Forgetting `g_row[j] * weight[j]` passes every default-initialized test and silently produces wrong gradients once training updates `weight`. Always gradcheck with non-trivial random weights and upstream gradients.',
            retestQuestion:
              'If you set `weight = [2, 2, 2, 2]`, by what factor does `grad_x` scale compared to `weight = [1, 1, 1, 1]`?',
          },
          {
            id: 'pca-av-d2',
            kind: 'predict',
            question:
              'In `coeff = (r * r) * dot / D`, why is the factor `r^2` (and NOT `r^3`)?',
            expectedConcepts: ['outer r', 'r^3', 'distributes', 'r * coeff', 'chain rule'],
            contradictionProbe:
              'Can you expand `r * (g_scaled[j] - coeff * row[j])` and look at the total power of `r` multiplying `dot * row[j] / D`?',
            devilsAdvocateFollowup:
              'Can you differentiate `r = (S / D + eps)^(-1/2)` with respect to `x_j` directly to confirm the exact exponent of `r`?',
            directExplanation:
              '`∂r/∂x_j = (-1/2)(ms + eps)^(-3/2) * (2 x_j / D) = -(r^3 / D) * x_j`. Factoring one `r` outside gives `r * (g_scaled[j] - (r^2 * dot / D) * x_j)`, so the `2` and `1/2` cancel and the total power on `r` IS `r^3`.',
            retestQuestion:
              'If someone drops the outer `r` factor by mistake, what happens to the magnitude of `grad_x` when `x` is scaled by `10×`?',
          },
        ],
      },
      {
        id: 'parameter-grad-and-contract',
        name: 'Parameter Gradients & Autograd Contract',
        shortGoal: 'Accumulate `grad_weight` across the batch and honor `autograd.Function`’s exact return arity.',
        diagnosticProbe: {
          id: 'pca-pg-diag',
          kind: 'diagnostic',
          question:
            'Why does `grad_weight` sum across the batch dimension `B`, whereas `grad_x` has shape `(B, D)` with no batch reduction?',
          expectedConcepts: ['broadcast', 'shared parameter', 'sum', 'chain rule', 'same shape'],
          contradictionProbe:
            'How many rows `b` in the batch reuse the exact same weight scalar `weight[j]` during forward?',
          devilsAdvocateFollowup:
            'What happens in `backward` if someone computes `grad_weight[j] = g_row[j] * row[j] * r` instead of `+=`?',
          directExplanation:
            '`weight` is broadcast and shared across every row `b` in the batch, so by the multivariate chain rule its gradient is the sum of adjoints from all rows. Using `=` instead of `+=` overwrites all prior rows and leaves only the last row’s gradient!',
          retestQuestion:
            'In `grad_weight[j] += g_row[j] * row[j] * r`, notice that `row[j] * r` is the exact normalized activation `x_hat[b][j]`—does `grad_weight` depend on `weight` itself?',
        },
        drills: [
          {
            id: 'pca-pg-d1',
            kind: 'explain_why',
            question:
              'Why must `RMSNormFunction.backward` return the 3-tuple `(grad_x, grad_weight, None)` even though `eps` is just a float hyperparameter?',
            expectedConcepts: ['arity', 'match forward', 'one per input', 'non-differentiable', 'runtimeerror'],
            contradictionProbe:
              'Can you count the input arguments of `forward(ctx, x, weight, eps)` (excluding `ctx`)?',
            devilsAdvocateFollowup:
              'What happens if you pass `eps` into `ctx.save_for_backward` in real PyTorch?',
            directExplanation:
              'PyTorch enforces a strict 1-to-1 contract: `backward` must return exactly one gradient (or `None` for non-differentiable/unused inputs) per non-`ctx` argument of `forward`. Returning only 2 values raises a `RuntimeError`, and non-tensor scalars belong on `ctx.eps = eps`, not `save_for_backward`.',
            retestQuestion:
              'If a custom `autograd.Function` has an optional boolean flag `causal=False` in `forward`, what must `backward` return in that slot?',
          },
          {
            id: 'pca-pg-d2',
            kind: 'apply',
            question:
              'In a real PyTorch GPU extension, why should `grad_weight` be initialized with `torch.zeros` and accumulated in `fp32` even when `x` and `weight` are `bf16`?',
            expectedConcepts: ['precision', 'reduction', 'batch', 'bf16', 'rounding', 'mantissa'],
            contradictionProbe:
              'If batch size × sequence length = `8192` tokens, how accurate is summing `8192` gradients in `bf16` (only 7 mantissa bits)?',
            devilsAdvocateFollowup:
              'Does casting `grad_weight` down to `bf16` at the end preserve the accuracy gained during accumulation?',
            directExplanation:
              'Summing thousands of row contributions in `bf16` stalls small updates completely due to 7-bit mantissa truncation. Accumulating `grad_weight` (and `dot = sum(g_scaled * x)`) in `fp32` preserves full gradient precision before converting back if required.',
            retestQuestion:
              'Why is it safe for `backward` to skip computing `grad_x` when `ctx.needs_input_grad[0]` is `False` (e.g., frozen input features)?',
          },
        ],
      },
      {
        id: 'verification-and-memory',
        name: 'Finite-Difference Verification & Precision',
        shortGoal: 'Validate analytical VJPs with central differences and handle step-size tradeoffs.',
        diagnosticProbe: {
          id: 'pca-vm-diag',
          kind: 'diagnostic',
          question:
            'Why do gradient checkers use central differences `(f(x + h) - f(x - h)) / (2h)` instead of forward differences `(f(x + h) - f(x)) / h`?',
          expectedConcepts: ['o(h^2)', 'o(h)', 'cancel', 'taylor', 'second order', 'more accurate'],
          contradictionProbe:
            'Expand `f(x + h)` and `f(x - h)` in a Taylor series around `x` and subtract them—which error term cancels identically?',
          devilsAdvocateFollowup:
            'What goes wrong if you shrink `h` too far—say `h = 1e-14` in `fp64` or `h = 1e-6` in `fp32`?',
          directExplanation:
            'Subtracting `f(x + h) - f(x - h)` cancels the `O(h^2)` curvature term, leaving `O(h^2)` truncation error instead of `O(h)`. However, making `h` too tiny triggers catastrophic cancellation in `f(x + h) - f(x - h)` as both values become indistinguishable in floating point.',
          retestQuestion:
            'What is the classic optimal step size order of magnitude for central differences in `fp64` (`eps ≈ 2e-16`) vs `fp32` (`eps ≈ 1e-7`)?',
        },
        drills: [
          {
            id: 'pca-vm-d1',
            kind: 'explain_why',
            question:
              'Why does a scalar loss `L = sum(y * g)` let you verify a full `(B, D)` vector-to-vector Jacobian against finite differences in one `backward` call?',
            expectedConcepts: ['vjp', 'directional', 'random g', 'dot product', 'inner product'],
            contradictionProbe:
              'What is the gradient of `L(x) = ⟨f(x), g⟩` with respect to `x` by the chain rule?',
            devilsAdvocateFollowup:
              'If you pick `g = [1, 1, ..., 1]` instead of random `g`, could two opposite errors in `grad_x` accidentally cancel out?',
            directExplanation:
              'By definition of the VJP, `∇_x ⟨f(x), g⟩ = J_f(x)^T g`, which is the exact output of `backward(ctx, g)`. Using a random `g` tests arbitrary linear combinations of every output row so sign/cancellation bugs cannot hide.',
            retestQuestion:
              'Why does `torch.autograd.gradcheck` strictly recommend casting inputs to `torch.float64` before checking?',
          },
          {
            id: 'pca-vm-d2',
            kind: 'predict',
            question:
              'If a model has 32 stacked RMSNorm layers and you forget to detach `inv_rms` (or hold an output tensor on `ctx` in real PyTorch), what happens to GPU memory over 100 steps?',
            expectedConcepts: ['leak', 'oom', 'graph retention', 'reference cycle', 'memory'],
            contradictionProbe:
              'In PyTorch, what stays alive in VRAM if `ctx.x = x` stores a tensor directly without `save_for_backward`?',
            devilsAdvocateFollowup:
              'Why does `ctx.save_for_backward` also catch subtle in-place modification bugs that plain `ctx.x = x` misses?',
            directExplanation:
              '`ctx.save_for_backward` prevents reference cycles, lets PyTorch track version counters for illegal in-place mutations, and integrates with activation checkpointing/offloading. Plain attributes like `ctx.out = out` can leak the entire autograd graph and trigger OOM.',
            retestQuestion:
              'If a tensor is saved via `ctx.save_for_backward` and mutated in place before `backward()`, what error does PyTorch raise?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'pca-final-1',
        kind: 'final_integrative',
        question:
          'You fuse RMSNorm into a Triton/CUDA kernel for LLM training—what minimal `ctx` state must be saved in forward, what are the exact equations for `grad_x` and `grad_weight`, and what breaks when `weight` is frozen (`requires_grad=False`) or `eps=0` on a zero row?',
        expectedConcepts: ['inv_rms', 'x', 'weight', 'dot', 'r^2', 'needs_input_grad', 'eps'],
        contradictionProbe:
          'Between `x`, `weight`, `inv_rms`, and `y`, which tensor is strictly redundant to store?',
        devilsAdvocateFollowup:
          'Check: if `row = [0, 0, 0, 0]` and `eps = 1e-6`, what exact values do `grad_x` and `grad_weight` produce?',
        directExplanation:
          'Save `(x, weight, inv_rms)` (recompute `x * inv_rms` in backward to save VRAM). Compute `g_scaled = g * weight`, `grad_x = r * (g_scaled - (r^2/D)*dot(g_scaled, x)*x)`, `grad_weight = sum_b g * x * r`, return `None` for `eps` (and skip `grad_weight` if `!ctx.needs_input_grad[1]`). At `row = 0, eps = 1e-6`, `r = 1000`, `grad_weight = 0`, and `grad_x = 1000 * g * weight`—finite; at `eps = 0`, division by zero produces `inf/NaN`.',
        retestQuestion:
          'If `row` is scaled by `10×` (with `eps ≈ 0`), verify how `grad_x` and `grad_weight` each scale?',
      },
      {
        id: 'pca-final-2',
        kind: 'final_integrative',
        question:
          'Compare your custom `RMSNormFunction.backward` with a residual-add fused `x = x + residual; y = RMSNorm(x)`: why can saving only `x_post_add` and `inv_rms` break if you forget to route `grad_x` to BOTH the residual path and the main branch?',
        expectedConcepts: ['fan-out', 'add', 'both branches', 'grad_residual', 'accumulate', 'chain rule'],
        contradictionProbe:
          'In the computational graph `s = x + residual; y = RMSNorm(s)`, what is `∂L/∂x` and `∂L/∂residual` in terms of `∂L/∂s`?',
        devilsAdvocateFollowup:
          'What happens to the gradient magnitude of the skip connection if you accidentally drop one of the two branches?',
        directExplanation:
          'Addition has local adjoint `1` to both inputs, so `grad_s` flows identically to BOTH `grad_x` and `grad_residual` (and downstream merges `+=`). Only `s` (not both `x` and `residual`) needs saving for RMSNorm backward, saving a full activation tensor per transformer block.',
        retestQuestion:
          'When `L = RMSNorm(x + residual)` also adds a loss directly on `s = x + residual`, what upstream gradient enters the fused residual-add backward?',
      },
    ],
  },

  'pytorch-cpp-cuda-ext': {
    problemId: 'pytorch-cpp-cuda-ext',
    topicTitle: 'PyTorch C++/ATen Dispatcher & Tensor Accessors',
    coreMentalModel:
      'Production Python->CUDA extensions guard device/contiguity/shape with `TORCH_CHECK`, dispatch dtypes via `AT_DISPATCH_*`, launch on `getCurrentCUDAStream()`, and expose pointers cleanly via `pybind11`.',
    subskills: [
      {
        id: 'aten-safety-guards',
        name: 'ATen TORCH_CHECK Safety Guards',
        shortGoal: 'Validate device, contiguity, and shapes before touching raw `.data_ptr<scalar_t>()`.',
        diagnosticProbe: {
          id: 'pce-as-diag',
          kind: 'diagnostic',
          question:
            'Why must `silu_mul_cuda` check `is_cuda()`, `is_contiguous()`, and `a.sizes() == b.sizes()` with `TORCH_CHECK` before extracting `data_ptr<scalar_t>()`?',
          expectedConcepts: ['segfault', 'illegal memory', 'host pointer', 'stride', 'mismatch', 'silent bug'],
          contradictionProbe:
            'What happens when a CUDA kernel dereferences a CPU RAM pointer returned by `a.data_ptr<scalar_t>()`?',
          devilsAdvocateFollowup:
            'Even if both tensors live on GPU with matching shapes, what silent error happens if `b` is a transposed view (`!b.is_contiguous()`)?',
          directExplanation:
            'A CPU pointer faults immediately on GPU; mismatched shapes read/write out of bounds; non-contiguous tensors have strides ignored by linear `data_ptr[idx]`, silently computing garbage. `TORCH_CHECK` turns all three into clear Python `RuntimeError`s.',
          retestQuestion:
            'What extra `TORCH_CHECK` should you add if someone passes `a` on `cuda:0` and `b` on `cuda:1` (multi-GPU)?',
        },
        drills: [
          {
            id: 'pce-as-d1',
            kind: 'find_flaw',
            question:
              'A developer checks `TORCH_CHECK(a.numel() == b.numel())` instead of `a.sizes() == b.sizes()`—on what pair of tensors does that silently produce wrong output?',
            expectedConcepts: ['broadcast', 'different shape', 'reshape', '(2, 6)', '(3, 4)', 'transposed'],
            contradictionProbe:
              'Suppose `a` has shape `(2, 6)` and `b` has shape `(3, 4)`—do they share `numel() == 12`?',
            devilsAdvocateFollowup:
              'Also check: what if `a` is `float32` and `b` is `float16` while both pass `sizes()` and `is_cuda()`?',
            directExplanation:
              'Checking only `numel()` permits mismatched shapes like `(2, 6)` vs `(3, 4)` that should raise or broadcast. Always check `a.sizes() == b.sizes()` AND `a.scalar_type() == b.scalar_type()` (plus same CUDA device index!).',
            retestQuestion:
              'What happens in `AT_DISPATCH_FLOATING_TYPES_AND_HALF(a.scalar_type(), ...)` if `b` is `fp16` while `a` is `fp32`?',
          },
          {
            id: 'pce-as-d2',
            kind: 'explain_why',
            question:
              'Why is `c10::cuda::CUDAGuard device_guard(a.device())` recommended in multi-GPU extensions even after `TORCH_CHECK(a.device() == b.device())`?',
            expectedConcepts: ['current device', 'multi-gpu', 'cuda:1', 'stream', 'allocation'],
            contradictionProbe:
              'If the current active CUDA device is `cuda:0` and the caller passes tensors living on `cuda:1`, which device does a kernel launch run on without a `CUDAGuard`?',
            devilsAdvocateFollowup:
              'What happens automatically when `device_guard` goes out of scope at the end of `silu_mul_cuda`?',
            directExplanation:
              '`CUDAGuard` switches the thread’s active CUDA device to `a.device()` so `empty_like`, stream lookup, and kernel launch all execute on `cuda:1`—and restores the prior device via RAII on return.',
            retestQuestion:
              'Why is `C10_CUDA_KERNEL_LAUNCH_CHECK()` after launching helpful for debugging silent launch failures?',
          },
        ],
      },
      {
        id: 'type-dispatch-and-fp32-compute',
        name: 'AT_DISPATCH & Mixed-Precision Compute',
        shortGoal: 'Instantiate templated kernels cleanly across dtypes and promote `fp16`/`bf16` math to `fp32`.',
        diagnosticProbe: {
          id: 'pce-td-diag',
          kind: 'diagnostic',
          question:
            'What does `AT_DISPATCH_FLOATING_TYPES_AND_HALF(a.scalar_type(), ...)` actually generate at compile time?',
          expectedConcepts: ['switch', 'template', 'float', 'double', 'half', 'scalar_t', 'specialization'],
          contradictionProbe:
            'In C++, `a.scalar_type()` is only known at runtime—how can the templated kernel `silu_mul_kernel<scalar_t>` be called with the right type?',
          devilsAdvocateFollowup:
            'If a caller passes a `torch.bfloat16` tensor to `AT_DISPATCH_FLOATING_TYPES_AND_HALF`, what happens?',
          directExplanation:
            'The macro expands to a `switch` statement over runtime `ScalarType` enums (`Float`, `Double`, `Half`), instantiating the lambda and `silu_mul_kernel<scalar_t>` for each type. For `bfloat16`, you need `AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, ...)`.',
          retestQuestion:
            'Why does adding more dtypes to `AT_DISPATCH_*` noticeably slow down `nvcc` compilation time?',
        },
        drills: [
          {
            id: 'pce-td-d1',
            kind: 'explain_why',
            question:
              'Inside `silu_mul_kernel`, why do we cast `a[idx]` and `b[idx]` to `float` before computing `1.0f / (1.0f + expf(-x))`?',
            expectedConcepts: ['precision', 'compile', 'half', 'expf', 'overflow', 'cast back'],
            contradictionProbe:
              'Does `expf(-x)` accept `at::Half` or `at::BFloat16` directly—and what happens to `expf(-x)` accuracy in `fp16`?',
            devilsAdvocateFollowup:
              'When `scalar_t` is `double` (fp64), what subtle precision loss does casting to `float` cause?',
            directExplanation:
              'Promoting `fp16`/`bf16` to `float` gives accurate `expf` and avoids overflow/missing `Half` overloads. Note that for `double` inputs, casting to `float` truncates to 24-bit mantissa—so `fp64`-exact kernels use `double` (or `opmath_type`) instead.',
            retestQuestion:
              'Why is casting `a[idx]` to `float` for compute cheap relative to reading `a[idx]` and `b[idx]` from HBM?',
          },
          {
            id: 'pce-td-d2',
            kind: 'predict',
            question:
              'Why do we check `if (n == 0) return out;` right after `auto out = torch::empty_like(a);`?',
            expectedConcepts: ['zero blocks', 'invalid configuration', 'empty', 'launch error'],
            contradictionProbe:
              'Can you compute `blocks = (0 + 255) / 256` and pass it into `<<<0, 256, 0, stream>>>`?',
            devilsAdvocateFollowup:
              'If `a` is an empty tensor of shape `(0, 1024)`, does `torch::empty_like(a)` still preserve the exact shape, dtype, and device?',
            directExplanation:
              '`blocks` evaluates to `0`, and CUDA rejects a zero-block launch with `cudaErrorInvalidConfiguration`. Returning `out` early preserves the exact empty shape, dtype, and device cleanly.',
            retestQuestion:
              'What happens if `n` is `3,000,000,000` (fits in `int64_t`) and you write `int blocks = (n + threads - 1) / threads;` with `threads = 256`?',
          },
        ],
      },
      {
        id: 'stream-and-cuda-graph-safety',
        name: 'Stream Discipline & 64-Bit Indexing',
        shortGoal: 'Respect PyTorch streams and CUDA Graphs using `getCurrentCUDAStream()` and `int64_t` offsets.',
        diagnosticProbe: {
          id: 'pce-sc-diag',
          kind: 'diagnostic',
          question:
            'What breaks silently or loudly if you launch your kernel on default stream `0` instead of `at::cuda::getCurrentCUDAStream()`?',
          expectedConcepts: ['race', 'cuda graph', 'async', 'synchroniz', 'capture', 'wrong stream'],
          contradictionProbe:
            'Suppose the caller runs `with torch.cuda.stream(s): y = ext.silu_mul_cuda(a, b)` where `a` was produced asynchronously on stream `s`?',
          devilsAdvocateFollowup:
            'Does launching on stream `0` also fail during `torch.cuda.CUDAGraph` capture?',
          directExplanation:
            'Default stream `0` breaks stream isolation: it either introduces race conditions with non-legacy streams or inserts unwanted global stalls, AND CUDA Graph capture forbids legacy default-stream launches. Always pass `at::cuda::getCurrentCUDAStream()`.',
          retestQuestion:
            'Which header provides `at::cuda::getCurrentCUDAStream()` in PyTorch C++ extensions?',
        },
        drills: [
          {
            id: 'pce-sc-d1',
            kind: 'explain_why',
            question:
              'Why is `int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;` preferred over `int idx` in general PyTorch extensions?',
            expectedConcepts: ['overflow', '2 billion', 'numel', 'int64_t', 'large tensor'],
            contradictionProbe:
              'How many `fp16` elements fit inside a single 8 GB tensor on an 80 GB H100 GPU?',
            devilsAdvocateFollowup:
              'What happens to `a[idx]` if `a` is a 4-billion-element fp16 tensor (8 GB) and `idx` is 32-bit signed `int`?',
            directExplanation:
              'An 8 GB `fp16` tensor has 4 billion elements—nearly 2× larger than 32-bit `INT_MAX` (`2.14B`)! Signed 32-bit `idx` overflows negative and crashes. Promoting `blockIdx.x` to `int64_t` prevents overflow cleanly.',
            retestQuestion:
              'Does `int64_t` address math slightly increase register usage—and how do production kernels avoid that when `n < INT_MAX`?',
          },
          {
            id: 'pce-sc-d2',
            kind: 'predict',
            question:
              'Why do we write `<<<blocks, threads, 0, stream>>>` with `0` for dynamic shared memory bytes in `silu_mul_kernel`?',
            expectedConcepts: ['no dynamic smem', 'shared memory', 'zero', 'elementwise'],
            contradictionProbe:
              'Does an elementwise SwiGLU kernel share any data across threads inside a block?',
            devilsAdvocateFollowup:
              'When would the 3rd launch parameter need to be nonzero?',
            directExplanation:
              'Elementwise kernels need zero shared memory (`0` bytes). A nonzero third argument is only required when the kernel declares `extern __shared__` arrays sized dynamically at launch time.',
            retestQuestion:
              'If `silu_mul_kernel` runs inside a PyTorch `torch.compile` graph, what extra dispatcher registration step (beyond `pybind11`) lets `compile` trace it without graph breaks?',
          },
        ],
      },
      {
        id: 'swiglu-fusion-and-pybind',
        name: 'SwiGLU Fusion, pybind11 & Zero-Copy Blobs',
        shortGoal: 'Quantify SwiGLU fusion savings and bind C++ safely to Python (plus `from_blob` lifetime rules).',
        diagnosticProbe: {
          id: 'pce-sf-diag',
          kind: 'diagnostic',
          question:
            'How many HBM tensor passes does fusing `silu(a) * b` eliminate compared to eager PyTorch `F.silu(a) * b`?',
          expectedConcepts: ['intermediate', 'hbm', 'round-trip', 'write', 'read', 'fusion', '2'],
          contradictionProbe:
            'Can you trace every HBM read/write in eager `(a * sigmoid(a)) * b` versus a single fused kernel reading `a, b` and writing `out`?',
          devilsAdvocateFollowup:
            'Why does that single fusion matter so much inside Llama/Qwen MLP blocks?',
          directExplanation:
            'Eager `F.silu(a) * b` reads `a`, writes `tmp = silu(a)`, then reads `tmp` and `b` and writes `out` (5 tensor trips, or more if sigmoid is unfused). The fused kernel reads `a, b` and writes `out` once (3 tensor trips)—cutting memory traffic by ~40–60% on a bandwidth-bound op.',
          retestQuestion:
            'In `silu_mul_cuda`, how does `torch::empty_like(a)` avoid wasting time zero-initializing `out`?',
        },
        drills: [
          {
            id: 'pce-sf-d1',
            kind: 'find_flaw',
            question:
              'A developer exposes a C++ ring buffer snapshot to Python via `torch::from_blob(local_vec.data(), {N})` inside a function returning the tensor—what catastrophic bug happens once the function returns?',
            expectedConcepts: ['dangling pointer', 'use-after-free', 'lifetime', 'no ownership', 'copy', 'free'],
            contradictionProbe:
              'Does `torch::from_blob` copy the underlying buffer or take ownership of `local_vec`’s memory?',
            devilsAdvocateFollowup:
              'How can you safely pass ownership of a custom buffer to `torch::from_blob` without copying?',
            directExplanation:
              '`torch::from_blob` does NOT copy or own memory! Once `local_vec` goes out of scope, the tensor holds a dangling pointer (use-after-free). Either pass a custom deleter callback to keep backing storage alive, or call `.clone()` before returning.',
            retestQuestion:
              'What happens if you pass `torch::from_blob` a `const float*` pointer and Python executes `t.add_(1.0)` in-place?',
          },
          {
            id: 'pce-sf-d2',
            kind: 'explain_why',
            question:
              'Why is `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)` used with the macro `TORCH_EXTENSION_NAME` instead of hardcoding a module string?',
            expectedConcepts: ['macro', 'match', 'load_inline', 'setup.py', 'import', 'name'],
            contradictionProbe:
              'What happens in Python when `load_inline(name="my_ext", ...)` builds a `.so` whose `PYBIND11_MODULE` name does not match `"my_ext"`?',
            devilsAdvocateFollowup:
              'Does `silu_mul_cuda` automatically support PyTorch autograd `.backward()` just because you bound it with `pybind11`?',
            directExplanation:
              '`TORCH_EXTENSION_NAME` is injected by PyTorch’s build system so the exported `PyInit_<name>` symbol matches the compiled `.so` filename. And raw `pybind11` bindings do NOT wire up autograd—you must wrap forward/backward in `torch.autograd.Function` or `TORCH_LIBRARY` dispatch.',
            retestQuestion:
              'How would you bind `silu_mul_cuda` to `torch.ops.my_ext.silu_mul` so `torch.compile` and autograd dispatch integrate cleanly?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'pce-final-1',
        kind: 'final_integrative',
        question:
          'You ship `silu_mul_cuda` in production and get three bug reports: (1) garbage output on `b.transpose(0, 1)`, (2) crashes during `torch.cuda.CUDAGraph` capture, and (3) `RuntimeError` on `bfloat16`—what is the exact one-line fix for each?',
        expectedConcepts: ['is_contiguous', 'getcurrentcudastream', 'bfloat16', 'at_dispatch', 'torch_check'],
        contradictionProbe:
          'Can you match each bug report strictly to (a) tensor layout check, (b) stream handle, and (c) dispatch macro?',
        devilsAdvocateFollowup:
          'After fixing (3), why must `silu_mul_kernel` still convert `scalar_t` to `float` internally for `bfloat16`?',
        directExplanation:
          '(1) Add `TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), ...)` (or call `.contiguous()` / pass strides); (2) pass `at::cuda::getCurrentCUDAStream()` instead of default stream `0`; (3) switch to `AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, ...)` and compute `expf` in `float`.',
        retestQuestion:
          'If someone tests `silu_mul_cuda` with a 0-element tensor `torch.empty((0, 128), device="cuda")`, which extra line keeps it crash-free?',
      },
      {
        id: 'pce-final-2',
        kind: 'final_integrative',
        question:
          'Can you derive the exact analytical SwiGLU backward pass (`da`, `db`) for `y = silu(a) * b = a * σ(a) * b` so you can make `silu_mul_cuda` training-ready in one fused backward kernel?',
        expectedConcepts: ['sig', '1 - sig', 'silu(a)', 'grad_out * b', 'grad_out * silu(a)', 'product rule'],
        contradictionProbe:
          'How does it work if you first differentiate `silu(a) = a * σ(a)` using the product rule and `σ\'(a) = σ(a)(1 - σ(a))`?',
        devilsAdvocateFollowup:
          'In the backward kernel, which tensors must be saved from forward—do you need to save `y` as well as `(a, b)`?',
        directExplanation:
          '`db = grad_out * silu(a) = grad_out * a * σ(a)` and `da = grad_out * b * σ(a) * (1 + a * (1 - σ(a)))`. Save only `(a, b)` (NOT `y` or `σ(a)`), recomputing `σ(a)` in registers inside a single fused backward kernel.',
        retestQuestion:
          'Can you check the asymptotic limit of `silu\'(a)` as `a -> +∞` and as `a -> -∞`?',
      },
    ],
  },

  // ===========================================================================
  // TRACK 4: MATH & NUMERICAL FOUNDATIONS
  // ===========================================================================
  'math-logsumexp': {
    problemId: 'math-logsumexp',
    topicTitle: 'Numerical Stability, LogSumExp Trick & Overflow Immunity',
    coreMentalModel:
      'Subtracting `m = max(x)` shifts every exponent into `(-∞, 0]`, simultaneously eliminating both `exp` overflow (`> 1`) and total underflow (at least one term equals exactly `1.0`).',
    subskills: [
      {
        id: 'floating-point-failure-modes',
        name: 'Overflow & Underflow Failure Modes',
        shortGoal: 'Predict exact IEEE-754 thresholds where naive `exp` overflows to `inf` or underflows to `0/0`.',
        diagnosticProbe: {
          id: 'mlse-fp-diag',
          kind: 'diagnostic',
          question:
            'In Python (IEEE-754 fp64) and CUDA (`float` fp32), roughly what logit magnitude triggers `exp(x) -> +inf`, and what happens in naive softmax when ALL logits are `-1000`?',
          expectedConcepts: ['709', '88', 'overflow', 'underflow', '0/0', 'nan', 'inf'],
          contradictionProbe:
            'Recall the max values of fp32 (`~3.4e38`) and fp64 (`~1.8e308`)—what are `ln(3.4e38)` and `ln(1.8e308)`?',
          devilsAdvocateFollowup:
            'If `exp(-1000)` silently underflows to `0.0` without throwing an exception, what exact error does `0.0 / 0.0` produce in softmax?',
          directExplanation:
            '`exp(x)` overflows past `~88.7` in fp32 and `~709.7` in fp64, producing `inf` (`inf/inf = NaN`). At `-1000`, every `exp(x_i)` underflows to `0.0`, producing `0.0 / 0.0 = NaN` (or `ZeroDivisionError` in Python)!',
          retestQuestion:
            'In `fp16` (max `65504`), roughly what logit value already overflows `exp(x)`?',
        },
        drills: [
          {
            id: 'mlse-fp-d1',
            kind: 'predict',
            question:
              'Can you evaluate naive `log(sum(exp(x)))` on `xs = [1000, 1001, 1002]` vs `xs = [-1000, -1001, -1002]` in Python `math`?',
            expectedConcepts: ['overflowerror', 'valueerror', 'math domain', 'log(0)', '-inf'],
            contradictionProbe:
              'What exception does `math.exp(1000)` raise, versus what exception does `math.log(0.0)` raise in Python?',
            devilsAdvocateFollowup:
              'Why is shifting to `xs = [-1000, -1001, -1002]` trickier to catch in NumPy/PyTorch than in pure Python?',
            directExplanation:
              'On `[1000, 1001, 1002]`, Python raises `OverflowError` inside `math.exp`. On `[-1000, -1001, -1002]`, `math.exp` silently returns `0.0`, and `math.log(0.0)` raises `ValueError: math domain error` (while NumPy/PyTorch silently emit `-inf` or `NaN`!).',
            retestQuestion:
              'If a single element in `xs` is `50.0` and another is `1000.0`, why does naive `exp(50) / exp(1000)` still produce `0.0` or `NaN`?',
          },
          {
            id: 'mlse-fp-d2',
            kind: 'explain_why',
            question:
              'Why does shifting logits by `-m` NOT change the mathematical value of `softmax(x)` at all?',
            expectedConcepts: ['factor out', 'cancel', 'exp(-m)', 'translation invariance', 'constant'],
            contradictionProbe:
              'Can you multiply numerator and denominator of `exp(x_i) / sum(exp(x_j))` by `exp(-m)` and apply `exp(a) * exp(b) = exp(a + b)`?',
            devilsAdvocateFollowup:
              'Does `LSE(x)` stay unchanged by shifting `x -> x - m`, or does it shift by `-m` (requiring `+ m` at the end)?',
            directExplanation:
              '`exp(-m)` factors out of both numerator and denominator and cancels identically, so `softmax(x - m) == softmax(x)` (translation invariance). `LSE(x)` shifts by `-m` (`LSE(x - m) = LSE(x) - m`), so we add `m` back after taking `log`.',
            retestQuestion:
              'Can you show in one line why adding `m` to logits leaves cross-entropy loss invariant?',
          },
        ],
      },
      {
        id: 'shift-invariance-proof',
        name: 'Why m = max(x) Is Uniquely Optimal',
        shortGoal: 'Prove that choosing `m = max(x)` simultaneously prevents overflow and total underflow.',
        diagnosticProbe: {
          id: 'mlse-si-diag',
          kind: 'diagnostic',
          question:
            'If `LSE(x) = m + log(sum(exp(x_i - m)))` holds algebraically for ANY constant `m`, why do we specifically pick `m = max(x)` instead of `m = mean(x)`?',
          expectedConcepts: ['<= 0', 'no overflow', 'at least one 1', 'outlier', 'underflow', 'sum >= 1'],
          contradictionProbe:
            'Construct a 10-element vector where `mean(x) = 0` yet `exp(x_i - mean(x))` still overflows `fp64`?',
          devilsAdvocateFollowup:
            'What happens with `m = min(x)` instead of `m = max(x)`?',
          directExplanation:
            'With `mean(x)`, a single outlier (e.g. `[1000, -100, ...]`) still overflows `exp(x_i - mean(x))`. With `min(x)`, the largest term still overflows. ONLY `m = max(x)` guarantees BOTH `exp(x_i - m) <= 1` (zero overflow) AND `max_i exp(x_i - m) == 1` so `sum ∈ [1, n]` (zero total underflow).',
          retestQuestion:
            'For `n = 100` finite logits shifted by `m = max(x)`, what exact closed interval contains `sum(exp(x_i - m))`?',
        },
        drills: [
          {
            id: 'mlse-si-d1',
            kind: 'find_flaw',
            question:
              'In `LSE([0, -100])`, `sum(exp(x - m))` is `1 + exp(-100)`—in `fp64`, what does `math.log(1.0 + math.exp(-100.0))` return and why is `math.log1p` sometimes better?',
            expectedConcepts: ['0.0', 'ulp', 'catastrophic', '1 + small', 'log1p', 'precision'],
            contradictionProbe:
              'In fp64 (53 bits of significand, `eps ≈ 2.2e-16`), what does `1.0 + 1e-20` round to?',
            devilsAdvocateFollowup:
              'In a 2-element `logaddexp(a, b)`, how does `max(a, b) + log1p(exp(-|a - b|))` preserve accuracy even when `|a - b| = 40`?',
            directExplanation:
              'Adding a tiny `exp(-100)` to `1.0` loses all its precision bits in `1.0 + small`. Using `log1p(sum_of_other_exps)` preserves tiny perturbations accurately down to subnormal scale (important in `logaddexp` and log-space HMMs).',
            retestQuestion:
              'What does `1.0 + math.exp(-40)` lose in `math.log` vs `math.log1p(math.exp(-40))`?',
          },
          {
            id: 'mlse-si-d2',
            kind: 'predict',
            question:
              'What happens to `logsumexp([10000.0, 10000.0])` mathematically and numerically?',
            expectedConcepts: ['10000 + log(2)', '10000.693', 'exact', 'no overflow'],
            contradictionProbe:
              'Can you compute `m = 10000.0`, then `exp(0) + exp(0) = 2`, then `10000.0 + log(2)`?',
            devilsAdvocateFollowup:
              'As you replicate `10000.0` one million times, what happens to `logsumexp`?',
            directExplanation:
              '`logsumexp([10000, 10000]) == 10000 + ln(2) ≈ 10000.6931`. Replicating `10000` `n` times cleanly gives `10000 + ln(n)` with zero overflow.',
            retestQuestion:
              'Wait—what about `logsumexp([1e10, 1e10])` in `fp32`: why can `1e10f + log(2)` still silently equal `1e10f`?',
          },
        ],
      },
      {
        id: 'boundary-and-inf-cases',
        name: 'Empty & Infinite Edge Cases',
        shortGoal: 'Handle `[]`, all-`-inf`, and `+inf` inputs cleanly without producing spurious `NaN`s.',
        diagnosticProbe: {
          id: 'mlse-bi-diag',
          kind: 'diagnostic',
          question:
            'Why must `logsumexp([])` return `-math.inf` and why must `if math.isinf(m): return m` run before `x - m`?',
          expectedConcepts: ['identity', 'exp(-inf) = 0', 'log(0)', 'nan', '-inf - (-inf)', '+inf'],
          contradictionProbe:
            'For an empty input where `sum([]) = 0`, what is `log(0)`—and what do `(-inf) - (-inf)` and `(+inf) - (+inf)` evaluate to?',
          devilsAdvocateFollowup:
            'Wait—if `xs = [+math.inf, math.nan]`, how does Python’s `max` argument order affect `if math.isinf(m): return m`?',
          directExplanation:
            'For `[]`, `log(sum([])) = log(0) = -inf` (the identity element of log-addition). When `m` is `-inf` or `+inf`, subtracting `x - m` produces `NaN` (`inf - inf`), so returning `m` early yields exact `-inf` (for all `-inf`) or `+inf` (when any `+inf` is present).',
          retestQuestion:
            'What does `stable_softmax([-math.inf, 1.0, 2.0])` return versus `stable_softmax([-math.inf, -math.inf])`?',
        },
        drills: [
          {
            id: 'mlse-bi-d1',
            kind: 'find_flaw',
            question:
              'A user writes `logsumexp([+math.inf, 1.0])` without `if math.isinf(m): return m`—what happens if you trace every line to show why it returns `NaN` instead of `+inf`?',
            expectedConcepts: ['inf - inf', 'nan', 'exp(nan)', 'propagat'],
            contradictionProbe:
              'When `m = +math.inf` and `x = +math.inf`, what does `x - m` evaluate to?',
            devilsAdvocateFollowup:
              'In `stable_softmax([+math.inf, 1.0])`, what mathematically makes sense vs what IEEE-754 returns?',
            directExplanation:
              'Without the `isinf(m)` guard, `(+inf) - (+inf)` produces `NaN`, which contaminates `sum` and `m + log(sum)` into `NaN`. Mathematically, `LSE([+inf, 1]) == +inf` exactly.',
            retestQuestion:
              'Does `max([float("nan"), 1.0])` return `nan` or `1.0` in Python—and why is the order of arguments surprising?',
          },
          {
            id: 'mlse-bi-d2',
            kind: 'predict',
            question:
              'For `xs = [1.0, 2.0, -math.inf]`, verify what `logsumexp(xs)` outputs even with the `isinf(m)` guard?',
            expectedConcepts: ['m = 2.0', 'exp(-inf) = 0', 'exact', 'ignores -inf'],
            contradictionProbe:
              'What is `m = max([1.0, 2.0, -math.inf])`, and what is `math.exp(-math.inf - 2.0)`?',
            devilsAdvocateFollowup:
              'If `-inf` represents a zero-probability impossible event in log-space, why is it great that `LSE` ignores it cleanly?',
            directExplanation:
              '`m = 2.0` is finite, so `math.exp(-inf - 2.0) = math.exp(-inf) = 0.0`, leaving `LSE = 2.0 + log(exp(-1) + 1) = LSE([1.0, 2.0])` identically.',
            retestQuestion:
              'What value represents probability `0` in log-space and probability `1` in log-space?',
          },
        ],
      },
      {
        id: 'bounds-and-log-softmax',
        name: 'Smooth-Max Bounds & Log-Softmax Fusion',
        shortGoal: 'Prove `max(x) <= LSE(x) <= max(x) + log(n)` and avoid `log(exp(...))` loss in cross-entropy.',
        diagnosticProbe: {
          id: 'mlse-bs-diag',
          kind: 'diagnostic',
          question:
            'Can you prove the tight two-sided bound `max(x) <= LSE(x) <= max(x) + log(n)` for any vector `x` of length `n`?',
          expectedConcepts: ['1 <= sum <= n', 'exp <= 1', 'log(1) = 0', 'log(n)', 'smooth max'],
          contradictionProbe:
            'Inside `m + log(sum(exp(x_i - m)))`, what are the minimum and maximum possible values of `sum(exp(x_i - m))`?',
          devilsAdvocateFollowup:
            'If you introduce temperature `τ > 0` as `τ * LSE(x / τ)`, what do both bounds converge to as `τ -> 0+`?',
          directExplanation:
            'Every term `exp(x_i - m)` lies in `(0, 1]` and at least one equals `1`, so `1 <= sum <= n`. Taking `log` gives `0 <= log(sum) <= log(n)`, proving `max(x) <= LSE(x) <= max(x) + log(n)`. With temperature `τ`, `τ * log(n) -> 0`, converging tightly to the hard max.',
          retestQuestion:
            'When does `LSE(x)` achieve the exact upper bound `max(x) + log(n)`?',
        },
        drills: [
          {
            id: 'mlse-bs-d1',
            kind: 'explain_why',
            question:
              'Why does PyTorch’s `F.cross_entropy` fuse `log_softmax(x)_i = x_i - LSE(x)` instead of calling `torch.log(F.softmax(x))`?',
            expectedConcepts: ['underflow', 'log(0)', 'cancellation', '-inf', 'gradient', 'precision'],
            contradictionProbe:
              'If `x = [0.0, -1000.0]`, what does `F.softmax(x)[1]` round to—and then what happens when you take `log(...)` of it?',
            devilsAdvocateFollowup:
              'How accurate is `x_1 - LSE(x)` for the exact same input `[0.0, -1000.0]`?',
            directExplanation:
              'Computing `softmax` first underflows small probabilities to `0.0`, so `log(softmax)` returns `-inf` (blowing up loss and gradients!). Computing `x_i - LSE(x)` directly returns `-1000.0` with exact linear gradient `p_i - y_i` and zero wasted `log(exp(...))`.',
            retestQuestion:
              'Can you differentiate `L = -log_softmax(x)_target = LSE(x) - x_target` with respect to `x_j`?',
          },
          {
            id: 'mlse-bs-d2',
            kind: 'apply',
            question:
              'In a quant regime-switching HMM, why do we store state probabilities as log-probabilities and normalize with `LSE` instead of multiplying raw transition probabilities over 10,000 ticks?',
            expectedConcepts: ['underflow', 'product', 'sum', '10000', '0.0', 'log-space'],
            contradictionProbe:
              'Compute `0.5 ** 1075` in IEEE-754 fp64—what exact number do you get?',
            devilsAdvocateFollowup:
              'What arithmetic operation replaces `sum(p_i)` when adding two probabilities in log-space?',
            directExplanation:
              'Multiplying even moderate probabilities (`0.5`) 1075 times underflows fp64 subnormals to exact `0.0`, destroying the forward-backward algorithm. In log-space, products become sums and sums become `LSE` (`logaddexp`), staying finite across millions of ticks.',
            retestQuestion:
              'In log-space, how do you compute `log(p_a + p_b)` given only `la = log(p_a)` and `lb = log(p_b)`?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'mlse-final-1',
        kind: 'final_integrative',
        question:
          'You compute cross-entropy loss `L = LSE(logits) - logits[y]` on `logits = [1000, -1000, 1000]` with target `y = 1`—what happens if you compute both the exact loss and exact gradient `∇L`, and explain why `log(softmax(logits)[1])` fails catastrophically?',
        expectedConcepts: ['2000', 'log(2)', '0.5', '-1', 'underflow', 'log(0)', 'exact'],
        contradictionProbe:
          'How does it work if you first find `LSE([1000, -1000, 1000])`, then subtract `logits[1] = -1000`, and evaluate `softmax(logits) - e_1`?',
        devilsAdvocateFollowup:
          'If someone accidentally omitted `-m` in `softmax` while computing the gradient, which logit crashes first?',
        directExplanation:
          '`LSE = 1000 + ln(2)`, so exact loss is `(1000 + ln(2)) - (-1000) = 2000 + ln(2)`. Exact gradient is `softmax - one_hot(1) = [0.5, -1.0, 0.5]`. In contrast, `softmax` gives `0.0` at index 1 so `log(softmax[1])` returns `-inf` (loss `+inf`, losing the exact finite slope `-1.0`)!',
        retestQuestion:
          'What is the L1 norm of the cross-entropy gradient `p - one_hot(y)` for any completely wrong prediction (`p_y ≈ 0`)?',
      },
      {
        id: 'mlse-final-2',
        kind: 'final_integrative',
        question:
          'Design a single function `stable_logsumexp_weighted(xs, ws)` computing `log(sum(w_i * exp(x_i)))` for positive weights `w_i > 0`—how do you handle both huge `x_i` and huge/tiny `w_i`?',
        expectedConcepts: ['log(w)', 'x + log(w)', 'shift', 'max', 'logsumexp'],
        contradictionProbe:
          'Can you rewrite `w_i * exp(x_i)` as a single exponential `exp(...)`?',
        devilsAdvocateFollowup:
          'What if some weights `w_i` are equal to `0.0`—or even negative (signed weights)?',
        directExplanation:
          'Rewrite `w_i * exp(x_i) = exp(x_i + log(w_i))` (using `-inf` when `w_i == 0`) and pass directly to `logsumexp`—preventing overflow/underflow in BOTH `x_i` and `w_i`! (For signed weights, use `m = max(x_i)`, compute `s = sum(w_i * exp(x_i - m))`, and return `log(|s|) + m` alongside the sign of `s`.)',
        retestQuestion:
          'Why is `logsumexp` with `m = max(x)` unable to prevent overflow if `w_i = 1e308` unless you fold `log(w_i)` into the exponent?',
      },
    ],
  },

  'math-online-softmax': {
    problemId: 'math-online-softmax',
    topicTitle: 'Milakov-Gimelshein Online Softmax Derivation',
    coreMentalModel:
      'Updating `(m, d)` on the fly via `d = d * exp(m_old - m_new) + exp(x - m_new)` turns softmax statistics into a commutative monoid with identity `(-∞, 0)`, powering single-pass reductions and FlashAttention.',
    subskills: [
      {
        id: 'single-pass-recurrence',
        name: 'Single-Pass Online Recurrence',
        shortGoal: 'Derive the exact `(m_k, d_k)` inductive invariant across streaming elements.',
        diagnosticProbe: {
          id: 'mos-sp-diag',
          kind: 'diagnostic',
          question:
            'By induction, suppose `d_{k-1} = sum_{i=1}^{k-1} exp(x_i - m_{k-1})`—when a new element `x_k > m_{k-1}` arrives, what exact update preserves `d_k = sum_{i=1}^{k} exp(x_i - m_k)`?',
          expectedConcepts: ['d * exp(m - x) + 1', 'm = x', 'rescale', 'factor out'],
          contradictionProbe:
            'Can you factor `exp(m_{k-1} - x_k)` out of `sum_{i=1}^{k-1} exp(x_i - x_k)` and evaluate the `k`-th term `exp(x_k - x_k)`?',
          devilsAdvocateFollowup:
            'What happens when `x_k <= m_{k-1}` instead—does `d_{k-1}` need any rescaling at all?',
          directExplanation:
            'When `x_k > m_{k-1}`, `m_k = x_k`, every prior term multiplies by `exp(m_{k-1} - x_k)`, and the new term is `exp(x_k - x_k) = 1.0`, giving `d_k = d_{k-1} * exp(m_{k-1} - x_k) + 1.0`. When `x_k <= m_{k-1}`, `m_k` stays unchanged and you simply add `exp(x_k - m_k)`.',
          retestQuestion:
            'Can you trace `(m, d)` step by step on `[100, 99, 101]` starting from `(-inf, 0.0)`?',
        },
        drills: [
          {
            id: 'mos-sp-d1',
            kind: 'find_flaw',
            question:
              'In the `if x > m:` branch, a developer updates `m = x` FIRST and then writes `d = d * math.exp(m - x) + 1.0`—what exact silent bug happens?',
            expectedConcepts: ['m - x = 0', 'exp(0) = 1', 'drops rescale', 'overwrites m', 'order'],
            contradictionProbe:
              'If you set `m = x` on the line before computing `m - x`, what number does `m - x` ALWAYS equal?',
            devilsAdvocateFollowup:
              'When does that bug silently pass a unit test on a monotonically decreasing sequence?',
            directExplanation:
              'Overwriting `m` first makes `m - x == 0`, so `exp(0) == 1.0`—failing to rescale `d` down at all! It passes silently on decreasing arrays where `x > m` only fires on element 0 (when `d == 0`).',
            retestQuestion:
              'Fix the two lines either by reordering them or saving `m_old = m` first—which handles `x = -inf` cleanly too?',
          },
          {
            id: 'mos-sp-d2',
            kind: 'predict',
            question:
              'If a sequence arrives in strictly sorted ascending order `[0, 1, 2, ..., 1000]`, how many times does `d` get rescaled compared to descending order `[1000, 999, ..., 0]`?',
            expectedConcepts: ['1000', 'every step', '1', 'once', 'order dependent'],
            contradictionProbe:
              'Can you count how many times `x_k > m_{k-1}` is `True` in an ascending array versus a descending array?',
            devilsAdvocateFollowup:
              'Does the expected number of rescalings for a random IID permutation of length `N` equal `O(N)` or `O(log N)`?',
            directExplanation:
              'Ascending order rescales on every single step (`N` times), while descending order rescales only once (element 0). For a random permutation, element `k` is a new running max with probability `1/k`, giving only `H_N ≈ ln(N)` rescalings!',
            retestQuestion:
              'Why is a logarithmic `ln(N)` expected rescale count also beneficial for floating-point rounding drift?',
          },
        ],
      },
      {
        id: 'associative-monoid-structure',
        name: 'Associative Monoid & Parallel Reduction',
        shortGoal: 'Prove `(m, d)` merge is associative, commutative, and unital so chunks reduce in any tree shape.',
        diagnosticProbe: {
          id: 'mos-am-diag',
          kind: 'diagnostic',
          question:
            'Can you prove why `merge_online_stats((m1, d1), (m2, d2))` allows splitting a 1M-element array into 1000 parallel GPU chunks and merging them in a binary tree?',
          expectedConcepts: ['associative', 'commutative', 'identity', 'monoid', 'tree', 'same result'],
          contradictionProbe:
            'Let `m = max(m1, m2, m3)` and expand `merge(merge(A, B), C)` versus `merge(A, merge(B, C))`—what factor multiplies `d1`, `d2`, and `d3` in both?',
          devilsAdvocateFollowup:
            'What exact pair `(m_id, d_id)` acts as the neutral identity element of `merge_online_stats`?',
          directExplanation:
            'In both groupings, `m = max(m1, m2, m3)` and `d = d1*exp(m1 - m) + d2*exp(m2 - m) + d3*exp(m3 - m)`! Because the operation is associative, commutative, and has identity `(-inf, 0.0)`, it forms a commutative monoid safe for any parallel tree reduction.',
          retestQuestion:
            'If you split `xs` into `[a, b]` and `[c, d]`, why can `d1` and `d2` be computed independently on two different GPUs without communicating `m` first?',
        },
        drills: [
          {
            id: 'mos-am-d1',
            kind: 'predict',
            question:
              'Suppose chunk 1 covers `[-500, 10]` giving `(10, d1)` and chunk 2 covers `[1000, 999]` giving `(1000, d2)`—what does `d1 * exp(10 - 1000)` evaluate to in `fp64`?',
            expectedConcepts: ['0.0', 'underflow', 'negligible', 'd2', '1000'],
            contradictionProbe:
              'What is `math.exp(-990)` in IEEE-754 fp64?',
            devilsAdvocateFollowup:
              'Wait—is underflowing `d1 * exp(-990)` to `0.0` an error or the exact right floating-point representation?',
            directExplanation:
              '`exp(-990)` is `~1e-430`, which underflows to `0.0` cleanly—matching the exact fact that `e^10 / e^1000` is astronomically smaller than fp64 machine epsilon (`2.2e-16`), so chunk 1 genuinely contributes zero relative to chunk 2!',
            retestQuestion:
              'Can `d1 * exp(m1 - m)` ever overflow when `m = max(m1, m2)`?',
          },
          {
            id: 'mos-am-d2',
            kind: 'explain_why',
            question:
              'Can you compare a single-pass online scan against two-pass `logsumexp` when streaming a sequence of 10 billion logits from disk or HBM?',
            expectedConcepts: ['one pass', 'memory', 'disk', 'hbm', 'bandwidth', 'o(1) space'],
            contradictionProbe:
              'To compute `(m, d)` using classic two-pass `logsumexp`, how many bytes of storage or extra passes are required?',
            devilsAdvocateFollowup:
              'Once `(m, d)` is computed in one pass, how many passes does outputting the full normalized softmax vector `[y_0, ..., y_{N-1}]` still require?',
            directExplanation:
              'Computing the scalar stats `(m, d)` (or `LSE = m + log(d)`) takes strictly 1 pass and `O(1)` memory—ideal for cross-entropy/attention reducers! Writing out all `N` probabilities `exp(x_i - m) / d` still needs a second pass over `x` (unless `x` fits in SRAM/registers).',
            retestQuestion:
              'Why is FlashAttention able to compute the normalized output `O = softmax(QK^T) V` in only one streaming pass over `K, V` even though standard softmax outputs need two?',
          },
        ],
      },
      {
        id: 'nan-free-identity-handling',
        name: 'NaN-Free Identity & Numerical Drift',
        shortGoal: 'Eliminate `(-inf) - (-inf)` NaN bugs and compare drift from repeated rescaling.',
        diagnosticProbe: {
          id: 'mos-ni-diag',
          kind: 'diagnostic',
          question:
            'Why do we guard `if d1 == 0.0: return m2, d2` and `if d2 == 0.0: return m1, d1` in `merge_online_stats`?',
          expectedConcepts: ['identity', 'nan', '-inf - (-inf)', 'empty', 'skip exp'],
          contradictionProbe:
            'What happens when you call `merge_online_stats((-math.inf, 0.0), (-math.inf, 0.0))` without those guards?',
          devilsAdvocateFollowup:
            'What if `stat_a = (100.0, 0.0)` (an empty/zero-weight chunk with arbitrary finite `m1`)—does `if d1 == 0.0: return m2, d2` still do the exact right thing?',
          directExplanation:
            'If both chunks are empty (`(-inf, 0.0)`), `m1 - m` computes `(-inf) - (-inf) = NaN`. Checking `d1 == 0.0` / `d2 == 0.0` handles empty identity chunks safely (even with arbitrary `m1`) and skips two redundant `exp` calls.',
          retestQuestion:
            'In `online_max_and_sum(xs)`, trace the very first element `x = -math.inf`—what happens to `x > m` when `m = -math.inf`?',
        },
        drills: [
          {
            id: 'mos-ni-d1',
            kind: 'find_flaw',
            question:
              'In `online_max_and_sum`, a programmer omits `if x > m:` and writes the unconditional formula `m_new = max(m, x); d = d * math.exp(m - m_new) + math.exp(x - m_new); m = m_new`—what fails on `xs = [-math.inf, 1.0]`?',
            expectedConcepts: ['nan', '-inf - (-inf)', 'first element', 'exp(nan)'],
            contradictionProbe:
              'Can you trace iteration 0 when `m = -math.inf`, `x = -math.inf`, and `m_new = -math.inf`?',
            devilsAdvocateFollowup:
              'Does the `if x > m:` version also fail on `[-math.inf, 1.0]` because the `else:` branch runs `math.exp(-inf - (-inf))`?',
            directExplanation:
              'Yes! BOTH versions hit `(-inf) - (-inf) = NaN` on a leading `-inf`! Skipping `if math.isinf(x) and x < 0: continue` (or checking `if d == 0.0`) completely prevents `NaN` for all-`-inf` or leading-`-inf` streams.',
            retestQuestion:
              'Can you write the cleanest 1-line guard inside `for x in xs:` so `online_max_and_sum([-math.inf, -math.inf, 3.0])` returns `(3.0, 1.0)`?',
          },
          {
            id: 'mos-ni-d2',
            kind: 'explain_why',
            question:
              'On a million-element ascending sequence, can repeated multiplications `d *= exp(m_old - m_new)` accumulate slightly more rounding error than two-pass `logsumexp`?',
            expectedConcepts: ['rounding', 'multiplicative', 'drift', 'fp32', 'log-space', 'small'],
            contradictionProbe:
              'Each `exp` call introduces up to ~0.5–1 ULP of rounding error—what happens when you chain `1,000,000` multiplicative rescalings in fp32?',
            devilsAdvocateFollowup:
              'Why is that drift negligible in practice for random/stationary data or chunked GPU blocks?',
            directExplanation:
              'Chaining `N` rescalings multiplies up to `O(N * eps)` relative error on worst-case strictly ascending streams. In practice, random/chunked streams only rescale `O(log N)` times, and tree-based GPU merges keep depth to `log2(N)`—keeping accuracy near machine precision.',
            retestQuestion:
              'Can you compare worst-case rescaling depth of a sequential scan vs a balanced binary tree merge over `N = 1,048,576` elements?',
          },
        ],
      },
      {
        id: 'generalization-to-attention',
        name: 'Generalizing Online Stats to Attention & Welford',
        shortGoal: 'Extend `(m, d)` to weighted averages `(m, d, O)` and connect to Welford’s variance algorithm.',
        diagnosticProbe: {
          id: 'mos-ga-diag',
          kind: 'diagnostic',
          question:
            'How do you extend `online_max_and_sum` so it computes a streaming softmax-weighted sum of vectors `v_k` (`sum softmax(x)_k * v_k`) in ONE pass without storing `x_k` or `v_k`?',
          expectedConcepts: ['o', 'rescale', 'alpha', 'exp(m - m_new)', 'divide by d at end', 'flashattention'],
          contradictionProbe:
            'Maintain `(m, d, o)` where `o = sum_{i<=k} exp(x_i - m) * v_i`—when `x_k > m`, what exact factor rescales `o` before adding `1.0 * v_k`?',
          devilsAdvocateFollowup:
            'Does the exact same `(m, d, o)` tuple also form an associative monoid across parallel chunks?',
          directExplanation:
            'Carry an unnormalized vector `o` alongside `(m, d)`. On `x_k > m`, multiply BOTH `d` and `o` by `alpha = exp(m - x_k)`, add `1.0` to `d` and `v_k` to `o`, and divide `o / d` once at the end. This is literally the core equation of FlashAttention!',
          retestQuestion:
            'If `v_k` is a 128-dim vector and `N = 100,000`, how much memory does streaming `(m, d, o)` use?',
        },
        drills: [
          {
            id: 'mos-ga-d1',
            kind: 'explain_why',
            question:
              'What structural idea do Milakov-Gimelshein online softmax and Welford’s online variance algorithm share?',
            expectedConcepts: ['monoid', 'associative', 'sufficient statistics', 'single pass', 'rescale', 'parallel'],
            contradictionProbe:
              'In Welford’s algorithm, which 3 summary values `(count, mean, M2)` replace the raw stream so chunks can merge associatively (Chan’s formula)?',
            devilsAdvocateFollowup:
              'Why is online Welford also used for GPU streaming LayerNorm (e.g. online mean/variance in one pass)?',
            directExplanation:
              'Both compress a variable-length chunk into fixed-size sufficient statistics (`(m, d)` for softmax, `(n, μ, M2)` for mean/variance) with an exact associative merge operator—allowing single-pass streaming and lock-free parallel reduction across warps, blocks, and shards.',
            retestQuestion:
              'For a sliding HFT volatility estimate, how does merging two worker shards’ `(n, μ, M2)` compare to recomputing over raw ticks?',
          },
          {
            id: 'mos-ga-d2',
            kind: 'apply',
            question:
              'In distributed Ring Attention / FlashDecoding across 8 GPUs, each GPU computes `(m_g, d_g, o_g)` on its own slice of `K, V`—how do you combine the 8 GPU outputs with minimal communication?',
            expectedConcepts: ['allreduce', 'merge', 'rescale', 'exp(m_g - m_global)', 'o(d)', 'no n^2'],
            contradictionProbe:
              'Only 3 summaries travel from each GPU: `m_g`, `d_g`, and `o_g`—how would you write the final global `O` formula using `m_global = max_g m_g`?',
            devilsAdvocateFollowup:
              'Wait—if each GPU returned normalized `O_g = o_g / d_g` and `lse_g = m_g + log(d_g)` instead, how would you weight `O_g`?',
            directExplanation:
              'Compute `m_global = max_g m_g`, rescale each GPU’s `w_g = exp(m_g - m_global)`, sum `D = sum w_g * d_g` and `O = sum w_g * o_g`, then return `O / D`. Or equivalently, weight normalized `O_g` by `softmax(lse_g)` across the 8 GPUs!',
            retestQuestion:
              'Can you prove that weighting normalized `O_g` by `exp(lse_g - LSE_global)` produces the exact same output as merging unnormalized `(m_g, d_g, o_g)`?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'mos-final-1',
        kind: 'final_integrative',
        question:
          'You split `[10.0, 100.0, 99.0, 102.0]` into chunk A = `[10.0, 100.0]` and chunk B = `[99.0, 102.0]`, merge `(mA, dA)` and `(mB, dB)`, and also test with an empty chunk `(-inf, 0.0)`—how would you verify exact intermediate pairs and show why the merge survives an arbitrary `+10,000` shift?',
        expectedConcepts: ['100', '102', 'exp(-90)', 'exp(-2)', 'exp(-3)', 'identity', 'shift invariance'],
        contradictionProbe:
          'Can you compute `(mA, dA)` relative to `100.0` and `(mB, dB)` relative to `102.0`, then check `dA * exp(100 - 102) + dB`?',
        devilsAdvocateFollowup:
          'When you shift all four inputs by `+10,000`, which field of `(m, d)` changes and which field stays bit-identical?',
        directExplanation:
          'Chunk A gives `(100, 1 + e^-90)`; chunk B gives `(102, 1 + e^-3)`. Merging rescales A by `e^(100-102) = e^-2`, yielding `(102, 1 + e^-3 + e^-2 + e^-92)`—exact! Merging with `(-inf, 0.0)` returns the other chunk unchanged. Shifting all inputs by `+10,000` shifts `m` by `+10,000` while leaving `d` bit-identical.',
        retestQuestion:
          'If chunk A were shifted by `+100` while chunk B was NOT shifted, what happens to the merged `d`?',
      },
      {
        id: 'mos-final-2',
        kind: 'final_integrative',
        question:
          'Can you write the minimal associative state and merge rule to compute online **log-sum-exp + weighted average + variance** of attention weights in a single streaming pass?',
        expectedConcepts: ['m, d, o', 'rescale', 'alpha', 'second moment', 'm2', 'exp(m - m_new)'],
        contradictionProbe:
          'How do you compute the variance of a random variable `V` under probability distribution `p = softmax(x)` from its first moment `E[V]` and second moment `E[V^2]` (or weighted Welford)?',
        devilsAdvocateFollowup:
          'Which catastrophic numerical hazard hits `E[V^2] - E[V]^2` when `V` has huge mean and tiny spread?',
        directExplanation:
          'Track `(m, d, sum_v, sum_v2)` (or weighted Welford `(m, d, mean_v, m2_v)` to prevent catastrophic cancellation in `E[V^2] - E[V]^2`), rescaling prior `d`, `sum_v`, `sum_v2` by `alpha = exp(m_old - m_new)` on every merge, and returning `LSE = m + log(d)` alongside mean and variance.',
        retestQuestion:
          'Can you verify that `E[V^2] - E[V]^2` loses precision for `V = [1e8 + 1, 1e8 + 2]` in fp32 while centered Welford `M2` stays exact?',
      },
    ],
  },

  'math-autodiff-jvp': {
    problemId: 'math-autodiff-jvp',
    topicTitle: 'Reverse-Mode Autodiff Micro-Engine & VJP Graphs',
    coreMentalModel:
      'Forward execution builds a DAG storing local VJP closures over saved forward values; `backward()` computes a reverse topological sweep accumulating adjoints with `+=` so shared diamond nodes sum every branch.',
    subskills: [
      {
        id: 'dag-and-local-adjoints',
        name: 'DAG Construction & Local VJP Closures',
        shortGoal: 'Implement exact local adjoint closures reusing forward values (`out.data` for `exp`, `1 - t^2` for `tanh`).',
        diagnosticProbe: {
          id: 'mad-dl-diag',
          kind: 'diagnostic',
          question:
            'In `Value.__mul__` (`out = self * other`), what exact local gradients flow into `self.grad` and `other.grad` during `out._backward()`?',
          expectedConcepts: ['other.data * out.grad', 'self.data * out.grad', '+=', 'product rule'],
          contradictionProbe:
            'Can you compute `∂(x * y)/∂x` and `∂(x * y)/∂y`, then multiply each by the upstream adjoint `out.grad = ∂L/∂out`?',
          devilsAdvocateFollowup:
            'In `Value.exp()`, why do we write `self.grad += out.data * out.grad` instead of recomputing `math.exp(self.data)`?',
          directExplanation:
            '`self.grad += other.data * out.grad` and `other.grad += self.data * out.grad`. For `exp`, `d(e^x)/dx = e^x = out.data`, so reusing the already-computed `out.data` avoids a redundant transcendental call (and similarly `tanh` reuses `1 - t^2`).',
          retestQuestion:
            'Can you write the exact local `_backward()` closure for `out = self / other` using only `self.data`, `other.data`, and `out.grad`?',
        },
        drills: [
          {
            id: 'mad-dl-d1',
            kind: 'find_flaw',
            question:
              'A student writes `def _backward(): self.grad += (1.0 - math.tanh(self.data)**2) * out.grad` for `tanh` vs capturing `t = out.data`—what happens if someone mutates `self.data` after forward, AND how much slower is it?',
            expectedConcepts: ['recompute', 'captured', 'saved forward', 'wrong', 'redundant'],
            contradictionProbe:
              'What forward value is strictly needed to evaluate the derivative of `tanh(x)`?',
            devilsAdvocateFollowup:
              'Wait—what about `Value.__pow__(self, power)` when `self.data == 0.0` and `power == 0.5` (square root)?',
            directExplanation:
              'Capturing `t = out.data` saves an entire `tanh` call and reflects the forward value used to build the graph. Notice also that for `self ** 0.5` at `self.data = 0.0`, `power * 0^(-0.5)` throws `ZeroDivisionError` (infinite derivative at the boundary!).',
            retestQuestion:
              'If you implement `Value.__pow__` with a `Value` exponent `a ** b` (not just a scalar), what extra term is needed for `b.grad`?',
          },
          {
            id: 'mad-dl-d2',
            kind: 'explain_why',
            question:
              'Why do `__add__` and `__mul__` wrap `other = other if isinstance(other, Value) else Value(other)` before building `out`?',
            expectedConcepts: ['constant', 'float', 'uniform', 'node', 'graph', 'radd', 'rmul'],
            contradictionProbe:
              'What error would occur in `x * 2.0` if `other` stayed a raw Python `float` when `out._backward()` reads `other.grad`?',
            devilsAdvocateFollowup:
              'What happens if you write `2.0 + x` instead of `x + 2.0` without defining `__radd__`?',
            directExplanation:
              'Wrapping raw floats into `Value` nodes ensures uniform `.data`, `.grad`, and `._prev` handling inside closures, while `__radd__`/`__rmul__` let Python dispatch `2.0 + x` and `2.0 * x` seamlessly.',
            retestQuestion:
              'Trace `2.0 - x`: if you only define `__neg__` and `__sub__` without `__rsub__`, does `2.0 - x` work?',
          },
        ],
      },
      {
        id: 'gradient-accumulation-rule',
        name: 'Gradient Accumulation (+=) & Zeroing',
        shortGoal: 'Prevent silent overwrites on diamond/reused nodes and remember stale gradient clearing.',
        diagnosticProbe: {
          id: 'mad-ga-diag',
          kind: 'diagnostic',
          question:
            'If `a = Value(3.0); y = a * a; y.backward()`, what wrong value do you get if `Value.__mul__` uses `=` instead of `+=`?',
          expectedConcepts: ['3.0', '6.0', 'overwrite', 'self.grad', 'both branches', 'half'],
          contradictionProbe:
            'Can you trace `self.grad = other.data * out.grad; other.grad = self.data * out.grad` when `self` and `other` point to the EXACT SAME object `a`?',
          devilsAdvocateFollowup:
            'And what happens when you evaluate `y = a + a; y.backward()` using `=` instead of `+=`?',
          directExplanation:
            'When `self is other`, both lines write to `a.grad`. Using `=` overwrites the first `3.0` with the second `3.0`, returning `3.0` instead of the true derivative `2a = 6.0` (and for `a + a`, returning `1.0` instead of `2.0`)!',
          retestQuestion:
            'On `y = (a + a) * b + a * a` with `a = 3, b = -2`, what exact gradient does `a.grad` receive from each of the 4 incoming edges?',
        },
        drills: [
          {
            id: 'mad-ga-d1',
            kind: 'predict',
            question:
              'You call `loss.backward()` once, inspect `w.grad`, and then call `loss.backward()` a second time without resetting `w.grad = 0.0`—what happens to `w.grad`?',
            expectedConcepts: ['doubles', 'accumulates', 'stale', '2x', 'zero_grad'],
            contradictionProbe:
              'Does `backward()` zero out leaf gradients before executing the reverse topological loop?',
            devilsAdvocateFollowup:
              'Wait—why did PyTorch deliberately choose `+=` accumulation across backward calls instead of auto-zeroing `w.grad` (think about gradient accumulation over micro-batches)?',
            directExplanation:
              '`w.grad` doubles because every `_backward()` executes `+=` on top of the existing gradient! PyTorch uses this same behavior intentionally so micro-batch gradient accumulation and RNN weight sharing work naturally—making `optimizer.zero_grad()` mandatory per step.',
            retestQuestion:
              'What happens to intermediate node `h.grad` on a second `loss.backward()` call too if you rebuild the graph versus retain it?',
          },
          {
            id: 'mad-ga-d2',
            kind: 'find_flaw',
            question:
              'A developer builds `self._prev = list(_children)` (instead of `set`)—Wait: what breaks when running `build(v)` on `y = a * a` if you forget `visited`?',
            expectedConcepts: ['double count', 'duplicate', 'exponential', '2x', '4x', 'wrong gradient'],
            contradictionProbe:
              'If a node `v` appears twice in `topo`, how many times does `v._backward()` run during `for node in reversed(topo)`?',
            devilsAdvocateFollowup:
              'Wait—even WITH `visited = set()`, what goes wrong on `a * a` if `_prev` deduplicates `a` into a set AND `out._backward()` mistakenly uses `=` instead of `+=`?',
            directExplanation:
              'Without `visited`, a diamond DAG visits shared nodes multiple times (exponential blowup on deep graphs!), placing `v` in `topo` multiple times and doubling its gradient propagation. With `visited`, each node runs `_backward()` strictly once, while `out._backward()` still sums both edges `self.grad += ...; other.grad += ...`.',
            retestQuestion:
              'Can you prove that `y = a * a` with `self._prev = {a}` (deduplicated set) still produces `a.grad == 2 * a.data`?',
          },
        ],
      },
      {
        id: 'topological-sweep-order',
        name: 'Reverse Topological Sweep Order',
        shortGoal: 'Prove DFS post-order guarantees every child adjoint finishes before its parent runs.',
        diagnosticProbe: {
          id: 'mad-ts-diag',
          kind: 'diagnostic',
          question:
            'In `backward()`, why must we build a topological ordering and iterate `reversed(topo)` instead of just recursively calling `child._backward()` directly from `loss`?',
          expectedConcepts: ['diamond', 'premature', 'incomplete', 'all children first', 'exponential'],
          contradictionProbe:
            'Consider `b = 2 * a; c = 3 * a; L = b + c`—if naive recursion enters `a` from `b` before `c` has finished adding into `a.grad`, what happens when `a` propagates to its own parent `x`?',
          devilsAdvocateFollowup:
            'In DFS post-order `build(v)` (recurse children, then `topo.append(v)`), which node ends up LAST in `topo` and therefore FIRST in `reversed(topo)`?',
          directExplanation:
            'Naive recursion propagates a node’s partial gradient before all outgoing branches finish summing into it (and blows up exponentially on chained diamonds!). DFS post-order appends parents only after all inputs, so `reversed(topo)` guarantees every consumer finishes accumulating into `v.grad` before `v._backward()` executes.',
          retestQuestion:
            'Can you trace the exact `topo` list and `reversed(topo)` order for `x -> a = 2*x, b = 3*x, L = a + b`?',
        },
        drills: [
          {
            id: 'mad-ts-d1',
            kind: 'find_flaw',
            question:
              'In `backward()`, someone sets `self.grad = 1.0` AFTER looping `for node in reversed(topo): node._backward()`—what does every leaf gradient equal?',
            expectedConcepts: ['0.0', 'zero', 'seed', 'nothing propagated'],
            contradictionProbe:
              'What initial value is `self.grad` when `loss._backward()` executes on the very first iteration?',
            devilsAdvocateFollowup:
              'If you instead initialize `self.grad = 2.0`, what exact mathematical quantity do all leaf gradients compute?',
            directExplanation:
              'All leaf gradients stay `0.0` because `0.0` gets multiplied and propagated through the entire graph! Setting `self.grad = 1.0` seeds `∂L/∂L = 1`. Setting `self.grad = s` computes `s * ∇L` (exact VJP seed).',
            retestQuestion:
              'How do you compute the derivative `∂y/∂x` using `Value` for a scalar `y = f(x)` when you have 10 inputs `x_0..x_9`?',
          },
          {
            id: 'mad-ts-d2',
            kind: 'predict',
            question:
              'What happens if you accidentally create a deep 5,000-node chain (e.g. a long RNN loop) and run recursive `def build(v):` in Python?',
            expectedConcepts: ['recursionerror', 'stack overflow', 'iterative', 'dfs'],
            contradictionProbe:
              'What is Python’s default call-stack recursion limit?',
            devilsAdvocateFollowup:
              'How do you fix `build(v)` cleanly without raising `sys.setrecursionlimit`?',
            directExplanation:
              'Python’s default recursion limit (~1000) crashes with `RecursionError`. Replacing recursive DFS with an explicit iterative stack (two-color / `(node, expanded)` state) scales to millions of nodes safely.',
            retestQuestion:
              'Does building a cycle in a pure functional DAG ever happen with immutable `Value` ops—and why do cyclic graphs break topological sort?',
          },
        ],
      },
      {
        id: 'reverse-vs-forward-mode',
        name: 'Reverse-Mode VJP vs Forward-Mode JVP',
        shortGoal: 'Contrast `O(1)` reverse-mode sweeps for `R^N -> R` against forward-mode `O(1)` sweeps for `R -> R^M`.',
        diagnosticProbe: {
          id: 'mad-rf-diag',
          kind: 'diagnostic',
          question:
            'For a neural network loss `L: R^{1,000,000,000} -> R` (1B parameters, 1 scalar loss), why does deep learning use reverse-mode autodiff instead of forward-mode JVP?',
          expectedConcepts: ['1 pass', '1 billion', 'scalar output', 'vjp', 'jvp', 'cost'],
          contradictionProbe:
            'How many full evaluations are needed to compute all 1B partial derivatives using (a) forward-mode dual numbers, vs (b) reverse-mode backprop?',
          devilsAdvocateFollowup:
            'When does forward-mode JVP BEAT reverse-mode VJP (think of a 1-parameter PDE or sensitivity of 1000 option prices to spot `S`)?',
          directExplanation:
            'Forward-mode computes one column of the Jacobian per pass (`1B` passes for 1B parameters!). Reverse-mode computes one row per pass—just `1` pass for a scalar loss! Conversely, for `f: R^1 -> R^M` (many outputs, one input), forward-mode wins in 1 pass with `O(1)` memory.',
          retestQuestion:
            'What memory advantage does forward-mode JVP have over reverse-mode VJP even for `R -> R` scalar functions?',
        },
        drills: [
          {
            id: 'mad-rf-d1',
            kind: 'explain_why',
            question:
              'Why is Adjoint Algorithmic Differentiation (AAD—reverse-mode autodiff) transformative for a quant risk desk pricing a portfolio of 10,000 derivatives?',
            expectedConcepts: ['one backward pass', 'all greeks', 'sensitivities', 'bump and reprice', 'constant'],
            contradictionProbe:
              'Can you compare bumping 1,000 volatility/rate curve nodes one by one (finite differences) versus one AAD backward sweep from total portfolio PV?',
            devilsAdvocateFollowup:
              'What is the main downside of AAD on a 100,000-path Monte Carlo simulation (memory tape!)?',
            directExplanation:
              'Bump-and-reprice takes `1,000+` full pricings (and introduces bump-size noise). AAD computes ALL exact sensitivities (`Δ, Vega, Rho` across every curve node) in one reverse sweep (~3–4× a single pricing). Its main engineering challenge is tape memory across Monte Carlo paths, solved via path-level checkpointing or static tapes.',
            retestQuestion:
              'In `f(x) = g(h(x))`, explain why reverse-mode must store activations from the forward pass while forward-mode can discard them immediately?',
          },
          {
            id: 'mad-rf-d2',
            kind: 'apply',
            question:
              'How do you compute a Hessian-vector product `H @ v` efficiently for an `N = 1,000,000` parameter model without ever materializing the `N × N` Hessian matrix?',
            expectedConcepts: ['jvp of vjp', 'forward over reverse', 'o(n)', 'double backward', 'dot product'],
            contradictionProbe:
              'Notice that `H v = J_{∇f}(x) v = ∇_x (∇f(x) · v)`—how many parameters does the scalar `∇f(x) · v` have?',
            devilsAdvocateFollowup:
              'Wait—what if you try to materialize the full `1M × 1M` Hessian in fp32?',
            directExplanation:
              'Take a directional derivative (forward-mode JVP) of the gradient (reverse-mode VJP)—or reverse-over-reverse on `∇f(x) · v`. This costs only `~2–4×` a single backprop and `O(N)` memory instead of `4 × 10^12` bytes (4 TB)!',
            retestQuestion:
              'Why is forward-over-reverse (JVP of VJP) usually faster and lower-memory than reverse-over-reverse for Hessian-vector products?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'mad-final-1',
        kind: 'final_integrative',
        question:
          'Trace `a = Value(2.0); b = Value(3.0); c = a * b; d = c + a; L = d.tanh()` — give the exact forward values, topological sweep order, and exact analytical gradients `L.grad, d.grad, c.grad, b.grad, a.grad`?',
        expectedConcepts: ['6', '8', 'tanh(8)', '1 - t^2', '4', '2', 'chain rule'],
        contradictionProbe:
          'Notice `a` enters `L` through TWO paths (`a -> c -> d` AND `a -> d`)—what happens if you compute both contributions to `a.grad` separately before summing?',
        devilsAdvocateFollowup:
          'If you changed `a` to `Value(0.0)` and checked `a.grad` vs `b.grad`, which gradient vanishes and which stays nonzero?',
        directExplanation:
          'Forward: `c=6, d=8, t=L=tanh(8)`. Let `g = 1 - t^2`. Reverse sweep: `L.grad=1`, `d.grad=g`, `c.grad=g`, `a.grad += g` (from `d`), then from `c=a*b`: `a.grad += 3*g` (total `4*g`) and `b.grad = 2*g`. At `a=0`, `b.grad = 0` while `a.grad = (3+1)*g = 4*g`.',
        retestQuestion:
          'In that same graph, if you mistakenly used `=` in `Value.__mul__`, what wrong value would `a.grad` end up holding?',
      },
      {
        id: 'mad-final-2',
        kind: 'final_integrative',
        question:
          'You add `Value.logsumexp(xs)` as a primitive fused op inside your micro-engine instead of chaining `exp`, `+`, and `log` nodes—how would you derive its exact `_backward()` rule and explain why it beats the unfused DAG numerically?',
        expectedConcepts: ['softmax', 'exp(x_i - lse)', 'out.grad', 'no overflow', 'no 0/0', 'fewer nodes'],
        contradictionProbe:
          'Can you differentiate `LSE(x) = log(sum(exp(x_j)))` with respect to each `x_i`?',
        devilsAdvocateFollowup:
          'If `xs = [1000.0, 1001.0]`, what happens to the unfused `exp`/`log` DAG compared to your fused `Value.logsumexp` node?',
        directExplanation:
          'By differentiating `log(sum(e^{x_j}))`, `∂LSE/∂x_i = exp(x_i) / sum(exp(x_j)) = exp(x_i - out.data)`, so each `x_i.grad += exp(x_i.data - out.data) * out.grad`! It eliminates intermediate graph nodes and stays completely immune to `exp(1000)` overflow and `0/0` NaNs.',
        retestQuestion:
          'Check that the sum of local derivatives `sum_i ∂LSE/∂x_i` equals `1.0`—what does that imply when you shift every `x_i` by a constant `c`?',
      },
    ],
  },

  // ===========================================================================
  // TRACK 5: QUANT RESEARCH
  // ===========================================================================
  'quant-black-scholes-greeks': {
    problemId: 'quant-black-scholes-greeks',
    topicTitle: 'Black-Scholes Pricing, Analytical Greeks & Implied Volatility',
    coreMentalModel:
      'Black-Scholes prices European options as discounted risk-neutral expectations (`SΦ(d1) - Ke^-rTΦ(d2)`), links calls and puts model-independently via put-call parity, and inverts implied vol quadratically using analytical Vega.',
    subskills: [
      {
        id: 'risk-neutral-pricing',
        name: 'Risk-Neutral Formula & Boundary Limits',
        shortGoal: 'Interpret `Φ(d1)` and `Φ(d2)` probabilistically and verify limits as `T -> 0` or `σ -> 0`.',
        diagnosticProbe: {
          id: 'qbs-rn-diag',
          kind: 'diagnostic',
          question:
            'In `C = S Φ(d1) - K e^(-rT) Φ(d2)`, what exact economic probability does `Φ(d2)` represent under the risk-neutral measure `Q`?',
          expectedConcepts: ['exercise', 'finish in the money', 'p(s_t > k)', 'risk-neutral', 'probability'],
          contradictionProbe:
            'Look at the second term `-K e^(-rT) Φ(d2)`: when you exercise a call at maturity, you pay `K` precisely in which event?',
          devilsAdvocateFollowup:
            'If `Φ(d2)` is the risk-neutral probability `Q(S_T > K)`, then why is `Φ(d1)` strictly greater than `Φ(d2)` for `σ > 0, T > 0`?',
          directExplanation:
            '`Φ(d2) = Q(S_T > K)` is the risk-neutral probability that the call expires in the money. `Φ(d1) > Φ(d2)` (since `d1 = d2 + σ√T`) is the probability under the stock numeraire measure, weighting states where `S_T` is large—which is also the exact hedging ratio `Δ`.',
          retestQuestion:
            'When `S = K e^(-rT)` (forward at-the-money), is `Φ(d2)` equal to `0.5`, slightly below `0.5`, or slightly above `0.5`?',
        },
        drills: [
          {
            id: 'qbs-rn-d1',
            kind: 'predict',
            question:
              'Evaluate the exact limit of `bs_call_price(S=100, K=100, T=1.0, r=0.05, sigma -> 0+)`—why is it NOT `0`?',
            expectedConcepts: ['forward', 'discount', '100 - 100 * e^-0.05', '4.88', 'intrinsic', 'deterministic'],
            contradictionProbe:
              'When `σ = 0`, what is the deterministic terminal stock price `S_T = S * e^(rT)` compared to `K = 100`?',
            devilsAdvocateFollowup:
              'What happens in your code `bs_d1_d2` if you literally pass `sigma = 0.0` or `T = 0.0`?',
            directExplanation:
              'With `σ = 0`, the stock grows deterministically at `r = 5%` to `S_T = 100 * e^0.05 > K`, so the call expires in-the-money with certainty! Its present value is `e^(-rT)(S e^(rT) - K) = S - K e^(-rT) ≈ 4.877`. Passing literal `sigma = 0` divides by zero unless guarded.',
            retestQuestion:
              'What is the call price limit as `sigma -> +∞` with finite `S, K, T, r`?',
          },
          {
            id: 'qbs-rn-d2',
            kind: 'explain_why',
            question:
              'Why is `norm_cdf(x)` implemented as `0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))`?',
            expectedConcepts: ['erf', 'gaussian', 'sqrt(2)', 'symmetry', 'standard normal'],
            contradictionProbe:
              'Recall the definition `erf(z) = (2/√π) ∫_0^z e^(-t^2) dt`—what happens if you substitute `t = u / √2`?',
            devilsAdvocateFollowup:
              'For deep tail inputs like `x = -10.0`, what catastrophic cancellation hits `1.0 + math.erf(x / sqrt(2))` compared to `0.5 * math.erfc(-x / sqrt(2))`?',
            directExplanation:
              'Substituting `t = u / √2` aligns `e^(-u^2 / 2)` with `erf`, shifting `[-∞, 0]` to add `0.5`. For deep negative tails (`x = -10`), `erf(x/√2) ≈ -1.0` cancels leading digits against `1.0`, whereas `0.5 * math.erfc(-x / sqrt(2))` stays accurate down to `1e-23`.',
            retestQuestion:
              'Can you check `norm_cdf(0.0)` and verify `norm_cdf(x) + norm_cdf(-x) == 1.0` using the oddness of `erf`?',
          },
        ],
      },
      {
        id: 'put-call-parity',
        name: 'Put-Call Parity & Arbitrage Bounds',
        shortGoal: 'Prove `C - P = S - K e^-rT` without Black-Scholes and derive put Greeks instantaneously.',
        diagnosticProbe: {
          id: 'qbs-pc-diag',
          kind: 'diagnostic',
          question:
            'Can you prove `C - P = S - K e^(-rT)` using a static payoff-replication argument (zero stochastic calculus required!)?',
          expectedConcepts: ['long call', 'short put', 'max(s - k, 0) - max(k - s, 0)', 's_t - k', 'no arbitrage', 'forward'],
          contradictionProbe:
            'What is the exact payoff at expiry `T` of being long 1 call and short 1 put at the exact same strike `K`?',
          devilsAdvocateFollowup:
            'Does put-call parity still hold if volatility is completely stochastic (non-Black-Scholes, fat tails, jumps), and what breaks it (dividends / American exercise)?',
          directExplanation:
            '`max(S_T - K, 0) - max(K - S_T, 0) == S_T - K` identically in every state of the world! By no-arbitrage, its value today equals a forward contract `S - K e^(-rT)`. It holds for ANY model/distribution on European options with no dividends (dividends subtract `PV(div)` from `S`; American early exercise breaks equality into an inequality).',
          retestQuestion:
            'If a European call trades at `C = 10`, put at `P = 4`, `S = 100`, and `K e^(-rT) = 95`, describe the exact arbitrage trade and riskless profit?',
        },
        drills: [
          {
            id: 'qbs-pc-d1',
            kind: 'apply',
            question:
              'Differentiate put-call parity `C - P = S - K e^(-rT)` with respect to `S` and `σ`—what exact relations link Call and Put `Delta`, `Gamma`, and `Vega`?',
            expectedConcepts: ['delta_p = delta_c - 1', 'same gamma', 'same vega', 'phi(d1) - 1', 'equal'],
            contradictionProbe:
              'What are the first and second derivatives of the right-hand side `S - K e^(-rT)` with respect to `S` and `σ`?',
            devilsAdvocateFollowup:
              'Does a European put have the exact same `Theta` as a European call at the same strike and expiry?',
            directExplanation:
              '`Δ_P = Δ_C - 1 = Φ(d1) - 1 ∈ (-1, 0)`, while `Γ_P == Γ_C` and `Vega_P == Vega_C` identically! `Theta_P` differs from `Theta_C` by `+r K e^(-rT)` because differentiating `-K e^(-rT)` with respect to `T` is nonzero.',
            retestQuestion:
              'Why does a deep ITM European put on a non-dividend stock sometimes have positive `Theta` (actually gaining value as time passes)?',
          },
          {
            id: 'qbs-pc-d2',
            kind: 'predict',
            question:
              'Before running Newton-Raphson implied vol, what strict no-arbitrage lower and upper bounds must `market_price` of a European call satisfy?',
            expectedConcepts: ['max(0, s - k e^-rt)', 's', 'intrinsic', 'arbitrage', 'no solution'],
            contradictionProbe:
              'Can a call EVER be worth more than the stock itself, or less than the discounted forward payoff `S - K e^(-rT)`?',
            devilsAdvocateFollowup:
              'What happens to Newton-Raphson if a stale quote gives `market_price < S - K e^(-rT)`?',
            directExplanation:
              'A European call must satisfy `max(0, S - K e^(-rT)) <= C <= S`. Outside those bounds, no positive real `σ` solves `C_BS(σ) = C_mkt`, so Newton-Raphson chases `σ -> 0` or `σ -> +∞` endlessly.',
            retestQuestion:
              'Why is the lower bound `S - K e^(-rT)` tighter than the naive intrinsic value `S - K` when interest rates `r > 0`?',
          },
        ],
      },
      {
        id: 'greeks-and-pde-balance',
        name: 'Greeks Geometry & Black-Scholes PDE Balance',
        shortGoal: 'Verify signs/peaks of `Δ, Γ, Vega, Θ` and connect Gamma convexity directly to Theta decay via the PDE.',
        diagnosticProbe: {
          id: 'qbs-gp-diag',
          kind: 'diagnostic',
          question:
            'Can you explain in trader intuition why the Black-Scholes PDE `Θ + 0.5 σ^2 S^2 Γ + r S Δ = r C` says long Gamma must pay negative Theta?',
          expectedConcepts: ['convexity', 'time decay', 'hedge', 'variance', 'rent', 'offset'],
          contradictionProbe:
            'Look at the two terms `Θ` and `0.5 σ^2 S^2 Γ` for a delta-hedged portfolio (`r=0`): if `Γ > 0`, what sign must `Θ` have?',
          devilsAdvocateFollowup:
            'What happens to a delta-hedged long-option book’s daily P&L if realized volatility equals `σ_realized > σ_implied`?',
          directExplanation:
            'A delta-hedged option has P&L `≈ 0.5 Γ (ΔS)^2 + Θ Δt`. Because `Γ > 0` makes money on every move up OR down, no-arbitrage forces `Θ < 0` so the option’s time decay equals the expected `0.5 σ^2 S^2 Γ Δt` gamma scalping gain. Realized vol beating implied vol produces positive P&L!',
          retestQuestion:
            'At which strike/spot relationship do both `Gamma` and `Vega` peak—and how do they behave as `T -> 0`?',
        },
        drills: [
          {
            id: 'qbs-gp-d1',
            kind: 'find_flaw',
            question:
              'A junior quant reports `gamma = pdf_d1 / (S * sigma * sqrt_t)` and notices ATM Gamma explodes as `T -> 0`, while ATM Vega shrinks to `0`—they think there is a bug in their code. Is there?',
            expectedConcepts: ['no', 'correct', '1/sqrt(t)', 'sqrt(t)', 'pin risk', 'delta step'],
            contradictionProbe:
              'Can you look at where `sqrt(T)` sits in `Gamma` (denominator) versus `Vega` (numerator)?',
            devilsAdvocateFollowup:
              'Intuitively, why does an expiring ATM option have HUGE `Gamma` (pin risk) yet almost zero `Vega`?',
            directExplanation:
              'Their code is 100% right! As `T -> 0`, the call’s Delta snaps from `0` to `1` sharply at `S = K` (step function -> infinite `Gamma ~ 1/√T`, creating massive pin risk), while remaining time for volatility to diffuse vanishes (`Vega ~ √T -> 0`).',
            retestQuestion:
              'Check the units of `vega = S * pdf_d1 * sqrt_t`: if a desk quotes Vega "per 1% vol point" instead of "per 1.0 vol unit", how do you convert?',
          },
          {
            id: 'qbs-gp-d2',
            kind: 'explain_why',
            question:
              'When checking `bs_call_greeks` numerically, why is central-difference `Gamma` (`(C(S+h) - 2C(S) + C(S-h)) / h^2`) far more sensitive to `h` than `Delta`?',
            expectedConcepts: ['h^2', 'cancellation', 'round-off', 'divide by h^2', 'precision'],
            contradictionProbe:
              'In `fp64` (`eps ≈ 2e-16`), if `h = 1e-6`, what is `round-off error / h^2`?',
            devilsAdvocateFollowup:
              'Why is a step size around `h ≈ 1e-4 * S` much better than `h = 1e-8 * S` for second derivatives in `fp64`?',
            directExplanation:
              'Subtracting nearly equal values `C(S+h) - 2C(S) + C(S-h)` amplifies rounding noise by `1 / h^2`! At `h = 1e-8`, `eps / h^2 ≈ 2`, destroying every single digit; optimal `h ~ eps^(1/4) * S ≈ 1e-4 * S` balances truncation vs rounding error.',
            retestQuestion:
              'Why does exact analytical `Gamma` (or forward-over-reverse AD) never suffer `1/h^2` cancellation?',
          },
        ],
      },
      {
        id: 'newton-raphson-iv',
        name: 'Newton-Raphson Implied Vol Inversion',
        shortGoal: 'Explain quadratic convergence, safeguard vanishing Vega in the wings, and handle bracketed fallbacks.',
        diagnosticProbe: {
          id: 'qbs-nr-diag',
          kind: 'diagnostic',
          question:
            'In `sigma_{k+1} = sigma_k - (C_BS(sigma_k) - C_mkt) / Vega(sigma_k)`, why does Newton-Raphson reach `1e-10` precision in only ~4–6 iterations ATM?',
          expectedConcepts: ['quadratic convergence', 'derivative', 'vega', 'monotone', 'doubles digits'],
          contradictionProbe:
            'What is the exact derivative `∂C_BS / ∂σ`, and how does error `e_{k+1}` relate to `e_k` near a simple root?',
          devilsAdvocateFollowup:
            'What happens to the step size `diff / vega` for a deep OTM option (`S = 100, K = 200, T = 0.05`) when `initial_sigma = 0.25`?',
          directExplanation:
            'Vega is the exact analytical derivative `∂C/∂σ > 0`, making `C_BS(σ)` strictly increasing. Near the root, Newton-Raphson converges quadratically (`e_{k+1} ≈ c e_k^2`), roughly doubling correct digits every step! Deep OTM/ITM options have tiny Vega (`1e-15`), causing huge overshoots unless safeguarded.',
          retestQuestion:
            'If `C_BS(σ)` has an inflection point at `σ_inf`, what makes starting at `σ_inf` (Brenner-Subrahmanyam / Corrado-Miller seed) ideal for Newton?',
        },
        drills: [
          {
            id: 'qbs-nr-d1',
            kind: 'find_flaw',
            question:
              'A developer omits `if vega < 1e-12: break` and `sigma = max(1e-6, min(5.0, ...))`—what happens if you trace what happens on iteration 1 if `sigma` jumps to `-0.4`?',
            expectedConcepts: ['negative sigma', 'nan', 'math domain', 'log', 'negative sqrt', 'flip sign'],
            contradictionProbe:
              'Look at `bs_d1_d2`: when `sigma < 0`, what sign does `sigma * sqrt_t` flip to, causing `d1` and `d2` to invert?',
            devilsAdvocateFollowup:
              'How does bracketing with Brent’s method or bisection fallback guarantee convergence even when Vega is tiny?',
            directExplanation:
              'A negative `sigma` flips `d1, d2` signs (returning nonsense negative Vega / price) and causes divergence or `ZeroDivisionError`. Clamping keeps iterates positive, while hybrid Newton + bisection (safeguarded Newton) guarantees convergence to every strike in the wings.',
            retestQuestion:
              'Why is putting implied-vol arbitrage checks BEFORE the Newton loop strictly better than catching `vega < 1e-12` inside?',
          },
          {
            id: 'qbs-nr-d2',
            kind: 'explain_why',
            question:
              'In `implied_volatility_call`, why is stopping on `abs(price - market_price) < tol` slightly tricky for a deep OTM option worth `$0.001` vs an ATM option worth `$10.00`?',
            expectedConcepts: ['vega', 'tiny price', 'relative', 'sigma error', 'large vol error'],
            contradictionProbe:
              'If `Vega = 1e-4` and `|price - market_price| = 1e-10`, what is the implied vol error `|Δσ| ≈ |ΔC| / Vega`?',
            devilsAdvocateFollowup:
              'If you instead check `abs(step) < vol_tol` (stopping in volatility space), what happens if Vega is healthy vs tiny?',
            directExplanation:
              'Since `Δσ ≈ ΔC / Vega`, a tiny price residual `1e-10` still hides a `1e-6` vol error when Vega is `1e-4`—or even `0.1` vol error when Vega is `1e-9`! Production solvers check convergence in `σ`-space (`|step| < tol`) alongside price residual.',
            retestQuestion:
              'If `K` is deep ITM (`S=100, K=50`), why is it numerically better to convert the call price to a put price via put-call parity before inverting IV?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'qbs-final-1',
        kind: 'final_integrative',
        question:
          'You receive a live quote for a deep ITM European call (`S=100, K=60, T=0.25, r=0.05`)—how do you (a) check no-arbitrage bounds, (b) avoid cancellation via put-call parity, and (c) invert `σ` robustly in `<= 6` iterations?',
        expectedConcepts: ['bounds', 's - k e^-rt', 'put-call parity', 'otm put', 'vega', 'safeguarded newton', 'vol space'],
        contradictionProbe:
          'Can you compare `C_mkt - (S - K e^(-rT))` (the option’s tiny time value!) to `P_mkt` computed directly from parity?',
        devilsAdvocateFollowup:
          'Why is `Vega` identical for both the ITM call and the OTM put even though switching to the put drastically improves floating-point accuracy?',
        directExplanation:
          'First confirm `max(0, S - K e^(-rT)) <= C_mkt <= S`. Next convert to the equivalent OTM put `P_mkt = C_mkt - S + K e^(-rT)` so `P_mkt` isn’t dominated by the large intrinsic value `S - K e^(-rT)` (avoiding cancellation in `C_BS - C_mkt`). Finally run safeguarded Newton-Raphson (using `Vega_P == Vega_C`) with bisection fallback and `|step| < tol`.',
        retestQuestion:
          'Suppose the market quotes `C_mkt = 40.70` when `S - K e^(-rT) = 40.745`—what should your pricer report instead of running Newton-Raphson?',
      },
      {
        id: 'qbs-final-2',
        kind: 'final_integrative',
        question:
          'Using a single Black-Scholes `S, K, T, r, σ` parameter set, verify how `Delta`, `Gamma`, `Vega`, and `Theta` must satisfy the Black-Scholes PDE—and explain which single sign flip breaks the PDE if someone confuses annualized `Theta` with daily `Theta`?',
        expectedConcepts: ['pde', 'theta + 0.5', 'gamma', 'delta', 'r * c', '365', 'units'],
        contradictionProbe:
          'Can you check the units of every term in `Θ + 0.5 σ^2 S^2 Γ + r S Δ = r C` when `r` and `σ` are annualized?',
        devilsAdvocateFollowup:
          'What sign is `r * S * Δ - r * C` for a non-dividend call, and what is its exact simplified form in terms of `Φ(d2)`?',
        directExplanation:
          'Every term has units `$/year`: `Θ = -S φ(d1) σ / (2√T) - r K e^(-rT) Φ(d2)`, `0.5 σ^2 S^2 Γ = +S φ(d1) σ / (2√T)` (cancels the first part of `Θ`!), and `r S Δ - r K e^(-rT) Φ(d2) = r C` identically! Dividing `Θ` by 252 or 365 (daily theta) breaks dimensional consistency and violates the PDE by 252–365×.',
        retestQuestion:
          'Notice that `Θ_call` cancels the `0.5 σ^2 S^2 Γ` term exactly—what happens if you check the exact cancellation between `-(S φ(d1) σ)/(2√T)` and `0.5 σ^2 S^2 (φ(d1)/(S σ √T))`?',
      },
    ],
  },

  'quant-monte-carlo-gbm': {
    problemId: 'quant-monte-carlo-gbm',
    topicTitle: 'Antithetic Variates Monte Carlo Option Pricer (C++20)',
    coreMentalModel:
      'Exact GBM simulation applies Itô’s `-½σ²` drift correction; antithetic `(Z, -Z)` pairs induce negative covariance for monotone payoffs to slash variance, while Welford’s algorithm tracks exact pair-level standard error without cancellation.',
    subskills: [
      {
        id: 'ito-drift-correction',
        name: 'Itô’s Lemma & Exact GBM Drift',
        shortGoal: 'Derive the `-0.5 * sigma^2` convexity adjustment and verify `E[S_T] = S_0 e^(rT)`.',
        diagnosticProbe: {
          id: 'qmc-id-diag',
          kind: 'diagnostic',
          question:
            'Why does exact GBM use `(r - 0.5 * sigma^2) * T` inside the exponent instead of `r * T`?',
          expectedConcepts: ['ito', 'jensen', 'convexity', 'mgf', 'e^(0.5*a^2)', 'e[s_t]', 'martingale'],
          contradictionProbe:
            'Can you compute `E[exp(σ√T * Z)]` for standard normal `Z ~ N(0, 1)` using the Gaussian moment-generating function `E[e^(aZ)] = e^(a^2 / 2)`?',
          devilsAdvocateFollowup:
            'If a quant forgets `- 0.5 * sigma^2`, does the simulated call price end up biased TOO HIGH or TOO LOW—and how large is the bias when `σ = 0.6, T = 1`?',
          directExplanation:
            'Because `exp` is strictly convex, `E[exp(σ√T Z)] = exp(+½σ²T) > 1`! Subtracting `½σ²T` (from Itô’s lemma on `d(ln S_t)`) cancels that factor exactly so `E[S_T] = S_0 e^(rT)`. Omitting it biases `E[S_T]` upward by `e^(0.5 * 0.36) ≈ +19.7%` at `σ = 60%`!',
          retestQuestion:
            'For European options, why does simulating `S_T` in one exact jump avoid time-step discretization error completely compared to Euler-Maruyama?',
        },
        drills: [
          {
            id: 'qmc-id-d1',
            kind: 'explain_why',
            question:
              'Why is the **median** of `S_T` strictly lower than the **mean** `E[S_T] = S_0 e^(rT)` under Geometric Brownian Motion?',
            expectedConcepts: ['log-normal', 'skew', 'median', 'z = 0', '-0.5 sigma^2', 'right skew'],
            contradictionProbe:
              'Can you plug `Z = 0` into `S_T(Z)` to find the median, and compare it to `E[S_T] = S_0 e^(rT)`?',
            devilsAdvocateFollowup:
              'Does that mean a very high-volatility stock (`σ = 100%`, `r = 0%`) loses money on MOST simulated paths even though its expected value stays flat at `S_0`?',
            directExplanation:
              'At `Z = 0`, the median is `S_0 e^((r - ½σ²)T)`—strictly below the mean `S_0 e^(rT)` due to positive right-skewness of the log-normal distribution. At `σ = 100%, r = 0%, T = 1`, the median path drops to `S_0 e^-0.5 ≈ 0.61 S_0`, while rare explosive upside paths keep the mean at `S_0`.',
            retestQuestion:
              'Can you check the probability `Q(S_T > S_0)` when `r = 0` and `σ = 1.0, T = 1.0`?',
          },
          {
            id: 'qmc-id-d2',
            kind: 'predict',
            question:
              'What happens to a discounted stock price test `E[e^(-rT) S_T]` if you run your MC engine with `num_pairs = 1,000,000`?',
            expectedConcepts: ['s0', 'martingale', 'sanity check', 'exact', 'unbiased'],
            contradictionProbe:
              'If you set strike `K = 0` in `mc_call_antithetic`, what does the option payoff simplify to?',
            devilsAdvocateFollowup:
              'What exact variance do you get for antithetic pairs `(Z, -Z)` when `K = 0`—wait, is it `0` or nonzero for `exp(aZ)`?',
            directExplanation:
              'At `K = 0`, the call becomes the stock itself so `E[e^(-rT) S_T] == S_0` (martingale check—the single best sanity test for any MC engine!). Because `exp(aZ)` is convex (not linear), `0.5*(e^(aZ) + e^(-aZ)) = cosh(aZ)` still has positive variance, though much smaller than IID!',
            retestQuestion:
              'Can you prove that `0.5*(S_T(Z) + S_T(-Z))` is still unbiased for `S_0` for EVERY value of `σ` and `T`?',
          },
        ],
      },
      {
        id: 'antithetic-variance-reduction',
        name: 'Antithetic Variance Reduction & Failure Cases',
        shortGoal: 'Prove `Cov(f(Z), f(-Z)) < 0` for monotone payoffs and identify symmetric payoffs where antithetic variates FAIL.',
        diagnosticProbe: {
          id: 'qmc-av-diag',
          kind: 'diagnostic',
          question:
            'Can you prove using `Var((A + B)/2)` why antithetic `(Z, -Z)` pairs strictly reduce variance compared to `2N` independent draws whenever `Cov(f(Z), f(-Z)) < 0`?',
          expectedConcepts: ['0.5', 'cov', 'negative covariance', 'monotone', 'smaller', '2n'],
          contradictionProbe:
            'Can you expand `Var((f(Z) + f(-Z)) / 2)` for `N` pairs and compare it directly against `Var(mean of 2N IID draws) = Var(f(Z)) / (2N)`?',
          devilsAdvocateFollowup:
            'Why does monotonicity of the European call payoff `max(S_0 e^(drift + aZ) - K, 0)` guarantee `Cov(f(Z), f(-Z)) <= 0`?',
          directExplanation:
            '`Var(Y_i) = 0.25*(Var(f(Z)) + Var(f(-Z)) + 2 Cov) = 0.5*(Var + Cov)`, so across `N` pairs `Var(mean) = (Var + Cov)/(2N)`—strictly smaller than IID `Var/(2N)` whenever `Cov < 0`! Because call payoff is monotone increasing in `Z`, `f(Z)` and `f(-Z)` move oppositely, ensuring `Cov < 0`.',
          retestQuestion:
            'Wait—what happens to `Var(Y_i)` for a **linear** payoff `f(Z) = a + bZ` under antithetic `(Z, -Z)` sampling?',
        },
        drills: [
          {
            id: 'qmc-av-d1',
            kind: 'find_flaw',
            question:
              'A quant uses antithetic `(Z, -Z)` variates to price a symmetric ATM **straddle** (`|S_T - K|`, or `f(Z) = Z^2`) and expects a big variance reduction—what actually happens?',
            expectedConcepts: ['worse', 'doubles', 'positive correlation', '+1', 'symmetric', 'even function'],
            contradictionProbe:
              'For an even function `f(-Z) == f(Z)`, what is `Cov(f(Z), f(-Z))`?',
            devilsAdvocateFollowup:
              'Can you compare `Var` of `N` antithetic pairs (`2N` total paths) versus `2N` IID paths when `f(Z) == f(-Z)`?',
            directExplanation:
              'For an even/symmetric function, `f(-Z) = f(Z)` gives correlation `+1` (`Cov = Var`), so `Var(mean) = (Var + Var)/(2N) = Var/N`—**twice** the variance of `2N` IID paths! Antithetic pairs actually hurt on symmetric payoffs (like ATM straddles or butterfly-like payouts).',
            retestQuestion:
              'For a deeply OTM European call where `S_T(Z) > K` happens only 1% of the time, why does antithetic variance reduction give a much smaller speedup than for a deep ITM call?',
          },
          {
            id: 'qmc-av-d2',
            kind: 'explain_why',
            question:
              'Why is a **control variate** (like subtracting `c * (S_T - E[S_T])` with known exact mean `E[S_T] = S_0 e^(rT)`) often dramatically stronger than antithetic variates alone?',
            expectedConcepts: ['correlation', '1 - rho^2', 'known mean', 'linear', 'unbiased', 'combine'],
            contradictionProbe:
              'Can you look at the optimal control-variate variance factor `1 - ρ^2` when `ρ(payoff, S_T) = 0.95`?',
            devilsAdvocateFollowup:
              'How do you combine both antithetic pairs AND a control variate for zero-bias ultra-tight Monte Carlo pricing?',
            directExplanation:
              'Using a correlated zero-mean control cuts variance by `1 - ρ^2` (`90%` drop at `ρ = 0.95`!), works even for symmetric/non-monotone payoffs, and combines cleanly with antithetic pairs (and Sobol QMC) with zero bias.',
            retestQuestion:
              'Why must the optimal control coefficient `c* = Cov(Y, X) / Var(X)` be estimated from a pilot run (or kept independent) to avoid tiny in-sample bias?',
          },
        ],
      },
      {
        id: 'welford-and-standard-error',
        name: 'Welford Variance & Pair-Level Standard Error',
        shortGoal: 'Avoid catastrophic cancellation in variance tracking and compute exact `SE = sqrt(var / num_pairs)`.',
        diagnosticProbe: {
          id: 'qmc-ws-diag',
          kind: 'diagnostic',
          question:
            'In `mc_call_antithetic`, why MUST `std_error` divide sample variance by `num_pairs` (NOT `2 * num_pairs`)?',
          expectedConcepts: ['independent', 'correlated', 'pair', 'iid unit', 'underestimate'],
          contradictionProbe:
            'Are the two paths `S_T(+Z)` and `S_T(-Z)` statistically independent draws, or is the **pair average** `Y_i` the independent sample unit?',
          devilsAdvocateFollowup:
            'If someone wrongly divides `Var(Y_i)` by `2 * num_pairs`, by what exact factor do they underestimate the true standard error?',
          directExplanation:
            'Only the `num_pairs` pair averages `Y_i` are IID! Because `S_T(Z)` and `S_T(-Z)` are strongly correlated, treating `2 * num_pairs` as independent underestimates the true standard error by `1/√2` (or if computed on raw un-paired paths, completely misses the covariance term!).',
          retestQuestion:
            'With standard Monte Carlo error `SE ∝ 1/√N`, how many MORE paths are required to shrink `std_error` by a factor of `10×`?',
        },
        drills: [
          {
            id: 'qmc-ws-d1',
            kind: 'explain_why',
            question:
              'Why does `mc_call_antithetic` track running variance with Welford’s algorithm (`delta`, `mean`, `m2`) instead of `sum_sq / N - (sum / N)^2`?',
            expectedConcepts: ['catastrophic cancellation', 'negative variance', 'precision', 'single pass', 'stable'],
            contradictionProbe:
              'What happens to `(sum_sq / N) - (sum / N)^2` when the option price is `$1000.00` with standard deviation `$0.01`?',
            devilsAdvocateFollowup:
              'Notice `delta2 = payoff - mean` uses the **UPDATED** `mean` rather than the old `mean`—why is that crucial?',
            directExplanation:
              'Naive `E[Y^2] - E[Y]^2` subtracts two nearly equal huge numbers, wiping out precision and even returning **negative** variance (`sqrt(neg) = NaN`!). Welford’s centered update `m2 += (y - old_mean) * (y - new_mean)` stays strictly non-negative and exact in a single pass.',
            retestQuestion:
              'Why does unbiased sample variance divide `m2` by `num_pairs - 1` rather than `num_pairs`?',
          },
          {
            id: 'qmc-ws-d2',
            kind: 'predict',
            question:
              'What happens to `var` in `mc_call_antithetic` if someone calls it with `num_pairs = 1`?',
            expectedConcepts: ['guard', '0.0', 'division by zero', 'num_pairs - 1', 'nan'],
            contradictionProbe:
              'Can you evaluate `m2 / (num_pairs - 1)` when `num_pairs == 1`?',
            devilsAdvocateFollowup:
              'Even better: what should `std_error` report if `num_pairs == 0`?',
            directExplanation:
              'With `num_pairs == 1`, dividing by `num_pairs - 1 == 0` produces `NaN`; guarding `(num_pairs > 1) ? (m2 / (num_pairs - 1)) : 0.0` avoids that. At `num_pairs == 0`, returning `{0.0, 0.0}` (or `NaN`) prevents dividing by `0`.',
            retestQuestion:
              'Why does Welford’s formula allow a `double` loop over `100,000,000` paths in `O(1)` memory without storing a giant payoff vector?',
          },
        ],
      },
      {
        id: 'prng-and-gpu-porting',
        name: 'Loop Hoisting, Determinism & CUDA PRNG',
        shortGoal: 'Hoist loop invariants in C++20 and port RNG safely to parallel GPU threads with Philox.',
        diagnosticProbe: {
          id: 'qmc-pg-diag',
          kind: 'diagnostic',
          question:
            'Why do we precompute `drift`, `vol_sqrt_t`, and `disc` outside the `for` loop in C++20—and how fast does that make 10M paths?',
          expectedConcepts: ['hoist', 'sqrt', 'exp', 'invariant', 'latency', 'throughput'],
          contradictionProbe:
            'Which transcendental functions disappear from the inner loop when `drift`, `vol_sqrt_t`, and `disc` are computed once before looping?',
          devilsAdvocateFollowup:
            'Inside the loop itself, compare `std::exp(drift + v*z)` and `std::exp(drift - v*z)`—can you eliminate one of the two `std::exp` calls completely?',
          directExplanation:
            'Hoisting eliminates 10M redundant `std::sqrt` and `std::exp` calls. Even cooler: `s_pos = fwd * e`, `s_neg = fwd / e` (where `fwd = S0 * exp(drift)` and `e = exp(vol_sqrt_t * z)`) eliminates a second `std::exp` per pair—turning it into one multiply and one divide (or precomputed `inv_e`)!',
          retestQuestion:
            'Can you check algebraically whether `(S0 * exp(drift)) / exp(vol_sqrt_t * z)` equals `S0 * exp(drift - vol_sqrt_t * z)`?',
        },
        drills: [
          {
            id: 'qmc-pg-d1',
            kind: 'find_flaw',
            question:
              'When porting `mc_call_antithetic` to CUDA across 100,000 threads, a developer gives every thread `curand_init(42, 0, 0, &state)` (same seed, same sequence `0`)—what catastrophic error ruins the simulation?',
            expectedConcepts: ['identical', 'correlated', 'same paths', 'variance', 'does not shrink', 'sequence'],
            contradictionProbe:
              'If all 100,000 threads start from the exact same PRNG state `(seed=42, subsequence=0)`, how many distinct paths did you actually simulate?',
            devilsAdvocateFollowup:
              'Why do GPU quant engines prefer counter-based stateless PRNGs like `curandStatePhilox4_32_10_t` over stateful `mt19937_64`?',
            directExplanation:
              'All 100,000 threads simulate the EXACT same single path, giving zero variance reduction despite 100,000× more work! Counter-based stateless RNGs like `Philox4_32_10` use `(seed, thread_id, step)` with zero massive state table, full independence across threads, and bit-exact reproducibility.',
            retestQuestion:
              'When using `Philox4_32_10`, how many independent `float`/`double` uniforms can one invocation emit per thread?',
          },
          {
            id: 'qmc-pg-d2',
            kind: 'explain_why',
            question:
              'Why does `mc_call_antithetic` accept an explicit `std::uint64_t seed` instead of seeding with `std::random_device`?',
            expectedConcepts: ['reproducible', 'deterministic', 'common random numbers', 'greeks', 'debug'],
            contradictionProbe:
              'When computing finite-difference Delta `(C(S + h) - C(S - h)) / (2h)` by Monte Carlo, what happens if the two runs use DIFFERENT random seeds?',
            devilsAdvocateFollowup:
              'How does reusing the exact same seed ("Common Random Numbers") slash Monte Carlo Greek noise by orders of magnitude?',
            directExplanation:
              'Explicit seeds guarantee deterministic debugging and enable **Common Random Numbers (CRN)**: evaluating `C(S+h)` and `C(S-h)` on the exact same `Z` draws cancels Monte Carlo noise so `(C(S+h) - C(S-h))/(2h)` converges cleanly to exact Delta instead of pure static.',
            retestQuestion:
              'Why does `mc_call_antithetic` run ~4× faster in C++ when replacing `std::mt19937_64` with `xoshiro256**` and ziggurat normal sampling?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'qmc-final-1',
        kind: 'final_integrative',
        question:
          'You price a European call in `mc_call_antithetic` with `S0=100, K=100, T=1, r=0.05, σ=0.2` and get a result consistently `$0.80` too high even with 10M pairs, while `std_error` looks tiny (`0.003`)—what are the two likeliest mathematical bugs?',
        expectedConcepts: ['missing -0.5 sigma^2', 'missing discount', 'e^-rt', 'bias', 'ito'],
        contradictionProbe:
          'Why does a tiny `std_error = 0.003` NOT protect you from a `$0.80` error—what is the difference between variance and bias?',
        devilsAdvocateFollowup:
          'Check numerically: what is the approximate dollar bias from omitting `-0.5 * 0.04 * 1` vs omitting `e^(-0.05)` on a `~$10.45` call?',
        directExplanation:
          '`std_error` measures only variance, NEVER systematic bias! Two classic bugs give huge persistent upward bias: (1) forgetting the Itô `-0.5 * sigma^2` drift correction (`+2%` drift in `S_T`), or (2) forgetting the `e^(-rT)` discount factor (`$10.45 * (e^0.05 - 1) ≈ +$0.54` bias). Always validate against `E[e^-rT S_T] == S0` and closed-form Black-Scholes!',
        retestQuestion:
          'If a bug instead made `std_error` equal `0.000` on every run with `num_pairs = 100,000`, which line would you check first?',
      },
      {
        id: 'qmc-final-2',
        kind: 'final_integrative',
        question:
          'Can you design a CUDA port of `mc_call_antithetic` that prices 100M antithetic pairs in `<15ms`: specify RNG choice, loop optimization (eliminating one `exp`), variance accumulation, and warp/block reduction?',
        expectedConcepts: ['philox', 'welford', 'chan', 'warp_reduce_sum', 'hoist', 'divide', 'fp64'],
        contradictionProbe:
          'Remember: you need BOTH the global `mean` AND the global `std_error` across 100,000 threads—how do you merge per-thread Welford `(n, mean, m2)` tuples across warps and blocks?',
        devilsAdvocateFollowup:
          'If every thread simulates 1000 pairs and keeps `mean, m2` in registers, why should you keep `exp` / payoff math in `double` vs `float` on consumer vs datacenter GPUs?',
        directExplanation:
          'Launch a grid-stride kernel where each thread owns a `curandStatePhilox4_32_10_t`, hoists `fwd = S0 * exp(drift)`, `vol_sqrt_t`, `disc`, computes `e = exp(vol_sqrt_t * z)` once (`s_pos = fwd * e`, `s_neg = fwd / e`), tracks local Welford `(n, mean, m2)`, and reduces `(n, mean, m2)` via **Chan’s associative merge formula** using `__shfl_down_sync` and block reduction. (Use `fp32` on consumer GPUs without fast `fp64` throughput, keeping final accumulators in `fp64`.)',
        retestQuestion:
          'What happens if you accidentally forget to cast `e = exp(vol_sqrt_t * z)` to `double` on extreme `Z = 6.0, σ = 1.0, T = 10`?',
      },
    ],
  },

  // ===========================================================================
  // TRACK 6: HFT & ULTRA-LOW-LATENCY
  // ===========================================================================
  'hft-spsc-ringbuffer': {
    problemId: 'hft-spsc-ringbuffer',
    topicTitle: 'Cache-Line Aligned Lock-Free SPSC Ring Buffer (C++20)',
    coreMentalModel:
      'Isolating `head_` and `tail_` on separate 64B cache lines eliminates MESI false sharing; `release` on publishing your index paired with `acquire` on reading the peer’s guarantees zero torn reads with zero locks.',
    subskills: [
      {
        id: 'false-sharing-cache-lines',
        name: 'False Sharing & 64B Cache-Line Alignment',
        shortGoal: 'Eliminate cross-core MESI cache-line ping-ponging between producer and consumer indices.',
        diagnosticProbe: {
          id: 'hsr-fs-diag',
          kind: 'diagnostic',
          question:
            'Why does putting `alignas(64)` on both `head_` and `tail_` often make a 2-thread SPSC ring buffer 3–10× faster even though the two threads never write to the same variable?',
          expectedConcepts: ['false sharing', 'cache line', '64', 'mesi', 'invalidation', 'bounce', 'ping-pong'],
          contradictionProbe:
            'What is the smallest unit of memory coherence transferred between L1 caches of two CPU cores on x86-64?',
          devilsAdvocateFollowup:
            'Wait—look at the starter struct: `alignas(64) head_; alignas(64) tail_; std::array<T, Capacity> buffer_{};`—could `buffer_[0]` share a 64-byte cache line with `tail_`?',
          directExplanation:
            'CPU cores transfer ownership in 64-byte cache lines, not individual 8-byte integers. If `head_` and `tail_` share a cache line, every producer store invalidates the consumer’s cached line (and vice versa)—causing massive MESI ping-pong ("false sharing"). Also add `alignas(64)` on `buffer_` so `buffer_[0]` doesn’t share `tail_`’s cache line!',
          retestQuestion:
            'On Apple Silicon (ARM64 M-series), what cache-line size replaces `64` bytes (and what C++17 constant expresses it portably)?',
        },
        drills: [
          {
            id: 'hsr-fs-d1',
            kind: 'find_flaw',
            question:
              'A developer aligns `head_` to 64 bytes (`alignas(64)`) and leaves `tail_` unaligned right after it, thinking "one `alignas(64)` separates them"—why does that fail completely?',
            expectedConcepts: ['same cache line', 'offset 0', 'offset 8', 'both need', '64'],
            contradictionProbe:
              'At what byte offsets inside the struct do `head_` (8 bytes) and unaligned `tail_` (8 bytes) sit?',
            devilsAdvocateFollowup:
              'What happens if `SPSCRingBuffer` is placed at an unaligned heap address on C++11 vs C++17?',
            directExplanation:
              'Putting `alignas(64)` only on `head_` places `head_` at byte `0` and `tail_` at byte `8`—still inside the EXACT same 64-byte cache line! BOTH indices (and `buffer_`) need `alignas(64)` (and C++17 guarantees over-aligned `new`).',
            retestQuestion:
              'How many bytes of padding sit between `head_` and `tail_` when both are marked `alignas(64)`?',
          },
          {
            id: 'hsr-fs-d2',
            kind: 'predict',
            question:
              'If producer runs on core 0 and consumer runs on core 1 on a 2-socket NUMA server, how does latency differ when `head_` and `tail_` sit on core 0’s socket vs core 1’s socket?',
            expectedConcepts: ['numa', 'cross-socket', 'qpi', 'upi', 'nanosecond', 'cache miss'],
            contradictionProbe:
              'How many nanoseconds does a cross-core L1-to-L1 cache bounce take on the same socket (~30–60 ns) versus across a NUMA interconnect (~100–250 ns)?',
            devilsAdvocateFollowup:
              'Why do HFT systems pin producer and consumer to sibling physical cores on the same NUMA node (or L3 CCX) with `sched_setaffinity`?',
            directExplanation:
              'Same-die/same-CCX transfers stay ~20–60 ns; cross-socket NUMA hops jump to 100–250+ ns with high tail jitter. Pinning both threads to dedicated cores on the same socket/L3 cache (with hyperthread siblings isolated) keeps latency ultra-low and deterministic.',
            retestQuestion:
              'Why can pinning producer and consumer to two **hyperthreads** of the same physical core sometimes hurt instead of help?',
          },
        ],
      },
      {
        id: 'acquire-release-ordering',
        name: 'Acquire / Release Memory Ordering',
        shortGoal: 'Enforce exact happens-before edges with `relaxed`, `acquire`, and `release` and prove why weakening fails.',
        diagnosticProbe: {
          id: 'hsr-ar-diag',
          kind: 'diagnostic',
          question:
            'In `try_push`, why is `head_.load(memory_order_relaxed)` safe while `tail_.load(memory_order_acquire)` and `head_.store(next, memory_order_release)` are required?',
          expectedConcepts: ['sole writer', 'happens-before', 'synchronizes-with', 'torn read', 'visible', 'reorder'],
          contradictionProbe:
            'Which single thread is allowed to modify `head_`, and what prior write must become visible before the consumer observes the new `head_`?',
          devilsAdvocateFollowup:
            'What exact race occurs if you change `head_.store(next, memory_order_release)` to `memory_order_relaxed` on an ARM64 CPU (or under aggressive compiler reordering)?',
          directExplanation:
            'Only the producer writes `head_`, so reading its own index with `relaxed` sees the latest value with zero barrier. `head_.store(next, release)` prevents `buffer_[head] = item` from sinking below the index publish, pairing with the consumer’s `head_.load(acquire)` so the consumer is guaranteed to see the completed payload!',
          retestQuestion:
            'Similarly in `try_pop`, why must `tail_.store(next, memory_order_release)` be `release` (not `relaxed`) so the producer doesn’t overwrite a slot before the consumer finishes reading `out = buffer_[tail]`?',
        },
        drills: [
          {
            id: 'hsr-ar-d1',
            kind: 'find_flaw',
            question:
              'A developer publishes `head_.store(next, memory_order_release);` on the line **BEFORE** `buffer_[head] = item;`—why does this still fail even WITH `release` / `acquire`?',
            expectedConcepts: ['wrong order', 'race', 'stale', 'torn', 'before publish', 'happens-before'],
            contradictionProbe:
              'Does `memory_order_release` prevent earlier reads/writes from sinking AFTER the store, or pull LATER writes UP before the store?',
            devilsAdvocateFollowup:
              'Can you trace the exact interleaving where the consumer reads `buffer_[head]` right between those two lines?',
            directExplanation:
              '`release` creates a one-way fence only for memory operations that happen **before** it in program order. Calling `head_.store(next, release)` before writing `buffer_[head]` lets the consumer observe the new `head_` immediately and read stale/unwritten garbage!',
            retestQuestion:
              'Does `tail_.load(memory_order_acquire)` in `try_push` prevent `buffer_[head] = item` from being hoisted BEFORE checking if the buffer is full?',
          },
          {
            id: 'hsr-ar-d2',
            kind: 'explain_why',
            question:
              'Why is `memory_order_seq_cst` unnecessary overhead compared to `acquire`/`release` in `SPSCRingBuffer`?',
            expectedConcepts: ['mfence', 'store-load', 'total order', 'full barrier', 'overkill', 'x86'],
            contradictionProbe:
              'On x86-64, what extra instruction does `store(seq_cst)` emit compared to `store(release)`?',
            devilsAdvocateFollowup:
              'Why does `SPSCRingBuffer` only need pairwise producer<->consumer happens-before rather than a global total order across all stores?',
            directExplanation:
              'On x86-64, `seq_cst` stores emit a full `mfence`/`xchg` draining the store buffer (~10–20+ wasted cycles) to enforce a global store-load total order. SPSC only needs pairwise synchronization between the single producer and single consumer, which `acquire`/`release` achieves cleanly.',
            retestQuestion:
              'Why is `size_approx()` named `_approx` even though it uses `memory_order_acquire` on both `head_` and `tail_`?',
          },
        ],
      },
      {
        id: 'wraparound-and-full-empty',
        name: 'Bitmask Wraparound & Full/Empty Design',
        shortGoal: 'Verify power-of-two bitmasking, the one-slot-empty rule, and compare with monotonic indices.',
        diagnosticProbe: {
          id: 'hsr-wf-diag',
          kind: 'diagnostic',
          question:
            'In `SPSCRingBuffer<T, 8>`, why can you only store `7` items before `try_push` returns `false` (full)?',
          expectedConcepts: ['one slot empty', 'distinguish', 'head == tail', 'ambiguous', 'next == tail', 'capacity - 1'],
          contradictionProbe:
            'If you allowed pushing the 8th item so `head_` wrapped all the way around to equal `tail_`, how would you distinguish **full** from **empty**?',
          devilsAdvocateFollowup:
            'How does switching to free-running monotonic `size_t` indices (masking only when indexing `buffer_[head & kMask]`) let you use all `8` slots safely?',
          directExplanation:
            'When `head_` and `tail_` are wrapped mod `Capacity`, `head == tail` is ambiguous between empty and full. Leaving 1 slot empty resolves this (`head == tail` is empty, `(head+1)&kMask == tail` is full). Alternatively, monotonic unsigned indices compare `head - tail == Capacity` (full) vs `head == tail` (empty), using every slot!',
          retestQuestion:
            'With monotonic `std::size_t` indices, does `head - tail` stay mathematically exact even when `head` overflows past `SIZE_MAX` and wraps around to `0`?',
        },
        drills: [
          {
            id: 'hsr-wf-d1',
            kind: 'explain_why',
            question:
              'Why does `static_assert((Capacity & (Capacity - 1)) == 0)` enforce a power of 2 for `kMask = Capacity - 1`?',
            expectedConcepts: ['bitmask', 'modulo', 'division', '1 cycle', '20 cycles', 'and'],
            contradictionProbe:
              'Test `(6) & (5)` (for `Capacity = 6`): does `x & 5` equal `x % 6`?',
            devilsAdvocateFollowup:
              'What happens if someone instantiates `SPSCRingBuffer<int, 0>` without `Capacity >= 2`?',
            directExplanation:
              'Only powers of 2 have `Capacity - 1` as a contiguous mask of low 1-bits so `x & (Capacity - 1) == x % Capacity` (a 1-cycle ALU op instead of ~20-cycle integer division). `Capacity >= 2` also rejects `0` (which passes `(0 & -1) == 0`!) and `1` (zero usable slots with one-empty convention).',
            retestQuestion:
              'Can you compute `size_approx()` formula `(h - t) & kMask` when `Capacity = 8`, `h = 2`, and `t = 6` (wrapped around)?',
          },
          {
            id: 'hsr-wf-d2',
            kind: 'predict',
            question:
              'Wait—what happens in `(h - t) & kMask` inside `size_approx()` if `h = 1, t = 2` transiently because `h` was loaded slightly before `t` advanced past it?',
            expectedConcepts: ['unsigned wrap', '7', 'stale', 'capacity - 1', 'race', 'approx'],
            contradictionProbe:
              'Suppose the producer pushes 2 items (`h` goes `0->2`), `size_approx()` loads stale `h = 1`, then the consumer pops both (`t` becomes `2`)—what does `(1 - 2) & 7` evaluate to in unsigned arithmetic?',
            devilsAdvocateFollowup:
              'How does loading `t` BEFORE `h` in `size_approx()` prevent reading a future `t > h`?',
            directExplanation:
              'Reading `h = 1` before sleeping while `t` advances to `2` gives `(1 - 2) & 7 = 7` (reported completely FULL when actually EMPTY!). Reading `t` first, then `h` ensures `h >= t` modulo wrap (or a monotonic difference check).',
            retestQuestion:
              'Even loading `t` first, can `size_approx()` return a count slightly smaller than the true live count if the producer pushes right after `h` is read?',
          },
        ],
      },
      {
        id: 'x86-tso-vs-arm64-and-caching',
        name: 'x86-64 TSO vs ARM64 & Cached Peer Indices',
        shortGoal: 'Contrast hardware memory models, cache `tail_` locally to cut cache misses, and know why SPSC cannot become MPSC.',
        diagnosticProbe: {
          id: 'hsr-xt-diag',
          kind: 'diagnostic',
          question:
            'Why does the classic HFT trick of adding `cached_tail_` (producer-private) and `cached_head_` (consumer-private) cut cross-core cache-coherence traffic by up to 10×?',
          expectedConcepts: ['avoid cross-core', 'cache miss', 'only when full', 'stale safe', 'l1', 'owned'],
          contradictionProbe:
            'When the buffer is half full (`head_ - cached_tail_ < Capacity - 1`), does the producer need to read the real atomic `tail_` from the consumer’s cache line at all?',
          devilsAdvocateFollowup:
            'Is reading a slightly **stale** `cached_tail_` ever a correctness bug for the producer?',
          directExplanation:
            'A stale `cached_tail_` only underestimates free space (conservative!). The producer reads the real `tail_.load(acquire)` only when `next == cached_tail_` (appears full), keeping 90%+ of pushes entirely inside its own L1 cache line with zero cross-core invalidation!',
          retestQuestion:
            'Symmetrically, when does the consumer reload `cached_head_ = head_.load(acquire)`?',
        },
        drills: [
          {
            id: 'hsr-xt-d1',
            kind: 'explain_why',
            question:
              'Why does accidentally replacing `memory_order_acquire`/`release` with `memory_order_relaxed` pass 100% of stress tests on x86-64 yet fail sporadically on ARM64?',
            expectedConcepts: ['tso', 'strong', 'weakly ordered', 'ldar', 'stlr', 'arm64', 'compiler'],
            contradictionProbe:
              'On x86-64 Total Store Order (TSO), can hardware reorder two plain stores or two plain loads relative to each other?',
            devilsAdvocateFollowup:
              'Wait—can `memory_order_relaxed` still fail on x86-64 even with TSO hardware?',
            directExplanation:
              'x86-64 TSO enforces load-acquire and store-release in hardware (so `acquire`/`release` compile to plain `mov`s), whereas ARM64 is weakly ordered and reorders accesses unless `ldar`/`stlr` are emitted. Even on x86-64, `relaxed` lets the **compiler** hoist/sink `buffer_[head] = item` past `head_.store`!',
            retestQuestion:
              'Which exact compiler-level flag or bug can turn a "works on x86" `relaxed` ring buffer into a silent race overnight?',
          },
          {
            id: 'hsr-xt-d2',
            kind: 'find_flaw',
            question:
              'Someone spawns a **second** producer thread calling `try_push` concurrently on `SPSCRingBuffer`—what exact race destroys data?',
            expectedConcepts: ['overwrite', 'same slot', 'cas', 'fetch_add', 'two producers', 'lost update'],
            contradictionProbe:
              'If Producer A and Producer B both execute `head_.load(relaxed)` before either executes `head_.store(next, release)`, which slot of `buffer_` do they both write to?',
            devilsAdvocateFollowup:
              'Even if you replace `head_.load/store` with `head_.fetch_add(1)`, why is an MPSC ring buffer STILL broken without a per-slot sequence/ready flag?',
            directExplanation:
              'Two producers read the same `head_`, overwrite the same `buffer_[head]`, and clobber each other’s `head_` store—dropping/corrupting ticks! MPSC requires either a CAS/ticket reservation PLUS a per-slot `ready` sequence counter (Vyukov bounded MPMC queue) so the consumer doesn’t read a reserved slot before its slow producer writes it.',
            retestQuestion:
              'In `try_push(const T& item)` for large structs, how can `buffer_[head] = item` throwing an exception break `SPSCRingBuffer`—or why should `T` be `noexcept` movable/trivially copyable?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'hsr-final-1',
        kind: 'final_integrative',
        question:
          'Can you design the hottest possible `SPSCRingBuffer` push/pop path on modern x86-64 and ARM64: specify (a) exact `alignas(64)` placement including `buffer_`, (b) memory orders on every load/store, and (c) `cached_tail_` / `cached_head_` placement so NO two threads share a cache line?',
        expectedConcepts: ['alignas(64)', 'buffer_', 'cached_tail_', 'cached_head_', 'acquire', 'release', 'relaxed'],
        contradictionProbe:
          'Which thread owns `cached_tail_`—should `cached_tail_` sit on the **producer’s** cache line next to `head_`, or on the **consumer’s** cache line next to `tail_`?',
        devilsAdvocateFollowup:
          'What happens if you accidentally put `cached_tail_` next to `tail_` instead of next to `head_`?',
        directExplanation:
          'Group Producer-owned line: `alignas(64) { atomic head_; size_t cached_tail_; }`. Group Consumer-owned line: `alignas(64) { atomic tail_; size_t cached_head_; }`. Align `alignas(64) std::array<T, Capacity> buffer_`. Producer reads `head_(relaxed)`, checks `cached_tail_`, reloads `tail_(acquire)` only when appearing full, writes `buffer_[head]`, then `head_.store(next, release)` (and symmetrically for consumer).',
        retestQuestion:
          'To measure true p50/p99/p99.9 round-trip nanoseconds between two pinned cores, why do you divide the ping-pong time of 2 ring buffers by `2` instead of trusting `std::chrono::system_clock` on a single push?',
      },
      {
        id: 'hsr-final-2',
        kind: 'final_integrative',
        question:
          'Why can the `200,000`-message multithreaded stress test in `hft-spsc-ringbuffer` pass 100 times in a row on x86-64 yet still hide a latent bug that crashes on ARM64 or under ThreadSanitizer (`-fsanitize=thread`)?',
        expectedConcepts: ['tsan', 'tso', 'arm64', 'false sharing', 'relaxed', 'wrong order', 'compiler'],
        contradictionProbe:
          'Can you list two bugs that are masked by x86-64 TSO yet immediately caught by `-fsanitize=thread` or weak ARM64 ordering?',
        devilsAdvocateFollowup:
          'Wait—if ThreadSanitizer slows execution by 10×, why does it STILL find memory-order races mathematically?',
        directExplanation:
          'x86-64 TSO silently hides `memory_order_relaxed` on `head_`/`tail_` and non-atomic buffer accesses when ordering holds locally, while ARM64 reorders loads/stores freely. ThreadSanitizer tracks exact C++20 happens-before vector clocks (independent of hardware TSO) to catch missing `acquire`/`release` edges immediately.',
        retestQuestion:
          'Also check: why does spinning with `while (!ring.try_push(i)) {}` without `_mm_pause()` / `std::yield` waste execution resources on SMT cores when the ring is full?',
      },
    ],
  },

  'hft-lob-matching': {
    problemId: 'hft-lob-matching',
    topicTitle: 'L2/L3 Limit Order Book Price-Time Priority Matching Engine',
    coreMentalModel:
      'Represent prices in exact `int64_t` ticks, enforce uncrossed price-time priority matching at the maker’s resting price, preserve queue priority on partial fills, and evolve from `std::map`+`std::deque` to intrusive flat pools for O(1) sub-100ns ops.',
    subskills: [
      {
        id: 'integer-tick-representation',
        name: 'Fixed-Point Integer Tick Representation',
        shortGoal: 'Eliminate floating-point equality/key bugs by storing all prices as `int64_t` ticks.',
        diagnosticProbe: {
          id: 'hlm-it-diag',
          kind: 'diagnostic',
          question:
            'Why do production exchange matching engines strictly forbid `double` or `float` as price keys in `OrderBook`?',
          expectedConcepts: ['0.1 + 0.2', 'equality', 'rounding', 'hash', 'distinct levels', 'integer ticks'],
          contradictionProbe:
            'In IEEE-754 `double`, what does `0.1 + 0.2 == 0.3` evaluate to—and what happens to `asks_[0.3]` vs `asks_[0.1 + 0.2]`?',
          devilsAdvocateFollowup:
            'If prices are stored as `std::int64_t` ticks (say 1 tick = `$0.01` or `1e-8`), what happens if a futures/spread contract legally trades at a **negative** price (like WTI crude oil in April 2020 at `-$37.63`)?',
          directExplanation:
            'Floating-point rounding splits logically identical prices (`0.1 + 0.2 != 0.3`) into distinct map keys, breaking matching, crossing checks, and cancels! Signed `std::int64_t` ticks give exact equality, exact integer arithmetic, and even handle negative spread/oil prices cleanly.',
          retestQuestion:
            'With `int64_t` representing nanodollars (`1e-9` scale), roughly what maximum price can fit before overflowing `int64_t` (`9.2e18`)?',
        },
        drills: [
          {
            id: 'hlm-it-d1',
            kind: 'find_flaw',
            question:
              'A developer stores `price` as `std::uint64_t` (unsigned ticks) to get extra range—besides negative oil/spread prices, what subtle C++ bug appears in `best_ask() - best_bid()` if a crossed-book bug occurs?',
            expectedConcepts: ['underflow', 'wrap', 'huge positive', 'signed', 'int64_t'],
            contradictionProbe:
              'Can you evaluate `std::uint64_t(99) - std::uint64_t(100)`?',
            devilsAdvocateFollowup:
              'Also check `std::int64_t`: how many bits of signed precision do you really lose vs `uint64_t` for equities priced in cents?',
            directExplanation:
              'Unsigned subtraction underflows silently to `18446744073709551615` (`UINT64_MAX`), masking crossed-book sanity assertions and corrupting spread/imbalance signals. Signed `std::int64_t` avoids underflow and still represents prices up to `$92 quadrillion` in cents.',
            retestQuestion:
              'What exact invariant check on `best_bid()` and `best_ask()` should hold after every `add_order` call?',
          },
          {
            id: 'hlm-it-d2',
            kind: 'explain_why',
            question:
              'Why is `std::int64_t qty` (lots/shares) also safer to validate with `if (qty <= 0) return fills;` at the start of `add_order`?',
            expectedConcepts: ['negative qty', 'zero qty', 'corrupt book', 'infinite loop', 'ghost level'],
            contradictionProbe:
              'If an order with `qty == 0` slipped past validation and rested in `bids_[price]`, what would `best_bid()` report?',
            devilsAdvocateFollowup:
              'What happens if a duplicate `order_id` is passed into `add_order` without checking `index_.contains(id)`?',
            directExplanation:
              'A resting `qty == 0` order creates a ghost price level with zero liquidity that poisons `best_bid()`/`best_ask()` and causes zero-qty fills; a duplicate `order_id` overwrites `index_[id]`, making the older resting order permanently uncancellable (orphan leak!).',
            retestQuestion:
              'In `OrderBook`, what should `add_order` do if `price` crosses multiple opposite levels and still has remaining `qty > 0` after wiping out the entire opposite side?',
          },
        ],
      },
      {
        id: 'price-time-priority-and-maker-price',
        name: 'Price-Time Priority & Maker-Price Execution',
        shortGoal: 'Enforce strict FIFO matching across best opposite levels at the maker’s resting price.',
        diagnosticProbe: {
          id: 'hlm-pt-diag',
          kind: 'diagnostic',
          question:
            'A resting Sell limit order sits at `$100` (qty 5). An aggressive Buy limit order arrives at `$105` (qty 5). At what exact price does the fill execute, and why?',
          expectedConcepts: ['100', 'maker', 'resting', 'price improvement', 'fifo'],
          contradictionProbe:
            'In standard central limit order books (NASDAQ, CME, Binance), does the taker get the **maker’s** resting price or their own aggressive limit price?',
          devilsAdvocateFollowup:
            'Suppose two makers sit at `$100`: Order #2 arrived at `t=1` (qty 5) and Order #3 arrived at `t=2` (qty 7). If a Buy arrives at `$100` for qty 6, who fills first and what remains?',
          directExplanation:
            'The fill ALWAYS executes at the **maker’s** resting price (`$100`), giving the aggressive taker price improvement. At `$100`, FIFO time priority fills Order #2 completely (5) and partially fills Order #3 (1), leaving Order #3 at the front with qty `6`.',
          retestQuestion:
            'Why do bids use `std::greater<int64_t>` while asks use `std::less<int64_t>` so both access the best level via `.begin()`?',
        },
        drills: [
          {
            id: 'hlm-pt-d1',
            kind: 'find_flaw',
            question:
              'A developer writes `if (price <= level_it->first) break;` for incoming Buy orders (instead of `<`)—what exact bug happens?',
            expectedConcepts: ['equal price', 'touch', 'does not cross', 'crossed book', 'spread = 0', 'locked'],
            contradictionProbe:
              'If the best Ask is `$100` and an incoming Buy limit is `$100`, must they match immediately or both sit on the book?',
            devilsAdvocateFollowup:
              'Wait—what happens to the book invariant `best_bid < best_ask` if `<=` prevents matching at equal prices?',
            directExplanation:
              'Using `<=` stops matching when `buy_price == ask_price`, producing a **locked book** (`best_bid == best_ask == 100`) that violates strict price matching! Buy crosses whenever `price >= best_ask` (break on `price < best_ask`), and Sell crosses whenever `price <= best_bid` (break on `price > best_bid`).',
            retestQuestion:
              'Can you trace an incoming Buy limit at `$101` when asks sit at `$100 (qty 5)`, `$100 (qty 7)`, and `$101 (qty 10)` for incoming qty `15`?',
          },
          {
            id: 'hlm-pt-d2',
            kind: 'explain_why',
            question:
              'In high-frequency trading, why do traders fight over **microseconds** to be `maker_id = 2` instead of `maker_id = 3` at the exact same tick `$100`?',
            expectedConcepts: ['queue position', 'fifo', 'adverse selection', 'spread capture', 'fill probability'],
            contradictionProbe:
              'When 500 shares trade at `$100` and the queue ahead of you is 600 shares, how many shares do you earn the bid-ask spread on?',
            devilsAdvocateFollowup:
              'When you **increase** the size of a resting limit order on most FIFO exchanges, does your order keep its front-of-queue slot or move to the back?',
            directExplanation:
              'Queue position determines fill probability: being first captures the bid-ask spread on passive flow and lets you cancel before getting adversely selected by informed sweeps. On FIFO exchanges, **increasing** size (or changing price) sends you to the back of the queue, while **decreasing** size keeps your priority!',
            retestQuestion:
              'Can you contrast pure FIFO (Price-Time) priority with Pro-Rata matching (used on Eurodollar/SOFR futures) in terms of queue-position incentives?',
          },
        ],
      },
      {
        id: 'partial-fills-and-cancel-lifecycle',
        name: 'Partial Fills, Cancels & Book Invariants',
        shortGoal: 'Preserve FIFO position on partial fills, erase `index_` cleanly, and remove empty price levels.',
        diagnosticProbe: {
          id: 'hlm-pf-diag',
          kind: 'diagnostic',
          question:
            'Why must `add_order` decrement `maker.qty -= traded` **in place** at `q.front()` instead of popping and re-pushing the remainder?',
          expectedConcepts: ['queue priority', 'fifo', 'front', 'back', 'time priority'],
          contradictionProbe:
            'If Maker #2 sits ahead of Maker #3 at `$100` and gets partially filled from qty 10 down to qty 4, who must fill FIRST on the next aggressive order?',
          devilsAdvocateFollowup:
            'What happens to `index_` if you erase `maker.id` on a partial fill instead of only when `maker.qty == 0`?',
          directExplanation:
            'Popping and pushing to the back violates strict time priority by demoting the partially filled maker behind later orders! Decrementing `maker.qty` in place keeps it at `q.front()`, and `index_` must only be erased when `maker.qty == 0` so the remainder stays cancellable.',
          retestQuestion:
            'What exact bug occurs if a fully filled maker is popped from `q` WITHOUT calling `index_.erase(maker.id)`?',
        },
        drills: [
          {
            id: 'hlm-pf-d1',
            kind: 'find_flaw',
            question:
              'A developer forgets `if (q.empty()) asks_.erase(level_it);` when a price level is drained or cancelled—what breaks immediately on the next `best_ask()` and `add_order()`?',
            expectedConcepts: ['ghost level', 'empty deque', 'wrong best_ask', 'uncrossed', 'o(1)', 'stale'],
            contradictionProbe:
              'What does `asks_.begin()->first` return if the lowest ask level still exists in the map with an empty `std::deque`?',
            devilsAdvocateFollowup:
              'Even if `add_order` skips empty deques in its inner loop, how does a stale empty level silently poison spread and mid-price signals?',
            directExplanation:
              'An empty level stays at `asks_.begin()`, causing `best_ask()` to report a **ghost price** with zero liquidity (making spread/mid-price completely wrong and violating `O(1)` top-of-book access!). Always erase empty levels on both fills and cancels.',
            retestQuestion:
              'If `cancel_order(id)` is called twice with the exact same `id`, why must the second call return `false` cleanly without crashing?',
          },
          {
            id: 'hlm-pf-d2',
            kind: 'predict',
            question:
              'What happens to `OrderBook` if an aggressive incoming Sell order of qty `25` hits a single resting Buy order of qty `20` at `$99` (with no other bids)?',
            expectedConcepts: ['partial fill', '20', '99', 'rest', '5', 'best_bid nullopt', 'best_ask 98'],
            contradictionProbe:
              'How many shares trade at `$99`, what happens to `bids_`, and where does the residual `5` shares rest if the Sell limit was `$98`?',
            devilsAdvocateFollowup:
              'At what price does the residual `5` shares rest: `$99` (the trade price) or `$98` (the taker’s limit price)?',
            directExplanation:
              '20 shares fill at `$99` (maker’s price), clearing `bids_` (`best_bid()` becomes `std::nullopt`). The remaining `5` shares rest on `asks_` at the taker’s **own limit price** (`$98`), making `best_ask() == 98`!',
            retestQuestion:
              'For a **Market** order (instead of a Limit order), what happens to that residual `5` shares if the opposite book runs dry?',
          },
        ],
      },
      {
        id: 'low-latency-data-structures',
        name: 'Sub-100ns HFT Engine Data Structures',
        shortGoal: 'Identify the O(N) cancel and cache-miss bottlenecks in `std::map` + `std::deque` and design the flat intrusive alternative.',
        diagnosticProbe: {
          id: 'hlm-ll-diag',
          kind: 'diagnostic',
          question:
            'Look at the reference `OrderBook`: what is the exact worst-case time complexity of `cancel_order(id)` and why would an HFT firm reject `std::map` + `std::deque` in production?',
          expectedConcepts: ['o(n)', 'linear scan', 'heap allocation', 'pointer chasing', 'cache miss', 'intrusive'],
          contradictionProbe:
            'Look inside `cancel_order`: `index_` only stores `(Side, Price)`—how does it find order `id` inside a level containing 10,000 resting orders?',
          devilsAdvocateFollowup:
            'Even if you switch `index_` to store direct node pointers, why do `std::map` and `std::deque` still hurt p99 tail latency?',
          directExplanation:
            '`cancel_order` performs an `O(N_level)` linear scan inside `std::deque` AND `std::map`/`std::deque` heap-allocate scattered nodes that thrash L1/L2 cache with pointer chasing (and trigger malloc latency spikes!). Production engines use O(1) cancels via **intrusive doubly-linked lists** stored in a preallocated flat object pool indexed by `price - base_tick`.',
          retestQuestion:
            'Why does erasing an arbitrary middle element from a `std::deque` invalidate iterators stored in an external `unordered_map`?',
        },
        drills: [
          {
            id: 'hlm-ll-d1',
            kind: 'apply',
            question:
              'Can you design an `O(1)` cancel, `O(1)` add, and zero-malloc price level structure using a preallocated array of `OrderNode` structs with `prev` / `next` indices?',
            expectedConcepts: ['intrusive', 'doubly-linked list', 'pool', 'free list', 'unordered_map', 'flat array', 'o(1)'],
            contradictionProbe:
              'When `OrderNode` stores `prev_idx` and `next_idx` (and `PriceLevel` stores `head_idx`, `tail_idx`, `total_qty`), how many heap allocations occur during `add_order` or `cancel_order`?',
            devilsAdvocateFollowup:
              'If `std::map` is replaced by a flat array `levels[price_tick - base_tick]`, how do you quickly locate the next best bid/ask when the current best level drains to empty?',
            directExplanation:
              'Preallocate a slab pool of `OrderNode`s with a free-list (zero `new`/`delete` on the hot path!). Each `PriceLevel` holds `{head, tail, total_qty}` of an intrusive doubly-linked list, and `order_map[id]` stores the node pointer/index directly for `O(1)` unlink/cancel. A dense array + bitset (or scan of a few ticks around `best_bid`/`best_ask`) finds the next active level in nanoseconds.',
            retestQuestion:
              'Why is storing `total_qty` directly on every `PriceLevel` critical for real-time order-book imbalance `(V_bid - V_ask) / (V_bid + V_ask)`?',
          },
          {
            id: 'hlm-ll-d2',
            kind: 'explain_why',
            question:
              'Why do HFT matching engines often replace `std::unordered_map<uint64_t, Node*>` with open-addressing flat hash tables (or a flat array if order IDs are dense)?',
            expectedConcepts: ['cache miss', 'chaining', 'heap', 'open addressing', 'linear probing', 'tail latency'],
            contradictionProbe:
              'How does `std::unordered_map` handle hash collisions internally (linked-list bucket chaining -> heap allocations)?',
            devilsAdvocateFollowup:
              'What single extra danger does open addressing (linear probing) face if you run millions of inserts and cancels using tombstones?',
            directExplanation:
              '`std::unordered_map` uses heap-allocated linked-list buckets (cache misses + malloc spikes on every insert!). Flat open-addressing tables keep probes in contiguous L1 cache lines—and back-shift deletion (instead of tombstones) avoids table degradation across millions of cancels.',
            retestQuestion:
              'Can you compare the latency predictability of `std::unordered_map` rehashing during a market open spike versus a pre-sized flat hash table?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'hlm-final-1',
        kind: 'final_integrative',
        question:
          'Can you trace the exact sequence of fills, `best_bid()`, `best_ask()`, and `index_` contents for: (1) Sell id=1 @101 qty 10, (2) Sell id=2 @100 qty 5, (3) Sell id=3 @100 qty 7, (4) Buy id=4 @101 qty 15, (5) Cancel id=2, (6) Cancel id=1?',
        expectedConcepts: ['2@100x5', '3@100x7', '1@101x3', 'false', 'true', 'nullopt', 'maker price'],
        contradictionProbe:
          'After step (4), which exact order IDs remain alive in `index_` and what is the remaining qty on id=1?',
        devilsAdvocateFollowup:
          'What must step (5) `cancel_order(2)` return, and what must `best_ask()` return right after step (6)?',
        directExplanation:
          'Step (4) emits 3 fills: `(t=4, m=2, p=100, q=5)`, `(t=4, m=3, p=100, q=7)`, `(t=4, m=1, p=101, q=3)`—erasing ids 2 & 3 from `index_` and draining level `100`, leaving id=1 (qty 7) at `best_ask=101`. Step (5) `cancel_order(2)` returns `false` (already filled!). Step (6) `cancel_order(1)` returns `true`, erases level `101`, leaving `best_bid = nullopt`, `best_ask = nullopt`, and `index_` empty.',
        retestQuestion:
          'If step (4) had been `Buy id=4 @101 qty 25` instead of `15`, what would `best_bid()` and `best_ask()` equal after step (4)?',
      },
      {
        id: 'hlm-final-2',
        kind: 'final_integrative',
        question:
          'Can you explain how to upgrade `OrderBook` to handle **self-trade prevention (STP)** and **100× faster cancels** without violating FIFO priority or leaking empty price levels?',
        expectedConcepts: ['intrusive', 'client_id', 'cancel resting', 'cancel incoming', 'o(1)', 'empty level', 'free list'],
        contradictionProbe:
          'When an incoming taker matches a resting maker with the exact same `trader_id`, name the standard STP resolution policies (cancel resting, cancel incoming, cancel both)?',
        devilsAdvocateFollowup:
          'If your STP policy cancels the resting maker instead of matching, what must happen to `index_`, `total_qty`, and the empty price level?',
        directExplanation:
          'Store `trader_id` on each `OrderNode` inside a preallocated intrusive doubly-linked list + flat hash index for `O(1)` unlinks. Before generating a fill, if `incoming.trader_id == maker.trader_id`, apply the STP policy (e.g., cancel-resting: unlink maker in `O(1)`, decrement level `total_qty`, erase `index_[maker.id]`, return node to free list, and drop level if empty).',
        retestQuestion:
          'Why do exchanges mandate STP even on single-firm market-making accounts (besides avoiding wasted fees)?',
      },
    ],
  },
  ...EXTRA_GPU_SOCRATIC,
  ...EXTRA_SYS_SOCRATIC,
  ...EXTRA_QUANT_HFT_SOCRATIC,
  ...EXTRA_TT_CUDA_SOCRATIC,
  ...EXTRA_TT_TRITON_SOCRATIC,
  ...EXTRA_TT_PYTORCH_SOCRATIC,
  ...EXTRA_TT_PAYWALL_SERVING_SOCRATIC,
  ...EXTRA_TT_PAYWALL_QUANT_SOCRATIC,
  ...EXTRA_TT_PAYWALL_DEBUG_SOCRATIC,
};

// ============================================================================
// Dynamic Blueprint Synthesis for Custom Problems
// ============================================================================

function ensureQuestion(text: string): string {
  const trimmed = text.trim();
  if (!trimmed) return 'What core invariant governs this step?';
  const qIdx = trimmed.indexOf('?');
  if (qIdx !== -1) {
    return trimmed.slice(0, qIdx + 1);
  }
  const clean = trimmed.replace(/[.!;:,]+$/, '');
  return `${clean}?`;
}

function extractConcepts(...sources: string[]): string[] {
  const stop = new Set([
    'about', 'above', 'after', 'again', 'along', 'being', 'below', 'between',
    'could', 'doing', 'during', 'every', 'first', 'found', 'given', 'great',
    'having', 'inside', 'into', 'itself', 'large', 'makes', 'never', 'other',
    'should', 'since', 'small', 'still', 'their', 'there', 'these', 'thing',
    'think', 'those', 'through', 'under', 'using', 'value', 'values', 'where',
    'which', 'while', 'within', 'without', 'would', 'your', 'that', 'this',
    'with', 'from', 'have', 'been', 'will', 'what', 'when', 'each', 'only',
    'more', 'most', 'some', 'such', 'than', 'then', 'them', 'they', 'very',
    'into', 'also', 'both', 'over', 'does', 'must', 'like', 'just', 'make',
  ]);
  const tokens: string[] = [];
  for (const src of sources) {
    const matches = src.toLowerCase().match(/[a-z0-9_]{4,}/g) ?? [];
    for (const tok of matches) {
      if (!stop.has(tok) && !tokens.includes(tok)) {
        tokens.push(tok);
        if (tokens.length >= 6) return tokens;
      }
    }
  }
  const fallback = ['invariant', 'correctness', 'complexity', 'edge case', 'memory'];
  for (const fb of fallback) {
    if (tokens.length >= 4) break;
    if (!tokens.includes(fb)) tokens.push(fb);
  }
  return tokens;
}

export function getSocraticBlueprint(problem: ProblemDefinition): SocraticProblemBlueprint {
  const builtIn = SOCRATIC_BLUEPRINTS[problem.id];
  if (builtIn) return builtIn;

  const title = problem.title;
  const trackLabel = problem.track.toUpperCase();
  const f0 = problem.mathFormulas[0];
  const f1 = problem.mathFormulas[1];
  const extEntries = Object.entries(problem.extensions).filter(
    (entry): entry is [string, string] => Boolean(entry[1] && entry[1].trim())
  );
  const ext0 = extEntries[0];
  const ext1 = extEntries[1];
  const baseConcepts = extractConcepts(title, problem.tagline, problem.problemStatement, trackLabel);

  const subskills: SocraticSubskillSpec[] = [
    {
      id: 'core-invariant',
      name: 'Core Mechanism & Invariant',
      shortGoal: `State the fundamental invariant behind ${title} without hand-waving.`,
      diagnosticProbe: {
        id: `${problem.id}-s1-diag`,
        kind: 'diagnostic',
        question: ensureQuestion(
          `In ${title}, what single invariant must remain true from start to finish so the output is guaranteed exact?`
        ),
        expectedConcepts: extractConcepts(problem.tagline, problem.problemStatement, 'invariant', 'correctness'),
        contradictionProbe: ensureQuestion(
          `What is the simplest input on which violating that invariant produces an obviously wrong result?`
        ),
        devilsAdvocateFollowup: ensureQuestion(
          `Are you sure that invariant still holds when input size is 0, 1, or not evenly divisible by your block or tile size?`
        ),
        directExplanation: `${problem.tagline} Every valid implementation preserves the mapping between logical coordinates, data dependencies, and boundary guards across all input shapes.`,
        retestQuestion: ensureQuestion(
          `In one crisp sentence, how would you assert that invariant automatically inside a unit test for ${title}?`
        ),
      },
      drills: [
        {
          id: `${problem.id}-s1-d1`,
          kind: 'explain_why',
          question: ensureQuestion(
            `Why does ${title} matter in real ${trackLabel} systems compared to the naive baseline approach?`
          ),
          expectedConcepts: extractConcepts(problem.whyItMatters, problem.tagline, 'bottleneck', 'latency'),
          contradictionProbe: ensureQuestion(
            `What exact resource—memory bandwidth, cache misses, numerical range, or latency—does the naive approach waste?`
          ),
          devilsAdvocateFollowup: ensureQuestion(
            `Is there a tiny input regime where the naive baseline actually beats the optimized version of ${title}?`
          ),
          directExplanation: `${problem.whyItMatters}`,
          retestQuestion: ensureQuestion(
            `What single measurement or profiling counter would confirm you actually eliminated the naive bottleneck?`
          ),
        },
        {
          id: `${problem.id}-s1-d2`,
          kind: 'find_flaw',
          question: ensureQuestion(
            `Suppose someone claims their ${title} implementation works because it passes on a small symmetric power-of-two test—what hidden bug could still break in production?`
          ),
          expectedConcepts: ['edge case', 'bounds', 'tail', 'non-square', 'overflow', 'alignment'],
          contradictionProbe: ensureQuestion(
            `Which dangerous assumptions are accidentally satisfied whenever size is small, square, and a power of two?`
          ),
          devilsAdvocateFollowup: ensureQuestion(
            `Would that hidden bug fail loudly with a crash, or silently corrupt downstream outputs?`
          ),
          directExplanation: `Small power-of-two tests mask tail-bounds errors, integer/float overflow, stride mismatches, and non-multiple tiling bugs. Always test sizes 0, 1, primes, and large non-multiples.`,
          retestQuestion: ensureQuestion(
            `What smallest single adversarial test case would expose a hidden assumption in your own ${title} code?`
          ),
        },
      ],
    },
    {
      id: 'math-and-numerics',
      name: f0 ? f0.label : 'Mathematical Formulation',
      shortGoal: f0
        ? `Derive and verify the governing relationship: ${f0.label}.`
        : `Derive the exact equations and stability properties for ${title}.`,
      diagnosticProbe: {
        id: `${problem.id}-s2-diag`,
        kind: 'diagnostic',
        question: ensureQuestion(
          f0
            ? `In your own words, what exact quantity does "${f0.label}" relate and why must every term take that form?`
            : `What mathematical equation or recurrence governs correctness and scaling in ${title}?`
        ),
        expectedConcepts: extractConcepts(f0?.label ?? '', f0?.explanation ?? '', f0?.latex ?? '', 'formula', 'bound'),
        contradictionProbe: ensureQuestion(
          f0
            ? `If you dropped the key scaling or offset term in "${f0.label}", what happens on an extreme input?`
            : `If you evaluate your formula at an extreme or degenerate input (0, negative, or huge magnitude), what breaks first?`
        ),
        devilsAdvocateFollowup: ensureQuestion(
          `Does that mathematical identity still hold verbatim under finite-precision IEEE-754 floating point or 32-bit integers?`
        ),
        directExplanation: f0
          ? `${f0.label}: ${f0.explanation}`
          : `${problem.tagline} Checking exact edge magnitudes and finite-precision rounding prevents silent numerical drift.`,
        retestQuestion: ensureQuestion(
          f1
            ? `How does "${f1.label}" build directly on top of "${f0?.label ?? 'that base identity'}"?`
            : `How would you verify your mathematical identity numerically against a brute-force reference?`
        ),
      },
      drills: [
        {
          id: `${problem.id}-s2-d1`,
          kind: 'predict',
          question: ensureQuestion(
            `If the input magnitude or problem dimension grows by 100x, what happens first to the arithmetic or memory term in ${title}?`
          ),
          expectedConcepts: extractConcepts(f0?.explanation ?? '', f1?.explanation ?? '', 'overflow', 'scaling', 'precision'),
          contradictionProbe: ensureQuestion(
            `Check both overflow/underflow limits and asymptotic time/space complexity as N increases by 100x—which wall hits first?`
          ),
          devilsAdvocateFollowup: ensureQuestion(
            `Could switching from fp32 to fp16/bf16 (or int64 to int32) silently break your result before you ever run out of memory?`
          ),
          directExplanation: f1
            ? `${f1.label}: ${f1.explanation}`
            : `Scaling tests expose both asymptotic bottlenecks (memory vs compute) and finite-precision failures (overflow, cancellation, rounding drift).`,
          retestQuestion: ensureQuestion(
            `What exact guard or accumulator precision keeps ${title} accurate under 100x larger inputs?`
          ),
        },
        {
          id: `${problem.id}-s2-d2`,
          kind: 'apply',
          question: ensureQuestion(
            `How would you check the exact correctness of ${title} analytically or with a known closed-form boundary case?`
          ),
          expectedConcepts: ['identity', 'boundary', 'reference', 'tolerance', 'finite difference', 'conservation'],
          contradictionProbe: ensureQuestion(
            `Pick a trivial parameter value where you can compute the exact answer in your head—what should the implementation return?`
          ),
          devilsAdvocateFollowup: ensureQuestion(
            `Why can checking only a single random seed still leave a sign or factor-of-2 bug undetected?`
          ),
          directExplanation: `Validate against exact closed-form limits (zero, identity, symmetric cases) and compare randomized non-trivial inputs against an independent brute-force reference within tight floating-point tolerance.`,
          retestQuestion: ensureQuestion(
            `What relative vs absolute tolerance makes sense when verifying outputs across both tiny (1e-6) and huge (1e4) magnitudes?`
          ),
        },
      ],
    },
    {
      id: 'hardware-and-performance',
      name: 'Systems & Bottleneck Analysis',
      shortGoal: `Identify whether ${title} is bound by bandwidth, cache/SRAM, synchronization, or compute.`,
      diagnosticProbe: {
        id: `${problem.id}-s3-diag`,
        kind: 'diagnostic',
        question: ensureQuestion(
          `In ${title}, what is the single dominant hardware bottleneck—global memory bandwidth, cache/bank conflicts, synchronization, or ALU compute?`
        ),
        expectedConcepts: extractConcepts(problem.scene3D.title, problem.scene3D.subtitle, 'bandwidth', 'cache', 'latency'),
        contradictionProbe: ensureQuestion(
          `Estimate the ratio of useful arithmetic operations to bytes moved across slow memory for ${title}—does it look memory-bound or compute-bound?`
        ),
        devilsAdvocateFollowup: ensureQuestion(
          `If you somehow made the CPU/GPU ALU infinitely fast tomorrow, roughly how much faster would ${title} actually run?`
        ),
        directExplanation: `${problem.scene3D.title}: ${problem.scene3D.subtitle} Identifying the roofline bottleneck tells you whether to optimize data layout, fusion, tiling, or parallelism.`,
        retestQuestion: ensureQuestion(
          `What single code change gives the biggest speedup once you know that dominant bottleneck?`
        ),
      },
      drills: [
        {
          id: `${problem.id}-s3-d1`,
          kind: 'explain_why',
          question: ensureQuestion(
            `How does data layout (contiguity, padding, or alignment) affect the hot-path latency or throughput of ${title}?`
          ),
          expectedConcepts: ['cache line', 'coalesc', 'stride', 'alignment', 'padding', 'locality'],
          contradictionProbe: ensureQuestion(
            `When the hot loop steps from iteration k to iteration k+1, how many bytes apart are the two accessed memory addresses?`
          ),
          devilsAdvocateFollowup: ensureQuestion(
            `What happens when you double the problem stride to an exact large power of two?`
          ),
          directExplanation: `Contiguous unit-stride access exploits full 64B CPU cache lines and 128B GPU warp sectors while avoiding bank conflicts, false sharing, and hardware prefetcher stalls.`,
          retestQuestion: ensureQuestion(
            `Describe one concrete layout transformation (AoS→SoA, padding, transpose, or tiling) tailored to ${title}?`
          ),
        },
        {
          id: `${problem.id}-s3-d2`,
          kind: 'find_flaw',
          question: ensureQuestion(
            `If an optimization for ${title} removes a guard, barrier, or precision cast to gain 10% speed, what failure mode should you expect under stress?`
          ),
          expectedConcepts: ['race', 'deadlock', 'overflow', 'corrupt', 'undefined', 'edge case'],
          contradictionProbe: ensureQuestion(
            `Could that removed safeguard be protecting a rare race condition, partial tile, or extreme numeric value?`
          ),
          devilsAdvocateFollowup: ensureQuestion(
            `How would you retain the 10% speedup on the common path WITHOUT sacrificing safety on the edge path?`
          ),
          directExplanation: `Never delete correctness guards blindly; instead hoist checks outside the hot loop, specialize aligned/divisible fast paths, or use safe primitives (atomics, masks, acquire/release) with minimal overhead.`,
          retestQuestion: ensureQuestion(
            `Which sanitizer or profiler tool would catch that regression before it ships?`
          ),
        },
      ],
    },
    {
      id: 'extensions-and-edge-cases',
      name: 'Edge Cases & Cross-Domain Transfer',
      shortGoal: `Handle adversarial boundary cases and connect ${title} to adjacent quant, HFT, or math domains.`,
      diagnosticProbe: {
        id: `${problem.id}-s4-diag`,
        kind: 'diagnostic',
        question: ensureQuestion(
          ext0
            ? `How does the core pattern from ${title} transfer directly to the ${ext0[0].toUpperCase()} domain?`
            : `What adjacent systems problem reuses the exact same core mental model as ${title}?`
        ),
        expectedConcepts: extractConcepts(ext0?.[1] ?? '', ext1?.[1] ?? '', 'reuse', 'transfer', 'pattern'),
        contradictionProbe: ensureQuestion(
          `Strip away the variable names in ${title}—what abstract dataflow or mathematical primitive remains?`
        ),
        devilsAdvocateFollowup: ensureQuestion(
          `What single constraint changes when you port that exact primitive to ${ext0 ? ext0[0].toUpperCase() : 'a stricter latency or precision target'}?`
        ),
        directExplanation: ext0
          ? `${ext0[0].toUpperCase()} extension: ${ext0[1]}`
          : `Core ${trackLabel} primitives (tiling, online merging, cache alignment, exact invariants) reappear across ML kernels, quant pricing, and low-latency engines.`,
        retestQuestion: ensureQuestion(
          ext1
            ? `Now adapt that same primitive to ${ext1[0].toUpperCase()}—what becomes the new primary tradeoff?`
            : `What new test case would you add if this primitive moved to strict real-time production?`
        ),
      },
      drills: [
        {
          id: `${problem.id}-s4-d1`,
          kind: 'apply',
          question: ensureQuestion(
            `Suppose ${title} must handle streaming or arbitrarily large inputs that exceed cache/SRAM capacity—what minimal redesign keeps it correct?`
          ),
          expectedConcepts: ['chunk', 'tile', 'online', 'streaming', 'two-pass', 'bounded memory'],
          contradictionProbe: ensureQuestion(
            `What is the smallest summary state you must carry from chunk t to chunk t+1 without keeping all past inputs?`
          ),
          devilsAdvocateFollowup: ensureQuestion(
            `Is your cross-chunk merge operation associative so multiple workers can process chunks in parallel?`
          ),
          directExplanation: `Partition oversized inputs into fixed cache-sized tiles and either merge associative per-tile summaries in a tree or run a bounded-memory streaming pass.`,
          retestQuestion: ensureQuestion(
            `What identity value initializes the accumulator before the very first chunk arrives?`
          ),
        },
        {
          id: `${problem.id}-s4-d2`,
          kind: 'predict',
          question: ensureQuestion(
            `If you feed an adversarial degenerate input (empty, all zeros, duplicate values, or extreme outlier) into ${title}, which line in your design breaks first?`
          ),
          expectedConcepts: ['empty', 'zero', 'outlier', 'nan', 'guard', 'division'],
          contradictionProbe: ensureQuestion(
            `Trace the first division, index calculation, subtraction, or loop boundary on an empty or all-zero input.`
          ),
          devilsAdvocateFollowup: ensureQuestion(
            `Should that degenerate input return a neutral identity value, clamp safely, or fail fast with an explicit error?`
          ),
          directExplanation: `Explicitly auditing empty inputs, zero denominators, extreme magnitudes, and boundary indices eliminates 90% of production crashes before code reaches real traffic.`,
          retestQuestion: ensureQuestion(
            `Which single precondition check at the entry point of ${title} blocks the worst failure mode?`
          ),
        },
      ],
    },
  ];

  return {
    problemId: problem.id,
    topicTitle: title,
    coreMentalModel: `${problem.tagline} ${problem.whyItMatters}`.trim(),
    subskills,
    finalAssessment: [
      {
        id: `${problem.id}-final-1`,
        kind: 'final_integrative',
        question: ensureQuestion(
          `Walk through ${title} end-to-end on a nasty non-multiple edge input—naming (a) the core invariant, (b) the main numerical or memory hazard, and (c) your exact performance bottleneck.`
        ),
        expectedConcepts: baseConcepts,
        contradictionProbe: ensureQuestion(
          `Which part of your walkthrough breaks if the input is simultaneously huge AND contains an extreme outlier or partial tail?`
        ),
        devilsAdvocateFollowup: ensureQuestion(
          `If a reviewer gave you only one extra metric to verify your solution in production, which metric would you pick?`
        ),
        directExplanation: `${problem.tagline} Mastery means preserving the exact invariant on partial/extreme inputs while addressing the primary ${trackLabel} hardware or numerical bottleneck.`,
        retestQuestion: ensureQuestion(
          `Summarize the single biggest mistake engineers make when implementing ${title} for the first time?`
        ),
      },
      {
        id: `${problem.id}-final-2`,
        kind: 'final_integrative',
        question: ensureQuestion(
          ext0
            ? `How would you redesign ${title} if deployed under ${ext0[0].toUpperCase()} constraints without losing mathematical exactness?`
            : `If latency and memory budgets for ${title} were both cut in half tomorrow, which optimization would you apply first without sacrificing correctness?`
        ),
        expectedConcepts: extractConcepts(ext0?.[1] ?? '', problem.whyItMatters, 'tradeoff', 'fusion', 'memory', 'latency'),
        contradictionProbe: ensureQuestion(
          `Which intermediate allocation, redundant pass, or synchronization barrier can be eliminated while preserving identical outputs?`
        ),
        devilsAdvocateFollowup: ensureQuestion(
          `What hidden cost does your proposed redesign introduce (e.g., code complexity, compile time, or precision sensitivity)?`
        ),
        directExplanation: ext0
          ? `${ext0[1]} Always benchmark against the exact bottleneck and retain a reference correctness check.`
          : `Focus first on removing redundant memory round-trips, unnecessary allocations, or avoidable synchronization while verifying against an independent reference.`,
        retestQuestion: ensureQuestion(
          `How would you prove experimentally that your redesign stayed numerically faithful across edge cases?`
        ),
      },
    ],
  };
}

// ============================================================================
// Jane Street ASCII Skill Map Renderer
// ============================================================================

export function renderAsciiSkillMap(
  topicTitle: string,
  subskills: SocraticSubskillState[],
  activeSubskillId: string | null,
  targetLevel: 4 | 5 = 4
): string {
  const SOLID = '\u2588'; // █
  const LIGHT = '\u2591'; // ░
  const clampLevel = (lvl: number): number => Math.max(0, Math.min(5, Math.round(lvl)));

  if (subskills.length === 0) {
    return [
      `Skill Map — ${topicTitle}`,
      `Overall: ${LIGHT.repeat(20)} 0% (target ${targetLevel}/5)`,
      '',
      '(no subskills initialized)',
    ].join('\n');
  }

  const totalLevels = subskills.reduce((acc, s) => acc + clampLevel(s.level), 0);
  const maxTotal = subskills.length * 5;
  const pct = Math.round((totalLevels / maxTotal) * 100);
  const overallFilled = Math.round((pct / 100) * 20);
  const overallBar = `${SOLID.repeat(overallFilled)}${LIGHT.repeat(20 - overallFilled)}`;

  const maxNameLen = Math.min(34, Math.max(...subskills.map((s) => s.name.length), 12));

  const lines: string[] = [
    `Skill Map — ${topicTitle}`,
    `Overall: ${overallBar} ${pct}% (target ${targetLevel}/5)`,
    '',
  ];

  for (const s of subskills) {
    const lvl = clampLevel(s.level);
    const bar = `${SOLID.repeat(lvl)}${LIGHT.repeat(5 - lvl)}`;
    const label =
      s.name.length > maxNameLen ? `${s.name.slice(0, maxNameLen - 1)}…` : s.name.padEnd(maxNameLen);
    const flags: string[] = [];
    if (lvl >= targetLevel) flags.push('* independent');
    if (s.id === activeSubskillId) flags.push('<- current focus');
    const suffix = flags.length > 0 ? ` ${flags.join(' ')}` : '';
    lines.push(`• ${label}  ${bar} ${lvl}/5${suffix}`);
  }

  return lines.join('\n');
}

// ============================================================================
// Jane Street Compact State Serialization / Parsing (save state / resume from:)
// ============================================================================

export function serializeSocraticState(
  topicTitle: string,
  problemId: string,
  phase: SocraticPhase,
  targetLevel: 4 | 5,
  subskills: SocraticSubskillState[],
  misconceptions: string[]
): string {
  const clampLevel = (lvl: number): number => Math.max(0, Math.min(5, Math.round(lvl)));
  const lines: string[] = [
    'resume from:',
    `problem: ${problemId}`,
    `topic: ${topicTitle}`,
    `phase: ${phase}`,
    `target: ${targetLevel}`,
    'skills:',
    ...subskills.map(
      (s) =>
        `- ${s.id}: ${clampLevel(s.level)}/5 (checks=${Math.max(0, Math.floor(s.checksPassed))}, turn=${Math.max(0, Math.floor(s.lastTestedTurn))})`
    ),
  ];

  const cleanMisconceptions = misconceptions.map((m) => m.trim()).filter(Boolean);
  if (cleanMisconceptions.length === 0) {
    lines.push('misconceptions: none');
  } else {
    lines.push('misconceptions:');
    for (const m of cleanMisconceptions) {
      lines.push(`- ${m}`);
    }
  }

  return lines.join('\n');
}

export function parseSocraticState(
  raw: string,
  fallbackSubskills: SocraticSubskillState[]
): {
  phase: SocraticPhase;
  targetLevel: 4 | 5;
  subskills: SocraticSubskillState[];
  misconceptions: string[];
} | null {
  if (!raw || !raw.trim()) return null;

  const trimmed = raw.trim();
  const hasResumeMarker = /resume\s+from\s*:/i.test(trimmed);
  const hasStructuredKeys = /(?:^|\n)\s*(?:phase|target|skills)\s*:/i.test(trimmed);
  if (!hasResumeMarker && !hasStructuredKeys) return null;

  const lines = trimmed.split(/\r?\n/);

  let phase: SocraticPhase = 'loop';
  let targetLevel: 4 | 5 = 4;
  let section: 'header' | 'skills' | 'misconceptions' = 'header';
  let recognizedField = false;

  const updatedSubskills: SocraticSubskillState[] = fallbackSubskills.map((s) => ({ ...s }));
  const byId = new Map<string, SocraticSubskillState>(
    updatedSubskills.map((s) => [s.id.toLowerCase(), s])
  );
  const byName = new Map<string, SocraticSubskillState>(
    updatedSubskills.map((s) => [s.name.toLowerCase(), s])
  );
  const misconceptions: string[] = [];

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || /^resume\s+from\s*:?$/i.test(line)) continue;

    // Handle inline "resume from: phase: ..." on first line
    const normalized = line.replace(/^resume\s+from\s*:\s*/i, '');
    if (!normalized) continue;

    const phaseMatch = normalized.match(/^phase\s*:\s*([a-z_]+)$/i);
    if (phaseMatch) {
      const candidate = phaseMatch[1].toLowerCase() as SocraticPhase;
      if (VALID_PHASES.has(candidate)) {
        phase = candidate;
        recognizedField = true;
      }
      section = 'header';
      continue;
    }

    const targetMatch = normalized.match(/^target(?:\s+level)?\s*:\s*([45])(?:\s*\/\s*5)?$/i);
    if (targetMatch) {
      targetLevel = targetMatch[1] === '5' ? 5 : 4;
      recognizedField = true;
      section = 'header';
      continue;
    }

    if (/^(?:problem|topic)\s*:/i.test(normalized)) {
      recognizedField = true;
      section = 'header';
      continue;
    }

    if (/^skills?\s*:\s*$/i.test(normalized)) {
      section = 'skills';
      recognizedField = true;
      continue;
    }

    const miscInline = normalized.match(/^misconceptions?\s*:\s*(.*)$/i);
    if (miscInline) {
      recognizedField = true;
      const rest = miscInline[1].trim();
      if (rest && !/^\(?none\)?$/i.test(rest)) {
        misconceptions.push(rest);
      }
      section = 'misconceptions';
      continue;
    }

    if (section === 'skills' || /^[-•*]\s*[^:]+:\s*[0-5]\s*\/\s*5/.test(normalized)) {
      const skillMatch = normalized.match(
        /^[-•*]?\s*([^:]+?)\s*:\s*([0-5])(?:\s*\/\s*5)?(?:\s*\(([^)]*)\))?/i
      );
      if (skillMatch) {
        const key = skillMatch[1].trim().toLowerCase();
        const lvl = Math.max(0, Math.min(5, Number(skillMatch[2])));
        const meta = skillMatch[3] ?? '';
        const target = byId.get(key) ?? byName.get(key);
        if (target) {
          target.level = lvl;
          const checksMatch = meta.match(/checks?\s*=\s*(\d+)/i);
          if (checksMatch) target.checksPassed = Math.max(0, Number(checksMatch[1]));
          const turnMatch = meta.match(/turn\s*=\s*(\d+)/i);
          if (turnMatch) target.lastTestedTurn = Math.max(0, Number(turnMatch[1]));
          recognizedField = true;
        }
      }
      continue;
    }

    if (section === 'misconceptions') {
      const item = normalized.replace(/^[-•*]\s*/, '').trim();
      if (item && !/^\(?none\)?$/i.test(item)) {
        misconceptions.push(item);
        recognizedField = true;
      }
    }
  }

  if (!recognizedField) return null;

  return {
    phase,
    targetLevel,
    subskills: updatedSubskills,
    misconceptions,
  };
}


