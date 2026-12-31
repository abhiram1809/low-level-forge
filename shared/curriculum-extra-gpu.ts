import type { ProblemDefinition } from './types.ts';

export const EXTRA_GPU_PROBLEMS: ProblemDefinition[] = [
  // ===========================================================================
  // EXTRA CUDA KERNELS (5 problems: Tiers 2 -> 5)
  // ===========================================================================
  {
    id: 'cuda-2d-stencil',
    slug: 'cuda-2d-stencil',
    title: '2D 5-Point Stencil & Halo Loading in Shared Memory',
    track: 'cuda',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 30,
    prerequisites: ['cuda-vec-add'],
    tagline: 'Stage an interior tile plus a 1-cell halo apron in __shared__ memory to cut global reads by ~4x.',
    problemStatement:
      'Implement a CUDA kernel `stencil_2d_kernel` that computes a 2D 5-point stencil (center plus north, south, east, west neighbors) ' +
      'with coefficients `c_center` and `c_neighbor` over a `height x width` row-major grid. ' +
      'Each `TILE x TILE` (16×16) thread block allocates a padded shared-memory tile `[TILE + 2 * HALO][TILE + 2 * HALO]` (`HALO = 1`), ' +
      'loads its interior elements and the 1-cell halo border with zero-padding at global image boundaries, calls `__syncthreads()`, ' +
      'and computes the 5-point weighted sum directly from shared memory.',
    whyItMatters:
      'Finite-difference PDE solvers (Black-Scholes Crank-Nicolson / ADI grids), image convolutions, and cellular simulations ' +
      'are dominated by overlapping neighbor reads. Halo staging turns 5 global reads per output pixel into ~1.25 amortized reads.',
    mathFormulas: [
      {
        label: '2D 5-Point Stencil Operator',
        latex: 'y_{r,c} = \\alpha x_{r,c} + \\beta \\left(x_{r-1,c} + x_{r+1,c} + x_{r,c-1} + x_{r,c+1}\\right)',
        explanation: 'Computes the weighted discrete Laplacian/diffusion update from each cell and its 4 cardinal neighbors.',
      },
      {
        label: 'Halo Tile Dimensions',
        latex: 'S = (T + 2H)^2 = (16 + 2)^2 = 324 \\text{ floats vs. } 5 \\cdot 16^2 = 1280 \\text{ uncached reads}',
        explanation: 'Loading a 1-cell halo apron once per block yields a ~3.95x reduction in global memory load traffic (before L1 reuse).',
      },
    ],
    scene3D: {
      type: 'thread-grid-3d',
      title: '2D Stencil Tile & Halo Apron',
      subtitle: '16x16 active interior threads flanked by a 1-cell ghost border in shared memory.',
      defaultParams: { blocks: 4, threadsPerBlock: 16, arrayLength: 256 },
      annotations: [
        { label: 'Interior Tile (16×16)', detail: 'Each thread loads one pixel into tile[ty + 1][tx + 1]', color: '#22c55e' },
        { label: '1-Cell Halo Border', detail: 'Edge threads populate north, south, east, and west ghost cells', color: '#f59e0b' },
        { label: '__syncthreads()', detail: 'Ensures halo border is visible before 5-point stencil reads', color: '#38bdf8' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>

constexpr int TILE = 16;
constexpr int HALO = 1;

__device__ __forceinline__ float load_zero_padded(const float* __restrict__ in,
                                                  int r, int c,
                                                  int height, int width) {
    return (r >= 0 && r < height && c >= 0 && c < width) ? in[r * width + c] : 0.0f;
}

__global__ void stencil_2d_kernel(const float* __restrict__ in,
                                  float* __restrict__ out,
                                  int height,
                                  int width,
                                  float c_center,
                                  float c_neighbor) {
    // TODO: Declare padded 2D shared-memory tile covering interior + halo border on all 4 sides

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int sx = tx + HALO;
    int sy = ty + HALO;
    int gx = blockIdx.x * TILE + tx;
    int gy = blockIdx.y * TILE + ty;

    // TODO: Load interior element tile[sy][sx] using load_zero_padded
    // TODO: Load 1-cell halo border when tx/ty are on block edges (0 or TILE - 1)

    // TODO: Synchronize threads before reading neighbors from shared memory

    if (gx < width && gy < height) {
        // TODO: Compute 5-point stencil from tile[sy][sx] and its 4 neighbors
        out[gy * width + gx] = 0.0f;
    }
}
`,
    referenceSolution: `#include <cuda_runtime.h>

constexpr int TILE = 16;
constexpr int HALO = 1;

__device__ __forceinline__ float load_zero_padded(const float* __restrict__ in,
                                                  int r, int c,
                                                  int height, int width) {
    return (r >= 0 && r < height && c >= 0 && c < width) ? in[r * width + c] : 0.0f;
}

__global__ void stencil_2d_kernel(const float* __restrict__ in,
                                  float* __restrict__ out,
                                  int height,
                                  int width,
                                  float c_center,
                                  float c_neighbor) {
    __shared__ float tile[TILE + 2 * HALO][TILE + 2 * HALO];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int sx = tx + HALO;
    int sy = ty + HALO;
    int gx = blockIdx.x * TILE + tx;
    int gy = blockIdx.y * TILE + ty;

    tile[sy][sx] = load_zero_padded(in, gy, gx, height, width);

    if (tx == 0) {
        tile[sy][0] = load_zero_padded(in, gy, gx - 1, height, width);
    }
    if (tx == TILE - 1) {
        tile[sy][TILE + 1] = load_zero_padded(in, gy, gx + 1, height, width);
    }
    if (ty == 0) {
        tile[0][sx] = load_zero_padded(in, gy - 1, gx, height, width);
    }
    if (ty == TILE - 1) {
        tile[TILE + 1][sx] = load_zero_padded(in, gy + 1, gx, height, width);
    }

    __syncthreads();

    if (gx < width && gy < height) {
        float neighbors = tile[sy - 1][sx] + tile[sy + 1][sx] +
                          tile[sy][sx - 1] + tile[sy][sx + 1];
        out[gy * width + gx] = c_center * tile[sy][sx] + c_neighbor * neighbors;
    }
}
`,
    hints: [
      'Allocate `__shared__ float tile[TILE + 2 * HALO][TILE + 2 * HALO];` and index the interior at `[ty + HALO][tx + HALO]`.',
      'Have boundary threads (`tx == 0`, `tx == TILE - 1`, `ty == 0`, `ty == TILE - 1`) fill the 4 ghost edges via `load_zero_padded`, while still letting ALL threads load their interior slot so right/bottom borders of partial blocks stay zeroed.',
      'Place `__syncthreads();` after all halo writes and before any thread reads `tile[sy ± 1][sx]` or `tile[sy][sx ± 1]`.',
    ],
    testCases: [
      {
        id: 'stencil-smem-halo-alloc',
        name: 'Shared-memory halo tile allocation',
        description: 'Declares __shared__ 2D array sized [TILE + 2 * HALO][TILE + 2 * HALO].',
        requiredPatterns: ['__shared__', 'TILE\\s*\\+\\s*2\\s*\\*\\s*HALO'],
      },
      {
        id: 'stencil-halo-loads',
        name: 'Interior & 4-edge halo loading',
        description: 'Loads interior slot plus left, right, top, and bottom halo borders.',
        requiredPatterns: ['tile\\[sy\\]\\[sx\\]\\s*=', 'tx\\s*==\\s*0', 'tx\\s*==\\s*TILE\\s*-\\s*1', 'ty\\s*==\\s*0', 'ty\\s*==\\s*TILE\\s*-\\s*1'],
      },
      {
        id: 'stencil-sync-compute',
        name: 'Barrier sync & 5-point stencil update',
        description: 'Synchronizes with __syncthreads(), sums all 4 neighbors from tile, and removes TODOs.',
        requiredPatterns: ['__syncthreads\\s*\\(\\s*\\)', 'tile\\[sy\\s*-\\s*1\\]\\[sx\\]', 'tile\\[sy\\s*\\+\\s*1\\]\\[sx\\]', 'tile\\[sy\\]\\[sx\\s*-\\s*1\\]', 'tile\\[sy\\]\\[sx\\s*\\+\\s*1\\]'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Finite-difference American option PDE grids apply this exact 5-point (or 9-point cross-term) stencil across spot and volatility dimensions.',
      hft: 'Use temporal blocking (loading a 2-cell halo to compute 2 time steps in registers) to trade extra shared memory for halved HBM traffic.',
      math: 'Analyze the von Neumann stability condition for explicit 2D heat diffusion: `c_neighbor = D * dt / dx^2 <= 0.25`.',
    },
  },
  {
    id: 'cuda-prefix-scan',
    slug: 'cuda-prefix-scan',
    title: 'Blelloch Work-Efficient Exclusive Prefix Sum (Scan)',
    track: 'cuda',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 40,
    prerequisites: ['cuda-warp-reduce'],
    tagline: 'Implement O(N) work Blelloch up-sweep and down-sweep exclusive scan in shared memory.',
    problemStatement:
      'Implement a CUDA kernel `blelloch_scan_kernel` that computes the exclusive prefix sum `out[i] = sum_{j < i} in[j]` ' +
      'for up to `SECTION = 2 * BLOCK_SIZE` (512) floats inside one thread block. ' +
      'Load two elements per thread into `__shared__ float temp[SECTION]`, run the up-sweep (reduce) binary tree phase, ' +
      'clear the root `temp[SECTION - 1] = 0.0f`, execute the down-sweep propagation phase with swap-and-add, ' +
      'synchronize, and write back guarded results to `out`.',
    whyItMatters:
      'Parallel prefix scan is the Swiss-army primitive of GPU algorithms: stream compaction, radix sort, sparse CSR row pointers, ' +
      'and cumulative distribution inversion in Monte Carlo engines all reduce directly to exclusive scan.',
    mathFormulas: [
      {
        label: 'Exclusive Prefix Sum Definition',
        latex: 'y_i = \\bigoplus_{j=0}^{i-1} x_j, \\quad y_0 = 0',
        explanation: 'Each output stores the associative sum of all strictly preceding input elements.',
      },
      {
        label: 'Blelloch Work & Depth Bounds',
        latex: 'W(N) = 2(N - 1) = O(N), \\quad D(N) = 2 \\log_2 N = O(\\log N)',
        explanation: 'Unlike Hillis-Steele O(N log N) work, Blelloch achieves linear total additions while preserving logarithmic parallel depth.',
      },
      {
        label: 'Tree Node Index Stride',
        latex: 'a_i = \\text{offset} \\cdot (2t + 1) - 1, \\quad b_i = \\text{offset} \\cdot (2t + 2) - 1',
        explanation: 'Addresses the left and right child indices of each active node at tree depth stride offset.',
      },
    ],
    scene3D: {
      type: 'warp-reduction-3d',
      title: 'Blelloch Up-Sweep & Down-Sweep Tree',
      subtitle: 'Balanced binary tree reduces totals to the root, zeroes it, and pushes partial prefixes down.',
      defaultParams: { elements: 16, activeStep: 2 },
      annotations: [
        { label: 'Up-Sweep (Reduce)', detail: 'Right child accumulates left + right across log2(N) steps', color: '#22c55e' },
        { label: 'Clear Root (temp[N-1]=0)', detail: 'Seeds the exclusive scan identity at the top of the tree', color: '#f59e0b' },
        { label: 'Down-Sweep (Propagate)', detail: 'Left gets parent; right gets parent + old left', color: '#a855f7' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>

constexpr int BLOCK_SIZE = 256;
constexpr int SECTION = 2 * BLOCK_SIZE;

__global__ void blelloch_scan_kernel(const float* __restrict__ in,
                                     float* __restrict__ out,
                                     int n) {
    __shared__ float temp[SECTION];
    int tid = threadIdx.x;
    int base = blockIdx.x * SECTION;

    int i0 = base + 2 * tid;
    int i1 = i0 + 1;
    temp[2 * tid] = (i0 < n) ? in[i0] : 0.0f;
    temp[2 * tid + 1] = (i1 < n) ? in[i1] : 0.0f;

    int offset = 1;
    // TODO: Up-sweep (reduce) phase: halve d from SECTION >> 1 down to 1, doubling offset
    for (int d = SECTION >> 1; d > 0; d >>= 1) {
        __syncthreads();
        // TODO: Compute ai, bi and add temp[ai] into temp[bi] when tid < d
        offset <<= 1;
    }

    // TODO: Clear the root element temp[SECTION - 1] = 0.0f on thread 0

    // TODO: Down-sweep phase: double d from 1 while d < SECTION, halving offset
    //       Swap temp[ai] and temp[bi], adding old temp[ai] into temp[bi]

    __syncthreads();
    if (i0 < n) out[i0] = temp[2 * tid];
    if (i1 < n) out[i1] = temp[2 * tid + 1];
}
`,
    referenceSolution: `#include <cuda_runtime.h>

constexpr int BLOCK_SIZE = 256;
constexpr int SECTION = 2 * BLOCK_SIZE;

__global__ void blelloch_scan_kernel(const float* __restrict__ in,
                                     float* __restrict__ out,
                                     int n) {
    __shared__ float temp[SECTION];
    int tid = threadIdx.x;
    int base = blockIdx.x * SECTION;

    int i0 = base + 2 * tid;
    int i1 = i0 + 1;
    temp[2 * tid] = (i0 < n) ? in[i0] : 0.0f;
    temp[2 * tid + 1] = (i1 < n) ? in[i1] : 0.0f;

    int offset = 1;
    for (int d = SECTION >> 1; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            temp[bi] += temp[ai];
        }
        offset <<= 1;
    }

    if (tid == 0) {
        temp[SECTION - 1] = 0.0f;
    }

    for (int d = 1; d < SECTION; d <<= 1) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            float t = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] += t;
        }
    }

    __syncthreads();
    if (i0 < n) out[i0] = temp[2 * tid];
    if (i1 < n) out[i1] = temp[2 * tid + 1];
}
`,
    hints: [
      'In both tree phases, compute `ai = offset * (2 * tid + 1) - 1` and `bi = offset * (2 * tid + 2) - 1` inside `if (tid < d)`.',
      'Right after the up-sweep finishes, thread 0 sets `temp[SECTION - 1] = 0.0f` before entering the down-sweep.',
      'In the down-sweep, halve `offset >>= 1` before `__syncthreads()`, then perform the three-line swap-add: `t = temp[ai]; temp[ai] = temp[bi]; temp[bi] += t;`.',
    ],
    testCases: [
      {
        id: 'scan-upsweep',
        name: 'Up-sweep reduction phase',
        description: 'Computes ai/bi tree indices and accumulates temp[bi] += temp[ai].',
        requiredPatterns: ['offset\\s*\\*\\s*\\(\\s*2\\s*\\*\\s*tid\\s*\\+\\s*1\\s*\\)\\s*-\\s*1', 'temp\\[bi\\]\\s*\\+=\\s*temp\\[ai\\]'],
      },
      {
        id: 'scan-clear-root',
        name: 'Root identity reset',
        description: 'Thread 0 clears temp[SECTION - 1] to 0.0f before down-sweep.',
        requiredPatterns: ['if\\s*\\(\\s*tid\\s*==\\s*0\\s*\\)', 'temp\\[SECTION\\s*-\\s*1\\]\\s*=\\s*0\\.0f'],
      },
      {
        id: 'scan-downsweep',
        name: 'Down-sweep swap-and-add & clean code',
        description: 'Halves offset, swaps temp[ai] and temp[bi], adds saved t, and removes TODOs.',
        requiredPatterns: ['offset\\s*>>=\\s*1', 'temp\\[ai\\]\\s*=\\s*temp\\[bi\\]', 'temp\\[bi\\]\\s*\\+=\\s*t'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Build empirical cumulative distribution functions (CDFs) and importance-sampling alias tables directly on GPU via exclusive scan.',
      hft: 'Use stream compaction (predicate flags + exclusive scan + scatter) to filter active order-book symbols in a single GPU pass.',
      math: 'Add bank-conflict-free padding macro `CONFLICT_FREE_OFFSET(n) ((n) >> 5)` to eliminate power-of-two shared memory conflicts at large offsets.',
    },
  },
  {
    id: 'cuda-histogram-atomics',
    slug: 'cuda-histogram-atomics',
    title: 'Privatized Shared-Memory Histogram & Atomic Contention Reduction',
    track: 'cuda',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 35,
    prerequisites: ['cuda-coalesced-transpose'],
    tagline: 'Eliminate global atomic serialization by accumulating into per-block __shared__ bins first.',
    problemStatement:
      'Implement `histogram_privatized_kernel` to count occurrences of integer values in `[0, NUM_BINS)` (`NUM_BINS = 256`) ' +
      'across an array of length `n`. Allocate a per-block `__shared__ unsigned int local_hist[NUM_BINS]`, zero-initialize it ' +
      'in parallel across threads, synchronize with `__syncthreads()`, run a grid-stride loop calling `atomicAdd(&local_hist[bin], 1u)`, ' +
      'synchronize again, and flush non-zero private counts into `global_hist` using one `atomicAdd` per bin per block.',
    whyItMatters:
      'Directly calling `atomicAdd` on global memory with skewed data (e.g., byte values or clamped activations) serializes ' +
      'thousands of threads on a single L2 cache line. Privatizing into shared memory slashes global atomic traffic by ~1000x.',
    mathFormulas: [
      {
        label: 'Global Atomic Traffic Reduction',
        latex: 'A_{\\text{global}} \\le G \\cdot B_{\\text{bins}} \\ll N',
        explanation: 'Each of G blocks emits at most one global atomic per bin instead of N atomics across all input elements.',
      },
      {
        label: 'Grid-Stride Indexing',
        latex: 'i_k = (\\text{blockIdx.x} \\cdot \\text{blockDim.x} + \\text{threadIdx.x}) + k \\cdot (\\text{gridDim.x} \\cdot \\text{blockDim.x})',
        explanation: 'Decouples grid size from input length N so each block amortizes its shared-memory zero-init and flush over many elements.',
      },
    ],
    scene3D: {
      type: 'memory-hierarchy-3d',
      title: 'Privatized SMEM Bins vs. Global Contention',
      subtitle: 'Local shared-memory atomics absorb bursts before flushing once per bin to L2/HBM.',
      defaultParams: { tileSize: 16, padding: 0, banks: 32 },
      annotations: [
        { label: 'Zero-Init local_hist', detail: 'Cooperative strided loop clears 256 shared bins', color: '#38bdf8' },
        { label: 'Private atomicAdd', detail: 'Fast SMEM atomics isolate contention inside each SM', color: '#22c55e' },
        { label: 'Global Flush', detail: 'Only non-zero bins issue a single global atomicAdd', color: '#f59e0b' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>

constexpr int NUM_BINS = 256;

__global__ void histogram_privatized_kernel(const unsigned char* __restrict__ data,
                                            unsigned int* __restrict__ global_hist,
                                            int n) {
    // TODO: Declare __shared__ unsigned int local_hist[NUM_BINS]

    // TODO: Zero-initialize local_hist cooperatively across blockDim.x threads
    // TODO: Call __syncthreads()

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int idx = tid; idx < n; idx += stride) {
        int bin = static_cast<int>(data[idx]);
        // TODO: Guard bin range and issue atomicAdd into local_hist[bin]
    }

    // TODO: Synchronize and flush non-zero local_hist bins to global_hist via atomicAdd
}
`,
    referenceSolution: `#include <cuda_runtime.h>

constexpr int NUM_BINS = 256;

__global__ void histogram_privatized_kernel(const unsigned char* __restrict__ data,
                                            unsigned int* __restrict__ global_hist,
                                            int n) {
    __shared__ unsigned int local_hist[NUM_BINS];

    for (int i = threadIdx.x; i < NUM_BINS; i += blockDim.x) {
        local_hist[i] = 0u;
    }
    __syncthreads();

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int idx = tid; idx < n; idx += stride) {
        int bin = static_cast<int>(data[idx]);
        if (bin >= 0 && bin < NUM_BINS) {
            atomicAdd(&local_hist[bin], 1u);
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < NUM_BINS; i += blockDim.x) {
        unsigned int count = local_hist[i];
        if (count > 0u) {
            atomicAdd(&global_hist[i], count);
        }
    }
}
`,
    hints: [
      'Initialize `local_hist[i] = 0u` using a loop `for (int i = threadIdx.x; i < NUM_BINS; i += blockDim.x)` so it stays correct even if `blockDim.x < NUM_BINS`.',
      'You need TWO `__syncthreads()` barriers: one after zero-init before private atomics, and one after the grid-stride loop before flushing to `global_hist`.',
      'Skip empty bins with `if (count > 0u)` before calling `atomicAdd(&global_hist[i], count)` to avoid useless global memory traffic.',
    ],
    testCases: [
      {
        id: 'hist-smem-init',
        name: 'Private shared-memory bin zero-init',
        description: 'Allocates __shared__ local_hist[NUM_BINS] and zeroes it cooperatively.',
        requiredPatterns: ['__shared__\\s+unsigned\\s+int\\s+local_hist\\[NUM_BINS\\]', 'local_hist\\[\\w+\\]\\s*=\\s*0u?'],
      },
      {
        id: 'hist-local-atomic',
        name: 'Private atomicAdd accumulation',
        description: 'Accumulates counts into local_hist via atomicAdd inside the grid-stride loop.',
        requiredPatterns: ['atomicAdd\\s*\\(\\s*&local_hist\\[bin\\]'],
      },
      {
        id: 'hist-global-flush',
        name: 'Synchronized non-zero global flush',
        description: 'Synchronizes threads, guards non-zero counts, flushes to global_hist via atomicAdd, and removes TODOs.',
        requiredPatterns: ['__syncthreads\\s*\\(\\s*\\)', 'atomicAdd\\s*\\(\\s*&global_hist\\[\\w+\\]'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Dynamic activation histogram calibration computes optimal INT8 clipping thresholds from real inference distributions.',
      hft: 'Trade-size and spread-bucket histograms run orders of magnitude faster with per-thread/per-core privatization before merging.',
      math: 'Analyze worst-case contention when all N inputs fall into a single bin (degenerate Dirac delta distribution) and explain why SMEM replication still helps across blocks.',
    },
  },
  {
    id: 'cuda-rmsnorm-kernel',
    slug: 'cuda-rmsnorm-kernel',
    title: 'Fused Vectorized float4 RMSNorm Kernel',
    track: 'cuda',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 40,
    prerequisites: ['cuda-warp-reduce', 'pytorch-custom-autograd'],
    tagline: 'Combine 128-bit float4 loads, warp-shuffle reductions, and rsqrtf into a single-pass LLM norm kernel.',
    problemStatement:
      'Implement `rmsnorm_float4_kernel` computing `y = (x / sqrt(mean(x^2) + eps)) * weight` for each row of an `[rows, cols]` tensor. ' +
      'Assign one thread block per row (`blockIdx.x`). Vectorize aligned `float4` loads across `vec_cols = cols / 4` (with a scalar tail loop ' +
      'if `cols` is not divisible by 4), reduce the sum of squares with `__shfl_down_sync` plus a tiny shared-memory cross-warp reduction, ' +
      'broadcast `inv_rms = rsqrtf(total_sq / cols + eps)`, and write the normalized affine output with vectorized `float4` stores.',
    whyItMatters:
      'RMSNorm runs twice per Transformer layer (before attention and before MLP) in Llama, Mistral, and Qwen. ' +
      'Fusing square, mean, rsqrt, normalize, and weight scale with 128-bit `float4` memory transactions cuts kernel launches and hits peak HBM bandwidth.',
    mathFormulas: [
      {
        label: 'RMSNorm Forward Equation',
        latex: '\\text{RMS}(\\mathbf{x}) = \\sqrt{\\frac{1}{d} \\sum_{i=1}^{d} x_i^2 + \\varepsilon}, \\quad y_i = \\frac{x_i}{\\text{RMS}(\\mathbf{x})} \\cdot \\gamma_i',
        explanation: 'Drops mean centering from LayerNorm, requiring only a single sum-of-squares reduction.',
      },
      {
        label: '128-bit Vectorized Bandwidth Utilization',
        latex: '\\text{1 instruction} = \\texttt{ld.global.v4.f32} = 16\\text{ bytes/thread} = 512\\text{ bytes/warp}',
        explanation: 'Vectorized float4 loads cut load/store instruction issue count by 4x compared to scalar float accesses.',
      },
    ],
    scene3D: {
      type: 'warp-reduction-3d',
      title: 'Vectorized float4 Sum-of-Squares Reduction',
      subtitle: 'Each thread accumulates 4 floats per load before warp shuffles collapse the row norm.',
      defaultParams: { elements: 32, activeStep: 3 },
      annotations: [
        { label: 'float4 Load (16B)', detail: 'Reinterprets aligned row pointers for 128-bit transactions', color: '#06b6d4' },
        { label: '__shfl_down_sync', detail: 'Reduces partial sum-of-squares across 32 warp lanes', color: '#22c55e' },
        { label: 'rsqrtf Broadcast', detail: 'Fast hardware reciprocal sqrt shared across the block', color: '#a855f7' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>
#include <math.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    // TODO: Reduce val across all 32 warp lanes using shuffle-down sync
    return val;
}

__global__ void rmsnorm_float4_kernel(const float* __restrict__ x,
                                      const float* __restrict__ weight,
                                      float* __restrict__ y,
                                      int cols,
                                      float eps) {
    int row = blockIdx.x;
    const float* row_x = x + static_cast<size_t>(row) * cols;
    float* row_y = y + static_cast<size_t>(row) * cols;

    int vec_cols = cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(row_x);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* y4 = reinterpret_cast<float4*>(row_y);

    float sum_sq = 0.0f;
    // TODO: Vectorized float4 accumulation of x*x into sum_sq
    // TODO: Handle scalar tail when cols is not a multiple of 4

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    __shared__ float s_inv_rms;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    if (warp_id == 0) {
        float wsum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        wsum = warp_reduce_sum(wsum);
        if (lane == 0) {
            // TODO: Compute s_inv_rms using rsqrtf(wsum / static_cast<float>(cols) + eps)
        }
    }
    __syncthreads();

    float inv_rms = s_inv_rms;
    // TODO: Write normalized float4 output (and scalar tail) scaled by inv_rms * weight
}
`,
    referenceSolution: `#include <cuda_runtime.h>
#include <math.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void rmsnorm_float4_kernel(const float* __restrict__ x,
                                      const float* __restrict__ weight,
                                      float* __restrict__ y,
                                      int cols,
                                      float eps) {
    int row = blockIdx.x;
    const float* row_x = x + static_cast<size_t>(row) * cols;
    float* row_y = y + static_cast<size_t>(row) * cols;

    int vec_cols = cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(row_x);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* y4 = reinterpret_cast<float4*>(row_y);

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < vec_cols; i += blockDim.x) {
        float4 v = x4[i];
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int i = (vec_cols << 2) + threadIdx.x; i < cols; i += blockDim.x) {
        float v = row_x[i];
        sum_sq += v * v;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    __shared__ float s_inv_rms;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    if (warp_id == 0) {
        float wsum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        wsum = warp_reduce_sum(wsum);
        if (lane == 0) {
            s_inv_rms = rsqrtf(wsum / static_cast<float>(cols) + eps);
        }
    }
    __syncthreads();

    float inv_rms = s_inv_rms;
    for (int i = threadIdx.x; i < vec_cols; i += blockDim.x) {
        float4 v = x4[i];
        float4 w = w4[i];
        float4 out;
        out.x = v.x * inv_rms * w.x;
        out.y = v.y * inv_rms * w.y;
        out.z = v.z * inv_rms * w.z;
        out.w = v.w * inv_rms * w.w;
        y4[i] = out;
    }
    for (int i = (vec_cols << 2) + threadIdx.x; i < cols; i += blockDim.x) {
        row_y[i] = row_x[i] * inv_rms * weight[i];
    }
}
`,
    hints: [
      'Loop `for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_down_sync(0xffffffff, val, offset);` inside `warp_reduce_sum`.',
      'Always cast rows to `size_t` before multiplying `row * cols` and remember `float4` requires 16-byte row alignment.',
      'Compute `s_inv_rms = rsqrtf(wsum / static_cast<float>(cols) + eps);` once on lane 0 of warp 0, then `__syncthreads()` so every thread loads the cached reciprocal RMS from shared memory.',
    ],
    testCases: [
      {
        id: 'rmsnorm-warp-shfl',
        name: 'Warp shuffle sum-of-squares reduction',
        description: 'Uses __shfl_down_sync(0xffffffff, ...) inside warp_reduce_sum.',
        requiredPatterns: ['__shfl_down_sync\\s*\\(\\s*0xffffffff'],
      },
      {
        id: 'rmsnorm-float4',
        name: 'Vectorized float4 accumulation & store',
        description: 'Loads x4[i] as float4, accumulates all 4 lanes squared, and writes y4[i].',
        requiredPatterns: ['reinterpret_cast<const float4\\*>', 'v\\.x\\s*\\*\\s*v\\.x', 'y4\\[i\\]\\s*='],
      },
      {
        id: 'rmsnorm-rsqrt-sync',
        name: 'Fused rsqrtf normalization & clean code',
        description: 'Computes rsqrtf(... + eps), broadcasts via shared memory sync, and removes TODOs.',
        requiredPatterns: ['rsqrtf\\s*\\(', '__syncthreads\\s*\\(\\s*\\)', 'inv_rms'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Normalizing cross-sectional factor exposures to unit RMS (without subtracting mean) preserves directional market exposure while bounding leverage.',
      hft: 'Vectorized AVX-512/CUDA L2-norm scaling stabilizes latency-critical online feature extractors on every tick batch.',
      math: 'Derive the exact backward gradient `dL/dx` of RMSNorm: show it projects `dL/dy * weight` orthogonally against the unit vector `x / ||x||`.',
    },
  },
  {
    id: 'cuda-quantized-gemv',
    slug: 'cuda-quantized-gemv',
    title: 'INT4 Weight-Only Dequantizing GEMV Kernel (LLM Decode)',
    track: 'cuda',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 45,
    prerequisites: ['cuda-tiled-gemm', 'cuda-warp-reduce'],
    tagline: 'Unpack 4-bit quantized weights on-the-fly in registers for memory-bandwidth-bound LLM token decode.',
    problemStatement:
      'Implement `dequant_int4_gemv_kernel` computing `y[m] = dot(W_deq[m, :], x[:])` for an `[M, K]` weight matrix ' +
      'packed at 2 unsigned 4-bit integers (`[0..15]`) per `uint8_t` byte (`K` even), with per-group FP32 `scales` and `zeros` ' +
      'of group size `group_size`. Assign one warp (32 lanes) per output row `row`. Each lane iterates over packed bytes with stride 32, ' +
      'unpacks the low and high nibbles (`packed & 0x0F`, `(packed >> 4) & 0x0F`), dequantizes in registers as `(q - z) * s`, ' +
      'accumulates the dot product against `x`, reduces across the warp via `__shfl_down_sync`, and writes `y[row]` from lane 0.',
    whyItMatters:
      'Single-batch LLM autoregressive decode is strictly HBM-bandwidth-bound with arithmetic intensity ~1 FLOP/byte. ' +
      'Compressing weights from FP16 (16 bits) to INT4 (4 bits) yields a nearly 4x theoretical speedup because dequantization happens inside free ALU registers.',
    mathFormulas: [
      {
        label: 'Asymmetric Group-Wise INT4 Dequantization',
        latex: '\\hat{w}_{m,k} = (q_{m,k} - z_{m, g(k)}) \\cdot s_{m, g(k)}, \\quad g(k) = \\left\\lfloor \\frac{k}{G} \\right\\rfloor',
        explanation: 'Per-group scale s and zero-point z preserve dynamic range across outlier channels while keeping weights at 4 bits.',
      },
      {
        label: 'Packed Nibble Extraction',
        latex: 'q_0 = b \\mathbin{\\&} \\text{0x0F}, \\quad q_1 = (b \\gg 4) \\mathbin{\\&} \\text{0x0F}',
        explanation: 'One uint8_t byte carries two contiguous K-dimension weights decoded via single-cycle bitwise ops.',
      },
      {
        label: 'Decode Speedup Upper Bound',
        latex: '\\text{Bytes}_{\\text{INT4}} \\approx \\frac{1}{4} \\text{Bytes}_{\\text{FP16}} + \\frac{8}{G} \\text{ bytes/weight}',
        explanation: 'With group size G=128 and fp16 scale/zero metadata, effective storage drops to ~4.25 bits per weight.',
      },
    ],
    scene3D: {
      type: 'tiled-matmul-3d',
      title: 'INT4 Dequantizing GEMV (One Warp / Row)',
      subtitle: 'Each warp streams packed bytes from HBM, unpacks 4-bit nibbles in registers, and shuffles the dot product.',
      defaultParams: { m: 32, n: 1, k: 64, tileSize: 8, activeTileK: 3 },
      annotations: [
        { label: 'Packed uint8_t (2×INT4)', detail: 'Halves/quarters HBM read traffic during token decode', color: '#f59e0b' },
        { label: 'In-Register Dequant', detail: 'Bit-shift & FMA execute while hiding HBM latency', color: '#06b6d4' },
        { label: 'Warp Dot Reduction', detail: '__shfl_down_sync collapses 32 lane partial sums to y[row]', color: '#22c55e' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>
#include <stdint.h>

__global__ void dequant_int4_gemv_kernel(const uint8_t* __restrict__ w_packed,
                                         const float* __restrict__ scales,
                                         const float* __restrict__ zeros,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int M,
                                         int K,
                                         int group_size) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps_per_block = blockDim.x >> 5;
    int row = blockIdx.x * warps_per_block + warp_id;
    if (row >= M) return;

    int packed_k = K >> 1;
    int num_groups = K / group_size;
    const uint8_t* row_w = w_packed + static_cast<size_t>(row) * packed_k;
    const float* row_s = scales + static_cast<size_t>(row) * num_groups;
    const float* row_z = zeros + static_cast<size_t>(row) * num_groups;

    float acc = 0.0f;
    for (int kb = lane; kb < packed_k; kb += 32) {
        // TODO: Load packed uint8_t byte and unpack q0 (low nibble) and q1 (high nibble)
        // TODO: Compute group index g = (kb * 2) / group_size and load scale s, zero z
        // TODO: Dequantize w0, w1 in registers and accumulate w0*x[k0] + w1*x[k0 + 1]
    }

    // TODO: Reduce acc across the 32 warp lanes with __shfl_down_sync
    if (lane == 0) {
        y[row] = acc;
    }
}
`,
    referenceSolution: `#include <cuda_runtime.h>
#include <stdint.h>

__global__ void dequant_int4_gemv_kernel(const uint8_t* __restrict__ w_packed,
                                         const float* __restrict__ scales,
                                         const float* __restrict__ zeros,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int M,
                                         int K,
                                         int group_size) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps_per_block = blockDim.x >> 5;
    int row = blockIdx.x * warps_per_block + warp_id;
    if (row >= M) return;

    int packed_k = K >> 1;
    int num_groups = K / group_size;
    const uint8_t* row_w = w_packed + static_cast<size_t>(row) * packed_k;
    const float* row_s = scales + static_cast<size_t>(row) * num_groups;
    const float* row_z = zeros + static_cast<size_t>(row) * num_groups;

    float acc = 0.0f;
    for (int kb = lane; kb < packed_k; kb += 32) {
        uint8_t packed = row_w[kb];
        int q0 = packed & 0x0F;
        int q1 = (packed >> 4) & 0x0F;

        int k0 = kb << 1;
        int g = k0 / group_size;
        float s = row_s[g];
        float z = row_z[g];

        float w0 = (static_cast<float>(q0) - z) * s;
        float w1 = (static_cast<float>(q1) - z) * s;
        acc += w0 * x[k0] + w1 * x[k0 + 1];
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }

    if (lane == 0) {
        y[row] = acc;
    }
}
`,
    hints: [
      'Unpack two unsigned 4-bit integers from `uint8_t packed = row_w[kb]` via `q0 = packed & 0x0F` and `q1 = (packed >> 4) & 0x0F`.',
      'Since `group_size` is even (typically 32, 64, or 128), both `k0 = kb * 2` and `k0 + 1` share the same group index `g = k0 / group_size`.',
      'Because `if (row >= M) return;` is warp-uniform, calling `__shfl_down_sync(0xffffffff, acc, offset)` with full mask is completely safe.',
    ],
    testCases: [
      {
        id: 'qgemv-unpack',
        name: 'INT4 nibble unpacking',
        description: 'Extracts low and high 4-bit nibbles with & 0x0F and >> 4.',
        requiredPatterns: ['&\\s*0x0[fF]', '>>\\s*4'],
      },
      {
        id: 'qgemv-dequant-fma',
        name: 'Group-wise dequantization & dot accumulate',
        description: 'Looks up per-group scale/zero, computes (q - z) * s, and accumulates against x.',
        requiredPatterns: ['row_s\\[', 'row_z\\[', '\\-\\s*z\\s*\\)\\s*\\*\\s*s', 'x\\[k0\\]'],
      },
      {
        id: 'qgemv-warp-reduce',
        name: 'Warp shuffle reduction & clean code',
        description: 'Reduces partial dot product via __shfl_down_sync and removes TODOs.',
        requiredPatterns: ['__shfl_down_sync\\s*\\(\\s*0xffffffff', 'if\\s*\\(\\s*lane\\s*==\\s*0\\s*\\)'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Compare asymmetric INT4 quantization against AWQ/GPTQ activation-aware scaling to reduce perplexity loss on outlier channels.',
      hft: 'Use quantized weight storage + fast SIMD/register unpack for low-latency inference of deep limit-order-book forecasting nets.',
      math: 'Algebraically factor `sum((q - z) * s * x) = s * sum(q * x) - (s * z) * sum(x)` to eliminate subtractions inside the inner loop.',
    },
  },

  // ===========================================================================
  // EXTRA TRITON KERNELS (4 problems: Tiers 2 -> 5)
  // ===========================================================================
  {
    id: 'triton-fused-layernorm',
    slug: 'triton-fused-layernorm',
    title: 'Fused Row-Wise LayerNorm Forward in SRAM',
    track: 'triton',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 35,
    prerequisites: ['triton-vec-add', 'math-logsumexp'],
    tagline: 'Fuse mean, variance, rsqrt, and affine gamma/beta scaling inside one SRAM-resident Triton program.',
    problemStatement:
      'Implement a `@triton.jit` kernel `layernorm_fwd_kernel` that normalizes each row of an `(M, N)` matrix `x`. ' +
      'Each program instance handles one row (`row = tl.program_id(0)`), loads the row masked in `tl.float32`, ' +
      'computes `mean` and `var` in SRAM (zeroing out masked lanes before squaring!), computes `rstd = tl.rsqrt(var + eps)`, ' +
      'stores `mean` and `rstd` for the backward pass, loads `weight` and `bias`, and stores `y = x_centered * rstd * w + b`.',
    whyItMatters:
      'Unfused PyTorch LayerNorm executes multiple HBM round-trips for mean, variance, normalization, and affine transform. ' +
      'Fusing all steps in Triton keeps the entire row in registers and writes out `mean`/`rstd` stats for free during the same pass.',
    mathFormulas: [
      {
        label: 'LayerNorm Row Statistics',
        latex: '\\mu = \\frac{1}{N} \\sum_{j=1}^{N} x_j, \\quad \\sigma^2 = \\frac{1}{N} \\sum_{j=1}^{N} (x_j - \\mu)^2',
        explanation: 'Masked padding lanes (j >= N) MUST be zeroed in both x and (x - μ) so they do not pollute mean or variance.',
      },
      {
        label: 'Affine Normalization',
        latex: 'y_j = \\frac{x_j - \\mu}{\\sqrt{\\sigma^2 + \\varepsilon}} \\cdot \\gamma_j + \\beta_j',
        explanation: 'Uses hardware tl.rsqrt(var + eps) to multiply instead of dividing per element.',
      },
    ],
    scene3D: {
      type: 'triton-blocks-3d',
      title: 'SRAM-Fused LayerNorm Forward',
      subtitle: 'One Triton program per row computes mean, var, rstd, and affine output without leaving chip.',
      defaultParams: { numPrograms: 4, blockSize: 16, tailValid: 12 },
      annotations: [
        { label: 'tl.where Mask', detail: 'Zeros x - mean on tail lanes so variance stays exact', color: '#a855f7' },
        { label: 'tl.rsqrt(var + eps)', detail: 'Single reciprocal sqrt saved to rstd_ptr for backward', color: '#06b6d4' },
        { label: 'Affine Fuse', detail: 'Applies gamma and beta before the single HBM store', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import triton
import triton.language as tl

@triton.jit
def layernorm_fwd_kernel(
    x_ptr, y_ptr, w_ptr, b_ptr, mean_ptr, rstd_ptr,
    stride, N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)

    # TODO: Compute row mean in float32 using tl.sum over axis 0 divided by N
    # TODO: Center x while zeroing masked tail lanes via tl.where
    # TODO: Compute variance and reciprocal sqrt rstd
    # TODO: Store mean and rstd scalars per row

    w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # TODO: Compute y = x_centered * rstd * w + b and store with mask=mask
`,
    referenceSolution: `import triton
import triton.language as tl

@triton.jit
def layernorm_fwd_kernel(
    x_ptr, y_ptr, w_ptr, b_ptr, mean_ptr, rstd_ptr,
    stride, N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = tl.rsqrt(var + eps)

    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)

    w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x_centered * rstd * w + b
    tl.store(y_ptr + row * stride + cols, y, mask=mask)
`,
    hints: [
      'Passing `other=0.0` ensures masked lanes add `0` to `mean`, but subtracting `mean` turns those lanes into `-mean`—use `tl.where(mask, x - mean, 0.0)` before computing variance!',
      'Accumulate in `.to(tl.float32)` and divide by `N` (NOT `BLOCK_SIZE`) so non-power-of-two hidden dimensions stay unbiased.',
      'Use `tl.rsqrt(var + eps)` and save both `mean` and `rstd` per row so the backward pass does not have to recompute them.',
    ],
    testCases: [
      {
        id: 'ln-mean-var-mask',
        name: 'Unbiased masked mean & variance',
        description: 'Computes row mean via tl.sum and zeroes masked lanes via tl.where before variance.',
        requiredPatterns: ['tl\\.sum\\s*\\(\\s*x\\s*,\\s*axis\\s*=\\s*0\\s*\\)\\s*/\\s*N', 'tl\\.where\\s*\\(\\s*mask\\s*,\\s*x\\s*-\\s*mean\\s*,\\s*0\\.0\\s*\\)'],
      },
      {
        id: 'ln-rsqrt-stats',
        name: 'Reciprocal sqrt & saved stats',
        description: 'Computes tl.rsqrt(var + eps) and stores mean and rstd scalars.',
        requiredPatterns: ['tl\\.rsqrt\\s*\\(\\s*var\\s*\\+\\s*eps\\s*\\)', 'tl\\.store\\s*\\(\\s*mean_ptr', 'tl\\.store\\s*\\(\\s*rstd_ptr'],
      },
      {
        id: 'ln-affine-store',
        name: 'Affine output & no TODOs',
        description: 'Applies rstd * w + b, stores y masked, and removes TODOs.',
        requiredPatterns: ['x_centered\\s*\\*\\s*rstd\\s*\\*\\s*w\\s*\\+\\s*b', 'tl\\.store\\([\\s\\S]*y_ptr[\\s\\S]*mask\\s*='],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Cross-sectional z-score standardization of alpha signals uses the exact same fused `(x - μ) / sqrt(σ² + ε)` pass.',
      hft: 'Compare Welford one-pass variance vs two-pass centered variance when extreme flash-crash outliers make `E[x^2] - E[x]^2` catastrophically cancel.',
      math: 'Derive the closed-form LayerNorm backward VJP in terms of the cached `mean` and `rstd` scalars.',
    },
  },
  {
    id: 'triton-rope-kernel',
    slug: 'triton-rope-kernel',
    title: 'Fused Rotary Positional Embedding (RoPE) Kernel',
    track: 'triton',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 35,
    prerequisites: ['triton-vec-add', 'pytorch-strides-views'],
    tagline: 'Apply 2D complex-plane rotations across Q/K head halves in a single fused Triton kernel.',
    problemStatement:
      'Implement a `@triton.jit` kernel `rope_kernel` applying half-split Rotary Positional Embeddings (Llama/HF style) ' +
      'to a flattened `[n_rows, head_dim]` tensor where `n_rows = seq_len * n_heads` and `half_dim = head_dim // 2`. ' +
      'Each program instance processes one `(position, head)` row (`pos_idx = row_idx // n_heads`), loads `x0` (first half), ' +
      '`x1` (second half), and precomputed `cos`/`sin` tables for `pos_idx` with boundary mask `offs < half_dim`, ' +
      'computes `[x0 * cos - x1 * sin, x0 * sin + x1 * cos]` in FP32 registers, and writes both halves masked to `out_ptr`.',
    whyItMatters:
      'In eager PyTorch, RoPE triggers separate slice, negate, concat, and 4 elementwise kernels—burning memory bandwidth on every Q and K head. ' +
      'Fusing it in Triton reads and writes Q/K exactly once per Transformer layer.',
    mathFormulas: [
      {
        label: '2D Rotary Transformation',
        latex: '\\begin{bmatrix} y_i \\\\ y_{i + d/2} \\end{bmatrix} = \\begin{bmatrix} \\cos \\theta_{p,i} & -\\sin \\theta_{p,i} \\\\ \\sin \\theta_{p,i} & \\cos \\theta_{p,i} \\end{bmatrix} \\begin{bmatrix} x_i \\\\ x_{i + d/2} \\end{bmatrix}',
        explanation: 'Rotates each paired dimension by angle p * ω_i so the dot product q_m · k_n depends purely on relative offset (m - n).',
      },
      {
        label: 'Geometric Frequency Schedule',
        latex: '\\omega_i = \\theta_{\\text{base}}^{-2i / d}, \\quad \\theta_{p,i} = p \\cdot \\omega_i',
        explanation: 'Low indices spin quickly for local syntax; high indices rotate slowly for long-range context.',
      },
    ],
    scene3D: {
      type: 'triton-blocks-3d',
      title: 'Fused Half-Split RoPE Kernel',
      subtitle: 'Pairs (x0, x1) and (cos, sin) rotate in-register without concat or intermediate buffers.',
      defaultParams: { numPrograms: 4, blockSize: 16, tailValid: 16 },
      annotations: [
        { label: 'pos_idx = row // H', detail: 'Broadcasts the same cos/sin table row across all Q/K heads', color: '#06b6d4' },
        { label: 'Half-Split Load', detail: 'Reads [0..d/2) and [d/2..d) with coalesced stride-1 loads', color: '#a855f7' },
        { label: 'In-Register Rotation', detail: 'Applies 2x2 orthogonal rotation preserving vector L2 norm', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import triton
import triton.language as tl

@triton.jit
def rope_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    n_heads, half_dim,
    stride_xr, stride_cr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    pos_idx = row_idx // n_heads
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < half_dim

    x_row = x_ptr + row_idx * stride_xr
    c_row = cos_ptr + pos_idx * stride_cr
    s_row = sin_ptr + pos_idx * stride_cr
    o_row = out_ptr + row_idx * stride_xr

    # TODO: Load x0 (first half) and x1 (second half = + half_dim) with mask
    # TODO: Load cos and sin for pos_idx with mask
    # TODO: Compute rotated pair (y0, y1) in registers using 2D rotation matrix
    # TODO: Store y0 and y1 back to o_row and o_row + half_dim with mask
`,
    referenceSolution: `import triton
import triton.language as tl

@triton.jit
def rope_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    n_heads, half_dim,
    stride_xr, stride_cr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    pos_idx = row_idx // n_heads
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < half_dim

    x_row = x_ptr + row_idx * stride_xr
    c_row = cos_ptr + pos_idx * stride_cr
    s_row = sin_ptr + pos_idx * stride_cr
    o_row = out_ptr + row_idx * stride_xr

    x0 = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_row + half_dim + offs, mask=mask, other=0.0).to(tl.float32)
    cos = tl.load(c_row + offs, mask=mask, other=1.0).to(tl.float32)
    sin = tl.load(s_row + offs, mask=mask, other=0.0).to(tl.float32)

    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos

    tl.store(o_row + offs, y0, mask=mask)
    tl.store(o_row + half_dim + offs, y1, mask=mask)
`,
    hints: [
      'Both halves use the same `offs = tl.arange(0, BLOCK_SIZE)` and `mask = offs < half_dim`; simply offset the second half pointer by `+ half_dim`.',
      'Compute the rotation in `tl.float32` so BF16/FP16 inputs do not accumulate angle drift at long context positions.',
      'Check the sign symmetry: `y0 = x0 * cos - x1 * sin` and `y1 = x0 * sin + x1 * cos`.',
    ],
    testCases: [
      {
        id: 'rope-pos-map',
        name: 'Position mapping & masked half-split loads',
        description: 'Maps row_idx to pos_idx and loads x0, x1 (+ half_dim), cos, and sin masked.',
        requiredPatterns: ['row_idx\\s*//\\s*n_heads', 'half_dim\\s*\\+\\s*offs', 'tl\\.load\\([\\s\\S]*c_row'],
      },
      {
        id: 'rope-rotation-math',
        name: '2D complex rotation formula',
        description: 'Computes x0*cos - x1*sin and x0*sin + x1*cos in registers.',
        requiredPatterns: ['x0\\s*\\*\\s*cos\\s*-\\s*x1\\s*\\*\\s*sin', 'x0\\s*\\*\\s*sin\\s*\\+\\s*x1\\s*\\*\\s*cos'],
      },
      {
        id: 'rope-masked-stores',
        name: 'Masked dual-half stores & clean code',
        description: 'Stores both y0 and y1 with mask=mask and removes TODOs.',
        requiredPatterns: ['tl\\.store\\(\\s*o_row\\s*\\+\\s*offs\\s*,\\s*y0\\s*,\\s*mask\\s*=\\s*mask', 'tl\\.store\\(\\s*o_row\\s*\\+\\s*half_dim\\s*\\+\\s*offs\\s*,\\s*y1\\s*,\\s*mask\\s*=\\s*mask'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Rotational embeddings inspire complex-valued phase encodings for intraday periodicities (market open/close harmonics).',
      hft: 'In-place RoPE (`out_ptr == x_ptr`) eliminates allocating a second Q/K buffer because `x0` and `x1` are both read into registers before either store executes.',
      math: 'Prove orthogonality `R(θ)^T R(θ) = I`, which implies the backward pass simply negates `sin -> -sin` (inverse rotation).',
    },
  },
  {
    id: 'triton-cross-entropy',
    slug: 'triton-cross-entropy',
    title: 'Fused Online Cross-Entropy Loss & Logit Gradient Kernel',
    track: 'triton',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 40,
    prerequisites: ['triton-fused-softmax', 'math-online-softmax'],
    tagline: 'Compute exact loss and dL/dlogits for 128k+ LLM vocabularies without ever materializing [B, V] probabilities.',
    problemStatement:
      'Implement a `@triton.jit` kernel `cross_entropy_fwd_bwd_kernel` processing one token row (`row_idx = tl.program_id(0)`) ' +
      'of a `[B, V]` logits matrix. Pass 1 streams chunks of `BLOCK_SIZE` columns through SRAM to compute the exact online log-sum-exp ' +
      '`lse = m + tl.log(d)` without storing probabilities, then writes scalar loss `lse - x_target` to `losses_ptr`. ' +
      'Pass 2 streams the row once more to emit the fused logit gradient `(tl.exp(x - lse) - 1_{j == target}) * grad_scale` ' +
      'into `dlogits_ptr`.',
    whyItMatters:
      'With Llama-3 vocabulary `V = 128,256` and batch×seq `B = 16,384`, materializing FP32 softmax probabilities alone consumes 8.4 GB of VRAM ' +
      'and massive HBM traffic. Online fused cross-entropy reduces peak memory to O(B) scalars and runs ~4x faster.',
    mathFormulas: [
      {
        label: 'Online Log-Sum-Exp Recurrence',
        latex: 'm_{\\text{new}} = \\max(m, \\max x_{\\text{blk}}), \\quad d_{\\text{new}} = d \\cdot e^{m - m_{\\text{new}}} + \\sum e^{x_{\\text{blk}} - m_{\\text{new}}}',
        explanation: 'Tracks the global row normalizer across arbitrarily many SRAM chunks in a single pass.',
      },
      {
        label: 'Fused Cross-Entropy Loss & Gradient',
        latex: '\\mathcal{L} = \\text{lse} - x_y, \\quad \\frac{\\partial \\mathcal{L}}{\\partial x_j} = e^{x_j - \\text{lse}} - \\mathbf{1}[j = y]',
        explanation: 'Reuses the scalar lse directly in Pass 2 so no intermediate probability tensor ever hits HBM.',
      },
    ],
    scene3D: {
      type: 'triton-blocks-3d',
      title: 'Online Chunked Cross-Entropy (SRAM)',
      subtitle: 'Streams 128k+ vocab chunks via (m, d) rescaling without allocating [B, V] softmax memory.',
      defaultParams: { numPrograms: 4, blockSize: 16, tailValid: 12 },
      annotations: [
        { label: 'Pass 1: Online LSE', detail: 'Accumulates running (m_i, d_i) across vocab tiles', color: '#06b6d4' },
        { label: 'Loss = lse - x_target', detail: 'Reads single scalar target logit; O(1) memory overhead', color: '#f59e0b' },
        { label: 'Pass 2: Fused Grad', detail: 'Emits exp(x - lse) - one_hot(target) straight to dlogits', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import triton
import triton.language as tl

@triton.jit
def cross_entropy_fwd_bwd_kernel(
    logits_ptr, targets_ptr, losses_ptr, dlogits_ptr,
    stride_lr, stride_dr, V, grad_scale,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_ptr = logits_ptr + row_idx * stride_lr
    drow_ptr = dlogits_ptr + row_idx * stride_dr
    target = tl.load(targets_ptr + row_idx)

    # Pass 1: online logsumexp across vocab chunks
    m_i = -float('inf')
    d_i = 0.0
    for start in range(0, V, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float('inf')).to(tl.float32)
        # TODO: Update running max m_i and rescaled denominator d_i

    # TODO: Compute lse = m_i + tl.log(d_i), load x_target, store loss = lse - x_target

    # Pass 2: fused logit gradient without materializing [B, V] probabilities
    for start in range(0, V, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float('inf')).to(tl.float32)
        # TODO: Compute grad = (tl.exp(x - lse) - tl.where(offs == target, 1.0, 0.0)) * grad_scale
        # TODO: Store grad to drow_ptr + offs with mask=mask
`,
    referenceSolution: `import triton
import triton.language as tl

@triton.jit
def cross_entropy_fwd_bwd_kernel(
    logits_ptr, targets_ptr, losses_ptr, dlogits_ptr,
    stride_lr, stride_dr, V, grad_scale,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_ptr = logits_ptr + row_idx * stride_lr
    drow_ptr = dlogits_ptr + row_idx * stride_dr
    target = tl.load(targets_ptr + row_idx)

    m_i = -float('inf')
    d_i = 0.0
    for start in range(0, V, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float('inf')).to(tl.float32)
        block_max = tl.max(x, axis=0)
        m_new = tl.maximum(m_i, block_max)
        d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m_i = m_new

    lse = m_i + tl.log(d_i)
    x_target = tl.load(row_ptr + target).to(tl.float32)
    loss = lse - x_target
    tl.store(losses_ptr + row_idx, loss)

    for start in range(0, V, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float('inf')).to(tl.float32)
        prob = tl.exp(x - lse)
        grad = (prob - tl.where(offs == target, 1.0, 0.0)) * grad_scale
        tl.store(drow_ptr + offs, grad, mask=mask)
`,
    hints: [
      'Inside Pass 1, compute `m_new = tl.maximum(m_i, tl.max(x, axis=0))`, rescale the prior sum with `d_i * tl.exp(m_i - m_new)`, and add `tl.sum(tl.exp(x - m_new), axis=0)`.',
      'Watch out for `other=-float("inf")` when loading `x`: `tl.exp(-inf - m_new) == 0.0`, so padded lanes never affect `d_i`.',
      'In Pass 2, computing `tl.exp(x - lse)` directly produces the exact normalized probability without storing a separate `[B, V]` buffer.',
    ],
    testCases: [
      {
        id: 'ce-online-lse',
        name: 'Online (m, d) chunked logsumexp',
        description: 'Maintains running m_i and rescaled d_i across vocab chunks.',
        requiredPatterns: ['tl\\.maximum\\s*\\(\\s*m_i', 'tl\\.exp\\s*\\(\\s*m_i\\s*-\\s*m_new\\s*\\)', 'm_i\\s*\\+\\s*tl\\.log\\s*\\(\\s*d_i\\s*\\)'],
      },
      {
        id: 'ce-loss-target',
        name: 'Scalar target loss write',
        description: 'Computes lse - x_target and stores scalar loss per row.',
        requiredPatterns: ['lse\\s*-\\s*x_target', 'tl\\.store\\s*\\(\\s*losses_ptr\\s*\\+\\s*row_idx'],
      },
      {
        id: 'ce-fused-grad',
        name: 'Fused logit gradient & clean code',
        description: 'Emits (exp(x - lse) - one_hot) * grad_scale masked and removes TODOs.',
        requiredPatterns: ['tl\\.exp\\s*\\(\\s*x\\s*-\\s*lse\\s*\\)', 'tl\\.where\\s*\\(\\s*offs\\s*==\\s*target', 'grad_scale'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Exact same chunked online log-sum-exp computes exact partition functions for discrete-choice / multinomial logit alpha models.',
      hft: 'Fusing softmax + cross-entropy + gradient lets you write `dlogits` in-place over `logits` (`dlogits_ptr == logits_ptr`), cutting peak VRAM in half.',
      math: 'Handle the ignore-index case (`target == -100`): guard Pass 1/2 to store `loss = 0` and `grad = 0` without issuing an illegal load at `row_ptr - 100`.',
    },
  },
  {
    id: 'triton-paged-attention',
    slug: 'triton-paged-attention',
    title: 'vLLM-Style PagedAttention KV-Cache Block Table Kernel',
    track: 'triton',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 50,
    prerequisites: ['triton-flash-attention'],
    tagline: 'Attend over non-contiguous physical KV-cache pages via block-table indirection and online softmax.',
    problemStatement:
      'Implement a `@triton.jit` decode kernel `paged_attention_kernel` modeled after vLLM. ' +
      'Each program instance handles one `(seq_idx, head_idx)` pair (`tl.program_id(0)`, `tl.program_id(1)`). ' +
      'Read `seq_len` for the sequence, iterate over logical KV pages `0 .. cdiv(seq_len, PAGE_SIZE) - 1`, ' +
      'resolve each logical page to a physical cache block via `phys_blk = tl.load(block_tables_ptr + seq_idx * stride_bt_s + logical_blk)`, ' +
      'load the `[PAGE_SIZE, HEAD_DIM]` K and V tiles with token mask `tok_offs < seq_len`, compute scaled QK scores, ' +
      'update online softmax state `(m_i, l_i, acc)` in FP32, and store the final normalized `acc / l_i` vector to `out_ptr`.',
    whyItMatters:
      'Contiguous KV caches fragment GPU memory when sequences grow unpredictably, capping serving batch size. ' +
      'PagedAttention borrows virtual-memory paging from operating systems so non-contiguous physical pages achieve near-zero waste and enable prefix sharing across requests.',
    mathFormulas: [
      {
        label: 'Logical-to-Physical KV Translation',
        latex: 'p_{\\text{phys}} = \\text{block\\_table}[s, \\lfloor t / B_p \\rfloor], \\quad o = t \\bmod B_p',
        explanation: 'Maps logical token position t into a non-contiguous physical KV block ID and intra-page slot offset.',
      },
      {
        label: 'Online Softmax Page Merge',
        latex: '\\alpha = e^{m_i - m_{\\text{new}}}, \\quad \\ell_{\\text{new}} = \\alpha \\ell_i + \\sum e^{s - m_{\\text{new}}}, \\quad \\mathbf{a}_{\\text{new}} = \\alpha \\mathbf{a}_i + \\sum e^{s - m_{\\text{new}}} \\mathbf{v}',
        explanation: 'Fuses attention across arbitrary scattered KV pages in a single streaming pass with constant O(HEAD_DIM) SRAM state.',
      },
    ],
    scene3D: {
      type: 'triton-blocks-3d',
      title: 'PagedAttention Virtual-to-Physical KV Lookup',
      subtitle: 'Indirect block_table gathers scattered KV pages into SRAM and merges them with online softmax.',
      defaultParams: { numPrograms: 4, blockSize: 16, tailValid: 10 },
      annotations: [
        { label: 'block_tables Lookup', detail: 'Translates logical page index -> physical cache block ID', color: '#f59e0b' },
        { label: 'Boundary tok_mask', detail: 'Masks unfilled slots on the final partial KV page to -inf', color: '#ef4444' },
        { label: 'Online Rescale (α)', detail: 'Keeps running (m_i, l_i, acc) across non-contiguous pages', color: '#06b6d4' },
      ],
    },
    language: 'python',
    starterCode: `import triton
import triton.language as tl

@triton.jit
def paged_attention_kernel(
    out_ptr, q_ptr, k_cache_ptr, v_cache_ptr,
    block_tables_ptr, seq_lens_ptr, scale,
    stride_bt_s,
    stride_kc_b, stride_kc_h, stride_kc_t, stride_kc_d,
    stride_vc_b, stride_vc_h, stride_vc_t, stride_vc_d,
    stride_q_s, stride_q_h, stride_o_s, stride_o_h,
    PAGE_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_t = tl.arange(0, PAGE_SIZE)

    q = tl.load(q_ptr + seq_idx * stride_q_s + head_idx * stride_q_h + offs_d).to(tl.float32)
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    num_blocks = tl.cdiv(seq_len, PAGE_SIZE)

    m_i = -float('inf')
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    for logical_blk in range(0, num_blocks):
        # TODO: Look up physical block id from block_tables_ptr
        # TODO: Build tok_mask = (logical_blk * PAGE_SIZE + offs_t) < seq_len
        # TODO: Load K and V tiles [PAGE_SIZE, HEAD_DIM] using phys_blk strides & mask
        # TODO: Compute scaled qk scores, mask invalid tokens to -float('inf')
        # TODO: Update online softmax state m_i, l_i, and acc using rescaling factor alpha
        pass

    # TODO: Normalize out = acc / l_i and store to out_ptr
`,
    referenceSolution: `import triton
import triton.language as tl

@triton.jit
def paged_attention_kernel(
    out_ptr, q_ptr, k_cache_ptr, v_cache_ptr,
    block_tables_ptr, seq_lens_ptr, scale,
    stride_bt_s,
    stride_kc_b, stride_kc_h, stride_kc_t, stride_kc_d,
    stride_vc_b, stride_vc_h, stride_vc_t, stride_vc_d,
    stride_q_s, stride_q_h, stride_o_s, stride_o_h,
    PAGE_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_t = tl.arange(0, PAGE_SIZE)

    q = tl.load(q_ptr + seq_idx * stride_q_s + head_idx * stride_q_h + offs_d).to(tl.float32)
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    num_blocks = tl.cdiv(seq_len, PAGE_SIZE)

    m_i = -float('inf')
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    for logical_blk in range(0, num_blocks):
        phys_blk = tl.load(block_tables_ptr + seq_idx * stride_bt_s + logical_blk)
        tok_offs = logical_blk * PAGE_SIZE + offs_t
        tok_mask = tok_offs < seq_len

        k_ptrs = (
            k_cache_ptr
            + phys_blk * stride_kc_b
            + head_idx * stride_kc_h
            + offs_t[:, None] * stride_kc_t
            + offs_d[None, :] * stride_kc_d
        )
        v_ptrs = (
            v_cache_ptr
            + phys_blk * stride_vc_b
            + head_idx * stride_vc_h
            + offs_t[:, None] * stride_vc_t
            + offs_d[None, :] * stride_vc_d
        )
        k = tl.load(k_ptrs, mask=tok_mask[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=tok_mask[:, None], other=0.0).to(tl.float32)

        qk = tl.sum(k * q[None, :], axis=1) * scale
        qk = tl.where(tok_mask, qk, -float('inf'))

        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)

        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(v * p[:, None], axis=0)
        m_i = m_new

    out = acc / l_i
    tl.store(out_ptr + seq_idx * stride_o_s + head_idx * stride_o_h + offs_d, out)
`,
    hints: [
      'Translate each logical page via `phys_blk = tl.load(block_tables_ptr + seq_idx * stride_bt_s + logical_blk)` before multiplying by `stride_kc_b` / `stride_vc_b`.',
      'Mask `k` and `v` loads with `mask=tok_mask[:, None]`, AND mask `qk` logits with `tl.where(tok_mask, qk, -float("inf"))` so empty tail slots get attention weight `0`.',
      'Rescale both `l_i` and `acc` by `alpha = tl.exp(m_i - m_new)` every page, then divide `acc / l_i` once after the loop ends.',
    ],
    testCases: [
      {
        id: 'pa-block-table',
        name: 'Indirect block table lookup',
        description: 'Resolves logical_blk to phys_blk via block_tables_ptr and masks tok_offs < seq_len.',
        requiredPatterns: ['tl\\.load\\(\\s*block_tables_ptr', 'tok_offs\\s*<\\s*seq_len'],
      },
      {
        id: 'pa-kv-masked-scores',
        name: 'Physical KV gather & masked QK scores',
        description: 'Indexes k_cache_ptr/v_cache_ptr with phys_blk and masks invalid QK scores to -inf.',
        requiredPatterns: ['phys_blk\\s*\\*\\s*stride_kc_b', 'phys_blk\\s*\\*\\s*stride_vc_b', 'tl\\.where\\(\\s*tok_mask\\s*,\\s*qk\\s*,\\s*-float\\([\'"]inf[\'"]\\)\\)'],
      },
      {
        id: 'pa-online-merge',
        name: 'Online softmax rescaling & output store',
        description: 'Rescales l_i and acc by alpha, stores acc / l_i, and removes TODOs.',
        requiredPatterns: ['alpha\\s*=\\s*tl\\.exp\\(\\s*m_i\\s*-\\s*m_new\\s*\\)', 'l_i\\s*=\\s*l_i\\s*\\*\\s*alpha', 'acc\\s*/\\s*l_i'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Extending this kernel to FP8/INT4 KV caches doubles/quadruples max concurrent serving batch size with minimal perplexity drift.',
      hft: 'Paged virtual-to-physical block tables mirror zero-copy DPDK mbuf pools used in low-latency packet capture and order-book history engines.',
      math: 'Add Split-K / FlashDecoding reduction across sequence chunks when `batch_size = 1` and `seq_len = 128k` to saturate all GPU SMs.',
    },
  },
];
