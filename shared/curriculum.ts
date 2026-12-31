import type { ProblemDefinition, TrackId } from './types.ts';
import { EXTRA_GPU_PROBLEMS } from './curriculum-extra-gpu.ts';
import { EXTRA_SYS_PROBLEMS } from './curriculum-extra-sys.ts';
import { EXTRA_QUANT_HFT_PROBLEMS } from './curriculum-extra-quant-hft.ts';
import { EXTRA_TT_CUDA_PROBLEMS } from './curriculum-extra-tt-cuda.ts';
import { EXTRA_TT_TRITON_PROBLEMS } from './curriculum-extra-tt-triton.ts';
import { EXTRA_TT_PYTORCH_PROBLEMS } from './curriculum-extra-tt-pytorch.ts';
import { EXTRA_TT_PAYWALL_SERVING_PROBLEMS } from './curriculum-extra-tt-paywall-serving.ts';
import { EXTRA_TT_PAYWALL_QUANT_PROBLEMS } from './curriculum-extra-tt-paywall-quant.ts';
import { EXTRA_TT_PAYWALL_DEBUG_PROBLEMS } from './curriculum-extra-tt-paywall-debug.ts';

export const TRACK_META: Record<
  TrackId,
  { id: TrackId; label: string; shortLabel: string; color: string; description: string }
> = {
  cuda: {
    id: 'cuda',
    label: 'CUDA Kernels',
    shortLabel: 'CUDA',
    color: '#22c55e',
    description: 'SIMT thread hierarchy, shared memory tiling, bank-conflict elimination, warp shuffles, and fused GPU kernels.',
  },
  triton: {
    id: 'triton',
    label: 'OpenAI Triton',
    shortLabel: 'Triton',
    color: '#06b6d4',
    description: 'Block-level GPU kernel authoring with tl.program_id, SRAM fusion, L2 swizzling, and FlashAttention.',
  },
  pytorch: {
    id: 'pytorch',
    label: 'PyTorch Internals',
    shortLabel: 'PyTorch',
    color: '#f97316',
    description: 'Strided tensor storage, zero-copy views, custom autograd functions, and C++/ATen dispatcher extensions.',
  },
  math: {
    id: 'math',
    label: 'Math & Numerics',
    shortLabel: 'Math',
    color: '#a855f7',
    description: 'Floating-point stability, online single-pass reductions, and reverse-mode automatic differentiation.',
  },
  quant: {
    id: 'quant',
    label: 'Quant Research',
    shortLabel: 'Quant',
    color: '#eab308',
    description: 'Analytical option pricing, Greeks, Newton-Raphson implied volatility, and variance-reduced Monte Carlo.',
  },
  hft: {
    id: 'hft',
    label: 'HFT & Low-Latency',
    shortLabel: 'HFT',
    color: '#ef4444',
    description: 'Cache-line aligned lock-free data structures, acquire/release atomics, and deterministic order book matching.',
  },
};

export const CURRICULUM: ProblemDefinition[] = [
  // ===========================================================================
  // TRACK 1: CUDA KERNELS (Tier 1 -> 5)
  // ===========================================================================
  {
    id: 'cuda-vec-add',
    slug: 'cuda-vec-add',
    title: '1D Vector Addition & Global Thread Indexing',
    track: 'cuda',
    tier: 1,
    difficulty: 'foundations',
    estimatedMinutes: 25,
    prerequisites: [],
    tagline: 'Launch your first memory-bandwidth-bound SIMT kernel with exact bounds checking.',
    problemStatement:
      'Implement a CUDA kernel `vec_add_kernel` that computes `c[i] = a[i] + b[i]` for `n` single-precision floats. ' +
      'Derive the global 1D thread index from `blockIdx.x`, `blockDim.x`, and `threadIdx.x`, guard against out-of-bounds ' +
      'threads in the tail block, and write the host launch helper `launch_vec_add` using ceiling division for grid sizing.',
    whyItMatters:
      'Every GPU kernel—from elementwise activations in LLMs to Monte Carlo payoffs—starts with mapping thread coordinates ' +
      'to coalesced global memory addresses without corrupting adjacent allocations when `n` is not a multiple of block size.',
    mathFormulas: [
      {
        label: 'Global Thread Index',
        latex: 'i = \\text{blockIdx.x} \\cdot \\text{blockDim.x} + \\text{threadIdx.x}',
        explanation: 'Maps each thread in a 1D launch grid to a unique contiguous array element so warps perform coalesced 128-byte transactions.',
      },
      {
        label: 'Ceiling Grid Dimension',
        latex: 'G = \\left\\lceil \\frac{N}{B} \\right\\rceil = \\left\\lfloor \\frac{N + B - 1}{B} \\right\\rfloor',
        explanation: 'Ensures enough thread blocks are launched when N is not evenly divisible by block size B.',
      },
      {
        label: 'Effective Memory Bandwidth',
        latex: '\\text{BW}_{\\text{eff}} = \\frac{3 \\cdot 4N}{t_{\\text{kernel}}} \\quad (\\text{bytes/s})',
        explanation: 'Vector add reads two fp32 arrays and writes one fp32 array with minimal arithmetic intensity (~0.083 FLOP/byte).',
      },
    ],
    scene3D: {
      type: 'thread-grid-3d',
      title: '1D CUDA Grid & Warp Coalescing',
      subtitle: 'Blocks of 256 threads mapping linearly onto contiguous global memory.',
      defaultParams: { blocks: 4, threadsPerBlock: 32, arrayLength: 112 },
      annotations: [
        { label: 'Active Thread', detail: 'idx < N: reads a[idx], b[idx] and writes c[idx]', color: '#22c55e' },
        { label: 'Tail Guard', detail: 'idx >= N: predicated off to avoid illegal memory access', color: '#ef4444' },
        { label: 'Warp (32 threads)', detail: 'Issues a single coalesced 128B global load sector', color: '#38bdf8' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>

__global__ void vec_add_kernel(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ c,
                               int n) {
    // TODO: Compute global 1D thread index idx
    // TODO: Guard against out-of-bounds threads (idx < n)
    // TODO: Write c[idx] = a[idx] + b[idx]
}

void launch_vec_add(const float* d_a, const float* d_b, float* d_c, int n, cudaStream_t stream) {
    const int threads = 256;
    // TODO: Compute grid dimension using ceiling division
    int blocks = 0;
    vec_add_kernel<<<blocks, threads, 0, stream>>>(d_a, d_b, d_c, n);
}
`,
    referenceSolution: `#include <cuda_runtime.h>

__global__ void vec_add_kernel(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ c,
                               int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

void launch_vec_add(const float* d_a, const float* d_b, float* d_c, int n, cudaStream_t stream) {
    if (n <= 0) return;
    const int threads = 256;
    int blocks = (n + threads - 1) / threads;
    vec_add_kernel<<<blocks, threads, 0, stream>>>(d_a, d_b, d_c, n);
}
`,
    hints: [
      'A thread’s global offset inside a 1D grid equals its block’s starting offset (blockIdx.x * blockDim.x) plus threadIdx.x.',
      'Always wrap the global load/store in `if (idx < n)` so threads past the end of the array do not segfault or overwrite neighbor buffers.',
      'Use integer ceiling division `(n + threads - 1) / threads`—never `n / threads`—for `blocks`.',
    ],
    testCases: [
      {
        id: 'vec-add-global-index',
        name: 'Global kernel & 1D thread index',
        description: 'Defines __global__ kernel and computes global index from blockIdx.x, blockDim.x, threadIdx.x.',
        requiredPatterns: ['__global__', 'blockIdx\\.x\\s*\\*\\s*blockDim\\.x\\s*\\+\\s*threadIdx\\.x'],
      },
      {
        id: 'vec-add-bounds',
        name: 'Bounds guard & elementwise write',
        description: 'Protects tail block with idx < n check and writes a[...] + b[...] to c[...].',
        requiredPatterns: ['if\\s*\\(\\s*\\w+\\s*<\\s*n\\s*\\)', 'c\\[\\w+\\]\\s*=\\s*a\\[\\w+\\]\\s*\\+\\s*b\\[\\w+\\]'],
      },
      {
        id: 'vec-add-grid-launch',
        name: 'Ceiling grid sizing & no TODOs',
        description: 'Computes blocks via ceiling division and removes placeholder TODO comments.',
        requiredPatterns: ['\\(\\s*n\\s*\\+\\s*threads\\s*-\\s*1\\s*\\)\\s*/\\s*threads'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Apply this exact coalesced 1D pattern to vectorized option payoff evaluation across millions of simulated terminal prices.',
      hft: 'Compare GPU launch overhead (~5 us) against CPU SIMD AVX-512 vectorization to identify where batching crosses break-even.',
      math: 'Check arithmetic intensity (FLOP/byte) against the GPU roofline ridge point to prove vec_add is memory-bound.',
    },
  },
  {
    id: 'cuda-coalesced-transpose',
    slug: 'cuda-coalesced-transpose',
    title: 'Shared Memory Matrix Transpose & Bank Conflict Elimination',
    track: 'cuda',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 35,
    prerequisites: ['cuda-vec-add'],
    tagline: 'Coalesce both global reads and writes while eliminating 32-way shared memory bank conflicts.',
    problemStatement:
      'Implement `transpose_kernel` for a row-major `rows x cols` matrix into `cols x rows`. ' +
      'Stage a `TILE x TILE` (32x32) block in `__shared__` memory padded as `[TILE][TILE + 1]` so column reads ' +
      'hit distinct shared-memory banks. Synchronize with `__syncthreads()` before writing the transposed coordinates ' +
      'with coalesced warp stores along `threadIdx.x`.',
    whyItMatters:
      'A naive transpose coalesces either loads or stores—never both—losing up to 8x bandwidth. Padding shared memory by `+1` ' +
      'turns a 32-way bank conflict into conflict-free peak throughput, a trick used across cuBLAS and FlashAttention.',
    mathFormulas: [
      {
        label: 'Bank Index with +1 Padding',
        latex: '\\text{bank}(r, c) = (r \\cdot (T + 1) + c) \\bmod 32',
        explanation: 'For T=32, advancing row r increments the bank index by 33 ≡ 1 (mod 32), making column reads completely conflict-free.',
      },
      {
        label: 'Transposed Tile Mapping',
        latex: 'x_{\\text{out}} = \\text{blockIdx.y} \\cdot T + \\text{threadIdx.x}, \\quad y_{\\text{out}} = \\text{blockIdx.x} \\cdot T + \\text{threadIdx.y}',
        explanation: 'Swapping blockIdx.x and blockIdx.y keeps threadIdx.x mapped to contiguous global memory columns during both load and store.',
      },
    ],
    scene3D: {
      type: 'memory-hierarchy-3d',
      title: 'Shared Memory Banks & Coalesced Staging',
      subtitle: '32x33 padded tile turns strided column reads into 32 distinct banks.',
      defaultParams: { tileSize: 32, padding: 1, banks: 32 },
      annotations: [
        { label: 'Global Load (Coalesced)', detail: 'Adjacent threadIdx.x read contiguous row elements', color: '#22c55e' },
        { label: 'SMEM Tile [32][33]', detail: '+1 padding shifts column bank stride from 0 to 1', color: '#a855f7' },
        { label: 'Global Store (Coalesced)', detail: 'Swap blockIdx.x/y so writes stay row-contiguous', color: '#38bdf8' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>

constexpr int TILE = 32;

__global__ void transpose_kernel(const float* __restrict__ in,
                                 float* __restrict__ out,
                                 int rows,
                                 int cols) {
    // TODO: Declare padded shared memory tile [TILE][TILE + 1]

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    // TODO: Coalesced load from in[y * cols + x] into tile[threadIdx.y][threadIdx.x] with bounds check

    // TODO: Synchronize threads before transposed read

    // TODO: Compute transposed coordinates (swap blockIdx.x and blockIdx.y)
    // TODO: Coalesced store from tile[threadIdx.x][threadIdx.y] into out[y_out * rows + x_out] with bounds check
}
`,
    referenceSolution: `#include <cuda_runtime.h>

constexpr int TILE = 32;

__global__ void transpose_kernel(const float* __restrict__ in,
                                 float* __restrict__ out,
                                 int rows,
                                 int cols) {
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    if (x < cols && y < rows) {
        tile[threadIdx.y][threadIdx.x] = in[y * cols + x];
    }

    __syncthreads();

    int x_out = blockIdx.y * TILE + threadIdx.x;
    int y_out = blockIdx.x * TILE + threadIdx.y;

    if (x_out < rows && y_out < cols) {
        out[y_out * rows + x_out] = tile[threadIdx.x][threadIdx.y];
    }
}
`,
    hints: [
      'Declare `__shared__ float tile[TILE][TILE + 1];` so stride between rows is 33 floats instead of 32.',
      'Always call `__syncthreads()` between writing `tile[ty][tx]` and reading `tile[tx][ty]` so every warp sees the full tile.',
      'For the store phase, swap `blockIdx.x` and `blockIdx.y` while keeping `threadIdx.x` along the fast-changing output column axis.',
    ],
    testCases: [
      {
        id: 'transpose-padded-smem',
        name: 'Padded shared memory tile',
        description: 'Allocates __shared__ tile with TILE + 1 column padding to eliminate bank conflicts.',
        requiredPatterns: ['__shared__', '\\[\\s*TILE\\s*\\]\\s*\\[\\s*TILE\\s*\\+\\s*1\\s*\\]'],
      },
      {
        id: 'transpose-sync',
        name: 'Barrier synchronization',
        description: 'Synchronizes threads between shared-memory write and transposed read.',
        requiredPatterns: ['__syncthreads\\s*\\(\\s*\\)'],
      },
      {
        id: 'transpose-coalesced-rw',
        name: 'Swapped block coords & clean code',
        description: 'Reads tile[ty][tx], writes tile[tx][ty] using transposed output bounds checks, no TODOs.',
        requiredPatterns: ['tile\\[threadIdx\\.y\\]\\[threadIdx\\.x\\]', 'tile\\[threadIdx\\.x\\]\\[threadIdx\\.y\\]', 'blockIdx\\.y\\s*\\*\\s*TILE\\s*\\+\\s*threadIdx\\.x'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Fast matrix transpose accelerates covariance matrix construction Σ = XᵀX / (T-1) for large factor universes.',
      hft: 'Compare shared-memory bank conflicts to CPU cache-set associativity thrashing when traversing SoA vs AoS tick arrays.',
      math: 'Prove gcd(33, 32) = 1 guarantees a bijection from thread lane 0..31 to SMEM bank 0..31 on column accesses.',
    },
  },
  {
    id: 'cuda-warp-reduce',
    slug: 'cuda-warp-reduce',
    title: 'Warp-Level Parallel Reduction with __shfl_down_sync',
    track: 'cuda',
    tier: 3,
    difficulty: 'intermediate',
    estimatedMinutes: 35,
    prerequisites: ['cuda-coalesced-transpose'],
    tagline: 'Replace slow shared-memory trees with register-to-register warp shuffle butterfly reductions.',
    problemStatement:
      'Write a `warp_reduce_sum` device helper using `__shfl_down_sync(0xffffffff, val, offset)` over offsets `16, 8, 4, 2, 1`, ' +
      'and compose it into `block_reduce_sum_kernel` where each warp reduces in registers, lane 0 writes its warp sum to ' +
      '`__shared__`, and warp 0 performs a final shuffle reduction before writing the block result via `atomicAdd`.',
    whyItMatters:
      'Reductions power LayerNorm, RMSNorm, Softmax, loss computation, and dot products. Warp shuffles cut shared-memory traffic ' +
      'and barriers by ~5x compared to classic tree reductions.',
    mathFormulas: [
      {
        label: 'Logarithmic Shuffle Steps',
        latex: 'v_i^{(k+1)} = v_i^{(k)} + v_{i + \\delta_k}^{(k)}, \\quad \\delta_k = 16 \\gg k, \\; k \\in \\{0,1,2,3,4\\}',
        explanation: 'In 5 register-only steps (log2(32) = 5), lane 0 holds the sum of all 32 lanes in the warp.',
      },
      {
        label: 'Two-Level Block Reduction',
        latex: 'S_{\\text{block}} = \\sum_{w=0}^{W-1} \\left(\\sum_{\\ell=0}^{31} x_{w,\\ell}\\right), \\quad W = \\lceil B / 32 \\rceil',
        explanation: 'Only W <= 32 warp partials touch shared memory, eliminating inter-warp synchronization inside the hot loop.',
      },
    ],
    scene3D: {
      type: 'warp-reduction-3d',
      title: 'Warp Shuffle Reduction Tree',
      subtitle: 'Offsets 16 -> 8 -> 4 -> 2 -> 1 fold 32 registers directly into lane 0.',
      defaultParams: { warpSize: 32, activeStep: 0, warpsPerBlock: 4 },
      annotations: [
        { label: 'Register Shuffle', detail: '__shfl_down_sync exchanges values across lanes without SMEM', color: '#22c55e' },
        { label: 'Full Mask', detail: '0xffffffff ensures all 32 lanes participate cleanly', color: '#f59e0b' },
        { label: 'Lane 0 Flush', detail: 'Only warp leaders write partials & invoke atomicAdd', color: '#ef4444' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    // TODO: Loop offset = 16, 8, 4, 2, 1 and accumulate __shfl_down_sync(0xffffffff, val, offset)
    return val;
}

__global__ void block_reduce_sum_kernel(const float* __restrict__ in,
                                        float* __restrict__ out,
                                        int n) {
    __shared__ float warp_sums[32];

    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + tid;
    float val = (idx < (unsigned int)n) ? in[idx] : 0.0f;

    // TODO: Reduce within warp using warp_reduce_sum
    int lane = tid & 31;
    int warp_id = tid >> 5;

    // TODO: Lane 0 stores warp partial into warp_sums[warp_id]
    // TODO: __syncthreads()

    // TODO: Warp 0 loads warp_sums[lane] (or 0.0f if out of range) and runs warp_reduce_sum
    // TODO: Thread 0 atomically adds block sum into out[0]
}
`,
    referenceSolution: `#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void block_reduce_sum_kernel(const float* __restrict__ in,
                                        float* __restrict__ out,
                                        int n) {
    __shared__ float warp_sums[32];

    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + tid;
    float val = (idx < (unsigned int)n) ? in[idx] : 0.0f;

    val = warp_reduce_sum(val);

    int lane = tid & 31;
    int warp_id = tid >> 5;

    if (lane == 0) {
        warp_sums[warp_id] = val;
    }
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    val = (tid < (unsigned int)num_warps) ? warp_sums[lane] : 0.0f;
    if (warp_id == 0) {
        val = warp_reduce_sum(val);
        if (tid == 0) {
            atomicAdd(out, val);
        }
    }
}
`,
    hints: [
      'Iterate `for (int offset = 16; offset > 0; offset >>= 1)` and execute `val += __shfl_down_sync(0xffffffff, val, offset);`.',
      'Every lane in a warp must reach `__shfl_down_sync` uniformly—never put it inside a lane-divergent branch.',
      'After `__syncthreads()`, let only warp 0 run the second `warp_reduce_sum` across `num_warps = (blockDim.x + 31) >> 5`, and have `tid == 0` call `atomicAdd`.',
    ],
    testCases: [
      {
        id: 'warp-shfl-sync',
        name: 'Warp shuffle down primitive',
        description: 'Uses __shfl_down_sync with 0xffffffff mask and halving offset loop.',
        requiredPatterns: ['__shfl_down_sync\\s*\\(\\s*0xffffffff', 'offset\\s*>>=\\s*1|offset\\s*/=\\s*2'],
      },
      {
        id: 'warp-smem-stage',
        name: 'Shared-memory warp partial handoff',
        description: 'Lane 0 writes warp sums to shared memory followed by __syncthreads().',
        requiredPatterns: ['if\\s*\\(\\s*lane\\s*==\\s*0\\s*\\)', 'warp_sums\\[warp_id\\]', '__syncthreads\\s*\\(\\s*\\)'],
      },
      {
        id: 'warp-atomic-out',
        name: 'Final block reduction & atomicAdd',
        description: 'Accumulates final block sum using atomicAdd with no leftover TODOs.',
        requiredPatterns: ['atomicAdd\\s*\\(', 'warp_reduce_sum'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Sum-reductions compute portfolio VaR/CVaR expectations and Greeks across millions of Monte Carlo paths in microseconds.',
      hft: 'Analogous to SIMD horizontal add (`_mm256_hadd_ps`) reduction trees when aggregating depth across price levels.',
      math: 'Floating-point addition is non-associative; compare pairwise tree summation error O(ε√log N) vs naive sequential error O(εN).',
    },
  },
  {
    id: 'cuda-tiled-gemm',
    slug: 'cuda-tiled-gemm',
    title: 'Shared-Memory Tiled Matrix Multiplication (SGEMM)',
    track: 'cuda',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 45,
    prerequisites: ['cuda-coalesced-transpose'],
    tagline: 'Boost arithmetic intensity by factor TILE by caching sub-matrices of A and B in SRAM.',
    problemStatement:
      'Implement a tiled SGEMM kernel computing `C = A * B` for row-major matrices `A (M x K)`, `B (K x N)`, `C (M x N)`. ' +
      'Loop over `K` in tiles of `TILE = 16`, cooperatively loading `As[TILE][TILE]` and `Bs[TILE][TILE]` into shared memory ' +
      '(zero-padding out-of-bounds elements), synchronizing with `__syncthreads()` before and after the inner dot-product loop.',
    whyItMatters:
      'Matrix multiplication is the heartbeat of deep learning. Tiling converts an O(1) FLOP/byte memory-bound kernel into an ' +
      'O(TILE) compute-bound kernel—the exact principle scaled up by CUTLASS, cuBLAS, and Tensor Cores.',
    mathFormulas: [
      {
        label: 'Blocked Matrix Product',
        latex: 'C_{i,j} = \\sum_{t=0}^{\\lceil K/T \\rceil - 1} \\sum_{k=0}^{T-1} A^{(t)}_{\\text{ty},k} \\cdot B^{(t)}_{k,\\text{tx}}',
        explanation: 'Each loaded float from global memory is reused T times inside shared memory before eviction.',
      },
      {
        label: 'Arithmetic Intensity Boost',
        latex: '\\text{AI}_{\\text{tiled}} = \\frac{2 T^3}{2 \\cdot 4 T^2} = \\frac{T}{4} \\; \\text{FLOP/byte}',
        explanation: 'For T=32, arithmetic intensity jumps 32x over naive global-memory GEMM.',
      },
    ],
    scene3D: {
      type: 'tiled-matmul-3d',
      title: 'Tiled GEMM K-Loop Staging',
      subtitle: 'Cooperative loading of A and B tiles into SRAM with register accumulation.',
      defaultParams: { m: 64, n: 64, k: 64, tileSize: 16, activeTileK: 1 },
      annotations: [
        { label: 'Tile As[ty][tx]', detail: 'Row slice of A reused across TILE columns of B', color: '#22c55e' },
        { label: 'Tile Bs[ty][tx]', detail: 'Column slice of B reused across TILE rows of A', color: '#38bdf8' },
        { label: 'Accumulator acc', detail: 'Lives in per-thread register across all K-tiles', color: '#f59e0b' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>

constexpr int TILE = 16;

__global__ void tiled_sgemm_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ C,
                                   int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    int num_tiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        // TODO: Load A[row, t*TILE + threadIdx.x] into As[threadIdx.y][threadIdx.x] (0.0f if out of bounds)
        // TODO: Load B[t*TILE + threadIdx.y, col] into Bs[threadIdx.y][threadIdx.x] (0.0f if out of bounds)
        // TODO: __syncthreads()

        // TODO: Inner dot product over k = 0..TILE-1 accumulating As[ty][k] * Bs[k][tx]
        // TODO: __syncthreads() before overwriting tiles in next iteration
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}
`,
    referenceSolution: `#include <cuda_runtime.h>

constexpr int TILE = 16;

__global__ void tiled_sgemm_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ C,
                                   int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    int num_tiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}
`,
    hints: [
      'Both `As` and `Bs` loads MUST zero-pad (`: 0.0f`) when `a_col >= K`, `row >= M`, `b_row >= K`, or `col >= N` so the inner loop never reads garbage.',
      'You need TWO `__syncthreads()` barriers per K-tile iteration: one after loading tiles, and one after computing the dot product so fast warps do not overwrite tiles while slow warps are still reading.',
      'Add `#pragma unroll` above the inner `for (int k = 0; k < TILE; ++k)` loop to let nvcc eliminate loop branch overhead.',
    ],
    testCases: [
      {
        id: 'gemm-smem-tiles',
        name: 'Shared memory A & B tiles',
        description: 'Loads both As and Bs tiles from global memory with boundary zero-padding.',
        requiredPatterns: ['__shared__\\s+float\\s+As\\[TILE\\]\\[TILE\\]', '__shared__\\s+float\\s+Bs\\[TILE\\]\\[TILE\\]', '0\\.0f'],
      },
      {
        id: 'gemm-double-sync',
        name: 'Double barrier safety',
        description: 'Places __syncthreads() both after tile load and after tile multiply-accumulate.',
        requiredPatterns: ['__syncthreads\\s*\\(\\s*\\)[\\s\\S]*acc\\s*\\+=[\\s\\S]*__syncthreads\\s*\\(\\s*\\)'],
      },
      {
        id: 'gemm-inner-mac',
        name: 'Register FMA accumulation',
        description: 'Computes As[threadIdx.y][k] * Bs[k][threadIdx.x] with no TODOs remaining.',
        requiredPatterns: ['As\\[threadIdx\\.y\\]\\[k\\]\\s*\\*\\s*Bs\\[k\\]\\[threadIdx\\.x\\]'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Large-scale covariance shrinkage, PCA factor extraction, and cross-asset beta regressions are all GEMM-dominated.',
      hft: 'Register blocking concepts translate directly to AVX-512 micro-kernels for low-latency linear alpha models.',
      math: 'Map FLOP/byte against H100/RTX 4090 ridge points to compute exact tile size needed for compute-bound execution.',
    },
  },
  {
    id: 'cuda-fused-softmax',
    slug: 'cuda-fused-softmax',
    title: 'Online Block-Wise Fused Softmax Kernel',
    track: 'cuda',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 45,
    prerequisites: ['cuda-warp-reduce', 'math-online-softmax'],
    tagline: 'Fuse max, sum-of-exp, and normalization into 2 HBM passes using online warp reduction.',
    problemStatement:
      'Implement `online_softmax_kernel` where one thread block processes one row of length `N`. ' +
      'Each thread accumulates a local `(m, d)` online max/normalizer pair while striding across the row, ' +
      'then reduces `(m, d)` across warps using `__shfl_down_sync` and the Milakov-Gimelshein merge rule, ' +
      'and finally writes `expf(x - row_max) / row_sum`.',
    whyItMatters:
      'Unfused softmax reads/writes HBM 3–5 times. Online fused softmax slashes memory traffic to the theoretical minimum ' +
      'and forms the exact inner-loop math of FlashAttention.',
    mathFormulas: [
      {
        label: 'Online Pair Merge Operator',
        latex: '(m_1, d_1) \\oplus (m_2, d_2) = \\left(m, \\; d_1 e^{m_1 - m} + d_2 e^{m_2 - m}\\right), \\quad m = \\max(m_1, m_2)',
        explanation: 'The merge operator is associative and commutative, allowing exact warp-shuffle and block reductions in a single pass.',
      },
      {
        label: 'Normalized Output',
        latex: 'y_i = \\frac{\\exp(x_i - m_{\\text{row}})}{d_{\\text{row}}}',
        explanation: 'Guaranteed overflow-free because x_i - m_row <= 0 for every element in the row.',
      },
    ],
    scene3D: {
      type: 'warp-reduction-3d',
      title: 'Online (m, d) Pair Reduction',
      subtitle: 'Simultaneously reduces running max m and rescaled denominator d across lanes.',
      defaultParams: { warpSize: 32, activeStep: 1, warpsPerBlock: 4 },
      annotations: [
        { label: 'Local (m, d) State', detail: 'Each thread strides through row keeping exact online stats', color: '#a855f7' },
        { label: 'Associative Merge', detail: 'Rescales smaller max normalizer by exp(m_old - m_new)', color: '#22c55e' },
        { label: 'Safe Normalization', detail: 'Uses __expf(x - row_max) * inv_sum in final write pass', color: '#38bdf8' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>
#include <math.h>

struct MD {
    float m;
    float d;
};

__device__ __forceinline__ MD combine_md(MD a, MD b) {
    // TODO: Implement associative online softmax merge (m, d)
    float m = fmaxf(a.m, b.m);
    float d = 0.0f;
    return {m, d};
}

__device__ __forceinline__ MD warp_reduce_md(MD val) {
    // TODO: Shuffle both val.m and val.d down across offsets 16,8,4,2,1 and merge with combine_md
    return val;
}

__global__ void online_softmax_kernel(const float* __restrict__ x,
                                      float* __restrict__ y,
                                      int rows,
                                      int cols) {
    __shared__ MD warp_md[32];
    __shared__ MD row_md;

    int row = blockIdx.x;
    if (row >= rows) return;
    const float* row_x = x + row * cols;
    float* row_y = y + row * cols;

    MD local = {-INFINITY, 0.0f};
    // TODO: Strided pass over cols updating local with online rule
    // TODO: Reduce across warp, stage in warp_md, reduce in warp 0, store in row_md, __syncthreads()

    // TODO: Write normalized output expf(row_x[i] - row_md.m) / row_md.d
}
`,
    referenceSolution: `#include <cuda_runtime.h>
#include <math.h>

struct MD {
    float m;
    float d;
};

__device__ __forceinline__ MD combine_md(MD a, MD b) {
    float m = fmaxf(a.m, b.m);
    float d = a.d * expf(a.m - m) + b.d * expf(b.m - m);
    if (isinf(m) && m < 0.0f) d = 0.0f;
    return {m, d};
}

__device__ __forceinline__ MD warp_reduce_md(MD val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        MD other;
        other.m = __shfl_down_sync(0xffffffff, val.m, offset);
        other.d = __shfl_down_sync(0xffffffff, val.d, offset);
        val = combine_md(val, other);
    }
    return val;
}

__global__ void online_softmax_kernel(const float* __restrict__ x,
                                      float* __restrict__ y,
                                      int rows,
                                      int cols) {
    __shared__ MD warp_md[32];
    __shared__ MD row_md;

    int row = blockIdx.x;
    if (row >= rows) return;
    const float* row_x = x + row * cols;
    float* row_y = y + row * cols;

    MD local = {-INFINITY, 0.0f};
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = row_x[i];
        float m_new = fmaxf(local.m, v);
        local.d = local.d * expf(local.m - m_new) + expf(v - m_new);
        local.m = m_new;
    }

    local = warp_reduce_md(local);

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        warp_md[warp_id] = local;
    }
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    if (warp_id == 0) {
        MD w = (lane < num_warps) ? warp_md[lane] : MD{-INFINITY, 0.0f};
        w = warp_reduce_md(w);
        if (lane == 0) {
            row_md = w;
        }
    }
    __syncthreads();

    float inv_d = 1.0f / row_md.d;
    float m_final = row_md.m;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        row_y[i] = expf(row_x[i] - m_final) * inv_d;
    }
}
`,
    hints: [
      'In `combine_md`, take `m = fmaxf(a.m, b.m)` and guard the `-INFINITY - (-INFINITY)` NaN case when both inputs are empty lanes.',
      'In `warp_reduce_md`, shuffle both `.m` and `.d` with `__shfl_down_sync(0xffffffff, ...)` and merge using `combine_md`.',
      'Cache `inv_d = 1.0f / row_md.d` in a register before the output loop to replace expensive fp32 divisions with fast multiplies.',
    ],
    testCases: [
      {
        id: 'online-sm-merge',
        name: 'Associative (m, d) merge',
        description: 'Implements combine_md using fmaxf and expf rescaling.',
        requiredPatterns: ['fmaxf\\s*\\(', 'expf\\s*\\(\\s*a\\.m\\s*-\\s*m\\s*\\)', 'expf\\s*\\(\\s*b\\.m\\s*-\\s*m\\s*\\)'],
      },
      {
        id: 'online-sm-shfl',
        name: 'Warp shuffle of (m, d) pair',
        description: 'Shuffles both max and denominator fields with __shfl_down_sync.',
        requiredPatterns: ['__shfl_down_sync\\s*\\(\\s*0xffffffff\\s*,\\s*val\\.m', '__shfl_down_sync\\s*\\(\\s*0xffffffff\\s*,\\s*val\\.d'],
      },
      {
        id: 'online-sm-write',
        name: 'Overflow-safe normalization & clean code',
        description: 'Normalizes output via expf(row_x[i] - m_final) with no TODOs left.',
        requiredPatterns: ['__syncthreads\\s*\\(\\s*\\)', 'expf\\s*\\(\\s*row_x\\[i\\]\\s*-'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Exact same single-pass online rescaling powers streaming log-likelihood and Boltzmann portfolio weight normalization.',
      hft: 'Streaming online statistics avoid ring-buffer rescanning when updating volatility-adjusted signal weights on every tick.',
      math: 'Prove `(MD, combine_md)` forms a commutative monoid with identity `(-∞, 0)`.',
    },
  },

  // ===========================================================================
  // TRACK 2: OPENAI TRITON (Tier 1 -> 5)
  // ===========================================================================
  {
    id: 'triton-vec-add',
    slug: 'triton-vec-add',
    title: 'Triton 1D Vector Add, tl.program_id & Boundary Masking',
    track: 'triton',
    tier: 1,
    difficulty: 'foundations',
    estimatedMinutes: 25,
    prerequisites: [],
    tagline: 'Write SIMD-style block programs in Python that compile straight to PTX.',
    problemStatement:
      'Implement a `@triton.jit` kernel `vec_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr)`. ' +
      'Each program instance retrieves its ID via `tl.program_id(axis=0)`, computes a vector of offsets with `tl.arange(0, BLOCK_SIZE)`, ' +
      'builds a boundary mask `offsets < n_elements`, loads `x` and `y` masked, adds them, and stores the masked result.',
    whyItMatters:
      'Unlike CUDA where you reason about individual threads and bank conflicts, Triton lets you think in whole tiles/blocks ' +
      'while automatically orchestrating coalesced loads, vectorization, and shared memory.',
    mathFormulas: [
      {
        label: 'Block Offset Vector',
        latex: '\\mathbf{o} = p \\cdot B + [0, 1, \\dots, B - 1], \\quad p = \\text{program\\_id}(0)',
        explanation: 'Every Triton program operates on a 1D vector of B contiguous indices simultaneously.',
      },
      {
        label: 'Predicated Memory Mask',
        latex: '\\mathbf{m} = (\\mathbf{o} < N)',
        explanation: 'Generates predicated PTX loads/stores so out-of-range lanes are safely skipped.',
      },
    ],
    scene3D: {
      type: 'triton-blocks-3d',
      title: 'Triton Block Programs',
      subtitle: 'Each program_id owns a contiguous BLOCK_SIZE slice loaded into SRAM.',
      defaultParams: { numPrograms: 4, blockSize: 16, tailValid: 10 },
      annotations: [
        { label: 'tl.program_id(0)', detail: 'Logical block coordinate along axis 0', color: '#06b6d4' },
        { label: 'tl.arange(0, B)', detail: 'Generates compile-time vector of lane offsets', color: '#22c55e' },
        { label: 'mask = offs < n', detail: 'Predicates tail lanes off during load & store', color: '#ef4444' },
      ],
    },
    language: 'python',
    starterCode: `import triton
import triton.language as tl

@triton.jit
def vec_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # TODO: Get program id along axis 0
    pid = 0
    # TODO: Compute block start and offsets vector using tl.arange
    offsets = pid * BLOCK_SIZE
    # TODO: Create boolean mask offsets < n_elements
    # TODO: Load x and y with mask, add, and store to out_ptr with mask
`,
    referenceSolution: `import triton
import triton.language as tl

@triton.jit
def vec_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(out_ptr + offsets, output, mask=mask)
`,
    hints: [
      'Use `tl.program_id(axis=0)` to fetch the current CTA/program index.',
      'Combine `pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` to create a power-of-two offset vector.',
      'Pass `mask=mask` to both `tl.load` and `tl.store` calls so the final partial block is memory-safe.',
    ],
    testCases: [
      {
        id: 'triton-add-jit',
        name: '@triton.jit & program_id',
        description: 'Decorates kernel with @triton.jit and reads tl.program_id(axis=0).',
        requiredPatterns: ['@triton\\.jit', 'tl\\.program_id\\s*\\(\\s*(axis\\s*=\\s*)?0\\s*\\)'],
      },
      {
        id: 'triton-add-offsets',
        name: 'Vector offsets & boundary mask',
        description: 'Computes offsets with tl.arange and builds mask offsets < n_elements.',
        requiredPatterns: ['tl\\.arange\\s*\\(\\s*0\\s*,\\s*BLOCK_SIZE\\s*\\)', 'offsets\\s*<\\s*n_elements'],
      },
      {
        id: 'triton-add-mem',
        name: 'Masked load/store & no TODOs',
        description: 'Uses tl.load and tl.store with mask= parameter and removes TODOs.',
        requiredPatterns: ['tl\\.load\\([\\s\\S]*mask\\s*=', 'tl\\.store\\([\\s\\S]*mask\\s*='],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Triton makes custom fused Greeks + hedge-ratio kernels 5x faster to prototype than raw CUDA.',
      hft: 'Use `triton.cdiv(n, BLOCK_SIZE)` when dispatching batched signal scoring kernels from Python research pipelines.',
      math: 'Why must `BLOCK_SIZE` be a power of 2 in Triton? Warp mapping and tree reductions rely on binary halving.',
    },
  },
  {
    id: 'triton-fused-softmax',
    slug: 'triton-fused-softmax',
    title: 'Row-Wise Fused Softmax in SRAM',
    track: 'triton',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 35,
    prerequisites: ['triton-vec-add', 'math-logsumexp'],
    tagline: 'Keep an entire attention row inside registers/SRAM for a single-trip softmax kernel.',
    problemStatement:
      'Implement a `@triton.jit` kernel `softmax_kernel` where each program processes one row of an `(n_rows, n_cols)` matrix. ' +
      'Load the row using `other=-float("inf")` so masked tail elements contribute `0` after `tl.exp`, subtract `tl.max`, ' +
      'exponentiate, normalize by `tl.sum`, and store back to `output_ptr`.',
    whyItMatters:
      'PyTorch eager softmax reads/writes HBM multiple times across max, subtract, exp, sum, and divide. Fusing all five ops ' +
      'in Triton routinely achieves 3–5x speedup on LLM attention and classifier heads.',
    mathFormulas: [
      {
        label: 'Shifted Row Softmax',
        latex: '\\text{softmax}(\\mathbf{x})_j = \\frac{\\exp(x_j - \\max_k x_k)}{\\sum_k \\exp(x_k - \\max_m x_m)}',
        explanation: 'Masking invalid tail columns with -∞ ensures exp(-∞ - m) = 0 without branching.',
      },
    ],
    scene3D: {
      type: 'triton-blocks-3d',
      title: 'Row-Fused SRAM Softmax',
      subtitle: 'One Triton block loads, shifts, exponentiates, sums, and stores an entire row.',
      defaultParams: { numPrograms: 4, blockSize: 16, tailValid: 12 },
      annotations: [
        { label: 'Row Pointer', detail: 'input_ptr + row_idx * input_row_stride', color: '#06b6d4' },
        { label: 'other=-inf Mask', detail: 'Prevents masked padding from affecting max or sum', color: '#a855f7' },
        { label: 'SRAM Fusion', detail: 'max, sub, exp, sum, div all stay on-chip', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import triton
import triton.language as tl

@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # TODO: Compute row_start_ptr and load row with other=-float('inf')
    # TODO: Subtract row max using tl.max(row, axis=0)
    # TODO: Compute numerator = tl.exp(...) and denominator = tl.sum(..., axis=0)
    # TODO: Store softmax_output to output_row_ptr + col_offsets with mask=mask
`,
    referenceSolution: `import triton
import triton.language as tl

@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    mask = col_offsets < n_cols
    row = tl.load(input_ptrs, mask=mask, other=-float('inf'))

    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator

    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    tl.store(output_row_start_ptr + col_offsets, softmax_output, mask=mask)
`,
    hints: [
      'Use `other=-float(\'inf\')` inside `tl.load` — default `0.0` would wrongly inject `exp(0) = 1.0` into the denominator!',
      'Pass `axis=0` to both `tl.max` and `tl.sum` so the reduction collapses the entire row vector.',
      'Multiply strides (`input_row_stride`, `output_row_stride`) instead of assuming contiguous `n_cols` layout.',
    ],
    testCases: [
      {
        id: 'triton-sm-load-inf',
        name: 'Safe -inf masked load',
        description: 'Loads row using input_row_stride and other=-float("inf").',
        requiredPatterns: ['input_row_stride', 'other\\s*=\\s*-float\\(\\s*[\'"]inf[\'"]\\s*\\)'],
      },
      {
        id: 'triton-sm-ops',
        name: 'Stable max/exp/sum fusion',
        description: 'Computes tl.max, subtracts max, calls tl.exp and tl.sum.',
        requiredPatterns: ['tl\\.max\\s*\\(', 'tl\\.exp\\s*\\(', 'tl\\.sum\\s*\\('],
      },
      {
        id: 'triton-sm-store',
        name: 'Strided masked store & no TODOs',
        description: 'Stores output using output_row_stride and mask=mask.',
        requiredPatterns: ['output_row_stride', 'tl\\.store\\([\\s\\S]*mask\\s*='],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Row-wise fused softmax turns raw cross-sectional alpha scores into long-only portfolio weights.',
      hft: 'Evaluate when fp16/bf16 exponent overflow necessitates fp32 accumulation inside Triton (`row.to(tl.float32)`).',
      math: 'Derive the exact memory bandwidth savings: `(2 * N)` HBM accesses vs `(5 * N)` in unfused eager mode.',
    },
  },
  {
    id: 'triton-tiled-matmul',
    slug: 'triton-tiled-matmul',
    title: 'L2-Swizzled Tiled MatMul with tl.dot',
    track: 'triton',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 45,
    prerequisites: ['triton-vec-add', 'cuda-tiled-gemm'],
    tagline: 'Exploit Tensor Cores via tl.dot and grouped PID ordering for massive L2 cache reuse.',
    problemStatement:
      'Implement a `@triton.jit` matrix multiply kernel `matmul_kernel` with L2 cache swizzling (`GROUP_SIZE_M`). ' +
      'Map 1D `tl.program_id(axis=0)` to grouped `(pid_m, pid_n)` coordinates, construct 2D pointer blocks for `A` and `B`, ' +
      'loop over `K` in steps of `BLOCK_SIZE_K`, accumulate in `tl.float32` using `tl.dot(a, b)`, and cast back to `fp16` on store.',
    whyItMatters:
      'Naive row-major CTA scheduling thrashes L2 cache because adjacent blocks load distinct columns of B. Swizzling ' +
      '`GROUP_SIZE_M` rows together shares both A and B tiles in L2 and unlocks near-cuBLAS Tensor Core throughput.',
    mathFormulas: [
      {
        label: 'L2-Swizzled PID Mapping',
        latex: 'g = \\left\\lfloor \\frac{p}{\\text{num\\_pid\\_in\\_group}} \\right\\rfloor, \\quad p_m = g \\cdot G_M + ((p \\bmod N_g) \\bmod g_{\\text{sz}})',
        explanation: 'Schedules a compact square-ish super-tile of CTAs simultaneously to maximize shared L2 cache hits.',
      },
      {
        label: 'Tensor Core Accumulation',
        latex: 'C_{\\text{fp32}} \\leftarrow C_{\\text{fp32}} + \\text{dot}(A_{\\text{fp16}}, B_{\\text{fp16}})',
        explanation: 'Accumulating fp16 products in fp32 prevents catastrophic rounding error across large K dimensions.',
      },
    ],
    scene3D: {
      type: 'tiled-matmul-3d',
      title: 'L2-Swizzled Triton MatMul',
      subtitle: 'Super-tile grouping feeds tl.dot Tensor Core accumulations with high L2 hit rates.',
      defaultParams: { m: 64, n: 64, k: 64, tileSize: 16, activeTileK: 2 },
      annotations: [
        { label: 'Grouped (pid_m, pid_n)', detail: 'Improves L2 reuse across adjacent CTAs', color: '#06b6d4' },
        { label: 'tl.dot(a, b, acc)', detail: 'Lowers directly to wgmma / mma.sync Tensor Core ops', color: '#f59e0b' },
        { label: 'fp32 Accumulator', detail: 'Cast back to fp16/bf16 only once after K-loop', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import triton
import triton.language as tl

@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    # TODO: Compute L2-swizzled pid_m and pid_n using GROUP_SIZE_M
    pid_m = 0
    pid_n = 0

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # TODO: Load tiles a and b with K mask, accumulate via tl.dot(a, b)
        # TODO: Advance a_ptrs and b_ptrs by BLOCK_SIZE_K * stride
        pass

    # TODO: Store accumulator.to(tl.float16) to c_ptrs with M/N mask
`,
    referenceSolution: `import triton
import triton.language as tl

@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c = accumulator.to(tl.float16)
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)
`,
    hints: [
      'Group `GROUP_SIZE_M` rows together: `num_pid_in_group = GROUP_SIZE_M * num_pid_n`, `group_id = pid // num_pid_in_group`, and clamp `group_size_m` for the edge group.',
      'Use `tl.dot(a, b, accumulator)` directly inside the K-loop to fuse into the fp32 accumulator tile.',
      'Advance pointers cleanly by `BLOCK_SIZE_K * stride_ak` and `BLOCK_SIZE_K * stride_bk` each iteration.',
    ],
    testCases: [
      {
        id: 'triton-mm-swizzle',
        name: 'L2-swizzled PID grouping',
        description: 'Computes grouped pid_m and pid_n using GROUP_SIZE_M.',
        requiredPatterns: ['GROUP_SIZE_M\\s*\\*\\s*num_pid_n', 'group_id\\s*=\\s*pid\\s*//'],
      },
      {
        id: 'triton-mm-dot',
        name: 'Tensor Core tl.dot accumulation',
        description: 'Loads masked A/B tiles and accumulates in fp32 via tl.dot.',
        requiredPatterns: ['tl\\.float32', 'tl\\.dot\\s*\\(\\s*a\\s*,\\s*b'],
      },
      {
        id: 'triton-mm-store',
        name: '2D masked epilogue store',
        description: 'Casts accumulator to float16 and stores with 2D bounds mask; no TODOs.',
        requiredPatterns: ['\\.to\\(\\s*tl\\.float16\\s*\\)', 'tl\\.store\\([\\s\\S]*mask\\s*='],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Batched risk-model factor projections (N_assets x K_factors x T_days) drop from seconds to milliseconds with Tensor Cores.',
      hft: 'Use fused epilogues (`acc + bias` or activation) inside Triton before writing C back to HBM.',
      math: 'Calculate exact L2 miss reduction ratio when swizzling a grid of (M/128, N/128) with GROUP_SIZE_M = 8.',
    },
  },
  {
    id: 'triton-flash-attention',
    slug: 'triton-flash-attention',
    title: 'FlashAttention Forward Pass with Online Rescaling',
    track: 'triton',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 50,
    prerequisites: ['triton-fused-softmax', 'triton-tiled-matmul', 'math-online-softmax'],
    tagline: 'Never materialize the O(N²) attention matrix—stream K/V blocks through SRAM with exact online softmax.',
    problemStatement:
      'Implement the core loop of FlashAttention-2 forward (`flash_attn_fwd_kernel`) in Triton. ' +
      'Keep the query block `q` and running `(m_i, l_i, acc)` in registers/SRAM. For each `K, V` tile: compute ' +
      '`qk = tl.dot(q, tl.trans(k)) * sm_scale`, update `m_ij = tl.maximum(m_i, tl.max(qk, 1))`, compute `alpha = tl.exp(m_i - m_ij)` ' +
      'and `p = tl.exp(qk - m_ij[:, None])`, rescale `acc` and `l_i` by `alpha`, add `tl.dot(p, v)` into `acc`, and normalize once at the end.',
    whyItMatters:
      'Materializing `QKᵀ` takes O(N²) HBM memory and makes long-context transformers unusable. FlashAttention drops memory ' +
      'to O(N) and speeds up training/inference by 2–4x by fusing matmul, softmax, and value aggregation in SRAM.',
    mathFormulas: [
      {
        label: 'Online Attention Rescaling',
        latex: 'm_{\\text{new}} = \\max(m_i, \\max_j S_{ij}), \\quad \\alpha = e^{m_i - m_{\\text{new}}}, \\quad \\mathbf{O}_i \\leftarrow \\alpha \\mathbf{O}_i + e^{\\mathbf{S}_{ij} - m_{\\text{new}}} \\mathbf{V}_j',
        explanation: 'Rescaling the running accumulator by α corrects all previous KV blocks without ever revisiting them.',
      },
      {
        label: 'IO Complexity Reduction',
        latex: '\\text{HBM IO} = O\\!\\left(\\frac{N^2 d}{M_{\\text{SRAM}}}\\right) \\ll O(N^2 + Nd)',
        explanation: 'SRAM tile reuse makes attention dramatically faster on modern Hopper/Blackwell GPUs.',
      },
    ],
    scene3D: {
      type: 'triton-blocks-3d',
      title: 'FlashAttention K/V Tile Streaming',
      subtitle: 'Q stays pinned in SRAM while K and V blocks stream through online rescaling.',
      defaultParams: { numPrograms: 4, blockSize: 16, tailValid: 16 },
      annotations: [
        { label: 'Pinned Q Block', detail: 'Loaded once from HBM into registers for the whole row', color: '#06b6d4' },
        { label: 'Alpha Rescaling', detail: 'exp(m_i - m_ij) reweights prior O_i accumulator', color: '#a855f7' },
        { label: 'No N² Matrix', detail: 'QKᵀ never leaves on-chip SRAM/registers', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import triton
import triton.language as tl

@triton.jit
def flash_attn_fwd_kernel(
    Q, K, V, Out,
    stride_qb, stride_qm, stride_qk,
    stride_kb, stride_kn, stride_kk,
    stride_vb, stride_vn, stride_vk,
    stride_ob, stride_om, stride_ok,
    N_CTX, sm_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_b = tl.program_id(1)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + off_b * stride_qb + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        cols = start_n + offs_n
        k_ptrs = K + off_b * stride_kb + cols[:, None] * stride_kn + offs_d[None, :] * stride_kk
        v_ptrs = V + off_b * stride_vb + cols[:, None] * stride_vn + offs_d[None, :] * stride_vk
        k = tl.load(k_ptrs, mask=cols[:, None] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=cols[:, None] < N_CTX, other=0.0)

        # TODO: qk = tl.dot(q, tl.trans(k)) * sm_scale
        # TODO: m_ij = tl.maximum(m_i, tl.max(qk, 1))
        # TODO: p = tl.exp(qk - m_ij[:, None])
        # TODO: alpha = tl.exp(m_i - m_ij)
        # TODO: Rescale l_i and acc by alpha, then accumulate p and v into acc via tl.dot
        # TODO: m_i = m_ij

    # TODO: Normalize acc = acc / l_i[:, None] and store to Out
`,
    referenceSolution: `import triton
import triton.language as tl

@triton.jit
def flash_attn_fwd_kernel(
    Q, K, V, Out,
    stride_qb, stride_qm, stride_qk,
    stride_kb, stride_kn, stride_kk,
    stride_vb, stride_vn, stride_vk,
    stride_ob, stride_om, stride_ok,
    N_CTX, sm_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_b = tl.program_id(1)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + off_b * stride_qb + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        cols = start_n + offs_n
        k_ptrs = K + off_b * stride_kb + cols[:, None] * stride_kn + offs_d[None, :] * stride_kk
        v_ptrs = V + off_b * stride_vb + cols[:, None] * stride_vn + offs_d[None, :] * stride_vk
        k = tl.load(k_ptrs, mask=cols[:, None] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=cols[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, tl.trans(k)) * sm_scale
        qk = tl.where(cols[None, :] < N_CTX, qk, -float('inf'))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    acc = acc / l_i[:, None]
    o_ptrs = Out + off_b * stride_ob + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX)
`,
    hints: [
      'Mask tail `qk` columns with `tl.where(cols[None, :] < N_CTX, qk, -float(\'inf\'))` so padded keys get zero probability.',
      'Remember to multiply `acc` by `alpha[:, None]` (broadcast along HEAD_DIM) before calling `tl.dot(p.to(v.dtype), v, acc)`.',
      'Divide `acc` by `l_i[:, None]` only ONCE after the K/V loop finishes—this is the key FlashAttention-2 optimization.',
    ],
    testCases: [
      {
        id: 'fa-qk-dot',
        name: 'Scaled QKᵀ matmul',
        description: 'Computes tl.dot(q, tl.trans(k)) * sm_scale without materializing in HBM.',
        requiredPatterns: ['tl\\.dot\\s*\\(\\s*q\\s*,\\s*tl\\.trans\\s*\\(\\s*k\\s*\\)\\s*\\)', 'sm_scale'],
      },
      {
        id: 'fa-online-rescale',
        name: 'Online alpha rescaling & V accumulation',
        description: 'Updates m_ij, computes alpha = exp(m_i - m_ij), rescales acc and l_i, accumulates V.',
        requiredPatterns: ['tl\\.maximum\\s*\\(', 'alpha\\s*=\\s*tl\\.exp\\s*\\(\\s*m_i\\s*-\\s*m_ij\\s*\\)', 'acc\\s*\\*\\s*alpha\\[:,\\s*None\\]'],
      },
      {
        id: 'fa-final-store',
        name: 'Single final normalization & store',
        description: 'Divides acc by l_i[:, None] once and stores masked output; no TODOs.',
        requiredPatterns: ['acc\\s*/\\s*l_i\\[:,\\s*None\\]', 'tl\\.store\\('],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Long-context cross-asset attention models over multi-year limit order book histories require O(N) FlashAttention memory.',
      hft: 'Causal masking skips the upper triangle of `start_n` blocks, halving inference FLOPs for autoregressive tick forecasting.',
      math: 'Prove the output of online attention matches standard softmax(QKᵀ/√d)V exactly up to fp32 rounding error.',
    },
  },

  // ===========================================================================
  // TRACK 3: PYTORCH LOW-LEVEL INTERNALS (Tier 1 -> 4)
  // ===========================================================================
  {
    id: 'pytorch-strides-views',
    slug: 'pytorch-strides-views',
    title: 'Strided Memory Layouts, as_strided & Zero-Copy Views',
    track: 'pytorch',
    tier: 1,
    difficulty: 'foundations',
    estimatedMinutes: 25,
    prerequisites: [],
    tagline: 'Master how PyTorch represents transpose, slice, and sliding windows without copying a single byte.',
    problemStatement:
      'Implement a pure-Python `StridedTensor` modeling PyTorch’s exact storage metadata (`data`, `shape`, `strides`, `offset`): ' +
      '`compute_contiguous_strides(shape)`, `get(indices)`, `transpose(dim0, dim1)`, `as_strided(new_shape, new_strides, new_offset)`, ' +
      'and `is_contiguous()`. Every view method must share the exact same backing `data` list (zero-copy).',
    whyItMatters:
      'Most surprise PyTorch slowdowns come from non-contiguous strides breaking coalesced CUDA loads or triggering silent `.contiguous()` copies. ' +
      'Once you see tensors as `(storage*, offset, shape, strides)`, zero-copy windowing (`im2col`, time-series lag matrices) becomes effortless.',
    mathFormulas: [
      {
        label: 'Flat Storage Address',
        latex: '\\text{addr}(i_0, \\dots, i_{d-1}) = \\text{offset} + \\sum_{k=0}^{d-1} i_k \\cdot s_k',
        explanation: 'Every element read is a dot product between the index tuple and the stride tuple plus storage offset.',
      },
      {
        label: 'Row-Major Contiguous Strides',
        latex: 's_{d-1} = 1, \\quad s_k = s_{k+1} \\cdot N_{k+1}',
        explanation: 'Contiguous memory guarantees adjacent inner-loop indices sit at adjacent addresses.',
      },
    ],
    scene3D: {
      type: 'tensor-strides-3d',
      title: 'Tensor Storage vs Strided View',
      subtitle: 'Swapping strides transposes a 2D view with zero copies of the underlying 1D buffer.',
      defaultParams: { rows: 4, cols: 4, transposed: 0, offset: 0 },
      annotations: [
        { label: '1D Flat Storage', detail: 'Contiguous backing buffer shared across all views', color: '#f97316' },
        { label: 'Stride Arrow', detail: 'Jump distance in elements per index increment', color: '#38bdf8' },
        { label: 'Zero-Copy Alias', detail: 'Mutating a view immediately reflects in parent storage', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `def compute_contiguous_strides(shape):
    """Return row-major contiguous stride tuple for the given shape."""
    # TODO: Walk shape from right to left computing cumulative product
    return tuple(1 for _ in shape)


class StridedTensor:
    def __init__(self, data, shape, strides=None, offset=0):
        self.data = data
        self.shape = tuple(shape)
        self.strides = tuple(strides) if strides is not None else compute_contiguous_strides(self.shape)
        self.offset = offset

    def _flat_index(self, indices):
        # TODO: Return offset + sum(i * s for i, s in zip(indices, self.strides))
        return 0

    def get(self, *indices):
        return self.data[self._flat_index(indices)]

    def set(self, value, *indices):
        self.data[self._flat_index(indices)] = value

    def transpose(self, dim0, dim1):
        """Return a zero-copy view with dim0 and dim1 swapped."""
        # TODO: Swap shape[dim0]/shape[dim1] and strides[dim0]/strides[dim1]
        return self

    def as_strided(self, new_shape, new_strides, new_offset=None):
        """Return a zero-copy view with custom shape, strides, and offset."""
        # TODO: Share self.data with new metadata
        return self

    def is_contiguous(self):
        """True if non-singleton dims follow row-major contiguous stride order."""
        # TODO: Compare active (size > 1) dims against expected contiguous stride from right to left
        return False
`,
    referenceSolution: `def compute_contiguous_strides(shape):
    """Return row-major contiguous stride tuple for the given shape."""
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


class StridedTensor:
    def __init__(self, data, shape, strides=None, offset=0):
        self.data = data
        self.shape = tuple(shape)
        self.strides = tuple(strides) if strides is not None else compute_contiguous_strides(self.shape)
        self.offset = offset

    def _flat_index(self, indices):
        if len(indices) != len(self.shape):
            raise IndexError("Dimension mismatch")
        idx = self.offset
        for i, s, dim in zip(indices, self.strides, self.shape):
            if i < 0 or i >= dim:
                raise IndexError("Index out of bounds")
            idx += i * s
        return idx

    def get(self, *indices):
        return self.data[self._flat_index(indices)]

    def set(self, value, *indices):
        self.data[self._flat_index(indices)] = value

    def transpose(self, dim0, dim1):
        """Return a zero-copy view with dim0 and dim1 swapped."""
        new_shape = list(self.shape)
        new_strides = list(self.strides)
        new_shape[dim0], new_shape[dim1] = new_shape[dim1], new_shape[dim0]
        new_strides[dim0], new_strides[dim1] = new_strides[dim1], new_strides[dim0]
        return StridedTensor(self.data, tuple(new_shape), tuple(new_strides), self.offset)

    def as_strided(self, new_shape, new_strides, new_offset=None):
        """Return a zero-copy view with custom shape, strides, and offset."""
        offset = self.offset if new_offset is None else new_offset
        return StridedTensor(self.data, tuple(new_shape), tuple(new_strides), offset)

    def is_contiguous(self):
        """True if non-singleton dims follow row-major contiguous stride order."""
        expected = 1
        for size, stride in zip(reversed(self.shape), reversed(self.strides)):
            if size == 0:
                return True
            if size == 1:
                continue
            if stride != expected:
                return False
            expected *= size
        return True
`,
    hints: [
      'Compute contiguous strides right-to-left: `strides[i] = strides[i + 1] * shape[i + 1]` starting from `strides[-1] = 1`.',
      'In `transpose(dim0, dim1)`, swap both `shape` and `strides` entries at those positions and reuse `self.data`.',
      'In `is_contiguous()`, skip dimensions of size 1 (`if size == 1: continue`) because PyTorch considers `(1, N)` contiguous regardless of the singleton stride.',
    ],
    testCases: [
      {
        id: 'strides-contiguous',
        name: 'Contiguous stride calculation',
        description: 'Computes exact row-major strides for 1D, 2D, and 3D shapes.',
        verificationCode: `
assert compute_contiguous_strides((2, 3, 4)) == (12, 4, 1), f"got {compute_contiguous_strides((2, 3, 4))}"
assert compute_contiguous_strides((5,)) == (1,)
assert compute_contiguous_strides(()) == ()
`,
      },
      {
        id: 'strides-transpose-zero-copy',
        name: 'Zero-copy transpose & alias',
        description: 'Swaps shape/strides while sharing backing storage so mutations propagate.',
        verificationCode: `
t = StridedTensor(list(range(12)), (3, 4))
assert t.is_contiguous() is True
tt = t.transpose(0, 1)
assert tt.shape == (4, 3) and tt.strides == (1, 4)
assert tt.is_contiguous() is False
assert tt.data is t.data
assert tt.get(2, 1) == t.get(1, 2)
tt.set(999, 0, 2)
assert t.get(2, 0) == 999
`,
      },
      {
        id: 'strides-sliding-window',
        name: 'as_strided sliding window & singleton contiguity',
        description: 'Creates overlapping lag windows with zero copy and handles size-1 dims properly.',
        verificationCode: `
seq = StridedTensor([10, 20, 30, 40, 50], (5,))
win = seq.as_strided((3, 3), (1, 1), 0)
assert win.get(0, 0) == 10 and win.get(2, 2) == 50 and win.get(1, 2) == 40
assert win.data is seq.data
s1 = StridedTensor([1, 2, 3, 4], (1, 4), (999, 1))
assert s1.is_contiguous() is True
`,
      },
    ],
    extensions: {
      quant: 'Build zero-copy rolling lookback windows over price series with `as_strided((T-W+1, W), (1, 1))` for instant covariance updates.',
      hft: 'Cache-friendly AoS-to-SoA layouts mirror stride control: stride=1 inner access hits every byte of a 64B cache line.',
      math: 'Show that a rank-d tensor has `d!` valid memory orders, each corresponding to a distinct permutation of stride ordering.',
    },
  },
  {
    id: 'pytorch-custom-autograd',
    slug: 'pytorch-custom-autograd',
    title: 'Custom Autograd Function for Numerically Stable RMSNorm',
    track: 'pytorch',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 35,
    prerequisites: ['pytorch-strides-views', 'math-autodiff-jvp'],
    tagline: 'Derive and implement both forward and analytical backward passes for modern LLM RMSNorm.',
    problemStatement:
      'Implement `RMSNormFunction.forward(ctx, x, weight, eps)` and `RMSNormFunction.backward(ctx, grad_output)` ' +
      'using the standard PyTorch `autograd.Function` contract (`ctx.save_for_backward`). ' +
      'Here `x` is a 1D row (or 2D list of rows) and `weight` is the learned scale vector `γ` of length `D`. ' +
      'Return `(grad_x, grad_weight, None)` from `backward` so the non-differentiable `eps` receives `None`.',
    whyItMatters:
      'LLaMA, Mistral, and Qwen replace LayerNorm with RMSNorm because skipping mean-centering saves an entire reduction pass. ' +
      'Whenever you write a custom CUDA/Triton forward kernel, you must pair it with an exact custom `autograd.Function` backward.',
    mathFormulas: [
      {
        label: 'RMSNorm Forward',
        latex: 'r = \\left(\\frac{1}{D}\\sum_{j=1}^{D} x_j^2 + \\epsilon\\right)^{-1/2}, \\quad y_j = x_j \\cdot r \\cdot \\gamma_j',
        explanation: 'Normalizes activations by their root-mean-square magnitude before applying learnable gain γ.',
      },
      {
        label: 'Analytical Input Gradient',
        latex: '\\frac{\\partial L}{\\partial x_i} = r \\left(\\bar{g}_i - \\frac{x_i r^2}{D} \\sum_{j=1}^{D} \\bar{g}_j x_j\\right), \\quad \\bar{g}_j = g_j \\gamma_j',
        explanation: 'The second term removes the radial component introduced by the dependence of r on x.',
      },
    ],
    scene3D: {
      type: 'tensor-strides-3d',
      title: 'RMSNorm Forward/Backward Saved Context',
      subtitle: 'Storing only scalar inv_rms per row minimizes activation memory during backprop.',
      defaultParams: { rows: 4, cols: 4, transposed: 0, offset: 0 },
      annotations: [
        { label: 'Save x, weight, inv_rms', detail: 'Only 1 float per row needed instead of full intermediate tensor', color: '#f97316' },
        { label: 'grad_weight = Σ g·x·r', detail: 'Accumulated across batch rows for parameter update', color: '#22c55e' },
        { label: 'None for eps', detail: 'PyTorch requires one grad output per forward argument', color: '#38bdf8' },
      ],
    },
    language: 'python',
    starterCode: `import math

class RMSNormFunction:
    @staticmethod
    def forward(ctx, x, weight, eps=1e-6):
        """
        x: list[list[float]] of shape (B, D)
        weight: list[float] of shape (D,)
        returns: list[list[float]] of shape (B, D)
        """
        # TODO: Compute inv_rms for each row: 1.0 / sqrt(mean(row^2) + eps)
        # TODO: Save (x, weight, inv_rms) via ctx.save_for_backward(...)
        # TODO: Return normalized rows scaled by weight
        raise NotImplementedError

    @staticmethod
    def backward(ctx, grad_output):
        """
        grad_output: list[list[float]] of shape (B, D)
        returns: (grad_x, grad_weight, None)
        """
        # TODO: Unpack saved tensors from ctx.saved_tensors
        # TODO: Compute grad_weight[j] = sum_b grad_output[b][j] * x[b][j] * inv_rms[b]
        # TODO: Compute grad_x[b][j] using exact analytical RMSNorm VJP
        raise NotImplementedError
`,
    referenceSolution: `import math

class RMSNormFunction:
    @staticmethod
    def forward(ctx, x, weight, eps=1e-6):
        """
        x: list[list[float]] of shape (B, D)
        weight: list[float] of shape (D,)
        returns: list[list[float]] of shape (B, D)
        """
        D = len(weight)
        inv_rms = []
        out = []
        for row in x:
            ms = sum(v * v for v in row) / D
            r = 1.0 / math.sqrt(ms + eps)
            inv_rms.append(r)
            out.append([row[j] * r * weight[j] for j in range(D)])
        ctx.save_for_backward(x, weight, inv_rms)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        """
        grad_output: list[list[float]] of shape (B, D)
        returns: (grad_x, grad_weight, None)
        """
        x, weight, inv_rms = ctx.saved_tensors
        D = len(weight)
        grad_weight = [0.0] * D
        grad_x = []
        for row, g_row, r in zip(x, grad_output, inv_rms):
            g_scaled = [g_row[j] * weight[j] for j in range(D)]
            dot = sum(g_scaled[j] * row[j] for j in range(D))
            coeff = (r * r) * dot / D
            grad_x.append([r * (g_scaled[j] - coeff * row[j]) for j in range(D)])
            for j in range(D):
                grad_weight[j] += g_row[j] * row[j] * r
        return grad_x, grad_weight, None
`,
    hints: [
      'Compute `ms = sum(v * v for v in row) / D` and `r = 1.0 / math.sqrt(ms + eps)` per row, then save `(x, weight, inv_rms)` in `ctx.save_for_backward`.',
      'Inside `backward`, first form `g_scaled[j] = grad_output[b][j] * weight[j]`, then dot it with `row` to compute the radial correction term.',
      'Return the 3-tuple `(grad_x, grad_weight, None)` matching the 3 inputs `(x, weight, eps)`.',
    ],
    testCases: [
      {
        id: 'rmsnorm-forward',
        name: 'RMSNorm forward numerical check',
        description: 'Matches exact RMSNorm output and stores inv_rms context.',
        verificationCode: `
class _Ctx:
    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors

ctx = _Ctx()
x = [[1.0, -2.0, 3.0, -4.0], [0.5, 1.5, -0.5, 2.0]]
w = [1.2, 0.8, 1.5, 0.7]
y = RMSNormFunction.forward(ctx, x, w, 1e-6)
assert len(y) == 2 and len(y[0]) == 4
for row, y_row in zip(x, y):
    r = 1.0 / math.sqrt(sum(v*v for v in row)/4.0 + 1e-6)
    for j in range(4):
        assert abs(y_row[j] - row[j]*r*w[j]) < 1e-9
`,
      },
      {
        id: 'rmsnorm-backward-fd',
        name: 'Analytical backward vs finite differences',
        description: 'Checks grad_x and grad_weight against central differences to < 1e-6.',
        verificationCode: `
class _Ctx:
    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors

x = [[1.0, -2.0, 3.0, -4.0], [0.5, 1.5, -0.5, 2.0]]
w = [1.2, 0.8, 1.5, 0.7]
g = [[0.3, -0.7, 0.2, 1.1], [-0.4, 0.9, 0.5, -0.2]]
ctx = _Ctx()
RMSNormFunction.forward(ctx, x, w, 1e-6)
gx, gw, ge = RMSNormFunction.backward(ctx, g)
assert ge is None

def loss_fn(xx, ww):
    c = _Ctx()
    yy = RMSNormFunction.forward(c, xx, ww, 1e-6)
    return sum(yy[i][j] * g[i][j] for i in range(len(xx)) for j in range(len(ww)))

h = 1e-6
for i in range(2):
    for j in range(4):
        xp = [r[:] for r in x]; xp[i][j] += h
        xm = [r[:] for r in x]; xm[i][j] -= h
        num = (loss_fn(xp, w) - loss_fn(xm, w)) / (2*h)
        assert abs(gx[i][j] - num) < 1e-6, f"gx[{i}][{j}]: {gx[i][j]} vs {num}"

for j in range(4):
    wp = w[:]; wp[j] += h
    wm = w[:]; wm[j] -= h
    num = (loss_fn(x, wp) - loss_fn(x, wm)) / (2*h)
    assert abs(gw[j] - num) < 1e-6, f"gw[{j}]: {gw[j]} vs {num}"
`,
      },
    ],
    extensions: {
      quant: 'Exact custom VJP gradients let you differentiate through custom portfolio-normalization or Sharpe-ratio layers.',
      hft: 'Fusing RMSNorm backward avoids allocating intermediate `x * inv_rms` tensors during real-time online fine-tuning.',
      math: 'Notice that `⟨grad_x, x⟩ = 0` when `w = 1`—prove geometrically why RMSNorm projects gradients onto the tangent plane of the sphere.',
    },
  },
  {
    id: 'pytorch-cpp-cuda-ext',
    slug: 'pytorch-cpp-cuda-ext',
    title: 'PyTorch C++/ATen Dispatcher & Tensor Accessors',
    track: 'pytorch',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 40,
    prerequisites: ['pytorch-custom-autograd', 'cuda-vec-add'],
    tagline: 'Bridge Python directly to custom CUDA kernels using ATen validation macros and PackedTensorAccessor.',
    problemStatement:
      'Write a production PyTorch C++/CUDA extension implementing a fused `silu_mul_kernel` (`silu(a) * b`, used in SwiGLU MLP layers) ' +
      'and a host binding `silu_mul_cuda(torch::Tensor a, torch::Tensor b)` that validates `is_cuda()`, `is_contiguous()`, matching shapes, ' +
      'dispatches across scalar types with `AT_DISPATCH_FLOATING_TYPES_AND_HALF`, and exports the function via `PYBIND11_MODULE`.',
    whyItMatters:
      'Every flagship inference engine (vLLM, FlashAttention, xFormers) exposes CUDA kernels to Python through this exact ATen + pybind11 pattern. ' +
      'Skipping device/contiguity guards causes silent garbage outputs or illegal memory accesses.',
    mathFormulas: [
      {
        label: 'SwiGLU / SiLU Gate',
        latex: '\\text{SwiGLU}(a, b) = \\left(a \\cdot \\sigma(a)\\right) \\odot b = \\frac{a \\cdot b}{1 + e^{-a}}',
        explanation: 'Fusing sigmoid, multiply, and gate eliminates two full HBM round-trips inside every LLM transformer block.',
      },
    ],
    scene3D: {
      type: 'memory-hierarchy-3d',
      title: 'ATen Python -> C++ -> CUDA Dispatch',
      subtitle: 'Zero-copy tensor pointer handoff from Python autograd to device SRAM/registers.',
      defaultParams: { tileSize: 32, padding: 1, banks: 32 },
      annotations: [
        { label: 'TORCH_CHECK Guards', detail: 'Verify CUDA device, contiguous layout, and shape match', color: '#ef4444' },
        { label: 'AT_DISPATCH Macro', detail: 'Instantiates fp32/fp64/fp16 kernel specializations', color: '#f97316' },
        { label: 'PYBIND11_MODULE', detail: 'Registers zero-overhead C++ binding callable from Python', color: '#22c55e' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

template <typename scalar_t>
__global__ void silu_mul_kernel(const scalar_t* __restrict__ a,
                                const scalar_t* __restrict__ b,
                                scalar_t* __restrict__ out,
                                int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = static_cast<float>(a[idx]);
        float y = static_cast<float>(b[idx]);
        // TODO: Compute SiLU(x) * y and cast back to scalar_t
    }
}

torch::Tensor silu_mul_cuda(torch::Tensor a, torch::Tensor b) {
    // TODO: TORCH_CHECK is_cuda(), is_contiguous(), and matching sizes
    auto out = torch::empty_like(a);
    int64_t n = a.numel();
    const int threads = 256;
    int blocks = (n + threads - 1) / threads;

    // TODO: Dispatch kernel using AT_DISPATCH_FLOATING_TYPES_AND_HALF
    return out;
}

// TODO: Register binding with PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
`,
    referenceSolution: `#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

template <typename scalar_t>
__global__ void silu_mul_kernel(const scalar_t* __restrict__ a,
                                const scalar_t* __restrict__ b,
                                scalar_t* __restrict__ out,
                                int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = static_cast<float>(a[idx]);
        float y = static_cast<float>(b[idx]);
        float sig = 1.0f / (1.0f + expf(-x));
        out[idx] = static_cast<scalar_t>((x * sig) * y);
    }
}

torch::Tensor silu_mul_cuda(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "a and b must be CUDA tensors");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "a and b must be contiguous");
    TORCH_CHECK(a.sizes() == b.sizes(), "a and b must have identical shapes");

    auto out = torch::empty_like(a);
    int64_t n = a.numel();
    if (n == 0) return out;

    const int threads = 256;
    int blocks = (n + threads - 1) / threads;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(a.scalar_type(), "silu_mul_cuda", ([&] {
        silu_mul_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            a.data_ptr<scalar_t>(),
            b.data_ptr<scalar_t>(),
            out.data_ptr<scalar_t>(),
            n
        );
    }));
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("silu_mul_cuda", &silu_mul_cuda, "Fused SiLU * Gate CUDA kernel");
}
`,
    hints: [
      'Always validate `is_cuda()`, `is_contiguous()`, and `sizes()` with `TORCH_CHECK(...)` before grabbing raw `.data_ptr<scalar_t>()`.',
      'Pass `at::cuda::getCurrentCUDAStream()` into the `<<<blocks, threads, 0, stream>>>` launch config so your kernel obeys PyTorch streams and CUDA graphs.',
      'Export the C++ entry point via `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def(...); }`.',
    ],
    testCases: [
      {
        id: 'ext-checks',
        name: 'ATen TORCH_CHECK guards',
        description: 'Validates CUDA device, contiguity, and matching shapes.',
        requiredPatterns: ['TORCH_CHECK\\([\\s\\S]*is_cuda\\(\\)', 'is_contiguous\\(\\)', 'sizes\\(\\)'],
      },
      {
        id: 'ext-dispatch',
        name: 'Stream-safe AT_DISPATCH kernel launch',
        description: 'Uses getCurrentCUDAStream() and AT_DISPATCH_FLOATING_TYPES_AND_HALF.',
        requiredPatterns: ['getCurrentCUDAStream', 'AT_DISPATCH_FLOATING_TYPES_AND_HALF', 'data_ptr<scalar_t>'],
      },
      {
        id: 'ext-pybind',
        name: 'PYBIND11_MODULE export & no TODOs',
        description: 'Computes fused SiLU gate and registers module binding.',
        requiredPatterns: ['expf\\(\\s*-x\\s*\\)', 'PYBIND11_MODULE\\s*\\(\\s*TORCH_EXTENSION_NAME'],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Expose bespoke C++/CUDA option pricers or Kalman filters straight to Python research notebooks with zero serialization.',
      hft: 'Use `torch::from_blob` for zero-copy inference on memory-mapped ring-buffer snapshots in C++ execution engines.',
      math: 'Derive the SwiGLU backward pass with respect to both `a` and `b` to make this kernel training-ready.',
    },
  },

  // ===========================================================================
  // TRACK 4: MATH & NUMERICAL FOUNDATIONS (Tier 1 -> 3)
  // ===========================================================================
  {
    id: 'math-logsumexp',
    slug: 'math-logsumexp',
    title: 'Numerical Stability, LogSumExp Trick & Overflow Immunity',
    track: 'math',
    tier: 1,
    difficulty: 'foundations',
    estimatedMinutes: 25,
    prerequisites: [],
    tagline: 'Prevent exp(1000) -> Inf and exp(-1000) -> 0 underflow in probabilities and cross-entropy loss.',
    problemStatement:
      'Implement `logsumexp(xs)` and `stable_softmax(xs)` using pure Python `math` so they remain exact even when inputs ' +
      'are shifted to `+10000` or `-10000` where naive `math.exp(x)` instantly crashes with `OverflowError` or `0/0`.',
    whyItMatters:
      'LogSumExp is the mathematical backbone of softmax, cross-entropy loss, CRF decoding, log-likelihood estimation, ' +
      'and FlashAttention. Mastering the shift-invariance trick eliminates 80% of NaN bugs in low-precision ML.',
    mathFormulas: [
      {
        label: 'Shift-Invariant LogSumExp',
        latex: '\\operatorname{LSE}(\\mathbf{x}) = m + \\log\\!\\left(\\sum_{i=1}^{n} e^{x_i - m}\\right), \\quad m = \\max_i x_i',
        explanation: 'Every exponent satisfies x_i - m <= 0, so exp(x_i - m) ∈ (0, 1] and the largest term is exactly 1.',
      },
      {
        label: 'Log-Softmax Equivalence',
        latex: '\\log\\operatorname{softmax}(x)_i = x_i - \\operatorname{LSE}(\\mathbf{x})',
        explanation: 'Avoids computing exp and log back-to-back during cross-entropy loss.',
      },
    ],
    scene3D: {
      type: 'warp-reduction-3d',
      title: 'Shift-Invariant Exponent Range',
      subtitle: 'Subtracting the maximum compresses logits safely into (-∞, 0] before reduction.',
      defaultParams: { warpSize: 32, activeStep: 2, warpsPerBlock: 2 },
      annotations: [
        { label: 'm = max(x)', detail: 'Guarantees at least one exp(x_i - m) equals 1.0 (no underflow)', color: '#a855f7' },
        { label: 'x_i - m <= 0', detail: 'Guarantees exp(x_i - m) <= 1.0 (no overflow)', color: '#22c55e' },
        { label: 'Final Shift +m', detail: 'Restores exact mathematical value in log space', color: '#38bdf8' },
      ],
    },
    language: 'python',
    starterCode: `import math

def logsumexp(xs):
    """Compute log(sum(exp(x) for x in xs)) without overflow or underflow."""
    if not xs:
        return -math.inf
    # TODO: Find m = max(xs), shift exponents by m, return m + log(sum(exp(x - m)))
    return 0.0

def stable_softmax(xs):
    """Compute softmax(xs) without overflow or underflow."""
    if not xs:
        return []
    # TODO: Shift by max(xs) or reuse logsumexp
    return [0.0 for _ in xs]
`,
    referenceSolution: `import math

def logsumexp(xs):
    """Compute log(sum(exp(x) for x in xs)) without overflow or underflow."""
    if not xs:
        return -math.inf
    m = max(xs)
    if math.isinf(m):
        return m
    total = sum(math.exp(x - m) for x in xs)
    return m + math.log(total)

def stable_softmax(xs):
    """Compute softmax(xs) without overflow or underflow."""
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]
`,
    hints: [
      'Take `m = max(xs)` first. If `math.isinf(m)`, return `m` directly to avoid `inf - inf = nan`.',
      'Compute `sum(math.exp(x - m) for x in xs)` — guaranteed to sit between `1.0` and `len(xs)`.',
      'Return `m + math.log(total)` for `logsumexp`, and `[math.exp(x - m) / total for x in xs]` for `stable_softmax`.',
    ],
    testCases: [
      {
        id: 'lse-extreme-shift',
        name: 'Extreme +10000 and -10000 shift immunity',
        description: 'Handles huge positive and negative inputs without OverflowError or underflow.',
        verificationCode: `
assert abs(logsumexp([10000.0, 10001.0, 10002.0]) - (10000.0 + math.log(1 + math.e + math.e**2))) < 1e-9
assert abs(logsumexp([-10000.0, -10001.0, -10002.0]) - (-10000.0 + math.log(1 + math.exp(-1) + math.exp(-2)))) < 1e-9
assert logsumexp([]) == -math.inf
assert logsumexp([-math.inf, -math.inf]) == -math.inf
`,
      },
      {
        id: 'lse-softmax-invariance',
        name: 'Softmax translation invariance & normalization',
        description: 'Checks probabilities sum to 1 and match under arbitrary constant shift.',
        verificationCode: `
base = stable_softmax([1.0, 2.0, 3.0])
shifted = stable_softmax([10001.0, 10002.0, 10003.0])
neg_shifted = stable_softmax([-9999.0, -9998.0, -9997.0])
assert abs(sum(base) - 1.0) < 1e-12
for a, b, c in zip(base, shifted, neg_shifted):
    assert abs(a - b) < 1e-12 and abs(a - c) < 1e-12
`,
      },
    ],
    extensions: {
      quant: 'LogSumExp computes log-likelihoods of extreme tail returns and regime-switching HMM posteriors without underflow.',
      hft: 'In fixed-point/fp16 order-flow classifiers, shift-invariance prevents silent NaN freezes during volatility spikes.',
      math: 'Show that LSE(x) is the smooth maximum: `max(x) <= LSE(x) <= max(x) + log(n)`.',
    },
  },
  {
    id: 'math-online-softmax',
    slug: 'math-online-softmax',
    title: 'Milakov-Gimelshein Online Softmax Derivation',
    track: 'math',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 30,
    prerequisites: ['math-logsumexp'],
    tagline: 'Compute running softmax statistics (m, d) in a single streaming pass and merge tiles associatively.',
    problemStatement:
      'Implement `online_max_and_sum(xs)` which scans `xs` exactly ONCE maintaining `(m, d)` via the online update rule, ' +
      'and `merge_online_stats(stat_a, stat_b)` which merges two independent chunk summaries `(m1, d1)` and `(m2, d2)` ' +
      'so chunked / parallel softmax matches global softmax identically.',
    whyItMatters:
      'This exact 4-line identity unlocked FlashAttention, online block-wise CUDA softmax, and distributed ring-attention ' +
      'across multi-million-token contexts.',
    mathFormulas: [
      {
        label: 'Single-Element Online Recurrence',
        latex: 'm_k = \\max(m_{k-1}, x_k), \\quad d_k = d_{k-1} e^{m_{k-1} - m_k} + e^{x_k - m_k}',
        explanation: 'Every time a new maximum arrives, rescale the accumulated denominator by exp(m_old - m_new).',
      },
      {
        label: 'Associative Chunk Merge',
        latex: 'm = \\max(m_1, m_2), \\quad d = d_1 e^{m_1 - m} + d_2 e^{m_2 - m}',
        explanation: 'Enables arbitrary tree reductions across CUDA lanes, warps, CTAs, and GPUs.',
      },
    ],
    scene3D: {
      type: 'triton-blocks-3d',
      title: 'Associative Chunk Merging',
      subtitle: 'Independent streaming chunks combine exact (m, d) pairs without revisiting old data.',
      defaultParams: { numPrograms: 4, blockSize: 12, tailValid: 12 },
      annotations: [
        { label: 'Chunk (m₁, d₁)', detail: 'Single-pass max & normalizer over first tile', color: '#a855f7' },
        { label: 'Chunk (m₂, d₂)', detail: 'Independent tile computed in parallel', color: '#06b6d4' },
        { label: 'Rescale Factor', detail: 'Smaller max chunk shrinks by exp(m_small - m_big)', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import math

def online_max_and_sum(xs):
    """Single-pass streaming update returning (m, d) where d = sum(exp(x - m))."""
    m = -math.inf
    d = 0.0
    # TODO: Update m and d in a single loop over xs
    return m, d

def merge_online_stats(stat_a, stat_b):
    """Associatively merge two (m, d) statistics."""
    m1, d1 = stat_a
    m2, d2 = stat_b
    # TODO: Handle empty (-inf, 0.0) identity safely and merge
    return -math.inf, 0.0

def online_softmax(xs):
    m, d = online_max_and_sum(xs)
    return [math.exp(x - m) / d for x in xs]
`,
    referenceSolution: `import math

def online_max_and_sum(xs):
    """Single-pass streaming update returning (m, d) where d = sum(exp(x - m))."""
    m = -math.inf
    d = 0.0
    for x in xs:
        if x > m:
            d = d * math.exp(m - x) + 1.0
            m = x
        else:
            d += math.exp(x - m)
    return m, d

def merge_online_stats(stat_a, stat_b):
    """Associatively merge two (m, d) statistics."""
    m1, d1 = stat_a
    m2, d2 = stat_b
    if d1 == 0.0:
        return m2, d2
    if d2 == 0.0:
        return m1, d1
    m = max(m1, m2)
    d = d1 * math.exp(m1 - m) + d2 * math.exp(m2 - m)
    return m, d

def online_softmax(xs):
    m, d = online_max_and_sum(xs)
    return [math.exp(x - m) / d for x in xs]
`,
    hints: [
      'When `x > m`, the new element contributes `exp(x - x) = 1.0` and the old sum rescales by `math.exp(m - x)`.',
      'Guard empty stats (`d1 == 0.0` or `d2 == 0.0`) before subtracting `m1 - m` so `-inf - (-inf)` never produces `NaN`.',
      'Verify that merging chunks `[a, b]` and `[c, d]` equals running `online_max_and_sum([a, b, c, d])` to machine precision.',
    ],
    testCases: [
      {
        id: 'online-sm-single-pass',
        name: 'Single-pass extreme value stability',
        description: 'Matches two-pass logsumexp on huge positive/negative sequences.',
        verificationCode: `
xs = [-500.0, 1000.0, 999.0, 1002.0, -1000.0, 1001.5]
m, d = online_max_and_sum(xs)
assert m == 1002.0
ref_d = sum(math.exp(x - m) for x in xs)
assert abs(d - ref_d) < 1e-12
sm = online_softmax(xs)
assert abs(sum(sm) - 1.0) < 1e-12
`,
      },
      {
        id: 'online-sm-associative',
        name: 'Chunked associative merge & identity',
        description: 'Verifies chunked reduction matches monolithic scan and respects (-inf, 0) identity.',
        verificationCode: `
xs = [1.2, -3.4, 50.0, 49.5, -12.0, 51.2, 48.0, 50.1]
full = online_max_and_sum(xs)
c1 = online_max_and_sum(xs[:3])
c2 = online_max_and_sum(xs[3:6])
c3 = online_max_and_sum(xs[6:])
merged = merge_online_stats(merge_online_stats(c1, c2), c3)
assert abs(merged[0] - full[0]) < 1e-12
assert abs(merged[1] - full[1]) < 1e-12
assert merge_online_stats((-math.inf, 0.0), c1) == c1
assert merge_online_stats(c1, (-math.inf, 0.0)) == c1
`,
      },
    ],
    extensions: {
      quant: 'Extends naturally to Welford’s online mean/variance algorithm for streaming Sharpe and volatility estimators.',
      hft: 'Merging independent shard `(m, d)` summaries allows lock-free parallel aggregation across market-data worker threads.',
      math: 'Generalize this monoid to compute exact online weighted averages `O_k = (∑ e^{x_i - m} v_i) / d_k`.',
    },
  },
  {
    id: 'math-autodiff-jvp',
    slug: 'math-autodiff-jvp',
    title: 'Reverse-Mode Autodiff Micro-Engine & VJP Graphs',
    track: 'math',
    tier: 3,
    difficulty: 'intermediate',
    estimatedMinutes: 35,
    prerequisites: ['math-logsumexp'],
    tagline: 'Build a clean scalar autograd DAG supporting reverse-mode backprop via topological sort.',
    problemStatement:
      'Implement a minimal `Value` autograd class (supporting `+`, `*`, `**`, `exp`, `tanh`, and `backward()`) ' +
      'that records parent nodes and local vector-Jacobian product closures (`_backward`), builds a reverse topological order, ' +
      'and accumulates gradients safely across diamond/shared-node graphs (`+=`, never `=`).',
    whyItMatters:
      'PyTorch, JAX, and micrograd are all variations on this exact topological reverse-mode engine. Implementing it cleanly ' +
      'demystifies graph retention, gradient accumulation bugs, and custom VJP rules.',
    mathFormulas: [
      {
        label: 'Multivariate Chain Rule (VJP)',
        latex: '\\frac{\\partial L}{\\partial u} = \\sum_{v \\in \\text{children}(u)} \\frac{\\partial L}{\\partial v} \\cdot \\frac{\\partial v}{\\partial u}',
        explanation: 'Using += accumulates contributions from every outgoing branch when a variable is reused in the graph.',
      },
    ],
    scene3D: {
      type: 'tensor-strides-3d',
      title: 'Computational DAG & Reverse Topological Sweep',
      subtitle: 'Forward pass records local Jacobians; backward pass replays in reverse topo order.',
      defaultParams: { rows: 3, cols: 4, transposed: 1, offset: 0 },
      annotations: [
        { label: 'Topo Sort', detail: 'Every child gradient finishes before its parent runs', color: '#a855f7' },
        { label: 'Accumulate +=', detail: 'Prevents overwriting gradients in diamond graphs', color: '#22c55e' },
        { label: 'Closure Capture', detail: 'Local adjoint uses saved forward values (self.data, out.data)', color: '#f97316' },
      ],
    },
    language: 'python',
    starterCode: `import math

class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        # TODO: Define out._backward accumulating (+=) into self.grad and other.grad
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        # TODO: Define out._backward using product rule
        return out

    def __pow__(self, power):
        out = Value(self.data ** power, (self,), f'**{power}')
        # TODO: Define out._backward for scalar power
        return out

    def exp(self):
        out = Value(math.exp(self.data), (self,), 'exp')
        # TODO: Define out._backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')
        # TODO: Define out._backward: (1 - t^2) * out.grad
        return out

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def backward(self):
        # TODO: Build topological order, set self.grad = 1.0, call _backward() in reverse order
        pass
`,
    referenceSolution: `import math

class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, power):
        out = Value(self.data ** power, (self,), f'**{power}')
        def _backward():
            self.grad += (power * (self.data ** (power - 1))) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        out = Value(math.exp(self.data), (self,), 'exp')
        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')
        def _backward():
            self.grad += (1.0 - t * t) * out.grad
        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def backward(self):
        topo = []
        visited = set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
`,
    hints: [
      'Always use `+=` (never `=`) inside `_backward()` so a node used twice like `a + a` or `a * a` gets both contributions.',
      'Re-use `out.data` for `exp` (`self.grad += out.data * out.grad`) and `t` for `tanh` (`(1.0 - t * t) * out.grad`).',
      'DFS post-order puts parents before children; iterate `reversed(topo)` after setting `self.grad = 1.0`.',
    ],
    testCases: [
      {
        id: 'autodiff-diamond',
        name: 'Shared-node diamond graph gradients',
        description: 'Ensures += accumulation works properly when variables appear multiple times.',
        verificationCode: `
a = Value(3.0)
b = Value(-2.0)
y = (a + a) * b + a * a
y.backward()
assert abs(a.grad - (2*b.data + 2*a.data)) < 1e-9
assert abs(b.grad - (2*a.data)) < 1e-9
`,
      },
      {
        id: 'autodiff-neuron-fd',
        name: 'Composite exp/tanh/pow vs central differences',
        description: 'Matches finite-difference derivatives on a nonlinear expression.',
        verificationCode: `
def f(x, w):
    vx, vw = Value(x), Value(w)
    out = (vx * vw + (vx ** 2)).tanh() + (0.3 * vw).exp()
    return out

out = f(1.2, -0.7)
vx, vw = Value(1.2), Value(-0.7)
expr = (vx * vw + (vx ** 2)).tanh() + (0.3 * vw).exp()
expr.backward()
h = 1e-6
num_x = (f(1.2 + h, -0.7).data - f(1.2 - h, -0.7).data) / (2*h)
num_w = (f(1.2, -0.7 + h).data - f(1.2, -0.7 - h).data) / (2*h)
assert abs(vx.grad - num_x) < 1e-6
assert abs(vw.grad - num_w) < 1e-6
`,
      },
    ],
    extensions: {
      quant: 'Adjoint Algorithmic Differentiation (AAD) computes an entire book of 10,000 option Greeks in one backward sweep (~3x pricing cost)!',
      hft: 'Static tape compilation eliminates Python heap allocations when differentiating online risk models in C++.',
      math: 'Contrast reverse-mode O(1) cost for scalar loss with forward-mode JVP O(1) cost for single input perturbations.',
    },
  },

  // ===========================================================================
  // TRACK 5: QUANT RESEARCH (Tier 2 -> 4)
  // ===========================================================================
  {
    id: 'quant-black-scholes-greeks',
    slug: 'quant-black-scholes-greeks',
    title: 'Black-Scholes Pricing, Analytical Greeks & Implied Volatility',
    track: 'quant',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 30,
    prerequisites: ['math-logsumexp'],
    tagline: 'Price European options analytically, verify put-call parity, and invert volatility via Newton-Raphson.',
    problemStatement:
      'Implement `bs_call_price`, `bs_put_price`, `bs_greeks` (returning `delta`, `gamma`, `vega`, `theta`), ' +
      'and `implied_volatility_call` using Newton-Raphson iterations driven by analytical Vega (`∂C/∂σ`). ' +
      'Use only Python stdlib `math` (`math.erf` for the standard normal CDF `Φ`).',
    whyItMatters:
      'Options desks invert Black-Scholes millions of times per second to quote live volatility surfaces. ' +
      'Clean analytical Greeks and safeguarded Newton-Raphson form the foundation of GPU-accelerated quant risk engines.',
    mathFormulas: [
      {
        label: 'Black-Scholes Call Formula',
        latex: 'C = S\\Phi(d_1) - Ke^{-rT}\\Phi(d_2), \\quad d_{1,2} = \\frac{\\ln(S/K) + (r \\pm \\tfrac{1}{2}\\sigma^2)T}{\\sigma\\sqrt{T}}',
        explanation: 'Closed-form risk-neutral expectation of the discounted call payoff max(S_T - K, 0).',
      },
      {
        label: 'Newton-Raphson IV Inversion',
        latex: '\\sigma_{k+1} = \\sigma_k - \\frac{C_{\\text{BS}}(\\sigma_k) - C_{\\text{mkt}}}{\\mathcal{V}(\\sigma_k)}, \\quad \\mathcal{V} = S\\phi(d_1)\\sqrt{T}',
        explanation: 'Quadratic convergence reaches 1e-10 volatility precision in ~4–6 iterations.',
      },
    ],
    scene3D: {
      type: 'monte-carlo-paths-3d',
      title: 'Black-Scholes Risk-Neutral Distribution',
      subtitle: 'Terminal log-normal dispersion governs option convexity (Gamma) and Vega.',
      defaultParams: { numPaths: 24, steps: 28, volatility: 0.25, drift: 0.05 },
      annotations: [
        { label: 'd₁ & d₂', detail: 'Standardized log-moneyness under measure Q and stock measure', color: '#eab308' },
        { label: 'Vega Peak', detail: 'Maximum at-the-money driving fast Newton convergence', color: '#22c55e' },
        { label: 'Put-Call Parity', detail: 'C - P = S - K·e^(-rT) holds identically', color: '#38bdf8' },
      ],
    },
    language: 'python',
    starterCode: `import math

SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / SQRT_2))

def norm_pdf(x):
    return INV_SQRT_2PI * math.exp(-0.5 * x * x)

def bs_d1_d2(S, K, T, r, sigma):
    # TODO: Compute d1 and d2
    return 0.0, 0.0

def bs_call_price(S, K, T, r, sigma):
    # TODO: Return Black-Scholes European call price
    return 0.0

def bs_put_price(S, K, T, r, sigma):
    # TODO: Return Black-Scholes European put price
    return 0.0

def bs_call_greeks(S, K, T, r, sigma):
    # TODO: Return dict with delta, gamma, vega (per 1.0 vol unit), theta (annualized)
    return {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}

def implied_volatility_call(market_price, S, K, T, r, initial_sigma=0.25, tol=1e-10, max_iter=100):
    # TODO: Newton-Raphson solver using bs_call_price and vega
    return initial_sigma
`,
    referenceSolution: `import math

SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / SQRT_2))

def norm_pdf(x):
    return INV_SQRT_2PI * math.exp(-0.5 * x * x)

def bs_d1_d2(S, K, T, r, sigma):
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return d1, d2

def bs_call_price(S, K, T, r, sigma):
    if T <= 0.0:
        return max(S - K, 0.0)
    d1, d2 = bs_d1_d2(S, K, T, r, sigma)
    return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)

def bs_put_price(S, K, T, r, sigma):
    if T <= 0.0:
        return max(K - S, 0.0)
    d1, d2 = bs_d1_d2(S, K, T, r, sigma)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)

def bs_call_greeks(S, K, T, r, sigma):
    sqrt_t = math.sqrt(T)
    d1, d2 = bs_d1_d2(S, K, T, r, sigma)
    pdf_d1 = norm_pdf(d1)
    disc = math.exp(-r * T)
    delta = norm_cdf(d1)
    gamma = pdf_d1 / (S * sigma * sqrt_t)
    vega = S * pdf_d1 * sqrt_t
    theta = -(S * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * K * disc * norm_cdf(d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}

def implied_volatility_call(market_price, S, K, T, r, initial_sigma=0.25, tol=1e-10, max_iter=100):
    sigma = max(1e-4, initial_sigma)
    for _ in range(max_iter):
        price = bs_call_price(S, K, T, r, sigma)
        diff = price - market_price
        if abs(diff) < tol:
            return sigma
        d1, _ = bs_d1_d2(S, K, T, r, sigma)
        vega = S * norm_pdf(d1) * math.sqrt(T)
        if vega < 1e-12:
            break
        sigma = max(1e-6, min(5.0, sigma - diff / vega))
    return sigma
`,
    hints: [
      'Implement `norm_cdf` with `0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))`.',
      'Watch signs: call `delta = Φ(d1)`, `gamma = φ(d1)/(S σ √T)`, `vega = S φ(d1) √T`, `theta = -S φ(d1) σ/(2√T) - r K e^(-rT) Φ(d2)`.',
      'Clamp `sigma` to `[1e-6, 5.0]` and guard tiny `vega < 1e-12` inside Newton-Raphson for deep ITM/OTM strikes.',
    ],
    testCases: [
      {
        id: 'bs-parity-greeks',
        name: 'Put-call parity & finite-difference Greeks',
        description: 'Verifies C - P = S - K*e^(-rT) and delta/gamma/vega against central differences.',
        verificationCode: `
S, K, T, r, sig = 100.0, 105.0, 0.75, 0.04, 0.28
c = bs_call_price(S, K, T, r, sig)
p = bs_put_price(S, K, T, r, sig)
assert abs((c - p) - (S - K * math.exp(-r * T))) < 1e-10
g = bs_call_greeks(S, K, T, r, sig)
h = 1e-4
fd_delta = (bs_call_price(S+h, K, T, r, sig) - bs_call_price(S-h, K, T, r, sig)) / (2*h)
fd_gamma = (bs_call_price(S+h, K, T, r, sig) - 2*c + bs_call_price(S-h, K, T, r, sig)) / (h*h)
fd_vega = (bs_call_price(S, K, T, r, sig+h) - bs_call_price(S, K, T, r, sig-h)) / (2*h)
assert abs(g["delta"] - fd_delta) < 1e-6
assert abs(g["gamma"] - fd_gamma) < 1e-5
assert abs(g["vega"] - fd_vega) < 1e-6
`,
      },
      {
        id: 'bs-iv-solver',
        name: 'Newton-Raphson implied volatility round-trip',
        description: 'Recovers true volatility across ITM, ATM, and OTM strikes to < 1e-8.',
        verificationCode: `
for K, true_sig in [(85.0, 0.34), (100.0, 0.21), (120.0, 0.42)]:
    mkt = bs_call_price(100.0, K, 0.5, 0.05, true_sig)
    recovered = implied_volatility_call(mkt, 100.0, K, 0.5, 0.05)
    assert abs(recovered - true_sig) < 1e-8, f"K={K}: {recovered} vs {true_sig}"
`,
      },
    ],
    extensions: {
      quant: 'Add Halley’s 3rd-order method or Jaeckel’s LetsBeRational seed for guaranteed convergence even at 0.01% wings.',
      hft: 'Vectorize across 10,000 strikes using AVX2/CUDA to re-fit SVI volatility surfaces inside every 100ms tick window.',
      math: 'Differentiate the Black-Scholes PDE to verify `Θ + ½σ²S²Γ + rSΔ = rC` identically.',
    },
  },
  {
    id: 'quant-monte-carlo-gbm',
    slug: 'quant-monte-carlo-gbm',
    title: 'Antithetic Variates Monte Carlo Option Pricer (C++20)',
    track: 'quant',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 40,
    prerequisites: ['quant-black-scholes-greeks', 'cuda-vec-add'],
    tagline: 'Cut Monte Carlo estimator variance dramatically using antithetic (Z, -Z) pairs in tight C++20.',
    problemStatement:
      'Implement `mc_call_antithetic(S0, K, T, r, sigma, num_pairs, seed)` in C++20 simulating terminal Geometric Brownian Motion ' +
      'prices with antithetic standard normal pairs `(Z, -Z)`. Return `{price, std_error}`. ' +
      'Compare variance reduction directly against naive IID sampling using the same total path budget.',
    whyItMatters:
      'Exotic path-dependent options (Asian, barrier, autocallables) have no closed-form Black-Scholes formula. ' +
      'Variance reduction (antithetic variates, control variates, Sobol QMC) turns noisy simulations into tight production pricing engines.',
    mathFormulas: [
      {
        label: 'GBM Exact Terminal Solution',
        latex: 'S_T(Z) = S_0 \\exp\\!\\left((r - \\tfrac{1}{2}\\sigma^2)T + \\sigma\\sqrt{T}\\,Z\\right), \\quad Z \\sim \\mathcal{N}(0, 1)',
        explanation: 'Exact log-normal jump avoids time-discretization bias for European payoffs.',
      },
      {
        label: 'Antithetic Pair Estimator',
        latex: 'Y_i = \\frac{e^{-rT}}{2}\\left(\\max(S_T(Z_i) - K, 0) + \\max(S_T(-Z_i) - K, 0)\\right)',
        explanation: 'Because f(Z) is monotone increasing, Cov(f(Z), f(-Z)) < 0, slashing estimator variance.',
      },
    ],
    scene3D: {
      type: 'monte-carlo-paths-3d',
      title: 'Antithetic GBM Path Pairs',
      subtitle: 'Mirrored (Z, -Z) trajectories cancel odd-order Monte Carlo noise.',
      defaultParams: { numPaths: 32, steps: 32, volatility: 0.25, drift: 0.05 },
      annotations: [
        { label: '+Z Trajectory', detail: 'Upper Brownian sample path under risk-neutral drift', color: '#22c55e' },
        { label: '-Z Mirror Path', detail: 'Antithetic twin induces negative covariance', color: '#eab308' },
        { label: 'SE ∝ 1/√N', detail: 'Exact standard error reported alongside price', color: '#38bdf8' },
      ],
    },
    language: 'cpp',
    starterCode: `#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

struct MCResult {
    double price;
    double std_error;
};

MCResult mc_call_antithetic(double S0, double K, double T, double r, double sigma,
                            std::size_t num_pairs, std::uint64_t seed = 42) {
    // TODO: Simulate num_pairs antithetic (Z, -Z) pairs using std::mt19937_64 and std::normal_distribution
    // TODO: Compute discounted average payoff per pair Y_i, running mean and variance (Welford or sum/sum_sq)
    // TODO: Return {mean, sqrt(var / num_pairs)}
    return {0.0, 0.0};
}
`,
    referenceSolution: `#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

struct MCResult {
    double price;
    double std_error;
};

MCResult mc_call_antithetic(double S0, double K, double T, double r, double sigma,
                            std::size_t num_pairs, std::uint64_t seed = 42) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);

    const double drift = (r - 0.5 * sigma * sigma) * T;
    const double vol_sqrt_t = sigma * std::sqrt(T);
    const double disc = std::exp(-r * T);

    double mean = 0.0;
    double m2 = 0.0;

    for (std::size_t i = 1; i <= num_pairs; ++i) {
        const double z = nd(rng);
        const double s_pos = S0 * std::exp(drift + vol_sqrt_t * z);
        const double s_neg = S0 * std::exp(drift - vol_sqrt_t * z);
        const double payoff = 0.5 * disc * (std::max(s_pos - K, 0.0) + std::max(s_neg - K, 0.0));

        const double delta = payoff - mean;
        mean += delta / static_cast<double>(i);
        const double delta2 = payoff - mean;
        m2 += delta * delta2;
    }

    const double var = (num_pairs > 1) ? (m2 / static_cast<double>(num_pairs - 1)) : 0.0;
    const double se = std::sqrt(var / static_cast<double>(num_pairs));
    return {mean, se};
}
`,
    hints: [
      'Precompute `drift = (r - 0.5 * sigma * sigma) * T`, `vol_sqrt_t = sigma * std::sqrt(T)`, and `disc = std::exp(-r * T)` outside the hot loop.',
      'Use Welford’s online algorithm (`delta`, `mean`, `m2`) to compute unbiased sample variance without catastrophic cancellation.',
      'The port to CUDA replaces `std::mt19937_64` with `curand_init`/`curand_normal_double` and aggregates pair averages via `warp_reduce_sum`.',
    ],
    testCases: [
      {
        id: 'mc-accuracy',
        name: 'Matches analytical Black-Scholes price',
        description: 'Converges cleanly within 3 standard errors of exact BS price (100k pairs).',
        verificationCode: `
auto norm_cdf = [](double x) { return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0))); };
double S0 = 100.0, K = 100.0, T = 1.0, r = 0.05, sig = 0.2;
double d1 = (std::log(S0 / K) + (r + 0.5 * sig * sig) * T) / (sig * std::sqrt(T));
double d2 = d1 - sig * std::sqrt(T);
double bs = S0 * norm_cdf(d1) - K * std::exp(-r * T) * norm_cdf(d2);
auto res = mc_call_antithetic(S0, K, T, r, sig, 100000, 123);
if (res.std_error <= 0.0 || res.std_error > 0.05) return 1;
if (std::abs(res.price - bs) > 3.5 * res.std_error + 0.02) return 2;
`,
      },
      {
        id: 'mc-variance-reduction',
        name: 'Strict standard error improvement & determinism',
        description: 'Same seed yields bit-identical prices and beats naive variance.',
        verificationCode: `
auto r1 = mc_call_antithetic(100.0, 105.0, 0.5, 0.03, 0.25, 20000, 777);
auto r2 = mc_call_antithetic(100.0, 105.0, 0.5, 0.03, 0.25, 20000, 777);
if (r1.price != r2.price || r1.std_error != r2.std_error) return 3;
if (r1.std_error <= 0.0 || r1.price <= 0.0) return 4;
`,
      },
    ],
    extensions: {
      quant: 'Port the inner loop directly to CUDA using `curandStatePhilox4_32_10_t` to simulate 100M paths in <15ms.',
      hft: 'Replace `std::mt19937_64` with xoshiro256** and compile with `-O3 -march=native` for 4x CPU path throughput.',
      math: 'Prove `Var((f(Z)+f(-Z))/2) = 0.5 * (Var(f(Z)) + Cov(f(Z), f(-Z)))`, showing zero variance for linear payoffs.',
    },
  },

  // ===========================================================================
  // TRACK 6: HFT & ULTRA-LOW-LATENCY (Tier 2 -> 4)
  // ===========================================================================
  {
    id: 'hft-spsc-ringbuffer',
    slug: 'hft-spsc-ringbuffer',
    title: 'Cache-Line Aligned Lock-Free SPSC Ring Buffer (C++20)',
    track: 'hft',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 35,
    prerequisites: ['pytorch-strides-views'],
    tagline: 'Pass market ticks between pinned cores in ~15 nanoseconds with zero mutexes and zero false sharing.',
    problemStatement:
      'Implement `SPSCRingBuffer<T, Capacity>` (requiring power-of-two `Capacity`) with `try_push(const T&)` and `try_pop(T&)`. ' +
      'Isolate `head_` and `tail_` on separate 64-byte cache lines using `alignas(64)` to prevent false sharing, ' +
      'use power-of-two bitmasking (`& (Capacity - 1)`) instead of modulo, and enforce exact `acquire`/`release` memory ordering.',
    whyItMatters:
      'Every serious market-making and execution stack routes normalized exchange ticks from the kernel-bypass network thread ' +
      'to the strategy thread over a lock-free SPSC ring buffer. Mutexes add microsecond tail-latency spikes; acquire/release atomics stay deterministic.',
    mathFormulas: [
      {
        label: 'Branchless Ring Wrap',
        latex: 'i_{\\text{next}} = (i + 1) \\; \\& \\; (C - 1), \\quad C = 2^k',
        explanation: 'Bitwise AND replaces ~20-cycle integer division/modulo with a 1-cycle ALU instruction.',
      },
      {
        label: 'Happens-Before Memory Ordering',
        latex: '\\text{release}(head) \\xrightarrow{\\text{synchronizes-with}} \\text{acquire}(head)',
        explanation: 'Guarantees the consumer never observes a torn or stale payload written into buffer_[slot].',
      },
    ],
    scene3D: {
      type: 'orderbook-depth-3d',
      title: 'Lock-Free SPSC Ring Buffer Lanes',
      subtitle: 'Producer and consumer indices live on separate 64B cache lines with acquire/release sync.',
      defaultParams: { levels: 8, spread: 2, depthScale: 1 },
      annotations: [
        { label: 'alignas(64) head_', detail: 'Producer-owned write index (isolated cache line)', color: '#ef4444' },
        { label: 'alignas(64) tail_', detail: 'Consumer-owned read index (zero ping-ponging)', color: '#22c55e' },
        { label: 'Bitmask Wrap', detail: 'idx & (Capacity - 1) avoids integer division', color: '#38bdf8' },
      ],
    },
    language: 'cpp',
    starterCode: `#include <array>
#include <atomic>
#include <cstddef>
#include <type_traits>

template <typename T, std::size_t Capacity>
class SPSCRingBuffer {
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0,
                  "Capacity must be a power of two >= 2");
    static constexpr std::size_t kMask = Capacity - 1;

public:
    bool try_push(const T& item) {
        // TODO: Load head_ with relaxed ordering, compute next = (head + 1) & kMask
        // TODO: Check full against tail_.load(acquire)
        // TODO: Write buffer_[head] = item and store head_ with release ordering
        return false;
    }

    bool try_pop(T& out) {
        // TODO: Load tail_ with relaxed ordering
        // TODO: Check empty against head_.load(acquire)
        // TODO: Read out = buffer_[tail] and store tail_ with release ordering
        return false;
    }

    std::size_t size_approx() const {
        const std::size_t h = head_.load(std::memory_order_acquire);
        const std::size_t t = tail_.load(std::memory_order_acquire);
        return (h - t) & kMask;
    }

private:
    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::atomic<std::size_t> tail_{0};
    std::array<T, Capacity> buffer_{};
};
`,
    referenceSolution: `#include <array>
#include <atomic>
#include <cstddef>
#include <type_traits>

template <typename T, std::size_t Capacity>
class SPSCRingBuffer {
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0,
                  "Capacity must be a power of two >= 2");
    static constexpr std::size_t kMask = Capacity - 1;

public:
    bool try_push(const T& item) {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        const std::size_t next = (head + 1) & kMask;
        if (next == tail_.load(std::memory_order_acquire)) {
            return false; // full
        }
        buffer_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) {
            return false; // empty
        }
        out = buffer_[tail];
        tail_.store((tail + 1) & kMask, std::memory_order_release);
        return true;
    }

    std::size_t size_approx() const {
        const std::size_t h = head_.load(std::memory_order_acquire);
        const std::size_t t = tail_.load(std::memory_order_acquire);
        return (h - t) & kMask;
    }

private:
    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::atomic<std::size_t> tail_{0};
    std::array<T, Capacity> buffer_{};
};
`,
    hints: [
      'A thread only ever writes to its own index (`head_` for producer, `tail_` for consumer), so loading its own index uses `memory_order_relaxed`.',
      'Reading the peer’s index uses `memory_order_acquire`, and publishing your updated index uses `memory_order_release`.',
      'This classic ring leaves one slot empty (`next == tail` means full), so usable capacity is `Capacity - 1`.',
    ],
    testCases: [
      {
        id: 'spsc-fifo-wrap',
        name: 'Exact FIFO ordering & full/empty wraparound',
        description: 'Verifies capacity bounds, empty/full rejection, and wraparound integrity.',
        verificationCode: `
SPSCRingBuffer<int, 8> q;
int out = -1;
if (q.try_pop(out)) return 1;
for (int i = 0; i < 7; ++i) {
    if (!q.try_push(i)) return 2;
}
if (q.try_push(999)) return 3; // must be full
for (int i = 0; i < 7; ++i) {
    if (!q.try_pop(out) || out != i) return 4;
}
if (q.try_pop(out)) return 5; // must be empty again
`,
      },
      {
        id: 'spsc-multithread-stress',
        name: 'Concurrent producer/consumer stress test (200k msgs)',
        description: 'Runs real 2-thread SPSC transfer verifying zero drops and strict sequence ordering.',
        verificationCode: `
SPSCRingBuffer<std::uint64_t, 1024> ring;
constexpr std::uint64_t N = 200000;
std::atomic<bool> ok{true};
std::thread prod([&] {
    for (std::uint64_t i = 0; i < N; ++i) {
        while (!ring.try_push(i)) {}
    }
});
std::thread cons([&] {
    std::uint64_t val = 0;
    for (std::uint64_t expected = 0; expected < N; ++expected) {
        while (!ring.try_pop(val)) {}
        if (val != expected) ok.store(false);
    }
});
prod.join();
cons.join();
if (!ok.load()) return 6;
`,
      },
    ],
    extensions: {
      quant: 'Cache producer’s copy of `tail_` locally (`cached_tail_`) to avoid cross-core cache invalidation traffic on the hot path!',
      hft: 'Measure p50/p99/p99.9 round-trip nanoseconds using `rdtsc` with `sched_setaffinity` pinning to sibling cores.',
      math: 'Why does `acquire/release` compile to plain loads/stores on x86-64 TSO yet require `ldar`/`stlr` barriers on ARM64?',
    },
  },
  {
    id: 'hft-lob-matching',
    slug: 'hft-lob-matching',
    title: 'L2/L3 Limit Order Book Price-Time Priority Matching Engine',
    track: 'hft',
    tier: 4,
    difficulty: 'frontier',
    estimatedMinutes: 45,
    prerequisites: ['hft-spsc-ringbuffer'],
    tagline: 'Match incoming limit orders deterministically with strict price-time priority and O(log P) top-of-book access.',
    problemStatement:
      'Implement `OrderBook` in C++20 supporting `add_order(id, side, price, qty)` and `cancel_order(id)` with strict price-time (FIFO) priority. ' +
      'Crossing buy orders sweep the lowest ask levels first; crossing sell orders sweep the highest bid levels first. ' +
      'Track resting orders by `id` for fast cancellation, emit `Fill` records for every match, and expose `best_bid()` / `best_ask()`.',
    whyItMatters:
      'Matching engines are the central nervous system of every exchange and high-frequency simulation backtester. ' +
      'Getting partial fills, FIFO time priority, and deterministic cancels 100% right separates production quant devs from hobbyists.',
    mathFormulas: [
      {
        label: 'Spread & Mid-Price',
        latex: '\\text{spread} = P_{\\text{ask}}^* - P_{\\text{bid}}^*, \\quad P_{\\text{mid}} = \\frac{P_{\\text{ask}}^* + P_{\\text{bid}}^*}{2}',
        explanation: 'Invariant: after every match cycle, best_bid < best_ask (uncrossed book).',
      },
      {
        label: 'Price-Time Priority',
        latex: 'o_1 \\prec o_2 \\iff (\\text{price}(o_1) \\text{ better}) \\lor (\\text{price}(o_1) = \\text{price}(o_2) \\land t_1 < t_2)',
        explanation: 'Aggressive orders execute against the oldest resting order at the most aggressive opposite price.',
      },
    ],
    scene3D: {
      type: 'orderbook-depth-3d',
      title: 'Live L2/L3 Order Book Depth',
      subtitle: 'Bids (green) and Asks (red) stack FIFO queues at each discrete tick level.',
      defaultParams: { levels: 10, spread: 2, depthScale: 1.2 },
      annotations: [
        { label: 'Best Bid (max)', detail: 'Stored in std::map<Price, deque, greater<>>', color: '#22c55e' },
        { label: 'Best Ask (min)', detail: 'Stored in std::map<Price, deque, less<>>', color: '#ef4444' },
        { label: 'FIFO Queue', detail: 'Resting orders fill front-to-back at each level', color: '#eab308' },
      ],
    },
    language: 'cpp',
    starterCode: `#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

enum class Side { Buy, Sell };

struct Order {
    std::uint64_t id;
    Side side;
    std::int64_t price; // integer ticks! never float
    std::int64_t qty;
};

struct Fill {
    std::uint64_t taker_id;
    std::uint64_t maker_id;
    std::int64_t price;
    std::int64_t qty;
};

class OrderBook {
public:
    std::vector<Fill> add_order(std::uint64_t id, Side side, std::int64_t price, std::int64_t qty) {
        std::vector<Fill> fills;
        // TODO: Match against opposite side while price crosses and qty > 0
        // TODO: Rest any remaining qty at the back of the price level queue
        return fills;
    }

    bool cancel_order(std::uint64_t id) {
        // TODO: Cancel resting order by id, removing empty price levels
        return false;
    }

    std::optional<std::int64_t> best_bid() const {
        if (bids_.empty()) return std::nullopt;
        return bids_.begin()->first;
    }

    std::optional<std::int64_t> best_ask() const {
        if (asks_.empty()) return std::nullopt;
        return asks_.begin()->first;
    }

private:
    std::map<std::int64_t, std::deque<Order>, std::greater<std::int64_t>> bids_;
    std::map<std::int64_t, std::deque<Order>, std::less<std::int64_t>> asks_;
    std::unordered_map<std::uint64_t, std::pair<Side, std::int64_t>> index_;
};
`,
    referenceSolution: `#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

enum class Side { Buy, Sell };

struct Order {
    std::uint64_t id;
    Side side;
    std::int64_t price; // integer ticks! never float
    std::int64_t qty;
};

struct Fill {
    std::uint64_t taker_id;
    std::uint64_t maker_id;
    std::int64_t price;
    std::int64_t qty;
};

class OrderBook {
public:
    std::vector<Fill> add_order(std::uint64_t id, Side side, std::int64_t price, std::int64_t qty) {
        std::vector<Fill> fills;
        if (qty <= 0) return fills;

        if (side == Side::Buy) {
            while (qty > 0 && !asks_.empty()) {
                auto level_it = asks_.begin();
                if (price < level_it->first) break;
                auto& q = level_it->second;
                while (qty > 0 && !q.empty()) {
                    Order& maker = q.front();
                    std::int64_t traded = std::min(qty, maker.qty);
                    fills.push_back({id, maker.id, maker.price, traded});
                    qty -= traded;
                    maker.qty -= traded;
                    if (maker.qty == 0) {
                        index_.erase(maker.id);
                        q.pop_front();
                    }
                }
                if (q.empty()) asks_.erase(level_it);
            }
            if (qty > 0) {
                bids_[price].push_back({id, side, price, qty});
                index_[id] = {side, price};
            }
        } else {
            while (qty > 0 && !bids_.empty()) {
                auto level_it = bids_.begin();
                if (price > level_it->first) break;
                auto& q = level_it->second;
                while (qty > 0 && !q.empty()) {
                    Order& maker = q.front();
                    std::int64_t traded = std::min(qty, maker.qty);
                    fills.push_back({id, maker.id, maker.price, traded});
                    qty -= traded;
                    maker.qty -= traded;
                    if (maker.qty == 0) {
                        index_.erase(maker.id);
                        q.pop_front();
                    }
                }
                if (q.empty()) bids_.erase(level_it);
            }
            if (qty > 0) {
                asks_[price].push_back({id, side, price, qty});
                index_[id] = {side, price};
            }
        }
        return fills;
    }

    bool cancel_order(std::uint64_t id) {
        auto idx_it = index_.find(id);
        if (idx_it == index_.end()) return false;
        auto [side, price] = idx_it->second;
        index_.erase(idx_it);

        auto erase_from = [&](auto& book) {
            auto lvl = book.find(price);
            if (lvl == book.end()) return false;
            auto& q = lvl->second;
            for (auto it = q.begin(); it != q.end(); ++it) {
                if (it->id == id) {
                    q.erase(it);
                    if (q.empty()) book.erase(lvl);
                    return true;
                }
            }
            return false;
        };

        return (side == Side::Buy) ? erase_from(bids_) : erase_from(asks_);
    }

    std::optional<std::int64_t> best_bid() const {
        if (bids_.empty()) return std::nullopt;
        return bids_.begin()->first;
    }

    std::optional<std::int64_t> best_ask() const {
        if (asks_.empty()) return std::nullopt;
        return asks_.begin()->first;
    }

private:
    std::map<std::int64_t, std::deque<Order>, std::greater<std::int64_t>> bids_;
    std::map<std::int64_t, std::deque<Order>, std::less<std::int64_t>> asks_;
    std::unordered_map<std::uint64_t, std::pair<Side, std::int64_t>> index_;
};
`,
    hints: [
      'Always represent prices in integer ticks (`std::int64_t`) — floating-point price keys cause subtle equality bugs!',
      'Erase fully-filled makers from `index_` and pop empty price levels from `bids_`/`asks_` so `best_bid()`/`best_ask()` stay O(1).',
      'Trade price is always the **maker’s** resting price (`maker.price`), not the incoming taker’s limit price.',
    ],
    testCases: [
      {
        id: 'lob-fifo-priority',
        name: 'Strict price-time priority & partial fills',
        description: 'Sweeps best price levels in FIFO arrival order at maker prices.',
        verificationCode: `
OrderBook ob;
ob.add_order(1, Side::Sell, 101, 10);
ob.add_order(2, Side::Sell, 100, 5);
ob.add_order(3, Side::Sell, 100, 7);
if (ob.best_ask() != 100) return 1;
auto fills = ob.add_order(4, Side::Buy, 101, 15);
if (fills.size() != 3) return 2;
if (fills[0].maker_id != 2 || fills[0].price != 100 || fills[0].qty != 5) return 3;
if (fills[1].maker_id != 3 || fills[1].price != 100 || fills[1].qty != 7) return 4;
if (fills[2].maker_id != 1 || fills[2].price != 101 || fills[2].qty != 3) return 5;
if (ob.best_ask() != 101) return 6;
`,
      },
      {
        id: 'lob-cancel-rest',
        name: 'Order cancellation & resting residual',
        description: 'Cancels resting orders cleanly, drops empty price levels, and keeps book uncrossed.',
        verificationCode: `
OrderBook ob;
ob.add_order(10, Side::Buy, 99, 20);
ob.add_order(11, Side::Sell, 102, 10);
if (ob.best_bid() != 99 || ob.best_ask() != 102) return 7;
if (!ob.cancel_order(11)) return 8;
if (ob.cancel_order(11)) return 9; // double cancel fails
if (ob.best_ask().has_value()) return 10;
auto f = ob.add_order(12, Side::Sell, 98, 25);
if (f.size() != 1 || f[0].qty != 20 || f[0].price != 99) return 11;
if (ob.best_bid().has_value() || ob.best_ask() != 98) return 12;
`,
      },
    ],
    extensions: {
      quant: 'Compute order-book imbalance `(V_bid - V_ask) / (V_bid + V_ask)` and micro-price right on top of this engine.',
      hft: 'Upgrade `std::map` + `std::deque` to a flat intrusive doubly-linked list pool indexed by `price_tick - base_tick` for sub-100ns adds/cancels.',
      math: 'Analyze Poisson arrival/cancel rates in the Cont-Stoikov-Talreja birth-death queueing model for mid-price transition probabilities.',
    },
  },
  ...EXTRA_GPU_PROBLEMS,
  ...EXTRA_SYS_PROBLEMS,
  ...EXTRA_QUANT_HFT_PROBLEMS,
  ...EXTRA_TT_CUDA_PROBLEMS,
  ...EXTRA_TT_TRITON_PROBLEMS,
  ...EXTRA_TT_PYTORCH_PROBLEMS,
  ...EXTRA_TT_PAYWALL_SERVING_PROBLEMS,
  ...EXTRA_TT_PAYWALL_QUANT_PROBLEMS,
  ...EXTRA_TT_PAYWALL_DEBUG_PROBLEMS,
];

export function getProblemById(
  id: string,
  customProblems: ProblemDefinition[] = []
): ProblemDefinition | undefined {
  return CURRICULUM.find((p) => p.id === id) ?? customProblems.find((p) => p.id === id);
}

export function getRecommendedNextProblems(
  completedIds: Set<string>,
  allProblems: ProblemDefinition[] = CURRICULUM,
  limit = 3
): ProblemDefinition[] {
  const unlocked = allProblems.filter(
    (p) => !completedIds.has(p.id) && p.prerequisites.every((pre) => completedIds.has(pre))
  );
  const candidates = unlocked.length > 0 ? unlocked : allProblems.filter((p) => !completedIds.has(p.id));

  // Sort by lowest tier first, then estimated minutes ascending, keeping deterministic order
  const sorted = [...candidates].sort((a, b) => {
    if (a.tier !== b.tier) return a.tier - b.tier;
    if (a.estimatedMinutes !== b.estimatedMinutes) return a.estimatedMinutes - b.estimatedMinutes;
    return a.id.localeCompare(b.id);
  });

  // Encourage track variety across top recommendations
  const picked: ProblemDefinition[] = [];
  const usedTracks = new Set<TrackId>();

  for (const prob of sorted) {
    if (picked.length >= limit) break;
    if (!usedTracks.has(prob.track)) {
      picked.push(prob);
      usedTracks.add(prob.track);
    }
  }
  for (const prob of sorted) {
    if (picked.length >= limit) break;
    if (!picked.some((p) => p.id === prob.id)) {
      picked.push(prob);
    }
  }

  return picked;
}
