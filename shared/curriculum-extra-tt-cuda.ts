import type { ProblemDefinition } from './types.ts';

export const EXTRA_TT_CUDA_PROBLEMS: ProblemDefinition[] = [
  // ===========================================================================
  // 1. cuda-fused-bias-gelu-residual (Tier 2, intermediate)
  // ===========================================================================
  {
    id: 'cuda-fused-bias-gelu-residual',
    slug: 'cuda-fused-bias-gelu-residual',
    title: 'Fused Bias + Fast Tanh-GELU + Residual Add Kernel',
    track: 'cuda',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 30,
    prerequisites: ['cuda-vec-add'],
    tagline:
      'Collapse bias addition, tanh-approximated GELU, and residual addition into a single coalesced HBM pass.',
    problemStatement:
      'Implement a CUDA kernel `fused_bias_gelu_residual_kernel` that transforms a row-major `[rows, cols]` activation tensor `x`, ' +
      'a per-column bias vector `bias[cols]`, and a matching `[rows, cols]` residual tensor `residual` into `out[row, col]` in a single pass over global memory. ' +
      'Use a 2D thread block layout where `col = blockIdx.x * blockDim.x + threadIdx.x` maps to the contiguous column axis for coalesced reads/writes ' +
      'and `row = blockIdx.y * blockDim.y + threadIdx.y` selects the row. Guard out-of-bounds threads with `if (row < rows && col < cols)`, ' +
      'compute `u = x[idx] + bias[col]`, apply the fast tanh GELU approximation ' +
      '`0.5f * u * (1.0f + tanhf(0.7978845608f * (u + 0.044715f * u * u * u)))`, and write `out[idx] = residual[idx] + gelu`.',
    whyItMatters:
      'In Transformer MLP blocks, running bias add, GELU activation, and residual add as three separate PyTorch kernels writes and reloads ' +
      'the full `[rows, cols]` intermediate tensor from HBM three times. Fusing all three keeps the intermediate `u` and `gelu` strictly in registers, ' +
      'cutting HBM traffic from 6× tensor size (read+write × 3) down to 3× (read `x`, read `residual`, write `out`).',
    mathFormulas: [
      {
        label: 'Fused Epilogue Operation',
        latex: 'y_{r,c} = \\mathrm{res}_{r,c} + \\mathrm{GELU}\\left(x_{r,c} + b_c\\right)',
        explanation:
          'Each output element depends only on its corresponding activation, column bias, and residual entry—zero cross-thread communication needed.',
      },
      {
        label: 'Fast Tanh-GELU Approximation',
        latex: '\\mathrm{GELU}(u) \\approx \\frac{1}{2} u \\left(1 + \\tanh\\!\\left(\\sqrt{\\frac{2}{\\pi}}\\left(u + 0.044715\\,u^3\\right)\\right)\\right)',
        explanation:
          'Replaces the exact Gaussian CDF error function `erf` with a cubic polynomial inside `tanhf` using `sqrt(2/pi) ≈ 0.7978845608f`.',
      },
      {
        label: 'HBM Traffic Reduction (Ignoring Tiny Bias)',
        latex: '\\text{Unfused: } 6\\,M N \\text{ floats} \\;\\longrightarrow\\; \\text{Fused: } 3\\,M N \\text{ floats} \\; (2\\times \\text{ less traffic})',
        explanation:
          'Because bias add, GELU, and residual add are deeply memory-bandwidth bound, halving HBM bytes nearly doubles effective throughput.',
      },
    ],
    scene3D: {
      type: 'thread-grid-3d',
      title: '2D Coalesced Elementwise Fusion Grid',
      subtitle: 'Threads sweep contiguously across columns while reusing the 1D bias vector across rows.',
      defaultParams: { blocks: 4, threadsPerBlock: 32, arrayLength: 256 },
      annotations: [
        { label: 'Contiguous Col (threadIdx.x)', detail: 'Adjacent lanes read/write coalesced 128-byte cache lines of x, residual, and out', color: '#22c55e' },
        { label: 'Broadcast Bias[col]', detail: 'Per-column bias stays hot in L1/L2 across every row block', color: '#f59e0b' },
        { label: 'Register-Only Intermediate', detail: 'u and gelu never spill back to HBM between ops', color: '#38bdf8' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_bias_gelu_residual_kernel(const float* __restrict__ x,
                                                const float* __restrict__ bias,
                                                const float* __restrict__ residual,
                                                float* __restrict__ out,
                                                int rows,
                                                int cols) {
    // TODO: Compute 2D global indices (col along x for coalescing, row along y)
    int col = 0;
    int row = 0;

    // TODO: Guard against out-of-bounds threads (row < rows && col < cols)
    // TODO: Form flattened index idx = row * cols + col
    // TODO: Compute u = x[idx] + bias[col]
    // TODO: Compute fast tanh GELU approximation using 0.7978845608f and 0.044715f
    // TODO: Fuse residual add and write out[idx] = residual[idx] + gelu
    (void)x;
    (void)bias;
    (void)residual;
    (void)out;
    (void)rows;
    (void)cols;
    (void)col;
    (void)row;
}
`,
    referenceSolution: `#include <cuda_runtime.h>
#include <math.h>

constexpr float SQRT_2_OVER_PI = 0.7978845608f;
constexpr float GELU_COEFF = 0.044715f;

__global__ void fused_bias_gelu_residual_kernel(const float* __restrict__ x,
                                                const float* __restrict__ bias,
                                                const float* __restrict__ residual,
                                                float* __restrict__ out,
                                                int rows,
                                                int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        int idx = row * cols + col;
        float u = x[idx] + bias[col];
        float inner = SQRT_2_OVER_PI * (u + GELU_COEFF * u * u * u);
        float gelu = 0.5f * u * (1.0f + tanhf(inner));
        out[idx] = residual[idx] + gelu;
    }
}
`,
    hints: [
      'Map `threadIdx.x` to `col = blockIdx.x * blockDim.x + threadIdx.x` and `threadIdx.y` to `row = blockIdx.y * blockDim.y + threadIdx.y` so consecutive warp lanes access consecutive memory addresses.',
      'After checking `if (row < rows && col < cols)`, compute `int idx = row * cols + col;` and keep `float u = x[idx] + bias[col];` in a register.',
      'Compute `float inner = 0.7978845608f * (u + 0.044715f * u * u * u);` and `float gelu = 0.5f * u * (1.0f + tanhf(inner));`, then store `out[idx] = residual[idx] + gelu;`.',
    ],
    testCases: [
      {
        id: 'fbgr-2d-bounds',
        name: '2D coalesced indexing & bounds guard',
        description: 'Maps blockIdx.x/y to col/row and guards out-of-bounds threads with row < rows && col < cols.',
        requiredPatterns: [
          'blockIdx\\.x\\s*\\*\\s*blockDim\\.x\\s*\\+\\s*threadIdx\\.x',
          'blockIdx\\.y\\s*\\*\\s*blockDim\\.y\\s*\\+\\s*threadIdx\\.y',
          'row\\s*<\\s*rows\\s*&&\\s*col\\s*<\\s*cols',
        ],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'fbgr-bias-tanh-gelu',
        name: 'Bias add & fast tanh-GELU approximation',
        description: 'Adds bias[col] in registers and evaluates tanhf using the 0.7978845608f and 0.044715f constants.',
        requiredPatterns: [
          'x\\[idx\\]\\s*\\+\\s*bias\\[col\\]',
          '0\\.7978845608f',
          '0\\.044715f',
          'tanhf\\s*\\(',
        ],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'fbgr-residual-write',
        name: 'Single-pass residual fusion',
        description: 'Applies the 0.5f * u * (1.0f + ...) factor and writes residual[idx] + gelu in one store.',
        requiredPatterns: [
          '0\\.5f\\s*\\*\\s*u\\s*\\*\\s*\\(\\s*1\\.0f\\s*\\+',
          'out\\[idx\\]\\s*=\\s*residual\\[idx\\]\\s*\\+\\s*gelu',
        ],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'In FP8/INT8 Transformer inference, fold the dequantization scale directly into this epilogue before applying bias and GELU to avoid an extra precision-cast kernel.',
      hft: 'Replace `tanhf` with inline PTX `tanh.approx.f32` (available on SM 7.5+) and vectorize loads/stores with `float4` when `cols % 4 == 0` to push near-peak HBM3 bandwidth.',
      math: 'Verify the maximum absolute approximation error between tanh-GELU and exact `erf`-GELU over `u in [-6, 6]` and note why the derivative stays smooth everywhere.',
    },
  },

  // ===========================================================================
  // 2. cuda-cosine-similarity (Tier 3, advanced)
  // ===========================================================================
  {
    id: 'cuda-cosine-similarity',
    slug: 'cuda-cosine-similarity',
    title: 'Fused Single-Pass Warp Cosine Similarity Kernel',
    track: 'cuda',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 35,
    prerequisites: ['cuda-warp-reduce'],
    tagline:
      'Accumulate dot(a,b), ||a||², and ||b||² in one HBM sweep and reduce all three via warp shuffles and rsqrtf.',
    problemStatement:
      'Implement a CUDA kernel `cosine_similarity_kernel` that computes the row-wise cosine similarity ' +
      '`out[row] = dot(a[row], b[row]) / (||a[row]||_2 * ||b[row]||_2 + eps)` for two row-major `[rows, dim]` matrices in a single pass over HBM. ' +
      'Assign one thread block per row (`row = blockIdx.x`). Each thread strides across `dim` accumulating three FP32 register totals: ' +
      '`ab`, `aa`, and `bb`. Reduce all three quantities inside each warp using `__shfl_down_sync(0xffffffff, ...)`, ' +
      'stage lane-0 warp totals in `__shared__` memory, call `__syncthreads()`, perform a final warp-0 shuffle reduction, ' +
      'and combine on thread 0 using `rsqrtf` without forming the overflow-prone product `aa_sum * bb_sum`.',
    whyItMatters:
      'Retrieval pipelines, embedding rerankers, and semantic similarity batches routinely score millions of vectors. ' +
      'Splitting `dot`, `norm(a)`, and `norm(b)` into three separate reductions triples HBM reads. ' +
      'Fusing all three accumulators in one strided loop turns cosine similarity into a single bandwidth-optimal streaming pass.',
    mathFormulas: [
      {
        label: 'Row-Wise Cosine Similarity',
        latex: '\\cos(\\mathbf{a}_r, \\mathbf{b}_r) = \\frac{\\sum_{j=0}^{D-1} a_{r,j} b_{r,j}}{\\sqrt{\\sum_{j=0}^{D-1} a_{r,j}^2}\\,\\sqrt{\\sum_{j=0}^{D-1} b_{r,j}^2} + \\varepsilon}',
        explanation:
          'Measures the cosine of the angle between each pair of row vectors while preventing division by zero when either vector vanishes.',
      },
      {
        label: 'Overflow-Safe rsqrtf Norm Formulation',
        latex: '\\|\\mathbf{a}\\|_2 = s_{aa} \\cdot \\operatorname{rsqrt}(s_{aa}), \\quad \\|\\mathbf{b}\\|_2 = s_{bb} \\cdot \\operatorname{rsqrt}(s_{bb})',
        explanation:
          'Computing each norm via `rsqrtf` avoids multiplying `s_aa * s_bb`, which can overflow FP32 when vector magnitudes exceed ~1e19.',
      },
      {
        label: 'Warp-Level Butterfly Reduction',
        latex: 'v \\leftarrow v + \\mathrm{shfl\\_down}(v, \\delta), \\quad \\delta \\in \\{16, 8, 4, 2, 1\\}',
        explanation:
          'Five register-to-register warp shuffle steps reduce 32 lane accumulators with zero shared-memory traffic inside the warp.',
      },
    ],
    scene3D: {
      type: 'warp-reduction-3d',
      title: 'Triple-Accumulator Warp Shuffle Tree',
      subtitle: 'Each lane accumulates (ab, aa, bb) in one pass, then folds all three totals across the warp.',
      defaultParams: { elements: 32, activeStep: 3 },
      annotations: [
        { label: 'Single-Pass Accumulators', detail: 'ab, aa, and bb stay pinned in FP32 registers during the grid-stride loop', color: '#22c55e' },
        { label: 'Warp Shuffle Reduction', detail: '5 __shfl_down_sync steps reduce 32 lanes directly via register file', color: '#a855f7' },
        { label: 'Overflow-Safe rsqrtf', detail: 'Normalizes with separate rsqrtf(aa) and rsqrtf(bb) factors on thread 0', color: '#f59e0b' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>
#include <math.h>

constexpr int BLOCK_SIZE = 256;
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    // TODO: Perform 5-step __shfl_down_sync(0xffffffff, val, offset) reduction
    return val;
}

__global__ void cosine_similarity_kernel(const float* __restrict__ a,
                                         const float* __restrict__ b,
                                         float* __restrict__ out,
                                         int rows,
                                         int dim,
                                         float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* a_row = a + static_cast<size_t>(row) * dim;
    const float* b_row = b + static_cast<size_t>(row) * dim;

    float ab = 0.0f;
    float aa = 0.0f;
    float bb = 0.0f;

    // TODO: Single-pass strided loop accumulating ab, aa, bb in registers

    // TODO: Warp-reduce ab, aa, and bb using warp_reduce_sum

    // TODO: Declare __shared__ float arrays s_ab, s_aa, s_bb of size NUM_WARPS
    // TODO: Lane 0 of each warp writes warp totals into shared memory, then __syncthreads()
    // TODO: Warp 0 loads the warp totals, runs warp_reduce_sum, and thread 0 writes out[row]
    //       using rsqrtf to combine ||a||_2 * ||b||_2 + eps safely
    (void)a_row;
    (void)b_row;
    (void)out;
    (void)eps;
    (void)ab;
    (void)aa;
    (void)bb;
}
`,
    referenceSolution: `#include <cuda_runtime.h>
#include <math.h>

constexpr int BLOCK_SIZE = 256;
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void cosine_similarity_kernel(const float* __restrict__ a,
                                         const float* __restrict__ b,
                                         float* __restrict__ out,
                                         int rows,
                                         int dim,
                                         float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* a_row = a + static_cast<size_t>(row) * dim;
    const float* b_row = b + static_cast<size_t>(row) * dim;

    float ab = 0.0f;
    float aa = 0.0f;
    float bb = 0.0f;

    for (int j = threadIdx.x; j < dim; j += BLOCK_SIZE) {
        float va = a_row[j];
        float vb = b_row[j];
        ab = fmaf(va, vb, ab);
        aa = fmaf(va, va, aa);
        bb = fmaf(vb, vb, bb);
    }

    ab = warp_reduce_sum(ab);
    aa = warp_reduce_sum(aa);
    bb = warp_reduce_sum(bb);

    __shared__ float s_ab[NUM_WARPS];
    __shared__ float s_aa[NUM_WARPS];
    __shared__ float s_bb[NUM_WARPS];

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp_id = threadIdx.x >> 5;

    if (lane == 0) {
        s_ab[warp_id] = ab;
        s_aa[warp_id] = aa;
        s_bb[warp_id] = bb;
    }
    __syncthreads();

    if (warp_id == 0) {
        float sum_ab = (lane < NUM_WARPS) ? s_ab[lane] : 0.0f;
        float sum_aa = (lane < NUM_WARPS) ? s_aa[lane] : 0.0f;
        float sum_bb = (lane < NUM_WARPS) ? s_bb[lane] : 0.0f;

        sum_ab = warp_reduce_sum(sum_ab);
        sum_aa = warp_reduce_sum(sum_aa);
        sum_bb = warp_reduce_sum(sum_bb);

        if (lane == 0) {
            float norm_prod = (sum_aa > 0.0f && sum_bb > 0.0f)
                                  ? (sum_aa * rsqrtf(sum_aa)) * (sum_bb * rsqrtf(sum_bb))
                                  : 0.0f;
            out[row] = sum_ab / (norm_prod + eps);
        }
    }
}
`,
    hints: [
      'Inside `warp_reduce_sum`, loop `for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1)` and execute `val += __shfl_down_sync(0xffffffff, val, offset);`.',
      'Read `a_row[j]` and `b_row[j]` exactly once per iteration of `for (int j = threadIdx.x; j < dim; j += BLOCK_SIZE)` and accumulate `ab`, `aa`, and `bb` with `fmaf`.',
      'Stage lane-0 totals into `__shared__ float s_ab[NUM_WARPS], s_aa[NUM_WARPS], s_bb[NUM_WARPS]`, synchronize, reduce on warp 0, and guard `sum_aa > 0.0f && sum_bb > 0.0f` before calling `rsqrtf`.',
    ],
    testCases: [
      {
        id: 'cos-single-pass-fma',
        name: 'Single-pass triple FMA accumulation',
        description: 'Reads each element once and accumulates ab, aa, and bb with fmaf in registers.',
        requiredPatterns: [
          'fmaf\\s*\\(\\s*va\\s*,\\s*vb\\s*,\\s*ab\\s*\\)',
          'fmaf\\s*\\(\\s*va\\s*,\\s*va\\s*,\\s*aa\\s*\\)',
          'fmaf\\s*\\(\\s*vb\\s*,\\s*vb\\s*,\\s*bb\\s*\\)',
        ],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'cos-warp-shfl-smem',
        name: 'Warp shuffle & shared-memory staging',
        description: 'Reduces using __shfl_down_sync, stores lane-0 warp sums in __shared__, and calls __syncthreads().',
        requiredPatterns: [
          '__shfl_down_sync\\s*\\(\\s*0xffffffff\\s*,\\s*val\\s*,\\s*offset\\s*\\)',
          '__shared__\\s+float\\s+s_ab\\[NUM_WARPS\\]',
          '__syncthreads\\s*\\(\\s*\\)',
        ],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'cos-rsqrt-combine',
        name: 'Overflow-safe rsqrtf final combine',
        description: 'Combines reduced norms using rsqrtf without forming sum_aa * sum_bb and adds eps.',
        requiredPatterns: [
          'rsqrtf\\s*\\(\\s*sum_aa\\s*\\)',
          'rsqrtf\\s*\\(\\s*sum_bb\\s*\\)',
          'out\\[row\\]\\s*=\\s*sum_ab\\s*/\\s*\\(\\s*norm_prod\\s*\\+\\s*eps\\s*\\)',
        ],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'For INT8/BF16 embedding search, accumulate the dot product and squared norms in FP32 (or INT32 for INT8) to prevent catastrophic rounding cancellation on nearly orthogonal vectors.',
      hft: 'In factor-exposure monitoring and alpha-signal orthogonality checks, compute pairwise rolling cosine correlations across 1,000+ signals using warp-per-row kernels for tiny `dim <= 128`.',
      math: 'Prove via Cauchy-Schwarz that `|cos(a, b)| <= 1` and analyze why subtracting `1 - cos(a, b)` loses precision for nearly parallel unit vectors compared to `0.5 * ||a - b||^2`.',
    },
  },

  // ===========================================================================
  // 3. cuda-conv3d-tiled (Tier 4, advanced)
  // ===========================================================================
  {
    id: 'cuda-conv3d-tiled',
    slug: 'cuda-conv3d-tiled',
    title: '3D Volumetric Convolution with Shared-Memory Halo Tiling',
    track: 'cuda',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 45,
    prerequisites: ['cuda-2d-stencil'],
    tagline:
      'Cooperatively stage an 8×8×8 volume tile plus its 1-voxel 3D halo (10×10×10) into shared memory for a 3×3×3 filter.',
    problemStatement:
      'Implement a CUDA kernel `conv3d_tiled_kernel` that applies a 3×3×3 convolution filter `kernel[27]` (row-major `[kz, ky, kx]`) ' +
      'to a 3D volume `in[D, H, W]` with zero-padded boundaries and writes `out[D, H, W]`. ' +
      'Use a 3D thread block of `TILE × TILE × TILE` (`8×8×8 = 512` threads) covering an output block indexed by `(blockIdx.z, blockIdx.y, blockIdx.x)`. ' +
      'Allocate `__shared__ float tile[SMEM][SMEM][SMEM]` (`SMEM = TILE + 2 * R = 10`, 1,000 floats = 4 KB). ' +
      'Because a full 3×3×3 kernel reads face, edge, AND corner halo voxels, cooperatively load all `SMEM³` cells using a flat strided loop ' +
      'over `tid`, call `__syncthreads()`, and accumulate the 27 filter taps strictly from shared memory for in-bounds output voxels.',
    whyItMatters:
      'Naive 3D convolution reads 27 global voxels per output voxel. On a 3D grid, neighbor reuse is cubic (8×8×8 outputs need 10×10×10 inputs = 1.95 voxels/output), ' +
      'so shared-memory halo staging slashes theoretical global load traffic by ~13.8×—critical for medical CT/MRI volumes, video models, and 3D PDE solvers.',
    mathFormulas: [
      {
        label: '3×3×3 Zero-Padded Volumetric Convolution',
        latex: 'y_{z,y,x} = \\sum_{k_z=0}^{2} \\sum_{k_y=0}^{2} \\sum_{k_x=0}^{2} w_{k_z,k_y,k_x}\\,\\tilde{x}_{z+k_z-1,\\,y+k_y-1,\\,x+k_x-1}',
        explanation:
          'Sums the 27 weighted neighbors around voxel `(z, y, x)`, treating out-of-bounds coordinates as zero (`\\tilde{x} = 0`).',
      },
      {
        label: '3D Halo Tile Traffic Ratio',
        latex: '\\frac{\\text{Naive}}{\\text{Tiled}} = \\frac{27 \\cdot T^3}{(T + 2R)^3} = \\frac{27 \\cdot 512}{1000} \\approx 13.82\\times',
        explanation:
          'Cubic volume-to-surface scaling yields dramatically higher data reuse than 2D stencils, even with a compact 8×8×8 tile.',
      },
      {
        label: 'Linear-to-3D Shared Tile Unpacking',
        latex: 's_z = \\lfloor i / S^2 \\rfloor, \\quad s_y = \\lfloor (i \\bmod S^2) / S \\rfloor, \\quad s_x = i \\bmod S',
        explanation:
          'Unpacks a flat cooperative loop index `i in [0, S^3)` evenly across all 512 threads so all 26 face, edge, and corner halo regions are filled without branch divergence.',
      },
    ],
    scene3D: {
      type: 'thread-grid-3d',
      title: '3D Halo Cube (10×10×10 Staging)',
      subtitle: '512 threads cooperatively fill 1,000 shared-memory voxels before computing 512 outputs.',
      defaultParams: { blocks: 4, threadsPerBlock: 16, arrayLength: 512 },
      annotations: [
        { label: 'Active Output Cube (8×8×8)', detail: 'Each thread owns one output voxel at tile[tz+1][ty+1][tx+1]', color: '#22c55e' },
        { label: 'Full 1-Voxel Halo Shell', detail: '488 face/edge/corner ghost voxels loaded via flat cooperative loop', color: '#f59e0b' },
        { label: '27-Tap SMEM Filter', detail: 'All 3×3×3 reads hit on-chip shared memory after a single barrier', color: '#38bdf8' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>

constexpr int TILE = 8;
constexpr int R = 1;
constexpr int SMEM = TILE + 2 * R; // 10

__device__ __forceinline__ float load_zero_padded_3d(const float* __restrict__ in,
                                                     int z, int y, int x,
                                                     int D, int H, int W) {
    if (z >= 0 && z < D && y >= 0 && y < H && x >= 0 && x < W) {
        return in[(static_cast<size_t>(z) * H + y) * W + x];
    }
    return 0.0f;
}

__global__ void conv3d_tiled_kernel(const float* __restrict__ in,
                                    const float* __restrict__ kernel,
                                    float* __restrict__ out,
                                    int D, int H, int W) {
    // TODO: Declare 3D shared-memory tile[SMEM][SMEM][SMEM]

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tz = threadIdx.z;
    int tid = (tz * TILE + ty) * TILE + tx;

    int base_x = blockIdx.x * TILE;
    int base_y = blockIdx.y * TILE;
    int base_z = blockIdx.z * TILE;

    // TODO: Cooperatively load all SMEM * SMEM * SMEM cells (including edges & corners)
    //       using load_zero_padded_3d and a strided loop over tid

    // TODO: Synchronize threads before reading the 3x3x3 neighborhood

    int ox = base_x + tx;
    int oy = base_y + ty;
    int oz = base_z + tz;

    if (ox < W && oy < H && oz < D) {
        float acc = 0.0f;
        // TODO: Accumulate the 3x3x3 convolution from tile[tz + kz][ty + ky][tx + kx]
        out[(static_cast<size_t>(oz) * H + oy) * W + ox] = acc;
    }
    (void)kernel;
    (void)tid;
}
`,
    referenceSolution: `#include <cuda_runtime.h>

constexpr int TILE = 8;
constexpr int R = 1;
constexpr int SMEM = TILE + 2 * R; // 10

__device__ __forceinline__ float load_zero_padded_3d(const float* __restrict__ in,
                                                     int z, int y, int x,
                                                     int D, int H, int W) {
    if (z >= 0 && z < D && y >= 0 && y < H && x >= 0 && x < W) {
        return in[(static_cast<size_t>(z) * H + y) * W + x];
    }
    return 0.0f;
}

__global__ void conv3d_tiled_kernel(const float* __restrict__ in,
                                    const float* __restrict__ kernel,
                                    float* __restrict__ out,
                                    int D, int H, int W) {
    __shared__ float tile[SMEM][SMEM][SMEM];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tz = threadIdx.z;
    int tid = (tz * TILE + ty) * TILE + tx;
    constexpr int NUM_THREADS = TILE * TILE * TILE;
    constexpr int SMEM_SIZE = SMEM * SMEM * SMEM;

    int base_x = blockIdx.x * TILE;
    int base_y = blockIdx.y * TILE;
    int base_z = blockIdx.z * TILE;

    for (int i = tid; i < SMEM_SIZE; i += NUM_THREADS) {
        int sz = i / (SMEM * SMEM);
        int rem = i % (SMEM * SMEM);
        int sy = rem / SMEM;
        int sx = rem % SMEM;

        int gz = base_z + sz - R;
        int gy = base_y + sy - R;
        int gx = base_x + sx - R;

        tile[sz][sy][sx] = load_zero_padded_3d(in, gz, gy, gx, D, H, W);
    }

    __syncthreads();

    int ox = base_x + tx;
    int oy = base_y + ty;
    int oz = base_z + tz;

    if (ox < W && oy < H && oz < D) {
        float acc = 0.0f;
        #pragma unroll
        for (int kz = 0; kz < 3; ++kz) {
            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
                #pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    float w = kernel[(kz * 3 + ky) * 3 + kx];
                    acc = fmaf(tile[tz + kz][ty + ky][tx + kx], w, acc);
                }
            }
        }
        out[(static_cast<size_t>(oz) * H + oy) * W + ox] = acc;
    }
}
`,
    hints: [
      'Declare `__shared__ float tile[SMEM][SMEM][SMEM];` and compute `constexpr int NUM_THREADS = TILE * TILE * TILE;` (512) and `constexpr int SMEM_SIZE = SMEM * SMEM * SMEM;` (1000).',
      'In the cooperative loop `for (int i = tid; i < SMEM_SIZE; i += NUM_THREADS)`, unpack `(sz, sy, sx)` and offset global coordinates by `-R` before calling `load_zero_padded_3d`.',
      'After `__syncthreads();`, guard `if (ox < W && oy < H && oz < D)` and run three unrolled loops `kz, ky, kx in [0, 3)` reading `tile[tz + kz][ty + ky][tx + kx]` (since `tz + R + (kz - R) == tz + kz`).',
    ],
    testCases: [
      {
        id: 'conv3d-smem-alloc',
        name: '3D shared-memory halo allocation',
        description: 'Declares a 3D __shared__ float tile sized [SMEM][SMEM][SMEM].',
        requiredPatterns: [
          '__shared__\\s+float\\s+tile\\[SMEM\\]\\[SMEM\\]\\[SMEM\\]',
        ],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'conv3d-coop-halo-load',
        name: 'Cooperative full halo loading',
        description: 'Fills all SMEM_SIZE voxels via strided tid loop with -R offset and zero-padded global reads.',
        requiredPatterns: [
          'for\\s*\\(\\s*int\\s+i\\s*=\\s*tid\\s*;\\s*i\\s*<\\s*SMEM_SIZE\\s*;\\s*i\\s*\\+=\\s*NUM_THREADS\\s*\\)',
          'tile\\[sz\\]\\[sy\\]\\[sx\\]\\s*=\\s*load_zero_padded_3d',
          '__syncthreads\\s*\\(\\s*\\)',
        ],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'conv3d-27tap-fma',
        name: '27-tap shared-memory convolution',
        description: 'Accumulates the 3x3x3 filter taps from tile[tz + kz][ty + ky][tx + kx] using fmaf.',
        requiredPatterns: [
          'tile\\[tz\\s*\\+\\s*kz\\]\\[ty\\s*\\+\\s*ky\\]\\[tx\\s*\\+\\s*kx\\]',
          'kernel\\[\\(kz\\s*\\*\\s*3\\s*\\+\\s*ky\\)\\s*\\*\\s*3\\s*\\+\\s*kx\\]',
          'fmaf\\s*\\(',
        ],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Place the 27-float filter kernel in `__constant__` memory (or load into registers once per thread) so all warp lanes broadcast identical weights with zero L1 bank traffic.',
      hft: '3D finite-difference grids for stochastic-local-volatility (SLV) and multi-factor HJM PDEs use this exact halo-cube pattern; 2.5D Z-streaming cuts shared memory to 2D slices.',
      math: 'Compute the exact break-even tile width `T` where halo-loading overhead drops below 50% of total loaded voxels: `(T + 2)^3 / T^3 <= 2` (around `T >= 8`).',
    },
  },

  // ===========================================================================
  // 4. cuda-fp8-blockwise-gemm (Tier 5, frontier)
  // ===========================================================================
  {
    id: 'cuda-fp8-blockwise-gemm',
    slug: 'cuda-fp8-blockwise-gemm',
    title: 'Blockwise FP8 (E4M3) Scaled Tiled GEMM Kernel',
    track: 'cuda',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 50,
    prerequisites: ['cuda-tiled-gemm', 'cuda-quantized-gemv'],
    tagline:
      'Stage raw FP8 E4M3 tiles and per-block FP32 scales in shared memory, dequantize in registers, and apply two-level FP32 accumulation.',
    problemStatement:
      'Implement a CUDA kernel `fp8_blockwise_gemm_kernel` that multiplies two row-major FP8 E4M3FN-encoded matrices `A_fp8[M, K]` and `B_fp8[K, N]` ' +
      '(stored as `uint8_t`) with fine-grained blockwise FP32 scaling factors: per-row K-block activation scales `A_scales[M, ceil(K/TILE)]` ' +
      'and per-block weight scales `B_scales[ceil(K/TILE), ceil(N/TILE)]`. ' +
      'Stage 16×16 (`TILE = 16`) raw `uint8_t` tiles `As` and `Bs` alongside `s_a[TILE]` and `s_b` in `__shared__` memory (cutting shared-memory footprint 4× vs FP32!). ' +
      'Decode each E4M3FN byte to FP32 in registers via `fp8_e4m3_to_float`, accumulate the 16-wide inner dot product in a local register `tile_acc`, ' +
      'and promote `tile_acc` into the global accumulator via `acc = fmaf(tile_acc, s_a[ty] * s_b, acc)` once per K-tile.',
    whyItMatters:
      'Per-tensor FP8 quantization suffers severe clipping from outlier channels. Frontier models (such as DeepSeek-V3) solve this with blockwise FP8 E4M3 scaling ' +
      'paired with two-level FP32 accumulation: inner products run on uniform-scale FP8 tiles before rescaling into a high-precision FP32 accumulator.',
    mathFormulas: [
      {
        label: 'FP8 E4M3FN Value Decoding (Bias = 7)',
        latex: 'x = (-1)^s \\cdot \\begin{cases} 2^{-6} \\cdot \\frac{m}{8} & e = 0 \\text{ (subnormal)} \\\\ 2^{e-7} \\cdot \\left(1 + \\frac{m}{8}\\right) & 1 \\le e \\le 15,\\; (e,m)\\neq(15,7) \\end{cases}',
        explanation:
          '1 sign bit, 4 exponent bits, and 3 mantissa bits represent magnitudes up to ±448.0 with subnormals down to 2⁻⁹ ≈ 0.00195.',
      },
      {
        label: 'Blockwise Scaled Tiled GEMM',
        latex: 'C_{i,j} = \\sum_{t=0}^{\\lceil K/T \\rceil - 1} \\left(s^A_{i,t} \\cdot s^B_{t,\\lfloor j/T \\rfloor}\\right) \\sum_{k=0}^{T-1} \\hat{A}_{i,\\,tT+k}\\,\\hat{B}_{tT+k,\\,j}',
        explanation:
          'Pulling the constant block scales outside the inner `k` loop slashes scaling multiplications by 16× while matching exact FP32 math.',
      },
      {
        label: 'Shared-Memory Footprint Savings',
        latex: '\\text{SMEM}_{\\text{FP8}} = 2 \\cdot T^2 \\cdot 1\\text{ B} = 512\\text{ B} \\quad \\text{vs.} \\quad \\text{SMEM}_{\\text{FP32}} = 2048\\text{ B} \\; (4\\times \\text{ smaller})',
        explanation:
          'Staging raw quantized bytes instead of pre-dequantized floats preserves 4× shared-memory bandwidth and capacity.',
      },
    ],
    scene3D: {
      type: 'tiled-matmul-3d',
      title: 'Blockwise FP8 E4M3 Tiled GEMM',
      subtitle: 'Raw 1-byte tiles plus tiny FP32 block scales feed register-level dequantize-and-FMA.',
      defaultParams: { tileSize: 4, matrixDim: 8, kStep: 1 },
      annotations: [
        { label: 'Quantized uint8_t Tiles', detail: 'As[16][16] and Bs[16][16] cut shared-memory bytes by 4x', color: '#22c55e' },
        { label: 'Per-Block Scale Factors', detail: 's_a[ty] (1x16) and s_b (16x16) hoisted outside the inner k loop', color: '#f59e0b' },
        { label: 'Two-Level FP32 Promotion', detail: 'tile_acc accumulates raw tile dot product before rescaling into acc', color: '#a855f7' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>
#include <cstdint>
#include <math.h>

constexpr int TILE = 16;

__device__ __forceinline__ float fp8_e4m3_to_float(uint8_t bits) {
    uint32_t sign = (bits >> 7) & 0x1u;
    uint32_t exp = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;
    // TODO: Decode E4M3FN subnormal (exp == 0) and normal (1 <= exp <= 15) values
    //       and apply the sign bit (note: exp == 15 && mant == 7 is NaN)
    (void)sign;
    (void)exp;
    (void)mant;
    return 0.0f;
}

__global__ void fp8_blockwise_gemm_kernel(const uint8_t* __restrict__ A_fp8,
                                          const uint8_t* __restrict__ B_fp8,
                                          const float* __restrict__ A_scales,
                                          const float* __restrict__ B_scales,
                                          float* __restrict__ C,
                                          int M, int N, int K) {
    // TODO: Declare __shared__ uint8_t As[TILE][TILE], Bs[TILE][TILE]
    //       plus __shared__ float s_a[TILE] and __shared__ float s_b

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    int num_k_tiles = (K + TILE - 1) / TILE;
    int num_n_tiles = (N + TILE - 1) / TILE;

    float acc = 0.0f;

    for (int t = 0; t < num_k_tiles; ++t) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;

        // TODO: Load A_fp8 and B_fp8 tiles (zero byte 0x00 if out-of-bounds)
        // TODO: Load A_scales[row * num_k_tiles + t] on tx == 0 and B_scales[t * num_n_tiles + blockIdx.x] on thread (0,0)

        // TODO: __syncthreads()

        // TODO: Dequantize As[ty][k] and Bs[k][tx] in registers, accumulate tile_acc with fmaf,
        //       then promote acc = fmaf(tile_acc, s_a[ty] * s_b, acc)

        // TODO: __syncthreads() before next K-tile overwrites shared memory
        (void)a_col;
        (void)b_row;
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
    (void)A_fp8;
    (void)B_fp8;
    (void)A_scales;
    (void)B_scales;
    (void)num_n_tiles;
}
`,
    referenceSolution: `#include <cuda_runtime.h>
#include <cstdint>
#include <math.h>

constexpr int TILE = 16;

__device__ __forceinline__ float fp8_e4m3_to_float(uint8_t bits) {
    uint32_t sign = (bits >> 7) & 0x1u;
    uint32_t exp = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;

    float val = 0.0f;
    if (exp == 0u) {
        val = ldexpf(static_cast<float>(mant), -9);
    } else if (exp == 15u && mant == 7u) {
        val = NAN;
    } else {
        val = ldexpf(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

__global__ void fp8_blockwise_gemm_kernel(const uint8_t* __restrict__ A_fp8,
                                          const uint8_t* __restrict__ B_fp8,
                                          const float* __restrict__ A_scales,
                                          const float* __restrict__ B_scales,
                                          float* __restrict__ C,
                                          int M, int N, int K) {
    __shared__ uint8_t As[TILE][TILE];
    __shared__ uint8_t Bs[TILE][TILE];
    __shared__ float s_a[TILE];
    __shared__ float s_b;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    int num_k_tiles = (K + TILE - 1) / TILE;
    int num_n_tiles = (N + TILE - 1) / TILE;

    float acc = 0.0f;

    for (int t = 0; t < num_k_tiles; ++t) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;

        As[ty][tx] = (row < M && a_col < K) ? A_fp8[row * K + a_col] : 0u;
        Bs[ty][tx] = (b_row < K && col < N) ? B_fp8[b_row * N + col] : 0u;

        if (tx == 0) {
            s_a[ty] = (row < M) ? A_scales[row * num_k_tiles + t] : 0.0f;
        }
        if (ty == 0 && tx == 0) {
            s_b = B_scales[t * num_n_tiles + blockIdx.x];
        }

        __syncthreads();

        float tile_acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            float a_val = fp8_e4m3_to_float(As[ty][k]);
            float b_val = fp8_e4m3_to_float(Bs[k][tx]);
            tile_acc = fmaf(a_val, b_val, tile_acc);
        }
        acc = fmaf(tile_acc, s_a[ty] * s_b, acc);

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}
`,
    hints: [
      'In `fp8_e4m3_to_float`, handle subnormals with `ldexpf(static_cast<float>(mant), -9)`, NaN at `(exp == 15u && mant == 7u)`, and normals with `ldexpf(1.0f + mant * 0.125f, int(exp) - 7)`.',
      'Stage raw `uint8_t` bytes in `As[TILE][TILE]` and `Bs[TILE][TILE]` (padding out-of-bounds lanes with `0u`, which decodes exactly to `+0.0f`), and load `s_a[ty]` on `tx == 0` plus `s_b` on `(ty == 0 && tx == 0)`.',
      'Accumulate each 16-element K-tile into a fresh `float tile_acc = 0.0f;`, then fold `acc = fmaf(tile_acc, s_a[ty] * s_b, acc);` between two `__syncthreads()` barriers.',
    ],
    testCases: [
      {
        id: 'fp8-e4m3-decode',
        name: 'FP8 E4M3FN software decode helper',
        description: 'Decodes subnormals (2^-9), normals (bias 7), and NaN sentinel (exp=15, mant=7).',
        requiredPatterns: [
          'ldexpf\\s*\\(\\s*static_cast<float>\\(mant\\)\\s*,\\s*-9\\s*\\)',
          'exp\\s*==\\s*15u\\s*&&\\s*mant\\s*==\\s*7u',
          'static_cast<int>\\(exp\\)\\s*-\\s*7',
        ],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'fp8-smem-tiles-scales',
        name: 'Shared raw byte tiles & block scales',
        description: 'Declares uint8_t shared tiles As/Bs plus FP32 block scales s_a/s_b with two barriers.',
        requiredPatterns: [
          '__shared__\\s+uint8_t\\s+As\\[TILE\\]\\[TILE\\]',
          '__shared__\\s+uint8_t\\s+Bs\\[TILE\\]\\[TILE\\]',
          '__shared__\\s+float\\s+s_a\\[TILE\\]',
          '__syncthreads\\s*\\(\\s*\\)[\\s\\S]*tile_acc[\\s\\S]*__syncthreads\\s*\\(\\s*\\)',
        ],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'fp8-two-level-fma',
        name: 'Register dequantize & two-level FP32 accumulation',
        description: 'Dequantizes As/Bs in registers, accumulates tile_acc with fmaf, and scales once per tile.',
        requiredPatterns: [
          'fp8_e4m3_to_float\\s*\\(\\s*As\\[ty\\]\\[k\\]\\s*\\)',
          'fp8_e4m3_to_float\\s*\\(\\s*Bs\\[k\\]\\[tx\\]\\s*\\)',
          'acc\\s*=\\s*fmaf\\s*\\(\\s*tile_acc\\s*,\\s*s_a\\[ty\\]\\s*\\*\\s*s_b\\s*,\\s*acc\\s*\\)',
        ],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'Compare OCP E4M3FN (max 448, 3 mantissa bits, better for weights/activations) against E5M2 (max 57344, 2 mantissa bits, preferred for gradients with wider dynamic range).',
      hft: 'On Hopper H100/B200 Tensor Cores, `wgmma.mma_async` accumulates FP8 pairs using only ~14-bit internal precision before requiring periodic FP32 promotion—making two-level `tile_acc` rescaling essential for loss stability.',
      math: 'Derive the maximum relative rounding error of E4M3 normal numbers (`2^-4 = 6.25%`) and show why a single `100×` outlier inside a per-tensor scale wastes 7+ bins of dynamic range.',
    },
  },

  // ===========================================================================
  // 5. cuda-causal-flash-attention (Tier 5, frontier)
  // ===========================================================================
  {
    id: 'cuda-causal-flash-attention',
    slug: 'cuda-causal-flash-attention',
    title: 'Causal FlashAttention Forward Kernel in CUDA',
    track: 'cuda',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 50,
    prerequisites: ['cuda-tiled-gemm', 'cuda-fused-softmax'],
    tagline:
      'Tile Q, K, and V in shared memory with early causal tile skipping and online (m, l) softmax rescaling.',
    problemStatement:
      'Implement a CUDA kernel `causal_flash_attention_fwd_kernel` computing scaled causal dot-product attention ' +
      '`O = softmax(mask(scale * Q K^T)) V` for a single head of shape `[seq_len, HEAD_DIM]` (`HEAD_DIM = 32`, `BR = 16`, `BC = 16`) ' +
      'without ever materializing the `[seq_len, seq_len]` attention matrix in HBM. ' +
      'Each block owns `BR = 16` query rows (`blockDim.x = BR`, one thread per query row) and stages `Qs[BR][HEAD_DIM]` once into `__shared__` memory. ' +
      'Loop over KV tiles of width `BC = 16`, break early whenever `kv_tile_start > q_tile_end` (strictly future causal tiles), ' +
      'cooperatively stage `Ks` and `Vs` into `__shared__`, mask future/out-of-bounds keys with `k_idx >= seq_len || k_idx > q_idx` to `-INFINITY`, ' +
      'and update the register-resident online softmax state `(m_i, l_i, o_acc[HEAD_DIM])` with safe `-INFINITY` handling before writing `O[q_idx, d] = o_acc[d] / l_i`.',
    whyItMatters:
      'Standard attention writes an `O(N²)` score matrix to HBM, choking context length at a few thousand tokens. ' +
      'FlashAttention fuses QKᵀ, causal masking, online softmax, and PV into a single tiled SRAM kernel reducing HBM memory from `O(N²)` to `O(N)`—' +
      'and skipping strictly future upper-triangular KV tiles immediately cuts causal FLOPs and KV HBM loads in half.',
    mathFormulas: [
      {
        label: 'Causal Scaled Dot-Product Attention',
        latex: 'S_{i,j} = \\begin{cases} \\tau\\,\\mathbf{q}_i^\\top \\mathbf{k}_j & j \\le i \\\\ -\\infty & j > i \\end{cases}, \\qquad \\mathbf{o}_i = \\sum_{j=0}^{i} \\frac{e^{S_{i,j} - m_i}}{\\ell_i}\\,\\mathbf{v}_j',
        explanation:
          'Upper-triangular masking enforces autoregressive causality so token `i` attends only to positions `0..i`, with `\\tau = 1/\\sqrt{d}`.',
      },
      {
        label: 'Online Softmax Rescaling Recurrence',
        latex: 'm_{\\text{new}} = \\max(m_i, m_{\\text{tile}}), \\quad \\alpha = e^{m_i - m_{\\text{new}}}, \\quad \\ell_{\\text{new}} = \\alpha\\,\\ell_i + \\sum_j e^{S_{i,j} - m_{\\text{new}}}',
        explanation:
          'Multiplying both the running denominator `l_i` and output accumulator `o_acc` by `alpha` corrects every prior KV tile in a single pass.',
      },
      {
        label: 'Causal Tile Skip Speedup',
        latex: '\\text{KV tiles visited} \\approx \\frac{N}{2 B_c} \\;\\Longrightarrow\\; \\sim 2\\times \\text{ fewer FLOPs \\& HBM reads}',
        explanation:
          'When `kv_tile_start > q_tile_start + BR - 1`, every key in that tile and all subsequent tiles is strictly in the future, so the loop breaks immediately.',
      },
    ],
    scene3D: {
      type: 'tiled-matmul-3d',
      title: 'Causal FlashAttention Tiled SRAM Pipeline',
      subtitle: 'Strictly upper-triangular KV tiles are skipped while online (m, l, O) rescales across valid tiles.',
      defaultParams: { tileSize: 4, matrixDim: 8, kStep: 2 },
      annotations: [
        { label: 'Persistent Qs[16][32]', detail: 'Loaded once per block and kept in shared memory across all KV tiles', color: '#22c55e' },
        { label: 'Early Causal Tile Break', detail: 'Skips entire KV tiles where kv_tile_start > q_tile_end (~50% savings)', color: '#ef4444' },
        { label: 'Online (m, l, O) Rescale', detail: 'alpha = expf(m_i - m_new) updates l_i and o_acc[d] in registers', color: '#38bdf8' },
      ],
    },
    language: 'cuda',
    starterCode: `#include <cuda_runtime.h>
#include <math.h>

constexpr int BR = 16;
constexpr int BC = 16;
constexpr int HEAD_DIM = 32;

__global__ void causal_flash_attention_fwd_kernel(const float* __restrict__ Q,
                                                  const float* __restrict__ K,
                                                  const float* __restrict__ V,
                                                  float* __restrict__ O,
                                                  int seq_len,
                                                  float scale) {
    // TODO: Declare __shared__ float Qs[BR][HEAD_DIM], Ks[BC][HEAD_DIM], Vs[BC][HEAD_DIM]

    int ty = threadIdx.x; // 0..BR-1 (one thread per query row in the tile)
    int q_tile_start = blockIdx.x * BR;
    int q_tile_end = q_tile_start + BR - 1;
    int q_idx = q_tile_start + ty;

    // TODO: Load Qs[ty][d] into shared memory (zero-padded if q_idx >= seq_len)

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_acc[HEAD_DIM];
    #pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d) {
        o_acc[d] = 0.0f;
    }

    for (int kv_tile_start = 0; kv_tile_start < seq_len; kv_tile_start += BC) {
        // TODO: Early break when kv_tile_start > q_tile_end (strictly future tile)

        // TODO: Cooperatively load Ks[j][d] and Vs[j][d] into shared memory, then __syncthreads()

        if (q_idx < seq_len) {
            // TODO: Compute causal-masked scores[BC] (mask k_idx >= seq_len || k_idx > q_idx to -INFINITY)
            // TODO: Compute tile max m_tile and guard m_tile > -INFINITY before rescaling
            // TODO: Update m_i, l_i, and o_acc[d] via online softmax rescaling (alpha = expf(m_i - m_new))
        }

        // TODO: __syncthreads() before next KV tile overwrites Ks and Vs
    }

    if (q_idx < seq_len) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (int d = 0; d < HEAD_DIM; ++d) {
            O[q_idx * HEAD_DIM + d] = o_acc[d] * inv_l;
        }
    }
    (void)Q;
    (void)K;
    (void)V;
    (void)scale;
    (void)q_tile_end;
    (void)m_i;
}
`,
    referenceSolution: `#include <cuda_runtime.h>
#include <math.h>

constexpr int BR = 16;
constexpr int BC = 16;
constexpr int HEAD_DIM = 32;

__global__ void causal_flash_attention_fwd_kernel(const float* __restrict__ Q,
                                                  const float* __restrict__ K,
                                                  const float* __restrict__ V,
                                                  float* __restrict__ O,
                                                  int seq_len,
                                                  float scale) {
    __shared__ float Qs[BR][HEAD_DIM];
    __shared__ float Ks[BC][HEAD_DIM];
    __shared__ float Vs[BC][HEAD_DIM];

    int ty = threadIdx.x; // 0..BR-1 (one thread per query row in the tile)
    int q_tile_start = blockIdx.x * BR;
    int q_tile_end = q_tile_start + BR - 1;
    int q_idx = q_tile_start + ty;

    for (int d = 0; d < HEAD_DIM; ++d) {
        Qs[ty][d] = (q_idx < seq_len) ? Q[q_idx * HEAD_DIM + d] : 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_acc[HEAD_DIM];
    #pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d) {
        o_acc[d] = 0.0f;
    }

    for (int kv_tile_start = 0; kv_tile_start < seq_len; kv_tile_start += BC) {
        if (kv_tile_start > q_tile_end) {
            break;
        }

        int k_idx_load = kv_tile_start + ty;
        for (int d = 0; d < HEAD_DIM; ++d) {
            if (k_idx_load < seq_len) {
                Ks[ty][d] = K[k_idx_load * HEAD_DIM + d];
                Vs[ty][d] = V[k_idx_load * HEAD_DIM + d];
            } else {
                Ks[ty][d] = 0.0f;
                Vs[ty][d] = 0.0f;
            }
        }
        __syncthreads();

        if (q_idx < seq_len) {
            float scores[BC];
            float m_tile = -INFINITY;

            for (int j = 0; j < BC; ++j) {
                int k_idx = kv_tile_start + j;
                if (k_idx >= seq_len || k_idx > q_idx) {
                    scores[j] = -INFINITY;
                } else {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < HEAD_DIM; ++d) {
                        dot = fmaf(Qs[ty][d], Ks[j][d], dot);
                    }
                    scores[j] = dot * scale;
                    m_tile = fmaxf(m_tile, scores[j]);
                }
            }

            if (m_tile > -INFINITY) {
                float m_new = fmaxf(m_i, m_tile);
                float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
                float l_new = alpha * l_i;

                #pragma unroll
                for (int d = 0; d < HEAD_DIM; ++d) {
                    o_acc[d] *= alpha;
                }

                for (int j = 0; j < BC; ++j) {
                    if (scores[j] > -INFINITY) {
                        float p = expf(scores[j] - m_new);
                        l_new += p;
                        #pragma unroll
                        for (int d = 0; d < HEAD_DIM; ++d) {
                            o_acc[d] = fmaf(p, Vs[j][d], o_acc[d]);
                        }
                    }
                }

                m_i = m_new;
                l_i = l_new;
            }
        }

        __syncthreads();
    }

    if (q_idx < seq_len) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (int d = 0; d < HEAD_DIM; ++d) {
            O[q_idx * HEAD_DIM + d] = o_acc[d] * inv_l;
        }
    }
}
`,
    hints: [
      'Allocate `__shared__ float Qs[BR][HEAD_DIM]; Ks[BC][HEAD_DIM]; Vs[BC][HEAD_DIM];`. Because `kv_tile_start > q_tile_end` is uniform across the entire block, calling `break;` before `__syncthreads()` cannot deadlock.',
      'For each key slot `j` in `[0, BC)`, mask `k_idx >= seq_len || k_idx > q_idx` to `-INFINITY`, otherwise compute `dot = fmaf(Qs[ty][d], Ks[j][d], dot)` and scale by `scale`.',
      'Guard the rescaling block with `if (m_tile > -INFINITY)` and set `alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);` so `-INFINITY - (-INFINITY)` never produces `NaN`. Keep the trailing `__syncthreads()` outside `if (q_idx < seq_len)`.',
    ],
    testCases: [
      {
        id: 'cfa-smem-tiles-skip',
        name: 'Shared Q/K/V tiles & early causal skip',
        description: 'Stages Qs/Ks/Vs in __shared__ and breaks out of the KV loop on strictly future tiles.',
        requiredPatterns: [
          '__shared__\\s+float\\s+Qs\\[BR\\]\\[HEAD_DIM\\]',
          '__shared__\\s+float\\s+Ks\\[BC\\]\\[HEAD_DIM\\]',
          '__shared__\\s+float\\s+Vs\\[BC\\]\\[HEAD_DIM\\]',
          'if\\s*\\(\\s*kv_tile_start\\s*>\\s*q_tile_end\\s*\\)\\s*\\{\\s*break;\\s*\\}',
        ],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'cfa-causal-mask-dot',
        name: 'Upper-triangular causal mask & QK^T dot product',
        description: 'Masks future and tail keys to -INFINITY and accumulates scaled QK^T scores from shared memory.',
        requiredPatterns: [
          'k_idx\\s*>=\\s*seq_len\\s*\\|\\|\\s*k_idx\\s*>\\s*q_idx',
          'scores\\[j\\]\\s*=\\s*-INFINITY',
          'fmaf\\s*\\(\\s*Qs\\[ty\\]\\[d\\]\\s*,\\s*Ks\\[j\\]\\[d\\]\\s*,\\s*dot\\s*\\)',
        ],
        forbiddenPatterns: ['TODO'],
      },
      {
        id: 'cfa-online-softmax-rescale',
        name: 'Online (m, l, O) rescaling & safe barriers',
        description: 'Rescales l_i and o_acc via alpha = expf(m_i - m_new) and accumulates PV with __syncthreads() around KV reuse.',
        requiredPatterns: [
          'fmaxf\\s*\\(\\s*m_i\\s*,\\s*m_tile\\s*\\)',
          'expf\\s*\\(\\s*m_i\\s*-\\s*m_new\\s*\\)',
          'o_acc\\[d\\]\\s*\\*=\\s*alpha',
          'fmaf\\s*\\(\\s*p\\s*,\\s*Vs\\[j\\]\\[d\\]\\s*,\\s*o_acc\\[d\\]\\s*\\)',
          '__syncthreads\\s*\\(\\s*\\)[\\s\\S]*m_new[\\s\\S]*__syncthreads\\s*\\(\\s*\\)',
        ],
        forbiddenPatterns: ['TODO'],
      },
    ],
    extensions: {
      quant: 'In FP8 KV-cache serving, store `K` and `V` quantized in E4M3 with per-head or per-block scales and dequantize inside the SRAM tile load before computing `QK^T` and `PV` to double effective KV context capacity.',
      hft: 'Causal Transformer blocks over tick/orderbook event streams experience severe SM load imbalance under naive `blockIdx.x = q_tile` scheduling because later Q blocks do more work; FlashAttention-2/3 fix this by reversing or zigzag-pairing Q blocks across SMs.',
      math: 'Show by mathematical induction over KV tiles that dividing `o_acc` by `l_i` after the final tile equals the exact full-sequence causal softmax output, independent of tile size `BC`.',
    },
  },
];
