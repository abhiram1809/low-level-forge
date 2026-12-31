import type { SocraticProblemBlueprint } from './types.ts';

export const EXTRA_GPU_SOCRATIC: Record<string, SocraticProblemBlueprint> = {
  // ===========================================================================
  // 1. cuda-2d-stencil
  // ===========================================================================
  'cuda-2d-stencil': {
    problemId: 'cuda-2d-stencil',
    topicTitle: '2D 5-Point Stencil & Halo Loading in Shared Memory',
    coreMentalModel:
      'A 2D stencil block cooperatively loads its interior plus a 1-cell halo border into `[TILE+2][TILE+2]` shared memory, synchronizes once, and computes all 5-point updates from on-chip memory without redundant global traffic.',
    subskills: [
      {
        id: 'halo-geometry',
        name: 'Halo Apron Geometry & Indexing',
        shortGoal: 'Map global coordinates into offset shared-memory indices `[ty + HALO][tx + HALO]` without off-by-one errors.',
        diagnosticProbe: {
          id: 'c2s-hg-diag',
          kind: 'diagnostic',
          question:
            'For a 16×16 thread block with a 1-cell halo radius (`HALO = 1`), what dimensions must the shared-memory tile have and where does `(threadIdx.y, threadIdx.x)` land inside it?',
          expectedConcepts: ['18', 'tile + 2', 'ty + 1', 'tx + 1', 'halo', 'offset'],
          contradictionProbe:
            'If `(0, 0)` wrote directly to `tile[0][0]`, where would thread `(0, 0)` store its north and west neighbors without underflowing the array index?',
          devilsAdvocateFollowup:
            'Wait—what if you extend the stencil from 5-point (radius 1) to a 9-point cross with radius 2; do you need `TILE + 2` or `TILE + 4` along each dimension?',
          directExplanation:
            'Each axis needs `HALO` cells on both sides, so the tile is `[TILE + 2 * HALO][TILE + 2 * HALO]` (18×18). Shifting thread coordinates by `+HALO` places the interior in `[1..16][1..16]`, leaving rows/cols `0` and `17` cleanly for halo neighbors.',
          retestQuestion:
            'In a 16×16 tile with `HALO = 2`, which shared-memory index range holds the valid interior outputs?',
        },
        drills: [
          {
            id: 'c2s-hg-d1',
            kind: 'predict',
            question:
              'How many total shared-memory cells does a 16×16 tile with `HALO = 1` load versus the naive 5×16×16 global loads without reuse?',
            expectedConcepts: ['324', '1280', '3.95', '4x', 'reuse', 'halo'],
            contradictionProbe:
              'Compute `18 * 18` for the halo tile and compare it against `5 * 256` individual stencil reads—does it actually load the 4 corner cells?',
            devilsAdvocateFollowup:
              'If the 5-point stencil never touches the 4 corner cells of the 18×18 tile, how many floats are actually required (and is skipping corners worth the code complexity)?',
            directExplanation:
              'The full 18×18 tile has 324 floats (320 if skipping the 4 unused corners), compared to 1,280 uncached reads—cutting global load traffic by roughly 4x before L1 cache effects.',
            retestQuestion:
              'As `TILE` shrinks from 16×16 down to 4×4 with `HALO = 1`, what happens to the ratio of halo cells to interior cells?',
          },
          {
            id: 'c2s-hg-d2',
            kind: 'find_flaw',
            question:
              'A developer writes `if (tx == 0) tile[sy][sx - 1] = ...` and forgets the `ty == TILE - 1` branch—which output pixels in the block silently read garbage?',
            expectedConcepts: ['bottom row', 'south', 'uninitialized', 'ty == tile - 1', 'neighbor'],
            contradictionProbe:
              'When `ty = TILE - 1`, which shared-memory row does `tile[sy + 1][sx]` read from?',
            devilsAdvocateFollowup:
              'Why might a unit test using constant zero matrices still pass even with the bottom halo missing?',
            directExplanation:
              'Omitting `ty == TILE - 1` leaves row `tile[TILE + 1][1..TILE]` uninitialized, so every thread in the bottom row of the block reads stale shared-memory garbage as its south neighbor `tile[sy + 1][sx]`.',
            retestQuestion:
              'Does a 5-point stencil ever read `tile[0][0]`, or can the 4 corners safely remain uninitialized?',
          },
        ],
      },
      {
        id: 'boundary-padding',
        name: 'Global Boundary & Partial-Block Safety',
        shortGoal: 'Handle image borders and non-multiple grid sizes cleanly with zero-padded or clamped loads.',
        diagnosticProbe: {
          id: 'c2s-bp-diag',
          kind: 'diagnostic',
          question:
            'Why should `tile[sy][sx]` be populated via `load_zero_padded` for every thread in a partial tail block instead of guarding the interior load with `if (gx < width && gy < height)`?',
          expectedConcepts: ['partial block', 'zero', 'halo', 'east', 'south', 'uninitialized', 'boundary'],
          contradictionProbe:
            'Suppose `width = 18` so block 1 owns columns `16..31`: when thread `tx = 1` (`gx = 17`) reads its east neighbor `tile[sy][sx + 1]`, which thread was supposed to write `0.0f` there?',
          devilsAdvocateFollowup:
            'Wait—if you did wrap the interior load in `if (gx < width && gy < height)`, what extra condition would your halo loader need at `gx == width - 1`?',
          directExplanation:
            'In a partial block, a thread on the image edge (`gx == width - 1`) has an interior neighbor slot (`tx + 1`) belonging to an out-of-bounds thread. Letting every thread run `load_zero_padded` initializes those right/bottom neighbor cells to `0.0f` cleanly without extra edge branches.',
          retestQuestion:
            'If you switched from zero-padding (Dirichlet) to clamping (Neumann) boundaries, what should `load_safe(in, -1, 5)` return?',
        },
        drills: [
          {
            id: 'c2s-bp-d1',
            kind: 'explain_why',
            question:
              'Why is a separate `if (gx < width && gy < height)` guard still mandatory before writing `out[gy * width + gx]`?',
            expectedConcepts: ['out of bounds', 'write', 'segfault', 'illegal memory', 'corrupt'],
            contradictionProbe:
              'Even though `load_zero_padded` protects global reads, what happens if thread `(gx = 31, gy = 0)` writes to `out` when `width = 18`?',
            devilsAdvocateFollowup:
              'If you put `if (gx >= width || gy >= height) return;` at the very top of the kernel, what fatal synchronization bug can occur?',
            directExplanation:
              'Out-of-bounds threads must still participate in loading zero-padded cells and hitting `__syncthreads()`, but they must NOT write outside `out`. Placing the bounds guard only around the final global store prevents illegal writes while avoiding barrier deadlocks.',
            retestQuestion:
              'Compare `out` memory safety when early-returning before `__syncthreads()` on Hopper vs Volta architectures?',
          },
          {
            id: 'c2s-bp-d2',
            kind: 'apply',
            question:
              'How does your halo loading strategy differ for a 16×16 block computing a 2D convolution with radius 3 (`HALO = 3`)?',
            expectedConcepts: ['loop', 'multiple', 'tx < halo', 'corner', 'strided', 'load'],
            contradictionProbe:
              'If `HALO = 3`, how many halo rows sit above the interior tile—can a single `if (ty == 0)` load all three of them?',
            devilsAdvocateFollowup:
              'For a 22×22 shared tile with 256 threads (16×16), why is a cooperative flat 1D loop over all 484 elements often simpler and more coalesced than 8 edge `if` branches?',
            directExplanation:
              'With `HALO > 1`, single-thread edge checks miss deeper apron layers. Either loop/check `tx < HALO` (and corners for non-separable filters) or remap `tid = ty * TILE + tx` to cooperatively load the entire `(TILE + 2 * HALO)^2` rectangle with minimal warp divergence.',
            retestQuestion:
              'For a 22×22 halo tile loaded by 256 threads, how many loop iterations per thread are needed?',
          },
        ],
      },
      {
        id: 'sync-hazards',
        name: 'Synchronization & Shared-Memory Hazards',
        shortGoal: 'Prevent read-after-write races across warps in 2D thread blocks.',
        diagnosticProbe: {
          id: 'c2s-sh-diag',
          kind: 'diagnostic',
          question:
            'Why can warp 0 read wrong values from `tile[sy + 1][sx]` if you omit `__syncthreads()` between halo loading and stencil computation?',
          expectedConcepts: ['race', 'warp', 'asynchronous', 'raw', 'read after write', 'syncthreads'],
          contradictionProbe:
            'In a 16×16 block (256 threads = 8 warps), which warp owns row `ty = 1` vs row `ty = 2`?',
          devilsAdvocateFollowup:
            'If a block only had 32 threads (1 warp), could you omit `__syncthreads()`—and what would you still need on modern GPUs with independent thread scheduling?',
          directExplanation:
            'A 16×16 block spans 8 independent warps scheduled asynchronously. Without `__syncthreads()`, one warp can finish loading its row and read a neighbor row written by another warp that has not executed its global load yet—a classic RAW race condition.',
          retestQuestion:
            'What happens if you accidentally put `__syncthreads()` inside `if (gx < width && gy < height)` on a partial tail block?',
        },
        drills: [
          {
            id: 'c2s-sh-d1',
            kind: 'find_flaw',
            question:
              'Why does placing `__syncthreads()` inside `if (tx == 0)` deadlock the kernel immediately?',
            expectedConcepts: ['deadlock', 'hang', 'divergent', 'uniform', 'all threads', 'barrier'],
            contradictionProbe:
              'What contract does `__syncthreads()` enforce regarding how many threads in the block must reach the barrier?',
            devilsAdvocateFollowup:
              'Even if threads `tx > 0` finish the kernel early, will the hardware barrier automatically release thread `tx == 0`?',
            directExplanation:
              '`__syncthreads()` requires ALL threads in the block to reach the same barrier. Putting it inside a divergent branch where only `tx == 0` executes causes permanent deadlock (or undefined behavior).',
            retestQuestion:
              'What specific CUDA sanitizer tool detects divergent barriers and shared-memory data races?',
          },
          {
            id: 'c2s-sh-d2',
            kind: 'explain_why',
            question:
              'In a 2D stencil that executes 100 iterative time steps by calling `stencil_2d_kernel` in a host loop, why can we NOT update `in` in-place inside a single kernel?',
            expectedConcepts: ['race', 'cross-block', 'double buffer', 'ping-pong', 'global', 'hazard'],
            contradictionProbe:
              'Can `__syncthreads()` synchronize reads and writes between block `(0, 0)` and block `(1, 0)` along their shared boundary?',
            devilsAdvocateFollowup:
              'If you launch `out = stencil(in)` then swap pointers `std::swap(in, out)` each step, why is that called ping-pong double buffering?',
            directExplanation:
              'CUDA blocks execute in arbitrary order with no implicit global barrier (`__syncthreads()` is block-local only). Writing back to `in` lets fast blocks overwrite halo values before neighboring blocks read the old time step; double buffering (`in`/`out` ping-pong) guarantees deterministic snapshots.',
            retestQuestion:
              'What trade-off does temporal blocking (loading a `HALO = k` apron to compute `k` steps inside shared memory) make against redundant computation?',
          },
        ],
      },
      {
        id: 'stencil-bandwidth',
        name: 'Coalescing & Arithmetic Intensity',
        shortGoal: 'Evaluate global coalescing, shared-memory bank behavior, and roofline limits for 2D stencils.',
        diagnosticProbe: {
          id: 'c2s-sb-diag',
          kind: 'diagnostic',
          question:
            'In `in[gy * width + gx]`, why is mapping `threadIdx.x` to columns (`gx`) essential instead of mapping `threadIdx.x` to rows (`gy`)?',
          expectedConcepts: ['coalesc', 'stride', 'contiguous', '128', 'sector', 'cache line'],
          contradictionProbe:
            'When `threadIdx.x` increments by 1 within a row-major matrix of width 4096, compare the address stride of `gx` vs `gy`?',
          devilsAdvocateFollowup:
            'If a block is 16×16, how many threads in a single warp span one row versus two consecutive rows?',
          directExplanation:
            'Row-major matrices are contiguous along columns, so mapping `threadIdx.x` to `gx` keeps consecutive lanes on adjacent 4-byte floats (coalesced 32B/64B sectors). Swapping axes forces stride-`width` accesses across separate cache lines and destroys memory throughput.',
          retestQuestion:
            'For a 16×16 block, each 32-thread warp covers two half-rows of 16 floats (64 bytes each)—why does that still coalesce cleanly into two 64B requests?',
        },
        drills: [
          {
            id: 'c2s-sb-d1',
            kind: 'predict',
            question:
              'What is the arithmetic intensity (FLOP/byte) of a single-step 2D 5-point stencil assuming perfect halo reuse (1 read + 1 write per float)?',
            expectedConcepts: ['9', '8', '1.125', 'memory-bound', 'flop', 'byte'],
            contradictionProbe:
              'Count the multiplies and adds in `c_center * x + c_neighbor * (n + s + e + w)` and divide by 8 bytes (1 fp32 read + 1 fp32 write)?',
            devilsAdvocateFollowup:
              'If a GPU ridge point is ~30 FLOP/byte, does optimizing the floating-point order speed up the stencil significantly?',
            directExplanation:
              'The 5-point formula performs ~6–9 FLOPs (e.g. 4 adds + 2 muls = 6 FLOPs, or 5 muls + 4 adds = 9 FLOPs) per 8 bytes transferred, giving ~0.75–1.125 FLOP/byte—firmly memory-bandwidth-bound.',
            retestQuestion:
              'How does switching from FP32 to FP64 affect the arithmetic intensity and memory throughput ceiling of the stencil?',
          },
          {
            id: 'c2s-sb-d2',
            kind: 'explain_why',
            question:
              'When threads read `tile[sy][sx - 1]` and `tile[sy][sx + 1]` in the 18×18 shared tile, do consecutive threads in the same row hit shared-memory bank conflicts?',
            expectedConcepts: ['no conflict', 'stride 1', 'distinct banks', '32', 'bijection'],
            contradictionProbe:
              'Compute `(addr + 1) mod 32` as `sx` steps through `1, 2, ..., 16`—do any two threads collide on the same bank?',
            devilsAdvocateFollowup:
              'What about the two half-rows inside a 32-thread warp spanning row `sy` and row `sy + 1` with row stride 18?',
            directExplanation:
              'Within each row, consecutive `sx` values hit consecutive banks (stride 1, conflict-free). Between row `sy` and `sy + 1`, the stride is 18 floats, shifting the second half-row to banks `18..33 (mod 32)`, which slightly overlaps banks `0..1`—mostly conflict-free (at most 2-way on 2 lanes) and negligible.',
            retestQuestion:
              'Which single row-stride value guarantees zero overlap across two 16-wide half-rows inside one 32-thread warp?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'c2s-final-1',
        kind: 'final_integrative',
        question:
          'You profile a 5-point stencil on a 4096×4096 grid with a 16×16 block and compare it against a naive version that relies purely on the L1/L2 cache—when can the shared-memory halo version lose or only break even?',
        expectedConcepts: ['l1', 'cache', 'occupancy', 'syncthreads', 'halo overhead', 'bandwidth'],
        contradictionProbe:
          'On modern Ampere/Hopper GPUs, if a 16×16 warp already hits 4 of its 5 neighbors in the unified L1 cache, what extra cost does the shared-memory kernel still pay?',
        devilsAdvocateFollowup:
          'Does your answer change for a larger radius (`HALO = 4`) or a 3D stencil where L1 cache capacity thrashes faster?',
        directExplanation:
          'For a tiny 5-point radius on modern GPUs with large L1 caches, hardware caching already captures most row/column reuse, while shared-memory staging pays extra index math, divergent edge halo loads, and `__syncthreads()` overhead. Shared-memory halos win decisively for larger radii, 3D stencils, and multi-step temporal blocking.',
        retestQuestion:
          'How does 2.5D streaming (register-sliding along the Z axis inside a 2D XY shared tile) improve a 3D 7-point stencil?',
      },
      {
        id: 'c2s-final-2',
        kind: 'final_integrative',
        question:
          'Why is a 1-element mismatch on the seam between two adjacent thread blocks almost always traced to either the halo load index or a missing `__syncthreads()`, while interior pixels look exact?',
        expectedConcepts: ['boundary', 'seam', 'halo', 'off-by-one', 'block edge', 'syncthreads'],
        contradictionProbe:
          'Which threads in a 16×16 block read from `tile[0][*]`, `tile[17][*]`, `tile[*][0]`, or `tile[*][17]`?',
        devilsAdvocateFollowup:
          'If every interior pixel `tx, ty in [1..14]` matches the CPU reference to 1e-6 while pixels at `tx == 15` differ, which exact `if` branch do you inspect first?',
        directExplanation:
          'Interior threads only read interior slots populated by their own block, whereas border threads (`tx == 0/15` or `ty == 0/15`) read halo slots loaded across block seams. A bug in the edge `if` predicate, coordinate offset, or missing barrier shows up immediately as a regular grid-shaped error seam.',
        retestQuestion:
          'What simple synthetic input image (e.g., unit impulse at `(x, y) = (16, 5)`) exposes a broken left/right halo load in one glance?',
      },
    ],
  },

  // ===========================================================================
  // 2. cuda-prefix-scan
  // ===========================================================================
  'cuda-prefix-scan': {
    problemId: 'cuda-prefix-scan',
    topicTitle: 'Blelloch Work-Efficient Exclusive Prefix Sum (Scan)',
    coreMentalModel:
      'Blelloch scan turns an O(N) total-work exclusive prefix sum into two O(log N)-depth binary tree sweeps over shared memory: an up-sweep reduction to compute partial subtree sums, clearing the root to the identity 0, and a down-sweep propagation of exclusive prefixes.',
    subskills: [
      {
        id: 'work-depth',
        name: 'Work Efficiency vs. Parallel Depth',
        shortGoal: 'Contrast Blelloch O(N) work against naive Hillis-Steele O(N log N) work and derive exact counts.',
        diagnosticProbe: {
          id: 'cps-wd-diag',
          kind: 'diagnostic',
          question:
            'Why is the Hillis-Steele scan not work-efficient compared to Blelloch scan for large arrays?',
          expectedConcepts: ['o(n log n)', 'o(n)', 'work', 'redundant', 'additions', '2(n-1)'],
          contradictionProbe:
            'For `N = 1024`, roughly how many total additions does Hillis-Steele execute (`N * log2(N)`) versus Blelloch (`~2N`)?',
          devilsAdvocateFollowup:
            'If Hillis-Steele takes only `log2(N)` parallel steps while Blelloch takes `2 * log2(N)` steps, why can Hillis-Steele still win inside a single 32-thread warp?',
          directExplanation:
            'Hillis-Steele performs `O(N log N)` total additions (about `N log2 N`), doing log N times more work than a sequential loop. Blelloch performs `2(N - 1)` operations (`O(N)` work) in `2 log2 N` depth. Inside a single warp of 32 threads, Hillis-Steele with `__shfl_up_sync` avoids shared memory and still finishes in 5 register instructions.',
          retestQuestion:
            'For `N = 8`, count the exact number of additions executed during Blelloch up-sweep and swap-adds during down-sweep?',
        },
        drills: [
          {
            id: 'cps-wd-d1',
            kind: 'apply',
            question:
              'When processing `SECTION = 512` elements with `BLOCK_SIZE = 256` threads, why does each thread load 2 elements?',
            expectedConcepts: ['leaves', 'binary tree', 'n/2', 'internal nodes', 'utilization', '2 elements'],
            contradictionProbe:
              'On the very first step of the up-sweep (`d = SECTION >> 1`), how many active tree pairs exist?',
            devilsAdvocateFollowup:
              'If you instead launched 512 threads for 512 elements, what percentage of threads would be idle on the very first step and every step after?',
            directExplanation:
              'A balanced binary tree over `N = 512` leaves has `256` pairs at level 1. Launching `N / 2` threads keeps 100% of threads busy on the widest tree level and doubles elements processed per block.',
            retestQuestion:
              'How does thread utilization evolve as `d` halves from 256 -> 128 -> 64 -> 1 during the up-sweep?',
          },
          {
            id: 'cps-wd-d2',
            kind: 'predict',
            question:
              'What happens to the output of `blelloch_scan_kernel` if you want an INCLUSIVE prefix sum instead of an exclusive one?',
            expectedConcepts: ['add input', 'shift', 'temp + in', 'inclusive', 'last element'],
            contradictionProbe:
              'How do `inclusive[i]` and `exclusive[i]` relate mathematically for every index `i`?',
            devilsAdvocateFollowup:
              'If you compute `out[i] = temp[i] + in[i]` before returning, do you lose anything about the total sum at `i = n - 1`?',
            directExplanation:
              'Every inclusive scan element equals the exclusive prefix sum plus the element itself: `inclusive[i] = exclusive[i] + in[i]`. Adding the original input registers during the write-back avoids re-running the tree.',
            retestQuestion:
              'If `in = [3, 1, 7, 0]`, write out both the exclusive scan and the inclusive scan arrays?',
          },
        ],
      },
      {
        id: 'tree-sweeps',
        name: 'Up-Sweep & Down-Sweep Index Math',
        shortGoal: 'Trace `ai`, `bi`, and `offset` through both binary tree passes.',
        diagnosticProbe: {
          id: 'cps-ts-diag',
          kind: 'diagnostic',
          question:
            'Trace `blelloch_scan_kernel` on the 4-element input `[2, 5, 1, 4]`: what is in `temp` after up-sweep, after clearing the root, and after down-sweep?',
          expectedConcepts: ['[2, 7, 1, 12]', '[2, 7, 1, 0]', '[0, 2, 7, 8]', 'swap', 'root'],
          contradictionProbe:
            'At step 1 (`d = 2, offset = 1`), which indices receive `temp[0] + temp[1]` and `temp[2] + temp[3]`?',
          devilsAdvocateFollowup:
            'When `d = 1` in the down-sweep (`offset = 2`), why must you save `float t = temp[ai]` before overwriting `temp[ai] = temp[bi]`?',
          directExplanation:
            'Up-sweep produces `[2, 7, 1, 12]`. Clearing root `temp[3] = 0` yields `[2, 7, 1, 0]`. Down-sweep step 1 swaps/adds `(1,3)` to `[2, 0, 1, 7]`; step 2 swaps/adds `(0,1)` and `(2,3)` to `[0, 2, 7, 8]`—the exact exclusive scan.',
          retestQuestion:
            'At the end of the up-sweep loop, what is the value of `offset` relative to `SECTION`?',
        },
        drills: [
          {
            id: 'cps-ts-d1',
            kind: 'find_flaw',
            question:
              'What breaks if you move `offset >>= 1` to the END of the down-sweep loop instead of the START of the loop?',
            expectedConcepts: ['out of bounds', 'ai', 'bi', 'offset', 'section', 'twice'],
            contradictionProbe:
              'Immediately after the up-sweep exits, `offset` equals `SECTION` (512). What value does `bi = offset * (2 * tid + 2) - 1` evaluate to for `tid = 0`?',
            devilsAdvocateFollowup:
              'Why didn’t the up-sweep shift `offset` at the top of its loop too?',
            directExplanation:
              'After up-sweep, `offset` was doubled one extra time to equal `SECTION`. Shifting at the top of down-sweep restores `offset = SECTION / 2` so `bi = SECTION - 1` hits the root cleanly; shifting at the end indexes `2 * SECTION - 1` out of bounds.',
            retestQuestion:
              'Write the exact `(ai, bi)` values for `d = 1` and `tid = 0` when `SECTION = 8` on the first iteration of down-sweep?',
          },
          {
            id: 'cps-ts-d2',
            kind: 'find_flaw',
            question:
              'What happens if you forget `if (tid == 0) temp[SECTION - 1] = 0.0f;` before the down-sweep?',
            expectedConcepts: ['total sum', 'shifted', 'wrong', 'exclusive', 'identity', '0'],
            contradictionProbe:
              'If the root holds the grand total `S` instead of `0`, what constant offset gets added to every single output element?',
            devilsAdvocateFollowup:
              'Wait—if you forgot to clear the root with `+`, could you recover the right answer by subtracting the root at the end; does that trick work for `max` scan?',
            directExplanation:
              'Leaving the total sum `S` at the root propagates `S` into every left child, adding `+S` to every output element instead of starting at identity `0`. Setting `temp[SECTION - 1] = 0.0f` seeds the true exclusive identity (and generalizes to any monoid without requiring inverses).',
            retestQuestion:
              'If you change addition to multiplication (exclusive prefix product), what value must thread 0 write to `temp[SECTION - 1]`?',
          },
        ],
      },
      {
        id: 'scan-bank-conflicts',
        name: 'Shared-Memory Bank Conflicts & Sync',
        shortGoal: 'Identify power-of-two bank conflicts in tree strides and place barriers properly.',
        diagnosticProbe: {
          id: 'cps-bc-diag',
          kind: 'diagnostic',
          question:
            'Why does standard Blelloch indexing suffer severe shared-memory bank conflicts as `offset` grows to 2, 4, 8, 16, and 32?',
          expectedConcepts: ['bank conflict', 'power of two', 'stride', 'gcd', '32', 'padding'],
          contradictionProbe:
            'When `offset = 16`, compute `ai = 16 * (2 * tid + 1) - 1` modulo 32 for `tid = 0, 1, 2, 3`?',
          devilsAdvocateFollowup:
            'What simple index macro `CONFLICT_FREE_OFFSET(n)` eliminates those bank conflicts with less than 4% extra shared memory?',
          directExplanation:
            'Because `ai` and `bi` multiply `tid` by `2 * offset` (a power of two), threads collide modulo 32—reaching 32-way conflicts once `offset >= 16`. Adding a dummy slot every 32 elements via `n + (n >> 5)` shifts strides to be coprime with 32.',
          retestQuestion:
            'How many extra dummy floats does `n + (n >> 5)` require for a `SECTION = 512` array?',
        },
        drills: [
          {
            id: 'cps-bc-d1',
            kind: 'explain_why',
            question:
              'Why is `__syncthreads()` inside both loops safe even though only `if (tid < d)` participates in the arithmetic?',
            expectedConcepts: ['outside', 'all threads', 'barrier', 'convergent', 'no deadlock'],
            contradictionProbe:
              'Notice `__syncthreads()` sits BEFORE `if (tid < d)`—which threads execute the barrier?',
            devilsAdvocateFollowup:
              'If `temp[SECTION - 1] = 0.0f` happens on `tid == 0`, why is there no race before the first down-sweep read?',
            directExplanation:
              'The loop bounds (`d`, `SECTION`) are uniform across the block, and `__syncthreads()` is placed outside `if (tid < d)`. Every thread reaches every barrier unconditionally, and the first down-sweep `__syncthreads()` guarantees the root reset is visible to all threads.',
            retestQuestion:
              'Why must there be a final `__syncthreads()` after the down-sweep loop finishes before writing `out[i0]` and `out[i1]`?',
          },
          {
            id: 'cps-bc-d2',
            kind: 'explain_why',
            question:
              'Why is loading 0.0f for out-of-bounds tail elements (`i0 >= n`) essential for Blelloch correctness?',
            expectedConcepts: ['identity', 'garbage', 'padding', 'non-power', '0', 'sum'],
            contradictionProbe:
              'If `temp` contains uninitialized memory at `i >= n`, does the up-sweep leave those positions untouched?',
            devilsAdvocateFollowup:
              'Does padding with `0.0f` change any valid output element `out[0..n-1]`?',
            directExplanation:
              'Because the tree operates over the full power-of-two `SECTION`, trailing slots participate in up-sweep/down-sweep additions. Padding them with the monoid identity `0.0f` ensures valid outputs `0..n-1` are unaffected.',
            retestQuestion:
              'If you run a Blelloch minimum-scan over a non-power-of-two array, what sentinel value must pad `i >= n`?',
          },
        ],
      },
      {
        id: 'multi-block-scan',
        name: 'Scaling Beyond One Thread Block',
        shortGoal: 'Compose block-local scans into an arbitrary-length global prefix sum.',
        diagnosticProbe: {
          id: 'cps-mb-diag',
          kind: 'diagnostic',
          question:
            'If an array has 1,000,000 elements (far exceeding `SECTION = 512`), how do you extend this single-block Blelloch kernel into a full global exclusive scan?',
          expectedConcepts: ['block sums', 'hierarchical', 'recursive', 'add back', '3 phase', 'scan'],
          contradictionProbe:
            'Before clearing `temp[SECTION - 1] = 0.0f`, what single scalar summarizes everything block `b` needs to pass to block `b + 1`?',
          devilsAdvocateFollowup:
            'What modern single-pass algorithm (used by CUB `DeviceScan`) avoids writing and re-reading the entire array three times?',
          directExplanation:
            'Classic multi-block scan runs 3 phases: (1) save each block’s total `temp[SECTION - 1]` into `block_sums[blockIdx.x]` before zeroing the root; (2) exclusively scan `block_sums`; (3) add `scanned_block_sums[blockIdx.x]` uniformly to every element in block `b`. Modern CUB uses decoupled look-back to finish in one global pass.',
          retestQuestion:
            'How many elements are in `block_sums` for `N = 1,000,000` and `SECTION = 512`—and can one block scan it directly?',
        },
        drills: [
          {
            id: 'cps-mb-d1',
            kind: 'apply',
            question:
              'How do you use an exclusive prefix sum to implement GPU stream compaction (keeping only elements where `flag[i] == 1`)?',
            expectedConcepts: ['scatter', 'flag', 'offset', 'output index', 'compact', 'predicate'],
            contradictionProbe:
              'Suppose `flag = [1, 0, 1, 1, 0]`—what is the exclusive scan of `flag`, and where does each kept element write?',
            devilsAdvocateFollowup:
              'How do you determine the exact total count of compacted output elements without scanning again?',
            directExplanation:
              'Scan the binary `flag` array exclusively to get `pos = [0, 1, 1, 2, 3]`. Every thread with `flag[i] == 1` scatters `in[i]` to `out[pos[i]]` collision-free in parallel, and the total count is `pos[n-1] + flag[n-1]`.',
            retestQuestion:
              'Why does inclusive scan minus 1 work too—or why is exclusive scan cleaner for zero-based output indices?',
          },
          {
            id: 'cps-mb-d2',
            kind: 'explain_why',
            question:
              'Why does floating-point addition fail strict associativity in parallel prefix scans compared to integer addition?',
            expectedConcepts: ['rounding', 'associative', 'order', 'floating-point', 'precision', 'tree'],
            contradictionProbe:
              'Compute `(1e8f + 1.0f) + 1.0f` vs `1e8f + (1.0f + 1.0f)` in IEEE 754 FP32?',
            devilsAdvocateFollowup:
              'Actually, is tree-sum summation usually MORE or LESS accurate than sequential left-to-right summation for uniform positive numbers?',
            directExplanation:
              'Floating-point addition is non-associative due to rounding/absorption when magnitudes differ sharply. Tree-structured Blelloch sums actually reduce worst-case rounding error from O(N ε) to O(log N ε) on uniform magnitudes, though outputs differ slightly in the last ULPs from a serial loop.',
            retestQuestion:
              'If you need bit-for-bit reproducible scans on FP32 financial ledgers, what integer representation eliminates tree-order drift?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'cps-final-1',
        kind: 'final_integrative',
        question:
          'You are replacing a serial CSR row-offset builder over 10 million rows with Blelloch scan: trace the end-to-end memory passes, synchronization points, and how you verify both work efficiency and tail-block accuracy?',
        expectedConcepts: ['block sums', 'pad', '0', 'syncthreads', 'exclusive', 'o(n)', 'scatter'],
        contradictionProbe:
          'If the row counts are stored in `uint32_t`, can you safely use `float temp[]` for the prefix scan once cumulative offsets exceed 16,777,216 (`2^24`)?',
        devilsAdvocateFollowup:
          'How would switching from `blockDim.x = 256` to warp-level scan + inter-warp Blelloch change the number of `__syncthreads()` calls?',
        directExplanation:
          'Save each block total before clearing the root, scan `block_sums` recursively, and add scanned offsets back (using integer `uint64_t` / `uint32_t`—never FP32, which loses precision past 2^24). Verify tail blocks padded with `0` match sequential sums exactly, and combine warp shuffles to eliminate the bottom 5 levels of shared-memory barriers.',
        retestQuestion:
          'Why does `float` silently drop `+1` increments once a prefix sum crosses `2^24 = 16,777,216`?',
      },
      {
        id: 'cps-final-2',
        kind: 'final_integrative',
        question:
          'Compare a pure shared-memory Blelloch scan against a hybrid warp-shuffle (`__shfl_up_sync`) + block-level Blelloch scan in terms of `__syncthreads()` barriers, shared memory usage, and bank conflicts?',
        expectedConcepts: ['shfl_up_sync', 'barrier', 'syncthreads', 'shared memory', 'bank conflict', 'warp'],
        contradictionProbe:
          'If each 32-thread warp scans its own chunk in registers first, how many values per block need to enter shared memory for the inter-warp scan?',
        devilsAdvocateFollowup:
          'Does the inter-warp scan over 8 warp totals (256 threads) even need a Blelloch tree or is a 3-step warp-0 shuffle faster?',
        directExplanation:
          'Hybrid scan reduces each 32-lane chunk inside registers with zero bank conflicts and zero `__syncthreads()`, writes just `num_warps` totals (e.g., 8 values for 256 threads) into shared memory, scans those with one warp-0 shuffle, and broadcasts offsets back—cutting barriers from `2 * log2(N)` down to just 2.',
        retestQuestion:
          'How do you convert an inclusive warp scan from `__shfl_up_sync` into an exclusive warp scan in one subtraction?',
      },
    ],
  },

  // ===========================================================================
  // 3. cuda-histogram-atomics
  // ===========================================================================
  'cuda-histogram-atomics': {
    problemId: 'cuda-histogram-atomics',
    topicTitle: 'Privatized Shared-Memory Histogram & Atomic Contention Reduction',
    coreMentalModel:
      'Direct global atomics serialize under hot bins; privatizing bins into per-block `__shared__` memory absorbs high-frequency updates on-chip and emits at most one global atomic per bin per block.',
    subskills: [
      {
        id: 'atomic-contention',
        name: 'Global Atomic Serialization',
        shortGoal: 'Explain why skewed bin distributions collapse direct global atomic throughput.',
        diagnosticProbe: {
          id: 'cha-ac-diag',
          kind: 'diagnostic',
          question:
            'Why does directly calling `atomicAdd(&global_hist[bin], 1)` perform drastically worse when all inputs equal `42` compared to uniformly random bytes in `0..255`?',
          expectedConcepts: ['contention', 'serial', 'cache line', 'l2', 'hotspot', 'conflict'],
          contradictionProbe:
            'When 10,000 threads simultaneously execute read-modify-write on the exact same 4-byte address `global_hist[42]`, how many can complete per clock cycle?',
          devilsAdvocateFollowup:
            'Even when the data IS uniform over 256 bins (1 KB total), how many 32-byte L2 cache sectors do all 256 counters share?',
          directExplanation:
            'Hardware atomics guarantee correctness by serializing conflicting read-modify-writes to the same memory address. When every element hits bin 42, all SMs queue behind one L2 cache line, collapsing throughput to sequential latency. Uniform 256-bin distributions still contend across only 8 cache lines.',
          retestQuestion:
            'Why does increasing GPU SM count actually make a single-hot-bin global atomic kernel slightly slower instead of faster?',
        },
        drills: [
          {
            id: 'cha-ac-d1',
            kind: 'predict',
            question:
              'For `N = 100,000,000` bytes and a launch grid of 512 blocks, what is the worst-case reduction in GLOBAL `atomicAdd` operations from privatization?',
            expectedConcepts: ['512', '256', '131072', '760', '1000x', 'global'],
            contradictionProbe:
              'Each block flushes at most `NUM_BINS = 256` bins to global memory—multiply `512 * 256` and compare to 100 million?',
            devilsAdvocateFollowup:
              'If the grid launches 100,000 tiny blocks instead of 512 persistent grid-stride blocks, what happens to that speedup?',
            directExplanation:
              'At most `512 * 256 = 131,072` global atomics are emitted instead of `100,000,000`—a ~760x drop in global atomic traffic. Launching too many small blocks destroys that amortization.',
            retestQuestion:
              'What happens when you also replicate `local_hist` into `R` copies per block when an entire warp hammers bin 42 inside shared memory?',
          },
          {
            id: 'cha-ac-d2',
            kind: 'explain_why',
            question:
              'Why is the grid-stride loop essential for amortizing `local_hist` zero-initialization and global flush overhead?',
            expectedConcepts: ['amortize', 'reuse', 'grid size', 'persistent', 'overhead', 'flush'],
            contradictionProbe:
              'If each thread processed only 1 byte and exited, how many shared-memory writes and global atomics would 256 threads execute per 256 bytes of input?',
            devilsAdvocateFollowup:
              'What rule of thumb picks `gridDim.x` relative to the GPU SM count (e.g., `4 * numSMs` or `8 * numSMs`)?',
            directExplanation:
              'A grid-stride loop keeps a modest number of resident blocks (e.g., 2–8× SM count) processing millions of bytes each, paying the 256-bin zero-init and flush cost once per block instead of once per 256 input elements.',
            retestQuestion:
              'If `n = 1,000` elements total, is launching 512 blocks faster or slower than launching 4 blocks?',
          },
        ],
      },
      {
        id: 'smem-init-sync',
        name: 'Private Bin Initialization & Two-Barrier Protocol',
        shortGoal: 'Initialize `local_hist` safely for arbitrary `blockDim.x` and place both `__syncthreads()` barriers.',
        diagnosticProbe: {
          id: 'cha-is-diag',
          kind: 'diagnostic',
          question:
            'Why does the privatized histogram kernel require TWO distinct `__syncthreads()` barriers instead of one?',
          expectedConcepts: ['before', 'after', 'zero', 'race', 'flush', 'two'],
          contradictionProbe:
            'Trace what fails if you remove the FIRST barrier after `local_hist[i] = 0u`, and separately what fails if you remove the SECOND barrier before flushing to `global_hist`?',
          devilsAdvocateFollowup:
            'Could a single warp executing faster than another zero out bin 5 AFTER warp 1 already incremented bin 5?',
          directExplanation:
            'Barrier 1 ensures every bin is zeroed before any thread begins incrementing (`atomicAdd`) into `local_hist`. Barrier 2 ensures every thread finishes accumulating all input elements before any thread flushes final counts to `global_hist`.',
          retestQuestion:
            'Suppose `blockDim.x = 128` and `NUM_BINS = 256`—why would `local_hist[threadIdx.x] = 0u;` leave half the histogram filled with garbage?',
        },
        drills: [
          {
            id: 'cha-is-d1',
            kind: 'find_flaw',
            question:
              'What bug occurs if you forget `cudaMemset(global_hist, 0, NUM_BINS * sizeof(unsigned int))` on the host before launching?',
            expectedConcepts: ['uninitialized', 'accumulate', 'stale', 'previous', 'garbage', 'zero'],
            contradictionProbe:
              'Does `atomicAdd(&global_hist[i], count)` overwrite `global_hist[i]` or add onto its previous value?',
            devilsAdvocateFollowup:
              'Why can’t block 0 simply zero `global_hist` at the start of the kernel itself?',
            directExplanation:
              '`atomicAdd` always adds onto existing memory contents. Without host-side zeroing (e.g. `cudaMemsetAsync`), stale counts from prior runs corrupt the histogram; thread blocks cannot safely zero `global_hist` internally because other blocks may start executing concurrently.',
            retestQuestion:
              'When `count == 0u`, why does skipping `atomicAdd(&global_hist[i], count)` matter for both speed and correctness?',
          },
          {
            id: 'cha-is-d2',
            kind: 'apply',
            question:
              'How do you adapt this kernel if `NUM_BINS = 65536` (256 KB of `uint32_t` counters), which exceeds per-block shared memory?',
            expectedConcepts: ['exceed', 'shared memory', 'multi-pass', 'range', 'l2', 'overflow'],
            contradictionProbe:
              'Check how much shared memory 65,536 `unsigned int` values require compared to a typical 48–164 KB SMEM budget?',
            devilsAdvocateFollowup:
              'Between (a) running multiple passes over slices of `[lo, hi)` bins in SMEM, and (b) replicating histograms in L2 global memory per SM, which wins when `N` is huge?',
            directExplanation:
              'When `NUM_BINS * 4` exceeds SMEM capacity, either tile the bin space across multiple passes (ignoring values outside `[lo, hi)` per pass) or allocate per-SM/per-block privatized histograms in L2 cache and reduce them in a second tiny kernel.',
            retestQuestion:
              'For 16-bit audio samples (`65,536` bins), what is the exact SMEM byte size of one `unsigned int` histogram?',
          },
        ],
      },
      {
        id: 'bin-guards',
        name: 'Bin Range Guards & Integer Overflow',
        shortGoal: 'Guard out-of-range values and reason about `unsigned int` counter limits.',
        diagnosticProbe: {
          id: 'cha-bg-diag',
          kind: 'diagnostic',
          question:
            'If input values are `unsigned char`, why is `if (bin >= 0 && bin < NUM_BINS)` still good defensive practice when adapting the kernel to `int* data`?',
          expectedConcepts: ['bounds', 'corrupt', 'shared memory', 'out of bounds', 'signed', 'negative'],
          contradictionProbe:
            'What happens inside shared memory if an `int` input element equals `-5` or `300` without that guard?',
          devilsAdvocateFollowup:
            'If `data` is guaranteed `unsigned char` (`0..255`) and `NUM_BINS == 256`, does NVCC optimize away the redundant branch automatically?',
          directExplanation:
            'For `unsigned char`, compilers prove `0 <= bin < 256` and drop the check with zero runtime cost. When reused with arbitrary `int` values, the guard prevents out-of-bounds shared-memory `atomicAdd` writes that silently corrupt adjacent shared arrays or trigger illegal address faults.',
          retestQuestion:
            'What happens if a histogram counts 5 billion identical elements into an `unsigned int` (32-bit) bin?',
        },
        drills: [
          {
            id: 'cha-bg-d1',
            kind: 'predict',
            question:
              'Why is `unsigned int` preferred over signed `int` for histogram bin counters?',
            expectedConcepts: ['unsigned', 'wrap', 'double', 'range', '4 billion', 'negative'],
            contradictionProbe:
              'Compare the maximum count representable in 32-bit signed `int` (`2^31 - 1`) vs `unsigned int` (`2^32 - 1`)?',
            devilsAdvocateFollowup:
              'Can `unsigned int` still wrap around on multi-billion-element datasets—and does CUDA support 64-bit `atomicAdd` on `unsigned long long`?',
            directExplanation:
              'Counts are non-negative, so `unsigned int` doubles the safe range to ~4.29 billion per bin without extra bytes. For datasets exceeding 4 billion identical hits, switch counters to `unsigned long long` (supported natively in CUDA `atomicAdd`).',
            retestQuestion:
              'If a dataset has 10 billion elements and uses `uint32_t` private bins with a `uint64_t` global bin, when could the private bin still overflow?',
          },
          {
            id: 'cha-bg-d2',
            kind: 'explain_why',
            question:
              'In `int bin = static_cast<int>(data[idx]);`, what happens to memory coalescing if 32 threads load consecutive 1-byte `unsigned char` values vs 4-byte `float` values?',
            expectedConcepts: ['32 bytes', 'sector', 'coalesc', 'vector', 'uchar4', 'byte'],
            contradictionProbe:
              '32 threads reading 1 byte each cover 32 contiguous bytes—does that match a GPU 32-byte L2 memory sector?',
            devilsAdvocateFollowup:
              'Even though 1-byte loads coalesce into one 32B sector, why do production CUDA histograms load `uchar4` or `uint32_t` (4 bytes per thread) instead?',
            directExplanation:
              '32 consecutive `unsigned char` loads match a single 32B sector, so they coalesce cleanly. However, issuing 1-byte loads multiplies instruction count by 4x; loading `uint32_t` (4 bytes) or `uint4` (16 bytes) per thread and bit-shifting bytes out hits full HBM bandwidth with far fewer load instructions.',
            retestQuestion:
              'How many `atomicAdd` instructions does a thread issue per `uint32_t` packed word holding 4 bytes?',
          },
        ],
      },
      {
        id: 'warp-aggregation',
        name: 'Advanced Contention Mitigation',
        shortGoal: 'Reason about SMEM atomics, warp aggregation, and multi-copy privatization.',
        diagnosticProbe: {
          id: 'cha-wa-diag',
          kind: 'diagnostic',
          question:
            'If every byte in a 32-thread warp hits bin `0`, how can warp-level aggregation reduce even SHARED-memory `atomicAdd` calls from 32 down to 1?',
          expectedConcepts: ['match_any_sync', 'ballot', 'popc', 'leader', 'warp', 'single atomic'],
          contradictionProbe:
            'Within a single warp, if all 32 lanes know they share the same `bin`, how many lanes actually need to execute `atomicAdd`?',
          devilsAdvocateFollowup:
            'Does warp aggregation help or hurt when all 32 lanes in a warp hold 32 completely different bins?',
          directExplanation:
            'Using `__match_any_sync(mask, bin)` (Volta+), lanes targeting the same bin form a peer mask; the leader counts them with `__popc(peers)` and issues a single `atomicAdd(&local_hist[bin], count)`. It eliminates intra-warp SMEM conflicts on skewed data, though it adds slight ballot overhead on purely uniform random data.',
          retestQuestion:
            'How does `lane == (__ffs(peers) - 1)` guarantee exactly one leader thread executes the atomic per distinct bin?',
        },
        drills: [
          {
            id: 'cha-wa-d1',
            kind: 'explain_why',
            question:
              'Why is a privatized shared-memory histogram NOT a bank-conflict problem in the same sense as a matrix transpose?',
            expectedConcepts: ['smem atomic', 'hardware', 'same address', 'random', 'serialization'],
            contradictionProbe:
              'What is the difference between two threads accessing different addresses in the same bank versus the exact same address?',
            devilsAdvocateFollowup:
              'Does padding `local_hist` with `+1` between bins help when two threads both access bin 42?',
            directExplanation:
              'Shared-memory hardware resolves same-bank different-address collisions via bank serialization, and same-address atomics via read-modify-write pipelines. Padding does not separate accesses to identical bin 42; only replication (`R` copies of `local_hist`) or warp aggregation reduces true hot-bin contention.',
            retestQuestion:
              'If you keep `R = 4` copies of `local_hist` inside a block indexed by `warp_id & 3`, how must the flush step change?',
          },
          {
            id: 'cha-wa-d2',
            kind: 'predict',
            question:
              'For a quantized INT8 activation tensor where 60% of values are zero (post-ReLU sparsity), what happens to a naive global histogram vs a privatized SMEM histogram with warp aggregation?',
            expectedConcepts: ['relu', 'zero', 'hotspot', 'skewed', 'warp', 'speedup'],
            contradictionProbe:
              'Which single bin receives 60% of every warp’s traffic in a post-ReLU activation tensor?',
            devilsAdvocateFollowup:
              'In that exact post-ReLU scenario, can you fast-path `if (bin == 0)` with `__ballot_sync`?',
            directExplanation:
              'Post-ReLU activations pile ~60% of all values onto bin 0, turning a naive global histogram into a catastrophic bottleneck. Privatized SMEM plus warp aggregation (or a `__ballot_sync` fast path for zero) collapses ~19 updates per warp into 1 atomic.',
            retestQuestion:
              'Write the one-line `__popc(__ballot_sync(0xffffffff, bin == 0))` expression to count zeros across a full warp?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'cha-final-1',
        kind: 'final_integrative',
        question:
          'You profile a privatized histogram on real market tick data and see great speedup on uniform spreads, but a 4x slowdown when volatility collapses and every tick hits the same bucket—diagnose the bottleneck and prescribe two fixes?',
        expectedConcepts: ['hotspot', 'smem atomic', 'warp aggregation', 'match_any_sync', 'replication', 'ballot'],
        contradictionProbe:
          'Once global atomics are already privatized to 1 per block, where is the remaining serialization happening during a single-bucket spike?',
        devilsAdvocateFollowup:
          'Between replicating `local_hist` R times per block vs using `__match_any_sync` warp aggregation, which one avoids extra shared memory pressure and flush work?',
        directExplanation:
          'All threads inside each block are now contending on one shared-memory address (`local_hist[hot_bin]`). Fix it with (1) intra-warp aggregation (`__match_any_sync` + `__popc` + single leader `atomicAdd`), and/or (2) multi-copy privatization (e.g. `local_hist[R][NUM_BINS]` indexed by `warp_id % R` and summed during flush) plus vectorized `uint4` loads.',
        retestQuestion:
          'Why must `uint32_t` run-length/RLE or warp aggregation check the active-lane mask on the tail iteration of a loop?',
      },
      {
        id: 'cha-final-2',
        kind: 'final_integrative',
        question:
          'Design a single-pass fused CUDA pipeline that computes both the 256-bin histogram of an image and checks whether `cudaMemset` can be avoided by allocating a per-block output matrix `[gridDim.x][NUM_BINS]`—what is the memory-vs-atomic trade-off?',
        expectedConcepts: ['per-block', 'reduce', 'no atomics', 'memory', 'deterministic', 'second kernel'],
        contradictionProbe:
          'With `gridDim.x = 256` blocks and `256` bins of `uint32_t`, how large is the `[256][256]` partial histogram matrix?',
        devilsAdvocateFollowup:
          'Does eliminating the global `atomicAdd` in favor of a 256 KB buffer + reduction kernel make the result faster when `N` is small or huge?',
        directExplanation:
          'Writing `local_hist` directly to `partial_hist[blockIdx.x][i]` eliminates ALL global atomics and needs no `cudaMemset` on `partial_hist` (each block overwrites its row). For 256 blocks × 256 bins it uses just 256 KB, followed by a tiny deterministic reduction kernel. Global atomics win for small `N` (single launch); partial-matrix reduction wins for huge `N` and extreme contention.',
        retestQuestion:
          'Why does overwriting `partial_hist[blockIdx.x][i] = local_hist[i]` still require `local_hist` to be zeroed inside every block?',
      },
    ],
  },

  // ===========================================================================
  // 4. cuda-rmsnorm-kernel
  // ===========================================================================
  'cuda-rmsnorm-kernel': {
    problemId: 'cuda-rmsnorm-kernel',
    topicTitle: 'Fused Vectorized float4 RMSNorm Kernel',
    coreMentalModel:
      'One thread block owns a row, issues 128-bit `float4` loads to saturate HBM with 4x fewer instructions, collapses sum-of-squares via warp shuffles + tiny shared memory, broadcasts `rsqrtf(mean_sq + eps)`, and writes the affine output in one fused kernel.',
    subskills: [
      {
        id: 'vectorized-float4',
        name: '128-bit float4 Vectorization & Alignment',
        shortGoal: 'Verify pointer alignment, cut instruction pressure 4x, and handle scalar tail elements safely.',
        diagnosticProbe: {
          id: 'crn-v4-diag',
          kind: 'diagnostic',
          question:
            'Why does casting `const float*` to `const float4*` boost RMSNorm throughput even though the total number of bytes read from HBM is identical?',
          expectedConcepts: ['instruction', '128-bit', '16 byte', 'pressure', 'issue', 'coalesc', 'ld.global.v4'],
          contradictionProbe:
            'Compare the number of global load instructions issued by a warp loading 128 floats as scalar `float` versus `float4`?',
          devilsAdvocateFollowup:
            'What happens at hardware execution time if a sliced row pointer `row_x = x + row * cols` is NOT 16-byte aligned (for example, `cols = 1002`)?',
          directExplanation:
            'A `float4` load compiles to `ld.global.v4.f32` (16 bytes/thread), cutting load/store instruction issue and address-arithmetic overhead by 4x while issuing full 128B sectors cleanly. However, `float4` REQUIRES 16-byte alignment—an unaligned row base throws a misaligned address error.',
          retestQuestion:
            'When `cols` is not a multiple of 4 (say `cols = 4098`), is row 1 (`x + 4098`) 16-byte aligned even if `x` itself is 256-byte aligned?',
        },
        drills: [
          {
            id: 'crn-v4-d1',
            kind: 'find_flaw',
            question:
              'A developer computes `int vec_cols = cols / 4;` and drops the scalar tail loop when testing on Llama-7B (`cols = 4096`)—why does that silently corrupt outputs for `cols = 4098`?',
            expectedConcepts: ['tail', 'drop', 'truncate', 'remainder', 'norm', '4098'],
            contradictionProbe:
              'For `cols = 4098`, how many elements are covered by `vec_cols * 4`, and what happens to the last 2 elements?',
            devilsAdvocateFollowup:
              'Even ignoring the unnormalized last 2 output elements, is `sum_sq` exact for the first 4096 elements?',
            directExplanation:
              'Integer division truncates the trailing `cols % 4` elements: they are omitted from `sum_sq` (making `inv_rms` wrong for the entire row) and never written to `row_y`. A scalar tail loop `(vec_cols << 2) + threadIdx.x .. cols` fixes the remainder (when row pointers are aligned).',
            retestQuestion:
              'How should a production launcher guard `reinterpret_cast<const float4*>(row_x)` at runtime before dispatching the vectorized kernel?',
          },
          {
            id: 'crn-v4-d2',
            kind: 'predict',
            question:
              'If `cols = 4096` and `blockDim.x = 256`, how many `float4` loads per thread happen during the sum-of-squares pass?',
            expectedConcepts: ['4', '1024', '256', 'float4', 'iteration'],
            contradictionProbe:
              'Divide `vec_cols = 4096 / 4 = 1024` by `blockDim.x = 256`?',
            devilsAdvocateFollowup:
              'Why is reading `x` from L1/L2 cache during the second pass (normalization) virtually free for `cols = 4096` (16 KB per row)?',
            directExplanation:
              '`4096 / 4 = 1024` `float4` vectors divided across `256` threads equals exactly `4` iterations per thread. Because 16 KB fits comfortably inside the SM L1 cache (or even registers!), the second pass avoids refetching from HBM.',
            retestQuestion:
              'At what hidden dimension `cols` does a single FP32 row stop fitting inside a 128 KB L1 cache per SM?',
          },
        ],
      },
      {
        id: 'block-reduction',
        name: 'Two-Level Warp + Shared-Memory Reduction',
        shortGoal: 'Collapse per-thread partial sum-of-squares into one scalar per block accurately.',
        diagnosticProbe: {
          id: 'crn-br-diag',
          kind: 'diagnostic',
          question:
            'Walk through how `rmsnorm_float4_kernel` reduces `sum_sq` across 256 threads (8 warps) using only 32 floats of shared memory?',
          expectedConcepts: ['shfl_down_sync', 'lane 0', 'warp_sums', 'syncthreads', 'warp 0', 'broadcast'],
          contradictionProbe:
            'After each warp finishes `warp_reduce_sum(sum_sq)`, which lane holds that warp’s total sum?',
          devilsAdvocateFollowup:
            'Why must warp 0 initialize out-of-range lanes (`lane >= num_warps`) to `0.0f` before running the second `warp_reduce_sum`?',
          directExplanation:
            'Each warp sums internally via `__shfl_down_sync`, lane 0 writes its warp total to `warp_sums[warp_id]`, `__syncthreads()` synchronizes, then warp 0 loads `warp_sums[lane]` (zero-padded past `num_warps`), shuffles again, computes `s_inv_rms`, and broadcasts via a second `__syncthreads()`.',
          retestQuestion:
            'What happens if `blockDim.x = 1024` (32 warps)—does `warp_sums[32]` still fit without overflowing?',
        },
        drills: [
          {
            id: 'crn-br-d1',
            kind: 'find_flaw',
            question:
              'What happens if you omit `float wsum = (lane < num_warps) ? warp_sums[lane] : 0.0f;` and just write `warp_sums[lane]`?',
            expectedConcepts: ['garbage', 'uninitialized', 'nan', 'corruption', 'num_warps', '32'],
            contradictionProbe:
              'When `blockDim.x = 256` (`num_warps = 8`), which indices of `warp_sums[32]` were actually written?',
            devilsAdvocateFollowup:
              'Why is passing `0xffffffff` to `__shfl_down_sync` still valid on warp 0 even though only 8 warps exist in the block?',
            directExplanation:
              'Indices `8..31` of `warp_sums` remain uninitialized garbage (potentially NaN or huge floats), corrupting the entire row norm. Zero-padding lanes `lane >= num_warps` keeps all 32 lanes of warp 0 active and safe for the full-mask shuffle.',
            retestQuestion:
              'Why does `s_inv_rms = rsqrtf(...)` require a second `__syncthreads()` before threads read `float inv_rms = s_inv_rms;`?',
          },
          {
            id: 'crn-br-d2',
            kind: 'explain_why',
            question:
              'Why is casting `row` to `size_t` in `static_cast<size_t>(row) * cols` important for large LLM token batches?',
            expectedConcepts: ['overflow', 'int', 'size_t', '2 billion', '64-bit', 'batch'],
            contradictionProbe:
              'Compute `batch_tokens * hidden_dim` for `524,288` tokens and `cols = 4096`—does that fit in a signed 32-bit `int`?',
            devilsAdvocateFollowup:
              'If `row * cols` overflows into a negative number, does `row_x` crash immediately or silently read garbage earlier in VRAM?',
            directExplanation:
              'Multiplying `row * cols` in 32-bit signed `int` overflows past `2^31 - 1` (easily exceeded by large sequence×batch activations), wrapping negative and corrupting pointer arithmetic. Promoting `row` to `size_t` forces 64-bit offset math.',
            retestQuestion:
              'Does `size_t(row * cols)` fix the overflow, or must the cast happen before the multiply?',
          },
        ],
      },
      {
        id: 'numerical-rsqrt',
        name: 'Numerical Stability & Fast Reciprocal Sqrt',
        shortGoal: 'Maintain FP32 accumulation precision and explain `eps` and `rsqrtf` accuracy.',
        diagnosticProbe: {
          id: 'crn-nr-diag',
          kind: 'diagnostic',
          question:
            'Why do production LLM RMSNorm kernels accumulate `sum_sq` in FP32 even when activations `x` and outputs `y` are BF16 or FP16?',
          expectedConcepts: ['fp16', 'overflow', '65504', 'precision', 'underflow', 'fp32', 'accumulate'],
          contradictionProbe:
            'What happens in FP16 if an activation value equals `300.0` and you square it (`300^2 = 90,000`)?',
          devilsAdvocateFollowup:
            'Does BF16 avoid the `90,000` overflow—and why do kernels still accumulate `sum_sq` in FP32 for BF16?',
          directExplanation:
            'FP16 maxes out at `65,504`, so squaring even moderate activations (`> 256`) overflows straight to `+inf`, producing `NaN` normalized outputs. BF16 avoids overflow, yet its 7-bit mantissa loses significant precision summing 4096 terms; FP32 accumulation avoids both hazards.',
          retestQuestion:
            'Why do we multiply by `rsqrtf(mean_sq + eps)` once instead of dividing each element by `sqrtf(mean_sq + eps)`?',
        },
        drills: [
          {
            id: 'crn-nr-d1',
            kind: 'explain_why',
            question:
              'What role does `eps` (typically `1e-5` or `1e-6`) play inside `rsqrtf(wsum / cols + eps)`?',
            expectedConcepts: ['zero', 'division by zero', 'inf', 'nan', 'gradient', 'stability'],
            contradictionProbe:
              'What does `rsqrtf(0.0f)` return when an entire input row happens to be all zeros?',
            devilsAdvocateFollowup:
              'If `eps` is chosen too large (say `eps = 1.0`), how does that distort RMSNorm’s scale invariance property?',
            directExplanation:
              '`eps` guarantees the denominator stays strictly positive when a row is zero or near-zero, preventing `rsqrtf(0) = inf` and exploding backward gradients (`0 * inf = NaN`). Keeping it tiny (`1e-5`/`1e-6`) preserves approximate scale invariance for normal activations.',
            retestQuestion:
              'Why is `eps` added inside the square root (`sqrt(mean_sq + eps)`) rather than outside (`sqrt(mean_sq) + eps`) in Llama RMSNorm?',
          },
          {
            id: 'crn-nr-d2',
            kind: 'predict',
            question:
              'If `x` is scaled by a constant `c = 10` (with `eps ≈ 0`), what happens to the output of RMSNorm compared to LayerNorm?',
            expectedConcepts: ['scale invariant', 'unchanged', 'same', 'shift', 'mean'],
            contradictionProbe:
              'Substitute `c * x` into `(c * x) / sqrt(mean((c * x)^2))` and cancel `c`—now try shifting `x -> x + c` instead?',
            devilsAdvocateFollowup:
              'Since RMSNorm is NOT shift-invariant (`x + c` changes the output), why do LLMs like Llama still converge just as well as LayerNorm?',
            directExplanation:
              'RMSNorm is strictly scale-invariant (for `c > 0`, `c` cancels out completely), just like LayerNorm. Unlike LayerNorm, it drops mean-centering (`x - μ`), saving one reduction statistic while preserving gradient stability in practice.',
            retestQuestion:
              'What happens to `rmsnorm(x)` if you negate the entire input vector (`-x`)?',
          },
        ],
      },
      {
        id: 'fusion-vs-eager',
        name: 'Kernel Fusion & Register Caching',
        shortGoal: 'Quantify bandwidth savings from fusion and register-cached rows.',
        diagnosticProbe: {
          id: 'crn-fe-diag',
          kind: 'diagnostic',
          question:
            'How many HBM round-trips does unfused PyTorch `(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)) * w` perform compared to a fused CUDA kernel?',
          expectedConcepts: ['intermediate', 'hbm', 'launch', 'read', 'write', 'single'],
          contradictionProbe:
            'Count the distinct tensor allocations produced by `pow(2)`, `mean`, `+ eps`, `rsqrt`, `x * ...`, and `* w`?',
          devilsAdvocateFollowup:
            'Wait—if `cols = 4096` fits in registers/L1 cache, what extra optimization removes even the SECOND pass over `row_x` global memory?',
          directExplanation:
            'Eager PyTorch launches 5–6 separate kernels, writing and re-reading full `[B, D]` intermediate buffers (`x^2`, `normed_x`, etc.) from HBM. Our fused kernel performs 1 effective read of `x` (second pass hits L1) + 1 read of `weight` + 1 write of `y`, cutting traffic by 3–5x.',
          retestQuestion:
            'If `cols = 4096` and `blockDim.x = 256`, how many registers per thread would caching all 4 `float4` values of `x` require?',
        },
        drills: [
          {
            id: 'crn-fe-d1',
            kind: 'apply',
            question:
              'Why is broadcasting `weight` from L2/read-only cache so cheap across all `rows` blocks in `rmsnorm_float4_kernel`?',
            expectedConcepts: ['shared', 'read-only', 'l2', 'cache', 'broadcast', 'restrict'],
            contradictionProbe:
              'How many bytes is `weight` for `cols = 4096` FP32 floats compared to a typical GPU L2 cache (40–80 MB)?',
            devilsAdvocateFollowup:
              'If you load `weight` inside a residual-add + RMSNorm fused kernel (`x += residual; y = rmsnorm(x) * w`), what extra bandwidth do you save?',
            directExplanation:
              'A 4096-float `weight` vector is only 16 KB, so every thread block hits it straight in L1/L2 cache (routed via `__ldg` thanks to `const __restrict__`). Fusing the preceding residual add eliminates an entire extra `[B, D]` HBM write and read.',
            retestQuestion:
              'Why do LLM engines commonly return BOTH the updated `x + residual` AND `rmsnorm(x + residual) * w` from one fused kernel?',
          },
          {
            id: 'crn-fe-d2',
            kind: 'explain_why',
            question:
              'In the RMSNorm backward pass, why must the forward pass optionally save `inv_rms[row]` instead of only saving `y`?',
            expectedConcepts: ['backward', 'gradient', 'recompute', 'inv_rms', 'save', '1 float'],
            contradictionProbe:
              'Look at `dL/dx = inv_rms * (g - x_hat * mean(g * x_hat))` where `g = dL/dy * weight`—which scalar factor multiplies the whole expression?',
            devilsAdvocateFollowup:
              'Since saving `inv_rms` costs only 1 float per row (4 bytes per 16 KB row!), is it worth ever recomputing `inv_rms` during backward?',
            directExplanation:
              'The gradient requires `inv_rms` per row to scale the orthogonalized gradient. Storing 1 FP32 scalar per row is practically free (~0.02% memory overhead) and skips a redundant reduction during backprop.',
            retestQuestion:
              'Check whether `dL/dx` of RMSNorm is always orthogonal to `x` (i.e., `dot(dL/dx, x) == 0` when `eps == 0`)?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'crn-final-1',
        kind: 'final_integrative',
        question:
          'You deploy `rmsnorm_float4_kernel` inside a serving engine and it crashes with `cudaErrorMisalignedAddress` ONLY when a user sends a tensor sliced at `[:, 1:]`—explain the exact root cause and design a fast, bug-free fix?',
        expectedConcepts: ['align', '16', 'uintptr_t', 'reinterpret_cast', 'fallback', 'scalar'],
        contradictionProbe:
          'If a base pointer is 256-byte aligned and you slice off 1 FP32 float (4 bytes), what is `addr % 16`?',
        devilsAdvocateFollowup:
          'Why could you also hit a misalignment error even when `x` itself IS 16-byte aligned if `cols = 1001`?',
        directExplanation:
          '`float4` instructions require 16-byte alignment (`addr % 16 == 0`). Slicing at `[:, 1:]` offsets the pointer by 4 bytes, and an odd/non-multiple-of-4 `cols` misaligns every subsequent row (`row * cols * 4 % 16 != 0`). Check pointer AND stride alignment at launch (`((uintptr_t)x | (uintptr_t)weight | (uintptr_t)y) % 16 == 0 && cols % 4 == 0`), dispatching a scalar fallback kernel otherwise.',
        retestQuestion:
          'Why must the runtime check include `weight` and `y` pointers in addition to `x`?',
      },
      {
        id: 'crn-final-2',
        kind: 'final_integrative',
        question:
          'For batch size `B = 1` (single-token LLM decode) with `cols = 4096` and 108 SMs, why is launching 1 block per row (`gridDim.x = 1`) massively under-utilizing the GPU—and what trade-off decides whether you split or just stay fused?',
        expectedConcepts: ['occupancy', 'sm', 'underutilized', 'latency', '107', 'small'],
        contradictionProbe:
          'When `gridDim.x = 1`, how many of the GPU’s 108 SMs execute useful work?',
        devilsAdvocateFollowup:
          'Since a single 16 KB row reads from HBM in ~5 nanoseconds anyway, would a multi-block split-reduction with a global barrier actually beat 1 block?',
        directExplanation:
          'With `B = 1`, 107 of 108 SMs sit completely idle. However, 16 KB takes only nanoseconds even on 1 SM—far less than the microsecond overhead of launching a second reduction kernel or synchronizing blocks globally. So keeping `B = 1` inside 1 block (or fusing RMSNorm directly into the preceding residual/QKV consumer) wins on latency.',
        retestQuestion:
          'What about `B = 1` with `cols = 4096` using `blockDim.x = 1024` vs `256`—which minimizes cross-warp sync latency inside that single SM?',
      },
    ],
  },

  // ===========================================================================
  // 5. cuda-quantized-gemv
  // ===========================================================================
  'cuda-quantized-gemv': {
    problemId: 'cuda-quantized-gemv',
    topicTitle: 'INT4 Weight-Only Dequantizing GEMV Kernel (LLM Decode)',
    coreMentalModel:
      'LLM token decode is strictly HBM-bandwidth-bound; packing two INT4 weights per byte cuts memory traffic ~4x while single-cycle bitwise unpacking and FMA dequantization execute for free inside warp-per-row dot products.',
    subskills: [
      {
        id: 'int4-unpacking',
        name: 'Bitwise INT4 Packing & Dequantization',
        shortGoal: 'Unpack low and high 4-bit nibbles cleanly and apply per-group `(q - z) * s`.',
        diagnosticProbe: {
          id: 'cqg-iu-diag',
          kind: 'diagnostic',
          question:
            'Given a packed byte `uint8_t b = 0xB3` storing two unsigned 4-bit weights (`[0..15]`), what are `q0` and `q1` and what formula reconstructs their FP32 values with scale `s` and zero-point `z`?',
          expectedConcepts: ['3', '11', '0x0f', '>> 4', '(q - z) * s', 'nibble'],
          contradictionProbe:
            'Compute `0xB3 & 0x0F` and `(0xB3 >> 4) & 0x0F` in decimal?',
          devilsAdvocateFollowup:
            'If `b` were declared `int8_t` (signed) instead of `uint8_t`, what subtle sign-extension bug could happen if you forget `& 0x0F` on `b >> 4`?',
          directExplanation:
            'The low nibble `q0 = b & 0x0F` is `3`, and the high nibble `q1 = (b >> 4) & 0x0F` is `11`. Asymmetric dequantization reconstructs `w = (float(q) - z) * s`. Masking with `& 0x0F` prevents sign-bit extension if a signed byte is ever passed.',
          retestQuestion:
            'What happens to the number of representable integer levels if you switch from unsigned `[0..15]` to symmetric signed `[-8..7]`?',
        },
        drills: [
          {
            id: 'cqg-iu-d1',
            kind: 'apply',
            question:
              'How can you algebraically factor the inner loop `acc += (q - z) * s * x` to eliminate the per-weight subtraction and scale multiply?',
            expectedConcepts: ['factor', 'sum(q * x)', 'sum(x)', 'per-group', 'fma', 'scale'],
            contradictionProbe:
              'Within one group of `G` weights sharing constant `s` and `z`, pull `s` and `z` outside the sum `sum_{k in g} (q_k - z) * s * x_k`?',
            devilsAdvocateFollowup:
              'Does factoring out `s` and `z` save HBM bandwidth or ALU instructions—and which one actually bottlenecks GEMV decode?',
            directExplanation:
              'Factoring gives `s * sum(q * x) - (s * z) * sum(x)` per group, reducing inner-loop math to pure FMAs (`q * x` and `sum_x += x`). While GEMV is mostly HBM-bound, saving ALU ops matters once you move to batched small-M decode or quantized FP16/BF16 Tensor Cores.',
            retestQuestion:
              'Where can `sum(x)` for each group be computed once and reused across all `M` output rows?',
          },
          {
            id: 'cqg-iu-d2',
            kind: 'find_flaw',
            question:
              'If `group_size = 128` and someone indexes `scales[row * num_groups + kb / group_size]` instead of `(kb * 2) / group_size`, what bug occurs?',
            expectedConcepts: ['half', 'kb * 2', 'two weights', 'wrong group', 'mismatch', 'packed'],
            contradictionProbe:
              'When `kb = 64` (the 64th packed byte), which logical weight indices `k` does that byte store?',
            devilsAdvocateFollowup:
              'What happens to the second half of every weight row—why does it read wrong scales across the entire matrix?',
            directExplanation:
              'Each packed byte holds 2 weights (`k0 = 2 * kb` and `k0 + 1`). Dividing `kb` directly by `group_size` advances the group index half as fast as intended, applying the wrong scale and zero-point to almost every group.',
            retestQuestion:
              'How does `group_size = 3` (odd group size) break the assumption that `k0` and `k0 + 1` share the same group?',
          },
        ],
      },
      {
        id: 'decode-roofline',
        name: 'LLM Decode Roofline & Bandwidth',
        shortGoal: 'Prove single-token GEMV is HBM-bound and compute effective bits-per-weight with metadata.',
        diagnosticProbe: {
          id: 'cqg-dr-diag',
          kind: 'diagnostic',
          question:
            'Calculate the effective bits-per-weight of INT4 quantization with FP16 `scale` and FP16 `zero` metadata stored once per group of `G = 128` weights?',
          expectedConcepts: ['4.25', '32', '128', '0.25', 'metadata', 'bits'],
          contradictionProbe:
            'Each group pays 16 bits (scale) + 16 bits (zero) = 32 bits amortized across 128 weights—what is `32 / 128`?',
          devilsAdvocateFollowup:
            'Now shrink `G` down to `8` for higher accuracy—what happens to your effective bits-per-weight and decode speedup?',
          directExplanation:
            '`4 + (16 + 16) / 128 = 4.25` bits/weight (~3.76x smaller than FP16). Shrinking `G` to `8` doubles storage to `8.0` bits/weight, losing half the HBM speedup.',
          retestQuestion:
            'What is the effective bits-per-weight if `scales` and `zeros` are stored as FP32 instead of FP16 with `G = 64`?',
        },
        drills: [
          {
            id: 'cqg-dr-d1',
            kind: 'predict',
            question:
              'Why is the arithmetic intensity of FP16 GEMV (`y = Wx`, batch = 1) roughly `1 FLOP/byte` regardless of how huge `M` and `K` are?',
            expectedConcepts: ['1 flop', '2 bytes', '1', 'no reuse', 'memory-bound', 'matrix-vector'],
            contradictionProbe:
              'For each weight `w_{m,k}` read once (2 bytes), how many FLOPs (1 multiply + 1 add) are executed with it?',
            devilsAdvocateFollowup:
              'At what batch size `B` (processing `B` tokens in parallel with the same weight matrix) does INT4 arithmetic intensity start catching up to the GPU compute ridge point?',
            directExplanation:
              'Each FP16 weight (2B) is used exactly once for 2 FLOPs (1 FMA), giving `~1.0 FLOP/byte`—roughly 50–150x below modern GPU Tensor Core ridge points. INT4 compresses bytes 4x to push intensity to `~4 FLOP/byte`, making decode nearly 4x faster.',
            retestQuestion:
              'If a GPU delivers 3 TB/s HBM bandwidth, how long does reading a 70B-parameter LLM take per generated token in FP16 vs INT4 (at 4.25 bpw)?',
          },
          {
            id: 'cqg-dr-d2',
            kind: 'explain_why',
            question:
              'Why do we assign an entire 32-thread warp to each row `row` in GEMV rather than assigning 1 thread per row?',
            expectedConcepts: ['coalesc', 'stride', 'parallel', 'k', 'reduction', 'bandwidth'],
            contradictionProbe:
              'If thread 0 reads `W[0, 0]` and thread 1 reads `W[1, 0]` in a row-major matrix, what stride separates consecutive threads in memory?',
            devilsAdvocateFollowup:
              'When `M = 4096` and `K = 4096`, compare total coalesced transaction efficiency of 1 warp per row vs 1 thread per row?',
            directExplanation:
              'With 1 thread per row on a row-major matrix, adjacent lanes jump by `packed_k` bytes (completely uncoalesced!). Assigning 1 warp per row keeps lanes `0..31` reading consecutive packed bytes along `K` (perfect coalescing), then collapses the 32 partial sums via fast warp shuffles.',
            retestQuestion:
              'What memory layout trick (column-major / transposed `W^T`) would allow 1 thread per row to coalesce instead?',
          },
        ],
      },
      {
        id: 'warp-uniform-shfl',
        name: 'Warp-Per-Row Safety & Vector Loads',
        shortGoal: 'Verify warp-uniform early returns and scale memory bandwidth with vectorized packed loads.',
        diagnosticProbe: {
          id: 'cqg-ws-diag',
          kind: 'diagnostic',
          question:
            'Why is `if (row >= M) return;` followed later by `__shfl_down_sync(0xffffffff, acc, offset)` completely safe in `dequant_int4_gemv_kernel`?',
          expectedConcepts: ['warp-uniform', 'same row', 'all lanes', '32', 'safe', 'mask'],
          contradictionProbe:
            'For any two threads inside the same warp (`threadIdx.x >> 5` identical), can they ever compute different values of `row`?',
          devilsAdvocateFollowup:
            'If someone changed the code to 16 threads per row (half-warp) while keeping `0xffffffff`, what would break?',
          directExplanation:
            '`row` depends only on `blockIdx.x` and `warp_id`, so it is uniform across all 32 lanes of a warp: either all 32 exit or all 32 execute the full-mask shuffle. Half-warp reductions must use a 16-lane sub-mask or `offset = 8, 4, 2, 1` to avoid cross-row contamination.',
          retestQuestion:
            'For 16 threads per row, what starting `offset` and final output condition (`lane % 16 == 0`) prevent mixing two rows together?',
        },
        drills: [
          {
            id: 'cqg-ws-d1',
            kind: 'apply',
            question:
              'How do you upgrade `uint8_t packed = row_w[kb]` to load 8 INT4 weights per instruction (using `uint32_t`) for better memory-level parallelism?',
            expectedConcepts: ['uint32_t', '8', '4 bytes', 'loop', 'shift', 'instruction'],
            contradictionProbe:
              'How many 4-bit weights fit inside one 32-bit `uint32_t` word?',
            devilsAdvocateFollowup:
              'What happens to the warp’s memory transaction size when 32 lanes each load a `uint32_t` (`32 * 4B = 128B`) vs a `uint8_t` (`32 * 1B = 32B`)?',
            directExplanation:
              'A `uint32_t` packs 8 INT4 weights, so a warp issuing one `uint32_t` load pulls a full 128-byte coalesced cache line per instruction and unrolls 4x fewer loop iterations (or 16B `uint4` pulls 512 bytes!).',
            retestQuestion:
              'How many INT4 weights fit inside a single 128-bit `uint4` load?',
          },
          {
            id: 'cqg-ws-d2',
            kind: 'explain_why',
            question:
              'Why is reading `x[k0]` and `x[k0 + 1]` by every row warp practically free once `x` is warm in L2 cache?',
            expectedConcepts: ['l2', 'cache', 'broadcast', 'shared', 'tiny', 'reused'],
            contradictionProbe:
              'How many bytes is the input activation vector `x` when `K = 4096` FP32 floats compared to the weight matrix `W` (`4096 × 4096`)?',
            devilsAdvocateFollowup:
              'Wait—if you have 8 warps per block processing 8 rows, does caching `x` in `__shared__` save L1 bandwidth too?',
            directExplanation:
              '`x` is only `16 KB` while `W` is `8 MB` (INT4) — a 500x ratio! So `x` stays pinned in L1/L2 cache and broadcasts across every row warp.',
            retestQuestion:
              'At what `batch_size` (number of concurrent `x` vectors) should you switch from warp-per-row GEMV to tiled MMA/Tensor Core GEMM?',
          },
        ],
      },
      {
        id: 'dequant-extensions',
        name: 'Layout, Accuracy & Advanced Dequant Tricks',
        shortGoal: 'Connect INT4 unpacking to AWQ/GPTQ accuracy and fast IEEE bit-magic dequantization.',
        diagnosticProbe: {
          id: 'cqg-de-diag',
          kind: 'diagnostic',
          question:
            'Why do modern kernels like Marlin and FasterTransformer use an IEEE-754 "magic number" bias trick (`__lop3` + `0x64006400` half2 subtraction) instead of `static_cast<float>(q)`?',
          expectedConcepts: ['cvt', 'slow', 'magic', 'mantissa', 'ieee', 'half2', 'bias'],
          contradictionProbe:
            'How does placing 4 unsigned bits directly into the low mantissa bits of FP16 constant `1024.0` (`0x6400`) produce the exact float `1024.0 + q`?',
          devilsAdvocateFollowup:
            'Why can a single `sub.f16x2` subtract `1024.0` from two unpacked weights simultaneously?',
          directExplanation:
            'INT-to-FP16 conversion instructions can become an instruction bottleneck on Ampere/Hopper. Masking 4-bit nibbles into the mantissa of `1024.0` (`0x6400`, where exponent spacing is exactly 1.0!) and subtracting `1024.0` converts two INT4 values to `half2` in ~2 bit-ops + 1 FMA instead of scalar casts.',
          retestQuestion:
            'What magic FP32 constant plays the same unit-spacing role as `1024.0` (`2^10`) for a 23-bit mantissa?',
        },
        drills: [
          {
            id: 'cqg-de-d1',
            kind: 'explain_why',
            question:
              'Why is `row_s[g]` and `row_z[g]` indexed by group `g` along `K` instead of using a single scalar scale for the entire `[M, K]` matrix?',
            expectedConcepts: ['outlier', 'dynamic range', 'group', 'precision', 'error', 'per-group'],
            contradictionProbe:
              'Suppose 1 weight out of 16 million equals `100.0` while 99.9% lie in `[-0.1, 0.1]`—how many of the 16 INT4 levels are left for normal weights?',
            devilsAdvocateFollowup:
              'Why does per-channel quantization along `M` (one scale per row) still struggle compared to group-wise quantization (`G = 128`)?',
            directExplanation:
              'With only 16 discrete levels, a single outlier stretches the global scale so normal weights collapse to 0 or ±1. Group-wise quantization isolates outliers to their own 128-element bucket, keeping quantization error low across the rest of the row.',
            retestQuestion:
              'Why does AWQ scale salient input-channel weights UP before quantizing instead of storing outlier indices separately?',
          },
          {
            id: 'cqg-de-d2',
            kind: 'apply',
            question:
              'If your weight matrix has `M = 128` rows and `warps_per_block = 4`, how many thread blocks are launched, and why might `warps_per_block = 4` vs `8` affect occupancy?',
            expectedConcepts: ['32', 'blocks', 'sm', 'occupancy', 'underutilized', 'split-k'],
            contradictionProbe:
              'Divide `M = 128` by `4` warps/block versus `8` warps/block on an 80-SM GPU?',
            devilsAdvocateFollowup:
              'If `M = 128` only gives 32 blocks (leaving 48 SMs idle!), how can Split-K along the `K` dimension wake up the rest of the GPU?',
            directExplanation:
              '`128 / 4 = 32` blocks (or 16 blocks with 8 warps/block), under-filling an 80-SM GPU. Smaller `warps_per_block` increases block count, and Split-K assigns multiple warps/blocks to disjoint slices of `K` for the same row, reducing partial sums afterward.',
            retestQuestion:
              'For a large LLM projection (`M = 4096, K = 4096`) with 4 warps/block, do you still need Split-K?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'cqg-final-1',
        kind: 'final_integrative',
        question:
          'You benchmark your INT4 GEMV kernel against cuBLAS FP16 GEMV on `M = 4096, K = 4096` and only see a 1.6x speedup instead of ~3.5x—list the top 3 hardware suspects across load width, ALU unpack, and metadata access?',
        expectedConcepts: ['uint8', 'vectorize', 'uint4', 'scales', 'group', 'latency', 'overhead'],
        contradictionProbe:
          'Look at `row_s[g]` and `row_z[g]` inside the inner loop: if `kb` strides by 32 and `group_size = 128`, how many times does the loop redundantly reload the exact same scale/zero and compute integer division `k0 / group_size`?',
        devilsAdvocateFollowup:
          'If `group_size = 128` is a compile-time constant power of 2, how much faster is `k0 >> 7` compared to signed integer division `k0 / group_size`?',
        directExplanation:
          'Three classic culprits: (1) byte-wide `uint8_t` loads instead of `uint32_t`/`uint4` vectorized loads (4x–16x instruction pressure); (2) runtime integer division `k0 / group_size` and repeated scale/zero reloads inside the tight loop (should use bit-shift/loop-by-group); and (3) scalar `static_cast<float>` conversions instead of packed `half2` fast bit-bias dequantization.',
        retestQuestion:
          'How would restructuring the loop as an outer loop over groups `g` and an inner unrolled loop over packed words within group `g` fix both metadata reloads and divisions?',
      },
      {
        id: 'cqg-final-2',
        kind: 'final_integrative',
        question:
          'When serving requests moves from `batch_size = 1` to `batch_size = 32`, why does `dequant_int4_gemv_kernel` stop scaling well and what hybrid strategy should replace it?',
        expectedConcepts: ['reuse', 'tensor core', 'gemm', 'mma', 'compute-bound', 'batch', 'dequant'],
        contradictionProbe:
          'At `batch_size = 32`, running 32 sequential GEMV calls re-reads the entire packed weight matrix `W` how many times?',
        devilsAdvocateFollowup:
          'Should you dequantize `W` to a full FP16 buffer in HBM before calling cuBLAS at `B = 32`, or fuse dequantization into a tiled Tensor Core GEMM (like Marlin)?',
        directExplanation:
          'Repeating GEMV wastes the opportunity to reuse each loaded weight across all 32 tokens. At `B = 32`, switch to a fused weight-only dequantizing GEMM: load packed INT4 tiles once into registers/shared memory, unpack to FP16/BF16 on the fly, and feed `mma.sync`/`wgmma` Tensor Cores—reusing every HBM byte 32x without materializing an FP16 matrix in HBM.',
        retestQuestion:
          'At roughly what very large batch size (e.g., prefill `B = 2048`) does the fused weight-dequant overhead stop beating a separate dequantize + cuBLAS call?',
      },
    ],
  },

  // ===========================================================================
  // 6. triton-fused-layernorm
  // ===========================================================================
  'triton-fused-layernorm': {
    problemId: 'triton-fused-layernorm',
    topicTitle: 'Fused Row-Wise LayerNorm Forward in SRAM',
    coreMentalModel:
      'A single Triton program owns an entire row inside SRAM, masks tail columns to zero BOTH before summing `x` and again before squaring `(x - mean)`, saves scalar `mean`/`rstd` for backprop, and applies the affine transform before one coalesced store.',
    subskills: [
      {
        id: 'masked-moments',
        name: 'Unbiased Masked Mean & Variance',
        shortGoal: 'Prevent masked tail lanes from corrupting mean or variance when `N < BLOCK_SIZE`.',
        diagnosticProbe: {
          id: 'tfl-mm-diag',
          kind: 'diagnostic',
          question:
            'In `layernorm_fwd_kernel`, why is loading with `other=0.0` enough for `mean = tl.sum(x, axis=0) / N`, yet NOT enough if you compute `x_centered = x - mean` without `tl.where(mask, x - mean, 0.0)`?',
          expectedConcepts: ['tl.where', '-mean', 'variance', 'tail', 'masked', 'corrupt'],
          contradictionProbe:
            'If `x = [10, 10, 0, 0]` (`N = 2, BLOCK_SIZE = 4`), what is `mean`, and what does `x - mean` evaluate to on the two padded tail lanes?',
          devilsAdvocateFollowup:
            'Wait—what happens to `var` if you also accidentally divided by `BLOCK_SIZE` instead of `N`?',
          directExplanation:
            'Subtracting `mean` shifts padded `0.0` lanes to `-mean`, whose square `(+mean^2)` adds phantom variance proportional to `(BLOCK_SIZE - N) * mean^2`! Wrapping in `tl.where(mask, x - mean, 0.0)` restores tail lanes to `0.0` before squaring, and dividing by `N` keeps both moments unbiased.',
          retestQuestion:
            'Plug `x = [10, 10]` with `N = 2, BLOCK_SIZE = 4` into the buggy formula without `tl.where`—what false variance do you get?',
        },
        drills: [
          {
            id: 'tfl-mm-d1',
            kind: 'find_flaw',
            question:
              'What breaks if someone sets `other=mean`—could you even do that, and why does `tl.where` stay cleaner?',
            expectedConcepts: ['circular', 'before', 'unknown', 'tl.where', 'register'],
            contradictionProbe:
              'When `tl.load` executes, do you already know the value of `mean` for that row?',
            devilsAdvocateFollowup:
              'Does `tl.where(mask, x - mean, 0.0)` cost an extra memory read or just one predicated select instruction in registers?',
            directExplanation:
              'You cannot pass `other=mean` to `tl.load` because `mean` is computed from the loaded row itself. `tl.where(mask, x - mean, 0.0)` executes purely in registers as a single free predicated select instruction.',
            retestQuestion:
              'Notice `y = x_centered * rstd * w + b` reuses `x_centered`—does `tl.store(..., mask=mask)` still need `mask=mask` even though tail values of `x_centered` are zero?',
          },
          {
            id: 'tfl-mm-d2',
            kind: 'predict',
            question:
              'Why must `N` be strictly positive and what happens if `x` contains a single `NaN` in column `N` (out of bounds) when using `other=0.0`?',
            expectedConcepts: ['safe', 'predicated', 'other=0.0', 'not loaded', 'mask', 'zero'],
            contradictionProbe:
              'Does Triton’s masked `tl.load(ptr, mask=mask, other=0.0)` actually dereference memory at out-of-bounds lanes?',
            devilsAdvocateFollowup:
              'What if `x` contains a `NaN` at a valid index `< N`—what happens to `mean`, `var`, and every output in that row?',
            directExplanation:
              'Masked loads are predicated in PTX, so out-of-bounds lanes are never read and safely return `0.0`. However, any valid `NaN` inside `0..N-1` propagates through `tl.sum` and poisons the entire normalized row.',
            retestQuestion:
              'Why do we still pass `.to(tl.float32)` right after `tl.load` when `x` is stored in BF16 or FP16?',
          },
        ],
      },
      {
        id: 'precision-rsqrt',
        name: 'FP32 Moments & Hardware rsqrt',
        shortGoal: 'Maintain precision during mean/variance accumulation and use `tl.rsqrt` efficiently.',
        diagnosticProbe: {
          id: 'tfl-pr-diag',
          kind: 'diagnostic',
          question:
            'Why is `(tl.sum(x_centered * x_centered, axis=0) / N)` much more numerically stable than the one-pass shortcut `tl.sum(x * x) / N - mean * mean`?',
          expectedConcepts: ['catastrophic cancellation', 'subtract', 'huge mean', 'variance', 'negative', 'precision'],
          contradictionProbe:
            'Evaluate `E[x^2] - E[x]^2` in FP32 when a row equals `[10000.0, 10000.1, 10000.0, 10000.1]`?',
          devilsAdvocateFollowup:
            'What disastrous thing happens to `tl.rsqrt(var + eps)` if rounding error makes `E[x^2] - E[x]^2` slightly negative (like `-1e-3`)?',
          directExplanation:
            'The shortcut `E[x^2] - E[x]^2` suffers catastrophic cancellation whenever the row mean is large relative to its std dev, potentially producing negative variance and `NaN` from `tl.rsqrt`. Subtracting `mean` first in SRAM keeps every squared term non-negative and accurate.',
          retestQuestion:
            'What happens in `layernorm_fwd_kernel` when `x` is constant across the whole row (`x = [5.0, 5.0, ..., 5.0]`)?',
        },
        drills: [
          {
            id: 'tfl-pr-d1',
            kind: 'explain_why',
            question:
              'Why does `tl.rsqrt(var + eps)` beat computing `1.0 / tl.sqrt(var + eps)`?',
            expectedConcepts: ['instruction', 'hardware', 'reciprocal', 'sfu', 'latency', 'single'],
            contradictionProbe:
              'Compare issuing one SFU `rsqrt` vs a `sqrt` followed by a slow floating-point divide?',
            devilsAdvocateFollowup:
              'Even better: because `var` and `rstd` are scalar values per row, does `tl.rsqrt` save per-element vector divisions too?',
            directExplanation:
              'GPUs expose a dedicated hardware `rsqrt` special-function instruction that executes faster than `sqrt + div` and feeds directly into `x_centered * rstd`, turning all `N` normalizations into fast multiplies.',
            retestQuestion:
              'Why do we save `rstd` (rather than `std` or `var`) to `rstd_ptr` for the backward pass?',
          },
          {
            id: 'tfl-pr-d2',
            kind: 'apply',
            question:
              'What happens if a model has hidden size `N = 8192` or `N = 65536` that exceeds Triton’s SRAM/register budget for a single `BLOCK_SIZE`?',
            expectedConcepts: ['loop', 'chunk', 'welford', 'two pass', 'next_power_of_2', 'spill'],
            contradictionProbe:
              'What happens to compile time and register spilling when `BLOCK_SIZE = 65536` tries to hold the entire row in registers?',
            devilsAdvocateFollowup:
              'Compare Triton’s official chunked LayerNorm (looping over `N` in `BLOCK_SIZE = 1024/2048` slices) against a single-block kernel?',
            directExplanation:
              'Very large `N` overflows registers and spills to local memory. Triton’s production LayerNorm loops across chunks of `BLOCK_SIZE` (say 1024–4096) in Pass 1 to compute `mean` and `var` (via two loops or Welford), then loops again to normalize and write `y`.',
            retestQuestion:
              'What is the maximum `BLOCK_SIZE` typically picked via `triton.next_power_of_2(N)` before falling back to a looped kernel?',
          },
        ],
      },
      {
        id: 'backward-stats',
        name: 'Strides, Saved Stats & Backward Contract',
        shortGoal: 'Handle non-contiguous row strides and connect `mean`/`rstd` outputs to the backward pass.',
        diagnosticProbe: {
          id: 'tfl-bs-diag',
          kind: 'diagnostic',
          question:
            'Why does `layernorm_fwd_kernel` take `stride` separately instead of always computing `row * N`?',
          expectedConcepts: ['stride', 'non-contiguous', 'view', 'slice', 'padding', 'align'],
          contradictionProbe:
            'If someone passes a sliced tensor `x = full[:, :500]` where `full` has width 512, what are `N` and `stride`?',
          devilsAdvocateFollowup:
            'What happens if `y_ptr` has a different row stride than `x_ptr`—should a general kernel pass `stride_x` and `stride_y`?',
          directExplanation:
            'Sliced or padded tensors have `stride > N`. Using `row * stride` keeps the kernel correct without forcing a wasteful `.contiguous()` copy; for maximum generality, separate `stride_x` and `stride_y` arguments handle differing input/output layouts.',
          retestQuestion:
            'For `x_ptr + row * stride + cols`, are `w_ptr` and `b_ptr` indexed with `row * stride` too, or only `cols`?',
        },
        drills: [
          {
            id: 'tfl-bs-d1',
            kind: 'explain_why',
            question:
              'In `layernorm_fwd_kernel`, why are `mean_ptr + row` and `rstd_ptr + row` stored without `mask=`?',
            expectedConcepts: ['scalar', 'one per row', 'program_id', 'grid', 'launch', 'bounds'],
            contradictionProbe:
              'How many elements are stored to `mean_ptr + row` by each Triton program instance, assuming the launch grid equals `(M,)`?',
            devilsAdvocateFollowup:
              'What happens if you accidentally wrote `tl.store(mean_ptr + row * stride, mean)`?',
            directExplanation:
              'Each program `row = 0..M-1` writes exactly one scalar `mean` and one scalar `rstd` into 1D arrays of shape `(M,)`. Because the grid has exactly `M` programs, no column mask is needed.',
            retestQuestion:
              'In the backward pass, how do you reconstruct the normalized activation `x_hat` without having saved a separate `[M, N]` tensor in forward?',
          },
          {
            id: 'tfl-bs-d2',
            kind: 'apply',
            question:
              'In PyTorch `torch.autograd.Function`, what tensors should `ctx.save_for_backward(...)` save for fused Triton LayerNorm?',
            expectedConcepts: ['x', 'w', 'mean', 'rstd', 'save_for_backward', 'gradient'],
            contradictionProbe:
              'To compute `dL/dw = sum_rows(dL/dy * x_hat)` and `dL/db = sum_rows(dL/dy)`, do you need to save `y` or `b`?',
            devilsAdvocateFollowup:
              'How does `b`’s gradient (`dL/db`) depend on `x`, `w`, `mean`, or `rstd`?',
            directExplanation:
              'Save `(x, w, mean, rstd)`: `x_hat = (x - mean) * rstd` is recomputed cheaply on-chip during backward, `dL/db` is simply the column sum of `dL/dy`, and `y` and `b` are not needed at all.',
            retestQuestion:
              'Why is LayerNorm backward reduction for `dw` and `db` slightly trickier to parallelize than the row-wise forward kernel?',
          },
        ],
      },
      {
        id: 'triton-fusion-benefits',
        name: 'SRAM Fusion & Bandwidth Analysis',
        shortGoal: 'Contrast fused Triton LayerNorm against PyTorch eager and raw CUDA.',
        diagnosticProbe: {
          id: 'tfl-fb-diag',
          kind: 'diagnostic',
          question:
            'How many bytes per row element cross HBM in `layernorm_fwd_kernel` (assuming `w` and `b` hit L2 cache) compared to unfused eager LayerNorm?',
          expectedConcepts: ['2', 'read', 'write', '8 bytes', 'fp32', 'hbm', 'fused'],
          contradictionProbe:
            'Count the main HBM loads and stores for one FP32 element `x[r, c]` and `y[r, c]`?',
          devilsAdvocateFollowup:
            'Does Triton’s compiler automatically emit vectorized 128-bit loads and warp-shuffle reductions for `tl.sum` without you writing `__shfl_down_sync`?',
          directExplanation:
            'Fused LayerNorm reads `x` once and writes `y` once (8B/elem in FP32, 4B/elem in BF16/FP16), while `w`/`b` live in L2. Triton automatically lowers `tl.sum` into warp shuffles + shared memory and emits vectorized global loads.',
          retestQuestion:
            'Why must `BLOCK_SIZE` be a power of 2 in Triton (`tl.arange(0, BLOCK_SIZE)`)?',
        },
        drills: [
          {
            id: 'tfl-fb-d1',
            kind: 'predict',
            question:
              'Notice `w = tl.load(w_ptr + cols, mask=mask, other=1.0)` uses `other=1.0` while `b` uses `other=0.0`—does it matter for masked lanes?',
            expectedConcepts: ['multiplicative', 'additive', 'identity', 'masked', 'store', '0'],
            contradictionProbe:
              'Even if `w` had `other=0.0` and `b` had `other=42.0`, can those masked lanes write to `y_ptr`?',
            devilsAdvocateFollowup:
              'Why is choosing the multiplicative identity `1.0` for weights and additive identity `0.0` for biases still great self-documenting code?',
            directExplanation:
              'Because `tl.store(..., mask=mask)` suppresses writes on masked lanes, the `other` values for `w` and `b` do not affect `y`, though `1.0` (scale identity) and `0.0` (shift identity) prevent accidental NaNs/skew if the values are ever inspected in a reduction.',
            retestQuestion:
              'What happens if a fused residual + LayerNorm kernel forgets to store the residual sum `x + residual` when the Transformer needs it downstream?',
          },
          {
            id: 'tfl-fb-d2',
            kind: 'explain_why',
            question:
              'When tuning `num_warps` for a Triton LayerNorm kernel with `BLOCK_SIZE = 1024` vs `BLOCK_SIZE = 8192`, why does `num_warps` increase with `BLOCK_SIZE`?',
            expectedConcepts: ['threads', 'registers', 'spill', 'reduction', 'occupancy', 'parallelism'],
            contradictionProbe:
              'Each element per thread consumes registers; with `num_warps = 4` (128 threads), how many floats must each thread hold for `BLOCK_SIZE = 8192`?',
            devilsAdvocateFollowup:
              'If you set `num_warps = 32` (1024 threads) on a tiny `BLOCK_SIZE = 128`, what happens to efficiency?',
            directExplanation:
              'Larger `BLOCK_SIZE` needs more warps (threads) to keep per-thread register count low (avoiding spills) and maximize memory-level parallelism; tiny `BLOCK_SIZE` with too many warps wastes threads and adds cross-warp reduction overhead.',
            retestQuestion:
              'What Triton decorator lets you benchmark multiple `(num_warps, num_stages)` configs automatically for a given `N`?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'tfl-final-1',
        kind: 'final_integrative',
        question:
          'You run `layernorm_fwd_kernel` on an odd hidden size `N = 769` with `BLOCK_SIZE = 1024` and your mean matches PyTorch, yet every variance is wildly too large—diagnose the bug and explain how you would test for it?',
        expectedConcepts: ['tl.where', 'tail', 'masked', 'x - mean', '0.0', '769'],
        contradictionProbe:
          'On the 255 padded columns `769..1023`, what value sits in `x` versus `x - mean`?',
        devilsAdvocateFollowup:
          'Why would a synthetic test filled with zero-mean standard normal data (`mean ≈ 0`) almost completely hide this bug?',
        directExplanation:
          'The kernel skipped `tl.where(mask, x - mean, 0.0)`, so the 255 masked lanes contributed `255 * mean^2 / 769` to variance! Zero-mean random inputs hide the bug; testing a non-zero-mean non-power-of-two tensor (like `x = 10.0 + randn` with `N = 769`) exposes it immediately.',
        retestQuestion:
          'Compute the exact spurious variance added for `x = [10, 10, ..., 10]` with `N = 769, BLOCK_SIZE = 1024` without `tl.where`?',
      },
      {
        id: 'tfl-final-2',
        kind: 'final_integrative',
        question:
          'Compare when Triton LayerNorm is strictly better vs when you should drop down to RMSNorm or a custom multi-chunk CUDA kernel?',
        expectedConcepts: ['rmsnorm', 'large n', 'backward', 'speed', 'development', 'register'],
        contradictionProbe:
          'Compare the number of reductions and saved scalars between LayerNorm (`mean`, `var`, `beta`) and RMSNorm (`mean_sq`)?',
        devilsAdvocateFollowup:
          'In Triton, if `x` lives in FP16 with `N = 1024`, how close is a 20-line Triton LayerNorm to hand-tuned cuDNN/CUDA?',
        directExplanation:
          'A 20-line Triton LayerNorm hits ~85–95% of hand-tuned CUDA HBM bandwidth for typical hidden dims (`768–8192`) at a fraction of the engineering cost. Drop to RMSNorm when model architecture allows (fewer stats, no mean shift), or use looped/CUDA multi-block kernels for extreme widths (`N > 32k`) or custom persistent backward reductions.',
        retestQuestion:
          'How do you adapt `layernorm_fwd_kernel` into a fused RMSNorm kernel by deleting just 3 lines?',
      },
    ],
  },

  // ===========================================================================
  // 7. triton-rope-kernel
  // ===========================================================================
  'triton-rope-kernel': {
    problemId: 'triton-rope-kernel',
    topicTitle: 'Fused Rotary Positional Embedding (RoPE) Kernel',
    coreMentalModel:
      'RoPE rotates paired dimensions `(x0, x1)` of every `(position, head)` row by `cos`/`sin` tables inside FP32 registers, preserving vector norm and encoding relative token distance directly inside the Q·K dot product.',
    subskills: [
      {
        id: 'rope-math',
        name: '2D Orthogonal Rotation & Relative Distance',
        shortGoal: 'Derive the exact sign pattern and explain why `q_m · k_n` depends only on `m - n`.',
        diagnosticProbe: {
          id: 'trp-rm-diag',
          kind: 'diagnostic',
          question:
            'Given a paired dimension `(x0, x1)` rotated by angle `θ`, write the exact expressions for `(y0, y1)` and explain why `y0^2 + y1^2 == x0^2 + x1^2`?',
          expectedConcepts: ['x0*cos - x1*sin', 'x0*sin + x1*cos', 'orthogonal', 'norm', 'cos^2 + sin^2', '1'],
          contradictionProbe:
            'Square and sum `(x0 cos - x1 sin)^2 + (x0 sin + x1 cos)^2`—what happens to the `2 x0 x1 cos sin` cross terms?',
          devilsAdvocateFollowup:
            'What breaks immediately if you accidentally write `+` in BOTH equations (`x0*cos + x1*sin` and `x0*sin + x1*cos`)?',
          directExplanation:
            '`y0 = x0 * cos - x1 * sin` and `y1 = x0 * sin + x1 * cos`. The cross terms cancel and `cos^2 + sin^2 = 1`, so the 2D rotation matrix is orthogonal and preserves vector L2 norm identically.',
          retestQuestion:
            'If you want to apply the INVERSE RoPE rotation (e.g. for backward pass), how do you modify `(y0, y1)` without recomputing tables?',
        },
        drills: [
          {
            id: 'trp-rm-d1',
            kind: 'explain_why',
            question:
              'Why does applying RoPE to `q` at position `m` and `k` at position `n` make their dot product depend purely on relative offset `m - n`?',
            expectedConcepts: ['relative', 'm - n', 'transpose', 'rotation', 'cancel', 'angle'],
            contradictionProbe:
              'In matrix form, simplify `(R_m q)^T (R_n k) = q^T (R_m^T R_n) k` using the identity `R(a)^T = R(-a)`?',
            devilsAdvocateFollowup:
              'Why does RoPE NOT need to be applied to the Value (`V`) projection tensor?',
            directExplanation:
              'Because rotation matrices satisfy `R(m)^T R(n) = R(n - m)`, absolute positions `m` and `n` collapse into a pure relative angle `n - m` inside the attention logit `q · k`. Values `V` carry content rather than position-matching queries, so they stay unrotated.',
            retestQuestion:
              'What happens to the relative-position property if you forget to apply the same `cos`/`sin` frequency schedule to both `Q` and `K`?',
          },
          {
            id: 'trp-rm-d2',
            kind: 'find_flaw',
            question:
              'In a fused backward pass, a student reuses `y0 = x0 * cos - x1 * sin` and `y1 = x0 * sin + x1 * cos` on `grad_out`—why is the gradient wrong?',
            expectedConcepts: ['transpose', 'inverse', 'negate', '-sin', 'sign', 'backward'],
            contradictionProbe:
              'The Jacobian of an orthogonal rotation `R(θ)` is `R(θ)` itself, so the VJP multiplies by `R(θ)^T`—what happens to the off-diagonal `sin` entries under transpose?',
            devilsAdvocateFollowup:
              'Check whether `dx0 = dy0 * cos + dy1 * sin` and `dx1 = -dy0 * sin + dy1 * cos` restores the original vector when applied to `y`?',
            directExplanation:
              'Backward multiplies by `R(θ)^T = R(-θ)`, which flips the sign of `sin` (`dx0 = dy0 * cos + dy1 * sin`, `dx1 = -dy0 * sin + dy1 * cos`). Reusing `+θ` rotates forward twice instead of inverting back.',
            retestQuestion:
              'Write the exact single-flag change to `rope_kernel` that lets one kernel handle both forward and backward passes?',
          },
        ],
      },
      {
        id: 'half-split-layout',
        name: 'Half-Split vs. Interleaved Layout',
        shortGoal: 'Load both halves cleanly with coalescing and distinguish HF half-split from GPT-NeoX/original interleaved RoPE.',
        diagnosticProbe: {
          id: 'trp-hs-diag',
          kind: 'diagnostic',
          question:
            'In half-split RoPE (Llama/HuggingFace convention), which two elements of a length-`d` head vector are paired together?',
          expectedConcepts: ['i', 'i + d/2', 'half_dim', 'first half', 'second half', 'coalesc'],
          contradictionProbe:
            'Compare pairing `(x[0], x[1]), (x[2], x[3])` against `(x[0], x[d/2]), (x[1], x[d/2 + 1])`—which one lets `tl.load(x_row + offs)` read `x0` with stride 1?',
          devilsAdvocateFollowup:
            'If a checkpoint was saved with interleaved `(2i, 2i+1)` weights and you run a half-split kernel on it, does it crash or silently generate gibberish?',
          directExplanation:
            'Half-split pairs `x[i]` with `x[i + half_dim]`, giving stride-1 coalesced vector loads for both `x0` and `x1` in Triton/CUDA without de-interleaving shuffles. Mixing interleaved and half-split conventions produces valid tensor shapes but silently corrupts attention logits.',
          retestQuestion:
            'For `head_dim = 128` (`half_dim = 64`), which index pairs with `x[17]` in half-split vs interleaved layout?',
        },
        drills: [
          {
            id: 'trp-hs-d1',
            kind: 'apply',
            question:
              'Why is `pos_idx = row_idx // n_heads` used to index `cos_ptr` and `sin_ptr`?',
            expectedConcepts: ['broadcast', 'same position', 'heads', 'share', 'token', 'stride'],
            contradictionProbe:
              'Suppose `n_heads = 32` and the flattened tensor holds `[seq_len * n_heads, head_dim]`. Which token position do rows `32..63` belong to?',
            devilsAdvocateFollowup:
              'How would that formula change if the tensor layout were `[n_heads, seq_len, head_dim]` instead of `[seq_len, n_heads, head_dim]`?',
            directExplanation:
              'Every attention head at the same token position shares the exact same `cos`/`sin` row. Integer division `row_idx // n_heads` maps all `n_heads` consecutive rows back to their token position `pos_idx` (and if head-major `[H, S, D]`, it would be `row_idx % seq_len`).',
            retestQuestion:
              'In Grouped-Query Attention (32 Q heads, 8 KV heads), why must Q and K be passed with their own `n_heads` counts?',
          },
          {
            id: 'trp-hs-d2',
            kind: 'explain_why',
            question:
              'For single-token LLM decode with a KV cache at position `pos = 4097`, what changes in how `cos_ptr` and `sin_ptr` are indexed?',
            expectedConcepts: ['position_ids', 'offset', '4097', 'past_len', 'table', 'lookup'],
            contradictionProbe:
              'If `seq_len = 1` during decode, using `pos_idx = row_idx // n_heads` always yields `0`—is the 4097th token at position 0?',
            devilsAdvocateFollowup:
              'How does passing a `position_ids` pointer handle batched decode where sequence A is at position 120 and sequence B is at position 4097?',
            directExplanation:
              'During decode, the single token’s logical position is NOT `0`—it must be fetched via `pos_idx = tl.load(position_ids_ptr + seq_idx)` so every sequence rotates by its true position in the cache.',
            retestQuestion:
              'Why can K vectors in a KV cache stay pre-rotated forever while Q is rotated freshly at each decode step?',
          },
        ],
      },
      {
        id: 'masking-precision',
        name: 'Boundary Masking & Long-Context Precision',
        shortGoal: 'Avoid angle drift in BF16/FP16 and safely mask non-power-of-two `half_dim`.',
        diagnosticProbe: {
          id: 'trp-mp-diag',
          kind: 'diagnostic',
          question:
            'Why do we cast `x0`, `x1`, `cos`, and `sin` `.to(tl.float32)` before multiplying in `rope_kernel` even when the model runs in BF16?',
          expectedConcepts: ['precision', 'bf16', 'drift', 'norm', 'angle', 'fp32', 'rounding'],
          contradictionProbe:
            'BF16 has only 7 mantissa bits (~1e-2 relative precision). What happens to `cos^2 + sin^2` and vector norm preservation across thousands of tokens in pure BF16?',
          devilsAdvocateFollowup:
            'If `cos` and `sin` are computed inside the kernel from `pos * inv_freq`, why is FP32 mandatory for computing `tl.cos` and `tl.sin` at `pos = 128,000`?',
          directExplanation:
            'BF16 rounds `cos` and `sin` coarsely enough that `R^T R` drifts away from `I`, distorting relative dot products and norms. Computing the rotation in FP32 registers (and casting only on final store) costs almost zero extra time because RoPE is memory-bandwidth-bound.',
          retestQuestion:
            'Compare the precision error of computing `sin(100000.0)` in FP16 vs FP32 vs FP64?',
        },
        drills: [
          {
            id: 'trp-mp-d1',
            kind: 'predict',
            question:
              'Suppose a head uses `head_dim = 96` (`half_dim = 48`) so `BLOCK_SIZE = 64`—what happens if you omit `mask=mask` on `tl.load` and `tl.store`?',
            expectedConcepts: ['overflow', 'out of bounds', 'overwrite', 'second half', 'corrupt'],
            contradictionProbe:
              'When `half_dim = 48` and `offs` runs `0..63`, where do `x_row + offs` lanes `48..63` accidentally read from?',
            devilsAdvocateFollowup:
              'Even worse: where do `o_row + half_dim + offs` lanes `48..63` write into?',
            directExplanation:
              'Without `mask=mask`, lanes `48..63` of `y0` overwrite the start of the second half (`48..63`), and lanes `48..63` of `y1` spill into the NEXT attention head (`96..111`) or segfault past the end of the tensor!',
            retestQuestion:
              'What happens if `head_dim = 128` (exact power of 2)—should you still keep `mask=mask` or specialize it out?',
          },
          {
            id: 'trp-mp-d2',
            kind: 'explain_why',
            question:
              'Why is `rope_kernel` completely safe to run **in-place** (`out_ptr == x_ptr`)?',
            expectedConcepts: ['in-place', 'both read', 'before store', 'registers', 'no race', 'memory'],
            contradictionProbe:
              'Look at the order of statements in `rope_kernel`: are BOTH `x0` and `x1` loaded into registers before EITHER `tl.store` executes?',
            devilsAdvocateFollowup:
              'What would go wrong if a developer interleaved `tl.store(y0)` BEFORE `tl.load(x1)` when running in-place—do `x0` and `x1` overlap?',
            directExplanation:
              'Each Triton program owns a disjoint `(row, half)` pair and reads BOTH `x0` and `x1` completely into registers before computing or storing `y0` and `y1`. Thus `out_ptr == x_ptr` has zero read-after-write conflict and halves memory allocation.',
            retestQuestion:
              'What if a single row were split across two separate Triton programs (one for `x0`, one for `x1`)—would in-place execution still be safe?',
          },
        ],
      },
      {
        id: 'rope-fusion',
        name: 'Bandwidth Roofline & Multi-Head Fusion',
        shortGoal: 'Evaluate fusion gains and extensions like fused QK-RoPE or partial RoPE.',
        diagnosticProbe: {
          id: 'trp-rf-diag',
          kind: 'diagnostic',
          question:
            'How many intermediate tensors and kernel launches does eager PyTorch RoPE allocate compared to our fused Triton kernel?',
          expectedConcepts: ['rotate_half', 'slice', 'negate', 'concat', 'alloc', 'fused', 'single'],
          contradictionProbe:
            'Trace `x * cos + rotate_half(x) * sin` where `rotate_half` runs `torch.cat([-x2, x1], dim=-1)`—how many separate kernel launches execute?',
          devilsAdvocateFollowup:
            'How much further can you reduce HBM traffic by fusing RoPE directly into the QKV output projection OR inside FlashAttention’s query/key load?',
          directExplanation:
            'Eager PyTorch launches 5–7 elementwise/concat kernels (`slice`, `neg`, `cat`, 2× `mul`, `add`), repeatedly reading and writing `[B, S, H, D]` buffers. Fused Triton reads and writes Q/K exactly once (and fusing Q+K in one grid launch cuts dispatch overhead further).',
          retestQuestion:
            'Calculate the arithmetic intensity of fused RoPE in BF16 (ignore cached cos/sin): 4 muls + 2 adds per 2 elements vs 4B read + 4B write?',
        },
        drills: [
          {
            id: 'trp-rf-d1',
            kind: 'apply',
            question:
              'Some models (like Phi/GPT-NeoX) apply **partial RoPE**—only rotating the first `rot_dim < head_dim` dimensions—how would you modify `rope_kernel`?',
            expectedConcepts: ['rot_dim', 'half_rot', 'pass-through', 'copy', 'mask', 'unchanged'],
            contradictionProbe:
              'If `rot_dim = 32` and `head_dim = 128`, what should happen to dimensions `32..127`?',
            devilsAdvocateFollowup:
              'If running in-place (`out_ptr == x_ptr`), do you even need to touch dimensions `32..127` at all?',
            directExplanation:
              'Set `half_dim = rot_dim // 2` for the rotated slice; if out-of-place, copy the remaining `head_dim - rot_dim` pass-through dims unchanged. If in-place, simply skip them altogether and save bandwidth!',
            retestQuestion:
              'How does `theta_base` scaling (e.g., NTK-aware scaling or YaRN from 10k to 500k) change `rope_kernel` itself?',
          },
          {
            id: 'trp-rf-d2',
            kind: 'explain_why',
            question:
              'Why is reading `cos_ptr` and `sin_ptr` on the GPU fast even when `n_heads = 32` repeats every position row 32 times?',
            expectedConcepts: ['l2', 'cache', 'broadcast', 'tiny', 'read-only', 'reuse'],
            contradictionProbe:
              'Compute the size of one row of `cos` + `sin` for `head_dim = 128` (`half_dim = 64` FP32 = 512 bytes)?',
            devilsAdvocateFollowup:
              'Does launching `pid = (pos_idx, head_idx)` in a 2D grid improve L2 reuse of `cos`/`sin` compared to arbitrary scheduling?',
            directExplanation:
              'All 32 heads share the same 512-byte `cos`/`sin` pair, which stays pinned in L1/L2 cache with ~97% hit rate. Putting `head_idx` as the fast inner dimension keeps concurrent CTAs hitting the same `pos_idx` table row.',
            retestQuestion:
              'At huge context lengths (`seq_len = 1M`), when does computing `cos(pos * inv_freq)` on the fly in registers beat loading precomputed tables from HBM?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'trp-final-1',
        kind: 'final_integrative',
        question:
          'You wire `rope_kernel` into a Llama-3 inference stack and notice the output matches PyTorch on `head_dim = 128` for `seq_len = 16`, yet diverges horribly during cached multi-token decode—name two exact bugs you check first?',
        expectedConcepts: ['position_ids', 'pos_idx', 'half-split', 'interleaved', 'offset', 'mask'],
        contradictionProbe:
          'In cached decode, what token position does `row_idx // n_heads` pass to `cos_ptr` when `past_key_values` already holds 500 tokens?',
        devilsAdvocateFollowup:
          'Why did `seq_len = 16` prefill match perfectly if `position_ids` was omitted, yet decode failed immediately on token 17?',
        directExplanation:
          'First, `row_idx // n_heads` assumes tokens start at position `0`—during cached decode, you must index `cos`/`sin` using `past_len + pos` (or explicit `position_ids`). Second, check layout convention (half-split `[0..d/2)` vs interleaved `(2i, 2i+1)`) and verify `stride_xr` if Q/K are sliced views from a fused QKV projection.',
        retestQuestion:
          'If Q and K come from a fused `[B, S, (Hq + 2*Hkv) * D]` projection, why must you pass `stride_xr` explicitly instead of assuming `head_dim`?',
      },
      {
        id: 'trp-final-2',
        kind: 'final_integrative',
        question:
          'If you fuse RoPE for Q, K, and the KV-cache write into a single Triton kernel (`q_ptr`, `k_ptr`, `v_ptr`), how do you map `tl.program_id` and what memory-bandwidth win do you capture?',
        expectedConcepts: ['qkv', 'single launch', 'coalesc', 'stride', 'hbm', 'kv cache'],
        contradictionProbe:
          'Compare launching 3 separate kernels (Q-RoPE, K-RoPE, K/V cache scatter) versus 1 fused kernel that reads `cos`/`sin` once per token?',
        devilsAdvocateFollowup:
          'In Grouped-Query Attention where `H_q = 32` and `H_kv = 8`, how do you prevent 24 extra programs from executing useless work on `K` and `V`?',
        directExplanation:
          'Use a 1D/2D program grid covering `max(H_q, H_kv)` (or `H_q + 2*H_kv`) heads per position, sharing `cos`/`sin` loads in registers, rotating Q and K in one pass, and scattering K/V directly into the KV cache—eliminating intermediate buffers and two kernel launch overheads. In GQA, guard KV rotation/writes with `if head_idx < H_kv:` (or assign head ranges directly to `Q`/`K`/`V`).',
        retestQuestion:
          'Does rotating `Q` and `K` inside FlashAttention’s loader instead save one MORE full HBM round-trip of `Q`?',
      },
    ],
  },

  // ===========================================================================
  // 8. triton-cross-entropy
  // ===========================================================================
  'triton-cross-entropy': {
    problemId: 'triton-cross-entropy',
    topicTitle: 'Fused Online Cross-Entropy Loss & Logit Gradient Kernel',
    coreMentalModel:
      'Streaming `[B, V]` logits through SRAM chunks tracks the running online `(m_i, d_i)` pair to recover exact `lse = m_i + log(d_i)` and `loss = lse - x_target`, then recomputes `exp(x - lse) - one_hot(target)` directly into `dlogits` with zero `[B, V]` probability allocation.',
    subskills: [
      {
        id: 'online-lse-math',
        name: 'Online Log-Sum-Exp Rescaling',
        shortGoal: 'Maintain the exact running `(m_i, d_i)` invariant across arbitrarily many vocab chunks.',
        diagnosticProbe: {
          id: 'tce-ol-diag',
          kind: 'diagnostic',
          question:
            'Explain why updating `d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)` produces the exact same `lse` as computing the global row max first?',
          expectedConcepts: ['rescale', 'm_i - m_new', 'monoid', 'associative', 'factor', 'exact'],
          contradictionProbe:
            'Multiply `d_i * exp(m_i - m_new)` out mathematically when `d_i = sum_{j in old} exp(x_j - m_i)`—what happens to `m_i`?',
          devilsAdvocateFollowup:
            'What happens to `tl.exp(m_i - m_new)` if a later chunk has a smaller max (`block_max < m_i`)—does `m_new` change?',
          directExplanation:
            'Because `exp(x_j - m_i) * exp(m_i - m_new) = exp(x_j - m_new)`, multiplying `d_i` by `exp(m_i - m_new)` retrospectively re-bases all earlier chunks onto the new global max `m_new`. Since `m_i - m_new <= 0`, every exponent is `<= 0`, completely preventing FP32 overflow.',
          retestQuestion:
            'Why is `exp(x_j - m_new)` always guaranteed to lie in `[0, 1]`?',
        },
        drills: [
          {
            id: 'tce-ol-d1',
            kind: 'find_flaw',
            question:
              'What happens on the FIRST iteration when `m_i = -inf` and `d_i = 0.0` if every logit in chunk 0 were somehow `-inf`?',
            expectedConcepts: ['nan', '-inf - (-inf)', 'guard', '0 * nan', 'edge case'],
            contradictionProbe:
              'Evaluate `-float("inf") - (-float("inf"))` in IEEE 754 floating-point arithmetic?',
            devilsAdvocateFollowup:
              'For normal finite logits in chunk 0, why does `0.0 * tl.exp(-inf - finite)` safely evaluate to `0.0` without producing `NaN`?',
            directExplanation:
              'If logits are finite, `m_new` is finite so `-inf - m_new = -inf`, `exp(-inf) = 0.0`, and `0.0 * 0.0 = 0.0`. Only an all-`-inf` chunk hits `-inf - (-inf) = NaN` (which can be prevented by guarding `tl.where(m_new == -inf, 0.0, ...)` if masked logits are possible).',
            retestQuestion:
              'Trace `m_i`, `m_new`, and `d_i` on chunk 0 when `x = [2.0, 5.0]`?',
          },
          {
            id: 'tce-ol-d2',
            kind: 'predict',
            question:
              'If `V = 128,256` and `BLOCK_SIZE = 4096`, how many loop iterations execute in Pass 1—and does `lse` change if chunks are processed in reverse order?',
            expectedConcepts: ['32', 'same', 'commutative', 'associative', 'order', 'invariant'],
            contradictionProbe:
              'Compute `ceil(128256 / 4096)` and check whether `(m, d)` merging is both commutative and associative?',
            devilsAdvocateFollowup:
              'Does floating-point rounding cause tiny last-bit differences when summing forward vs backward?',
            directExplanation:
              '`ceil(128256 / 4096) = 32` chunks. Mathematically `(max, sum-of-exp)` merge is commutative and associative, so the result is invariant to chunk order up to tiny FP32 rounding differences.',
            retestQuestion:
              'Why is initializing `m_i = -float("inf")` strictly better than initializing `m_i = 0.0`?',
          },
        ],
      },
      {
        id: 'memory-savings',
        name: 'Eliminating [B, V] Probability Buffers',
        shortGoal: 'Quantify exact VRAM savings of fused cross-entropy at LLM vocabulary scale.',
        diagnosticProbe: {
          id: 'tce-ms-diag',
          kind: 'diagnostic',
          question:
            'For Llama-3 (`V = 128,256`) and `B * S = 16,384` tokens, how much VRAM does materializing an FP32 softmax probability tensor `[B*S, V]` consume vs our fused kernel’s saved state?',
          expectedConcepts: ['8.4 gb', '8 gb', '64 kb', 'o(b)', 'vram', 'huge'],
          contradictionProbe:
            'Multiply `16384 * 128256 * 4` bytes and compare against storing `16384` scalar `losses` (and `lse`) floats?',
          devilsAdvocateFollowup:
            'In eager PyTorch training, `logits` itself already takes 8.4 GB in FP32—if you write `dlogits` in-place over `logits`, how much peak activation memory disappears?',
          directExplanation:
            '`[16384, 128256]` in FP32 is ~8.4 GB! Unfused cross-entropy allocates extra `shifted`, `exp`, `probs`, and `dlogits` tensors (easily 25–34 GB!). Fused online cross-entropy stores just `lse` and `loss` scalars (~64 KB each) and can overwrite `logits` in-place with `dlogits`.',
          retestQuestion:
            'Even better: what if you fuse the final `lm_head` matmul (`hidden @ W^T`) with online cross-entropy so even `[B*S, V]` logits never hit HBM?',
        },
        drills: [
          {
            id: 'tce-ms-d1',
            kind: 'explain_why',
            question:
              'Why does Pass 1 read `x_target = tl.load(row_ptr + target)` directly instead of searching for `target` inside the chunk loop?',
            expectedConcepts: ['o(1)', 'direct', 'single load', 'simple', 'cache', 'branchless'],
            contradictionProbe:
              'How many bytes is `target`’s logit once you already know its column index `target`?',
            devilsAdvocateFollowup:
              'Wait—what if `target == -100` (PyTorch’s default `ignore_index`) and you forget to guard `tl.load(row_ptr + target)`?',
            directExplanation:
              'Direct scalar lookup `tl.load(row_ptr + target)` is a single O(1) L1/L2 cache hit without adding per-chunk comparisons in Pass 1. Just be sure to guard `ignore_index` (e.g. `target == -100`) before indexing `row_ptr + target`!',
            retestQuestion:
              'In `cross_entropy_fwd_bwd_kernel`, what should Pass 1 and Pass 2 write when `target == -100`?',
          },
          {
            id: 'tce-ms-d2',
            kind: 'apply',
            question:
              'If you run `dlogits_ptr == logits_ptr` (in-place gradient overwrite), why is Pass 2 still completely free of read-after-write hazards?',
            expectedConcepts: ['read once', 'per chunk', 'lse done', 'disjoint', 'no overlap'],
            contradictionProbe:
              'Once Pass 1 has finished computing the scalar `lse`, does any chunk in Pass 2 ever need to read logits from a different chunk?',
            devilsAdvocateFollowup:
              'Could running `cross_entropy_fwd_bwd_kernel` in-place break if a caller inspects `logits` later in the autograd graph (e.g., for z-loss or logit accuracy metrics)?',
            directExplanation:
              'After Pass 1 computes `lse`, Pass 2 transforms each vocab element independently (`x_j -> (exp(x_j - lse) - 1_{j==y}) * grad_scale`). Overwriting `row_ptr + offs` after loading it into registers is safe—unless another downstream op still needs original logits.',
            retestQuestion:
              'How do you fuse the z-loss regularizer `alpha * lse^2` directly into `loss` and `dlogits` inside this exact kernel?',
          },
        ],
      },
      {
        id: 'gradient-derivation',
        name: 'Fused Logit Gradient & Scaling',
        shortGoal: 'Verify the exact cross-entropy gradient `p - y` and handle `mean` reduction scaling.',
        diagnosticProbe: {
          id: 'tce-gd-diag',
          kind: 'diagnostic',
          question:
            'Derive `dL/dx_j` from `L = log(sum_k exp(x_k)) - x_y` and explain what `grad_scale` should equal for `reduction="mean"` over `B` valid tokens?',
          expectedConcepts: ['softmax', 'p - 1', '1 / b', 'one_hot', 'lse', 'mean'],
          contradictionProbe:
            'Differentiate `lse(x)` with respect to `x_j` using the chain rule, then subtract `d(x_y)/dx_j`?',
          devilsAdvocateFollowup:
            'If 20% of tokens in the batch are masked padding (`ignore_index = -100`), is `grad_scale = 1 / B` or `1 / num_valid_tokens`?',
          directExplanation:
            'The derivative of `logsumexp(x)` is `softmax(x)_j = exp(x_j - lse)`, and the derivative of `-x_y` is `-1_{j==y}`, giving `p_j - 1_{j==y}`. For mean reduction over valid tokens, pass `grad_scale = 1.0 / num_valid_tokens` (and zero grads on ignored tokens).',
          retestQuestion:
            'For every row, what does the sum of all gradients `sum_j (dL/dx_j)` equal?',
        },
        drills: [
          {
            id: 'tce-gd-d1',
            kind: 'find_flaw',
            question:
              'A developer writes `tl.where(offs == target, prob - 1.0, prob)` instead of `prob - tl.where(offs == target, 1.0, 0.0)`—are they mathematically identical, and what happens if `target` is out of range?',
            expectedConcepts: ['identical', 'same', 'one-hot', 'equal', 'target', 'bounds'],
            contradictionProbe:
              'Check both branches: when `offs == target` vs when `offs != target`?',
            devilsAdvocateFollowup:
              'Wait—what if `target` equals `-100` and Pass 2 runs without an early exit; what value does `offs == -100` produce?',
            directExplanation:
              'Both expressions are algebraically identical on valid rows (`prob - 1.0` at `target`, `prob` elsewhere). However, if `target == -100`, `offs == target` is always false, so omitting an ignore-index guard would wrongly emit non-zero `prob * grad_scale` gradients!',
            retestQuestion:
              'What about label smoothing `ε`: how do you fold uniform label smoothing into `prob - target_dist` inside Pass 2?',
          },
          {
            id: 'tce-gd-d2',
            kind: 'explain_why',
            question:
              'Why is recomputing `prob = tl.exp(x - lse)` in Pass 2 faster than saving `prob` during Pass 1?',
            expectedConcepts: ['hbm', 'bandwidth', 'recompute', 'l2', 'exp', 'memory'],
            contradictionProbe:
              'Compare storing 128k floats to HBM and reading them back versus calling `tl.exp` in registers on data already cached/re-read?',
            devilsAdvocateFollowup:
              'Wait—during Pass 1, we did NOT even know the final `lse` yet, so could Pass 1 even emit final normalized `prob` without a separate rescaling pass?',
            directExplanation:
              'Pass 1 does not know the final `lse` until the very last vocab chunk finishes, so it cannot emit normalized probabilities in one pass anyway. Recomputing `exp(x - lse)` in Pass 2 trades cheap GPU SFU math for avoiding an 8+ GB HBM buffer.',
            retestQuestion:
              'When `V <= 32768` fits inside SRAM/registers, how could you skip the second HBM read of `row_ptr` entirely?',
          },
        ],
      },
      {
        id: 'masking-vocab-tail',
        name: 'Vocabulary Tail Masking & Stability',
        shortGoal: 'Ensure non-power-of-two vocab sizes (like 128,256 or 50,257) stay completely exact.',
        diagnosticProbe: {
          id: 'tce-mv-diag',
          kind: 'diagnostic',
          question:
            'For GPT-2 (`V = 50,257`) with `BLOCK_SIZE = 4096`, what goes wrong in Pass 1 if you pass `other=0.0` instead of `other=-float("inf")` when loading the final partial vocab chunk?',
          expectedConcepts: ['exp(0)', '1.0', 'padding', 'corrupt', 'lse', 'denominator'],
          contradictionProbe:
            'On the 2,991 padded lanes past index 50,256, what does `tl.exp(0.0 - m_new)` add to `d_i`?',
          devilsAdvocateFollowup:
            'Why is that bug even MORE catastrophic when all real logits in the row are negative (like `-10.0`)?',
          directExplanation:
            'Passing `other=0.0` inserts `2,991` phantom zero logits! Not only do they add `2991 * exp(-m_new)` to `d_i`, if all real logits are negative (e.g., `-10.0`), the padded `0.0` hijacks `block_max` and ruins the entire loss. `other=-float("inf")` yields `exp(-inf - m_new) = 0.0` cleanly.',
          retestQuestion:
            'If a real logit equals `-float("inf")` (forbidden token masking), what happens to `grad = exp(-inf - lse)` in Pass 2?',
        },
        drills: [
          {
            id: 'tce-mv-d1',
            kind: 'explain_why',
            question:
              'Why is `loss = lse - x_target` guaranteed to be `>= 0` mathematically (for valid finite logits)?',
            expectedConcepts: ['non-negative', 'probability', 'log', 'lse >= x_target', 'sum >= term'],
            contradictionProbe:
              'Since `exp(x_target)` is strictly one positive term inside `sum_k exp(x_k)`, compare `lse = log(sum exp)` with `x_target = log(exp(x_target))`?',
            devilsAdvocateFollowup:
              'Could FP32 rounding ever return `-1e-7` when the model is 99.99999% confident on `target`—and does that indicate a bug?',
            directExplanation:
              'Because `sum_k exp(x_k) >= exp(x_target)`, taking `log` gives `lse >= x_target`, so `loss = -log(p_target) >= 0`. Tiny negative noise like `-1e-7` only happens at extreme confidence due to FP32 rounding.',
            retestQuestion:
              'For a uniform initial model predicting over `V = 128,256` tokens, what exact initial cross-entropy loss `ln(V)` should you expect?',
          },
          {
            id: 'tce-mv-d2',
            kind: 'predict',
            question:
              'What happens to `cross_entropy_fwd_bwd_kernel` if `logits` is stored in BF16 and you compute `tl.log` and `tl.exp` WITHOUT `.to(tl.float32)`?',
            expectedConcepts: ['precision', 'bf16', 'overflow', 'underflow', 'drift', 'fp32'],
            contradictionProbe:
              'With BF16’s 7-bit mantissa, how accurately does `tl.exp(x - lse)` sum across `128,256` vocabulary items?',
            devilsAdvocateFollowup:
              'Does casting to `tl.float32` inside registers double HBM memory traffic?',
            directExplanation:
              'Accumulating `d_i` and taking `log`/`exp` in BF16 loses huge accuracy across 128k terms (even mis-summing softmax probs well away from 1.0!). Casting `.to(tl.float32)` inside registers keeps full precision with zero extra HBM bytes.',
            retestQuestion:
              'When `dlogits` is stored back to a BF16 buffer, should `grad_scale` multiply happen in FP32 before the cast on store?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'tce-final-1',
        kind: 'final_integrative',
        question:
          'You plug `cross_entropy_fwd_bwd_kernel` into a PyTorch `autograd.Function` for pretraining Llama-3 (`V = 128,256`), and your loss matches `F.cross_entropy`, yet your backward step is unexpectedly slow because `backward()` only multiplies `dlogits * grad_output`—why is computing `dlogits` inside `forward()` great for memory yet tricky for PyTorch autograd?',
        expectedConcepts: ['backward', 'grad_output', 'in-place', 'retain', 'overwrite', 'memory', 'scale'],
        contradictionProbe:
          'If `loss` is reduced via `.mean()` or scaled by gradient accumulation, what scalar `grad_output` arrives inside `backward(ctx, grad_output)`?',
        devilsAdvocateFollowup:
          'What happens if someone calls `loss.backward()` twice or calls `forward()` without ever calling `backward()` (e.g., validation eval)?',
        directExplanation:
          'Computing `dlogits` directly in `forward()` (like Liger Kernel / Flash CE) eliminates saving an extra `[B, V]` buffer for `backward()` and lets you overwrite `logits` in-place; `backward()` just scales `dlogits` by incoming `grad_output` (or skips `dlogits` completely during `torch.no_grad()` eval!). Just watch out for callers that still inspect `logits` or pass `ignore_index = -100`.',
        retestQuestion:
          'How does skipping Pass 2 when `compute_grad=False` (validation mode) cut HBM traffic in half during evaluation?',
      },
      {
        id: 'tce-final-2',
        kind: 'final_integrative',
        question:
          'Design the guard and scaling logic for `ignore_index = -100` AND `label_smoothing = 0.1` in `cross_entropy_fwd_bwd_kernel` without adding extra global memory passes?',
        expectedConcepts: ['ignore_index', 'return', '0', 'label_smoothing', 'sum', 'uniform', '1 / v'],
        contradictionProbe:
          'When `target == ignore_index`, what must Pass 1 write to `losses_ptr + row_idx` and Pass 2 write to `drow_ptr`?',
        devilsAdvocateFollowup:
          'For label smoothing `ε`, note that `L = (1 - ε) * (lse - x_target) + ε * (lse - mean(x))`—can you accumulate `sum_x` inside the exact same Pass 1 loop?',
        directExplanation:
          'Check `if target == ignore_index:` right after loading `target`, write `0.0` to `losses_ptr[row_idx]`, zero `drow_ptr` (if needed), and return immediately before indexing `row_ptr + target`. For label smoothing, accumulate `sum_x += tl.sum(tl.where(mask, x, 0.0))` in Pass 1 for free, compute `loss = lse - (1 - ε) * x_target - ε * (sum_x / V)`, and emit `grad = (prob - ((1 - ε) * one_hot + ε / V)) * grad_scale` in Pass 2.',
        retestQuestion:
          'Why must `sum_x` use `tl.where(mask, x, 0.0)` instead of summing the `other=-float("inf")`-padded `x` directly?',
      },
    ],
  },

  // ===========================================================================
  // 9. triton-paged-attention
  // ===========================================================================
  'triton-paged-attention': {
    problemId: 'triton-paged-attention',
    topicTitle: 'vLLM-Style PagedAttention KV-Cache Block Table Kernel',
    coreMentalModel:
      'PagedAttention borrows OS virtual-memory paging: logical KV sequence chunks resolve indirectly through `block_tables[seq_idx, logical_blk]` to scattered physical cache blocks, which are streamed into SRAM and fused via online softmax `(m_i, l_i, acc)` rescaling.',
    subskills: [
      {
        id: 'block-table-indirection',
        name: 'Virtual-to-Physical Block Table Lookup',
        shortGoal: 'Translate logical sequence block indices into scattered physical KV cache pointers.',
        diagnosticProbe: {
          id: 'tpa-bt-diag',
          kind: 'diagnostic',
          question:
            'Why does vLLM store KV caches in fixed-size non-contiguous physical pages mapped by `block_tables` instead of one contiguous `[batch, max_seq_len, H, D]` tensor?',
          expectedConcepts: ['fragmentation', 'waste', 'memory', 'prefix', 'sharing', 'dynamic', 'batch'],
          contradictionProbe:
            'If a serving engine pre-allocates `max_seq_len = 32,768` per request when average outputs are only `500` tokens, what fraction of GPU VRAM sits completely unused?',
          devilsAdvocateFollowup:
            'Besides cutting internal/external fragmentation to <4%, what extra serving feature (think system prompts!) becomes zero-copy thanks to `block_tables`?',
          directExplanation:
            'Pre-allocating contiguous max-length KV buffers wastes 60–80% of VRAM on internal fragmentation and caps concurrency. Paging limits waste to at most one partial tail page per sequence AND enables zero-copy prefix caching/beam sharing where multiple logical block tables point to the same physical KV block.',
          retestQuestion:
            'If `PAGE_SIZE = 16` tokens and `seq_len = 35`, how many logical blocks are allocated and how many slots sit unused on the final page?',
        },
        drills: [
          {
            id: 'tpa-bt-d1',
            kind: 'apply',
            question:
              'Given `seq_idx = 3`, `logical_blk = 5`, and `block_tables[3, 5] = 42`, write the pointer offset into `k_cache_ptr` for head `h`, intra-page token `offs_t`, and dimension `offs_d`?',
            expectedConcepts: ['42', 'phys_blk', 'stride_kc_b', 'stride_kc_h', 'stride_kc_t', 'stride_kc_d'],
            contradictionProbe:
              'Does `k_cache_ptr` get multiplied by `logical_blk` (5) or `phys_blk` (42)?',
            devilsAdvocateFollowup:
              'What happens if a bug indexes `logical_blk` instead of `phys_blk` when running with 2 concurrent sequences?',
            directExplanation:
              'Multiply `phys_blk` (`42`) by `stride_kc_b`: `k_cache_ptr + phys_blk * stride_kc_b + head_idx * stride_kc_h + offs_t[:, None] * stride_kc_t + offs_d[None, :] * stride_kc_d`. Indexing `logical_blk` mixes tokens across unrelated requests!',
            retestQuestion:
              'In `paged_attention_kernel`, why can `stride_kc_b` and `stride_vc_b` be passed independently rather than assuming identical memory layouts?',
          },
          {
            id: 'tpa-bt-d2',
            kind: 'explain_why',
            question:
              'Why is a tiny `PAGE_SIZE` (say `1`) bad for GPU attention throughput even though it achieves zero fragmentation?',
            expectedConcepts: ['coalesc', 'indirection', 'loop overhead', 'tensor core', 'metadata', 'latency'],
            contradictionProbe:
              'Compare issuing 1,000 separate random `block_tables` gathers of 1 token each vs 63 gathers of 16 contiguous tokens?',
            devilsAdvocateFollowup:
              'Conversely, why is a huge `PAGE_SIZE` (say `1024`) bad for memory utilization and prefix sharing?',
            directExplanation:
              'Too small a `PAGE_SIZE` balloons block-table lookup overhead, breaks coalesced/vectorized loads across tokens, and hurts compute density. Too large a page reintroduces internal tail fragmentation. Production vLLM picks `PAGE_SIZE = 16` or `32` to balance coalescing with <4% waste.',
            retestQuestion:
              'For `HEAD_DIM = 128` in BF16 (2B), how many bytes is one physical KV page of `PAGE_SIZE = 16` for one head (K + V)?',
          },
        ],
      },
      {
        id: 'partial-page-masking',
        name: 'Partial Final Page Masking',
        shortGoal: 'Mask both KV loads and QK scores on unfilled slots of the last KV page.',
        diagnosticProbe: {
          id: 'tpa-pm-diag',
          kind: 'diagnostic',
          question:
            'In `paged_attention_kernel`, why do we mask `k`/`v` loads with `tok_mask[:, None]` AND THEN ALSO run `qk = tl.where(tok_mask, qk, -float("inf"))`?',
          expectedConcepts: ['exp(0)', '1.0', 'attention weight', '-inf', 'tail', 'corrupt'],
          contradictionProbe:
            'If a masked `k` token loaded `other=0.0`, what does its dot product `k · q` evaluate to before softmax?',
          devilsAdvocateFollowup:
            'If softmax receives `qk = 0.0` on 13 empty slots of the final page, what weight does each empty slot steal from the real tokens?',
          directExplanation:
            'Masking `k`/`v` loads with `other=0.0` only prevents illegal memory reads and NaNs from uninitialized cache slots—it produces `qk = 0.0`, and `exp(0.0) = 1.0`! Setting invalid logits to `-float("inf")` via `tl.where` guarantees `exp(-inf) = 0.0` so empty tail slots get zero attention weight.',
          retestQuestion:
            'What happens to the final partial page if a developer masks `k` and `v` with `other=0.0` and writes `qk = tl.where(tok_mask, qk, 0.0)` instead?',
        },
        drills: [
          {
            id: 'tpa-pm-d1',
            kind: 'predict',
            question:
              'Suppose `seq_len = 19` and `PAGE_SIZE = 16`. Trace `num_blocks`, `tok_offs`, and `tok_mask` on `logical_blk = 0` and `logical_blk = 1`?',
            expectedConcepts: ['2', '0..15', '16..31', 'true', '16..18', 'false'],
            contradictionProbe:
              'Compute `tl.cdiv(19, 16)` and check which indices of `16 + [0..15]` satisfy `< 19`?',
            devilsAdvocateFollowup:
              'Wait—does the kernel ever execute with `seq_len == 0`? What happens to `acc / l_i` if `seq_len == 0`?',
            directExplanation:
              '`num_blocks = cdiv(19, 16) = 2`. Page 0 covers `0..15` (all valid). Page 1 covers `16..31`, where only offsets `16, 17, 18` (`offs_t = 0, 1, 2`) are True and `19..31` are masked to `-inf`. If `seq_len == 0`, `l_i` stays `0.0`, producing `NaN` unless guarded.',
            retestQuestion:
              'In `paged_attention_kernel`, how does `qk = tl.sum(k * q[None, :], axis=1) * scale` broadcast `q` across the page?',
          },
          {
            id: 'tpa-pm-d2',
            kind: 'explain_why',
            question:
              'What happens if `scale` (typically `1 / sqrt(HEAD_DIM)`) is accidentally omitted when computing `qk`?',
            expectedConcepts: ['saturation', 'softmax', 'peak', 'variance', 'sqrt(d)', 'entropy'],
            contradictionProbe:
              'If components of `q` and `k` have unit variance, what is the variance of their dot product across `HEAD_DIM = 128`?',
            devilsAdvocateFollowup:
              'Since `qk` is scaled by `1 / sqrt(128)` after the sum, could you alternatively scale `q` once before the page loop?',
            directExplanation:
              'Unscaled dot products grow with variance `HEAD_DIM` (std `~11.3` for `d = 128`), pushing softmax into near-one-hot saturation and killing attention diversity. Scaling `q * scale` once before the loop is algebraically identical and saves a multiply per page.',
            retestQuestion:
              'Does multiplying `q` by `scale` once before the loop change FP32 numerical stability on normal values?',
          },
        ],
      },
      {
        id: 'online-page-merge',
        name: 'Online Softmax Across Scattered Pages',
        shortGoal: 'Maintain `(m_i, l_i, acc)` across non-contiguous KV pages with constant SRAM state.',
        diagnosticProbe: {
          id: 'tpa-om-diag',
          kind: 'diagnostic',
          question:
            'In the PagedAttention page loop, why must BOTH `l_i` AND `acc` be multiplied by `alpha = tl.exp(m_i - m_new)` before adding the new page’s contributions?',
          expectedConcepts: ['rescale', 'denominator', 'numerator', 'same max', 'm_i - m_new', 'exact'],
          contradictionProbe:
            'Remember `acc` holds the unnormalized weighted sum `sum exp(s_j - m_i) * v_j`: if `m_i` jumps up to `m_new`, what factor converts every prior `exp(s_j - m_i)` to `exp(s_j - m_new)`?',
          devilsAdvocateFollowup:
            'What happens to the final vector `out = acc / l_i` if you rescale `l_i` by `alpha` and forget to rescale `acc` by `alpha`?',
          directExplanation:
            'Both numerator `acc` and denominator `l_i` store sums exponentiated relative to the old max `m_i`. Multiplying both by `alpha = exp(m_i - m_new)` retrospectively re-bases all prior pages onto `m_new` so `acc / l_i` equals the exact full-sequence attention output using only O(HEAD_DIM) SRAM state.',
          retestQuestion:
            'Why do we divide `acc / l_i` ONCE after the page loop finishes instead of maintaining a normalized `acc` on every iteration?',
        },
        drills: [
          {
            id: 'tpa-om-d1',
            kind: 'find_flaw',
            question:
              'What happens if a developer initializes `m_i = 0.0` instead of `m_i = -float("inf")` and every `qk` score in the sequence happens to be negative (`-3.0..-8.0`)?',
            expectedConcepts: ['corrupt', 'alpha', 'denominator', 'max', 'negative', '-inf'],
            contradictionProbe:
              'On page 0, if `m_i = 0.0` and `tl.max(qk) = -3.0`, what does `m_new` become—and what is `exp(0 - 0)` multiplied by `l_i = 0.0`?',
            devilsAdvocateFollowup:
              'Wait—if `l_i` starts at `0.0`, `l_i * alpha` is `0.0`, so does `m_i = 0.0` hurt accuracy if all logits are `-3.0`—what if all logits are `+500.0`?',
            directExplanation:
              'When all logits are negative, `m_i = 0.0` keeps `m_new = 0.0` (slightly shrinking `exp(-3)` unnecessarily, and causing underflow if logits are `-100.0`!). Conversely, `-float("inf")` always anchors `m_new` exactly at the true maximum logit of the sequence.',
            retestQuestion:
              'Why is initializing `acc` as `tl.zeros((HEAD_DIM,), dtype=tl.float32)` safe even when `alpha` on page 0 is `exp(-inf - finite) = 0.0`?',
          },
          {
            id: 'tpa-om-d2',
            kind: 'apply',
            question:
              'How do you extend `paged_attention_kernel` to support **Grouped-Query Attention (GQA)** where 32 Q heads share 8 KV heads?',
            expectedConcepts: ['kv_head_idx', 'group', 'integer division', 'head_idx //', 'reuse', 'stride'],
            contradictionProbe:
              'When `num_q_heads = 32` and `num_kv_heads = 8`, how many query heads map to each KV head `kv_head_idx`?',
            devilsAdvocateFollowup:
              'Even better: instead of 4 separate Q-head programs reading the same KV page 4 times, what happens if one program loads all 4 Q heads as a `[4, HEAD_DIM]` tile?',
            directExplanation:
              'First step: compute `kv_head_idx = head_idx // (num_q_heads // num_kv_heads)` to index `k_cache`/`v_cache`. Production optimization: process the entire group of Q heads together in one program so each physical KV page is loaded from HBM once instead of 4x!',
            retestQuestion:
              'In the grouped-Q optimization, what tensor shape does `tl.dot(q_group, tl.trans(k))` produce for `group = 4, PAGE_SIZE = 16`?',
          },
        ],
      },
      {
        id: 'split-k-decode',
        name: 'Long-Context Occupancy & FlashDecoding',
        shortGoal: 'Diagnose decode under-occupancy at small batch sizes and scale via Split-K reduction.',
        diagnosticProbe: {
          id: 'tpa-sk-diag',
          kind: 'diagnostic',
          question:
            'Suppose `batch_size = 1`, `num_heads = 32`, and `seq_len = 65,536` on a 132-SM GPU—why does `paged_attention_kernel` with grid `(batch_size, num_heads)` leave 75% of the GPU idle?',
          expectedConcepts: ['32', '132', 'occupancy', 'sm', 'flashdecoding', 'split-k', 'parallel'],
          contradictionProbe:
            'How many Triton programs are launched for `grid = (1, 32)` compared to 132 SMs?',
          devilsAdvocateFollowup:
            'Because each online softmax chunk outputs `(m_part, l_part, acc_part)`, how can you merge `K` independent sequence splits in a tiny second kernel?',
          directExplanation:
            'Grid `(1, 32)` launches only 32 programs on 132 SMs—100 SMs sit completely idle while 32 SMs serially scan 65k KV tokens! FlashDecoding / PagedAttention V2 splits `seq_len` into `P` partitions across a 3rd grid axis, writes partial `(m_p, l_p, acc_p)` triples, and merges them exactly using the same associative online softmax rule.',
          retestQuestion:
            'Write the exact formula combining two partial FlashDecoding outputs `(m1, l1, a1)` and `(m2, l2, a2)`?',
        },
        drills: [
          {
            id: 'tpa-sk-d1',
            kind: 'explain_why',
            question:
              'Why is single-token PagedAttention decode strictly HBM-bandwidth-bound rather than compute-bound?',
            expectedConcepts: ['gemv', '1 token', 'arithmetic intensity', 'memory-bound', 'kv cache', 'bandwidth'],
            contradictionProbe:
              'For each K and V vector read from HBM, how many query tokens multiply against it during `batch = 1` decode?',
            devilsAdvocateFollowup:
              'How does GQA (say 8 Q heads sharing 1 KV head) change the arithmetic intensity and HBM traffic of PagedAttention?',
            directExplanation:
              'Each cached KV vector is loaded once for a single query token (just ~2 FLOPs per element read -> ~1 FLOP/byte in FP16), far below Tensor Core ridge points. GQA shrinks KV cache reads by 4–8x and directly multiplies decode throughput.',
            retestQuestion:
              'What happens to the bottleneck when decoding 256 concurrent sequences in a batch with `seq_len = 4096`?',
          },
          {
            id: 'tpa-sk-d2',
            kind: 'apply',
            question:
              'In `paged_attention_kernel`, how do you add **sliding-window attention** (e.g. Mistral window `W = 4096`) without rewriting the whole kernel?',
            expectedConcepts: ['start_blk', 'window', 'seq_len - w', 'skip', 'mask', 'range'],
            contradictionProbe:
              'If `seq_len = 10,000` and sliding window is `W = 4096`, which earlier logical blocks can be completely skipped before entering the loop?',
            devilsAdvocateFollowup:
              'On the very first active block inside the window, what extra condition must `tok_mask` check?',
            directExplanation:
              'Compute `start_tok = max(0, seq_len - window_size)` and `start_blk = start_tok // PAGE_SIZE`, loop `for logical_blk in range(start_blk, num_blocks)`, and tighten `tok_mask = (tok_offs >= start_tok) & (tok_offs < seq_len)`!',
            retestQuestion:
              'If Mistral uses a fixed sliding window of 4096 tokens, how can vLLM also reclaim physical KV blocks older than 4096 tokens?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'tpa-final-1',
        kind: 'final_integrative',
        question:
          'You implement `paged_attention_kernel` and get exact matches on `seq_len = 16` and `seq_len = 32`, yet garbage outputs on `seq_len = 17` and `seq_len = 25`—diagnose the two most likely masking mistakes and prove why multiples of `PAGE_SIZE` passed?',
        expectedConcepts: ['tok_mask', '-inf', 'tl.where', 'partial page', 'other=0', 'qk'],
        contradictionProbe:
          'When `seq_len` is an exact multiple of `PAGE_SIZE` (16 or 32), how many slots on the final page are invalid?',
        devilsAdvocateFollowup:
          'Suppose `k` and `v` loads ARE masked with `other=0.0`, why does `seq_len = 17` STILL produce wrong attention weights if `tl.where(tok_mask, qk, -float("inf"))` is missing?',
        directExplanation:
          'Exact multiples of `PAGE_SIZE` fill every slot of the final page, hiding all partial-page bugs! On `seq_len = 17`, 15 unfilled slots exist: (1) missing `mask=tok_mask[:, None]` reads uninitialized garbage KV cache values, and (2) missing `tl.where(tok_mask, qk, -float("inf"))` gives zeroed K vectors logit `0.0 -> exp(0) = 1.0`, diluting the true softmax denominator across 15 phantom tokens.',
        retestQuestion:
          'What edge test case with `seq_len = 1` catches both partial-page masking AND `l_i` initialization bugs immediately?',
      },
      {
        id: 'tpa-final-2',
        kind: 'final_integrative',
        question:
          'Trace what happens inside `paged_attention_kernel` if you scale to a 100k-token prompt with `batch_size = 2` on a 132-SM GPU using FlashDecoding (Split-K): list the exact intermediate state stored per split and explain how the reduction kernel stays numerically exact?',
        expectedConcepts: ['split-k', 'flashdecoding', 'online softmax', 'alpha', 'fp32', 'unnormalized', 'merge'],
        contradictionProbe:
          'If each split processes a disjoint contiguous range of logical pages, what 3 quantities must it write for the reduction kernel?',
        devilsAdvocateFollowup:
          'Can the reduction kernel merge splits in arbitrary order without dividing by `l_i` inside Stage 1?',
        directExplanation:
          'Stage 1 launches grid `(batch, heads, num_splits)` so all SMs saturate reading distinct physical KV page ranges; each split writes unnormalized `(m_p, l_p, acc_p)` in FP32. Stage 2 merges across splits using `m_global = max_p(m_p)`, `alpha_p = exp(m_p - m_global)`, `l_final = sum_p(l_p * alpha_p)`, and `out = sum_p(acc_p * alpha_p) / l_final`—mathematically identical to one monolithic online softmax pass.',
        retestQuestion:
          'Why is storing unnormalized `(m_p, l_p, acc_p)` slightly cleaner than storing normalized `(m_p, l_p, acc_p / l_p)` when merging splits in Stage 2?',
      },
    ],
  },
};
