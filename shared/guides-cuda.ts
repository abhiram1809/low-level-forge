import type { ProblemLearningGuide } from './types.ts';

export const GUIDES_CUDA: Record<string, ProblemLearningGuide> = {
  'cuda-vec-add': {
    problemId: 'cuda-vec-add',
    intuition: {
      hookTitle: 'Why Are There Two Threads Numbered Zero?',
      newbieAssumption:
        'If I start eight copies of my code, surely CUDA numbers them 0 through 7. I can use that number to pick an array element.',
      whatActuallyHappens:
        'Each copy is a thread, and CUDA starts threads in groups called blocks. The thread number, threadIdx.x, starts over at zero in every block. The block number is blockIdx.x and the number of threads per block is blockDim.x. In C, a[i] reads the number i places past the start of a, with no automatic check that i is in range.',
      howTheTrickWorks:
        'Case A — With 5 pairs and 2 blocks of 4, using only threadIdx.x gives [0, 1, 2, 3] twice. Both blocks write the same four slots and nobody computes c[4].\n\n' +
        'Case B — Count the threads in earlier blocks first. Block 1 starts at 1 × 4 = 4, so its thread 0 writes c[4] = 5 + 3 = 8. Threads 1, 2 and 3 get 5, 6 and 7. Checking i < 5 before reading gives all five sums exactly once and prevents three out-of-bounds accesses to each array.',
      mentalModelSteps: [
        'Launch enough whole blocks to cover n pairs.',
        'Compute i = blockIdx.x × blockDim.x + threadIdx.x.',
        'Stop if i ≥ n. Otherwise write c[i] = a[i] + b[i].',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Exact block fit (n divisible by threads)',
        kind: 'core',
        input: `a = [2, 5, 1, 8], b = [3, 1, 6, 2], n = 4
Direct launch: 1 block × 4 threads`,
        output: 'c = [5, 6, 7, 10]',
        explanation:
          'Block 0 starts at index 0. Threads 0 and 1 compute 2 + 3 = 5 and 5 + 1 = 6. Threads 2 and 3 compute 1 + 6 = 7 and 8 + 2 = 10. Each thread writes its own slot c[i], so there are no collisions.',
      },
      {
        title: 'Example 2 — Non-multiple length (extra threads guarded)',
        kind: 'edge_case',
        input: `a = [1, 2, 3, 4, 5], b = [9, 8, 7, 6, 3], n = 5
Direct launch: 2 blocks × 4 threads`,
        output: 'c = [10, 10, 10, 10, 8]',
        explanation:
          'Five elements need two blocks of 4 because ceil(5 / 4) = 2. Block 0 computes c[0..3] = [10, 10, 10, 10]. In block 1, thread 0 gets global index 1 × 4 + 0 = 4 and writes c[4] = 5 + 3 = 8. Threads 1 through 3 get indices 5, 6, 7 (>= n) and skip both reads and the write.',
      },
    ],
    thinkAbout: 'What should the launch helper do if n == 0 (empty arrays)?',
  },

  'cuda-coalesced-transpose': {
    problemId: 'cuda-coalesced-transpose',
    intuition: {
      hookTitle: 'Why Give a 32-Column Tile a 33rd Column?',
      newbieAssumption:
        'If 32 threads read 32 different numbers, I’d expect all 32 reads to happen together. How could an unused column help?',
      whatActuallyHappens:
        'Transposing swaps rows and columns, so reading a row directly would scatter the writes across many rows. The threads first copy a square of numbers, called a tile, into fast memory shared by their block so they can read and write whole rows in main memory. This shared memory has 32 banks that can work in parallel. For these four-byte numbers, divide the slot number by 32 and the remainder picks the bank. When a group of 32 threads called a warp requests different slots in one bank, that bank serves them in turns.',
      howTheTrickWorks:
        'Case A — In C, tile[row][col] sits at slot row × width + col. With width 32, column 0 uses slots 0, 32, 64, …, 992. All leave remainder 0, so bank 0 has 32 different numbers to serve.\n\n' +
        'Case B — Give each row one spare slot. Width 33 puts column 0 at 0, 33, 66, …, 1023, which land in banks 0, 1, 2, …, 31. Just 32 × 4 = 128 extra bytes turn 32 rounds of bank service into one for that read.',
      mentalModelSteps: [
        'Copy valid input cells into tile[ty][tx] with 33 slots per row.',
        'Have every thread wait at __syncthreads(), even if it skipped the load.',
        'Swap the block’s row and column and read tile[tx][ty] for valid output cells.',
        'Write adjacent output columns together, using the input height as the output width.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Turn columns into rows',
        kind: 'core',
        input: `in = [[1, 2], [3, 4]], rows = 2, cols = 2
Launch: grid (1, 1), block (32, 32)`,
        output: 'out = [[1, 3], [2, 4]]',
        explanation:
          'Use (x, y) for (column, row). Thread (0, 1) loads 3 from the lower left. After the wait, thread (1, 0) picks up that 3 and writes it to the upper right. The 2 travels the other way, while 1 and 4 stay on the diagonal.',
      },
      {
        title: 'Example 2 — Rectangular matrix transpose (2×3 to 3×2)',
        kind: 'edge_case',
        input: `in = [[2, 4, 6], [1, 3, 5]], rows = 2, cols = 3
Launch: grid (1, 1), block (32, 32)`,
        output: 'out = [[2, 1], [4, 3], [6, 5]]',
        explanation:
          'Thread (2, 0) loads 6 into tile[0][2]. Thread (0, 2) has no input row to load, yet it still reaches __syncthreads(), then reads tile[0][2] and writes 6 to output row 2, col 0. Thread (1, 2) writes 5 beside it. Each output row now has width rows = 2.',
      },
    ],
    thinkAbout: 'Where should the second tile land in `out` if the input matrix has 33 columns?',
  },

  'cuda-warp-reduce': {
    problemId: 'cuda-warp-reduce',
    intuition: {
      hookTitle: 'How Can Five Rounds Add 32 Numbers?',
      newbieAssumption:
        'I’d give each thread one number and have it add directly to the same total. After all, each thread has just one addition to do.',
      whatActuallyHappens:
        'An ordinary update reads the old total, adds a number and writes the result. Two threads can read the same old total and overwrite each other’s work. CUDA groups 32 threads into a warp and calls each position a lane. A shuffle instruction lets one lane read a number held by another lane, so many pairs can add at the same time. An atomic add makes an update indivisible when several blocks finally need the same output.',
      howTheTrickWorks:
        'Case A — Start at 0 with contributions 2 and 5. If both threads read 0, they can write 2 and then 5, leaving 5 instead of 7. Making every update atomic would send 32 updates per full warp to that one address.\n\n' +
        'Case B — Put [2, 5, 1, 4] in lanes 0–3 and zeros elsewhere. Shuffling from 16, 8 and 4 lanes ahead adds zeros to those four lanes. At distance 2, lanes 0 and 1 get 2 + 1 = 3 and 5 + 4 = 9. At distance 1, lane 0 gets 3 + 9 = 12. Five rounds cover all 32 lanes, and combining warp totals leaves just one safe global update per block.',
      mentalModelSteps: [
        'Take your input value or zero and keep every lane participating.',
        'Shuffle and add at distances 16, 8, 4, 2 and 1.',
        'Let lane 0 of each warp save its sum in shared memory, then wait together.',
        'Have the first warp sum those entries with zero padding. Thread 0 calls atomicAdd on out.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Tracing the first four warp lanes',
        kind: 'core',
        input: `in = [2, 5, 1, 4], n = 4, out = [0] initially
Launch: 1 block × 32 threads`,
        output: 'out = [12]',
        explanation:
          'Lanes 4 through 31 load 0, so the first three shuffle rounds (distances 16, 8, 4) add 0 to lanes 0–3. At distance 2, lane 0 gets 2 + 1 = 3 and lane 1 gets 5 + 4 = 9. At distance 1, lane 0 gets 3 + 9 = 12. Warp 0 writes 12 to shared memory and thread 0 atomically adds 12 to out[0].',
      },
      {
        title: 'Example 2 — A whole extra warp past n',
        kind: 'edge_case',
        input: `in = [7, -2, 3, -5, 1], n = 5, out = [10] initially
Launch: 1 block × 64 threads`,
        output: 'out = [14]',
        explanation:
          'Warp 0 reduces 7 − 2 + 3 − 5 + 1 = 4. Warp 1 (threads 32–63) has no in-bounds elements, yet all 32 lanes still participate with 0 and store a warp sum of 0. Warp 0 then reduces [4, 0] and thread 0 atomically adds 4 to the existing 10 in out[0], giving 14.',
      },
    ],
    thinkAbout: 'If two blocks finish together, what could go wrong with an ordinary read followed by a write?',
  },

  'cuda-tiled-gemm': {
    problemId: 'cuda-tiled-gemm',
    intuition: {
      hookTitle: 'How Can 256 Threads Reuse the Same 512 Numbers?',
      newbieAssumption:
        'I’d put one thread on each answer and let it fetch every pair of numbers it needs. Different answers should need different inputs.',
      whatActuallyHappens:
        'To multiply two matrices, pick a row of A and a column of B, multiply matching entries and add the products. Moving one output column right changes the B column but keeps the entire A row. Moving one output row down reuses the B column. A block of threads can copy a small rectangle of each input into shared memory, where all threads in that block can read it. Each thread keeps its own running sum while the block replaces those rectangles.',
      howTheTrickWorks:
        'Case A — For a 2 × 2 product, four threads each read two A values and two B values. That makes 4 × 4 = 16 input reads, including two copies of A’s first row [1, 2].\n\n' +
        'Case B — Load the four A and four B values once. Two threads reuse [1, 2] to get 1 × 4 + 2 × 2 = 8 and 1 × 5 + 2 × 3 = 11. For a full 16 × 16 output tile and 16 products per answer, sharing cuts requested main-memory loads from 256 × 32 = 8,192 to 2 × 256 = 512 before caching.',
      mentalModelSteps: [
        'Choose your output row and column and start a sum at zero.',
        'Load one A and one B entry into shared memory, using zero for missing entries. Wait together.',
        'Add 16 row-by-column products to your sum. Wait again before anyone replaces the tiles.',
        'Repeat until all K pairs are covered, then write only valid outputs.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — 2×2 tiled matrix multiply',
        kind: 'core',
        input: `A = [[1, 2], [3, 1]], B = [[4, 5], [2, 3]]
M = 2, N = 2, K = 2
Launch: grid (1, 1), block (16, 16)`,
        output: 'C = [[8, 11], [14, 18]]',
        explanation:
          'Thread (x=0, y=0) dots shared row [1, 2] with column [4, 2] for 1 × 4 + 2 × 2 = 8. Neighbor (1, 0) reuses the same shared row [1, 2] with [5, 3] for 11. Row 1 dots [3, 1] with both columns for 14 and 18. The remaining 14 padded K slots in the 16×16 tile are 0.',
      },
      {
        title: 'Example 2 — Rectangular product (1×3 by 3×2)',
        kind: 'edge_case',
        input: `A = [[2, 0, 3]], B = [[1, 4], [9, 7], [5, 2]]
M = 1, N = 2, K = 3
Launch: grid (1, 1), block (16, 16)`,
        output: 'C = [[17, 14]]',
        explanation:
          'Thread (0, 2) has no valid output row (`row = 2 >= M`), yet it MUST still load B[2][0] = 5 into shared memory! Thread (0, 0) needs that 5 to compute 2 × 1 + 0 × 9 + 3 × 5 = 17, and thread (1, 0) computes 2 × 4 + 0 × 7 + 3 × 2 = 14. Only those two threads pass the output bounds check and write to C.',
      },
    ],
    thinkAbout: 'When K = 17 requires a second 16-wide tile along K, why must every thread wait at a second __syncthreads() before loading tile 2?',
  },

  'cuda-fused-softmax': {
    problemId: 'cuda-fused-softmax',
    intuition: {
      hookTitle: 'Why Can Two Equal Scores Break Softmax?',
      newbieAssumption:
        'Two equal scores should split the probability exactly in half. I’d just use the formula directly, even if both scores are 1000.',
      whatActuallyHappens:
        'Softmax turns each score into a positive weight with exp, the function that raises e to that score, then divides each weight by their sum. A 32-bit floating-point number has a size limit, and exp(1000) exceeds it. Subtracting the same number from every score divides every weight by the same factor, so the fractions stay the same. Subtract the largest score and the biggest weight becomes exp(0) = 1. If a larger score turns up later, the running total must change to that new scale too.',
      howTheTrickWorks:
        'Case A — For [1000, 1000], both weights overflow to infinity. Infinity divided by infinity gives NaN, the computer’s marker for an undefined result.\n\n' +
        'Case B — Subtract 1000 to get [0, 0]. The weights are [1, 1], so both answers are 1 ÷ 2 = 0.5. If a new score is higher by ln(2), the amount that doubles a weight, halve the old total and add 1. Now the total is 2 × 0.5 + 1 = 2. Keeping just the maximum and total avoids overflow and a separate pass to find the maximum.',
      mentalModelSteps: [
        'Give each block a row and split its columns among the threads.',
        'Track the largest score and the sum of weights relative to it.',
        'Merge pairs by rescaling both sums to the larger maximum before adding. Share the final pair.',
        'Read each score again and write exp(score − maximum) ÷ total.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — One score earns twice the share',
        kind: 'core',
        input: `x = [[0, ln(2), 0, 0]], rows = 1, cols = 4
Launch: 1 block × 32 threads`,
        output: 'y = [[0.2, 0.4, 0.2, 0.2]]',
        explanation:
          'Lane 1 has the best score, ln(2), so its share is exp(0) = 1. Lanes 0, 2 and 3 each get exp(−ln(2)) = 0.5. The other lanes have no scores and add nothing. Dividing [0.5, 1, 0.5, 0.5] by 2.5 gives the four fractions.',
      },
      {
        title: 'Example 2 — Two ties far apart',
        kind: 'edge_case',
        input: `x = [[1000, 1000], [-1000, -1000]], rows = 2, cols = 2
Launch: 2 blocks × 32 threads`,
        output: 'y = [[0.5, 0.5], [0.5, 0.5]]',
        explanation:
          'Block 0 subtracts 1000 from both scores, giving [0, 0]. Block 1 subtracts its own best, −1000, also giving [0, 0]. In each block, lanes 0 and 1 both get exp(0) = 1 and write 1 ÷ 2. Nobody needs to calculate exp(1000).',
      },
    ],
    thinkAbout: 'What happens to lane 0’s first share if it finds a higher score in column 32?',
  },

  'cuda-2d-stencil': {
    problemId: 'cuda-2d-stencil',
    intuition: {
      hookTitle: 'When Is the Next Number in Memory on the Wrong Row?',
      newbieAssumption:
        'If I have the position of a cell in memory, adding one should give me its right neighbor. I’d only worry about running off the end of the array.',
      whatActuallyHappens:
        'The input stores one complete row after another, so cell (x, y) lives at position y × width + x. Adding one at the end of a row lands on the first cell of the next row. This calculation needs the center and its four direct neighbors, with zero for any position outside the image. A block copies a 16 × 16 patch plus four extra strips called a halo into memory its threads share. An edge of that patch can still be in the middle of the image.',
      howTheTrickWorks:
        'Case A — For rows [1, 2, 3] and [4, 5, 6], the 3 sits at position 2. Reading position 2 + 1 gives 4. With center weight 2 and neighbor weight 1, that mistake gives 2 × 3 + 2 + 4 + 0 + 6 = 18.\n\n' +
        'Case B — Check x + 1 = 3 against width 3 first. The right neighbor is zero, so the answer is 2 × 3 + 2 + 0 + 0 + 6 = 14. Sharing also cuts input reads for a full interior patch from 256 × 5 = 1,280 to 256 + 4 × 16 = 320. No diagonal corners are needed.',
      mentalModelSteps: [
        'Copy your center to shared row y + 1 and column x + 1 using local coordinates.',
        'Have edge threads load the four outer strips. Use zero only beyond the image.',
        'Wait for the whole block, then add the values above, below, left and right.',
        'For each valid cell, write the weighted center plus the weighted neighbor sum.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — 2×3 grid with zero-padded borders',
        kind: 'core',
        input: `in = [[1, 2, 3], [4, 5, 6]]
height = 2, width = 3, c_center = 2, c_neighbor = 1
Launch: grid (1, 1), block (16, 16)`,
        output: 'out = [[8, 13, 14], [14, 22, 20]]',
        explanation:
          'Thread (x=1, y=0) sees center 2, north 0 (outside top), south 5, west 1, and east 3 → 2 × 2 + 0 + 5 + 1 + 3 = 13. Thread (1, 1) sees center 5, north 2, south 0, west 4, east 6 → 2 × 5 + 2 + 0 + 4 + 6 = 22. All reads come from the original shared tile.',
      },
      {
        title: 'Example 2 — Single-row 1×4 grid',
        kind: 'edge_case',
        input: `in = [[2, 4, 6, 8]]
height = 1, width = 4, c_center = 0, c_neighbor = 0.5
Launch: grid (1, 1), block (16, 16)`,
        output: 'out = [[2, 4, 6, 3]]',
        explanation:
          'Every north and south neighbor is out of bounds (0). Thread 0 averages west 0 and east 4 → 2. Middle threads compute 0.5 × (2 + 6) = 4 and 0.5 × (4 + 8) = 6. Thread 3 sees east 0 and computes 0.5 × (6 + 0) = 3.',
      },
    ],
    thinkAbout: 'If the image is 17 columns wide, where does block 0’s right halo column come from—zero or real pixels in column 16?',
  },

  'cuda-prefix-scan': {
    problemId: 'cuda-prefix-scan',
    intuition: {
      hookTitle: 'Why Throw Away the Total You Just Computed?',
      newbieAssumption:
        'If every answer depends on the numbers before it, I’d expect each thread to wait for the previous thread to finish.',
      whatActuallyHappens:
        'An exclusive prefix sum gives each position the sum of everything before it. Think of the inputs as lengths of arrays you want to store back to back, and the outputs as their starting positions. Two adjacent groups can add up their own lengths independently. Once you know where a group starts, its left half starts there too and its right half starts after the entire left half. That is why the second pass starts with zero at the top of the tree of sums.',
      howTheTrickWorks:
        'Case A — For [3, 1, 4, 2], computing each start from the previous start gives 0 → 3 → 4 → 8. The last answer waits for every earlier one. A full section of 512 entries would need 511 dependent additions.\n\n' +
        'Case B — Add pairs in parallel to get [4, 6], then 10. Replace 10 with the section start 0. The pairs start at [0, 0 + 4], so their entries start at [0, 0 + 3] and [4, 4 + 4]. The same split handles 512 entries in 9 levels up and 9 down, with independent work at each level.',
      mentalModelSteps: [
        'Have each of 256 threads copy two values into shared memory, filling gaps with zeros.',
        'Add neighboring groups in pairs, waiting between levels until one total remains.',
        'Reset the top to zero. On the way down, give the left half the parent start and the right half that start plus the old left sum.',
        'Wait between levels and write the two starts for any valid input positions.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — 4-element exclusive prefix scan',
        kind: 'core',
        input: `in = [3, 1, 4, 2], n = 4
Launch: 1 block × 256 threads`,
        output: 'out = [0, 3, 4, 8]',
        explanation:
          'Thread 0 loads [3, 1] and thread 1 loads [4, 2]. Up-sweep produces pair sums 4 and 6, then root total 10 (unused slots hold 0). Setting the root to 0 and sweeping down gives pair offsets 0 and 4, so thread 0 writes [0, 0 + 3] and thread 1 writes [4, 4 + 4].',
      },
      {
        title: 'Example 2 — Zero entry and odd-length tail',
        kind: 'edge_case',
        input: `in = [2, 0, 3, 1, 4], n = 5
Launch: 1 block × 256 threads`,
        output: 'out = [0, 2, 2, 5, 6]',
        explanation:
          'Thread 0’s pair [2, 0] sums to 2, so indices 1 and 2 both get prefix sum 2. Thread 1’s pair [3, 1] adds 4 more. Thread 2 loads [4, 0] (padding index 5 with 0), receives offset 2 + 4 = 6, and writes only out[4] = 6 because index 5 >= n.',
      },
    ],
    thinkAbout: 'To scan an array longer than 512 elements across multiple blocks, what single value must block 0 pass to block 1?',
  },

  'cuda-histogram-atomics': {
    problemId: 'cuda-histogram-atomics',
    intuition: {
      hookTitle: 'How Can Two Increments Add Up to One?',
      newbieAssumption:
        'Each thread only adds one to a counter. I’d expect the GPU to keep both additions even if two threads pick the same counter.',
      whatActuallyHappens:
        'A histogram counts how often each value appears, so one byte of input selects one of 256 counters. An ordinary counter update can read, add and write in separate steps. An atomic add guarantees that competing updates to that counter each take effect once. If every block uses the same counter in main memory, all those updates compete at one address. Shared memory gives each block its own set of counters.',
      howTheTrickWorks:
        'Case A — Two threads see byte 7 and both read counter 7 as 0. Each computes 0 + 1 and writes 1. The final count can be 1 even though 7 appeared twice.\n\n' +
        'Case B — Give two blocks [7, 7] and [7, 7, 7]. Atomic adds take their private counters from 0 to 2 and 0 to 3. Each block then adds its count atomically to the global counter. The result is 2 + 3 = 5 with only two global updates instead of five, and no lost increments.',
      mentalModelSteps: [
        'Split the 256 local counters among the threads, clear them and wait.',
        'Read a byte and use atomicAdd to increment its local counter.',
        'Advance by the total thread count across all blocks and repeat while in bounds.',
        'Wait for all local counts, then use one global atomicAdd per nonzero counter in the block.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Two blocks merging into the same bin',
        kind: 'core',
        input: `data = [2, 1, 2, 0, 2, 1], n = 6
global_hist = 256 zeros initially
Launch: 2 blocks × 2 threads`,
        output: 'global_hist = [1, 2, 3, 0, …] (bins 3–255 are all zero)',
        explanation:
          'Total grid stride is 4 threads. Block 0 thread 0 reads indices 0 and 4 (both value 2), and thread 1 reads 1 and 5 (both value 1). Block 1 reads indices 2 (value 2) and 3 (value 0). During flush, block 0 atomically adds 2 and block 1 adds 1 to global_hist[2], totaling 3.',
      },
      {
        title: 'Example 2 — Worst-case contention on bin 255',
        kind: 'edge_case',
        input: `data = [255, 255, 255, 255, 255], n = 5
global_hist = 256 zeros initially
Launch: 1 block × 4 threads`,
        output: 'global_hist = [0, …, 0, 5] (bins 0–254 are all zero)',
        explanation:
          'All four threads atomically increment shared bin 255 once; thread 0 strides forward by 4 to index 4 and increments it a 5th time. After __syncthreads(), thread 3 checks bins 3, 7, ..., 255 and flushes the entire count of 5 in one single global atomicAdd.',
      },
    ],
    thinkAbout: 'What happens on a second kernel call if the caller forgets to zero global_hist before launching again?',
  },

  'cuda-rmsnorm-kernel': {
    problemId: 'cuda-rmsnorm-kernel',
    intuition: {
      hookTitle: 'How Can a Row Average Zero and Still Be Large?',
      newbieAssumption:
        'I’d measure the size of a row by averaging its numbers. If the average is zero, the numbers must already be small.',
      whatActuallyHappens:
        'Positive and negative values cancel in a sum, but their squares are both positive. RMS means square each value, take the mean, then take the square root to return to the original units. This kernel adds a small positive number called eps before the square root so even an all-zero row has a usable divisor. All columns in a row share that divisor, but each has its own final multiplier called a weight. CUDA can read four adjacent numbers together as a float4 when the first byte’s address is a multiple of 16.',
      howTheTrickWorks:
        'Case A — For [1, −1, 2, −2, 2, −2], the ordinary average is 0, so dividing by it fails. Reading two full groups of four would also touch columns 6 and 7 beyond this six-column row.\n\n' +
        'Case B — Read columns 0–3 together and 4–5 individually. The squares sum to 10 + 4 + 4 = 18. With eps = 1 for easy arithmetic, the divisor is √(18 ÷ 6 + 1) = 2. Share its reciprocal 0.5 across all six columns. With weight 3, the last column gives −2 × 0.5 × 3 = −3. One square root serves the row and every read stays in bounds.',
      mentalModelSteps: [
        'Give one block a row. Read aligned groups of four and handle remaining values individually.',
        'Square every value and combine the threads’ sums.',
        'Share one multiplier, 1 ÷ √(sum of squares ÷ cols + eps).',
        'Multiply each original value by that multiplier and its column weight, including the last few columns.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Two aligned float4 loads',
        kind: 'core',
        input: `x = [[2, -2, 0, 0, 2, -2, 2, -2]]
weight = [1, 2, 1, 1, 0.5, 1, 3, 1], cols = 8, eps = 1
Launch: 1 block × 32 threads`,
        output: 'y = [[1, -2, 0, 0, 0.5, -1, 3, -1]]',
        explanation:
          'Thread 0 loads x[0..3] in one float4 (sum of squares = 8) and thread 1 loads x[4..7] (sum of squares = 16). With eps = 1, the divisor is √(24 ÷ 8 + 1) = 2 (inv_rms = 0.5). Column 1 becomes −2 × 0.5 × 2 = −2, and column 6 becomes 2 × 0.5 × 3 = 3.',
      },
      {
        title: 'Example 2 — Non-multiple-of-4 tail columns',
        kind: 'edge_case',
        input: `x = [[1, -1, 2, -2, 2, -2]]
weight = [1, 1, 1, 1, 2, 3], cols = 6, eps = 1
Launch: 1 block × 32 threads`,
        output: 'y = [[0.5, -0.5, 1, -1, 2, -3]]',
        explanation:
          'Thread 0 loads cols 0–3 via float4 (sum of squares = 10). Threads 0 and 1 handle scalar tail cols 4 and 5, adding 4 each. The divisor is √(18 ÷ 6 + 1) = 2, and the tail outputs become 2 × 0.5 × 2 = 2 and −2 × 0.5 × 3 = −3.',
      },
    ],
    thinkAbout: 'What does a positive eps prevent when an entire input row is all zeros?',
  },

  'cuda-quantized-gemv': {
    problemId: 'cuda-quantized-gemv',
    intuition: {
      hookTitle: 'Why Does 0x21 Give You 1 Before 2?',
      newbieAssumption:
        'I’d read 0x21 from left to right and multiply the first input by 2. The order of two numbers in a byte seems obvious.',
      whatActuallyHappens:
        'A byte has eight bits, and each digit after 0x represents four of them. This format packs two weight codes into a byte, putting the earlier column in the low four bits on the right. The operation byte & 0x0F keeps only those bits, while byte >> 4 moves the left digit into their place. Each group of columns supplies a zero code and a scale, so the actual weight is (code − zero) × scale. A group of 32 threads called a warp shares the work of multiplying one weight row by the input vector.',
      howTheTrickWorks:
        'Case A — Take 0x21, zero = 0, scale = 0.5 and inputs [2, 1]. Reading [2, 1] as the codes gives weights [1, 0.5] and the wrong sum 1 × 2 + 0.5 × 1 = 2.5.\n\n' +
        'Case B — Extract 0x21 & 0x0F = 1 and 0x21 >> 4 = 2. The weights are [0.5, 1], so the sum is 0.5 × 2 + 1 × 1 = 2. Decoding as you multiply keeps two weight codes in one byte instead of eight bytes for two 32-bit floats, before counting group metadata.',
      mentalModelSteps: [
        'Assign one warp to each valid row. Within it, thread j reads bytes j, j + 32, j + 64 and so on.',
        'For byte index b, unpack the low and high codes for columns 2b and 2b + 1.',
        'Find the group by dividing 2b by group_size and rounding down. Decode both weights and add their products with x.',
        'Combine the 32 subtotals and let the first thread in the warp write the row sum.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Unpacking low nibble before high nibble',
        kind: 'core',
        input: `w_packed = [[0x21, 0x43]], scales = [[0.5]], zeros = [[0]]
x = [2, 1, 2, 1], M = 1, K = 4, group_size = 4
Launch: 1 block × 32 threads`,
        output: 'y = [7]',
        explanation:
          'Lane 0 unpacks 0x21 as [1, 2], giving weights [0.5, 1] and partial sum 0.5 × 2 + 1 × 1 = 2. Lane 1 unpacks 0x43 as [3, 4], giving [1.5, 2] and partial sum 1.5 × 2 + 2 × 1 = 5. Remaining lanes hold 0, so warp reduction writes 2 + 5 = 7.',
      },
      {
        title: 'Example 2 — Crossing a quantization group boundary',
        kind: 'edge_case',
        input: `w_packed = [[0x87, 0x87]], scales = [[2, 0.5]], zeros = [[8, 6]]
x = [1, 3, 2, 4], M = 1, K = 4, group_size = 2
Launch: 1 block × 32 threads`,
        output: 'y = [3]',
        explanation:
          'Both lanes unpack [7, 8]. Lane 0 (group 0: zero=8, scale=2) decodes [−2, 0] → partial sum −2. Lane 1 (group 1: zero=6, scale=0.5) decodes [0.5, 1] → partial sum 0.5 × 2 + 1 × 4 = 5. Lane 0 writes −2 + 5 = 3.',
      },
    ],
    thinkAbout: 'With two warps per block and three rows, what should the fourth warp do?',
  },

  'cuda-fused-bias-gelu-residual': {
    problemId: 'cuda-fused-bias-gelu-residual',
    intuition: {
      hookTitle: 'Why Store a Number That Only One Thread Will Use?',
      newbieAssumption:
        'I’d run three GPU functions in order, one to add the bias, one for GELU and one to add the residual. The arithmetic seems identical either way.',
      whatActuallyHappens:
        'A GPU function launched across many threads is called a kernel. Each thread here needs one input cell, a number shared by its column called the bias, and a second input at the same cell called the residual. GELU is a smooth function that keeps most of a large positive value and pushes a large negative value toward zero. Separate kernels pass their intermediate results through arrays in GPU memory. In one kernel, the thread can keep both intermediate results in its own fast storage, called registers.',
      howTheTrickWorks:
        'Case A — At row 1, column 1 of a two-column array, index 1 × 2 + 1 = 3. For x[3] = 0 and bias[1] = −1, kernel one stores −1. Kernel two reads it and stores GELU(−1) ≈ −0.158808. Kernel three reads that and adds residual[3] = 4.\n\n' +
        'Case B — One thread computes 0 − 1, applies GELU and adds 4 before writing 3.841192 once. Removing two temporary writes and two reads saves 4 × 4 = 16 bytes of array traffic per cell for 32-bit floats. It also cuts three kernel launches to one.',
      mentalModelSteps: [
        'Find your row and column and check both bounds before reading.',
        'Compute i = row × cols + col and add bias[col] to x[i].',
        'Apply the tanh approximation of GELU to that sum.',
        'Add residual[i] and write out[i] once.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Shared column bias across both rows',
        kind: 'core',
        input: `x = [[0, 1], [-1, 0]], bias = [1, -1]
residual = [[1, 2], [3, 4]], rows = 2, cols = 2
Launch: grid (1, 1), block (2, 2)`,
        output: 'out ≈ [[1.841192, 2], [3, 3.841192]]',
        explanation:
          'Adding the column biases gives [[1, 0], [0, −1]]. Thread (x=0, y=0) gets GELU(1) ≈ 0.841192 and adds 1. Thread (1, 1) gets GELU(−1) ≈ −0.158808 and adds 4. The two zeros pass through as zero, leaving 2 and 3 untouched.',
      },
      {
        title: 'Example 2 — A last block with just one cell',
        kind: 'edge_case',
        input: `x = [[-2, 2, 0, 1, -1]], bias = [0, 0, 0, -1, 1]
residual = [[1, 1, 4, 5, 6]], rows = 1, cols = 5
Launch: grid (2, 1), block (4, 1)`,
        output: 'out ≈ [[0.954598, 2.954598, 4, 5, 6]]',
        explanation:
          'The first two threads add GELU(−2) ≈ −0.045402 and GELU(2) ≈ 1.954598 to their respective ones. Columns 2 and 3 both have a zero score after the bias. In block 1, thread 0 gets −1 + 1 = 0 and writes 6. Its three neighbors skip even the bias read.',
      },
    ],
    thinkAbout: 'If a whole extra row of threads launches, which check keeps it away from the residual?',
  },

  'cuda-cosine-similarity': {
    problemId: 'cuda-cosine-similarity',
    intuition: {
      hookTitle: 'How Can a Worse Match Get a Higher Score?',
      newbieAssumption:
        'I’d multiply corresponding numbers and add them up. Surely the row with the largest sum is the best match.',
      whatActuallyHappens:
        'The sum of matching products is called a dot product. Doubling one row doubles that score even though the row still points in exactly the same direction. A row’s length is the square root of the sum of its squared entries. Cosine similarity divides the dot product by both lengths to remove the effect of size. This kernel adds a small positive eps to the product of the lengths so a zero row gives a defined result.',
      howTheTrickWorks:
        'Case A — Compare [1, 0] with [1, 0] and [3, 4]. The identical row scores 1 × 1 + 0 × 0 = 1, but the other scores 1 × 3 + 0 × 4 = 3. The larger row wins despite pointing in a different direction.\n\n' +
        'Case B — The lengths are 1 and √(9 + 16) = 5. With eps = 0.000001, the two scores are 1 ÷ (1 + eps) ≈ 1 and 3 ÷ (5 + eps) ≈ 0.6. The exact match wins. Computing all three sums together also lets each thread read each input pair just once.',
      mentalModelSteps: [
        'Assign one block to a row pair and split the columns among its threads.',
        'For each pair of numbers a and b, add a × b, a² and b² to separate sums.',
        'Combine all three sums in groups of 32 threads, then have the first group combine the eight group totals.',
        'Have thread 0 divide the dot product by (length A × length B + eps), using a zero product if either length is zero.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — A shared direction and a right turn',
        kind: 'core',
        input: `a = [[3, 4], [1, 0]], b = [[0, 3], [0, 1]]
rows = 2, dim = 2, eps = 1
Launch: 2 blocks × 256 threads`,
        output: 'out = [0.75, 0]',
        explanation:
          'In block 0, threads 0 and 1 contribute matching products 3 × 0 and 4 × 3. The lengths are √25 = 5 and √9 = 3. Using a deliberately large eps for easy arithmetic, thread 0 writes 12 ÷ (5 × 3 + 1) = 0.75. Block 1 gets 1 × 0 + 0 × 1 = 0 for the right turn.',
      },
      {
        title: 'Example 2 — All-zero input vector guarded by eps',
        kind: 'edge_case',
        input: `a = [[0, 0, 0, 0]], b = [[1, -2, 2, 0]]
rows = 1, dim = 4, eps = 0.000001
Launch: 1 block × 256 threads`,
        output: 'out = [0]',
        explanation:
          'Threads 0 through 3 all contribute 0 to the dot product. The squared lengths are 0 and 1 + 4 + 4 + 0 = 9. Thread 0 detects a zero norm, avoids 0/0, and writes 0 ÷ (0 + 0.000001) = 0.',
      },
    ],
    thinkAbout: 'What sign should the output have if two non-zero vectors point in exact opposite directions?',
  },

  'cuda-conv3d-tiled': {
    problemId: 'cuda-conv3d-tiled',
    intuition: {
      hookTitle: 'How Can 512 Threads Load 1,000 Numbers?',
      newbieAssumption:
        'An 8 × 8 × 8 block makes 512 outputs. I’d give it room for 512 inputs and let each thread load one.',
      whatActuallyHappens:
        'Each output multiplies a 3 × 3 × 3 neighborhood by 27 matching filter weights and adds the products. That reaches one cell beyond each face of the block, including the edges and corners where faces meet. Eight output positions therefore need 1 + 8 + 1 = 10 input positions along each axis. The block shares a 10 × 10 × 10 array, laid out with 10 numbers per row and 100 per layer. A thread can load more than one number before it starts computing its output.',
      howTheTrickWorks:
        'Case A — Copy just input positions 0–7 on each axis. The output at (7, 7, 7) also needs (8, 8, 8). If that cell holds 5 and its filter weight is 2, treating the block edge as zero loses 2 × 5 = 10.\n\n' +
        'Case B — Number the shared slots 0–999. Thread 0 fills 0 and 512, thread 487 fills 487 and 999, and thread 488 stops after 488 because 488 + 512 = 1,000. This covers every corner and reduces requested input reads for an interior block from 512 × 27 = 13,824 to 1,000.',
      mentalModelSteps: [
        'Number threads from 0 to 511 with x changing fastest. Load your slot and any slot 512 places later.',
        'Subtract one on each axis to account for the border. Fill only positions outside the full volume with zero.',
        'Wait for all loads, then visit the 27 cells around each valid output.',
        'Multiply by the matching weights in layer, row and column order and write the sum.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Look right and one layer deeper',
        kind: 'core',
        input: `in = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
D = 2, H = 2, W = 2
kernel[13] = kernel[14] = kernel[22] = 1, other 24 entries = 0
Launch: grid (1, 1, 1), block (8, 8, 8)`,
        output: 'out = [[[8, 8], [14, 12]], [[11, 6], [15, 8]]]',
        explanation:
          'Count filter slots from zero. Slot 13 is the center, 14 is one step right and 22 is one layer deeper. Thread (x=0, y=0, z=0) adds 1 + 2 + 5 = 8. Its right neighbor adds 2 + 0 + 6 = 8. In the back layer, thread (0, 1, 1) adds 7 + 8 + 0 = 15.',
      },
      {
        title: 'Example 2 — Corner tap hitting volume boundaries',
        kind: 'edge_case',
        input: `in = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
D = 2, H = 2, W = 2
kernel[26] = 2, other 26 entries = 0
Launch: grid (1, 1, 1), block (8, 8, 8)`,
        output: 'out = [[[16, 0], [0, 0]], [[0, 0], [0, 0]]]',
        explanation:
          'Filter slot 26 looks (+1, +1, +1) — one step right, down, and deeper at once. Thread (0, 0, 0) reads 8 from (1, 1, 1) and writes 2 × 8 = 16. For every other output voxel, stepping (+1, +1, +1) crosses past D=2, H=2, or W=2 into zero padding, so all seven output 0.',
      },
    ],
    thinkAbout: 'If the volume is 9 voxels wide (W = 9), is the shared halo at x = 8 zero-padding or real data from the neighboring block?',
  },

  'cuda-fp8-blockwise-gemm': {
    problemId: 'cuda-fp8-blockwise-gemm',
    intuition: {
      hookTitle: 'How Can the Same FP8 Code Give Two Different Weights?',
      newbieAssumption:
        'I’d convert the tiny numbers to ordinary numbers, do the whole matrix multiplication and multiply the final answer by one scale.',
      whatActuallyHappens:
        'FP8 stores a number in one byte. In the E4M3FN format, one bit gives the sign, four set the size range and three refine the value within that range. For example, the byte written 0x38 represents 1 before scaling. Every group of 16 products uses one scale for its A row and another for its 16 × 16 block of B. The scales multiply every product in that group equally, but they can change for the next group.',
      howTheTrickWorks:
        'Case A — Suppose the first 16 decoded products sum to 3 and the next group sums to 1. The first scale pair multiplies to 0.5 × 2 = 1 and the second to 2 × 2 = 4. Applying the first factor to everything gives (3 + 1) × 1 = 4.\n\n' +
        'Case B — Scale each subtotal while you still know which group it belongs to. The result is 3 × 1 + 1 × 4 = 7. Keeping both input tiles as bytes until use also shrinks their shared storage from 2 × 256 × 4 = 2,048 bytes to 512 bytes, excluding the scales.',
      mentalModelSteps: [
        'Load two 16 × 16 byte tiles, the A row scales and the B tile scale. Fill missing entries with zero and wait.',
        'Decode matching A and B bytes and sum 16 products using 32-bit floats.',
        'Multiply that subtotal by both current scales, add it to your running answer and wait before reusing the tiles.',
        'After the last group, write your answer if its row and column exist.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Two rows with different FP32 block scales',
        kind: 'core',
        input: `A_fp8 = [[0x38, 0x40], [0xB8, 0x38]]
B_fp8 = [[0x40, 0x38], [0x38, 0xB8]]
A_scales = [[0.5], [2]], B_scales = [[2]]
M = 2, N = 2, K = 2
Launch: grid (1, 1), block (16, 16)`,
        output: 'C = [[4, -1], [-4, -8]]',
        explanation:
          'E4M3FN decodes 0x38 as 1, 0x40 as 2, and 0xB8 as −1. Thread (x=0, y=0) sums 1 × 2 + 2 × 1 = 4, and row 0’s combined scale is 0.5 × 2 = 1 so [4, −1] stays unchanged. Row 1 has raw subtotals [−1, −2] multiplied by combined scale 2 × 2 = 4, giving [−4, −8].',
      },
      {
        title: 'Example 2 — Second K-block with a subnormal FP8 value',
        kind: 'edge_case',
        input: `A_fp8 = [[0x38, 0x40, 14 copies of 0x00, 0x01]]
B_fp8 = 17 rows of [0x38]
A_scales = [[2, 256]], B_scales = [[0.5], [2]]
M = 1, N = 1, K = 17
Launch: grid (1, 1), block (16, 16)`,
        output: 'C = [[4]]',
        explanation:
          'On K-tile 0 (cols 0–15), thread (0, 0) sums 1 + 2 = 3 and scales by 2 × 0.5 = 1 → acc = 3. On K-tile 1 (col 16), subnormal 0x01 decodes to 1/512; multiplying by K-tile 1’s scales 256 × 2 gives (1/512) × 512 = 1, so the final total is 3 + 1 = 4.',
      },
    ],
    thinkAbout: 'If B has a seventeenth column, which scale should its new block pick up?',
  },

  'cuda-causal-flash-attention': {
    problemId: 'cuda-causal-flash-attention',
    intuition: {
      hookTitle: 'How Can Attention Forget Scores Before It Knows the Average?',
      newbieAssumption:
        'I’d save every score until I knew how much weight to give it. A better match near the end could change every earlier weight.',
      whatActuallyHappens:
        'Each position has three rows of numbers called its query Q, key K and value V. Score a key by multiplying matching query and key entries, adding them up and multiplying by the supplied scale. Causal attention gives future keys zero weight and each allowed key a weight of exp(score − highest allowed score), where exp raises e to that power. The answer is the sum of the weighted values divided by the sum of their weights. A new high score shrinks every old weight by the same factor, so the thread can rescale both sums without keeping old scores.',
      howTheTrickWorks:
        'Case A — With 4 positions, a full score table takes 4 × 4 = 16 slots. Counting from zero, query 2 can use only keys 0, 1 and 2. Suppose their scores are 0, 0 and ln(2), giving relative weights 1, 1 and 2. Setting the future score to 0 gives it weight 1 too, since exp(0) = 1. For values [2, 4, 6, 8], that leaks the 8 into the answer, giving (2 + 4 + 12 + 8) ÷ 5 = 5.2.\n\n' +
        'Case B — Skip key 3. The first two keys give a weighted sum of 2 + 4 = 6 and weight total 2. When key 2 raises the maximum by ln(2), both old weights halve. Add value 6 with the new highest weight of 1 to get (6 × 0.5 + 6) ÷ (2 × 0.5 + 1) = 4. At 4,096 positions, discarding each finished group of keys avoids a 4,096² × 4-byte score table, saving 64 MiB per head.',
      mentalModelSteps: [
        'Give each thread one query. Share groups of 16 keys and values, stopping when the next group lies beyond every query in the block.',
        'Ignore missing keys and any key whose position exceeds your query’s position.',
        'When the maximum rises, multiply the weight total and all 32 weighted sums by exp(old maximum − new maximum). Add the new contributions.',
        'Wait together before loading the next group. At the end, divide each weighted sum by the total weight.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Four tokens with causal masking',
        kind: 'core',
        input: `r(v) means the 32-number row [v, 0, …, 0] with 31 zeros.
Q = [r(1), r(1), r(1), r(1)]
K = [r(0), r(0), r(0), r(0)]
V = [r(2), r(4), r(6), r(8)]
seq_len = 4, scale = 1
Launch: 1 block × 16 threads`,
        output: 'O = [r(2), r(3), r(4), r(5)]',
        explanation:
          'Every allowed score is 0, so each allowed key gets weight 1. Query 0 sees only V[0]=2. Query 1 averages [2, 4] → 3. Query 2 averages [2, 4, 6] → 4, and query 3 averages [2, 4, 6, 8] → 5. Threads 4–15 are out of bounds and skipped.',
      },
      {
        title: 'Example 2 — Higher score arriving in the second KV tile',
        kind: 'edge_case',
        input: `r(v) means [v, 0, …, 0] with 31 zeros.
Q = 17 copies of r(1)
K = 16 copies of r(0), then r(ln(2))
V = 16 copies of r(1), then r(10)
seq_len = 17, scale = 1
Launch: 2 blocks × 16 threads`,
        output: 'O = [16 copies of r(1), then r(2)]',
        explanation:
          'Block 0 (queries 0–15) skips KV tile 1 entirely because key 16 exceeds its max query 15. In block 1, query 16 gets weight total 16 and weighted sum 16 from KV tile 0. In KV tile 1, key 16 raises max to ln(2), scaling both old totals by exp(−ln(2)) = 0.5 to 8 and 8, then adds weight 1 and value 10 → (8 + 10) ÷ (8 + 1) = 2.',
      },
    ],
    thinkAbout: 'If KV tile 1 held keys 16 and 17, which of them may query 16 attend to under causal masking?',
  },
};
