import type { SocraticProblemBlueprint } from './types.ts';

export const EXTRA_SYS_SOCRATIC: Record<string, SocraticProblemBlueprint> = {
  // ===========================================================================
  // 1. math-welford-variance
  // ===========================================================================
  'math-welford-variance': {
    problemId: 'math-welford-variance',
    topicTitle: "Welford's Single-Pass Variance & Chan's Parallel Merge",
    coreMentalModel:
      'Maintaining centered running moments (count, mean, M2) eliminates catastrophic cancellation from giant offsets and forms an associative monoid for parallel tree reductions.',
    subskills: [
      {
        id: 'catastrophic-cancellation',
        name: 'Catastrophic Cancellation in Naive Variance',
        shortGoal: 'Diagnose why E[X²] - E[X]² loses digits under large constant offsets.',
        diagnosticProbe: {
          id: 'mwv-cc-diag',
          kind: 'diagnostic',
          question:
            'Why does computing variance via `sum(x*x)/n - (sum(x)/n)**2` fail catastrophically on `[1e9 + 1, 1e9 + 2, 1e9 + 3]` in IEEE 754 float64?',
          expectedConcepts: ['cancellation', 'precision', 'mantissa', '1e18', 'subtract', 'rounding'],
          contradictionProbe:
            'With 53 bits (~15–17 decimal digits) of significand, how large is 1 ULP around `1e18` compared to the true variance of `2/3`?',
          devilsAdvocateFollowup:
            'Could you fix the naive formula simply by computing the sum in sorted order without subtracting a shift?',
          directExplanation:
            'Squaring `1e9` produces `1e18`, where 64-bit floating-point spacing (ULP) is ~128. Subtracting two nearly equal `1e18` sums cancels the leading 17+ digits and leaves pure rounding noise (even negative variance).',
          retestQuestion:
            'At roughly what constant offset `c` does naive float64 variance of `c + N(0, 1)` lose ALL significant digits of the variance?',
        },
        drills: [
          {
            id: 'mwv-cc-d1',
            kind: 'predict',
            question:
              'If you shift every element by a constant `c = 1e9`, which exact error term changes between the naive formula and a mean-centered formula?',
            expectedConcepts: ['shift', 'mean', 'c^2', 'invariant', 'epsilon', 'centered'],
            contradictionProbe:
              'In `(x - mean)²`, does adding `c` to both `x` and `mean` grow the squared magnitude to `O(c²)`?',
            devilsAdvocateFollowup:
              'What happens to the naive formula if `x` is stored in float32 instead of float64 at an offset of just `1e4`?',
            directExplanation:
              'The naive formula grows intermediate terms to `O(c²)`, multiplying machine epsilon by `c²` during cancellation. Centering around the mean removes `c` before squaring, keeping error proportional to the true variance instead of `c²`.',
            retestQuestion:
              'Why can naive float64 variance occasionally return a strictly negative number for constant inputs?',
          },
          {
            id: 'mwv-cc-d2',
            kind: 'find_flaw',
            question:
              'An engineer subtracts `x[0]` from every sample instead of using Welford—what single extreme input breaks the subtract-first-element trick?',
            expectedConcepts: ['outlier', 'first element', 'x[0]', 'cancellation', 'spike', 'magnitude'],
            contradictionProbe:
              'Suppose `x[0] = 1e12` and the remaining million samples cluster tightly around `100.0 ± 1.0`—what magnitude do the shifted values have?',
            devilsAdvocateFollowup:
              'When `x` is guaranteed stationary with no outliers, is subtracting `x[0]` mathematically exact in variance?',
            directExplanation:
              'If `x[0]` is a massive outlier, every shifted value `x[i] - x[0]` inherits that giant offset and reintroduces catastrophic cancellation. Welford tracks the live running mean so a single bad initial sample decays as `1/k`.',
            retestQuestion:
              'How quickly does the bias of a single outlier at `x[0]` fade inside Welford’s running mean after `k` normal samples?',
          },
        ],
      },
      {
        id: 'welford-recurrence',
        name: "Welford's Two-Delta Update Invariant",
        shortGoal: 'Derive and apply pre-update delta and post-update delta2 to guarantee M2 >= 0.',
        diagnosticProbe: {
          id: 'mwv-wr-diag',
          kind: 'diagnostic',
          question:
            'In Welford’s update `m2 += delta * delta2`, why must `delta2` be computed with the NEW mean instead of squaring the old `delta`?',
          expectedConcepts: ['delta2', 'new mean', 'old mean', 'cross term', 'non-negative', 'exact'],
          contradictionProbe:
            'On a two-element stream `[0.0, 2.0]`, what does `m2 += delta * delta` give versus `m2 += delta * delta2`?',
          devilsAdvocateFollowup:
            'Why does multiplying `delta = x - μ_old` and `delta2 = x - μ_new` guarantee the product can never be negative?',
          directExplanation:
            'Updating `μ` shifts the reference point toward `x` by `delta / k`, so `delta2 = (1 - 1/k) * delta` always shares the exact same sign as `delta`. Algebraic expansion shows `M2_k = M2_{k-1} + delta * delta2` cancels the mean-shift cross term exactly.',
          retestQuestion:
            'Trace `(count, mean, m2)` step by step for the stream `[10, 12, 14]`—what value does `m2` hold after each element?',
        },
        drills: [
          {
            id: 'mwv-wr-d1',
            kind: 'find_flaw',
            question:
              'What happens if a developer computes `delta2 = x - mean` BEFORE executing `mean += delta / count`?',
            expectedConcepts: ['overestimate', 'delta^2', 'old mean', 'wrong', 'missing factor'],
            contradictionProbe:
              'For `[0, 10]`, true `M2` is `50.0`—what does squaring the pre-update `delta = 10` yield instead?',
            devilsAdvocateFollowup:
              'For a stream of 1,000,000 samples, does that bug stay tiny or accumulate error on every step?',
            directExplanation:
              'Using the old mean twice computes `delta²` instead of `((k - 1)/k) * delta²`, systematically inflating `M2`—especially on early samples (giving `100` instead of `50` on `[0, 10]`).',
            retestQuestion:
              'Rewrite `delta * delta2` algebraically in terms of `delta` and `count` without referencing `delta2`?',
          },
          {
            id: 'mwv-wr-d2',
            kind: 'apply',
            question:
              'If you feed `1e9 + 1.0` one hundred times into Welford’s algorithm, why is `m2` guaranteed to stay exact `0.0`?',
            expectedConcepts: ['delta == 0', 'mean', 'exact', 'constant', 'division'],
            contradictionProbe:
              'Once `count == 1`, what is `mean`, and what does `delta = x - mean` equal on step 2?',
            devilsAdvocateFollowup:
              'What if instead of `mean += (x - mean) / count` you wrote `mean = (mean * (count - 1) + x) / count`?',
            directExplanation:
              'Because `mean` immediately equals `x` after step 1, `delta = x - mean` is identically `0.0` on every subsequent step, so neither `mean` nor `m2` changes. The `(mean * (k-1) + x) / k` form risks intermediate rounding drift and overflow.',
            retestQuestion:
              'Why is `mean += (x - mean) / count` safer than `mean = (mean * (count - 1) + x) / count` when `x` is close to float64 max?',
          },
        ],
      },
      {
        id: 'chan-parallel-merge',
        name: "Chan's Associative Parallel Merge",
        shortGoal: 'Combine arbitrary shard summaries (n, μ, M2) in parallel trees without revisiting data.',
        diagnosticProbe: {
          id: 'mwv-cm-diag',
          kind: 'diagnostic',
          question:
            'When merging two shards `(n1, μ1, M2_1)` and `(n2, μ2, M2_2)`, what does the extra term `(μ2 - μ1)² * (n1 * n2 / (n1 + n2))` physically represent?',
          expectedConcepts: ['between', 'variance', 'shift', 'cross term', 'centroid', 'anova'],
          contradictionProbe:
            'If shard A is `[0, 0]` (`M2=0`) and shard B is `[10, 10]` (`M2=0`), is the variance of the combined dataset zero?',
          devilsAdvocateFollowup:
            'Check your formula on `n1 = 1` vs `n2 = k - 1`—does Chan’s merge collapse identically to Welford’s single-element update?',
          directExplanation:
            'By the law of total variance, total sum-of-squares equals within-group sum-of-squares (`M2_1 + M2_2`) plus between-group sum-of-squares (`delta² * n1*n2/(n1+n2)`), capturing the dispersion caused by differing shard means.',
          retestQuestion:
            'For shard A = `(2, 0, 0)` and shard B = `(2, 10, 0)`, what exact `(n, mean, m2)` does `chan_merge(A, B)` return?',
        },
        drills: [
          {
            id: 'mwv-cm-d1',
            kind: 'explain_why',
            question:
              'Why should `chan_merge` compute `mean = mean1 + delta * (n2 / n)` instead of `(n1 * mean1 + n2 * mean2) / n`?',
            expectedConcepts: ['overflow', 'drift', 'bounded', 'cancellation', 'delta', 'small'],
            contradictionProbe:
              'If `mean1 == mean2 == 1e9`, what intermediate product does `n1 * mean1 + n2 * mean2` form before dividing by `n`?',
            devilsAdvocateFollowup:
              'Is `mean1 + delta * (n2 / n)` symmetric if you swap shards A and B when `n2 >> n1`?',
            directExplanation:
              '`mean1 + delta * (n2 / n)` keeps the update proportional to the small difference `delta`, avoiding giant `n * mean` products and preserving `mean == mean1` identically when both shard means match.',
            retestQuestion:
              'When `n1` is 1,000,000 and `n2` is 3, which ordering minimizes rounding error in `mean1 + (mean2 - mean1) * (n2 / n)`?',
          },
          {
            id: 'mwv-cm-d2',
            kind: 'apply',
            question:
              'Why must `(0, 0.0, 0.0)` be handled explicitly as a branch at the top of `chan_merge`?',
            expectedConcepts: ['division by zero', 'identity', 'empty', 'zero', 'monoid', 'warp'],
            contradictionProbe:
              'If both `n1 == 0` and `n2 == 0`, what does `delta * (n2 / (n1 + n2))` evaluate to?',
            devilsAdvocateFollowup:
              'In a CUDA warp reduction where tail lanes are masked off with `(0, 0.0, 0.0)`, what happens without the empty-identity guard?',
            directExplanation:
              'Without returning the other tuple when `n1 == 0` or `n2 == 0`, `n = n1 + n2` can be zero and trigger division by zero (`NaN`), breaking the monoid identity needed for masked GPU warp/tree reductions.',
            retestQuestion:
              'Prove that `chan_merge` is commutative and associative (up to rounding) for any non-empty partitions of a dataset?',
          },
        ],
      },
      {
        id: 'ddof-and-edge-cases',
        name: 'Bessel Correction (ddof) & Stream Guards',
        shortGoal: 'Separate M2 accumulation from variance finalization and guard invalid degrees of freedom.',
        diagnosticProbe: {
          id: 'mwv-de-diag',
          kind: 'diagnostic',
          question:
            'Why do Welford and Chan store the unnormalized `m2` instead of storing variance directly inside the streaming state?',
          expectedConcepts: ['m2', 'sum of squares', 'ddof', 'merge', 'divide', 'bessel'],
          contradictionProbe:
            'If you tried to divide by `n - 1` during the loop, what happens at `count == 1` and when you later merge two shards?',
            devilsAdvocateFollowup:
              'Wait—could you reconstruct `m2` from `(count, mean, sample_var)` during a merge, and why would that lose accuracy?',
          directExplanation:
            'Storing raw `m2` avoids premature division, works identically for `count == 1`, cleanly supports both population (`ddof=0`) and sample (`ddof=1`) variance at finalization time, and plugs directly into Chan’s merge.',
          retestQuestion:
            'Why does dividing by `count - 1` (Bessel’s correction) produce an unbiased variance estimate for i.i.d. samples?',
        },
        drills: [
          {
            id: 'mwv-de-d1',
            kind: 'predict',
            question:
              'What exact guard condition must `variance_from_stats(stats, ddof)` enforce to prevent both division by zero and negative variance?',
            expectedConcepts: ['count <= ddof', 'valueerror', 'zero', 'negative', 'denominator', 'guard'],
            contradictionProbe:
              'What happens if `count == 1` and `ddof == 2` if you only checked `count == ddof`?',
            devilsAdvocateFollowup:
              'Should `variance_from_stats((1, 5.0, 0.0), ddof=1)` return `0.0` or raise `ValueError`?',
            directExplanation:
              'Checking `if count <= ddof: raise ValueError(...)` rejects both undefined zero denominators (`count == ddof`) and impossible negative denominators (`count < ddof`). A single sample has zero degrees of freedom for estimating sample variance.',
            retestQuestion:
              'For a dataset of length `n = 5`, what is the exact ratio between sample variance (`ddof=1`) and population variance (`ddof=0`)?',
          },
          {
            id: 'mwv-de-d2',
            kind: 'apply',
            question:
              'When using Welford inside a PyTorch/CUDA LayerNorm kernel, why is computing `mean` and `var` simultaneously in one pass faster than two passes?',
            expectedConcepts: ['bandwidth', 'memory', 'single pass', 'hbm', 'reads', 'latency'],
            contradictionProbe:
              'In a memory-bound kernel, how many times does two-pass LayerNorm read the input row from DRAM compared to one-pass Welford?',
            devilsAdvocateFollowup:
              'When the entire row already fits inside registers/SRAM, does Welford still beat two-pass numerically?',
            directExplanation:
              'A single-pass Welford+Chan reduction reads the row from HBM once instead of twice (cutting global memory traffic in half), while preserving numerical stability even under large activation offsets.',
            retestQuestion:
              'How would you extend `(count, mean, m2)` to compute streaming covariance between two features `x` and `y` in a single pass?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'mwv-final-1',
        kind: 'final_integrative',
        question:
          'You shard 100 million high-price tick observations around `1e9` across 32 GPU warps—design the exact per-thread, warp-shuffle, and host reduction pipeline using Welford and Chan so zero precision is lost?',
        expectedConcepts: ['welford', 'chan_merge', 'shfl', 'identity', 'm2', 'ddof', 'cancellation'],
        contradictionProbe:
          'What state tuple must each lane exchange across `__shfl_down_sync` to preserve associativity without re-reading global memory?',
        devilsAdvocateFollowup:
          'If each thread processes a skewed time window with very different means, does Chan’s merge stay accurate when combining thread states?',
        directExplanation:
          'Each thread runs single-pass Welford locally over its strided slice producing `(n, mean, m2)`. Lanes exchange all three fields via `__shfl_down_sync` (padding inactive lanes with `(0, 0, 0)`) and fold using Chan’s merge across warp and block levels before finalizing `m2 / (n - ddof)` once on the host.',
        retestQuestion:
          'Why does keeping `m2` in fp64 (or shifted fp32) during Chan’s merge matter when merging two shards whose counts differ by 1000×?',
      },
      {
        id: 'mwv-final-2',
        kind: 'final_integrative',
        question:
          'Explain how the `chan_merge` cross term unifies both Welford’s online update and parallel ANOVA variance decomposition into a single mathematical formula?',
        expectedConcepts: ['n2 = 1', 'delta', 'within', 'between', 'monoid', 'associative'],
        contradictionProbe:
          'Substitute `n1 = k - 1`, `n2 = 1`, `mean2 = x_k`, and `m2_2 = 0` into Chan’s formula—what does `mean` and `m2` simplify to?',
        devilsAdvocateFollowup:
          'Wait—when `n1` is huge and `n2 = 1`, is `delta² * (k-1)/k` algebraically equal to Welford’s `delta * delta2`?',
        directExplanation:
          'Setting `n2 = 1, m2_2 = 0, mean2 = x_k` turns Chan’s mean update into `μ + (x_k - μ)/k` and the cross term into `δ² (k-1)/k = δ(x_k - μ_new)`—literally Welford’s recurrence. More generally, it sums within-group M2 plus between-group M2 for any partition.',
        retestQuestion:
          'Does Chan’s formula also generalize to merge higher moments like skewness (`M3`) and kurtosis (`M4`) in a single pass?',
      },
    ],
  },

  // ===========================================================================
  // 2. math-cholesky-spd
  // ===========================================================================
  'math-cholesky-spd': {
    problemId: 'math-cholesky-spd',
    topicTitle: 'Cholesky Decomposition A = L Lᵀ & Correlated Sampling',
    coreMentalModel:
      'Every symmetric positive-definite matrix admits a unique lower-triangular square root L with strictly positive diagonal pivots, enabling O(n²) triangular solves and exact covariance-preserving linear transforms.',
    subskills: [
      {
        id: 'spd-definition',
        name: 'SPD Requirements & Failure Detection',
        shortGoal: 'Verify symmetry and strict positive definiteness through positive Cholesky pivots.',
        diagnosticProbe: {
          id: 'mcs-sd-diag',
          kind: 'diagnostic',
          question:
            'What exact condition guarantees a real symmetric matrix `A` has a unique lower-triangular Cholesky factor `L` with strictly positive diagonal entries?',
          expectedConcepts: ['positive definite', 'eigenvalues', 'symmetric', 'x^t a x > 0', 'pivot', 'unique'],
          contradictionProbe:
            'Can a matrix with all positive diagonal entries like `[[1, 2], [2, 1]]` fail Cholesky factorization?',
          devilsAdvocateFollowup:
            'Why does a positive semi-definite matrix like `[[1, 1], [1, 1]]` cause a division-by-zero problem inside standard Cholesky?',
          directExplanation:
            'A real symmetric matrix has a unique Cholesky factor `A = L Lᵀ` with `L[i][i] > 0` if and only if it is strictly positive definite (`xᵀ A x > 0` for all nonzero `x`, equivalently all eigenvalues > 0). Positive semi-definite matrices hit a zero pivot.',
          retestQuestion:
            'For `[[1, 2], [2, 1]]`, at which exact diagonal index does `A[i][i] - sum(L[i][k]²)` turn negative?',
        },
        drills: [
          {
            id: 'mcs-sd-d1',
            kind: 'find_flaw',
            question:
              'A developer skips checking symmetry because `cholesky(A)` only reads the lower triangle `j <= i`—why can that silently produce a bogus factor `L`?',
            expectedConcepts: ['upper triangle', 'asymmetric', 'silent', 'wrong', 'ignore', 'validation'],
            contradictionProbe:
              'If `A = [[4, 999], [0, 4]]`, what does a loop over `j <= i` compute for `L` and does `L @ Lᵀ` equal `A`?',
            devilsAdvocateFollowup:
              'In production linear algebra libraries like LAPACK `dpotrf`, why do callers specify `UPLO="L"` instead of validating symmetry inside the kernel?',
            directExplanation:
              'Reading only the lower triangle silently ignores differing upper entries, returning `L` whose product `L Lᵀ` matches the symmetrized lower triangle rather than the input `A`. Checking `abs(A[i][j] - A[j][i]) <= 1e-9` catches asymmetric inputs early.',
            retestQuestion:
              'Why is testing `A[i][i] <= 0` up front insufficient to guarantee a symmetric matrix is positive definite?',
          },
          {
            id: 'mcs-sd-d2',
            kind: 'predict',
            question:
              'What is the standard numerical remedy when an empirical sample covariance matrix `Σ` fails Cholesky by hitting a tiny negative pivot like `-1e-12`?',
            expectedConcepts: ['jitter', 'ridge', 'regulariz', 'diagonal', 'epsilon', 'shrinkage'],
            contradictionProbe:
              'How does adding `λ I` with small positive `λ` shift every eigenvalue of `Σ`?',
            devilsAdvocateFollowup:
              'What happens to the correlation structure if you make the diagonal jitter `λ` too large?',
            directExplanation:
              'Adding a small positive diagonal jitter `Σ + λ I` (or Ledoit-Wolf shrinkage) shifts all eigenvalues up by `λ`, restoring strict positive definiteness without altering eigenvectors. Overly large `λ` biases variances upward and shrinks correlations toward zero.',
            retestQuestion:
              'When an empirical covariance matrix is built from `T < n` observations across `n` assets, why is Cholesky mathematically guaranteed to fail without regularization?',
          },
        ],
      },
      {
        id: 'banachiewicz-recurrence',
        name: 'Cholesky-Banachiewicz Row Recurrence',
        shortGoal: 'Derive diagonal and off-diagonal entries of L and explain its n³/3 complexity.',
        diagnosticProbe: {
          id: 'mcs-br-diag',
          kind: 'diagnostic',
          question:
            'By expanding `(L Lᵀ)[i][j] = A[i][j]`, why does row `i` of `L` depend only on earlier entries in rows `0..i`?',
          expectedConcepts: ['lower triangular', 'dot product', 'previous', 'causal', 'diagonal', 'row'],
          contradictionProbe:
            'Since `L[i][k] = 0` for all `k > i`, where does the sum `sum_k L[i][k] * L[j][k]` terminate when `j <= i`?',
          devilsAdvocateFollowup:
            'Why does Cholesky require roughly half the flops (`n³/3`) of full LU factorization (`2n³/3`)?',
          directExplanation:
            'Zero upper entries truncate the dot product to `k = 0..j`, letting every `L[i][j]` (`j < i`) and `L[i][i]` be solved immediately from already-computed entries. Symmetry eliminates storing/factoring the upper half, halving flops to `n³/3`.',
          retestQuestion:
            'Compute `L` by hand for `A = [[4, 6], [6, 25]]` and verify `L[1][1]`?',
        },
        drills: [
          {
            id: 'mcs-br-d1',
            kind: 'find_flaw',
            question:
              'In the off-diagonal formula `L[i][j] = (A[i][j] - s) / L[j][j]`, what happens if someone accidentally divides by `L[i][i]` instead of `L[j][j]`?',
            expectedConcepts: ['not computed', 'zero', 'wrong divisor', 'transpose', 'j < i'],
            contradictionProbe:
              'While looping `j` from `0` to `i`, has `L[i][i]` even been computed yet when `j < i`?',
            devilsAdvocateFollowup:
              'Even if `L[i][i]` were known, why does `(L Lᵀ)[i][j]` isolate `L[i][j]` multiplied by `L[j][j]` specifically?',
            directExplanation:
              'For `j < i`, the final term of `sum_{k=0}^{j} L[i][k] L[j][k]` is `L[i][j] * L[j][j]`, so isolating `L[i][j]` requires dividing by `L[j][j]`. Moreover, `L[i][i]` is still `0.0` at that point in the loop.',
            retestQuestion:
              'Why is it impossible for `L[j][j]` to be zero during the off-diagonal division once previous rows succeeded?',
          },
          {
            id: 'mcs-br-d2',
            kind: 'explain_why',
            question:
              'Why is Cholesky factorization numerically stable without requiring partial row pivoting like LU?',
            expectedConcepts: ['bounded', 'norm', 'diagonal', 'growth', 'sum of squares', 'pivot'],
            contradictionProbe:
              'From `sum_{k=0}^{i} L[i][k]² = A[i][i]`, what upper bound does every entry `|L[i][k]|` automatically obey?',
            devilsAdvocateFollowup:
              'Does that entry bound prevent Cholesky from losing accuracy when the condition number `κ(A)` is `1e16`?',
            directExplanation:
              'Because the squared norm of row `i` of `L` equals `A[i][i]`, every entry satisfies `|L[i][k]| <= √A[i][i]`. Element growth is impossible (growth factor = 1), so no pivoting is needed, though severe ill-conditioning `κ(A)` still amplifies rounding error.',
            retestQuestion:
              'How does the condition number of `L` relate to the condition number of `A = L Lᵀ`?',
          },
        ],
      },
      {
        id: 'triangular-solve',
        name: 'Forward & Backward Triangular Solve',
        shortGoal: 'Solve L Lᵀ x = b in O(n²) while transposing indices correctly.',
        diagnosticProbe: {
          id: 'mcs-ts-diag',
          kind: 'diagnostic',
          question:
            'After factoring `A = L Lᵀ`, what two sequential triangular systems do you solve to recover `x` in `A x = b`, and what is the cost per new right-hand side `b`?',
          expectedConcepts: ['forward', 'backward', 'l y = b', 'l^t x = y', 'o(n^2)', 'reuse'],
          contradictionProbe:
            'If you already know `y` satisfying `L y = b`, substituting `y = Lᵀ x` turns `L Lᵀ x = b` into what equation?',
          devilsAdvocateFollowup:
            'Why is computing `A⁻¹` explicitly and multiplying `A⁻¹ @ b` both slower and less accurate than forward/backward substitution?',
          directExplanation:
            'First solve `L y = b` top-to-bottom via forward substitution, then solve `Lᵀ x = y` bottom-to-top via backward substitution. Each right-hand side reuses `L` in only `O(n²)` (`2n²` flops) instead of inverting `A`.',
          retestQuestion:
            'In backward substitution for `Lᵀ x = y`, why must the sum read `L[k][i]` instead of `L[i][k]` for `k > i`?',
        },
        drills: [
          {
            id: 'mcs-ts-d1',
            kind: 'find_flaw',
            question:
              'In backward substitution, someone loops `i` from `0` to `n - 1` instead of `n - 1` down to `0`—why does that fail immediately?',
            expectedConcepts: ['dependency', 'uncomputed', 'reverse', 'upper triangular', 'zero', 'order'],
            contradictionProbe:
              'Because `Lᵀ` is upper triangular, which components of `x` does row `i` of `Lᵀ x = y` depend on?',
            devilsAdvocateFollowup:
              'What happens on row `i = 0` specifically if `x[1..n-1]` are still initialized to `0.0`?',
            directExplanation:
              'Row `i` of `Lᵀ x = y` requires `x[i+1 .. n-1]`, which are still uncomputed zeros if you walk forward. You must walk backward from `n - 1` down to `0` so every dependency is already solved.',
            retestQuestion:
              'How many floating-point operations do forward and backward substitution combined perform on an `n × n` factor `L`?',
          },
          {
            id: 'mcs-ts-d2',
            kind: 'apply',
            question:
              'How can you reuse the Cholesky factor `L` of `A` to compute `log(det(A))` in `O(n)` time without ever overflowing?',
            expectedConcepts: ['log', 'diagonal', 'trace', '2 * sum', 'determinant', 'overflow'],
            contradictionProbe:
              'Since `det(A) = det(L) * det(Lᵀ) = det(L)²` and `L` is triangular, what is `det(L)`?',
            devilsAdvocateFollowup:
              'Why is `2 * sum(log(L[i][i]))` far safer than `log(prod(L[i][i]) ** 2)` for a 500×500 covariance matrix?',
            directExplanation:
              'Because `det(L) = ∏ L[i][i]`, taking logs gives `log(det(A)) = 2 * sum(log(L[i][i]))` in `O(n)` time, avoiding overflow/underflow from multiplying hundreds of diagonal entries directly.',
            retestQuestion:
              'Where does `log(det(Σ))` appear inside the multivariate Gaussian log-likelihood formula?',
          },
        ],
      },
      {
        id: 'correlated-sampling',
        name: 'Correlated Gaussian Sampling via L z',
        shortGoal: 'Verify Cov(L z) = Σ and distinguish L z from Lᵀ z.',
        diagnosticProbe: {
          id: 'mcs-cs-diag',
          kind: 'diagnostic',
          question:
            'If `z ~ N(0, I)` is a vector of independent standard normals and `Σ = L Lᵀ`, prove that `x = L z` has covariance matrix `Σ`?',
          expectedConcepts: ['e[x x^t]', 'l e[z z^t] l^t', 'identity', 'l l^t', 'covariance', 'zero mean'],
          contradictionProbe:
            'By linearity of expectation, what is `E[L z (L z)ᵀ]` after pulling the constant matrices `L` and `Lᵀ` outside?',
          devilsAdvocateFollowup:
            'Wait—what covariance matrix would you get if you accidentally computed `Lᵀ z` instead of `L z`?',
          directExplanation:
            '`E[x] = L E[z] = 0`, and `Cov(x) = E[L z zᵀ Lᵀ] = L E[z zᵀ] Lᵀ = L I Lᵀ = L Lᵀ = Σ`. Computing `Lᵀ z` gives `Lᵀ L`, which does NOT equal `Σ` in general.',
          retestQuestion:
            'For a 2×2 correlation matrix with correlation `ρ` and unit variances, write out the exact lower-triangular factor `L`?',
        },
        drills: [
          {
            id: 'mcs-cs-d1',
            kind: 'apply',
            question:
              'In the 2×2 correlated Brownian motion step `dW_2 = ρ z_1 + √(1 - ρ²) z_2`, how does that come directly from Cholesky?',
            expectedConcepts: ['2x2', 'correlation', 'rho', 'sqrt(1-rho^2)', 'lower triangular', 'l @ z'],
            contradictionProbe:
              'Multiply `L = [[1, 0], [ρ, √(1 - ρ²)]]` by `[z_1, z_2]ᵀ`—what are the two output components?',
            devilsAdvocateFollowup:
              'What happens when `|ρ| == 1` to the second diagonal entry `√(1 - ρ²)`?',
            directExplanation:
              'It is literally the second row of `L z` for `Σ = [[1, ρ], [ρ, 1]]`. When `|ρ| == 1`, the second diagonal drops to `0`, meaning the two assets are collinear and the covariance matrix is singular.',
            retestQuestion:
              'What is the upper-bound requirement on the third asset’s correlations `(ρ_13, ρ_23)` given `ρ_12` for a 3×3 correlation matrix to remain SPD?',
          },
          {
            id: 'mcs-cs-d2',
            kind: 'predict',
            question:
              'Why is transforming independent `z` via `x = L z` also used in whitening—and which operation turns correlated `x` back into uncorrelated `z`?',
            expectedConcepts: ['forward substitution', 'l^-1', 'whiten', 'solve', 'decorrelate', 'identity'],
            contradictionProbe:
              'If `x = L z`, what is `Cov(L⁻¹ x)`?',
            devilsAdvocateFollowup:
              'Should you invert `L` explicitly to whiten 10,000 samples, or call forward substitution on `L z = x`?',
            directExplanation:
              'Solving `L z = x` via forward substitution applies `L⁻¹` without inverting `L`, yielding `Cov(z) = L⁻¹ (L Lᵀ) L⁻ᵀ = I`, which decorrelates and standardizes the vector (whitening).',
            retestQuestion:
              'How does the Mahalanobis distance `√(xᵀ Σ⁻¹ x)` simplify in terms of the whitened vector `z = L⁻¹ x`?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'mcs-final-1',
        kind: 'final_integrative',
        question:
          'You build a 100-asset Monte Carlo VaR engine using Cholesky of sample covariance `Σ` estimated over 60 trading days—predict what breaks first and explain the full fix?',
        expectedConcepts: ['rank deficient', 't < n', 'singular', 'negative pivot', 'shrinkage', 'jitter', 'cholesky'],
        contradictionProbe:
          'What is the maximum possible rank of a sample covariance matrix computed from `T = 60` return vectors across `n = 100` assets?',
        devilsAdvocateFollowup:
          'Even if you add `1e-12 * I` just enough to make Cholesky succeed, will out-of-sample portfolio weights be stable?',
        directExplanation:
          'With `T = 60 < n = 100`, `Σ` has at least 40 zero eigenvalues (singular), so Cholesky immediately raises `ValueError` on a zero/tiny-negative pivot. Adding shrinkage (e.g. Ledoit-Wolf `(1-α)Σ + α diag/target`) restores strict positive definiteness and stabilizes both solves and correlated sampling.',
        retestQuestion:
          'How does solving `Σ w = μ` via `solve_cholesky` produce the unconstrained maximum-Sharpe tangency portfolio?',
      },
      {
        id: 'mcs-final-2',
        kind: 'final_integrative',
        question:
          'Compare Cholesky (`n³/3`) against eigendecomposition/SVD (`O(n³)` larger constant) for Gaussian Process regression where you need both `Σ⁻¹ y` and `log|Σ|`?',
        expectedConcepts: ['faster', 'no pivoting', 'exact', 'log det', 'diagonal', 'triangular', 'ill-conditioned'],
        contradictionProbe:
          'If `Σ` is guaranteed SPD, what extra information does `L` already hand you for both the solve and the log-determinant?',
        devilsAdvocateFollowup:
          'At what numerical extreme (like a nearly collinear RBF kernel) might you switch from Cholesky to SVD or add jitter?',
        directExplanation:
          'Cholesky gives `Σ⁻¹ y` in `2n²` flops via triangular solves and `log|Σ| = 2 Σ log L[i][i]` in `O(n)` at a fraction of the cost of eigendecomposition. You only fall back to SVD/jitter when extreme collinearity makes `Σ` numerically semi-definite.',
        retestQuestion:
          'Once a single Cholesky factor `L` is cached, why can computing the GP predictive variance for `M` test points reuse `L` efficiently via `L⁻¹ k_*`?',
      },
    ],
  },

  // ===========================================================================
  // 3. math-conjugate-gradient
  // ===========================================================================
  'math-conjugate-gradient': {
    problemId: 'math-conjugate-gradient',
    topicTitle: 'Preconditioned Conjugate Gradient (PCG) Krylov Solver',
    coreMentalModel:
      'PCG minimizes the SPD quadratic energy ½xᵀAx − bᵀx over expanding Krylov subspaces using A-conjugate directions so progress never undoes earlier steps, while Jacobi scaling compresses the effective condition number.',
    subskills: [
      {
        id: 'a-conjugacy',
        name: 'A-Conjugate Directions & Exact Step Length',
        shortGoal: 'Explain why alpha = (rᵀz)/(pᵀAp) is optimal and why p_iᵀ A p_j = 0 avoids zig-zagging.',
        diagnosticProbe: {
          id: 'mcg-ac-diag',
          kind: 'diagnostic',
          question:
            'What exact optimization problem does choosing `α = (r_kᵀ p_k) / (p_kᵀ A p_k)` solve at each step of Conjugate Gradient?',
          expectedConcepts: ['minimize', 'quadratic', 'energy', 'line search', 'exact', 'derivative'],
          contradictionProbe:
            'Take the derivative of `f(α) = ½(x + αp)ᵀA(x + αp) − bᵀ(x + αp)` with respect to `α` and set it to zero?',
          devilsAdvocateFollowup:
            'Why does standard steepest descent still zig-zag slowly on elongated ellipses even though it uses the exact same optimal step length?',
          directExplanation:
            'It performs the exact line-search minimization of the convex quadratic energy `½xᵀAx − bᵀx` along direction `p_k`, making the new residual orthogonal to `p_k`. Steepest descent zig-zags because its orthogonal directions undo previous progress in the A-norm.',
          retestQuestion:
            'Geometrically, why do A-conjugate directions (`p_iᵀ A p_j = 0`) act just like orthogonal coordinate axes?',
        },
        drills: [
          {
            id: 'mcg-ac-d1',
            kind: 'explain_why',
            question:
              'Why does Conjugate Gradient converge in at most `n` iterations in exact arithmetic for an `n × n` SPD matrix?',
            expectedConcepts: ['span', 'krylov', 'independent', 'a-conjugate', 'basis', 'n dimensions'],
            contradictionProbe:
              'Can `n` nonzero A-conjugate vectors in `ℝⁿ` ever be linearly dependent?',
            devilsAdvocateFollowup:
              'Wait—in IEEE 754 floating point, why can CG sometimes take MORE than `n` iterations without reorthogonalization?',
            directExplanation:
              'Nonzero A-conjugate vectors are linearly independent, so after at most `n` steps they span all of `ℝⁿ` and minimize the quadratic globally in every direction simultaneously. In floating point, rounding error slowly erodes orthogonality, which can require extra iterations.',
            retestQuestion:
              'If an `n × n` SPD matrix has only 3 distinct eigenvalues, how many CG iterations are needed in exact arithmetic?',
          },
          {
            id: 'mcg-ac-d2',
            kind: 'find_flaw',
            question:
              'What breaks in the algorithm if `p_kᵀ A p_k <= 0` occurs during an iteration?',
            expectedConcepts: ['non-spd', 'indefinite', 'negative curvature', 'saddle', 'divide by zero', 'valueerror'],
            contradictionProbe:
              'For a quadratic energy `½xᵀAx − bᵀx`, what does negative curvature `pᵀ A p < 0` mean geometrically along ray `p`?',
            devilsAdvocateFollowup:
              'Why might `pᵀ A p <= 0` also happen on a matrix that is only slightly ill-conditioned?',
            directExplanation:
              'If `A` is SPD, `pᵀ A p > 0` for every nonzero `p`. Hitting `pᵀ A p <= 0` signals an indefinite/singular matrix (no unique minimum—moving along `p` drops energy to `-∞` or divides by zero), so PCG must abort with `ValueError`.',
            retestQuestion:
              'Why is checking positive diagonal entries alone NOT enough to guarantee `pᵀ A p > 0` on every step?',
          },
        ],
      },
      {
        id: 'jacobi-preconditioning',
        name: 'Jacobi Diagonal Preconditioning',
        shortGoal: 'Apply z = M⁻¹r cleanly and prove why diagonal systems converge in 1 step.',
        diagnosticProbe: {
          id: 'mcg-jp-diag',
          kind: 'diagnostic',
          question:
            'In Jacobi-preconditioned CG (`M = diag(A)`, `z = r / diag(A)`), why does the solver converge in exactly 1 iteration on any positive diagonal matrix, even with condition number `1e12`?',
          expectedConcepts: ['identity', 'm^-1 a = i', 'one step', 'eigenvalue', 'condition number', 'scaled'],
          contradictionProbe:
            'What matrix does `M⁻¹ A` equal when `A` is diagonal and `M = diag(A)`?',
          devilsAdvocateFollowup:
            'Does Jacobi preconditioning help if `A` is badly conditioned purely because of huge off-diagonal correlations rather than diagonal scale mismatch?',
          directExplanation:
            'For diagonal `A`, `M = A`, so `M⁻¹ A = I` has condition number `1` and all eigenvalues equal to `1`. The very first step sets `x = M⁻¹ b = A⁻¹ b`, driving the residual to zero in 1 iteration.',
          retestQuestion:
            'Why must `M` itself be symmetric positive definite (meaning `A[i][i] > 0`) for PCG to remain valid?',
        },
        drills: [
          {
            id: 'mcg-jp-d1',
            kind: 'find_flaw',
            question:
              'A developer writes `beta = dot(r_new, r_new) / dot(r_old, r_old)` inside a preconditioned CG loop instead of using `dot(r, z)`—what goes wrong?',
            expectedConcepts: ['broken conjugacy', 'm-inner product', 'preconditioner', 'mismatch', 'rz_new', 'slow'],
            contradictionProbe:
              'In PCG, what inner product defines the preconditioned residual orthogonality condition?',
            devilsAdvocateFollowup:
              'When `M = I`, why do both formulas coincide identically?',
            directExplanation:
              'PCG is mathematically standard CG executed in the `M⁻¹` inner product, so both `alpha` and `beta` MUST use `rᵀ z = rᵀ M⁻¹ r`. Dropping `z` breaks A-conjugacy of the search directions and destroys fast convergence.',
            retestQuestion:
              'Write out the exact `alpha` and `beta` formulas in PCG when `M = diag(A)`?',
          },
          {
            id: 'mcg-jp-d2',
            kind: 'explain_why',
            question:
              'Why is Jacobi preconditioning often preferred on GPUs over Incomplete Cholesky (IC0) despite having a weaker reduction in iteration count?',
            expectedConcepts: ['parallel', 'embarrassingly parallel', 'triangular solve', 'serial', 'cheap', 'memory'],
            contradictionProbe:
              'Compare executing `z[i] = r[i] * inv_diag[i]` across 100,000 CUDA threads against executing a sequential forward/backward triangular solve?',
            devilsAdvocateFollowup:
              'When would you switch from Jacobi to a stronger preconditioner like SSOR or algebraic multigrid?',
            directExplanation:
              'Jacobi preconditioning is a single elementwise vector multiply—100% coalesced and parallel on GPUs with `O(n)` setup and storage. Incomplete Cholesky relies on sequential triangular solves that stall GPU parallelism.',
            retestQuestion:
              'Why should `inv_diag[i] = 1.0 / A[i][i]` be precomputed once before the PCG loop instead of dividing inside every iteration?',
          },
        ],
      },
      {
        id: 'residual-and-stopping',
        name: 'Residual Updates, Stopping Rules & Drift',
        shortGoal: 'Maintain r = b - Ax cheaply while guarding zero-RHS and floating-point drift.',
        diagnosticProbe: {
          id: 'mcg-rs-diag',
          kind: 'diagnostic',
          question:
            'Why does PCG check `||r||₂ <= tol` immediately after `r = b` before entering the loop?',
          expectedConcepts: ['zero rhs', 'division by zero', 'rz_old', '0 iterations', 'already solved', 'early exit'],
          contradictionProbe:
            'If `b = [0, 0, ..., 0]` and you enter the loop anyway, what are `p`, `pᵀ A p`, and `rz_old / pAp`?',
          devilsAdvocateFollowup:
            'What edge case arises when `b` has tiny magnitude like `1e-12` if you only compare absolute `||r||₂ <= 1e-10`?',
          directExplanation:
            'If `||b||₂ <= tol`, the initial guess `x = 0` already satisfies the stopping criterion; entering the loop with `b = 0` sets `p = 0` and triggers `pᵀ A p = 0` (`ValueError` or `0/0`). For tiny RHS vectors, relative stopping `||r|| <= tol * ||b||` avoids stopping prematurely at `x = 0`.',
          retestQuestion:
            'Compare the cost of `r -= alpha * Ap` versus recomputing `r = b - A @ x` on every iteration?',
        },
        drills: [
          {
            id: 'mcg-rs-d1',
            kind: 'predict',
            question:
              'Why can the recursively updated residual `r_k = r_{k-1} - alpha * Ap` gradually diverge from the true residual `b - A x_k` after hundreds of iterations?',
            expectedConcepts: ['rounding', 'drift', 'accumulate', 'true residual', 'reset', 'recompute'],
            contradictionProbe:
              'Does `r -= alpha * Ap` ever correct floating-point rounding errors introduced into `x` and `r` on earlier steps?',
            devilsAdvocateFollowup:
              'How often should a production solver recompute `r = b - A x` to prevent drift without doubling runtime?',
            directExplanation:
              'Recursive updates accumulate small rounding errors each step without feedback from `x`. Production PCG solvers recompute the true residual `b - A x` every ~50 iterations (or once when the stopping check first triggers) before declaring convergence.',
            retestQuestion:
              'If recursive `r` hits `1e-11` while true `||b - Ax||` is still `1e-7`, what should the solver do next?',
          },
          {
            id: 'mcg-rs-d2',
            kind: 'explain_why',
            question:
              'Why does PCG only execute ONE matrix-vector product `A p` per iteration instead of two?',
            expectedConcepts: ['reuse', 'ap', 'r update', 'pap', 'cost', 'matrix-free'],
            contradictionProbe:
              'List every place `A p` is needed inside one PCG loop body?',
            devilsAdvocateFollowup:
              'If you need to solve a system where `A` is never stored explicitly (only a function `hvp(p)`), does PCG still work?',
            directExplanation:
              'Computing `Ap = A @ p` once feeds both `pAp = dot(p, Ap)` and `r -= alpha * Ap`. Because PCG only accesses `A` through `Ap` (plus `diag(A)` for Jacobi), it runs matrix-free on huge implicit operators like Hessian-vector products.',
            retestQuestion:
              'Which exact vectors must remain in memory simultaneously from one PCG iteration to the next (`O(n)` storage)?',
          },
        ],
      },
      {
        id: 'scaling-vs-cholesky',
        name: 'Condition Number Bound & PCG vs Direct Cholesky',
        shortGoal: 'Apply the √κ convergence bound to pick between iterative PCG and direct factorization.',
        diagnosticProbe: {
          id: 'mcg-sc-diag',
          kind: 'diagnostic',
          question:
            'According to the convergence bound `((√κ - 1)/(√κ + 1))^k`, if a problem’s condition number `κ` increases by `100×`, roughly how many MORE iterations does CG need?',
          expectedConcepts: ['10x', 'sqrt(kappa)', 'square root', 'factor of 10', 'condition', 'iterations'],
          contradictionProbe:
            'For large `κ`, `(√κ - 1)/(√κ + 1)` approximates `1 - 2/√κ`—how does the decay rate scale with `κ`?',
          devilsAdvocateFollowup:
            'How much faster does CG converge relative to plain gradient descent, whose rate depends on `κ` instead of `√κ`?',
          directExplanation:
            'Because the rate depends on `√κ`, multiplying `κ` by `100` multiplies required iterations by roughly `√100 = 10×` (far better than gradient descent’s `100×`).',
          retestQuestion:
            'If CG reaches tolerance in 40 iterations at `κ = 100`, roughly how many iterations do you expect at `κ = 10,000`?',
        },
        drills: [
          {
            id: 'mcg-sc-d1',
            kind: 'apply',
            question:
              'For a dense `n = 200` SPD matrix vs a sparse `n = 500,000` finite-element mesh with 7 nonzeros per row, which solver wins—Cholesky or PCG?',
            expectedConcepts: ['cholesky', 'dense', 'sparse', 'fill-in', 'o(n^3)', 'pcg', 'memory'],
            contradictionProbe:
              'How much RAM does a dense Cholesky factor of a `500,000 × 500,000` float64 matrix require?',
            devilsAdvocateFollowup:
              'Wait—if you have 50 different right-hand sides `b` on the dense `200 × 200` matrix, how does that tilt the choice further toward Cholesky?',
            directExplanation:
              'For dense `n = 200`, Cholesky finishes in microseconds and reuses `L` in `O(n²)` across multiple RHS vectors. For `n = 500,000`, a dense matrix needs ~2 TB of RAM, while sparse PCG needs only a few tens of MB and scales linearly in nonzeros per iteration.',
            retestQuestion:
              'Why is a well-chosen matrix-free preconditioner essential when running PCG on a `500,000 × 500,000` PDE mesh?',
          },
          {
            id: 'mcg-sc-d2',
            kind: 'predict',
            question:
              'In truncated Newton / second-order ML optimization, why is running just 5–20 steps of CG on the Hessian `H p = -g` useful even before full convergence?',
            expectedConcepts: ['early stopping', 'approximate', 'regularize', 'curvature', 'dominant', 'low latency'],
            contradictionProbe:
              'Which eigen-directions of `H` does CG capture FIRST in its earliest Krylov iterations?',
            devilsAdvocateFollowup:
              'What extra safeguard do you need in truncated Newton if the neural-network Hessian is non-convex (not SPD)?',
            directExplanation:
              'Early Krylov steps capture the dominant curvature directions first, acting as an implicit regularizer that yields strong Newton-like updates at a fraction of exact solve cost. For non-convex Hessians, stopping immediately on negative curvature `pᵀ H p <= 0` prevents moving toward a saddle/maximum.',
            retestQuestion:
              'Why does damping the Hessian `H + λ I` (Levenberg-Marquardt) both improve conditioning `κ` and prevent negative curvature?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'mcg-final-1',
        kind: 'final_integrative',
        question:
          'You run Jacobi PCG on a Ridge regression normal equation `(Xᵀ X + λ I) w = Xᵀ y` with `100,000` features—explain how to execute it matrix-free without ever forming `Xᵀ X` and why the diagonal preconditioner stays cheap?',
        expectedConcepts: ['matrix-free', 'x (x^t p)', 'implicit', 'diag', 'column norms', 'o(nnz)', 'lambda'],
        contradictionProbe:
          'How can you compute `(Xᵀ X + λ I) p` using only two matrix-vector products with `X` and `Xᵀ`?',
        devilsAdvocateFollowup:
          'How do you obtain `diag(Xᵀ X + λ I)` for Jacobi preconditioning without building the full `100,000 × 100,000` Gram matrix?',
        directExplanation:
          'Compute `Ap = Xᵀ (X p) + λ p` directly from sparse `X`, never allocating the dense `100k × 100k` matrix. Compute Jacobi’s diagonal directly as `||X[:, j]||₂² + λ` (column squared norms of `X`) in a single pass, keeping memory `O(nnz(X) + d)`.',
        retestQuestion:
          'How does increasing the Ridge penalty `λ` affect both the convergence speed of PCG and the condition number of `Xᵀ X + λ I`?',
      },
      {
        id: 'mcg-final-2',
        kind: 'final_integrative',
        question:
          'Walk through the three failure modes of PCG on real production data—non-SPD curvature, unscaled variables, and residual drift—and state the exact guard or fix for each?',
        expectedConcepts: ['p^t a p <= 0', 'valueerror', 'jacobi', 'precondition', 'true residual', 'drift', 'zero rhs'],
        contradictionProbe:
          'If a test passes a matrix with positive diagonal entries and huge off-diagonals causing `pᵀ A p = -3.2`, which step catches it?',
        devilsAdvocateFollowup:
          'If the residual check falsely stops early because recursive `r` drifted below `tol`, how would you verify convergence before returning `x`?',
        directExplanation:
          '(1) Guard `A[i][i] <= 0` and `pᵀ A p <= 0` to abort with `ValueError` on non-SPD matrices; (2) apply Jacobi diagonal preconditioning `z = r / diag(A)` to collapse wild scale differences; (3) periodically recompute (and verify at termination) the true residual `b - A x` to catch floating-point drift.',
        retestQuestion:
          'Why is verifying `||b - A x||₂ <= tol` once when the loop thinks it converged almost free in amortized runtime?',
      },
    ],
  },

  // ===========================================================================
  // 4. pytorch-broadcast-einsum
  // ===========================================================================
  'pytorch-broadcast-einsum': {
    problemId: 'pytorch-broadcast-einsum',
    topicTitle: 'Zero-Stride Broadcasting & Strided Index Contraction',
    coreMentalModel:
      'Broadcasting never duplicates tensor memory: right-aligned shapes expand size-1 or missing leading dimensions by setting their stride to 0, letting strided index contractions consume contiguous, transposed, sliced, and broadcasted views uniformly.',
    subskills: [
      {
        id: 'right-aligned-shapes',
        name: 'Right-Aligned Shape Broadcasting Rules',
        shortGoal: 'Align arbitrary rank shapes from the right and reject incompatible axes.',
        diagnosticProbe: {
          id: 'pbe-rs-diag',
          kind: 'diagnostic',
          question:
            'Under PyTorch broadcasting rules, what is the output shape of combining `(2, 1, 4)` with `(3, 1)`—and why do you align from the right instead of the left?',
          expectedConcepts: ['(2, 3, 4)', 'right', 'leading', 'prepend', '1', 'inner'],
          contradictionProbe:
            'Pad `(3, 1)` on the left to `(1, 3, 1)` and pair each axis with `(2, 1, 4)`—what does each pair resolve to?',
          devilsAdvocateFollowup:
            'Why does left-alignment fail when you add a 1D bias vector of shape `(hidden,)` to a batched activation `(batch, seq, hidden)`?',
          directExplanation:
            'Aligning from the right pairs trailing feature/inner dimensions first: `(2, 1, 4)` and `(1, 3, 1)` broadcast to `(2, 3, 4)`. Left-alignment would falsely try to match `hidden` against `batch`.',
          retestQuestion:
            'Why does combining `(4, 3)` with `(4,)` raise a `ValueError` even though both start with `4`?',
        },
        drills: [
          {
            id: 'pbe-rs-d1',
            kind: 'predict',
            question:
              'What happens when you broadcast an empty scalar shape `()` against `(2, 3, 5)`?',
            expectedConcepts: ['(2, 3, 5)', 'scalar', 'prepend', '1', 'identity', 'compatible'],
            contradictionProbe:
              'If you pad `()` with leading `1`s to match rank 3, what tuple does it become?',
            devilsAdvocateFollowup:
              'What stride tuple does `broadcast_strides((), (), (2, 3, 5))` produce for that scalar?',
            directExplanation:
              'A scalar `()` pads to `(1, 1, 1)` and broadcasts cleanly to `(2, 3, 5)` with zero strides `(0, 0, 0)`—every coordinate reads the single scalar at `offset + 0`.',
            retestQuestion:
              'Which exact pair of dimensions triggers `ValueError` when broadcasting `(2, 1, 6)` with `(2, 5, 1)`?',
          },
          {
            id: 'pbe-rs-d2',
            kind: 'apply',
            question:
              'When adding a per-channel scale `(C,)` to an NCHW image tensor `(N, C, H, W)`, what explicit reshape makes PyTorch broadcast along `C`?',
            expectedConcepts: ['(1, c, 1, 1)', 'reshape', 'view', 'trailing', 'align', 'unsqueeze'],
            contradictionProbe:
              'If you leave the scale as `(C,)`, which dimension of `(N, C, H, W)` does right-alignment try to match it against?',
            devilsAdvocateFollowup:
              'What is the stride tuple of the broadcasted `(1, C, 1, 1)` view expanded to `(N, C, H, W)`?',
            directExplanation:
              'Right-alignment matches `(C,)` against `W`, not `C`. Reshaping to `(1, C, 1, 1)` (or `(C, 1, 1)`) aligns `C` with axis 1 so broadcasting expands to `(N, C, H, W)` with strides `(0, 1, 0, 0)`.',
            retestQuestion:
              'Why is reshaping `(C,)` to `(1, C, 1, 1)` completely zero-copy?',
          },
        ],
      },
      {
        id: 'zero-stride-expansion',
        name: 'Zero-Stride Memory Aliasing',
        shortGoal: 'Set stride=0 on padded or expanded size-1 axes while preserving original strides elsewhere.',
        diagnosticProbe: {
          id: 'pbe-zs-diag',
          kind: 'diagnostic',
          question:
            'If a tensor has `shape=(3, 1)` and `strides=(1, 1)`, what exact stride tuple does broadcasting it to `(2, 3, 5)` produce—and how many bytes are allocated?',
          expectedConcepts: ['(0, 1, 0)', 'zero bytes', 'zero-copy', 'stride 0', 'prepend', 'alias'],
          contradictionProbe:
            'Incrementing the new leading axis (`0`) or expanded trailing axis (`2`) must leave the flat address unchanged—what stride achieves that?',
          devilsAdvocateFollowup:
            'Wait—what if `shape=(1, 4)` with `strides=(99, 1)` is broadcasted to `(1, 4)` (no expansion on axis 0)?',
          directExplanation:
            'The padded leading axis gets stride `0`, axis 1 keeps its original stride `1`, and the expanded `1 -> 5` axis gets stride `0`, yielding `(0, 1, 0)` with zero bytes copied. Unexpanded size-1 dims (`1 -> 1`) safely keep their original stride.',
          retestQuestion:
            'In `addr = offset + i_0 * 0 + i_1 * 1 + i_2 * 0`, verify which element is read at `(1, 2, 4)` vs `(0, 2, 0)`?',
        },
        drills: [
          {
            id: 'pbe-zs-d1',
            kind: 'find_flaw',
            question:
              'Why is writing to a zero-stride broadcasted output tensor (`expanded.add_(grad)`) dangerous or forbidden in PyTorch?',
            expectedConcepts: ['alias', 'data race', 'overlap', 'overwrite', 'same address', 'reduce'],
            contradictionProbe:
              'If `out` has stride `0` along axis 0, where in flat memory do `out[0, 3]` and `out[1, 3]` both write?',
            devilsAdvocateFollowup:
              'In backward passes of broadcast additions, what mathematical operation replaces the write to the expanded dimension?',
            directExplanation:
              'Multiple logical coordinates alias the exact same physical storage address. Parallel writes trigger data races and silently overwrite earlier updates; mathematically, the reverse-mode gradient of broadcasting is a reduction (`sum`) over every stride-0 axis.',
            retestQuestion:
              'If `y = x + b` where `x` is `(B, D)` and `b` is `(1, D)` broadcasted to `(B, D)`, what is `grad_b` in terms of `grad_y`?',
          },
          {
            id: 'pbe-zs-d2',
            kind: 'explain_why',
            question:
              'How does `stride=0` affect L1 cache efficiency during reads compared to allocating a materialized copy?',
            expectedConcepts: ['cache', 'reuse', 'bandwidth', 'hbm', 'register', 'locality'],
            contradictionProbe:
              'Compare fetching a single row of 128 bytes repeatedly from L1 cache against streaming `B` duplicate copies through HBM?',
            devilsAdvocateFollowup:
              'What happens to `is_contiguous()` on a broadcasted `(4, 8)` tensor with strides `(0, 1)`?',
            directExplanation:
              'Every iteration hits the exact same cache line already resident in L1/L2 (near-zero DRAM traffic), whereas materializing duplicates wastes both capacity and bandwidth. However, `is_contiguous()` returns `False` whenever a size `> 1` axis has stride `0`.',
            retestQuestion:
              'What happens if a downstream kernel blindly calls `.contiguous()` on a tensor broadcast from `(1, 1024)` to `(32768, 1024)`?',
          },
        ],
      },
      {
        id: 'strided-matmul-indexing',
        name: 'Strided 2D Contraction Indexing',
        shortGoal: 'Contract raw 1D buffers with arbitrary offsets and strides without materializing copies.',
        diagnosticProbe: {
          id: 'pbe-sm-diag',
          kind: 'diagnostic',
          question:
            'In `strided_matmul_2d` computing `C[i, j] = sum_k A[i, k] * B[k, j]`, what exact flat buffer index expressions read `A[i, k]` and `B[k, j]`?',
          expectedConcepts: ['offset', 'i * sa0 + k * sa1', 'k * sb0 + j * sb1', 'stride', 'contraction'],
          contradictionProbe:
            'Which axis stride of `B` multiplies the inner contraction index `k` when `B` has shape `(K, N)` and strides `(sb0, sb1)`?',
          devilsAdvocateFollowup:
            'If `A` was transposed from `(K, M)` row-major to `(M, K)`, what exact tuple do `(sa0, sa1)` become?',
          directExplanation:
            '`A[i, k]` sits at `a_offset + i * sa0 + k * sa1` and `B[k, j]` sits at `b_offset + k * sb0 + j * sb1`. Transposing `A` simply swaps `(sa0, sa1)` to `(1, M)`, so the exact same formula works with zero copy.',
          retestQuestion:
            'What happens to the flat address of `B[k, j]` if `B` is a column-sliced view with `strides=(10, 2)` and `offset=5`?',
        },
        drills: [
          {
            id: 'pbe-sm-d1',
            kind: 'find_flaw',
            question:
              'A learner writes `k * sa0` and `k * sb1` inside the inner `k` loop—what matrix product did they accidentally compute?',
            expectedConcepts: ['transpose', 'a^t', 'b^t', 'swapped', 'shape error', 'dimension'],
            contradictionProbe:
              'If `A` has shape `(M, K)` with `M != K`, which stride advances along the `K` axis?',
            devilsAdvocateFollowup:
              'Why would a square symmetric test matrix `A = Aᵀ, B = Bᵀ` completely hide that indexing bug?',
            directExplanation:
              'Using `sa0` and `sb1` for `k` swaps row and column axes, contracting `Aᵀ @ Bᵀ` instead of `A @ B` (and reading out of bounds when non-square). Square symmetric test matrices mask the bug entirely.',
            retestQuestion:
              'Why should test cases for strided matmul always use non-square, non-symmetric matrices with non-zero offsets?',
          },
          {
            id: 'pbe-sm-d2',
            kind: 'apply',
            question:
              'How can a BLAS library like cuBLAS compute `A @ Bᵀ` in hardware without physically copying or transposing `B`?',
            expectedConcepts: ['stride', 'flag', 'op_t', 'leading dimension', 'lda', 'ldb', 'zero-copy'],
            contradictionProbe:
              'Passing a transposed view `Bᵀ` changes `(sb0, sb1)` from `(N, 1)` to `(1, N)`—which stride equals `1` now?',
            devilsAdvocateFollowup:
              'What happens when a tensor view is neither row-major (`s1 == 1`) nor column-major (`s0 == 1`), e.g. `strides=(8, 2)`?',
            directExplanation:
              'BLAS accepts a transpose flag (`OP_T`) and leading dimension (`ld`) directly whenever one of the two strides equals `1`, zero-copy. Only genuinely strided views with neither stride equal to `1` force a contiguous copy.',
            retestQuestion:
              'If a tensor is viewed with `stride=0` on axis 0 (a broadcast row vector repeated `M` times), what mathematical trick makes `A @ B` even faster than running the `M` loops?',
          },
        ],
      },
      {
        id: 'einsum-generalization',
        name: 'Generalizing to Arbitrary Strided Einsum',
        shortGoal: 'Map einsum index labels to stride-driven nested contractions and broadcasting.',
        diagnosticProbe: {
          id: 'pbe-eg-diag',
          kind: 'diagnostic',
          question:
            'In `torch.einsum("bik,bkj->bij", A, B)`, classify each index label `b, i, j, k` as batch, free output, or contracted?',
          expectedConcepts: ['batch b', 'free i j', 'contracted k', 'sum', 'output', 'batched matmul'],
          contradictionProbe:
            'Which index appears in both inputs `bik` and `bkj` yet disappears from the output `bij`?',
          devilsAdvocateFollowup:
            'If `A` has shape `(1, M, K)` and `B` has shape `(8, K, N)`, how does zero-stride broadcasting apply to label `b`?',
          directExplanation:
            '`b` is a batch index shared by inputs and output; `i, j` are free output indices; `k` is contracted (summed over). If `A` has size 1 on `b`, its batch stride becomes `0`, broadcasting `A` across all 8 matrices in `B` with zero copy.',
          retestQuestion:
            'What exact operation does `torch.einsum("ii->i", A)` perform in terms of `as_strided`?',
        },
        drills: [
          {
            id: 'pbe-eg-d1',
            kind: 'apply',
            question:
              'For a 2D square matrix `A` with shape `(N, N)` and strides `(N, 1)`, what single stride extracts its main diagonal `"ii->i"` in zero copy?',
            expectedConcepts: ['n + 1', 'stride', 'as_strided', 'zero-copy', 'diagonal', 'offset'],
            contradictionProbe:
              'Advancing from `(i, i)` to `(i + 1, i + 1)` changes flat address `i * N + i` by what constant?',
            devilsAdvocateFollowup:
              'What happens to the diagonal stride formula if `A` is an arbitrary strided view with strides `(s0, s1)` instead of `(N, 1)`?',
            directExplanation:
              'Moving diagonally increments both row and column simultaneously, so the stride is `s0 + s1` (which equals `N + 1` for contiguous square matrices), producing a zero-copy 1D diagonal view.',
            retestQuestion:
              'Why does changing the contraction order of `einsum("ij,jk,kl->il", A, B, C)` drastically change FLOP count even though the result is identical?',
          },
          {
            id: 'pbe-eg-d2',
            kind: 'explain_why',
            question:
              'Why does loop order `(i, j, k)` vs `(i, k, j)` dramatically change memory performance in a contiguous row-major CPU matmul?',
            expectedConcepts: ['cache line', 'stride 1', 'spatial locality', 'inner loop', 'contiguous', 'miss'],
            contradictionProbe:
              'In the `(i, j, k)` loop with row-major `B`, how far in memory does `B[k, j]` jump on each increment of `k`?',
            devilsAdvocateFollowup:
              'In `(i, k, j)`, which arrays are accessed with stride `1` along the innermost `j` loop?',
            directExplanation:
              'In `(i, j, k)`, `B[k, j]` jumps by stride `N` on every inner iteration, thrashing cache lines. Reordering to `(i, k, j)` keeps both `B[k, j]` and `C[i, j]` stride-1 sequential in the inner loop while holding `A[i, k]` constant in a register.',
            retestQuestion:
              'How does blocking/tiling `(i, j, k)` improve temporal reuse on top of fixing inner-loop locality?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'pbe-final-1',
        kind: 'final_integrative',
        question:
          'You pass a single query vector `q` of shape `(1, D)` broadcasted against a batch `(B, D)` and a transposed weight matrix `W.T` into a strided GEMM—trace the exact metadata `(shape, strides, offset)` and explain why zero bytes are copied before compute?',
        expectedConcepts: ['stride 0', 'swapped strides', 'zero-copy', 'broadcast_strides', 'offset', 'view'],
        contradictionProbe:
          'Write out the broadcasted stride tuple of `q` when expanded from `(1, D)` with strides `(D, 1)` to `(B, D)`?',
        devilsAdvocateFollowup:
          'What subtle bug appears if you accidentally allow a subsequent in-place `.add_()` into `q` after broadcasting it?',
        directExplanation:
          '`q` expands to `shape=(B, D), strides=(0, 1)` (aliasing the single row across all `B` items); `W.T` swaps `shape` and `strides` to `(D, out)` with strides `(1, D)`. Strided GEMM reads both directly via `offset + i*s0 + k*s1` with zero intermediate allocations, though writing into stride-0 `q` would alias and corrupt data.',
        retestQuestion:
          'Why is computing the gradient of a broadcast operation mathematically dual to reducing along every stride-0 axis?',
      },
      {
        id: 'pbe-final-2',
        kind: 'final_integrative',
        question:
          'Explain why PyTorch can silently blow up GPU memory when you mix broadcasting with `.contiguous()` or non-broadcastable view ops like `.reshape()`?',
        expectedConcepts: ['materialize', 'copy', 'allocate', 'stride 0', 'contiguous', 'view', 'oom'],
        contradictionProbe:
          'When you call `.contiguous()` on a `(1024, 4096)` view with strides `(0, 1)`, how many floats get allocated?',
        devilsAdvocateFollowup:
          'Does `.reshape()` always avoid copying, or when does it silently fall back to `.contiguous()`?',
        directExplanation:
          'Broadcasting creates a virtual tensor of stride-0 aliases occupying almost zero bytes. Calling `.contiguous()` (or `.reshape()` when stride compatibility fails) physically materializes all duplicated elements in HBM, turning a 16 KB row into a 16 MB+ allocation and potentially triggering OOM.',
        retestQuestion:
          'How does `.view()` differ from `.reshape()` when encountering non-contiguous strides?',
      },
    ],
  },

  // ===========================================================================
  // 5. pytorch-kv-cache-ring
  // ===========================================================================
  'pytorch-kv-cache-ring': {
    problemId: 'pytorch-kv-cache-ring',
    topicTitle: 'Paged & Sliding-Window KV-Cache Block Allocator',
    coreMentalModel:
      'Decoupling logical sequence positions from physical memory blocks via a per-sequence block table and O(1) free list eliminates KV-cache fragmentation, guarantees zero leaks via block conservation, and bounds streaming memory via ring eviction.',
    subskills: [
      {
        id: 'paging-address-translation',
        name: 'Logical-to-Physical Block Translation',
        shortGoal: 'Map contiguous logical token indices into non-contiguous physical blocks cleanly.',
        diagnosticProbe: {
          id: 'pkr-pt-diag',
          kind: 'diagnostic',
          question:
            'Given `block_size = 16` and `block_table = [7, 2, 11]`, which physical block ID and intra-block slot offset store logical token `35`?',
          expectedConcepts: ['block_idx = 2', 'offset = 3', 'physical block 11', 'division', 'modulo', '35 // 16'],
          contradictionProbe:
            'Compute `35 // 16` for the logical block index and `35 % 16` for the offset inside that block?',
          devilsAdvocateFollowup:
            'What advantage does using a power-of-two `block_size` like 16 or 32 give inside a CUDA attention kernel?',
          directExplanation:
            '`block_idx = 35 // 16 = 2` indexes `block_table[2] = 11`, and `offset = 35 % 16 = 3` selects slot 3 inside physical block 11. Power-of-two block sizes turn division and modulo into cheap bit shifts and masks.',
          retestQuestion:
            'In the same block table `[7, 2, 11]` with `block_size = 16`, which logical token indices live inside physical block `2`?',
        },
        drills: [
          {
            id: 'pkr-pt-d1',
            kind: 'explain_why',
            question:
              'Why do contiguous pre-allocated KV caches waste 60–80% of GPU HBM during LLM serving, and how does paging fix it?',
            expectedConcepts: ['fragmentation', 'max_seq_len', 'over-reserve', 'on-demand', 'internal', 'external'],
            contradictionProbe:
              'If a server reserves `max_len = 4096` slots for a request that terminates at token `120`, how many slots sit idle?',
            devilsAdvocateFollowup:
              'Does paging eliminate ALL fragmentation, or what small waste remains inside each sequence’s final block?',
            directExplanation:
              'Pre-allocation wastes both reserved future slots and external gaps between differently sized sequences. Paging allocates small fixed blocks on demand from a shared pool, bounding internal fragmentation to at most `block_size - 1` tokens in only the very last block.',
            retestQuestion:
              'What is the trade-off between choosing `block_size = 1` versus `block_size = 256` on GPU HBM?',
          },
          {
            id: 'pkr-pt-d2',
            kind: 'find_flaw',
            question:
              'Why must `get_block_table(seq_id)` return a copy (`list(...)`) instead of returning the internal mutable list directly?',
            expectedConcepts: ['mutation', 'encapsulation', 'corrupt', 'aliasing', 'invariant', 'leak'],
            contradictionProbe:
              'If a caller executes `cache.get_block_table("a").pop()`, what happens to the physical block conservation invariant?',
            devilsAdvocateFollowup:
              'How does returning a copy affect `read_logical_kv` latency if the internal lookup reads `self.block_tables[seq_id]` directly?',
            directExplanation:
              'Returning a direct reference lets external callers append, clear, or reorder blocks without updating `free_blocks` or `lengths`, silently leaking or double-allocating physical frames. Internal hot-path reads access the table directly with zero copy.',
            retestQuestion:
              'If two sequences accidentally share the same physical block ID in their tables without copy-on-write, what happens when one appends a token?',
          },
        ],
      },
      {
        id: 'block-allocation-lifecycle',
        name: 'O(1) Free List & Leak-Free Lifecycle',
        shortGoal: 'Maintain the exact conservation invariant |free| + sum|table[s]| == num_blocks.',
        diagnosticProbe: {
          id: 'pkr-bl-diag',
          kind: 'diagnostic',
          question:
            'In `append_token`, what exact condition tells you a fresh physical block must be popped from `free_blocks` before writing the new token?',
          expectedConcepts: ['length % block_size == 0', 'modulo', 'full', 'boundary', 'empty', 'new block'],
          contradictionProbe:
            'Trace `length = 0, 1, 2, 3` with `block_size = 2`—which values of `length` have no allocated slot waiting yet?',
          devilsAdvocateFollowup:
            'If `free_blocks` is empty when `length % block_size == 1`, should `append_token` raise `RuntimeError` or succeed?',
          directExplanation:
            'A new physical block is needed precisely when `length % block_size == 0` (either the sequence is empty or its tail block is completely full). When `offset > 0`, the tail block already has free capacity even if `free_blocks` is empty.',
          retestQuestion:
            'Why is checking `if not self.free_blocks:` BEFORE checking `offset == 0` a subtle bug?',
        },
        drills: [
          {
            id: 'pkr-bl-d1',
            kind: 'find_flaw',
            question:
              'What happens during `free_seq(seq_id)` if a developer removes the sequence from `block_tables` without returning its blocks to `free_blocks`—or forgets to guard double-free?',
            expectedConcepts: ['leak', 'oom', 'double free', 'duplicate', 'corrupt', 'conservation'],
            contradictionProbe:
              'If the same physical block ID enters `free_blocks` twice, what happens when two different active sequences both pop it?',
            devilsAdvocateFollowup:
              'Why is clearing slots to `None` when recycling blocks good practice for both debugging and Python garbage collection?',
            directExplanation:
              'Forgetting to return blocks permanently leaks HBM until the pool hits OOM. Allowing double-free pushes duplicate frame IDs onto `free_blocks`, letting two sequences overwrite each other’s KV tensors silently. Clearing slots drops stale references immediately.',
            retestQuestion:
              'State the exact block conservation invariant you can assert after every single public method call to prove zero leaks and zero duplicates?',
          },
          {
            id: 'pkr-bl-d2',
            kind: 'predict',
            question:
              'What happens to the free list if a sequence fails allocation mid-request on `append_token` because `free_blocks` is empty?',
            expectedConcepts: ['atomic', 'exception', 'state intact', 'length', 'preemption', 'swap'],
            contradictionProbe:
              'If `lengths[seq_id]` were incremented before checking `if not self.free_blocks:`, what state would the sequence be left in after catching `RuntimeError`?',
            devilsAdvocateFollowup:
              'In vLLM, when a running request hits out-of-blocks mid-generation, what two scheduling actions can recover without crashing the whole server?',
            directExplanation:
              'State mutations (`lengths[seq_id] += 1`, writing pool slots) must happen only after block allocation succeeds so the sequence stays valid on `RuntimeError`. In serving engines, OOM triggers either swapping a lower-priority sequence’s blocks to CPU RAM or recomputation preemption.',
            retestQuestion:
              'Why does `free_blocks.pop()` and `free_blocks.append()` guarantee O(1) allocation and deallocation regardless of `num_blocks`?',
          },
        ],
      },
      {
        id: 'sliding-window-eviction',
        name: 'Sliding-Window Ring Block Eviction',
        shortGoal: 'Bound memory per sequence by evicting and recycling the oldest physical block.',
        diagnosticProbe: {
          id: 'pkr-sw-diag',
          kind: 'diagnostic',
          question:
            'With `block_size = 2` and `max_blocks_per_seq = 2`, after appending tokens `0, 1, 2, 3, 4, 5`, which tokens survive in `read_logical_kv` and why must `length` be decremented by `block_size` on eviction?',
          expectedConcepts: ['2, 3, 4, 5', 'evict', 'oldest block', 'pop(0)', 'length -= block_size', 'reindex'],
          contradictionProbe:
            'When token `4` triggers eviction of the oldest block containing `(0, 1)`, how many live tokens remain before writing token `4`?',
          devilsAdvocateFollowup:
            'In `append_token`, what happens if the evicted block is pushed back to `free_blocks` while `num_blocks == max_blocks_per_seq`?',
          directExplanation:
            'Evicting the front block removes tokens `(0, 1)`, returns that physical block immediately to `free_blocks` (so it can even be reused right away for token `4`!), and subtracts `block_size` from `length` so surviving tokens `[2, 3, 4, 5]` stay cleanly indexed at logical `0..3`.',
          retestQuestion:
            'If `num_blocks = 2`, `block_size = 2`, and `max_blocks_per_seq = 2`, why does appending token `4` succeed instead of raising `RuntimeError`?',
        },
        drills: [
          {
            id: 'pkr-sw-d1',
            kind: 'find_flaw',
            question:
              'Why is evicting an entire block (`block_size` tokens at once) subtly different from exact token-level sliding window attention?',
            expectedConcepts: ['granularity', 'block boundary', 'drop block', 'extra tokens', 'sink', 'offset'],
            contradictionProbe:
              'Just before token `4` arrives, the window holds 4 tokens; right after evicting block 0 and appending token `4`, how many live tokens exist?',
            devilsAdvocateFollowup:
              'Why do production engines often keep the very first block (attention sink tokens) pinned instead of evicting `table[0]`?',
            directExplanation:
              'Block-level eviction drops `block_size` tokens atomically, so live context oscillates between `(max_blocks-1)*B + 1` and `max_blocks*B` tokens instead of staying fixed at `W`. Pinning block 0 preserves attention sinks while evicting `table[1]`.',
            retestQuestion:
              'What happens to rotary positional embeddings (RoPE) stored inside surviving cached keys when you evict an older block?',
          },
          {
            id: 'pkr-sw-d2',
            kind: 'apply',
            question:
              'Suppose a server uses `block_table = collections.deque` instead of a Python `list` for sliding-window sequences—which operation turns from `O(k)` to `O(1)`?',
            expectedConcepts: ['popleft', 'pop(0)', 'o(1)', 'shift', 'deque', 'eviction'],
            contradictionProbe:
              'What does Python’s `list.pop(0)` have to do to every remaining block ID in the table?',
            devilsAdvocateFollowup:
              'What trade-off does `deque` introduce for random indexing `block_table[block_idx]` inside `read_logical_kv`?',
            directExplanation:
              '`list.pop(0)` shifts all `k - 1` remaining elements (`O(k)`), whereas `deque.popleft()` is `O(1)`. However, random indexing into a `deque` is `O(k)`, so real circular buffers use a fixed-size array with a `(head + idx) % cap` ring index for `O(1)` on both!',
            retestQuestion:
              'Write the exact index formula for a fixed-size ring block table of capacity `cap` with start index `head`?',
          },
        ],
      },
      {
        id: 'prefix-sharing-cow',
        name: 'Prefix Caching & Copy-on-Write Extensions',
        shortGoal: 'Extend paged block tables to share system prompts across sequences safely.',
        diagnosticProbe: {
          id: 'pkr-pc-diag',
          kind: 'diagnostic',
          question:
            'How can a paged KV cache share a 1000-token system prompt across 50 concurrent user requests using only ONE physical copy of those blocks?',
          expectedConcepts: ['refcount', 'reference count', 'share', 'block table', 'copy-on-write', 'prefix'],
          contradictionProbe:
            'If request A finishes and calls `free_seq("A")` while 49 other requests still reference the shared prompt block, should that block return to `free_blocks`?',
          devilsAdvocateFollowup:
            'What must happen if request A appends a new token into a partially filled tail block whose `refcount > 1`?',
          directExplanation:
            'Point all 50 block tables at the same physical prompt blocks and track a `refcount[phys_block]`. `free_seq` decrements `refcount` and recycles a block only when it hits `0`. Appending into a shared partial block triggers copy-on-write (allocate fresh block, copy tokens, decrement old refcount).',
          retestQuestion:
            'Why do only the tail partial block (never full interior blocks) ever require copy-on-write during normal autoregressive decoding?',
        },
        drills: [
          {
            id: 'pkr-pc-d1',
            kind: 'explain_why',
            question:
              'Why is a hash of `(parent_block_hash, token_ids_in_block)` used for automatic prefix caching instead of hashing each block independently?',
            expectedConcepts: ['causal', 'context', 'history', 'attention', 'identical prefix', 'chain'],
            contradictionProbe:
              'Can the same 16 tokens produce identical KV vectors if the preceding 100 tokens of the prompt differed?',
            devilsAdvocateFollowup:
              'Why does automatic prefix caching still require exact equality on full blocks only?',
            directExplanation:
              'Because causal attention conditions every key and value on all preceding tokens, a block’s KV cache is reusable ONLY if the entire prefix up through that block matches identically—making chained prefix hashing exact.',
            retestQuestion:
              'If two requests share a 100-token system prompt and diverge at token 101 with `block_size = 16`, how many complete blocks can they share?',
          },
          {
            id: 'pkr-pc-d2',
            kind: 'apply',
            question:
              'Compare beam search with `beam_width = 4` using contiguous KV cache versus paged copy-on-write block tables?',
            expectedConcepts: ['beam', 'fork', 'share', 'copy', 'bandwidth', 'refcount'],
            contradictionProbe:
              'Whenever a beam branches from an existing hypothesis, how many historical blocks need to be duplicated in a paged cache?',
            devilsAdvocateFollowup:
              'When a pruned beam is discarded, how quickly are its unique blocks reclaimed?',
            directExplanation:
              'Contiguous caches must copy megabytes of prefix KV tensors every time a beam forks. Paged COW forks simply copy the tiny list of block IDs and bump refcounts (`O(num_blocks)` ints), recycling pruned beams immediately when refcounts drop to zero.',
            retestQuestion:
              'In `PagedKVCache`, what single extra data structure (one dict/list) enables refcounted sharing?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'pkr-final-1',
        kind: 'final_integrative',
        question:
          'Trace what happens inside `PagedKVCache(num_blocks=3, block_size=2, max_blocks_per_seq=2)` as sequence `"a"` appends 5 tokens and sequence `"b"` interleaves 2 tokens—verify `num_free_blocks()` and explain why no OOM occurs?',
        expectedConcepts: ['evict', 'recycle', 'block table', 'conservation', 'free blocks', 'zero'],
        contradictionProbe:
          'After `"a"` appends tokens 0..3 (2 blocks) and `"b"` appends tokens 0..1 (1 block), how many free blocks remain before `"a"` appends token 4?',
        devilsAdvocateFollowup:
          'When `"a"` appends token 4 with `num_free_blocks() == 0`, why MUST eviction run BEFORE checking `if not self.free_blocks:`?',
        directExplanation:
          'Before token 4, `"a"` holds 2 blocks and `"b"` holds 1 block (`free = 0`). Appending token 4 to `"a"` triggers sliding-window eviction first, releasing `"a"`’s oldest block back to `free_blocks` (`free = 1`), and immediately re-allocates it for token 4 (`free = 0`, 3 total blocks conserved, zero OOM).',
        retestQuestion:
          'What happens if `"b"` tries to append a 3rd token right after that step?',
      },
      {
        id: 'pkr-final-2',
        kind: 'final_integrative',
        question:
          'Explain how a CUDA FlashDecoding / PagedAttention kernel reads logical keys and values during attention without ever concatenating a sequence’s blocks into contiguous memory?',
        expectedConcepts: ['indirect', 'block table', 'gather', 'kernel', 'div', 'mod', 'zero-copy'],
        contradictionProbe:
          'Inside the attention kernel loop over KV block `b_idx`, what single extra array lookup translates `b_idx` to the physical HBM base pointer?',
        devilsAdvocateFollowup:
          'Why is keeping `block_size` a multiple of 16 or 32 critical for coalesced HBM loads inside each physical block?',
        directExplanation:
          'Each thread block iterates over logical block indices `b_idx`, looks up `phys_id = block_table[seq_id, b_idx]`, and loads that contiguous physical KV block straight from HBM into SRAM for online softmax accumulation—zero concatenation copy required.',
        retestQuestion:
          'How does Milakov-Gimelshein online softmax pair naturally with iterating over non-contiguous KV-cache blocks?',
      },
    ],
  },

  // ===========================================================================
  // 6. pytorch-activation-checkpoint
  // ===========================================================================
  'pytorch-activation-checkpoint': {
    problemId: 'pytorch-activation-checkpoint',
    topicTitle: 'Gradient Checkpointing (Rematerialization) Scheduler & Backprop',
    coreMentalModel:
      'Saving only every k-th boundary activation and rematerializing one segment at a time during backward reduces peak activation memory from O(L) to O(√L) at k ≈ √L while reproducing exact reverse-mode gradients.',
    subskills: [
      {
        id: 'sqrt-l-tradeoff',
        name: 'Optimal √L Memory-Compute Trade-Off',
        shortGoal: 'Minimize M(k) = ceil(L/k) + k to pick k* ≈ √L and explain compute overhead.',
        diagnosticProbe: {
          id: 'pac-sl-diag',
          kind: 'diagnostic',
          question:
            'If a sequential network has `L` layers and you save every `k`-th boundary activation plus recompute one active segment of `k` layers during backward, what choice of `k` minimizes peak activation memory?',
          expectedConcepts: ['sqrt(l)', 'am-gm', 'derivative', '2 sqrt(l)', 'balance', 'minimum'],
          contradictionProbe:
            'Minimize `f(k) = L / k + k` by setting `f′(k) = -L / k² + 1 = 0`?',
          devilsAdvocateFollowup:
            'Wait—if you set `k = L` (save ONLY the input `x` and recompute everything), does peak memory beat `k = √L`?',
          directExplanation:
            'Setting `L / k = k` yields `k* = √L`, giving peak memory `≈ 2√L` instead of `O(L)`. Setting `k = L` minimizes saved boundaries (1) but forces holding all `L` activations while backpropagating the single giant segment (`O(L)` peak again!).',
          retestQuestion:
            'For a 100-layer network, compare peak activation count for `k = 1`, `k = 10`, and `k = 100`?',
        },
        drills: [
          {
            id: 'pac-sl-d1',
            kind: 'predict',
            question:
              'For a network with `L = 16` layers and `segment_size = 4`, how many total forward layer evaluations occur across BOTH forward and backward passes combined?',
            expectedConcepts: ['32', '16', '2x', 'one extra', 'recomputed', 'double'],
            contradictionProbe:
              'In the initial forward pass you evaluate 16 layers; in backward you recompute each segment of 4 layers once—how many recomputations total?',
            devilsAdvocateFollowup:
              'Why is total training step time only ~33% slower instead of 2× slower when forward compute doubles?',
            directExplanation:
              'Forward runs 16 layer evaluations and backward recomputes all 16 layers once, totaling 32 forward evaluations. Since backward pass normally costs ~2× a forward pass (3 total forward-equivalents), adding 1 extra forward moves total step cost from 3 to 4 (+33%).',
            retestQuestion:
              'When `segment_size = 1`, why is `recomputed_layers == 0`?',
          },
          {
            id: 'pac-sl-d2',
            kind: 'explain_why',
            question:
              'Why does checkpointing sometimes speed up LLM training wall-clock time even though it executes 33% more FLOPs?',
            expectedConcepts: ['larger batch', 'memory bound', 'utilization', 'oom', 'arithmetic intensity', 'throughput'],
            contradictionProbe:
              'If freeing HBM activations lets you double the micro-batch size on an A100/H100, what happens to GEMM occupancy and memory bandwidth efficiency?',
            devilsAdvocateFollowup:
              'When is activation checkpointing a net slowdown (worth disabling)?',
            directExplanation:
              'Larger batch sizes raise Tensor Core utilization and eliminate gradient-accumulation overhead or PCIe offloading, often boosting tokens/sec despite extra recomputation. If activations already fit comfortably in HBM at optimal batch size, disable checkpointing.',
            retestQuestion:
              'In Transformers, why do engineers sometimes use selective checkpointing (recomputing attention/activations only, not giant linear projections)?',
          },
        ],
      },
      {
        id: 'rematerialization-scheduler',
        name: 'Segment Boundary Saving & Reverse Scheduling',
        shortGoal: 'Track saved checkpoints and drop each segment’s temporary activations immediately after VJP.',
        diagnosticProbe: {
          id: 'pac-rs-diag',
          kind: 'diagnostic',
          question:
            'During the backward pass over segment `[seg_start, seg_end)`, why must you `pop(seg_start)` and `del seg_acts` before moving to the previous segment?',
          expectedConcepts: ['free', 'drop', 'release', 'peak memory', 'accumulate', 'one segment'],
          contradictionProbe:
            'If you keep `seg_acts` alive across all segments, what does `peak_activations` silently grow back to?',
          devilsAdvocateFollowup:
            'Can you safely delete `checkpoints[seg_start]` once `seg_acts` holds `h_start`—could any earlier segment ever need `h_start` again?',
          directExplanation:
            'Reverse-mode visits segments strictly once from end to start, so `h_start` is never needed again after its segment finishes. Popping `checkpoints[seg_start]` and deleting `seg_acts` keeps only one segment live at a time, preserving the `O(√L)` peak.',
          retestQuestion:
            'When `L = 15` is NOT divisible by `segment_size = 4`, what are the exact `[seg_start, seg_end)` ranges executed during backward?',
        },
        drills: [
          {
            id: 'pac-rs-d1',
            kind: 'find_flaw',
            question:
              'What happens in `checkpoint_forward_backward` if a developer checks `i % segment_size == 0` AFTER advancing `curr = _layer_forward(curr, W, b)` instead of BEFORE?',
            expectedConcepts: ['off-by-one', 'missing h_0', 'wrong boundary', 'misalign', 'crash', 'x lost'],
            contradictionProbe:
              'If you save after running layer `0`, is input `x` (`h_0`) ever stored in `checkpoints`?',
            devilsAdvocateFollowup:
              'Without `h_0` saved, can you compute `grad_W[0]` and `grad_x` during backward?',
            directExplanation:
              'Saving after advancing loses the input activation `h_0` (needed for `grad_W[0]`) and shifts every boundary forward by 1, breaking `seg_start` alignment with `layers[seg_start]`. Boundaries must be captured BEFORE running layer `i`.',
            retestQuestion:
              'For `segment_size = 4` and `L = 16`, list the exact indices stored inside `checkpoints` after the forward pass?',
          },
          {
            id: 'pac-rs-d2',
            kind: 'predict',
            question:
              'Why is it essential to keep RNG state identical between forward and backward recomputation if a checkpointed segment contains Dropout?',
            expectedConcepts: ['rng', 'seed', 'dropout', 'mask', 'mismatch', 'wrong gradient'],
            contradictionProbe:
              'If Dropout masks different neurons during recomputation than during the original forward pass, which gradient does backward actually compute?',
            devilsAdvocateFollowup:
              'How does `torch.utils.checkpoint` preserve RNG state automatically for both CPU and CUDA streams?',
            directExplanation:
              'Backward recomputation must evaluate the exact same mathematical function as the forward pass. A different Dropout mask corrupts gradients against the wrong loss graph. PyTorch snapshots CPU/CUDA RNG state on segment entry and restores it during recomputation.',
            retestQuestion:
              'What other stateful ops besides Dropout (like BatchNorm running stats) can silently corrupt results if run twice inside a checkpoint?',
          },
        ],
      },
      {
        id: 'tanh-vjp-exactness',
        name: 'Exact Reverse-Mode Tanh Layer VJP',
        shortGoal: 'Derive delta, grad_W, grad_b, and grad_h from recomputed post-activation a = tanh(z).',
        diagnosticProbe: {
          id: 'pac-tv-diag',
          kind: 'diagnostic',
          question:
            'Given post-activation `a = tanh(W h + b)` and upstream gradient `grad_a`, write the exact gradient with respect to pre-activation `z`, weights `W`, bias `b`, and input `h`?',
          expectedConcepts: ['1 - a^2', 'delta', 'outer product', 'delta * h', 'w^t delta', 'chain rule'],
          contradictionProbe:
            'Since `d/dz tanh(z) = 1 - tanh²(z)`, do we need to cache the pre-activation `z` separately from `a`?',
          devilsAdvocateFollowup:
            'Check matrix shapes: if `W` is `(out_dim, in_dim)`, what shape must `Wᵀ @ delta` have?',
          directExplanation:
            '`delta = grad_a * (1 - a²)`, `grad_W = delta @ hᵀ` (outer product), `grad_b = delta`, and `grad_h = Wᵀ @ delta`. Caching only `a` suffices because `tanh′(z) = 1 - a²` uses `a` directly.',
          retestQuestion:
            'Why does `1 - a²` cause vanishing gradients through deep tanh chains whenever pre-activations `|z|` are large?',
        },
        drills: [
          {
            id: 'pac-tv-d1',
            kind: 'find_flaw',
            question:
              'A learner writes `grad_W[r][c] = delta[c] * h[r]` instead of `delta[r] * h[c]`—why does that fail on non-square layers?',
            expectedConcepts: ['transpose', 'index swap', 'shape mismatch', 'outer product', 'row', 'col'],
            contradictionProbe:
              'In `z[r] = sum_c W[r][c] * h[c]`, what is the partial derivative `∂z[r] / ∂W[r][c]`?',
            devilsAdvocateFollowup:
              'Why is it a great habit to test your analytical backward pass against finite differences `(L(θ+ε) - L(θ-ε)) / (2ε)`?',
            directExplanation:
              'Each row `r` of `W` maps `h` into output neuron `r`, so `∂z[r] / ∂W[r][c] = h[c]`, giving `grad_W[r][c] = delta[r] * h[c]`. Swapping `r` and `c` computes the transposed outer product and fails on rectangular layers.',
            retestQuestion:
              'In `grad_h[c] = sum_r W[r][c] * delta[r]`, why is the summation over `r` (outputs) instead of `c` (inputs)?',
          },
          {
            id: 'pac-tv-d2',
            kind: 'apply',
            question:
              'Why must checkpointed gradients match non-checkpointed gradients to machine precision (~1e-12 to 1e-15 in fp64), NOT just approximately?',
            expectedConcepts: ['exact', 'deterministic', 'same math', 'recompute', 'floating point', 'bit-exact'],
            contradictionProbe:
              'When recomputation runs the exact same layer equations in the exact same order, does it introduce any mathematical approximation?',
            devilsAdvocateFollowup:
              'When running on GPU, what non-deterministic ops could cause tiny `1e-6` differences between original and recomputed tensors?',
            directExplanation:
              'Gradient checkpointing is mathematically exact—it trades memory for identical recomputed activations. In deterministic fp64 CPU code, results match to machine precision; any discrepancy larger than rounding noise indicates a real bug.',
            retestQuestion:
              'If a test finds `loss` matches exactly (`< 1e-12`) but `grad_W[0]` differs by `0.05`, which specific bug should you check first?',
          },
        ],
      },
      {
        id: 'non-uniform-revolve',
        name: 'Memory Budgeting & Optimal Non-Uniform Schedules',
        shortGoal: 'Reason about Revolve schedules and non-uniform segment costs in real architectures.',
        diagnosticProbe: {
          id: 'pac-nr-diag',
          kind: 'diagnostic',
          question:
            'Why is uniform `segment_size = √L` suboptimal when some layers (like quadratic attention) store 10× larger activations than others (like small biases/norms)?',
          expectedConcepts: ['heterogeneous', 'cost', 'attention', 'memory', 'non-uniform', 'selective'],
          contradictionProbe:
            'If a cheap elementwise layer has tiny FLOP cost and huge activation tensor, should you save or recompute it?',
          devilsAdvocateFollowup:
            'Conversely, if a giant matmul is compute-heavy and produces a tiny output tensor, should you save its output or recompute it?',
          directExplanation:
            'Optimal checkpointing weighs activation bytes saved per extra FLOP recomputed: recompute memory-heavy, cheap-FLOP ops (activations, norms, pointwise ops) and save compute-heavy, compact-output results.',
          retestQuestion:
            'How does FlashAttention’s approach to NOT saving the `N × N` attention matrix relate directly to gradient checkpointing?',
        },
        drills: [
          {
            id: 'pac-nr-d1',
            kind: 'explain_why',
            question:
              'What classic algorithm (Griewank’s Revolve) solves optimal checkpoint placement when you are allowed at most `c` snapshots and want to minimize total forward steps for a chain of length `L`?',
            expectedConcepts: ['revolve', 'binomial', 'dynamic programming', 'optimal', 'snapshots', 'logarithmic'],
            contradictionProbe:
              'With fixed memory budget `c`, once a segment finishes backward and frees snapshots, can you recursively checkpoint the prefix using the freed slots?',
            devilsAdvocateFollowup:
              'Why is simple uniform `√L` segmentation still the default inside `torch.utils.checkpoint` for homogeneous Transformer stacks?',
            directExplanation:
              'Revolve uses binomial/DP scheduling to recursively place checkpoints in freed slots, achieving optimal minimal recomputation for a hard snapshot cap `c`. For uniform stacks of identical Transformer blocks, simple `√L` segmentation is easy to express and already close to optimal.',
            retestQuestion:
              'If you have only `c = 2` activation snapshots total for a chain of `L = 10` layers, roughly how does recomputation overhead grow compared to `k = √L`?',
          },
          {
            id: 'pac-nr-d2',
            kind: 'predict',
            question:
              'In `checkpoint_forward_backward`, what happens to `recomputed_layers` and `peak_activations` when `segment_size > len(layers)` (e.g. `k = 20, L = 15`)?',
            expectedConcepts: ['single segment', 'only h_0', 'recompute all 15', 'peak = 16', 'no savings', 'clamp'],
            contradictionProbe:
              'With `k = 20` and `L = 15`, which indices satisfy `i % 20 == 0 and i < 15`?',
            devilsAdvocateFollowup:
              'Compare `k = 20, L = 15` against naive non-checkpointed execution—did checkpointing help or strictly hurt?',
            directExplanation:
              'Only `i = 0` is saved as a checkpoint, so backward recomputes all 15 layers into one giant segment (`seg_acts` length 16). Peak activations stay `16`—identical to naive—while paying 100% extra forward compute! Checkpointing strictly hurts when `k >= L`.',
            retestQuestion:
              'For `L = 15`, verify mathematically that `k = 4` strictly beats BOTH `k = 1` and `k = 15` in peak memory?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'pac-final-1',
        kind: 'final_integrative',
        question:
          'You are training a 64-layer Transformer whose activations alone use 80 GB on an 80 GB GPU—pick the optimal checkpointing interval `k`, estimate both new peak activation memory and extra compute overhead, and explain one PyTorch pitfall to watch for?',
        expectedConcepts: ['k = 8', 'sqrt(64)', '20 gb', '33%', 'dropout', 'rng', 'batchnorm'],
        contradictionProbe:
          'With `L = 64` and `k = 8`, how many activations are live simultaneously (`ceil(64/8) + 8 = 16`) compared to `65` naive?',
        devilsAdvocateFollowup:
          'Does checkpointing shrink parameter weights, optimizer states (Adam m/v), or gradient buffers?',
        directExplanation:
          'Set `k = √64 = 8`: peak activations drop from `65` to `16` (~4× smaller, ~20 GB instead of ~80 GB) at ~33% extra step time. Watch for RNG/stateful ops (Dropout masks, BatchNorm stats). Remember checkpointing only shrinks activations—weights, grads, and Adam states stay unchanged.',
        retestQuestion:
          'Which optimization (ZeRO/FSDP, quantization, LoRA) would you combine with checkpointing if optimizer states alone filled the GPU?',
      },
      {
        id: 'pac-final-2',
        kind: 'final_integrative',
        question:
          'Explain why FlashAttention and activation checkpointing are two instances of the exact same systems principle—and when recomputation beats caching on modern GPUs?',
        expectedConcepts: ['rematerialization', 'hbm', 'bandwidth', 'sram', 'arithmetic intensity', 'flops', 'trade-off'],
        contradictionProbe:
          'On an H100 where FLOP/s grew far faster than HBM bandwidth, is it cheaper to write an intermediate tensor out to HBM and read it back, or recompute it in SRAM?',
        devilsAdvocateFollowup:
          'How do you decide whether an intermediate tensor in a custom Triton/PyTorch op should be saved for backward or recomputed?',
        directExplanation:
          'Both trade cheap, abundant GPU compute (FLOPs) to avoid scarce HBM capacity and slow memory bandwidth. Whenever reading a saved tensor from HBM takes longer than recomputing it from compact inputs already in registers/SRAM (e.g. attention scores `QKᵀ`, activations, norms), recomputation strictly wins.',
        retestQuestion:
          'In FlashAttention backward, which two tiny tensors per row are saved instead of the full `O(N²)` probability matrix `P`?',
      },
    ],
  },
};
