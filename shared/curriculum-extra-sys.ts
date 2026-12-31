import type { ProblemDefinition } from './types.ts';

export const EXTRA_SYS_PROBLEMS: ProblemDefinition[] = [
  // ===========================================================================
  // MATH FOUNDATIONS (Pure Python 3 stdlib)
  // ===========================================================================
  {
    id: 'math-welford-variance',
    slug: 'math-welford-variance',
    title: "Welford's Single-Pass Variance & Chan's Parallel Merge",
    track: 'math',
    tier: 1,
    difficulty: 'foundations',
    estimatedMinutes: 25,
    prerequisites: [],
    tagline:
      'Eliminate catastrophic cancellation in variance under huge offsets and merge streaming shards in parallel.',
    problemStatement:
      "Implement Welford's online algorithm `welford_stats(xs)` returning `(count, mean, m2)` where " +
      '`m2 = sum((x - mean)**2)`, Chan’s associative parallel merge `chan_merge(a, b)` combining two ' +
      '`(count, mean, m2)` tuples, and `variance_from_stats(stats, ddof=0)` returning `m2 / (count - ddof)` ' +
      '(raising `ValueError` when `count <= ddof`). Your implementation must remain accurate even when inputs ' +
      'carry huge offsets like `1e9 + x`, where naive `E[X²] - E[X]²` loses almost all precision in fp64.',
    whyItMatters:
      'Welford and Chan underpin LayerNorm/BatchNorm CUDA kernels, distributed telemetry reducers, and ' +
      'online risk/volatility estimators. Subtracting two giant nearly-equal sums `sum(x²)/n - mean²` silently ' +
      'produces negative variance or garbage digits whenever the signal rides on a large DC offset.',
    mathFormulas: [
      {
        label: "Welford's Online Recurrence",
        latex:
          '\\delta = x_k - \\mu_{k-1}, \\quad \\mu_k = \\mu_{k-1} + \\frac{\\delta}{k}, \\quad \\delta_2 = x_k - \\mu_k, \\quad M_{2,k} = M_{2,k-1} + \\delta \\cdot \\delta_2',
        explanation:
          'Updating M2 using the product of pre-update and post-update residuals keeps every intermediate term centered around the mean and guarantees M2 >= 0.',
      },
      {
        label: "Chan's Parallel Merge",
        latex:
          'n = n_A + n_B, \\quad \\delta = \\mu_B - \\mu_A, \\quad \\mu = \\mu_A + \\delta \\frac{n_B}{n}, \\quad M_2 = M_{2,A} + M_{2,B} + \\delta^2 \\frac{n_A n_B}{n}',
        explanation:
          'Makes (n, μ, M2) a commutative monoid with identity (0, 0, 0) so shards can be reduced in arbitrary trees across threads, warps, or hosts.',
      },
      {
        label: 'Naive Cancellation Error',
        latex:
          '\\operatorname{Var}_{\\text{naive}}(c + X) = \\frac{1}{n}\\sum (c + x_i)^2 - (c + \\bar{x})^2 \\approx O\\!\\left(c^2 \\varepsilon_{\\text{mach}}\\right)',
        explanation:
          'When c = 1e9 and σ = 1, c² = 1e18 so 53-bit fp64 rounding (~1e-16 relative) injects ~100 of absolute noise into a variance of ~1.',
      },
    ],
    scene3D: {
      type: 'warp-reduction-3d',
      title: 'Monoid Tree Reduction for (n, μ, M2)',
      subtitle: 'Parallel shards fold (count, mean, m2) via Chan’s merge without revisiting raw samples.',
      defaultParams: { warpSize: 32, activeStep: 1, warpsPerBlock: 4 },
      annotations: [
        { label: 'Centered Residual δ', detail: 'Keeps δ = x - μ small even at 1e9 offset', color: '#22c55e' },
        { label: 'Chan Cross Term', detail: 'δ² · (nA · nB / n) accounts for between-shard variance', color: '#a855f7' },
        { label: 'Identity (0, 0, 0)', detail: 'Empty partitions merge cleanly as no-ops', color: '#38bdf8' },
      ],
    },
    language: 'python',
    starterCode: `def welford_stats(xs):
    """Single-pass Welford algorithm returning (count, mean, m2)."""
    count = 0
    mean = 0.0
    m2 = 0.0
    # TODO: Update count, mean, and m2 using delta = x - mean and delta2 = x - new_mean
    return (count, mean, m2)


def chan_merge(a, b):
    """Associatively merge two (count, mean, m2) tuples using Chan's parallel formula."""
    n1, mean1, m2_1 = a
    n2, mean2, m2_2 = b
    # TODO: Handle empty identity (count == 0) and apply Chan's merge equations
    return (0, 0.0, 0.0)


def variance_from_stats(stats, ddof=0):
    """Return variance = m2 / (count - ddof), raising ValueError if count <= ddof."""
    count, _mean, m2 = stats
    # TODO: Validate count > ddof and return m2 / (count - ddof)
    return 0.0
`,
    referenceSolution: `def welford_stats(xs):
    """Single-pass Welford algorithm returning (count, mean, m2)."""
    count = 0
    mean = 0.0
    m2 = 0.0
    for x in xs:
        x = float(x)
        count += 1
        delta = x - mean
        mean += delta / count
        delta2 = x - mean
        m2 += delta * delta2
    return (count, mean, m2)


def chan_merge(a, b):
    """Associatively merge two (count, mean, m2) tuples using Chan's parallel formula."""
    n1, mean1, m2_1 = a
    n2, mean2, m2_2 = b
    if n1 == 0:
        return (n2, float(mean2), float(m2_2))
    if n2 == 0:
        return (n1, float(mean1), float(m2_1))
    n = n1 + n2
    delta = mean2 - mean1
    mean = mean1 + delta * (n2 / n)
    m2 = m2_1 + m2_2 + (delta * delta) * (n1 * n2 / n)
    return (n, mean, m2)


def variance_from_stats(stats, ddof=0):
    """Return variance = m2 / (count - ddof), raising ValueError if count <= ddof."""
    count, _mean, m2 = stats
    if count <= ddof:
        raise ValueError(f"Cannot compute variance with count={count} and ddof={ddof}")
    return m2 / (count - ddof)
`,
    hints: [
      'Compute `delta = x - mean` BEFORE updating `mean += delta / count`, then compute `delta2 = x - mean` AFTER updating `mean` and accumulate `m2 += delta * delta2`.',
      'In `chan_merge`, return the other tuple immediately whenever `n1 == 0` or `n2 == 0` to avoid division by zero.',
      'For numerical accuracy in `chan_merge`, compute `mean = mean1 + delta * (n2 / n)` rather than `(n1 * mean1 + n2 * mean2) / n`.',
    ],
    testCases: [
      {
        id: 'welford-huge-offset',
        name: 'Catastrophic cancellation immunity at 1e9 offset',
        description: 'Matches exact variance for data shifted by 1e9 where naive E[X^2] - E[X]^2 fails.',
        verificationCode: `
base = [1.0, 2.0, 3.0, 4.0, 5.0]
shifted = [1e9 + x for x in base]
n, mean, m2 = welford_stats(shifted)
assert n == 5
assert abs(mean - (1e9 + 3.0)) < 1e-6, f"mean mismatch: {mean}"
assert abs(m2 - 10.0) < 1e-6, f"m2 mismatch: {m2}"
assert abs(variance_from_stats((n, mean, m2), ddof=0) - 2.0) < 1e-6
assert abs(variance_from_stats((n, mean, m2), ddof=1) - 2.5) < 1e-6
`,
      },
      {
        id: 'welford-chan-merge',
        name: 'Chan parallel merge equivalence & associativity',
        description: 'Merging arbitrary shifted shards reproduces single-pass Welford stats and respects empty identity.',
        verificationCode: `
xs = [1e8 + v for v in [2.5, -1.0, 7.25, 0.0, 4.5, -3.25, 9.0, 1.5, 6.0]]
full = welford_stats(xs)
s1 = welford_stats(xs[:2])
s2 = welford_stats(xs[2:6])
s3 = welford_stats(xs[6:])
left = chan_merge(chan_merge(s1, s2), s3)
right = chan_merge(s1, chan_merge(s2, s3))
assert full[0] == len(xs)
for merged in (left, right):
    assert merged[0] == full[0]
    assert abs(merged[1] - full[1]) < 1e-7
    assert abs(merged[2] - full[2]) < 1e-6
empty = (0, 0.0, 0.0)
assert chan_merge(empty, s2) == s2
assert chan_merge(s2, empty) == s2
`,
      },
      {
        id: 'welford-edge-cases',
        name: 'Empty, single-element, and invalid ddof guards',
        description: 'Handles zero-length and constant streams cleanly and raises ValueError when count <= ddof.',
        verificationCode: `
assert welford_stats([]) == (0, 0.0, 0.0)
assert welford_stats([42.0]) == (1, 42.0, 0.0)
const_stats = welford_stats([1e9 + 7.0] * 100)
assert const_stats[0] == 100 and const_stats[2] == 0.0
try:
    variance_from_stats((1, 5.0, 0.0), ddof=1)
    assert False, "Expected ValueError when count <= ddof"
except ValueError:
    pass
try:
    variance_from_stats((0, 0.0, 0.0), ddof=0)
    assert False, "Expected ValueError when count == 0"
except ValueError:
    pass
`,
      },
    ],
    extensions: {
      quant: 'Compute rolling factor z-scores and realized volatility over price streams whose levels sit orders of magnitude above daily returns.',
      hft: 'Map Chan’s merge onto SIMD lanes and multi-threaded tick aggregators to publish live variance across exchange feeds in one pass.',
      math: 'Prove Welford’s invariant M2_k = M2_{k-1} + (x_k - μ_{k-1})(x_k - μ_k) by expanding the sum of squared deviations and canceling the linear cross term.',
    },
  },
  {
    id: 'math-cholesky-spd',
    slug: 'math-cholesky-spd',
    title: 'Cholesky Decomposition A = L Lᵀ & Correlated Sampling',
    track: 'math',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 35,
    prerequisites: ['math-welford-variance'],
    tagline:
      'Factor symmetric positive-definite covariance matrices into lower-triangular L for O(n²) linear solves and Gaussian sampling.',
    problemStatement:
      'Implement pure-Python `cholesky(A)` computing the lower-triangular factor `L` such that `A = L Lᵀ` ' +
      'for any symmetric positive-definite (SPD) matrix `A` (represented as a list of row lists). Raise `ValueError` ' +
      'if `A` is empty, non-square, non-symmetric (tolerance `1e-9`), or not positive definite (`diag <= 0`). ' +
      'Also implement `solve_cholesky(L, b)` to solve `L Lᵀ x = b` via forward and backward substitution, and ' +
      '`sample_correlated(L, z)` computing `L z` to turn uncorrelated standard normals into correlated samples.',
    whyItMatters:
      'Cholesky runs twice as fast as LU factorization without pivoting and stays unconditionally stable on SPD matrices. ' +
      'It drives Gaussian Process posteriors, Kalman filters, Ridge regression normal equations, and correlated multi-asset Monte Carlo.',
    mathFormulas: [
      {
        label: 'Cholesky-Banachiewicz Recurrence',
        latex:
          'L_{ii} = \\sqrt{A_{ii} - \\sum_{k=0}^{i-1} L_{ik}^2}, \\quad L_{ij} = \\frac{1}{L_{jj}}\\left(A_{ij} - \\sum_{k=0}^{j-1} L_{ik} L_{jk}\\right) \\; (i > j)',
        explanation:
          'Row-by-row construction hits positive pivots if and only if A is symmetric positive definite.',
      },
      {
        label: 'Two-Step Triangular Solve',
        latex: 'L\\mathbf{y} = \\mathbf{b} \\quad \\Longrightarrow \\quad L^\\top \\mathbf{x} = \\mathbf{y}',
        explanation:
          'Once factored in n³/3 flops, each new right-hand side b costs only O(n²) via forward and backward substitution.',
      },
      {
        label: 'Correlated Gaussian Transform',
        latex: '\\mathbf{x} = L\\mathbf{z}, \\; \\mathbf{z} \\sim \\mathcal{N}(0, I) \\quad \\Longrightarrow \\quad \\operatorname{Cov}(\\mathbf{x}) = L I L^\\top = \\Sigma',
        explanation:
          'Applying L to independent unit normals produces samples with exact target covariance Σ.',
      },
    ],
    scene3D: {
      type: 'tiled-matmul-3d',
      title: 'Lower-Triangular Factorization A = L Lᵀ',
      subtitle: 'Diagonal pivots capture remaining Schur variance while off-diagonals eliminate correlations.',
      defaultParams: { m: 8, n: 8, k: 8, tileSize: 4 },
      annotations: [
        { label: 'Diagonal Pivot L[i][i]', detail: 'sqrt(A[i][i] - sum L[i][k]^2) must stay strictly > 0', color: '#22c55e' },
        { label: 'Lower Entries L[i][j]', detail: 'Dot product against already-solved row j divided by L[j][j]', color: '#a855f7' },
        { label: 'Upper Zero Triangle', detail: 'Strictly zero for j > i; transpose gives Lᵀ', color: '#38bdf8' },
      ],
    },
    language: 'python',
    starterCode: `import math


def cholesky(A):
    """Return lower-triangular L such that A = L @ L.T for SPD matrix A.

    Raises ValueError if A is empty, non-square, non-symmetric, or not SPD.
    """
    n = len(A)
    if n == 0:
        raise ValueError("Matrix must be non-empty")
    # TODO: Validate square & symmetric (tol 1e-9)
    # TODO: Compute lower-triangular factor L row by row, raising ValueError if pivot <= 0
    return [[0.0] * n for _ in range(n)]


def solve_cholesky(L, b):
    """Solve (L @ L.T) x = b using forward substitution then backward substitution."""
    n = len(L)
    # TODO: Solve L y = b forward
    # TODO: Solve L.T x = y backward
    return [0.0] * n


def sample_correlated(L, z):
    """Transform standard normal vector z into correlated sample L @ z."""
    # TODO: Compute lower-triangular matrix-vector product L @ z
    return [0.0] * len(L)
`,
    referenceSolution: `import math


def cholesky(A):
    """Return lower-triangular L such that A = L @ L.T for SPD matrix A.

    Raises ValueError if A is empty, non-square, non-symmetric, or not SPD.
    """
    n = len(A)
    if n == 0:
        raise ValueError("Matrix must be non-empty")
    for row in A:
        if len(row) != n:
            raise ValueError("Matrix must be square")
    for i in range(n):
        for j in range(i + 1, n):
            if abs(A[i][j] - A[j][i]) > 1e-9:
                raise ValueError("Matrix must be symmetric")

    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = A[i][i] - s
                if val <= 0.0:
                    raise ValueError(f"Matrix is not positive definite at index {i} (val={val})")
                L[i][j] = math.sqrt(val)
            else:
                L[i][j] = (A[i][j] - s) / L[j][j]
    return L


def solve_cholesky(L, b):
    """Solve (L @ L.T) x = b using forward substitution then backward substitution."""
    n = len(L)
    if len(b) != n:
        raise ValueError("Vector length must match matrix dimension")
    y = [0.0] * n
    for i in range(n):
        s = sum(L[i][k] * y[k] for k in range(i))
        y[i] = (b[i] - s) / L[i][i]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(L[k][i] * x[k] for k in range(i + 1, n))
        x[i] = (y[i] - s) / L[i][i]
    return x


def sample_correlated(L, z):
    """Transform standard normal vector z into correlated sample L @ z."""
    n = len(L)
    if len(z) != n:
        raise ValueError("Vector length must match matrix dimension")
    return [sum(L[i][k] * z[k] for k in range(i + 1)) for i in range(n)]
`,
    hints: [
      'Iterate `i` from `0` to `n - 1` and `j` from `0` to `i`. Subtract `sum(L[i][k] * L[j][k] for k in range(j))` from `A[i][j]`.',
      'On the diagonal (`i == j`), verify `val = A[i][i] - s > 0.0` before taking `math.sqrt(val)`; otherwise raise `ValueError`.',
      'In backward substitution for `Lᵀ x = y`, remember `(Lᵀ)[i][k]` equals `L[k][i]` for `k > i`.',
    ],
    testCases: [
      {
        id: 'cholesky-factor-exact',
        name: 'Exact L @ Lᵀ reconstruction',
        description: 'Factorizes a 4x4 SPD covariance matrix into lower-triangular L and reconstructs A within 1e-10.',
        verificationCode: `
A = [
    [4.0, 1.2, -0.8, 0.4],
    [1.2, 3.0, 0.5, -0.2],
    [-0.8, 0.5, 2.5, 0.7],
    [0.4, -0.2, 0.7, 1.8],
]
L = cholesky(A)
n = len(A)
for i in range(n):
    assert L[i][i] > 0.0
    for j in range(i + 1, n):
        assert L[i][j] == 0.0, f"Upper triangle not zero at ({i},{j})"
for i in range(n):
    for j in range(n):
        reconstructed = sum(L[i][k] * L[j][k] for k in range(n))
        assert abs(reconstructed - A[i][j]) < 1e-10
`,
      },
      {
        id: 'cholesky-solve-and-sample',
        name: 'Linear solve A x = b & correlated transform',
        description: 'Solves SPD system via forward/back substitution and checks L z matches full matvec.',
        verificationCode: `
A = [
    [6.0, 3.0, 2.0],
    [3.0, 5.0, 1.0],
    [2.0, 1.0, 4.0],
]
b = [14.0, 11.0, 10.0]
L = cholesky(A)
x = solve_cholesky(L, b)
for i in range(3):
    Ax_i = sum(A[i][j] * x[j] for j in range(3))
    assert abs(Ax_i - b[i]) < 1e-10
z = [1.5, -0.5, 2.0]
s = sample_correlated(L, z)
for i in range(3):
    expected = sum(L[i][k] * z[k] for k in range(3))
    assert abs(s[i] - expected) < 1e-12
# Empirical covariance check with simple orthogonal basis vectors
basis = [[1.0 if i == j else 0.0 for i in range(3)] for j in range(3)]
cols = [sample_correlated(L, e) for e in basis]
for i in range(3):
    for j in range(3):
        cov = sum(cols[k][i] * cols[k][j] for k in range(3))
        assert abs(cov - A[i][j]) < 1e-10
`,
      },
      {
        id: 'cholesky-reject-invalid',
        name: 'Rejects indefinite, singular, and non-symmetric matrices',
        description: 'Raises ValueError on negative eigenvalue, zero pivot, asymmetric, or empty matrices.',
        verificationCode: `
for bad in [
    [],
    [[1.0, 2.0]],
    [[1.0, 2.0], [1.0, 3.0]],
    [[1.0, 2.0], [2.0, 1.0]],
    [[1.0, 1.0], [1.0, 1.0]],
    [[-4.0, 0.0], [0.0, 2.0]],
]:
    try:
        cholesky(bad)
        assert False, f"Expected ValueError for {bad}"
    except ValueError:
        pass
`,
      },
    ],
    extensions: {
      quant: 'Factor shrunk Ledoit-Wolf asset covariance matrices with Cholesky for Markowitz portfolio optimization and multi-asset Monte Carlo VaR.',
      hft: 'In factor-risk models, low-rank + diagonal Woodbury updates avoid recomputing the full O(n³) Cholesky on every tick.',
      math: 'Show that the condition number κ(L) = √κ(A), making Cholesky factorization half as sensitive as forming normal equations AᵀA directly.',
    },
  },
  {
    id: 'math-conjugate-gradient',
    slug: 'math-conjugate-gradient',
    title: 'Preconditioned Conjugate Gradient (PCG) Krylov Solver',
    track: 'math',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 40,
    prerequisites: ['math-cholesky-spd'],
    tagline:
      'Solve large SPD linear systems iteratively in Krylov subspaces using Jacobi diagonal preconditioning.',
    problemStatement:
      'Implement `conjugate_gradient(A, b, tol=1e-10, max_iter=200)` solving the SPD linear system `A x = b` ' +
      'with Jacobi diagonal preconditioning `M = diag(A)` (`z = r / diag(A)`). Start from `x = 0`, iterate until ' +
      '`||r||₂ <= tol` or `max_iter` is reached, and return `(x, num_iters)`. Raise `ValueError` for empty/non-square ' +
      'inputs, dimension mismatches, non-positive diagonal entries, or non-positive curvature `pᵀ A p <= 0`.',
    whyItMatters:
      'Direct Cholesky costs O(n³) time and O(n²) memory, becoming infeasible once n reaches 100k+. ' +
      'PCG only needs matrix-vector products `A p`, scales to sparse/implicit operators (Hessian-vector products in second-order ML), ' +
      'and Jacobi preconditioning slashes the effective condition number κ(M⁻¹A) when variable scales differ wildly.',
    mathFormulas: [
      {
        label: 'PCG Update Equations',
        latex:
          '\\alpha_k = \\frac{r_k^\\top z_k}{p_k^\\top A p_k}, \\quad x_{k+1} = x_k + \\alpha_k p_k, \\quad r_{k+1} = r_k - \\alpha_k A p_k',
        explanation:
          'Chooses the exact step length minimizing the quadratic energy ½xᵀAx − bᵀx along search direction p_k.',
      },
      {
        label: 'Preconditioned Direction Update',
        latex:
          'z_{k+1} = M^{-1} r_{k+1}, \\quad \\beta_k = \\frac{r_{k+1}^\\top z_{k+1}}{r_k^\\top z_k}, \\quad p_{k+1} = z_{k+1} + \\beta_k p_k',
        explanation:
          'Maintains M⁻¹-transformed A-conjugacy (p_iᵀ A p_j = 0 for i ≠ j) using only two vectors of history.',
      },
      {
        label: 'Convergence Bound',
        latex:
          '\\|x_k - x^*\\|_A \\le 2 \\left(\\frac{\\sqrt{\\kappa} - 1}{\\sqrt{\\kappa} + 1}\\right)^k \\|x_0 - x^*\\|_A',
        explanation:
          'Diagonal scaling M = diag(A) shrinks κ = λ_max / λ_min dramatically on diagonally scaled systems.',
      },
    ],
    scene3D: {
      type: 'tiled-matmul-3d',
      title: 'A-Conjugate Krylov Descent',
      subtitle: 'Jacobi preconditioning turns elongated elliptical contours into near-spherical steps.',
      defaultParams: { m: 8, n: 8, k: 8, tileSize: 2 },
      annotations: [
        { label: 'Residual r_k', detail: 'b − A x_k measured in L2 norm for stopping check', color: '#ef4444' },
        { label: 'Preconditioned z_k', detail: 'z_k = r_k / diag(A) rescales steep axes', color: '#a855f7' },
        { label: 'A-Conjugate p_k', detail: 'Never undoes progress made along earlier search directions', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import math


def conjugate_gradient(A, b, tol=1e-10, max_iter=200):
    """Solve SPD system A x = b with Jacobi-preconditioned Conjugate Gradient.

    Returns (x, num_iters) where ||b - A x||_2 <= tol or num_iters == max_iter.
    """
    n = len(A)
    if n == 0 or len(b) != n:
        raise ValueError("Invalid system dimensions")
    # TODO: Validate square matrix and strictly positive diagonal entries for Jacobi M = diag(A)
    # TODO: Initialize x = 0, r = b, z = M^-1 r, p = z, rz_old = dot(r, z)
    # TODO: Run PCG loop checking pAp > 0 and ||r||_2 <= tol
    return [0.0] * n, 0
`,
    referenceSolution: `import math


def _dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def _matvec(A, v):
    return [_dot(row, v) for row in A]


def conjugate_gradient(A, b, tol=1e-10, max_iter=200):
    """Solve SPD system A x = b with Jacobi-preconditioned Conjugate Gradient.

    Returns (x, num_iters) where ||b - A x||_2 <= tol or num_iters == max_iter.
    """
    n = len(A)
    if n == 0 or len(b) != n:
        raise ValueError("Invalid system dimensions")
    for row in A:
        if len(row) != n:
            raise ValueError("Matrix must be square")

    inv_diag = []
    for i in range(n):
        if A[i][i] <= 0.0:
            raise ValueError(f"Non-positive diagonal entry at index {i}: {A[i][i]}")
        inv_diag.append(1.0 / A[i][i])

    x = [0.0] * n
    r = [float(v) for v in b]
    if math.sqrt(_dot(r, r)) <= tol:
        return x, 0

    z = [inv_diag[i] * r[i] for i in range(n)]
    p = list(z)
    rz_old = _dot(r, z)

    for k in range(1, max_iter + 1):
        Ap = _matvec(A, p)
        pAp = _dot(p, Ap)
        if pAp <= 0.0:
            raise ValueError(f"Matrix is not positive definite (p^T A p = {pAp})")

        alpha = rz_old / pAp
        for i in range(n):
            x[i] += alpha * p[i]
            r[i] -= alpha * Ap[i]

        if math.sqrt(_dot(r, r)) <= tol:
            return x, k

        z = [inv_diag[i] * r[i] for i in range(n)]
        rz_new = _dot(r, z)
        beta = rz_new / rz_old
        for i in range(n):
            p[i] = z[i] + beta * p[i]
        rz_old = rz_new

    return x, max_iter
`,
    hints: [
      'Check `math.sqrt(_dot(r, r)) <= tol` before the loop so a zero right-hand side returns `([0.0] * n, 0)` immediately without dividing by zero.',
      'Jacobi preconditioning applies `z[i] = r[i] / A[i][i]`—store `inv_diag[i] = 1.0 / A[i][i]` once outside the loop and reject any `A[i][i] <= 0.0`.',
      'Guard `pAp <= 0.0` before computing `alpha = rz_old / pAp` so indefinite matrices raise `ValueError` instead of diverging silently.',
    ],
    testCases: [
      {
        id: 'pcg-spd-accuracy',
        name: 'Exact residual convergence on SPD matrix',
        description: 'Solves a 5x5 diagonally dominant SPD system to residual < 1e-10 within n iterations.',
        verificationCode: `
import math
A = [
    [10.0, 1.0, 0.5, 0.0, 0.2],
    [1.0, 8.0, 1.2, 0.4, 0.0],
    [0.5, 1.2, 6.0, 0.8, 0.3],
    [0.0, 0.4, 0.8, 9.0, 1.1],
    [0.2, 0.0, 0.3, 1.1, 7.0],
]
b = [1.0, -2.0, 3.5, 0.5, -1.5]
x, iters = conjugate_gradient(A, b, tol=1e-10, max_iter=50)
res = [b[i] - sum(A[i][j] * x[j] for j in range(5)) for i in range(5)]
assert math.sqrt(sum(v * v for v in res)) <= 1e-10
assert 1 <= iters <= 15, f"unexpected iters: {iters}"
`,
      },
      {
        id: 'pcg-jacobi-precond',
        name: 'Jacobi preconditioner collapses ill-conditioned scaling',
        description: 'Converges in 1 iteration on a wildly scaled diagonal matrix (κ = 1e6) and handles zero RHS.',
        verificationCode: `
import math
diag_vals = [1e6, 1e4, 1e2, 1.0, 1e-2, 1.0]
n = len(diag_vals)
A = [[diag_vals[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
b = [100.0, -50.0, 10.0, 3.0, -0.1, 7.0]
x, iters = conjugate_gradient(A, b, tol=1e-10, max_iter=50)
assert iters == 1, f"Jacobi PCG should solve diagonal system in 1 iter, got {iters}"
for i in range(n):
    assert abs(x[i] - b[i] / diag_vals[i]) < 1e-10
x0, it0 = conjugate_gradient(A, [0.0] * n)
assert it0 == 0 and all(v == 0.0 for v in x0)
`,
      },
      {
        id: 'pcg-reject-non-spd',
        name: 'Rejects indefinite and zero-diagonal matrices',
        description: 'Raises ValueError when diag <= 0 or curvature p^T A p <= 0.',
        verificationCode: `
for A, b in [
    ([[0.0, 1.0], [1.0, 2.0]], [1.0, 1.0]),
    ([[-2.0, 0.0], [0.0, 3.0]], [1.0, 1.0]),
    ([[1.0, 5.0], [5.0, 1.0]], [1.0, -1.0]),
]:
    try:
        conjugate_gradient(A, b)
        assert False, f"Expected ValueError for {A}"
    except ValueError:
        pass
`,
      },
    ],
    extensions: {
      quant: 'Solve huge regularized portfolio optimization and Gaussian Process Kriging linear systems with matrix-free Hessian-vector products.',
      hft: 'Compare Conjugate Gradient with fixed-budget early stopping for low-latency Ridge/Kalman updates inside tight tick deadlines.',
      math: 'Show that in exact arithmetic PCG finds the exact solution in at most n iterations because the Krylov basis spans ℝⁿ, and fewer when eigenvalues cluster.',
    },
  },

  // ===========================================================================
  // PYTORCH LOW-LEVEL INTERNALS (Pure Python 3 stdlib)
  // ===========================================================================
  {
    id: 'pytorch-broadcast-einsum',
    slug: 'pytorch-broadcast-einsum',
    title: 'Zero-Stride Broadcasting & Strided Index Contraction',
    track: 'pytorch',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 30,
    prerequisites: ['pytorch-strides-views'],
    tagline:
      'Model PyTorch broadcasting rules via zero-stride expansion and contract arbitrary strided 2D views directly from 1D storage.',
    problemStatement:
      'Implement pure-Python equivalents of PyTorch’s broadcasting and strided matmul dispatch metadata: ' +
      '(1) `broadcast_shapes(a, b)` returning the right-aligned broadcasted shape tuple or raising `ValueError` on incompatibility; ' +
      '(2) `broadcast_strides(shape, strides, target_shape)` prepending `(0,)` for added leading dims and setting stride `0` ' +
      'whenever an original dim of size `1` expands to `target_dim > 1` (while preserving original strides for unchanged dims); ' +
      '(3) `strided_matmul_2d(a_data, a_shape, a_strides, a_offset, b_data, b_shape, b_strides, b_offset)` computing `(M, K) @ (K, N)` ' +
      'directly over raw 1D buffers, offsets, and arbitrary strides (including transposed, sliced, or stride-0 broadcasted views), ' +
      'returning a contiguous row-major flat list of length `M * N`.',
    whyItMatters:
      'PyTorch never duplicates memory when broadcasting `(1, 4096)` against `(128, 4096)`—it simply sets the stride to `0`. ' +
      'Knowing how stride-0 views interact with index arithmetic lets you write zero-copy attention masks, bias adds, and custom GEMM kernels.',
    mathFormulas: [
      {
        label: 'Right-Aligned Broadcast Rule',
        latex:
          'd_{\\text{out}} = \\begin{cases} \\max(d_a, d_b) & \\text{if } d_a = d_b \\text{ or } d_a = 1 \\text{ or } d_b = 1 \\\\ \\text{error} & \\text{otherwise} \\end{cases}',
        explanation:
          'Missing leading dimensions are padded with size 1 on the left before checking each axis pair.',
      },
      {
        label: 'Zero-Stride Expansion',
        latex:
          's^{\\prime}_k = \\begin{cases} 0 & \\text{if padded or } (N_k = 1 \\land N^{\\prime}_k > 1) \\\\ s_k & \\text{otherwise} \\end{cases}',
        explanation:
          'With stride 0, incrementing index i_k adds i_k · 0 = 0 to the flat storage address, reusing the single value with zero memory copy.',
      },
      {
        label: 'Strided 2D Contraction',
        latex:
          'C[i \\cdot N + j] = \\sum_{k=0}^{K-1} A_{\\text{buf}}[o_A + i s_{A,0} + k s_{A,1}] \\cdot B_{\\text{buf}}[o_B + k s_{B,0} + j s_{B,1}]',
        explanation:
          'Handles row-major, column-major (transposed), sliced sub-matrices, and broadcasted rank-1 vectors in a single kernel.',
      },
    ],
    scene3D: {
      type: 'tensor-strides-3d',
      title: 'Stride-0 Broadcasting & Strided GEMM',
      subtitle: 'Zero-stride axes alias a single backing slice across an entire virtual dimension.',
      defaultParams: { rows: 4, cols: 4, transposed: 1, offset: 0 },
      annotations: [
        { label: 'Stride = 0 Axis', detail: 'Every logical index reads the exact same storage address', color: '#22c55e' },
        { label: 'Offset o_A / o_B', detail: 'Starts contraction inside a sliced sub-view without copying', color: '#f97316' },
        { label: 'Arbitrary Stride', detail: 'Works identically for contiguous, transposed, and strided views', color: '#38bdf8' },
      ],
    },
    language: 'python',
    starterCode: `def broadcast_shapes(a, b):
    """Return PyTorch right-aligned broadcasted shape tuple or raise ValueError."""
    # TODO: Align shapes from the right; pad missing leading dims with 1
    return ()


def broadcast_strides(shape, strides, target_shape):
    """Return broadcasted stride tuple matching target_shape using stride=0 on expanded dims."""
    if len(shape) != len(strides):
        raise ValueError("shape and strides must have equal length")
    if len(target_shape) < len(shape):
        raise ValueError("target_shape cannot have fewer dimensions than shape")
    # TODO: Prepend 0 strides for added leading dims; set stride=0 when dim==1 expands to target>1
    return ()


def strided_matmul_2d(
    a_data, a_shape, a_strides, a_offset,
    b_data, b_shape, b_strides, b_offset,
):
    """Compute (M, K) @ (K, N) directly from 1D storage buffers, offsets, and strides.

    Returns a contiguous row-major flat list of length M * N.
    """
    if len(a_shape) != 2 or len(b_shape) != 2:
        raise ValueError("Both operands must be 2D")
    # TODO: Validate inner dim K match and accumulate over raw strided indices
    return []
`,
    referenceSolution: `def broadcast_shapes(a, b):
    """Return PyTorch right-aligned broadcasted shape tuple or raise ValueError."""
    a = tuple(a)
    b = tuple(b)
    ndim = max(len(a), len(b))
    out = [0] * ndim
    for i in range(1, ndim + 1):
        da = a[-i] if i <= len(a) else 1
        db = b[-i] if i <= len(b) else 1
        if da == db:
            out[-i] = da
        elif da == 1:
            out[-i] = db
        elif db == 1:
            out[-i] = da
        else:
            raise ValueError(f"Shapes {a} and {b} are not broadcastable at dim {-i}")
    return tuple(out)


def broadcast_strides(shape, strides, target_shape):
    """Return broadcasted stride tuple matching target_shape using stride=0 on expanded dims."""
    shape = tuple(shape)
    strides = tuple(strides)
    target_shape = tuple(target_shape)
    if len(shape) != len(strides):
        raise ValueError("shape and strides must have equal length")
    if len(target_shape) < len(shape):
        raise ValueError("target_shape cannot have fewer dimensions than shape")

    pad = len(target_shape) - len(shape)
    out = [0] * pad
    for dim, stride, target in zip(shape, strides, target_shape[pad:]):
        if dim == target:
            out.append(stride)
        elif dim == 1:
            out.append(0)
        else:
            raise ValueError(f"Cannot broadcast shape {shape} to {target_shape}")
    return tuple(out)


def strided_matmul_2d(
    a_data, a_shape, a_strides, a_offset,
    b_data, b_shape, b_strides, b_offset,
):
    """Compute (M, K) @ (K, N) directly from 1D storage buffers, offsets, and strides.

    Returns a contiguous row-major flat list of length M * N.
    """
    if len(a_shape) != 2 or len(b_shape) != 2:
        raise ValueError("Both operands must be 2D")
    M, K_a = a_shape
    K_b, N = b_shape
    if K_a != K_b:
        raise ValueError(f"Incompatible matmul shapes {a_shape} and {b_shape}")
    sa0, sa1 = a_strides
    sb0, sb1 = b_strides
    out = [0.0] * (M * N)
    for i in range(M):
        a_row = a_offset + i * sa0
        out_row = i * N
        for j in range(N):
            b_col = b_offset + j * sb1
            acc = 0.0
            for k in range(K_a):
                acc += a_data[a_row + k * sa1] * b_data[b_col + k * sb0]
            out[out_row + j] = acc
    return out
`,
    hints: [
      'Walk shapes from right to left using negative indexing (`-1, -2, ...`), treating any missing leading dimension as `1`.',
      'In `broadcast_strides`, prepend `len(target_shape) - len(shape)` zeros first, then check each aligned `(dim, stride, target)` triple: keep `stride` if `dim == target`, emit `0` if `dim == 1`, else raise `ValueError`.',
      'In `strided_matmul_2d`, remember the contraction index `k` advances `a` by `sa1` and `b` by `sb0` starting from `a_offset + i * sa0` and `b_offset + j * sb1`.',
    ],
    testCases: [
      {
        id: 'broadcast-shapes-rules',
        name: 'Right-aligned shape broadcasting & rejection',
        description: 'Handles rank mismatches, size-1 expansion, empty scalar shapes, and rejects incompatible axes.',
        verificationCode: `
assert broadcast_shapes((2, 1, 4), (3, 1)) == (2, 3, 4)
assert broadcast_shapes((5,), (3, 2, 5)) == (3, 2, 5)
assert broadcast_shapes((), (4, 3)) == (4, 3)
try:
    broadcast_shapes((2, 3), (2, 4))
    assert False, "Expected ValueError"
except ValueError:
    pass
`,
      },
      {
        id: 'broadcast-zero-strides',
        name: 'Zero-stride expansion without copies',
        description: 'Prepends 0 strides for leading dims and replaces stride with 0 only on expanded size-1 axes.',
        verificationCode: `
assert broadcast_strides((1, 4), (4, 1), (3, 4)) == (0, 1)
assert broadcast_strides((3, 1), (1, 1), (2, 3, 5)) == (0, 1, 0)
assert broadcast_strides((1, 4), (99, 1), (1, 4)) == (99, 1)
try:
    broadcast_strides((2, 4), (4, 1), (3, 4))
    assert False, "Expected ValueError"
except ValueError:
    pass
`,
      },
      {
        id: 'strided-matmul-views',
        name: 'Strided matmul on transposed, offset, and stride-0 views',
        description: 'Contracts directly over transposed, sliced, and zero-stride broadcasted 1D buffers.',
        verificationCode: `
# A stored as (3, 2) row-major, viewed transposed as (2, 3) with strides (1, 2)
a_buf = [1, 2, 3, 4, 5, 6]
# B is a sliced submatrix starting at offset=2 from larger buffer
b_buf = [99, 99, 1, 0, 2, 0, 1, 3, 1, 1, 0, 2]
# B view: shape (3, 2), strides (3, 1), offset 2 -> rows [1,0], [0,1], [1,1]
out = strided_matmul_2d(
    a_buf, (2, 3), (1, 2), 0,
    b_buf, (3, 2), (3, 1), 2,
)
# [[1,3,5],[2,4,6]] @ [[1,0],[0,1],[1,1]] = [[6,8],[8,10]]
assert out == [6.0, 8.0, 8.0, 10.0], f"got {out}"

# Stride-0 broadcast matmul: single vector [2, 3] broadcast to (4, 2) @ [[1, 4], [2, 5]]
v = [2.0, 3.0]
v_strides = broadcast_strides((1, 2), (2, 1), (4, 2))
assert v_strides == (0, 1)
out2 = strided_matmul_2d(
    v, (4, 2), v_strides, 0,
    [1.0, 4.0, 2.0, 5.0], (2, 2), (2, 1), 0,
)
assert out2 == [8.0, 23.0] * 4, f"got {out2}"
`,
      },
    ],
    extensions: {
      quant: 'Broadcast factor loadings against cross-sectional return vectors with stride-0 views to eliminate intermediate allocation churn.',
      hft: 'Watch out for broadcast writes: overlapping stride-0 destination addresses create data races in parallel kernels (must reduce, not store).',
      math: 'Generalize strided 2D contraction to arbitrary einsum equations by iterating over the union of free and contracted indices with precomputed strides.',
    },
  },
  {
    id: 'pytorch-kv-cache-ring',
    slug: 'pytorch-kv-cache-ring',
    title: 'Paged & Sliding-Window KV-Cache Block Allocator',
    track: 'pytorch',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 35,
    prerequisites: ['pytorch-strides-views', 'pytorch-custom-autograd'],
    tagline:
      'Eliminate KV-cache memory fragmentation with vLLM-style physical block tables and optional sliding-window ring eviction.',
    problemStatement:
      'Implement `PagedKVCache(num_blocks, block_size, max_blocks_per_seq=None)` modeling PagedAttention’s block manager: ' +
      '`allocate_seq(seq_id)` initializes an empty block table (raising `ValueError` if `seq_id` already exists); ' +
      '`append_token(seq_id, key, value)` writes `(key, value)` into the next physical slot, allocating a free block when ' +
      'needed (if `max_blocks_per_seq` is set and the sequence would exceed that block count, recycle its oldest physical block ' +
      'first so it behaves as a sliding-window ring buffer; raise `RuntimeError` if no free blocks remain); ' +
      '`read_logical_kv(seq_id, logical_pos)` translates the logical position over the live retained sequence via the block ' +
      'table and returns `(key, value)` (raising `IndexError` out of bounds); and `free_seq(seq_id)` returns all blocks to ' +
      'the free list with zero leaks (raising `KeyError` if unknown). Also expose `num_free_blocks()`, `seq_len(seq_id)`, and ' +
      '`get_block_table(seq_id)`.',
    whyItMatters:
      'Contiguous pre-allocated KV caches waste 60–80% of GPU HBM to internal fragmentation and over-reserved max lengths. ' +
      'Paging KV slots into fixed-size physical blocks (vLLM / TensorRT-LLM / SGLang) multiplies serving batch size by 3–5×, ' +
      'and sliding-window block eviction bounds memory for infinite streaming contexts.',
    mathFormulas: [
      {
        label: 'Logical-to-Physical Address Translation',
        latex:
          'b_{\\text{log}} = \\left\\lfloor \\frac{t}{B} \\right\\rfloor, \\quad o = t \\bmod B, \\quad \\text{addr}(s, t) = \\text{table}[s][b_{\\text{log}}] \\cdot B + o',
        explanation:
          'Maps contiguous logical token positions t into non-contiguous physical memory blocks of fixed size B.',
      },
      {
        label: 'Block Conservation Invariant',
        latex: '|\\text{free}| + \\sum_{s \\in \\text{active}} |\\text{table}[s]| = N_{\\text{blocks}}',
        explanation:
          'Guarantees zero memory leaks across arbitrary allocate, append, evict, and free sequences.',
      },
    ],
    scene3D: {
      type: 'tensor-strides-3d',
      title: 'PagedAttention Block Table Mapping',
      subtitle: 'Logical sequence positions map non-contiguously onto a pooled free list of physical blocks.',
      defaultParams: { rows: 4, cols: 4, transposed: 0, offset: 0 },
      annotations: [
        { label: 'Block Table', detail: 'Maps logical block t // B to physical frame id', color: '#f97316' },
        { label: 'Free List Pool', detail: 'Recycles freed and evicted blocks in O(1) with zero leaks', color: '#22c55e' },
        { label: 'Ring Eviction', detail: 'Drops oldest block when max_blocks_per_seq cap is hit', color: '#ef4444' },
      ],
    },
    language: 'python',
    starterCode: `class PagedKVCache:
    """vLLM-style paged KV-cache allocator with optional sliding-window block cap."""

    def __init__(self, num_blocks, block_size, max_blocks_per_seq=None):
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        if max_blocks_per_seq is not None and max_blocks_per_seq <= 0:
            raise ValueError("max_blocks_per_seq must be positive if provided")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.max_blocks_per_seq = max_blocks_per_seq
        # Physical pool: each block holds block_size slots of (key, value)
        self.physical_pool = [[None] * block_size for _ in range(num_blocks)]
        self.free_blocks = list(range(num_blocks - 1, -1, -1))
        self.block_tables = {}
        self.lengths = {}

    def allocate_seq(self, seq_id):
        # TODO: Register seq_id with empty block table and length 0; raise ValueError on duplicate
        pass

    def append_token(self, seq_id, key, value):
        # TODO: Allocate a new block when current block is full (evicting oldest if max_blocks_per_seq reached)
        # TODO: Write (key, value) at logical tail and increment sequence length
        pass

    def read_logical_kv(self, seq_id, logical_pos):
        # TODO: Bounds-check logical_pos, translate via block_table, return (key, value)
        return (None, None)

    def free_seq(self, seq_id):
        # TODO: Return all physical blocks belonging to seq_id to free_blocks and delete metadata
        pass

    def num_free_blocks(self):
        return len(self.free_blocks)

    def seq_len(self, seq_id):
        return self.lengths[seq_id]

    def get_block_table(self, seq_id):
        return list(self.block_tables[seq_id])
`,
    referenceSolution: `class PagedKVCache:
    """vLLM-style paged KV-cache allocator with optional sliding-window block cap."""

    def __init__(self, num_blocks, block_size, max_blocks_per_seq=None):
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        if max_blocks_per_seq is not None and max_blocks_per_seq <= 0:
            raise ValueError("max_blocks_per_seq must be positive if provided")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.max_blocks_per_seq = max_blocks_per_seq
        self.physical_pool = [[None] * block_size for _ in range(num_blocks)]
        self.free_blocks = list(range(num_blocks - 1, -1, -1))
        self.block_tables = {}
        self.lengths = {}

    def allocate_seq(self, seq_id):
        if seq_id in self.block_tables:
            raise ValueError(f"Sequence {seq_id!r} already exists")
        self.block_tables[seq_id] = []
        self.lengths[seq_id] = 0

    def append_token(self, seq_id, key, value):
        if seq_id not in self.block_tables:
            raise RuntimeError(f"Unknown sequence {seq_id!r}")
        table = self.block_tables[seq_id]
        length = self.lengths[seq_id]
        offset = length % self.block_size

        if offset == 0:
            if self.max_blocks_per_seq is not None and len(table) >= self.max_blocks_per_seq:
                evicted = table.pop(0)
                for i in range(self.block_size):
                    self.physical_pool[evicted][i] = None
                self.free_blocks.append(evicted)
                length -= self.block_size

            if not self.free_blocks:
                raise RuntimeError("Out of KV-cache physical blocks")
            phys_block = self.free_blocks.pop()
            table.append(phys_block)

        phys_block = table[length // self.block_size]
        self.physical_pool[phys_block][offset] = (key, value)
        self.lengths[seq_id] = length + 1

    def read_logical_kv(self, seq_id, logical_pos):
        if seq_id not in self.block_tables:
            raise KeyError(f"Unknown sequence {seq_id!r}")
        length = self.lengths[seq_id]
        if logical_pos < 0 or logical_pos >= length:
            raise IndexError(f"logical_pos {logical_pos} out of range for length {length}")
        block_idx = logical_pos // self.block_size
        offset = logical_pos % self.block_size
        phys_block = self.block_tables[seq_id][block_idx]
        return self.physical_pool[phys_block][offset]

    def free_seq(self, seq_id):
        if seq_id not in self.block_tables:
            raise KeyError(f"Unknown sequence {seq_id!r}")
        table = self.block_tables.pop(seq_id)
        del self.lengths[seq_id]
        for phys_block in table:
            for i in range(self.block_size):
                self.physical_pool[phys_block][i] = None
            self.free_blocks.append(phys_block)

    def num_free_blocks(self):
        return len(self.free_blocks)

    def seq_len(self, seq_id):
        return self.lengths[seq_id]

    def get_block_table(self, seq_id):
        return list(self.block_tables[seq_id])
`,
    hints: [
      'A new physical block is needed precisely when `self.lengths[seq_id] % self.block_size == 0`.',
      'For sliding-window eviction, pop the front block `evicted = table.pop(0)`, push it back onto `self.free_blocks`, and subtract `self.block_size` from `length` BEFORE allocating the new tail block.',
      'Always clear slots when recycling/freeing blocks so stale KV entries cannot leak across sequences, and pop `seq_id` from both `block_tables` and `lengths`.',
    ],
    testCases: [
      {
        id: 'kv-interleaved-paging',
        name: 'Interleaved multi-sequence paging & exact reads',
        description: 'Allocates interleaved non-contiguous blocks for two sequences and verifies logical-to-physical lookup.',
        verificationCode: `
cache = PagedKVCache(num_blocks=6, block_size=2)
cache.allocate_seq("a")
cache.allocate_seq("b")
cache.append_token("a", "ka0", "va0")
cache.append_token("b", "kb0", "vb0")
cache.append_token("a", "ka1", "va1")
cache.append_token("a", "ka2", "va2")  # forces 2nd block for "a"
cache.append_token("b", "kb1", "vb1")
cache.append_token("b", "kb2", "vb2")  # forces 2nd block for "b"
assert cache.seq_len("a") == 3 and cache.seq_len("b") == 3
assert cache.num_free_blocks() == 2
assert len(set(cache.get_block_table("a")) & set(cache.get_block_table("b"))) == 0
for t in range(3):
    assert cache.read_logical_kv("a", t) == (f"ka{t}", f"va{t}")
    assert cache.read_logical_kv("b", t) == (f"kb{t}", f"vb{t}")
`,
      },
      {
        id: 'kv-free-no-leaks',
        name: 'Block recycling, OOM error & zero leaks',
        description: 'Recycles all freed blocks cleanly, reuses them for new sequences, and raises RuntimeError on exhaustion.',
        verificationCode: `
cache = PagedKVCache(num_blocks=2, block_size=2)
cache.allocate_seq("s1")
for t in range(4):
    cache.append_token("s1", t, t * 10)
assert cache.num_free_blocks() == 0
try:
    cache.append_token("s1", 99, 990)
    assert False, "Expected RuntimeError when out of blocks"
except RuntimeError:
    pass
cache.free_seq("s1")
assert cache.num_free_blocks() == 2
cache.allocate_seq("s2")
cache.append_token("s2", "x", "y")
assert cache.read_logical_kv("s2", 0) == ("x", "y")
try:
    cache.read_logical_kv("s2", 1)
    assert False, "Expected IndexError out of bounds"
except IndexError:
    pass
cache.free_seq("s2")
assert cache.num_free_blocks() == 2
try:
    cache.free_seq("s2")
    assert False, "Expected KeyError on double free"
except KeyError:
    pass
`,
      },
      {
        id: 'kv-sliding-window',
        name: 'Sliding-window ring block eviction',
        description: 'Caps blocks per sequence via max_blocks_per_seq and preserves exact ordering of surviving blocks.',
        verificationCode: `
cache = PagedKVCache(num_blocks=3, block_size=2, max_blocks_per_seq=2)
cache.allocate_seq("win")
for t in range(6):
    cache.append_token("win", f"k{t}", f"v{t}")
# Tokens 0,1 evicted in first block; surviving live window is [2, 3, 4, 5]
assert len(cache.get_block_table("win")) == 2
assert cache.seq_len("win") == 4
assert cache.num_free_blocks() == 1
assert [cache.read_logical_kv("win", i) for i in range(4)] == [
    ("k2", "v2"), ("k3", "v3"), ("k4", "v4"), ("k5", "v5")
]
cache.free_seq("win")
assert cache.num_free_blocks() == 3
`,
      },
    ],
    extensions: {
      quant: 'Use copy-on-write block reference counts to share historical market-context prefixes across forked scenario rollouts.',
      hft: 'Model the O(1) free-list block pool after lock-free slab/arena allocators that eliminate malloc latency jitter on the hot path.',
      math: 'Compute expected internal fragmentation as (B - 1) / 2 tokens per sequence and analyze the trade-off against attention gather bandwidth.',
    },
  },
  {
    id: 'pytorch-activation-checkpoint',
    slug: 'pytorch-activation-checkpoint',
    title: 'Gradient Checkpointing (Rematerialization) Scheduler & Backprop',
    track: 'pytorch',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 40,
    prerequisites: ['pytorch-custom-autograd', 'math-autodiff-jvp'],
    tagline:
      'Trade bounded forward recomputation for dramatic O(√L) peak activation memory while matching exact analytical gradients.',
    problemStatement:
      'Implement `checkpoint_forward_backward(x, layers, target, segment_size)` for a deep sequential tanh MLP chain. ' +
      'Each entry in `layers` is `(W, b)` with `h_{i+1} = tanh(W h_i + b)`, and the loss is `L = 0.5 * sum((h_L[j] - target[j])²)`. ' +
      'During the forward pass, retain ONLY segment boundary activations (`i % segment_size == 0`, with `segment_size == 1` saving ' +
      'every activation for zero recomputation). During the backward pass, walk segments in reverse, recompute each segment’s interior ' +
      'activations from its saved boundary, backpropagate exact gradients `(grad_x, grad_W, grad_b)`, drop the segment’s temporary ' +
      'buffers, and track both `peak_activations` (max live activation vectors held simultaneously) and `recomputed_layers` ' +
      '(total layer forward evaluations rerun during backward).',
    whyItMatters:
      'Training 70B+ parameter LLMs or long-context transformers is strictly limited by HBM activation memory, not parameter weights. ' +
      'Gradient checkpointing (`torch.utils.checkpoint`) cuts activation storage from `O(L)` to `O(√L)` with `k ≈ √L`, costing only ' +
      'one extra forward pass (~33% compute overhead) to unlock dramatically larger batch sizes and contexts.',
    mathFormulas: [
      {
        label: 'Optimal √L Memory Trade-Off',
        latex: 'M(k) = \\left\\lceil \\frac{L}{k} \\right\\rceil + k \\quad \\Longrightarrow \\quad k^* = \\sqrt{L}, \\; M(k^*) = 2\\sqrt{L}',
        explanation:
          'Saving every k-th boundary plus holding one active segment of length k minimizes peak live activations at k = √L.',
      },
      {
        label: 'Tanh Layer VJP',
        latex:
          '\\delta = g \\odot (1 - a^2), \\quad \\nabla_W = \\delta h^\\top, \\quad \\nabla_b = \\delta, \\quad \\nabla_h = W^\\top \\delta',
        explanation:
          'Because tanh′(z) = 1 − tanh(z)², recomputing the forward activation a directly provides the derivative with no extra pre-activation cache.',
      },
    ],
    scene3D: {
      type: 'tensor-strides-3d',
      title: 'Activation Checkpointing Timeline',
      subtitle: 'Only boundary activations persist across the graph; interior segments rematerialize on backward demand.',
      defaultParams: { rows: 4, cols: 4, transposed: 0, offset: 0 },
      annotations: [
        { label: 'Saved Boundary', detail: 'Retained across forward pass when i % segment_size == 0', color: '#22c55e' },
        { label: 'Discarded Interior', detail: 'Freed immediately during forward to slash HBM footprint', color: '#ef4444' },
        { label: 'Rematerialized Seg', detail: 'Recomputed one segment at a time during reverse-mode pass', color: '#a855f7' },
      ],
    },
    language: 'python',
    starterCode: `import math


def _layer_forward(h, W, b):
    return [math.tanh(sum(W[r][c] * h[c] for c in range(len(h))) + b[r]) for r in range(len(W))]


def _layer_backward(h, a, grad_a, W):
    out_dim = len(W)
    in_dim = len(h)
    delta = [grad_a[r] * (1.0 - a[r] * a[r]) for r in range(out_dim)]
    grad_W = [[delta[r] * h[c] for c in range(in_dim)] for r in range(out_dim)]
    grad_b = list(delta)
    grad_h = [sum(W[r][c] * delta[r] for r in range(out_dim)) for c in range(in_dim)]
    return grad_h, grad_W, grad_b


def naive_forward_backward(x, layers, target):
    """Baseline storing all L + 1 activations simultaneously with 0 recomputation."""
    acts = [list(x)]
    for W, b in layers:
        acts.append(_layer_forward(acts[-1], W, b))
    h_last = acts[-1]
    loss = 0.5 * sum((h_last[j] - target[j]) ** 2 for j in range(len(target)))
    grad_h = [h_last[j] - target[j] for j in range(len(target))]
    L = len(layers)
    grad_W = [None] * L
    grad_b = [None] * L
    for i in range(L - 1, -1, -1):
        grad_h, grad_W[i], grad_b[i] = _layer_backward(acts[i], acts[i + 1], grad_h, layers[i][0])
    return {
        "loss": loss,
        "grad_x": grad_h,
        "grad_W": grad_W,
        "grad_b": grad_b,
        "peak_activations": len(acts),
        "recomputed_layers": 0,
    }


def checkpoint_forward_backward(x, layers, target, segment_size):
    """Checkpointed forward+backward retaining only every segment_size-th boundary.

    Returns dict with: loss, grad_x, grad_W, grad_b, peak_activations, recomputed_layers.
    """
    # TODO: Validate segment_size > 0 (raise ValueError otherwise)
    # TODO: If segment_size == 1, retain all activations with 0 recomputations
    # TODO: Otherwise save only boundary activations (i % segment_size == 0) in forward pass
    # TODO: During backward, pop each segment boundary, recompute interior activations,
    #       backprop through the segment, drop segment buffer, and track peak_activations & recomputed_layers
    raise NotImplementedError("Implement checkpoint_forward_backward")
`,
    referenceSolution: `import math


def _layer_forward(h, W, b):
    return [math.tanh(sum(W[r][c] * h[c] for c in range(len(h))) + b[r]) for r in range(len(W))]


def _layer_backward(h, a, grad_a, W):
    out_dim = len(W)
    in_dim = len(h)
    delta = [grad_a[r] * (1.0 - a[r] * a[r]) for r in range(out_dim)]
    grad_W = [[delta[r] * h[c] for c in range(in_dim)] for r in range(out_dim)]
    grad_b = list(delta)
    grad_h = [sum(W[r][c] * delta[r] for r in range(out_dim)) for c in range(in_dim)]
    return grad_h, grad_W, grad_b


def naive_forward_backward(x, layers, target):
    """Baseline storing all L + 1 activations simultaneously with 0 recomputation."""
    acts = [list(x)]
    for W, b in layers:
        acts.append(_layer_forward(acts[-1], W, b))
    h_last = acts[-1]
    loss = 0.5 * sum((h_last[j] - target[j]) ** 2 for j in range(len(target)))
    grad_h = [h_last[j] - target[j] for j in range(len(target))]
    L = len(layers)
    grad_W = [None] * L
    grad_b = [None] * L
    for i in range(L - 1, -1, -1):
        grad_h, grad_W[i], grad_b[i] = _layer_backward(acts[i], acts[i + 1], grad_h, layers[i][0])
    return {
        "loss": loss,
        "grad_x": grad_h,
        "grad_W": grad_W,
        "grad_b": grad_b,
        "peak_activations": len(acts),
        "recomputed_layers": 0,
    }


def checkpoint_forward_backward(x, layers, target, segment_size):
    """Checkpointed forward+backward retaining only every segment_size-th boundary.

    Returns dict with: loss, grad_x, grad_W, grad_b, peak_activations, recomputed_layers.
    """
    if segment_size <= 0:
        raise ValueError("segment_size must be positive")
    if segment_size == 1:
        return naive_forward_backward(x, layers, target)

    L = len(layers)
    checkpoints = {}
    curr = list(x)
    peak_activations = 1

    # Forward pass: save only segment boundaries (i % segment_size == 0 and i < L)
    for i, (W, b) in enumerate(layers):
        if i % segment_size == 0:
            checkpoints[i] = curr
        curr = _layer_forward(curr, W, b)
        # Live = saved checkpoints + active output vector curr
        live = len(checkpoints) + 1
        if live > peak_activations:
            peak_activations = live

    loss = 0.5 * sum((curr[j] - target[j]) ** 2 for j in range(len(target)))
    grad_h = [curr[j] - target[j] for j in range(len(target))]

    grad_W = [None] * L
    grad_b = [None] * L
    recomputed_layers = 0

    boundaries = sorted(checkpoints.keys(), reverse=True)
    seg_end = L
    for seg_start in boundaries:
        h_start = checkpoints.pop(seg_start)
        seg_acts = [h_start]
        for i in range(seg_start, seg_end):
            W, b = layers[i]
            seg_acts.append(_layer_forward(seg_acts[-1], W, b))
            recomputed_layers += 1

        live = len(checkpoints) + len(seg_acts)
        if live > peak_activations:
            peak_activations = live

        for offset in range(seg_end - seg_start - 1, -1, -1):
            layer_idx = seg_start + offset
            grad_h, grad_W[layer_idx], grad_b[layer_idx] = _layer_backward(
                seg_acts[offset], seg_acts[offset + 1], grad_h, layers[layer_idx][0]
            )

        del seg_acts
        seg_end = seg_start

    return {
        "loss": loss,
        "grad_x": grad_h,
        "grad_W": grad_W,
        "grad_b": grad_b,
        "peak_activations": peak_activations,
        "recomputed_layers": recomputed_layers,
    }
`,
    hints: [
      'When `segment_size == 1`, every layer activation is already a boundary so return `naive_forward_backward(x, layers, target)` with `recomputed_layers == 0`.',
      'During the forward pass, save `checkpoints[i] = curr` whenever `i % segment_size == 0` (before advancing `curr` through layer `i`).',
      'During backward, iterate `boundaries = sorted(checkpoints.keys(), reverse=True)`, pop `checkpoints[seg_start]`, recompute `seg_acts` up to `seg_end`, update `peak_activations = max(peak_activations, len(checkpoints) + len(seg_acts))`, backprop in reverse, and set `seg_end = seg_start`.',
    ],
    testCases: [
      {
        id: 'ckpt-exact-grads',
        name: 'Exact gradient parity vs non-checkpointed baseline',
        description: 'Matches loss, grad_x, grad_W, and grad_b to < 1e-9 across multiple segment sizes including non-divisible tails.',
        verificationCode: `
import math
def make_layers(L, d):
    layers = []
    for i in range(L):
        W = [[0.25 * math.sin((i + 1) * (r + 1) + (c + 1) * 0.7) for c in range(d)] for r in range(d)]
        b = [0.1 * math.cos(i * 0.5 + r) for r in range(d)]
        layers.append((W, b))
    return layers

x = [0.3, -0.5, 0.8]
target = [0.2, 0.1, -0.4]
layers = make_layers(15, 3)
ref = naive_forward_backward(x, layers, target)
for k in (1, 2, 4, 5, 15, 20):
    got = checkpoint_forward_backward(x, layers, target, k)
    assert abs(got["loss"] - ref["loss"]) < 1e-12
    for gx, rx in zip(got["grad_x"], ref["grad_x"]):
        assert abs(gx - rx) < 1e-9, f"k={k} grad_x mismatch: {gx} vs {rx}"
    for i in range(len(layers)):
        for r in range(3):
            assert abs(got["grad_b"][i][r] - ref["grad_b"][i][r]) < 1e-9
            for c in range(3):
                assert abs(got["grad_W"][i][r][c] - ref["grad_W"][i][r][c]) < 1e-9
`,
      },
      {
        id: 'ckpt-memory-tradeoff',
        name: 'Peak activation reduction & recomputation accounting',
        description: 'Demonstrates √L peak memory reduction for L=16, k=4 vs naive (<= 8 vs 17) and tracks recomputed layers.',
        verificationCode: `
import math
layers = [([[0.2 if r == c else 0.05 * math.sin(i + r + c) for c in range(2)] for r in range(2)], [0.05, -0.05]) for i in range(16)]
x = [0.4, -0.2]
target = [0.0, 0.5]
ref = naive_forward_backward(x, layers, target)
k1 = checkpoint_forward_backward(x, layers, target, 1)
k4 = checkpoint_forward_backward(x, layers, target, 4)
assert ref["peak_activations"] == 17
assert k1["recomputed_layers"] == 0
assert k4["peak_activations"] <= 8, f"Expected peak <= 8 for L=16, k=4; got {k4['peak_activations']}"
assert k4["recomputed_layers"] == 16, f"Expected 16 recomputed layers, got {k4['recomputed_layers']}"
`,
      },
      {
        id: 'ckpt-invalid-segment',
        name: 'Rejects non-positive segment_size',
        description: 'Raises ValueError when segment_size <= 0.',
        verificationCode: `
try:
    checkpoint_forward_backward([0.1], [([[0.5]], [0.0])], [0.0], 0)
    assert False, "Expected ValueError"
except ValueError:
    pass
`,
      },
    ],
    extensions: {
      quant: 'Apply checkpointing to deep differentiable SDE/market-simulator backprop through thousands of time steps without exhausting GPU memory.',
      hft: 'Model activation rematerialization as a cache-vs-compute Pareto curve identical to recomputing features versus storing them in L3/DRAM.',
      math: 'Derive optimal non-uniform checkpoint schedules (Griewank’s Revolve algorithm) when the activation buffer holds at most c snapshots for L steps.',
    },
  },
];
