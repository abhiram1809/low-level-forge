import type { ProblemDefinition } from './types.ts';

const kalmanState = `import math

class HedgeFilter:
    def __init__(self, q_alpha, q_beta, noise):
        self.qa, self.qb, self.noise = q_alpha, q_beta, noise
        self.alpha = self.beta = 0.0
        self.p00 = self.p11 = 1.0
        self.p01 = 0.0

    def update(self, x, y):
`;

const hestonTypes = `#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

struct Model {
    double rate, kappa, theta, xi, rho;
};

struct State {
    double spot, variance;
};
`;

const slabTypes = `#include <array>
#include <cstddef>
#include <cstdint>

template <std::size_t N>
class SlabPool {
    static_assert(N > 0);

public:
    struct alignas(64) Slot {
        std::uint64_t order_id = 0;
    private:
        friend class SlabPool;
        SlabPool* owner = nullptr;
        Slot* next = nullptr;
        bool live = false;
    };

private:
    std::array<Slot, N> slots_{};
    Slot* head_ = nullptr;

public:
    SlabPool(const SlabPool&) = delete;
    SlabPool& operator=(const SlabPool&) = delete;
`;

const wireTypes = `#include <bit>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>

struct Message {
    char type{}, side{};
    std::uint64_t id{}, match{};
    std::uint32_t qty{}, price{};
    std::string_view symbol{};
};
`;

const quoteTypes = `#include <cmath>
#include <cstdint>

struct Quote {
    double micro, reservation, half_spread;
    std::int64_t bid_ticks, ask_ticks;
};

Quote quote(double bid, double ask, double bid_qty, double ask_qty,
            double inventory, double gamma, double sigma, double tau,
            double k, double tick) {
`;

export const EXTRA_QUANT_HFT_PROBLEMS: ProblemDefinition[] = [
  {
    id: 'quant-kelly-markowitz',
    slug: 'quant-kelly-markowitz',
    title: 'Mean-Variance Portfolio Weights & Fractional Kelly Sizing',
    track: 'quant',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 30,
    prerequisites: ['math-welford-variance'],
    tagline: 'Solve for a long-short portfolio and scale it to fit two risk limits.',
    problemStatement:
      'Use the Python standard library. Given excess means mu and a covariance matrix for the same period, implement shrink(cov, alpha) without mutating inputs. ' +
      'Keep the diagonal and multiply other entries by 1 − alpha. Solve A w = mu for the unconstrained tangency direction, where A is the shrunk matrix. ' +
      'Return a list of signed exposures from size_portfolio. Start with fraction × w and scale all legs down together only as needed to cap gross leverage and volatility measured with A. ' +
      'Allow shorts and cash. Assume A is positive definite, alpha and fraction lie in [0, 1], and limits are nonnegative.',
    whyItMatters:
      'Two trades can carry almost the same risk. Solving with their covariance exposes that overlap, while a common scale preserves the hedge when a limit binds.',
    mathFormulas: [
      {
        label: 'Diagonal shrinkage',
        latex: String.raw`A=(1-\alpha)\Sigma+\alpha\,\operatorname{diag}(\Sigma)`,
        explanation: 'The diagonal target preserves each individual variance.',
      },
      {
        label: 'Fractional Kelly with risk limits',
        latex: String.raw`f=cA^{-1}\mu,\quad u=\lambda f,\quad \|u\|_1\le L,\quad \sqrt{u^\top A u}\le V`,
        explanation: 'Take the largest feasible scale λ between zero and one. A zero direction stays zero.',
      },
    ],
    scene3D: {
      type: 'monte-carlo-paths-3d',
      title: 'Portfolio return dispersion',
      subtitle: 'Imagine scaling each path’s excess returns by the same fraction.',
      defaultParams: { numPaths: 24, steps: 32, volatility: 0.15, drift: 0.06 },
      annotations: [
        { label: 'Drift', detail: 'The expected excess return is the dot product of weights and means.' },
        { label: 'Dispersion', detail: 'Cross terms contribute to total variance.' },
        { label: 'Risk budget', detail: 'Halving all exposures halves volatility.' },
      ],
    },
    language: 'python',
    starterCode: `import math

def shrink(cov, alpha):
    # TODO: Build a fresh matrix.
    return cov

def solve(a, b):
    # TODO: Solve the dense linear system.
    return [0.0] * len(b)

def size_portfolio(mu, cov, alpha, fraction, gross_limit, vol_limit):
    # TODO: Apply fractional Kelly and both limits.
    return [0.0] * len(mu)
`,
    referenceSolution: `import math

def shrink(cov, alpha):
    return [[v if i == j else (1 - alpha) * v for j, v in enumerate(row)]
            for i, row in enumerate(cov)]

def solve(a, b):
    n = len(b)
    rows = [list(row) + [rhs] for row, rhs in zip(a, b)]
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(rows[i][k]))
        rows[k], rows[pivot] = rows[pivot], rows[k]
        for i in range(k + 1, n):
            factor = rows[i][k] / rows[k][k]
            for j in range(k, n + 1):
                rows[i][j] -= factor * rows[k][j]
    w = [0.0] * n
    for i in reversed(range(n)):
        tail = sum(rows[i][j] * w[j] for j in range(i + 1, n))
        w[i] = (rows[i][-1] - tail) / rows[i][i]
    return w

def size_portfolio(mu, cov, alpha, fraction, gross_limit, vol_limit):
    a = shrink(cov, alpha)
    f = [fraction * x for x in solve(a, mu)]
    gross = sum(map(abs, f))
    if gross == 0:
        return f
    # A f = fraction * mu, so f' A f needs just one dot product.
    vol = math.sqrt(fraction * sum(x * m for x, m in zip(f, mu)))
    scale = min(1.0, gross_limit / gross, vol_limit / vol)
    return [scale * x for x in f]
`,
    hints: [
      'Check the shrinkage endpoints. At alpha = 1 the solve reduces to one division per asset.',
      'Swap the right-hand side with its matrix row when pivoting.',
      'Both gross exposure and volatility scale linearly with a positive multiplier. Handle zero exposure before dividing.',
    ],
    testCases: [
      {
        id: 'kelly-shrink',
        name: 'Shrinkage endpoints and partial shrinkage',
        description: 'Checks negative cross terms and preservation of input data.',
        verificationCode: `
cov = [[4., -2.], [-2., 9.]]
assert shrink(cov, .25) == [[4., -1.5], [-1.5, 9.]]
assert shrink(cov, 1.) == [[4., 0.], [0., 9.]]
assert shrink(cov, 0.) == cov == [[4., -2.], [-2., 9.]]
`,
      },
      {
        id: 'kelly-direction',
        name: 'Solve residual and Sharpe improvement',
        description: 'Compares a three-asset tangency direction to equal weights under the same risk model.',
        verificationCode: `
import math
a = [[.04, .01, 0.], [.01, .09, .01], [0., .01, .04]]
mu = [.08, .03, -.02]
def dot(a, b):
    return sum(x*y for x, y in zip(a, b))
def sharpe(w):
    return dot(w, mu) / math.sqrt(dot(w, [dot(row, w) for row in a]))
w = solve([row[:] for row in a], mu[:])
assert len(w) == 3 and all(abs(dot(row, w) - m) < 1e-10 for row, m in zip(a, mu))
f = size_portfolio(mu, a, 0., .5, 10., 10.)
assert len(f) == 3 and all(abs(x - .5*y) < 1e-9 for x, y in zip(f, w))
assert sharpe(f) > sharpe([1., 1., 1.]) > 0
`,
      },
      {
        id: 'kelly-budgets',
        name: 'Binding limits, shorts and zero signal',
        description: 'Each budget binds independently on a hedged position with nonzero covariance.',
        verificationCode: `
import math
# A = [[.04, .01], [.01, .04]], A [2, -1] = [.07, -.02]
for gross, risk, expected in [(9., 9., 1.), (.75, 9., .25), (9., .1, .25), (.6, .1, .2)]:
    f = size_portfolio([.07, -.02], [[.04, .02], [.02, .04]], .5, 1., gross, risk)
    u, v = f
    assert abs(u - 2*expected) < 1e-9 and abs(v + expected) < 1e-9
    assert abs(u) + abs(v) <= gross + 1e-9
    assert math.sqrt(.04*(u*u + v*v) + .02*u*v) <= risk + 1e-9
assert size_portfolio([0.], [[.04]], 0., .5, 1., .2) == [0.]
assert size_portfolio([.1], [[.04]], 0., 0., 1., .2) == [0.]
`,
      },
    ],
    extensions: {
      quant: 'Choose shrinkage on a training window and evaluate realized Sharpe on the next window.',
      math: 'Prove optimality of the tangency direction using Cauchy-Schwarz in the covariance inner product.',
    },
  },
  {
    id: 'quant-kalman-stat-arb',
    slug: 'quant-kalman-stat-arb',
    title: 'Online Kalman Filter Dynamic Hedge Ratio for Stat-Arb',
    track: 'quant',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 35,
    prerequisites: ['math-welford-variance', 'quant-kelly-markowitz'],
    tagline: 'Score each new pair against yesterday’s hedge before updating the hedge ratio.',
    problemStatement:
      'Complete HedgeFilter.update(x, y) using scalar Python arithmetic and constant memory. Model y = alpha + beta x + noise with a random walk for both coefficients. ' +
      'Start at zero with identity covariance. Before each observation add diag(qa, qb) to P. All noise inputs are variances, with qa, qb ≥ 0 and observation variance noise > 0. ' +
      'Return (updated alpha, updated beta, pre-update innovation z-score). Store the posterior covariance in p00, p01, p11 for the next tick.',
    whyItMatters:
      'A moving hedge can absorb the spread that triggered a trade. Scoring the observation before fitting it keeps the surprise separate from the adaptation.',
    mathFormulas: [
      {
        label: 'One-step forecast',
        latex: String.raw`H=[1,x],\quad B=P+Q,\quad e=y-Hm,\quad S=HBH^\top+R,\quad z=e/\sqrt S`,
        explanation: 'S includes both coefficient uncertainty and observation noise.',
      },
      {
        label: 'Rank-one correction',
        latex: String.raw`u=BH^\top,\quad m'=m+ue/S,\quad P'=B-uu^\top/S`,
        explanation: 'Cache both elements of u before changing any entry of P.',
      },
    ],
    scene3D: {
      type: 'monte-carlo-paths-3d',
      title: 'Possible hedge trajectories',
      subtitle: 'Random-walk uncertainty grows between observations.',
      defaultParams: { numPaths: 24, steps: 36, volatility: 0.12, drift: 0 },
      annotations: [
        { label: 'Process noise', detail: 'Higher beta variance allows faster movement.' },
        { label: 'Forecast', detail: 'Map each candidate pair of coefficients to alpha + beta x.' },
        { label: 'Innovation', detail: 'Compare the realized observation to the forecast distribution.' },
      ],
    },
    language: 'python',
    starterCode: kalmanState + `        # TODO: Predict, standardize the innovation, then correct mean and covariance.
        return self.alpha, self.beta, 0.0
`,
    referenceSolution: kalmanState + `        a, b, d = self.p00 + self.qa, self.p01, self.p11 + self.qb
        u, v = a + x*b, b + x*d
        s = u + x*v + self.noise
        error = y - (self.alpha + self.beta*x)
        z = error / math.sqrt(s)
        self.alpha += u * error / s
        self.beta += v * error / s
        self.p00 = a - u*u/s
        self.p01 = b - u*v/s
        self.p11 = d - v*v/s
        return self.alpha, self.beta, z
`,
    hints: [
      'For x = 0 and diagonal P, only the intercept learns from the observation.',
      'Compute u = B Hᵀ once. The scalar denominator is u[0] + x u[1] + noise.',
      'A nonzero p01 changes both gains on the next call, even if the next x is zero.',
    ],
    testCases: [
      {
        id: 'kalman-first',
        name: 'First innovation and covariance',
        description: 'Uses unequal process variances and a non-unit observation variance.',
        verificationCode: `
import math
f = HedgeFilter(.5, .25, .5)
a, b, z = f.update(2., 7.)
actual = (a, b, z, f.p00, f.p01, f.p11)
target = (1.5, 2.5, math.sqrt(7.), 1.5-2.25/7, -3.75/7, 1.25-6.25/7)
assert all(abs(x-y) < 1e-10 for x, y in zip(actual, target)), actual
`,
      },
      {
        id: 'kalman-history',
        name: 'Cross-covariance and negative surprise',
        description: 'A zero regressor can still change beta after a correlated update.',
        verificationCode: `
import math
f = HedgeFilter(0., 0., 1.)
f.update(1., 3.)
a, b, z = f.update(0., -1.)
assert abs(a - .2) < 1e-10 and abs(b - 1.4) < 1e-10
assert abs(z + 2 / math.sqrt(5/3)) < 1e-10
assert abs(f.p01 + .2) < 1e-10
`,
      },
      {
        id: 'kalman-shift',
        name: 'Online regime shift',
        description: 'Tracks a slope jump with bounded error while maintaining positive covariance.',
        verificationCode: `
import math
f = HedgeFilter(.0001, .0025, .01)
for t in range(240):
    x = (-2., 1., 2., -1.)[t % 4]
    slope = .75 if t < 120 else 1.65
    a, b, z = f.update(x, .4 + slope*x + .025*math.sin(t))
    assert f.p00 > 0 and f.p11 > 0 and f.p00*f.p11 > f.p01**2
    if t == 120:
        assert z < -5
    if 50 <= t < 120 or t >= 135:
        assert abs(b - slope) < .04 and abs(a - .4) < .04 and abs(z) < 1.
`,
      },
    ],
    extensions: {
      quant: 'Compare one-step forecast errors against a rolling least-squares hedge.',
      math: 'Derive the Joseph covariance update and compare its rounding error on large regressors.',
    },
  },
  {
    id: 'quant-heston-pde-mc',
    slug: 'quant-heston-pde-mc',
    title: 'Heston Stochastic Volatility Correlated Monte Carlo Pricer in C++20',
    track: 'quant',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 45,
    prerequisites: ['quant-monte-carlo-gbm', 'math-cholesky-spd'],
    tagline: 'Simulate correlated spot and variance shocks, then recover the implied volatility skew.',
    problemStatement:
      'Implement step with full-truncation Euler for variance and log-Euler for spot. Use two independent standard normals z1, z2 per step. ' +
      'Use the old nonnegative variance in both updates and carry the raw variance state, even when negative. ' +
      'Implement call using a locally seeded std::mt19937_64 and std::normal_distribution<double>. Reset the initial state for each path, take steps equal intervals over T and return the mean discounted European call payoff. ' +
      'Assume positive path and step counts, nonnegative maturity, |rho| ≤ 1 and zero dividends.',
    whyItMatters:
      'A negative spot shock can coincide with rising volatility. Comparing implied volatilities at two strikes reveals this asymmetry even when a constant-volatility model fits the central strike.',
    mathFormulas: [
      {
        label: 'Correlated innovations',
        latex: String.raw`Z_v=\rho Z_1+\sqrt{1-\rho^2}Z_2,\quad v^+=\max(v,0)`,
        explanation: 'The independent component restores unit variance while preserving correlation ρ.',
      },
      {
        label: 'Full truncation',
        latex: String.raw`v'=v+\kappa(\theta-v^+)h+\xi\sqrt{v^+h}Z_v`,
        explanation: 'A negative state recovers through drift. Flooring the stored state changes the scheme.',
      },
      {
        label: 'Log spot',
        latex: String.raw`S'=S\exp((r-v^+/2)h+\sqrt{v^+h}Z_1)`,
        explanation: 'Freezing variance over one step keeps spot positive and gives the correct conditional mean.',
      },
    ],
    scene3D: {
      type: 'monte-carlo-paths-3d',
      title: 'Spot paths under stochastic volatility',
      subtitle: 'Compare path dispersion with the fixed-variance limit.',
      defaultParams: { numPaths: 32, steps: 40, volatility: 0.2, drift: 0.03 },
      annotations: [
        { label: 'Spot shock', detail: 'Z₁ affects both processes.' },
        { label: 'Variance shock', detail: 'ξ sets the size of fluctuations in variance.' },
        { label: 'Terminal payoff', detail: 'Average the positive part of spot minus strike.' },
      ],
    },
    language: 'cpp',
    starterCode: hestonTypes + `
State step(State s, Model m, double dt, double z1, double z2) {
    // TODO: Correlate shocks and advance both states from the same time.
    return s;
}

double call(State initial, Model m, double strike, double T,
            int paths, int steps, std::uint64_t seed) {
    // TODO: Simulate independent paths and discount the mean payoff.
    return 0.0;
}
`,
    referenceSolution: hestonTypes + `
State step(State s, Model m, double dt, double z1, double z2) {
    const double v = std::max(0.0, s.variance);
    const double scale = std::sqrt(v * dt);
    const double zv = m.rho * z1 + std::sqrt(1 - m.rho * m.rho) * z2;
    return {
        s.spot * std::exp((m.rate - 0.5 * v) * dt + scale * z1),
        s.variance + m.kappa * (m.theta - v) * dt + m.xi * scale * zv
    };
}

double call(State initial, Model m, double strike, double T,
            int paths, int steps, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal;
    const double dt = T / steps;
    double total = 0;
    for (int i = 0; i < paths; ++i) {
        State s = initial;
        for (int j = 0; j < steps; ++j) {
            const double z1 = normal(rng);
            const double z2 = normal(rng);
            s = step(s, m, dt, z1, z2);
        }
        total += std::max(s.spot - strike, 0.0);
    }
    return std::exp(-m.rate * T) * total / paths;
}
`,
    hints: [
      'Draw z1 and z2 in separate statements so their order is explicit.',
      'Test a negative starting variance. Diffusion vanishes and the variance drift is kappa × theta.',
      'At xi = 0 with v0 = theta the Black-Scholes volatility is sqrt(theta).',
    ],
    testCases: [
      {
        id: 'heston-step',
        name: 'Correlated step and negative carry',
        description: 'Checks both shock components, mean reversion and a negative variance excursion.',
        verificationCode: `
Model m{.03, 2., .05, .5, -.6};
auto a = step({100., .04}, m, .25, 1., -2.);
if (!(std::abs(a.spot - 100*std::exp(.1025)) < 1e-10 &&
      std::abs(a.variance + .065) < 1e-12)) return 1;
auto b = step(a, m, .25, 3., 4.);
if (!(std::abs(b.spot - a.spot*std::exp(.0075)) < 1e-10 &&
      std::abs(b.variance + .04) < 1e-12)) return 2;
`,
      },
      {
        id: 'heston-limit',
        name: 'Black-Scholes limit and seed replay',
        description: 'Checks a one-year call with 20% volatility and a 5% rate against its analytical price.',
        verificationCode: `
Model m{.05, 2., .04, 0., -.7};
double price = call({100., .04}, m, 100., 1., 100000, 8, 42);
if (!(std::abs(price - 10.4505835722) < .20)) return 1;
m.xi = .4;
double sample = call({100., .04}, m, 105., .5, 512, 16, 5);
if (!(sample > 0 && sample == call({100., .04}, m, 105., .5, 512, 16, 5))) return 2;
if (sample == call({100., .04}, m, 105., .5, 512, 16, 6)) return 3;
`,
      },
      {
        id: 'heston-skew',
        name: 'Negative implied volatility skew',
        description: 'Inverts model prices at strikes 90 and 110 with zero rates and checks a downward skew.',
        verificationCode: `
auto implied = [](double strike) {
    double price = call({100., .04}, {0., 2., .04, .5, -.8}, strike, 1., 60000, 48, 123);
    if (!(price > std::max(100. - strike, 0.) && price < 100.)) return -1.;
    auto cdf = [](double z) { return .5 * std::erfc(-z / std::sqrt(2.)); };
    double lo = 0., hi = 1.;
    for (int i = 0; i < 40; ++i) {
        double vol = (lo + hi) / 2;
        double d1 = std::log(100./strike)/vol + .5*vol;
        double bs = 100*cdf(d1) - strike*cdf(d1 - vol);
        if (bs < price) lo = vol;
        else hi = vol;
    }
    return hi;
};
double left = implied(90.), right = implied(110.);
if (!(left > .18 && left < .26 && right > .10 && right < .19 && left - right > .025)) return 1;
`,
      },
    ],
    extensions: {
      quant: 'Estimate a skew confidence interval from repeated batches with common random numbers across strikes.',
      math: 'Separate time-step bias from sampling error by refining the grid with coupled Brownian increments.',
    },
  },
  {
    id: 'hft-slab-pool-allocator',
    slug: 'hft-slab-pool-allocator',
    title: 'Zero-Allocation Intrusive Free-List Slab Pool Allocator (O(1) Hot Path)',
    track: 'hft',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 35,
    prerequisites: ['hft-spsc-ringbuffer'],
    tagline: 'Recycle fixed-size order slots in constant time without touching the heap.',
    problemStatement:
      'Implement a single-threaded SlabPool<N> over the supplied contiguous array. Link all N slots once at construction. ' +
      'allocate() pops a slot or returns nullptr when exhausted. deallocate(p) pushes a live slot onto the head and returns true. ' +
      'Reject null, a valid slot from another pool, and repeated frees before reuse with false and no state change. ' +
      'Use only the embedded links and metadata, with O(1) operations and no new or malloc. Callers overwrite order_id on checkout and must discard stale pointers after release.',
    whyItMatters:
      'An order burst can exhaust a fixed memory budget. Returning a clear failure lets the caller apply backpressure without a surprise heap allocation.',
    mathFormulas: [
      {
        label: 'Capacity invariant',
        latex: String.raw`N=N_{\rm live}+N_{\rm free}`,
        explanation: 'Each free slot occurs once in the chain and no live slot is reachable from its head.',
      },
      {
        label: 'Fixed stride',
        latex: String.raw`a_i=a_0+i\,\operatorname{sizeof}(\mathrm{Slot}),\quad a_i\bmod 64=0`,
        explanation: 'Align the element type so the array stride respects alignment.',
      },
    ],
    scene3D: {
      type: 'memory-hierarchy-3d',
      title: 'Contiguous order storage',
      subtitle: 'Track which slots are checked out and which remain linked.',
      defaultParams: { tileSize: 32, padding: 0, banks: 32 },
      annotations: [
        { label: 'Slab', detail: 'Storage lives inside the pool.' },
        { label: 'Head', detail: 'A null head means all slots are live.' },
        { label: 'Reuse', detail: 'The last slot released is the next one returned.' },
      ],
    },
    language: 'cpp',
    starterCode: slabTypes + `
    SlabPool() {
        // TODO: Set owners and link every slot.
    }

    Slot* allocate() {
        // TODO: Pop the head if available.
        return nullptr;
    }

    bool deallocate(Slot* p) {
        // TODO: Validate before changing links.
        return false;
    }
};
`,
    referenceSolution: slabTypes + `
    SlabPool() {
        for (auto& slot : slots_) {
            slot.owner = this;
            slot.next = head_;
            head_ = &slot;
        }
    }

    Slot* allocate() {
        if (!head_) return nullptr;
        Slot* p = head_;
        head_ = p->next;
        p->next = nullptr;
        p->live = true;
        return p;
    }

    bool deallocate(Slot* p) {
        if (!p || p->owner != this || !p->live) return false;
        p->live = false;
        p->next = head_;
        head_ = p;
        return true;
    }
};
`,
    hints: [
      'The constructor can prepend each slot in turn. No sentinel slot is needed.',
      'Save the successor before resetting the popped link.',
      'A live flag catches an immediate double free. A pointer alone cannot detect a stale handle after reuse.',
    ],
    testCases: [
      {
        id: 'slab-layout',
        name: 'Inline storage and exact capacity',
        description: 'All 17 addresses are distinct, contiguous, 64-byte aligned and inside the pool.',
        verificationCode: `
using Pool = SlabPool<17>;
Pool p;
std::uintptr_t base = reinterpret_cast<std::uintptr_t>(&p);
std::uintptr_t low = base + sizeof(p), high = base;
std::uintptr_t seen[17]{};
for (int i = 0; i < 17; ++i) {
    auto s = p.allocate();
    auto addr = reinterpret_cast<std::uintptr_t>(s);
    if (!s || addr % 64 || addr < base || addr > base + sizeof(p) - sizeof(*s)) return 1;
    for (int j = 0; j < i; ++j) if (addr == seen[j]) return 2;
    seen[i] = addr;
    if (addr < low) low = addr;
    if (addr > high) high = addr;
}
if (high - low != 16 * sizeof(Pool::Slot) || p.allocate()) return 3;
`,
      },
      {
        id: 'slab-invalid',
        name: 'Foreign slot and double free',
        description: 'Failed releases preserve both single-slot pools and never duplicate a link.',
        verificationCode: `
SlabPool<1> a, b;
auto p = a.allocate();
auto q = b.allocate();
if (!p || !q || a.deallocate(nullptr) || a.deallocate(q)) return 1;
if (a.allocate() || b.allocate() || !b.deallocate(q)) return 2;
if (!a.deallocate(p) || a.deallocate(p)) return 3;
if (a.allocate() != p || a.allocate() || b.allocate() != q || b.allocate()) return 4;
`,
      },
      {
        id: 'slab-stress',
        name: 'Repeated LIFO reuse',
        description: 'Cycles two slots 20,000 times while preserving an unrelated live payload.',
        verificationCode: `
SlabPool<3> pool;
auto a = pool.allocate();
auto b = pool.allocate();
auto hold = pool.allocate();
if (!a || !b || !hold || a == b || a == hold || b == hold) return 1;
hold->order_id = 987;
for (int i = 0; i < 20000; ++i) {
    a->order_id = i;
    if (!pool.deallocate(a) || !pool.deallocate(b) || pool.deallocate(a)) return 2;
    if (pool.allocate() != b || pool.allocate() != a || pool.allocate()) return 3;
    if (hold->order_id != 987) return 4;
}
`,
      },
    ],
    extensions: {
      hft: 'Replace raw handles with an index and generation counter to detect releases after reuse.',
      math: 'Prove preservation of the free-list invariant by induction over valid and rejected operations.',
    },
  },
  {
    id: 'hft-itch-wire-parser',
    slug: 'hft-itch-wire-parser',
    title: 'Zero-Copy Big-Endian Market Data Wire Parser (NASDAQ ITCH-Style)',
    track: 'hft',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 35,
    prerequisites: ['hft-spsc-ringbuffer'],
    tagline: 'Decode unaligned order events from a byte span and borrow the symbol in place.',
    problemStatement:
      'Implement parse_one for a compact teaching protocol inspired by ITCH. At cursor, a big-endian u16 gives the payload length excluding this prefix. ' +
      'All payloads begin with an ASCII type byte, u64 order id and u32 quantity. Cancel X ends here (13 bytes). Execute E adds a u64 match id (21 bytes). ' +
      'Add A appends side B or S, u32 price in ticks and exactly eight ASCII symbol bytes including padding (26 bytes). All integers are big-endian. ' +
      'Read unaligned scalars via memcpy and byte swaps. Borrow the symbol as a string_view into the caller’s buffer. On success replace out, zero unused fields and advance cursor past one frame. ' +
      'Return false without changing cursor or out for a bad cursor, truncation, unsupported type, wrong length or invalid side.',
    whyItMatters:
      'A receive buffer can end halfway through a frame. Keeping the cursor at the first unconsumed byte makes a retry safe, and the symbol view avoids allocating a string per order.',
    mathFormulas: [
      {
        label: 'Frame boundary',
        latex: String.raw`0\le c\le n,\quad n-c\ge 2,\quad L\le n-c-2,\quad c'=c+2+L`,
        explanation: 'Check in this order to avoid unsigned underflow or overflow.',
      },
      {
        label: 'Big-endian integer',
        latex: String.raw`v=\sum_{i=0}^{m-1} b_i\,256^{m-1-i}`,
        explanation: 'The most significant byte is transmitted first.',
      },
    ],
    scene3D: {
      type: 'orderbook-depth-3d',
      title: 'From wire events to depth',
      subtitle: 'One validated message describes one change to the order book.',
      defaultParams: { levels: 8, spread: 2, depthScale: 1 },
      annotations: [
        { label: 'A', detail: 'Add quantity at the decoded side and price.' },
        { label: 'X', detail: 'Reduce the resting size by order id.' },
        { label: 'E', detail: 'Associate executed quantity with a match id.' },
      ],
    },
    language: 'cpp',
    starterCode: wireTypes + `
template<class T>
T read_be(const std::uint8_t* p) {
    // TODO: Copy an unsigned 16-, 32- or 64-bit field and convert to host order.
    return 0;
}

bool parse_one(std::span<const std::uint8_t> data, std::size_t& cursor, Message& out) {
    // TODO: Validate framing, decode into a local value, then commit.
    return false;
}
`,
    referenceSolution: wireTypes + `
template<class T>
T read_be(const std::uint8_t* p) {
    T value;
    std::memcpy(&value, p, sizeof value);
    if constexpr (std::endian::native == std::endian::little) {
        if constexpr (sizeof(T) == 2) return __builtin_bswap16(value);
        if constexpr (sizeof(T) == 4) return __builtin_bswap32(value);
        if constexpr (sizeof(T) == 8) return __builtin_bswap64(value);
    }
    return value;
}

bool parse_one(std::span<const std::uint8_t> data, std::size_t& cursor, Message& out) {
    if (cursor > data.size() || data.size() - cursor < 2) return false;
    const auto len = read_be<std::uint16_t>(data.data() + cursor);
    if (len < 13 || len > data.size() - cursor - 2) return false;

    const auto* p = data.data() + cursor + 2;
    Message msg{};
    msg.type = static_cast<char>(p[0]);
    msg.id = read_be<std::uint64_t>(p + 1);
    msg.qty = read_be<std::uint32_t>(p + 9);
    switch (msg.type) {
    case 'A':
        if (len != 26 || (p[13] != 'B' && p[13] != 'S')) return false;
        msg.side = static_cast<char>(p[13]);
        msg.price = read_be<std::uint32_t>(p + 14);
        msg.symbol = std::string_view(reinterpret_cast<const char*>(p + 18), 8);
        break;
    case 'X':
        if (len != 13) return false;
        break;
    case 'E':
        if (len != 21) return false;
        msg.match = read_be<std::uint64_t>(p + 13);
        break;
    default:
        return false;
    }
    out = msg;
    cursor += 2 + len;
    return true;
}
`,
    hints: [
      'Validate cursor before subtracting it from the span length. Read the prefix only when two bytes remain.',
      'In C++20 GCC provides __builtin_bswap16, __builtin_bswap32 and __builtin_bswap64.',
      'Check the declared length for the type before reading any type-specific fields. Commit the output only once.',
    ],
    testCases: [
      {
        id: 'itch-stream',
        name: 'Mixed frames and borrowed symbol',
        description: 'Parses a nonzero offset, full-width integers and all three types in sequence.',
        verificationCode: `
const std::uint8_t bytes[] = {
    99, 0,26,'A', 0xfe,2,3,4,5,6,7,8, 1,2,3,4, 'S', 0x80,0,1,2, 'F','O','R','G','E',' ',' ',' ',
    0,21,'E', 0,0,0,0,0,0,0,8, 0,0,0,9, 0x80,2,3,4,5,6,7,8,
    0,13,'X', 0,0,0,0,0,0,1,0, 0,0,1,2
};
Message m{};
std::size_t pos = 1;
if (!parse_one(bytes, pos, m) || pos != 29 || m.type != 'A' || m.side != 'S') return 1;
if (m.id != 0xfe02030405060708ULL || m.qty != 0x01020304 || m.price != 0x80000102) return 2;
if (m.symbol != "FORGE   " || m.symbol.data() != reinterpret_cast<const char*>(bytes + 21)) return 3;
if (!parse_one(bytes, pos, m) || pos != 52 || m.type != 'E' || m.id != 8 || m.qty != 9) return 4;
if (m.match != 0x8002030405060708ULL || m.side || m.price || !m.symbol.empty()) return 5;
if (!parse_one(bytes, pos, m) || pos != sizeof bytes || m.type != 'X' || m.match || m.id != 256 || m.qty != 258) return 6;
if (parse_one(bytes, pos, m) || pos != sizeof bytes || m.type != 'X') return 7;
`,
      },
      {
        id: 'itch-retry',
        name: 'Retry every incomplete prefix',
        description: 'A partial Add leaves the prior message intact until the last symbol byte arrives.',
        verificationCode: `
std::uint8_t bytes[28] = {0,26,'A'};
bytes[15] = 'B';
Message m{'X', 0, 42, 0, 7};
std::size_t pos = 0;
for (std::size_t n = 0; n < sizeof bytes; ++n) {
    if (parse_one({bytes, n}, pos, m) || pos || m.type != 'X' || m.id != 42 || m.qty != 7) return 1;
}
if (!parse_one(bytes, pos, m) || pos != 28 || m.side != 'B' || m.symbol.size() != 8) return 2;
`,
      },
      {
        id: 'itch-malformed',
        name: 'Bad type, side, length and cursor',
        description: 'Rejects malformed complete frames and an out-of-range cursor without consuming bytes.',
        verificationCode: `
std::uint8_t bytes[28] = {0,26,'A'};
auto rejected = [&](std::size_t pos) {
    auto old = pos;
    Message m{'E', 0, 31, 100};
    return !parse_one(bytes, pos, m) && pos == old && m.type == 'E' && m.id == 31 && m.match == 100;
};
if (!rejected(0)) return 1;
bytes[2] = 'X';
if (!rejected(0)) return 2;
bytes[1] = 13;
bytes[2] = '?';
if (!rejected(0)) return 3;
bytes[2] = 'E';
if (!rejected(0) || !rejected(std::size_t(-1))) return 4;
bytes[1] = 21;
std::size_t pos = 0;
Message m{};
if (!parse_one(bytes, pos, m) || pos != 23) return 5;
`,
      },
    ],
    extensions: {
      hft: 'Carry the unconsumed suffix across reads and specify when borrowed symbols expire.',
      math: 'Construct a round-trip property test over all possible two-byte lengths.',
    },
  },
  {
    id: 'hft-vwap-twap-microprice',
    slug: 'hft-vwap-twap-microprice',
    title: 'Queue-Imbalance Microprice & Avellaneda-Stoikov Market-Making Quoter in C++20',
    track: 'hft',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 45,
    prerequisites: ['hft-lob-matching', 'quant-kalman-stat-arb'],
    tagline: 'Turn queue imbalance and inventory risk into a pair of executable tick prices.',
    problemStatement:
      'Implement quote using the opposite queue size to weight each price. Use the resulting microprice as s in the Avellaneda-Stoikov reservation price and compute the optimal half-spread. ' +
      'Return both continuous values with the microprice and integer ticks for the bid (round down) and ask (round up). Snap values within 1e-9 ticks of an integer before rounding. If both land on the same tick, raise the ask by one tick. ' +
      'Assume bid < ask, nonnegative quantities with positive total, positive gamma, k and tick, and nonnegative absolute volatility sigma and remaining time tau = T − t. Prices fit in the tick range. Do not clamp quotes to the book.',
    whyItMatters:
      'A large bid queue can move the fair value estimate upward while a long inventory pushes the quote center down. Returning each component makes the competing effects measurable.',
    mathFormulas: [
      {
        label: 'Queue-weighted microprice',
        latex: String.raw`s=\frac{P_b Q_a+P_a Q_b}{Q_b+Q_a}`,
        explanation: 'When the bid queue dominates, the microprice approaches the ask.',
      },
      {
        label: 'Reservation price',
        latex: String.raw`r=s-q\gamma\sigma^2\tau`,
        explanation: 'Positive inventory shifts both quotes lower.',
      },
      {
        label: 'Optimal half-spread',
        latex: String.raw`\delta=\frac{\log(1+\gamma/k)}{\gamma}+\frac{\gamma\sigma^2\tau}{2}`,
        explanation: 'The liquidity term remains at expiry. Round r − δ and r + δ outward.',
      },
    ],
    scene3D: {
      type: 'orderbook-depth-3d',
      title: 'Queue pressure and inventory',
      subtitle: 'Compare the two best queues before moving the quote center.',
      defaultParams: { levels: 10, spread: 2, depthScale: 1.3 },
      annotations: [
        { label: 'Bid queue', detail: 'More bid depth gives the ask price more weight.' },
        { label: 'Inventory', detail: 'A short position shifts both quotes higher.' },
        { label: 'Tick grid', detail: 'Outward rounding preserves a positive spread.' },
      ],
    },
    language: 'cpp',
    starterCode: quoteTypes + `    // TODO: Compute the center, half-spread and outward tick indices.
    return {};
}
`,
    referenceSolution: quoteTypes + `    const double s = (bid * ask_qty + ask * bid_qty) / (bid_qty + ask_qty);
    const double risk = gamma * sigma * sigma * tau;
    const double r = s - inventory * risk;
    const double half = std::log1p(gamma / k) / gamma + 0.5 * risk;
    auto ticks = [tick](double price) {
        double x = price / tick;
        double nearest = std::round(x);
        return std::abs(x - nearest) <= 1e-9 ? nearest : x;
    };
    auto buy = static_cast<std::int64_t>(std::floor(ticks(r - half)));
    auto sell = static_cast<std::int64_t>(std::ceil(ticks(r + half)));
    if (sell == buy) ++sell;
    return {s, r, half, buy, sell};
}
`,
    hints: [
      'With bid size three times ask size, the microprice is three quarters of the way from bid to ask.',
      'Compute the shared risk term once. Use std::log1p for small gamma/k.',
      'Divide by tick before snapping to nearby integers. A cast truncates toward zero.',
    ],
    testCases: [
      {
        id: 'quote-center',
        name: 'Queue weights and continuous quotes',
        description: 'Checks asymmetric depth, signed inventory and both spread terms.',
        verificationCode: `
auto q = quote(99., 101., 30., 10., 3., .2, 2., .5, 2., .05);
double half = std::log(1.1)/.2 + .2;
if (!(std::abs(q.micro - 100.5) < 1e-10 && std::abs(q.reservation - 99.3) < 1e-10)) return 1;
if (!(std::abs(q.half_spread - half) < 1e-10 && q.bid_ticks == 1972 && q.ask_ticks == 2000)) return 2;
auto one = quote(99., 101., 0., 7., 0., .2, 2., .5, 2., .05);
if (!(std::abs(one.micro - 99.) < 1e-10)) return 3;
`,
      },
      {
        id: 'quote-inventory',
        name: 'Monotone inventory sweep',
        description: 'Checks exact outward rounding, flat tick plateaus and continuous inventory skew.',
        verificationCode: `
auto prev = quote(49., 51., 1., 1., -21., .1, .5, .5, 3., .1);
for (int i = -20; i <= 20; ++i) {
    auto q = quote(49., 51., 1., 1., i, .1, .5, .5, 3., .1);
    if (!(std::abs(q.reservation - (50. - i*.0125)) < 1e-10 &&
          std::abs(q.half_spread - (std::log1p(.1/3)/.1 + .00625)) < 1e-10)) return 1;
    if (q.bid_ticks >= q.ask_ticks || q.bid_ticks > prev.bid_ticks || q.ask_ticks > prev.ask_ticks) return 2;
    if (q.bid_ticks != std::floor((q.reservation - q.half_spread)/.1) ||
        q.ask_ticks != std::ceil((q.reservation + q.half_spread)/.1)) return 3;
    prev = q;
}
`,
      },
      {
        id: 'quote-grid',
        name: 'Expiry, tiny risk aversion and tick boundaries',
        description: 'Retains the liquidity term, snaps decimal grid points and prevents locked quotes.',
        verificationCode: `
auto q = quote(1., 1.2, 1., 1., 100., 1e-17, 3., 0., 10., .1);
if (!(std::abs(q.half_spread - .1) < 1e-12 && std::abs(q.reservation - 1.1) < 1e-12)) return 1;
if (q.bid_ticks != 10 || q.ask_ticks != 12) return 2;
auto tight = quote(99., 101., 2., 2., 0., .1, 0., 1., 1e12, 1.);
if (tight.bid_ticks != 100 || tight.ask_ticks != 101) return 3;
`,
      },
    ],
    extensions: {
      hft: 'Add post-only constraints and replay fills against the matching engine.',
      quant: 'Compare execution shortfall against VWAP and TWAP on the same event stream.',
    },
  },
];
