import type { ProblemLearningGuide } from './types.ts';

export const GUIDES_MATH_QUANT_HFT: Record<string, ProblemLearningGuide> = {
  'math-logsumexp': {
    problemId: 'math-logsumexp',
    intuition: {
      hookTitle: 'Why exp(1000) Fails When the Answer Is Only 1000.69',
      newbieAssumption:
        'If log undoes exp, shouldn’t I be able to compute each exponential, add them up and take the log?',
      whatActuallyHappens:
        'The exponential exp(x) raises about 2.71828 to the power x, and Python must store that result before log can undo it. A typical 64-bit float tops out near 1.8 × 10³⁰⁸, so math.exp overflows above about 709.78. At the other extreme, math.exp(−1000) rounds to zero. Subtracting the same number from every score divides all the exponential weights by the same factor, so their shares stay the same.',
      howTheTrickWorks:
        'Case A (naive) — For [1000, 1000], Python raises OverflowError on the first math.exp(1000). The log never runs.\n' +
        'Case B (the trick) — Subtract 1000 from both scores. Each weight is exp(0) = 1, so the log of the original sum is 1000 + log(2) ≈ 1000.693.\n' +
        'The same two weights give softmax probabilities [0.5, 0.5]. A model can report both the log total and the tie without ever storing exp(1000).',
      mentalModelSteps: [
        'Find the largest score m.',
        'Compute exp(score − m) for each score and add the weights.',
        'Divide each weight by the total to get softmax probabilities.',
        'For LogSumExp, return m + log(total).',
      ],
    },
    examples: [
      {
        title: 'Example 1 — One score earns twice the weight',
        kind: 'core',
        input: `xs = [0.0, math.log(2.0)]
print(logsumexp(xs))
print(stable_softmax(xs))`,
        output: `1.0986122886681096
[0.3333333333333333, 0.6666666666666666]`,
        explanation:
          'Subtract log(2) to get gaps of −log(2) and 0. Their weights are 0.5 and 1, so the total is 1.5. Adding log(2) to log(1.5) gives the first result. Dividing each weight by 1.5 gives shares of one third and two thirds.',
      },
      {
        title: 'Example 2 — A tie beyond the exponential limit',
        kind: 'edge_case',
        input: `xs = [1000.0, 1000.0]
print(logsumexp(xs))
print(stable_softmax(xs))`,
        output: `1000.6931471805599
[0.5, 0.5]`,
        explanation:
          'Both gaps are zero, so both exponentials equal 1. Split the total of 2 equally for softmax. Restore 1000 only after taking log(2), avoiding any call to exp(1000).',
      },
    ],
    thinkAbout: 'What should each function return when there is no score to use as a maximum?',
  },

  'math-online-softmax': {
    problemId: 'math-online-softmax',
    intuition: {
      hookTitle: 'Why a New High Score Can Halve the Running Total',
      newbieAssumption:
        'Each chunk already has a sum of weights. Can’t I just add the sums when I combine chunks?',
      whatActuallyHappens:
        'Softmax turns each score into a weight using exp(score − maximum). That makes the largest weight 1 in every chunk, even when the winning scores differ. A sum alone loses the maximum that gave it its scale. When the maximum rises by a gap g, every old weight shrinks by the same factor exp(−g), so one multiplication updates the whole sum.',
      howTheTrickWorks:
        'Case A (naive) — The scores [0, 0] give a total of 2. A later score of log(2) gets weight 1 in its own chunk. Adding 2 + 1 gives the new leader only 1/3 of the total.\n' +
        'Case B (the trick) — The maximum rose by log(2), so multiply 2 by exp(−log(2)) = 1/2. The new total is 1 + 1 = 2 and the leader gets 1/2.\n' +
        'Even for a million earlier scores, one rescaling updates their contribution. Computing the maximum and total takes one pass and two running numbers.',
      mentalModelSteps: [
        'Start with no maximum and a total of zero.',
        'When a new maximum arrives, multiply the old total by exp(old maximum − new maximum) and add 1.',
        'For any other score, add exp(score − maximum).',
        'Merge nonempty chunks by rescaling both totals to the higher maximum. Divide the final weights by the combined total.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — A larger score arrives last',
        kind: 'core',
        input: `xs = [0.0, 0.0, math.log(2.0)]
print(online_max_and_sum(xs))
print(online_softmax(xs))`,
        output: `(0.6931471805599453, 2.0)
[0.25, 0.25, 0.5]`,
        explanation:
          'The two zeros give a maximum of 0 and a total of 2. The last score raises the maximum by log(2), halving the old total to 1. Add 1 for the new leader, then divide the weights [0.5, 0.5, 1] by 2.',
      },
      {
        title: 'Example 2 — Two tiles with different leaders',
        kind: 'edge_case',
        input: `a = online_max_and_sum([0.0, 0.0])
b = online_max_and_sum([math.log(4.0)])
print(merge_online_stats(a, b))`,
        output: '(1.3862943611198906, 1.5)',
        explanation:
          'Tile a reports 2 units at a maximum of 0. Tile b reports 1 unit at log(4). Each old unit now counts for a quarter, so tile a contributes 0.5 and tile b contributes 1. Simply adding the local totals would give 3.',
      },
    ],
    thinkAbout: 'How can two empty tiles merge without ever subtracting negative infinity from itself?',
  },

  'math-autodiff-jvp': {
    problemId: 'math-autodiff-jvp',
    intuition: {
      hookTitle: 'Why x × x Needs Two Gradient Updates',
      newbieAssumption:
        'Both inputs to x × x point to the same value. If I visit x once, shouldn’t one update be enough?',
      whatActuallyHappens:
        'A gradient measures how fast the final answer changes when you nudge one value. In a product, nudging the left input changes the product at a rate equal to the right input, and vice versa. If x fills both positions, changing x changes both at once. Assigning a number to x.grad replaces whatever was there, so the second contribution can erase the first.',
      howTheTrickWorks:
        'Case A (naive) — At x = 3, x × x = 9. Writing x.grad = 3 for the left input and then x.grad = 3 for the right leaves a slope of 3.\n' +
        'Case B (the trick) — Start at zero and add both contributions. Now x.grad = 0 + 3 + 3 = 6. A change from 3 to 3.001 raises the square by 0.006001, close to 6 × 0.001.\n' +
        'When a model reuses a parameter, training gets the full effect of every use while the backward pass processes each operation just once.',
      mentalModelSteps: [
        'Record each operation’s inputs and how it sends a gradient back.',
        'List each value once, placing its inputs before it.',
        'Give the final answer a gradient of 1 and walk the list backward.',
        'Add a contribution for every input position, including repeats.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — A product plus a constant',
        kind: 'core',
        input: `x, y = Value(2), Value(3)
out = x * y + 4
out.backward()
print(out.data, x.grad, y.grad)`,
        output: '10.0 3.0 2.0',
        explanation:
          'The product is 6 and adding 4 gives 10. Addition passes the output gradient of 1 straight to the product. Multiplication sends y’s value of 3 to x and x’s value of 2 to y.',
      },
      {
        title: 'Example 2 — Two branches share a square',
        kind: 'edge_case',
        input: `x = Value(2)
u = x * x
out = u * 3 + u
out.backward()
print(out.data, u.grad, x.grad)`,
        output: '16.0 4.0 16.0',
        explanation:
          'The square gives u = 4, so the result is 12 + 4. The two branches send 3 and 1 back to u. With 4 accumulated there, each of the two x positions in the product contributes 4 × 2 = 8 to x.grad.',
      },
    ],
    thinkAbout: 'What happens to the stored gradients if you call backward() again on the same graph?',
  },

  'math-welford-variance': {
    problemId: 'math-welford-variance',
    intuition: {
      hookTitle: 'How Three Different Numbers Can Give Zero Variance',
      newbieAssumption:
        'The average of the squares minus the square of the average gives the spread. Why would the size of a shared offset matter?',
      whatActuallyHappens:
        'Variance measures the average squared distance from the mean. A 64-bit float keeps 53 significant binary digits, so the gap between representable numbers grows with their size. Near 10¹⁸, adjacent floats are 128 apart. If two large results round to the same number, subtracting them cannot recover the small difference.',
      howTheTrickWorks:
        'Case A (naive) — For [1,000,000,001, 1,000,000,002, 1,000,000,003], both squared terms round to the same float. Their difference is 0.\n' +
        'Case B (the trick) — Start at the first value. The second value sits 1 above the old mean and 0.5 above the new mean, so add 1 × 0.5. The third adds 1.5 × 1. The sum of squared gaps is 2, giving population variance 2/3.\n' +
        'A streaming monitor can detect that small variation in one pass while keeping only a count, a mean and the sum of squared gaps.',
      mentalModelSteps: [
        'Count the new value and measure its gap from the old mean.',
        'Move the mean by that gap divided by the new count.',
        'Add the old gap times the new gap to the running sum m2.',
        'When merging, include the spread between the means. For variance, divide m2 by the count minus the chosen correction (ddof).',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Two tight groups, one wider spread',
        kind: 'core',
        input: `a = welford_stats([1, 3])
b = welford_stats([5, 7])
stats = chan_merge(a, b)
print(stats)
print(variance_from_stats(stats))`,
        output: `(4, 4.0, 20.0)
5.0`,
        explanation:
          'Each pair has m2 = 2. Their means are 2 and 6, so the combined mean is 4. The gap between means adds 4² × (2 × 2 / 4) = 16 to the two local sums. Divide 20 by 4 for population variance.',
      },
      {
        title: 'Example 2 — Tiny gaps above a billion',
        kind: 'edge_case',
        input: `stats = welford_stats([1e9 + 1, 1e9 + 2, 1e9 + 3])
print(stats)
print(variance_from_stats(stats, ddof=1))`,
        output: `(3, 1000000002.0, 2.0)
1.0`,
        explanation:
          'The first point sets the mean. The second adds 1 × 0.5 to m2 and the third adds 1.5 × 1. The billion cancels out of each gap. With ddof = 1, divide the resulting 2 by 3 − 1.',
      },
    ],
    thinkAbout: 'Can a single observation support a sample variance with ddof = 1?',
  },

  'math-cholesky-spd': {
    problemId: 'math-cholesky-spd',
    intuition: {
      hookTitle: 'Why a Target Variance of 4 Needs a Multiplier of 2',
      newbieAssumption:
        'If a matrix tells me how much two prices vary together, shouldn’t multiplying random draws by that matrix give me exactly that behavior?',
      whatActuallyHappens:
        'Variance is an average of squared deviations, so doubling a random move multiplies its variance by four. Covariance measures how two moves vary together by averaging the product of their deviations. For independent draws with variance 1, each output’s variance equals the sum of the squared weights in its row. The products of weights on shared draws add up to the covariance between rows.',
      howTheTrickWorks:
        'Case A (naive) — Use [[4, 2], [2, 5]] directly. With independent inputs u and v of variance 1, the first output is 4u + 2v, so its variance is 4² + 2² = 20 instead of 4.\n' +
        'Case B (the trick) — Use 2u for the first output and u + 2v for the second. Their variances are 4 and 1 + 4 = 5. Sharing u gives covariance 2 × 1 = 2.\n' +
        'The factor [[2, 0], [1, 2]] reproduces all three targets in the simulation model. Reuse it to solve equations by working down the rows and then back up.',
      mentalModelSteps: [
        'Check for a nonempty square matrix that matches its reflection across the diagonal.',
        'For each entry, subtract the contributions from columns already built.',
        'On the diagonal, reject a nonpositive remainder. Otherwise take its square root.',
        'Below the diagonal, divide by the diagonal value in that column.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — One factor for sampling and solving',
        kind: 'core',
        input: `L = cholesky([[4, 2], [2, 5]])
print(L)
print(sample_correlated(L, [1, 2]))
print(solve_cholesky(L, [6, 7]))`,
        output: `[[2.0, 0.0], [1.0, 2.0]]
[2.0, 5.0]
[1.0, 1.0]`,
        explanation:
          'Start with √4 = 2. The shared entry is 2 / 2 = 1, leaving √(5 − 1²) = 2 on the second diagonal. Multiplying L by [1, 2] gives [2, 5]. For the solve, work down L to get [3, 2], then up its transpose to get [1, 1].',
      },
      {
        title: 'Example 2 — No independent variation left',
        kind: 'edge_case',
        input: 'cholesky([[1, 1], [1, 1]])',
        output: 'ValueError: Matrix is not positive definite at index 1 (val=0.0)',
        explanation:
          'The first diagonal is 1 and the shared entry is also 1. Subtracting its square leaves 1 − 1 = 0 for the second diagonal. The rows are identical, so the strict positivity check fails at index 1.',
      },
    ],
    thinkAbout: 'If only the upper half of the matrix changes, why should a lower-triangular algorithm care?',
  },

  'math-conjugate-gradient': {
    problemId: 'math-conjugate-gradient',
    intuition: {
      hookTitle: 'Why Fixing the Second Equation Can Break the First',
      newbieAssumption:
        'If one equation is already right, I should be able to leave its variable alone and fix the next one.',
      whatActuallyHappens:
        'A row of A lists the multipliers on the variables in one equation. The residual is the gap between the target numbers b and the current results Ax. Even when one gap is zero, changing a variable shared by two rows can reopen it. Conjugate gradient checks how a proposed move affects all rows and mixes in part of the previous direction to preserve earlier progress.',
      howTheTrickWorks:
        'Case A (naive) — For 2x + y = 3 and x + 2y = 0, the first step reaches [1.5, 0]. Changing only y to −0.75 fixes the second equation but drops the first result to 2.25.\n' +
        'Case B (the trick) — The second move combines both variables. Add [0.5, −1] so the first result changes by 2 × 0.5 − 1 = 0 and the second by 0.5 − 2 = −1.5.\n' +
        'Both equations hold at [2, −1] after two steps from zero. Each step needs just one multiplication of the matrix by a vector, which can skip zero entries in a sparse system.',
      mentalModelSteps: [
        'Start at zero and stop if the residual length is already within tolerance.',
        'Divide each gap by the matching diagonal entry to form the first direction.',
        'Multiply the direction by A to see its effect. Choose a step size and update both the guess and the residual.',
        'If needed, combine the new scaled residual with the previous direction and repeat up to the step limit.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Two coupled equations in two steps',
        kind: 'core',
        input: 'print(conjugate_gradient([[2, 1], [1, 2]], [3, 0]))',
        output: '([2.0, -1.0], 2)',
        explanation:
          'Divide [3, 0] by the diagonal to start along [1.5, 0]. A unit step leaves error [0, −1.5]. The new scaled error [0, −0.75] plus a quarter of the first direction gives [0.375, −0.75]. A step of 4/3 adds [0.5, −1], solving both equations.',
      },
      {
        title: 'Example 2 — Close enough before the first step',
        kind: 'edge_case',
        input: 'print(conjugate_gradient([[2]], [0.125], tol=0.125))',
        output: '([0.0], 0)',
        explanation:
          'At x = 0 the error has length 0.125. That equals the tolerance, so the inclusive stopping test succeeds immediately. The solver returns its starting guess after zero iterations.',
      },
    ],
    thinkAbout: 'Can every diagonal entry be positive while a search direction still has negative curvature?',
  },

  'quant-black-scholes-greeks': {
    problemId: 'quant-black-scholes-greeks',
    intuition: {
      hookTitle: 'How a $1.98 Pricing Gap Points to 25% Volatility',
      newbieAssumption:
        'A call lets me buy a stock for a fixed price. If the stock already trades at that price, why would anyone pay for the call?',
      whatActuallyHappens:
        'At expiry, the call pays the amount by which the stock price exceeds the agreed price, called the strike. If the stock finishes below the strike, the call pays zero. Wider price swings can raise the average payout because the upside grows while the minimum payout stays at zero. Black–Scholes uses volatility, a measure of the size of those moves, to price the right today. Vega tells you the local rate of change in the call price per 1.0 change in volatility, where 1% is 0.01.',
      howTheTrickWorks:
        'Case A (naive) — With stock and strike both $100, one year left and zero interest, a 20% volatility estimate gives $7.9656. The market price is $9.9476. Adding the $1.982 gap directly to 0.20 would give 218.2% volatility.\n' +
        'Case B (the trick) — Vega at 20% is about 39.695. Divide the gap by that rate to get 0.20 + 1.982 / 39.695 ≈ 0.24993.\n' +
        'One update gets within 0.01 percentage points of 25%. Repricing and repeating recovers the volatility implied by the quote.',
      mentalModelSteps: [
        'At expiry, use the positive part of stock minus strike for a call and the reverse for a put.',
        'With time left, compute d1 and d2 and the fractions of a normal distribution below each.',
        'Price both options. Compute delta and gamma for stock price changes, vega for volatility and theta for time.',
        'To match a quote, add (market price − model price) / vega to the volatility guess and reprice.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Price a call and recover its volatility',
        kind: 'core',
        input: `args = (100, 100, 1, 0, 0.25)
price = bs_call_price(*args)
print(price, bs_put_price(*args))
print(bs_call_greeks(*args))
print(implied_volatility_call(price, 100, 100, 1, 0,
                              initial_sigma=0.2))`,
        output: `9.94764496602258 9.94764496602258
{'delta': 0.5497382248301129, 'gamma': 0.01583350747778998, 'vega': 39.583768694474955, 'theta': -4.947971086809369}
0.24999999999999994`,
        explanation:
          'Equal spot and strike with zero interest give d1 = 0.125 and d2 = −0.125. Both prices equal 100 × (Φ(d1) − Φ(d2)), where Φ is the standard normal CDF. Delta is Φ(d1). Divide the normal density at d1 by 25 for gamma, or multiply it by 100 for vega and by −12.5 for theta. Starting at 0.2, the solver uses vega to recover 0.25 to floating-point precision.',
      },
      {
        title: 'Example 2 — The right expires today',
        kind: 'edge_case',
        input: `print(bs_call_price(95, 100, 0, 0.05, 0.2))
print(bs_put_price(95, 100, 0, 0.05, 0.2))`,
        output: `0.0
5`,
        explanation:
          'With no time left, the price functions skip d1 and d2. Buying for 100 when the stock costs 95 has no value. Selling for 100 instead of 95 pays 5.',
      },
    ],
    thinkAbout: 'What happens to a Newton step when a change in volatility barely moves the price?',
  },

  'quant-monte-carlo-gbm': {
    problemId: 'quant-monte-carlo-gbm',
    intuition: {
      hookTitle: 'How One Random Draw Can Price Two Paths',
      newbieAssumption:
        'If I reuse a random number with its sign flipped, am I just counting the same information twice?',
      whatActuallyHappens:
        'A simulation estimates the price of a call by averaging what it pays above a fixed strike and discounting that average to today. The random input follows a symmetric bell curve, so reversing its sign gives an equally valid draw. A larger input raises the simulated stock price on one path and lowers it on the other. Their payouts tend to offset each other, but the two paths share a draw, so only averages from separate pairs count as independent observations.',
      howTheTrickWorks:
        'Case A (naive) — Fix the size of a random move so a $100 stock either rises to $125 or falls to $80 (multiply or divide by 1.25). With a $100 strike, two independent signs could both give $25 payouts or both give $0.\n' +
        'Case B (the trick) — Use each sign once. The payouts are $25 and $0, so either starting sign gives the same $12.50 average before discounting.\n' +
        'Pairing removes the variation due to sign at this move size. The size still varies across draws, but two paths now cost one random draw and the call estimate has less noise at the same path count.',
      mentalModelSteps: [
        'Draw one bell-curve value z and compute ending prices with z and −z.',
        'For each price, keep the amount above the strike, or zero if lower.',
        'Average the two payouts and discount the result once.',
        'Use the mean of the pair averages for price and their sample standard deviation divided by √(pair count) for standard error.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Four paths yield two observations',
        kind: 'core',
        input: `auto result = mc_call_antithetic(
    100, 100, 1, 0.125, 0.5, 2, 42);`,
        output: 'MCResult{29.39250045818914, 10.744841873862848}',
        explanation:
          'The rate cancels half the squared volatility, so each pair ends at 100 × exp(±0.5z). Only the higher price beats 100. With GCC’s libstdc++ and seed 42, the draws are 0.70498826642085988 and 1.2938204232729367. Halve each winning payoff and multiply by exp(−0.125) to get 18.64765858432629 and 40.137342332051986. Their mean gives price, and for two observations the standard error is half their gap up to rounding. Other C++ libraries can generate different normal draws.',
      },
      {
        title: 'Example 2 — No time for either path to move',
        kind: 'edge_case',
        input: `auto result = mc_call_antithetic(
    105, 100, 0, 0.05, 0.3, 3, 42);`,
        output: 'MCResult{5.0, 0.0}',
        explanation:
          'Zero maturity makes both the drift and the random move zero. Every path ends at 105 and the discount factor is 1. Each pair contributes 5, so the three observations have no spread.',
      },
    ],
    thinkAbout: 'What standard error can the function report if you request just one pair?',
  },

  'quant-kelly-markowitz': {
    problemId: 'quant-kelly-markowitz',
    intuition: {
      hookTitle: 'How Positions of +3 and −4 Can Use 7 Units of Exposure',
      newbieAssumption:
        'Buying 3 units and selling 4 leaves me short just 1. Shouldn’t that fit comfortably under a limit of 3.5?',
      whatActuallyHappens:
        'The signed sum measures net exposure. A gross limit counts both positions at their full size, because a loss on one asset need not be offset by a gain on the other. Volatility measures the spread of portfolio returns and depends on how the assets move together, recorded in a covariance matrix. Multiplying every position by the same positive number scales both gross exposure and volatility by that number.',
      howTheTrickWorks:
        'Case A (naive) — For [3, −4] with independent returns of variance 1, gross exposure is 7 and volatility is √(3² + 4²) = 5. Halving the positions meets the gross cap of 3.5 but leaves volatility at 2.5, twice the limit of 1.25.\n' +
        'Case B (the trick) — Compare the two allowed multipliers, 3.5 / 7 = 0.5 and 1.25 / 5 = 0.25. Apply the smaller one to both positions to get [0.75, −1].\n' +
        'Gross exposure drops to 1.75 and volatility to 1.25. Both limits hold and the original 3-to-4 hedge ratio survives.',
      mentalModelSteps: [
        'Copy the covariance matrix and multiply only the off-diagonal entries by 1 − alpha.',
        'Solve for weights that give the expected excess returns when multiplied by that matrix. Take the requested fraction.',
        'Sum absolute positions for gross exposure and use the same matrix for volatility.',
        'Leave zero positions alone. Otherwise scale all positions by the smallest of 1 and the two limit-to-usage ratios.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Half of a long-short portfolio',
        kind: 'core',
        input: `cov = [[2, 1], [1, 2]]
print(shrink(cov, 0.5))
print(size_portfolio([3.5, -1], cov, 0.5, 0.5, 2, 2))`,
        output: `[[2, 0.5], [0.5, 2]]
[1.0, -0.5]`,
        explanation:
          'Halving the off-diagonal entries gives 0.5. Multiply the new matrix by [2, −1] to recover [3.5, −1], so that is the direction to size. Taking half gives [1, −0.5]. Gross exposure is 1.5 and volatility is √2, both below 2.',
      },
      {
        title: 'Example 2 — Volatility sets the tighter cap',
        kind: 'edge_case',
        input: `print(size_portfolio([3, -4], [[1, 0], [0, 1]],
                     0, 1, 3.5, 1.25))`,
        output: '[0.75, -1.0]',
        explanation:
          'The identity matrix leaves [3, −4] unchanged. Gross is 3 + 4 = 7, while volatility is √(9 + 16) = 5. Gross permits half size, but volatility permits only a quarter. Multiply both signed positions by 0.25.',
      },
    ],
    thinkAbout: 'How can zero expected returns lead to a valid portfolio without dividing by zero?',
  },

  'quant-kalman-stat-arb': {
    problemId: 'quant-kalman-stat-arb',
    intuition: {
      hookTitle: 'How Updating a Forecast First Hides Half the Surprise',
      newbieAssumption:
        'The newest price should improve my estimate. Why not update the model before measuring how unusual that price is?',
      whatActuallyHappens:
        'The filter predicts one price y from another price x using a baseline plus a slope times x. It also tracks how uncertain those two estimates are and how their errors move together. The predicted variance adds measurement noise to the uncertainty in that forecast. Dividing the miss by its predicted standard deviation gives a surprise score, but fitting the same price first pulls the forecast toward the answer.',
      howTheTrickWorks:
        'Case A (naive) — At x = 1, start with both estimates at 0 and observe y = 8. If each estimate takes a quarter of the miss first, both become 2. The fitted price is 4, leaving a miss of 4 and a score of only 2 using the original standard deviation of 2.\n' +
        'Case B (the trick) — Score the original forecast of 0. With independent starting variances of 1 each and noise variance 2, the predicted variance is 1 + 1 + 2 = 4. The score is 8 / √4 = 4. Now update each estimate by 8 / 4 = 2.\n' +
        'A detector looking for a move above 3 standard deviations catches this observation. The updated estimates are ready for the next price.',
      mentalModelSteps: [
        'Increase each variance to allow the baseline and slope to change between observations.',
        'Predict y from the old estimates and subtract that prediction from y.',
        'Divide the miss by the square root of the predicted variance, including noise.',
        'Use each estimate’s share of the miss to update it, then save both variances and the link between their errors.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Splitting a surprise evenly',
        kind: 'core',
        input: `f = HedgeFilter(q_alpha=0, q_beta=0, noise=2)
print(f.update(1, 8))`,
        output: '(2.0, 2.0, 4.0)',
        explanation:
          'The initial prediction is 0. With x = 1 the two coefficients each contribute 1 to the prediction variance, and noise adds 2. The score is 8 / √4 = 4. Each coefficient gains one quarter of the miss, moving both to 2.',
      },
      {
        title: 'Example 2 — A zero input still changes the slope',
        kind: 'edge_case',
        input: `f = HedgeFilter(q_alpha=1, q_beta=0, noise=1)
print(f.update(1, 4))
print(f.update(0, 5))`,
        output: `(2.0, 1.0, 2.0)
(4.0, 0.5, 1.7320508075688774)`,
        explanation:
          'The first miss of 4 gives gains of 1/2 and 1/4 and leaves cross-covariance −0.5. At x = 0 the next prediction is 2, with variance 3 including noise. Score the miss as 3 / √3. The baseline gains 2 and the saved cross-covariance pulls the slope down by 0.5.',
      },
    ],
    thinkAbout: 'How would a much noisier observation change both the surprise score and the update?',
  },

  'quant-heston-pde-mc': {
    problemId: 'quant-heston-pde-mc',
    intuition: {
      hookTitle: 'Why a Negative Variance Must Survive the Next Step',
      newbieAssumption:
        'Variance measures squared moves, so it can’t be negative. If a simulation gets −0.5, surely I should replace it with zero everywhere.',
      whatActuallyHappens:
        'The Heston model lets the size of price fluctuations change over time. Simulating a whole time interval in one arithmetic step can push its variance estimate below zero. Taking the square root of a negative value can produce NaN, an invalid number that then spreads through the path. The full truncation rule replaces negative variance with zero inside the formulas for growth and random moves, while adding the change to the original stored value.',
      howTheTrickWorks:
        'Case A (naive) — Start at −0.5 with a one-year step, a target variance of 0.25 and a recovery rate of 1. Resetting the stored value to 0 gives 0 + 1 × (0.25 − 0) = 0.25. The next step already has random moves of scale √0.25 = 0.5.\n' +
        'Case B (the trick) — Use 0 only inside the calculation. Both random moves have scale 0 this step, and the stored variance becomes −0.5 + 0.25 = −0.25. The next step still has zero random movement.\n' +
        'The simulated price stays finite through this negative reading, and the option estimate avoids an extra random move caused by resetting the state too early.',
      mentalModelSteps: [
        'Keep the old variance and make a separate copy floored at zero.',
        'Let the price draw supply part of the variance move. Use a separate random draw for the rest.',
        'Use the same copy for both updates. Multiply the price by its growth factor and add the variance change to the raw value.',
        'Restart each path from the initial state, average the payouts above the strike and discount to today.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Negatively correlated spot and variance shocks',
        kind: 'core',
        input: `State s{100, 0.25};
Model m{0, 1, 0.5, 0.5, -1};
auto next = step(s, m, 1, 0.25, 2);`,
        output: 'State{100.0, 0.4375}',
        explanation:
          'The shock scale is √0.25 = 0.5. The spot exponent is −0.125 + 0.5 × 0.25 = 0, leaving spot at 100. Correlation −1 turns the variance shock into −0.25 and removes the second draw. Variance becomes 0.25 + 0.25 − 0.0625.',
      },
      {
        title: 'Example 2 — A negative reading survives a calm step',
        kind: 'edge_case',
        input: `State s{100, -0.5};
Model m{0, 1, 0.25, 0.5, 0};
auto next = step(s, m, 1, 3, -2);
double price = call(s, m, 95, 1, 2, 1, 42);`,
        output: `State{100.0, -0.25}
price = 5.0`,
        explanation:
          'The variance used for both shock sizes is zero. At zero interest the spot stays at 100, while the raw variance climbs from −0.5 by 0.25. Each of the two one-step paths starts fresh and pays 100 − 95 = 5 regardless of the draws.',
      },
    ],
    thinkAbout: 'If a shock drives variance below zero mid-path, which step first feels the loss of randomness?',
  },

  'hft-spsc-ringbuffer': {
    problemId: 'hft-spsc-ringbuffer',
    intuition: {
      hookTitle: 'Why Two Counters Eight Bytes Apart Can Stall Two Cores',
      newbieAssumption:
        'One core writes head and the other writes tail. Since they never write the same variable, why would either writer have to wait?',
      whatActuallyHappens:
        'Each CPU core keeps local copies of recently used memory in a cache. On a machine with 64-byte cache lines, the hardware tracks who may write an entire aligned block of 64 bytes at a time. Before a core can write a shared line, it needs exclusive ownership, which invalidates other cores’ copies. Two writers can force ownership back and forth even when their counters occupy different bytes. This is called false sharing.',
      howTheTrickWorks:
        'Case A (naive) — Put head at byte 0 and tail at byte 8 of an aligned block. Both are on line 0. As the two cores alternate writes, each must take that same line from the other.\n' +
        'Case B (the trick) — Give each counter alignas(64). Now head starts at 0 and tail at 64, on lines 0 and 1. Writing head no longer invalidates the line holding tail.\n' +
        'The two cores stop competing to write one line. The writer still needs to finish storing the item before publishing its new position (release). The reader checks that position before using the item (acquire).',
      mentalModelSteps: [
        'Put the producer’s head and consumer’s tail on separate cache lines.',
        'For a power-of-two capacity, wrap each index with (index + 1) & (capacity − 1).',
        'Read tail with acquire. If the next head would meet it, stop. Otherwise write the item and publish head with release.',
        'Read head with acquire. If it differs from tail, read the item before publishing tail with release.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — The oldest event comes out first',
        kind: 'core',
        input: `SPSCRingBuffer<int, 4> q;
int out = 0;
bool a = q.try_push(17);
bool b = q.try_push(23);
bool popped = q.try_pop(out);
auto size = q.size_approx();`,
        output: `a = true, b = true
popped = true, out = 17
size = 1`,
        explanation:
          'The producer writes 17 in slot 0 and 23 in slot 1, leaving the head at 2. The consumer reads slot 0 and advances the tail to 1. With no concurrent changes, the distance between the markers is one.',
      },
      {
        title: 'Example 2 — Capacity 2 holds at most 1 live item (sentinel slot)',
        kind: 'edge_case',
        input: `SPSCRingBuffer<int, 2> q;
int out = 0;
bool a = q.try_push(7);
bool b = q.try_push(8);
bool popped = q.try_pop(out);
bool retry = q.try_push(8);`,
        output: `a = true, b = false
popped = true, out = 7
retry = true`,
        explanation:
          'After 7 goes in, the next head would wrap to 0, where the tail still sits. The push of 8 fails without overwriting 7. Popping 7 moves the tail to 1, so the retry can write slot 1 and wrap the head to 0.',
      },
    ],
    thinkAbout: 'If a pop fails on an empty queue, what should happen to the caller’s previous out value?',
  },

  'hft-lob-matching': {
    problemId: 'hft-lob-matching',
    intuition: {
      hookTitle: 'Why a Buyer Offering 102 Pays Only 100',
      newbieAssumption:
        'A buyer agrees to pay 102 for three units. Why can’t I fill all three at 102 from whichever seller has enough?',
      whatActuallyHappens:
        'A buy limit is the highest acceptable price. This order book matches buyers with the lowest available sell price and sellers with the highest available buy price. At a tied price, the order that arrived first trades first. Each trade uses the price of the order already waiting in the book, and only the traded quantity leaves the queue.',
      howTheTrickWorks:
        'Case A (naive) — Order 11 offers 2 units at 100 and order 12 then offers 4 at 100. Giving order 12 the entire purchase at the buyer’s limit of 102 skips order 11 and charges 3 × 102 = 306.\n' +
        'Case B (the trick) — Take 2 from order 11 and 1 from order 12 at their posted price. The buyer pays 2 × 100 + 1 × 100 = 300. Order 12 keeps its place with 3 units left.\n' +
        'The buyer pays 6 less and the execution record credits both sellers with the right quantities. A later cancellation can remove precisely the 3 unfilled units.',
      mentalModelSteps: [
        'Find the best opposite price and stop matching if it violates the incoming limit.',
        'Trade with the oldest order there for the smaller remaining quantity. Record both IDs, price and quantity.',
        'Remove filled orders and empty price levels, then check the next match.',
        'Queue any remainder at its own limit and index its ID for cancellation.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — First in line at the same price',
        kind: 'core',
        input: `OrderBook book;
book.add_order(11, Side::Sell, 100, 2);
book.add_order(12, Side::Sell, 100, 4);
auto fills = book.add_order(20, Side::Buy, 102, 3);
auto ask = book.best_ask();`,
        output: `fills = [{20, 11, 100, 2}, {20, 12, 100, 1}]
ask = 100`,
        explanation:
          'Both sellers ask 100. Order 11 arrived first and supplies 2 units. Order 12 supplies the last unit and still has 3 for sale. Both trades execute at 100 even though the buyer was willing to pay 102.',
      },
      {
        title: 'Example 2 — A seller leaves a remainder',
        kind: 'edge_case',
        input: `OrderBook book;
book.add_order(1, Side::Buy, 98, 4);
book.add_order(2, Side::Buy, 101, 2);
auto fills = book.add_order(3, Side::Sell, 100, 5);
auto bid = book.best_bid();
auto ask = book.best_ask();
bool cancelled = book.cancel_order(3);
auto after = book.best_ask();`,
        output: `fills = [{3, 2, 101, 2}]
bid = 98, ask = 100
cancelled = true, after = std::nullopt`,
        explanation:
          'The higher bid of 101 wins despite arriving later. It takes 2 units, and 98 falls below the seller’s limit. The leftover 3 units rest at 100 under ID 3. Cancelling that ID removes the only ask.',
      },
    ],
    thinkAbout: 'What happens to time priority when the middle order at a price is cancelled?',
  },

  'hft-slab-pool-allocator': {
    problemId: 'hft-slab-pool-allocator',
    intuition: {
      hookTitle: 'How Two Slots Can Handle Three Orders Without Calling new',
      newbieAssumption:
        'Every order record has the same size. Shouldn’t asking for memory each time always take the same amount of time?',
      whatActuallyHappens:
        'A general-purpose allocator can often reuse a free block immediately. When its local supply runs out, it may need to refill it or request more memory, so the next call can take longer. This pool reserves a fixed array up front and stores the address of the next available slot inside each free slot. One pointer called head identifies the first free slot, and a null pointer means none are left.',
      howTheTrickWorks:
        'Case A (naive) — Three orders arrive. The first two overlap, then the first finishes before the third arrives. Calling new for each arrival makes 3 allocation requests even though at most 2 orders are live.\n' +
        'Case B (the trick) — Start with the free list 0 → 1 → null. Two checkouts leave it empty. Returning slot 0 makes the list 0 → null, so the third order gets slot 0 immediately.\n' +
        'All 3 arrivals use zero heap calls after setup. Checkout and return each change a fixed number of fields even in a pool of a million slots, and exhaustion returns nullptr immediately.',
      mentalModelSteps: [
        'Link the slots once, mark them free and record their owning pool.',
        'If head is null, return nullptr. Otherwise remove the first slot and mark it live.',
        'Have the caller write the new order ID and discard the pointer after release.',
        'Reject null, foreign or already free slots. Put a valid returned slot at the front.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Recycling the single slot in O(1)',
        kind: 'core',
        input: `SlabPool<1> pool;
auto* first = pool.allocate();
first->order_id = 41;
bool released = pool.deallocate(first);
auto* next = pool.allocate();
next->order_id = 52;
auto id = next->order_id;`,
        output: `released = true
id = 52`,
        explanation:
          'The first checkout takes the only slot. Returning it puts it back at the front, so the next checkout succeeds. The new caller writes 52 before reading the slot and leaves the old pointer alone.',
      },
      {
        title: 'Example 2 — Rejecting a pointer owned by another pool',
        kind: 'edge_case',
        input: `SlabPool<1> a, b;
auto* p = a.allocate();
bool accepted = b.deallocate(p);
auto* extra = a.allocate();
bool returned = a.deallocate(p);`,
        output: `accepted = false
extra = nullptr
returned = true`,
        explanation:
          'Pool b sees that p belongs to a and refuses the return. The slot is still live in a, so its second checkout finds no free slot. The original owner can still accept p.',
      },
    ],
    thinkAbout: 'What could go wrong if the same slot entered the free list twice before its next checkout?',
  },

  'hft-itch-wire-parser': {
    problemId: 'hft-itch-wire-parser',
    intuition: {
      hookTitle: 'How a 13-Byte Message Turns Into 3,328 Bytes',
      newbieAssumption:
        'The first two bytes contain the message length. Why can’t I read them as an integer and move straight to the next message?',
      whatActuallyHappens:
        'This feed sends the most significant byte first, so the first length byte counts groups of 256. A little-endian CPU treats the first byte of a native integer as the least significant one. A message can also start at an address unsuitable for a direct integer read, and a network read can stop halfway through a message. Copying bytes into a local integer avoids the alignment problem, but the parser still has to check the available length and byte order.',
      howTheTrickWorks:
        'Case A (naive) — Read the bytes [0, 13] as a native little-endian integer and you get 0 + 13 × 256 = 3,328. A complete 15-byte cancellation now looks incomplete.\n' +
        'Case B (the trick) — Decode 0 × 256 + 13 = 13 payload bytes. With only 14 bytes in hand, keep the cursor at 0 and the old output intact. When byte 15 arrives, validate the cancellation and advance by 2 + 13 = 15.\n' +
        'The feed handler can retry a split message without losing its start or waiting for thousands of extra bytes. For an add order it can also borrow all 8 symbol bytes without copying them.',
      mentalModelSteps: [
        'Check the cursor and the two length bytes, then decode the length in feed order.',
        'Check that the whole payload fits and that its length matches its type.',
        'Copy each number into a local variable and reverse its bytes on little-endian machines. For add orders, check the side and borrow the symbol.',
        'Only after all checks pass, replace the output and move past the prefix and payload.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — A complete cancellation',
        kind: 'core',
        input: `const std::uint8_t data[] = {
    0, 13, 'X', 0, 0, 0, 0, 0, 0, 1, 2,
    0, 0, 0, 5
};
std::size_t cursor = 0;
Message out{};
bool ok = parse_one(data, cursor, out);`,
        output: `ok = true, cursor = 15
out = Message{'X', '\\0', 258, 0, 5, 0, ""}`,
        explanation:
          'The first two bytes announce 13 more. X identifies a cancellation. The eight ID bytes end in 1 and 2, giving 1 × 256 + 2 = 258. The last four bytes give quantity 5. Unused fields stay zero or empty. The cursor advances by 2 + 13.',
      },
      {
        title: 'Example 2 — The last byte is missing',
        kind: 'edge_case',
        input: `const std::uint8_t data[] = {
    0, 13, 'X', 0, 0, 0, 0, 0, 0, 1, 2,
    0, 0, 0
};
std::size_t cursor = 0;
Message out{'E', '\\0', 7, 90, 3, 0, ""};
bool ok = parse_one(data, cursor, out);`,
        output: `ok = false, cursor = 0
out = Message{'E', '\\0', 7, 90, 3, 0, ""}`,
        explanation:
          'There are only 12 bytes after the prefix, one short of the promised 13. The bounds check fails before decoding the new order. Both the starting position and the previous execution message survive intact.',
      },
    ],
    thinkAbout: 'What happens to a borrowed eight-byte symbol if the feed overwrites the input buffer?',
  },

  'hft-vwap-twap-microprice': {
    problemId: 'hft-vwap-twap-microprice',
    intuition: {
      hookTitle: 'Why a 100 Midpoint Can Give a 99.50 Quote Center',
      newbieAssumption:
        'If the best buy price is 99 and the best sell price is 101, shouldn’t my quotes always be centered on 100?',
      whatActuallyHappens:
        'The midpoint ignores how many units people want to buy or sell at those prices. This model weights the sell price by the quantity waiting to buy and the buy price by the quantity waiting to sell. That weighted estimate is the microprice. Holding extra units exposes the dealer to a price drop, so the model lowers the quote center to make selling more attractive and buying less attractive. The bid and ask sit a distance called the half-spread on either side of that center, then round to allowed price increments called ticks.',
      howTheTrickWorks:
        'Case A (naive) — With 3 units bid at 99 and 1 offered at 101, the midpoint is (99 + 101) / 2 = 100. It stays 100 whether the dealer holds zero units or one.\n' +
        'Case B (the trick) — The microprice is (99 × 1 + 101 × 3) / 4 = 100.5. Subtract 1 for holding one unit at one unit of risk to get 99.5. A half-spread of 1.193 gives prices near 98.307 and 100.693.\n' +
        'With a 0.50 tick, rounding outward gives a bid of 98 and an ask of 101. Both are valid prices, each one tick lower than if the dealer used the midpoint with that same half-spread.',
      mentalModelSteps: [
        'Weight each price by the opposite quantity and divide by the total quantity.',
        'Multiply risk aversion (gamma), squared volatility (sigma²) and time left. Subtract inventory times this risk from the microprice.',
        'For the half-spread, add half that risk to log1p(gamma / k) / gamma, where k controls how quickly orders become harder to fill.',
        'Convert both prices to ticks, snap near integers, then round the bid down and ask up. Raise a tied ask by one tick.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — More buyers, but a long inventory',
        kind: 'core',
        input: `auto q = quote(99, 101, 3, 1,
               1, 1, 1, 1, 1, 0.5);`,
        output: 'Quote{100.5, 99.5, 1.1931471805599454, 196, 202}',
        explanation:
          'The microprice is (99 × 1 + 101 × 3) / 4 = 100.5. One unit of inventory and unit risk lower the center to 99.5. The half-spread is log(2) + 0.5. Subtract and add it, divide each price by 0.5, then round outward to 196 and 202 ticks.',
      },
      {
        title: 'Example 2 — Both sides snap to one tick',
        kind: 'edge_case',
        input: `auto q = quote(99, 101, 1, 1,
               0, 1, 0, 1, 1e10, 1);`,
        output: 'Quote{100.0, 100.0, 9.999999999500001e-11, 100, 101}',
        explanation:
          'Balanced queues put the center at 100 and zero volatility removes the risk term. The remaining half-spread is log1p(1e−10), below the 1e−9 tick snapping tolerance. Both sides snap to 100, so the final tie check lifts only the ask to 101.',
      },
    ],
    thinkAbout: 'Where does the microprice land if the ask queue is empty but buyers are still waiting?',
  },
};
