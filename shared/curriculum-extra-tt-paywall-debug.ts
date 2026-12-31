import type { ProblemDefinition } from './types.ts';

// Share unchanged model code so a repair can be read as a small diff.
const linearGrad = `def _mean_grad(w, b, xs, ys):
    dw, db = [0.0] * len(w), 0.0
    for x, target in zip(xs, ys):
        error = sum(v*f for v, f in zip(w, x)) + b - target
        db += error
        for j, f in enumerate(x):
            dw[j] += error * f
    return [g/len(xs) for g in dw], db/len(xs)


def train_step_accumulated(weights, bias, xs, ys, lr, micro_batch_size):
    w, b = weights[:], bias
    grad_w, grad_b = [0.0] * len(w), 0.0
    for start in range(0, len(xs), micro_batch_size):
        stop = start + micro_batch_size
        micro = xs[start:stop]
        dw, db = _mean_grad(w, b, micro, ys[start:stop])
`;

const fullBatchCheck = `
def _compare_steps(xs, ys, sizes):
    w, b, lr = [0.4, -0.25], 0.3, 0.07
    actual_w, actual_b = w[:], b
    for step, size in enumerate(sizes):
        errors = [w[0]*u + w[1]*v + b - y for (u, v), y in zip(xs, ys)]
        w = [a - lr*sum(e*x[j] for e, x in zip(errors, xs))/len(xs)
             for j, a in enumerate(w)]
        b -= lr*sum(errors)/len(xs)
        before = actual_w
        saved = actual_w[:]
        actual_w, actual_b = train_step_accumulated(actual_w, actual_b, xs, ys, lr, size)
        assert before == saved, "input weights changed"
        assert len(actual_w) == 2
        for label, got, want in zip(("w0", "w1", "bias"), [*actual_w, actual_b], [*w, b]):
            assert abs(got - want) < 1e-10, f"step {step}, size {size}, {label}: {got} vs {want}"
`;

const batchNorm = `import math


class BatchNorm1DLinearModel:
    def __init__(self):
        self.w, self.b = 0.8, -0.2
        self.grad_w = self.grad_b = 0.0
        self.running_mean, self.running_var = 0.0, 1.0
        self.training = True

    def _loss(self, xs, ys, *, backward=True):
        mean, var = self.running_mean, self.running_var
        if self.training:
            mean = sum(xs) / len(xs)
            var = sum((x - mean)**2 for x in xs) / len(xs)
            self.running_mean = 0.9*self.running_mean + 0.1*mean
            self.running_var = 0.9*self.running_var + 0.1*var
        z = [(x - mean) / math.sqrt(var + 1e-5) for x in xs]
        errors = [self.w*u + self.b - y for u, y in zip(z, ys)]
        if backward:
            self.grad_w += sum(e*u for e, u in zip(errors, z)) / len(xs)
            self.grad_b += sum(errors) / len(xs)
        return sum(e*e for e in errors) / (2*len(xs))

    def train_step(self, xs, ys, lr):
        self.training = True
        loss = self._loss(xs, ys)
        self.w -= lr*self.grad_w
        self.b -= lr*self.grad_b
        self.grad_w = self.grad_b = 0.0
        return loss

    def evaluate(self, xs, ys):
`;

const convBlock = `def _conv(x, kernel):
    padded = [0.0] + x + [0.0]
    return [sum(padded[i+j]*v for j, v in enumerate(kernel)) for i in range(len(x))]


def _conv_backward(x, kernel, dout, dx):
    # Write the input gradient into caller-provided workspace.
    dx[:] = [0.0] * len(x)
    dk = [0.0] * len(kernel)
    for i, g in enumerate(dout):
        for j, v in enumerate(kernel):
            pos = i + j - 1
            if 0 <= pos < len(x):
                dx[pos] += v*g
                dk[j] += x[pos]*g
    return dk


def residual_loss_grads(x, target, k1, k2, a, b):
    hidden = [max(0.0, v) for v in _conv(x, k1)]
    y = [v + r for v, r in zip(x, _conv(hidden, k2))]
    err = [a*v + b - t for v, t in zip(y, target)]
    loss = sum(e*e for e in err) / (2*len(x))
    da = sum(e*v for e, v in zip(err, y)) / len(x)
    db = sum(err) / len(x)
    dy = [a*e/len(x) for e in err]
    scratch = dy[:]
`;

const convTail = `    for i, h in enumerate(hidden):
        if h <= 0:
            scratch[i] = 0.0
    dx = [0.0] * len(x)
    dk1 = _conv_backward(x, k1, scratch, dx)
    dx = [g + r for g, r in zip(dy, dx)]
    return loss, dk1, dk2, da, db, dx
`;

const finiteDiff = `
def _check_derivatives(which):
    x = [1.2, -0.8, 0.5, 1.3, -1.1, 0.7]
    target = [0.1, 0.6, -1.1, -0.2, 0.4, 1.5]
    params = [[0.2, 0.9, -0.1], [-0.4, 0.2, 0.3], [1.1], [-0.15], x]
    def objective():
        p, q, (a,), (b,), signal = params
        def filt(s, k, i):
            return sum(k[j]*s[i+j-1] for j in range(3) if 0 <= i+j-1 < len(s))
        h = [max(0, filt(signal, p, i)) for i in range(len(signal))]
        return sum((a*(v + filt(h, q, i)) + b - target[i])**2
                   for i, v in enumerate(signal)) / (2*len(signal))
    loss, dp, dq, da, db, dx = residual_loss_grads(x, target, params[0], params[1], 1.1, -0.15)
    assert abs(loss - objective()) < 1e-12, "forward loss"
    for group in which:
        grad = [dp, dq, [da], [db], dx][group]
        assert len(grad) == len(params[group])
        for j, v in enumerate(params[group]):
            params[group][j] = v + 1e-6
            plus = objective()
            params[group][j] = v - 1e-6
            minus = objective()
            params[group][j] = v
            want = (plus - minus) / 2e-6
            assert abs(grad[j] - want) < 1e-7, f"group {group}, index {j}: {grad[j]} vs {want}"
`;

const attention = `import math


def _project(rows, weights):
    return [[sum(a*b for a, b in zip(row, col)) for col in zip(*weights)] for row in rows]


def causal_multi_head_attention(x, wq, wk, wv, wo, num_heads):
    T, D = len(x), len(x[0])
    d = D // num_heads

    def split(rows):
`;

const scoreRows = `    Q, K, V = [split(_project(x, w)) for w in (wq, wk, wv)]
    probs = [[None] * T for _ in range(num_heads)]
    context = [[] for _ in x]
    for h in range(num_heads):
        for i, query in enumerate(Q[h]):
            scores = [sum(a*b for a, b in zip(query, key)) / math.sqrt(d) for key in K[h]]
            for j in range(i+1, T):
`;

const mergeHeads = `            peak = max(scores)
            masses = [math.exp(v - peak) for v in scores]
            total = sum(masses)
            row = [v/total for v in masses]
            probs[h][i] = row
            context[i].extend(sum(p*v for p, v in zip(row, col)) for col in zip(*V[h]))
    return _project(context, wo), probs
`;

const attentionCheck = `
import math
_eye = [[float(i == j) for j in range(4)] for i in range(4)]
_tokens = [[1, 2, 3, -1], [4, -2, 0, 1], [-1, 2, 1, 2], [2, 0, 4, -3], [3, 1, -1, 5]]

def _close(got, want):
    if isinstance(want, list):
        assert len(got) == len(want), "shape mismatch"
        for u, v in zip(got, want):
            _close(u, v)
    else:
        assert abs(got - want) < 1e-12, f"{got} vs {want}"
`;

export const EXTRA_TT_PAYWALL_DEBUG_PROBLEMS: ProblemDefinition[] = [
  {
    id: 'pytorch-debug-grad-accum',
    slug: 'pytorch-debug-grad-accum',
    title: 'Debug: Training Changes When You Split a Batch',
    track: 'pytorch',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 25,
    prerequisites: ['pytorch-custom-autograd'],
    tagline: 'Recover the same SGD trajectory even when the last chunk holds just one example.',
    problemStatement:
      'A linear regressor takes a different step as soon as its batch is split. Repair train_step_accumulated(weights, bias, xs, ys, lr, micro_batch_size). ' +
      'Each row of xs matches the weight vector and has one scalar target in ys. Minimize half the mean squared error over the whole nonempty batch. ' +
      'Process consecutive slices of at most micro_batch_size examples, a positive integer. Return (new_weights, new_bias) without mutating inputs. ' +
      'Match one full-batch SGD step within 1e-10 per coordinate, including on repeated calls. Retain the memory limit by computing gradients one slice at a time.',
    whyItMatters:
      'Reducing memory pressure by splitting a batch should preserve the optimization experiment. A small tail can silently dominate a full update.',
    mathFormulas: [
      {
        label: 'Per-example gradient',
        latex: String.raw`g_i=(w^\top x_i+b-y_i)\begin{bmatrix}x_i\\1\end{bmatrix}`,
        explanation: 'The bias receives the residual directly. Each weight receives the residual times its feature.',
      },
      {
        label: 'Logical step',
        latex: String.raw`\theta^+=\theta-\eta\sum_m\frac{n_m}{N}\bar g_m(\theta)`,
        explanation: 'Every slice contributes its share of the examples, with all gradients evaluated at the same parameters.',
      },
    ],
    scene3D: {
      type: 'tensor-strides-3d',
      title: 'Seven rows in chunks of three',
      subtitle: 'Trace the contribution of the final row back to the full batch.',
      defaultParams: { rows: 7, cols: 3, transposed: 0, offset: 0 },
      annotations: [
        { label: 'Row', detail: 'Two features and a constant one supply all three derivatives.' },
        { label: 'Slice', detail: 'The first two groups each own three sevenths of the update.' },
        { label: 'Tail', detail: 'One remaining example supplies one seventh of the update.' },
      ],
    },
    language: 'python',
    starterCode: `${linearGrad}        grad_w = [g + v for g, v in zip(grad_w, dw)]
        grad_b += db
        w = [v - lr*g for v, g in zip(w, grad_w)]
        b -= lr*grad_b
    return w, b
`,
    referenceSolution: `${linearGrad}        share = len(micro) / len(xs)
        grad_w = [g + share*v for g, v in zip(grad_w, dw)]
        grad_b += share*db
    return [v - lr*g for v, g in zip(w, grad_w)], b - lr*grad_b
`,
    hints: [
      'Trace the parameter values seen by the second slice and compare them with the full-batch forward pass.',
      'A slice mean has already divided by its own row count. How many rows does each mean represent?',
      'Scale each mean by its actual row count divided by the total, then apply both accumulated gradients after the loop.',
    ],
    testCases: [
      {
        id: 'ttpd-acc-equal',
        name: 'Equal halves',
        description: 'Two equal slices reproduce a single update of the weights and intercept.',
        verificationCode: `${fullBatchCheck}
_compare_steps([[1, 2], [-2, 0], [3, 1], [0, 4]], [1, 0, -1, 3], [2])
`,
      },
      {
        id: 'ttpd-acc-tail',
        name: 'Outlier in the last row',
        description: 'A singleton tail gets one fifth of the mass even if it has the largest residual.',
        verificationCode: `${fullBatchCheck}
_compare_steps([[0, 1], [1, 1], [1, 0], [2, 0], [-3, 5]], [0, 1, 1, 2, 20], [2])
`,
      },
      {
        id: 'ttpd-acc-loop',
        name: 'Changing memory budgets',
        description: 'Compare every iterate as the slice size alternates across 40 logical steps.',
        verificationCode: `${fullBatchCheck}
_compare_steps([[i/4, i%3 - 1] for i in range(7)], [0, 2, -1, 1, 4, 1, 2], [9, 1, 3, 4, 7]*8)
`,
      },
    ],
    extensions: {
      quant: 'Partition a return panel by trading day and derive the weights for equal influence per observation versus equal influence per day.',
      hft: 'Replay a fixed set of fills in variable packet sizes and measure how often a packet boundary changes an online fit.',
      math: 'For two quadratic losses, expand sequential SGD to second order in the learning rate and identify the term that depends on slice order.',
    },
  },
  {
    id: 'pytorch-debug-val-mode',
    slug: 'pytorch-debug-val-mode',
    title: 'Debug: Validation Changes the Next Epoch',
    track: 'pytorch',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 25,
    prerequisites: ['pytorch-custom-autograd'],
    tagline: 'Make validation a read-only observation, even between gradient contributions.',
    problemStatement:
      'BatchNorm1DLinearModel normalizes a batch of scalars before fitting a linear head. More validation calls change the next training update. ' +
      'Repair evaluate(xs, ys) to return half the mean squared error using the stored running mean and variance with epsilon 1e-5. ' +
      'Leave the parameters, running statistics, any pending gradients and the caller’s training flag unchanged, including on failure. ' +
      'Keep train_step(xs, ys, lr) intact. It uses population batch variance, updates running statistics with momentum 0.1, consumes accumulated gradients and clears them after SGD. ' +
      'Use only Python lists and the standard library. The backward switch models gradient recording in this hand-written model.',
    whyItMatters:
      'If validation writes into training state, the checkpoint schedule becomes a hidden hyperparameter and held-out data can steer the fit.',
    mathFormulas: [
      {
        label: 'Training state',
        latex: String.raw`s^+=0.9s+0.1s_{\mathrm{batch}},\qquad s\in\{\mu,\sigma^2\}`,
        explanation: 'Only a training batch contributes to the exponential moving averages.',
      },
      {
        label: 'Frozen prediction',
        latex: String.raw`\hat y_i=w\frac{x_i-\mu_{\mathrm{run}}}{\sqrt{v_{\mathrm{run}}+10^{-5}}}+b`,
        explanation: 'Grouping validation examples differently should leave each prediction unchanged.',
      },
    ],
    scene3D: {
      type: 'memory-hierarchy-3d',
      title: 'Persistent state and temporary activations',
      subtitle: 'Follow a validation read through the model and locate every possible write.',
      defaultParams: { tileSize: 16, padding: 0, banks: 32 },
      annotations: [
        { label: 'Stored moments', detail: 'Read the running statistics computed by training.' },
        { label: 'Local values', detail: 'Discard normalized inputs and residuals after computing the metric.' },
        { label: 'Gradient buffers', detail: 'Preserve even a partially accumulated training gradient.' },
      ],
    },
    language: 'python',
    starterCode: `${batchNorm}        return self._loss(xs, ys)
`,
    referenceSolution: `${batchNorm}        previous = self.training
        self.training = False
        try:
            return self._loss(xs, ys, backward=False)
        finally:
            self.training = previous
`,
    hints: [
      'Snapshot the entire model around one evaluation, including fields that the optimizer never updates directly.',
      'The training flag chooses statistics. Trace the separate condition that writes into grad_w and grad_b.',
      'Save the mode, set training to False, call _loss with backward=False and restore the saved mode in finally.',
    ],
    testCases: [
      {
        id: 'ttpd-val-loss',
        name: 'Frozen moments under distribution shift',
        description: 'Use hand-set running statistics for both a batch and its individual rows.',
        verificationCode: `import math
m = BatchNorm1DLinearModel()
m.running_mean, m.running_var = 2.0, 4.0
xs, ys = [10.0, 14.0, -3.0], [1.0, 0.0, -1.0]
losses = [0.5*(0.8*(x-2)/math.sqrt(4.00001)-0.2-y)**2 for x, y in zip(xs, ys)]
assert abs(m.evaluate(xs, ys) - sum(losses)/3) < 1e-12, "validation used batch statistics"
for x, y, expected in zip(xs, ys, losses):
    assert abs(m.evaluate([x], [y]) - expected) < 1e-12
assert m.training and (m.running_mean, m.running_var) == (2.0, 4.0)
`,
      },
      {
        id: 'ttpd-val-grads',
        name: 'Pending gradients survive evaluation',
        description: 'Preserve both entry modes and nonzero gradients, including when a forward pass fails.',
        verificationCode: `for mode in (False, True):
    m = BatchNorm1DLinearModel()
    m.training, m.grad_w, m.grad_b = mode, 0.125, -0.75
    before = vars(m).copy()
    m.evaluate([2, 5], [1, 2])
    assert vars(m) == before, "evaluation wrote to pending training state"
    try:
        m.evaluate([1.0], [None])
    except TypeError:
        pass
    assert vars(m) == before, "failed evaluation leaked state"
`,
      },
      {
        id: 'ttpd-val-replay',
        name: 'Ten evaluations versus none',
        description: 'Training state and the next epoch match bit for bit across different validation schedules.',
        verificationCode: `import struct
def _state(model):
    return struct.pack("!?6d", model.training, model.w, model.b, model.grad_w,
                       model.grad_b, model.running_mean, model.running_var)
left, right = BatchNorm1DLinearModel(), BatchNorm1DLinearModel()
for m in (left, right):
    m.train_step([1, 3, 5], [0, 2, -1], 0.05)
    assert (m.running_mean, m.running_var) == (0.1*3, 0.9 + 0.1*(8/3))
for i in range(10):
    right.evaluate([10+i, 7, 9], [2, -1, 0])
unchanged = _state(left) == _state(right)
for m in (left, right):
    m.train_step([0, 1, 4], [1, -2, 0], 0.03)
assert _state(left) == _state(right) and unchanged, "validation schedule affected training"
`,
      },
    ],
    extensions: {
      quant: 'Define which moments a walk-forward backtest may update at each timestamp, then test for leakage with an extreme future sample.',
      hft: 'Design a read-only snapshot for a live inference worker while another worker publishes fresh normalization statistics.',
      math: 'Compute the displacement of the running mean after ten accidental updates on the same validation batch.',
    },
  },
  {
    id: 'pytorch-debug-residual-grad',
    slug: 'pytorch-debug-residual-grad',
    title: 'Debug: Loss Falls but the Convolutions Never Learn',
    track: 'pytorch',
    tier: 3,
    difficulty: 'intermediate',
    estimatedMinutes: 30,
    prerequisites: ['pytorch-custom-autograd', 'pytorch-conv2d-im2col'],
    tagline: 'Find where the residual path loses its gradient while the head keeps fitting.',
    problemStatement:
      'A pointwise linear head learns, yet both three-tap filters stay at initialization. Repair residual_loss_grads(x, target, k1, k2, a, b) on equal-length nonempty 1D lists. ' +
      'Use centered cross-correlation with one zero on each side, a ReLU between filters and an identity skip. Predict a*y[i]+b at each site. ' +
      'Return (loss, dk1, dk2, da, db, dx) for half the mean squared error. Use analytic derivatives, take the ReLU derivative at zero to be zero and preserve the inputs. ' +
      'Inspect the workspace used by the manual backward pass. The corrected filters should learn a one-sample delay that a pointwise head cannot fit.',
    whyItMatters:
      'A falling loss can hide an entire untrained branch. Checking parameter motion and local derivatives reveals which operations actually learn.',
    mathFormulas: [
      {
        label: 'Branch and skip',
        latex: String.raw`y=x+F(x),\quad F(x)=C_{k_2}\!\left(\max(0,C_{k_1}x)\right)`,
        explanation: 'The identity path exposes the signal directly to the head.',
      },
      {
        label: 'Additive backward pass',
        latex: String.raw`g_x=g_y+J_F(x)^\top g_y,\quad g_y=\frac{a}{N}(ay+b-\mathrm{target})`,
        explanation: 'The same upstream derivative enters both paths. Add the returning contributions at the input.',
      },
      {
        label: 'Shared tap',
        latex: String.raw`\frac{\partial L}{\partial k_j}=\sum_i g_i\,\tilde u_{i+j-1}`,
        explanation: 'Accumulate contributions over every valid use of the tap, with zeros outside the signal.',
      },
    ],
    scene3D: {
      type: 'thread-grid-3d',
      title: 'One worker per output site',
      subtitle: 'Track which adjacent workers contribute to the same input derivative.',
      defaultParams: { blocks: 2, threadsPerBlock: 32, arrayLength: 48 },
      annotations: [
        { label: 'Site', detail: 'The head supplies one scalar gradient per site.' },
        { label: 'Neighbors', detail: 'Three taps scatter contributions to nearby input sites.' },
        { label: 'Skip', detail: 'The direct contribution survives while branch workspaces are reused.' },
      ],
    },
    language: 'python',
    starterCode: `${convBlock}    dk2 = _conv_backward(hidden, k2, scratch, scratch)
${convTail}`,
    referenceSolution: `${convBlock}    dk2 = _conv_backward(hidden, k2, dy, scratch)
${convTail}`,
    hints: [
      'Compare the norms of da, dk2 and dk1 after a single nonzero error.',
      'Check which list objects hold the incoming and outgoing derivatives when _conv_backward starts.',
      'Read dy directly for the second filter and write to a separate scratch list. Keep dy untouched until you add the skip.',
    ],
    testCases: [
      {
        id: 'ttpd-res-taps',
        name: 'Six tap derivatives',
        description: 'Check both kernels against centered differences of an independent forward calculation.',
        verificationCode: `${finiteDiff}
_check_derivatives([1, 0])
`,
      },
      {
        id: 'ttpd-res-input',
        name: 'Input and head derivatives',
        description: 'Check both paths at the boundaries and inside the signal, including inactive ReLUs.',
        verificationCode: `${finiteDiff}
_check_derivatives([2, 3, 4])
`,
      },
      {
        id: 'ttpd-res-training',
        name: 'Learn a one-sample delay',
        description: 'Move both filters and beat the best pointwise affine fit by at least a factor of ten.',
        verificationCode: `import random
rng = random.Random(19)
x = [rng.random() for _ in range(48)]
target = [0.0] + x[:-1]
mx, mt = sum(x)/len(x), sum(target)/len(x)
slope = sum((v-mx)*(t-mt) for v, t in zip(x, target)) / sum((v-mx)**2 for v in x)
baseline = sum((slope*(v-mx)+mt-t)**2 for v, t in zip(x, target))/(2*len(x))
p0, q0 = [0.1, 0.8, 0.1], [0.1, 0.0, 0.05]
p, q, a, b = p0[:], q0[:], 0.6, 0.0
for step in range(400):
    loss, dp, dq, da, db, _ = residual_loss_grads(x, target, p, q, a, b)
    if step == 0:
        initial = loss
    p = [v-0.15*g for v, g in zip(p, dp)]
    q = [v-0.15*g for v, g in zip(q, dq)]
    a, b = a-0.15*da, b-0.15*db
assert loss < initial, "head did not learn"
for name, old, new in [("conv1", p0, p), ("conv2", q0, q)]:
    assert max(abs(v-w) for v, w in zip(old, new)) > 0.1, f"{name} barely moved"
assert loss < baseline/10, f"loss {loss} vs skip-only {baseline}"
`,
      },
    ],
    extensions: {
      quant: 'Train on signed return increments and test whether two complementary ReLU channels improve a lag predictor.',
      hft: 'Rewrite both filters with past-only taps and check that a later quote cannot change an earlier signal.',
      math: 'Derive the transpose of the padded cross-correlation matrix and show how its boundary rows affect dx.',
    },
  },
  {
    id: 'pytorch-debug-causal-mha',
    slug: 'pytorch-debug-causal-mha',
    title: 'Debug: Appending a Token Changes the Past',
    track: 'pytorch',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 35,
    prerequisites: ['pytorch-causal-gqa'],
    tagline: 'Catch future leakage in both the score matrix and the head layout.',
    problemStatement:
      'Repair causal_multi_head_attention(x, wq, wk, wv, wo, num_heads). Appending tokens currently changes earlier outputs. ' +
      'Use nested lists for nonempty x of shape (T,D) and four (D,D) matrices. Right-multiply by each projection. Split contiguous features of each token into equal heads of width d=D/num_heads. ' +
      'Apply scaled dot-product attention within each head, including the current token, using stable row softmax. Concatenate the contexts in head order and right-multiply by wo. ' +
      'Return (output, probabilities) shaped (T,D) and (num_heads,T,T). Future probabilities must be exactly zero. Every existing output must agree within 1e-12 after appending any suffix.',
    whyItMatters:
      'Autoregressive decoding reuses earlier computations. Leakage can inflate training accuracy and make incremental inference disagree with full-sequence replay.',
    mathFormulas: [
      {
        label: 'Token-major layout',
        latex: String.raw`Q_{h,i,r}=(XW_Q)_{i,hd+r}`,
        explanation: 'Moving between heads changes the feature offset within a token.',
      },
      {
        label: 'Causal score',
        latex: String.raw`s_{hij}=\begin{cases}q_{hi}^{\top}k_{hj}/\sqrt d & j\le i\\-\infty & j>i\end{cases}`,
        explanation: 'A query can attend to itself and all earlier keys.',
      },
      {
        label: 'Head context',
        latex: String.raw`c_{hi}=\sum_j\frac{\exp(s_{hij}-m)}{\sum_k\exp(s_{hik}-m)}v_{hj},\quad m=\max_j s_{hij}`,
        explanation: 'Subtract the maximum separately for each query and head.',
      },
    ],
    scene3D: {
      type: 'tiled-matmul-3d',
      title: 'Causal score tiles within one head',
      subtitle: 'Compare query rows and key columns along the diagonal.',
      defaultParams: { m: 32, n: 32, k: 16, tileSize: 8, activeTileK: 1 },
      annotations: [
        { label: 'K axis', detail: 'Contract only the features assigned to this head.' },
        { label: 'Diagonal tile', detail: 'Keep the diagonal and mask entries above it individually.' },
        { label: 'Future tile', detail: 'A tile entirely to the right of the causal frontier contributes no mass.' },
      ],
    },
    language: 'python',
    starterCode: `${attention}        chunks = [row[start:start+d] for row in rows for start in range(0, D, d)]
        return [chunks[h*T:(h+1)*T] for h in range(num_heads)]

${scoreRows}                scores[j] = 0.0
${mergeHeads}`,
    referenceSolution: `${attention}        return [[row[h*d:(h+1)*d] for row in rows] for h in range(num_heads)]

${scoreRows}                scores[j] = -math.inf
${mergeHeads}`,
    hints: [
      'Try one head and zero queries. Count how many keys the first row averages.',
      'Label each feature by token and head, then print the chunks assigned to head zero before and after appending.',
      'Slice each projected row at h*d and mask j>i with negative infinity before the row maximum and softmax.',
    ],
    testCases: [
      {
        id: 'ttpd-mha-prefix',
        name: 'Every prefix and suffix length',
        description: 'Check all earlier rows and their attention probabilities for one, two and four heads.',
        verificationCode: `${attentionCheck}
for heads in (1, 2, 4):
    for end in range(2, len(_tokens)+1):
        full, p = causal_multi_head_attention(_tokens[:end], _eye, _eye, _eye, _eye, heads)
        for t in range(1, end):
            short, q = causal_multi_head_attention(_tokens[:t], _eye, _eye, _eye, _eye, heads)
            _close(full[:t], short)
            for h in range(heads):
                for i in range(t):
                    _close(p[h][i][:t], q[h][i])
                    assert all(v == 0 for v in p[h][i][i+1:]), "future key has mass"
`,
      },
      {
        id: 'ttpd-mha-weights',
        name: 'Scaled probabilities and large logits',
        description: 'Compare each row with a softmax over the physically truncated prefix.',
        verificationCode: `${attentionCheck}
xs = _tokens[:3] + [[100, -200, 300, 400]]
out, p = causal_multi_head_attention(xs, _eye, _eye, _eye, _eye, 2)
expected = []
for start in (0, 2):
    rows = []
    for i, x in enumerate(xs):
        s = [(x[start]*y[start] + x[start+1]*y[start+1])/math.sqrt(2) for y in xs[:i+1]]
        mass = [math.exp(z-max(s)) for z in s]
        rows.append([v/sum(mass) for v in mass] + [0.0]*(len(xs)-i-1))
    expected.append(rows)
_close(p, expected)
_close(out, [[sum(expected[j//2][i][k]*xs[k][j] for k in range(i+1))
              for j in range(4)] for i in range(len(xs))])
`,
      },
      {
        id: 'ttpd-mha-order',
        name: 'Distinct projections and head order',
        description: 'Use explicit channel permutations to expose a token-major versus head-major mix-up.',
        verificationCode: `${attentionCheck}
xs = _tokens[:3]
wq = [[0,1,0,0], [0,0,1,0], [0,0,0,1], [1,0,0,0]]
wk = [[2,0,0,0], [0,-1,0,0], [0,0,1,0], [0,0,0,3]]
wv = [[0,0,1,0], [0,0,0,1], [1,0,0,0], [0,1,0,0]]
wo = [[0,0,0,1], [1,0,0,0], [0,1,0,0], [0,0,1,0]]
out, p = causal_multi_head_attention(xs, wq, wk, wv, wo, 2)
want = []
for i, (a,b,c,d) in enumerate(xs):
    merged = []
    for h in (0, 1):
        logits = [(2*d*u-a*v if h == 0 else b*w+3*c*z)/math.sqrt(2)
                  for u,v,w,z in xs[:i+1]]
        masses = [math.exp(s-max(logits)) for s in logits]
        for j in ((2,3) if h == 0 else (0,1)):
            merged.append(sum(m*x[j] for m, x in zip(masses, xs))/sum(masses))
    want.append(merged[1:] + merged[:1])
_close(out, want)
`,
      },
    ],
    extensions: {
      quant: 'Perturb all observations after a cutoff and measure the largest change in earlier forecasts across a backtest.',
      hft: 'Implement an incremental key/value cache and compare replay latency and outputs with full-prefix recomputation.',
      math: 'Prove prefix invariance by induction through stacked attention layers and identify which normalization axes preserve it.',
    },
  },
  {
    id: 'pytorch-beam-search-decoding',
    slug: 'pytorch-beam-search-decoding',
    title: 'Beam Search Decoding with Length Normalization',
    track: 'pytorch',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 35,
    prerequisites: ['math-logsumexp'],
    tagline: 'Keep a less likely opening alive long enough to find a stronger ending.',
    problemStatement:
      'Replace the greedy baseline in beam_search(step_log_probs_fn, start_token, eos_token, beam_width, max_steps, length_penalty=0.0). ' +
      'The callback takes a tuple including the start token and returns a nonempty mapping from integer token IDs to finite conditional log probabilities. Start and EOS are distinct. ' +
      'Expand every live prefix once per round. Carry completed EOS paths unchanged. Rank the combined pool by descending Wu-normalized score, then by ascending full token tuple. Keep at most beam_width paths. ' +
      'Stop when all survivors are finished or max_steps tokens have been generated. Return the top survivor as (token_tuple, raw_log_prob, normalized_score), even if unfinished. ' +
      'Count EOS in generated length and exclude the start token. Assume positive width and nonnegative step limit and penalty.',
    whyItMatters:
      'Local choices can discard the best complete sequence. Length normalization changes how short completions compete with longer alternatives under a fixed search budget.',
    mathFormulas: [
      {
        label: 'Path score',
        latex: String.raw`L_t=\sum_{i=1}^{t}\log p(y_i\mid y_{0:i-1})`,
        explanation: 'Keep raw log probabilities additive along each path.',
      },
      {
        label: 'Wu length penalty',
        latex: String.raw`S_t=\frac{L_t}{((5+t)/6)^\alpha}`,
        explanation: 'Divide once when ranking. For negative scores and positive alpha, longer paths receive a relative lift.',
      },
    ],
    scene3D: {
      type: 'warp-reduction-3d',
      title: 'Reduce a candidate pool to the best paths',
      subtitle: 'Track scores and token tuples together through each comparison.',
      defaultParams: { warpSize: 32, activeStep: 0, warpsPerBlock: 2 },
      annotations: [
        { label: 'Candidate lane', detail: 'Each extension inherits its parent’s raw score.' },
        { label: 'EOS lane', detail: 'A finished hypothesis competes once without adding tokens.' },
        { label: 'Top-k merge', detail: 'Merge sorted survivors using score first and token order second.' },
      ],
    },
    language: 'python',
    starterCode: `def beam_search(step_log_probs_fn, start_token, eos_token, beam_width, max_steps, length_penalty=0.0):
    """Greedy baseline. Generalize the frontier to beam_width paths."""
    path, raw = (start_token,), 0.0
    for _ in range(max_steps):
        choices = step_log_probs_fn(path)
        token = min(choices, key=lambda t: (-choices[t], t))
        path += (token,)
        raw += choices[token]
        if token == eos_token:
            break
    return path, raw, raw / (((5.0 + len(path) - 1) / 6.0) ** length_penalty)
`,
    referenceSolution: `def beam_search(step_log_probs_fn, start_token, eos_token, beam_width, max_steps, length_penalty=0.0):
    def score(path, raw):
        generated = len(path) - 1
        return raw / (((5.0 + generated) / 6.0) ** length_penalty)

    beam = [((start_token,), 0.0)]
    for _ in range(max_steps):
        pool = []
        for path, raw in beam:
            if path[-1] == eos_token:
                pool.append((path, raw))
            else:
                for token, log_p in step_log_probs_fn(path).items():
                    pool.append((path + (token,), raw + log_p))
        pool.sort(key=lambda item: (-score(*item), item[0]))
        beam = pool[:beam_width]
        if all(path[-1] == eos_token for path, _ in beam):
            break
    path, raw = beam[0]
    return path, raw, score(path, raw)
`,
    hints: [
      'Write down the joint probability of each two-token route before choosing the first token.',
      'Store a tuple and raw log sum per path. Carry each finished path into the same candidate pool exactly once.',
      'Sort by (-normalized_score, path) before truncating each round. Compute length as len(path)-1 and stop only when all survivors finish or time runs out.',
    ],
    testCases: [
      {
        id: 'ttpd-beam-trap',
        name: 'Trap prefix beats greedy',
        description: 'A weaker first token leads to a more probable complete path.',
        verificationCode: `import math
graph = {(0,): {1: .6, 2: .4}, (0,1): {9: .51, 3: .49}, (0,2): {9: .99, 4: .01}}
def step(path):
    assert path[-1] != 9, "expanded EOS"
    return {k: math.log(v) for k, v in graph[path].items()}
greedy = beam_search(step, 0, 9, 1, 5)
wide = beam_search(step, 0, 9, 2, 5)
assert greedy[0] == (0,1,9) and abs(greedy[1] - math.log(.306)) < 1e-12
assert wide[0] == (0,2,9) and wide[1] > greedy[1], "lost the promising second prefix"
assert abs(wide[1] - math.log(.396)) < 1e-12 and wide[1] == wide[2]
`,
      },
      {
        id: 'ttpd-beam-length',
        name: 'Frozen EOS and a length reversal',
        description: 'A short winner loses only when normalization is enabled. Check every expansion.',
        verificationCode: `import math
def step(path):
    assert path[-1] != 9, "expanded a finished sequence"
    seen.append(path)
    if len(path) == 1:
        return {9: math.log(.52), 3: math.log(.48)}
    return {4: 0.0} if len(path) == 2 else {9: 0.0}
for alpha, expected in [(0.0, (0,9)), (1.0, (0,3,4,9))]:
    seen = []
    path, raw, score = beam_search(step, 0, 9, 2, 8, alpha)
    assert path == expected, f"wrong winner at penalty {alpha}"
    assert seen == [(0,), (0,3), (0,3,4)], "stop only when all paths finish"
    want = math.log(.52 if alpha == 0 else .48)
    assert abs(raw - want) < 1e-12
    assert abs(score - (want if alpha == 0 else want*6/8)) < 1e-12

# At depth two both children have probability .33 versus .34 for EOS.
# Normalizing before pruning frees the second slot for the winning child.
def branch(path):
    seen.append(path)
    if path == (0,):
        return {9: math.log(.34), 1: math.log(.66)}
    if path == (0,1):
        return {3: math.log(.5), 2: math.log(.5)}
    if path == (0,1,2):
        return {9: math.log(.6), 4: math.log(.4)}
    assert path == (0,1,3), "expanded a finished or pruned path"
    return {9: 0.0}
for alpha in (0.0, 1.0):
    seen = []
    result = beam_search(branch, 0, 9, 2, 3, alpha)
    assert result[0] == ((0,9) if alpha == 0 else (0,1,3,9))
    expected_calls = [(0,), (0,1), (0,1,2)] + ([(0,1,3)] if alpha else [])
    assert sorted(seen) == expected_calls, "rank live and finished paths together each round"
`,
      },
      {
        id: 'ttpd-beam-tie',
        name: 'Global pruning, ties and a hard horizon',
        description: 'Resolve ties across parents by the whole tuple and keep unfinished paths at the limit.',
        verificationCode: `import math
seen = []
def step(path):
    seen.append(path)
    if len(path) == 1:
        return {8: math.log(.25), 5: math.log(.5), 2: math.log(.25)}
    assert path in ((0,5), (0,2)), "beam width or tie order violated"
    return {7: 0.0} if path[-1] == 2 else {4: math.log(.5), 1: math.log(.5)}
assert beam_search(step, 0, 9, 2, 0, 2.0) == ((0,), 0.0, 0.0) and not seen
path, raw, score = beam_search(step, 0, 9, 2, 2, 2.0)
assert path == (0,2,7), "use full path for equal scores"
assert sorted(seen) == [(0,), (0,2), (0,5)]
assert abs(raw - math.log(.25)) < 1e-12 and abs(score - raw*(6/7)**2) < 1e-12
`,
      },
    ],
    extensions: {
      quant: 'Decode a short regime sequence by exhaustive search and compare it with several beam widths to measure pruning error.',
      hft: 'Set a latency budget for decoding an event stream and profile bounded heaps versus sorting every candidate.',
      math: 'Derive an upper bound on the final normalized score of a live path given its raw score and the remaining horizon.',
    },
  },
];
