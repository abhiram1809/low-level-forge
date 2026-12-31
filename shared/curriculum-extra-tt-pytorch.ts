import type { ProblemDefinition } from './types.ts';

// Each test also runs on its own. Keep the numerical oracles separate from learner code.
const compare = `
def _check_tree(actual, expected, path="output"):
    if isinstance(expected, list):
        assert len(actual) == len(expected), f"{path}: expected {len(expected)} entries, got {len(actual)}"
        for i, (a, b) in enumerate(zip(actual, expected)):
            _check_tree(a, b, f"{path}[{i}]")
    else:
        assert abs(actual - expected) < 1e-9, f"{path}: got {actual}, expected {expected}"
`;

const windowTest = `${compare}
def _check_window(s, p, d):
    x = [[[100*c + 10*r + t - 7 for t in range(7)] for r in range(5)] for c in range(2)]
    w = [[[[1 + o - c + 3*u - 2*v for v in range(3)] for u in range(2)]
          for c in range(2)] for o in range(3)]
    bias = [0.5, -4, 7]
    # Slide over a physically padded image, keeping channel and tap loops separate.
    padded = [[[0]*(7+2*p) for _ in range(5+2*p)] for _ in x]
    for c in range(2):
        for r in range(5):
            padded[c][p+r][p:p+7] = x[c][r]
    expected = []
    for o in range(3):
        plane = []
        for r in range(0, 5+2*p-d, s):
            row = []
            for t in range(0, 7+2*p-2*d, s):
                row.append(bias[o] + sum(w[o][c][u][v] * padded[c][r+d*u][t+d*v]
                                         for u in range(2) for v in range(3) for c in range(2)))
            plane.append(row)
        expected.append(plane)
    _check_tree(conv2d_im2col(x, w, bias, s, p, d), expected)
`;

export const EXTRA_TT_PYTORCH_PROBLEMS: ProblemDefinition[] = [
  {
    id: 'pytorch-conv2d-im2col',
    slug: 'pytorch-conv2d-im2col',
    title: 'Multi-Channel Conv2d via im2col & GEMM Lowering',
    track: 'pytorch',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 35,
    prerequisites: ['pytorch-strides-views', 'pytorch-broadcast-einsum'],
    tagline: 'Turn overlapping image patches into columns that every output filter can reuse.',
    problemStatement:
      'Use nested Python lists. For x shaped (C_in,H,W), implement im2col_2d(x,kH,kW,stride,padding,dilation). ' +
      'Return a matrix with C_in*kH*kW rows ordered by (channel,kernel row,kernel column) and H_out*W_out columns ordered by (output row,output column), last index fastest. ' +
      'Use scalar stride and dilation on both axes and zero padding on all four sides. Assume positive sizes and at least one valid window. ' +
      'In conv2d_im2col(x,weight,bias,stride=1,padding=0,dilation=1), flatten each (C_in,kH,kW) filter of weight (C_out,C_in,kH,kW) without flipping it. ' +
      'Multiply the resulting matrix by im2col, add bias[o] once per position (None means zero), and return (C_out,H_out,W_out).',
    whyItMatters:
      'Lowering exposes convolution as a dense matrix product. Counting the repeated pixels in this matrix explains the workspace cost that implicit GEMM kernels try to avoid.',
    mathFormulas: [
      {
        label: 'Window count on one axis',
        latex: String.raw`N_{out}=1+\left\lfloor\frac{N+2p-1-d(k-1)}{s}\right\rfloor`,
        explanation: 'The last kernel tap sits d(k−1) samples beyond the first. Count all legal origins including zero.',
      },
      {
        label: 'Patch address',
        latex: String.raw`A_{(ck_H+u)k_W+v,\,iW_{out}+j}=\tilde x_{c,\,is+ud-p,\,js+vd-p}`,
        explanation: 'The extended input returns zero outside the image. Stride moves the origin and dilation moves the taps.',
      },
    ],
    scene3D: {
      type: 'tensor-strides-3d',
      title: 'One column per receptive field',
      subtitle: 'Trace the same pixel into successive overlapping columns.',
      defaultParams: { rows: 4, cols: 4, transposed: 0, offset: 0 },
      annotations: [
        { label: 'Row', detail: 'A fixed channel and tap across all patches.' },
        { label: 'Column', detail: 'The full input for one output position.' },
        { label: 'Filter', detail: 'One row of weights contracts with every column.' },
      ],
    },
    language: 'python',
    starterCode: `def im2col_2d(x, kH, kW, stride, padding, dilation):
    """Return [C_in*kH*kW][H_out*W_out]."""
    raise NotImplementedError("Gather patches")


def conv2d_im2col(x, weight, bias, stride=1, padding=0, dilation=1):
    """Return the channel-first cross-correlation."""
    raise NotImplementedError("Multiply filters by columns")
`,
    referenceSolution: `def _extent(n, k, s, p, d):
    return (n + 2*p - 1 - d*(k-1)) // s + 1


def im2col_2d(x, kH, kW, stride, padding, dilation):
    h, w = len(x[0]), len(x[0][0])
    oh = _extent(h, kH, stride, padding, dilation)
    ow = _extent(w, kW, stride, padding, dilation)
    rows = []
    for plane in x:
        for u in range(kH):
            for v in range(kW):
                row = []
                for i in range(oh):
                    r = i*stride + u*dilation - padding
                    for j in range(ow):
                        t = j*stride + v*dilation - padding
                        row.append(plane[r][t] if 0 <= r < h and 0 <= t < w else 0)
                rows.append(row)
    return rows


def conv2d_im2col(x, weight, bias, stride=1, padding=0, dilation=1):
    kh, kw = len(weight[0][0]), len(weight[0][0][0])
    ow = _extent(len(x[0][0]), kw, stride, padding, dilation)
    cols = im2col_2d(x, kh, kw, stride, padding, dilation)
    result = []
    for o, kernel in enumerate(weight):
        flat = [a for plane in kernel for row in plane for a in row]
        b = 0 if bias is None else bias[o]
        values = [b + sum(a*z for a, z in zip(flat, patch)) for patch in zip(*cols)]
        result.append([values[j:j+ow] for j in range(0, len(values), ow)])
    return result
`,
    hints: [
      'Write the coordinates of the first and last tap before counting windows.',
      'Check both lower bounds explicitly. Negative Python indices wrap around.',
      'For a 1×1 filter, each column should contain exactly one pixel from every channel.',
    ],
    testCases: [
      {
        id: 'tt-conv-layout',
        name: 'Patch order and filter orientation',
        description: 'Inspect a tiny two-channel lowering and apply an asymmetric filter without bias.',
        verificationCode: `
x = [[[1,2,3],[4,5,6]], [[7,8,9],[10,11,12]]]
assert im2col_2d(x,1,2,1,0,1) == [[1,2,4,5],[2,3,5,6],[7,8,10,11],[8,9,11,12]]
assert conv2d_im2col(x, [[[[1,0]],[[0,2]]]], None) == [[[17,20],[26,29]]]
`,
      },
      {
        id: 'tt-conv-stride',
        name: 'Three filters over rectangular patches',
        description: 'Compare unit stride and padded subsampling with direct sliding windows.',
        verificationCode: `${windowTest}
_check_window(1, 0, 1)
_check_window(2, 1, 1)
`,
      },
      {
        id: 'tt-conv-dilation',
        name: 'Dilated taps and truncated edges',
        description: 'Check zero fill directly, then vary the step independently of tap spacing.',
        verificationCode: `${windowTest}
assert im2col_2d([[[1,2,3]]],1,2,1,1,2) == [[0,0,0,0,1,2,0,0,0],[0,0,0,2,3,0,0,0,0]]
_check_window(1, 0, 2)
_check_window(3, 2, 2)
`,
      },
    ],
    extensions: {
      math: 'Derive the adjoint col2im and count how many gradients meet at each input pixel.',
      hft: 'Bound temporary storage by lowering a fixed tile of output positions at a time.',
    },
  },
  {
    id: 'pytorch-causal-gqa',
    slug: 'pytorch-causal-gqa',
    title: 'Causal Grouped-Query Attention with KV Head Sharing',
    track: 'pytorch',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 40,
    prerequisites: ['pytorch-broadcast-einsum', 'math-logsumexp'],
    tagline: 'Share a key and value history across neighboring query heads while keeping each attention distribution independent.',
    problemStatement:
      'Implement causal_gqa(q,k,v) on nested Python lists of shapes (H_q,T,d_k), (H_kv,T,d_k), (H_kv,T,d_v). ' +
      'Return (H_q,T,d_v). Assume positive dimensions and raise ValueError if H_q is not divisible by H_kv. ' +
      'Map each contiguous block of H_q // H_kv query heads to one KV head without copying its history. ' +
      'At time i, scale dot products by 1/sqrt(d_k), include only keys j <= i, subtract the visible maximum before exponentiation, and average values with the resulting softmax weights. ' +
      'Support one KV head (MQA) and one KV head per query head (MHA).',
    whyItMatters:
      'Sharing the cache reduces the number of key and value vectors stored per token. The query heads can still focus on different parts of that history.',
    mathFormulas: [
      {
        label: 'Contiguous head groups',
        latex: String.raw`g(h)=\left\lfloor h/(H_q/H_{kv})\right\rfloor`,
        explanation: 'With six query heads and two KV heads, the owners are 0,0,0,1,1,1.',
      },
      {
        label: 'Visible prefix',
        latex: String.raw`s_j=\frac{q_{hi}\cdot k_{g(h)j}}{\sqrt{d_k}},\quad y_{hi}=\frac{\sum_{j=0}^{i}e^{s_j-m}v_{g(h)j}}{\sum_{j=0}^{i}e^{s_j-m}},\quad m=\max_{j\le i}s_j`,
        explanation: 'The largest eligible term contributes one, so the denominator stays positive for finite scores.',
      },
    ],
    scene3D: {
      type: 'tensor-strides-3d',
      title: 'Shared history, independent query rows',
      subtitle: 'Follow adjacent heads into the same cache and stop at the current token.',
      defaultParams: { rows: 6, cols: 4, transposed: 0, offset: 0 },
      annotations: [
        { label: 'Group boundary', detail: 'Only crossing a group boundary advances the KV head.' },
        { label: 'Time', detail: 'Each successive row admits one more key.' },
        { label: 'Output', detail: 'The value width determines the number of output features.' },
      ],
    },
    language: 'python',
    starterCode: `import math


def causal_gqa(q, k, v):
    """Return [query head][time][value coordinate]."""
    raise NotImplementedError("Map heads and normalize each causal row")
`,
    referenceSolution: `import math


def causal_gqa(q, k, v):
    if len(q) % len(k):
        raise ValueError("Uneven query groups")
    group = len(q) // len(k)
    scale = 1 / math.sqrt(len(q[0][0]))
    out = []
    for h, queries in enumerate(q):
        keys, values = k[h // group], v[h // group]
        head = []
        for i, query in enumerate(queries):
            scores = [scale * sum(a*b for a, b in zip(query, keys[j])) for j in range(i+1)]
            peak = max(scores)
            weights = [math.exp(s-peak) for s in scores]
            total = sum(weights)
            head.append([sum(w*values[j][t] for j, w in enumerate(weights)) / total
                         for t in range(len(values[0]))])
        out.append(head)
    return out
`,
    hints: [
      'Trace zero-based head 1 when six queries share two KV heads. Compare h % 2 with h // 3.',
      'Form exactly i+1 scores so that future keys cannot affect even the maximum.',
      'Normalize one row at a time and reuse its weights across all value coordinates.',
    ],
    testCases: [
      {
        id: 'tt-gqa-groups',
        name: 'Contiguous sharing and independent preferences',
        description: 'Six heads choose different mixtures of two histories. Reject an uneven split.',
        verificationCode: `${compare}
import math
q = [[[0],[a]] for a in (0,1,-1,0,-1,1)]
k = [[[0],[math.log(3)]], [[math.log(3)],[0]]]
v = [[[0],[8]], [[10],[30]]]
_check_tree(causal_gqa(q,k,v), [[[0],[4]],[[0],[6]],[[0],[2]],[[10],[20]],[[10],[25]],[[10],[15]]])
try:
    causal_gqa(q[:-1],k,v)
except ValueError:
    pass
else:
    raise AssertionError("Uneven groups must raise ValueError")
`,
      },
      {
        id: 'tt-gqa-mha',
        name: 'MHA scaling and causality',
        description: 'Use four key features, two value features and a future outlier that must leave the prefix unchanged.',
        verificationCode: `${compare}
import math
q = [[[1,1,1,1]]*3, [[0,0,0,0]]*3]
k = [[[0]*4,[0,0,2*math.log(2),0],[1e5]*4], [[3]*4]*3]
v = [[[3,6],[9,0],[20,-5]], [[2,8],[6,4],[1,0]]]
_check_tree(causal_gqa(q,k,v), [[[3,6],[7,2],[20,-5]], [[2,8],[4,6],[3,4]]])
`,
      },
      {
        id: 'tt-gqa-mqa',
        name: 'MQA at large positive and negative offsets',
        description: 'Opposite queries share a single history. The third query must recover prefix means.',
        verificationCode: `${compare}
import math
q = [[[a]]*3 for a in (1,-1,0)]
k = [[[1000],[1001],[1000]]]
v = [[[1],[5],[10]]]
e = math.e
expected = [[[1],[(1+5*z)/(1+z)],[(11+5*z)/(2+z)]] for z in (e,1/e,1)]
_check_tree(causal_gqa(q,k,v), expected)
`,
      },
    ],
    extensions: {
      math: 'Count cached scalars for T tokens with unequal key and value widths, then compare GQA with MHA.',
      quant: 'Add a lookback limit and verify that changing future returns leaves each earlier prediction unchanged.',
    },
  },
  {
    id: 'pytorch-topk-moe-router',
    slug: 'pytorch-topk-moe-router',
    title: 'Top-K Sparse Mixture-of-Experts Router & Load-Balancing Loss',
    track: 'pytorch',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 40,
    prerequisites: ['pytorch-causal-gqa', 'math-logsumexp'],
    tagline: 'Dispatch only the winning experts and measure the imbalance that the discarded probabilities still reveal.',
    problemStatement:
      'Implement moe_route_and_dispatch(tokens,router_weights,experts,k=2). Use nested lists of T tokens of width D and a D×E router. ' +
      'Each of E callables maps a token to a vector of the same shared output width. Assume positive dimensions. Raise ValueError unless 1 <= k <= E. ' +
      'Compute stable softmax probabilities over all token @ router_weights logits per token. Select k distinct experts by descending logit, breaking ties by smaller index. ' +
      'Call each winner once in rank order per token and mix its output using its probability divided by the selected probability mass. ' +
      'Return (outputs, aux_loss) in token order. For the Switch-style loss, use each expert’s fraction of all T*k assignments and its mean full softmax probability across T tokens.',
    whyItMatters:
      'Two routers can send the same tokens to the same experts yet have very different confidence. Tracking hard workload and soft probability separately makes that distinction visible.',
    mathFormulas: [
      {
        label: 'Sparse mixture',
        latex: String.raw`p_t=\mathrm{softmax}(x_tW),\quad y_t=\frac{\sum_{e\in S_t}p_{te}F_e(x_t)}{\sum_{e\in S_t}p_{te}}`,
        explanation: 'S contains the k winning indices. Renormalization keeps a constant expert output unchanged.',
      },
      {
        label: 'Assignment-normalized auxiliary loss',
        latex: String.raw`f_e=\frac{\sum_t\mathbf{1}[e\in S_t]}{Tk},\quad P_e=\frac{\sum_t p_{te}}{T},\quad L=E\sum_e f_eP_e`,
        explanation: 'Uniform assignment shares give one. If all tokens strongly favor the same single expert at k=1, the loss approaches E.',
      },
    ],
    scene3D: {
      type: 'tensor-strides-3d',
      title: 'Token rows and expert columns',
      subtitle: 'Read across a row to dispatch, then down each column to measure load.',
      defaultParams: { rows: 4, cols: 4, transposed: 0, offset: 0 },
      annotations: [
        { label: 'Row', detail: 'The selected gates sum to one for each token.' },
        { label: 'Column count', detail: 'Every selected slot contributes one assignment.' },
        { label: 'Column mean', detail: 'Even a losing expert contributes to the soft statistics.' },
      ],
    },
    language: 'python',
    starterCode: `import math


def moe_route_and_dispatch(tokens, router_weights, experts, k=2):
    """Return (list of mixed output vectors, scalar auxiliary loss)."""
    raise NotImplementedError("Route tokens and tally hard and soft loads")
`,
    referenceSolution: `import math


def moe_route_and_dispatch(tokens, router_weights, experts, k=2):
    E, T = len(experts), len(tokens)
    if not 1 <= k <= E:
        raise ValueError("Invalid expert count")
    counts = [0]*E
    mass = [0.0]*E
    outputs = []
    for token in tokens:
        logits = [sum(a*b for a,b in zip(token, col)) for col in zip(*router_weights)]
        peak = max(logits)
        scores = [math.exp(z-peak) for z in logits]
        total = sum(scores)
        probs = [s/total for s in scores]
        for e, p in enumerate(probs):
            mass[e] += p
        chosen = sorted(range(E), key=lambda e: (-logits[e], e))[:k]
        norm = sum(probs[e] for e in chosen)
        parts = []
        for e in chosen:
            counts[e] += 1
            parts.append([a * (probs[e]/norm) for a in experts[e](token)])
        outputs.append([sum(column) for column in zip(*parts)])
    loss = E * sum((n/(T*k)) * (p/T) for n,p in zip(counts, mass))
    return outputs, loss
`,
    hints: [
      'Rank logits directly. Tiny distinct probabilities may round to the same zero.',
      'Keep all E probabilities for the loss before renormalizing the winning subset.',
      'Verify that both the assignment shares and the mean probabilities sum to one.',
    ],
    testCases: [
      {
        id: 'tt-moe-dispatch',
        name: 'Sparse calls and omitted mass',
        description: 'The selected experts share a 2:1 gate while the third still affects the auxiliary loss.',
        verificationCode: `${compare}
import math
calls = []
def _expert(e):
    def run(x):
        calls.append((x[0], e))
        return [3*e, x[0]+e, 1]
    return run
a = math.log(2)
out, loss = moe_route_and_dispatch([[1,0],[0,1]], [[2*a,a,0],[0,2*a,a]], [_expert(i) for i in range(3)])
assert calls == [(1,0),(1,1),(0,1),(0,2)], calls
_check_tree(out, [[1,4/3,1],[4,4/3,1]])
# f=(1,2,1)/4 and P=(5,6,3)/14
_check_tree(loss, 15/14)
`,
      },
      {
        id: 'tt-moe-uniform',
        name: 'Balanced traffic and deterministic ties',
        description: 'Cycle the two winning slots, then tie all logits and check which experts run.',
        verificationCode: `${compare}
experts = [lambda x, i=i: [i] for i in range(3)]
tokens = [[1,0,0],[0,1,0],[0,0,1]]
out, loss = moe_route_and_dispatch(tokens, [[1,1,0],[0,1,1],[1,0,1]], experts, 2)
_check_tree(out, [[0.5],[1.5],[1]])
_check_tree(loss, 1)
out, loss = moe_route_and_dispatch([[1]], [[0,0,0]], experts)
_check_tree(out, [[0.5]])
_check_tree(loss, 1)
`,
      },
      {
        id: 'tt-moe-collapse',
        name: 'Top-one collapse and the dense limit',
        description: 'Exercise extreme logits, invalid k and all-expert dispatch.',
        verificationCode: `${compare}
experts = [lambda x, i=i: [i+x[0]] for i in range(3)]
out, loss = moe_route_and_dispatch([[1],[2]], [[-1000,1000,0]], experts, 1)
_check_tree(out, [[2],[3]])
assert loss > 1
_check_tree(loss, 3)
out, loss = moe_route_and_dispatch([[2]], [[0,0,0]], experts, 3)
_check_tree(out, [[3]])
_check_tree(loss, 1)
for bad in (0,4):
    try:
        moe_route_and_dispatch([[1]], [[1,2,3]], experts, bad)
    except ValueError:
        continue
    raise AssertionError("Invalid k accepted")
`,
      },
    ],
    extensions: {
      math: 'Find the loss when the same k experts always win and their total probability approaches one.',
      hft: 'Add a capacity cap per expert and report the worst queue length before and after rerouting overflow.',
    },
  },
  {
    id: 'pytorch-multi-head-latent-attention',
    slug: 'pytorch-multi-head-latent-attention',
    title: 'DeepSeek-Style Multi-Head Latent Attention & Weight Absorption',
    track: 'pytorch',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 45,
    prerequisites: ['pytorch-causal-gqa', 'pytorch-kv-cache-ring'],
    tagline: 'Keep one latent per token and move the key and value projections out of the history scan.',
    problemStatement:
      'Model the content path of MLA with nested Python lists, omitting positional features, biases and the final output projection. ' +
      'Implement mla_compress_kv(x,w_dkv) as (T,D) @ (D,d_c) -> (T,d_c). For both mla_forward_decompressed and mla_forward_absorbed take (q,c_kv,w_uk,w_uv), ' +
      'where q has shape (H,T,d_h), c_kv is the shared latent cache and both up-projections have shape (H,d_c,d_h). Assume positive dimensions. ' +
      'Return (output, compression_ratio) from each, with output shaped (H,T,d_h) and ratio equal to full KV scalars divided by cached latent scalars. ' +
      'First reconstruct per-head keys and values and run causal attention including the current token. Then absorb each key matrix into its query, attend directly over latents and project the pooled latent through the value matrix. ' +
      'Use stable softmax and divide both score paths by sqrt(d_h). Avoid building any per-token keys or values in the absorbed path. Match within absolute error < 1e-9.',
    whyItMatters:
      'During decoding, a query scans many past tokens. Associativity lets that scan read a compact shared history. The rank of the projections and the work per query determine whether this trade pays off.',
    mathFormulas: [
      {
        label: 'Move the key projection',
        latex: String.raw`q_i(C_{\le i}U_K)^\top=(q_iU_K^\top)C_{\le i}^\top`,
        explanation: 'For each head, the transformed query has width d_c. Reassociation leaves the original score scale intact.',
      },
      {
        label: 'Delay the value projection',
        latex: String.raw`a_i=\mathrm{softmax}(s_i/\sqrt{d_h}),\quad a_i(C_{\le i}U_V)=(a_iC_{\le i})U_V`,
        explanation: 'Once attention weights are fixed, mixing values is linear. Project only the weighted latent.',
      },
      {
        label: 'Cache reduction factor',
        latex: String.raw`R=\frac{2THd_h}{Td_c}=\frac{2Hd_h}{d_c}`,
        explanation: 'Count both keys and values at equal precision. Model weights and temporary activations are outside this ratio.',
      },
    ],
    scene3D: {
      type: 'tensor-strides-3d',
      title: 'One shared latent table',
      subtitle: 'Every head scans the same prefix with its own transformed query.',
      defaultParams: { rows: 4, cols: 3, transposed: 0, offset: 0 },
      annotations: [
        { label: 'Token row', detail: 'A single down-projection supplies both content paths.' },
        { label: 'Latent column', detail: 'The absorbed dot product contracts over this axis.' },
        { label: 'Readout', detail: 'A head-specific matrix expands the pooled vector.' },
      ],
    },
    language: 'python',
    starterCode: `import math


def mla_compress_kv(x, w_dkv):
    """Return shared latents [T][d_c]."""
    raise NotImplementedError("Down-project each token")


def mla_forward_decompressed(q, c_kv, w_uk, w_uv):
    """Return (head outputs, compression ratio) using explicit K and V."""
    raise NotImplementedError("Build a baseline")


def mla_forward_absorbed(q, c_kv, w_uk, w_uv):
    """Return the same pair using only the latent history."""
    raise NotImplementedError("Move both projections")
`,
    referenceSolution: `import math


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _project(row, matrix):
    return [_dot(row, col) for col in zip(*matrix)]


def mla_compress_kv(x, w_dkv):
    return [_project(row, w_dkv) for row in x]


def _pool(query, keys, values, i, width):
    scores = [_dot(query, keys[j]) / math.sqrt(width) for j in range(i+1)]
    peak = max(scores)
    weights = [math.exp(s-peak) for s in scores]
    total = sum(weights)
    return [sum(w*values[j][f] for j, w in enumerate(weights)) / total
            for f in range(len(values[0]))]


def mla_forward_decompressed(q, c_kv, w_uk, w_uv):
    width = len(q[0][0])
    out = []
    for queries, uk, uv in zip(q, w_uk, w_uv):
        keys = [_project(c, uk) for c in c_kv]
        values = [_project(c, uv) for c in c_kv]
        out.append([_pool(row, keys, values, i, width) for i, row in enumerate(queries)])
    return out, 2 * len(q) * width / len(c_kv[0])


def mla_forward_absorbed(q, c_kv, w_uk, w_uv):
    width = len(q[0][0])
    out = []
    for queries, uk, uv in zip(q, w_uk, w_uv):
        head = []
        for i, row in enumerate(queries):
            latent_query = [_dot(row, basis) for basis in uk]
            context = _pool(latent_query, c_kv, c_kv, i, width)
            head.append(_project(context, uv))
        out.append(head)
    return out, 2 * len(q) * width / len(c_kv[0])
`,
    hints: [
      'Write each vector as a row. The down-projection has no head axis.',
      'Dot the query with each row of the key up-projection to obtain d_c numbers.',
      'First compare raw scores, then normalized weights, then outputs. Keep sqrt(d_h) in both paths.',
    ],
    testCases: [
      {
        id: 'tt-mla-compress',
        name: 'Rectangular compression and one-token readout',
        description: 'Check the latent coordinates, per-head value maps and a fractional cache factor.',
        verificationCode: `${compare}
c = mla_compress_kv([[1,2,-1,0],[0,1,0,2]], [[1,2,3],[2,0,1],[1,-1,0],[0,1,1]])
_check_tree(c, [[4,3,5],[2,2,3]])
q = [[[1,2]], [[3,-2]]]
uv = [[[1,0],[0,1],[1,1]], [[0,1],[1,0],[-1,1]]]
for fn in (mla_forward_decompressed, mla_forward_absorbed):
    y, ratio = fn(q, c[:1], uv[::-1], uv)
    _check_tree(y, [[[9,8]], [[-2,9]]])
    _check_tree(ratio, 8/3)
`,
      },
      {
        id: 'tt-mla-scale',
        name: 'Known odds in a rank-one cache',
        description: 'Causal prefixes with a large common offset distinguish head scaling from latent scaling.',
        verificationCode: `${compare}
import math
q = [[[2*math.log(3),0,0,0]]*3]
c = [[1000],[1001],[2000]]
uk, uv = [[[1,0,0,0]]], [[[1,-1,2,0]]]
for fn in (mla_forward_decompressed, mla_forward_absorbed):
    y, ratio = fn(q,c,uk,uv)
    _check_tree(y, [[[z,-z,2*z,0] for z in (1000,1000.75,2000)]])
    _check_tree(ratio, 8)
`,
      },
      {
        id: 'tt-mla-equivalence',
        name: 'Independent attention oracle and absorbed parity',
        description: 'Check every coordinate on three asymmetric heads, including the first and last causal rows.',
        verificationCode: `${compare}
import random, math
_rng = random.Random(73)
def _matrix(m,n):
    return [[_rng.uniform(-1,1) for _ in range(n)] for _ in range(m)]
x, down = _matrix(5,4), _matrix(4,2)
c = mla_compress_kv(x, down)
_check_tree(c, [[sum(r[i]*down[i][j] for i in range(4)) for j in range(2)] for r in x])
q = [_matrix(5,3) for _ in range(3)]
uk, uv = ([_matrix(2,3) for _ in range(3)] for _ in range(2))
base, r1 = mla_forward_decompressed(q,c,uk,uv)
fast, r2 = mla_forward_absorbed(q,c,uk,uv)
expected = []
for h in range(3):
    head = []
    for i, row in enumerate(q[h]):
        weights = [math.exp(sum(row[a]*uk[h][b][a]*z[b] for a in range(3) for b in range(2))
                            / math.sqrt(3)) for z in c[:i+1]]
        head.append([sum(w*c[j][b]*uv[h][b][a] for j,w in enumerate(weights) for b in range(2))
                     / sum(weights) for a in range(3)])
    expected.append(head)
_check_tree(base, expected)
_check_tree(fast, expected)
_check_tree(fast, base)
_check_tree([r1,r2], [9,9])
`,
      },
    ],
    extensions: {
      math: 'Add an uncompressed positional vector of width r per token and recompute the cache factor.',
      hft: 'Estimate the bytes read by a single decoding step as the history grows.',
    },
  },
  {
    id: 'pytorch-tensor-parallel-mlp',
    slug: 'pytorch-tensor-parallel-mlp',
    title: 'Megatron-LM Column/Row Tensor-Parallel MLP & Ring All-Reduce',
    track: 'pytorch',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 45,
    prerequisites: ['pytorch-activation-checkpoint', 'pytorch-broadcast-einsum'],
    tagline: 'Keep hidden activations local and move only partial outputs around a simulated rank ring.',
    problemStatement:
      'In pure Python implement ring_all_reduce(shards) for P equal-length flat lists. Return P independent copies of their elementwise sum without mutating inputs. ' +
      'Split each list into P contiguous chunks, allowing uneven or empty chunks. Simulate P−1 synchronous reduce-scatter rounds followed by P−1 all-gather rounds, sending to the next rank modulo P. ' +
      'Then implement tp_mlp_forward(x,w1_col_shards,b1_shards,w2_row_shards,b2). Each rank sees x (T,D) and owns W1 columns (D,F_r), bias (F_r) and matching W2 rows (F_r,O). ' +
      'Apply exact erf GELU locally after the first affine map. Multiply by local W2 without gathering hidden features. Call ring_all_reduce once on the P flattened row-major (T,O) partials, add shared b2 (O) once, and return one (T,O) nested list. ' +
      'Assume positive dimensions and valid partitions. Match a dense MLP within absolute error < 1e-9.',
    whyItMatters:
      'Pairing the two partitions keeps the wider hidden layer off the network. A ring turns the remaining sum into neighbor exchanges and exposes the cost of synchronization.',
    mathFormulas: [
      {
        label: 'Local activation',
        latex: String.raw`G(z)=\frac{z}{2}\left(1+\mathrm{erf}\left(\frac{z}{\sqrt{2}}\right)\right)`,
        explanation: 'An elementwise activation commutes with splitting a matrix into columns.',
      },
      {
        label: 'Output reconstruction',
        latex: String.raw`Y=\sum_{r=0}^{P-1}G(XW_{1,r}+b_{1,r})W_{2,r}+b_2`,
        explanation: 'Each rank contracts a disjoint range of hidden indices into the same output coordinates.',
      },
      {
        label: 'Ring schedule',
        latex: String.raw`c_{send}(r,t)=(r-t)\bmod P,\qquad c_{owner}(r)=(r+1)\bmod P`,
        explanation: 'In reduce-scatter round t, rank r sends chunk r−t. Its last received chunk is fully reduced and starts the gather.',
      },
    ],
    scene3D: {
      type: 'memory-hierarchy-3d',
      title: 'Local activations and circulating partials',
      subtitle: 'Distinguish the hidden tile each rank keeps from the output chunks it sends.',
      defaultParams: { tileSize: 16, padding: 0, banks: 32 },
      annotations: [
        { label: 'Private tile', detail: 'The first layer produces a local slice of hidden coordinates.' },
        { label: 'Send buffer', detail: 'Capture outgoing chunks before applying any incoming messages.' },
        { label: 'Replica', detail: 'Gather completed sums into their original output offsets.' },
      ],
    },
    language: 'python',
    starterCode: `import math


def ring_all_reduce(shards):
    """Return one independent flat sum per rank."""
    raise NotImplementedError("Reduce-scatter, then all-gather")


def tp_mlp_forward(x, w1_col_shards, b1_shards, w2_row_shards, b2):
    """Return one [T][O] output replica."""
    raise NotImplementedError("Compute partials and reduce once")
`,
    referenceSolution: `import math


def ring_all_reduce(shards):
    p, n = len(shards), len(shards[0])
    chunks = [[row[j*n//p:(j+1)*n//p] for j in range(p)] for row in shards]
    for step in range(p-1):
        sends = [chunks[r][(r-step) % p] for r in range(p)]
        for r in range(p):
            j = (r-1-step) % p
            chunks[r][j] = [a+b for a,b in zip(chunks[r][j], sends[r-1])]
    # Rank r now owns the sum for chunk (r+1) % p.
    for step in range(p-1):
        sends = [chunks[r][(r+1-step) % p] for r in range(p)]
        for r in range(p):
            chunks[r][(r-step) % p] = sends[r-1]
    return [[a for chunk in rank for a in chunk] for rank in chunks]


def _gelu(z):
    return 0.5*z*(1 + math.erf(z/math.sqrt(2)))


def tp_mlp_forward(x, w1_col_shards, b1_shards, w2_row_shards, b2):
    partials = []
    for w1, b1, w2 in zip(w1_col_shards, b1_shards, w2_row_shards):
        flat = []
        for token in x:
            hidden = [_gelu(b + sum(a*w for a,w in zip(token, col)))
                      for b,col in zip(b1, zip(*w1))]
            flat.extend(sum(a*w for a,w in zip(hidden,col)) for col in zip(*w2))
        partials.append(flat)
    total = ring_all_reduce(partials)[0]
    return [[total[i*len(b2)+j] + b for j,b in enumerate(b2)] for i in range(len(x))]
`,
    hints: [
      'Chunk boundaries j*n//P cover the vector even when P exceeds n.',
      'During the gather, forward the chunk completed or received on the preceding step. Copy it without adding.',
      'Write one output coordinate as a sum over hidden indices. Split that sum into rank-local ranges before deciding where b2 belongs.',
    ],
    testCases: [
      {
        id: 'tt-tp-ring',
        name: 'Ragged chunks and replica independence',
        description: 'Test a singleton, odd lengths, more ranks than elements and non-aliased outputs.',
        verificationCode: `${compare}
import copy
for p,n in [(1,3),(2,6),(3,7),(5,2),(4,13)]:
    shards = [[(-1)**r * (10*r+i*i+1) for i in range(n)] for r in range(p)]
    before = copy.deepcopy(shards)
    expected = [sum(col) for col in zip(*shards)]
    result = ring_all_reduce(shards)
    _check_tree(result, [expected]*p)
    result[0][0] += 1
    _check_tree(result[1:], [expected]*(p-1))
    assert shards == before, "Input mutated"
`,
      },
      {
        id: 'tt-tp-collective',
        name: 'One reduction after the nonlinearity',
        description: 'Inspect the collective inputs and catch replicated bias or a hidden activation gather.',
        verificationCode: `${compare}
import math, copy
_calls = []
_real_reduce = ring_all_reduce
def _record(shards):
    _calls.append(copy.deepcopy(shards))
    return _real_reduce(shards)
ring_all_reduce = _record
try:
    out = tp_mlp_forward([[1],[-1]], [[[1]],[[-1]]], [[0],[0]], [[[2,1]],[[1,-3]]], [7,-2])
finally:
    ring_all_reduce = _real_reduce
a = (1+math.erf(1/math.sqrt(2)))/2
b = a-1
_check_tree(_calls, [[[2*a,a,2*b,b],[b,-3*b,a,-3*a]]])
_check_tree(out, [[2*a+b+7,a-3*b-2],[2*b+a+7,b-3*a-2]])
`,
      },
      {
        id: 'tt-tp-dense',
        name: 'Dense parity across three partitions',
        description: 'Repartition five hidden features over one, two and three ranks with nonzero biases.',
        verificationCode: `${compare}
import math, random
_gen = random.Random(54)
def _rows(m,n):
    return [[_gen.uniform(-2,2) for _ in range(n)] for _ in range(m)]
x, w1, w2 = _rows(4,3), _rows(3,5), _rows(5,2)
b1, b2 = _rows(1,5)[0], _rows(1,2)[0]
expected = []
for token in x:
    z = [b1[j]+sum(token[i]*w1[i][j] for i in range(3)) for j in range(5)]
    hidden = [u*math.erfc(-u/math.sqrt(2))/2 for u in z]
    expected.append([b2[j]+sum(hidden[i]*w2[i][j] for i in range(5)) for j in range(2)])
for cuts in ([0,5],[0,2,5],[0,1,4,5]):
    spans = list(zip(cuts,cuts[1:]))
    cols = [[row[a:b] for row in w1] for a,b in spans]
    out = tp_mlp_forward(x,cols,[b1[a:b] for a,b in spans],[w2[a:b] for a,b in spans],b2)
    _check_tree(out, expected)
`,
      },
    ],
    extensions: {
      math: 'Derive the mean bytes sent per rank for a length-N vector with b bytes per scalar.',
      hft: 'Use a latency-plus-bandwidth model to compare a ring with a tree on small output vectors.',
    },
  },
];
