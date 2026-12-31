import type { ProblemDefinition } from './types.ts';

export const EXTRA_TT_PAYWALL_QUANT_PROBLEMS: ProblemDefinition[] = [
  {
    id: 'pytorch-token-sampling',
    slug: 'pytorch-token-sampling',
    title: 'Temperature, Top-k & Top-p Nucleus Sampling',
    track: 'pytorch',
    tier: 3,
    difficulty: 'intermediate',
    estimatedMinutes: 30,
    prerequisites: ['math-online-softmax'],
    tagline: 'Shape raw logits into calibrated distributions and draw tokens deterministically.',
    problemStatement:
      'Use pure Python 3 stdlib only (no torch or numpy). Implement two functions for autoregressive decoding:\n' +
      '1. filtered_sampling_probs(logits, temperature=1.0, top_k=None, top_p=None) -> list[float]\n' +
      '   - Raise ValueError if logits is empty, temperature < 0.0, top_k is not None and top_k <= 0, or top_p is not None and not (0.0 < top_p <= 1.0).\n' +
      '   - Greedy limit (temperature == 0.0): return a one-hot list with 1.0 at the argmax (lowest index on ties) and 0.0 elsewhere.\n' +
      '   - Temperature softmax: scale logits by 1 / temperature, subtract max(scaled) to prevent exp overflow, exponentiate, and normalize.\n' +
      '   - Top-k truncation (if top_k is not None and top_k < len(logits)): rank indices by (-logits[i], i), keep the first top_k tokens, zero out the rest, and renormalize.\n' +
      '   - Top-p nucleus cutoff (if top_p is not None and top_p < 1.0): sort surviving candidate indices by (-prob[i], i), accumulate probability mass, and retain the minimal prefix whose cumulative mass >= top_p (always keeping at least the top-1 token).\n' +
      '   - Renormalize the surviving entries so the returned list has length len(logits), zero for masked tokens, and sums to 1.0.\n' +
      '2. sample_token(logits, u, temperature=1.0, top_k=None, top_p=None) -> int\n' +
      '   - Raise ValueError if not (0.0 <= u < 1.0).\n' +
      '   - Run deterministic inverse-CDF sampling against filtered_sampling_probs: walk indices 0..V-1 accumulating cdf += probs[i] and return the first index with u < cdf (falling back to the last index with probs[i] > 0.0 for floating-point edge rounding).',
    whyItMatters:
      'Every LLM inference engine converts final-layer logits into discrete token IDs inside this exact pipeline. Getting overflow safety, tie-breaking, nucleus cutoff inclusivity, and renormalization right prevents NaN crashes, repetitive loops, and subtle eval drift between engines.',
    mathFormulas: [
      {
        label: 'Max-shifted temperature softmax',
        latex: String.raw`p_i(T) = \frac{\exp\!\left(\frac{z_i}{T} - m\right)}{\sum_{j=1}^{V} \exp\!\left(\frac{z_j}{T} - m\right)}, \qquad m = \max_j \frac{z_j}{T}`,
        explanation: 'Subtracting the maximum scaled logit leaves probabilities unchanged while bounding every exponent to (-inf, 0].',
      },
      {
        label: 'Nucleus (top-p) minimal prefix',
        latex: String.raw`S_p = \{\pi_1, \dots, \pi_r\}, \qquad r = \min\!\left\{k \ge 1 : \sum_{j=1}^{k} p_{\pi_j} \ge p\right\}`,
        explanation: 'Sort surviving tokens in descending probability order and keep the first index that crosses or hits p so at least one token always survives.',
      },
      {
        label: 'Inverse-CDF token draw',
        latex: String.raw`\text{token}(u) = \min\!\left\{i \in \{0,\dots,V-1\} : u < \sum_{j=0}^{i} \tilde{p}_j\right\}, \qquad u \in [0, 1)`,
        explanation: 'Strict inequality ensures u = 0.0 skips leading zero-probability masked tokens.',
      },
    ],
    scene3D: {
      type: 'warp-reduction-3d',
      title: 'Logit Shift, Filter & CDF Reduction',
      subtitle: 'Max-shift, mask low-mass tails, renormalize, and scan cumulative probability mass.',
      defaultParams: { warpSize: 32, activeStep: 2, warpsPerBlock: 2 },
      annotations: [
        { label: 'Max Shift', detail: 'Reduce max(z / T) before exponentiating to avoid overflow', color: '#a855f7' },
        { label: 'Top-k / Top-p Mask', detail: 'Zero tail logits and preserve the minimal mass >= p prefix', color: '#f59e0b' },
        { label: 'CDF Scan', detail: 'Prefix-sum renormalized probs to map u in [0, 1) to a token', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import math


def filtered_sampling_probs(logits, temperature=1.0, top_k=None, top_p=None):
    """Return length-V probability list summing to 1.0 after T, top_k, and top_p filtering."""
    raise NotImplementedError("Implement temperature, top-k, and top-p filtering")


def sample_token(logits, u, temperature=1.0, top_k=None, top_p=None):
    """Deterministically sample a token index using inverse CDF at u in [0, 1)."""
    raise NotImplementedError("Implement inverse-CDF sampling")
`,
    referenceSolution: `import math


def filtered_sampling_probs(logits, temperature=1.0, top_k=None, top_p=None):
    n = len(logits)
    if n == 0:
        raise ValueError("logits must be non-empty")
    if temperature < 0.0:
        raise ValueError("temperature must be >= 0.0")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive when provided")
    if top_p is not None and not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0.0, 1.0]")

    if temperature == 0.0:
        best_idx = 0
        best_val = logits[0]
        for i in range(1, n):
            if logits[i] > best_val:
                best_val = logits[i]
                best_idx = i
        out = [0.0] * n
        out[best_idx] = 1.0
        return out

    scaled = [float(z) / temperature for z in logits]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    total = sum(exps)
    probs = [e / total for e in exps]

    keep = list(range(n))
    if top_k is not None and top_k < n:
        ranked_k = sorted(keep, key=lambda i: (-float(logits[i]), i))
        keep = ranked_k[:top_k]
        mask = [0.0] * n
        sub_total = sum(probs[i] for i in keep)
        if sub_total == 0.0:
            # Handle extreme underflow for very small non-zero temperature
            best_k = keep[0]
            mask[best_k] = 1.0
            return mask
        for i in keep:
            mask[i] = probs[i] / sub_total
        probs = mask

    if top_p is not None and top_p < 1.0:
        ranked_p = sorted(keep, key=lambda i: (-probs[i], i))
        nucleus = []
        cum = 0.0
        for idx in ranked_p:
            nucleus.append(idx)
            cum += probs[idx]
            if cum >= top_p:
                break
        mask = [0.0] * n
        sub_total = sum(probs[i] for i in nucleus)
        for i in nucleus:
            mask[i] = probs[i] / sub_total
        probs = mask

    return probs


def sample_token(logits, u, temperature=1.0, top_k=None, top_p=None):
    if not (0.0 <= u < 1.0):
        raise ValueError("u must be in [0.0, 1.0)")
    probs = filtered_sampling_probs(logits, temperature=temperature, top_k=top_k, top_p=top_p)
    cdf = 0.0
    last_nonzero = 0
    for i, p in enumerate(probs):
        if p > 0.0:
            last_nonzero = i
        cdf += p
        if u < cdf:
            return i
    return last_nonzero
`,
    hints: [
      'Check all parameter invariants first, then handle temperature == 0.0 directly before dividing by temperature so you never trigger ZeroDivisionError.',
      'For top_k < len(logits), sort indices with key=lambda i: (-float(logits[i]), i) so exact logit ties deterministically favor the lower token ID even under float underflow.',
      'In top_p filtering, append the token to the nucleus BEFORE checking if cum >= top_p; that guarantees the token that crosses the threshold (and always at least the top-1 token) is retained.',
    ],
    testCases: [
      {
        id: 'ts-greedy-overflow',
        name: 'Greedy limit, overflow safety & temperature scaling',
        description: 'Handles temperature=0 tie-breaking, large logits without overflow, temperature monotonicity, and invalid arguments.',
        verificationCode: `import math

# Greedy tie-break picks lowest index
p_tie = filtered_sampling_probs([2.0, 5.0, 5.0, 1.0], temperature=0.0, top_k=1, top_p=0.5)
assert p_tie == [0.0, 1.0, 0.0, 0.0], f"unexpected greedy tie result: {p_tie}"

# Overflow-safe large logits
p_big = filtered_sampling_probs([1000.0, 1001.0, 999.0], temperature=1.0)
assert abs(sum(p_big) - 1.0) < 1e-12
raw = [math.exp(-1.0), math.exp(0.0), math.exp(-2.0)]
exp_ref = [v / sum(raw) for v in raw]
for a, b in zip(p_big, exp_ref):
    assert abs(a - b) < 1e-12, f"{a} != {b}"

# Temperature monotonicity: lower T concentrates more mass on argmax
p_cold = filtered_sampling_probs([1.0, 3.0, 0.5], temperature=0.5)
p_warm = filtered_sampling_probs([1.0, 3.0, 0.5], temperature=2.0)
assert p_cold[1] > p_warm[1] and p_cold[2] < p_warm[2]

# Validation checks
for bad in [
    lambda: filtered_sampling_probs([]),
    lambda: filtered_sampling_probs([1.0], temperature=-0.1),
    lambda: filtered_sampling_probs([1.0], top_k=0),
    lambda: filtered_sampling_probs([1.0], top_p=0.0),
    lambda: filtered_sampling_probs([1.0], top_p=1.2),
]:
    try:
        bad()
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
`,
      },
      {
        id: 'ts-topk-topp',
        name: 'Top-k truncation, top-p nucleus cutoff & renormalization',
        description: 'Verifies top-k tie-break, inclusive minimal top-p prefix, top-1 survival guarantee, and combined filtering.',
        verificationCode: `import math

# top_k=2 with tie between index 1 and index 3 keeps index 0 (highest) and index 1 (lowest tied index)
pk = filtered_sampling_probs([4.0, 2.0, 1.0, 2.0], temperature=1.0, top_k=2)
assert pk[2] == 0.0 and pk[3] == 0.0
assert pk[0] > 0.0 and pk[1] > 0.0
assert abs(sum(pk) - 1.0) < 1e-12
z0, z1 = math.exp(2.0), math.exp(0.0)
assert abs(pk[0] - z0 / (z0 + z1)) < 1e-12

# top_p smaller than top-1 probability still keeps exactly top-1
pp_small = filtered_sampling_probs([10.0, 0.0, 0.0], temperature=1.0, top_p=0.1)
assert pp_small == [1.0, 0.0, 0.0], f"top-1 must survive: {pp_small}"

# Minimal prefix >= top_p using exact binary-representable probs [0.5, 0.25, 0.125, 0.125]
logits = [math.log(0.5), math.log(0.25), math.log(0.125), math.log(0.125)]
pp_75 = filtered_sampling_probs(logits, temperature=1.0, top_p=0.75)
assert pp_75[2] == 0.0 and pp_75[3] == 0.0
assert abs(pp_75[0] - 0.5 / 0.75) < 1e-12 and abs(pp_75[1] - 0.25 / 0.75) < 1e-12

pp_76 = filtered_sampling_probs(logits, temperature=1.0, top_p=0.76)
assert pp_76[3] == 0.0 and pp_76[2] > 0.0
assert abs(pp_76[2] - 0.125 / 0.875) < 1e-12
assert abs(sum(pp_76) - 1.0) < 1e-12

# Combined top_k=3 then top_p=0.7 on [0.4, 0.3, 0.2, 0.1]
l2 = [math.log(0.4), math.log(0.3), math.log(0.2), math.log(0.1)]
p_both = filtered_sampling_probs(l2, temperature=1.0, top_k=3, top_p=0.7)
# After top_k=3: [0.4/0.9, 0.3/0.9, 0.2/0.9, 0.0]; cum after 2 tokens = 0.7/0.9 >= 0.777 >= 0.7
assert p_both[2] == 0.0 and p_both[3] == 0.0
assert abs(p_both[0] - 4.0 / 7.0) < 1e-12 and abs(p_both[1] - 3.0 / 7.0) < 1e-12
`,
      },
      {
        id: 'ts-inverse-cdf',
        name: 'Deterministic inverse-CDF token sampling',
        description: 'Maps u in [0, 1) to exact CDF intervals, skips leading zeros, handles boundary u near 1.0, and validates u.',
        verificationCode: `import math

# Leading zero probability (index 0 masked out by top_k=2)
logits = [math.log(0.25), math.log(0.5), math.log(0.5)]
# Renormalized probs: [0.0, 0.5, 0.5]
assert sample_token(logits, 0.0, temperature=1.0, top_k=2) == 1
assert sample_token(logits, 0.49, temperature=1.0, top_k=2) == 1
assert sample_token(logits, 0.5, temperature=1.0, top_k=2) == 2
assert sample_token(logits, 0.9999999999999999, temperature=1.0, top_k=2) == 2

# Trailing zero probability (index 2 masked out)
logits2 = [math.log(0.5), math.log(0.4), math.log(0.1)]
assert sample_token(logits2, 0.9999999999999999, temperature=1.0, top_k=2) == 1

# Greedy sampling ignores u
assert sample_token([1.0, 4.0, 4.0], 0.0, temperature=0.0) == 1
assert sample_token([1.0, 4.0, 4.0], 0.9999, temperature=0.0) == 1

# Invalid u raises ValueError
for u_bad in (-0.01, 1.0, 1.5):
    try:
        sample_token([1.0, 2.0], u_bad)
        raise AssertionError(f"expected ValueError for u={u_bad}")
    except ValueError:
        pass
`,
      },
    ],
    extensions: {
      quant: 'Inverse-CDF sampling is identical to the probability integral transform used to draw correlated discrete regimes or scenario paths from calibrated risk-neutral distributions.',
      hft: 'Branchless binary search over a prefix-summed CDF mirrors low-latency matching and weighted order-routing tables that keep tail latency deterministic.',
      math: 'Renormalizing a top-p truncated discrete law is exact Bayesian conditioning onto the highest-density credible set containing at least mass p.',
    },
  },
  {
    id: 'pytorch-groupwise-int4-quant',
    slug: 'pytorch-groupwise-int4-quant',
    title: 'Group-Wise INT4 Weight Quantization & Nibble Packing',
    track: 'pytorch',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 40,
    prerequisites: ['pytorch-strides-views'],
    tagline: 'Compress LLM weights into packed 4-bit nibbles with per-group scale and zero-point.',
    problemStatement:
      'Use pure Python 3 stdlib only. Implement asymmetric unsigned 4-bit group-wise weight quantization with 2-nibble byte packing:\n' +
      '1. quantize_groupwise_int4(weights, group_size) -> dict\n' +
      '   - Raise ValueError if group_size <= 0. For empty weights return {"packed_bytes": [], "scales": [], "zero_points": [], "orig_len": 0}.\n' +
      '   - Partition weights into contiguous groups of length group_size (the final group may be shorter).\n' +
      '   - For each group g:\n' +
      '     * Let w_min = min(group), w_max = max(group).\n' +
      '     * Constant-group edge case (w_min == w_max == c): if c == 0.0 use scale=0.0, zp=0, q=0; if c > 0.0 use scale=float(c), zp=0, q=1; if c < 0.0 use scale=float(-c), zp=1, q=0 so dequantization (q - zp) * scale recovers c exactly without dividing by zero.\n' +
      '     * General group (w_min < w_max): expand the range to include zero: r_min = min(0.0, w_min), r_max = max(0.0, w_max). Compute scale = (r_max - r_min) / 15.0, zp = max(0, min(15, round(-r_min / scale))), and for each weight w in the group compute q = max(0, min(15, round(w / scale) + zp)).\n' +
      '   - Pack consecutive quantized 4-bit integers into uint8 bytes using high nibble first: packed_byte = ((hi & 0x0F) << 4) | (lo & 0x0F). If orig_len is odd, pad the final low nibble with 0.\n' +
      '   - Return {"packed_bytes": list[int], "scales": list[float], "zero_points": list[int], "orig_len": len(weights)}.\n' +
      '2. dequantize_groupwise_int4(packed_bytes, scales, zero_points, group_size, orig_len) -> list[float]\n' +
      '   - Validate group_size > 0, orig_len >= 0, and len(packed_bytes) >= (orig_len + 1) // 2.\n' +
      '   - Unpack high nibble for even indices and low nibble for odd indices, then reconstruct w_hat = (q - zero_points[i // group_size]) * scales[i // group_size].\n' +
      '3. effective_bits_per_weight(group_size, scale_bits=16, zp_bits=4) -> float\n' +
      '   - Raise ValueError if group_size <= 0. Return exact average bits per weight including amortized group metadata: 4.0 + (scale_bits + zp_bits) / group_size.',
    whyItMatters:
      'Weight-only INT4 quantization (as used in GPTQ and AWQ) cuts LLM decode memory traffic by nearly 4x because every matrix-vector read is HBM-bandwidth bound. Packing two nibbles per byte and amortizing FP16 scale plus 4-bit zero-point metadata across a group of 32-128 weights is what unlocks that speedup in production.',
    mathFormulas: [
      {
        label: 'Asymmetric unsigned INT4 affine mapping',
        latex: String.raw`s_g = \frac{r_{\max} - r_{\min}}{15}, \quad z_g = \operatorname{clip}\!\left(\operatorname{round}\!\left(-\frac{r_{\min}}{s_g}\right), 0, 15\right), \quad q_i = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{w_i}{s_g}\right) + z_g, 0, 15\right)`,
        explanation: 'Expanding [w_min, w_max] to include 0 ensures z_g stays inside [0, 15] and zero is represented exactly.',
      },
      {
        label: 'Nibble packing & dequantization',
        latex: String.raw`\text{byte}_b = (q_{2b} \ll 4) \mid q_{2b+1}, \qquad \hat{w}_i = (q_i - z_{\lfloor i / G \rfloor}) \cdot s_{\lfloor i / G \rfloor}`,
        explanation: 'Two 4-bit values share one byte, shrinking weight storage to ceil(N / 2) bytes.',
      },
      {
        label: 'Effective bits per weight',
        latex: String.raw`b_{\text{eff}}(G) = 4 + \frac{b_s + b_z}{G}`,
        explanation: 'Smaller groups isolate outliers and cut MSE, at the cost of higher metadata overhead per weight.',
      },
    ],
    scene3D: {
      type: 'memory-hierarchy-3d',
      title: 'Packed INT4 HBM Footprint & Group Metadata',
      subtitle: 'Two nibbles share each byte while one (scale, zp) pair serves G contiguous weights.',
      defaultParams: { tileSize: 32, padding: 0, banks: 16 },
      annotations: [
        { label: 'Packed Byte', detail: 'High nibble stores even index, low nibble stores odd index', color: '#22c55e' },
        { label: 'Group Scale (FP16)', detail: 'Amortized across G weights; shrinks MSE on outlier channels', color: '#3b82f6' },
        { label: 'Zero-Point (INT4)', detail: 'Shifts unsigned [0..15] grid to represent zero exactly', color: '#f59e0b' },
      ],
    },
    language: 'python',
    starterCode: `def quantize_groupwise_int4(weights, group_size):
    """Quantize floats to packed unsigned INT4 nibbles with per-group scale and zero-point."""
    raise NotImplementedError("Implement group-wise INT4 quantization and nibble packing")


def dequantize_groupwise_int4(packed_bytes, scales, zero_points, group_size, orig_len):
    """Unpack INT4 nibbles and reconstruct floating-point weights."""
    raise NotImplementedError("Implement nibble unpacking and affine dequantization")


def effective_bits_per_weight(group_size, scale_bits=16, zp_bits=4):
    """Return average bits per weight including group scale and zero-point metadata."""
    raise NotImplementedError("Compute effective bits per weight")
`,
    referenceSolution: `def quantize_groupwise_int4(weights, group_size):
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    orig_len = len(weights)
    if orig_len == 0:
        return {"packed_bytes": [], "scales": [], "zero_points": [], "orig_len": 0}

    scales = []
    zero_points = []
    q_all = []

    for start in range(0, orig_len, group_size):
        group = weights[start : start + group_size]
        w_min = min(group)
        w_max = max(group)

        if w_min == w_max:
            c = float(w_min)
            if c == 0.0:
                scale = 0.0
                zp = 0
                q_group = [0] * len(group)
            elif c > 0.0:
                scale = c
                zp = 0
                q_group = [1] * len(group)
            else:
                scale = -c
                zp = 1
                q_group = [0] * len(group)
        else:
            r_min = min(0.0, float(w_min))
            r_max = max(0.0, float(w_max))
            scale = (r_max - r_min) / 15.0
            zp = int(round(-r_min / scale))
            if zp < 0:
                zp = 0
            elif zp > 15:
                zp = 15
            q_group = []
            for w in group:
                q = int(round(float(w) / scale)) + zp
                if q < 0:
                    q = 0
                elif q > 15:
                    q = 15
                q_group.append(q)

        scales.append(scale)
        zero_points.append(zp)
        q_all.extend(q_group)

    packed_bytes = []
    for i in range(0, orig_len, 2):
        hi = q_all[i] & 0x0F
        lo = (q_all[i + 1] & 0x0F) if i + 1 < orig_len else 0
        packed_bytes.append((hi << 4) | lo)

    return {
        "packed_bytes": packed_bytes,
        "scales": scales,
        "zero_points": zero_points,
        "orig_len": orig_len,
    }


def dequantize_groupwise_int4(packed_bytes, scales, zero_points, group_size, orig_len):
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if orig_len < 0:
        raise ValueError("orig_len must be non-negative")
    needed_bytes = (orig_len + 1) // 2
    if len(packed_bytes) < needed_bytes:
        raise ValueError("packed_bytes is shorter than required for orig_len")
    needed_groups = (orig_len + group_size - 1) // group_size
    if len(scales) < needed_groups or len(zero_points) < needed_groups:
        raise ValueError("scales/zero_points length does not cover orig_len")

    out = []
    for i in range(orig_len):
        b = packed_bytes[i // 2]
        q = (b >> 4) & 0x0F if (i % 2 == 0) else (b & 0x0F)
        g = i // group_size
        out.append((q - zero_points[g]) * scales[g])
    return out


def effective_bits_per_weight(group_size, scale_bits=16, zp_bits=4):
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    return 4.0 + (scale_bits + zp_bits) / float(group_size)
`,
    hints: [
      'Always mask each quantized integer with & 0x0F before packing, and right-shift by 4 before masking with & 0x0F on unpack so high bits never bleed into adjacent elements.',
      'For constant groups (w_min == w_max), skip division by (r_max - r_min) and encode 0 as (scale=0, zp=0, q=0), positive c as (scale=c, zp=0, q=1), and negative c as (scale=-c, zp=1, q=0).',
      'Expanding the group range to [min(0, w_min), max(0, w_max)] keeps zero_point strictly in [0, 15] and guarantees every group weight maps cleanly into the unsigned 4-bit range.',
    ],
    testCases: [
      {
        id: 'int4-packing-compact',
        name: 'Nibble packing layout, compactness & odd lengths',
        description: 'Checks exact (hi << 4) | lo encoding, 2x byte compactness, odd-length trailing padding, empty input, and validation.',
        verificationCode: `# Exact high/low nibble encoding on [0.0, 15.0, 3.0, 7.0]
q = quantize_groupwise_int4([0.0, 15.0, 3.0, 7.0], group_size=4)
assert q["orig_len"] == 4
assert len(q["packed_bytes"]) == 2, f"expected 2x compactness, got {len(q['packed_bytes'])}"
assert q["packed_bytes"] == [(0 << 4) | 15, (3 << 4) | 7], f"bad nibble packing: {q['packed_bytes']}"
assert q["scales"] == [1.0] and q["zero_points"] == [0]
rec = dequantize_groupwise_int4(q["packed_bytes"], q["scales"], q["zero_points"], 4, 4)
assert rec == [0.0, 15.0, 3.0, 7.0]

# Odd length packs into ceil(n/2) bytes with zeroed trailing low nibble
q_odd = quantize_groupwise_int4([0.0, 15.0, 5.0], group_size=2)
assert len(q_odd["packed_bytes"]) == 2
assert (q_odd["packed_bytes"][1] & 0x0F) == 0
rec_odd = dequantize_groupwise_int4(q_odd["packed_bytes"], q_odd["scales"], q_odd["zero_points"], 2, 3)
assert len(rec_odd) == 3
assert abs(rec_odd[0] - 0.0) < 1e-12 and abs(rec_odd[1] - 15.0) < 1e-12 and abs(rec_odd[2] - 5.0) < 1e-12

# Empty input
q_empty = quantize_groupwise_int4([], group_size=16)
assert q_empty == {"packed_bytes": [], "scales": [], "zero_points": [], "orig_len": 0}
assert dequantize_groupwise_int4([], [], [], 16, 0) == []

# Invalid group_size
for fn in [
    lambda: quantize_groupwise_int4([1.0], 0),
    lambda: dequantize_groupwise_int4([0], [1.0], [0], -4, 1),
    lambda: effective_bits_per_weight(0),
]:
    try:
        fn()
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
`,
      },
      {
        id: 'int4-constant-groups',
        name: 'Zero-range constant groups & unsigned metadata bounds',
        description: 'Handles all-zero, positive-constant, and negative-constant groups without division by zero and preserves [0..15] zero-points.',
        verificationCode: `weights = [0.0] * 6 + [5.25] * 6 + [-3.5] * 6 + [-1.0, 0.0, 2.0, -0.5, 1.5, 0.0]
q = quantize_groupwise_int4(weights, group_size=6)
assert len(q["scales"]) == 4 and len(q["zero_points"]) == 4
assert all(0 <= b <= 255 for b in q["packed_bytes"])
assert all(0 <= zp <= 15 for zp in q["zero_points"])
assert len(q["packed_bytes"]) == len(weights) // 2

rec = dequantize_groupwise_int4(q["packed_bytes"], q["scales"], q["zero_points"], 6, len(weights))
for i in range(18):
    assert abs(rec[i] - weights[i]) < 1e-12, f"constant group idx {i}: {rec[i]} != {weights[i]}"
for i in range(18, len(weights)):
    assert abs(rec[i] - weights[i]) <= q["scales"][3] / 2.0 + 1e-9
`,
      },
      {
        id: 'int4-outlier-mse-bits',
        name: 'Outlier MSE scaling & effective bits per weight',
        description: 'Confirms smaller group_size yields strictly lower MSE on outlier-heavy weights and checks exact metadata overhead math.',
        verificationCode: `# Outlier-heavy 128-element tensor: small normal weights plus a few large spikes
weights = [((i * 37) % 19 - 9) * 0.05 for i in range(128)]
weights[3] = 25.0
weights[71] = -30.0

def mse(w, g):
    q = quantize_groupwise_int4(w, g)
    rec = dequantize_groupwise_int4(q["packed_bytes"], q["scales"], q["zero_points"], g, len(w))
    return sum((a - b) ** 2 for a, b in zip(w, rec)) / len(w)

m8 = mse(weights, 8)
m32 = mse(weights, 32)
m128 = mse(weights, 128)
assert m8 < m32 < m128, f"expected m8 < m32 < m128, got {m8}, {m32}, {m128}"

# Exact effective bits/weight formula
assert abs(effective_bits_per_weight(128) - 4.15625) < 1e-12
assert abs(effective_bits_per_weight(64) - 4.3125) < 1e-12
assert abs(effective_bits_per_weight(32) - 4.625) < 1e-12
assert abs(effective_bits_per_weight(128, scale_bits=32, zp_bits=8) - (4.0 + 40.0 / 128.0)) < 1e-12
`,
      },
    ],
    extensions: {
      quant: 'Per-block quantization is analogous to fixed-point tick discretization in pricing grids where range scaling prevents small-magnitude signals from collapsing to zero.',
      hft: 'Bit-packed fixed-width payloads halve cache-line traffic during tight inner loops, trading a few shift/mask ALU instructions for L1/HBM bandwidth headroom.',
      math: 'Group-wise asymmetric affine quantization minimizes worst-case L-infinity step size per block, trading O(1/G) bit-rate overhead for sharp reductions in expected L2 distortion.',
    },
  },
  {
    id: 'pytorch-prefill-decode-roofline',
    slug: 'pytorch-prefill-decode-roofline',
    title: 'LLM Prefill vs Decode Roofline Analyzer',
    track: 'pytorch',
    tier: 3,
    difficulty: 'intermediate',
    estimatedMinutes: 30,
    prerequisites: ['pytorch-kv-cache-ring'],
    tagline: 'Quantify why prefill saturates Tensor Cores while single-batch decode stalls on HBM.',
    problemStatement:
      'Use pure Python 3 stdlib only. Implement analyze_llm_roofline(params) using SI decimal units (1 TFLOP/s = 1e12 FLOPs/s, 1 GB/s = 1e9 bytes/s).\n' +
      'The input dict params contains:\n' +
      '- num_params: total model parameters (> 0)\n' +
      '- weight_bytes_per_param: storage bytes per weight, e.g. 2.0 for BF16 or 0.5 for INT4 (> 0)\n' +
      '- kv_bytes_per_token_all_layers: total K+V bytes per cached token across all layers (>= 0)\n' +
      '- batch_size: number of concurrent sequences (> 0)\n' +
      '- seq_len: cached context length read per sequence (>= 0)\n' +
      '- tokens_this_step: new tokens processed per sequence in this step (> 0; e.g. prompt len for prefill, 1 for decode)\n' +
      '- peak_tflops: accelerator peak compute throughput in TFLOP/s (> 0)\n' +
      '- hbm_bw_gbps: accelerator peak HBM bandwidth in GB/s (> 0)\n' +
      'Return a dict with keys:\n' +
      '- ridge_point_flops_per_byte: (peak_tflops * 1e12) / (hbm_bw_gbps * 1e9)\n' +
      '- total_flops: 2 * num_params * batch_size * tokens_this_step\n' +
      '- total_bytes_moved: num_params * weight_bytes_per_param + batch_size * seq_len * kv_bytes_per_token_all_layers\n' +
      '- arithmetic_intensity: total_flops / total_bytes_moved\n' +
      '- regime: "compute_bound" if arithmetic_intensity >= ridge_point_flops_per_byte else "memory_bound"\n' +
      '- attained_tflops: min(peak_tflops, arithmetic_intensity * hbm_bw_gbps / 1000.0)\n' +
      '- step_time_ms: (total_flops / (attained_tflops * 1e12)) * 1000.0\n' +
      '- critical_batch_size: minimum integer decode batch size (tokens_this_step=1, weight-only ignoring KV growth) where arithmetic intensity reaches or exceeds the ridge point: ceil(ridge_point_flops_per_byte * weight_bytes_per_param / 2).',
    whyItMatters:
      'Back-of-the-envelope roofline analysis governs every LLM serving decision: batch size selection, INT4 vs FP8 weight quantization, disaggregated prefill/decode pools, and speculative decoding budgets. Before writing a single kernel, the roofline tells you whether compute or HBM is the wall.',
    mathFormulas: [
      {
        label: 'Roofline ridge point & attained throughput',
        latex: String.raw`I^* = \frac{P_{\text{peak}}}{B_{\text{HBM}}}, \qquad P_{\text{attained}} = \min\!\left(P_{\text{peak}},\; I \cdot B_{\text{HBM}}\right)`,
        explanation: 'Workloads with arithmetic intensity I below the ridge point I* cannot saturate compute and run proportionally to HBM bandwidth.',
      },
      {
        label: 'Step arithmetic intensity',
        latex: String.raw`I = \frac{2 N_{\text{params}} B T_{\text{step}}}{N_{\text{params}} b_w + B L b_{\text{KV}}}`,
        explanation: 'Weights are read once and reused across B * T_step tokens, while KV cache traffic scales linearly with batch size B and context length L.',
      },
      {
        label: 'Weight-only critical decode batch size',
        latex: String.raw`B^* = \left\lceil \frac{I^* \cdot b_w}{2} \right\rceil`,
        explanation: 'At T_step = 1 without KV pressure, lowering weight precision b_w from BF16 (2 B) to INT4 (0.5 B) cuts the break-even batch size by 4x.',
      },
    ],
    scene3D: {
      type: 'tiled-matmul-3d',
      title: 'Weight Reuse Across Prefill vs Decode Tiles',
      subtitle: 'Amortizing one HBM weight read over B * T tokens lifts arithmetic intensity past the ridge.',
      defaultParams: { m: 64, n: 64, k: 64, tileSize: 16, activeTileK: 1 },
      annotations: [
        { label: 'Decode (B=1, T=1)', detail: 'Tiny M dimension: reads entire weight matrix for 2 FLOPs/param', color: '#ef4444' },
        { label: 'Prefill (T=2048)', detail: 'Large M dimension pushes AI far above the hardware ridge point', color: '#22c55e' },
        { label: 'KV Traffic', detail: 'Grows with B * seq_len, pulling long-context decode downward', color: '#f59e0b' },
      ],
    },
    language: 'python',
    starterCode: `import math


def analyze_llm_roofline(params):
    """Analyze prefill/decode step under the hardware roofline model."""
    raise NotImplementedError("Compute ridge point, AI, regime, attained TFLOP/s, step time, and B*")
`,
    referenceSolution: `import math


def analyze_llm_roofline(params):
    num_params = float(params["num_params"])
    weight_bytes_per_param = float(params["weight_bytes_per_param"])
    kv_bytes_per_token_all_layers = float(params["kv_bytes_per_token_all_layers"])
    batch_size = int(params["batch_size"])
    seq_len = int(params["seq_len"])
    tokens_this_step = int(params["tokens_this_step"])
    peak_tflops = float(params["peak_tflops"])
    hbm_bw_gbps = float(params["hbm_bw_gbps"])

    if num_params <= 0 or weight_bytes_per_param <= 0:
        raise ValueError("num_params and weight_bytes_per_param must be positive")
    if kv_bytes_per_token_all_layers < 0 or seq_len < 0:
        raise ValueError("kv_bytes_per_token_all_layers and seq_len must be non-negative")
    if batch_size <= 0 or tokens_this_step <= 0:
        raise ValueError("batch_size and tokens_this_step must be positive")
    if peak_tflops <= 0 or hbm_bw_gbps <= 0:
        raise ValueError("peak_tflops and hbm_bw_gbps must be positive")

    peak_flops = peak_tflops * 1e12
    hbm_bw = hbm_bw_gbps * 1e9
    ridge_point = peak_flops / hbm_bw

    total_flops = 2.0 * num_params * batch_size * tokens_this_step
    weight_bytes = num_params * weight_bytes_per_param
    kv_bytes = batch_size * seq_len * kv_bytes_per_token_all_layers
    total_bytes_moved = weight_bytes + kv_bytes

    arithmetic_intensity = total_flops / total_bytes_moved
    regime = "compute_bound" if arithmetic_intensity >= ridge_point else "memory_bound"

    attained_flops = min(peak_flops, arithmetic_intensity * hbm_bw)
    attained_tflops = attained_flops / 1e12
    step_time_ms = (total_flops / attained_flops) * 1000.0

    critical_batch_size = max(1, int(math.ceil(ridge_point * weight_bytes_per_param / 2.0 - 1e-12)))

    return {
        "ridge_point_flops_per_byte": ridge_point,
        "total_flops": total_flops,
        "total_bytes_moved": total_bytes_moved,
        "arithmetic_intensity": arithmetic_intensity,
        "regime": regime,
        "attained_tflops": attained_tflops,
        "step_time_ms": step_time_ms,
        "critical_batch_size": critical_batch_size,
    }
`,
    hints: [
      'Convert both peak_tflops (* 1e12) and hbm_bw_gbps (* 1e9) to base SI units first so ridge_point = peak_flops / hbm_bw is directly in FLOPs/byte.',
      'In step_time_ms, total_flops / attained_flops equals max(total_flops / peak_flops, total_bytes_moved / hbm_bw) in seconds; multiply by 1000.0 for milliseconds.',
      'Weight-only decode AI is (2 * N * B) / (N * b_w) = 2B / b_w, independent of parameter count N. Solve 2B / b_w >= ridge_point and subtract a tiny epsilon (1e-12) before math.ceil to avoid float noise bumping exact integers.',
    ],
    testCases: [
      {
        id: 'roof-decode-mem',
        name: 'Single-batch BF16 decode (memory-bound)',
        description: 'Verifies ridge point, bytes moved, AI, memory_bound classification, attained TFLOP/s, step time, and critical batch size.',
        verificationCode: `res = analyze_llm_roofline({
    "num_params": 8e9,
    "weight_bytes_per_param": 2.0,
    "kv_bytes_per_token_all_layers": 131072,
    "batch_size": 1,
    "seq_len": 4096,
    "tokens_this_step": 1,
    "peak_tflops": 989.0,
    "hbm_bw_gbps": 3350.0,
})
expected_ridge = 989e12 / 3350e9
expected_flops = 2.0 * 8e9
expected_bytes = 8e9 * 2.0 + 4096 * 131072
expected_ai = expected_flops / expected_bytes
assert abs(res["ridge_point_flops_per_byte"] - expected_ridge) < 1e-9
assert abs(res["total_flops"] - expected_flops) < 1e-3
assert abs(res["total_bytes_moved"] - expected_bytes) < 1e-3
assert abs(res["arithmetic_intensity"] - expected_ai) < 1e-12
assert res["regime"] == "memory_bound"
assert abs(res["attained_tflops"] - expected_ai * 3.35) < 1e-9
assert abs(res["step_time_ms"] - (expected_bytes / 3350e9) * 1000.0) < 1e-9
assert res["critical_batch_size"] == 296
`,
      },
      {
        id: 'roof-prefill-boundary',
        name: 'Long prefill (compute-bound) & exact ridge boundary',
        description: 'Verifies compute_bound saturation for prefill and exact >= boundary handling on the ridge point.',
        verificationCode: `prefill = analyze_llm_roofline({
    "num_params": 8e9,
    "weight_bytes_per_param": 2.0,
    "kv_bytes_per_token_all_layers": 131072,
    "batch_size": 1,
    "seq_len": 2048,
    "tokens_this_step": 2048,
    "peak_tflops": 989.0,
    "hbm_bw_gbps": 3350.0,
})
assert prefill["regime"] == "compute_bound"
assert abs(prefill["attained_tflops"] - 989.0) < 1e-9
assert abs(prefill["step_time_ms"] - (prefill["total_flops"] / 989e12) * 1000.0) < 1e-9

# Exact ridge boundary: ridge = 400e12 / 2000e9 = 200 FLOPs/byte; B=200, T=1, w=2, KV=0 => AI = 200
boundary = analyze_llm_roofline({
    "num_params": 1e9,
    "weight_bytes_per_param": 2.0,
    "kv_bytes_per_token_all_layers": 0,
    "batch_size": 200,
    "seq_len": 0,
    "tokens_this_step": 1,
    "peak_tflops": 400.0,
    "hbm_bw_gbps": 2000.0,
})
assert abs(boundary["arithmetic_intensity"] - 200.0) < 1e-12
assert boundary["regime"] == "compute_bound"
assert abs(boundary["attained_tflops"] - 400.0) < 1e-9
assert boundary["critical_batch_size"] == 200
t_mem = (boundary["total_bytes_moved"] / 2000e9) * 1000.0
t_cmp = (boundary["total_flops"] / 400e12) * 1000.0
assert abs(boundary["step_time_ms"] - t_mem) < 1e-9 and abs(t_mem - t_cmp) < 1e-9
`,
      },
      {
        id: 'roof-quant-kv-pressure',
        name: 'INT4 quantization speedup & KV cache pressure',
        description: 'Confirms INT4 cuts critical batch size 4x vs BF16 and long KV context pulls decode arithmetic intensity down.',
        verificationCode: `base = {
    "num_params": 70e9,
    "kv_bytes_per_token_all_layers": 327680,
    "batch_size": 8,
    "seq_len": 1024,
    "tokens_this_step": 1,
    "peak_tflops": 989.0,
    "hbm_bw_gbps": 3350.0,
}
bf16 = analyze_llm_roofline({**base, "weight_bytes_per_param": 2.0})
int4 = analyze_llm_roofline({**base, "weight_bytes_per_param": 0.5})
assert int4["arithmetic_intensity"] > bf16["arithmetic_intensity"]
assert int4["attained_tflops"] > bf16["attained_tflops"]
assert int4["step_time_ms"] < bf16["step_time_ms"]
assert bf16["critical_batch_size"] == 296
assert int4["critical_batch_size"] == 74

# Longer context increases KV read traffic, lowering AI and raising step latency
long_ctx = analyze_llm_roofline({**base, "weight_bytes_per_param": 0.5, "seq_len": 16384})
assert long_ctx["total_bytes_moved"] > int4["total_bytes_moved"]
assert long_ctx["arithmetic_intensity"] < int4["arithmetic_intensity"]
assert long_ctx["step_time_ms"] > int4["step_time_ms"]
`,
      },
    ],
    extensions: {
      quant: 'Monte Carlo path pricers face the same roofline trade-off: each random step does modest ALU work per path state byte, so vectorizing/batching paths in registers lifts arithmetic intensity.',
      hft: 'Kernel-bypass order-book replay is similarly memory-bound on small batches; pinning hot book arrays in L2/L3 effectively raises the achievable bandwidth roof.',
      math: 'The piecewise-linear roofline min(P_peak, I * B_HBM) is the tropical-geometry minimum of two resource constraints whose kink B* marks the phase transition between bottlenecks.',
    },
  },
  {
    id: 'pytorch-serving-metrics-slo',
    slug: 'pytorch-serving-metrics-slo',
    title: 'LLM Serving Telemetry: TTFT, TPOT, ITL & Goodput',
    track: 'pytorch',
    tier: 2,
    difficulty: 'intermediate',
    estimatedMinutes: 25,
    prerequisites: ['math-welford-variance'],
    tagline: 'Separate first-token latency, decode cadence, tail stalls, and SLO-compliant goodput.',
    problemStatement:
      'Use pure Python 3 stdlib only. Implement compute_serving_metrics(traces, slo_ttft_ms, slo_tpot_ms) -> dict.\n' +
      'Each entry in traces is {"submit_ms": float, "token_timestamps_ms": list[float]} with sorted token emission timestamps.\n' +
      '- Validate: raise ValueError if traces is empty, slo_ttft_ms < 0, slo_tpot_ms < 0, any trace has empty token_timestamps_ms, any timestamp < submit_ms, or timestamps are not non-decreasing.\n' +
      '- Per-request metrics:\n' +
      '  * TTFT = t[0] - submit_ms\n' +
      '  * TPOT = (t[-1] - t[0]) / (len(t) - 1) if len(t) > 1 else 0.0\n' +
      '  * Pooled ITLs: collect every consecutive inter-token gap t[k] - t[k - 1] across all requests.\n' +
      '- Percentiles: compute P50, P95, and P99 using linear interpolation (Type 7 / NumPy default: pos = (q / 100) * (n - 1)). If the pooled ITL list is empty, set all three ITL percentiles to 0.0.\n' +
      '- Aggregate window and throughput:\n' +
      '  * window_ms = max(t[-1]) - min(submit_ms)\n' +
      '  * throughput_tok_per_s = total_output_tokens / (window_ms / 1000.0) (0.0 if window_ms == 0)\n' +
      '- SLO Goodput: a request passes iff TTFT <= slo_ttft_ms and TPOT <= slo_tpot_ms.\n' +
      '  * goodput_fraction = passed_requests / len(traces)\n' +
      '  * goodput_req_per_s = passed_requests / (window_ms / 1000.0) (0.0 if window_ms == 0)\n' +
      'Return dict keys: per_request_ttft_ms, per_request_tpot_ms, itl_values_ms, ttft_p50_ms, ttft_p95_ms, ttft_p99_ms, tpot_p50_ms, tpot_p95_ms, tpot_p99_ms, itl_p50_ms, itl_p95_ms, itl_p99_ms, total_output_tokens, window_ms, throughput_tok_per_s, goodput_fraction, goodput_req_per_s.',
    whyItMatters:
      'Raw tokens-per-second hides queueing collapses and chunked-prefill stalls that ruin interactive UX. Production LLM schedulers evaluate SLO goodput—how many requests finish with both fast TTFT and smooth TPOT—alongside tail ITL percentiles.',
    mathFormulas: [
      {
        label: 'Request TTFT, TPOT & ITL',
        latex: String.raw`\text{TTFT}_i = t_{i,0} - s_i, \quad \text{TPOT}_i = \frac{t_{i,n_i-1} - t_{i,0}}{n_i - 1}, \quad \text{ITL}_{i,k} = t_{i,k} - t_{i,k-1}`,
        explanation: 'TPOT averages decode gaps per request, while pooled ITLs expose individual scheduler pauses or preemption spikes.',
      },
      {
        label: 'Linear-interpolated percentile',
        latex: String.raw`Q_q(x) = x_{(l)} + (p - l)\bigl(x_{(h)} - x_{(l)}\bigr), \quad p = \frac{q}{100}(n - 1), \; l = \lfloor p \rfloor, \; h = \min(l + 1, n - 1)`,
        explanation: 'Continuous interpolation avoids step-function jumps on small serving benchmark batches.',
      },
      {
        label: 'SLO Goodput rate',
        latex: String.raw`\text{Goodput} = \frac{\left|\{i : \text{TTFT}_i \le \tau_{\text{TTFT}} \land \text{TPOT}_i \le \tau_{\text{TPOT}}\}\right|}{(\max_i t_{i,n_i-1} - \min_i s_i) / 1000}`,
        explanation: 'Measures useful request capacity under joint latency constraints rather than raw overloaded throughput.',
      },
    ],
    scene3D: {
      type: 'monte-carlo-paths-3d',
      title: 'Concurrent Request Token Emission Trajectories',
      subtitle: 'Each path tracks cumulative tokens emitted against TTFT and TPOT latency SLO envelopes.',
      defaultParams: { numPaths: 24, steps: 28, volatility: 0.2, drift: 0.08 },
      annotations: [
        { label: 'TTFT Gap', detail: 'Queueing + prefill delay from submit_ms to first token t[0]', color: '#a855f7' },
        { label: 'ITL Jitter', detail: 'Vertical pauses caused by batching interference or preemption', color: '#f59e0b' },
        { label: 'Goodput Envelope', detail: 'Only requests clearing both TTFT and TPOT SLOs count', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import math


def compute_serving_metrics(traces, slo_ttft_ms, slo_tpot_ms):
    """Compute TTFT, TPOT, ITL percentiles, throughput (tok/s), and SLO goodput."""
    raise NotImplementedError("Implement LLM serving telemetry and SLO goodput")
`,
    referenceSolution: `import math


def _percentile(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (q / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


def compute_serving_metrics(traces, slo_ttft_ms, slo_tpot_ms):
    if not traces:
        raise ValueError("traces must be non-empty")
    if slo_ttft_ms < 0.0 or slo_tpot_ms < 0.0:
        raise ValueError("SLO thresholds must be non-negative")

    ttfts = []
    tpots = []
    itls = []
    total_tokens = 0
    window_start = None
    window_end = None
    slo_ok = 0

    for tr in traces:
        submit = float(tr["submit_ms"])
        ts = [float(x) for x in tr["token_timestamps_ms"]]
        if not ts:
            raise ValueError("each trace must contain at least one token timestamp")
        if ts[0] < submit:
            raise ValueError("first token timestamp cannot precede submit_ms")
        for k in range(1, len(ts)):
            if ts[k] < ts[k - 1]:
                raise ValueError("token timestamps must be sorted non-decreasing")
            itls.append(ts[k] - ts[k - 1])

        ttft = ts[0] - submit
        tpot = (ts[-1] - ts[0]) / float(len(ts) - 1) if len(ts) > 1 else 0.0

        ttfts.append(ttft)
        tpots.append(tpot)
        total_tokens += len(ts)

        if ttft <= slo_ttft_ms and tpot <= slo_tpot_ms:
            slo_ok += 1

        if window_start is None or submit < window_start:
            window_start = submit
        if window_end is None or ts[-1] > window_end:
            window_end = ts[-1]

    window_ms = window_end - window_start
    duration_s = window_ms / 1000.0
    throughput = total_tokens / duration_s if duration_s > 0.0 else 0.0
    goodput_fraction = slo_ok / float(len(traces))
    goodput_rps = slo_ok / duration_s if duration_s > 0.0 else 0.0

    return {
        "per_request_ttft_ms": ttfts,
        "per_request_tpot_ms": tpots,
        "itl_values_ms": itls,
        "ttft_p50_ms": _percentile(ttfts, 50.0),
        "ttft_p95_ms": _percentile(ttfts, 95.0),
        "ttft_p99_ms": _percentile(ttfts, 99.0),
        "tpot_p50_ms": _percentile(tpots, 50.0),
        "tpot_p95_ms": _percentile(tpots, 95.0),
        "tpot_p99_ms": _percentile(tpots, 99.0),
        "itl_p50_ms": _percentile(itls, 50.0),
        "itl_p95_ms": _percentile(itls, 95.0),
        "itl_p99_ms": _percentile(itls, 99.0),
        "total_output_tokens": total_tokens,
        "window_ms": window_ms,
        "throughput_tok_per_s": throughput,
        "goodput_fraction": goodput_fraction,
        "goodput_req_per_s": goodput_rps,
    }
`,
    hints: [
      'Guard single-token requests (len(ts) == 1) explicitly: their TPOT is 0.0 and they contribute zero ITL gaps to the pooled list.',
      'Use Type 7 linear interpolation: sort the values, compute pos = (q / 100.0) * (len(s) - 1), and blend s[lo] + (pos - lo) * (s[hi] - s[lo]).',
      'Compute throughput and goodput_req_per_s over the global wall-clock span [min(submit_ms), max(last_token_ms)] converted from milliseconds to seconds.',
    ],
    testCases: [
      {
        id: 'slo-basic-telemetry',
        name: 'Per-request TTFT/TPOT, pooled ITL percentiles & goodput',
        description: 'Validates exact per-request metrics, linear-interpolated P50/P95/P99, throughput tok/s, and joint SLO goodput.',
        verificationCode: `traces = [
    {"submit_ms": 0.0, "token_timestamps_ms": [100.0, 120.0, 140.0]},        # ttft=100, tpot=20, itl=[20, 20]
    {"submit_ms": 50.0, "token_timestamps_ms": [130.0, 160.0, 190.0, 220.0]}, # ttft=80, tpot=30, itl=[30, 30, 30]
    {"submit_ms": 100.0, "token_timestamps_ms": [300.0, 310.0, 330.0]},       # ttft=200, tpot=15, itl=[10, 20]
    {"submit_ms": 200.0, "token_timestamps_ms": [260.0, 300.0, 400.0]},       # ttft=60, tpot=70, itl=[40, 100]
]
# SLO: ttft <= 120 and tpot <= 35 => requests 0 and 1 pass (2/4 = 0.5)
m = compute_serving_metrics(traces, slo_ttft_ms=120.0, slo_tpot_ms=35.0)
assert m["per_request_ttft_ms"] == [100.0, 80.0, 200.0, 60.0]
assert m["per_request_tpot_ms"] == [20.0, 30.0, 15.0, 70.0]
assert m["itl_values_ms"] == [20.0, 20.0, 30.0, 30.0, 30.0, 10.0, 20.0, 40.0, 100.0]

# ttfts sorted: [60, 80, 100, 200] -> P50 = 90.0, P95 = 100 + 0.85*(200-100) = 185.0
assert abs(m["ttft_p50_ms"] - 90.0) < 1e-9
assert abs(m["ttft_p95_ms"] - 185.0) < 1e-9
assert abs(m["ttft_p99_ms"] - 197.0) < 1e-9

# tpots sorted: [15, 20, 30, 70] -> P50 = 25.0
assert abs(m["tpot_p50_ms"] - 25.0) < 1e-9
assert abs(m["itl_p50_ms"] - 30.0) < 1e-9

# Window: [0, 400] ms = 0.4 s; 13 tokens -> 32.5 tok/s; 2 ok reqs -> 5.0 req/s
assert m["total_output_tokens"] == 13
assert abs(m["window_ms"] - 400.0) < 1e-9
assert abs(m["throughput_tok_per_s"] - 32.5) < 1e-9
assert abs(m["goodput_fraction"] - 0.5) < 1e-9
assert abs(m["goodput_req_per_s"] - 5.0) < 1e-9
`,
      },
      {
        id: 'slo-single-token-boundary',
        name: 'Single-token requests & inclusive SLO boundary',
        description: 'Handles 1-token traces (TPOT=0, no ITL), all-1-token empty ITL list, and exact <= SLO threshold inclusion.',
        verificationCode: `single = [
    {"submit_ms": 0.0, "token_timestamps_ms": [50.0]},
    {"submit_ms": 25.0, "token_timestamps_ms": [125.0]},
]
ms = compute_serving_metrics(single, slo_ttft_ms=100.0, slo_tpot_ms=0.0)
assert ms["per_request_tpot_ms"] == [0.0, 0.0]
assert ms["itl_values_ms"] == []
assert ms["itl_p50_ms"] == 0.0 and ms["itl_p95_ms"] == 0.0 and ms["itl_p99_ms"] == 0.0
# Both satisfy ttft <= 100 (50 <= 100, 100 <= 100) and tpot <= 0
assert ms["goodput_fraction"] == 1.0
assert abs(ms["window_ms"] - 125.0) < 1e-9
assert abs(ms["throughput_tok_per_s"] - 16.0) < 1e-9
assert abs(ms["goodput_req_per_s"] - 16.0) < 1e-9
`,
      },
      {
        id: 'slo-stall-and-validation',
        name: 'Tail ITL stall isolation & input validation',
        description: 'Verifies a single decode stall spikes P95/P99 while leaving P50 steady, and rejects invalid traces.',
        verificationCode: `traces = [
    {"submit_ms": 0.0, "token_timestamps_ms": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]},
    {"submit_ms": 0.0, "token_timestamps_ms": [10.0, 20.0, 30.0, 40.0, 50.0, 250.0]}, # 200ms stall
]
m = compute_serving_metrics(traces, slo_ttft_ms=50.0, slo_tpot_ms=20.0)
assert abs(m["itl_p50_ms"] - 10.0) < 1e-9
assert m["itl_p95_ms"] > 100.0 and m["itl_p99_ms"] > 170.0
assert m["goodput_fraction"] == 0.5  # second req has tpot = (250-10)/5 = 48 > 20

for bad in [
    lambda: compute_serving_metrics([], 100.0, 20.0),
    lambda: compute_serving_metrics([{"submit_ms": 0.0, "token_timestamps_ms": []}], 100.0, 20.0),
    lambda: compute_serving_metrics([{"submit_ms": 50.0, "token_timestamps_ms": [40.0]}], 100.0, 20.0),
    lambda: compute_serving_metrics([{"submit_ms": 0.0, "token_timestamps_ms": [20.0, 15.0]}], 100.0, 20.0),
    lambda: compute_serving_metrics([{"submit_ms": 0.0, "token_timestamps_ms": [10.0]}], -1.0, 20.0),
]:
    try:
        bad()
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
`,
      },
    ],
    extensions: {
      quant: 'TTFT/TPOT/ITL percentiles mirror execution-quality TCA metrics (decision-to-first-fill vs incremental slippage across child orders).',
      hft: 'Mean throughput can look healthy during microbursts while P99 ITL explodes—tail-latency goodput is the true capacity metric for SLA-bound gateways.',
      math: 'Empirical Type 7 quantiles converge uniformly to the underlying CDF inverse by Glivenko-Cantelli while remaining well-defined for finite benchmark windows.',
    },
  },
  {
    id: 'pytorch-expert-parallel-routing',
    slug: 'pytorch-expert-parallel-routing',
    title: 'Expert Parallel All-to-All MoE Routing Across GPUs',
    track: 'pytorch',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 45,
    prerequisites: ['pytorch-topk-moe-router', 'pytorch-tensor-parallel-mlp'],
    tagline: 'Simulate All-to-All token dispatch, capacity dropping, local compute, and weighted combine.',
    problemStatement:
      'Use pure Python 3 stdlib only. Implement expert_parallel_forward(tokens_by_rank, router_topk_by_rank, expert_weights_by_rank, capacity_per_expert) -> dict simulating multi-GPU Expert Parallelism (EP):\n' +
      '- world_size = len(tokens_by_rank) (> 0). Each rank r owns a contiguous shard of experts_per_rank local experts: global expert IDs [r * experts_per_rank, (r + 1) * experts_per_rank).\n' +
      '- tokens_by_rank[r] is a list of T_r token vectors (length d_in; T_r may differ across ranks or be 0).\n' +
      '- router_topk_by_rank[r][t] is a list of (global_expert_id, weight) pairs for token t on rank r.\n' +
      '- expert_weights_by_rank[r][le] is a matrix W of shape (d_out, d_in) computing y = W @ x (no bias).\n' +
      '- capacity_per_expert >= 0 is the maximum total number of routed dispatches accepted per global expert.\n' +
      'Validate matching outer lengths, equal experts_per_rank across ranks (> 0), matching token counts, non-negative capacity_per_expert, and 0 <= global_expert_id < world_size * experts_per_rank.\n' +
      'Steps:\n' +
      '1. All-to-All traffic accounting (pre-drop demand): build send_counts[src][dst] counting every routed dispatch from src to owner_rank = eid // experts_per_rank, and recv_counts[dst][src] = send_counts[src][dst]. Compute local_dispatches = sum of diagonal and remote_dispatches = sum of off-diagonal entries.\n' +
      '2. Deterministic capacity enforcement: iterate src in 0..world_size-1, t in 0..T_src-1, then each (eid, w) in router_topk_by_rank[src][t]. Accept if expert_loads[eid] < capacity_per_expert, otherwise increment dropped_count.\n' +
      '3. Local expert compute & All-to-All combine: on owner_rank compute y = W_local @ x, send w * y back to (src, t), and sum into outputs_by_rank[src][t] (initialized to [0.0] * d_out so fully dropped tokens remain all zeros).\n' +
      'Return {"outputs_by_rank", "send_counts", "recv_counts", "local_dispatches", "remote_dispatches", "dropped_count", "expert_loads"}.',
    whyItMatters:
      'Frontier Mixture-of-Experts models shard experts across dozens of GPUs because no single device holds all parameters. Expert Parallelism replaces replicated weights with two All-to-All collectives and hard capacity buffers—so load imbalance simultaneously causes cross-NVLink congestion and silently dropped tokens.',
    mathFormulas: [
      {
        label: 'Owner-shard address mapping',
        latex: String.raw`\text{rank}(e) = \left\lfloor \frac{e}{E_{\text{local}}} \right\rfloor, \qquad \text{local}(e) = e \bmod E_{\text{local}}`,
        explanation: 'Contiguous sharding turns global expert IDs into a deterministic destination rank and local expert index.',
      },
      {
        label: 'All-to-All traffic conservation',
        latex: String.raw`R_{d,s} = S_{s,d}, \qquad \sum_{s,d} S_{s,d} = \text{local} + \text{remote} = \sum_{e=0}^{E-1} \ell_e + \text{dropped}`,
        explanation: 'Every routed slot is accounted for in both the transpose traffic matrices and the accepted-plus-dropped balance.',
      },
      {
        label: 'Capacity-gated weighted combine',
        latex: String.raw`y_{s,t} = \sum_{(e, w) \in \mathcal{A}_{s,t}} w \cdot W_{\text{rank}(e),\, \text{local}(e)}\, x_{s,t}`,
        explanation: 'Accepted dispatches A_{s,t} are computed on their owning GPU and accumulated back into the source rank original token slot.',
      },
    ],
    scene3D: {
      type: 'thread-grid-3d',
      title: 'All-to-All Rank-to-Expert Dispatch Grid',
      subtitle: 'Rows represent source ranks, columns represent owning expert shards, and capacity caps hot columns.',
      defaultParams: { blocks: 4, threadsPerBlock: 16, arrayLength: 64 },
      annotations: [
        { label: 'Local Dispatch', detail: 'Diagonal S[r][r] stays inside the GPU HBM without fabric hops', color: '#22c55e' },
        { label: 'Remote All-to-All', detail: 'Off-diagonal S[s][d] crosses NVLink/IB in both dispatch and combine', color: '#3b82f6' },
        { label: 'Capacity Overflow', detail: 'Hot experts exceeding cap drop tokens and contribute zero output', color: '#ef4444' },
      ],
    },
    language: 'python',
    starterCode: `def expert_parallel_forward(tokens_by_rank, router_topk_by_rank, expert_weights_by_rank, capacity_per_expert):
    """Simulate Expert Parallel All-to-All dispatch, capacity gating, compute, and combine."""
    raise NotImplementedError("Implement multi-rank expert parallel routing")
`,
    referenceSolution: `def _matvec(mat, vec):
    return [sum(float(a) * float(b) for a, b in zip(row, vec)) for row in mat]


def expert_parallel_forward(tokens_by_rank, router_topk_by_rank, expert_weights_by_rank, capacity_per_expert):
    world_size = len(tokens_by_rank)
    if world_size == 0:
        raise ValueError("world_size must be positive")
    if len(router_topk_by_rank) != world_size or len(expert_weights_by_rank) != world_size:
        raise ValueError("all per-rank inputs must have length world_size")
    if capacity_per_expert < 0:
        raise ValueError("capacity_per_expert must be non-negative")

    experts_per_rank = len(expert_weights_by_rank[0])
    if experts_per_rank == 0:
        raise ValueError("each rank must own at least one expert")
    for r in range(world_size):
        if len(expert_weights_by_rank[r]) != experts_per_rank:
            raise ValueError("every rank must own the same number of experts")
        if len(router_topk_by_rank[r]) != len(tokens_by_rank[r]):
            raise ValueError("router_topk_by_rank[r] must match token count on rank r")

    total_experts = world_size * experts_per_rank
    d_out = len(expert_weights_by_rank[0][0])

    send_counts = [[0] * world_size for _ in range(world_size)]
    recv_counts = [[0] * world_size for _ in range(world_size)]
    expert_loads = [0] * total_experts
    dropped_count = 0

    outputs_by_rank = [
        [[0.0] * d_out for _ in range(len(tokens_by_rank[r]))]
        for r in range(world_size)
    ]

    # Collect per-destination dispatch buffers (simulating All-to-All scatter)
    inbox_by_rank = [[] for _ in range(world_size)]

    for src in range(world_size):
        for t, routes in enumerate(router_topk_by_rank[src]):
            token = tokens_by_rank[src][t]
            for eid, weight in routes:
                if not (0 <= eid < total_experts):
                    raise ValueError(f"expert id {eid} out of range [0, {total_experts})")
                dst = eid // experts_per_rank
                send_counts[src][dst] += 1
                recv_counts[dst][src] += 1

                if expert_loads[eid] < capacity_per_expert:
                    expert_loads[eid] += 1
                    local_eid = eid % experts_per_rank
                    inbox_by_rank[dst].append((src, t, local_eid, float(weight), token))
                else:
                    dropped_count += 1

    # Local expert compute on each owner rank + All-to-All combine back to (src, t)
    for dst in range(world_size):
        local_experts = expert_weights_by_rank[dst]
        for src, t, local_eid, weight, token in inbox_by_rank[dst]:
            y = _matvec(local_experts[local_eid], token)
            acc = outputs_by_rank[src][t]
            for j in range(d_out):
                acc[j] += weight * y[j]

    local_dispatches = sum(send_counts[r][r] for r in range(world_size))
    remote_dispatches = sum(
        send_counts[s][d]
        for s in range(world_size)
        for d in range(world_size)
        if s != d
    )

    return {
        "outputs_by_rank": outputs_by_rank,
        "send_counts": send_counts,
        "recv_counts": recv_counts,
        "local_dispatches": local_dispatches,
        "remote_dispatches": remote_dispatches,
        "dropped_count": dropped_count,
        "expert_loads": expert_loads,
    }
`,
    hints: [
      'Pre-allocate outputs_by_rank[r][t] as [0.0] * d_out so tokens whose dispatches are all dropped cleanly stay zero without branching during combine.',
      'Increment send_counts[src][dst] and recv_counts[dst][src] before checking expert_loads[eid] < capacity_per_expert so traffic matrices reflect attempted demand.',
      'Use inbox_by_rank[dst] to stage accepted (src, t, local_eid, weight, token) records, execute W @ x exclusively on dst, and scatter-add w * y back to outputs_by_rank[src][t].',
    ],
    testCases: [
      {
        id: 'ep-exact-equivalence',
        name: 'Single-rank & 2-rank un-dropped equivalence',
        description: 'Matches direct un-sharded weighted expert evaluation, checks transpose traffic matrices, and verifies conservation invariants.',
        verificationCode: `def _mv(m, v):
    return [sum(a * b for a, b in zip(r, v)) for r in m]

W0 = [[1.0, 0.0], [0.0, 2.0]]
W1 = [[0.0, 1.0], [-1.0, 0.0]]
W2 = [[2.0, -1.0], [1.0, 1.0]]
W3 = [[0.5, 0.5], [0.0, 1.0]]
all_W = [W0, W1, W2, W3]

tokens = [
    [[1.0, 2.0], [3.0, -1.0]],  # rank 0
    [[0.0, 4.0], [2.0, 2.0]],   # rank 1
]
routes = [
    [[(0, 0.6), (2, 0.4)], [(3, 1.0)]],
    [[(1, 0.7), (2, 0.3)], [(0, 0.25), (3, 0.75)]],
]
weights_by_rank = [[W0, W1], [W2, W3]]

res = expert_parallel_forward(tokens, routes, weights_by_rank, capacity_per_expert=10)
assert res["dropped_count"] == 0
assert res["send_counts"] == [[1, 2], [2, 2]]
assert res["recv_counts"] == [[1, 2], [2, 2]]
assert res["local_dispatches"] == 3
assert res["remote_dispatches"] == 4
assert res["expert_loads"] == [2, 1, 2, 2]

for r in range(2):
    for t, tok in enumerate(tokens[r]):
        expected = [0.0, 0.0]
        for eid, w in routes[r][t]:
            y = _mv(all_W[eid], tok)
            expected = [expected[j] + w * y[j] for j in range(2)]
        for a, b in zip(res["outputs_by_rank"][r][t], expected):
            assert abs(a - b) < 1e-12, f"rank {r} tok {t}: {a} != {b}"

# Single-rank sanity
r1 = expert_parallel_forward([[[2.0, 3.0]]], [[[(0, 0.5), (1, 0.5)]]], [[W0, W1]], 5)
assert r1["local_dispatches"] == 2 and r1["remote_dispatches"] == 0
assert r1["outputs_by_rank"][0][0] == [2.5, 2.0]
`,
      },
      {
        id: 'ep-capacity-overflow',
        name: 'Skewed load, deterministic drops & hot-expert capping',
        description: 'Verifies canonical drop order, exact dropped_count, all-dropped zero output, and pre-drop All-to-All traffic accounting.',
        verificationCode: `W_id = [[1.0, 0.0], [0.0, 1.0]]
W_dbl = [[2.0, 0.0], [0.0, 2.0]]
weights_by_rank = [
    [W_id, W_id],    # rank 0 owns experts 0, 1
    [W_dbl, W_id],   # rank 1 owns experts 2 (hot), 3
    [W_id, W_id],    # rank 2 owns experts 4, 5
]
tokens = [
    [[1.0, 2.0]],   # rank 0 -> hot expert 2 (accepted #1)
    [[3.0, 4.0]],   # rank 1 -> hot expert 2 (accepted #2)
    [[5.0, 6.0]],   # rank 2 -> hot expert 2 (DROPPED)
]
routes = [
    [[(2, 1.0)]],
    [[(2, 0.5)]],
    [[(2, 1.0)]],
]
res = expert_parallel_forward(tokens, routes, weights_by_rank, capacity_per_expert=2)
assert res["dropped_count"] == 1
assert res["expert_loads"] == [0, 0, 2, 0, 0, 0]
assert res["send_counts"] == [[0, 1, 0], [0, 1, 0], [0, 1, 0]]
assert res["recv_counts"] == [[0, 0, 0], [1, 1, 1], [0, 0, 0]]
assert res["local_dispatches"] == 1
assert res["remote_dispatches"] == 2
assert res["outputs_by_rank"][0][0] == [2.0, 4.0]
assert res["outputs_by_rank"][1][0] == [3.0, 4.0]
assert res["outputs_by_rank"][2][0] == [0.0, 0.0]
`,
      },
      {
        id: 'ep-asymmetric-validation',
        name: 'Unequal token counts, rectangular experts & validation',
        description: 'Supports empty/unequal ranks, d_out != d_in experts, zero capacity, and invalid expert ID or capacity errors.',
        verificationCode: `W0 = [[1.0, 2.0, 3.0], [0.0, -1.0, 1.0]]  # d_out=2, d_in=3
W1 = [[2.0, 0.0, -1.0], [1.0, 1.0, 0.0]]
weights_by_rank = [[W0], [W1]]
tokens = [
    [[1.0, 0.0, 2.0], [0.0, 3.0, -1.0]],
    [],  # empty rank
]
routes = [
    [[(1, 0.5)], [(0, 1.0)]],
    [],
]
res = expert_parallel_forward(tokens, routes, weights_by_rank, capacity_per_expert=2)
assert res["outputs_by_rank"][1] == []
assert res["outputs_by_rank"][0][0] == [0.0, 0.5]
assert res["outputs_by_rank"][0][1] == [3.0, -4.0]
assert res["send_counts"] == [[1, 1], [0, 0]]
assert res["recv_counts"] == [[1, 0], [1, 0]]

# Zero capacity drops everything cleanly
res0 = expert_parallel_forward(tokens, routes, weights_by_rank, capacity_per_expert=0)
assert res0["dropped_count"] == 2
assert res0["outputs_by_rank"][0] == [[0.0, 0.0], [0.0, 0.0]]

# Invalid expert id and negative capacity
for bad in [
    lambda: expert_parallel_forward(tokens, [[[(2, 1.0)], [(0, 1.0)]], []], weights_by_rank, 1),
    lambda: expert_parallel_forward(tokens, routes, weights_by_rank, -1),
]:
    try:
        bad()
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
`,
      },
    ],
    extensions: {
      quant: 'Dynamic cross-desk risk routing mirrors All-to-All dispatch: hard concentration limits cap exposure per desk even when signals crowd the same alpha sleeve.',
      hft: 'Skewed expert traffic causes straggler barriers just like multicast fan-in hot symbols; capacity bounds trade tail accuracy for deterministic collective latency.',
      math: 'Token routing defines a sparse bipartite graph between source positions and expert vertices; capacity enforcement truncates each right-side vertex degree to at most C.',
    },
  },
];
