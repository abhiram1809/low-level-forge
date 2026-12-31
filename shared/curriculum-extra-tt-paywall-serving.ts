import type { ProblemDefinition } from './types.ts';

export const EXTRA_TT_PAYWALL_SERVING_PROBLEMS: ProblemDefinition[] = [
  {
    id: 'pytorch-speculative-decoding',
    slug: 'pytorch-speculative-decoding',
    title: 'Speculative Decoding & Exact Token Verification',
    track: 'pytorch',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 45,
    prerequisites: ['math-online-softmax', 'pytorch-kv-cache-ring'],
    tagline: 'Draft gamma cheap tokens and verify them in one target pass with zero distribution distortion.',
    problemStatement:
      'Implement two pure-Python functions for lossless speculative decoding over a discrete vocabulary of size V. ' +
      'First, implement speculative_verify(draft_tokens, draft_probs, target_probs, uniforms). ' +
      'Here draft_tokens has length gamma (token indices in [0, V)), draft_probs has length gamma (each a length-V probability vector q_t summing to 1), ' +
      'target_probs has length gamma + 1 (each a length-V vector p_t summing to 1, where target_probs[gamma] is the bonus distribution), ' +
      'and uniforms has length gamma + 1 with values in [0, 1). ' +
      'For step t = 0..gamma-1, let x = draft_tokens[t], q = q_t[x], p = p_t[x]. ' +
      'Set acceptance probability alpha_t = min(1.0, p / q) if q > 0 (else 1.0 if p > 0 else 0.0). ' +
      'If uniforms[t] < alpha_t, accept x and continue. On the first rejection at step t, compute the residual vector ' +
      'r_t[v] = max(0.0, p_t[v] - q_t[v]), normalize by Z = sum(r_t), sample one corrected token from r_t / Z using inverse CDF with uniforms[gamma] ' +
      '(smallest index where cumulative probability > u; fall back to target_probs[t] if Z <= 1e-15), emit it, and stop immediately. ' +
      'If all gamma draft tokens are accepted, sample one bonus token from target_probs[gamma] using inverse CDF with uniforms[gamma] and emit it. ' +
      'Return {"accepted_count": int, "emitted_tokens": list[int], "rejected_at": int | None, "bonus_sampled": bool}. ' +
      'Second, implement exact_acceptance_rate(draft_probs, target_probs) computing per-step beta_t = sum_v min(q_t[v], p_t[v]), ' +
      'expected_accepted = sum_{k=1..gamma} prod_{t=0..k-1} beta_t, and expected_emitted = 1.0 + expected_accepted. ' +
      'Return {"per_step_beta": list[float], "expected_accepted": float, "expected_emitted": float}.',
    whyItMatters:
      'Autoregressive decoding is memory-bandwidth bound because generating one token reads the full model weights. ' +
      'Exact rejection sampling turns a single parallel target forward pass over gamma+1 positions into multiple mathematically lossless tokens.',
    mathFormulas: [
      {
        label: 'Acceptance probability',
        latex: String.raw`\alpha_t(x) = \min\!\left(1,\, \frac{p_t(x)}{q_t(x)}\right), \qquad \beta_t = \sum_{v=1}^{V} \min\!\big(q_t(v),\, p_t(v)\big)`,
        explanation:
          'Over-proposed tokens (q > p) are rejected just often enough to shrink their mass down to p, while under-proposed tokens are always accepted.',
      },
      {
        label: 'Normalized residual distribution',
        latex: String.raw`p'_t(v) = \frac{\max\!\big(0,\, p_t(v) - q_t(v)\big)}{Z_t}, \qquad Z_t = \sum_{w=1}^{V} \max\!\big(0,\, p_t(w) - q_t(w)\big) = 1 - \beta_t`,
        explanation:
          'The rejection probability 1 - beta_t cancels Z_t identically, restoring exactly max(0, p_t(v) - q_t(v)) so the marginal equals p_t(v).',
      },
      {
        label: 'Expected accepted draft tokens',
        latex: String.raw`\mathbb{E}[\text{accepted}] = \sum_{k=1}^{\gamma} \prod_{t=0}^{k-1} \beta_t, \qquad \mathbb{E}[\text{emitted}] = 1 + \mathbb{E}[\text{accepted}]`,
        explanation:
          'A token at depth k survives only if every preceding draft token was accepted. Constant beta reduces this to the classic geometric sum.',
      },
    ],
    scene3D: {
      type: 'tensor-strides-3d',
      title: 'Parallel Draft Verification Window',
      subtitle: 'Target logits at gamma+1 positions are evaluated together in one forward pass.',
      defaultParams: { rows: 4, cols: 5, transposed: 0, offset: 0 },
      annotations: [
        { label: 'Draft Tokens (q_t)', detail: 'gamma speculative proposals checked left-to-right', color: '#f97316' },
        { label: 'Accept / Reject Gate', detail: 'Compare uniform u_t against min(1, p_t(x) / q_t(x))', color: '#22c55e' },
        { label: 'Residual or Bonus', detail: 'Exactly one extra token from p\'_t or p_gamma', color: '#06b6d4' },
      ],
    },
    language: 'python',
    starterCode: `def _sample_cdf(probs, u):
    """Inverse-CDF sample from a probability vector using uniform u in [0, 1)."""
    raise NotImplementedError("Implement inverse-CDF sampling")


def speculative_verify(draft_tokens, draft_probs, target_probs, uniforms):
    """Verify gamma draft tokens with exact rejection sampling.

    Returns dict with keys:
      - accepted_count: int
      - emitted_tokens: list[int]
      - rejected_at: int | None
      - bonus_sampled: bool
    """
    raise NotImplementedError("Implement exact speculative verification")


def exact_acceptance_rate(draft_probs, target_probs):
    """Compute analytical per-step beta_t, expected_accepted, and expected_emitted."""
    raise NotImplementedError("Implement analytical acceptance rate")
`,
    referenceSolution: `def _sample_cdf(probs, u):
    cdf = 0.0
    last_pos = 0
    for idx, prob in enumerate(probs):
        if prob > 0.0:
            last_pos = idx
        cdf += prob
        if u < cdf:
            return idx
    return last_pos


def speculative_verify(draft_tokens, draft_probs, target_probs, uniforms):
    gamma = len(draft_tokens)
    if len(draft_probs) != gamma:
        raise ValueError("draft_probs length must match draft_tokens")
    if len(target_probs) != gamma + 1:
        raise ValueError("target_probs length must be gamma + 1")
    if len(uniforms) != gamma + 1:
        raise ValueError("uniforms length must be gamma + 1")

    emitted = []
    u_extra = uniforms[gamma]

    for t in range(gamma):
        x = draft_tokens[t]
        q_row = draft_probs[t]
        p_row = target_probs[t]
        q_val = q_row[x]
        p_val = p_row[x]

        if q_val <= 0.0:
            alpha = 1.0 if p_val > 0.0 else 0.0
        else:
            alpha = min(1.0, p_val / q_val)

        if uniforms[t] < alpha:
            emitted.append(x)
        else:
            residual = [max(0.0, p - q) for p, q in zip(p_row, q_row)]
            z = sum(residual)
            if z <= 1e-15:
                corrected = _sample_cdf(p_row, u_extra)
            else:
                normed = [r / z for r in residual]
                corrected = _sample_cdf(normed, u_extra)
            emitted.append(corrected)
            return {
                "accepted_count": t,
                "emitted_tokens": emitted,
                "rejected_at": t,
                "bonus_sampled": False,
            }

    bonus = _sample_cdf(target_probs[gamma], u_extra)
    emitted.append(bonus)
    return {
        "accepted_count": gamma,
        "emitted_tokens": emitted,
        "rejected_at": None,
        "bonus_sampled": True,
    }


def exact_acceptance_rate(draft_probs, target_probs):
    if len(target_probs) < len(draft_probs):
        raise ValueError("target_probs must have at least len(draft_probs) entries")

    per_step_beta = []
    survival = 1.0
    expected_accepted = 0.0

    for q_row, p_row in zip(draft_probs, target_probs):
        beta = sum(min(q, p) for q, p in zip(q_row, p_row))
        per_step_beta.append(beta)
        survival *= beta
        expected_accepted += survival

    return {
        "per_step_beta": per_step_beta,
        "expected_accepted": expected_accepted,
        "expected_emitted": 1.0 + expected_accepted,
    }
`,
    hints: [
      'Process draft tokens strictly left-to-right; on the first rejection at index t, discard all later draft tokens (t+1..gamma-1) immediately.',
      'Normalize max(0.0, p_t[v] - q_t[v]) by its sum Z before calling inverse-CDF with uniforms[gamma]. Notice tokens with p <= q get exactly zero residual mass.',
      'For exact_acceptance_rate, track a running survival product prod_{i=0..t} beta_i and accumulate it into expected_accepted at each step.',
    ],
    testCases: [
      {
        id: 'ttps-spec-all-accept',
        name: 'All-accept path and bonus token',
        description: 'Accept all gamma tokens when uniforms stay below alpha_t and emit bonus token from target_probs[gamma].',
        verificationCode: `
draft_tokens = [1, 2, 0]
q = [[0.2, 0.5, 0.3], [0.1, 0.2, 0.7], [0.6, 0.2, 0.2]]
p = [
    [0.2, 0.5, 0.3],
    [0.1, 0.3, 0.6],
    [0.8, 0.1, 0.1],
    [0.25, 0.5, 0.25],
]
res = speculative_verify(draft_tokens, q, p, [0.99, 0.85, 0.95, 0.60])
assert res["accepted_count"] == 3, res
assert res["emitted_tokens"] == [1, 2, 0, 1], res
assert res["rejected_at"] is None, res
assert res["bonus_sampled"] is True, res

# Empty draft window (gamma = 0) emits only the bonus token from target_probs[0].
empty = speculative_verify([], [], [[0.3, 0.7]], [0.45])
assert empty == {"accepted_count": 0, "emitted_tokens": [1], "rejected_at": None, "bonus_sampled": True}, empty
`,
      },
      {
        id: 'ttps-spec-reject-residual',
        name: 'Mid-sequence rejection and exact residual sampling',
        description: 'Reject at step 1, drop step 2, and sample strictly from normalized max(0, p_1 - q_1).',
        verificationCode: `
draft_tokens = [0, 1, 2]
q = [
    [0.4, 0.4, 0.2],
    [0.1, 0.6, 0.2, 0.1],
    [0.2, 0.2, 0.6],
]
# At step 1: p-q = [0.3, -0.4, 0.0, 0.1] -> positive residual = [0.3, 0.0, 0.0, 0.1] -> normed = [0.75, 0.0, 0.0, 0.25]
p = [
    [0.5, 0.3, 0.2],
    [0.4, 0.2, 0.2, 0.2],
    [0.1, 0.1, 0.8],
    [0.25, 0.25, 0.25, 0.25],
]
# Step 0 accepted (0.5 >= 0.4 -> alpha=1.0). Step 1 alpha = 0.2 / 0.6 = 1/3.
r_low = speculative_verify(draft_tokens, q, p, [0.9, 0.34, 0.0, 0.74])
assert r_low["accepted_count"] == 1, r_low
assert r_low["rejected_at"] == 1, r_low
assert r_low["bonus_sampled"] is False, r_low
assert r_low["emitted_tokens"] == [0, 0], r_low

r_high = speculative_verify(draft_tokens, q, p, [0.9, 0.34, 0.0, 0.76])
assert r_high["emitted_tokens"] == [0, 3], r_high

# q[x] == 0 with p[x] > 0 must accept deterministically.
edge = speculative_verify([1], [[1.0, 0.0]], [[0.3, 0.7], [0.9, 0.1]], [0.99, 0.95])
assert edge["accepted_count"] == 1 and edge["emitted_tokens"] == [1, 1], edge
`,
      },
      {
        id: 'ttps-spec-invariance-and-rate',
        name: 'Exact distribution invariance and acceptance rate',
        description: 'Prove marginal first emitted token matches target_probs[0] identically and verify analytical expected accepted count.',
        verificationCode: `
q0 = [0.50, 0.10, 0.35, 0.05]
p0 = [0.20, 0.40, 0.15, 0.25]
p_bonus = [0.25, 0.25, 0.25, 0.25]
V = len(q0)

# Integrate exactly over piecewise-constant accept/reject and residual CDF intervals.
residual = [max(0.0, p0[v] - q0[v]) for v in range(V)]
z = sum(residual)
res_norm = [r / z for r in residual]
res_intervals = []
c = 0.0
for prob in res_norm:
    if prob > 0.0:
        res_intervals.append((c + 0.5 * prob, prob))
        c += prob

marginal = [0.0] * V
for x in range(V):
    alpha = min(1.0, p0[x] / q0[x]) if q0[x] > 0 else (1.0 if p0[x] > 0 else 0.0)
    if alpha > 0.0:
        out = speculative_verify([x], [q0], [p0, p_bonus], [0.5 * alpha, 0.1])
        marginal[out["emitted_tokens"][0]] += q0[x] * alpha
    if alpha < 1.0:
        u_rej = alpha + 0.5 * (1.0 - alpha)
        for u_mid, w_res in res_intervals:
            out = speculative_verify([x], [q0], [p0, p_bonus], [u_rej, u_mid])
            marginal[out["emitted_tokens"][0]] += q0[x] * (1.0 - alpha) * w_res

for v in range(V):
    assert abs(marginal[v] - p0[v]) < 1e-12, f"v={v}: marginal={marginal[v]}, target={p0[v]}"

# Analytical acceptance rate (non-stationary + constant geometric check).
q_seq = [q0, [0.4, 0.6, 0.0, 0.0], [0.2, 0.3, 0.5, 0.0]]
p_seq = [p0, [0.5, 0.5, 0.0, 0.0], [0.3, 0.1, 0.6, 0.0], p_bonus]
stats = exact_acceptance_rate(q_seq, p_seq)
b0, b1, b2 = 0.50, 0.90, 0.80
exp_acc = b0 + b0 * b1 + b0 * b1 * b2
assert len(stats["per_step_beta"]) == 3, stats
for got, want in zip(stats["per_step_beta"], [b0, b1, b2]):
    assert abs(got - want) < 1e-12, (got, want)
assert abs(stats["expected_accepted"] - exp_acc) < 1e-12, stats
assert abs(stats["expected_emitted"] - (1.0 + exp_acc)) < 1e-12, stats

# Constant alpha check: expected_emitted = (1 - a^(gamma+1)) / (1 - a)
const_stats = exact_acceptance_rate([[0.8, 0.2]] * 4, [[0.6, 0.4]] * 5)
a = 0.8
assert abs(const_stats["expected_emitted"] - (1.0 - a**5) / (1.0 - a)) < 1e-12, const_stats
`,
      },
    ],
    extensions: {
      quant: 'Compare speculative acceptance with importance sampling: both reweight proposal density q toward target density p without biasing expectations.',
      hft: 'Model the net speedup ratio E[emitted] / (1 + gamma * c) where c is the draft-to-target latency ratio, and solve for the break-even c.',
      math: 'Prove total variation distance TV(p, q) = sum_v max(0, p(v) - q(v)) = 1 - beta, so rejection probability equals TV(p, q).',
    },
  },
  {
    id: 'pytorch-prefix-cache-radix',
    slug: 'pytorch-prefix-cache-radix',
    title: 'Prefix Cache Matching & Radix KV Reuse',
    track: 'pytorch',
    tier: 3,
    difficulty: 'advanced',
    estimatedMinutes: 35,
    prerequisites: ['pytorch-kv-cache-ring'],
    tagline: 'Share causal KV blocks across prompts using content-addressed prefix chains and safe leaf LRU eviction.',
    problemStatement:
      'Implement PrefixKVCache(capacity_blocks, block_size) in pure Python modeling content-addressed KV block reuse (as in vLLM Automatic Prefix Caching and SGLang RadixAttention). ' +
      'Only full blocks of exact length block_size are cached; trailing len(tokens) % block_size tokens remain unshared. ' +
      'Causal attention depends on every preceding token, so a block key must include its parent block ID: key = (parent_block_id, tuple(chunk_tokens)) where parent_block_id is None for block 0. ' +
      'Identical token chunks following different prefixes MUST never collide or share KV blocks. ' +
      'Implement four methods: ' +
      '(1) match_prefix(tokens) -> (matched_block_ids, matched_token_count): read-only longest consecutive full-block prefix match from the root (does not modify refcounts or LRU timestamps). ' +
      '(2) insert_and_pin(req_id, tokens) -> dict: raises ValueError if req_id is already active. Matches the longest cached prefix, computes how many new suffix blocks are needed, ' +
      'and if capacity would be exceeded, evicts eligible unpinned leaf blocks (ref_count == 0 AND zero cached children, excluding any block in the matched prefix being pinned) in strictly ascending last_access LRU order. ' +
      'Evicting a leaf detaches it from its parent, potentially making the parent an eligible leaf. ' +
      'If not enough evictable blocks exist, leave cache state completely unchanged and raise MemoryError. ' +
      'Otherwise increment a logical clock tick, increment ref_count and update last_access on matched blocks, allocate new suffix blocks (ref_count=1, updated last_access), pin the chain under req_id, and return ' +
      '{"req_id": req_id, "block_ids": list[int], "matched_tokens": int, "reused_blocks": int, "allocated_blocks": int, "tail_tokens": int}. ' +
      '(3) unpin(req_id) -> int: raises KeyError if unknown; advances the logical clock, decrements ref_count and updates last_access for every block in the request chain, and returns the count of blocks released. ' +
      '(4) stats() -> dict returning {"used_blocks": int, "capacity_blocks": int, "pinned_blocks": int, "evictable_blocks": int, "cache_hits": int, "cache_allocations": int, "evictions": int}.',
    whyItMatters:
      'System prompts, few-shot templates, and multi-turn chat histories share huge identical prefixes. ' +
      'Reusing pinned KV blocks eliminates redundant prefill compute while leaf-only LRU eviction preserves causal integrity.',
    mathFormulas: [
      {
        label: 'Causal content-addressed block key',
        latex: String.raw`k_i = \mathrm{Key}\!\big(\mathrm{id}_{i-1},\; t_{iB:(i+1)B}\big), \qquad \mathrm{id}_{-1} = \bot`,
        explanation:
          'Including the parent block identifier ensures equal token chunks under distinct prefixes map to distinct KV cache entries.',
      },
      {
        label: 'Prefix hit ratio',
        latex: String.raw`H = \frac{\sum_r \left\lfloor L_{\text{matched}}^{(r)} / B \right\rfloor}{\sum_r \left\lfloor L_{\text{prompt}}^{(r)} / B \right\rfloor}`,
        explanation:
          'Only full blocks of size B participate in shared prefix reuse; raising B reduces metadata overhead at the cost of coarser matching.',
      },
    ],
    scene3D: {
      type: 'memory-hierarchy-3d',
      title: 'Radix KV Block Pool',
      subtitle: 'Pinned parent blocks stay resident while unpinned leaf blocks rotate through LRU eviction.',
      defaultParams: { tileSize: 32, padding: 1, banks: 32 },
      annotations: [
        { label: 'Shared Root Prefix', detail: 'System prompt blocks with ref_count > 1', color: '#22c55e' },
        { label: 'Active Suffix', detail: 'Newly allocated blocks pinned by one request', color: '#f97316' },
        { label: 'Evictable Leaf', detail: 'ref_count == 0 and no cached child blocks', color: '#ef4444' },
      ],
    },
    language: 'python',
    starterCode: `class PrefixKVCache:
    """Content-addressed block-level prefix KV cache with leaf-only LRU eviction."""

    def __init__(self, capacity_blocks, block_size):
        raise NotImplementedError("Initialize cache structures")

    def match_prefix(self, tokens):
        """Return (matched_block_ids, matched_token_count) without mutating cache state."""
        raise NotImplementedError("Implement read-only prefix matching")

    def insert_and_pin(self, req_id, tokens):
        """Reuse matched prefix blocks, atomically allocate suffix blocks, and pin under req_id."""
        raise NotImplementedError("Implement atomic insert and pin")

    def unpin(self, req_id):
        """Release all blocks pinned by req_id and return the number of blocks released."""
        raise NotImplementedError("Implement unpin")

    def stats(self):
        """Return cache utilization and hit/eviction counters."""
        raise NotImplementedError("Implement cache stats")
`,
    referenceSolution: `class PrefixKVCache:
    def __init__(self, capacity_blocks, block_size):
        if capacity_blocks <= 0 or block_size <= 0:
            raise ValueError("capacity_blocks and block_size must be positive")
        self.capacity_blocks = capacity_blocks
        self.block_size = block_size
        self._next_block_id = 0
        self._tick = 0
        self._blocks = {}  # block_id -> dict
        self._key_to_block = {}  # (parent_id, token_tuple) -> block_id
        self.active_requests = {}  # req_id -> list[block_id]
        self._cache_hits = 0
        self._cache_allocations = 0
        self._evictions = 0

    def match_prefix(self, tokens):
        matched = []
        parent_id = None
        num_full = len(tokens) // self.block_size
        for idx in range(num_full):
            start = idx * self.block_size
            chunk = tuple(tokens[start : start + self.block_size])
            bid = self._key_to_block.get((parent_id, chunk))
            if bid is None:
                break
            matched.append(bid)
            parent_id = bid
        return matched, len(matched) * self.block_size

    def _plan_evictions(self, needed, protected):
        """Return victim block IDs in eviction order without mutating live cache state."""
        if needed <= 0:
            return []
        child_counts = {bid: len(node["children"]) for bid, node in self._blocks.items()}
        victims = []
        victim_set = set()

        while len(victims) < needed:
            best_bid = None
            best_access = None
            for bid, node in self._blocks.items():
                if bid in victim_set or bid in protected:
                    continue
                if node["ref_count"] == 0 and child_counts[bid] == 0:
                    acc = node["last_access"]
                    if best_bid is None or acc < best_access or (acc == best_access and bid < best_bid):
                        best_bid = bid
                        best_access = acc
            if best_bid is None:
                return None
            victims.append(best_bid)
            victim_set.add(best_bid)
            parent_id = self._blocks[best_bid]["parent_id"]
            if parent_id is not None and parent_id in child_counts:
                child_counts[parent_id] -= 1

        return victims

    def insert_and_pin(self, req_id, tokens):
        if req_id in self.active_requests:
            raise ValueError(f"Request {req_id!r} is already active")

        matched_ids, matched_tokens = self.match_prefix(tokens)
        num_full = len(tokens) // self.block_size
        missing = num_full - len(matched_ids)
        needed = len(self._blocks) + missing - self.capacity_blocks

        victims = self._plan_evictions(needed, set(matched_ids))
        if victims is None:
            raise MemoryError("PrefixKVCache capacity exhausted by pinned blocks")

        for vid in victims:
            node = self._blocks.pop(vid)
            del self._key_to_block[node["key"]]
            parent_id = node["parent_id"]
            if parent_id is not None and parent_id in self._blocks:
                self._blocks[parent_id]["children"].discard(vid)
            self._evictions += 1

        self._tick += 1
        chain = list(matched_ids)
        for bid in matched_ids:
            node = self._blocks[bid]
            node["ref_count"] += 1
            node["last_access"] = self._tick

        parent_id = matched_ids[-1] if matched_ids else None
        for idx in range(len(matched_ids), num_full):
            start = idx * self.block_size
            chunk = tuple(tokens[start : start + self.block_size])
            key = (parent_id, chunk)
            bid = self._next_block_id
            self._next_block_id += 1
            self._blocks[bid] = {
                "block_id": bid,
                "parent_id": parent_id,
                "key": key,
                "ref_count": 1,
                "children": set(),
                "last_access": self._tick,
            }
            self._key_to_block[key] = bid
            if parent_id is not None:
                self._blocks[parent_id]["children"].add(bid)
            chain.append(bid)
            parent_id = bid

        self.active_requests[req_id] = chain
        self._cache_hits += len(matched_ids)
        self._cache_allocations += missing

        return {
            "req_id": req_id,
            "block_ids": list(chain),
            "matched_tokens": matched_tokens,
            "reused_blocks": len(matched_ids),
            "allocated_blocks": missing,
            "tail_tokens": len(tokens) - num_full * self.block_size,
        }

    def unpin(self, req_id):
        if req_id not in self.active_requests:
            raise KeyError(f"Unknown active request {req_id!r}")
        chain = self.active_requests.pop(req_id)
        self._tick += 1
        for bid in chain:
            node = self._blocks[bid]
            node["ref_count"] -= 1
            node["last_access"] = self._tick
        return len(chain)

    def stats(self):
        pinned = sum(1 for node in self._blocks.values() if node["ref_count"] > 0)
        evictable = sum(
            1 for node in self._blocks.values() if node["ref_count"] == 0 and len(node["children"]) == 0
        )
        return {
            "used_blocks": len(self._blocks),
            "capacity_blocks": self.capacity_blocks,
            "pinned_blocks": pinned,
            "evictable_blocks": evictable,
            "cache_hits": self._cache_hits,
            "cache_allocations": self._cache_allocations,
            "evictions": self._evictions,
        }
`,
    hints: [
      'Key each cached block by (parent_block_id, tuple(chunk_tokens)) so identical token chunks after diverging prefixes never alias.',
      'Plan evictions before mutating refcounts or deleting blocks; protect matched_ids so you never evict the very prefix you are trying to pin.',
      'A block is evictable only when ref_count == 0 AND len(children) == 0. Evicting a leaf decrements its parent child count, unlocking cascading chain eviction.',
    ],
    testCases: [
      {
        id: 'ttps-prefix-causal-reuse',
        name: 'Causal prefix matching and partial tail handling',
        description: 'Share full matching prefixes, ignore partial tail tokens, and prevent false matches after diverging prefixes.',
        verificationCode: `
cache = PrefixKVCache(capacity_blocks=10, block_size=2)
# 5 tokens -> 2 full blocks + 1 tail token
r1 = cache.insert_and_pin("r1", [1, 2, 3, 4, 99])
assert r1["reused_blocks"] == 0 and r1["allocated_blocks"] == 2 and r1["tail_tokens"] == 1, r1

# Read-only lookup does not allocate or mutate.
ids, tok_cnt = cache.match_prefix([1, 2, 3, 4, 5, 6])
assert ids == r1["block_ids"] and tok_cnt == 4, (ids, tok_cnt)

# Diverging after block 0 must reuse block 0 only, not block 1!
r2 = cache.insert_and_pin("r2", [1, 2, 7, 8, 3, 4])
assert r2["reused_blocks"] == 1 and r2["allocated_blocks"] == 2 and r2["matched_tokens"] == 2, r2
assert r2["block_ids"][0] == r1["block_ids"][0], (r1, r2)
assert r2["block_ids"][2] != r1["block_ids"][1], "Same chunk [3,4] after different prefix must not alias!"

# Identical chunk [3,4] at root (different parent) must miss.
ids_root, tok_root = cache.match_prefix([3, 4])
assert ids_root == [] and tok_root == 0, (ids_root, tok_root)
assert cache.stats()["used_blocks"] == 4, cache.stats()
`,
      },
      {
        id: 'ttps-prefix-leaf-lru',
        name: 'Leaf-only LRU eviction and cascading release',
        description: 'Evict oldest unpinned leaf branch while keeping shared parent resident, and cascade when a chain empties.',
        verificationCode: `
cache = PrefixKVCache(capacity_blocks=4, block_size=2)
r1 = cache.insert_and_pin("r1", [1, 2, 3, 4])  # A, B
r2 = cache.insert_and_pin("r2", [1, 2, 5, 6])  # A, C
assert cache.stats()["used_blocks"] == 3

# Unpin r1 before r2 so leaf B is older (LRU) than leaf C.
assert cache.unpin("r1") == 2
assert cache.unpin("r2") == 2
assert cache.stats()["evictable_blocks"] == 2, cache.stats()  # Only leaves B and C, never parent A!

# Inserting [1, 2, 7, 8, 9, 10] reuses A and needs 2 new blocks (1 free slot -> evict 1 victim: B).
r3 = cache.insert_and_pin("r3", [1, 2, 7, 8, 9, 10])
assert r3["reused_blocks"] == 1 and r3["allocated_blocks"] == 2, r3
assert cache.match_prefix([1, 2, 3, 4])[1] == 2, "Old leaf B should be evicted, parent A preserved"
assert cache.match_prefix([1, 2, 5, 6])[1] == 4, "Newer leaf C must remain resident"
assert cache.stats()["evictions"] == 1, cache.stats()
`,
      },
      {
        id: 'ttps-prefix-oom-atomic',
        name: 'Atomic OOM protection and pinned-prefix safety',
        description: 'Raise MemoryError without mutating cache or evicting matched prefix when pinned blocks exhaust capacity.',
        verificationCode: `
cache = PrefixKVCache(capacity_blocks=2, block_size=2)
r1 = cache.insert_and_pin("r1", [10, 20, 30, 40])  # A, B (full)
try:
    cache.insert_and_pin("r2", [50, 60])
    raise AssertionError("Expected MemoryError when all blocks are pinned")
except MemoryError:
    pass
assert cache.stats()["used_blocks"] == 2 and cache.stats()["pinned_blocks"] == 2, cache.stats()

# Unpin r1: A, B become unpinned. Requesting [10, 20, 70, 80, 90, 100] matches A (must protect A!)
# Only B is evictable (1 slot freed), still short of 2 needed blocks -> must fail atomically!
cache.unpin("r1")
try:
    cache.insert_and_pin("r3", [10, 20, 70, 80, 90, 100])
    raise AssertionError("Expected MemoryError when matched prefix cannot be evicted")
except MemoryError:
    pass
# Verify A and B are both still intact and unpinned!
assert cache.match_prefix([10, 20, 30, 40])[1] == 4, "Failed insert must not evict any block"
assert cache.stats()["pinned_blocks"] == 0, cache.stats()
assert cache.stats()["evictions"] == 0, cache.stats()
`,
      },
    ],
    extensions: {
      quant: 'Compare block-level radix reuse to memoized dynamic programming tables where a state key must capture full causal path history.',
      hft: 'Analyze the tradeoff between eviction latency and hit rate when replacing an O(N) victim scan with a min-heap or doubly linked LRU list over leaves.',
      math: 'Compute expected KV memory savings when K concurrent requests share a system prompt of length S and carry independent suffixes of length U.',
    },
  },
  {
    id: 'pytorch-continuous-batching',
    slug: 'pytorch-continuous-batching',
    title: 'Iteration-Level Continuous Batching Simulator',
    track: 'pytorch',
    tier: 4,
    difficulty: 'advanced',
    estimatedMinutes: 40,
    prerequisites: ['pytorch-kv-cache-ring'],
    tagline: 'Eliminate static-batch straggler bubbles by admitting new requests on the very tick a slot finishes.',
    problemStatement:
      'Implement two pure-Python FCFS discrete-tick schedulers: simulate_static_batching(requests, max_batch_size) and simulate_continuous_batching(requests, max_batch_size). ' +
      'Each request dict is {"id": str, "arrival": int, "prefill_steps": int, "decode_steps": int} with arrival >= 0 and positive step counts. ' +
      'Sort arrivals deterministically by (arrival, original_index). If requests is empty, return zeroed metrics and empty per_request dict. ' +
      'A request needs prefill_steps ticks of prefill followed by decode_steps ticks of decode; its first token arrives at prefill_done = start + prefill_steps (ttft = prefill_done - arrival). ' +
      'In static (request-level) batching, the scheduler only forms a new batch of up to max_batch_size arrived FCFS requests when the current batch is completely empty. ' +
      'All requests in a static batch run together from batch_start until batch_end = batch_start + max(r.prefill_steps + r.decode_steps for r in batch). ' +
      'Each request is released at completion = batch_end (latency = batch_end - arrival), and wasted_slot_ticks accumulates batch_end - (batch_start + r.prefill_steps + r.decode_steps) across all requests. ' +
      'In continuous (iteration-level) batching, at the start of every tick t, admit arrived waiting FCFS requests while len(active) < max_batch_size (jumping t to the earliest remaining arrival when active is empty). ' +
      'Run 1 tick for every active request: decrement remaining_prefill (recording prefill_done = t + 1 when it hits 0), or else decrement remaining_decode (recording completion = t + 1 and removing the request immediately so its slot is free at tick t + 1). ' +
      'Continuous batching has wasted_slot_ticks = 0. ' +
      'Both functions return {"per_request": {id: {"start", "prefill_done", "completion", "ttft", "latency"}}, "makespan": int, "throughput": float, "avg_latency": float, "avg_ttft": float, "wasted_slot_ticks": int, "slot_utilization": float}, ' +
      'where throughput = len(requests) / makespan and slot_utilization = sum(prefill_steps + decode_steps) / (makespan * max_batch_size).',
    whyItMatters:
      'In real LLM traffic, decode lengths vary by orders of magnitude. ' +
      'Static batching wastes huge GPU capacity padding short sequences behind a single straggler, whereas iteration-level scheduling (Orca / vLLM) refills freed slots immediately.',
    mathFormulas: [
      {
        label: 'Static batch straggler bubble',
        latex: String.raw`W_{\text{static}} = \sum_{b} \sum_{r \in b} \Big(\max_{s \in b} L_s - L_r\Big), \qquad L_r = P_r + D_r`,
        explanation:
          'Every short request holds an idle slot until the longest request in its batch terminates.',
      },
      {
        label: 'Throughput and slot utilization',
        latex: String.raw`\text{Throughput} = \frac{N}{T_{\text{makespan}}}, \qquad U = \frac{\sum_{r=1}^{N} (P_r + D_r)}{B_{\max} \cdot T_{\text{makespan}}}`,
        explanation:
          'Under identical arrival traces and batch limit B_max, minimizing idle slots directly increases throughput and utilization.',
      },
    ],
    scene3D: {
      type: 'triton-blocks-3d',
      title: 'Batch Slot Timeline',
      subtitle: 'Short requests exit immediately in iteration-level scheduling, eliminating tail bubbles.',
      defaultParams: { numPrograms: 4, blockSize: 16, tailValid: 12 },
      annotations: [
        { label: 'Active Decode Slot', detail: 'One request executes 1 step per iteration tick', color: '#22c55e' },
        { label: 'Straggler Bubble', detail: 'Idle slot wasted waiting for longest batch member', color: '#ef4444' },
        { label: 'Immediate Refill', detail: 'Waiting FCFS request takes the freed slot at t+1', color: '#06b6d4' },
      ],
    },
    language: 'python',
    starterCode: `def simulate_static_batching(requests, max_batch_size):
    """Simulate FCFS request-level static batching."""
    raise NotImplementedError("Implement static batching simulator")


def simulate_continuous_batching(requests, max_batch_size):
    """Simulate FCFS iteration-level continuous batching."""
    raise NotImplementedError("Implement continuous batching simulator")
`,
    referenceSolution: `def _empty_result():
    return {
        "per_request": {},
        "makespan": 0,
        "throughput": 0.0,
        "avg_latency": 0.0,
        "avg_ttft": 0.0,
        "wasted_slot_ticks": 0,
        "slot_utilization": 0.0,
    }


def _sorted_requests(requests, max_batch_size):
    if max_batch_size <= 0:
        raise ValueError("max_batch_size must be positive")
    ordered = [
        {
            "id": r["id"],
            "arrival": r["arrival"],
            "prefill_steps": r["prefill_steps"],
            "decode_steps": r["decode_steps"],
            "idx": i,
        }
        for i, r in enumerate(requests)
    ]
    ordered.sort(key=lambda r: (r["arrival"], r["idx"]))
    return ordered


def _finalize(ordered, per_request, wasted_slot_ticks, max_batch_size):
    n = len(ordered)
    makespan = max(m["completion"] for m in per_request.values())
    useful = sum(r["prefill_steps"] + r["decode_steps"] for r in ordered)
    return {
        "per_request": per_request,
        "makespan": makespan,
        "throughput": n / makespan,
        "avg_latency": sum(m["latency"] for m in per_request.values()) / n,
        "avg_ttft": sum(m["ttft"] for m in per_request.values()) / n,
        "wasted_slot_ticks": wasted_slot_ticks,
        "slot_utilization": useful / (makespan * max_batch_size),
    }


def simulate_static_batching(requests, max_batch_size):
    ordered = _sorted_requests(requests, max_batch_size)
    if not ordered:
        return _empty_result()

    per_request = {}
    wasted = 0
    cursor = 0
    t = 0
    n = len(ordered)

    while cursor < n:
        if ordered[cursor]["arrival"] > t:
            t = ordered[cursor]["arrival"]
        batch = []
        while cursor < n and len(batch) < max_batch_size and ordered[cursor]["arrival"] <= t:
            batch.append(ordered[cursor])
            cursor += 1
        batch_start = t
        max_len = max(r["prefill_steps"] + r["decode_steps"] for r in batch)
        batch_end = batch_start + max_len
        for r in batch:
            prefill_done = batch_start + r["prefill_steps"]
            own_len = r["prefill_steps"] + r["decode_steps"]
            wasted += max_len - own_len
            per_request[r["id"]] = {
                "start": batch_start,
                "prefill_done": prefill_done,
                "completion": batch_end,
                "ttft": prefill_done - r["arrival"],
                "latency": batch_end - r["arrival"],
            }
        t = batch_end

    return _finalize(ordered, per_request, wasted, max_batch_size)


def simulate_continuous_batching(requests, max_batch_size):
    ordered = _sorted_requests(requests, max_batch_size)
    if not ordered:
        return _empty_result()

    per_request = {}
    active = []
    cursor = 0
    t = 0
    n = len(ordered)

    while cursor < n or active:
        if not active and ordered[cursor]["arrival"] > t:
            t = ordered[cursor]["arrival"]
        while cursor < n and len(active) < max_batch_size and ordered[cursor]["arrival"] <= t:
            r = ordered[cursor]
            cursor += 1
            active.append(
                {
                    "id": r["id"],
                    "arrival": r["arrival"],
                    "start": t,
                    "rem_prefill": r["prefill_steps"],
                    "rem_decode": r["decode_steps"],
                    "prefill_done": None,
                }
            )

        still_active = []
        for s in active:
            if s["rem_prefill"] > 0:
                s["rem_prefill"] -= 1
                if s["rem_prefill"] == 0:
                    s["prefill_done"] = t + 1
                still_active.append(s)
            else:
                s["rem_decode"] -= 1
                if s["rem_decode"] == 0:
                    completion = t + 1
                    per_request[s["id"]] = {
                        "start": s["start"],
                        "prefill_done": s["prefill_done"],
                        "completion": completion,
                        "ttft": s["prefill_done"] - s["arrival"],
                        "latency": completion - s["arrival"],
                    }
                else:
                    still_active.append(s)
        active = still_active
        t += 1

    return _finalize(ordered, per_request, 0, max_batch_size)
`,
    hints: [
      'Sort once by (arrival, original_index) so both schedulers share identical FCFS tie-breaking.',
      'In static batching, advance the clock only by max(prefill_steps + decode_steps) across the batch and add the difference for every shorter request to wasted_slot_ticks.',
      'In continuous batching, jump t directly to the next arrival when active is empty so large idle gaps execute in O(1) time.',
    ],
    testCases: [
      {
        id: 'ttps-cb-straggler',
        name: 'Heterogeneous decode lengths eliminate straggler bubble',
        description: 'Continuous batching strictly beats static batching on makespan, latency, and utilization with one long straggler.',
        verificationCode: `
reqs = [
    {"id": "long", "arrival": 0, "prefill_steps": 1, "decode_steps": 10},
    {"id": "s1", "arrival": 0, "prefill_steps": 1, "decode_steps": 2},
    {"id": "s2", "arrival": 0, "prefill_steps": 1, "decode_steps": 2},
    {"id": "s3", "arrival": 0, "prefill_steps": 1, "decode_steps": 2},
]
st = simulate_static_batching(reqs, max_batch_size=2)
cb = simulate_continuous_batching(reqs, max_batch_size=2)

assert st["makespan"] == 14 and st["wasted_slot_ticks"] == 8, st
assert cb["makespan"] == 11 and cb["wasted_slot_ticks"] == 0, cb
assert abs(st["avg_latency"] - 12.5) < 1e-12, st
assert abs(cb["avg_latency"] - 7.25) < 1e-12, cb
assert cb["throughput"] > st["throughput"], (cb, st)
assert cb["slot_utilization"] > st["slot_utilization"], (cb, st)
assert cb["per_request"]["s1"]["completion"] == 3, cb["per_request"]
assert cb["per_request"]["s2"]["start"] == 3 and cb["per_request"]["s2"]["completion"] == 6, cb["per_request"]
assert cb["per_request"]["s3"]["start"] == 6 and cb["per_request"]["s3"]["completion"] == 9, cb["per_request"]
`,
      },
      {
        id: 'ttps-cb-arrivals',
        name: 'Staggered arrivals and idle gap jumping',
        description: 'Verify FCFS ordering, idle jump behavior, and exact TTFT when requests arrive mid-batch or after idle gaps.',
        verificationCode: `
reqs = [
    {"id": "b", "arrival": 5, "prefill_steps": 2, "decode_steps": 1},
    {"id": "a", "arrival": 0, "prefill_steps": 1, "decode_steps": 3},
    {"id": "c", "arrival": 100, "prefill_steps": 2, "decode_steps": 2},
]
cb = simulate_continuous_batching(reqs, max_batch_size=1)
assert cb["per_request"]["a"] == {"start": 0, "prefill_done": 1, "completion": 4, "ttft": 1, "latency": 4}, cb
assert cb["per_request"]["b"] == {"start": 5, "prefill_done": 7, "completion": 8, "ttft": 2, "latency": 3}, cb
assert cb["per_request"]["c"] == {"start": 100, "prefill_done": 102, "completion": 104, "ttft": 2, "latency": 4}, cb
assert cb["makespan"] == 104, cb
assert abs(cb["slot_utilization"] - (11 / 104)) < 1e-12, cb
`,
      },
      {
        id: 'ttps-cb-uniform-and-empty',
        name: 'Uniform batch parity and empty input',
        description: 'When all requests match length and arrive together, static and continuous batching agree identically; empty input returns zeroes.',
        verificationCode: `
assert simulate_static_batching([], 4) == simulate_continuous_batching([], 4)
assert simulate_static_batching([], 4)["makespan"] == 0

uniform = [
    {"id": f"r{i}", "arrival": 0, "prefill_steps": 2, "decode_steps": 3}
    for i in range(4)
]
st = simulate_static_batching(uniform, max_batch_size=2)
cb = simulate_continuous_batching(uniform, max_batch_size=2)
assert st["makespan"] == cb["makespan"] == 10, (st, cb)
assert st["wasted_slot_ticks"] == 0 and cb["wasted_slot_ticks"] == 0
assert st["avg_latency"] == cb["avg_latency"] == 7.5
assert st["avg_ttft"] == cb["avg_ttft"] == 4.5
assert abs(st["slot_utilization"] - 1.0) < 1e-12
assert abs(cb["slot_utilization"] - 1.0) < 1e-12
`,
      },
    ],
    extensions: {
      quant: 'Compare static vs continuous batching to a bulk-service queue versus an M/G/c processor-sharing queue under heavy-tailed output lengths.',
      hft: 'Analyze head-of-line blocking when a single large prefill monopolizes the batch iteration versus piggybacking on decode.',
      math: 'Compute expected wasted_slot_ticks for a batch of B i.i.d. Exponential(lambda) decode lengths using order statistics.',
    },
  },
  {
    id: 'pytorch-chunked-prefill',
    slug: 'pytorch-chunked-prefill',
    title: 'Chunked Prefill Hybrid Batch Scheduler',
    track: 'pytorch',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 45,
    prerequisites: ['pytorch-continuous-batching'],
    tagline: 'Bound decode inter-token latency to 1 tick by slicing long prefills into leftover token budget.',
    problemStatement:
      'Implement simulate_chunked_prefill(requests, token_budget, max_active_seqs) in pure Python modeling a Sarathi-Serve style decode-first hybrid scheduler. ' +
      'Each request dict is {"id": str, "arrival": int, "prompt_tokens": int, "decode_tokens": int} with arrival >= 0 and positive token counts. ' +
      'Validate token_budget > 0 and max_active_seqs > 0; sort waiting requests by (arrival, original_index). ' +
      'Maintain disjoint queues: waiting, prefilling (already started, remaining_prompt > 0), and decoding (prefill finished, remaining_decode > 0). ' +
      'At each tick t starting at 0: ' +
      '(1) If prefilling and decoding are empty and no waiting request has arrived yet, jump t to the next arrival (stop when all complete). ' +
      '(2) Phase 1 (decode-first priority): allocate 1 token to every request in decoding (up to remaining_budget in FIFO order). ' +
      '(3) Phase 2 (chunked prefill): using leftover remaining_budget, first advance existing prefilling requests in order with chunk = min(remaining_budget, remaining_prompt). ' +
      'Then while remaining_budget > 0 and len(decoding) + len(prefilling) < max_active_seqs and the next waiting request has arrival <= t, admit it to prefilling and give it min(remaining_budget, remaining_prompt) tokens. ' +
      '(4) Record tick trace {"tick", "decode_tokens", "prefill_tokens", "total_tokens", "active_seqs"}. ' +
      '(5) End-of-tick transitions at timestamp t + 1: decode requests with remaining_decode == 0 complete (completion = t + 1, latency = t + 1 - arrival). ' +
      'Prefill requests with remaining_prompt == 0 emit token 0 (prefill_done = t + 1, ttft = t + 1 - arrival, token_times = [t + 1]) and move to decoding; each subsequent decode step appends t + 1 to token_times. ' +
      'ITLs are consecutive differences token_times[i] - token_times[i-1]. ' +
      'Return {"per_request": {id: {"prefill_done", "completion", "ttft", "latency", "max_itl", "itls", "prefill_chunks"}}, "ticks": list[dict], "makespan": int, "max_decode_itl": int, "budget_violations": int, "peak_tokens_per_tick": int, "token_utilization": float}.',
    whyItMatters:
      'Mixing a 4k-token prompt directly into a decode batch spikes latency for every concurrent user. ' +
      'Chunked prefill caps tokens per forward pass, keeping decode iterations smooth and memory bandwidth balanced with compute.',
    mathFormulas: [
      {
        label: 'Per-tick token budget invariant',
        latex: String.raw`|\mathcal{D}_t| + \sum_{r \in \mathcal{P}_t} c_{r,t} \le B_{\text{tok}}, \qquad |\mathcal{D}_t| + |\mathcal{P}_t| \le S_{\max}`,
        explanation:
          'Active decoders claim 1 token each first; prefill chunks consume only the residual token budget without exceeding max_active_seqs.',
      },
      {
        label: 'Inter-token latency bound',
        latex: String.raw`\mathrm{ITL}_r(i) = \tau_{r,i} - \tau_{r,i-1} = 1 \quad \text{whenever } |\mathcal{D}_t| \le B_{\text{tok}}`,
        explanation:
          'Because decode has strict priority over prefill chunks, an arriving long prompt introduces zero decode stalls.',
      },
    ],
    scene3D: {
      type: 'triton-blocks-3d',
      title: 'Hybrid Decode + Prefill Token Budget',
      subtitle: 'Fixed 1-token decode slots reserve headroom while long prompts stream in capped chunks.',
      defaultParams: { numPrograms: 4, blockSize: 16, tailValid: 16 },
      annotations: [
        { label: 'Decode-First Reservation', detail: '1 token allocated per active decoder every tick', color: '#22c55e' },
        { label: 'Prefill Chunk Slice', detail: 'Residual budget drains waiting prompt tokens', color: '#f97316' },
        { label: 'Budget Ceiling', detail: 'Hard cap keeps iteration time predictable', color: '#06b6d4' },
      ],
    },
    language: 'python',
    starterCode: `def simulate_chunked_prefill(requests, token_budget, max_active_seqs):
    """Simulate decode-first hybrid chunked prefill scheduling."""
    raise NotImplementedError("Implement chunked prefill scheduler")
`,
    referenceSolution: `def simulate_chunked_prefill(requests, token_budget, max_active_seqs):
    if token_budget <= 0 or max_active_seqs <= 0:
        raise ValueError("token_budget and max_active_seqs must be positive")
    if not requests:
        return {
            "per_request": {},
            "ticks": [],
            "makespan": 0,
            "max_decode_itl": 0,
            "budget_violations": 0,
            "peak_tokens_per_tick": 0,
            "token_utilization": 0.0,
        }

    ordered = sorted(
        (
            {
                "id": r["id"],
                "arrival": r["arrival"],
                "prompt_tokens": r["prompt_tokens"],
                "decode_tokens": r["decode_tokens"],
                "rem_prompt": r["prompt_tokens"],
                "rem_decode": r["decode_tokens"],
                "prefill_done": None,
                "token_times": [],
                "prefill_chunks": 0,
                "idx": i,
            }
            for i, r in enumerate(requests)
        ),
        key=lambda r: (r["arrival"], r["idx"]),
    )

    waiting_idx = 0
    prefilling = []
    decoding = []
    per_request = {}
    ticks = []
    budget_violations = 0
    peak_tokens = 0
    total_tokens_sum = 0
    t = 0
    n = len(ordered)

    while waiting_idx < n or prefilling or decoding:
        if not prefilling and not decoding and ordered[waiting_idx]["arrival"] > t:
            t = ordered[waiting_idx]["arrival"]

        rem_budget = token_budget
        tick_decode = 0
        tick_prefill = 0

        # Phase 1: Decode-first priority (1 token per active decoding sequence).
        served_decode_ids = set()
        for req in decoding:
            if rem_budget <= 0:
                break
            req["rem_decode"] -= 1
            req["token_times"].append(t + 1)
            served_decode_ids.add(req["id"])
            rem_budget -= 1
            tick_decode += 1

        # Phase 2: Continue partially-prefilled requests in order.
        for req in prefilling:
            if rem_budget <= 0:
                break
            chunk = min(rem_budget, req["rem_prompt"])
            req["rem_prompt"] -= chunk
            req["prefill_chunks"] += 1
            rem_budget -= chunk
            tick_prefill += chunk

        # Admit new waiting requests if budget and sequence capacity remain.
        while (
            rem_budget > 0
            and len(decoding) + len(prefilling) < max_active_seqs
            and waiting_idx < n
            and ordered[waiting_idx]["arrival"] <= t
        ):
            req = ordered[waiting_idx]
            waiting_idx += 1
            chunk = min(rem_budget, req["rem_prompt"])
            req["rem_prompt"] -= chunk
            req["prefill_chunks"] += 1
            rem_budget -= chunk
            tick_prefill += chunk
            prefilling.append(req)

        tick_total = tick_decode + tick_prefill
        active_seqs = len(decoding) + len(prefilling)
        if tick_total > token_budget:
            budget_violations += 1
        if tick_total > peak_tokens:
            peak_tokens = tick_total
        total_tokens_sum += tick_total

        ticks.append(
            {
                "tick": t,
                "decode_tokens": tick_decode,
                "prefill_tokens": tick_prefill,
                "total_tokens": tick_total,
                "active_seqs": active_seqs,
            }
        )

        # End-of-tick state transitions at timestamp t + 1.
        next_decoding = []
        for req in decoding:
            if req["id"] in served_decode_ids and req["rem_decode"] == 0:
                completion = t + 1
                times = req["token_times"]
                itls = [times[i] - times[i - 1] for i in range(1, len(times))]
                per_request[req["id"]] = {
                    "prefill_done": req["prefill_done"],
                    "completion": completion,
                    "ttft": req["prefill_done"] - req["arrival"],
                    "latency": completion - req["arrival"],
                    "max_itl": max(itls) if itls else 0,
                    "itls": itls,
                    "prefill_chunks": req["prefill_chunks"],
                }
            else:
                next_decoding.append(req)

        next_prefilling = []
        for req in prefilling:
            if req["rem_prompt"] == 0:
                req["prefill_done"] = t + 1
                req["token_times"] = [t + 1]
                next_decoding.append(req)
            else:
                next_prefilling.append(req)

        decoding = next_decoding
        prefilling = next_prefilling
        t += 1

    makespan = max(m["completion"] for m in per_request.values())
    max_decode_itl = max(m["max_itl"] for m in per_request.values())

    return {
        "per_request": per_request,
        "ticks": ticks,
        "makespan": makespan,
        "max_decode_itl": max_decode_itl,
        "budget_violations": budget_violations,
        "peak_tokens_per_tick": peak_tokens,
        "token_utilization": total_tokens_sum / (makespan * token_budget),
    }
`,
    hints: [
      'Process Phase 1 (active decode) completely before touching prefilling or waiting requests so decoders never wait behind a prompt.',
      'Continue existing partially-prefilled requests before admitting new ones to minimize TTFT and KV residency time.',
      'Transition finished prefills into decoding only at the END of the tick (t + 1) so the first decode step occurs on tick t + 1 with ITL = 1.',
    ],
    testCases: [
      {
        id: 'ttps-chunk-zero-stall',
        name: 'Zero decode stalls while a long prompt prefills',
        description: 'Active decoders keep ITL == 1 on every tick while a 20-token prompt streams in chunks.',
        verificationCode: `
reqs = [
    {"id": "d1", "arrival": 0, "prompt_tokens": 2, "decode_tokens": 6},
    {"id": "d2", "arrival": 0, "prompt_tokens": 2, "decode_tokens": 6},
    {"id": "big", "arrival": 1, "prompt_tokens": 20, "decode_tokens": 2},
]
res = simulate_chunked_prefill(reqs, token_budget=6, max_active_seqs=3)

assert res["budget_violations"] == 0, res
assert res["peak_tokens_per_tick"] == 6, res
assert res["max_decode_itl"] == 1, f"Decoders stalled! {res}"
assert all(t["total_tokens"] <= 6 for t in res["ticks"]), res["ticks"]

# d1 and d2 finish prefill at t=1 (chunk 2 each), then big starts at t=1 with budget 6 - 2 = 4.
# big receives 4 prefill tokens/tick across ticks 1, 2, 3, 4, 5 -> 5 chunks, prefill_done = 6!
big = res["per_request"]["big"]
assert big["prefill_chunks"] == 5 and big["prefill_done"] == 6 and big["ttft"] == 5, big
assert res["per_request"]["d1"]["itls"] == [1] * 6, res["per_request"]["d1"]
assert res["per_request"]["d2"]["itls"] == [1] * 6, res["per_request"]["d2"]
`,
      },
      {
        id: 'ttps-chunk-seq-cap',
        name: 'Enforces max_active_seqs alongside token_budget',
        description: 'Never admits a new waiting sequence while active_seqs == max_active_seqs even with spare token budget.',
        verificationCode: `
reqs = [
    {"id": "a", "arrival": 0, "prompt_tokens": 2, "decode_tokens": 4},
    {"id": "b", "arrival": 0, "prompt_tokens": 2, "decode_tokens": 4},
    {"id": "c", "arrival": 0, "prompt_tokens": 3, "decode_tokens": 1},
]
res = simulate_chunked_prefill(reqs, token_budget=16, max_active_seqs=2)
assert res["budget_violations"] == 0
assert all(t["active_seqs"] <= 2 for t in res["ticks"]), res["ticks"]
# a and b prefill at tick 0 -> decode ticks 1,2,3,4 -> complete at 5. c starts at tick 5!
assert res["per_request"]["a"]["completion"] == 5
assert res["per_request"]["b"]["completion"] == 5
assert res["per_request"]["c"]["prefill_done"] == 6 and res["per_request"]["c"]["completion"] == 7, res["per_request"]["c"]
assert res["max_decode_itl"] == 1
`,
      },
      {
        id: 'ttps-chunk-multi-prefill-and-empty',
        name: 'Chained partial prefills and idle gaps',
        description: 'Verify a single tick can finish one partial prefill and spend remaining budget on the next request.',
        verificationCode: `
assert simulate_chunked_prefill([], 8, 4)["makespan"] == 0

reqs = [
    {"id": "p1", "arrival": 10, "prompt_tokens": 5, "decode_tokens": 1},
    {"id": "p2", "arrival": 10, "prompt_tokens": 4, "decode_tokens": 1},
]
res = simulate_chunked_prefill(reqs, token_budget=4, max_active_seqs=2)
# Tick 10: p1 gets 4 (1 left).
# Tick 11: p1 gets 1 (finishes prefill at 12!), p2 gets 3 (1 left).
# Tick 12: p1 decodes 1 (completes at 13), p2 gets 1 (finishes prefill at 13).
# Tick 13: p2 decodes 1 (completes at 14).
assert res["per_request"]["p1"]["prefill_done"] == 12 and res["per_request"]["p1"]["completion"] == 13, res
assert res["per_request"]["p1"]["prefill_chunks"] == 2
assert res["per_request"]["p2"]["prefill_done"] == 13 and res["per_request"]["p2"]["completion"] == 14, res
assert res["per_request"]["p2"]["prefill_chunks"] == 2
assert res["makespan"] == 14 and res["max_decode_itl"] == 1
assert res["budget_violations"] == 0
`,
      },
    ],
    extensions: {
      quant: 'Compare chunked prefill to time-sliced order execution where a large block trade is TWAP-sliced to avoid disturbing latency-sensitive quotes.',
      hft: 'Model nonlinear GPU step time T(k) = alpha + beta * k to compute the optimal token_budget balancing throughput and p99 ITL.',
      math: 'Compute exact TTFT overhead when a prompt of length P shares a budget B with d persistent decoders.',
    },
  },
  {
    id: 'pytorch-disaggregated-serving',
    slug: 'pytorch-disaggregated-serving',
    title: 'Disaggregated Prefill & Decode Serving Simulator',
    track: 'pytorch',
    tier: 5,
    difficulty: 'frontier',
    estimatedMinutes: 45,
    prerequisites: ['pytorch-continuous-batching', 'pytorch-kv-cache-ring'],
    tagline: 'Decouple compute-bound prefill pools from memory-bound decode pools connected by KV-cache links.',
    problemStatement:
      'Implement simulate_disaggregated_serving(requests, num_prefill_workers, num_decode_workers, prefill_tps, decode_tps, kv_bytes_per_token, link_bytes_per_ms, ttft_slo_ms=None, tpot_slo_ms=None) in pure Python using heapq. ' +
      'Each request dict is {"id": str, "arrival_ms": float, "prompt_tokens": int, "output_tokens": int}. ' +
      'All worker counts and rates must be positive (kv_bytes_per_token >= 0). ' +
      'Stage 1 (Prefill Pool): maintain a min-heap of num_prefill_workers free timestamps initialized to 0.0. ' +
      'Dispatch requests in FCFS order (arrival_ms, original_index). For each request: ' +
      'prefill_start_ms = max(arrival_ms, pop(prefill_heap)), prefill_ms = (prompt_tokens / prefill_tps) * 1000.0, ' +
      'prefill_end_ms = prefill_start_ms + prefill_ms, push prefill_end_ms back. ' +
      'Stage 2 (KV Transfer): transfer_ms = (prompt_tokens * kv_bytes_per_token) / link_bytes_per_ms, kv_ready_ms = prefill_end_ms + transfer_ms. ' +
      'Stage 3 (Decode Pool): maintain a min-heap of num_decode_workers free timestamps initialized to 0.0. ' +
      'Dispatch requests to the decode pool in ascending (kv_ready_ms, original_index) order: ' +
      'decode_start_ms = max(kv_ready_ms, pop(decode_heap)), decode_ms = (output_tokens / decode_tps) * 1000.0, ' +
      'decode_end_ms = decode_start_ms + decode_ms, push decode_end_ms back. ' +
      'Per-request metrics: prefill_queue_ms = prefill_start_ms - arrival_ms, decode_queue_ms = decode_start_ms - kv_ready_ms, ' +
      'ttft_ms = decode_start_ms - arrival_ms, tpot_ms = (decode_ms / output_tokens if output_tokens > 0 else 0.0), ' +
      'total_ms = decode_end_ms - arrival_ms, and slo_met is True iff ttft_ms <= ttft_slo_ms (if given) and tpot_ms <= tpot_slo_ms (if given). ' +
      'Return {"per_request": dict, "makespan_ms": float, "prefill_utilization": float, "decode_utilization": float, "avg_ttft_ms": float, "avg_tpot_ms": float, "avg_transfer_ms": float, "avg_total_ms": float, "slo_attainment": float}, ' +
      'where prefill_utilization = sum(prefill_ms) / (num_prefill_workers * makespan_ms) and similarly for decode_utilization.',
    whyItMatters:
      'Prefill is compute-bound (large GEMMs) while decode is memory-bandwidth bound (small GEMVs + KV reads). ' +
      'Separating them onto independently scaled pools prevents prefill bursts from violating decode TPOT SLOs, trading off KV-cache network transfer latency.',
    mathFormulas: [
      {
        label: 'End-to-end disaggregated TTFT decomposition',
        latex: String.raw`\mathrm{TTFT} = \underbrace{q_P}_{\text{prefill queue}} + \underbrace{\frac{1000\,P}{r_P}}_{\text{prefill compute}} + \underbrace{\frac{P \cdot b_{\text{KV}}}{B_{\text{link}}}}_{\text{KV transfer}} + \underbrace{q_D}_{\text{decode queue}}`,
        explanation:
          'Disaggregation replaces colocated interference with explicit KV transfer delay and independent queueing at each pool.',
      },
      {
        label: 'Pool utilization and TPOT identity',
        latex: String.raw`\mathrm{TPOT} = \frac{1000}{r_D}, \qquad U_P = \frac{\sum_i t_{P,i}}{N_P \cdot T_{\max}}, \qquad U_D = \frac{\sum_i t_{D,i}}{N_D \cdot T_{\max}}`,
        explanation:
          'Balanced serving keeps both pool utilizations high; imbalance pinpoints whether to scale prefill or decode workers.',
      },
    ],
    scene3D: {
      type: 'memory-hierarchy-3d',
      title: 'Disaggregated Prefill -> KV Link -> Decode',
      subtitle: 'Independent GPU pools communicate KV tensors over high-bandwidth RDMA / NVLink fabrics.',
      defaultParams: { tileSize: 32, padding: 1, banks: 32 },
      annotations: [
        { label: 'Prefill Pool (Compute)', detail: 'Scales with prompt tokens and prefill_tps', color: '#f97316' },
        { label: 'KV Transfer Fabric', detail: 'Latency scales with prompt_tokens * kv_bytes / link_bw', color: '#06b6d4' },
        { label: 'Decode Pool (Bandwidth)', detail: 'Independent queue protects TPOT SLO', color: '#22c55e' },
      ],
    },
    language: 'python',
    starterCode: `import heapq


def simulate_disaggregated_serving(
    requests,
    num_prefill_workers,
    num_decode_workers,
    prefill_tps,
    decode_tps,
    kv_bytes_per_token,
    link_bytes_per_ms,
    ttft_slo_ms=None,
    tpot_slo_ms=None,
):
    """Simulate a prefill pool -> KV transfer -> decode pool serving pipeline."""
    raise NotImplementedError("Implement disaggregated serving simulator")
`,
    referenceSolution: `import heapq


def simulate_disaggregated_serving(
    requests,
    num_prefill_workers,
    num_decode_workers,
    prefill_tps,
    decode_tps,
    kv_bytes_per_token,
    link_bytes_per_ms,
    ttft_slo_ms=None,
    tpot_slo_ms=None,
):
    if num_prefill_workers <= 0 or num_decode_workers <= 0:
        raise ValueError("Worker counts must be positive")
    if prefill_tps <= 0 or decode_tps <= 0 or link_bytes_per_ms <= 0:
        raise ValueError("Throughput and link bandwidth must be positive")
    if kv_bytes_per_token < 0:
        raise ValueError("kv_bytes_per_token must be non-negative")

    if not requests:
        return {
            "per_request": {},
            "makespan_ms": 0.0,
            "prefill_utilization": 0.0,
            "decode_utilization": 0.0,
            "avg_ttft_ms": 0.0,
            "avg_tpot_ms": 0.0,
            "avg_transfer_ms": 0.0,
            "avg_total_ms": 0.0,
            "slo_attainment": 1.0,
        }

    indexed = sorted(
        ((r["arrival_ms"], i, r) for i, r in enumerate(requests)),
        key=lambda item: (item[0], item[1]),
    )

    prefill_heap = [0.0] * num_prefill_workers
    staged = []
    total_prefill_ms = 0.0

    for arrival_ms, orig_idx, r in indexed:
        p_free = heapq.heappop(prefill_heap)
        prefill_start = max(float(arrival_ms), p_free)
        prefill_ms = (r["prompt_tokens"] / prefill_tps) * 1000.0
        prefill_end = prefill_start + prefill_ms
        heapq.heappush(prefill_heap, prefill_end)
        total_prefill_ms += prefill_ms

        transfer_ms = (r["prompt_tokens"] * kv_bytes_per_token) / link_bytes_per_ms
        kv_ready = prefill_end + transfer_ms
        staged.append(
            {
                "id": r["id"],
                "orig_idx": orig_idx,
                "arrival_ms": float(arrival_ms),
                "output_tokens": r["output_tokens"],
                "prefill_start_ms": prefill_start,
                "prefill_end_ms": prefill_end,
                "transfer_ms": transfer_ms,
                "kv_ready_ms": kv_ready,
            }
        )

    staged.sort(key=lambda s: (s["kv_ready_ms"], s["orig_idx"]))
    decode_heap = [0.0] * num_decode_workers
    per_request = {}
    total_decode_ms = 0.0
    slo_hits = 0

    for s in staged:
        d_free = heapq.heappop(decode_heap)
        decode_start = max(s["kv_ready_ms"], d_free)
        decode_ms = (s["output_tokens"] / decode_tps) * 1000.0
        decode_end = decode_start + decode_ms
        heapq.heappush(decode_heap, decode_end)
        total_decode_ms += decode_ms

        ttft_ms = decode_start - s["arrival_ms"]
        tpot_ms = (decode_ms / s["output_tokens"]) if s["output_tokens"] > 0 else 0.0
        total_ms = decode_end - s["arrival_ms"]

        slo_met = (ttft_slo_ms is None or ttft_ms <= ttft_slo_ms) and (
            tpot_slo_ms is None or tpot_ms <= tpot_slo_ms
        )
        if slo_met:
            slo_hits += 1

        per_request[s["id"]] = {
            "prefill_start_ms": s["prefill_start_ms"],
            "prefill_end_ms": s["prefill_end_ms"],
            "kv_ready_ms": s["kv_ready_ms"],
            "decode_start_ms": decode_start,
            "decode_end_ms": decode_end,
            "transfer_ms": s["transfer_ms"],
            "prefill_queue_ms": s["prefill_start_ms"] - s["arrival_ms"],
            "decode_queue_ms": decode_start - s["kv_ready_ms"],
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "total_ms": total_ms,
            "slo_met": slo_met,
        }

    n = len(per_request)
    makespan_ms = max(m["decode_end_ms"] for m in per_request.values())
    return {
        "per_request": per_request,
        "makespan_ms": makespan_ms,
        "prefill_utilization": (total_prefill_ms / (num_prefill_workers * makespan_ms)) if makespan_ms > 0 else 0.0,
        "decode_utilization": (total_decode_ms / (num_decode_workers * makespan_ms)) if makespan_ms > 0 else 0.0,
        "avg_ttft_ms": sum(m["ttft_ms"] for m in per_request.values()) / n,
        "avg_tpot_ms": sum(m["tpot_ms"] for m in per_request.values()) / n,
        "avg_transfer_ms": sum(m["transfer_ms"] for m in per_request.values()) / n,
        "avg_total_ms": sum(m["total_ms"] for m in per_request.values()) / n,
        "slo_attainment": slo_hits / n,
    }
`,
    hints: [
      'Convert tokens per second to milliseconds via (tokens / tps) * 1000.0 so all timestamps share milliseconds.',
      'Re-sort requests by (kv_ready_ms, original_index) before dispatching to the decode min-heap because shorter prompts can overtake longer ones during prefill and KV transfer.',
      'Verify the identity total_ms == ttft_ms + tpot_ms * output_tokens on every request.',
    ],
    testCases: [
      {
        id: 'ttps-disagg-single-pipeline',
        name: 'Exact single-request latency decomposition',
        description: 'Verify prefill compute, KV transfer delay, decode compute, TTFT, TPOT, and total latency match exact formulas.',
        verificationCode: `
reqs = [{"id": "r1", "arrival_ms": 10.0, "prompt_tokens": 1000, "output_tokens": 50}]
res = simulate_disaggregated_serving(
    reqs,
    num_prefill_workers=1,
    num_decode_workers=1,
    prefill_tps=10000.0,       # 100 ms prefill
    decode_tps=100.0,          # 500 ms decode (10 ms/tok)
    kv_bytes_per_token=4096,
    link_bytes_per_ms=1024000, # 4.0 ms transfer
    ttft_slo_ms=110.0,
    tpot_slo_ms=12.0,
)
m = res["per_request"]["r1"]
assert abs(m["prefill_end_ms"] - 110.0) < 1e-9, m
assert abs(m["transfer_ms"] - 4.0) < 1e-9, m
assert abs(m["kv_ready_ms"] - 114.0) < 1e-9, m
assert abs(m["ttft_ms"] - 104.0) < 1e-9, m
assert abs(m["tpot_ms"] - 10.0) < 1e-9, m
assert abs(m["total_ms"] - 604.0) < 1e-9, m
assert m["slo_met"] is True and res["slo_attainment"] == 1.0, res
assert abs(res["makespan_ms"] - 614.0) < 1e-9, res
assert abs(res["prefill_utilization"] - (100.0 / 614.0)) < 1e-9, res
assert abs(res["decode_utilization"] - (500.0 / 614.0)) < 1e-9, res
`,
      },
      {
        id: 'ttps-disagg-overtake-and-queue',
        name: 'Independent pools allow short-prompt overtake',
        description: 'A shorter prompt completing prefill+transfer earlier enters the decode pool before an earlier long prompt.',
        verificationCode: `
reqs = [
    {"id": "long", "arrival_ms": 0.0, "prompt_tokens": 2000, "output_tokens": 20},
    {"id": "short", "arrival_ms": 5.0, "prompt_tokens": 200, "output_tokens": 10},
]
res = simulate_disaggregated_serving(
    reqs,
    num_prefill_workers=2,
    num_decode_workers=1,
    prefill_tps=10000.0,       # long: 200 ms, short: 20 ms
    decode_tps=100.0,          # long: 200 ms, short: 100 ms
    kv_bytes_per_token=1000,
    link_bytes_per_ms=100000,  # long: 20 ms (ready 220), short: 2 ms (ready 27)
    ttft_slo_ms=50.0,
    tpot_slo_ms=10.0,
)
s = res["per_request"]["short"]
l = res["per_request"]["long"]
# short finishes prefill at 25, kv_ready 27, decodes [27, 127].
assert abs(s["kv_ready_ms"] - 27.0) < 1e-9, s
assert abs(s["decode_queue_ms"] - 0.0) < 1e-9, s
assert abs(s["decode_end_ms"] - 127.0) < 1e-9, s
assert s["slo_met"] is True, s
# long is ready at 220 (decode worker already free since 127 -> no queue wait!).
assert abs(l["kv_ready_ms"] - 220.0) < 1e-9, l
assert abs(l["decode_queue_ms"] - 0.0) < 1e-9, l
assert abs(l["ttft_ms"] - 220.0) < 1e-9, l
assert l["slo_met"] is False, l
assert abs(res["slo_attainment"] - 0.5) < 1e-9, res
`,
      },
      {
        id: 'ttps-disagg-decode-congestion-and-empty',
        name: 'Decode pool queueing and empty input handling',
        description: 'Verify decode queueing delay accumulates accurately when concurrent KV arrivals exceed num_decode_workers.',
        verificationCode: `
empty = simulate_disaggregated_serving([], 2, 2, 1000.0, 100.0, 1024, 1024.0)
assert empty["makespan_ms"] == 0.0 and empty["slo_attainment"] == 1.0, empty

reqs = [
    {"id": f"q{i}", "arrival_ms": 0.0, "prompt_tokens": 100, "output_tokens": 20}
    for i in range(3)
]
res = simulate_disaggregated_serving(
    reqs,
    num_prefill_workers=3,
    num_decode_workers=1,
    prefill_tps=1000.0,       # 100 ms each, all finish at 100 ms
    decode_tps=200.0,         # 100 ms each on 1 worker
    kv_bytes_per_token=1000,
    link_bytes_per_ms=10000,  # 10 ms transfer -> all kv_ready at 110 ms
)
assert abs(res["per_request"]["q0"]["decode_queue_ms"] - 0.0) < 1e-9
assert abs(res["per_request"]["q1"]["decode_queue_ms"] - 100.0) < 1e-9
assert abs(res["per_request"]["q2"]["decode_queue_ms"] - 200.0) < 1e-9
assert abs(res["per_request"]["q2"]["ttft_ms"] - 310.0) < 1e-9
assert abs(res["per_request"]["q2"]["total_ms"] - 410.0) < 1e-9
assert abs(res["makespan_ms"] - 410.0) < 1e-9
assert abs(res["decode_utilization"] - (300.0 / 410.0)) < 1e-9
`,
      },
    ],
    extensions: {
      quant: 'Model the two-stage system as a tandem Jackson network and compute the prefill-to-decode worker ratio P:D minimizing total $/token under SLO constraints.',
      hft: 'Compare eager KV push right after each layer versus bulk post-prefill transfer using a Cut-Through pipelining delay bound.',
      math: 'Find the maximum kv_bytes_per_token before transfer delay exceeds the colocated decode interference penalty you tried to eliminate.',
    },
  },
];
