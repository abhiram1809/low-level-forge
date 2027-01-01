import type { ProblemLearningGuide } from './types.ts';

export const GUIDES_PYTORCH_INFERENCE: Record<string, ProblemLearningGuide> = {
  'pytorch-speculative-decoding': {
    problemId: 'pytorch-speculative-decoding',
    intuition: {
      hookTitle: 'Why Checking 4 Draft Tokens Costs Almost the Same Time as Generating 1',
      newbieAssumption:
        'You\'d naturally think: "If a big 70B LLM takes 30 ms to generate 1 token, then checking 4 guessed tokens must take 4 × 30 ms = 120 ms — so guessing ahead can\'t save time! And if a tiny model guesses wrong, wouldn\'t it ruin the big model\'s quality?"',
      whatActuallyHappens:
        'Generating 1 token from a 70B model in 16-bit precision forces the GPU to drag ~140 GB of weights from slow HBM memory into compute cores just to multiply them by a single vector. Reading memory is vastly slower than doing math, so the GPU\'s compute cores sit over 99% idle waiting for bytes to arrive. When you hand the big model 4 guessed tokens (plus the prompt boundary) all at once, it drags that exact same 140 GB of weights from HBM once and multiplies them against all 5 positions in parallel—so verifying 4 tokens costs nearly the same ~30 ms as generating 1. A standard decode loop cannot magically do this alone because each token depends on the previous one unless a tiny fast draft model proposes candidates ahead of time.',
      howTheTrickWorks:
        'Look at step 1 where draft q_1 = [0.1, 0.6, 0.3] proposes token 1 while target wants p_1 = [0.4, 0.2, 0.4]. Case A (Naive — always trust the draft): emit token 1 whenever the draft guesses it, outputting token 1 60% of the time instead of 20% and wrecking output quality. Case B (Exact rejection sampling): accept draft token 1 with probability min(1, p[1]/q[1]) = min(1, 0.2/0.6) = 1/3, so its accepted rate is 0.6 × 1/3 = 0.2. On the reject branch (probability Z = 1 − (0.1+0.2+0.3) = 0.4), throw away all later draft tokens and resample from max(0, p−q)/Z = [0.3, 0.0, 0.1]/0.4 = [0.75, 0.0, 0.25]. Total output odds are token 0: 0.1 + 0.4×0.75 = 0.4, token 1: 0.2, token 2: 0.3 + 0.4×0.25 = 0.4 — identically equal to target_probs! Payoff: 0% quality loss while emitting ~2–3× more tokens per big-model HBM read (used in vLLM, TensorRT-LLM, and SGLang).',
      mentalModelSteps: [
        'Walk draft tokens left-to-right; for each token x, compute its acceptance probability min(1, p_t[x] / q_t[x]).',
        'If uniform u_t falls below that probability, keep x and advance to the next draft step.',
        'At the very first rejection, throw away all later draft tokens, normalize max(0, p_t - q_t), sample one corrected token with u_extra, and stop immediately.',
        'If every draft token is accepted, sample one bonus token from target_probs[gamma] using u_extra.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: mid-sequence rejection and residual correction',
        kind: 'core',
        input: `speculative_verify(
  draft_tokens=[0, 1],
  draft_probs=[[0.4, 0.4, 0.2], [0.1, 0.6, 0.3]],
  target_probs=[
    [0.5, 0.3, 0.2],
    [0.4, 0.2, 0.4],
    [0.2, 0.5, 0.3],
  ],
  uniforms=[0.9, 0.5, 0.70]
)`,
        output: `{
  "accepted_count": 1,
  "emitted_tokens": [0, 0],
  "rejected_at": 1,
  "bonus_sampled": False
}`,
        explanation:
          'At step 0, draft token 0 has p/q = 0.5/0.4 = 1.25, so alpha_0 = min(1.0, 1.25) = 1.0. Since 0.9 < 1.0, token 0 is accepted. At step 1, draft token 1 has alpha_1 = min(1.0, 0.2/0.6) = 1/3 ≈ 0.333, and 0.5 >= 0.333 rejects it. The positive residual is max(0, p_1 - q_1) = [0.3, 0.0, 0.1] with Z = 0.4, giving normalized [0.75, 0.0, 0.25]. Inverse-CDF at u_extra = 0.70 picks token 0 (since 0.70 < 0.75). Using u_extra = 0.80 instead would pick token 2.',
      },
      {
        title: 'Example 2 — Edge case: all draft tokens accepted plus bonus token',
        kind: 'edge_case',
        input: `speculative_verify(
  draft_tokens=[1, 2],
  draft_probs=[[0.2, 0.5, 0.3], [0.1, 0.2, 0.7]],
  target_probs=[
    [0.2, 0.5, 0.3],
    [0.1, 0.3, 0.6],
    [0.25, 0.5, 0.25],
  ],
  uniforms=[0.99, 0.80, 0.60]
)`,
        output: `{
  "accepted_count": 2,
  "emitted_tokens": [1, 2, 1],
  "rejected_at": None,
  "bonus_sampled": True
}`,
        explanation:
          'Step 0 has alpha_0 = 0.5/0.5 = 1.0 (0.99 < 1.0 accepts token 1). Step 1 has alpha_1 = 0.6/0.7 ≈ 0.857 (0.80 < 0.857 accepts token 2). Because all gamma = 2 draft tokens survived, we sample one bonus token from target_probs[2] = [0.25, 0.5, 0.25] using u_extra = 0.60: the CDF is [0.25, 0.75, 1.0], so token 1 is emitted.',
      },
      {
        title: 'Example 3 — Analytical acceptance rate over a 2-step window',
        kind: 'core',
        input: `exact_acceptance_rate(
  draft_probs=[[0.4, 0.4, 0.2], [0.1, 0.6, 0.3]],
  target_probs=[
    [0.5, 0.3, 0.2],
    [0.4, 0.2, 0.4],
    [0.2, 0.5, 0.3],
  ]
)`,
        output: `{
  "per_step_beta": [0.9, 0.6],
  "expected_accepted": 1.44,
  "expected_emitted": 2.44
}`,
        explanation:
          'Per-step overlap beta_t = sum(min(q, p)): step 0 gives 0.4 + 0.3 + 0.2 = 0.9; step 1 gives 0.1 + 0.2 + 0.3 = 0.6. Step 0 survives with probability 0.9 and step 1 only if step 0 also survived (0.9 * 0.6 = 0.54). So expected_accepted = 0.9 + 0.54 = 1.44, and adding the guaranteed corrected/bonus token yields 2.44.',
      },
    ],
    thinkAbout:
      'What should happen when the draft model assigns q_t[x] == 0.0 to a proposed token—how do you avoid dividing by zero, and when should it accept versus reject?',
  },

  'pytorch-prefix-cache-radix': {
    problemId: 'pytorch-prefix-cache-radix',
    intuition: {
      hookTitle: 'Why Caching Raw Token Chunks Silently Corrupts LLM Attention',
      newbieAssumption:
        'You\'d naturally think: "If two requests both contain the tokens [30, 40], just look up [30, 40] in a regular dict to reuse its cached Key/Value vectors — and when cache memory fills up, evict the oldest block!"',
      whatActuallyHappens:
        'Inside a causal Transformer, a token\'s Key and Value (KV) vectors depend on every token that appeared before it—not just the tokens inside its own chunk. That means [30, 40] after [10, 20] produces completely different KV numbers than [30, 40] after [70, 80] or at the start of a prompt, so reusing a raw chunk lookup silently feeds corrupted memory into attention. On top of that, blind LRU eviction deletes whichever block was touched longest ago—even if it is a shared root block that active requests or child branches still depend on. Without an explicit prefix tree tracking causal ancestry and pin counts, a serving engine either recomputes identical system prompts from scratch on every turn or crashes on dangling parent references.',
      howTheTrickWorks:
        'Suppose block_size = 2 and r1 inserts [10, 20, 30, 40] (blocks 0 and 1), then r2 sends [10, 20, 70, 80, 30, 40]. Case A (Naive chunk dict + blind LRU): dict[[30, 40]] hits block 1 from r1, injecting attention vectors computed after [10, 20] into a prompt preceded by [70, 80] — wrong output! Worse, at capacity 3 with shared root 0 and leaves 1 and 2, blind LRU sees block 0 was inserted first and evicts it out from under both leaves. Case B (Causal parent-chained key + leaf-only LRU): key every block by (parent_block_id, tuple(chunk_tokens)). r2 reuses block 0 ([10, 20]), allocates block 2 ([70, 80]) under parent 0, and misses on (2, (30, 40)) because block 1 lives under parent 0 — allocating safe block 3 instead. During eviction at capacity 3, block 0 still has children so it is skipped and only oldest unpinned leaf 1 is removed. Payoff: zero cross-prefix corruption, no broken parent chains, and up to 50–90% less redundant prefill compute on repeated system prompts and agent histories (vLLM APC, SGLang RadixAttention).',
      mentalModelSteps: [
        'Split the token sequence into full chunks of size block_size (ignoring any shorter leftover tail).',
        'Key every cached block by (parent_block_id, tuple(chunk_tokens)) so identical chunks after different prefixes never collide.',
        'Before evicting anything, compute the victim list among unpinned leaf blocks (ref_count == 0 and no cached children) in oldest-first LRU order, protecting the matched prefix.',
        'Only after confirming enough victims exist should you evict them, bump ref_counts on reused blocks, and allocate new suffix blocks.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: causal prefix reuse and non-aliasing',
        kind: 'core',
        input: `cache = PrefixKVCache(capacity_blocks=6, block_size=2)
r1 = cache.insert_and_pin("r1", [10, 20, 30, 40, 99])
m1 = cache.match_prefix([10, 20, 30, 40, 50])
r2 = cache.insert_and_pin("r2", [10, 20, 70, 80, 30, 40])
m2 = cache.match_prefix([30, 40])`,
        output: `r1 = {"req_id": "r1", "block_ids": [0, 1], "matched_tokens": 0, "reused_blocks": 0, "allocated_blocks": 2, "tail_tokens": 1}
m1 = ([0, 1], 4)
r2 = {"req_id": "r2", "block_ids": [0, 2, 3], "matched_tokens": 2, "reused_blocks": 1, "allocated_blocks": 2, "tail_tokens": 0}
m2 = ([], 0)`,
        explanation:
          'r1 has 5 tokens with block_size=2, so [10, 20] and [30, 40] become blocks 0 and 1 while trailing token 99 stays unshared (tail_tokens=1). Read-only match_prefix finds both full blocks without mutating state. When r2 diverges at [70, 80], it reuses block 0 only; its later [30, 40] gets a fresh block ID (3) because its parent is block 2 rather than block 0. Likewise, [30, 40] at the root (parent=None) misses completely.',
      },
      {
        title: 'Example 2 — Edge case: leaf-only LRU eviction protects shared parent',
        kind: 'edge_case',
        input: `cache = PrefixKVCache(capacity_blocks=3, block_size=2)
cache.insert_and_pin("r1", [1, 2, 3, 4])  # blocks 0, 1
cache.insert_and_pin("r2", [1, 2, 5, 6])  # reuses 0, adds block 2
cache.unpin("r1")                         # leaf 1 becomes oldest unpinned
cache.unpin("r2")                         # leaf 2 is newer than leaf 1
r3 = cache.insert_and_pin("r3", [1, 2, 7, 8])`,
        output: `r3 = {"req_id": "r3", "block_ids": [0, 3], "matched_tokens": 2, "reused_blocks": 1, "allocated_blocks": 1, "tail_tokens": 0}
cache.match_prefix([1, 2, 3, 4]) -> ([0], 2)
cache.match_prefix([1, 2, 5, 6]) -> ([0, 2], 4)
cache.stats() -> {"used_blocks": 3, "capacity_blocks": 3, "pinned_blocks": 2, "evictable_blocks": 1, "cache_hits": 2, "cache_allocations": 4, "evictions": 1}`,
        explanation:
          'All 3 slots are occupied by shared root block 0 and leaves 1 and 2. Even though block 0 has ref_count == 0 after both unpins, it still has children and cannot be evicted. r1 was unpinned first, so leaf 1 has the smaller last_access timestamp and is evicted to make room for new block 3—leaving parent 0 and newer leaf 2 completely intact.',
      },
    ],
    thinkAbout:
      'If a new request matches an unpinned prefix block and still runs out of capacity, what must happen so the cache neither evicts its own matched prefix nor ends up half-deleted?',
  },

  'pytorch-continuous-batching': {
    problemId: 'pytorch-continuous-batching',
    intuition: {
      hookTitle: 'Why One Slow User Freezes 31 Finished Users in Static Batching',
      newbieAssumption:
        'You\'d naturally think: "To keep a GPU busy, group a batch of requests together, run them all until the batch finishes, then pull in the next batch — just like training a neural network!"',
      whatActuallyHappens:
        'During training, every sequence in a batch is padded to the same length and finishes in lockstep. In live LLM serving, one user asks for a 2-word reply while another asks for a 2,000-word essay, and new requests keep arriving mid-flight. Because PyTorch just runs whatever tensor batch you hand it for a single forward step, a naive batch-level loop holds every finished slot locked behind the longest straggler—dragging dead padding tokens through HBM memory bandwidth or leaving queued users waiting at zero throughput. To avoid that bubble, scheduling has to move down from the whole-request level to every single token iteration.',
      howTheTrickWorks:
        'Run 3 requests arriving at tick 0 with max_batch_size = 2: long (1 prefill + 4 decode = 5 ticks), s1 (1 + 1 = 2 ticks), and s2 (1 + 1 = 2 ticks). Case A (Static batching): batch 1 locks long and s1 together from tick 0 to tick 5. s1 finishes at tick 2, yet its slot sits dead for ticks 2, 3, and 4 (3 wasted slot-ticks) while s2 waits until tick 5 and finishes at tick 7. Result: makespan 7, throughput 3/7 ≈ 0.43 req/tick, slot utilization 9/14 ≈ 64.3%. Case B (Iteration-level continuous batching): check for finished requests after every single tick and refill freed slots immediately. When s1 finishes at tick 2, s2 enters at tick 2 and finishes at tick 4 alongside long finishing at tick 5. Result: makespan drops from 7 to 5, wasted slot-ticks drop from 3 to 0, throughput rises +40% (0.60 req/tick), and utilization hits 90%. Payoff: Orca/vLLM-style continuous batching eliminates straggler bubbles on the exact same GPU hardware.',
      mentalModelSteps: [
        'Sort requests once by (arrival, original_index) so both schedulers share identical FCFS order.',
        'For static batching, group up to max_batch_size arrived requests and hold every slot until the longest request in that batch finishes.',
        'For continuous batching, refill open slots up to max_batch_size at the start of every tick (jumping straight to the next arrival when idle).',
        'Advance every active request by 1 tick (prefill before decode), freeing any completed slot immediately for the next tick.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: straggler bubble eliminated',
        kind: 'core',
        input: `requests = [
  {"id": "long", "arrival": 0, "prefill_steps": 1, "decode_steps": 4},
  {"id": "s1", "arrival": 0, "prefill_steps": 1, "decode_steps": 1},
  {"id": "s2", "arrival": 0, "prefill_steps": 1, "decode_steps": 1},
]
max_batch_size = 2`,
        output: `simulate_static_batching(requests, 2):
{
  "per_request": {
    "long": {"start": 0, "prefill_done": 1, "completion": 5, "ttft": 1, "latency": 5},
    "s1":   {"start": 0, "prefill_done": 1, "completion": 5, "ttft": 1, "latency": 5},
    "s2":   {"start": 5, "prefill_done": 6, "completion": 7, "ttft": 6, "latency": 7}
  },
  "makespan": 7, "throughput": 0.42857142857142855,
  "avg_latency": 5.666666666666667, "avg_ttft": 2.6666666666666665,
  "wasted_slot_ticks": 3, "slot_utilization": 0.6428571428571429
}

simulate_continuous_batching(requests, 2):
{
  "per_request": {
    "s1":   {"start": 0, "prefill_done": 1, "completion": 2, "ttft": 1, "latency": 2},
    "s2":   {"start": 2, "prefill_done": 3, "completion": 4, "ttft": 3, "latency": 4},
    "long": {"start": 0, "prefill_done": 1, "completion": 5, "ttft": 1, "latency": 5}
  },
  "makespan": 5, "throughput": 0.6,
  "avg_latency": 3.6666666666666665, "avg_ttft": 1.6666666666666667,
  "wasted_slot_ticks": 0, "slot_utilization": 0.9
}`,
        explanation:
          'Static batching pairs long (length 5) with s1 (length 2), leaving s1\'s slot idle for 3 ticks before s2 can even start at tick 5 (makespan 7). Continuous batching frees s1 at tick 2 and immediately admits s2, cutting makespan from 7 to 5, eliminating all 3 wasted slot ticks, and raising slot utilization from 9/14 ≈ 0.643 to 9/10 = 0.9.',
      },
      {
        title: 'Example 2 — Edge case: staggered arrivals with an idle gap',
        kind: 'edge_case',
        input: `simulate_continuous_batching(
  requests=[
    {"id": "a", "arrival": 0, "prefill_steps": 1, "decode_steps": 2},
    {"id": "b", "arrival": 10, "prefill_steps": 2, "decode_steps": 1},
  ],
  max_batch_size=1
)`,
        output: `{
  "per_request": {
    "a": {"start": 0, "prefill_done": 1, "completion": 3, "ttft": 1, "latency": 3},
    "b": {"start": 10, "prefill_done": 12, "completion": 13, "ttft": 2, "latency": 3}
  },
  "makespan": 13,
  "throughput": 0.15384615384615385,
  "avg_latency": 3.0,
  "avg_ttft": 1.5,
  "wasted_slot_ticks": 0,
  "slot_utilization": 0.46153846153846156
}`,
        explanation:
          'Request a finishes at tick 3, leaving the scheduler idle until b arrives at tick 10. Jumping t directly to 10 avoids stepping through empty ticks, keeps b\'s TTFT equal to its own prefill time (2), and measures utilization over the full wall-clock makespan of 13 (6 useful ticks / 13 ≈ 0.462).',
      },
    ],
    thinkAbout:
      'If two requests arrive at the exact same tick in shuffled input order, what guarantees both schedulers admit them in the same FCFS order?',
  },

  'pytorch-chunked-prefill': {
    problemId: 'pytorch-chunked-prefill',
    intuition: {
      hookTitle: 'Why One Long Prompt Freezes Every Active User\'s Token Stream',
      newbieAssumption:
        'You\'d naturally think: "Once continuous batching refills open slots every step, just run every newly arrived prompt in full on the very next step so the new user gets their first token as fast as possible!"',
      whatActuallyHappens:
        'Processing a 4,000-token prompt (prefill) multiplies thousands of tokens through every layer at once, keeping the GPU busy for hundreds of milliseconds. Generating 1 next token for an active user (decode) takes only a tiny fraction of that—but if you throw the whole 4,000-token prompt into the same forward pass, every already-streaming user freezes until that giant prefill finishes, spiking inter-token latency (ITL). Worse, step durations swing wildly between 1-token decode passes and massive prefill passes, wrecking predictable streaming. A GPU only runs whatever flat batch of tokens you hand it, so the scheduler itself has to cap tokens per tick and slice long prompts across multiple steps.',
      howTheTrickWorks:
        'Use token_budget = 4 and max_active_seqs = 2 with active decoder d (decoding on ticks 1, 2, 3) and a 6-token prompt p arriving at tick 1. Case A (Naive unchunked prefill): cram all 6 prompt tokens of p onto tick 1 alongside d\'s 1 decode token — blowing past the 4-token budget (7 tokens in one step) and stalling d\'s token rhythm while the GPU chews through the entire prompt at once. Case B (Decode-first chunked prefill): reserve 1 token for every active decoder first (d takes 1 slot on tick 1 and tick 2), then spend only the leftover 4 − 1 = 3 tokens slicing p into two 3-token chunks across ticks 1 and 2 before both decode together on tick 3. Result: budget_violations = 0, peak tokens = 4, and d\'s max_decode_itl stays locked at 1 tick with zero stalls! Payoff: Sarathi-Serve and vLLM piggyback compute-heavy prefill slices onto memory-bound decode passes, keeping P99 ITL flat while boosting GPU utilization.',
      mentalModelSteps: [
        'Keep waiting, prefilling, and decoding queues separate, jumping t to the next arrival when nothing is active.',
        'Phase 1 (decode-first): give 1 token to each active decoding request first so decoders never stall.',
        'Phase 2 (chunked prefill): spend remaining token_budget finishing existing partial prefills, then admit waiting requests while under max_active_seqs.',
        'At the end of the tick (t + 1), retire finished decodes and promote finished prefills into decoding with token_times = [t + 1].',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: decode-first priority with zero stalls',
        kind: 'core',
        input: `simulate_chunked_prefill(
  requests=[
    {"id": "d", "arrival": 0, "prompt_tokens": 2, "decode_tokens": 3},
    {"id": "p", "arrival": 1, "prompt_tokens": 6, "decode_tokens": 1},
  ],
  token_budget=4,
  max_active_seqs=2
)`,
        output: `{
  "per_request": {
    "d": {"prefill_done": 1, "completion": 4, "ttft": 1, "latency": 4, "max_itl": 1, "itls": [1, 1, 1], "prefill_chunks": 1},
    "p": {"prefill_done": 3, "completion": 4, "ttft": 2, "latency": 3, "max_itl": 1, "itls": [1], "prefill_chunks": 2}
  },
  "ticks": [
    {"tick": 0, "decode_tokens": 0, "prefill_tokens": 2, "total_tokens": 2, "active_seqs": 1},
    {"tick": 1, "decode_tokens": 1, "prefill_tokens": 3, "total_tokens": 4, "active_seqs": 2},
    {"tick": 2, "decode_tokens": 1, "prefill_tokens": 3, "total_tokens": 4, "active_seqs": 2},
    {"tick": 3, "decode_tokens": 2, "prefill_tokens": 0, "total_tokens": 2, "active_seqs": 2}
  ],
  "makespan": 4, "max_decode_itl": 1, "budget_violations": 0,
  "peak_tokens_per_tick": 4, "token_utilization": 0.75
}`,
        explanation:
          'At tick 0, d completes its 2-token prefill and enters decoding at t=1. When 6-token prompt p arrives at tick 1, d reserves 1 token first, leaving 3 tokens for p on tick 1 and 3 more on tick 2 (2 chunks, prefill_done=3). Both decode together on tick 3, keeping max_decode_itl at 1 across the entire run with 12 useful tokens / (4 * 4) = 0.75 utilization.',
      },
      {
        title: 'Example 2 — Edge case: max_active_seqs blocks admission despite spare budget',
        kind: 'edge_case',
        input: `simulate_chunked_prefill(
  requests=[
    {"id": "a", "arrival": 0, "prompt_tokens": 2, "decode_tokens": 2},
    {"id": "b", "arrival": 0, "prompt_tokens": 2, "decode_tokens": 2},
    {"id": "c", "arrival": 0, "prompt_tokens": 3, "decode_tokens": 1},
  ],
  token_budget=16,
  max_active_seqs=2
)`,
        output: `{
  "per_request": {
    "a": {"prefill_done": 1, "completion": 3, "ttft": 1, "latency": 3, "max_itl": 1, "itls": [1, 1], "prefill_chunks": 1},
    "b": {"prefill_done": 1, "completion": 3, "ttft": 1, "latency": 3, "max_itl": 1, "itls": [1, 1], "prefill_chunks": 1},
    "c": {"prefill_done": 4, "completion": 5, "ttft": 4, "latency": 5, "max_itl": 1, "itls": [1], "prefill_chunks": 1}
  },
  "ticks": [
    {"tick": 0, "decode_tokens": 0, "prefill_tokens": 4, "total_tokens": 4, "active_seqs": 2},
    {"tick": 1, "decode_tokens": 2, "prefill_tokens": 0, "total_tokens": 2, "active_seqs": 2},
    {"tick": 2, "decode_tokens": 2, "prefill_tokens": 0, "total_tokens": 2, "active_seqs": 2},
    {"tick": 3, "decode_tokens": 0, "prefill_tokens": 3, "total_tokens": 3, "active_seqs": 1},
    {"tick": 4, "decode_tokens": 1, "prefill_tokens": 0, "total_tokens": 1, "active_seqs": 1}
  ],
  "makespan": 5, "max_decode_itl": 1, "budget_violations": 0,
  "peak_tokens_per_tick": 4, "token_utilization": 0.15
}`,
        explanation:
          'Even though 12 tokens of budget are idle at tick 0, a and b already occupy both sequence slots (max_active_seqs=2). Request c must wait until a and b finish decoding at end of tick 2 (completion=3), finally starting its prefill on tick 3.',
      },
    ],
    thinkAbout:
      'If an already-prefilling request finishes mid-tick with token budget left over, should the remaining budget stay unused until next tick or immediately advance the next waiting request?',
  },

  'pytorch-disaggregated-serving': {
    problemId: 'pytorch-disaggregated-serving',
    intuition: {
      hookTitle: 'Why Running Prefill and Decode on the Same GPU Hurts Both',
      newbieAssumption:
        'You\'d naturally think: "Why split GPUs into two separate pools and pay extra network delay to copy KV caches over a wire? Keeping prefill and decode on every GPU avoids transfer time altogether!"',
      whatActuallyHappens:
        'Prefill and decode bottleneck completely different hardware units on a GPU. Prefill multiplies hundreds or thousands of prompt tokens at once—it is compute-bound and saturates Tensor Cores. Decode multiplies one token per user against huge model weights and KV caches—it is memory-bandwidth bound and leaves Tensor Cores mostly idle. Sharing one GPU forces the two phases to fight each other: long prefills delay active decoders (spiking TPOT), while huge decode KV caches squeeze memory left for prefill batches (spiking TTFT). Because a single chip cannot reshape its compute-to-bandwidth ratio, you can only scale both phases independently by splitting them onto separate GPU pools and shipping the finished KV cache over NVLink or RDMA.',
      howTheTrickWorks:
        'Compare long (arrives 0 ms, 2,000 prompt tokens) and short (arrives 5 ms, 200 prompt tokens) with 2 prefill workers (10,000 tok/s), 1 decode worker (100 tok/s), 1 KB/tok KV cache, and a 100 KB/ms link (TTFT SLO = 50 ms). Case A (Co-located / strict arrival order): long hogs the shared worker from 0 ms to 200+ ms, blocking short well past its 50 ms TTFT deadline even though short only needs 20 ms of prefill compute. Case B (Disaggregated pools + kv_ready_ms queue): long runs on prefill worker 0 (0→200 ms) and transfers 2,000 KB in 20 ms (kv_ready = 220 ms), while short runs on worker 1 (5→25 ms) and transfers 200 KB in just 2 ms (kv_ready = 27 ms). Re-sorting by kv_ready_ms lets short jump ahead into the decode worker at 27 ms—hitting TTFT = 22 ms (SLO met!) and finishing by 127 ms. Payoff: DistServe and Splitwise pay a tiny, predictable KV transfer (2 ms here) to isolate TTFT from TPOT interference and size each pool independently for much higher SLO goodput per GPU.',
      mentalModelSteps: [
        'Use a min-heap of prefill worker free times to schedule incoming requests in FCFS (arrival_ms, original_index) order.',
        'Add KV transfer time (prompt_tokens * kv_bytes_per_token) / link_bytes_per_ms to get each request\'s kv_ready_ms.',
        'Re-sort staged requests by (kv_ready_ms, original_index) so short prompts can overtake long ones into the decode pool.',
        'Dispatch to a second min-heap of decode workers, then compute TTFT, TPOT, total latency, utilization, and SLO attainment.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: exact single-request latency decomposition',
        kind: 'core',
        input: `simulate_disaggregated_serving(
  requests=[{"id": "r1", "arrival_ms": 0.0, "prompt_tokens": 1000, "output_tokens": 30}],
  num_prefill_workers=1,
  num_decode_workers=1,
  prefill_tps=10000.0,
  decode_tps=80.0,
  kv_bytes_per_token=5000,
  link_bytes_per_ms=200000,
  ttft_slo_ms=130.0,
  tpot_slo_ms=15.0
)`,
        output: `{
  "per_request": {
    "r1": {
      "prefill_start_ms": 0.0, "prefill_end_ms": 100.0,
      "kv_ready_ms": 125.0, "decode_start_ms": 125.0, "decode_end_ms": 500.0,
      "transfer_ms": 25.0, "prefill_queue_ms": 0.0, "decode_queue_ms": 0.0,
      "ttft_ms": 125.0, "tpot_ms": 12.5, "total_ms": 500.0, "slo_met": True
    }
  },
  "makespan_ms": 500.0, "prefill_utilization": 0.2, "decode_utilization": 0.75,
  "avg_ttft_ms": 125.0, "avg_tpot_ms": 12.5, "avg_transfer_ms": 25.0,
  "avg_total_ms": 500.0, "slo_attainment": 1.0
}`,
        explanation:
          'Prefill takes (1000 / 10000) * 1000 = 100 ms, KV transfer adds (1000 * 5000) / 200000 = 25 ms (so TTFT = 125 ms <= 130 ms), and decode takes (30 / 80) * 1000 = 375 ms (TPOT = 12.5 ms/tok <= 15 ms). Total latency is 125 + 375 = 500 ms, giving prefill utilization 100/500 = 0.2 and decode utilization 375/500 = 0.75.',
      },
      {
        title: 'Example 2 — Edge case: short prompt overtakes an earlier long prompt',
        kind: 'edge_case',
        input: `simulate_disaggregated_serving(
  requests=[
    {"id": "long", "arrival_ms": 0.0, "prompt_tokens": 2000, "output_tokens": 20},
    {"id": "short", "arrival_ms": 5.0, "prompt_tokens": 200, "output_tokens": 10},
  ],
  num_prefill_workers=2,
  num_decode_workers=1,
  prefill_tps=10000.0,
  decode_tps=100.0,
  kv_bytes_per_token=1000,
  link_bytes_per_ms=100000,
  ttft_slo_ms=50.0,
  tpot_slo_ms=10.0
)`,
        output: `{
  "per_request": {
    "short": {
      "prefill_start_ms": 5.0, "prefill_end_ms": 25.0, "kv_ready_ms": 27.0,
      "decode_start_ms": 27.0, "decode_end_ms": 127.0, "transfer_ms": 2.0,
      "prefill_queue_ms": 0.0, "decode_queue_ms": 0.0,
      "ttft_ms": 22.0, "tpot_ms": 10.0, "total_ms": 122.0, "slo_met": True
    },
    "long": {
      "prefill_start_ms": 0.0, "prefill_end_ms": 200.0, "kv_ready_ms": 220.0,
      "decode_start_ms": 220.0, "decode_end_ms": 420.0, "transfer_ms": 20.0,
      "prefill_queue_ms": 0.0, "decode_queue_ms": 0.0,
      "ttft_ms": 220.0, "tpot_ms": 10.0, "total_ms": 420.0, "slo_met": False
    }
  },
  "makespan_ms": 420.0, "prefill_utilization": 0.2619047619047619,
  "decode_utilization": 0.7142857142857143, "avg_ttft_ms": 121.0,
  "avg_tpot_ms": 10.0, "avg_transfer_ms": 11.0, "avg_total_ms": 271.0,
  "slo_attainment": 0.5
}`,
        explanation:
          'Although long arrived first at 0 ms, it takes 200 ms to prefill and 20 ms to transfer (kv_ready = 220 ms). Because there are 2 prefill workers, short finishes at 25 ms and transfers in 2 ms (kv_ready = 27 ms), entering the decode worker first, finishing by 127 ms, and meeting its 50 ms TTFT SLO while long misses it.',
      },
    ],
    thinkAbout:
      'What happens when a request asks for output_tokens == 0—how should tpot_ms avoid dividing by zero, and how do you break ties when two requests finish KV transfer at the exact same millisecond?',
  },

  'pytorch-token-sampling': {
    problemId: 'pytorch-token-sampling',
    intuition: {
      hookTitle: 'Why Raw exp(logit) Crashes With NaN — And Why Top-k vs Top-p Order Changes the Token',
      newbieAssumption:
        'You\'d naturally think: "Turning an LLM\'s final scores (logits) into a token is trivial: divide by temperature, compute exp(x) / sum(exp(x)), drop weak choices, and draw a random index!"',
      whatActuallyHappens:
        'A Transformer\'s final linear layer outputs unbounded floats—logits routinely drift past 100 or 1,000. In float64, exp(710) overflows to inf (float32 overflows at exp(89)!), so inf / inf turns silently into NaN and poisons the entire decode loop. At temperature = 0.0 (greedy decoding), dividing logits / 0.0 divides by zero. Even after softmax succeeds, skipping renormalization between filters or swapping top-p ahead of top-k changes the surviving support and breaks exact parity with production engines like vLLM, TensorRT-LLM, and Hugging Face Transformers.',
      howTheTrickWorks:
        'Take raw probs [0.4, 0.3, 0.2, 0.1] (from log logits), temperature = 1.0, top_k = 3, top_p = 0.7 — and also consider huge logits [1000.0, 1001.0]. Case A (Naive): exp(1001.0) overflows to inf -> NaN; and skipping renormalization after dropping index 3 leaves probs [0.4, 0.3, 0.2, 0.0] summing to 0.9, so any draw u = 0.95 falls past the end of the CDF or distorts top_p. Case B (Shift-max + exact filter pipeline): subtract max(scaled) before exp() so [1000, 1001] becomes [-1, 0] (outputs stay safely inside (0, 1] with identical ratios). Short-circuit temperature == 0.0 to one-hot at the lowest-index argmax. Otherwise apply top_k = 3 and renormalize to [4/9, 3/9, 2/9, 0.0]; then keep the minimal top_p = 0.7 prefix (4/9 ≈ 0.444 < 0.7, 7/9 ≈ 0.778 >= 0.7 -> indices 0 and 1 only) and renormalize to [4/7, 3/7, 0.0, 0.0]. Inverse-CDF sends u = 0.5 to token 0 and u = 0.6 to token 1. Payoff: zero NaNs or ZeroDivisionErrors at any logit scale and deterministic, reproducible sampling identical across evals and serving engines.',
      mentalModelSteps: [
        'Validate arguments first; if temperature == 0.0, immediately return a one-hot vector at the lowest-index argmax.',
        'Divide logits by temperature, subtract max(scaled) for overflow safety, exponentiate, and normalize to probabilities.',
        'Apply top-k (ranking by (-logits[i], i)) and renormalize, then keep the minimal top-p prefix whose cumulative mass reaches >= top_p and renormalize again.',
        'For sample_token, walk indices 0..V-1 summing probabilities and return the first index where u < cdf.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: combined top-k, top-p, and inverse-CDF draw',
        kind: 'core',
        input: `logits = [math.log(0.4), math.log(0.3), math.log(0.2), math.log(0.1)]
probs = filtered_sampling_probs(logits, temperature=1.0, top_k=3, top_p=0.7)
t0 = sample_token(logits, u=0.5, temperature=1.0, top_k=3, top_p=0.7)
t1 = sample_token(logits, u=0.6, temperature=1.0, top_k=3, top_p=0.7)`,
        output: `probs = [0.5714285714285714, 0.42857142857142855, 0.0, 0.0]  # exact: [4/7, 3/7, 0.0, 0.0]
t0 = 0
t1 = 1`,
        explanation:
          'Softmax recovers [0.4, 0.3, 0.2, 0.1]. Applying top_k=3 drops index 3 and renormalizes to [4/9, 3/9, 2/9, 0.0]. Next, top_p=0.7 accumulates 4/9 ≈ 0.444 (< 0.7), then adds 3/9 to reach 7/9 ≈ 0.778 (>= 0.7) and stops—keeping indices 0 and 1 only. Renormalizing gives [4/7, 3/7, 0.0, 0.0]. Since 4/7 ≈ 0.571, u = 0.5 lands on token 0 while u = 0.6 lands on token 1.',
      },
      {
        title: 'Example 2 — Edge case: greedy limit (T = 0) with a logit tie',
        kind: 'edge_case',
        input: `probs = filtered_sampling_probs([2.0, 5.0, 5.0, 1.0], temperature=0.0, top_k=1, top_p=0.5)
tok = sample_token([2.0, 5.0, 5.0, 1.0], u=0.99, temperature=0.0, top_k=1, top_p=0.5)`,
        output: `probs = [0.0, 1.0, 0.0, 0.0]
tok = 1`,
        explanation:
          'At temperature == 0.0 we never divide by zero. Instead we return a deterministic one-hot distribution at the maximum logit, breaking the tie between indices 1 and 2 in favor of the lower index (1). Any u in [0, 1) therefore returns token 1.',
      },
    ],
    thinkAbout:
      'What happens if top_p is smaller than the single most probable token (say top_p=0.1 when token 0 has probability 0.99), or if raw logits are huge like [1000.0, 1001.0]?',
  },

  'pytorch-groupwise-int4-quant': {
    problemId: 'pytorch-groupwise-int4-quant',
    intuition: {
      hookTitle: 'Why Packing 2 Weights Into 1 Byte Makes LLM Decode Nearly 4× Faster',
      newbieAssumption:
        'You\'d naturally think: "Shrinking weights from 16-bit floats to 4-bit integers only saves disk space and VRAM — why would throwing away 12 bits per number make token generation faster?"',
      whatActuallyHappens:
        'During single-batch LLM decode, the GPU is not waiting on arithmetic—it is waiting on reading weight matrices out of slow HBM memory into compute cores. In 16-bit BF16, a 70B model drags ~140 GB across the memory bus for every single output token. Packing two 4-bit integers (nibbles) into every single uint8 byte shrinks that memory read from ~140 GB down to ~38 GB (including tiny per-group metadata), so the exact same GPU generates tokens nearly 3.7× faster without faster clocks or extra compute cores. A single scale for the whole tensor doesn\'t work, though, because one large outlier weight stretches the 16 integer buckets so wide that normal small weights collapse onto the same value and wreck accuracy.',
      howTheTrickWorks:
        'Take normal weights [0.0, 15.0, 3.0, 7.0] sharing a layer with one outlier 150.0 in another group. Case A (Per-tensor INT4): one global range [0, 150] gives scale = 150/15 = 10.0, crushing 3.0 -> 0 (0.0) and 7.0 -> 1 (10.0) — up to 100% error! Worse, storing one 4-bit number per uint8 byte wastes half the memory bus (8 bits/weight). Case B (Groupwise INT4 + nibble packing): give each contiguous group its own FP16 scale and 4-bit zero-point (expanding [w_min, w_max] to include 0.0). For [0.0, 15.0, 3.0, 7.0], scale = 1.0, zp = 0, nibbles = [0, 15, 3, 7]. Pack two nibbles per byte high-first: (0<<4)|15 = 15 (0x0F) and (3<<4)|7 = 55 (0x37) — 4 weights in 2 bytes with zero error! At group_size = 64, total cost is 4 + (16+4)/64 = 4.3125 bits/weight instead of 16 bits. Payoff: 16 / 4.3125 ≈ 3.71× smaller weights and HBM bandwidth read (nearly 4× faster memory-bound decode) while isolating outliers per group — the exact mechanism behind GPTQ, AWQ, and bitsandbytes.',
      mentalModelSteps: [
        'Slice the flat weight list into contiguous chunks of size group_size (the final chunk may be shorter).',
        'Handle constant groups directly to avoid dividing by zero; otherwise expand [w_min, w_max] to include 0.0 so scale = (r_max - r_min) / 15 and zero-point stays inside [0, 15].',
        'Quantize each weight with clip(round(w / scale) + zp, 0, 15), then pack pairs of nibbles high-first: ((hi & 0x0F) << 4) | (lo & 0x0F).',
        'To dequantize, extract the high nibble for even indices and low nibble for odd indices, then compute (q - zp) * scale.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: nibble packing, round-trip, and bit rate',
        kind: 'core',
        input: `q = quantize_groupwise_int4([0.0, 15.0, 3.0, 7.0], group_size=4)
rec = dequantize_groupwise_int4(q["packed_bytes"], q["scales"], q["zero_points"], group_size=4, orig_len=4)
bits = effective_bits_per_weight(group_size=64)`,
        output: `q = {"packed_bytes": [15, 55], "scales": [1.0], "zero_points": [0], "orig_len": 4}
rec = [0.0, 15.0, 3.0, 7.0]
bits = 4.3125`,
        explanation:
          'The range [0.0, 15.0] gives scale = 15/15 = 1.0 and zp = 0, so quantized nibbles are [0, 15, 3, 7]. Packing high nibble first produces (0 << 4) | 15 = 15 (0x0F) and (3 << 4) | 7 = 55 (0x37)—4 weights in just 2 bytes. Dequantizing recovers the exact values. With default 16-bit scale and 4-bit zero-point, group_size=64 costs 4 + 20/64 = 4.3125 bits per weight.',
      },
      {
        title: 'Example 2 — Edge case: zero-range constant groups',
        kind: 'edge_case',
        input: `w = [0.0, 0.0, 5.25, 5.25, -3.5, -3.5]
q = quantize_groupwise_int4(w, group_size=2)
rec = dequantize_groupwise_int4(q["packed_bytes"], q["scales"], q["zero_points"], group_size=2, orig_len=6)`,
        output: `q = {"packed_bytes": [0, 17, 0], "scales": [0.0, 5.25, 3.5], "zero_points": [0, 0, 1], "orig_len": 6}
rec = [0.0, 0.0, 5.25, 5.25, -3.5, -3.5]`,
        explanation:
          'Each pair is constant (w_min == w_max), so naive (r_max - r_min) would be zero. Special-casing encodes 0.0 as (scale=0, zp=0, q=0) -> byte 0, +5.25 as (scale=5.25, zp=0, q=1) -> (1 << 4) | 1 = 17, and -3.5 as (scale=3.5, zp=1, q=0) -> byte 0. Applying (q - zp) * scale recovers every constant exactly.',
      },
    ],
    thinkAbout:
      'What happens when len(weights) is odd (so the last byte has only one real value), or when a group contains only positive weights like [10.0, 12.0]—why does the spec expand the range to include 0.0?',
  },

  'pytorch-prefill-decode-roofline': {
    problemId: 'pytorch-prefill-decode-roofline',
    intuition: {
      hookTitle: 'Why a 400-TFLOP/s GPU Only Runs at 2 TFLOP/s (0.5%) Generating 1 Token',
      newbieAssumption:
        'You\'d naturally think: "If my GPU delivers 400 TFLOP/s and 1 token of a 1B model needs just 2 GFLOPs, then 1 token should finish in 2 GFLOPs ÷ 400 TFLOP/s = 0.005 ms!"',
      whatActuallyHappens:
        'Before a GPU can multiply-add two numbers, it must physically fetch the model weights from HBM (off-chip memory) into compute cores. Reading 1B BF16 parameters (2 bytes each) moves 2 GB over a memory bus capped at, say, 2,000 GB/s—which takes a hard floor of 2 GB ÷ 2,000 GB/s = 1.0 ms, 200× slower than the math! Because 1 token performs only 2 FLOPs per parameter per 2 bytes loaded, its arithmetic intensity (AI) is just 1.0 FLOP/byte, while saturating compute requires ridge_point = peak_flops ÷ hbm_bw = 400e12 ÷ 2000e9 = 200 FLOPs/byte. The hardware itself cannot bend that ratio: compute cores simply sit 99.5% idle waiting on bytes unless you reuse each weight read across many tokens or shrink the weights.',
      howTheTrickWorks:
        'On a 400 TFLOP/s, 2,000 GB/s GPU (ridge point 200 FLOPs/byte) running a 1B BF16 model (2 GB weights): Case A (batch_size = 1 decode): move 2 GB to perform 2 GFLOPs -> AI = 1.0 FLOP/byte, attaining just 1.0 × 2,000 GB/s = 2.0 TFLOP/s (0.5% of peak), step time = 1.0 ms. Case B (batch_size = 200 decode): load that exact same 2 GB of weights once and multiply by 200 active tokens simultaneously -> 400 GFLOPs over 2 GB gives AI = 200.0 FLOPs/byte, attaining the full 400.0 TFLOP/s (100% of peak) in the exact same 1.0 ms step! (And a 1,000-token prefill hits AI ≈ 952.4 FLOPs/byte, fully compute-bound.) Payoff: one tiny roofline calculation tells you before buying GPUs whether batching, INT4 quantization (cutting weight-only critical batch size 4× from 200 to 50), or faster Tensor Cores will actually speed up your step time.',
      mentalModelSteps: [
        'Convert peak_tflops (* 1e12) and hbm_bw_gbps (* 1e9) to base units and compute ridge_point = peak_flops / hbm_bw.',
        'Compute total_flops = 2 * num_params * batch_size * tokens_this_step and total_bytes_moved = weight_bytes + kv_bytes.',
        'Compare arithmetic_intensity = total_flops / total_bytes_moved against ridge_point to classify memory_bound vs compute_bound.',
        'Cap attained throughput at min(peak_flops, AI * hbm_bw), derive step_time_ms, and solve the weight-only critical batch size ceil(ridge_point * b_w / 2).',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: single-batch decode (memory-bound)',
        kind: 'core',
        input: `analyze_llm_roofline({
  "num_params": 1e9,
  "weight_bytes_per_param": 2.0,
  "kv_bytes_per_token_all_layers": 0,
  "batch_size": 1,
  "seq_len": 0,
  "tokens_this_step": 1,
  "peak_tflops": 400.0,
  "hbm_bw_gbps": 2000.0
})`,
        output: `{
  "ridge_point_flops_per_byte": 200.0,
  "total_flops": 2000000000.0,
  "total_bytes_moved": 2000000000.0,
  "arithmetic_intensity": 1.0,
  "regime": "memory_bound",
  "attained_tflops": 2.0,
  "step_time_ms": 1.0,
  "critical_batch_size": 200
}`,
        explanation:
          'The hardware ridge point is 400e12 / 2000e9 = 200 FLOPs/byte. Moving 2 GB of BF16 weights to perform just 2 GFLOPs yields AI = 1.0 FLOP/byte—200x below the ridge! The GPU attains only 1.0 * 2000 GB/s = 2.0 TFLOP/s (0.5% of peak) and spends 1.0 ms simply reading weights.',
      },
      {
        title: 'Example 2 — Edge case: sitting right on the ridge point boundary',
        kind: 'edge_case',
        input: `analyze_llm_roofline({
  "num_params": 1e9,
  "weight_bytes_per_param": 2.0,
  "kv_bytes_per_token_all_layers": 0,
  "batch_size": 200,
  "seq_len": 0,
  "tokens_this_step": 1,
  "peak_tflops": 400.0,
  "hbm_bw_gbps": 2000.0
})`,
        output: `{
  "ridge_point_flops_per_byte": 200.0,
  "total_flops": 400000000000.0,
  "total_bytes_moved": 2000000000.0,
  "arithmetic_intensity": 200.0,
  "regime": "compute_bound",
  "attained_tflops": 400.0,
  "step_time_ms": 1.0,
  "critical_batch_size": 200
}`,
        explanation:
          'Raising batch_size from 1 to 200 multiplies useful FLOPs by 200x without reading a single extra weight byte. AI hits exactly 200.0 == ridge_point, which flips regime to "compute_bound" and saturates all 400.0 TFLOP/s in the very same 1.0 ms step time.',
      },
      {
        title: 'Example 3 — Core contrast: prefill with KV cache read',
        kind: 'core',
        input: `analyze_llm_roofline({
  "num_params": 1e9,
  "weight_bytes_per_param": 2.0,
  "kv_bytes_per_token_all_layers": 100000,
  "batch_size": 1,
  "seq_len": 1000,
  "tokens_this_step": 1000,
  "peak_tflops": 400.0,
  "hbm_bw_gbps": 2000.0
})`,
        output: `{
  "ridge_point_flops_per_byte": 200.0,
  "total_flops": 2000000000000.0,
  "total_bytes_moved": 2100000000.0,
  "arithmetic_intensity": 952.3809523809524,
  "regime": "compute_bound",
  "attained_tflops": 400.0,
  "step_time_ms": 5.0,
  "critical_batch_size": 200
}`,
        explanation:
          'Processing 1,000 prompt tokens at once does 2 TFLOPs over 2.0 GB of weights + 0.1 GB of KV cache (2.1 GB total). AI climbs to ≈952.4 FLOPs/byte, comfortably compute-bound at peak 400 TFLOP/s, so step time is 2 TFLOPs / 400 TFLOP/s = 5.0 ms.',
      },
    ],
    thinkAbout:
      'Because critical_batch_size uses math.ceil(ridge_point * weight_bytes_per_param / 2), how can tiny floating-point rounding drift bump an exact integer upward by 1—and how does INT4 quantization change the answer?',
  },

  'pytorch-serving-metrics-slo': {
    problemId: 'pytorch-serving-metrics-slo',
    intuition: {
      hookTitle: 'Why a Server With Fast Average Speed Can Still Fail Half Your Users',
      newbieAssumption:
        'You\'d naturally think: "If a serving benchmark reports high tokens/second and an average latency under our target, users must be getting a smooth, snappy experience!"',
      whatActuallyHappens:
        'Raw tokens/second treats every emitted token identically—it cannot tell whether a user stared at a blank screen for 10 seconds before token 1 arrived, or suffered a 2-second freeze mid-sentence. Averaging hides tail pain even worse: fast requests dilute slow ones, and averaging per-request TPOT blurs out a single brutal pause between two consecutive tokens inside an otherwise quick reply. The GPU serving loop does not automatically enforce user experience; unless telemetry tracks TTFT (start lag), TPOT (per-request pace), pooled ITL (every individual token gap), and joint SLO pass rate separately, an overloaded scheduler can brag about peak throughput while silently breaking real-world UX.',
      howTheTrickWorks:
        'Score 2 traces over a 200 ms (0.2 s) window against SLOs TTFT <= 100 ms and TPOT <= 30 ms: req 0 submits at 0 ms with tokens [100, 120, 140], req 1 submits at 20 ms with tokens [120, 160, 200]. Case A (Naive throughput + average): 6 tokens / 0.2 s = 30 tok/s, and mean TPOT is (20 + 40)/2 = 30.0 ms — looks like it passes! Case B (Percentiles + dual-SLO goodput): evaluate each request against both thresholds and pool every token-to-token gap [20, 20, 40, 40]. Req 1 has TPOT = 40 ms (> 30 ms), so Type-7 P95 TPOT jumps to 20 + 0.95×20 = 39.0 ms, P95 ITL exposes 40.0 ms stalls, and goodput drops to 1/2 = 0.5 (5.0 req/s) — revealing that half your users missed SLO! Payoff: vLLM and DistServe benchmarks maximize goodput (not raw tok/s) so you tune batch size and scheduling without secretly breaking interactive latency.',
      mentalModelSteps: [
        'Validate that traces are non-empty, SLOs are non-negative, and every request\'s timestamps start at or after submit_ms and never go backward.',
        'Compute TTFT = t[0] - submit_ms, TPOT = (t[-1] - t[0]) / (n - 1) (0.0 for 1-token traces), and append all consecutive gaps t[k] - t[k - 1] to the pooled ITL list.',
        'Calculate P50, P95, and P99 via Type 7 linear interpolation (pos = (q / 100) * (n - 1)), returning 0.0 when ITL is empty.',
        'Measure throughput and SLO goodput over the global wall-clock span window_ms = max(t[-1]) - min(submit_ms) converted to seconds.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: TTFT, TPOT, pooled ITL, and SLO goodput',
        kind: 'core',
        input: `compute_serving_metrics(
  traces=[
    {"submit_ms": 0.0, "token_timestamps_ms": [100.0, 120.0, 140.0]},
    {"submit_ms": 20.0, "token_timestamps_ms": [120.0, 160.0, 200.0]},
  ],
  slo_ttft_ms=100.0,
  slo_tpot_ms=30.0
)`,
        output: `{
  "per_request_ttft_ms": [100.0, 100.0],
  "per_request_tpot_ms": [20.0, 40.0],
  "itl_values_ms": [20.0, 20.0, 40.0, 40.0],
  "ttft_p50_ms": 100.0, "ttft_p95_ms": 100.0, "ttft_p99_ms": 100.0,
  "tpot_p50_ms": 30.0, "tpot_p95_ms": 39.0, "tpot_p99_ms": 39.8,
  "itl_p50_ms": 30.0, "itl_p95_ms": 40.0, "itl_p99_ms": 40.0,
  "total_output_tokens": 6, "window_ms": 200.0,
  "throughput_tok_per_s": 30.0,
  "goodput_fraction": 0.5, "goodput_req_per_s": 5.0
}`,
        explanation:
          'Both requests have TTFT = 100 ms (passing <= 100). Request 0 has TPOT = 20 ms (passes <= 30) while request 1 has TPOT = 40 ms (fails), so goodput_fraction is 1/2 = 0.5. For sorted tpots [20, 40], P95 sits at pos = 0.95 * 1 = 0.95, interpolating 20 + 0.95 * 20 = 39.0 ms. Across the 200 ms (0.2 s) window, 6 tokens = 30.0 tok/s and 1 passing request = 5.0 req/s.',
      },
      {
        title: 'Example 2 — Edge case: single-token requests with empty ITL list',
        kind: 'edge_case',
        input: `compute_serving_metrics(
  traces=[
    {"submit_ms": 0.0, "token_timestamps_ms": [50.0]},
    {"submit_ms": 25.0, "token_timestamps_ms": [125.0]},
  ],
  slo_ttft_ms=100.0,
  slo_tpot_ms=0.0
)`,
        output: `{
  "per_request_ttft_ms": [50.0, 100.0],
  "per_request_tpot_ms": [0.0, 0.0],
  "itl_values_ms": [],
  "ttft_p50_ms": 75.0, "ttft_p95_ms": 97.5, "ttft_p99_ms": 99.5,
  "tpot_p50_ms": 0.0, "tpot_p95_ms": 0.0, "tpot_p99_ms": 0.0,
  "itl_p50_ms": 0.0, "itl_p95_ms": 0.0, "itl_p99_ms": 0.0,
  "total_output_tokens": 2, "window_ms": 125.0,
  "throughput_tok_per_s": 16.0,
  "goodput_fraction": 1.0, "goodput_req_per_s": 16.0
}`,
        explanation:
          'Single-token responses have zero decode gaps, so TPOT is explicitly 0.0 and itl_values_ms stays empty (all ITL percentiles default to 0.0). Both traces meet the inclusive <= SLO thresholds (50 <= 100, 100 <= 100, and 0 <= 0), yielding 100% goodput over the 0.125 s window (2 / 0.125 = 16.0 tok/s and 16.0 req/s).',
      },
    ],
    thinkAbout:
      'What should happen to throughput_tok_per_s and goodput_req_per_s if a single 1-token request finishes instantaneously at t[0] == submit_ms so window_ms == 0.0?',
  },

  'pytorch-expert-parallel-routing': {
    problemId: 'pytorch-expert-parallel-routing',
    intuition: {
      hookTitle: 'Why One Hot Expert Drops Tokens and Stalls Every Other GPU in MoE',
      newbieAssumption:
        'You\'d naturally think: "If a Mixture-of-Experts layer splits 6 experts evenly across 3 GPUs, every GPU simply processes a third of the tokens in parallel with hardly any cross-GPU traffic!"',
      whatActuallyHappens:
        'In Expert Parallelism (EP), whole expert weight matrices live on separate GPUs—a token sitting on GPU 0 frequently picks an expert that only exists on GPU 1 or GPU 2. That forces two All-to-All network collectives every single layer: dispatch tokens across NVLink/InfiniBand to the owning GPUs, run W_local @ x there, then combine weighted results back to the original GPUs. Because real routers skew hot, one popular expert can get flooded while other GPUs sit idle waiting at the synchronization barrier. To bound latency and activation memory, serving engines cap every expert at capacity_per_expert tokens and drop overflow dispatches—while network counters still record the full pre-drop demand that hit the link.',
      howTheTrickWorks:
        'Suppose 3 GPUs own 2 experts each (capacity_per_expert = 2), and all 3 GPUs route 1 token to global expert 2 (owned by GPU 1 with W_dbl = 2×I). Case A (Naive uncapped routing): assume expert 2 runs every token with zero drops and ignore network asymmetry — in reality GPU 1 suffers a 3× compute/memory spike while GPUs 0 and 2 stall waiting on it. Case B (Deterministic EP dispatch + capacity cap + weighted combine): map eid = 2 to dst = 2 // 2 = 1, local index 2 % 2 = 0. Log pre-drop demand first (send_counts = [[0,1,0],[0,1,0],[0,1,0]], local_dispatches = 1, remote_dispatches = 2). Accept the first 2 tokens (GPU 0 receives 1.0×[2,4] = [2.0, 4.0], GPU 1 receives 0.5×[6,8] = [3.0, 4.0]) and drop GPU 2\'s overflow (dropped_count = 1, output stays [0.0, 0.0]). Payoff: exact deterministic accounting lets you diagnose All-to-All skew, network bottlenecks, and silent dropped-token quality loss before deploying Mixtral or DeepSeek-V3 across multi-node clusters.',
      mentalModelSteps: [
        'Map each global expert ID eid to owner rank dst = eid // experts_per_rank and local index eid % experts_per_rank.',
        'Record pre-drop traffic in send_counts[src][dst] and recv_counts[dst][src] as you scan ranks, tokens, and routes in deterministic order.',
        'Accept a dispatch into inbox_by_rank[dst] only while expert_loads[eid] < capacity_per_expert; otherwise increment dropped_count.',
        'Run W_local @ x on the owning rank, scatter-add weight * y back into outputs_by_rank[src][t] (initialized to zeros), and sum diagonal vs off-diagonal traffic.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: 2-rank All-to-All dispatch and weighted combine',
        kind: 'core',
        input: `W_id   = [[1.0, 0.0], [0.0, 1.0]]
W_swap = [[0.0, 1.0], [1.0, 0.0]]
W_dbl  = [[2.0, 0.0], [0.0, 2.0]]

expert_parallel_forward(
  tokens_by_rank=[[[1.0, 2.0]], [[3.0, 4.0]]],
  router_topk_by_rank=[[[(0, 0.5), (2, 0.5)]], [[(1, 0.25), (3, 0.75)]]],
  expert_weights_by_rank=[[W_id, W_swap], [W_dbl, W_id]],
  capacity_per_expert=4
)`,
        output: `{
  "outputs_by_rank": [[[1.5, 3.0]], [[3.25, 3.75]]],
  "send_counts": [[1, 1], [1, 1]],
  "recv_counts": [[1, 1], [1, 1]],
  "local_dispatches": 2,
  "remote_dispatches": 2,
  "dropped_count": 0,
  "expert_loads": [1, 1, 1, 1]
}`,
        explanation:
          'Rank 0 owns experts [0, 1] (W_id, W_swap) and rank 1 owns [2, 3] (W_dbl, W_id). Rank 0\'s token [1, 2] hits local expert 0 (0.5 * [1, 2] = [0.5, 1.0]) and remote expert 2 (0.5 * [2, 4] = [1.0, 2.0]), summing to [1.5, 3.0]. Rank 1\'s token [3, 4] hits remote expert 1 (0.25 * [4, 3] = [1.0, 0.75]) and local expert 3 (0.75 * [3, 4] = [2.25, 3.0]), summing to [3.25, 3.75].',
      },
      {
        title: 'Example 2 — Edge case: hot-expert capacity overflow drops late rank',
        kind: 'edge_case',
        input: `W_id  = [[1.0, 0.0], [0.0, 1.0]]
W_dbl = [[2.0, 0.0], [0.0, 2.0]]

expert_parallel_forward(
  tokens_by_rank=[[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 6.0]]],
  router_topk_by_rank=[[[(2, 1.0)]], [[(2, 0.5)]], [[(2, 1.0)]]],
  expert_weights_by_rank=[[W_id, W_id], [W_dbl, W_id], [W_id, W_id]],
  capacity_per_expert=2
)`,
        output: `{
  "outputs_by_rank": [[[2.0, 4.0]], [[3.0, 4.0]], [[0.0, 0.0]]],
  "send_counts": [[0, 1, 0], [0, 1, 0], [0, 1, 0]],
  "recv_counts": [[0, 0, 0], [1, 1, 1], [0, 0, 0]],
  "local_dispatches": 1,
  "remote_dispatches": 2,
  "dropped_count": 1,
  "expert_loads": [0, 0, 2, 0, 0, 0]
}`,
        explanation:
          'All three ranks route to global expert 2 (owned by rank 1 with W_dbl), whose capacity is 2. Deterministic scan order accepts rank 0 (1.0 * [2, 4] = [2, 4]) and rank 1 (0.5 * [6, 8] = [3, 4]), and drops rank 2 so its output stays [0.0, 0.0]. Crucially, send_counts and recv_counts still record the pre-drop demand of 1 dispatch from every rank.',
      },
    ],
    thinkAbout:
      'What happens when one GPU rank receives zero tokens (an empty list []), or when capacity_per_expert is set to 0—and why must d_out come from the expert matrix rather than the token vector length?',
  },

  'pytorch-beam-search-decoding': {
    problemId: 'pytorch-beam-search-decoding',
    intuition: {
      hookTitle: 'Why Picking the Most Likely Token at Every Step Finds a Worse Sentence',
      newbieAssumption:
        'You\'d naturally think: "If I always grab the single highest-probability next token at every step (greedy decoding), surely I end up with the highest-probability overall sentence!"',
      whatActuallyHappens:
        'A sentence\'s true joint probability multiplies every step\'s conditional probability together (equivalently, adds negative log-probabilities). Greedy decoding throws away the runner-up token at step 1 forever—even if step 1\'s winner leads to mediocre continuations while the runner-up unlocks a near-100% ending. Keeping multiple hypotheses helps, but creates two traps if you\'re careless: expanding a path that already hit EOS invents illegal tokens past the end of the sentence, and ranking purely by raw summed log-prob systematically punishes longer answers because every extra token adds another negative number.',
      howTheTrickWorks:
        'Trace from start token 0 to EOS 9. Case A (Greedy beam_width = 1, then raw log-prob): step 1 favors token 1 (0.6) over token 2 (0.4), throwing away (0, 2) permanently and landing on (0, 1, 9) with prob 0.6×0.51 = 0.306 — missing (0, 2, 9) at 0.4×0.99 = 0.396! And in a second graph comparing 1-token (0, 9) (prob 0.52, raw −0.654) vs 3-token (0, 3, 4, 9) (prob 0.48, raw −0.734), raw scoring always lets the tiny early-EOS reply win. Case B (beam_width = 2 + frozen EOS + Wu length penalty): keeping 2 survivors rescues (0, 2, 9) (0.396 vs 0.306, +29% higher joint probability). Keeping finished EOS path (0, 9) frozen in the same pool while (0, 3) expands, Wu normalization divides raw log-prob by ((5 + generated)/6)^alpha (excluding start token 0): at length_penalty = 1.0, (0, 3, 4, 9) divides −0.734 by 8/6 = 1.333 to score −0.550, flipping past (0, 9)\'s −0.654! Payoff: escapes short-sighted greedy traps, never generates past EOS, and compares short vs long sequences fairly with exact deterministic tie-breaking.',
      mentalModelSteps: [
        'Start with beam = [((start_token,), 0.0)].',
        'Each round, keep every finished EOS path unchanged once in pool, and expand every live path by all returned next tokens (adding log_p to raw score).',
        'Rank the combined pool by descending Wu score raw / ((5 + generated) / 6) ** length_penalty, breaking ties by ascending full token tuple, and keep beam_width survivors.',
        'Stop early if every survivor ends in eos_token (or after max_steps rounds), then return (path, raw, score) for beam[0].',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: wider beam escapes the greedy trap',
        kind: 'core',
        input: `graph = {
  (0,):    {1: 0.6, 2: 0.4},
  (0, 1):  {9: 0.51, 3: 0.49},
  (0, 2):  {9: 0.99, 4: 0.01},
}
step_fn = lambda path: {k: math.log(v) for k, v in graph[path].items()}
greedy = beam_search(step_fn, start_token=0, eos_token=9, beam_width=1, max_steps=5)
wide   = beam_search(step_fn, start_token=0, eos_token=9, beam_width=2, max_steps=5)`,
        output: `greedy = ((0, 1, 9), -1.1841701770297564, -1.1841701770297564)   # log(0.306)
wide   = ((0, 2, 9), -0.9263410677276565, -0.9263410677276565)   # log(0.396)`,
        explanation:
          'At the start, token 1 (0.6) beats token 2 (0.4), so beam_width=1 immediately throws away (0, 2) and settles for probability 0.6 * 0.51 = 0.306. With beam_width=2, both prefixes survive step 1, letting (0, 2, 9) win with probability 0.4 * 0.99 = 0.396.',
      },
      {
        title: 'Example 2 — Edge case: frozen EOS path and Wu length-penalty reversal',
        kind: 'edge_case',
        input: `def step_fn(path):
    if len(path) == 1:
        return {9: math.log(0.52), 3: math.log(0.48)}
    return {4: 0.0} if len(path) == 2 else {9: 0.0}

r_none = beam_search(step_fn, start_token=0, eos_token=9, beam_width=2, max_steps=8, length_penalty=0.0)
r_wu   = beam_search(step_fn, start_token=0, eos_token=9, beam_width=2, max_steps=8, length_penalty=1.0)`,
        output: `r_none = ((0, 9),       -0.6539264674066639, -0.6539264674066639)  # log(0.52)
r_wu   = ((0, 3, 4, 9), -0.7339691750802004, -0.5504768813101504)  # log(0.48) * 6/8`,
        explanation:
          'Path (0, 9) finishes in 1 generated token (start token 0 is excluded), so it stays frozen in the pool while (0, 3) keeps expanding until it hits EOS at length 3. With length_penalty=0.0, raw log-prob favors shorter (0, 9). With length_penalty=1.0, dividing the negative log-prob of (0, 3, 4, 9) by (5 + 3) / 6 = 8/6 lifts its score from -0.734 to -0.550, flipping the winner.',
      },
    ],
    thinkAbout:
      'If two competing hypotheses from different parents end up with the exact same Wu-normalized score—or if max_steps == 0—how does the ranking rule choose the winner?',
  },
};
