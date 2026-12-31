import type { SocraticProblemBlueprint } from './types.ts';

export const EXTRA_TT_PAYWALL_SERVING_SOCRATIC: Record<string, SocraticProblemBlueprint> = {
  'pytorch-speculative-decoding': {
    problemId: 'pytorch-speculative-decoding',
    topicTitle: 'Speculative Decoding & Exact Token Verification',
    coreMentalModel:
      'Reject over-proposed draft tokens at rate max(0, q-p)/q, then resample the missing mass max(0, p-q)/Z. The rejection probability equals Z, so the corrected output cancels Z and recovers target p identically.',
    subskills: [
      {
        id: 'ttps-spec-accept-rule',
        name: 'Acceptance ratio and boundary rules',
        shortGoal: 'Apply min(1, p/q) cleanly including zero-probability edge cases.',
        diagnosticProbe: {
          id: 'ttps-spec-accept-diag',
          kind: 'diagnostic',
          question:
            'If the draft model proposes token x with probability q=0.6 while the target assigns p=0.2, what acceptance probability keeps x unbiased?',
          expectedConcepts: ['third', 'ratio', 'target', 'draft', 'accept'],
          contradictionProbe: 'What happens to the marginal rate of x if you always accept it whenever p is nonzero?',
          devilsAdvocateFollowup: 'Why is accepting with probability p directly too small?',
          directExplanation:
            'The draft already supplies x at rate q=0.6. Accepting with probability p/q = 1/3 brings the accepted rate to 0.6 * (1/3) = 0.2 = p.',
          retestQuestion: 'When p=0.5 and q=0.2, why must the acceptance probability cap at 1.0 instead of 2.5?',
        },
        drills: [
          {
            id: 'ttps-spec-accept-d1',
            kind: 'find_flaw',
            question:
              'A draft proposes token x with q=0.0 somehow in a unit test while p=0.7. Why does rejecting on q==0 violate the exact sampling contract?',
            expectedConcepts: ['underproposed', 'accept', 'zero', 'division', 'target'],
            contradictionProbe: 'Is token x over-proposed or under-proposed relative to target p=0.7?',
            devilsAdvocateFollowup: 'When q=0 and p=0, should you still accept x?',
            directExplanation:
              'Since p > q = 0, x is strictly under-proposed and must be accepted with probability 1.0 without dividing by zero. Only when both p and q are zero should it be rejected.',
            retestQuestion: 'How does the acceptance rule behave if p=0.0 and q=0.4?',
          },
          {
            id: 'ttps-spec-accept-d2',
            kind: 'predict',
            question:
              'If draft and target distributions are identical at every position, what acceptance probability and bonus behavior occur for gamma=3?',
            expectedConcepts: ['one', 'accept', 'all', 'bonus', 'four'],
            contradictionProbe: 'Can any uniform draw strictly in [0, 1) trigger rejection when alpha is 1.0?',
            devilsAdvocateFollowup: 'Does sampling the bonus token require a separate residual distribution?',
            directExplanation:
              'Every alpha equals 1.0, so all three draft tokens are accepted and exactly one bonus token is drawn from target_probs[3], yielding four tokens total.',
            retestQuestion: 'How many tokens are emitted when gamma=0?',
          },
        ],
      },
      {
        id: 'ttps-spec-residual',
        name: 'Residual distribution construction',
        shortGoal: 'Compute and normalize max(0, p - q) after first rejection.',
        diagnosticProbe: {
          id: 'ttps-spec-residual-diag',
          kind: 'diagnostic',
          question:
            'Given q=[0.1, 0.6, 0.3] and p=[0.4, 0.2, 0.4], what exact normalized residual distribution must you sample after rejecting the draft token?',
          expectedConcepts: ['positive', 'clamp', 'normalize', 'zero', 'quarter'],
          contradictionProbe: 'Should the middle token with p=0.2 and q=0.6 ever be drawn during recovery?',
          devilsAdvocateFollowup: 'Why does sampling from raw target p instead of the residual break exactness?',
          directExplanation:
            'Positive differences are [0.3, 0.0, 0.1] summing to Z=0.4. Dividing by Z gives [0.75, 0.0, 0.25], assigning zero mass to the already over-proposed middle token.',
          retestQuestion: 'What is the normalizing constant Z in terms of the total variation distance between p and q?',
        },
        drills: [
          {
            id: 'ttps-spec-residual-d1',
            kind: 'find_flaw',
            question:
              'An implementation replaces a rejected token by sampling directly from target_probs[t]. Which bias appears in the output?',
            expectedConcepts: ['overrepresented', 'draft', 'accepted', 'double', 'bias'],
            contradictionProbe: 'Which tokens already received their full p mass from the acceptance branch?',
            devilsAdvocateFollowup: 'Could that bug stay invisible if you only checked the acceptance rate metric?',
            directExplanation:
              'Tokens where q > p already saturate their full target probability via acceptance. Drawing them again during rejection over-represents high-q tokens and breaks lossless decoding.',
            retestQuestion: 'Which tokens can have strictly positive probability in the normalized residual?',
          },
          {
            id: 'ttps-spec-residual-d2',
            kind: 'apply',
            question:
              'Why must you reuse an independent uniform u_gamma for inverse-CDF sampling rather than the same uniform u_t that triggered rejection?',
            expectedConcepts: ['independent', 'conditioned', 'threshold', 'skew', 'uniform'],
            contradictionProbe: 'If u_t triggered rejection, what interval is u_t forced to lie inside?',
            devilsAdvocateFollowup: 'What happens to inverse-CDF draws if you condition the uniform to [alpha, 1)?',
            directExplanation:
              'Conditioning on rejection restricts u_t to [alpha, 1), biasing inverse-CDF toward high-index tokens. Using a fresh independent uniform restores unbiased residual sampling.',
            retestQuestion: 'When all draft tokens accept, which uniform should sample the bonus token?',
          },
        ],
      },
      {
        id: 'ttps-spec-invariance',
        name: 'Proof of exact distribution invariance',
        shortGoal: 'Combine accept and reject paths to recover target_probs exactly.',
        diagnosticProbe: {
          id: 'ttps-spec-inv-diag',
          kind: 'diagnostic',
          question:
            'Summing over every possible draft token x, how do the accept branch and reject branch add up to exactly p(v) for every token v?',
          expectedConcepts: ['min', 'max', 'cancel', 'normalizer', 'target'],
          contradictionProbe: 'What is the total probability of rejecting across all draft tokens x?',
          devilsAdvocateFollowup: 'Does the cancellation depend on whether p(v) > q(v) or p(v) <= q(v)?',
          directExplanation:
            'The accept path yields min(q(v), p(v)). Total rejection probability equals sum max(0, q-p) = Z, canceling the residual denominator to leave max(0, p(v)-q(v)). Their sum is identically p(v).',
          retestQuestion: 'Why must draft tokens after the first rejection at step t be discarded?',
        },
        drills: [
          {
            id: 'ttps-spec-inv-d1',
            kind: 'explain_why',
            question:
              'Why is it mandatory to stop at the first rejected draft token t instead of accepting a later draft token t+2 that passes its local ratio test?',
            expectedConcepts: ['causal', 'conditioning', 'prefix', 'stale', 'context'],
            contradictionProbe: 'What prefix was draft token t+2 conditioned on during generation?',
            devilsAdvocateFollowup: 'Would keeping t+2 still match the target distribution if t changed?',
            directExplanation:
              'Target probabilities at step t+2 were computed conditional on the rejected draft token at step t. Changing token t invalidates every downstream KV state and logit.',
            retestQuestion: 'How many tokens must the KV cache roll back if rejection occurs at step t in a gamma-token window?',
          },
          {
            id: 'ttps-spec-inv-d2',
            kind: 'apply',
            question:
              'How would you test distribution invariance of speculative_verify without noisy Monte Carlo variance?',
            expectedConcepts: ['exact', 'intervals', 'midpoints', 'marginal', 'deterministic'],
            contradictionProbe: 'How many distinct uniform intervals exist for a fixed draft token x and finite vocabulary V?',
            devilsAdvocateFollowup: 'What tolerance should hold under exact interval weighting compared to random sampling?',
            directExplanation:
              'Partition u_0 into [0, alpha) and [alpha, 1) and u_gamma into the CDF intervals of the residual, call speculative_verify at midpoints weighted by interval length, and match target p to floating-point precision.',
            retestQuestion: 'Why does weighting by q(x) across all x cover every possible single-step outcome?',
          },
        ],
      },
      {
        id: 'ttps-spec-rate',
        name: 'Analytical acceptance rate and speedup',
        shortGoal: 'Compute expected accepted tokens via survival products.',
        diagnosticProbe: {
          id: 'ttps-spec-rate-diag',
          kind: 'diagnostic',
          question:
            'If per-step acceptance probabilities are beta=[0.5, 0.9, 0.8], what is the expected number of accepted draft tokens?',
          expectedConcepts: ['survival', 'product', 'prefix', 'sum', 'expected'],
          contradictionProbe: 'Can the third draft token count as accepted if the first draft token is rejected?',
          devilsAdvocateFollowup: 'Why is simply summing beta_0 + beta_1 + beta_2 an overestimate?',
          directExplanation:
            'Step k counts only if all preceding steps pass. Accumulate survival products: 0.5 + (0.5*0.9) + (0.5*0.9*0.8) = 0.5 + 0.45 + 0.36 = 1.31 accepted draft tokens.',
          retestQuestion: 'What is the expected total emitted token count in that example?',
        },
        drills: [
          {
            id: 'ttps-spec-rate-d1',
            kind: 'find_flaw',
            question:
              'Someone computes expected emitted tokens as sum_k prod beta_k without adding 1. Which guaranteed token did they omit?',
            expectedConcepts: ['bonus', 'corrected', 'one', 'minimum', 'emitted'],
            contradictionProbe: 'When every draft token is rejected immediately at step 0, how many tokens does one verification call emit?',
            devilsAdvocateFollowup: 'Does the guaranteed token ever exceed one extra token per step?',
            directExplanation:
              'Every verification step emits either a corrected token on rejection or a bonus token on full acceptance. Adding 1.0 accounts for that guaranteed extra token.',
            retestQuestion: 'What does the formula simplify to when every beta_t equals a constant alpha?',
          },
          {
            id: 'ttps-spec-rate-d2',
            kind: 'predict',
            question:
              'Why does increasing gamma indefinitely eventually hurt wall-clock throughput even when alpha stays constant at 0.7?',
            expectedConcepts: ['diminishing', 'geometric', 'cost', 'ceiling', 'draft'],
            contradictionProbe: 'What limit does (1 - alpha^(gamma+1)) / (1 - alpha) approach as gamma grows?',
            devilsAdvocateFollowup: 'If draft cost were literally zero, would infinite gamma still risk wasting target FLOPs?',
            directExplanation:
              'Expected emitted tokens saturate at 1/(1-0.7) ≈ 3.33 while drafting and target verification compute keep growing linearly with gamma, lowering tokens per second.',
            retestQuestion: 'What is the maximum possible expected emitted tokens per step when beta=0.5 everywhere?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttps-spec-final-1',
        kind: 'final_integrative',
        question:
          'Walk through one verification step with gamma=2 where draft proposes [x0, x1], u0 accepts x0, u1 rejects x1, and u2 samples from the residual: which outputs emit and why is the marginal exact?',
        expectedConcepts: ['accept', 'residual', 'discard', 'cancel', 'bonus', 'exact'],
        contradictionProbe: 'Should the bonus distribution target_probs[2] be consulted on this path?',
        devilsAdvocateFollowup: 'Does exactness hold even if q_1 assigns zero mass to some token where p_1 is positive?',
        directExplanation:
          'x0 emits, x1 is rejected, residual max(0, p1-q1)/Z draws the corrected second token using u2, and target_probs[2] is unused. Rejection probability Z cancels the normalizer so each step matches target p exactly.',
        retestQuestion: 'How many tokens emit if u1 instead accepted x1?',
      },
      {
        id: 'ttps-spec-final-2',
        kind: 'final_integrative',
        question:
          'How do you combine expected_emitted with a draft-to-target step cost ratio c to decide whether speculative decoding beats vanilla autoregressive decoding?',
        expectedConcepts: ['ratio', 'cost', 'emitted', 'gamma', 'speedup', 'break'],
        contradictionProbe: 'How many target-equivalent step times does one speculative cycle cost?',
        devilsAdvocateFollowup: 'What happens if alpha is high enough that beta=0.9 but your draft model is half as slow as the target (c=0.5)?',
        directExplanation:
          'Each cycle emits E[emitted] tokens in time 1 + gamma*c target-steps, yielding speedup E[emitted] / (1 + gamma*c). Speculative decoding wins only when this ratio exceeds 1.0.',
        retestQuestion: 'If E[emitted]=2.5 and gamma=4, what is the largest cost ratio c that still speeds up serving?',
      },
    ],
  },

  'pytorch-prefix-cache-radix': {
    problemId: 'pytorch-prefix-cache-radix',
    topicTitle: 'Prefix Cache Matching & Radix KV Reuse',
    coreMentalModel:
      'Causal KV tensors depend on the entire preceding path, so block keys chain parent_id with tokens. Active requests pin their prefix chain via ref_count, and LRU eviction may only remove unpinned leaf blocks with zero children.',
    subskills: [
      {
        id: 'ttps-prefix-causal-key',
        name: 'Causal content-addressed keys',
        shortGoal: 'Chain parent IDs into block keys to prevent cross-prefix aliasing.',
        diagnosticProbe: {
          id: 'ttps-prefix-key-diag',
          kind: 'diagnostic',
          question:
            'Two prompts [1, 2, 3, 4] and [9, 8, 3, 4] share the second block [3, 4] with block_size=2. Why would keying purely by tuple(chunk_tokens) corrupt attention?',
          expectedConcepts: ['causal', 'history', 'attention', 'parent', 'alias'],
          contradictionProbe: 'Do the key and value vectors for tokens [3, 4] depend only on tokens 3 and 4?',
          devilsAdvocateFollowup: 'Would a longer block_size remove the aliasing bug?',
          directExplanation:
            'Causal self-attention computes KV states for [3, 4] conditioned on every preceding token. Keying by (parent_block_id, chunk_tokens) isolates diverging prefixes.',
          retestQuestion: 'What parent key belongs to the very first block (index 0) of any prompt?',
        },
        drills: [
          {
            id: 'ttps-prefix-key-d1',
            kind: 'find_flaw',
            question:
              'A cache stores partial trailing tokens [99] in the shared lookup table when block_size=2. What breaks on the next request starting with [99, 100]?',
            expectedConcepts: ['full', 'block', 'partial', 'boundary', 'waste'],
            contradictionProbe: 'Does a 1-token block occupy the same fixed-size slot as a full 2-token block?',
            devilsAdvocateFollowup: 'Why do serving engines share only full blocks instead of arbitrary token slices?',
            directExplanation:
              'Shared cache slots represent immutable full blocks of exact length block_size. Keeping partial tails unshared prevents fragmented slots and preserves uniform block addressing.',
            retestQuestion: 'For block_size=4 and a 10-token prompt, how many full blocks and tail tokens exist?',
          },
          {
            id: 'ttps-prefix-key-d2',
            kind: 'predict',
            question:
              'If blocks 0 and 2 match a query but block 1 misses, how many blocks may match_prefix reuse?',
            expectedConcepts: ['one', 'stop', 'contiguous', 'prefix', 'causal'],
            contradictionProbe: 'Can block 2 share KV states if its parent block 1 differs?',
            devilsAdvocateFollowup: 'Is a non-contiguous token match ever valid in standard causal attention?',
            directExplanation:
              'Only block 0 matches. Matching stops immediately at the first missing block because every subsequent KV state depends causally on the altered prefix.',
            retestQuestion: 'Should match_prefix increment ref_count or update LRU timestamps?',
          },
        ],
      },
      {
        id: 'ttps-prefix-refcount',
        name: 'Reference counting and pinning',
        shortGoal: 'Track shared block lifetimes across concurrent active requests.',
        diagnosticProbe: {
          id: 'ttps-prefix-ref-diag',
          kind: 'diagnostic',
          question:
            'Requests r1 and r2 share root block A. When r1 finishes and calls unpin, why must block A remain un-evictable?',
          expectedConcepts: ['refcount', 'shared', 'pinned', 'active', 'decrement'],
          contradictionProbe: 'What is block A ref_count after r1 unpins?',
          devilsAdvocateFollowup: 'When is it finally legal to mark block A as eligible for eviction?',
          directExplanation:
            'Both requests incremented ref_count to 2. Unpinning r1 drops it to 1, keeping A pinned while r2 still reads it. Only when ref_count reaches 0 with no children can A be evicted.',
          retestQuestion: 'If a single request r1 hits block A twice in a row after unpinning, what happens if insert_and_pin rejects duplicate req_ids?',
        },
        drills: [
          {
            id: 'ttps-prefix-ref-d1',
            kind: 'explain_why',
            question:
              'Why is updating last_access during both insert_and_pin and unpin useful for LRU eviction quality?',
            expectedConcepts: ['recency', 'active', 'fresh', 'evict', 'order'],
            contradictionProbe: 'Imagine a long-running request finishes after an idle request already left the cache—which prefix was used more recently?',
            devilsAdvocateFollowup: 'Could skipping last_access update on unpin prematurely evict a heavily shared system prompt?',
            directExplanation:
              'A block pinned by a long request was actively read until unpin time. Updating last_access on unpin keeps recently finished active prefixes fresher than long-idle cached branches.',
            retestQuestion: 'What happens to a block if its ref_count reaches 0 while another cached child block still points to it?',
          },
          {
            id: 'ttps-prefix-ref-d2',
            kind: 'predict',
            question:
              'A cache holds unpinned parent A and unpinned leaf B. A new request arrives that matches A and needs a new child block C. Can evicting A make room for C?',
            expectedConcepts: ['protect', 'matched', 'prefix', 'leaf', 'only'],
            contradictionProbe: 'What happens to the KV chain of the incoming request if you evict the very block it just matched?',
            devilsAdvocateFollowup: 'Which block should be evicted instead?',
            directExplanation:
              'Matched prefix blocks must be protected during eviction planning. Evict unpinned leaf B instead so parent A survives for the new child C.',
            retestQuestion: 'What if the incoming request needed 2 new blocks instead of 1 when capacity is 2?',
          },
        ],
      },
      {
        id: 'ttps-prefix-leaf-lru',
        name: 'Leaf-only LRU eviction and cascading',
        shortGoal: 'Maintain radix tree integrity while reclaiming idle branches.',
        diagnosticProbe: {
          id: 'ttps-prefix-lru-diag',
          kind: 'diagnostic',
          question:
            'Why is evicting an unpinned internal node forbidden even when its ref_count is zero and its timestamp is older than its children?',
          expectedConcepts: ['child', 'chain', 'broken', 'orphan', 'leaf'],
          contradictionProbe: 'What happens to a child block lookup and causal prefix if its parent disappears from the cache?',
          devilsAdvocateFollowup: 'Does evicting a leaf ever unlock its parent for eviction later?',
          directExplanation:
            'Removing an internal block orphans every descendant and breaks the causal KV chain. Evict leaves first; once a parent loses its last child and has ref_count zero, it becomes an evictable leaf.',
          retestQuestion: 'Suppose A -> B -> C are all unpinned with capacity 3 and a new request needs 2 fresh blocks. In what exact order are they evicted?',
        },
        drills: [
          {
            id: 'ttps-prefix-lru-d1',
            kind: 'apply',
            question:
              'After unpinning branch A->B at tick 2 and branch A->C at tick 5, which single block is evicted when space runs short?',
            expectedConcepts: ['leaf', 'older', 'timestamp', 'preserve', 'parent'],
            contradictionProbe: 'Which of A, B, and C are evictable leaves, and which carries the oldest last_access timestamp?',
            devilsAdvocateFollowup: 'Why does evicting B leave A and C completely intact for future hits?',
            directExplanation:
              'Only leaves B and C are eligible. B has the older timestamp (tick 2 < tick 5), so B is evicted while shared parent A and newer leaf C remain cached.',
            retestQuestion: 'Once B is gone, how many evictable blocks remain if A and C are both unpinned?',
          },
          {
            id: 'ttps-prefix-lru-d2',
            kind: 'find_flaw',
            question:
              'If your victim-selection loop forgets to decrement the parent child count during planning, which multi-block eviction case fails?',
            expectedConcepts: ['cascade', 'chain', 'unlock', 'false', 'oom'],
            contradictionProbe: 'After planning to evict leaf C in chain A->B->C, is B still considered an internal node?',
            devilsAdvocateFollowup: 'Would a single-block eviction test catch that bug?',
            directExplanation:
              'A single-block eviction never needs to climb the tree. Multi-block allocations must simulate removing each planned leaf so newly exposed parents can be reclaimed without raising a false MemoryError.',
            retestQuestion: 'Why must simulated child counts live outside the real block dict until planning succeeds?',
          },
        ],
      },
      {
        id: 'ttps-prefix-atomicity',
        name: 'Atomic allocation and OOM safety',
        shortGoal: 'Guarantee failed inserts leave cache state completely unchanged.',
        diagnosticProbe: {
          id: 'ttps-prefix-oom-diag',
          kind: 'diagnostic',
          question:
            'Why must you verify that enough victims exist BEFORE deleting blocks or incrementing ref_count on matched prefix blocks?',
          expectedConcepts: ['atomic', 'rollback', 'corrupt', 'leak', 'unchanged'],
          contradictionProbe: 'What happens to cache hit rate and refcounts if you evict one leaf, bump a matched refcount, and then run out of space?',
          devilsAdvocateFollowup: 'Could a leaked refcount permanently brick a block slot?',
          directExplanation:
            'Mutating early leaks pinned refcounts and discards valid cached blocks on failure. Planning evictions in advance guarantees all-or-nothing atomicity before throwing MemoryError.',
          retestQuestion: 'What should stats()["evictions"] report after a rejected insert_and_pin call?',
        },
        drills: [
          {
            id: 'ttps-prefix-oom-d1',
            kind: 'explain_why',
            question:
              'When evicting leaves in a loop, why does the cache also need to delete the evicted block key from the hash map in addition to popping it from blocks?',
            expectedConcepts: ['stale', 'dangling', 'lookup', 'keyerror', 'consistent'],
            contradictionProbe: 'What would the next match_prefix call return if the old key stayed in key_to_block?',
            devilsAdvocateFollowup: 'What second data structure links to the evicted block and must be updated?',
            directExplanation:
              'Leaving a stale key causes match_prefix to return a dangling block ID that crashes downstream. Delete from both key_to_block and the parent children set together.',
            retestQuestion: 'How do you keep a cached parent consistent when its only child is evicted?',
          },
          {
            id: 'ttps-prefix-oom-d2',
            kind: 'predict',
            question:
              'How does choosing a smaller block_size affect prefix hit granularity versus metadata overhead?',
            expectedConcepts: ['finer', 'granularity', 'hits', 'metadata', 'overhead'],
            contradictionProbe: 'If two prompts share 15 tokens, how many full blocks match under block_size=16 versus block_size=4?',
            devilsAdvocateFollowup: 'Why do production servers not simply pick block_size=1?',
            directExplanation:
              'Smaller blocks capture shorter shared prefixes (12 of 15 tokens vs 0 of 15), boosting hits, but dramatically increase hash table entries, refcount bookkeeping, and GPU scatter-gather overhead.',
            retestQuestion: 'What block count does a 15-token prefix yield for block_size=16?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttps-prefix-final-1',
        kind: 'final_integrative',
        question:
          'Trace a capacity-3, block_size-2 cache where r1 pins [1,2,3,4], unpins, r2 pins [1,2,5,6], unpins, and r3 requests [1,2,7,8,9,10]: which blocks match, which get evicted, and why is every invariant preserved?',
        expectedConcepts: ['reuse', 'protect', 'evict', 'leaf', 'older', 'parent'],
        contradictionProbe: 'Could block [1,2] be evicted to make room for r3?',
        devilsAdvocateFollowup: 'What changes if r3 had requested [11,12,13,14,15,16] instead?',
        directExplanation:
          'r3 matches shared root [1,2] (protected) and needs 2 new blocks with 0 free slots. Both leaves [3,4] and [5,6] are unpinned and evicted in LRU order, leaving [1,2] pinned plus the 2 new suffix blocks.',
        retestQuestion: 'What would happen if r1 had stayed pinned when r3 arrived?',
      },
      {
        id: 'ttps-prefix-final-2',
        kind: 'final_integrative',
        question:
          'Why do production radix caches pair the hash map with a doubly linked list or min-heap of unpinned leaves instead of scanning every block on eviction?',
        expectedConcepts: ['complexity', 'linear', 'logarithmic', 'constant', 'latency', 'leaf'],
        contradictionProbe: 'How fast is scanning all N blocks when a GPU holds 100,000 KV blocks?',
        devilsAdvocateFollowup: 'When a leaf gains a child or becomes pinned, what extra bookkeeping maintains the fast structure?',
        directExplanation:
          'A full scan costs O(N) per eviction. Maintaining only eligible unpinned leaves in a min-heap (O(log N)) or LRU linked list (O(1)) removes evicted leaves quickly without stalling scheduling.',
        retestQuestion: 'Which two transitions move a block into or out of the evictable leaf set?',
      },
    ],
  },

  'pytorch-continuous-batching': {
    problemId: 'pytorch-continuous-batching',
    topicTitle: 'Iteration-Level Continuous Batching Simulator',
    coreMentalModel:
      'Static batching locks every slot until the longest request finishes, creating straggler bubbles. Continuous batching runs an outer tick loop that retires finished decoders immediately and refills freed slots with waiting FCFS requests on the very next tick.',
    subskills: [
      {
        id: 'ttps-cb-straggler',
        name: 'Straggler bubbles in static batching',
        shortGoal: 'Quantify wasted slot ticks caused by heterogeneous decode lengths.',
        diagnosticProbe: {
          id: 'ttps-cb-strag-diag',
          kind: 'diagnostic',
          question:
            'With max_batch_size=2, one request needs 11 total steps and another needs 3. How many wasted slot ticks does static batching incur in that batch?',
          expectedConcepts: ['eight', 'bubble', 'longest', 'padding', 'idle'],
          contradictionProbe: 'When can the shorter request release its slot in request-level static batching?',
          devilsAdvocateFollowup: 'Does the longer request suffer any wasted slot ticks itself?',
          directExplanation:
            'The batch runs until tick 11 for the straggler. The shorter request finishes its own work at tick 3 and sits idle for 11 - 3 = 8 wasted slot ticks.',
          retestQuestion: 'What is wasted_slot_ticks when every request in the batch has identical length?',
        },
        drills: [
          {
            id: 'ttps-cb-strag-d1',
            kind: 'predict',
            question:
              'Four requests arrive at t=0: one takes 11 ticks and three take 3 ticks, with max_batch_size=2. How much shorter is continuous batching makespan than static batching?',
            expectedConcepts: ['three', 'fourteen', 'eleven', 'refill', 'bubble'],
            contradictionProbe: 'In continuous batching, when does the third request enter the freed slot?',
            devilsAdvocateFollowup: 'Could continuous batching finish faster than 11 ticks here?',
            directExplanation:
              'Static finishes batch 1 at 11 and batch 2 at 14. Continuous refills the freed slot at ticks 3, 6, and 9 so all short requests finish inside the long request window, giving makespan 11 (3 ticks faster).',
            retestQuestion: 'Which fundamental lower bound prevents any scheduler from beating makespan 11?',
          },
          {
            id: 'ttps-cb-strag-d2',
            kind: 'explain_why',
            question:
              'Why does real LLM serving exhibit far larger static-batching penalties than fixed-shape computer vision inference?',
            expectedConcepts: ['variance', 'length', 'autoregressive', 'stopping', 'heterogeneous'],
            contradictionProbe: 'Do two images in a ResNet batch take radically different numbers of forward steps?',
            devilsAdvocateFollowup: 'What token event makes LLM decode duration unpredictable at arrival time?',
            directExplanation:
              'Vision inference has fixed work per input. Autoregressive decoding emits variable lengths until EOS, creating heavy-tailed stragglers that trap static batches.',
            retestQuestion: 'Why does average latency drop even more sharply than makespan under continuous batching?',
          },
        ],
      },
      {
        id: 'ttps-cb-tick-loop',
        name: 'Iteration-level admission and retirement',
        shortGoal: 'Order slot admission, step execution, and exit cleanly per tick.',
        diagnosticProbe: {
          id: 'ttps-cb-tick-diag',
          kind: 'diagnostic',
          question:
            'If a request finishes its last decode step during tick t, on which tick is its slot first available to an admitted waiting request?',
          expectedConcepts: ['next', 'tick', 'immediately', 'retire', 'free'],
          contradictionProbe: 'Can the exiting request and incoming request both run inside tick t on the same slot?',
          devilsAdvocateFollowup: 'What happens if you check arrivals before retiring finished requests at t+1?',
          directExplanation:
            'It finishes at timestamp t+1 (end of tick t), so its slot is empty at the start of tick t+1 and immediately accepts the next waiting FCFS request.',
          retestQuestion: 'What is the completion timestamp of a request arriving at 0 with prefill_steps=1 and decode_steps=1?',
        },
        drills: [
          {
            id: 'ttps-cb-tick-d1',
            kind: 'find_flaw',
            question:
              'A simulator computes prefill_done = t instead of t + 1 when remaining_prefill drops to 0 during tick t. Which off-by-one error appears?',
            expectedConcepts: ['zero', 'ttft', 'end', 'tick', 'off'],
            contradictionProbe: 'If a request starts at tick 0 with prefill_steps=1, how many ticks elapsed when prefill completes?',
            devilsAdvocateFollowup: 'How does the same error affect completion and latency metrics?',
            directExplanation:
              'Tick t covers interval [t, t+1), so finishing during tick t completes at timestamp t+1. Recording t reports TTFT=0 for a 1-step prefill and understates every latency by 1.',
            retestQuestion: 'For arrival=5, start=5, prefill_steps=2, what exact values do prefill_done and ttft take?',
          },
          {
            id: 'ttps-cb-tick-d2',
            kind: 'apply',
            question:
              'If active is empty at t=4 and the next unarrived request has arrival=100000, why should the loop jump t directly to 100000?',
            expectedConcepts: ['jump', 'idle', 'gap', 'complexity', 'exact'],
            contradictionProbe: 'Does advancing tick by tick from 4 to 99999 change any queue state or metric?',
            devilsAdvocateFollowup: 'Can you jump t when active is still non-empty?',
            directExplanation:
              'When active is empty, no work runs until the next arrival, so jumping produces identical metrics in O(1) time instead of spinning through idle iterations.',
            retestQuestion: 'Does jumping t preserve the correct slot_utilization denominator makespan * max_batch_size?',
          },
        ],
      },
      {
        id: 'ttps-cb-metrics',
        name: 'Metrics, throughput, and slot utilization',
        shortGoal: 'Compare static and continuous schedulers on identical denominators.',
        diagnosticProbe: {
          id: 'ttps-cb-metrics-diag',
          kind: 'diagnostic',
          question:
            'Why is useful_ticks / (makespan * max_batch_size) a better apples-to-apples utilization metric than useful_ticks / (useful_ticks + wasted_slot_ticks)?',
          expectedConcepts: ['denominator', 'idle', 'tail', 'capacity', 'compare'],
          contradictionProbe: 'What would useful_ticks / (useful_ticks + wasted_slot_ticks) always report for continuous batching?',
          devilsAdvocateFollowup: 'If a single request arrives at t=100 with max_batch_size=4, should utilization look like 100%?',
          directExplanation:
            'Since continuous batching defines wasted_slot_ticks=0, the second formula always outputs 1.0 and hides idle capacity and tail drain. Dividing by makespan * max_batch_size measures real slot occupancy.',
          retestQuestion: 'What is slot_utilization for 11 total request ticks finishing at makespan=104 with max_batch_size=1?',
        },
        drills: [
          {
            id: 'ttps-cb-metrics-d1',
            kind: 'predict',
            question:
              'Two requests arrive together with identical prefill_steps=2, decode_steps=3, and max_batch_size=2. How do static and continuous batching compare across every metric?',
            expectedConcepts: ['identical', 'equal', 'zero', 'bubble', 'parity'],
            contradictionProbe: 'Does either request finish before the other in this trace?',
            devilsAdvocateFollowup: 'Why is this uniform case still a great regression test?',
            directExplanation:
              'Both finish at tick 5 with zero bubble, identical makespan, latency, TTFT, throughput, and 1.0 utilization. It isolates scheduler parity when no straggler exists.',
            retestQuestion: 'What happens to parity if a third identical request arrives at t=1?',
          },
          {
            id: 'ttps-cb-metrics-d2',
            kind: 'explain_why',
            question:
              'Why must requests be sorted by (arrival, original_index) before scheduling when the input list is unsorted?',
            expectedConcepts: ['deterministic', 'tie', 'fcfs', 'order', 'fair'],
            contradictionProbe: 'What happens if two requests share arrival=0 and your sort is unstable?',
            devilsAdvocateFollowup: 'Why compare both schedulers using the exact same tie-breaking rule?',
            directExplanation:
              'Sorting by (arrival, original_index) guarantees strict FCFS order and deterministic tie-breaking, preventing input permutation from skewing comparisons between schedulers.',
            retestQuestion: 'Which request runs first if req[0] has arrival=5 and req[1] has arrival=0?',
          },
        ],
      },
      {
        id: 'ttps-cb-limits',
        name: 'Real-world tradeoffs beyond simple slots',
        shortGoal: 'Connect slot-based continuous batching to KV memory and prefill interference.',
        diagnosticProbe: {
          id: 'ttps-cb-limits-diag',
          kind: 'diagnostic',
          question:
            'In a real GPU serving engine, why can admitting a new request into a free batch slot still be blocked even when len(active) < max_batch_size?',
          expectedConcepts: ['memory', 'kv', 'capacity', 'preemption', 'budget'],
          contradictionProbe: 'What hardware resource grows with every generated token in the active batch?',
          devilsAdvocateFollowup: 'What happens to existing decoders if a huge prompt immediately occupies the freed slot?',
          directExplanation:
            'Admission is bounded by free KV-cache blocks as well as max_batch_size, and a giant prefill in the freed slot can stall active decode iterations without chunked prefill.',
          retestQuestion: 'Which scheduling technique breaks a long prefill across multiple iterations to protect decode latency?',
        },
        drills: [
          {
            id: 'ttps-cb-limits-d1',
            kind: 'explain_why',
            question:
              'Why do continuous batching engines keep separate per-request KV page tables instead of one contiguous [B, S, H] tensor?',
            expectedConcepts: ['dynamic', 'append', 'fragmentation', 'contiguous', 'paged'],
            contradictionProbe: 'What happens to a contiguous batch tensor when one sequence exits and a shorter one joins?',
            devilsAdvocateFollowup: 'How does non-contiguous paging affect memory waste?',
            directExplanation:
              'Variable lifetimes and lengths cause constant churn and external fragmentation in contiguous tensors. PagedAttention lets requests allocate and free independent KV blocks cleanly.',
            retestQuestion: 'How does continuous batching reduce peak GPU latency variance even before chunking?',
          },
          {
            id: 'ttps-cb-limits-d2',
            kind: 'apply',
            question:
              'Under heavy-tailed arrivals, why does static batching suffer higher queueing wait for late-arriving short requests?',
            expectedConcepts: ['head', 'line', 'block', 'batch', 'boundary'],
            contradictionProbe: 'Can a short request arriving at t=1 join a batch started at t=0 in static batching?',
            devilsAdvocateFollowup: 'Even if a slot finishes at t=3, what must the late arrival wait for?',
            directExplanation:
              'Static batching exhibits head-of-line blocking: late arrivals wait not only for free slots but for the entire active batch straggler to terminate before forming the next batch.',
            retestQuestion: 'Which metric directly captures that extra wait before a request emits its first token?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttps-cb-final-1',
        kind: 'final_integrative',
        question:
          'On the straggler workload (long=1+10, three short=1+2, B=2), how do static and continuous batching differ in makespan, wasted slot ticks, average latency, and what exact mechanism drives the gain?',
        expectedConcepts: ['makespan', 'eleven', 'fourteen', 'wasted', 'refill', 'latency'],
        contradictionProbe: 'Which exact tick does each short request finish under continuous batching?',
        devilsAdvocateFollowup: 'Did total useful compute ticks change between the two schedulers?',
        directExplanation:
          'Total useful work is 20 ticks for both. Static takes makespan 14 with 8 wasted ticks and 12.5 avg latency; continuous refills immediately at ticks 3, 6, and 9 for makespan 11, 0 wasted ticks, and 7.25 avg latency.',
        retestQuestion: 'How does throughput change in requests per tick from static to continuous?',
      },
      {
        id: 'ttps-cb-final-2',
        kind: 'final_integrative',
        question:
          'Why is iteration-level continuous batching necessary but not sufficient for smooth inter-token latency when long prompts arrive mid-stream?',
        expectedConcepts: ['prefill', 'spike', 'decode', 'stall', 'chunked', 'budget'],
        contradictionProbe: 'What happens to every active decoder on the tick a 4000-token prompt enters the batch unchunked?',
        devilsAdvocateFollowup: 'How does separating or chunking prefill fix that spike without reverting to static batching?',
        directExplanation:
          'Admitting a giant prompt forces all active decoders to wait for one massive prefill forward pass, spiking ITL. Chunked prefill or disaggregated pools cap per-tick prefill work while keeping slot refill immediate.',
        retestQuestion: 'Which scheduling priority keeps decode ITL bounded to 1 tick in chunked prefill?',
      },
    ],
  },

  'pytorch-chunked-prefill': {
    problemId: 'pytorch-chunked-prefill',
    topicTitle: 'Chunked Prefill Hybrid Batch Scheduler',
    coreMentalModel:
      'Every tick enforces a hard token budget. Active decoding sequences claim 1 token each first; only the leftover budget drains prefill tokens in chunks across partial and newly admitted prompts, guaranteeing smooth decode ITL.',
    subskills: [
      {
        id: 'ttps-chunk-budget',
        name: 'Decode-first priority and token budget',
        shortGoal: 'Reserve 1 token per decoder before allocating prefill chunks.',
        diagnosticProbe: {
          id: 'ttps-chunk-budget-diag',
          kind: 'diagnostic',
          question:
            'With token_budget=6 and 2 active decoding sequences, how many tokens may an arriving 20-token prompt prefill on this tick?',
          expectedConcepts: ['four', 'remaining', 'budget', 'decode', 'first'],
          contradictionProbe: 'How much of the budget do the 2 active decoders claim before prefill runs?',
          devilsAdvocateFollowup: 'If you gave the prompt all 6 tokens instead, what happens to the decoders ITL?',
          directExplanation:
            'Decoders reserve 2 tokens first, leaving 6 - 2 = 4 tokens for the prompt chunk. That guarantees zero stalls for the decoders while advancing the prompt steadily.',
          retestQuestion: 'How many total ticks does the 20-token prompt need if both decoders stay active throughout?',
        },
        drills: [
          {
            id: 'ttps-chunk-budget-d1',
            kind: 'find_flaw',
            question:
              'A scheduler admits the new prompt first, allocating min(budget, prompt_tokens), and runs decode only if budget remains. Which latency metric explodes?',
            expectedConcepts: ['itl', 'stall', 'decode', 'starve', 'tail'],
            contradictionProbe: 'What is the decode progress on every tick while a 20-token prompt drains a budget of 6?',
            devilsAdvocateFollowup: 'Would total throughput still look high during that starvation window?',
            directExplanation:
              'Prefill-first scheduling starves active decoders for multiple consecutive ticks, spiking inter-token latency (ITL) even though aggregate token utilization stays at 100%.',
            retestQuestion: 'Under decode-first scheduling, what condition guarantees ITL == 1 on every tick?',
          },
          {
            id: 'ttps-chunk-budget-d2',
            kind: 'predict',
            question:
              'What happens on a tick where token_budget=4, 1 decoder is active, partial prefill p1 has 1 prompt token left, and waiting request p2 has 4 prompt tokens?',
            expectedConcepts: ['one', 'two', 'finish', 'residual', 'chunk'],
            contradictionProbe: 'How much budget remains after the decoder and p1 are both served?',
            devilsAdvocateFollowup: 'Does p1 transition to decoding during this tick or at the end of the tick?',
            directExplanation:
              'The decoder takes 1 token, p1 takes its final 1 token, and p2 receives the remaining 2 tokens in the very same tick. Total tokens equal 4, meeting the budget exactly.',
            retestQuestion: 'On the following tick, how many active decoders receive priority tokens?',
          },
        ],
      },
      {
        id: 'ttps-chunk-seq-cap',
        name: 'Sequence concurrency vs token budget',
        shortGoal: 'Enforce max_active_seqs independently of spare token budget.',
        diagnosticProbe: {
          id: 'ttps-chunk-cap-diag',
          kind: 'diagnostic',
          question:
            'Why can a scheduler have spare token_budget left on a tick and still refuse to admit the next arrived waiting request?',
          expectedConcepts: ['active', 'limit', 'sequences', 'capacity', 'memory'],
          contradictionProbe: 'Which second constraint bounds len(decoding) + len(prefilling)?',
          devilsAdvocateFollowup: 'What counts toward max_active_seqs: only decoding requests, or partially prefilled ones too?',
          directExplanation:
            'Both decoding and partially prefilled sequences hold KV state and count toward max_active_seqs. When their sum hits the cap, waiting requests must wait even with unused token budget.',
          retestQuestion: 'With token_budget=16 and max_active_seqs=2, how many tokens execute if two 2-token prompts arrive?',
        },
        drills: [
          {
            id: 'ttps-chunk-cap-d1',
            kind: 'explain_why',
            question:
              'Why should partially-prefilled requests be continued before admitting brand-new waiting requests?',
            expectedConcepts: ['finish', 'ttft', 'kv', 'memory', 'occupancy'],
            contradictionProbe: 'What happens if you spread a fixed budget thinly across ten half-prefilled prompts instead of finishing one?',
            devilsAdvocateFollowup: 'Which metric worsens most when every prompt stalls at 90% completion?',
            directExplanation:
              'Finishing in-flight prefills minimizes TTFT and frees waiting sequence slots sooner, avoiding bloated KV memory held by incomplete prompts.',
            retestQuestion: 'What happens if a request finishes its last prompt token mid-tick?',
          },
          {
            id: 'ttps-chunk-cap-d2',
            kind: 'predict',
            question:
              'If max_active_seqs=3 and token_budget=2, what happens once three requests enter decoding simultaneously?',
            expectedConcepts: ['stall', 'exceed', 'priority', 'itl', 'starve'],
            contradictionProbe: 'Can three decoders each get 1 token inside a budget of 2?',
            devilsAdvocateFollowup: 'What simple admission invariant prevents decode starvation?',
            directExplanation:
              'Only two decoders can execute per tick, forcing the third decoder to stall with ITL > 1. Keeping max_active_seqs <= token_budget guarantees stall-free decoding.',
            retestQuestion: 'Which metric in our simulator catches a bug where total_tokens exceeds token_budget?',
          },
        ],
      },
      {
        id: 'ttps-chunk-transitions',
        name: 'State transitions and exact ITL measurement',
        shortGoal: 'Separate prefill completion from first autoregressive decode tick.',
        diagnosticProbe: {
          id: 'ttps-chunk-trans-diag',
          kind: 'diagnostic',
          question:
            'A request finishes its final prefill token during tick 5 and receives its first decode step during tick 6. What are its prefill_done, first ITL, and why?',
          expectedConcepts: ['six', 'one', 'seven', 'timestamp', 'interval'],
          contradictionProbe: 'At what timestamp is token 0 emitted relative to tick 5?',
          devilsAdvocateFollowup: 'If you moved the request into decoding BEFORE Phase 1 on tick 5, what bug would happen?',
          directExplanation:
            'Token 0 emits at end of tick 5 (timestamp 6). Token 1 executes during tick 6 and emits at timestamp 7. Their difference gives ITL = 7 - 6 = 1 tick cleanly.',
          retestQuestion: 'What ITL list results if a decoder runs uninterrupted for 6 decode tokens?',
        },
        drills: [
          {
            id: 'ttps-chunk-trans-d1',
            kind: 'find_flaw',
            question:
              'A bug appends tick t+1 to token_times even for a decoding request that was skipped because remaining_budget hit zero. How does that hide stalls?',
            expectedConcepts: ['fake', 'progress', 'mask', 'stall', 'itl'],
            contradictionProbe: 'Should an unserved decoder emit a token timestamp on that tick?',
            devilsAdvocateFollowup: 'How does max_decode_itl reveal true stalls when only served requests append timestamps?',
            directExplanation:
              'Recording a timestamp without serving the token fakes ITL=1 and masks decode starvation. Only append t+1 for decoders actually allocated a token.',
            retestQuestion: 'If a decoder ran at tick 2, stalled at tick 3, and ran at tick 4, what ITL value appears?',
          },
          {
            id: 'ttps-chunk-trans-d2',
            kind: 'apply',
            question:
              'Why is it essential to keep prefill_chunks separate from prefill_done when diagnosing slow TTFT?',
            expectedConcepts: ['sliced', 'contention', 'queue', 'overhead', 'chunks'],
            contradictionProbe: 'Can a 4-token prompt have TTFT=10 while prefill_chunks=1?',
            devilsAdvocateFollowup: 'What does prefill_chunks=5 tell you compared to high waiting time?',
            directExplanation:
              'High TTFT with prefill_chunks=1 signals queueing behind max_active_seqs. High prefill_chunks signals heavy slicing due to scarce leftover token budget from active decoders.',
            retestQuestion: 'If a 20-token prompt arrives with 2 active decoders and budget=6, what is prefill_chunks?',
          },
        ],
      },
      {
        id: 'ttps-chunk-hardware',
        name: 'Arithmetic intensity and optimal budget sizing',
        shortGoal: 'Link chunked prefill token budget to real GPU rooflines.',
        diagnosticProbe: {
          id: 'ttps-chunk-hw-diag',
          kind: 'diagnostic',
          question:
            'Why does piggybacking prefill chunks onto a decode batch improve hardware efficiency compared to running decode alone?',
          expectedConcepts: ['bandwidth', 'compute', 'reuse', 'weights', 'intensity'],
          contradictionProbe: 'Does adding prefill tokens to a decode forward pass require reading model weights an extra time?',
          devilsAdvocateFollowup: 'What roofline risk occurs if the token budget is set way too large?',
          directExplanation:
            'Both decode and prefill share the exact same weight read from HBM. Piggybacking prefill raises arithmetic intensity (compute-bound chunks utilize idle tensor cores), while capping the budget limits step latency.',
          retestQuestion: 'How does optimal token_budget shift when moving to a GPU with much higher memory bandwidth?',
        },
        drills: [
          {
            id: 'ttps-chunk-hw-d1',
            kind: 'explain_why',
            question:
              'In Sarathi-Serve, why can a tiny token budget actually lower total throughput compared to a moderate chunk size?',
            expectedConcepts: ['fixed', 'overhead', 'launch', 'weight', 'amortize'],
            contradictionProbe: 'What fixed cost is paid on every single forward iteration regardless of batch tokens?',
            devilsAdvocateFollowup: 'Why does a real GPU step follow T(k) = alpha + beta*k instead of pure linear k?',
            directExplanation:
              'Every tick pays fixed weight-read and kernel-launch overhead alpha. Tiny budgets trigger more iterations and re-read weights repeatedly instead of amortizing alpha across more tokens.',
            retestQuestion: 'What happens to token_utilization when only 2 decoders run under a huge budget of 512?',
          },
          {
            id: 'ttps-chunk-hw-d2',
            kind: 'predict',
            question:
              'When comparing chunked prefill against disaggregated serving, which hardware constraint favors disaggregation?',
            expectedConcepts: ['interference', 'isolation', 'scaling', 'link', 'independent'],
            contradictionProbe: 'Can chunked prefill eliminate KV-cache bandwidth contention between large prefills and decoders on the same GPU?',
            devilsAdvocateFollowup: 'What new bottleneck does disaggregation introduce in exchange for isolation?',
            directExplanation:
              'Disaggregation isolates compute-heavy prefill and bandwidth-heavy decode onto separate GPU pools with independent parallelism, trading co-located interference for KV-cache network transfer latency.',
            retestQuestion: 'When is chunked prefill simpler or cheaper than disaggregation?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttps-chunk-final-1',
        kind: 'final_integrative',
        question:
          'With two active decoders (started at t=0, prompt=2, decode=6) and a 20-token prompt arriving at t=1 under token_budget=6 and max_active_seqs=3, what are the chunk sizes, prefill_done timestamp, and why does max_decode_itl stay 1?',
        expectedConcepts: ['budget', 'four', 'five', 'chunks', 'six', 'decode'],
        contradictionProbe: 'On which ticks does the big prompt receive tokens?',
        devilsAdvocateFollowup: 'What would change if a third decoder arrived ahead of the big prompt?',
        directExplanation:
          'Decoders finish prefill at t=1, then claim 2 tokens per tick leaving 4 tokens for the big prompt across ticks 1..5 (5 chunks). It finishes prefill at timestamp 6 while both decoders maintain ITL=1 throughout.',
        retestQuestion: 'What is peak_tokens_per_tick and budget_violations for this trace?',
      },
      {
        id: 'ttps-chunk-final-2',
        kind: 'final_integrative',
        question:
          'How do token_budget and max_active_seqs interact to jointly guarantee bounded ITL, bounded KV memory, and zero budget violations?',
        expectedConcepts: ['priority', 'budget', 'sequence', 'kv', 'bounded', 'invariant'],
        contradictionProbe: 'Which failure occurs if token_budget is unbounded while max_active_seqs is tight?',
        devilsAdvocateFollowup: 'Which failure occurs if max_active_seqs exceeds token_budget?',
        directExplanation:
          'max_active_seqs bounds concurrent KV residency; token_budget caps per-iteration FLOPs/latency; and keeping max_active_seqs <= token_budget with decode-first priority guarantees zero decode stalls.',
        retestQuestion: 'How would you verify budget adherence programmatically across every tick in a trace?',
      },
    ],
  },

  'pytorch-disaggregated-serving': {
    problemId: 'pytorch-disaggregated-serving',
    topicTitle: 'Disaggregated Prefill & Decode Serving Simulator',
    coreMentalModel:
      'Model serving as a three-stage tandem pipeline: prefill min-heap -> KV transfer link -> decode min-heap. Re-sorting by kv_ready_ms allows short prompts to overtake long ones, cleanly decoupling compute scaling from bandwidth scaling.',
    subskills: [
      {
        id: 'ttps-disagg-units',
        name: 'Latency decomposition and unit discipline',
        shortGoal: 'Convert tokens/sec rates cleanly into millisecond timestamps.',
        diagnosticProbe: {
          id: 'ttps-disagg-units-diag',
          kind: 'diagnostic',
          question:
            'With arrival=10 ms, prompt=1000 tokens, prefill_tps=10000 tok/s, kv_bytes=4096 B/tok, link=1024000 B/ms, output=50 tokens, and decode_tps=100 tok/s, what are TTFT, TPOT, and total latency?',
          expectedConcepts: ['hundred', 'four', 'ten', 'total', 'milliseconds'],
          contradictionProbe: 'How many milliseconds is 1000 tokens at 10000 tokens per second?',
          devilsAdvocateFollowup: 'How do TTFT and total latency change if you forget to subtract arrival=10 ms?',
          directExplanation:
            'Prefill=100 ms, transfer=4 ms, decode=500 ms (10 ms/tok). With no queueing, TTFT=104 ms, TPOT=10 ms, and total_ms = 104 + 500 = 604 ms.',
          retestQuestion: 'Which exact identity connects total_ms, ttft_ms, tpot_ms, and output_tokens?',
        },
        drills: [
          {
            id: 'ttps-disagg-units-d1',
            kind: 'find_flaw',
            question:
              'A solution computes prefill_ms = prompt_tokens / prefill_tps without multiplying by 1000. How large is the error in the resulting TTFT?',
            expectedConcepts: ['factor', 'thousand', 'seconds', 'milliseconds', 'scale'],
            contradictionProbe: 'Which unit does tokens divided by tokens-per-second produce?',
            devilsAdvocateFollowup: 'How does that bug distort the balance between prefill compute and KV transfer delay?',
            directExplanation:
              'Dividing by tok/s yields seconds, understating compute duration by 1000x relative to millisecond transfer times and arrival timestamps.',
            retestQuestion: 'What formula converts decode_tps to milliseconds per output token?',
          },
          {
            id: 'ttps-disagg-units-d2',
            kind: 'predict',
            question:
              'If kv_bytes_per_token doubles while prompt_tokens and link bandwidth stay fixed, which latency metric increases and does TPOT change?',
            expectedConcepts: ['transfer', 'ttft', 'unchanged', 'tpot', 'total'],
            contradictionProbe: 'Does decode compute speed depend on the initial prompt KV transfer time?',
            devilsAdvocateFollowup: 'Could heavy transfer shift queueing order at the decode pool?',
            directExplanation:
              'Transfer delay doubles, increasing TTFT and total_ms by the same delta. TPOT stays identical because decode worker bandwidth determines per-token generation speed.',
            retestQuestion: 'How do you handle output_tokens=0 safely when computing tpot_ms?',
          },
        ],
      },
      {
        id: 'ttps-disagg-heaps',
        name: 'Independent min-heap worker pools',
        shortGoal: 'Track earliest worker availability across prefill and decode pools.',
        diagnosticProbe: {
          id: 'ttps-disagg-heap-diag',
          kind: 'diagnostic',
          question:
            'Why must a request start time at either worker pool be max(ready_time, earliest_worker_free) instead of just earliest_worker_free?',
          expectedConcepts: ['max', 'arrival', 'idle', 'causality', 'start'],
          contradictionProbe: 'What happens if a worker has been idle since t=0 and a request arrives at t=50?',
          devilsAdvocateFollowup: 'What is queue wait when ready_time exceeds earliest_worker_free?',
          directExplanation:
            'A request cannot start before it arrives. Taking max(ready_time, free_time) prevents time travel on idle workers and leaves queue wait at 0 when workers are free.',
          retestQuestion: 'How are the two heaps initialized before dispatching any request?',
        },
        drills: [
          {
            id: 'ttps-disagg-heap-d1',
            kind: 'apply',
            question:
              'Three identical prompts finish prefill and KV transfer simultaneously at 110 ms and share 1 decode worker taking 100 ms each. What are their three decode queue waits?',
            expectedConcepts: ['zero', 'hundred', 'two', 'queue', 'serialize'],
            contradictionProbe: 'When does the decode worker become free after serving q0 and then q1?',
            devilsAdvocateFollowup: 'How does decode queueing impact TTFT versus TPOT for q2?',
            directExplanation:
              'q0 enters immediately (0 ms queue), q1 waits 100 ms until 210 ms, and q2 waits 200 ms until 310 ms. TTFT spikes by 200 ms while TPOT stays flat.',
            retestQuestion: 'If you add a second decode worker, what are the three queue waits now?',
          },
          {
            id: 'ttps-disagg-heap-d2',
            kind: 'explain_why',
            question:
              'Why is a min-heap ideal for worker assignment across num_prefill_workers or num_decode_workers?',
            expectedConcepts: ['earliest', 'logarithmic', 'greedy', 'fifo', 'assign'],
            contradictionProbe: 'Which worker should always receive the next waiting request to minimize queueing delay?',
            devilsAdvocateFollowup: 'Does pushing the updated free time back preserve the heap invariant automatically?',
            directExplanation:
              'Popping the minimum free time always picks the earliest available worker in O(log W) time, implementing exact FCFS multi-server queueing cleanly.',
            retestQuestion: 'What tie-breaking order decides between two requests with identical kv_ready_ms?',
          },
        ],
      },
      {
        id: 'ttps-disagg-overtake',
        name: 'KV-ready ordering and overtaking',
        shortGoal: 'Re-order decode dispatch by completion of prefill plus KV transfer.',
        diagnosticProbe: {
          id: 'ttps-disagg-over-diag',
          kind: 'diagnostic',
          question:
            'Request A (long prompt) arrives at 0 ms and reaches kv_ready=220 ms. Request B (short prompt) arrives at 5 ms on a second prefill worker and reaches kv_ready=27 ms. Why must you re-sort before Stage 3?',
          expectedConcepts: ['overtake', 'ready', 'decode', 'head', 'order'],
          contradictionProbe: 'If decode dispatched strictly in original arrival order, what would the free decode worker do between 27 ms and 220 ms?',
          devilsAdvocateFollowup: 'Does overtaking violate FCFS at the decode pool?',
          directExplanation:
            'Dispatched by kv_ready_ms, B enters the decode pool at 27 ms instead of stalling behind A for 193 ms. That is true FCFS at the decode queue and eliminates artificial head-of-line blocking.',
          retestQuestion: 'Which sort key ensures deterministic tie-breaking when two requests hit kv_ready_ms simultaneously?',
        },
        drills: [
          {
            id: 'ttps-disagg-over-d1',
            kind: 'find_flaw',
            question:
              'A pipeline pushes requests to the decode heap inside the prefill loop immediately after computing kv_ready_ms. When does that break?',
            expectedConcepts: ['out', 'order', 'multiple', 'prefill', 'overtake'],
            contradictionProbe: 'When num_prefill_workers > 1, is prefill completion order guaranteed to equal arrival order?',
            devilsAdvocateFollowup: 'Could that bug stay hidden in tests with num_prefill_workers=1?',
            directExplanation:
              'With 1 prefill worker and proportional transfer, FIFO order holds roughly; with multiple prefill workers, shorter prompts finish earlier and must be sorted by kv_ready_ms before decode assignment.',
            retestQuestion: 'What minimal two-request test exposes a missing Stage 3 sort by kv_ready_ms?',
          },
          {
            id: 'ttps-disagg-over-d2',
            kind: 'predict',
            question:
              'In a disaggregated system where KV transfer runs over an uncontested point-to-point link, does prefill worker count directly affect transfer_ms?',
            expectedConcepts: ['no', 'independent', 'bytes', 'bandwidth', 'queue'],
            contradictionProbe: 'Which variables appear in prompt_tokens * kv_bytes_per_token / link_bytes_per_ms?',
            devilsAdvocateFollowup: 'In a real cluster with a shared fabric, how could more prefill workers indirectly increase transfer latency?',
            directExplanation:
              'Per-request transfer_ms depends only on prompt size, KV bytes/token, and link bandwidth. In real clusters, however, shared NICs introduce congestion when many prefills burst together.',
            retestQuestion: 'Which stage queue absorbs bursts arriving faster than decode workers can drain them?',
          },
        ],
      },
      {
        id: 'ttps-disagg-slo',
        name: 'Pool utilization and SLO attainment',
        shortGoal: 'Diagnose bottlenecks and tune prefill:decode ratios against SLOs.',
        diagnosticProbe: {
          id: 'ttps-disagg-slo-diag',
          kind: 'diagnostic',
          question:
            'If prefill_utilization is 0.16 and decode_utilization is 0.92 with failing TTFT SLOs, which pool is the bottleneck and why?',
          expectedConcepts: ['decode', 'bottleneck', 'queue', 'utilization', 'scale'],
          contradictionProbe: 'Which queue is accumulating wait time when decode utilization approaches saturation?',
          devilsAdvocateFollowup: 'Would adding more prefill workers fix TTFT in this regime?',
          directExplanation:
            'Decode is saturated, inflating decode_queue_ms and therefore TTFT. Adding prefill workers only floods the decode queue faster; scaling decode workers relieves both utilization and TTFT.',
          retestQuestion: 'Why does SLO attainment require checking BOTH ttft_slo_ms and tpot_slo_ms simultaneously?',
        },
        drills: [
          {
            id: 'ttps-disagg-slo-d1',
            kind: 'explain_why',
            question:
              'Why is makespan_ms equal to max(decode_end_ms) used in the denominator of both pool utilizations?',
            expectedConcepts: ['window', 'elapsed', 'common', 'compare', 'ratio'],
            contradictionProbe: 'If you divided each pool by its own last completion time, what would look artificially inflated?',
            devilsAdvocateFollowup: 'What does low prefill utilization tell you on a single long-decode request?',
            directExplanation:
              'Using the shared makespan measures each pool busy fraction over the same wall-clock window, exposing pipeline imbalance (e.g., prefill sits idle while decode finishes the tail).',
            retestQuestion: 'What value should slo_attainment return if both SLO thresholds are None?',
          },
          {
            id: 'ttps-disagg-slo-d2',
            kind: 'apply',
            question:
              'How does prompt length versus output length determine the cost-optimal ratio of prefill to decode workers?',
            expectedConcepts: ['ratio', 'prompt', 'output', 'balance', 'throughput'],
            contradictionProbe: 'How does the required P:D ratio differ between a RAG workload (4000 prompt, 50 output) and a coding workload (200 prompt, 1000 output)?',
            devilsAdvocateFollowup: 'Why can colocated serving not tune that ratio independently?',
            directExplanation:
              'Match pool service rates to offered load: N_P * prefill_tps / P ≈ N_D * decode_tps / D. Heavy-prompt RAG shifts workers to prefill, while long generation shifts workers to decode.',
            retestQuestion: 'What happens to KV transfer overhead relative to total latency in the long-prompt RAG regime?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttps-disagg-final-1',
        kind: 'final_integrative',
        question:
          'When two requests arrive at 0 and 5 ms across 2 prefill workers and 1 decode worker so the shorter prompt finishes prefill and transfer first, what are the stage timestamps, why does overtaking happen, and why is slo_attainment 0.5?',
        expectedConcepts: ['prefill', 'transfer', 'overtake', 'decode', 'ttft', 'slo'],
        contradictionProbe: 'Why did the long request miss its SLO even with zero decode queue wait?',
        devilsAdvocateFollowup: 'How would doubling link_bytes_per_ms change the long request TTFT?',
        directExplanation:
          'The short request reaches kv_ready at 27 ms and takes the decode worker immediately, meeting both SLOs. The long request finishes prefill+transfer at 220 ms with zero decode queue wait, yet still misses its 50 ms TTFT SLO.',
        retestQuestion: 'What single system change could help a 200 ms prefill meet a 50 ms TTFT SLO?',
      },
      {
        id: 'ttps-disagg-final-2',
        kind: 'final_integrative',
        question:
          'Compare disaggregated serving against colocated chunked prefill: what exact latency penalty does disaggregation pay, what interference does it eliminate, and which workload ratio wins with each?',
        expectedConcepts: ['transfer', 'isolation', 'scaling', 'kv', 'interference', 'ratio'],
        contradictionProbe: 'When is KV transfer latency negligible compared to decode duration?',
        devilsAdvocateFollowup: 'When does a slow interconnect completely erase the benefit of disaggregation?',
        directExplanation:
          'Disaggregation eliminates co-located prefill/decode interference and enables independent pool scaling, paying KV transfer delay P*b_KV/B_link. Fast interconnects and skewed prompt/output mixes favor disaggregation; slow links favor colocated chunked prefill.',
        retestQuestion: 'Which formula gives the maximum tolerable kv_bytes_per_token for a fixed transfer budget?',
      },
    ],
  },
};
