import type { SocraticProblemBlueprint } from './types.ts';

export const EXTRA_TT_PAYWALL_QUANT_SOCRATIC: Record<string, SocraticProblemBlueprint> = {
  'pytorch-token-sampling': {
    problemId: 'pytorch-token-sampling',
    topicTitle: 'Temperature, Top-k & Top-p Nucleus Sampling',
    coreMentalModel:
      'Rescale logits safely into probabilities via max-shifting, prune the tail by rank (top-k) and cumulative mass (top-p) while keeping at least one token, renormalize to 1.0, and map u in [0, 1) through the prefix CDF.',
    subskills: [
      {
        id: 'ttpq-samp-temp',
        name: 'Temperature scaling and greedy limit',
        shortGoal: 'Scale logits safely and handle T = 0 without division errors.',
        diagnosticProbe: {
          id: 'ttpq-samp-temp-diag',
          kind: 'diagnostic',
          question:
            'Why does subtracting max(z / T) before exponentiating keep softmax exact while eliminating overflow for logits around 1000?',
          expectedConcepts: ['shift', 'invariant', 'factor', 'cancel', 'overflow'],
          contradictionProbe: 'What happens to exp(-m) when it appears in both the numerator and the denominator?',
          devilsAdvocateFollowup: 'Could subtracting the max ever cause every single exponential term to underflow to zero?',
          directExplanation:
            'Factoring out exp(m) cancels identically between numerator and denominator. The largest shifted exponent equals 0, so its term is exactly 1.0 while all others stay in (0, 1].',
          retestQuestion: 'What value does the argmax logit take after subtracting the shifted maximum?',
        },
        drills: [
          {
            id: 'ttpq-samp-temp-d1',
            kind: 'find_flaw',
            question:
              'Why does computing softmax(logits) first and raising probabilities to 1/T risk crashing at T = 0.0 instead of returning greedy argmax?',
            expectedConcepts: ['zero', 'division', 'greedy', 'argmax', 'limit'],
            contradictionProbe: 'What occurs when a naive implementation evaluates z / 0.0?',
            devilsAdvocateFollowup: 'If two logits tie for the maximum at T = 0.0, how should you keep selection deterministic?',
            directExplanation:
              'Dividing by zero fails before any limit is reached. Handle T == 0.0 as a dedicated branch returning a one-hot vector at the lowest argmax index.',
            retestQuestion: 'What probability vector should T = 0.0 return for logits [3.0, 5.0, 5.0]?',
          },
          {
            id: 'ttpq-samp-temp-d2',
            kind: 'predict',
            question:
              'As temperature decreases from 2.0 to 0.25 on distinct logits, how do the entropy and argmax probability change?',
            expectedConcepts: ['entropy', 'decreases', 'argmax', 'sharper', 'concentrate'],
            contradictionProbe: 'How does multiplying logit gaps by 4x reshape the exponential ratios?',
            devilsAdvocateFollowup: 'Does lowering temperature ever reorder which token has the highest probability?',
            directExplanation:
              'Smaller temperature widens gaps between scaled logits, concentrating mass onto the argmax and monotonically lowering entropy without changing token ordering.',
            retestQuestion: 'What distribution do finite logits approach as temperature tends toward infinity?',
          },
        ],
      },
      {
        id: 'ttpq-samp-topk',
        name: 'Top-k truncation and tie-breaking',
        shortGoal: 'Retain exactly k candidates deterministically before renormalizing.',
        diagnosticProbe: {
          id: 'ttpq-samp-topk-diag',
          kind: 'diagnostic',
          question:
            'Why should top-k tie-breaking sort by (-logits[i], i) instead of relying purely on floating-point probabilities at very low temperature?',
          expectedConcepts: ['tie', 'underflow', 'logit', 'deterministic', 'index'],
          contradictionProbe: 'What happens to exp(-1000) for two distinct runner-up logits at T = 1e-3?',
          devilsAdvocateFollowup: 'Does comparing raw logits preserve the same ordering when probabilities do not underflow?',
          directExplanation:
            'Extreme temperatures can squash distinct smaller logits into equal 0.0 floats. Sorting by (-logits[i], i) preserves true rank and breaks exact ties toward the lower ID.',
          retestQuestion: 'With logits [4.0, 2.0, 1.0, 2.0] and top_k = 2, which indices survive?',
        },
        drills: [
          {
            id: 'ttpq-samp-topk-d1',
            kind: 'find_flaw',
            question:
              'What happens to downstream sampling if you zero out non-top-k entries without dividing the remaining probabilities by their sum?',
            expectedConcepts: ['renormalize', 'sum', 'mass', 'bias', 'tail'],
            contradictionProbe: 'Where does a draw u = 0.9 land if the kept probabilities only sum to 0.7?',
            devilsAdvocateFollowup: 'Would dividing by the raw total work instead of the kept subset sum?',
            directExplanation:
              'A truncated vector sums below 1.0, starving inverse-CDF draws above that sum or skewing probabilities. Divide strictly by the sum of surviving entries.',
            retestQuestion: 'If kept tokens had probabilities 0.4 and 0.2, what are their renormalized values?',
          },
          {
            id: 'ttpq-samp-topk-d2',
            kind: 'predict',
            question:
              'When top_k equals or exceeds the vocabulary size, how should the probability distribution change?',
            expectedConcepts: ['unchanged', 'all', 'vocabulary', 'mask', 'softmax'],
            contradictionProbe: 'Are any tokens excluded when k >= len(logits)?',
            devilsAdvocateFollowup: 'Should you raise an error when a user passes top_k larger than len(logits)?',
            directExplanation:
              'Every token stays eligible, so top-k acts as a no-op and passes the full softmax distribution through unchanged.',
            retestQuestion: 'Why must top_k = 0 still raise a ValueError even though top_k > V is allowed?',
          },
        ],
      },
      {
        id: 'ttpq-samp-topp',
        name: 'Top-p nucleus minimal prefix',
        shortGoal: 'Keep the inclusive minimal high-mass set and always preserve top-1.',
        diagnosticProbe: {
          id: 'ttpq-samp-topp-diag',
          kind: 'diagnostic',
          question:
            'Why must you append the current token to the nucleus before checking whether cumulative probability has reached top_p?',
          expectedConcepts: ['inclusive', 'threshold', 'prefix', 'top-1', 'empty'],
          contradictionProbe: 'What would the nucleus contain if p_0 = 0.95 and top_p = 0.5 with a pre-append check?',
          devilsAdvocateFollowup: 'If cumulative mass stops at 0.79 and adding the next token jumps to 0.92 for top_p = 0.8, why keep it?',
          directExplanation:
            'Checking after appending ensures the minimal prefix satisfies sum >= top_p and guarantees at least the top-1 token always survives instead of yielding an empty set.',
          retestQuestion: 'For sorted probs [0.5, 0.3, 0.15, 0.05] and top_p = 0.8, which tokens remain?',
        },
        drills: [
          {
            id: 'ttpq-samp-topp-d1',
            kind: 'apply',
            question:
              'How does combining top_k = 3 before top_p = 0.7 differ from applying top_p = 0.7 directly on probabilities [0.4, 0.3, 0.2, 0.1]?',
            expectedConcepts: ['renormalize', 'cumulative', 'shift', 'subset', 'order'],
            contradictionProbe: 'What are the renormalized top-3 probabilities before the top-p scan starts?',
            devilsAdvocateFollowup: 'Could the two orders ever keep a different number of tokens on another distribution?',
            directExplanation:
              'Renormalizing after top-k raises each surviving token mass from p_i to p_i / 0.9, so the prefix hits 0.7 earlier and can prune tokens that standalone top-p would keep.',
            retestQuestion: 'After dropping the 0.1 token and renormalizing, what cumulative mass do the first two tokens hold?',
          },
          {
            id: 'ttpq-samp-topp-d2',
            kind: 'find_flaw',
            question:
              'Why does checking cum > top_p instead of cum >= top_p break exact-boundary nucleus tests?',
            expectedConcepts: ['strict', 'boundary', 'minimal', 'extra', 'token'],
            contradictionProbe: 'Suppose the first two tokens sum to 0.80 exactly and top_p is 0.80?',
            devilsAdvocateFollowup: 'Could floating-point rounding ever make 0.5 + 0.3 slightly below 0.8?',
            directExplanation:
              'Strict inequality needlessly pulls in a third token when mass already reaches top_p. Use >= to return the minimal qualifying prefix.',
            retestQuestion: 'For probs [0.6, 0.2, 0.2] and top_p = 0.8, what fraction does token 1 get after renormalization?',
          },
        ],
      },
      {
        id: 'ttpq-samp-cdf',
        name: 'Deterministic inverse-CDF sampling',
        shortGoal: 'Map uniform draws u in [0, 1) cleanly across zero-masked entries.',
        diagnosticProbe: {
          id: 'ttpq-samp-cdf-diag',
          kind: 'diagnostic',
          question:
            'Why does the condition u < cdf handle u = 0.0 correctly when index 0 was masked out to probability 0.0?',
          expectedConcepts: ['strict', 'skip', 'zero', 'first', 'positive'],
          contradictionProbe: 'What would u <= cdf return at index 0 when u = 0.0 and probs[0] = 0.0?',
          devilsAdvocateFollowup: 'What safeguard covers the case where rounded probs sum to 0.9999999999999999 and u is right below 1.0?',
          directExplanation:
            'With strict u < cdf, zero-mass tokens leave cdf at 0.0 so 0.0 < 0.0 is false and masked tokens are skipped. A fallback tracks the last nonzero token for float rounding.',
          retestQuestion: 'Which token does sample_token return for probs [0.0, 0.4, 0.6, 0.0] at u = 0.0 and at u = 0.9999999999999999?',
        },
        drills: [
          {
            id: 'ttpq-samp-cdf-d1',
            kind: 'find_flaw',
            question:
              'What bug occurs if the fallback at the end of inverse-CDF sampling returns len(probs) - 1 instead of the last positive-probability index?',
            expectedConcepts: ['masked', 'zero', 'fallback', 'invalid', 'token'],
            contradictionProbe: 'What if the highest token ID was explicitly pruned by top-k?',
            devilsAdvocateFollowup: 'When can that fallback actually trigger on a well-normalized float vector?',
            directExplanation:
              'Returning len(probs) - 1 can emit a forbidden zero-probability token when floating-point sums stop slightly short of 1.0. Return the last index with p > 0.0.',
            retestQuestion: 'What happens if you track last_nonzero inside the same prefix-sum loop?',
          },
          {
            id: 'ttpq-samp-cdf-d2',
            kind: 'predict',
            question:
              'Why must u be restricted to the half-open interval [0.0, 1.0) rather than allowing u = 1.0?',
            expectedConcepts: ['interval', 'half-open', 'measure', 'uniform', 'cdf'],
            contradictionProbe: 'Does any interval [F_{i-1}, F_i) of a normalized CDF contain 1.0 under strict inequality?',
            devilsAdvocateFollowup: 'Is standard Python random.random() guaranteed to stay below 1.0?',
            directExplanation:
              'Partitioning [0, 1) assigns every token exact measure p_i with no endpoint ambiguity. Rejecting u >= 1.0 matches standard RNG contracts.',
            retestQuestion: 'What exact range of u selects token 1 for probabilities [0.25, 0.5, 0.25]?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttpq-samp-final-1',
        kind: 'final_integrative',
        question:
          'Walk through logits [1000, 1002, 1002, 999] with T = 0.5, top_k = 3, top_p = 0.9, and u = 0.45: what stays, what is zeroed, and which token wins?',
        expectedConcepts: ['shift', 'tie', 'nucleus', 'renormalize', 'cdf', 'index'],
        contradictionProbe: 'Which token drops first at the top-k stage?',
        devilsAdvocateFollowup: 'Why does the tied pair receive identical weight yet split the u interval asymmetrically?',
        directExplanation:
          'Max-shifting gives scaled differences [-4, 0, 0, -6]. Top-k=3 keeps indices 1, 2, 0. Index 0 has tiny mass exp(-4), so indices 1 and 2 alone exceed 0.9 and each renormalize to ~0.5; u = 0.45 lands on index 1.',
        retestQuestion: 'Which token wins if u increases to 0.55 under the same parameters?',
      },
      {
        id: 'ttpq-samp-final-2',
        kind: 'final_integrative',
        question:
          'A decoding engine passes unit tests at T = 1.0 but occasionally outputs masked-out token IDs and NaNs on long prompts. Which three bugs in this pipeline explain both symptoms?',
        expectedConcepts: ['overflow', 'renormalize', 'fallback', 'zero', 'temperature', 'cdf'],
        contradictionProbe: 'What connects a missing max-shift to NaN while connecting tail rounding to forbidden token IDs?',
        devilsAdvocateFollowup: 'Could a single bug at T = 0.0 also look like NaN in production?',
        directExplanation:
          'Missing max-shift causes exp overflow/NaN; dividing by 0 at T = 0 or missing renormalization skews CDF totals; and falling back to len(probs) - 1 emits masked tail tokens.',
        retestQuestion: 'Which minimal regression test catches all three failure modes in one run?',
      },
    ],
  },
  'pytorch-groupwise-int4-quant': {
    problemId: 'pytorch-groupwise-int4-quant',
    topicTitle: 'Group-Wise INT4 Weight Quantization & Nibble Packing',
    coreMentalModel:
      'Partition weights into contiguous groups of size G, map each group onto unsigned [0..15] with an affine (scale, zero_point) that preserves zero and handles constant blocks without division by zero, and pack two 4-bit nibbles into every byte.',
    subskills: [
      {
        id: 'ttpq-int4-affine',
        name: 'Asymmetric affine scaling and zero-point',
        shortGoal: 'Choose scale and integer zero-point within [0..15] cleanly.',
        diagnosticProbe: {
          id: 'ttpq-int4-affine-diag',
          kind: 'diagnostic',
          question:
            'Why does expanding a group range to [min(0, w_min), max(0, w_max)] guarantee that the quantized zero-point stays inside [0, 15]?',
          expectedConcepts: ['zero', 'bounds', 'ratio', 'unsigned', 'clamp'],
          contradictionProbe: 'What happens to -w_min / scale if every weight in the group lies in [10.0, 25.0]?',
          devilsAdvocateFollowup: 'What quantization accuracy trade-off do you pay when a group is strictly positive and far from zero?',
          directExplanation:
            'Because r_min <= 0 <= r_max, -r_min / (r_max - r_min) lies in [0, 1], keeping zp in [0..15] and guaranteeing zero has an exact code. Positive-only groups lose grid resolution below w_min.',
          retestQuestion: 'For a group spanning [-3.0, 12.0], what are scale and zero_point?',
        },
        drills: [
          {
            id: 'ttpq-int4-affine-d1',
            kind: 'apply',
            question:
              'When reconstructing a weight with (q - zp) * scale, why is zero error exactly 0.0 whenever q equals zp?',
            expectedConcepts: ['exact', 'offset', 'multiply', 'zero', 'grid'],
            contradictionProbe: 'Does scale magnitude affect the product (zp - zp) * scale?',
            devilsAdvocateFollowup: 'Could that property still hold if zero_point were rounded in float rather than stored as an integer?',
            directExplanation:
              'An integer zero_point places 0.0 directly on a representable grid point, so (zp - zp) * scale evaluates identically to 0.0 regardless of scale.',
            retestQuestion: 'What happens if a symmetric INT4 grid is used instead for skewed ranges like [-1.0, 14.0]?',
          },
          {
            id: 'ttpq-int4-affine-d2',
            kind: 'find_flaw',
            question:
              'Why does omitting clamping on q = round(w / scale) + zp break nibble packing on edge weights?',
            expectedConcepts: ['overflow', 'nibble', 'mask', 'wrap', 'bounds'],
            contradictionProbe: 'What happens to q = 16 after applying q & 0x0F?',
            devilsAdvocateFollowup: 'Can floating-point rounding alone push w_max / scale + zp past 15.0?',
            directExplanation:
              'Bit-masking 16 wraps silently to 0, flipping the largest weight to the smallest code. Clamping to [0, 15] prevents wraparound distortion.',
            retestQuestion: 'Which value does a negative code -1 wrap to if passed straight into & 0x0F?',
          },
        ],
      },
      {
        id: 'ttpq-int4-pack',
        name: 'Two-nibble byte packing and unpacking',
        shortGoal: 'Pack and recover consecutive 4-bit integers with zero bit bleed.',
        diagnosticProbe: {
          id: 'ttpq-int4-pack-diag',
          kind: 'diagnostic',
          question:
            'How do you encode consecutive values q_0 and q_1 into one byte and recover each nibble independently without sign or bit bleed?',
          expectedConcepts: ['shift', 'mask', 'high', 'low', 'byte'],
          contradictionProbe: 'What happens if you unpack the high nibble without masking after shifting?',
          devilsAdvocateFollowup: 'Why does byte count equal ceil(N / 2) rather than floor(N / 2) for odd tensor lengths?',
          directExplanation:
            'Pack with ((q_0 & 0x0F) << 4) | (q_1 & 0x0F). Unpack even indices via (b >> 4) & 0x0F and odd indices via b & 0x0F, tracking orig_len to ignore any padded trailing nibble.',
          retestQuestion: 'Which integer byte value packs hi = 10 and lo = 3?',
        },
        drills: [
          {
            id: 'ttpq-int4-pack-d1',
            kind: 'find_flaw',
            question:
              'If you omit storing orig_len and dequantize every nibble in packed_bytes, what breaks on a tensor of length 15?',
            expectedConcepts: ['extra', 'padding', 'length', 'ghost', 'element'],
            contradictionProbe: 'How many nibbles exist inside 8 packed bytes?',
            devilsAdvocateFollowup: 'Can checking whether the final nibble is zero tell you if it was padding?',
            directExplanation:
              'Eight bytes hold 16 nibbles, fabricating a ghost 16th weight because a valid weight can legitimately quantize to 0. Always slice or loop up to orig_len.',
            retestQuestion: 'How many packed bytes hold 1025 weights?',
          },
          {
            id: 'ttpq-int4-pack-d2',
            kind: 'predict',
            question:
              'What happens to the reconstructed vector if the pack step uses (hi << 4) | lo while the unpack step treats the low nibble as the even index?',
            expectedConcepts: ['swap', 'adjacent', 'pair', 'order', 'nibble'],
            contradictionProbe: 'Which indices exchange places inside every byte?',
            devilsAdvocateFollowup: 'Would a constant-weight test detect this byte-ordering mismatch?',
            directExplanation:
              'Every adjacent pair (2b, 2b+1) swaps positions inside its group. Constant tests mask the bug, so test distinct ordered inputs.',
            retestQuestion: 'Which byte value verifies immediately that hi and lo are not swapped?',
          },
        ],
      },
      {
        id: 'ttpq-int4-const',
        name: 'Zero-range constant group handling',
        shortGoal: 'Avoid division by zero while recovering constant blocks exactly.',
        diagnosticProbe: {
          id: 'ttpq-int4-const-diag',
          kind: 'diagnostic',
          question:
            'Why does setting scale = 0.0 for a constant non-zero group like [5.0, 5.0, 5.0] prevent exact dequantization under (q - zp) * scale?',
          expectedConcepts: ['zero', 'multiply', 'collapse', 'recover', 'constant'],
          contradictionProbe: 'Can any integer difference (q - zp) multiplied by 0.0 return 5.0?',
          devilsAdvocateFollowup: 'How can you encode positive and negative constants with exact error 0 while keeping scale >= 0 and q, zp in [0, 15]?',
          directExplanation:
            'Multiplying by zero always collapses the block to 0.0. Use scale = c, zp = 0, q = 1 for positive c and scale = -c, zp = 1, q = 0 for negative c.',
          retestQuestion: 'What (scale, zp, q) triple recovers -3.5 exactly without dividing by zero?',
        },
        drills: [
          {
            id: 'ttpq-int4-const-d1',
            kind: 'apply',
            question:
              'How should an all-zero group [0.0, 0.0, 0.0, 0.0] be quantized to keep scale well-defined and exact?',
            expectedConcepts: ['zero', 'scale', 'division', 'exact', 'branch'],
            contradictionProbe: 'What would happen if you ran r_max - r_min in a denominator for this group?',
            devilsAdvocateFollowup: 'Would setting scale = 1.0, zp = 0, q = 0 also reconstruct correctly?',
            directExplanation:
              'Branch before dividing and emit scale = 0.0, zp = 0, q = 0 so every entry reconstructs identically to 0.0 with no epsilon bias.',
            retestQuestion: 'Why is an explicit equality branch safer than adding an arbitrary epsilon to scale?',
          },
          {
            id: 'ttpq-int4-const-d2',
            kind: 'find_flaw',
            question:
              'Why can adding 1e-12 to scale on a tiny group range distort values when weights are scaled near 1e-15?',
            expectedConcepts: ['underflow', 'relative', 'bias', 'small', 'magnitude'],
            contradictionProbe: 'How big is the ratio 1e-15 / (1e-15 + 1e-12)?',
            devilsAdvocateFollowup: 'Does handling exact equality w_min == w_max eliminate this scale distortion?',
            directExplanation:
              'A hardcoded additive epsilon swamps legitimate small-magnitude weights and shrinks them toward zero. Branch explicitly on w_min == w_max instead.',
            retestQuestion: 'Which test value catches an overly large fixed epsilon in quantization?',
          },
        ],
      },
      {
        id: 'ttpq-int4-overhead',
        name: 'Group size vs MSE and metadata overhead',
        shortGoal: 'Quantify the rate-distortion trade-off between G, error, and effective bits.',
        diagnosticProbe: {
          id: 'ttpq-int4-overhead-diag',
          kind: 'diagnostic',
          question:
            'Why does one large outlier inside a 128-weight group degrade the MSE of the other 127 normal weights so severely?',
          expectedConcepts: ['scale', 'step', 'outlier', 'quantization', 'noise'],
          contradictionProbe: 'How much does the step size (r_max - r_min) / 15 jump when one weight hits 30.0?',
          devilsAdvocateFollowup: 'Does shrinking group_size eliminate quantization error for the outlier group itself?',
          directExplanation:
            'The outlier inflates the shared scale across all 128 weights, making step size coarse so normal values collapse onto a few codes. Smaller groups isolate the spike.',
          retestQuestion: 'How many weights suffer inflated step size from one outlier when G drops from 128 to 8?',
        },
        drills: [
          {
            id: 'ttpq-int4-overhead-d1',
            kind: 'apply',
            question:
              'With 4-bit weights, 16-bit scales, and 4-bit zero-points, what is the exact effective bits per weight for group_size = 32 versus 128?',
            expectedConcepts: ['amortize', 'metadata', 'overhead', 'twenty', 'bits'],
            contradictionProbe: 'How many metadata bits are added to each group in total?',
            devilsAdvocateFollowup: 'What extra memory cost appears if scales are stored in FP32 instead of FP16?',
            directExplanation:
              'Each group adds 16 + 4 = 20 metadata bits. Dividing by G gives 4.625 bits/weight at G = 32 versus 4.15625 bits/weight at G = 128.',
            retestQuestion: 'Which group size pushes effective bits per weight down to 4.3125?',
          },
          {
            id: 'ttpq-int4-overhead-d2',
            kind: 'predict',
            question:
              'As group_size drops toward 1, how do reconstruction accuracy and total storage compare to FP16?',
            expectedConcepts: ['bloat', 'metadata', 'exceed', 'fp16', 'worse'],
            contradictionProbe: 'At G = 1, how many bits do you store for every single weight?',
            devilsAdvocateFollowup: 'Why do production LLM kernels standardize around G = 64 or G = 128?',
            directExplanation:
              'At G = 1 you spend 4 + 20 = 24 bits per weight—worse than FP16. Groups of 64-128 keep overhead under 0.32 bits/weight while taming outliers.',
            retestQuestion: 'At what minimum group size does 4-bit + 20-bit metadata break even with FP16?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttpq-int4-final-1',
        kind: 'final_integrative',
        question:
          'For a 7B-parameter layer quantized at G = 64 with FP16 scales and INT4 zero-points, what is the total storage reduction versus BF16, and where does nibble unpacking happen during decode?',
        expectedConcepts: ['effective', 'bits', 'register', 'hbm', 'bandwidth', 'ratio'],
        contradictionProbe: 'Should unpacked FP16 weights ever be written back out to HBM?',
        devilsAdvocateFollowup: 'Why does spending extra ALU shifts to unpack inside registers still speed up decode?',
        directExplanation:
          'Effective width is 4 + 20/64 = 4.3125 bits/weight versus 16 bits/weight (~3.71x reduction). Kernels unpack nibbles on the fly inside registers/SRAM immediately before MACs so HBM only streams packed bytes.',
        retestQuestion: 'How does the reduction ratio change if you move from G = 64 to G = 128?',
      },
      {
        id: 'ttpq-int4-final-2',
        kind: 'final_integrative',
        question:
          'An INT4 quantizer works on Gaussian tensors with G = 128 but produces huge error on an odd-length tensor containing a constant negative channel and a single spike. Which three fixes restore exactness?',
        expectedConcepts: ['constant', 'zero', 'orig_len', 'padding', 'group', 'outlier'],
        contradictionProbe: 'Which error comes from the trailing byte, which from zero range, and which from scale inflation?',
        devilsAdvocateFollowup: 'Could raising scale precision to FP32 fix the spike-induced MSE without shrinking G?',
        directExplanation:
          'Encode constant negative groups as (scale=-c, zp=1, q=0), track orig_len to strip the padded nibble, and reduce group size to isolate the outlier from neighboring weights.',
        retestQuestion: 'Which of those three bugs would still fail even with zero outliers?',
      },
    ],
  },
  'pytorch-prefill-decode-roofline': {
    problemId: 'pytorch-prefill-decode-roofline',
    topicTitle: 'LLM Prefill vs Decode Roofline Analyzer',
    coreMentalModel:
      'Compare step arithmetic intensity (2 * N * B * T) / (weights + KV) against the hardware ridge point P_peak / B_HBM: below the ridge you are strictly HBM-bandwidth bound, and only lifting weight reuse (batching, prefill, or quantization) climbs the roof.',
    subskills: [
      {
        id: 'ttpq-roof-ridge',
        name: 'Ridge point and SI unit conversion',
        shortGoal: 'Compute the compute-vs-bandwidth crossover in FLOPs/byte cleanly.',
        diagnosticProbe: {
          id: 'ttpq-roof-ridge-diag',
          kind: 'diagnostic',
          question:
            'Why does dividing peak_tflops by hbm_bw_gbps directly miss a factor of 1000 when computing the ridge point?',
          expectedConcepts: ['tera', 'giga', 'thousand', 'units', 'flops'],
          contradictionProbe: 'How many FLOPs/s are in 1 TFLOP/s versus bytes/s in 1 GB/s?',
          devilsAdvocateFollowup: 'Does mixing binary GiB/s with decimal TFLOP/s shift the ridge point materially?',
          directExplanation:
            '1e12 / 1e9 equals 1000, so ridge_point = peak_tflops * 1000 / hbm_bw_gbps in FLOPs/byte. Omitting the factor underestimates the ridge by 1000x and misclassifies decode as compute-bound.',
          retestQuestion: 'What is the ridge point of an accelerator rated at 500 TFLOP/s and 2500 GB/s?',
        },
        drills: [
          {
            id: 'ttpq-roof-ridge-d1',
            kind: 'predict',
            question:
              'If a next-generation GPU doubles Tensor Core FLOP/s while keeping HBM bandwidth flat, how does the ridge point move?',
            expectedConcepts: ['doubles', 'higher', 'harder', 'batch', 'memory'],
            contradictionProbe: 'Does faster compute help a kernel that is already waiting on HBM?',
            devilsAdvocateFollowup: 'What happens to small-batch decode latency on that GPU?',
            directExplanation:
              'The ridge point doubles, requiring twice the arithmetic intensity (and 2x larger critical batch size) before new FLOP/s translate into decode speedup.',
            retestQuestion: 'What is the hardware utilization percentage if AI stays at half the new ridge?',
          },
          {
            id: 'ttpq-roof-ridge-d2',
            kind: 'apply',
            question:
              'At the exact ridge point, how do the pure compute time and pure memory transfer time compare?',
            expectedConcepts: ['equal', 'crossover', 'balance', 'same', 'time'],
            contradictionProbe: 'What do you get when substituting AI = P_peak / B_HBM into total_flops / P_peak?',
            devilsAdvocateFollowup: 'Why does the roofline specification classify exact equality AI == ridge as compute_bound?',
            directExplanation:
              'Both ceilings yield identical step time at the ridge point, making it the exact crossover where full compute utilization becomes achievable.',
            retestQuestion: 'Which time term dominates when AI drops to one-tenth of the ridge?',
          },
        ],
      },
      {
        id: 'ttpq-roof-ai',
        name: 'Prefill vs decode arithmetic intensity',
        shortGoal: 'Contrast weight reuse across token count and batch size.',
        diagnosticProbe: {
          id: 'ttpq-roof-ai-diag',
          kind: 'diagnostic',
          question:
            'Why does single-batch BF16 decode sit around 1 FLOP/byte while a 2048-token prefill climbs far past the H100 ridge point?',
          expectedConcepts: ['reuse', 'weights', 'matrix', 'vector', 'tokens'],
          contradictionProbe: 'How many times do you load the weight matrix for 1 token versus 2048 tokens?',
          devilsAdvocateFollowup: 'Why is the 2 * N FLOPs estimate per token independent of parameter precision?',
          directExplanation:
            'Each linear multiply-add costs 2 FLOPs regardless of dtype. Decode reads 2 bytes/param once for 2 FLOPs (AI <= 1), whereas prefill amortizes the same weight read across 2048 tokens.',
          retestQuestion: 'What is the weight-only arithmetic intensity of FP16 decode at batch size 1?',
        },
        drills: [
          {
            id: 'ttpq-roof-ai-d1',
            kind: 'predict',
            question:
              'In the memory-bound regime, how does attained_tflops scale if you double batch_size while ignoring KV cache traffic?',
            expectedConcepts: ['doubles', 'linear', 'intensity', 'bandwidth', 'reuse'],
            contradictionProbe: 'Does total_bytes_moved change when weights dominate?',
            devilsAdvocateFollowup: 'What stops attained_tflops from doubling forever as batch_size keeps growing?',
            directExplanation:
              'Total FLOPs double while weight bytes stay constant, so AI and attained TFLOP/s both double until hitting the peak_tflops ceiling at B*.',
            retestQuestion: 'What happens to per-step decode latency during that weight-bound doubling?',
          },
          {
            id: 'ttpq-roof-ai-d2',
            kind: 'find_flaw',
            question:
              'Why does forgetting to multiply kv_bytes_per_token_all_layers by batch_size * seq_len drastically overpredict long-context decode throughput?',
            expectedConcepts: ['context', 'batch', 'kv', 'bytes', 'traffic'],
            contradictionProbe: 'Which bytes must every concurrent sequence read from HBM at step L?',
            devilsAdvocateFollowup: 'At what point does KV cache bandwidth exceed model weight bandwidth?',
            directExplanation:
              'KV states are unique per sequence and grow linearly with seq_len. Omitting them undercounts memory traffic, inflating predicted AI and hiding latency blowup at long contexts.',
            retestQuestion: 'Why does GQA (grouped-query attention) help decode arithmetic intensity at long context?',
          },
        ],
      },
      {
        id: 'ttpq-roof-quant',
        name: 'Quantization and critical batch size',
        shortGoal: 'Derive break-even decode batch size B* and dtype scaling.',
        diagnosticProbe: {
          id: 'ttpq-roof-quant-diag',
          kind: 'diagnostic',
          question:
            'Why does the weight-only critical decode batch size B* = ceil(ridge * b_w / 2) depend on hardware and weight precision but not on num_params?',
          expectedConcepts: ['cancel', 'params', 'ratio', 'precision', 'hardware'],
          contradictionProbe: 'What happens to N in (2 * N * B) / (N * b_w)?',
          devilsAdvocateFollowup: 'Does that independence from N still hold once large KV caches dominate memory traffic?',
          directExplanation:
            'Parameter count cancels from numerator and denominator in weight-only AI = 2B / b_w. Only hardware balance (ridge) and bytes/param determine B*.',
          retestQuestion: 'How does B* change when compressing weights from BF16 (2 B) to INT4 (0.5 B)?',
        },
        drills: [
          {
            id: 'ttpq-roof-quant-d1',
            kind: 'apply',
            question:
              'On hardware with ridge point 295.22 FLOPs/byte, what is the critical batch size for BF16 versus INT4 decode?',
            expectedConcepts: ['ceil', '296', '74', 'four', 'factor'],
            contradictionProbe: 'If AI must satisfy AI >= ridge, why is rounding 295.22 down to 295 insufficient?',
            devilsAdvocateFollowup: 'Why must you round up with ceil rather than rounding to the nearest integer?',
            directExplanation:
              'BF16 needs ceil(295.22 * 2 / 2) = 296 sequences; INT4 cuts that 4x to ceil(295.22 * 0.5 / 2) = 74 sequences. Rounding down stays memory-bound.',
            retestQuestion: 'What is B* for FP8 (1 byte/param) on that same accelerator?',
          },
          {
            id: 'ttpq-roof-quant-d2',
            kind: 'find_flaw',
            question:
              'Why can naive math.ceil(ridge * w / 2.0) accidentally return 201 instead of 200 when exact arithmetic equals 200?',
            expectedConcepts: ['floating', 'rounding', 'epsilon', 'ceil', 'integer'],
            contradictionProbe: 'What does math.ceil(200.00000000000003) evaluate to in IEEE 754?',
            devilsAdvocateFollowup: 'How small should a guard epsilon be so it never hides a genuine fractional excess?',
            directExplanation:
              'Tiny IEEE 754 upward rounding nudges an exact integer above itself, causing ceil to jump by +1. Subtracting a tiny tolerance like 1e-12 avoids spurious overshoot.',
            retestQuestion: 'Which realistic hardware peak_tflops / hbm_bw_gbps pair can trigger floating-point overshoot inside math.ceil?',
          },
        ],
      },
      {
        id: 'ttpq-roof-time',
        name: 'Step latency and bottleneck regime',
        shortGoal: 'Compute exact step time from whichever roof binds first.',
        diagnosticProbe: {
          id: 'ttpq-roof-time-diag',
          kind: 'diagnostic',
          question:
            'Why is total_flops / attained_flops guaranteed to equal max(total_flops / peak_flops, total_bytes / hbm_bw)?',
          expectedConcepts: ['minimum', 'maximum', 'reciprocal', 'bottleneck', 'latency'],
          contradictionProbe: 'What happens to the reciprocal when you substitute attained = min(peak, AI * BW)?',
          devilsAdvocateFollowup: 'Which real-world overheads keep actual kernel step time above this ideal roofline lower bound?',
          directExplanation:
            'Dividing FLOPs by min(peak, FLOPs/bytes * BW) yields max(FLOPs/peak, bytes/BW). The roofline gives the hard physical lower bound on step duration.',
          retestQuestion: 'If a model reads 16 GB at 3200 GB/s while memory-bound, what is the minimum step_time_ms?',
        },
        drills: [
          {
            id: 'ttpq-roof-time-d1',
            kind: 'predict',
            question:
              'In a compute-bound prefill step, does compressing weights from BF16 to INT4 materially reduce step_time_ms under an ideal roofline?',
            expectedConcepts: ['unchanged', 'compute', 'bound', 'flops', 'ceiling'],
            contradictionProbe: 'Which resource sets step_time_ms when arithmetic intensity stays above the ridge?',
            devilsAdvocateFollowup: 'Could INT4 dequantization instructions actually slow down a compute-bound prefill?',
            directExplanation:
              'Compute time depends on total FLOPs and peak compute, not weight bytes. While still compute-bound, cutting HBM traffic barely moves latency—unless dequant adds ALU overhead.',
            retestQuestion: 'Why is disaggregated serving popular when prefill is compute-bound and decode is memory-bound?',
          },
          {
            id: 'ttpq-roof-time-d2',
            kind: 'find_flaw',
            question:
              'What happens if a function computes step_time_ms using peak_tflops unconditionally even for a memory-bound decode step?',
            expectedConcepts: ['optimistic', 'impossible', 'ignore', 'bandwidth', 'underestimate'],
            contradictionProbe: 'Can an H100 really emit an 8B BF16 decode token in 16 microseconds?',
            devilsAdvocateFollowup: 'By what factor does that mistake underestimate latency at AI = 1 and ridge = 295?',
            directExplanation:
              'It assumes infinite HBM bandwidth and underpredicts decode latency by the full ratio ridge / AI (~295x). Always divide by attained_flops.',
            retestQuestion: 'Which sanity check on attained_tflops catches that bug immediately?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttpq-roof-final-1',
        kind: 'final_integrative',
        question:
          'You serve a 70B model on an accelerator with ridge 295 FLOPs/byte. Why does INT4 cut single-batch decode latency nearly 4x at short context yet deliver shrinking gains at 32k context with batch 16?',
        expectedConcepts: ['weights', 'kv', 'dominate', 'traffic', 'intensity', 'amortize'],
        contradictionProbe: 'How do weight bytes compare with KV bytes as B * seq_len climbs toward 512k cached tokens?',
        devilsAdvocateFollowup: 'What technique shrinks the KV term directly without reducing weight precision further?',
        directExplanation:
          'At short context weights dominate total bytes, so INT4 cuts traffic ~4x. At large B * L, full-precision KV cache reads grow to rival or exceed INT4 weights, throttling the relative speedup.',
        retestQuestion: 'How would FP8 KV caching alter that long-context crossover?',
      },
      {
        id: 'ttpq-roof-final-2',
        kind: 'final_integrative',
        question:
          'When KV cache is small, how do batch_size = 1 prefill (T = 2048) and batch_size = 64 decode (T = 1) differ in total FLOPs, bytes moved, regime, and step time?',
        expectedConcepts: ['prefill', 'decode', 'compute', 'memory', 'ridge', 'reuse'],
        contradictionProbe: 'How does the total token count B * T compare between those two steps?',
        devilsAdvocateFollowup: 'Why does mixing both into one unchunked batch hurt decode TTFT/ITL?',
        directExplanation:
          'Prefill processes 2048 tokens (32x more FLOPs than B=64 decode) against similar weight traffic, putting prefill deep in compute-bound territory while B=64 BF16 decode stays memory-bound.',
        retestQuestion: 'How does chunked prefill balance the two phases inside a continuous batcher?',
      },
    ],
  },
  'pytorch-serving-metrics-slo': {
    problemId: 'pytorch-serving-metrics-slo',
    topicTitle: 'LLM Serving Telemetry: TTFT, TPOT, ITL & Goodput',
    coreMentalModel:
      'Measure responsiveness separately via TTFT (submit to first token), per-request decode pace via TPOT, and scheduler jitter via pooled ITLs—then judge true serving capacity by goodput: requests/sec meeting both latency SLOs.',
    subskills: [
      {
        id: 'ttpq-slo-defs',
        name: 'TTFT, TPOT and ITL definitions',
        shortGoal: 'Distinguish queueing/prefill latency from decode cadence and stalls.',
        diagnosticProbe: {
          id: 'ttpq-slo-defs-diag',
          kind: 'diagnostic',
          question:
            'Why does the denominator of TPOT equal (n - 1) rather than n for a request emitting n tokens?',
          expectedConcepts: ['gaps', 'intervals', 'first', 'ttft', 'count'],
          contradictionProbe: 'How many inter-token intervals lie between 3 emitted tokens?',
          devilsAdvocateFollowup: 'Why must TTFT be excluded from the numerator (t[-1] - t[0])?',
          directExplanation:
            'Token 0 latency is already accounted for by TTFT. The remaining n - 1 tokens span exactly n - 1 decode intervals, so dividing by n - 1 yields the true mean inter-token time.',
          retestQuestion: 'What is TPOT for a request arriving at 0 ms that emits tokens at [100, 120, 150] ms?',
        },
        drills: [
          {
            id: 'ttpq-slo-defs-d1',
            kind: 'find_flaw',
            question:
              'Why does computing TPOT as (t[-1] - t[0]) / (n - 1) crash on a single-token completion?',
            expectedConcepts: ['zero', 'division', 'single', 'token', 'guard'],
            contradictionProbe: 'What is n - 1 when len(token_timestamps_ms) == 1?',
            devilsAdvocateFollowup: 'Should a single-token request add a synthetic 0.0 gap into pooled ITLs?',
            directExplanation:
              'n - 1 is zero, causing ZeroDivisionError. Guard len(ts) == 1 to return TPOT = 0.0 and append zero ITL gaps because no inter-token transition occurred.',
            retestQuestion: 'What should ITL P50/P95/P99 report when every request in a batch generates only 1 token?',
          },
          {
            id: 'ttpq-slo-defs-d2',
            kind: 'predict',
            question:
              'If one request emits 100 tokens with a single 500 ms pause, why does pooled ITL expose the stall more sharply than TPOT?',
            expectedConcepts: ['average', 'dilute', 'pooled', 'tail', 'spike'],
            contradictionProbe: 'How much does a 500 ms gap add to the mean of 99 intervals?',
            devilsAdvocateFollowup: 'Could a long output request dominate pooled ITL percentiles over many short requests?',
            directExplanation:
              'TPOT averages the stall across 99 intervals (~+5 ms), hiding the freeze. Pooled ITL preserves the raw 500 ms gap right inside the tail percentiles.',
            retestQuestion: 'How do you monitor both per-request pacing and single-pause freezes simultaneously?',
          },
        ],
      },
      {
        id: 'ttpq-slo-pct',
        name: 'Linear-interpolated percentiles',
        shortGoal: 'Compute continuous Type 7 quantiles accurately on small batches.',
        diagnosticProbe: {
          id: 'ttpq-slo-pct-diag',
          kind: 'diagnostic',
          question:
            'Under Type 7 linear interpolation, why is the fractional position index defined as (q / 100) * (n - 1) rather than (q / 100) * n?',
          expectedConcepts: ['zero-based', 'endpoints', 'blend', 'index', 'bounds'],
          contradictionProbe: 'What index should q = 0 and q = 100 map to on a sorted list of length n?',
          devilsAdvocateFollowup: 'When does P99 exceed P95 cleanly on a 4-element latency list?',
          directExplanation:
            'Using (n - 1) maps q = 0 to index 0 and q = 100 to index n - 1 without overflowing, smoothly interpolating adjacent sorted samples for any q in [0, 100].',
          retestQuestion: 'On sorted latencies [10, 20, 30, 100], what are P50 and P95?',
        },
        drills: [
          {
            id: 'ttpq-slo-pct-d1',
            kind: 'find_flaw',
            question:
              'Why is forgetting to sort the metric array before indexing lo and hi silent on monotonic synthetic tests yet broken in production?',
            expectedConcepts: ['unsorted', 'order', 'statistic', 'shuffle', 'wrong'],
            contradictionProbe: 'What happens if the slowest request finishes first or is listed early?',
            devilsAdvocateFollowup: 'Should your percentile helper sort a copy or mutate the caller list in place?',
            directExplanation:
              'Percentiles are order statistics. Sorting a copy via sorted(values) prevents silent nonsense on out-of-order request completion logs while preserving original per-request alignment.',
            retestQuestion: 'Why must per_request_ttft_ms remain in input trace order instead of sorted order?',
          },
          {
            id: 'ttpq-slo-pct-d2',
            kind: 'apply',
            question:
              'When len(values) == 1, why does returning float(values[0]) avoid any hi index overflow?',
            expectedConcepts: ['single', 'clamp', 'bounds', 'endpoint', 'safe'],
            contradictionProbe: 'What is lo + 1 on a 1-element list if you do not clamp hi?',
            devilsAdvocateFollowup: 'Does min(lo + 1, n - 1) also handle q = 100 on multi-element lists?',
            directExplanation:
              'Both early-return for n == 1 and clamping hi = min(lo + 1, n - 1) keep indexing safe at the upper boundary where pos == n - 1.',
            retestQuestion: 'For n = 5 and q = 100, what are lo, hi, and frac?',
          },
        ],
      },
      {
        id: 'ttpq-slo-tput',
        name: 'Aggregate window and throughput',
        shortGoal: 'Measure output tokens/sec across the true global serving window.',
        diagnosticProbe: {
          id: 'ttpq-slo-tput-diag',
          kind: 'diagnostic',
          question:
            'Why must aggregate throughput divide total tokens by (max(last_token) - min(submit)) instead of summing each request duration?',
          expectedConcepts: ['overlap', 'parallel', 'wall-clock', 'batch', 'concurrency'],
          contradictionProbe: 'What happens to calculated throughput when 10 concurrent requests overlap completely?',
          devilsAdvocateFollowup: 'How does including TTFT inside the window prevent overstating steady-state throughput on short bursts?',
          directExplanation:
            'Concurrent requests share wall-clock GPU time. Summing per-request durations double-counts overlap and understates true tokens/sec by the concurrency factor.',
          retestQuestion: 'If 2 concurrent requests each emit 10 tokens over [0, 500] ms, what is throughput_tok_per_s?',
        },
        drills: [
          {
            id: 'ttpq-slo-tput-d1',
            kind: 'find_flaw',
            question:
              'What factor-of-1000 error appears if you divide total_output_tokens directly by window_ms?',
            expectedConcepts: ['milliseconds', 'seconds', 'unit', 'scale', 'thousand'],
            contradictionProbe: 'How many tokens per second is 40 tokens completed in 400 ms?',
            devilsAdvocateFollowup: 'What guard protects throughput when window_ms equals 0.0?',
            directExplanation:
              'Timestamps are in milliseconds, so dividing by window_ms reports tokens/ms instead of tokens/s. Convert duration_s = window_ms / 1000.0 and return 0.0 if duration_s == 0.',
            retestQuestion: 'What is throughput_tok_per_s for 13 tokens across a 400 ms wall-clock window?',
          },
          {
            id: 'ttpq-slo-tput-d2',
            kind: 'predict',
            question:
              'If a trace contains a token timestamp earlier than submit_ms or out of sorted order, why must validation fail immediately?',
            expectedConcepts: ['negative', 'clock', 'skew', 'invalid', 'invariant'],
            contradictionProbe: 'What nonsensical values would TTFT or ITL produce if t[k] < t[k-1]?',
            devilsAdvocateFollowup: 'Can equal consecutive timestamps (ITL == 0) legitimately happen with chunked or batched emission?',
            directExplanation:
              'Negative TTFT or negative ITL violates causality and corrupts percentiles silently. Enforce non-decreasing timestamps (>=) so simultaneous bursts remain valid while reversals fail loudly.',
            retestQuestion: 'Which exact comparison rejects reversals while permitting simultaneous token emissions?',
          },
        ],
      },
      {
        id: 'ttpq-slo-goodput',
        name: 'Joint SLO goodput',
        shortGoal: 'Evaluate joint TTFT and TPOT compliance as fraction and req/s.',
        diagnosticProbe: {
          id: 'ttpq-slo-goodput-diag',
          kind: 'diagnostic',
          question:
            'Why does goodput require BOTH ttft <= slo_ttft_ms AND tpot <= slo_tpot_ms on the same request rather than checking batch P95s separately?',
          expectedConcepts: ['joint', 'request', 'both', 'fraction', 'sla'],
          contradictionProbe: 'Can a request pass TTFT easily while failing TPOT horribly?',
          devilsAdvocateFollowup: 'Why is an inclusive <= comparison appropriate right on the SLO boundary?',
          directExplanation:
            'A user only experiences a satisfactory completion when both time-to-first-token and decode speed clear their targets together. Joint per-request evaluation matches true SLA compliance.',
          retestQuestion: 'If 3 of 4 requests pass TTFT and a different 3 of 4 pass TPOT, what is the minimum possible goodput_fraction?',
        },
        drills: [
          {
            id: 'ttpq-slo-goodput-d1',
            kind: 'predict',
            question:
              'As you push arrival rate far past GPU saturation, why can raw throughput_tok_per_s stay high while goodput_req_per_s collapses toward zero?',
            expectedConcepts: ['queueing', 'saturation', 'latency', 'collapse', 'overload'],
            contradictionProbe: 'What happens to TTFT wait time as the request queue grows unbounded?',
            devilsAdvocateFollowup: 'How does goodput guide autoscaling better than raw GPU utilization?',
            directExplanation:
              'Full batches keep tok/s high, but ballooning queue wait pushes TTFT past slo_ttft_ms for almost every request, destroying useful SLO-compliant capacity.',
            retestQuestion: 'Which scheduling lever prevents newly arriving prefill bursts from ruining ongoing decode TPOT?',
          },
          {
            id: 'ttpq-slo-goodput-d2',
            kind: 'apply',
            question:
              'How are goodput_fraction and goodput_req_per_s related mathematically for a fixed trace batch?',
            expectedConcepts: ['window', 'passed', 'ratio', 'duration', 'rate'],
            contradictionProbe: 'What ratio connects passed_requests / total_requests to passed_requests / duration_s?',
            devilsAdvocateFollowup: 'Can goodput_req_per_s ever exceed total_requests / duration_s?',
            directExplanation:
              'Goodput rate equals goodput_fraction * (len(traces) / duration_s), bounded above by the raw request completion rate whenever every request clears both SLOs.',
            retestQuestion: 'For 4 requests over 0.4 s with 2 passing both SLOs, what are goodput_fraction and goodput_req_per_s?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttpq-slo-final-1',
        kind: 'final_integrative',
        question:
          'A benchmark doubles batch size: raw throughput rises from 1200 to 1600 tok/s, ITL P50 stays flat at 15 ms, but ITL P99 jumps to 240 ms and goodput drops 40%. What happened inside the scheduler?',
        expectedConcepts: ['queueing', 'preemption', 'stall', 'tail', 'ttft', 'slo'],
        contradictionProbe: 'Why can P50 stay flat while P99 leaps 16x?',
        devilsAdvocateFollowup: 'What two metrics would you inspect first to separate prefill queueing from KV-cache preemption?',
        directExplanation:
          'Higher batching increased throughput, but heavy prefill interference or KV evictions introduced rare long pauses that spiked P99 ITL and violated TTFT/TPOT SLOs for 40% of requests.',
        retestQuestion: 'How would you tune admission control using goodput_req_per_s as the objective?',
      },
      {
        id: 'ttpq-slo-final-2',
        kind: 'final_integrative',
        question:
          'Two requests submit at 0 ms and 100 ms and emit [50] ms and [150, 170, 210] ms: what are TTFT, TPOT, pooled ITLs, window_ms, throughput, and goodput under SLO (60 ms, 25 ms)?',
        expectedConcepts: ['single', 'zero', 'pooled', 'window', 'throughput', 'goodput'],
        contradictionProbe: 'Does the first request meet TPOT <= 25 ms and contribute any ITL gap?',
        devilsAdvocateFollowup: 'What is the second request TPOT versus its individual ITLs?',
        directExplanation:
          'TTFTs are [50, 50], TPOTs are [0, 30], pooled ITLs are [20, 40], window is 210 ms, throughput is 4 / 0.21 ≈ 19.05 tok/s, and only request 0 passes both SLOs (0.5 goodput fraction).',
        retestQuestion: 'How does raising slo_tpot_ms to 30 ms change goodput_fraction and goodput_req_per_s?',
      },
    ],
  },
  'pytorch-expert-parallel-routing': {
    problemId: 'pytorch-expert-parallel-routing',
    topicTitle: 'Expert Parallel All-to-All MoE Routing Across GPUs',
    coreMentalModel:
      'Shard experts contiguously across GPUs so each global expert ID maps cleanly to (owner_rank, local_eid), count pre-drop All-to-All traffic, enforce deterministic per-expert capacity limits, compute local matrix products on owner ranks, and combine weighted outputs back into each source token slot.',
    subskills: [
      {
        id: 'ttpq-ep-shard',
        name: 'Contiguous shard mapping and traffic matrices',
        shortGoal: 'Map global expert IDs to owning ranks and verify All-to-All invariants.',
        diagnosticProbe: {
          id: 'ttpq-ep-shard-diag',
          kind: 'diagnostic',
          question:
            'With contiguous sharding of experts_per_rank experts per GPU, how do you turn a global expert ID into owner rank and local index, and what invariant links send_counts and recv_counts?',
          expectedConcepts: ['floor', 'division', 'modulo', 'transpose', 'counts'],
          contradictionProbe: 'If rank 0 dispatches 3 tokens to rank 2, which entry of recv_counts increases by 3?',
          devilsAdvocateFollowup: 'Why must traffic matrices be incremented before capacity dropping checks?',
          directExplanation:
            'owner_rank = eid // experts_per_rank and local_eid = eid % experts_per_rank. Every dispatch updates send_counts[src][dst] and recv_counts[dst][src], guaranteeing recv_counts is the exact transpose of send_counts.',
          retestQuestion: 'For 4 ranks with 3 experts per rank, where does global expert 10 live?',
        },
        drills: [
          {
            id: 'ttpq-ep-shard-d1',
            kind: 'apply',
            question:
              'How do you distinguish local from remote dispatches directly inside the send_counts matrix?',
            expectedConcepts: ['diagonal', 'off-diagonal', 'local', 'remote', 'fabric'],
            contradictionProbe: 'Which matrix entries require zero NVLink or InfiniBand traffic?',
            devilsAdvocateFollowup: 'Why does high off-diagonal share dominate latency at large world_size?',
            directExplanation:
              'Diagonal entries S[r][r] stay on the local GPU; off-diagonal entries S[s][d] (s != d) traverse the interconnect in both dispatch and combine All-to-All collectives.',
            retestQuestion: 'On a balanced uniform router across 8 GPUs, what fraction of dispatches are remote?',
          },
          {
            id: 'ttpq-ep-shard-d2',
            kind: 'find_flaw',
            question:
              'What happens if a router outputs an out-of-range expert ID equal to world_size * experts_per_rank without explicit bounds validation?',
            expectedConcepts: ['range', 'index', 'bounds', 'valueerror', 'overflow'],
            contradictionProbe: 'What dst does eid // experts_per_rank compute when eid == total_experts?',
            devilsAdvocateFollowup: 'Would negative expert IDs silently wrap in Python list indexing if unchecked?',
            directExplanation:
              'Positive overflow hits IndexError downstream, while negative IDs silently index the wrong shard in Python. Validate 0 <= eid < total_experts explicitly.',
            retestQuestion: 'Which check guarantees both negative and oversized IDs fail immediately?',
          },
        ],
      },
      {
        id: 'ttpq-ep-cap',
        name: 'Capacity enforcement and token dropping',
        shortGoal: 'Gate expert workloads deterministically and conserve total routes.',
        diagnosticProbe: {
          id: 'ttpq-ep-cap-diag',
          kind: 'diagnostic',
          question:
            'Why does real MoE infrastructure impose a hard capacity_per_expert limit even though dropping tokens can degrade model accuracy?',
          expectedConcepts: ['buffer', 'memory', 'straggler', 'latency', 'static'],
          contradictionProbe: 'What happens to GPU memory and collective sync time if every token routes to expert 2?',
          devilsAdvocateFollowup: 'How does deterministic traversal order keep simulation and debugging reproducible?',
          directExplanation:
            'All-to-All kernels allocate fixed buffers and synchronize across ranks. Capacity caps prevent OOM and severe straggler stalls when routing skews onto hot experts.',
          retestQuestion: 'With 3 ranks each routing 1 token to expert 2 at capacity 2, which rank token gets dropped?',
        },
        drills: [
          {
            id: 'ttpq-ep-cap-d1',
            kind: 'find_flaw',
            question:
              'What conservation invariant detects a silent accounting bug between expert_loads, dropped_count, and total traffic?',
            expectedConcepts: ['sum', 'loads', 'dropped', 'conservation', 'equal'],
            contradictionProbe: 'Can any routed dispatch be neither accepted nor dropped?',
            devilsAdvocateFollowup: 'Should a completely dropped token remain all zeros or raise an error?',
            directExplanation:
              'sum(expert_loads) + dropped_count must equal local_dispatches + remote_dispatches. Pre-initializing outputs to zeros ensures fully dropped tokens degrade cleanly without crashing.',
            retestQuestion: 'What happens to outputs_by_rank when capacity_per_expert is 0?',
          },
          {
            id: 'ttpq-ep-cap-d2',
            kind: 'predict',
            question:
              'When token t selects two experts and only the first overflows capacity, what should its output vector contain?',
            expectedConcepts: ['partial', 'surviving', 'weight', 'combine', 'second'],
            contradictionProbe: 'Does dropping one slot discard the token other accepted route?',
            devilsAdvocateFollowup: 'In production MoE training, what auxiliary loss discourages experts from hitting capacity?',
            directExplanation:
              'Capacity is enforced per expert dispatch independently, so the token still accumulates the weighted output from its accepted second expert.',
            retestQuestion: 'Why does a load-balancing loss reduce both dropped_count and remote congestion?',
          },
        ],
      },
      {
        id: 'ttpq-ep-compute',
        name: 'Owner-rank execution and rectangular weights',
        shortGoal: 'Stage accepted dispatches onto owning GPUs and handle arbitrary shapes.',
        diagnosticProbe: {
          id: 'ttpq-ep-compute-diag',
          kind: 'diagnostic',
          question:
            'Why must you index expert_weights_by_rank[dst][local_eid] inside the destination inbox rather than executing on the source rank?',
            expectedConcepts: ['owner', 'shard', 'locality', 'weights', 'dispatch'],
            contradictionProbe: 'Does rank src physically hold the parameters for remote expert eid?',
            devilsAdvocateFollowup: 'How does staging accepted tuples in inbox_by_rank[dst] mirror an actual All-to-All collective?',
            directExplanation:
              'Each GPU holds only its assigned shard of expert weights. Staging accepted tokens in destination inboxes enforces real ownership and models the scatter before local GEMMs.',
            retestQuestion: 'What happens to d_out vs d_in if you initialize output slots to len(token) instead of len(expert_weight)?',
          },
        drills: [
          {
            id: 'ttpq-ep-compute-d1',
            kind: 'find_flaw',
            question:
              'Why does initializing outputs_by_rank[r][t] with [0.0] * len(tokens_by_rank[r][t]) fail on rectangular expert matrices?',
            expectedConcepts: ['rectangular', 'shape', 'output', 'dimension', 'mismatch'],
            contradictionProbe: 'Suppose tokens have width d_in = 3 and expert weights have shape (2, 3)?',
            devilsAdvocateFollowup: 'How do you safely find d_out when rank 0 happens to have 0 tokens?',
            directExplanation:
              'The output slot must match d_out = len(expert_weights_by_rank[0][0]), not d_in. Reading d_out from the weight matrix works even when some ranks hold empty token lists.',
            retestQuestion: 'Which shape assertion catches mismatched token and weight widths cleanly?',
          },
          {
            id: 'ttpq-ep-compute-d2',
            kind: 'apply',
            question:
              'Why can unequal token counts across ranks—including an empty rank—still participate in All-to-All routing without crashing?',
            expectedConcepts: ['empty', 'asymmetric', 'variable', 'metadata', 'rank'],
            contradictionProbe: 'What does an empty rank contribute to send_counts and outputs_by_rank?',
            devilsAdvocateFollowup: 'Does an empty rank still receive remote tokens destined for its owned experts?',
            directExplanation:
              'An empty rank sends zero rows but still executes its local experts on incoming remote tokens and returns an empty output list [] for itself.',
            retestQuestion: 'In a 2-rank run where rank 1 has 0 tokens, what is row 1 of send_counts?',
          },
        ],
      },
      {
        id: 'ttpq-ep-combine',
        name: 'All-to-All weighted combine and ordering',
        shortGoal: 'Accumulate returned expert outputs back into original source slots.',
        diagnosticProbe: {
          id: 'ttpq-ep-combine-diag',
          kind: 'diagnostic',
          question:
            'What metadata must accompany each dispatched token so the second All-to-All combines weighted outputs back into the exact source slot?',
          expectedConcepts: ['source', 'rank', 'index', 'weight', 'restore'],
          contradictionProbe: 'How could destination rank dst know where to return y if it only stored token vectors?',
          devilsAdvocateFollowup: 'Does the order of combining two accepted experts for the same token change the final result?',
          directExplanation:
            'Carry (src, t, local_eid, weight) through dispatch so combine adds weight * y directly into outputs_by_rank[src][t], preserving original rank and token ordering regardless of receive order.',
          retestQuestion: 'Why must combine use += accumulation instead of assignment (=) when top-k > 1?',
        },
        drills: [
          {
            id: 'ttpq-ep-combine-d1',
            kind: 'find_flaw',
            question:
              'Why would building outputs_by_rank with [[0.0] * d_out] * T_r corrupt every token output on rank r during combine?',
            expectedConcepts: ['alias', 'shared', 'reference', 'mutation', 'overwrite'],
            contradictionProbe: 'What happens to outputs[1] when you run outputs[0][0] += 5.0?',
            devilsAdvocateFollowup: 'Would a rank holding only 1 token expose that aliasing bug?',
            directExplanation:
              'List multiplication repeats references to the same inner list, cross-contaminating all tokens on that rank. Use a list comprehension to allocate distinct vectors.',
            retestQuestion: 'Which Python list comprehension allocates T_r independent zero vectors of width d_out?',
          },
          {
            id: 'ttpq-ep-combine-d2',
            kind: 'predict',
            question:
              'How does total network byte volume of EP All-to-All compare with capacity-dropped runs where half the remote dispatches overflow?',
            expectedConcepts: ['dispatch', 'combine', 'bandwidth', 'double', 'two'],
            contradictionProbe: 'How many cross-rank collectives execute in one MoE layer forward pass?',
            devilsAdvocateFollowup: 'Why does pre-drop traffic still strain the dispatch phase unless gating runs before sending?',
            directExplanation:
              'Every accepted remote dispatch crosses the interconnect twice (dispatch in, combine out). Pre-drop gating prevents wasting dispatch bandwidth on tokens that owner ranks would discard.',
            retestQuestion: 'Why do production MoE routers compute capacity masks on the sender before the first All-to-All?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttpq-ep-final-1',
        kind: 'final_integrative',
        question:
          'On a 4-GPU EP layer with 2 experts/GPU and capacity 1, rank 0 sends tokens to experts 2 and 5 while rank 3 sends a token to expert 2: what are the traffic matrices, drops, and outputs?',
        expectedConcepts: ['owner', 'traffic', 'capacity', 'drop', 'transpose', 'zero'],
        contradictionProbe: 'Which two GPUs own experts 2 and 5, and who hits expert 2 first in canonical order?',
        devilsAdvocateFollowup: 'Why does rank 3 still appear in send_counts[3][1] even though its token gets dropped?',
        directExplanation:
          'Expert 2 lives on rank 1 and expert 5 on rank 2. Demand is S[0][1]=1, S[0][2]=1, S[3][1]=1 (all remote; recv = S^T). Rank 0 fills expert 2 first, so rank 3 is dropped (dropped_count=1) and outputs all zeros.',
        retestQuestion: 'How do local_dispatches and remote_dispatches change if expert 2 instead lived on rank 3?',
      },
      {
        id: 'ttpq-ep-final-2',
        kind: 'final_integrative',
        question:
          'Compare Expert Parallelism with Tensor Parallelism for a large MoE FFN layer: how do their collective types, load-imbalance risks, and per-GPU parameter memory differ?',
        expectedConcepts: ['all-to-all', 'all-reduce', 'memory', 'imbalance', 'capacity', 'shard'],
        contradictionProbe: 'Does every GPU read every token output in TP versus only routed tokens in EP?',
        devilsAdvocateFollowup: 'Why do giant frontier models frequently combine EP across nodes with TP inside a node?',
        directExplanation:
          'EP shards whole experts using two All-to-All collectives—cutting memory per GPU with sparse compute, but exposing skew and drops. TP splits every dense layer using All-Reduce—balanced compute, higher weight sync cost.',
        retestQuestion: 'Which metric from expert_parallel_forward flags routing collapse earliest?',
      },
    ],
  },
};
