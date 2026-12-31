import type { SocraticProblemBlueprint } from './types.ts';

export const EXTRA_TT_PYTORCH_SOCRATIC: Record<string, SocraticProblemBlueprint> = {
  'pytorch-conv2d-im2col': {
    problemId: 'pytorch-conv2d-im2col',
    topicTitle: 'Multi-Channel Conv2d via im2col & GEMM Lowering',
    coreMentalModel:
      'A column fixes one output location. A row fixes one channel and kernel tap. Align the filter with those rows and every dot product becomes a cross-correlation sample.',
    subskills: [
      {
        id: 'ttconv-extent',
        name: 'Effective kernel and output size',
        shortGoal: 'Count valid window origins with integer arithmetic.',
        diagnosticProbe: {
          id: 'ttconv-extent-diag',
          kind: 'diagnostic',
          question:
            'On a length-8 axis with three taps, dilation 2, stride 2 and no padding, which window origins fit and why?',
          expectedConcepts: ['span', 'origin', 'stride', 'last', 'five'],
          contradictionProbe: 'Where does the last tap land for origin 4?',
          devilsAdvocateFollowup: 'Would rounding the output size up keep every tap inside the input?',
          directExplanation: 'The taps span five sites. Only origins 0 and 2 keep the last tap below 8 at this stride.',
          retestQuestion: 'Which origins fit if the length increases to 9?',
        },
        drills: [
          {
            id: 'ttconv-extent-d1',
            kind: 'predict',
            question: 'How does changing dilation from 1 to 4 affect the output count for a one-tap kernel?',
            expectedConcepts: ['single', 'tap', 'spacing', 'unchanged', 'gap'],
            contradictionProbe: 'How many gaps separate the first tap from itself?',
            devilsAdvocateFollowup: 'Could a large stride make dilation matter in this case?',
            directExplanation: 'A single tap has zero gaps. Its span stays one, so the count is unchanged.',
            retestQuestion: 'What span do two taps have at dilation 4?',
          },
          {
            id: 'ttconv-extent-d2',
            kind: 'find_flaw',
            question: 'Why does (N+2p−d*k)//s+1 miss a valid window for N=5, p=0, k=3, d=2 and s=1?',
            expectedConcepts: ['gaps', 'span', 'one', 'origin', 'dilation'],
            contradictionProbe: 'Which positions does the kernel read at origin zero?',
            devilsAdvocateFollowup: 'Why might every unit-dilation test pass this formula?',
            directExplanation:
              'There are k−1 gaps and one initial site. The span is five, leaving exactly one origin, while d*k predicts six sites.',
            retestQuestion: 'What length exactly fits four taps spaced three sites apart?',
          },
        ],
      },
      {
        id: 'ttconv-layout',
        name: 'Patch matrix ordering',
        shortGoal: 'Translate between flattened indices and tensor coordinates.',
        diagnosticProbe: {
          id: 'ttconv-layout-diag',
          kind: 'diagnostic',
          question:
            'For two channels, a 2×3 filter and a 3×4 output, what does each axis of the lowered matrix enumerate?',
          expectedConcepts: ['rows', 'columns', 'channel', 'tap', 'position'],
          contradictionProbe: 'How many scalars must one filter see at one position?',
          devilsAdvocateFollowup: 'If both dimensions equal 12, how would you detect an accidental transpose?',
          directExplanation:
            'The 12 rows enumerate channel and tap. The 12 columns enumerate output positions. A labeled pixel distinguishes the axes.',
          retestQuestion: 'What matrix shape results from three channels, 1×2 taps and a 2×5 output?',
        },
        drills: [
          {
            id: 'ttconv-layout-d1',
            kind: 'apply',
            question: 'With zero-based indices and a 2×3 kernel, which patch row stores channel 1, tap (0,2)?',
            expectedConcepts: ['channel', 'offset', 'row', 'width', 'third'],
            contradictionProbe: 'How many rows belong to channel zero?',
            devilsAdvocateFollowup: 'Would swapping the two spatial loops preserve this index?',
            directExplanation: 'The first channel occupies six rows. The third tap adds offset two, giving row eight.',
            retestQuestion: 'Which tap occupies row ten in that layout?',
          },
          {
            id: 'ttconv-layout-d2',
            kind: 'find_flaw',
            question: 'A loop stores patch (i,j) at i*H_out+j on a 2×4 output. Which collision exposes the error?',
            expectedConcepts: ['width', 'stride', 'column', 'collision', 'row'],
            contradictionProbe: 'Where do positions (0,2) and (1,0) land?',
            devilsAdvocateFollowup: 'Why would tests on square outputs miss the bug?',
            directExplanation:
              'Both map to column two. Advancing a row must skip the output width, so the column stride between rows is four.',
            retestQuestion: 'How do you recover (i,j) from column 7 when the output width is 3?',
          },
        ],
      },
      {
        id: 'ttconv-address',
        name: 'Sampling and zero extension',
        shortGoal: 'Separate origin motion from tap spacing and handle image edges.',
        diagnosticProbe: {
          id: 'ttconv-address-diag',
          kind: 'diagnostic',
          question: 'With stride 3, padding 2 and dilation 2, which input row feeds output row 2 at kernel row 1?',
          expectedConcepts: ['stride', 'origin', 'padding', 'dilation', 'tap'],
          contradictionProbe: 'Where does kernel row zero land for the same output?',
          devilsAdvocateFollowup: 'If you exchanged stride and dilation, would the sampled row stay fixed?',
          directExplanation:
            'Stride places the padded origin at six. Subtract padding and add the tap offset of two to reach input row six.',
          retestQuestion: 'Which input row feeds kernel row 2 at output row 1 under those settings?',
        },
        drills: [
          {
            id: 'ttconv-address-d1',
            kind: 'find_flaw',
            question: 'Why can a border implementation using only r < H and t < W silently import the opposite corner?',
            expectedConcepts: ['negative', 'wrap', 'python', 'bounds', 'zero'],
            contradictionProbe: 'What does plane[-1][-1] return on a nonempty image?',
            devilsAdvocateFollowup: 'Would catching IndexError repair a one-pixel halo?',
            directExplanation:
              'Python lets negative indices wrap. Check both lower bounds and return zero whenever either coordinate is outside.',
            retestQuestion: 'What should a padded read at (0,−1) return if the last pixel is 17?',
          },
          {
            id: 'ttconv-address-d2',
            kind: 'predict',
            question:
              'For a 3×3 all-ones image and 3×3 all-ones filter with unit padding and stride, why do the corner and center outputs differ at zero bias?',
            expectedConcepts: ['corner', 'center', 'zero', 'four', 'nine'],
            contradictionProbe: 'How many real rows and columns intersect the top-left window?',
            devilsAdvocateFollowup: 'Would filling the halo by copying edge pixels change your prediction?',
            directExplanation:
              'The corner covers four real pixels and five zeros. The center covers all nine, so the sums are four and nine.',
            retestQuestion: 'What sum does the middle of the top edge produce?',
          },
        ],
      },
      {
        id: 'ttconv-product',
        name: 'Filter contraction and bias',
        shortGoal: 'Reconstruct a channel-first output from matrix products.',
        diagnosticProbe: {
          id: 'ttconv-product-diag',
          kind: 'diagnostic',
          question:
            'For five filters, six taps per filter across all channels and eight patch columns, what product produces the output and where does bias enter?',
          expectedConcepts: ['filter', 'rows', 'columns', 'product', 'bias'],
          contradictionProbe: 'What is the dot product length at a single location?',
          devilsAdvocateFollowup: 'Can two filters share a patch matrix even when their biases differ?',
          directExplanation:
            'Multiply five filter rows of length six by the six-by-eight patch matrix. Broadcast one bias down each filter’s eight positions.',
          retestQuestion: 'How do you reshape the product if the output grid is 2×4?',
        },
        drills: [
          {
            id: 'ttconv-product-d1',
            kind: 'predict',
            question:
              'A horizontal patch is [2,7] and its filter is [1,−1]. What result distinguishes cross-correlation from flipping the filter?',
            expectedConcepts: ['order', 'flip', 'negative', 'positive', 'correlation'],
            contradictionProbe: 'Which input multiplies the positive coefficient before a flip?',
            devilsAdvocateFollowup: 'Would a symmetric filter expose the same mistake?',
            directExplanation:
              'Cross-correlation preserves order and yields negative five. Flipping reverses the sign to positive five.',
            retestQuestion: 'Which output do [1,4,9] and [0,0,1] produce without a flip?',
          },
          {
            id: 'ttconv-product-d2',
            kind: 'find_flaw',
            question:
              'A six-term dot product adds bias 3 inside the tap loop. How much error survives even with zero weights?',
            expectedConcepts: ['bias', 'six', 'once', 'extra', 'zero'],
            contradictionProbe: 'How many copies of three enter the accumulator?',
            devilsAdvocateFollowup: 'Would padding some terms with zeros remove their bias additions?',
            directExplanation: 'Six additions give 18 instead of one bias of 3. The extra 15 survives even with zero weights.',
            retestQuestion: 'How can the accumulator include exactly one bias before the loop starts?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttconv-final-1',
        kind: 'final_integrative',
        question:
          'For x shaped (2,5,7), three 2×3 filters, stride 2, padding 1 and dilation 2, how do the patch matrix and filter product determine the returned shape?',
        expectedConcepts: ['span', 'patch', 'rows', 'columns', 'filters', 'output'],
        contradictionProbe: 'What are the two effective spatial spans?',
        devilsAdvocateFollowup: 'Which matrix axis changes if you add a fourth filter?',
        directExplanation:
          'Spans 3 and 5 leave a 3×3 output grid. Multiply a 3×12 filter matrix by 12×9 patches and reshape to (3,3,3).',
        retestQuestion: 'What changes if only the input width grows to 9?',
      },
      {
        id: 'ttconv-final-2',
        kind: 'final_integrative',
        question:
          'A 2×2 filter has one nonzero tap of weight 2 at (1,1) in channel 1. With stride 1, padding 1 and bias 3, how can you predict the top-left output and its patch address?',
        expectedConcepts: ['channel', 'tap', 'column', 'bias', 'padding', 'row'],
        contradictionProbe: 'Which input coordinate does the bottom-right tap read there?',
        devilsAdvocateFollowup: 'Would the top-left result still identify the same pixel if the kernel were flipped?',
        directExplanation:
          'Patch column zero and row seven read channel 1 at (0,0). The output is twice that pixel plus three.',
        retestQuestion: 'Which value should appear if you instead move that weight to tap (0,0)?',
      },
    ],
  },
  'pytorch-causal-gqa': {
    problemId: 'pytorch-causal-gqa',
    topicTitle: 'Causal Grouped-Query Attention with KV Head Sharing',
    coreMentalModel:
      'Grouping selects a history. Each query independently scores its visible prefix and uses those probabilities to mix the matching values.',
    subskills: [
      {
        id: 'ttgqa-owners',
        name: 'Contiguous KV ownership',
        shortGoal: 'Map every query to its KV group and recover both limiting cases.',
        diagnosticProbe: {
          id: 'ttgqa-owners-diag',
          kind: 'diagnostic',
          question: 'With 12 query heads and three KV heads, which histories do zero-based heads 3, 4 and 9 read?',
          expectedConcepts: ['group', 'four', 'divide', 'contiguous', 'head'],
          contradictionProbe: 'Which query first crosses out of group zero?',
          devilsAdvocateFollowup: 'Would taking the query index modulo three keep neighbors together?',
          directExplanation: 'Each contiguous group has four heads. Integer division by four gives owners 0, 1 and 2.',
          retestQuestion: 'Where is the first group boundary for ten queries and two KV heads?',
        },
        drills: [
          {
            id: 'ttgqa-owners-d1',
            kind: 'predict',
            question: 'How does the head map change between eight KV heads and one KV head for eight queries?',
            expectedConcepts: ['mha', 'mqa', 'group', 'shared', 'identity'],
            contradictionProbe: 'What is the group size at each endpoint?',
            devilsAdvocateFollowup: 'Does a single KV history force identical outputs for all queries?',
            directExplanation:
              'MHA has group size one and an identity map. MQA shares one history across all eight heads while queries remain independent.',
            retestQuestion: 'How many unique histories does an eight-query, four-KV layer store?',
          },
          {
            id: 'ttgqa-owners-d2',
            kind: 'find_flaw',
            question:
              'Why is using floor division alone unsafe for ten queries sharing three KV heads under an equal-group contract?',
            expectedConcepts: ['remainder', 'group', 'index', 'divisible', 'reject'],
            contradictionProbe: 'Which KV index does query nine compute with a group size of three?',
            devilsAdvocateFollowup: 'Would clamping the last index preserve equal group sizes?',
            directExplanation:
              'The remainder creates a fourth index outside the cache. Reject a nondivisible head count before mapping.',
            retestQuestion: 'Which positive KV counts evenly partition six queries?',
          },
        ],
      },
      {
        id: 'ttgqa-prefix',
        name: 'Causal visibility',
        shortGoal: 'Exclude future keys from every stage of normalization.',
        diagnosticProbe: {
          id: 'ttgqa-prefix-diag',
          kind: 'diagnostic',
          question:
            'At zero-based time 2 in a five-token sequence, which keys enter the maximum, denominator and value sum?',
          expectedConcepts: ['prefix', 'current', 'three', 'future', 'visible'],
          contradictionProbe: 'Is the diagonal key already available to the query?',
          devilsAdvocateFollowup: 'What happens at time zero if you mask j >= i?',
          directExplanation:
            'The visible prefix contains keys 0, 1 and 2 including the current token. Future keys enter none of the three operations.',
          retestQuestion: 'Which output must time zero produce for an arbitrary finite query?',
        },
        drills: [
          {
            id: 'ttgqa-prefix-d1',
            kind: 'find_flaw',
            question:
              'With visible logits [−2,−2] and one future key, why does setting its logit to zero leak information?',
            expectedConcepts: ['zero', 'exponential', 'future', 'mass', 'denominator'],
            contradictionProbe: 'What exponential weight does logit zero receive?',
            devilsAdvocateFollowup: 'Could a future value of zero still change the output?',
            directExplanation:
              'Zero contributes one to the denominator and can dominate negative visible scores. Omit the future entry or give it negative infinity.',
            retestQuestion: 'What happens if you zero masked probabilities only after softmax without renormalizing?',
          },
          {
            id: 'ttgqa-prefix-d2',
            kind: 'apply',
            question: 'How would you test causal isolation by editing a single late token in a shared history?',
            expectedConcepts: ['future', 'prefix', 'unchanged', 'key', 'value', 'group'],
            contradictionProbe: 'Which output indices must stay fixed when key 4 changes?',
            devilsAdvocateFollowup: 'Can an unaffected earlier row prove isolation if every value is identical?',
            directExplanation:
              'Change a late key and value to distinctive extremes. Earlier rows in every sharing head must remain unchanged. Check that a visible row can respond.',
            retestQuestion: 'If token 2 changes in KV group one, which other group should remain entirely unchanged?',
          },
        ],
      },
      {
        id: 'ttgqa-scores',
        name: 'Scaled stable softmax',
        shortGoal: 'Preserve score differences under scaling and extreme offsets.',
        diagnosticProbe: {
          id: 'ttgqa-scores-diag',
          kind: 'diagnostic',
          question:
            'Why is a dot product divided by the square root of key width when its independent terms have unit variance?',
          expectedConcepts: ['variance', 'width', 'scale', 'square', 'logits'],
          contradictionProbe: 'How does the variance of a sum of 64 independent unit-variance terms grow?',
          devilsAdvocateFollowup: 'Would dividing by the full width also preserve unit variance?',
          directExplanation:
            'Variance grows with width, so the standard deviation grows with its square root. Dividing by that root stabilizes logit variance.',
          retestQuestion: 'What divisor fits 36 key features and nine value features?',
        },
        drills: [
          {
            id: 'ttgqa-scores-d1',
            kind: 'predict',
            question: 'For visible scores [1000,1001], what exact probability ratio survives subtracting the maximum?',
            expectedConcepts: ['shift', 'maximum', 'ratio', 'exponential', 'overflow'],
            contradictionProbe: 'What are the two shifted scores?',
            devilsAdvocateFollowup: 'Would subtracting an arbitrary very large constant be equally safe in floating point?',
            directExplanation:
              'The shifted scores are −1 and 0. The second weight is e times the first, and the maximum term stays one without overflow.',
            retestQuestion: 'What ratio do [−1001,−1000] give after stabilization?',
          },
          {
            id: 'ttgqa-scores-d2',
            kind: 'find_flaw',
            question:
              'A decoder subtracts a future maximum of 5000 from visible scores [1,2] and then removes future entries. Why can normalization fail?',
            expectedConcepts: ['underflow', 'zero', 'maximum', 'visible', 'denominator'],
            contradictionProbe: 'How large is exp(2−5000) in ordinary floating point?',
            devilsAdvocateFollowup: 'Why would exact real arithmetic conceal this bug?',
            directExplanation:
              'Both visible exponentials underflow to zero. Using only the visible maximum guarantees a unit term in the denominator.',
            retestQuestion: 'How does excluding future entries before the maximum repair a one-token prefix?',
          },
        ],
      },
      {
        id: 'ttgqa-values',
        name: 'Independent value mixtures',
        shortGoal: 'Connect row probabilities to output width and shared histories.',
        diagnosticProbe: {
          id: 'ttgqa-values-diag',
          kind: 'diagnostic',
          question:
            'With value width five and key width three, what determines the output width and how are weights reused?',
          expectedConcepts: ['value', 'width', 'coordinates', 'scalar', 'token'],
          contradictionProbe: 'How many weights correspond to one visible token in one head?',
          devilsAdvocateFollowup: 'Could key width be recovered from the output shape alone?',
          directExplanation:
            'Each token gets a scalar weight shared across its five value coordinates. Their weighted sum has width five.',
          retestQuestion: 'What shape results from four query heads, seven tokens and two value features?',
        },
        drills: [
          {
            id: 'ttgqa-values-d1',
            kind: 'apply',
            question:
              'Two queries share values [0,8] but have visible score gaps of log(3) and −log(3), measured second minus first. What outputs follow?',
            expectedConcepts: ['odds', 'three', 'quarter', 'six', 'two'],
            contradictionProbe: 'What fraction goes to the second token at odds three to one?',
            devilsAdvocateFollowup: 'Would sharing the softmax row be valid if the queries happened to be equal?',
            directExplanation:
              'The second token gets three quarters and one quarter respectively. Multiplying by eight gives six and two.',
            retestQuestion: 'What outputs follow if the two values are swapped?',
          },
          {
            id: 'ttgqa-values-d2',
            kind: 'predict',
            question: 'If every query vector is zero, what sequence does a head produce from scalar values [3,9,0]?',
            expectedConcepts: ['uniform', 'prefix', 'mean', 'zero', 'equal'],
            contradictionProbe: 'How many equal scores participate in the second row?',
            devilsAdvocateFollowup: 'Would adding the same constant to every visible logit change the sequence?',
            directExplanation:
              'Equal scores give uniform prefix means, yielding 3, 6 and 4. Causality still changes the denominator each step.',
            retestQuestion: 'Which scalar value would make the next prefix mean stay at four?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttgqa-final-1',
        kind: 'final_integrative',
        question:
          'With six queries and two KV heads, head four at time one sees raw dot products [0,2 log(3)] and key width four. Its group has scalar values [2,10]. Which owner and output should you get?',
        expectedConcepts: ['group', 'scale', 'odds', 'owner', 'eight', 'weight'],
        contradictionProbe: 'What is the score gap after scaling by the key width rule?',
        devilsAdvocateFollowup: 'Could a third token with a huge key change this result?',
        directExplanation:
          'Group size three gives owner one. Scaling by two yields odds 1 to 3 and a weighted value of eight over the two visible tokens.',
        retestQuestion: 'What output follows if the raw dot products exchange places?',
      },
      {
        id: 'ttgqa-final-2',
        kind: 'final_integrative',
        question:
          'An implementation matches MHA and MQA but fails intermediate grouping. How would you isolate an interleaved owner bug from a scaling bug using one token?',
        expectedConcepts: ['single', 'token', 'owner', 'group', 'modulo', 'value'],
        contradictionProbe: 'What is softmax over a single score regardless of scale?',
        devilsAdvocateFollowup: 'Why do identity and all-shared mappings both conceal modulo indexing?',
        directExplanation:
          'Give two KV heads distinct values and four queries one token. Correct owners yield A,A,B,B while modulo yields A,B,A,B. A singleton softmax removes scaling effects.',
        retestQuestion: 'How would you extend this test to expose an incorrect scale after the head map passes?',
      },
    ],
  },
  'pytorch-topk-moe-router': {
    problemId: 'pytorch-topk-moe-router',
    topicTitle: 'Top-K Sparse Mixture-of-Experts Router & Load-Balancing Loss',
    coreMentalModel:
      'Keep three quantities distinct. Full probabilities measure router preference, selected slots measure traffic, and normalized winning gates mix expert outputs.',
    subskills: [
      {
        id: 'ttmoe-logits',
        name: 'Router projection and stability',
        shortGoal: 'Turn each token into a stable distribution over experts.',
        diagnosticProbe: {
          id: 'ttmoe-logits-diag',
          kind: 'diagnostic',
          question:
            'For seven tokens of width four and three experts, what shape does the router need and over which axis do you normalize?',
          expectedConcepts: ['four', 'three', 'expert', 'row', 'softmax'],
          contradictionProbe: 'How many logits must each token produce?',
          devilsAdvocateFollowup: 'Would a column softmax preserve a token’s decision when unrelated tokens join its batch?',
          directExplanation:
            'A 4×3 router yields seven rows of three logits. Softmax across the expert columns makes each token row sum to one.',
          retestQuestion: 'Which dimension changes when you add a fourth expert?',
        },
        drills: [
          {
            id: 'ttmoe-logits-d1',
            kind: 'apply',
            question:
              'How can you compute probabilities for logits [900,899,898] without overflowing or changing the odds?',
            expectedConcepts: ['maximum', 'subtract', 'shift', 'exponential', 'ratio'],
            contradictionProbe: 'Which logit becomes zero after shifting?',
            devilsAdvocateFollowup: 'Could dividing all logits by 900 preserve the same odds?',
            directExplanation:
              'Subtract 900 before exponentiation to obtain 0, −1 and −2. A common shift cancels in every probability ratio.',
            retestQuestion: 'How would you stabilize [−900,−899,−898]?',
          },
          {
            id: 'ttmoe-logits-d2',
            kind: 'find_flaw',
            question:
              'With logits [0,−1100,−1000] and k=2, why might sorting rounded probabilities choose the wrong runner-up?',
            expectedConcepts: ['underflow', 'zero', 'logit', 'rank', 'tie'],
            contradictionProbe: 'Which two probabilities can both round to zero?',
            devilsAdvocateFollowup: 'If the runner-up has zero numerical weight, can its identity still affect load counts?',
            directExplanation:
              'Both tiny probabilities can underflow to zero. Rank the logits so expert two still beats expert one and receives the second slot.',
            retestQuestion: 'Which two experts win for [−900,0,−901] when indices start at zero?',
          },
        ],
      },
      {
        id: 'ttmoe-slots',
        name: 'Sparse deterministic dispatch',
        shortGoal: 'Choose distinct experts and track actual calls.',
        diagnosticProbe: {
          id: 'ttmoe-slots-diag',
          kind: 'diagnostic',
          question:
            'For logits [2,5,5,5] and k=2, which zero-based expert IDs run and how do you enforce that ordering?',
          expectedConcepts: ['tie', 'index', 'descending', 'smaller', 'distinct'],
          contradictionProbe: 'Which tied expert loses the last slot?',
          devilsAdvocateFollowup: 'Why might reversing a sorted list of (score,index) pairs violate the rule?',
          directExplanation:
            'Sort by descending score then ascending index. Experts one and two win, leaving expert three out despite the tie.',
          retestQuestion: 'Which winner comes first if expert three rises to six?',
        },
        drills: [
          {
            id: 'ttmoe-slots-d1',
            kind: 'predict',
            question:
              'How many expert calls should 32 tokens make with eight experts and k=2, even if the same pair always wins?',
            expectedConcepts: ['tokens', 'slots', 'calls', 'distinct', 'sixty'],
            contradictionProbe: 'Can one winning expert occupy both slots of a single token?',
            devilsAdvocateFollowup: 'Is an implementation sparse if it calls every expert and later zeros six outputs?',
            directExplanation:
              'Each token calls two distinct experts, giving sixty-four calls. Repeated winners across tokens change load distribution only.',
            retestQuestion: 'How many calls remain when k equals eight?',
          },
          {
            id: 'ttmoe-slots-d2',
            kind: 'find_flaw',
            question:
              'A router takes repeated argmax without removing earlier winners. Which invariant fails even if its loop runs k times?',
            expectedConcepts: ['duplicate', 'distinct', 'winner', 'slots', 'remove'],
            contradictionProbe: 'Which indices does it return twice for [7,1,0]?',
            devilsAdvocateFollowup: 'Could normalized gates hide this bug when experts return identical vectors?',
            directExplanation:
              'A repeated maximum duplicates a winner and drops another expert. Remove selected indices or slice a single sorted ranking.',
            retestQuestion: 'What should the router do when k exceeds the number of experts?',
          },
        ],
      },
      {
        id: 'ttmoe-gates',
        name: 'Conditional gate weights',
        shortGoal: 'Compute a convex combination over selected expert vectors.',
        diagnosticProbe: {
          id: 'ttmoe-gates-diag',
          kind: 'diagnostic',
          question: 'The three expert probabilities are [0.6,0.3,0.1]. What gates mix the two winners and why?',
          expectedConcepts: ['selected', 'mass', 'divide', 'third', 'normalize'],
          contradictionProbe: 'What is the sum of the two selected probabilities?',
          devilsAdvocateFollowup: 'Would using the original gates preserve a constant expert output?',
          directExplanation:
            'Divide each winner by the selected mass of 0.9. The gates become two thirds and one third, summing to one.',
          retestQuestion: 'What gate does a sole winner receive if its original probability is 0.4?',
        },
        drills: [
          {
            id: 'ttmoe-gates-d1',
            kind: 'apply',
            question: 'If selected experts return [3,−3] and [0,6] with odds 2 to 1, how do you mix both coordinates?',
            expectedConcepts: ['weighted', 'third', 'coordinate', 'two', 'zero'],
            contradictionProbe: 'Which scalar multiplies the first expert’s negative coordinate?',
            devilsAdvocateFollowup: 'Would applying a separate softmax to each output coordinate preserve the router’s preference?',
            directExplanation:
              'Use two thirds of the first vector and one third of the second. The result is [2,0], with cancellation in the second coordinate.',
            retestQuestion: 'Which vector results if the odds reverse?',
          },
          {
            id: 'ttmoe-gates-d2',
            kind: 'find_flaw',
            question: 'Why does applying a fresh softmax to selected probabilities [0.6,0.3] distort the mixture?',
            expectedConcepts: ['ratio', 'exponential', 'logit', 'divide', 'probability'],
            contradictionProbe: 'Is exp(0.6−0.3) equal to two?',
            devilsAdvocateFollowup: 'Would taking softmax of the selected original logits work?',
            directExplanation:
              'Exponentiating probabilities changes their ratio from two to exp(0.3). Divide by their sum or apply softmax to the winning logits.',
            retestQuestion: 'What gate ratio would both methods produce for two equally probable winners?',
          },
        ],
      },
      {
        id: 'ttmoe-balance',
        name: 'Hard traffic and soft preference',
        shortGoal: 'Interpret the normalized Switch-style loss under balance and collapse.',
        diagnosticProbe: {
          id: 'ttmoe-balance-diag',
          kind: 'diagnostic',
          question:
            'Four tokens each select two experts. Expert zero wins three times. How do its assignment share and mean probability use different denominators?',
          expectedConcepts: ['eight', 'slots', 'four', 'tokens', 'probability'],
          contradictionProbe: 'How many total assignments did the batch create?',
          devilsAdvocateFollowup: 'Would dividing both sums by token count make the assignment shares sum to one?',
          directExplanation:
            'Three wins contribute 3/8 because there are eight slots. Sum its full probabilities across the four tokens and divide by four.',
          retestQuestion: 'If an expert never wins, can its mean probability still be positive?',
        },
        drills: [
          {
            id: 'ttmoe-balance-d1',
            kind: 'predict',
            question:
              'If four experts each receive one quarter of assignments, why is the auxiliary loss one even when their mean probabilities differ?',
            expectedConcepts: ['uniform', 'quarter', 'sum', 'probability', 'one'],
            contradictionProbe: 'What is the sum of the mean probabilities across all experts?',
            devilsAdvocateFollowup: 'Does observing a loss of one prove traffic is uniform?',
            directExplanation:
              'The uniform quarter factors out and cancels the multiplier four. Mean probabilities sum to one, so the loss is one.',
            retestQuestion: 'What happens with uniform mean probabilities but concentrated tie-broken traffic?',
          },
          {
            id: 'ttmoe-balance-d2',
            kind: 'find_flaw',
            question:
              'At k=1 all tokens choose expert zero among four experts with mean winning probability 0.6. Why would using selected gates give an incorrect loss of four?',
            expectedConcepts: ['gate', 'full', 'probability', 'collapse', 'confidence'],
            contradictionProbe: 'What is the renormalized gate of a lone winner?',
            devilsAdvocateFollowup:
              'Should a barely winning expert and a near-certain winner yield identical losses for the same traffic?',
            directExplanation:
              'The winner receives all assignments but only 0.6 mean probability. The correct loss is 2.4. A unit gate discards confidence.',
            retestQuestion: 'What loss follows if the mean winning probability rises to 0.95?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttmoe-final-1',
        kind: 'final_integrative',
        question:
          'Two tokens have probabilities [0.6,0.3,0.1] and [0.1,0.3,0.6]. For k=2 and scalar expert outputs [0,3,6], what outputs and auxiliary loss follow?',
        expectedConcepts: ['gates', 'shares', 'mean', 'slots', 'loss', 'quarter'],
        contradictionProbe: 'Which expert gets half the slots despite having less than half the probability mass?',
        devilsAdvocateFollowup: 'Why can this example yield a loss slightly below one?',
        directExplanation:
          'The winning gates give outputs 1 and 5. Shares are [0.25,0.5,0.25] and means are [0.35,0.30,0.35], giving loss 0.975.',
        retestQuestion:
          'What changes in the loss if each row instead assigns 0.4 to the middle expert and 0.5 to its winner?',
      },
      {
        id: 'ttmoe-final-2',
        kind: 'final_integrative',
        question:
          'With four identical logits on every token and k=2, how can the loss be one while two experts receive no work, and what would you monitor?',
        expectedConcepts: ['tie', 'index', 'uniform', 'probability', 'counts', 'load'],
        contradictionProbe: 'Which expert IDs receive all the calls under the tie rule?',
        devilsAdvocateFollowup: 'Could watching only the mean router probabilities reveal the idle experts?',
        directExplanation:
          'Ties send every token to zero and one. Uniform probabilities make the loss one for any assignment shares. Monitor per-expert call counts alongside it.',
        retestQuestion: 'What happens to counts and loss if k increases to four?',
      },
    ],
  },
  'pytorch-multi-head-latent-attention': {
    problemId: 'pytorch-multi-head-latent-attention',
    topicTitle: 'DeepSeek-Style Multi-Head Latent Attention & Weight Absorption',
    coreMentalModel:
      'Factor each head’s keys and values through a shared token table. Move the key map onto the query, mix the latent rows causally, then expand the pooled result through the value map.',
    subskills: [
      {
        id: 'ttmla-cache',
        name: 'Shared latent cache',
        shortGoal: 'Distinguish token-dependent state from projection parameters.',
        diagnosticProbe: {
          id: 'ttmla-cache-diag',
          kind: 'diagnostic',
          question:
            'For 20 tokens of width 16 and a 16×3 down-projection, what table is cached and which dimension indexes heads?',
          expectedConcepts: ['twenty', 'three', 'shared', 'token', 'latent'],
          contradictionProbe: 'How many projected rows does one new token append?',
          devilsAdvocateFollowup: 'If the heads read different keys, must they own different latent vectors?',
          directExplanation:
            'Twenty tokens produce twenty shared rows of width three. Head-specific up-projections supply the differences, so the cache has no head axis.',
          retestQuestion:
            'If eight heads grow to sixteen with the down-projection fixed, how many latent scalars does each new token add?',
        },
        drills: [
          {
            id: 'ttmla-cache-d1',
            kind: 'apply',
            question:
              'Eight heads use width 16 for keys and values and share a latent width of 32. What cache factor follows at equal precision?',
            expectedConcepts: ['keys', 'values', 'twice', 'latent', 'eight'],
            contradictionProbe: 'How many full key scalars accompany one token before counting values?',
            devilsAdvocateFollowup: 'Would doubling the history length change this factor?',
            directExplanation:
              'Keys and values each cost 128 scalars per token. Dividing their total of 256 by 32 shared scalars yields an eightfold reduction.',
            retestQuestion: 'What factor remains if the latent width doubles?',
          },
          {
            id: 'ttmla-cache-d2',
            kind: 'find_flaw',
            question:
              'A cache estimate charges every token for all up-projection matrices. Why does this distort the sequence-length dependence?',
            expectedConcepts: ['weights', 'shared', 'constant', 'token', 'history'],
            contradictionProbe: 'Does decoding one new token create a new trained matrix?',
            devilsAdvocateFollowup: 'Should a total device-memory estimate still include the matrices somewhere?',
            directExplanation:
              'Projection weights are shared parameters with constant size across the history. Only one new latent row is cached per token in this model.',
            retestQuestion: 'How would a separate cached positional vector of width r change the per-token count?',
          },
        ],
      },
      {
        id: 'ttmla-absorb',
        name: 'Key projection absorption',
        shortGoal: 'Move a per-head linear key map to the query while keeping the score unchanged.',
        diagnosticProbe: {
          id: 'ttmla-absorb-diag',
          kind: 'diagnostic',
          question:
            'For a row query of width five and a 2×5 key up-projection U, which operation gives a query that can dot a width-two latent?',
          expectedConcepts: ['transpose', 'query', 'rows', 'latent', 'two'],
          contradictionProbe: 'How many numbers result from taking a dot product with each row of U?',
          devilsAdvocateFollowup: 'If U were square, would shape checking alone catch a missing transpose?',
          directExplanation:
            'Multiply the query by U transpose. Each row of U yields one dot product, producing two latent coordinates.',
          retestQuestion: 'What shape does the absorbed query matrix have for seven queries and latent width three?',
        },
        drills: [
          {
            id: 'ttmla-absorb-d1',
            kind: 'apply',
            question:
              'Take c=[2,−1], U with rows [1,2] and [3,0], and q=[1,2]. How do the explicit and absorbed raw scores compare?',
            expectedConcepts: ['key', 'query', 'transpose', 'dot', 'seven'],
            contradictionProbe: 'Which key results from twice the first row of U minus the second?',
            devilsAdvocateFollowup: 'Would a symmetric test matrix expose an accidental transpose?',
            directExplanation:
              'The explicit key is [−1,4] and the transformed query is [5,3]. Both dot products give seven before scaling.',
            retestQuestion: 'What raw score results if the latent changes to [0,1]?',
          },
          {
            id: 'ttmla-absorb-d2',
            kind: 'find_flaw',
            question:
              'A refactor changes the score divisor from sqrt(64) to sqrt(4) after absorbing a width-64 head into four latent coordinates. What happens to the logits?',
            expectedConcepts: ['scale', 'four', 'larger', 'head', 'softmax'],
            contradictionProbe: 'Does reassociating a matrix product change the raw dot product?',
            devilsAdvocateFollowup: 'Would a single-token parity test expose this mistake?',
            directExplanation:
              'The divisor shrinks from eight to two. Logits become four times larger, sharpening unequal scores. Preserve the original head scale.',
            retestQuestion: 'When could the wrong divisor still yield uniform probabilities on multiple tokens?',
          },
        ],
      },
      {
        id: 'ttmla-pool',
        name: 'Value projection after pooling',
        shortGoal: 'Use linearity only after the causal attention weights have been computed.',
        diagnosticProbe: {
          id: 'ttmla-pool-diag',
          kind: 'diagnostic',
          question:
            'Why can a head pool latent rows before applying its value matrix even though the attention weights depend on those rows?',
          expectedConcepts: ['linear', 'weights', 'sum', 'shared', 'projection'],
          contradictionProbe: 'Once a query’s probabilities are known, what operation combines its values?',
          devilsAdvocateFollowup: 'Would the same rearrangement work with a different value matrix at every time step?',
          directExplanation:
            'For fixed weights, a weighted sum is linear. Every term shares the same value matrix, so it factors outside the sum.',
          retestQuestion: 'Where must a nonlinear activation on each reconstructed value remain?',
        },
        drills: [
          {
            id: 'ttmla-pool-d1',
            kind: 'predict',
            question:
              'Two latent rows [1,0] and [0,2] receive weights 0.75 and 0.25. What context enters the value projection and how many projections are needed for this query?',
            expectedConcepts: ['context', 'weighted', 'latent', 'one', 'pool'],
            contradictionProbe: 'How much of the second latent coordinate survives the weighting?',
            devilsAdvocateFollowup: 'Can another head reuse that context if its probabilities differ?',
            directExplanation:
              'The pooled latent is [0.75,0.5]. One value projection expands that context for this head and query.',
            retestQuestion: 'If the value matrix has one column [4,2], what scalar output follows?',
          },
          {
            id: 'ttmla-pool-d2',
            kind: 'find_flaw',
            question: 'An optimizer moves softmax before the latent dot products. Which axis loses its meaning?',
            expectedConcepts: ['token', 'latent', 'softmax', 'nonlinear', 'score'],
            contradictionProbe: 'How many weights should a query at time three have with zero-based indices?',
            devilsAdvocateFollowup: 'If latent width equals prefix length, would matching dimensions prove equivalence?',
            directExplanation:
              'Softmax must normalize one score per visible token. Applying it to latent coordinates normalizes features and breaks the nonlinear weighting rule.',
            retestQuestion: 'Which operations may move across the weighted value sum while leaving the probabilities fixed?',
          },
        ],
      },
      {
        id: 'ttmla-parity',
        name: 'Causality and parity checks',
        shortGoal: 'Design comparisons that localize errors in the two paths.',
        diagnosticProbe: {
          id: 'ttmla-parity-diag',
          kind: 'diagnostic',
          question:
            'At time zero, what should both MLA paths return for one head and which projection can this check isolate?',
          expectedConcepts: ['first', 'value', 'projection', 'one', 'latent'],
          contradictionProbe: 'How many entries can the first causal softmax contain?',
          devilsAdvocateFollowup: 'Can this test establish that the key projection is correct?',
          directExplanation:
            'The only weight is one. Both paths return the first latent through the value projection, independently of query and key scores.',
          retestQuestion: 'What is the shortest prefix that can test a nontrivial key preference?',
        },
        drills: [
          {
            id: 'ttmla-parity-d1',
            kind: 'apply',
            question:
              'How would you distinguish an incorrect attention scale from a faulty value projection using two tokens and known odds?',
            expectedConcepts: ['odds', 'values', 'scale', 'distinct', 'ratio'],
            contradictionProbe: 'Which two scalar values would make the output equal the second probability?',
            devilsAdvocateFollowup: 'Why would identical value rows hide the error?',
            directExplanation:
              'Use independently verified values zero and one. A scaled score gap of log three should yield 0.75, directly exposing a scale error.',
            retestQuestion: 'What second probability corresponds to a scaled score gap of zero?',
          },
          {
            id: 'ttmla-parity-d2',
            kind: 'find_flaw',
            question:
              'Both implementations agree to 1e−12 but use a shared helper that pools the entire history. What independent test would reveal the mistake?',
            expectedConcepts: ['causal', 'future', 'prefix', 'change', 'unchanged'],
            contradictionProbe: 'Can the first output legally depend on the final latent?',
            devilsAdvocateFollowup: 'Would a long random parity run detect the same shared defect?',
            directExplanation:
              'Perturb a future latent while fixing earlier queries. Earlier outputs must remain unchanged. Comparing two paths alone cannot detect shared future leakage.',
            retestQuestion: 'How would you test visibility of the diagonal token independently?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttmla-final-1',
        kind: 'final_integrative',
        question:
          'With H=4, d_h=8, d_c=2 and a prefix of five tokens, what intermediate widths, score count, divisor and cache factor should the absorbed path use?',
        expectedConcepts: ['latent', 'five', 'scale', 'projection', 'cache', 'shared'],
        contradictionProbe: 'How many key and value scalars per token would a full cache hold?',
        devilsAdvocateFollowup: 'Why does a two-coordinate dot product still carry an eight-feature scale?',
        directExplanation:
          'Each head maps its query to width two, scores five rows with divisor sqrt(8), pools to two and expands to eight. The shared cache saves a factor of 64/2 = 32.',
        retestQuestion: 'Which quantities change if the prefix grows to fifty tokens?',
      },
      {
        id: 'ttmla-final-2',
        kind: 'final_integrative',
        question:
          'A proposed variant applies ReLU after every value up-projection. With latents −1 and 1, equal weights and an identity value map, how does pooling first affect parity and the cache?',
        expectedConcepts: ['relu', 'nonlinear', 'zero', 'half', 'latent', 'cache'],
        contradictionProbe: 'What is the mean of the rectified values?',
        devilsAdvocateFollowup: 'Must a decoder store full values just because it can no longer delay ReLU?',
        directExplanation:
          'Rectifying each value gives a mean of one half. Rectifying the mean gives zero. A latent cache still works if values are reconstructed and rectified during the scan.',
        retestQuestion: 'Would replacing ReLU with a shared linear scaling restore the delayed projection?',
      },
    ],
  },
  'pytorch-tensor-parallel-mlp': {
    problemId: 'pytorch-tensor-parallel-mlp',
    topicTitle: 'Megatron-LM Column/Row Tensor-Parallel MLP & Ring All-Reduce',
    coreMentalModel:
      'The first projection splits output features, GELU preserves that split, and the second projection turns disjoint hidden slices into additive contributions. A ring sums and replicates only those contributions.',
    subskills: [
      {
        id: 'ttmlp-split',
        name: 'Column partition and local activation',
        shortGoal: 'Track hidden feature ownership through the first affine map.',
        diagnosticProbe: {
          id: 'ttmlp-split-diag',
          kind: 'diagnostic',
          question:
            'If a 6×12 first weight is split equally by columns across three ranks, what input, weight and bias does each rank need?',
          expectedConcepts: ['full', 'input', 'columns', 'four', 'bias'],
          contradictionProbe: 'How many input coordinates contribute to one hidden feature?',
          devilsAdvocateFollowup: 'Could you also split the input width without adding communication before GELU?',
          directExplanation:
            'Every rank needs the full six-feature input, four weight columns of height six and four matching biases. Each hidden coordinate is complete locally.',
          retestQuestion: 'What local hidden shape follows for a batch of five tokens?',
        },
        drills: [
          {
            id: 'ttmlp-split-d1',
            kind: 'apply',
            question:
              'Why can GELU run independently on feature shards while a softmax over the full hidden width would require information from neighbors?',
            expectedConcepts: ['elementwise', 'local', 'feature', 'denominator', 'softmax'],
            contradictionProbe: 'Which other hidden coordinates affect GELU of one scalar?',
            devilsAdvocateFollowup:
              'Would a normalization across the token axis require communication if each rank holds all tokens for its features?',
            directExplanation:
              'GELU is elementwise. A feature softmax needs a denominator spanning every shard, so local probabilities alone would normalize each slice separately.',
            retestQuestion: 'Would layer normalization across hidden features preserve the same communication pattern?',
          },
          {
            id: 'ttmlp-split-d2',
            kind: 'find_flaw',
            question:
              'A rank computes GELU on a partial input dot product and then adds its result to another rank’s activated partial. What fails for partials 1 and −1?',
            expectedConcepts: ['nonlinear', 'sum', 'zero', 'gelu', 'partial'],
            contradictionProbe: 'What is GELU of their sum?',
            devilsAdvocateFollowup: 'Would an identity activation conceal the partition error?',
            directExplanation:
              'The partials sum to zero, but GELU(1)+GELU(−1) is positive. Nonlinearity requires a complete preactivation before GELU.',
            retestQuestion: 'Which weight dimension can be split to produce complete first-layer activations locally?',
          },
        ],
      },
      {
        id: 'ttmlp-rows',
        name: 'Row partition and output bias',
        shortGoal: 'Show how local products reconstruct the second affine map.',
        diagnosticProbe: {
          id: 'ttmlp-rows-diag',
          kind: 'diagnostic',
          question:
            'A rank holds hidden features 4 through 6 inclusive. Which slice of a 10×8 second weight should it multiply and what width results?',
          expectedConcepts: ['rows', 'matching', 'eight', 'output', 'hidden'],
          contradictionProbe: 'Which weight index contracts with the hidden coordinate?',
          devilsAdvocateFollowup: 'Would taking three columns instead produce all eight output coordinates?',
          directExplanation:
            'Take rows four, five and six with all eight columns. The product contributes to every output coordinate.',
          retestQuestion: 'What local product shape results for two tokens and five output columns?',
        },
        drills: [
          {
            id: 'ttmlp-rows-d1',
            kind: 'apply',
            question:
              'Local hidden slices are [2,3] and [−1], with matching output weights [4,5] and [7]. What scalar emerges after reduction and bias 2?',
            expectedConcepts: ['partial', 'product', 'sum', 'bias', 'eighteen'],
            contradictionProbe: 'What partial does each rank contribute before bias?',
            devilsAdvocateFollowup: 'Could concatenating the two partials reconstruct that scalar without another sum?',
            directExplanation: 'The local products are 23 and −7. Their sum is 16 and one bias addition gives eighteen.',
            retestQuestion: 'What happens if the second hidden slice changes to zero?',
          },
          {
            id: 'ttmlp-rows-d2',
            kind: 'find_flaw',
            question: 'Four ranks add b2=[3,−2] to each partial before a sum. What error vector reaches every replica?',
            expectedConcepts: ['bias', 'four', 'extra', 'three', 'replica'],
            contradictionProbe: 'What output would zero second-layer weights produce in that implementation?',
            devilsAdvocateFollowup: 'Could dividing the local bias by four restore mathematical parity?',
            directExplanation:
              'The reduction includes four biases, leaving three extra copies or [9,−6]. Add the shared bias once after reduction.',
            retestQuestion: 'Which bias can safely be applied locally before the first activation and why?',
          },
        ],
      },
      {
        id: 'ttmlp-scatter',
        name: 'Ring reduce-scatter',
        shortGoal: 'Trace chunk ownership and synchronous additions.',
        diagnosticProbe: {
          id: 'ttmlp-scatter-diag',
          kind: 'diagnostic',
          question:
            'In a four-rank ring, rank r sends chunk r−t at step t modulo four. Which chunk does rank two receive at step zero and what does it do with it?',
          expectedConcepts: ['previous', 'one', 'chunk', 'add', 'local'],
          contradictionProbe: 'Which rank sends to rank two?',
          devilsAdvocateFollowup: 'Why would replacing the local chunk lose a contribution in this phase?',
          directExplanation:
            'The previous rank is one and sends chunk one. Rank two adds that message to its own chunk one before forwarding the sum.',
          retestQuestion: 'Which chunk does rank two send at step one?',
        },
        drills: [
          {
            id: 'ttmlp-scatter-d1',
            kind: 'predict',
            question:
              'Under the r−t send schedule with three ranks, where is chunk zero fully reduced after two rounds and which contributions arrived there?',
            expectedConcepts: ['zero', 'one', 'two', 'rank', 'sum'],
            contradictionProbe: 'Where does rank zero send chunk zero in the first round?',
            devilsAdvocateFollowup: 'Does the original sender already have the final sum when the second round ends?',
            directExplanation:
              'Chunk zero travels from rank zero to one to two. Each adds its local contribution, so rank two owns the full sum.',
            retestQuestion: 'Which rank finishes chunk one under the same schedule?',
          },
          {
            id: 'ttmlp-scatter-d2',
            kind: 'find_flaw',
            question:
              'Why does splitting a length-seven vector into three slices of fixed length 7//3 lose data, and how do proportional boundaries help?',
            expectedConcepts: ['remainder', 'boundary', 'seven', 'chunk', 'floor'],
            contradictionProbe: 'Which element is left out after three chunks of length two?',
            devilsAdvocateFollowup: 'If there are more ranks than elements, do empty chunks need to disappear from the schedule?',
            directExplanation:
              'Fixed slices cover six entries. Boundaries floor(j*7/3) give 0,2,4,7, covering the remainder while keeping the same chunk IDs on every rank.',
            retestQuestion: 'Which boundaries result for length two over four ranks?',
          },
        ],
      },
      {
        id: 'ttmlp-gather',
        name: 'Replication and collective cost',
        shortGoal: 'Separate copying completed sums from accumulating partial ones.',
        diagnosticProbe: {
          id: 'ttmlp-gather-diag',
          kind: 'diagnostic',
          question:
            'At the start of all-gather each rank owns one complete chunk. Why must an incoming complete chunk overwrite its destination?',
          expectedConcepts: ['complete', 'copy', 'partial', 'double', 'count'],
          contradictionProbe: 'Does the incoming sum already include the receiver’s contribution?',
          devilsAdvocateFollowup: 'Would addition be safe if every nonowned buffer had been explicitly zeroed first?',
          directExplanation:
            'The incoming sum includes every rank. Adding an old partial would double count contributions. Copy the completed chunk into place.',
          retestQuestion: 'Which chunk should a rank forward after receiving a completed chunk?',
        },
        drills: [
          {
            id: 'ttmlp-gather-d1',
            kind: 'apply',
            question:
              'For four ranks and 120 scalars per rank, how many scalars does each rank send across both ring phases with equal chunks?',
            expectedConcepts: ['thirty', 'chunk', 'six', 'rounds', 'send'],
            contradictionProbe: 'How many neighbors must one chunk traverse per phase?',
            devilsAdvocateFollowup: 'Does the count include both sends and receives or only sends?',
            directExplanation:
              'Each chunk holds thirty scalars. Three rounds per phase give six sends of thirty, totaling 180 scalars per rank.',
            retestQuestion: 'How many send rounds remain for a single rank?',
          },
          {
            id: 'ttmlp-gather-d2',
            kind: 'find_flaw',
            question:
              'An implementation returns [total]*P after computing the right sum. How could a later in-place bias update expose a replica bug?',
            expectedConcepts: ['alias', 'copy', 'list', 'shared', 'mutation'],
            contradictionProbe: 'What happens to rank one when rank zero changes total[0]?',
            devilsAdvocateFollowup: 'Would checking only value equality immediately after reduction catch this?',
            directExplanation:
              'List repetition aliases the same buffer across ranks. Build an independent flat list per rank and mutate one to test isolation.',
            retestQuestion: 'How could you also check that the input buffers survive the collective unchanged?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttmlp-final-1',
        kind: 'final_integrative',
        question:
          'For T=3, D=4, hidden width ten split as [3,3,4] and output width two, what shapes enter GELU, the ring and the returned result, and when is bias applied?',
        expectedConcepts: ['local', 'hidden', 'partial', 'six', 'reduce', 'bias'],
        contradictionProbe: 'Do unequal hidden widths imply unequal message lengths?',
        devilsAdvocateFollowup: 'Why is a hidden all-gather unnecessary even for the larger last shard?',
        directExplanation:
          'Local GELU sees 3×3, 3×3 and 3×4 after local biases. Each row-sharded product contributes six scalars. Sum them once, reshape to 3×2 and add b2 once.',
        retestQuestion: 'How does changing the output width to five affect the collective buffers?',
      },
      {
        id: 'ttmlp-final-2',
        kind: 'final_integrative',
        question:
          'A three-rank MLP passes one-rank tests but produces three times the intended bias with zero W2. How would you distinguish early bias addition from a faulty gather using a separate ring test?',
        expectedConcepts: ['zero', 'bias', 'partial', 'known', 'ring', 'copy'],
        contradictionProbe: 'What must every pre-reduction partial contain when W2 is zero?',
        devilsAdvocateFollowup: 'Could a ring that double counts nonzero chunks still pass an all-zero collective test?',
        directExplanation:
          'Inspect the partials for leaked bias. Then reduce distinct nonzero vectors and compare each replica with a direct sum. Correct zero partials stay zero under copying or addition.',
        retestQuestion:
          'If only rank zero contributes a one at index two, what should each replica contain after the gather?',
      },
    ],
  },
};
