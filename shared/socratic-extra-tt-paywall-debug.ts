import type { SocraticProblemBlueprint } from './types.ts';

export const EXTRA_TT_PAYWALL_DEBUG_SOCRATIC: Record<string, SocraticProblemBlueprint> = {
  'pytorch-debug-grad-accum': {
    problemId: 'pytorch-debug-grad-accum',
    topicTitle: 'Debug: Training Changes When You Split a Batch',
    coreMentalModel:
      'A logical batch has one objective and one parameter snapshot. Slice boundaries control memory use. Each example still gets the same vote in a single SGD update.',
    subskills: [
      {
        id: 'ttpd-acc-local',
        name: 'Local loss derivatives',
        shortGoal: 'Recover the gradient vector and intercept from residuals.',
        diagnosticProbe: {
          id: 'ttpd-acc-local-diag',
          kind: 'diagnostic',
          question:
            'For prediction 5, target 2 and features (2,−1), what gradient does half squared error contribute to (w₁,w₂,b)?',
          expectedConcepts: ['residual', 'feature', 'bias', 'gradient', 'three'],
          contradictionProbe: 'What derivative connects the prediction to the bias?',
          devilsAdvocateFollowup: 'Why would a factor of two survive the half in the loss?',
          directExplanation: 'The residual is 3. Multiplying by the two features and a constant one gives (6,−3,3).',
          retestQuestion: 'How does the gradient change if the prediction falls to 1?',
        },
        drills: [
          {
            id: 'ttpd-acc-local-d1',
            kind: 'predict',
            question: 'Two residuals are 3 and −3 on scalar features 1 and −1, so which mean derivatives vanish?',
            expectedConcepts: ['bias', 'cancels', 'weight', 'feature', 'mean'],
            contradictionProbe: 'What are the two residual times feature products?',
            devilsAdvocateFollowup: 'Does a zero mean residual certify an optimal slope?',
            directExplanation:
              'The bias terms cancel. Both weight contributions equal 3, so the mean slope derivative is 3.',
            retestQuestion: 'What happens if both features equal one?',
          },
          {
            id: 'ttpd-acc-local-d2',
            kind: 'find_flaw',
            question: 'Why does dividing only dw by slice length distort training when db is a sum?',
            expectedConcepts: ['sum', 'mean', 'bias', 'length', 'scale'],
            contradictionProbe: 'How does duplicating each row affect the two derivatives?',
            devilsAdvocateFollowup: 'Could one shared learning rate correct both scales?',
            directExplanation:
              'Repeating rows preserves the weight mean and multiplies the bias sum. Both derivatives must use the same reduction.',
            retestQuestion: 'What bias derivative should four identical residuals of −2 produce?',
          },
        ],
      },
      {
        id: 'ttpd-acc-mass',
        name: 'Slice weights',
        shortGoal: 'Reconstruct a batch mean from unequal groups.',
        diagnosticProbe: {
          id: 'ttpd-acc-mass-diag',
          kind: 'diagnostic',
          question: 'Slices of sizes four and one have mean gradients 2 and 12, so what is the five-row mean?',
          expectedConcepts: ['four', 'one', 'weighted', 'mean', 'total'],
          contradictionProbe: 'How many individual copies of 2 does the first mean represent in the sum?',
          devilsAdvocateFollowup: 'Why might averaging the two means seem fair?',
          directExplanation: 'Recover the sums 8 and 12 and divide their total by five. The full mean is 4.',
          retestQuestion: 'How does the result change if the slice sizes are reversed?',
        },
        drills: [
          {
            id: 'ttpd-acc-mass-d1',
            kind: 'predict',
            question:
              'If six equal slices all have mean gradient g, what update follows from adding their means and stepping once?',
            expectedConcepts: ['six', 'sum', 'mean', 'rate', 'scale'],
            contradictionProbe: 'What would one unsplit batch contribute?',
            devilsAdvocateFollowup: 'Would the error disappear if the examples were shuffled?',
            directExplanation:
              'Adding the means yields 6g, making the step six times as large for any order of equal slices.',
            retestQuestion: 'How can you rescale the sum for exactly three equal slices?',
          },
          {
            id: 'ttpd-acc-mass-d2',
            kind: 'apply',
            question:
              'For eleven examples chunked four at a time, what multipliers should the three slice means receive?',
            expectedConcepts: ['four', 'three', 'eleven', 'tail', 'weight'],
            contradictionProbe: 'How many examples reach the final slice?',
            devilsAdvocateFollowup: 'Why can a constant one-third multiplier bias this update?',
            directExplanation:
              'The counts 4, 4 and 3 give weights 4/11, 4/11 and 3/11. Each row then has coefficient 1/11.',
            retestQuestion: 'What multiplier applies if the chunk capacity exceeds eleven?',
          },
        ],
      },
      {
        id: 'ttpd-acc-timing',
        name: 'Optimizer timing',
        shortGoal: 'Distinguish accumulation from sequential training.',
        diagnosticProbe: {
          id: 'ttpd-acc-timing-diag',
          kind: 'diagnostic',
          question:
            'With w=0, fixed zero bias, unit inputs and targets 1 then 3, what residual should the second slice see for one logical step?',
          expectedConcepts: ['snapshot', 'residual', 'three', 'fixed', 'weights'],
          contradictionProbe: 'What prediction does the original parameter give on the second row?',
          devilsAdvocateFollowup: 'Would an early step of size 0.1 preserve that prediction?',
          directExplanation:
            'The original prediction is zero, giving residual −3. An early update would change w to 0.1 and the residual to −2.9.',
          retestQuestion: 'Which parameter values must a third slice read?',
        },
        drills: [
          {
            id: 'ttpd-acc-timing-d1',
            kind: 'find_flaw',
            question:
              'If a loop applies g₁ and then applies the running sum g₁+g₂, how often does the first contribution affect the parameters?',
            expectedConcepts: ['twice', 'first', 'accumulated', 'step', 'reuse'],
            contradictionProbe: 'What is the total displacement for fixed gradients and unit learning rate?',
            devilsAdvocateFollowup: 'Would correcting the slice weights alone remove this repetition?',
            directExplanation:
              'The displacement is −2g₁−g₂. The first gradient is spent twice even before accounting for changing parameters.',
            retestQuestion: 'How many times is the first contribution spent over four such iterations?',
          },
          {
            id: 'ttpd-acc-timing-d2',
            kind: 'explain_why',
            question:
              'Where should gradient buffers be initialized and consumed across three logical batches of two slices each?',
            expectedConcepts: ['zero', 'batch', 'accumulate', 'once', 'step'],
            contradictionProbe: 'What survives if you clear the buffer before the second slice?',
            devilsAdvocateFollowup: 'Why would clearing only once at the start of training contaminate batch two?',
            directExplanation:
              'Start each logical batch with zero buffers, accumulate both slices, then perform one step. Each later batch starts fresh.',
            retestQuestion: 'How many optimizer steps should ten slices grouped in pairs produce?',
          },
        ],
      },
      {
        id: 'ttpd-acc-replay',
        name: 'Invariance checks',
        shortGoal: 'Build tests that isolate scaling, ordering and stale state.',
        diagnosticProbe: {
          id: 'ttpd-acc-replay-diag',
          kind: 'diagnostic',
          question: 'Which comparison can expose a split-batch bug that leaves final training accuracy unchanged?',
          expectedConcepts: ['parameters', 'bias', 'step', 'full', 'split'],
          contradictionProbe: 'Can two distinct parameter vectors classify the same points correctly?',
          devilsAdvocateFollowup: 'Why compare after one update if the model eventually converges?',
          directExplanation:
            'Start from identical weights and compare every weight and bias after one full versus split step. Accuracy can hide a changed trajectory.',
          retestQuestion: 'How would you extend the comparison over twenty updates?',
        },
        drills: [
          {
            id: 'ttpd-acc-replay-d1',
            kind: 'apply',
            question:
              'How can a single nonzero residual in a singleton tail expose incorrect averaging over three slices of sizes 4,4,1?',
            expectedConcepts: ['tail', 'nine', 'third', 'bias', 'residual'],
            contradictionProbe: 'What fraction of the examples lies in that last slice?',
            devilsAdvocateFollowup: 'Would identical residuals in all rows expose the same mistake?',
            directExplanation:
              'With tail residual r the correct bias gradient is r/9. Averaging the three means gives r/3, tripling its influence.',
            retestQuestion: 'What do the two rules yield for tail residual 18?',
          },
          {
            id: 'ttpd-acc-replay-d2',
            kind: 'predict',
            question: 'Why can two correct reductions differ in their last floating-point digits after permuting rows?',
            expectedConcepts: ['rounding', 'order', 'sum', 'tolerance', 'floating'],
            contradictionProbe: 'Which additions are grouped differently after the permutation?',
            devilsAdvocateFollowup: 'Should a difference of 0.1 on unit-scale data be excused as rounding?',
            directExplanation:
              'Floating-point addition rounds intermediate sums. Changing groups can perturb low bits, so compare small well-scaled cases with a tight tolerance.',
            retestQuestion: 'How would you distinguish rounding noise from a systematic factor of two?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttpd-acc-final-1',
        kind: 'final_integrative',
        question:
          'A patch moves SGD outside the loop and divides by the number of chunks but fails on 13 rows split 6,6,1, so what correction and test would you propose?',
        expectedConcepts: ['weighted', 'tail', 'count', 'thirteen', 'outlier'],
        contradictionProbe: 'Which row gets one third of the patched update?',
        devilsAdvocateFollowup: 'Why do all evenly divided tests pass this patch?',
        directExplanation:
          'Weight the three means by 6/13, 6/13 and 1/13 at one snapshot. Put the only nonzero error in the last row and compare against full SGD.',
        retestQuestion: 'How could you obtain the same result by accumulating sums?',
      },
      {
        id: 'ttpd-acc-final-2',
        kind: 'final_integrative',
        question:
          'A weighted implementation matches the first update but drifts on the second even with one slice per batch, so what state would you inspect and how would you isolate it?',
        expectedConcepts: ['stale', 'gradients', 'reset', 'second', 'zero'],
        contradictionProbe: 'What should happen if the second batch has zero residuals at the updated weights?',
        devilsAdvocateFollowup: 'Can a short final slice explain drift when both batches are unsplit?',
        directExplanation:
          'Inspect both gradient buffers at batch entry. Fit the second targets to the new predictions so any extra SGD motion reveals stale contributions.',
        retestQuestion: 'How would you isolate stale bias using zero feature vectors?',
      },
    ],
  },
  'pytorch-debug-val-mode': {
    problemId: 'pytorch-debug-val-mode',
    topicTitle: 'Debug: Validation Changes the Next Epoch',
    coreMentalModel:
      'Treat evaluation as a read-only function of a model snapshot. The choice of normalization statistics and the decision to accumulate derivatives are independent.',
    subskills: [
      {
        id: 'ttpd-val-moments',
        name: 'Batch versus stored moments',
        shortGoal: 'Predict how validation grouping changes the normalized value.',
        diagnosticProbe: {
          id: 'ttpd-val-moments-diag',
          kind: 'diagnostic',
          question:
            'With running mean 2 and variance 4, what normalized value should validation assign to a singleton input 8?',
          expectedConcepts: ['mean', 'variance', 'three', 'epsilon', 'running'],
          contradictionProbe: 'What mean would a training-mode singleton compute?',
          devilsAdvocateFollowup: 'Why might zero look numerically plausible for this input?',
          directExplanation:
            'Frozen normalization gives 6 divided by the square root of 4.00001, close to 3. A singleton centered on itself gives zero.',
          retestQuestion: 'How would the frozen result change for input 2?',
        },
        drills: [
          {
            id: 'ttpd-val-moments-d1',
            kind: 'predict',
            question:
              'A running mean starts at 5 and a batch has mean 25, so where does a mistaken training forward with momentum 0.1 leave it?',
            expectedConcepts: ['seven', 'momentum', 'batch', 'running', 'update'],
            contradictionProbe: 'How much of the old value survives the update?',
            devilsAdvocateFollowup: 'Would skipping the optimizer prevent this movement?',
            directExplanation:
              'The forward pass writes 0.9 times 5 plus 0.1 times 25, giving 7 even with no optimizer step.',
            retestQuestion: 'Where would a second identical update leave the mean?',
          },
          {
            id: 'ttpd-val-moments-d2',
            kind: 'apply',
            question:
              'How can you check frozen normalization by evaluating one point alone and then beside an extreme outlier?',
            expectedConcepts: ['grouping', 'prediction', 'frozen', 'outlier', 'independent'],
            contradictionProbe: 'Does the full two-point loss isolate the first prediction?',
            devilsAdvocateFollowup: 'Could a change in the mean loss come entirely from the outlier’s error?',
            directExplanation:
              'Inspect the first prediction or compare batch loss with the mean of the two singleton losses. Frozen statistics make each prediction independent of its neighbors.',
            retestQuestion: 'How should you combine losses from validation chunks of sizes one and four?',
          },
        ],
      },
      {
        id: 'ttpd-val-guards',
        name: 'Independent mode and gradient controls',
        shortGoal: 'Separate forward-state writes from gradient accumulation.',
        diagnosticProbe: {
          id: 'ttpd-val-guards-diag',
          kind: 'diagnostic',
          question: 'If evaluate switches training off but leaves backward enabled, which state can still change?',
          expectedConcepts: ['gradient', 'weight', 'bias', 'backward', 'buffers'],
          contradictionProbe: 'What condition guards the two gradient additions in _loss?',
          devilsAdvocateFollowup: 'Does a frozen normalization denominator force the head derivatives to vanish?',
          directExplanation:
            'The backward switch still accumulates grad_w and grad_b from validation residuals. The mode flag controls only moment selection and updates.',
          retestQuestion: 'Which switch must accompany evaluation mode in this model?',
        },
        drills: [
          {
            id: 'ttpd-val-guards-d1',
            kind: 'find_flaw',
            question: 'Why can a backward-disabled validation call still corrupt future predictions in training mode?',
            expectedConcepts: ['forward', 'running', 'mean', 'variance', 'training'],
            contradictionProbe: 'When are the running moments written relative to the gradient branch?',
            devilsAdvocateFollowup: 'Would clearing gradients after that call restore the original moments?',
            directExplanation:
              'The training forward writes both running moments before reaching the backward condition. Disabling derivatives alone leaves those writes intact.',
            retestQuestion: 'What comparison would reveal this bug immediately after one call?',
          },
          {
            id: 'ttpd-val-guards-d2',
            kind: 'predict',
            question:
              'A validation sample has normalized value 3 and residual −2, so what extra SGD displacement does accidental accumulation cause at learning rate 0.1?',
            expectedConcepts: ['gradient', 'residual', 'weight', 'bias', 'positive'],
            contradictionProbe: 'What sign does SGD apply to the stored gradient?',
            devilsAdvocateFollowup: 'Would a correct training gradient cancel the validation contribution in general?',
            directExplanation:
              'Validation adds −6 and −2 to the buffers. The next step shifts the weight by an extra 0.6 and bias by 0.2.',
            retestQuestion: 'What extra displacement remains if the normalized value is zero?',
          },
        ],
      },
      {
        id: 'ttpd-val-restore',
        name: 'Preserving caller state',
        shortGoal: 'Protect pending gradients and restore the entry mode on every exit.',
        diagnosticProbe: {
          id: 'ttpd-val-restore-diag',
          kind: 'diagnostic',
          question: 'Why is zeroing both gradients at the end of evaluate unsafe between two training microbatches?',
          expectedConcepts: ['pending', 'gradients', 'accumulation', 'erase', 'training'],
          contradictionProbe: 'Which contribution is already present before validation begins?',
          devilsAdvocateFollowup: 'Would this patch pass tests that always start with empty buffers?',
          directExplanation:
            'Zeroing destroys any earlier training contribution. Prevent validation writes so the pending sum survives exactly.',
          retestQuestion: 'Which nonzero sentinel values could expose an unconditional reset?',
        },
        drills: [
          {
            id: 'ttpd-val-restore-d1',
            kind: 'find_flaw',
            question: 'A helper always sets training=True on return, so which caller sees a mode leak?',
            expectedConcepts: ['previous', 'mode', 'false', 'restore', 'nested'],
            contradictionProbe: 'What state should follow evaluation entered with training=False?',
            devilsAdvocateFollowup: 'Why might a normal epoch loop miss this bug?',
            directExplanation:
              'A caller already evaluating expects False on return. Save the incoming flag and restore it so nested evaluation respects its caller.',
            retestQuestion: 'How would you exercise both possible entry flags in one test?',
          },
          {
            id: 'ttpd-val-restore-d2',
            kind: 'apply',
            question: 'How should a temporary mode switch behave if metric computation raises a TypeError?',
            expectedConcepts: ['finally', 'restore', 'exception', 'flag', 'propagate'],
            contradictionProbe: 'Will a restoration statement after return execute?',
            devilsAdvocateFollowup: 'Why could swallowing the exception make the validation report misleading?',
            directExplanation:
              'Save the flag and restore it in finally around the loss call. The exception can propagate while the original mode is recovered.',
            retestQuestion: 'How would you verify restoration with a deliberately invalid target?',
          },
        ],
      },
      {
        id: 'ttpd-val-replay',
        name: 'Training replay and leakage',
        shortGoal: 'Use matched runs to identify which state diverged first.',
        diagnosticProbe: {
          id: 'ttpd-val-replay-diag',
          kind: 'diagnostic',
          question:
            'Which fields should match between identical models after zero versus ten validation passes before another optimizer step?',
          expectedConcepts: ['parameters', 'buffers', 'moments', 'mode', 'gradients'],
          contradictionProbe: 'Can unchanged weights rule out a pending update?',
          devilsAdvocateFollowup: 'Why compare the mode even when train_step forces it to True?',
          directExplanation:
            'Compare w, b, both gradients, both running moments and the mode. A caller may consume any of these before training resumes.',
          retestQuestion: 'Which additional comparison checks the next epoch directly?',
        },
        drills: [
          {
            id: 'ttpd-val-replay-d1',
            kind: 'explain_why',
            question:
              'If only running moments were polluted, why might the next training weights still match in this specific model?',
            expectedConcepts: ['batch', 'statistics', 'training', 'forward', 'running'],
            contradictionProbe: 'Which mean enters the training residuals?',
            devilsAdvocateFollowup: 'Does weight equality alone certify identical evaluation behavior?',
            directExplanation:
              'Training uses fresh batch moments, so its head gradient ignores the stored moments. Later evaluation still reads the polluted values.',
            retestQuestion: 'Which metric would expose the difference without another training step?',
          },
          {
            id: 'ttpd-val-replay-d2',
            kind: 'predict',
            question:
              'After ten mistaken training forwards on batches with the same mean, what fraction of the initial mean offset remains?',
            expectedConcepts: ['power', 'decay', 'momentum', 'offset', 'ten'],
            contradictionProbe: 'How does one update scale the difference from the batch mean?',
            devilsAdvocateFollowup: 'Would ten updates with momentum 0.1 erase the entire initial offset?',
            directExplanation:
              'The difference is multiplied by 0.9 each time. After ten updates about 0.349 of the original offset remains.',
            retestQuestion: 'How would momentum 0.5 change the two-step fraction?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttpd-val-final-1',
        kind: 'final_integrative',
        question:
          'The validation loss uses stored moments correctly but the next SGD step still moves with validation frequency, so how would you locate and repair the leak?',
        expectedConcepts: ['backward', 'gradients', 'compare', 'pending', 'disable'],
        contradictionProbe: 'What changes before the optimizer has touched either parameter?',
        devilsAdvocateFollowup: 'Why might clearing the buffers hide the issue while damaging accumulation?',
        directExplanation:
          'Compare the gradient buffers around evaluate using nonzero sentinels. Disable backward during evaluation and leave existing contributions untouched.',
        retestQuestion: 'How would you test the fix with identical training batches on cloned models?',
      },
      {
        id: 'ttpd-val-final-2',
        kind: 'final_integrative',
        question:
          'How would you design a validation helper that is safe inside another evaluation context and prove its output and state are correct?',
        expectedConcepts: ['frozen', 'backward', 'restore', 'snapshot', 'replay'],
        contradictionProbe: 'What value should the mode have after an inner evaluation fails?',
        devilsAdvocateFollowup: 'Can an unchanged model snapshot prove the returned metric used running moments?',
        directExplanation:
          'Use frozen moments and disable backward, then restore the entry flag in finally. Compare the loss against a hand calculation and replay the next step from matching snapshots.',
        retestQuestion: 'Which shifted singleton would make batch statistics visibly wrong?',
      },
    ],
  },
  'pytorch-debug-residual-grad': {
    problemId: 'pytorch-debug-residual-grad',
    topicTitle: 'Debug: Loss Falls but the Convolutions Never Learn',
    coreMentalModel:
      'Trace one upstream derivative through both sides of the addition. A working head can lower loss even if a workspace write destroys every derivative entering the filters.',
    subskills: [
      {
        id: 'ttpd-res-motion',
        name: 'Learning versus loss reduction',
        shortGoal: 'Identify which parameters account for a falling objective.',
        diagnosticProbe: {
          id: 'ttpd-res-motion-diag',
          kind: 'diagnostic',
          question:
            'How could the training loss drop for fifty steps while both convolution kernels stay exactly fixed?',
          expectedConcepts: ['head', 'slope', 'bias', 'features', 'fixed'],
          contradictionProbe: 'Which trainable parameters remain downstream of the residual sum?',
          devilsAdvocateFollowup: 'Does a changing prediction require a changing feature extractor?',
          directExplanation:
            'The head can refit slope and bias on fixed features. Its progress can conceal zero filter gradients.',
          retestQuestion: 'Which measurements would distinguish head learning from filter learning?',
        },
        drills: [
          {
            id: 'ttpd-res-motion-d1',
            kind: 'apply',
            question:
              'Which quantities would you log around a single optimizer step to distinguish missing gradients from a skipped parameter update?',
            expectedConcepts: ['norm', 'gradient', 'delta', 'before', 'after'],
            contradictionProbe: 'What does a nonzero dk2 with an unchanged kernel suggest?',
            devilsAdvocateFollowup: 'Could a zero learning rate produce the same observed parameter motion?',
            directExplanation:
              'Record the gradient norm and the before-to-after change for each kernel. A nonzero gradient with no movement points to the update path or step size.',
            retestQuestion: 'What would zero gradients and a moving kernel suggest about the optimizer?',
          },
          {
            id: 'ttpd-res-motion-d2',
            kind: 'predict',
            question:
              'If the head slope starts at zero and the bias is wrong, which derivatives can be nonzero on the first backward pass?',
            expectedConcepts: ['slope', 'bias', 'zero', 'head', 'branch'],
            contradictionProbe: 'What factor connects the prediction derivative to the residual output?',
            devilsAdvocateFollowup: 'Why could a healthy model start learning its filters on the second step?',
            directExplanation:
              'Head derivatives can be nonzero, but the zero slope blocks dy and both filter gradients. A first update to the slope can open the path.',
            retestQuestion: 'What initialization would remove this ambiguity from a gradient test?',
          },
        ],
      },
      {
        id: 'ttpd-res-fork',
        name: 'Residual addition and chain rule',
        shortGoal: 'Route the upstream derivative through both branches and combine their returns.',
        diagnosticProbe: {
          id: 'ttpd-res-fork-diag',
          kind: 'diagnostic',
          question: 'If y=x+F(x) with scalar F′(x)=2 and dy=3, what input gradient should return?',
          expectedConcepts: ['skip', 'branch', 'sum', 'nine', 'derivative'],
          contradictionProbe: 'What is the direct derivative of y with respect to the skip input?',
          devilsAdvocateFollowup: 'Why would splitting dy equally between the paths change the derivative?',
          directExplanation:
            'The skip contributes 3 and the branch contributes 6. Addition sends the full upstream derivative to each input, yielding 9 at x.',
          retestQuestion: 'What happens when F′(x)=−1?',
        },
        drills: [
          {
            id: 'ttpd-res-fork-d1',
            kind: 'explain_why',
            question: 'Why can a correct dx still resemble dy even when the branch participates in the forward pass?',
            expectedConcepts: ['relu', 'inactive', 'jacobian', 'zero', 'skip'],
            contradictionProbe: 'What happens to branch derivatives when every first-layer preactivation is negative?',
            devilsAdvocateFollowup: 'Does an active identity path guarantee a nonzero branch Jacobian?',
            directExplanation:
              'Inactive ReLUs can make the local branch Jacobian zero. Then only the skip contributes to dx despite execution of the branch.',
            retestQuestion: 'What input and center tap could force a positive hidden activation?',
          },
          {
            id: 'ttpd-res-fork-d2',
            kind: 'apply',
            question:
              'With hidden values [2,0,3] and incoming derivatives [4,5,−1], what should reach the first convolution through ReLU?',
            expectedConcepts: ['mask', 'positive', 'zero', 'derivative', 'negative'],
            contradictionProbe: 'Which quantity decides whether the last site passes a gradient?',
            devilsAdvocateFollowup: 'Should a negative incoming derivative be clipped at an active site?',
            directExplanation:
              'Gate by the forward activation, giving [4,0,−1]. A positive activation passes either sign and the specified derivative at zero is zero.',
            retestQuestion: 'What changes if all three preactivations are negative?',
          },
        ],
      },
      {
        id: 'ttpd-res-alias',
        name: 'Workspace lifetime',
        shortGoal: 'Find the write that erases a still-live derivative.',
        diagnosticProbe: {
          id: 'ttpd-res-alias-diag',
          kind: 'diagnostic',
          question:
            'When dout and dx name the same Python list, what does clearing dx by slice assignment do to the values read by the tap loop?',
          expectedConcepts: ['alias', 'list', 'zero', 'overwrite', 'upstream'],
          contradictionProbe: 'How many underlying lists exist after passing scratch twice?',
          devilsAdvocateFollowup: 'Would separate parameter names inside the function isolate the data?',
          directExplanation:
            'Slice assignment mutates the shared list. Clearing the output workspace also zeros the incoming gradient before the first multiply.',
          retestQuestion: 'How could an object identity check catch this call?',
        },
        drills: [
          {
            id: 'ttpd-res-alias-d1',
            kind: 'find_flaw',
            question:
              'Why could replacing dx[:] with dx inside the helper appear to fix dk2 while leaving dk1 incorrect?',
            expectedConcepts: ['rebind', 'caller', 'scratch', 'local', 'gradient'],
            contradictionProbe: 'Which list receives writes after the local name is rebound?',
            devilsAdvocateFollowup:
              'Will the caller automatically receive a locally allocated list when the function returns only dk?',
            directExplanation:
              'Rebinding protects dout but redirects dx writes to an unreturned local list. The caller then gates stale values instead of the hidden derivative.',
            retestQuestion: 'How would returning both derivatives change the workspace contract?',
          },
          {
            id: 'ttpd-res-alias-d2',
            kind: 'apply',
            question:
              'Which two buffers should the second convolution read and write if dy must survive until the final skip addition?',
            expectedConcepts: ['dy', 'scratch', 'distinct', 'read', 'write'],
            contradictionProbe: 'When is the last use of the original dy?',
            devilsAdvocateFollowup:
              'Could writing the hidden derivative directly over dy corrupt dx even if dk2 is correct?',
            directExplanation:
              'Read dy and write a distinct scratch buffer. Gate scratch for the first filter and keep dy intact for the skip sum.',
            retestQuestion: 'At what point can the hidden derivative buffer safely be reused?',
          },
        ],
      },
      {
        id: 'ttpd-res-check',
        name: 'Independent gradient evidence',
        shortGoal: 'Test local derivatives, padding and signal learning independently.',
        diagnosticProbe: {
          id: 'ttpd-res-check-diag',
          kind: 'diagnostic',
          question: 'How would you estimate the derivative of the left tap of k2 from two scalar loss evaluations?',
          expectedConcepts: ['centered', 'perturb', 'epsilon', 'difference', 'loss'],
          contradictionProbe: 'Which other parameters must stay fixed across the two evaluations?',
          devilsAdvocateFollowup: 'Why can using the same faulty backward helper as the oracle conceal an error?',
          directExplanation:
            'Perturb only that tap by plus and minus epsilon and divide the loss difference by twice epsilon. Use a separate forward calculation.',
          retestQuestion: 'How would you apply the same check to the last input sample?',
        },
        drills: [
          {
            id: 'ttpd-res-check-d1',
            kind: 'predict',
            question:
              'For input [2,5,7] and output gradient [1,3,4], what gradient belongs to the left tap that reads position i−1?',
            expectedConcepts: ['padding', 'zero', 'sum', 'tap', 'shifted'],
            contradictionProbe: 'Which input is paired with the first output gradient?',
            devilsAdvocateFollowup: 'What error would Python negative indexing introduce at that boundary?',
            directExplanation:
              'The padded input values are 0, 2 and 5, giving 0+6+20=26. Wrapping the first index would add 7.',
            retestQuestion: 'What gradient belongs to the right tap on the same data?',
          },
          {
            id: 'ttpd-res-check-d2',
            kind: 'find_flaw',
            question:
              'Why might a centered finite difference disagree with a correct analytic derivative when a hidden preactivation is exactly zero?',
            expectedConcepts: ['kink', 'relu', 'crossing', 'epsilon', 'derivative'],
            contradictionProbe: 'Do both perturbations use the same active set?',
            devilsAdvocateFollowup: 'Can a smaller epsilon force a unique derivative at the kink?',
            directExplanation:
              'ReLU has a kink at zero. Symmetric perturbations can average two slopes while the implementation chooses zero there. Check smooth points separately.',
            retestQuestion: 'How could you verify the chosen zero convention without a symmetric difference?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttpd-res-final-1',
        kind: 'final_integrative',
        question:
          'The head learns, hidden activations are positive and a numerical dk2 is nonzero while both reported tap gradients vanish, so which trace would isolate the bug?',
        expectedConcepts: ['dy', 'alias', 'clear', 'scratch', 'gradients'],
        contradictionProbe: 'What values should dout contain immediately before and after workspace initialization?',
        devilsAdvocateFollowup: 'Why would tuning the learning rate leave this discrepancy intact?',
        directExplanation:
          'Trace dy into the second backward call and inspect list identity around the clear. Give the incoming and outgoing gradients distinct storage, then recheck both kernels.',
        retestQuestion: 'Which derivative checks that the repair also preserved the skip connection?',
      },
      {
        id: 'ttpd-res-final-2',
        kind: 'final_integrative',
        question:
          'How would you show that a repaired network actually learns a delay beyond what its pointwise linear head can achieve?',
        expectedConcepts: ['shift', 'baseline', 'affine', 'filters', 'loss'],
        contradictionProbe:
          'What is the best prediction a pointwise head can give for identical current samples with different predecessors?',
        devilsAdvocateFollowup: 'Could a random frozen convolution already beat the pointwise baseline?',
        directExplanation:
          'Fit the best affine skip-only predictor on a varied signal. Compare delay error, movement of both filters and a frozen-branch control to isolate learned improvement.',
        retestQuestion: 'How would a constant input weaken this experiment?',
      },
    ],
  },
  'pytorch-debug-causal-mha': {
    problemId: 'pytorch-debug-causal-mha',
    topicTitle: 'Debug: Appending a Token Changes the Past',
    coreMentalModel:
      'Each query owns a probability distribution over its prefix within one head. A longer suffix must leave both that distribution and the token-to-head mapping intact.',
    subskills: [
      {
        id: 'ttpd-mha-mask',
        name: 'Causal support',
        shortGoal: 'Derive which query-key pairs are legal and how to exclude the others.',
        diagnosticProbe: {
          id: 'ttpd-mha-mask-diag',
          kind: 'diagnostic',
          question: 'For a length-five sequence, which key indices may zero-based query 2 attend to?',
          expectedConcepts: ['prefix', 'diagonal', 'zero', 'one', 'two'],
          contradictionProbe: 'Does the query have access to its own token?',
          devilsAdvocateFollowup: 'Would excluding the diagonal leave any key for the first query?',
          directExplanation:
            'Keys 0, 1 and 2 form the legal prefix. Mask columns with index greater than the row index.',
          retestQuestion: 'Which columns are masked in the last row?',
        },
        drills: [
          {
            id: 'ttpd-mha-mask-d1',
            kind: 'predict',
            question:
              'If the first query has one legal score of zero and three future scores overwritten with zero, how much probability reaches future keys?',
            expectedConcepts: ['three', 'quarters', 'exponential', 'uniform', 'leak'],
            contradictionProbe: 'What is the exponential of a zero logit?',
            devilsAdvocateFollowup: 'Could zero dot products guarantee zero attention to future values?',
            directExplanation: 'Each logit contributes mass one. Three of the four equal shares go to future keys.',
            retestQuestion: 'What happens to the legal share when one more zero-masked key arrives?',
          },
          {
            id: 'ttpd-mha-mask-d2',
            kind: 'find_flaw',
            question:
              'Why does setting all future value vectors to zero fail to fix a softmax that includes future keys?',
            expectedConcepts: ['denominator', 'dilution', 'mass', 'normalization', 'values'],
            contradictionProbe: 'How many terms still contribute to the denominator?',
            devilsAdvocateFollowup:
              'Would identical zero future values make the first context invariant to suffix length?',
            directExplanation:
              'The extra terms dilute legal probabilities even when their value contributions vanish. Exclude future logits before normalization.',
            retestQuestion: 'What context results from one legal value 8 and one zero future value with equal logits?',
          },
        ],
      },
      {
        id: 'ttpd-mha-layout',
        name: 'Feature-to-head layout',
        shortGoal: 'Track token and feature coordinates through splitting and concatenation.',
        diagnosticProbe: {
          id: 'ttpd-mha-layout-diag',
          kind: 'diagnostic',
          question: 'With three tokens, width six and two heads, which projected entries supply head 1 at token 0?',
          expectedConcepts: ['features', 'three', 'four', 'five', 'token'],
          contradictionProbe: 'How many adjacent features form one head?',
          devilsAdvocateFollowup: 'Would a longer sequence change those feature indices?',
          directExplanation:
            'Head width is three. Head 1 reads features 3 through 5 from row zero, independent of sequence length.',
          retestQuestion: 'Which features belong to head 2 at width twelve with four heads?',
        },
        drills: [
          {
            id: 'ttpd-mha-layout-d1',
            kind: 'predict',
            question:
              'For token-major chunks [A₀,A₁,B₀,B₁,C₀,C₁], what does taking the first three chunks as head zero misplace?',
            expectedConcepts: ['token', 'head', 'interleaved', 'stride', 'chunk'],
            contradictionProbe: 'Which chunk should follow A₀ in a single head’s time series?',
            devilsAdvocateFollowup: 'Why could a single-head example pass this reshape?',
            directExplanation:
              'The slice gives A₀,A₁,B₀ instead of A₀,B₀,C₀. Adjacent chunks advance the head before the token.',
            retestQuestion: 'How would you extract head one by a strided slice?',
          },
          {
            id: 'ttpd-mha-layout-d2',
            kind: 'apply',
            question: 'If two contexts for a token are [2,5] and [7,11], which vector enters the output projection?',
            expectedConcepts: ['concatenate', 'head', 'order', 'feature', 'projection'],
            contradictionProbe: 'How many entries must the input to a four-by-four projection have?',
            devilsAdvocateFollowup: 'Can an identity output projection conceal swapped heads when the contexts differ?',
            directExplanation:
              'Concatenate in head order to obtain [2,5,7,11]. The projection then mixes those features for the same token.',
            retestQuestion: 'Which permutation matrix would exchange the two head blocks?',
          },
        ],
      },
      {
        id: 'ttpd-mha-softmax',
        name: 'Scaled stable row softmax',
        shortGoal: 'Compute probabilities over legal keys with the correct dimension and axis.',
        diagnosticProbe: {
          id: 'ttpd-mha-softmax-diag',
          kind: 'diagnostic',
          question:
            'For total width 16, four heads and a query-key dot product of 6, what scaled logit should enter softmax?',
          expectedConcepts: ['width', 'four', 'square', 'root', 'three'],
          contradictionProbe: 'How many products contributed to this head’s dot product?',
          devilsAdvocateFollowup: 'Why might scaling by the model width produce distributions that look plausible?',
          directExplanation:
            'The head width is four, so divide 6 by its square root 2 to get 3. Model-width scaling would flatten the distribution.',
          retestQuestion: 'What divisor applies to a head of width 64?',
        },
        drills: [
          {
            id: 'ttpd-mha-softmax-d1',
            kind: 'apply',
            question: 'How would you normalize the row [1000,999,−∞] without overflowing?',
            expectedConcepts: ['maximum', 'subtract', 'exponential', 'stable', 'zero'],
            contradictionProbe: 'What becomes of the masked entry after subtracting a finite maximum?',
            devilsAdvocateFollowup: 'Why does the common shift preserve the ratio of the legal probabilities?',
            directExplanation:
              'Subtract 1000 and exponentiate to get masses 1, exp(−1) and 0. Divide by their sum to normalize.',
            retestQuestion: 'Which maximum should you use if a forbidden raw score exceeds every legal score?',
          },
          {
            id: 'ttpd-mha-softmax-d2',
            kind: 'find_flaw',
            question:
              'Why can normalizing each key column over queries cause an old output to change when a query is appended?',
            expectedConcepts: ['axis', 'queries', 'keys', 'denominator', 'row'],
            contradictionProbe: 'Which denominator gains a term when a later query also attends to key zero?',
            devilsAdvocateFollowup: 'Does a triangular mask alone force each row to sum to one?',
            directExplanation:
              'A column denominator includes later queries and changes with sequence length. Each head and query needs its own denominator over legal keys.',
            retestQuestion: 'What sum should you test for every probability row?',
          },
        ],
      },
      {
        id: 'ttpd-mha-prefix',
        name: 'Prefix invariance tests',
        shortGoal: 'Separate mask, layout and projection errors with controlled examples.',
        diagnosticProbe: {
          id: 'ttpd-mha-prefix-diag',
          kind: 'diagnostic',
          question: 'Why would testing only the last output of each sequence miss a zero-filled future mask?',
          expectedConcepts: ['last', 'future', 'none', 'row', 'earlier'],
          contradictionProbe: 'How many forbidden keys does the final query have?',
          devilsAdvocateFollowup: 'Would a correct last row certify every earlier row?',
          directExplanation:
            'The last query has no future keys to mask. Compare all previous outputs before and after an append to expose leakage.',
          retestQuestion: 'Which query is most diluted by a zero mask with equal legal logits?',
        },
        drills: [
          {
            id: 'ttpd-mha-prefix-d1',
            kind: 'apply',
            question: 'How could you test head layout after confirming the mask is correct for one head?',
            expectedConcepts: ['multiple', 'heads', 'distinct', 'features', 'prefix'],
            contradictionProbe: 'What does head one read from token zero as the sequence grows?',
            devilsAdvocateFollowup: 'Why might identical channels hide a head swap?',
            directExplanation:
              'Give each token and head distinct values, set projections to identity and compare every truncated run. The first context must reproduce its own token.',
            retestQuestion: 'How could an asymmetric output projection test the merge order?',
          },
          {
            id: 'ttpd-mha-prefix-d2',
            kind: 'explain_why',
            question: 'Why can a layer with every output set to zero pass a prefix-invariance check?',
            expectedConcepts: ['constant', 'invariant', 'oracle', 'probabilities', 'correctness'],
            contradictionProbe: 'Which comparison would force the first context to carry input information?',
            devilsAdvocateFollowup: 'Can future probabilities be wrong even if all projected values vanish?',
            directExplanation:
              'Constant outputs are invariant by construction. Check nonzero projected contexts and compare the weights to a separate softmax on each real prefix.',
            retestQuestion: 'What should the first output be with identity projections and a nonzero token?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttpd-mha-final-1',
        kind: 'final_integrative',
        question:
          'Fixing the mask restores single-head invariance but two-head outputs still drift as T grows, so what mapping would you inspect and repair?',
        expectedConcepts: ['token', 'layout', 'chunks', 'head', 'stride'],
        contradictionProbe: 'Which axis changes the starting offset of a flattened h*T slice?',
        devilsAdvocateFollowup: 'Would masking more columns repair a query assembled from the wrong token?',
        directExplanation:
          'Trace each projected feature back to its token. Build each head by slicing features h*d through (h+1)*d within every row and concatenate per token.',
        retestQuestion: 'How would you expose a split error when the number of tokens equals the number of heads?',
      },
      {
        id: 'ttpd-mha-final-2',
        kind: 'final_integrative',
        question:
          'How can you justify prefix invariance from the projection step through the final output and test the claim under extreme scores?',
        expectedConcepts: ['projection', 'prefix', 'mask', 'softmax', 'context'],
        contradictionProbe: 'Which legal score or value could depend on the appended suffix?',
        devilsAdvocateFollowup: 'Could exponentiation overflow undermine an otherwise correct causal formula?',
        directExplanation:
          'Tokenwise projections preserve old rows, fixed slices preserve heads and masked stable softmax uses only unchanged prefixes. Check large logits against truncated runs and verify exact zeros beyond each diagonal.',
        retestQuestion: 'Which modification to the normalization axis would break this argument?',
      },
    ],
  },
  'pytorch-beam-search-decoding': {
    problemId: 'pytorch-beam-search-decoding',
    topicTitle: 'Beam Search Decoding with Length Normalization',
    coreMentalModel:
      'A beam is a bounded set of complete prefixes. Extend raw log sums, compare normalized scores and let finished paths compete without growing again.',
    subskills: [
      {
        id: 'ttpd-beam-path',
        name: 'Conditional path scores',
        shortGoal: 'Compare complete routes and expose a greedy trap.',
        diagnosticProbe: {
          id: 'ttpd-beam-path-diag',
          kind: 'diagnostic',
          question:
            'One route has probabilities 0.6 then 0.51 and another has 0.4 then 0.99, so which route wins after two tokens?',
          expectedConcepts: ['product', 'joint', 'greedy', 'second', 'probability'],
          contradictionProbe: 'Which route would a width-one decoder keep at the first step?',
          devilsAdvocateFollowup:
            'Does the local ordering have to persist after multiplication by different conditionals?',
          directExplanation:
            'The routes have joint probabilities 0.306 and 0.396. Greedy keeps the first opening and loses the better second route.',
          retestQuestion: 'How large must the first continuation probability be to tie the second route?',
        },
        drills: [
          {
            id: 'ttpd-beam-path-d1',
            kind: 'explain_why',
            question:
              'Why can you add conditional log probabilities along a prefix without converting them back to probabilities?',
            expectedConcepts: ['log', 'product', 'sum', 'conditional', 'underflow'],
            contradictionProbe: 'What joint probability corresponds to two successive factors of one half?',
            devilsAdvocateFollowup: 'Would adding the original probabilities preserve the same ranking?',
            directExplanation:
              'The logarithm converts a product into a sum and preserves order. Addition in log space also avoids underflow on long paths.',
            retestQuestion: 'What log increment does a deterministic transition contribute?',
          },
          {
            id: 'ttpd-beam-path-d2',
            kind: 'predict',
            question:
              'A live prefix has raw score −1.2 and its next token has log probability −0.7, so what raw score reaches the child?',
            expectedConcepts: ['add', 'negative', 'sum', 'child', 'raw'],
            contradictionProbe: 'Can a valid conditional probability exceed one?',
            devilsAdvocateFollowup: 'Could a positive length penalty increase the raw log sum?',
            directExplanation:
              'The child has raw score −1.9. Conditional log probabilities are nonpositive, and the penalty changes only the ranking score.',
            retestQuestion: 'What happens to the raw score on a probability-one EOS transition?',
          },
        ],
      },
      {
        id: 'ttpd-beam-length',
        name: 'Length normalization',
        shortGoal: 'Separate accumulated evidence from the Wu ranking score.',
        diagnosticProbe: {
          id: 'ttpd-beam-length-diag',
          kind: 'diagnostic',
          question:
            'For a path containing start, two ordinary tokens and EOS, what length and divisor apply at penalty one?',
          expectedConcepts: ['three', 'eos', 'start', 'eight', 'six'],
          contradictionProbe: 'Which token was supplied before any model decision?',
          devilsAdvocateFollowup: 'Why should a generated stop decision count toward path length?',
          directExplanation: 'Three tokens were generated, including EOS. The divisor is (5+3)/6 or 8/6.',
          retestQuestion: 'What divisor applies if the first generated token is EOS?',
        },
        drills: [
          {
            id: 'ttpd-beam-length-d1',
            kind: 'predict',
            question:
              'At penalty one, which ranks higher between a length-one path at −0.7 and a length-three path at −0.8?',
            expectedConcepts: ['longer', 'divide', 'negative', 'score', 'length'],
            contradictionProbe: 'How does dividing a negative value by 8/6 move it on the number line?',
            devilsAdvocateFollowup: 'Would this ordering survive a zero penalty?',
            directExplanation:
              'The longer score becomes −0.6 while the shorter stays −0.7. The longer path wins here despite a lower raw log probability.',
            retestQuestion: 'What length-three raw score would tie the short path?',
          },
          {
            id: 'ttpd-beam-length-d2',
            kind: 'find_flaw',
            question:
              'Why is it wrong to add a new log probability to the previously normalized score and then divide again?',
            expectedConcepts: ['raw', 'repeated', 'division', 'history', 'penalty'],
            contradictionProbe: 'How many divisors would affect the first token by step three?',
            devilsAdvocateFollowup: 'Could this mistake stay invisible at penalty zero?',
            directExplanation:
              'Repeated division discounts old evidence more than new evidence. Store the raw sum and divide it once at the current length for each comparison.',
            retestQuestion: 'What two values should the decoder report alongside the winning tuple?',
          },
        ],
      },
      {
        id: 'ttpd-beam-frontier',
        name: 'Finished and live paths',
        shortGoal: 'Apply a shared beam budget while keeping EOS paths immutable.',
        diagnosticProbe: {
          id: 'ttpd-beam-frontier-diag',
          kind: 'diagnostic',
          question:
            'With width two, one finished path at −0.5 and live children at −0.4 and −0.6 after normalization, who survives?',
          expectedConcepts: ['finished', 'live', 'global', 'top', 'two'],
          contradictionProbe: 'How many beam slots does the completed path occupy?',
          devilsAdvocateFollowup: 'Why might separate width-two pools explore extra paths?',
          directExplanation:
            'Rank all three candidates together. The live child at −0.4 and finished path at −0.5 consume both slots.',
          retestQuestion: 'What changes if the finished score drops to −0.7?',
        },
        drills: [
          {
            id: 'ttpd-beam-frontier-d1',
            kind: 'apply',
            question: 'What should happen to a completed path while its live sibling generates three more tokens?',
            expectedConcepts: ['carry', 'unchanged', 'eos', 'length', 'score'],
            contradictionProbe: 'How many more callback invocations should the completed tuple receive?',
            devilsAdvocateFollowup: 'Could appending zero-cost EOS tokens change the ranking under a positive penalty?',
            directExplanation:
              'Carry the tuple unchanged once per round while it survives. Repeated EOS would increase length and artificially improve a negative normalized score.',
            retestQuestion: 'How would you instrument the callback to detect an illegal expansion?',
          },
          {
            id: 'ttpd-beam-frontier-d2',
            kind: 'find_flaw',
            question: 'Why is stopping when the first EOS enters the beam unsafe with positive length normalization?',
            expectedConcepts: ['live', 'longer', 'normalized', 'improve', 'finish'],
            contradictionProbe: 'Can a live path keep its raw score while gaining length?',
            devilsAdvocateFollowup: 'Would the highest current normalized score always bound future normalized scores?',
            directExplanation:
              'A live path can extend with probability one and improve its normalized score. Continue until all survivors finish or the token budget runs out.',
            retestQuestion: 'What result should you return if the highest-ranked path is still live at the horizon?',
          },
        ],
      },
      {
        id: 'ttpd-beam-order',
        name: 'Deterministic selection and limits',
        shortGoal: 'Resolve ties globally and respect generation boundaries.',
        diagnosticProbe: {
          id: 'ttpd-beam-order-diag',
          kind: 'diagnostic',
          question: 'At equal scores, which path wins between (0,2,7) and (0,5,1) under ascending tuple order?',
          expectedConcepts: ['lexicographic', 'first', 'difference', 'two', 'tuple'],
          contradictionProbe: 'At which index do the paths first differ?',
          devilsAdvocateFollowup: 'Why would comparing only the final token reverse the result?',
          directExplanation:
            'Tuple order compares the first differing tokens. The 2 precedes 5, so (0,2,7) wins regardless of its larger final token.',
          retestQuestion: 'Which path wins an equal-score tie between (0,3) and (0,3,4)?',
        },
        drills: [
          {
            id: 'ttpd-beam-order-d1',
            kind: 'find_flaw',
            question:
              'Why can sorting only by score produce different beams for two mappings containing identical entries in reverse insertion order?',
            expectedConcepts: ['stable', 'ties', 'insertion', 'secondary', 'tuple'],
            contradictionProbe: 'What breaks an equal-score tie in a stable sort with no secondary key?',
            devilsAdvocateFollowup:
              'Does deterministic dictionary iteration guarantee invariance to construction order?',
            directExplanation:
              'A stable sort retains the order of tied entries. Use the full tuple as a secondary key so the same candidates always produce the same beam.',
            retestQuestion: 'How would you express descending scores with ascending tuples in a single sort key?',
          },
          {
            id: 'ttpd-beam-order-d2',
            kind: 'predict',
            question: 'What should a decoder return at max_steps zero with start token 4 and penalty two?',
            expectedConcepts: ['start', 'zero', 'tuple', 'score', 'callback'],
            contradictionProbe: 'How many generated log probabilities belong to the empty continuation?',
            devilsAdvocateFollowup: 'Would dividing zero by the nonzero length divisor create a penalty?',
            directExplanation:
              'Return the singleton tuple (4,) with raw and normalized scores zero. The callback is never invoked.',
            retestQuestion: 'How many tokens including start can appear at max_steps three?',
          },
        ],
      },
    ],
    finalAssessment: [
      {
        id: 'ttpd-beam-final-1',
        kind: 'final_integrative',
        question:
          'How would you construct a normalized beam update where a live child displaces a short EOS even though its raw score is worse?',
        expectedConcepts: ['pool', 'normalized', 'length', 'prune', 'eos'],
        contradictionProbe: 'Which candidates must share a single comparison before truncation?',
        devilsAdvocateFollowup: 'Why can ranking only at the end fail to recover that child?',
        directExplanation:
          'At penalty one, two length-two children of probability 0.33 each score about −0.95 and beat a length-one EOS of probability 0.34 at about −1.08. Raw pruning at width two would discard a child.',
        retestQuestion: 'How could you use a callback trace to verify the right child survived?',
      },
      {
        id: 'ttpd-beam-final-2',
        kind: 'final_integrative',
        question:
          'How would you test that widening the beam truly escapes a greedy trap while preserving EOS handling and deterministic ties?',
        expectedConcepts: ['greedy', 'width', 'joint', 'callback', 'ties'],
        contradictionProbe: 'Which two joint probabilities must be compared to demonstrate an improvement?',
        devilsAdvocateFollowup: 'Could a wider beam appear better merely because the penalty changed between runs?',
        directExplanation:
          'Keep the penalty fixed and compare joint scores on a two-route trap. Reject callbacks after EOS and reverse tied mapping entries to check tuple ordering independently.',
        retestQuestion: 'What extra check would show that all candidates share one width limit?',
      },
    ],
  },
};
