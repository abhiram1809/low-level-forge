import type { ProblemLearningGuide } from './types.ts';

export const GUIDES_PYTORCH_CORE: Record<string, ProblemLearningGuide> = {
  'pytorch-strides-views': {
    problemId: 'pytorch-strides-views',
    intuition: {
      hookTitle: 'Why Calling x.T on a 10 GB Matrix Moves Zero Bytes in RAM',
      newbieAssumption:
        'You would naturally think: "When I transpose a 2D matrix with `x.T` or slice out overlapping windows, Python creates a brand-new rearranged copy in memory."',
      whatActuallyHappens:
        'RAM is just one flat 1D array of numbers—there is no real 2D grid inside hardware memory. PyTorch does not rearrange bytes automatically because copying a 10 GB matrix just to change how you index it would waste 10 GB of RAM and seconds of bandwidth. Instead, every tensor is a tiny header `(data, offset, shape, strides)` sitting over that flat 1D array, using the lookup formula `flat = offset + i0*stride0 + i1*stride1 + ...`. Because `transpose()`, slicing, and `as_strided()` only rewrite those header numbers, the new view and the original tensor point at the exact same physical bytes—mutating one immediately mutates the other.',
      howTheTrickWorks:
        'Take `data = [10, 20, 30, 40, 50, 60]` with shape `(2, 3)` and contiguous strides `(3, 1)`. Case A (Naive copy): allocate a brand-new 6-element list `[10, 40, 20, 50, 30, 60]`—doubling RAM usage and forcing O(N) memory writes on every transpose. Case B (The Trick — metadata rewrite): leave `data` untouched and flip the header to `shape=(3, 2)`, `strides=(1, 3)`, `offset=0`. Looking up `tt(2, 1)` computes `0 + 2*1 + 1*3 = 5` (`60`), and writing `99` to `tt(0, 1)` writes slot `0 + 0*1 + 1*3 = 3`, which `t(1, 0)` immediately reads back as `99`. Payoff: O(1) time and 0 bytes copied for transpose, slicing, and overlapping windows—at the cost that non-contiguous strides break sequential reads and can trigger hidden `.contiguous()` copies inside later kernels.',
      mentalModelSteps: [
        'Compute row-major contiguous strides from right to left so the last axis steps by 1 element.',
        'Translate any multi-dimensional index to a flat slot with `offset + sum(i * s)`.',
        'Build views like `transpose` and `as_strided` by returning new metadata pointing to the exact same `data` list.',
        'Check contiguity from right to left while skipping size-1 dimensions, since a single element never forces a jump.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: zero-copy transpose & alias',
        kind: 'core',
        input: `data = [10, 20, 30, 40, 50, 60]
t = StridedTensor(data, (2, 3))
tt = t.transpose(0, 1)
val = tt.get(2, 1)
tt.set(99, 0, 1)`,
        output: `compute_contiguous_strides((2, 3)) -> (3, 1)
t.is_contiguous()  -> True
tt.shape           -> (3, 2)
tt.strides         -> (1, 3)
tt.is_contiguous() -> False
val                -> 60
t.get(1, 0)        -> 99
tt.data is t.data  -> True`,
        explanation:
          'Walking shape `(2, 3)` right-to-left gives strides `(3, 1)`: moving down a row jumps 3 slots, moving right jumps 1. Swapping dims 0 and 1 flips shape to `(3, 2)` and strides to `(1, 3)` without touching `data`. Reading `tt.get(2, 1)` visits flat slot `0 + 2*1 + 1*3 = 5` (`60`). Writing `99` at `tt(0, 1)` modifies slot `0 + 0*1 + 1*3 = 3`, which is also `t(1, 0)`.',
      },
      {
        title: 'Example 2 — Edge case: overlapping sliding window & singleton stride',
        kind: 'edge_case',
        input: `seq = StridedTensor([10, 20, 30, 40, 50], (5,))
win = seq.as_strided((3, 3), (1, 1), 0)
s1 = StridedTensor([1, 2, 3, 4], (1, 4), (999, 1))`,
        output: `win rows -> [[10, 20, 30], [20, 30, 40], [30, 40, 50]]
win.is_contiguous() -> False
win.data is seq.data -> True
s1.is_contiguous()   -> True`,
        explanation:
          'With `new_strides=(1, 1)`, both row and column steps advance by just 1 slot, creating three overlapping windows over the same 5-element buffer with zero copies. Meanwhile, `s1` has shape `(1, 4)` and a bizarre stride `999` on its size-1 axis; because index 0 is the only legal coordinate on that axis, `999` is never multiplied by anything non-zero, so PyTorch still considers `s1` contiguous.',
      },
    ],
    thinkAbout:
      'What happens to `is_contiguous()` if a tensor has a zero-length dimension like shape `(2, 0, 4)` — and what dangerous surprise occurs if you write into an overlapping `as_strided` view in parallel?',
  },

  'pytorch-custom-autograd': {
    problemId: 'pytorch-custom-autograd',
    intuition: {
      hookTitle: 'Why Your Fast Custom Kernel Breaks Autograd Unless You Save One Float Per Row',
      newbieAssumption:
        'You would naturally think: "If I write the forward pass of RMSNorm (a fast CUDA/Triton kernel), PyTorch will figure out the gradients automatically—or I can just divide the upstream gradient by the saved scale."',
      whatActuallyHappens:
        'PyTorch autograd only records Python/ATen ops it executed; once you jump into a custom CUDA or Triton kernel, the computation is an opaque black box so PyTorch has zero formula to differentiate. Even worse, you cannot differentiate RMSNorm by treating its row scale `r = 1 / sqrt(mean(x^2) + eps)` as a fixed constant, because `r` itself is a function of every element in `x`. Nudging one element `x[i]` up makes the row norm bigger, shrinks `r`, and pulls *every other element* of the output down slightly. So a custom `autograd.Function` must save `(x, weight, inv_rms)` during `forward` and apply the exact chain rule in `backward`.',
      howTheTrickWorks:
        'Trace `x = [1.0, 7.0]`, `weight = [1.0, 1.0]`, `eps = 0.0`, `grad_output = [1.0, 0.0]`: mean square is `(1 + 49)/2 = 25`, so `r = 1/sqrt(25) = 0.2` and `y = [0.2, 1.4]`. Case A (Naive — treat `r` as constant): `grad_x = r * grad_output * weight = [0.2, 0.0]`, completely missing how changing `x[0]` shifts `r` and changes `y[1]`! Case B (The Trick — radial correction): compute `g_scaled = grad_output * weight = [1.0, 0.0]`, `dot = 1*1 + 0*7 = 1.0`, and `coeff = (r^2 / D) * dot = (0.04 / 2) * 1.0 = 0.02`. Subtracting `coeff * x` gives `grad_x = [0.2*(1 - 0.02*1), 0.2*(0 - 0.02*7)] = [0.196, -0.028]`—notice `x · grad_x = 1*0.196 + 7*(-0.028) = 0`! Payoff: exact gradients matching autograd, saving only 1 extra scalar `r` per row (instead of LayerNorm’s mean + variance), and dropping an entire mean-centering memory pass in modern LLMs.',
      mentalModelSteps: [
        'In `forward`, compute each row’s mean square plus `eps`, take `r = 1 / sqrt(ms + eps)`, and scale `x * r * weight`.',
        'Save `(x, weight, inv_rms)` in `ctx.save_for_backward` — just one extra float per row.',
        'In `backward`, accumulate `grad_weight[j]` across rows using `grad_output * x * r`.',
        'Compute `grad_x` with the direct term minus the radial correction `r^2 / D * dot(g_scaled, x) * x`, and return `None` for non-differentiable `eps`.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: clean exact RMSNorm forward & backward',
        kind: 'core',
        input: `x = [[1.0, 7.0]]
weight = [1.0, 1.0]
eps = 0.0
grad_output = [[1.0, 0.0]]`,
        output: `forward -> [[0.2, 1.4]]   # inv_rms = [0.2]
backward -> (
  grad_x      = [[0.196, -0.028]],
  grad_weight = [0.2, 0.0],
  grad_eps    = None
)`,
        explanation:
          'Mean square is `(1² + 7²) / 2 = 25`, so `r = 1 / sqrt(25) = 0.2`, giving `y = [[0.2, 1.4]]`. For backward, `g_scaled = [1.0, 0.0]` and `dot = 1.0*1.0 + 0.0*7.0 = 1.0`, so `coeff = (0.04 * 1.0) / 2 = 0.02`. That yields `grad_x = [0.2*(1 - 0.02*1), 0.2*(0 - 0.02*7)] = [0.196, -0.028]`. Notice `1.0*0.196 + 7.0*(-0.028) = 0`: when `weight = 1`, the input gradient is strictly perpendicular to `x`.',
      },
      {
        title: 'Example 2 — Edge case: all-zero input stabilized by eps',
        kind: 'edge_case',
        input: `x = [[0.0, 0.0]]
weight = [2.0, 3.0]
eps = 0.25
grad_output = [[1.0, -1.0]]`,
        output: `forward -> [[0.0, 0.0]]   # inv_rms = [2.0]
backward -> (
  grad_x      = [[4.0, -6.0]],
  grad_weight = [0.0, 0.0],
  grad_eps    = None
)`,
        explanation:
          'Without `eps`, `1 / sqrt(0)` crashes with division by zero. Adding `eps = 0.25` gives `r = 1 / sqrt(0.25) = 2.0`. The forward output and `grad_weight` stay `0.0`, but `grad_x` is still non-zero (`r * grad_output * weight = [2*1*2, 2*(-1)*3] = [4.0, -6.0]`) because nudging a zero vector slightly off zero changes the output proportionally to `r * weight`.',
      },
    ],
    thinkAbout:
      'If you multiply the entire input vector `x` by `10` while keeping `weight` and `grad_output` fixed, why does the forward output barely change — and how does `grad_x` change?',
  },

  'pytorch-cpp-cuda-ext': {
    problemId: 'pytorch-cpp-cuda-ext',
    intuition: {
      hookTitle: 'Why Passing a Transposed Tensor to Your CUDA Extension Silently Prints Garbage',
      newbieAssumption:
        'You would naturally think: "Once I wrap a CUDA kernel in C++ for PyTorch, Python automatically makes sure my tensors are on the GPU, laid out tightly in order, and running on the right stream."',
      whatActuallyHappens:
        'In C++/CUDA, `a.data_ptr()` strips away every piece of Python metadata and hands your kernel a dumb raw pointer to flat memory. A CUDA kernel reading `a[idx]` and `b[idx]` blindly assumes both tensors live on CUDA, have the same shape, and store elements contiguously in row-major order—it will never check strides or device for you automatically. Passing a transposed view reads mismatched elements without crashing; passing `n == 0` computes `blocks = (0 + 255) / 256 = 0` and triggers an invalid launch error; and hardcoding stream `0` breaks CUDA Graph capture and races with async PyTorch streams.',
      howTheTrickWorks:
        'Suppose `a` is `torch.randn(2, 3, device="cuda").t()` (shape `(3, 2)`, strides `(1, 3)`) and `b` is a contiguous `(3, 2)` tensor. Case A (Naive — raw kernel launch, no checks): `a[1]` reads original element `(1, 0)` while `b[1]` reads `(0, 1)`, silently multiplying the wrong numbers across the entire matrix with zero error message; on `n = 0`, launching `<<<0, 256>>>` crashes the CUDA runtime. Case B (The Trick — ATen boundary guards + dispatch + current stream): `TORCH_CHECK` rejects non-CUDA, non-contiguous, or mismatched shapes in nanoseconds before launching; `if (n == 0) return out;` exits cleanly; `at::cuda::getCurrentCUDAStream()` stays synced with PyTorch streams and CUDA Graphs; and `AT_DISPATCH_FLOATING_TYPES_AND_HALF` generates exact `fp16`/`fp32`/`fp64` instantiations doing `silu(a)*b` in `fp32` registers (`a=2.0, b=3.0` → `2*0.880797*3 ≈ 5.284782`). Payoff: fuses two PyTorch ops into 1 kernel launch (2 reads + 1 write instead of an extra HBM round-trip for the intermediate tensor) while catching bad inputs loudly.',
      mentalModelSteps: [
        'Guard inputs with `TORCH_CHECK`: confirm both tensors are CUDA, contiguous, and have identical shapes.',
        'Allocate `out = torch::empty_like(a)` and return early if `n == 0` so you never launch a zero-block grid.',
        'Grab PyTorch’s active stream with `at::cuda::getCurrentCUDAStream()` so the launch respects CUDA graphs and async streams.',
        'Use `AT_DISPATCH_FLOATING_TYPES_AND_HALF` to call `silu_mul_kernel` in fp32 math, then expose it via `PYBIND11_MODULE`.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: fused SiLU * gate on CUDA fp32',
        kind: 'core',
        input: `a = torch.tensor([0.0, 2.0, -2.0], device="cuda", dtype=torch.float32)
b = torch.tensor([5.0, 3.0,  1.0], device="cuda", dtype=torch.float32)
out = silu_mul_cuda(a, b)`,
        output: `out ≈ tensor([0.000000, 5.284782, -0.238406], device="cuda:0")`,
        explanation:
          'Each thread computes `x * (1 / (1 + expf(-x))) * y` in registers with a single read of `a`, a single read of `b`, and one write to `out`. At `a=0.0`, `sigmoid(0)=0.5` so `0*0.5*5 = 0.0`. At `a=2.0`, `sigmoid(2)≈0.880797`, giving `2*0.880797*3 ≈ 5.284782`. At `a=-2.0`, `sigmoid(-2)≈0.119203`, giving `-2*0.119203*1 ≈ -0.238406`.',
      },
      {
        title: 'Example 2 — Edge case: empty tensor skips kernel launch',
        kind: 'edge_case',
        input: `a = torch.empty(0, device="cuda", dtype=torch.float16)
b = torch.empty(0, device="cuda", dtype=torch.float16)
out = silu_mul_cuda(a, b)`,
        output: `out = tensor([], device="cuda:0", dtype=torch.float16)  # shape (0,), no kernel launched`,
        explanation:
          'When `n == 0`, `(n + 255) / 256` computes `blocks = 0`. Launching a CUDA kernel with a grid size of `0` is an invalid configuration error. The early `if (n == 0) return out;` guard returns the empty tensor cleanly with zero GPU launch error.',
      },
      {
        title: 'Example 3 — Edge case: non-contiguous view rejected by TORCH_CHECK',
        kind: 'edge_case',
        input: `a = torch.randn(2, 3, device="cuda").t()  # shape (3, 2), strides (1, 3)
b = torch.randn(3, 2, device="cuda")
silu_mul_cuda(a, b)`,
        output: `RuntimeError: "a and b must be contiguous"`,
        explanation:
          'The raw kernel indexes `a[idx]` and `b[idx]` assuming identical flat row-major layouts. Without the `is_contiguous()` guard, it would silently pair mismatched elements from `a` and `b` and return corrupted garbage without crashing.',
      },
    ],
    thinkAbout:
      'What happens if a caller launches `silu_mul_cuda` inside a non-default PyTorch CUDA stream or a CUDA Graph capture, and your kernel used the default stream `0` instead of `at::cuda::getCurrentCUDAStream()`?',
  },

  'pytorch-broadcast-einsum': {
    problemId: 'pytorch-broadcast-einsum',
    intuition: {
      hookTitle: 'Why Broadcasting a 1-Row Vector to 1,000 Rows Uses Zero Extra Bytes',
      newbieAssumption:
        'You would naturally think: "When PyTorch expands a `(1, 4096)` bias to match a `(128, 4096)` batch, it copies that bias row 128 times into a bigger array before doing the math."',
      whatActuallyHappens:
        'Copying data just to repeat the same numbers would blow up RAM and waste memory bandwidth, so PyTorch refuses to copy on broadcast. Because tensor indexing multiplies every coordinate by its axis stride (`flat = offset + r*stride0 + c*stride1`), setting a stride to `0` makes `r * 0 == 0` for *every* row `r`—forcing every virtual row to read the exact same physical slots in RAM. Any missing leading dimension simply gets prepended with stride `0`, and any size-1 axis expanding to `> 1` has its stride overwritten with `0`. Only shape mismatches where aligned sizes differ and neither is `1` raise `ValueError`.',
      howTheTrickWorks:
        'Multiply `v = [2.0, 3.0]` of shape `(1, 2)` (original strides `(2, 1)`) expanded to `(3, 2)` by `B = [[1, 4], [2, 5]]`. Case A (Naive — materialize copies): allocate a new 6-float buffer `[[2, 3], [2, 3], [2, 3]]`—for a `(1, 4096)` bias broadcast to `(128, 4096)`, that balloons from 16 KB to 2 MB (`128×` wasted memory!). Case B (The Trick — zero-stride broadcast): `broadcast_strides((1, 2), (2, 1), (3, 2))` returns `(0, 1)`. Every row `r = 0, 1, 2` computes `0 + r*0 + c*1 = c`, reading `[2.0, 3.0]` from the exact same 2 floats and producing `[8.0, 23.0, 8.0, 23.0, 8.0, 23.0]`. Payoff: 0 extra bytes and O(1) expansion time, and one strided matmul loop seamlessly handles contiguous, transposed, offset-sliced, and stride-0 broadcasted views without copying.',
      mentalModelSteps: [
        'Align shapes from the right in `broadcast_shapes`, treating missing leading dimensions as `1`.',
        'Two aligned axes combine if they are equal or one is `1`; otherwise raise `ValueError`.',
        'In `broadcast_strides`, prepend `0` for new leading dimensions and replace a stride with `0` only when a `1` expands to `> 1`.',
        'In `strided_matmul_2d`, step `a` by `sa1` and `b` by `sb0` along the contraction axis `k` starting from `a_offset + i*sa0` and `b_offset + j*sb1`.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: broadcast shapes & strided transposed/offset matmul',
        kind: 'core',
        input: `broadcast_shapes((2, 1, 4), (3, 1))
strided_matmul_2d(
  a_data=[1, 2, 3, 4, 5, 6], a_shape=(2, 3), a_strides=(1, 2), a_offset=0,
  b_data=[99, 99, 1, 0, 2, 0, 1, 3, 1, 1, 0, 2], b_shape=(3, 2), b_strides=(3, 1), b_offset=2,
)`,
        output: `broadcast_shapes -> (2, 3, 4)
strided_matmul_2d -> [6.0, 8.0, 8.0, 10.0]`,
        explanation:
          'Right-aligning `(2, 1, 4)` with `(1, 3, 1)` resolves each axis to `(max(2,1), max(1,3), max(4,1)) = (2, 3, 4)`. In the matmul, `A` is read transposed as `[[1, 3, 5], [2, 4, 6]]` and `B` skips the first two `99`s (`offset=2`) and jumps 3 slots per row to read `[[1, 0], [0, 1], [1, 1]]`. Contracting `(2, 3) @ (3, 2)` yields `[[6, 8], [8, 10]]` flattened row-major.',
      },
      {
        title: 'Example 2 — Edge case: zero-stride broadcast matmul & incompatible shape',
        kind: 'edge_case',
        input: `v_strides = broadcast_strides((1, 2), (2, 1), (3, 2))
strided_matmul_2d([2.0, 3.0], (3, 2), v_strides, 0, [1.0, 4.0, 2.0, 5.0], (2, 2), (2, 1), 0)
broadcast_shapes((2, 3), (2, 4))`,
        output: `v_strides -> (0, 1)
strided_matmul_2d -> [8.0, 23.0, 8.0, 23.0, 8.0, 23.0]
broadcast_shapes -> ValueError`,
        explanation:
          'Expanding `(1, 2)` to `(3, 2)` turns the row stride into `0` so all three virtual rows read `[2.0, 3.0]` from the exact same two floats. `[2, 3] @ [[1, 4], [2, 5]] = [8, 23]`, repeated three times without copying `[2, 3]`. Meanwhile, `(2, 3)` and `(2, 4)` disagree on the last axis (neither is `1`), so `broadcast_shapes` raises `ValueError`.',
      },
    ],
    thinkAbout:
      'If you call `broadcast_strides((1, 4), (99, 1), (1, 4))`, should the stride on the size-1 dimension stay `99` or become `0` — and why is writing to a stride-0 view dangerous in parallel GPU kernels?',
  },

  'pytorch-kv-cache-ring': {
    problemId: 'pytorch-kv-cache-ring',
    intuition: {
      hookTitle: 'Why Naive KV Caching Wastes 60–80% of GPU Memory — and How a Block Table Fixes It',
      newbieAssumption:
        'You would naturally think: "To store past keys and values for a chat request, just allocate one contiguous array big enough for the request’s max length—and resize it if it grows."',
      whatActuallyHappens:
        'LLM decoding cannot predict how many tokens a user’s response will generate in advance, and reallocating/copying a growing KV tensor on every step would stall GPU memory bandwidth. So naive servers pre-allocate giant contiguous slabs up to `max_seq_len` per request, leaving the unused tail completely idle and unusable by other requests—fragmenting 60–80% of HBM. PagedAttention treats GPU memory like OS virtual memory: carve the pool into tiny fixed-size physical blocks, give each sequence a small integer `block_table` mapping logical blocks to physical IDs, and recycle freed blocks via an O(1) stack. Adding `max_blocks_per_seq` caps memory by evicting the oldest block first before grabbing a new one.',
      howTheTrickWorks:
        'Suppose 2 requests (`"a"` with 3 tokens, `"b"` with 1 token) run on a server with `max_seq_len = 100` and a pool of `4` blocks of `block_size = 2` (8 slots total). Case A (Naive contiguous pre-allocation): reserve 100 slots each = 200 reserved slots to hold just 4 live tokens (**98% wasted!**). Case B (The Trick — paged block table): `"a"` pops block `0` (tokens `0, 1`), `"b"` pops block `1` (token `0`), and `"a"`’s 3rd token pops block `2`. `"a"`’s table is `[0, 2]` (non-contiguous physical blocks!): logical read `t=2` looks up `block_tables["a"][2 // 2] = 2`, slot `2 % 2 = 0` → `("ka2", "va2")`. When `max_blocks_per_seq = 2` and token 4 arrives, block `0` is evicted, cleared, pushed to `free_blocks`, and immediately reused—keeping live tokens `[k2, k3, k4]`. Payoff: internal waste drops from whole unused sequences to at most `block_size - 1` slots per request, with O(1) block recycle and bounded streaming memory.',
      mentalModelSteps: [
        'Track a shared `free_blocks` stack, per-sequence `block_tables[seq_id]`, and live token count `lengths[seq_id]`.',
        'On `append_token`, allocate a new physical block only when `length % block_size == 0`; if capped at `max_blocks_per_seq`, recycle the oldest block first.',
        'Translate any logical position `t` to physical storage with `table[t // block_size]` and slot `t % block_size`.',
        'On `free_seq`, clear every block’s slots and push all block IDs back onto `free_blocks` so zero blocks leak.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: interleaved multi-sequence paging',
        kind: 'core',
        input: `cache = PagedKVCache(num_blocks=4, block_size=2)
cache.allocate_seq("a"); cache.allocate_seq("b")
cache.append_token("a", "ka0", "va0")
cache.append_token("b", "kb0", "vb0")
cache.append_token("a", "ka1", "va1")
cache.append_token("a", "ka2", "va2")`,
        output: `get_block_table("a") -> [0, 2]
get_block_table("b") -> [1]
num_free_blocks()    -> 1   # free stack: [3]
read_logical_kv("a", 2) -> ("ka2", "va2")
read_logical_kv("b", 0) -> ("kb0", "vb0")`,
        explanation:
          '`free_blocks` starts as `[3, 2, 1, 0]` and pops from the end. `"a"` gets block `0` for `ka0, ka1`, `"b"` gets block `1` in between, and when `"a"` overflows slot 1 it claims block `2`. Even though `"a"`’s physical blocks `[0, 2]` are non-contiguous, `read_logical_kv("a", 2)` looks up `table[2 // 2] = 2`, slot `2 % 2 = 0`, and returns `("ka2", "va2")`.',
      },
      {
        title: 'Example 2 — Edge case: sliding-window eviction when cap is reached',
        kind: 'edge_case',
        input: `cache = PagedKVCache(num_blocks=3, block_size=2, max_blocks_per_seq=2)
cache.allocate_seq("win")
for t in range(5):
    cache.append_token("win", f"k{t}", f"v{t}")`,
        output: `get_block_table("win") -> [1, 0]
seq_len("win")         -> 3
num_free_blocks()      -> 1   # free stack: [2]
live tokens            -> [("k2", "v2"), ("k3", "v3"), ("k4", "v4")]`,
        explanation:
          'Tokens 0–1 fill block `0` and tokens 2–3 fill block `1`. When token 4 arrives (`offset == 0`) the sequence is already at `max_blocks_per_seq == 2`, so block `0` (holding `k0, k1`) is popped from the front, cleared, and pushed onto `free_blocks` (leaving `[2, 0]`). Then `free_blocks.pop()` hands block `0` right back as the new tail block for `k4`, shifting the live window to `[k2, k3, k4]`.',
      },
    ],
    thinkAbout:
      'What happens when `num_blocks == 2`, `block_size == 2`, `max_blocks_per_seq == 2`, and a sequence appends its 5th token — why must eviction happen *before* checking if `free_blocks` is empty?',
  },

  'pytorch-activation-checkpoint': {
    problemId: 'pytorch-activation-checkpoint',
    intuition: {
      hookTitle: 'Why Saving Every Layer’s Output OOMs Training — and How √L Bookmarks Cut Memory 5×',
      newbieAssumption:
        'You would naturally think: "Backprop needs every layer’s forward activation in memory until the backward pass reaches it, so if a deep model runs out of VRAM, my only options are shrinking the batch size or buying a bigger GPU."',
      whatActuallyHappens:
        'During forward pass, PyTorch keeps every layer’s intermediate output tensor alive because the backward chain rule needs each layer’s input to compute its gradient. It cannot safely drop them on its own because it does not know whether you would rather spend extra VRAM or extra compute. Gradient checkpointing (`torch.utils.checkpoint`) exploits a simple trade: keep only every `segment_size`-th layer boundary in memory and throw away everything in between. When backward walks into a discarded segment, it reruns forward for just that one short segment, uses the recomputed activations to compute exact gradients, and immediately frees them before moving to the previous segment.',
      howTheTrickWorks:
        'Trace a chain of `L = 16` layers (17 activation vectors including input `x` and output `h16`). Case A (Naive — store everything): keep all `17` vectors live in HBM at once (`O(L)` memory; at `L = 100` layers, `101` vectors live!). Recomputed layers = `0`. Case B (The Trick — `segment_size = √16 = 4`): forward saves only boundaries `{0, 4, 8, 12}` (peak during forward = `5` vectors). In backward, pop boundary `12` (leaving `3` checkpoints), recompute layers `12..15` (`seg_acts` holds `h12..h16`, length `5`), so peak live vectors = `3 + 5 = 8`! Free `seg_acts`, then pop `8` (live = `2 + 5 = 7`), etc. Payoff: peak memory drops from `O(L)` to `O(√L)` (`17 → 8` here; at `L = 100`, `101 → 20`, a **5× memory cut**!) with exact gradients and only `1` extra forward pass (`recomputed_layers = L`).',
      mentalModelSteps: [
        'Handle `segment_size == 1` by keeping all activations with zero recomputation (after rejecting `segment_size <= 0`).',
        'During forward, snapshot `checkpoints[i] = curr` whenever `i % segment_size == 0`, then overwrite `curr` with the next layer output.',
        'During backward, iterate saved boundaries from last to first: pop a boundary, recompute forward through that segment, and update `peak_activations = max(peak, len(checkpoints) + len(seg_acts))`.',
        'Backprop through the recomputed segment, immediately discard `seg_acts`, and continue until all gradients are populated.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: L=4 chain with segment_size=2',
        kind: 'core',
        input: `x = [0.5], target = [0.0]
layers = [([[1.0]], [0.0])] * 4   # 4 tanh layers: h -> tanh(h)
segment_size = 2`,
        output: `loss              ≈ 0.074413
grad_x            ≈ [0.175318]
grad_b            ≈ [[0.175318], [0.222924], [0.274017], [0.328365]]
peak_activations  = 4   # vs 5 without checkpointing
recomputed_layers = 4`,
        explanation:
          'Forward saves only boundaries `{0: [0.5], 2: [0.4318]}` (peak during forward is `2 + 1 = 3`). Backward pops boundary `2`, recomputes layers 2 and 3 (`seg_acts` has 3 entries: `h2, h3, h4`), so live vectors peak at `1 remaining checkpoint + 3 = 4`. After backpropping layers 3 and 2, `seg_acts` is dropped; boundary `0` is popped and layers 0 and 1 recompute (`0 + 3 = 3` live). Every gradient matches `naive_forward_backward` exactly.',
      },
      {
        title: 'Example 2 — Edge case: uneven tail segment (L=5, segment_size=3)',
        kind: 'edge_case',
        input: `x = [0.5], target = [0.0]
layers = [([[1.0]], [0.0])] * 5
segment_size = 3`,
        output: `checkpoints saved -> {0, 3}
peak_activations  = 4   # vs 6 without checkpointing
recomputed_layers = 5`,
        explanation:
          'Because `5` is not divisible by `3`, the forward loop saves boundaries `0` and `3`. Backward sets `seg_end = 5`, pops `3`, and recomputes only 2 layers (`3, 4` -> `seg_acts` length 3, live = `1 + 3 = 4`). Then `seg_end` updates to `3`, pops `0`, and recomputes 3 layers (`0, 1, 2` -> `seg_acts` length 4, live = `0 + 4 = 4`). All 5 layers are recomputed once and gradients match the baseline identically.',
      },
    ],
    thinkAbout:
      'For a 16-layer network, why does `segment_size = 16` (saving only the input) use *more* peak activations (`17`) than `segment_size = 4` (`8`)?',
  },

  'pytorch-conv2d-im2col': {
    problemId: 'pytorch-conv2d-im2col',
    intuition: {
      hookTitle: 'Why Fast GPUs Turn 2D Convolution Into One Giant Matrix Multiply (Even With Duplicates)',
      newbieAssumption:
        'You would naturally think: "To run a 2D convolution fast, you should slide the filter pixel-by-pixel with nested loops—duplicating overlapping pixels into a giant matrix sounds slower and more wasteful!"',
      whatActuallyHappens:
        'GPU hardware (and cuBLAS Tensor Cores) are overwhelmingly optimized for large contiguous dense matrix multiplications (GEMMs), not 6-deep nested loops doing scattered 2D address jumps per pixel. Python/CUDA does not automatically fuse arbitrary strided, padded, and dilated windows into dense matrix-multiply tiles. `im2col` deliberately trades temporary workspace memory for pure compute throughput: it unrolls every `(C_in, kH, kW)` patch into its own column so the entire convolution across all output channels and spatial positions becomes a single `W_flat @ col_matrix` GEMM. Because negative padded indices wrap around in Python (`arr[-1]` reads the right edge!), out-of-bounds taps must be explicitly masked to `0`.',
      howTheTrickWorks:
        'Take a 2-channel `2×3` image `x`, `1×2` filter `weight = [[[[1, 0]], [[0, 2]]]]`, `stride = 1, padding = 0` (`4` valid windows). Case A (Naive — 6 nested loops): for each of `4` output pixels, jump across `2` channels and `2` taps computing tiny scattered dot products—leaving Tensor Cores underutilized and fighting cache misses. Case B (The Trick — `im2col` + 1 GEMM): copy each patch into a column of a `4×4` matrix (`col 0 = [1, 2, 7, 8]`, `col 1 = [2, 3, 8, 9]`, `col 2 = [4, 5, 10, 11]`, `col 3 = [5, 6, 11, 12]`). One matmul of flattened filter `[1, 0, 0, 2]` against all 4 columns yields `[1*1+2*8, 1*2+2*9, 1*4+2*11, 1*5+2*12] = [17, 20, 26, 29]`, reshaped to `(1, 2, 2)`. Payoff: hits peak dense GEMM/Tensor Core speed for arbitrary padding/dilation/stride—at the explicit cost of `kH*kW` workspace duplication (which fused kernels avoid via implicit GEMM).',
      mentalModelSteps: [
        'Compute output height and width using `1 + floor((N + 2*p - 1 - d*(k - 1)) / s)` so the last dilated tap stays legal.',
        'Loop rows in `(channel, kH, kW)` order and columns in `(out_row, out_col)` order.',
        'Map each tap to input index `(i*s + u*d - p, j*s + v*d - p)` and emit `0` if either index falls outside `[0, H)` or `[0, W)` (never let negative indices wrap!).',
        'Flatten each filter in `(C_out, C_in, kH, kW)` order without flipping, multiply by the column matrix, and add `bias[o]` (or `0` if `None`).',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: 2-channel im2col & cross-correlation',
        kind: 'core',
        input: `x = [
  [[1, 2, 3], [4, 5, 6]],     # channel 0
  [[7, 8, 9], [10, 11, 12]],  # channel 1
]
im2col_2d(x, kH=1, kW=2, stride=1, padding=0, dilation=1)
weight = [[[[1, 0]], [[0, 2]]]]  # C_out=1, C_in=2, kH=1, kW=2
conv2d_im2col(x, weight, bias=None)`,
        output: `im2col_2d -> [
  [1, 2, 4, 5],    # ch0, tap (0,0)
  [2, 3, 5, 6],    # ch0, tap (0,1)
  [7, 8, 10, 11],  # ch1, tap (0,0)
  [8, 9, 11, 12],  # ch1, tap (0,1)
]
conv2d_im2col -> [[[17, 20], [26, 29]]]`,
        explanation:
          'There are `2 * 2 = 4` valid `1×2` windows, so the matrix is `(2*1*2) × 4 = 4 × 4`. Each column holds one complete patch (for example, column 0 is `[1, 2, 7, 8]`). Flattening the single filter gives `[1, 0, 0, 2]`, so dot-producting with each column gives `[1*1 + 2*8, 1*2 + 2*9, 1*4 + 2*11, 1*5 + 2*12] = [17, 20, 26, 29]`, reshaped to `(1, 2, 2)`.',
      },
      {
        title: 'Example 2 — Edge case: dilated taps straddling zero-padded borders',
        kind: 'edge_case',
        input: `im2col_2d([[[1, 2, 3]]], kH=1, kW=2, stride=1, padding=1, dilation=2)`,
        output: `[
  [0, 0, 0, 0, 1, 2, 0, 0, 0],  # tap (0, 0) across 3x3 padded output
  [0, 0, 0, 2, 3, 0, 0, 0, 0],  # tap (0, 1) sits 2 columns right
]`,
        explanation:
          'Padding adds 1 zero on all four sides, so a `1×3` image becomes a `3×5` padded grid. That gives `oh = 3` and `ow = 1 + (3 + 2 - 1 - 2*1)//1 = 3` (`3 × 3 = 9` columns). Rows `i=0` and `i=2` sit entirely in the top/bottom zero border. Along the real middle row `i=1`, tap `v=0` reads columns `[-1, 0, 1]` -> `[0, 1, 2]` and tap `v=1` reads `[1, 2, 3]` -> `[2, 3, 0]`. Negative indices like `-1` must be explicitly masked to `0` so Python doesn’t wrap around to the right edge.',
      },
    ],
    thinkAbout:
      'What happens when `stride` is bigger than 1 and leaves a partial strip of pixels at the right or bottom edge that cannot fit a full kernel window?',
  },

  'pytorch-causal-gqa': {
    problemId: 'pytorch-causal-gqa',
    intuition: {
      hookTitle: 'Why Sharing 1 KV Head Across 4 Query Heads Cuts Memory Traffic 4× Without Copying',
      newbieAssumption:
        'You would naturally think: "Every query head in a Transformer needs its own private Key and Value head—or if heads share K/V, they must all produce the same attention output."',
      whatActuallyHappens:
        'During LLM token generation, loading cached Keys and Values from GPU HBM dominates latency—not the dot products themselves. Standard Multi-Head Attention (MHA) stores a separate K and V vector for every query head, multiplying memory traffic by `H_q`. Grouped-Query Attention (GQA) maps each contiguous group of query heads `h` to shared KV head `h // (H_q // H_kv)` without duplicating K or V in memory—each query head still has its own `Q` vector, so each computes a completely different softmax over the shared K/V! You must also slice or mask strictly to `j = 0..i` *before* taking `max(scores)`, otherwise huge future keys contaminate the softmax peak and leak future tokens.',
      howTheTrickWorks:
        'Take `H_q = 4, H_kv = 2` (`group = 2`), so heads `0` and `1` both read KV head `0` (`k[0] = [0, ln 3]`, `v[0] = [0, 8]`) at `t = 1`. Case A (Naive MHA — 1 KV per query head): stores 4 K/V sets (`2×` memory/bandwidth; in LLaMA-3 70B with `64/8`, `8×`!). Or using the wrong map `h % H_kv` silently pairs heads `(0, 2)` and `(1, 3)` instead of `(0, 1)` and `(2, 3)`. Case B (The Trick — `kv = h // group` + causal slice `0..i`): head `0` (`q=[1]`) scores `[0, ln 3]` → weights `[1/4, 3/4]` → `0.25*0 + 0.75*8 = 6.0`; head `1` (`q=[-1]`) reads the *exact same* `k[0], v[0]` and scores `[0, -ln 3]` → weights `[3/4, 1/4]` → `2.0`. Different outputs, zero K/V copies! Payoff: slashes KV-cache HBM storage and read bandwidth by `H_q / H_kv` (e.g., **4×** at `32/8`, **8×** at `64/8`) while keeping independent per-head attention.',
      mentalModelSteps: [
        'Validate `H_q % H_kv == 0` (else raise `ValueError`) and compute `group = H_q // H_kv`.',
        'Map each query head `h` to shared KV head `h // group` without copying keys or values.',
        'For each time step `i`, score only causal keys `j = 0..i` scaled by `1 / sqrt(d_k)` so future tokens never leak in.',
        'Subtract the visible row max before `exp()`, normalize to softmax weights, and take the weighted sum over `values[0..i]`.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: 4 query heads sharing 2 KV heads',
        kind: 'core',
        input: `q = [[[0], [1]], [[0], [-1]], [[0], [-1]], [[0], [1]]]  # H_q=4, T=2, d_k=1
k = [[[0], [math.log(3)]], [[math.log(3)], [0]]]          # H_kv=2, T=2, d_k=1
v = [[[0], [8]], [[10], [30]]]                            # H_kv=2, T=2, d_v=1`,
        output: `head 0 (kv 0) -> [[0.0], [6.0]]
head 1 (kv 0) -> [[0.0], [2.0]]
head 2 (kv 1) -> [[10.0], [25.0]]
head 3 (kv 1) -> [[10.0], [15.0]]`,
        explanation:
          'Group size is `4 // 2 = 2`, so heads `0, 1` share KV head `0` and heads `2, 3` share KV head `1`. At `t=0`, causal masking leaves only key `0`, returning `v[kv][0]`. At `t=1`, head 0 scores `[0, ln 3]`, giving weights `[1/4, 3/4]` and output `0.25*0 + 0.75*8 = 6.0`; head 1 shares the same keys and values but negates the query, flipping weights to `[3/4, 1/4]` for output `2.0`.',
      },
      {
        title: 'Example 2 — Edge case: massive future outlier & uneven head count',
        kind: 'edge_case',
        input: `q = [[[1, 1, 1, 1]] * 3]                                      # H_q=1, d_k=4
k = [[[0,0,0,0], [0,0,2*math.log(2),0], [1e5,1e5,1e5,1e5]]]
v = [[[3, 6], [9, 0], [20, -5]]]
# Also: causal_gqa(q_with_3_heads, k_with_2_heads, v_with_2_heads)`,
        output: `causal_gqa -> [[[3.0, 6.0], [7.0, 2.0], [20.0, -5.0]]]
uneven split -> raises ValueError`,
        explanation:
          'At `t=1`, the future key `1e5` at `j=2` is excluded before taking `max(scores)`, so it cannot pollute the softmax peak or overflow `exp()`. Scaling by `1 / sqrt(4) = 0.5` turns the `t=1` scores into `[0, ln 2]`, giving weights `[1/3, 2/3]` and output `[7.0, 2.0]`. At `t=2`, the giant key dominates and returns `[20.0, -5.0]`. Any `H_q` not divisible by `H_kv` raises `ValueError`.',
      },
    ],
    thinkAbout:
      'If a learner accidentally mapped query head `h` with `h % H_kv` instead of `h // (H_q // H_kv)`, which heads would silently read the wrong KV history when `H_q = 4, H_kv = 2`?',
  },

  'pytorch-topk-moe-router': {
    problemId: 'pytorch-topk-moe-router',
    intuition: {
      hookTitle: 'Why MoE Still Accumulates Softmax Probabilities for Experts It Skips',
      newbieAssumption:
        'You would naturally think: "If a router picks only the top-2 experts for a token and skips the 3rd, I only need to keep those 2 winning probabilities when computing the load-balancing loss."',
      whatActuallyHappens:
        'A hard top-`k` choice is a discrete step function—its derivative is zero almost everywhere, so backprop cannot smoothly push traffic onto a neglected expert just from knowing how often it was picked. That is why the MoE auxiliary loss `E * sum(f_e * P_e)` multiplies two different things: `f_e` (discrete share of actual top-`k` visits, non-differentiable) times `P_e` (mean *full* softmax probability over ALL `E` experts before pruning, smooth and differentiable!). Furthermore, you must sort winners by raw `(-logit, index)` rather than softmax probabilities, because extreme negative logits like `-1000` and `-1001` both underflow to exact `0.0` and lose their order.',
      howTheTrickWorks:
        'Take `T = 2` tokens, `E = 3` experts, `k = 2`. Token 0 has logits `[2 ln 2, ln 2, 0]` → full softmax `[4/7, 2/7, 1/7]`; token 1 has `[0, 2 ln 2, ln 2]` → `[1/7, 4/7, 2/7]`. Case A (Naive — drop losing expert before `P_e`, or call all 3): calling all `3` destroys sparsity (`100%` compute). Renormalizing token 0’s winners `[4/7, 2/7]` to `[2/3, 1/3]` *before* tracking `P_e` zeroes out expert 2’s contribution on token 0, erasing the balancing gradient toward unused experts! Case B (The Trick — full softmax for `P_e`, logit-sorted top-k for dispatch): record `P = ((4+1)/14, (2+4)/14, (1+2)/14) = (5/14, 6/14, 3/14)` first. Dispatch token 0 only to `(0, 1)` (skipping expert 2!) with renormalized mix `(2/3, 1/3)`, and token 1 to `(1, 2)`. With `f = (1/4, 2/4, 1/4)`, `aux_loss = 3 * (5 + 12 + 3)/56 = 15/14 ≈ 1.0714`. (Complete collapse to 1 expert hits `f=P=(0,1,0)` → max `aux_loss = E = 3.0`.) Payoff: runs only `k / E` experts per token while giving smooth gradients that prevent router collapse.',
      mentalModelSteps: [
        'Validate `1 <= k <= E` (else raise `ValueError`).',
        'For each token, compute logits `token @ router_weights` and stable softmax probabilities over ALL `E` experts; accumulate `P_e` before pruning.',
        'Pick `k` experts sorted by `(-logit, index)` so ties break cleanly by smaller index and extreme logits never collide at probability `0`.',
        'Call each winning expert once, mix outputs with probabilities renormalized over the winners, tally `counts[e]`, and return `(outputs, E * sum((counts[e]/(T*k)) * (mass[e]/T)))`.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: sparse top-2 routing with hidden 3rd expert',
        kind: 'core',
        input: `a = math.log(2)
tokens = [[1, 0], [0, 1]]
router_weights = [[2*a, a, 0], [0, 2*a, a]]  # shape (D=2, E=3)
experts = [lambda x, e=i: [3*e, x[0] + e, 1] for i in range(3)]
k = 2`,
        output: `experts called -> token 0: (0, 1), token 1: (1, 2)  # expert 2 skipped on token 0
outputs  -> [[1.0, 4/3, 1.0], [4.0, 4/3, 1.0]]
aux_loss -> 15/14 ≈ 1.071429`,
        explanation:
          'Token 0 produces logits `[2 ln 2, ln 2, 0]` → unnormalized `[4, 2, 1]` → full softmax `[4/7, 2/7, 1/7]`. Top-2 winners are experts `(0, 1)`, renormalized to `(2/3, 1/3)`, mixing `[0, 1, 1]` and `[3, 2, 1]` into `[1.0, 4/3, 1.0]`. Token 1 sends to `(1, 2)` with softmax `[1/7, 4/7, 2/7]`. Across `T*k = 4` assignments, `f = (1/4, 2/4, 1/4)` while full-softmax means are `P = (5/14, 6/14, 3/14)` — the losing expert still contributes! Thus `L = 3 * (5 + 12 + 3) / 56 = 15/14`.',
      },
      {
        title: 'Example 2 — Edge case: extreme-logit collapse & tie-breaking',
        kind: 'edge_case',
        input: `# Case A: collapse to expert 1
moe_route_and_dispatch([[1], [2]], [[-1000, 1000, 0]], [lambda x, i=i: [i+x[0]] for i in range(3)], k=1)
# Case B: all-zero tie
moe_route_and_dispatch([[1]], [[0, 0, 0]], [lambda x, i=i: [i] for i in range(3)], k=2)`,
        output: `Case A -> outputs=[[2.0], [3.0]], aux_loss=3.0   # maximum collapse (= E)
Case B -> outputs=[[0.5]], aux_loss=1.0          # picks experts 0 and 1`,
        explanation:
          'In Case A, every token slams 100% of both its assignment and probability mass onto expert 1 (`f = (0, 1, 0), P = (0, 1, 0)`), driving `aux_loss = 3 * 1 = 3.0` while subtracting the max prevents `exp(1000)` overflow. In Case B, all three logits tie at `0`; breaking ties by smaller index selects experts `0` and `1` with equal weight `0.5`, averaging `[0]` and `[1]` to `[0.5]` with balanced `aux_loss = 1.0`.',
      },
    ],
    thinkAbout:
      'Why does the problem rank winners by raw *logits* instead of rounded softmax *probabilities* when two losing logits are `-1000` and `-1001`?',
  },

  'pytorch-multi-head-latent-attention': {
    problemId: 'pytorch-multi-head-latent-attention',
    intuition: {
      hookTitle: 'Why MLA Never Rebuilds K or V From Its Compressed Cache — Just Moves Two Matrices',
      newbieAssumption:
        'You would naturally think: "If you compress keys and values into a small latent vector `c_kv` to save KV-cache RAM, you still have to decompress `c_kv` back into full per-head `K` and `V` matrices before running attention."',
      whatActuallyHappens:
        'If you decompressed `c_kv` back into full `K = c_kv @ W_UK` and `V = c_kv @ W_UV` for every past token on every decode step, you would burn huge HBM bandwidth reconstructing tensors you tried to shrink. Matrix multiplication is associative: `q @ (c_kv @ W_UK)^T` equals `(q @ W_UK^T) @ c_kv^T`, and `weights @ (c_kv @ W_UV)` equals `(weights @ c_kv) @ W_UV`! PyTorch does not automatically re-associate two projections across an attention softmax, so you must rewrite the forward path manually. Crucially, the attention scale factor must remain `1 / sqrt(d_h)`—NOT `1 / sqrt(d_c)`—because the underlying dot product still comes from `d_h`-wide head projections.',
      howTheTrickWorks:
        'Take `H = 2, d_h = 2, d_c = 3` (`q=[[1,2],[3,-2]]`, latent `c=[[4,3,5]]`, ratio `2*H*d_h/d_c = 8/3`), and also check `d_h = 4, d_c = 1` with score `2*ln(3)` between `1000` and `1001`. Case A (Naive — decompress K & V, or scale by `sqrt(d_c)`): caching full `K` and `V` stores `2*H*d_h` floats per token (up to `32,768` floats/token at `H=128, d_h=128`!). And scaling the `d_h=4, d_c=1` absorbed score by `1/sqrt(1) = 1` instead of `1/sqrt(4) = 0.5` gives odds `1:9` (`1000.9`) instead of the exact `1:3` (`1000.75`)! Case B (The Trick — absorb `W_UK` into `q`, wait on `W_UV`): compute `latent_q = q @ W_UK^T`, score `latent_q @ c_kv^T / sqrt(d_h)` directly on the tiny cache, pool `c_kv` with softmax weights, and apply `W_UV` once at the end—yielding exact `[[[9.0, 8.0]], [[-2.0, 9.0]]]` (`< 1e-9` vs decompressed!). Payoff: shrinks KV-cache memory by `2*H*d_h / d_c` (`2.67×` in Ex 1, `8×` in Ex 2, up to `64×` at DeepSeek scale) with identical math.',
      mentalModelSteps: [
        'Compress tokens once via `mla_compress_kv(x, w_dkv) = x @ w_dkv` to produce the shared `(T, d_c)` latent cache.',
        'In the decompressed baseline, reconstruct per-head `K = c_kv @ W_UK` and `V = c_kv @ W_UV` and run causal attention scaled by `1 / sqrt(d_h)`.',
        'In the absorbed path, fold `W_UK` into each query (`latent_q = q @ W_UK^T`), attend directly over `c_kv` (still dividing scores by `sqrt(d_h)`!), and project the pooled latent through `W_UV`.',
        'Return `(output, 2 * H * d_h / d_c)` from both paths and verify they agree within `< 1e-9`.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: rectangular compression & fractional ratio',
        kind: 'core',
        input: `c = mla_compress_kv([[1, 2, -1, 0], [0, 1, 0, 2]],
                    [[1, 2, 3], [2, 0, 1], [1, -1, 0], [0, 1, 1]])
q = [[[1, 2]], [[3, -2]]]                                 # H=2, T=1, d_h=2
uv = [[[1,0],[0,1],[1,1]], [[0,1],[1,0],[-1,1]]]          # H=2, d_c=3, d_h=2
uk = uv[::-1]
mla_forward_absorbed(q, c[:1], uk, uv)  # vs mla_forward_decompressed`,
        output: `c -> [[4, 3, 5], [2, 2, 3]]
output -> [[[9.0, 8.0]], [[-2.0, 9.0]]]   # identical on both paths
compression_ratio -> 8/3 ≈ 2.666667`,
        explanation:
          'Each token compresses from `D=4` to `d_c=3`: `[1,2,-1,0] @ W_DKV = [4, 3, 5]`. With `T=1`, attention puts weight `1.0` on token 0, so the absorbed path simply projects latent `[4, 3, 5]` through each head’s `W_UV`: head 0 gives `[4+5, 3+5] = [9, 8]`, head 1 gives `[3-5, 4+5] = [-2, 9]`. Ratio is `2 * H * d_h / d_c = 2 * 2 * 2 / 3 = 8/3`.',
      },
      {
        title: 'Example 2 — Edge case: rank-1 cache exposing sqrt(d_h) vs sqrt(d_c)',
        kind: 'edge_case',
        input: `q = [[[2*math.log(3), 0, 0, 0]] * 3]   # H=1, T=3, d_h=4
c_kv = [[1000], [1001], [2000]]         # d_c=1
uk = [[[1, 0, 0, 0]]], uv = [[[1, -1, 2, 0]]]`,
        output: `output -> [[[1000.0, -1000.0, 2000.0, 0.0],
            [1000.75, -1000.75, 2001.5, 0.0],
            [2000.0, -2000.0, 4000.0, 0.0]]]
compression_ratio -> 8.0`,
        explanation:
          'Even though the absorbed dot product contracts over `d_c = 1`, the original decompressed attention had head width `d_h = 4`, so both paths MUST divide scores by `sqrt(4) = 2`. At `t=1`, `2*ln(3) / 2 = ln(3)` gives odds `1:3` between `1000` and `1001`, pooling to `1000.75` and projecting to `[1000.75, -1000.75, 2001.5, 0.0]`. Dividing by `sqrt(d_c) = 1` would wrongly yield `1:9` odds!',
      },
    ],
    thinkAbout:
      'For a very short prompt (`T = 1` vs `T = 4096`), when does absorbing `W_UK` and `W_UV` actually save compute versus paying off only through smaller memory reads?',
  },

  'pytorch-tensor-parallel-mlp': {
    problemId: 'pytorch-tensor-parallel-mlp',
    intuition: {
      hookTitle: 'Why Tensor-Parallel MLPs Need Only 1 All-Reduce — and Why Adding Bias Early Doubles It',
      newbieAssumption:
        'You would naturally think: "To split a 2-layer MLP across GPUs, each GPU has to sync its hidden activations after layer 1, sync again after layer 2, and just add the shared bias `b2` inside each GPU’s local MLP."',
      whatActuallyHappens:
        'Layer 1’s output is typically `4×` wider than the model dimension `D`, so syncing across GPUs after `W1` wastes `4×` more network bandwidth. Because GELU acts element-by-element on each column independently, splitting `W1` by **columns** keeps the entire `4×` hidden layer 100% local on each GPU with zero communication! Matching that with `W2` split by **rows** makes each GPU compute a partial sum of the exact same output matrix—so a single `ring_all_reduce` sums them all at once. However, if each GPU adds the shared output bias `b2` *before* reducing, the reduction adds `b2` once per GPU (`P * b2`!). And inside `ring_all_reduce`, updating a rank in place before snapshotting outgoing sends corrupts the next neighbor’s input.',
      howTheTrickWorks:
        'Take `P = 2` ranks, `x = [[1], [-1]]`, `a = GELU(1) ≈ 0.8413`, `b = GELU(-1) ≈ -0.1587`, shared `b2 = [7, -2]`. Case A (Naive — add `b2` before reducing, or gather hidden layer): gathering after `W1` costs an extra `4×`-wider collective. Adding `b2 = [7, -2]` inside both ranks before `ring_all_reduce` yields `b2 + b2 = [14, -4]` instead of `[7, -2]` (at `P = 8` GPUs, `8×` too big!). Case B (The Trick — column `W1` + row `W2` + 1 ring all-reduce + `b2` once): rank 0 outputs partial `[2a, a, 2b, b]`, rank 1 outputs `[b, -3b, a, -3a]`. One `ring_all_reduce` (`P - 1` reduce-scatter rounds + `P - 1` all-gather rounds, covering uneven chunks like `n=7, P=3` → `[2, 2, 3]`) sums them to `[2a+b, a-3b, 2b+a, b-3a]`. Add `b2 = [7, -2]` once afterward → `[[8.524034, -0.682689], [7.524034, -4.682689]]`. Payoff: cuts collective communications per MLP block in half (2 → 1) and keeps the giant `4×` hidden tensor completely sharded.',
      mentalModelSteps: [
        'In `ring_all_reduce`, slice every rank’s list into `P` contiguous chunks using `j*n//P : (j+1)*n//P` so uneven lengths and empty chunks work automatically.',
        'Run `P - 1` synchronous reduce-scatter rounds (snapshot outgoing `sends` first!) where rank `r` adds chunk `(r-1-step) % P` from rank `r-1`.',
        'Run `P - 1` all-gather rounds forwarding each completed chunk around the ring without adding, returning `P` independent copies.',
        'In `tp_mlp_forward`, compute local `GELU(x @ W1_r + b1_r) @ W2_r`, call `ring_all_reduce` once, and add shared `b2` once afterward.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: uneven 7-element ring all-reduce on 3 ranks',
        kind: 'core',
        input: `shards = [
  [1, 2, 3, 4, 5, 6, 7],
  [10, 0, 10, 0, 10, 0, 10],
  [-1, -2, -3, -4, -5, -6, -7],
]`,
        output: `chunk boundaries (n=7, P=3) -> [0:2], [2:4], [4:7]  # sizes [2, 2, 3]
result -> [
  [10, 0, 10, 0, 10, 0, 10],
  [10, 0, 10, 0, 10, 0, 10],
  [10, 0, 10, 0, 10, 0, 10],
]  # 3 independent copies, inputs untouched`,
        explanation:
          'Even though `7` does not divide `3`, `j*7//3` splits each vector into three covering chunks of lengths `2, 2, 3`. After `P - 1 = 2` reduce-scatter rounds, rank `r` owns the finished sum of chunk `(r+1) % 3`. Two all-gather rounds copy those finished chunks around the ring so every rank returns a fresh list `[10, 0, 10, 0, 10, 0, 10]` without aliasing or mutating `shards`.',
      },
      {
        title: 'Example 2 — Edge case: single reduction & non-replicated b2 in TP MLP',
        kind: 'edge_case',
        input: `x = [[1], [-1]]                         # T=2, D=1
w1_col_shards = [[[1]], [[-1]]]         # 2 ranks, F_r=1 each
b1_shards     = [[0], [0]]
w2_row_shards = [[[2, 1]], [[1, -3]]]   # O=2
b2            = [7, -2]`,
        output: `a = GELU(1) ≈ 0.841345, b = GELU(-1) ≈ -0.158655
partials sent to ring_all_reduce (1 call):
  rank 0 -> [1.682689, 0.841345, -0.317311, -0.158655]
  rank 1 -> [-0.158655, 0.475966, 0.841345, -2.524034]
returned output -> [[8.524034, -0.682689], [7.524034, -4.682689]]`,
        explanation:
          'Rank 0 computes `hidden = [a, b]` and emits `[2a, a, 2b, b]`; rank 1 flips the input sign so `hidden = [b, a]` and emits `[b, -3b, a, -3a]`. `ring_all_reduce` sums those two flat vectors in a single collective call, yielding `[2a+b, a-3b, 2b+a, b-3a]`. Only then is shared `b2 = [7, -2]` added once per token—adding `b2` inside each rank before reducing would wrongly double it to `[14, -4]`.',
      },
    ],
    thinkAbout:
      'What happens inside `ring_all_reduce` when there are more ranks than elements (`P = 5, n = 2`) — which chunks are empty, and why must you snapshot outgoing `sends` before updating any rank?',
  },

  'pytorch-debug-grad-accum': {
    problemId: 'pytorch-debug-grad-accum',
    intuition: {
      hookTitle: 'Why Splitting a Batch of 5 Into [2, 2, 1] Gives the Last Sample 5× Too Much Weight',
      newbieAssumption:
        'You would naturally think: "If I split a batch into smaller micro-batches to save GPU memory, averaging each micro-batch’s gradient and adding them up—and stepping as I go—gives the exact same update as one big batch."',
      whatActuallyHappens:
        'PyTorch’s default loss (`reduction="mean"`) divides each micro-batch’s loss by *that micro-batch’s own length*, not the full batch length. It cannot know you plan to accumulate multiple slices, so adding unweighted micro-batch means silently treats a tiny trailing slice of 1 row as equally important to a full slice of 2 (or 64!) rows. On top of that, calling `optimizer.step()` inside the micro-batch loop moves `w` and `b` before later slices run—so slice 2 evaluates gradients at a completely different point on the loss surface than slice 0, breaking equivalence to full-batch SGD even when every slice has the exact same size.',
      howTheTrickWorks:
        'Take `w = [0.0], b = 0.0, lr = 0.1`, `xs = [[1],[1],[1],[1],[2]]`, `ys = [1,1,1,1,20]`, `micro_batch_size = 2` (slice sizes `[2, 2, 1]`). At `(0, 0)`, slices 0 and 1 have mean grad `([-1.0], -1.0)`, while the lone outlier row in slice 2 has mean grad `([-40.0], -20.0)`. Case A (Naive/Buggy — unweighted sum + mid-loop step): slice 2 gets multiplier `1.0` instead of `1/5` (**5× its true weight**—equal to a full 2-row slice!), and shifting `(w, b)` mid-loop corrupts later slices, blasting the step to `([4.292], 2.376)`! (Even on equal slices `[2, 2]`, it drifts from `([1.5], 0.5)` to `([2.77], 1.095)`.) Case B (The Trick — freeze params + weight by `len(micro)/len(xs)`): keep `(w, b) = (0, 0)` untouched inside the loop, compute `(2/5)*(-1) + (2/5)*(-1) + (1/5)*(-40) = -8.8` for `dw` and `-4.8` for `db`, then apply one SGD step after the loop → `([0.88], 0.48)`. Payoff: bit-exact full-batch SGD gradients while holding only 1 micro-batch in GPU memory.',
      mentalModelSteps: [
        'Keep `w` and `b` untouched inside the micro-batch loop so every chunk sees identical parameters.',
        'Weight each slice’s mean gradient `(dw, db)` by its true fraction of the batch: `share = len(micro) / len(xs)`.',
        'Accumulate the weighted gradients into `(grad_w, grad_b)` across all slices.',
        'Return the single updated `(w - lr*grad_w, b - lr*grad_b)` after the loop completes.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: two equal halves still drift in buggy code',
        kind: 'core',
        input: `weights = [0.0], bias = 0.0, lr = 0.1
xs = [[1.0], [2.0], [3.0], [4.0]]
ys = [2.0, 4.0, 6.0, 8.0]
micro_batch_size = 2`,
        output: `BUGGY output -> ([2.77], 1.095)
FIXED output -> ([1.5], 0.5)   # exact full-batch SGD step`,
        explanation:
          'At `(w=0, b=0)`, slice 0 has mean grad `([-5.0], -3.0)` and slice 1 has mean grad `([-25.0], -7.0)`. Weighted by `2/4 = 0.5` each, the true full-batch gradient is `([-15.0], -5.0)`, giving `w = 1.5, b = 0.5`. The buggy code both skips the `0.5` weight *and* steps `w, b` to `(0.5, 0.3)` mid-loop, so slice 1 evaluates stale moved params (`[-17.7], -4.95`) and gets added directly onto `grad_w`—overshooting wildly to `([2.77], 1.095)`.',
      },
      {
        title: 'Example 2 — Edge case: single-row outlier in the trailing micro-batch',
        kind: 'edge_case',
        input: `weights = [0.0], bias = 0.0, lr = 0.1
xs = [[1.0], [1.0], [1.0], [1.0], [2.0]]
ys = [1.0, 1.0, 1.0, 1.0, 20.0]
micro_batch_size = 2   # slice sizes: 2, 2, 1`,
        output: `BUGGY output -> ([4.292], 2.376)   # unweighted sum alone would give ([4.2], 2.2)
FIXED output -> ([0.88], 0.48)`,
        explanation:
          'At `(0, 0)`, slices 0 and 1 each have mean grad `([-1.0], -1.0)`, while the lone 5th row has mean grad `([-40.0], -20.0)`. Full-batch SGD weights the tail by `1/5`, yielding `(-8.8, -4.8)` and stepping to `([0.88], 0.48)`. Because the buggy code omits `share = len(micro) / len(xs)`, the single outlier gets 5× too much influence and blasts `w` past `4.2`!',
      },
    ],
    thinkAbout:
      'Why does updating `w` and `b` inside the micro-batch loop break equivalence to full-batch SGD *even when* every micro-batch has the exact same number of rows?',
  },

  'pytorch-debug-val-mode': {
    problemId: 'pytorch-debug-val-mode',
    intuition: {
      hookTitle: 'Why Running Validation Can Quietly Corrupt Your Next Training Epoch',
      newbieAssumption:
        'You would naturally think: "Calling my model’s loss function on held-out validation data just reads the current weights and returns a score—without changing the model or its pending gradients."',
      whatActuallyHappens:
        'In PyTorch, BatchNorm layers mutate `running_mean` and `running_var` exponential moving averages on *every single forward call* while `self.training` is `True`, and autograd builds gradients into `.grad` whenever `backward` is enabled. PyTorch does not automatically guess that a forward call is "just validation" instead of training. So evaluating in train mode normalizes using the validation batch’s own mean/variance (producing a fake loss), silently leaks validation statistics into future training epochs, and dumps stray gradients onto `.grad`. Worse, flipping `self.training = False` without `try/finally` leaves the model permanently stuck in eval mode if a batch throws an exception.',
      howTheTrickWorks:
        'Take `BatchNorm1DLinearModel()` with `training=True`, `running_mean=2.0`, `running_var=4.0`, `grad_w=grad_b=0.0`, evaluated on validation batch `[10.0, 14.0, -3.0]` (mean `7.0`, var `52.67`), targets `[1.0, 0.0, -1.0]`. Case A (Naive/Buggy — `training=True, backward=True`): BatchNorm normalizes with the validation batch’s own stats (fake-good loss `0.1956`), overwrites `running_mean` to `0.9*2 + 0.1*7 = 2.5` and `running_var` to `8.8667`, and pollutes `grad_w ≈ 0.2029, grad_b = -0.2`! On a `TypeError` without `try/finally`, `training` stays stuck at `False`. Case B (The Trick — snapshot + `eval` + `no_grad` + `try/finally`): save `previous = self.training`, set `self.training = False`, call `_loss(xs, ys, backward=False)` inside `try`, and restore `self.training = previous` inside `finally`. Result: honest frozen-stats loss `4.4333`, untouched `running_mean=2.0, running_var=4.0`, zero stray grads, and clean mode restoration even on crash. Payoff: eliminates silent val-to-train leakage and fake metric swings.',
      mentalModelSteps: [
        'Snapshot the caller’s current `previous = self.training` flag before touching anything.',
        'Switch `self.training = False` so `_loss` reads the frozen running mean and variance without updating them.',
        'Call `self._loss(xs, ys, backward=False)` inside a `try` block so pending `grad_w` and `grad_b` stay untouched.',
        'Always restore `self.training = previous` inside `finally` so even an exception leaves the model state clean.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: shifted validation batch corrupts running stats',
        kind: 'core',
        input: `m = BatchNorm1DLinearModel()   # training=True, w=0.8, b=-0.2, grad_w=0.0, grad_b=0.0
m.running_mean, m.running_var = 2.0, 4.0
loss = m.evaluate([10.0, 14.0, -3.0], [1.0, 0.0, -1.0])`,
        output: `BUGGY -> loss ≈ 0.195645
         running_mean = 2.5, running_var ≈ 8.866667
         grad_w ≈ 0.20289, grad_b = -0.2   (CORRUPTED!)
FIXED -> loss ≈ 4.433320
         running_mean = 2.0, running_var = 4.0
         grad_w = 0.0, grad_b = 0.0, training = True`,
        explanation:
          'The buggy `evaluate()` calls `self._loss(xs, ys)` with `training=True` and `backward=True`. It normalizes using the validation batch’s own mean `7.0` and variance `52.67` (giving a fake-good loss of `0.196`), nudges `running_mean` to `0.9*2 + 0.1*7 = 2.5` and `running_var` to `8.867`, and adds stray gradients `grad_w ≈ 0.203, grad_b = -0.2`. Switching to `training=False` and `backward=False` evaluates honestly against the frozen stats (`loss ≈ 4.433`) with zero side effects.',
      },
      {
        title: 'Example 2 — Edge case: exception during forward pass must restore mode',
        kind: 'edge_case',
        input: `m = BatchNorm1DLinearModel()
m.training = True
m.grad_w, m.grad_b = 0.125, -0.75
m.evaluate([1.0], [None])   # raises TypeError`,
        output: `BUGGY (no try/finally if mode flipped) -> raises TypeError, leaves m.training = False!
FIXED (try/finally)                     -> raises TypeError, m.training stays True,
                                           m.grad_w == 0.125, m.grad_b == -0.75`,
        explanation:
          'If you flip `self.training = False` and restore it only on the happy return path, a `TypeError` (or any exception during evaluation) leaves the model silently stuck in eval mode for the rest of training. Wrapping the call in `try ... finally: self.training = previous` guarantees rollback even on failure.',
      },
    ],
    thinkAbout:
      'What happens if a caller invokes `m.evaluate(...)` when `m.training` was *already* `False` — why would hardcoding `self.training = True` in `finally` introduce a subtle bug?',
  },

  'pytorch-debug-residual-grad': {
    problemId: 'pytorch-debug-residual-grad',
    intuition: {
      hookTitle: 'Why Reusing One Scratch Buffer Silently Kills Both Conv Filters in a Residual Block',
      newbieAssumption:
        'You would naturally think: "To save memory during backprop, I can pass the same `scratch` list into `_conv_backward` as both the input upstream gradient and the output buffer—it’ll read each number before overwriting it."',
      whatActuallyHappens:
        'Inside `_conv_backward(x, k, dout, dx)`, the very first line executes `dx[:] = [0.0] * len(x)` to zero-initialize the output accumulator before adding gradient contributions from every filter tap. Python does not copy lists passed into a function—both parameters `dout` and `dx` become aliases pointing to the *exact same* list object in memory. Clearing `dx[:]` therefore wipes `dout` to all zeros before the loop reads a single element! Worse, in a residual block `y = x + F(x)`, the identity skip connection keeps delivering healthy gradients to the head (`da, db`) and `dx`, masking the fact that the entire conv branch (`dk1, dk2`) just died silently with zero error.',
      howTheTrickWorks:
        'Take `x = [1.0, 2.0]`, `target = [2.0, 2.0]`, `k1 = k2 = [0.0, 1.0, 0.0]`, `a = 1.0, b = 0.0`. Forward yields `hidden = [1.0, 2.0]`, `y = [2.0, 4.0]`, and upstream gradient `dy = [0.0, 1.0]`. Case A (Naive/Buggy — `_conv_backward(hidden, k2, scratch, scratch)`): line 1 runs `scratch[:] = [0.0, 0.0]`, erasing `[0.0, 1.0]` before reading it! Both `dk2` and `dk1` collapse to `[0.0, 0.0, 0.0]`, and `dx` loses the conv branch (`[0.0, 1.0]` instead of `[0.0, 2.0]`)—while `da = 4.0, db = 1.0` still look completely normal. Case B (The Trick — separate read and write buffers): call `_conv_backward(hidden, k2, dy, scratch)` so `dy = [0.0, 1.0]` stays read-only while `scratch` is cleared and filled. Both filters recover exact `dk1 = dk2 = [1.0, 2.0, 0.0]`, and `dx = skip dy [0.0, 1.0] + branch [0.0, 1.0] = [0.0, 2.0]`. Payoff: restores 100% of dead conv-branch gradients while leaving the residual skip intact.',
      mentalModelSteps: [
        'Inspect `_conv_backward`: it overwrites `dx[:]` with zeros at the very start before looping over `dout`.',
        'Spot the alias in `residual_loss_grads`: calling `_conv_backward(hidden, k2, scratch, scratch)` wipes `scratch` before reading it.',
        'Pass `dy` (read-only) as `dout` and `scratch` as the separate output buffer: `_conv_backward(hidden, k2, dy, scratch)`.',
        'Leave `dy` untouched so it adds straight into `dx` at the end for the residual skip connection.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: aliasing zeroes both conv filters while head learns',
        kind: 'core',
        input: `x = [1.0, 2.0], target = [2.0, 2.0]
k1 = [0.0, 1.0, 0.0], k2 = [0.0, 1.0, 0.0]
a = 1.0, b = 0.0`,
        output: `BUGGY -> loss=1.0, dk1=[0.0, 0.0, 0.0], dk2=[0.0, 0.0, 0.0],
         da=4.0, db=1.0, dx=[0.0, 1.0]
FIXED -> loss=1.0, dk1=[1.0, 2.0, 0.0], dk2=[1.0, 2.0, 0.0],
         da=4.0, db=1.0, dx=[0.0, 2.0]`,
        explanation:
          'Forward gives `hidden = [1.0, 2.0]`, `y = x + hidden = [2.0, 4.0]`, `err = [0.0, 2.0]`, and `dy = [0.0, 1.0]`. In the buggy code, passing `scratch` as both `dout` and `dx` wipes `scratch` to `[0.0, 0.0]` on line 1 of `_conv_backward`, silently collapsing `dk2`, `dk1`, and the branch contribution to `dx` to zero—while `da=4.0, db=1.0`, and the skip `dy=[0.0, 1.0]` still look totally healthy! Passing `dy` instead of `scratch` recovers the exact gradients `dk1 = dk2 = [1.0, 2.0, 0.0]` and `dx = [0.0, 2.0]`.',
      },
      {
        title: 'Example 2 — Edge case: genuinely dead ReLU leaves skip gradient intact',
        kind: 'edge_case',
        input: `x = [1.0, 2.0], target = [0.0, 0.0]
k1 = [0.0, -1.0, 0.0], k2 = [0.0, 1.0, 0.0]   # conv1 outputs [-1, -2] -> ReLU = [0, 0]
a = 1.0, b = 0.0`,
        output: `FIXED -> loss=1.25, dk1=[0.0, 0.0, 0.0], dk2=[0.0, 0.0, 0.0],
         da=2.5, db=1.5, dx=[0.5, 1.0]`,
        explanation:
          'When every pre-activation of `k1` is negative, `hidden` is legitimately `[0.0, 0.0]`. Both `dk2` (which multiplies by `hidden`) and `dk1` (gated by the zero ReLU derivative) are truthfully zero even in the fixed code—yet `dx = dy = [0.5, 1.0]` still flows cleanly backwards through the identity skip.',
      },
    ],
    thinkAbout:
      'What happens if you fix the `scratch` alias incorrectly by passing `dy` for both arguments (`_conv_backward(hidden, k2, dy, dy)`)?',
  },

  'pytorch-debug-causal-mha': {
    problemId: 'pytorch-debug-causal-mha',
    intuition: {
      hookTitle: 'Why Masking Future Tokens With 0.0 Leaks 50% — and Flat Head Splits Scramble History',
      newbieAssumption:
        'You would naturally think: "To hide future tokens in causal attention, set their attention score to `0.0`—and splitting heads by slicing a flattened chunk of length `T` per head puts the same data in each head."',
      whatActuallyHappens:
        'Softmax passes every score through `exp(s)`, and `exp(0.0) == 1.0`—not `0.0`! Because `0.0` looks just like an ordinary valid logit, masking future positions with `0.0` leaves huge probability mass on tokens the model is forbidden to see; only `-math.inf` maps to `exp(-inf) == 0.0`. Separately, a Transformer head must own a fixed slice of each token’s *feature* vector (`row[h*d : (h+1)*d]`), regardless of sequence length `T`. Cutting a flattened list by `h*T` makes the boundary shift every time a new token is appended—so appending token 3 silently rewrites what head 0 and head 1 read for tokens 0 and 1, destroying prefix invariance during decoding.',
      howTheTrickWorks:
        'Two exact checks catch both bugs. Bug 1 (Mask): `x = [[0.0, 0.0], [0.0, 9.0]]`, identity weights, `num_heads = 1`. Token 0 self-score is `0.0`. Case A (mask `j=1` with `0.0`): softmax sees `[0.0, 0.0]` → `[0.5, 0.5]`, leaking `0.5 * 9.0 = 4.5` from the future into `output[0] = [0.0, 4.5]`! Case B (mask `j=1` with `-math.inf`): `exp(-inf) = 0.0` → exact `[1.0, 0.0]` and `output[0] = [0.0, 0.0]`. Bug 2 (Head split): `D = 2, num_heads = 2`, `x_short = [[1,2],[3,4]]` (`T=2`) vs `x_long = [[1,2],[3,4],[5,6]]` (`T=3`). Case A (flat chunk cut at `h*T`): `H0 = [[1],[2]]` at `T=2` becomes `H0 = [[1],[2],[3]]` at `T=3`—history scrambled! Case B (per-token feature slice `row[h*d:(h+1)*d]`): `H0 = [[1],[3]]` and `H1 = [[2],[4]]` stay identical as `T` grows. Payoff: exact `0.0` future leakage and bit-identical prefix outputs across KV-cached decoding and full prefill.',
      mentalModelSteps: [
        'In `split(rows)`, iterate heads outside and tokens inside: `[[row[h*d:(h+1)*d] for row in rows] for h in range(num_heads)]`.',
        'Notice that slicing per token keeps head `h` independent of sequence length `T` when new tokens are appended.',
        'For every future key `j > i`, assign `scores[j] = -math.inf` (NOT `0.0`) before taking the row maximum.',
        'Exponentiate `scores[j] - peak` so future entries produce exact `0.0` probability mass.',
      ],
    },
    examples: [
      {
        title: 'Example 1 — Core happy path: masking future logits with 0.0 leaks mass',
        kind: 'core',
        input: `x = [[0.0, 0.0], [0.0, 9.0]]
wq = wk = wv = wo = [[1, 0], [0, 1]]
num_heads = 1`,
        output: `BUGGY -> probs[0][0] = [0.5, 0.5], output[0] = [0.0, 4.5]
FIXED -> probs[0][0] = [1.0, 0.0], output[0] = [0.0, 0.0]`,
        explanation:
          'For token 0, the self-score is `0.0`. The buggy mask sets future key `j=1` to `0.0` too, so softmax computes `exp(0) / (exp(0) + exp(0)) = [0.5, 0.5]`, dragging `4.5` from future token `[0, 9]` back into token 0! Masking `j=1` with `-math.inf` turns `exp(-inf)` into exact `0.0`, producing `[1.0, 0.0]` and preserving `[0.0, 0.0]`.',
      },
      {
        title: 'Example 2 — Edge case: flat head split scrambles earlier heads on append',
        kind: 'edge_case',
        input: `x_short = [[1.0, 2.0], [3.0, 4.0]]                  # T=2, D=2, num_heads=2
x_long  = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]      # T=3, D=2, num_heads=2
wq = wk = wv = wo = [[1, 0], [0, 1]]`,
        output: `BUGGY split(T=2) -> H0=[[1],[2]],      H1=[[3],[4]]
BUGGY split(T=3) -> H0=[[1],[2],[3]],  H1=[[4],[5],[6]]   # T changed the cut!
FIXED split(T=2) -> H0=[[1],[3]],      H1=[[2],[4]]
FIXED split(T=3) -> H0=[[1],[3],[5]],  H1=[[2],[4],[6]]
FIXED output[:2] -> [[1.0, 2.0], [2.995055, 3.999329]]    # identical for T=2 and T=3`,
        explanation:
          'With `D=2` and `num_heads=2`, each token’s `[f0, f1]` belongs to head 0 (`f0`) and head 1 (`f1`). The buggy code flattens all chunks across tokens first and cuts at `h*T`. At `T=2`, head 0 receives `[1], [2]` (both features of token 0!); appending token 3 shifts the cut so head 0 swallows `[3]` and head 1 shifts from `[[3],[4]]` to `[[4],[5],[6]]`—so earlier tokens change completely. Slicing `row[h*d:(h+1)*d]` keeps every head’s prefix identical.',
      },
    ],
    thinkAbout:
      'If you fix the `-math.inf` mask and forget the `split()` layout bug, why does appending a single new token *still* change token 0’s output whenever `num_heads >= 2`?',
  },
};
