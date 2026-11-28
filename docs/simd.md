# SIMD in Mojo

This note summarizes the SIMD guidance that is most useful for Strut from:

- `docs/agent-reference/modular/Mojo/docs/site/manual/pointers/using-pointers.mdx`
- `docs/agent-reference/modular/Mojo/stdlib/std/simd.mojo`
- `docs/agent-reference/modular/max/docs/site/layout/tensors.mdx`
- `docs/agent-reference/modular/max/tests/tests/torch/custom_ops/custom_ops.mojo`

The short version: keep SIMD width compile-time, derive it from the target unless you have a measured reason not to, prefer contiguous aligned loads and stores, and use `std.algorithm.vectorize()` for CPU buffers or `LayoutTensor.vectorize()` for MAX tensors instead of hand-unrolling tensor code.

## Strut review rules

- Keep contiguous SIMD helpers and indexed gather/scatter helpers separate so irregular access is visible in review.
- Do not add new generic `SIMD[..., 4]` hot-path kernels without benchmark evidence for that specialization.
- Do not manually pack lanes from scalar indexing when data can be compacted and streamed with contiguous `load/store`.
- When a load/store API accepts alignment, either prove it and pass `align_of[SIMD[dtype, width]]()` or fall back to a safe unaligned path.

## Floating-point order and FMA

The solver builds with `--fp-mode contract=off`, so the compiler neither fuses multiply-adds nor reorders sums. Keep it that way; the reasons and measurements are in [performance-log.md](./performance-log.md) under "Mojo 1.2 follow-ups".

- **A serial sum is latency-bound.** `sum += a[k] * b[k]` waits about 2 cycles per element on the previous add, and the compiler may not vectorize it, because that would change the order. Speed it up by running several independent sums at once (one per output entry, row or column, in SIMD lanes or interleaved), each in its original order. That gives bit-identical results; see the modal eigen products and the band forward solve.
- **Reorder a sum only on purpose.** If a single sum has to be split, use a fixed order (fixed lane count, fixed reduction tree), so the result does not depend on the machine or the thread count, and check it with the OpenSees parity suite and a max-relative-difference A/B.
- **FMA is opt-in.** Write `fma(...)` explicitly only in our own kernels, where it shortens a dependency chain and no OpenSees result depends on the exact rounding (the `simd_log` and `simd_exp` polynomials). Global `contract=fast` makes serial sums twice as slow (on Zen 5 an FMA takes 4 cycles and an add 2).
- **No FMA in material laws.** Steel02 and Concrete02 match OpenSees because they do the same unfused operations in the same order. Some cases sit on a decision point where one ULP changes the load path (Ex6 static push moved from 7.5e-6 to 1.7e-2 of OpenSees), and the parity tolerance does not catch it.
- **Scalar and SIMD paths of one material stay bit-identical.** Fibers run in SIMD chunks plus scalar tails, so both paths must do the same operations in the same order (`pow_nonneg` calls `simd_pow_nonneg[1]` for this reason).

## Best practices

### 1. Make width a compile-time parameter

Mojo `SIMD[dtype, width]` widths are compile-time constants, and the width must be a positive power of two.

- Prefer generic helpers such as `def foo[width: Int](...)`.
- Do not make width a runtime variable.
- Do not hardcode `4` or `8` unless the kernel is intentionally specialized for a known target or data layout.

For portable defaults, use `simd_width_of`:

```mojo
from std.sys import simd_width_of

comptime WIDTH = simd_width_of[DType.float64]()
var v = SIMD[DType.float64, WIDTH](1.0)
```

`simd_width_of[dtype]()` is the default width selector used throughout Modular's tensor and kernel APIs.

### 2. Prefer contiguous loads and stores over lane-by-lane assembly

The fastest path is usually:

- contiguous memory
- vector width matched to the target
- alignment passed explicitly when the API supports it

For pointer-style loops, use `unsafe_load` and `unsafe_store` instead of building vectors from scalar indexing:

```mojo
from std.memory import Pointer, MutPointer
from std.sys import align_of, simd_width_of

comptime WIDTH = simd_width_of[DType.float64]()
comptime ALIGN = align_of[SIMD[DType.float64, WIDTH]]()

def axpy(
    x: Pointer[Float64, _],
    y: MutPointer[Float64, _],
    a: Float64,
    count: Int,
):
    var i = 0
    var a_vec = SIMD[DType.float64, WIDTH](a)

    while i + WIDTH <= count:
        var xv = x.unsafe_load[width=WIDTH, alignment=ALIGN](i)
        var yv = y.unsafe_load[width=WIDTH, alignment=ALIGN](i)
        y.unsafe_store[width=WIDTH, alignment=ALIGN](i, a_vec * xv + yv)
        i += WIDTH

    while i < count:
        y[unsafe_offset=i] = a * x[unsafe_offset=i] + y[unsafe_offset=i]
        i += 1
```

For Strut, this is the main upgrade path from code that manually constructs `SIMD[..., 4](a[i], a[i+1], ...)`.

### 3. Always treat alignment as part of the implementation

The Modular docs are explicit here: vector load/store APIs accept alignment because some GPU paths require it for correct vector codegen.

- Use `align_of[SIMD[dtype, width]]()` when you know the vector type.
- Thread alignment through helper lambdas that expose it as a compile-time parameter.
- If you cannot prove alignment, fall back to a safe path instead of lying to the compiler.

Typical pattern:

```mojo
comptime alignment = align_of[SIMD[dtype, width]]()
var vec = ptr.load[width=width, alignment=alignment](idx)
ptr.store[width=width, alignment=alignment](idx, vec)
```

### 4. Use `vectorize()` for CPU buffer loops

The standard library's `vectorize()` calls a closure with a compile-time SIMD width and uses scalar calls for any remainder. This example assumes that both buffers contain at least `count` entries.

```mojo
from std.algorithm import vectorize
from std.memory import MutPointer, Pointer
from std.sys import simd_width_of

def add_into(
    x: Pointer[Float64, _], y: MutPointer[Float64, _], count: Int
):
    comptime WIDTH = simd_width_of[DType.float64]()

    def add_chunk[width: Int](i: Int) {imm}:
        y.unsafe_store(i, x.unsafe_load[width=width](i) + y.unsafe_load[width=width](i))

    vectorize[WIDTH](count, add_chunk)
```

### 5. Use `load()` and `store()` instead of `tensor[...]` in vector code

`LayoutTensor.__getitem__()` returns a SIMD value whose element width may not be statically obvious at the call site. For scalar code this often forces a `[0]` extract. For vector code, prefer explicit `load[width](...)` and `store[width](...)` so width and alignment stay under your control.

Good:

```mojo
var vec = tensor.load[4](row, col)
tensor.store(row, col, vec * 2)
```

Less useful in SIMD-heavy code:

```mojo
var scalar = tensor[row, col][0]
```

### 6. Use `vectorize()` and `distribute()` for tiled GPU work

For `LayoutTensor`-based kernels, Modular's recommended pattern is:

1. tile the tensor
2. vectorize the tile
3. distribute the vectorized tile across threads
4. copy or compute on thread-local fragments

```mojo
comptime thread_layout = Layout.row_major(WARP_SIZE // simd_width, simd_width)

var global_fragment = global_tile.vectorize[
    1, simd_width
]().distribute[thread_layout](lane_id())

var shared_fragment = shared_tile.vectorize[
    1, simd_width
]().distribute[thread_layout](lane_id())

shared_fragment.copy_from_async(global_fragment)
```

This is the right shape for thread coarsening, vectorized copies, and shared-memory staging. Prefer this over hand-derived per-lane pointer arithmetic when the problem already fits `LayoutTensor`.

### 7. Keep work in registers once loaded

After data is in a SIMD register, use SIMD-native ops instead of scalar lane loops:

- arithmetic: `+`, `-`, `*`, `/`
- type conversion: `.cast[...]()`
- masking and selection: `select(...)`
- in-register rearrangement: `shuffle`, `slice`, `join`, `split`, `interleave`
- horizontal reduction: `reduce_add()`, `reduce_min()`, `reduce_max()`

Typical dot-product style pattern:

```mojo
var total = 0.0
var a_vec = ptr_a.load[width=WIDTH](i)
var b_vec = ptr_b.load[width=WIDTH](i)
total += (a_vec * b_vec).reduce_add()
```

This matches how Strut already uses SIMD in several solver loops.

### 8. Widen accumulators when precision matters

The Modular kernels frequently cast narrow inputs to a wider accumulation type before doing math.

- Integer or low-precision floating inputs often need `float32` or `float64` accumulation.
- Convert once after load, not repeatedly per lane.

Example:

```mojo
var x = input.load[width](idx).cast[DType.float32]()
var y = weights.load[width](idx).cast[DType.float32]()
var acc = x * y
```

### 9. Handle tails explicitly

A SIMD fast path is rarely the whole loop. You still need a remainder strategy when `count % WIDTH != 0`.

The two standard options are:

- bulk SIMD loop plus scalar cleanup
- masked or partial vector path when the surrounding API supports it

For reductions over variable-width vector steps, Modular exposes `reduce_add_simd(...)` specifically for cases where the step SIMD width changes across iterations.

### 10. Use gather/scatter only for genuinely irregular access

Mojo exposes masked `gather` and `scatter`, with explicit mask, passthrough, and optional alignment. Use them when you truly have indexed or sparse access patterns.

They are usually worse than contiguous vector loads and stores, so prefer:

- layout changes
- tiling
- vectorized contiguous fragments

before falling back to gather/scatter.

## Implementation patterns

### Raw 1D buffer loop

Use this when you have plain solver arrays and do not want to introduce tensor abstractions:

```mojo
comptime WIDTH = simd_width_of[DType.float64]()
comptime ALIGN = align_of[SIMD[DType.float64, WIDTH]]()

var i = 0
while i + WIDTH <= n:
    var lhs = x.unsafe_load[width=WIDTH, alignment=ALIGN](i)
    var rhs = y.unsafe_load[width=WIDTH, alignment=ALIGN](i)
    out.store[width=WIDTH, alignment=ALIGN](i, lhs + rhs)
    i += WIDTH

while i < n:
    out[i] = x[i] + y[i]
    i += 1
```

This is usually the simplest pattern for Strut assembly, solver, and vector update loops.

### Tiled GPU copy or compute

Use this when the kernel naturally operates on blocks or tiles:

```mojo
var global_tile = tensor.tile[block_size, block_size](
    Int(block_idx.y), Int(block_idx.x)
)

var global_fragment = global_tile.vectorize[
    1, simd_width
]().distribute[thread_layout](lane_id())

var shared_fragment = shared_tile.vectorize[
    1, simd_width
]().distribute[thread_layout](lane_id())

shared_fragment.copy_from_async(global_fragment)
```

This is the documented Modular path for combining vectorized copies with thread partitioning.

## Practical guidance for Strut

- For existing hot loops that manually assemble `SIMD[..., 4]` from scalar indexing, first switch to pointer `load/store` plus a scalar cleanup loop.
- If a loop is tensor-shaped or destined for GPU kernels, use the vectorized tensor operations available in MAX instead of adding more manual lane math.
- Keep hardcoded widths only where they are benchmarked and justified for a specific target.
- Treat alignment, remainder handling, and accumulation precision as part of the algorithm, not cleanup details.

## References

- [`docs/agent-reference/modular/Mojo/docs/site/manual/pointers/using-pointers.mdx`](./agent-reference/modular/Mojo/docs/site/manual/pointers/using-pointers.mdx)
- [`docs/agent-reference/modular/Mojo/stdlib/std/simd.mojo`](./agent-reference/modular/Mojo/stdlib/std/simd.mojo)
- [`docs/agent-reference/modular/Mojo/stdlib/std/sys/info.mojo`](./agent-reference/modular/Mojo/stdlib/std/sys/info.mojo)
- [`docs/agent-reference/modular/Mojo/stdlib/std/sys/intrinsics.mojo`](./agent-reference/modular/Mojo/stdlib/std/sys/intrinsics.mojo)
- [`docs/agent-reference/modular/max/docs/site/layout/tensors.mdx`](./agent-reference/modular/max/docs/site/layout/tensors.mdx)
- [`docs/agent-reference/modular/max/tests/tests/torch/custom_ops/custom_ops.mojo`](./agent-reference/modular/max/tests/tests/torch/custom_ops/custom_ops.mojo)
