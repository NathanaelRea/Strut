# Mojo 1.2 and MAX 26.7 GPU performance on Radeon RX 9070 XT

Scope is Strut's plane-strain multigrid/PCG benchmark, standalone Drucker–Prager material-point updates, and batched sparse LDLᵀ. Builds used Mojo 1.2.0, MAX 26.7.0, explicit `gfx1201`, and the Zen 5 host. The device code uses wave32, as confirmed by `.amdhsa_wavefront_size32 1`. FP64 throughput is limited on this target. All GPU results below are static compiler observations or estimates. No GPU binary, context probe, GPU test, or guarded GPU job was run. [AMD GPU specifications][amd-spec] · [MAX warp size source][warp-size]

## Ranked options

Ranks prioritize an actionable A/B and the optimization opportunity for the named workload. Timing gains remain hypotheses. The command groups below cover each candidate with a runnable variant and provide baselines for the proposed changes.

| Rank | Option | Compile or source evidence | Expected effect and effort | Guarded comparison |
| ---: | --- | --- | --- | --- |
| 1 | **Amortize plane-strain host checks with HIP graph replay.** Compare graphs off, four iterations per replay, and 20 per replay. | The solver already captures a fixed block and keeps the iteration count, norms and status on device. The 20-iteration build changes host control and emits byte-identical device sidecars. Graph creation and replay are supported on HIP. [Plane strain][plane] (`DeviceSolver`) · [MAX graph source][graph] | Low effort. For a 20-iteration solve, 5 status copies and host waits become 1. Bigger graphs cost more setup and drain more status-guarded nodes after an early stop. Small grids should be most sensitive. | [Plane strain](#plane-strain) |
| 2 | **Keep the plane-strain preconditioner in FP32 and outer PCG in FP64.** Start by isolating the smoother, then move V-cycle workspace and coefficients to FP32 with a cast at each interface. | A scratch build that changes only the Jacobi stencil and correction arithmetic emits 36 FP32 add/subtract/multiply operations in place of 36 FP64 operations, 28 conversions, and the same ten 128-bit vector loads and one 128-bit store. The smooth kernel used 43 VGPRs versus 45. [Plane strain][plane] (`Stencil.apply`, `GridStep.cell`, `append_cycle`) | High potential on large grids, medium effort. The arithmetic-only probe retains FP64 traffic. Native two-component FP32 workspace cuts bytes per vector from 16 to 8 and removes per-neighbor conversions. Preserve FP64 finest-grid `A*p`, dots, solution, and true residual. Check the SPD preconditioner assumptions, iteration counts and true residual, especially near incompressibility. Use residual replacement or a flexible solver only if the accuracy and convergence tests justify it. | [Plane strain probes](#scratch-probes) |
| 3 | **Fuse independently known Drucker–Prager increments and hoist fixed reciprocals.** Keep stress and hardening in registers through a batch of increments. | The scratch history kernel has all six point-state/scale loads before the increment loop, five stores after it, and uniform scalar increment loads in the loop. Plastic version is 34 → 36 VGPRs, no spills. Replacing three divisions by fixed constants with multiply-by-reciprocal changes four to one static `v_div_fixup_f64` sites per plastic update. The cone divisor `q` remains variable. [Material benchmark][dp] (lines 42–126, 239–267) | High potential for prescribed histories, medium effort. For 40 steps, 40 launches become one and logical point-state/scale traffic falls from 3,520 to 88 bytes per point, plus history loads. Cache reuse and FP64 square root and division limit the end-to-end gain. Real nonlinear steps can depend on global equilibrium. Batch only increments that are available and independent of the global solve. Use the bisection, cyclic-reference, cone/apex counts and CPU/GPU state checks. | [Scratch probes](#scratch-probes) |
| 4 | **Use the MAX FP64 wave/block sum in plane strain.** `block.sum[block_size=256, broadcast=False]` feeds the existing lane-0 consumers. | Baseline uses 2,048 bytes of LDS and runs nine block barriers per reduction. MAX uses 64 bytes, two barriers, paired 32-bit DPP moves for FP64 payloads, and `ds_bpermute_b32` for cross-half exchange. Reduction VGPRs stay at 20, finalizer goes from 10 to 11. [MAX block sum][block] · [AMD wave reduction][warp] | Low effort. Removes seven block-wide waits per reduction, improves the reduction phases, and changes summation order. Check the reported iteration and true residual alongside solve time. | [Plane strain](#plane-strain) |
| 5 | **Fuse the plane-strain stencil apply and the block partial for `pᵀAp`.** Keep the store to `Ap` for the subsequent residual update. | Scratch grid-stride fused kernel emits 46 VGPRs, 64 bytes LDS and no spills. Accumulating the dot before storing `Ap` lets LLVM reuse the center load. The loop has nine 128-bit input loads and a single 128-bit output store. It replaces the separate apply and ALPHA partial launches, with the existing finish retained. [Plane strain][plane] (lines 358–420, 498–547) | Medium effort. Saves one launch per iteration and a full re-read of `Ap` plus separate center-`p` traffic. The probe uses at most 256 blocks and a 1-D loop, so compare its stencil locality and parallelism on larger grids. Follow with residual/restrict fusion on small levels and local repeated smoothing with halos if profiles justify it. Validate all boundary semantics. | [Scratch probes](#scratch-probes) |
| 6 | **Contract plane-strain multiply/add and specialize stencil/transfer operations independently.** | `contract=fast` turns the generic grid kernel's 90 adds + 42 multiplies into 56 adds + 10 multiplies + 34 FMAs, with 42 VGPRs in both modes. Counts cover all static paths. Specialization removes the uniform device switch. Its six builds use 7–45 VGPRs versus 42 for the generic build. Some hot stencil variants increase VGPRs. [Mojo contraction flag][contract] · [Strut defaults][target] | Low effort. Contraction should help arithmetic-heavy kernels. Specialization helps simple transfers and may trade setup/module loads against less code per launch. Measure independently. Keep the shared Strut flag unchanged unless numerical parity is revalidated. Local explicit `fma` is an option for the hot GPU paths. | [Plane strain](#plane-strain) |
| 7 | **Tune LDLᵀ packing, LDS and transfers around the existing graph and FMA tiles.** | All six LDLᵀ kernels were byte-identical across `contract=off` and `fast`. Dense updates and tail already contain 64 static `v_fma_f64` and 6 KiB LDS apiece. Sparse update uses 53 VGPRs, with mostly 32-bit index and 64-bit factor loads. Dense update emits per-lane paired LDS loads and FP64 atomic adds lowered through compare-and-swap. [LDLᵀ source][ldlt] (lines 117–239, 321–373, 640–683) | Low effort to compare graph on/off. Medium effort to stage `values` and `factor` through reusable pinned buffers and to test `_UPDATE_COLUMNS` and pivot/tile shapes. Keep factors on-device only with a device triangular solve or another consumer. Mixed-precision Schur tiles or factors require scaling, residual-based refinement and a reliable FP64 fallback. | [LDLᵀ](#batched-sparse-ldlt) |
| 8 | **Pinned buffers, independent streams and events.** | Plane strain already copies its six-scalar control through pinned `HostBuffer`. RHS/solution copies use pointers into host lists. LDLᵀ copies values, scaling and factor data via `Span`. The source exposes pinned allocations, host registration, stream ordering, event recording and timing. [Host context source][host-pinned] · [Stream APIs][host-stream] · [MAX 26.7 notes][max-context] | Low-to-medium effort. Useful for pipeline throughput across independent loads or factorizations, with separate device workspaces/control, pinned host buffers and events. A single dependent PCG solve cannot overlap a host decision with the next block on the same workspace. Keep CPU preparation/validation out of the solver timer or report both totals. | Baselines in [Plane strain](#plane-strain) and [LDLᵀ](#batched-sparse-ldlt) |

### What to change in the benchmark loop

- `cpu_reduce` inside `cpu_solve` implements CPU PCG. The GPU solver already computes `rᵀz`, `pᵀAp`, and `rᵀr` on-device using a partial kernel and a one-block finish. The GPU branch calls `cpu_reduce` for the RHS norm **before** the solve timer and the exact-solution norm **after** it. It also recomputes the final FP64 residual on the host outside that timer. Leave independent validation intact. An integrated solver with a resident RHS could compute its norm in an initialization/upload kernel. [Plane strain][plane] (lines 233–305, 358–420, 549–578, 652–700)
- Today each four-iteration group transfers 48 bytes of control and synchronizes, then successful convergence transfers the solution and synchronizes again. Compare replay lengths first. A graph can include a D2H memcpy node into the stable pinned buffer. Copying only status and count trims 32 bytes, while avoiding a host synchronization is the larger opportunity. Consider a whole-solve graph variant only if the post-convergence no-op node cost is acceptable. Each node still has to issue and check status. [Plane strain][plane] (lines 459–470, 549–578) · [MAX graph recording][graph-copy]
- Coarse multigrid launches have little device work. Individually test combining zero-initialized smoothing with its successor, residual with restriction or a small-grid tail in one block. Repeated Jacobi needs a halo or a synchronization boundary. On finer grids, team tiling in ordinary LDS could reuse neighboring reads, but compare against existing coalescing and cache reuse. `Stencil.apply` already loads one aligned 128-bit `SIMD[float64,2]` at a time. The scalar FP64 instructions reflect per-component arithmetic. [Plane strain][plane] (lines 72–121, 144–160)
- The generic grid kernel uses 64-bit comparisons and address products for small logical coordinates. If grid specialization is useful, hoist pitch and power-of-two shifts into launch arguments and test 32-bit coordinate/offset arithmetic with widening at pointer access. The standalone benchmark caps cells at 4,096, so the bound can be checked for the full packed workspace. [Plane strain][plane] (lines 311–340, 706–733)
- For a staged reduction experiment, specialize RHO/ALPHA/ITERATIONS, compare a 32-lane finalizer that sums partials in registers before one wave sum, and consider fusing the RHO partial into the last preconditioner write. The latter changes the grid decomposition and must preserve the reduction coverage. Leave the existing fused solution/residual update plus `rᵀr` intact. [Plane strain][plane] (lines 358–420)

## What the compiler emitted

Static register counts come from `.vgpr_count` and `.sgpr_count`. LDS and private bytes come from the kernel descriptors. A static instruction count includes all branch arms. A barrier inside a loop can execute multiple times. All rows are `gfx1201` wave32 with zero scratch bytes, zero VGPR spills, and zero SGPR spills.

| Kernel or experiment | VGPR / SGPR | LDS bytes | Useful assembly markers |
| --- | ---: | ---: | --- |
| Generic grid | 42 / 34 | 0 | `global_load_b128`, `global_store_b128`, `v_add_f64`, `v_mul_f64`, uniform branch for operation, explicit edge predicates |
| Specialized smooth / FP32 arithmetic | 45 / 22 → 43 / 22 | 0 | FP64 load/store, conversion and `v_add_f32` / `v_mul_f32` in probe |
| Grow | 10 / 12 | 0 | Two `global_load_b128`, one `global_store_b128`, two FP64 multiply-add pairs or two FMAs |
| Reduce / MAX reduce | 20 / 30 → 20 / 30 | 2,048 → 64 | LDS tree → DPP + wave permute + inter-wave LDS |
| Finish / MAX finish | 10 / 10 → 11 / 14 | 2,048 → 64 | Wave ops plus FP64 division sequence for `alpha` and `beta` |
| Fused apply/ALPHA partial | 46 / 40 | 64 | `global_store_b128` for `Ap`, wave/block sum, scalar partial store |
| Drucker–Prager one step / fused history (plastic) | 34 / 14 → 36 / 24 | 0 | Six `global_load_b64` and five `global_store_b64` per kernel execution, `v_rsq_f64` and refinement for the square root, full FP64 division sequences |
| LDLᵀ scatter / sparse update | 6 / 10, 53 / 36 | 0 | Indirect scalar loads/stores, one 128-bit metadata load in sparse update, explicit FP64 FMA in update |
| LDLᵀ dense update / tail | 31 / 36, 24 / 22 | 6,144 | `ds_load_2addr_b64`, `v_fma_f64`; dense update uses `global_atomic_cmpswap_b64` for FP64 atomic adds |
| LDLᵀ pivot factor / row solve | 32 / 38, 41 / 18 | 8 / 2,176 | `v_div_scale_f64`, `v_div_fixup_f64`, pivot checks; row solve heavily unrolled |

Example sidecar landmarks from the original plane-strain build and the wave variant. Operands vary with the build:

```asm
# base/*grid*.amdgcn:36–40,105–107,442–451
v_cmp_gt_i64_e32 vcc_lo, s[20:21], v[2:3]
v_cmp_gt_i64_e64 s2, s[20:21], v[6:7]
global_load_b128 v[14:17], v[8:9], off
.amdhsa_wavefront_size32 1
.amdhsa_next_free_vgpr 42
# wave/*reduce*.amdgcn:247–274,291–293,348
v_mov_b32_dpp v1, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1
ds_bpermute_b32 v5, v3, v1
s_barrier_signal -1
s_barrier_wait -1
.amdhsa_group_segment_fixed_size 64
```

The VGPR allocation granule is 24 in static wave32 mode for the 1,536-VGPR-per-SIMD part. Counts of 42, 43, 45 and 46 are in the same 48-register bucket, and even 53 rounds to 72. Their register-only limits are 32 and 21 waves per SIMD respectively, before the hardware wave limit, workgroup packing, other resources, and available grid work. These counts do not establish achieved occupancy or imply a meaningful occupancy difference between every variant. The `rocdl.waves_per_eu=16` scratch hint reduced two stencil kernels from 45 to 43 VGPRs, inside the same bucket, with no spills. Start with block size and reuse; profile occupancy before tuning register hints. [AMD RDNA4 ISA §3.3.2.1][rdna-isa] · [LLVM register model][llvm-reg] · [LLVM AMDGPU attributes][llvm-occupancy]

## API and release findings

The wheel contains `max.mojoc`, `std.mojoc` and packaged kernels. It does not ship readable Mojo GPU sources under `.venv/lib/python3.12/site-packages/modular/lib/mojo/`. I checked signatures and lowering with the installed compiler and read the matching Modular `mojo/v1.2.0` tag at `527d069ee11a41ac5320af1f9402db0a66b2b868`. The Mojo 1.2 history at that tag is in `Mojo/docs/site/nightly-changelog.md`.

| Release or API | Relevance to Strut |
| --- | --- |
| Mojo 0.25.7 and 0.26.1 | GPU primitives were organized under `primitives`, `memory`, `sync` and `compute`. Checked enqueue/compile APIs became the main overloads. Typed errors made GPU-compatible error handling possible. The dynamic shared-memory note is chiefly about CUDA's launch cap. [0.25.7 GPU changes][mojo257] · [0.26.1 GPU changes][mojo261] |
| Mojo 0.26.2 | Adds offline per-kernel assembly sidecars and uses AMD DPP in broadcasting lane reductions. [GPU primitives][mojo262-warp] · [Assembly sidecars][mojo262-asm] |
| MAX 26.1–26.2 | The 26.1 accelerator changes concern MAX eager execution and Apple graph coverage. 26.2 adds Python-driver event timing and lists specific AMD BF16/FP8 GEMV, masking and multi-GPU kernel improvements. The standalone Strut path uses the Mojo host APIs and compiles its own kernels. [MAX 26.1][max261] · [MAX 26.2 events][max262] · [MAX 26.2 AMD kernels][max262-amd] |
| Mojo 1.0 betas and MAX 26.3–26.4 | GPU bounds checks are opt-in. `DeviceContext(api="cpu")` gains ordered host coroutines/ranges. Single-kernel syntax for enqueue/compile replaces repeated arguments, and DevicePointer supplies a checked access path tied to its buffer. RDNA detection was fixed. MAX's HIP device-graph server rollout and graph launch fixes concern supported runtime configurations. The reusable Mojo `DeviceGraph` API is the relevant interface for standalone Strut. [CPU context][cpu-context] · [Bounds policy][bounds-release] · [1.0 beta 2 GPU changes][mojo-b2] · [MAX 26.3][max263] · [MAX 26.4][max264] |
| Mojo 1.0 / MAX 26.5 and Mojo 1.1 / MAX 26.6 | Fixed-width `Int32` or `Int64` is required for kernel arguments, with native `Int` available for internal indices. `--fp-mode contract=fast\|off` controls contraction. `max.gpu` becomes the public namespace. MAX 26.5 documents explicit graph builders and 26.6 documents single-kernel `add_function`, capturing closure encoding, and HIP launch tracing in the Python driver. [Argument ABI][int-abi] · [Contraction][contract] · [Mojo 1.1 GPU package][mojo11] · [MAX 26.5][max265] · [MAX 26.6][max266] |
| Mojo 1.2 / MAX 26.7 | Target introspection moves to `CompilationTarget` and accelerator descriptors. Multiple `std.math` functions become shared CPU/GPU implementations. The jemalloc release-note gain is compiler wall time, not kernel throughput. MAX adds typed `DeviceContext.CPU`, `DeviceContext.cpu()`, and `wrap_host_memory` (including HIP). It also lists an AMD device-graph runtime fix. [1.2 history][mojo12] · [MAX 26.7 context][max-context] · [MAX graph fix][max-graph-fix] |
| Kernel launch, caching and timing | Use `ctx.enqueue_function[kernel](...)` for one-time graph recording. The direct, checked precompiled `DeviceFunction` overload avoids the repeated function lookup/loading path when replay is disabled. MAX's source quotes 50–500 ns per direct enqueue for the convenience overload. This is a library estimate. Capturing closures have their own `DevicePassable` ABI. `DeviceContext.execution_time` or timing-enabled events can isolate device time when the parent runs measurements. Warm driver/module loading before timing and keep setup separate. [Enqueue overloads][host-enqueue] · [Events][host-stream] |
| Graphs, events and DMA | `DeviceGraphBuilder.recording_context()` records launches, copies, and memsets. Host waits and timers raise on the recording view. `DeviceStream.record_event` and `enqueue_wait_for` order independent streams. `enqueue_create_host_buffer` allocates pinned storage for DMA. `wrap_host_memory` registers caller-owned storage, which the caller keeps alive. `DeviceBuffer.unsafe_host_ptr` is conditional on unified memory and is unsuitable as ordinary CPU access to discrete Radeon device memory. A compile-only host probe verified pinned copies, stream event ordering and the typed CPU range API. CPU contexts schedule host work. AMD wave behavior still needs the device path. [Graph recording][graph-copy] · [Host buffers][host-pinned] · [Host memory registration][max-context] · [Unified memory API][max266] |
| Launch attributes and register limits | `LaunchAttribute` exposes CUDA conventions, including clusters, programmatic dependent launch and shared-memory carveout. PDL is gated to SM90+. MAX's `FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES` cap applies to CUDA, while `shared_mem_bytes` is the per-launch dynamic allocation. AMD exposes low-level `@__llvm_metadata` controls, including `rocdl.flat_work_group_size` via `MAX_THREADS_PER_BLOCK_METADATA`, and `rocdl.waves_per_eu` or `llvm.amdgpu-waves-per-eu` as used in MAX kernels. `setmaxnreg` is NVIDIA PTX. Wave32 is selected by the RDNA backend and MAX primitives. The 42- or 53-VGPR kernels give no evidence for a register cap or forcing another wave size. [Launch attributes][launch-attr] · [PDL target gate][pdl] · [Function cap][func-cap] · [AMD launch metadata][warp-size] · [MAX waves-per-EU example][wave-hint] |
| LDS, async-copy and AMD buffer loads | Static LDS uses `unsafe_stack_allocation[..., address_space=.SHARED]()`, already present in the original reduction and LDLᵀ tiles. On AMD, `max.gpu.memory.async_copy` has a synchronous load/store fallback and its group waits are no-ops. A scratch `grow_kernel` probe emits ordinary global loads, `ds_store_2addr_b64`, `ds_load_2addr_b64`, one barrier and 4 KiB LDS. `AMDBufferResource.load[.float64, 2]` replaces two `global_load_b128` with two `buffer_load_b128`, while increasing grow from 10 to 11 VGPRs. `load_to_lds` was rejected on explicit `gfx1201` because the intrinsic requires `vmem-to-lds-load-insts`. Test LDS for measured reuse or descriptor loads for a measured address/cache issue. [MAX memory source][async-copy] · [AMD intrinsic and descriptors][amd-buffer] |
| MFMA, WMMA, TF32 and mixed precision | The MAX AMD MMA dispatcher separates CDNA MFMA and RDNA WMMA. RDNA4 WMMA is wave-cooperative and supports reduced-precision operands such as FP16/BF16 into FP32 and native FP8. The gfx12 lane layout differs from gfx11. A standalone FP16-input, FP32-accumulator wave probe compiled to `v_wmma_f32_16x16x16_f16` (21 VGPRs). LDLᵀ itself remains on scalar FP64 FMA. MAX's vendor TF32 setting is used on the cuBLAS route, and NVIDIA-specific tensor-core helpers do not help this Radeon stencil. Use normal FP32 SIMD/scalar arithmetic first. Dense Schur updates are the one workload shape worth a later WMMA precision experiment with factor/solve residuals. [MAX RDNA implementation][rdna-wmma] · [AMD RDNA4 WMMA reference][amd-wmma] · [Vendor BLAS dispatch][vendor-tf32] |
| Bounds checks and FP64 math | `-D ASSERT=none` and `safe` give byte-identical sidecars for the original four plane kernels and all six LDLᵀ kernels. The plane edge/extent comparisons and LDLᵀ pivot checks remain because they are authored logic. Raw `Pointer[unsafe_offset=...]` accesses carry no collection bounds check. Reserving `all` for GPU collection-check instrumentation makes sense if checked views are added. Explicit LDLᵀ `fma` and the compiler's div/sqrt fixup sequences remain present under `contract=off`. [Bounds implementation][bounds-src] · [Strut build flags][target] |

## Reproduce the offline inspection

Run from the repo root after `uv sync --group gpu`. Do not use `scripts/build_mojo_solver.py --gpu` for compile-only inspection. It can invoke `--check-gpu`, including on a build cache hit. `--emit llvm` is available for unoptimized LLVM IR sidecars, but `--emit asm` is the useful output for instruction selection and register accounting. The local `get_asm()` inside `DeviceFunction.dump_rep` is not a public accessor. `ctx.compile_function[kernel, dump_asm=True]()`, `ctx.enqueue_function[kernel, dump_asm=...](...)` and the `DUMP_GPU_ASM` define inspected by `dump_rep` are runtime dump routes in this context. These would enter MAX host runtime and were unnecessary here. [Mojo sidecar release note][mojo262-asm] · [MAX dump source][dump] · [Strut build script][build-script]

```bash
p=.tmp/mojo-gpu-perf
mkdir -p "$p"/{base,wave,grid,graph20,fast,none,ldlt}
mojo_gfx1201() {
    HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 uv run mojo build -j 2 --Werror \
        --target-accelerator gfx1201 -I src/mojo -I src/mojo/gpu_targets/device "$@"
}
plane=benchmark/gpu/geotech/plane_strain.mojo
mojo_gfx1201 --emit asm -D ASSERT=safe --fp-mode contract=off "$plane" -o "$p/base/plane.s"
mojo_gfx1201 --emit asm -D ASSERT=safe --fp-mode contract=off -D STRUT_GPU_WAVE_REDUCE=1 \
    "$plane" -o "$p/wave/plane.s"
mojo_gfx1201 --emit asm -D ASSERT=safe --fp-mode contract=off -D STRUT_GPU_SPECIALIZE_GRID=1 \
    "$plane" -o "$p/grid/plane.s"
mojo_gfx1201 --emit asm -D ASSERT=safe --fp-mode contract=off -D STRUT_GPU_CHECK_INTERVAL=20 \
    "$plane" -o "$p/graph20/plane.s"
mojo_gfx1201 --emit asm -D ASSERT=safe --fp-mode contract=fast "$plane" -o "$p/fast/plane.s"
mojo_gfx1201 --emit asm -D ASSERT=none --fp-mode contract=off "$plane" -o "$p/none/plane.s"
mojo_gfx1201 --emit asm -D ASSERT=safe --fp-mode contract=off src/mojo/strut.mojo -o "$p/ldlt/strut.s"

rg -n 'wavefront_size32|[vs]gpr_(count|spill_count)|private_segment_fixed_size|group_segment_fixed_size' \
    "$p"/{base,wave,ldlt}/*.amdgcn
rg -n 'global_load_b128|s_barrier_(signal|wait)|dpp|bpermute|v_fma_f64|v_div_fixup_f64' \
    "$p"/{base,wave,fast,ldlt}/*.amdgcn
```

The checked-in benchmark has three opt-in compile defines. The default remains four iterations per host check, the original LDS sum and the generic grid kernel. The interval must evenly divide 100 so the fixed replay never increases the solve's iteration cap. I compiled LDLᵀ through the actual solver entry point, then reused its `GpuLdlt` implementation in a small host harness to recompile with alternate flags. The existing standalone `replay_ldlt.mojo` entry point still uses pre-1.2 imports and syntax at the base commit. [Plane strain][plane] · [Original replay][replay]

The CPU solver builds warning-free with `STRUT_MOJO_ASSERT=safe`. The CPU unit/validation pass ran 640 tests, and the selected elastic-cantilever parity case passed. The explicit-GPU CLI test was excluded so the test runner would stay on the CPU path.

## Guarded measurements for the parent

### Plane strain

Use `mojo_gfx1201`, `p` and `plane` from the preceding block. Measure independent changes before combining them. Using `both` prints the CPU solve as a reference and retains the manufactured-solution check for both paths. Compare setup, first load, median of loads 2–8, iteration counts, relative true residual and solution error. Repeat the sweep for `nu=0.49` before accepting a precision change.

```bash
mkdir -p "$p"/{bins,results}
strict=(-D ASSERT=safe --fp-mode contract=off)
mojo_gfx1201 "${strict[@]}" "$plane" -o "$p/bins/plane_base"
mojo_gfx1201 "${strict[@]}" -D STRUT_GPU_CHECK_INTERVAL=20 "$plane" -o "$p/bins/plane_graph20"
mojo_gfx1201 "${strict[@]}" -D STRUT_GPU_WAVE_REDUCE=1 "$plane" -o "$p/bins/plane_wave"
mojo_gfx1201 "${strict[@]}" -D STRUT_GPU_SPECIALIZE_GRID=1 "$plane" -o "$p/bins/plane_grid"
mojo_gfx1201 "${strict[@]}" -D STRUT_GPU_SPECIALIZE_GRID=1 -D STRUT_GPU_WAVE_REDUCE=1 \
    "$plane" -o "$p/bins/plane_gridwave"
mojo_gfx1201 -D ASSERT=safe --fp-mode contract=fast "$plane" -o "$p/bins/plane_fast"

for cells in 64 512 2048; do
    uv run scripts/gpu_guard.py -- env HIP_VISIBLE_DEVICES=0 STRUT_GPU_GRAPH=0 \
        "$p/bins/plane_base" "$cells" 8 8 0.30 both > "$p/results/plane_eager_${cells}.csv"
    for variant in base graph20 wave grid fast; do
        uv run scripts/gpu_guard.py -- env HIP_VISIBLE_DEVICES=0 STRUT_GPU_GRAPH=1 \
            "$p/bins/plane_$variant" "$cells" 8 8 0.30 both \
            > "$p/results/plane_${variant}_${cells}.csv"
    done
done
```

### Scratch probes

The named worktree contains compile-only binaries and their Mojo sources for the parent. They are reproducible from that worktree's ignored `.tmp/mojo-gpu-perf` sources with the same build function. The scratch copies are machine-local. The port of the material benchmark is mechanical, including fixed-width kernel arguments and the 1.2 pointer and closure APIs. The history probe keeps `State` and `scale[i]` live across the increment loop, then stores state once. The reciprocal variant changes only the three constant denominators, including for CPU evaluation. The mixed plane probe casts around GPU `SMOOTH` and retains FP64 workspace. The fused plane probe changes the `APPLY` + ALPHA partial sequence, with wave reduction and grid specialization enabled. Use the matching comparator for each probe.

```bash
scratch=/home/nathan/.t3/worktrees/strut/t3-bcf4abc1/.tmp/mojo-gpu-perf
mojo_gfx1201 -D ASSERT=safe --fp-mode contract=fast \
    "$scratch/drucker_prager.mojo" -o "$p/bins/drucker_fast"
for cells in 64 512 2048; do
    for variant in grid mixed waves gridwave fused; do
        bin="$scratch/bins/plane_$variant"
        if [[ "$variant" == grid || "$variant" == gridwave ]]; then
            bin="$p/bins/plane_$variant"
        fi
        uv run scripts/gpu_guard.py -- env HIP_VISIBLE_DEVICES=0 STRUT_GPU_GRAPH=1 \
            "$bin" "$cells" 8 8 0.30 both > "$p/results/probe_plane_${variant}_${cells}.csv"
    done
done

for points in 1048576 4194304; do
    for variant in prager history recip; do
        uv run scripts/gpu_guard.py -- env HIP_VISIBLE_DEVICES=0 \
            "$scratch/bins/drucker_$variant" "$points" 40 8 \
            > "$p/results/drucker_${variant}_${points}.csv"
    done
    uv run scripts/gpu_guard.py -- env HIP_VISIBLE_DEVICES=0 \
        "$p/bins/drucker_fast" "$points" 40 8 > "$p/results/drucker_fast_${points}.csv"
done
```

Compare mixed and register-hint probes to `plane_grid`, and the fused-apply probe to `plane_gridwave`. Compare `drucker_prager` to `drucker_history` to isolate increment fusion, then compare `drucker_history` to `drucker_recip` to isolate the reciprocal change. Compare `drucker_fast` to `drucker_prager` for contraction alone. Use the original checks as correctness gates. For the full FP32-workspace proposal there is no measurement binary yet.

### Batched sparse LDLT

The measurement uses the repo's synthetic SPD lattices and original residual gate. The scratch benchmark adds one assignment after the solver reset so analysis allocates the actual GPU factorizer. The reported factor time is the best of three calls within the process and includes transfers and the GPU factorization, while the solve remains on CPU. Compare graph on/off across multiple process runs. Instrument the existing copy and batch phases before making LDS or staging changes. [Sparse benchmark][ldlt-bench] (`_time_sparse`, case names in `main`) · [LDLᵀ copies][ldlt]

```bash
sed '/^        solver = SparseLDLT(threads)$/a\        solver.gpu_requested = True' \
    src/mojo/sparse_ldlt_bench.mojo > "$p/ldlt_measure.mojo"
mojo_gfx1201 "${strict[@]}" "$p/ldlt_measure.mojo" -o "$p/bins/ldlt_measure"
for case_name in grid2d-100 grid3d-30; do
    for graph in 0 1; do
        uv run scripts/gpu_guard.py -- env HIP_VISIBLE_DEVICES=0 STRUT_GPU_GRAPH="$graph" \
            "$p/bins/ldlt_measure" --case "$case_name" --ordering amd --threads 8 \
            > "$p/results/ldlt_${case_name}_graph${graph}.csv"
    done
done
```

[plane]: ../../benchmark/gpu/geotech/plane_strain.mojo
[dp]: ../../benchmark/gpu/geotech/drucker_prager.mojo
[ldlt]: ../../src/mojo/gpu_targets/device/strut_gpu/ldlt.mojo
[ldlt-bench]: ../../src/mojo/sparse_ldlt_bench.mojo
[replay]: ../../benchmark/gpu/replay_ldlt.mojo
[target]: ../../scripts/mojo_target.py
[build-script]: ../../scripts/build_mojo_solver.py
[amd-spec]: https://rocmdocs.amd.com/en/develop/reference/gpu-specs.html
[rdna-isa]: https://docs.amd.com/v/u/en-US/rdna4-instruction-set-architecture
[llvm-reg]: https://github.com/llvm/llvm-project/blob/llvmorg-22.1.0/llvm/lib/Target/AMDGPU/Utils/AMDGPUBaseInfo.cpp#L1357-L1410
[llvm-occupancy]: https://llvm.org/docs/AMDGPUUsage.html#amdgpu-waves-per-eu
[amd-wmma]: https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna4-dense-wmma-builtins.html
[warp-size]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/globals.mojo#L38-L112
[graph]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/host/device_graph.mojo#L580-L657
[graph-copy]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/host/device_graph.mojo#L1234-L1247
[block]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/primitives/block.mojo#L72-L138
[warp]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/primitives/warp.mojo#L1015-L1048
[host-pinned]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/host/device_context.mojo#L5053-L5073
[host-stream]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/host/device_context.mojo#L6710-L6765
[host-enqueue]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/host/device_context.mojo#L5664-L5781
[dump]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/host/device_context.mojo#L3214-L3339
[launch-attr]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/host/launch_attribute.mojo#L13-L159
[pdl]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/primitives/grid_controls.mojo#L42-L96
[func-cap]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/host/device_context.mojo#L2959-L2979
[wave-hint]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/kernels/src/linalg/matmul/gpu/amd/amd_4wave_matmul.mojo#L760-L775
[async-copy]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/memory/memory.mojo#L578-L644
[amd-buffer]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/intrinsics.mojo#L564-L796
[rdna-wmma]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/mojo/max/gpu/compute/arch/mma_amd_rdna.mojo#L256-L355
[vendor-tf32]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/kernels/src/linalg/matmul/vendor/blas.mojo#L560-L596
[bounds-src]: https://github.com/modular/modular/blob/mojo/v1.2.0/Mojo/stdlib/std/collections/check_bounds.mojo#L13-L68
[mojo257]: https://github.com/modular/modular/blob/mojo/v1.2.0/Mojo/docs/site/releases/v0.25.7.md#L371-L441
[mojo261]: https://github.com/modular/modular/blob/mojo/v1.2.0/Mojo/docs/site/releases/v0.26.1.md#L769-L823
[mojo262-warp]: https://github.com/modular/modular/blob/mojo/v1.2.0/Mojo/docs/site/releases/v0.26.2.md#L946-L957
[mojo262-asm]: https://github.com/modular/modular/blob/mojo/v1.2.0/Mojo/docs/site/releases/v0.26.2.md#L1079-L1084
[cpu-context]: https://github.com/modular/modular/blob/mojo/v1.2.0/Mojo/docs/site/releases/v1.0.0b1.md#L799-L819
[bounds-release]: https://github.com/modular/modular/blob/mojo/v1.2.0/Mojo/docs/site/releases/v1.0.0b1.md#L450-L478
[mojo-b2]: https://github.com/modular/modular/blob/mojo/v1.2.0/Mojo/docs/site/releases/v1.0.0b2.md#L636-L770
[int-abi]: https://github.com/modular/modular/blob/mojo/v1.2.0/Mojo/docs/site/releases/v1.0.0.md#L95-L104
[contract]: https://github.com/modular/modular/blob/mojo/v1.2.0/Mojo/docs/site/releases/v1.0.0.md#L1119-L1124
[mojo11]: https://github.com/modular/modular/blob/mojo/v1.2.0/Mojo/docs/site/releases/v1.1.0.md#L507-L516
[mojo12]: https://github.com/modular/modular/blob/mojo/v1.2.0/Mojo/docs/site/nightly-changelog.md#L307-L578
[max263]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/docs/site/releases/v26.3.md#L312-L317
[max264]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/docs/site/releases/v26.4.md#L161-L170
[max265]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/docs/site/releases/v26.5.md#L565-L573
[max266]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/docs/site/releases/v26.6.md#L778-L837
[max-context]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/docs/site/releases/v26.7.md#L955-L969
[max-graph-fix]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/docs/site/releases/v26.7.md#L1150-L1152
[max261]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/docs/site/releases/v26.1.md#L7-L29
[max262-amd]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/docs/site/releases/v26.2.md#L394-L401
[max262]: https://github.com/modular/modular/blob/mojo/v1.2.0/max/docs/site/releases/v26.2.md#L263-L302
