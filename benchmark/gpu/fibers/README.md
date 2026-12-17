# GPU batching for beam fibers

This standalone benchmark replays Strut's existing FP64 Steel02 and
Concrete01 material updates. The mega-tall Model1 input supplies the material
parameters and the number of fibers across all beam integration points.
Each fiber follows a deterministic synthetic strain history with ten gravity
increments and thirty cyclic increments.

- The eight-thread CPU mode groups fibers by material and uses Strut's existing SIMD kernels.
- The tagged GPU mode keeps the fixture's fiber order and dispatches the material law per fiber inside one kernel per increment.
- The grouped GPU mode sorts fibers once and launches a specialized kernel for each material group per increment.

All modes use a structure of arrays for stress, tangent, and material history.
The timed loop includes the material update, committed history writes, and GPU
launches and synchronization. The GPU data stays resident throughout the timed
loop. Setup, sorting, initial upload, resets, and result readback happen outside
the timing. Each configuration uses one warmup followed by timed samples.
The GPU modes record the forty increments once and replay them for each
timed sample. Set `STRUT_GPU_GRAPH=0` to time individual kernel launches.

Run these commands from the repository root. The Python driver builds the
sweep and launches each GPU mode through `scripts/gpu_guard.py`.

```bash
uv sync --group gpu
uv run python scripts/setup_reference_data.py install --fixtures-only
uv run python scripts/build_megatall_benchmark_case.py
HIP_VISIBLE_DEVICES=0 uv run python benchmark/gpu/fibers/run_fibers.py \
    --output benchmark/.tmp/fibers/full-replay
HIP_VISIBLE_DEVICES=0 uv run python benchmark/gpu/fibers/run_fibers.py \
    --output benchmark/.tmp/fibers/audit-replay --max-fibers 8192
```

To rebuild and run the standalone sweep with an input saved by the driver:

```bash
mkdir -p .tmp/bin
uv run mojo build -I src/mojo -I src/mojo/gpu_targets/device \
    benchmark/gpu/fibers/sweep.mojo -o .tmp/bin/sweep
audit=benchmark/.tmp/fibers/audit-replay
uv run scripts/gpu_guard.py -- \
    .tmp/bin/sweep "$audit/tagged.bin" gpu_tagged 3 8 "$audit/tagged-standalone.bin"
uv run scripts/gpu_guard.py -- \
    .tmp/bin/sweep "$audit/grouped.bin" gpu_grouped 3 8 "$audit/grouped-standalone.bin"
```

The full run checks every fiber's final stress and tangent against the CPU
SIMD implementation. The sampled run checks stress and tangent at each step
against the separate scalar material implementation. The fixture uses Steel02
with zero initial stress and no isotropic strain shift. Each increment commits
its material state. The timings cover local constitutive work. They exclude
element strain recovery, section-force and tangent assembly, and the global
Newton and linear solves.

## RX 9070 XT results

The full run used 4,322,160 Steel02 fibers and 238,080 Concrete01 fibers,
for 182,409,600 updates. The CPU was a Ryzen 7 9800X3D. These are medians
of three samples.

| Mode | Forty increments | Million updates per second |
| --- | ---: | ---: |
| Grouped CPU SIMD, eight threads | 740.8 ms | 246.2 |
| Tagged GPU | 175.3 ms | 1,040.4 |
| Grouped GPU | 166.7 ms | 1,094.5 |

Grouping shortened GPU time by 4.9%. Both GPU modes agreed with the full
CPU SIMD run within `2.7e-15` in scaled peak stress and `1.1e-15` in scaled
peak tangent. The 8,192-fiber audit compared all forty increments against the
scalar material implementation and agreed within `3.5e-15` for every
mode. Each error is the maximum absolute difference divided by the peak
reference magnitude for that field and increment, with a denominator
floor of one.

## Section crossover

The separate `crossover.mojo` benchmark times one trial and one commit per
increment for Steel02, Concrete01 and Concrete02. It includes transfers and
synchronization, excludes setup and checks all nine terms against the CPU.
An untimed retry checks the response at committed strain with and without
a revert. The command below runs eight measured increments after two warmups
on eight host workers. The last argument selects all three material families.
Append padded slot counts to override the default size sweep.

```bash
uv run scripts/gpu_guard.py -- uv run mojo --fp-mode contract=off \
    -I "$(uv run scripts/mojo_target.py)" -I src/mojo -I src/mojo/gpu_targets/device \
    benchmark/gpu/fibers/crossover.mojo 48 8 2 8 012
```

A ratio above one favors the GPU. The full solver also pays for projection,
publication and combining material groups, and can overlap sweeps with
assembly. Check the end-to-end effect with `STRUT_GPU_FIBERS=off`, `steel`,
`auto` and `all` on the same GPU backend.

A Ryzen 7 9800X3D with eight workers and an RX 9070 XT gave these CPU/GPU
time ratios for 48 fibers per section, with 4 warmups and 12 timed increments.
The host used deferred history. Both paths used FP64 with contraction off.

| Padded slots | Steel02 | Concrete01 | Concrete02 |
| ---: | ---: | ---: | ---: |
| 262,128 | 0.91 | 0.43 | 0.41 |
| 524,256 | 0.88 | 0.60 | 0.55 |
| 1,048,560 | 0.81 | 0.63 | 0.60 |
| 2,097,120 | 1.15 | 1.47 | 0.91 |
| 4,194,288 | 1.47 | 2.84 | 1.64 |

Across widths of 16, 48, 64 and 128, all 60 cases matched all nine CPU
response terms exactly on this machine. Concrete01 at about 2 million slots
ranged from 0.95 to 1.98 across widths. The automatic policy therefore uses
a higher threshold for concrete alone. A smaller mixed section can still
benefit when the CPU is busy assembling other elements.
