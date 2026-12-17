# Layered shell crossover

The benchmark uses two representative MegaTall sections and a synthetic
cyclic strain history. In 16,616 four-point elements it uses the model's
layer count distribution, with 1,360 eighteen-layer shells and 15,256
sixteen-layer shells. This gives 797,568 ConcreteS and 276,736 Steel02
points. It checks cracking, rebar reversal and rejected trials.

Run from the repository root with the GPU dependencies installed.

```bash
uv run scripts/gpu_guard.py -- uv run mojo --fp-mode contract=off \
  -I "$(uv run scripts/mojo_target.py)" -I src/mojo -I src/mojo/gpu_targets/device \
  benchmark/gpu/shells/crossover.mojo 16 4 8 4 4096 16384 33232 66464 132928 265856
```

The first four arguments are timed steps, warmups, CPU workers and Gauss
points per element. The rest are total Gauss point counts. Each row reports
mean milliseconds per increment. The ratio divides CPU time by GPU time for
one trial and commit, including transfers and synchronization. A repeated
trial measures each transfer separately, outside the total. The CPU trial
also writes the 33 terms to a comparison buffer.

All 33 terms must agree within `1e-9` of the point's largest stress or tangent
magnitude in the corresponding group. The stress scale has a floor of the
tangent scale times one microstrain. The benchmark excludes setup, computing
strains from displacements and global matrix assembly. For an end-to-end
comparison use the same JSON input with `STRUT_GPU_SHELLS=0` and
`STRUT_GPU_SHELLS=1` and compare the full recorder histories.
