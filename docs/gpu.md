# GPU backend

The GPU backend is a work in progress. Start with the CPU for general analyses.

The default, `--backend cpu`, and `--backend auto` both select the CPU. The experimental `--backend gpu` runs symmetric sparse LDLᵀ factorization on the GPU; assembly and triangular solves stay on the CPU. It needs at least 256 free DOFs and `SparseSYM`, `SuperLU`, or `UmfPack` with a symmetric matrix, and fails with a backend error rather than falling back. `--explain-backend` reports the selection and the number of GPU factorizations.

```bash
uv sync --group gpu                                   # MAX GPU APIs (opt-in)
uv run python scripts/build_mojo_solver.py --gpu      # builds build/strut/strut_gpu
uv run python scripts/run_strut_case.py --input model.json --output out-gpu \
    --backend gpu --explain-backend
```

Try it when sparse factorization dominates your CPU run, and time both backends: on the RX 9070 XT the mega-tall analysis is still faster on eight CPU threads. Regular plane-strain grids and batched material updates are where the GPU wins. See [When the GPU helps](../benchmark/README.md#when-the-gpu-helps). Mojo builds the kernels for the AMD or NVIDIA GPU it detects; set `HIP_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES` before building and running.

If the GPU also drives your display, run GPU jobs through `scripts/gpu_guard.py` (`run_strut_case.py --backend gpu` does this already). To pass a JSON file directly to the solver, run `uv run scripts/gpu_guard.py -- build/strut/strut_gpu model.json --backend gpu`. Unguarded, MAX reserves 90% of free VRAM and can crash the desktop.
