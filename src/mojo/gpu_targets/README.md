# GPU targets

Both directories provide a package named `strut_gpu` with the same interface.
The build puts exactly one of them on the include path, so the CPU solver
never imports the MAX GPU APIs.

- `host/` is the default. Source builds reject explicit GPU requests.
  Wheel builds set `STRUT_GPU_PLUGIN_BUILD=1` to enable the lazy host bindings.
- `device/` holds the kernels. The wheel stages these files and their small
  dependency set as source. The installed launcher builds `plugin.mojo` into a
  shared library on first GPU use. For direct development builds,
  `scripts/build_mojo_solver.py --gpu` links the kernels into the executable
  and needs the optional MAX dependency (`uv sync --group gpu`).

The plugin and host share `gpu_plugin_api.mojo` and the same pinned Mojo
compiler. Keep the compiler pins in the build group and GPU helper aligned.
Change the exported symbol version on incompatible interface changes.
Both runtimes must resolve the same wheel-private Mojo libraries. The
plugin owns all pinned allocations until its session closes.

After building and installing a wheel with the GPU extra, run the live
Tcl and Python checks from the repository root.

```bash
uv run scripts/gpu_guard.py -- /path/to/venv/bin/python scripts/release/smoke_gpu.py
```
