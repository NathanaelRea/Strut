# GPU targets

Both directories provide a package named `strut_gpu` with the same interface.
The build puts exactly one of them on the include path, so the CPU solver
never imports the MAX GPU APIs:

- `host/` is the default. It reports that the executable has no GPU target.
- `device/` holds the kernels. `scripts/build_mojo_solver.py --gpu` selects it,
  and it needs the optional MAX dependency (`uv sync --group gpu`).

`scripts/mojo_target.py` (`mojo_include_args`) chooses the directory for every
build and test.
