# Solver council pilot

Can two solvers agree at every step, satisfy equilibrium and still get the final force wrong? In this two-bar problem, Strut and OpenSees do. Subdividing one elastic unloading step changes their final force from 5 to zero. The closed-form solution gives zero with either subdivision.

The [recorded forces](../tests/verification/council/results.csv) come from CPU runs on Linux x86-64. The table rounds values within `1e-12` of zero. Positive force means tension.

| Engine | Three steps | Same path with one extra unloading point |
| --- | --- | --- |
| Analytical solution | 11, −7, 0 | 11, 2, −7, 0 |
| Strut 0.1.4 | 11, −7, **5** | 11, 2, −7, 0 |
| OpenSees Tcl 3.8.0 (`ab407ed3`) | 11, −7, **5** | 11, 2, −7, 0 |
| [suanPan 4.4.0](https://github.com/TLCFEM/suanPan/releases/tag/suanPan-v4.4) | 11, −7, 0 | 11, 2, −7, 0 |
| [OOFEM 3.0](https://github.com/oofem/oofem/releases/tag/v3.0) | 11, −7, 0 | 11, 2, −7, 0 |
| [Kratos 10.4.4](https://github.com/KratosMultiphysics/Kratos/tree/v10.4.4) | 11, −7, 0 | 11, 2, −7, 0 |

## Why the force must return to zero

Fix the left end of two unit-length, unit-area bars in series. The middle joint is free to move axially. Prescribe the right end displacement through 0.032, −0.004 and 0.010. The second history inserts 0.014 between the first two points. Both bars have elastic modulus 1000. The right bar stays elastic. The left bar has initial yield stress 10, linear isotropic hardening modulus 100 and no kinematic hardening. Use small strains and no rate effects.

Both bars carry the same force `F`. Their total extension is `u = 2F/1000 + p`, where `p` is the plastic strain of the left bar. At the first tensile peak, `F = 10 + 100p`. Solving gives `p = 0.010` and `F = 11`. Unloading to −0.004 gives −7, inside the current yield limits of ±11. The plastic strain stays at 0.010 through the final point. All the remaining deformation there is permanent.

In the three-step run Strut and OpenSees finish with the middle joint at 0.005. The elastic bar carries 5 and the left bar balances it. The discrepancy is consistent with [Hardening retaining plastic history from a discarded trial](opensees-bugs.md#hardening-can-commit-plastic-history-from-a-rejected-trial). The separate `hardening-replaced` probe tests trial replacement directly. These bar runs did not record the internal Newton trials.

## Reproduce the comparison

After [setting up the verifier](verification.md#run-the-pilot), run the current Strut CLI and pinned Tcl engine from the repository root.

```sh
uv run scripts/run_verification.py --case hardening-two-bars
```

The verifier checks the prescribed motion, equilibrium at the free joint, each force history and the effect of inserting a step. It retains the actual Tcl and observations. The archived readings never enter a live verdict. A future correction can pass both histories without changing the archive.

To prepare standalone inputs for all five engines, choose a new output directory.

```sh
uv run python tests/verification/solver_council.py build/two-bars
```

Run the following commands in each of `build/two-bars/three` and `build/two-bars/split` for the additional engines you have installed. Set `SUANPAN_ROOT` and `OOFEM_ROOT` to the extracted release directories. Kratos uses an isolated uv environment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$SUANPAN_ROOT/suanPan.sh" -nu -nc -f two-bars.supan
LD_LIBRARY_PATH="$OOFEM_ROOT/lib" "$OOFEM_ROOT/bin/oofem" -f two-bars.in
(cd kratos && uv run --no-project --python 3.12 \
  --with kratosmultiphysics==10.4.4 \
  --with kratosstructuralmechanicsapplication==10.4.4 \
  --with kratosconstitutivelawsapplication==10.4.4 \
  python -c 'import KratosMultiphysics.ConstitutiveLawsApplication, runpy; runpy.run_module("KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis", run_name="__main__")')
```

Check that each solve completed and reached the prescribed displacements before comparing forces.

| Engine | Material mapping | Readout |
| --- | --- | --- |
| Strut and OpenSees | `Hardening 1 1000 10 100 0` | Each group of four values in `ROW` gives end displacement, joint displacement and the axial forces at the right ends of bars 1 and 2. |
| suanPan | [Bilinear1D](https://github.com/TLCFEM/suanPan/blob/suanPan-v4.4/Material/Material1D/vonMises/Bilinear1D.cpp) takes post-yield ratio `100/(1000+100)` and isotropic fraction 1. | Column two of `R3-U13.txt` and `R2-RF13.txt` gives end displacement and force. Omit the initial zero row. |
| OOFEM | [MisesMat](https://github.com/oofem/oofem/blob/v3.0/tests/sm/Mises01.in) uses `H 100` with damage disabled. | Read node 3 displacement and reaction in `two-bars.out`. The text output has limited precision. |
| Kratos | [TrussPlasticityConstitutiveLaw](https://github.com/KratosMultiphysics/Kratos/blob/v10.4.4/applications/ConstitutiveLawsApplication/custom_constitutive/small_strains/plasticity/truss_plasticity_constitutive_law.cpp) uses `HARDENING_MODULUS_1D = 100`. | Read `NODE_3.DISPLACEMENT_X` and `NODE_3.REACTION_X` in `kratos/result.json`. The run warned about populating the empty mesh properties and a deprecated framework hook. |

## What governs a check

OpenSees 3.8.0 still governs [compatibility](harness.md). For mechanics, specify the observable, governing equations, model assumptions and tolerance before looking at solver outputs. Solver agreement can corroborate that prediction. A majority cannot settle a disputed formulation. When the models cannot be matched or the evidence is ambiguous, leave the question open.

The existing unit job runs [offline controls](../tests/verification/test_solver_council.py) for the archived comparison, input generation and verdict logic. It exercises both a corrected response and a balanced response with the wrong force. Live comparisons remain opt-in. CI needs no additional solvers.

## Where to go next

1. Add one controlled change per case. For example, compare a flat and nested section under the same deformation. Report unsupported combinations explicitly. Count implementations that share the same material code as one source of evidence.
2. Record the material law, kinematics, loading and output conventions. Keep step comparisons for matched formulations. Where discretizations differ, compare the same physical quantity under refinement. Physical validation requires measurements.
3. Before proposing a departure from OpenSees, identify the first affected step, publish a reduced input and independent prediction, and show which existing histories would change. Keep the unaffected parity checks. A discrepancy here does not authorize a solver change.
4. If compatibility blocks an optimization, record the affected state and kernel in the [performance log](performance-log.md). Measure the same prescribed history and the full analysis separately. An untried idea has no measured speedup.
