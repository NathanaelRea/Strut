# Synthetic Ex3 cantilever force parity

The pinned Ex3 cantilever can give very close displacements while failing the
force comparison near the free end. Both engines read the same file in each
run. Keep the usual force tolerances when investigating this case.

## Resolution

The local machine lacked ARPACK. Strut fell back to a dense eigensolver,
while OpenSees used generalized shift-invert ARPACK. The parity environment
now supplies the locked non-MPI ARPACK 3.9.1 library alongside the pinned
OpenBLAS. The OpenSees executable, model, damping calculation and tolerances
are unchanged.

With this environment, both engines printed the first eigenvalue as
`31.199813827140172` and the damping coefficient as `0.007161170106059509`.
All 12 runs passed. Every recorded element and section force matched at
recorder precision. The largest remaining absolute differences were 8.48e-22
or less for drift and 4.64e-12 or less for plastic rotation. The standalone
solver still uses the native fallback when ARPACK is unavailable.

## Reproduce the sweep

```sh
uv run scripts/setup_opensees.py install
uv run scripts/setup_superlu.py
for model in clough-penzien rdk2008 continuous
do
  uv run scripts/sweep_synthetic_parity.py \
    opensees_example_ex3_canti2d_analyze_dynamic_eq_uniform \
    --model "$model" --seeds 1-3,42 --work-dir "build/probe/$model"
done
```

Use the actual OpenSees binary in `OPENSEES_BIN`. The parity runner looks for
linear algebra libraries relative to the executable. A logging wrapper in the
run directory changes this lookup. The sweep captures both console streams via
`STRUT_OPENSEES_CONSOLE_LOG` instead.

## Original results without ARPACK

On the original local CPU build with OpenSees 3.8.0, all 12 runs finished. Seven failed
parity. The failing seeds were 1, 3 and 42 for Clough-Penzien, 2 and 42 for
RDK2008, and 1 and 2 for continuous motion. In scratch copies, replacing just
the Concrete02 definition with `uniaxialMaterial Elastic $IDconcU $Ec` made
all 12 pass. This changes the model and serves only as a sensitivity check.

## Trace the first difference

In a scratch copy of `Ex3.Canti2D.analyze.Dynamic.EQ.Uniform.tcl`, print the
first eigenvalue and the committed-stiffness Rayleigh coefficient immediately
before the `rayleigh` command.

```tcl
puts [format "%.17g %.17g" $lambda $betaKcomm]
```

For continuous seed 1, OpenSees printed `31.199813827140172` and
`0.007161170106059509`. Strut printed `31.199813827140165` and
`0.0071611701060595098`. The damping coefficients are adjacent doubles.
Horizontal displacement already differed by about 2e-25 on the first dynamic
step.

To trace concrete at the free end, add these recorders after gravity in the
scratch model. The original [tip deformation recorder](../opensees-bugs.md#ex3-cantilever-records-base-deformation-under-the-tip-filename)
selects section 1.

```tcl
for {set i 0} {$i < 16} {incr i} {
    set y [expr {-28.125 + 3.75 * $i}]
    recorder Element -file $dataDir/Fib$i.out -precision 17 -time -ele 1 section 5 fiber $y 0 1 stressStrain
}
```

For seed 1 the first disagreement over whether the absolute committed strain
increment was below machine epsilon occurred at dynamic step 280, at
`y = 16.875`. OpenSees recorded a change of -2.220175e-16 and unchanged
stress. Strut recorded -2.220988e-16 and a stress change of -5.922485e-13.
For seed 2 the first disagreement occurred at step 260 with the engines on
opposite sides of the threshold in the other order.

These committed observations are consistent with the
[Concrete02 early return](../opensees-bugs.md#concrete02-can-retain-response-from-an-earlier-trial-near-committed-strain).
They do not capture every intermediate Newton trial. For seed 1 the tip
section moment differed by 1.334e-7 at recorder row 300 and the element end
moment by 1.968e-7 at row 337. Those recorder rows include ten gravity steps.

## Isolate the damping coefficient

Repeat the sweep twice in scratch copies, keeping the eigenvalue computation
in place. Replace only the expression assigning `betaKcomm` with the literal
`0.007161170106059509` in both engines for the first sweep and
`0.0071611701060595098` in both for the second.

All 24 comparisons passed. At every row the six element force components
matched exactly at recorder precision. With the OpenSees coefficient both
engines reproduced the original OpenSees forces. With the Strut coefficient
both reproduced the original Strut forces. This isolates the trigger to the
eigenvalue-derived damping coefficient for these runs. Concrete02 amplifies
the difference. Restoring ARPACK removes the difference without overriding damping.

Keep the computed damping in the pinned example. Hard-coding either value
would hide the sensitivity and break the dependence on model stiffness.
