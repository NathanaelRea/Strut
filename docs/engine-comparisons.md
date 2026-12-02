# Three models, two engines

How much does a steel frame drift during an earthquake? Where does a laterally loaded pile develop its largest bending moment? Do both engines trace the same force–drift loop through repeated load reversals? Each example below runs a published OpenSees Tcl model on OpenSees 3.8.0 and Strut CPU. Solid blue and dashed orange trace the respective recorder outputs.

| Model | Load history completed by both engines | Quantity to inspect |
| --- | --- | --- |
| [Steel moment frame](#steel-moment-frame) | 34.95 s at a 1 ms analysis step | Peak and remaining story drift, beam hinge rotation |
| [Pile in sand](#pile-in-sand) | 201 static increments, 21 recorded states | Head deflection, bending demand below grade |
| [RW2 concrete wall](#rw2-concrete-wall) | Gravity and 16 cycles, 70,258 recorded states | Force–drift loops, accumulated work, largest force difference |

## Steel moment frame

![Frame and leaning column, first-story drift through shaking and free decay, and moment–rotation loops for the left end of the lower beam.](images/examples/frame.png)

The 1994 Northridge earthquake's Canoga Park record drives a 30 ft steel bay. A leaning column carries gravity load and follows the frame laterally. Rotational springs at the beam and column ends concentrate the inelastic deformation. The shaded interval shows the ten seconds of free vibration following the nominal record duration. [Laura Eads's OpenSees example](https://opensees.berkeley.edu/wiki/index.php/Dynamic_Analysis_of_2-Story_Moment_Frame) · [Model and input record](../tests/fixtures/opensees/OpenSeesExamplesPractical/dynamic_analysis_of_2_story_moment_frame)

| Demand | OpenSees | Strut | Largest absolute difference anywhere in the history |
| --- | ---: | ---: | ---: |
| Peak absolute first-story drift | 1.39536% | 1.39536% | 1.12 × 10⁻¹² percentage points |
| Peak absolute second-story drift | 1.36688% | 1.36688% | 1.39 × 10⁻¹² percentage points |
| Peak absolute roof displacement | 4.46148 in | 4.46148 in | 3.37 × 10⁻¹² in |
| Peak absolute horizontal base reaction | 338.990 kip | 338.990 kip | 5.48 × 10⁻¹⁰ kip |

The first story reached its largest drift at **9.042 s**. At the last recorded step it still had **0.513% drift**, with the roof displaced **1.518 in**. The hinge loop shows why a comparison of peak roof displacement alone would miss something important. The lower beam repeatedly changes rotation while its end moment remains near the positive or negative yield plateau.

Both engines ran the same staged fixture. It disables the display, increases recorder precision and selects a pivoting system before the eigenvalue calculation used for damping. Base reaction sums the three recorded horizontal support reactions. [Case manifest](../tests/validation/opensees_example_mrf_dynamic_concentrated/direct_tcl_case.json) · [Fixture preparation](../scripts/direct_tcl_support.py)

## Pile in sand

![Pile and its deflected centerline at eight times horizontal scale, applied head load versus head displacement, and signed bending moment down the pile at full load.](images/examples/pile.png)

A 1 m diameter pile extends 20 m below grade and 1 m above it. The model uses 84 beam elements and nonlinear soil springs. The head load increases to 3.5 MN. Both engines recorded the same 21 sampled states across the load ramp. [University of Washington example](https://opensees.berkeley.edu/wiki/index.php?title=Laterally-Loaded_Pile_Foundation) · [Model and soil parameters](../tests/fixtures/opensees/OpenSeesExamplesPractical/laterally_loaded_pile_foundation)

| Demand | OpenSees | Strut | Largest absolute difference over sampled states |
| --- | ---: | ---: | ---: |
| Head deflection at full load | 468.616 mm | 468.616 mm | 9.44 × 10⁻¹³ mm |
| Largest absolute i-end moment | 15.9540 MN·m | 15.9540 MN·m | 1.08 × 10⁻¹¹ MN·m |
| Depth of that moment at full load | 5.25 m | 5.25 m | — |

The head load divided by head displacement falls from **67.5 MN/m** at the first recorded load to **7.47 MN/m** at full load. The moment profile places the largest demand **5.25 m below grade**. The profile uses the signed global-y moment at each element's lower end. [Case manifest](../tests/validation/opensees_example_laterally_loaded_pile_foundation/direct_tcl_case.json)

## RW2 concrete wall

![Elevation and vertical fibers of the RW2 wall, base shear versus top drift for sixteen cycles, and a separate plot of the signed force difference at every committed state.](images/examples/wall.png)

This 48 in wide, 4 in thick wall represents the RW2 specimen tested by Thomsen and Wallace. Sixteen MVLEM elements divide its 144 in height. After applying 85 kip of compression, the driver reverses top displacement twice at each of eight drift levels. The plot covers the full sequence through **±2.830 in**, or **±1.9653% drift**. The curves here are numerical predictions. The original study also compares its model to measured specimen response. [RW2 model and experimental comparison](https://opensees.ist.berkeley.edu/wiki/index.php?title=MVLEM_-_Multiple-Vertical-Line-Element-Model_for_RC_Walls) · [Published Tcl inputs](../tests/fixtures/opensees/OpenSeesWallExamples/MVLEM_RW2)

| Quantity over the full protocol | OpenSees | Strut |
| --- | ---: | ---: |
| Maximum positive lateral resistance | 34.3132 kip | 34.3121 kip |
| Most negative lateral resistance | −34.2377 kip | −34.2331 kip |
| Net lateral work over the loading path | 594.734 kip·in | 594.729 kip·in |
| Recorder rows including gravity | 70,258 | 70,258 |

Peak strength alone understates the difference. The largest same-step shear difference is **0.05986 kip**, or **0.174%** of the OpenSees absolute peak. It occurs on recorder row **59,699** at **+0.5285% drift**, while the peak strengths differ by about 0.0012 kip. The right-hand plot makes that difference visible. Lateral work is the signed trapezoidal integral of resisting force against top displacement along the recorded path.

The full run uses the published convergence tolerance, skips duplicate zero-increment targets, and records top displacement and global element forces at 17-digit precision on both engines. Applying the short validation fixture's tighter tolerance to all eight levels is a different test. In that trial OpenSees exhausted its retry sequence at a top displacement of −0.030 in and Strut's batch displacement-control analysis aborted on nonconvergence. The short fixture checks both cycles at the first level under the tighter tolerance. [Full-run preparation](../scripts/example_gallery/wall.py) · [Short validation case](../tests/validation/opensees_wall_mvlem_rw2/direct_tcl_case.json)

## Runtime with recorders enabled

Wall times below cover process launch, Tcl interpretation, analysis and recorder output. Each entry is the median of three measured runs after one warmup, with the observed range in brackets. Fixture preparation, compilation and plotting are outside the clock. The runs used one CPU thread per engine on a Ryzen 7 9800X3D under Linux, with OpenSees 3.8.0 and Strut revision `c7a3df51`.

| Model | OpenSees, seconds | Strut, seconds |
| --- | ---: | ---: |
| Steel frame, full transient | 2.427 [2.418–2.455] | 1.017 [1.009–1.038] |
| Pile, full static ramp | 0.302 [0.299–0.303] | 0.159 [0.158–0.160] |
| RW2 wall, full cyclic protocol | 14.438 [14.383–14.508] | 19.989 [19.747–20.047] |

Strut finished the frame and pile sooner. OpenSees finished the full cyclic wall about 5.55 s sooner. The frame and pile keep their fixture recorders enabled. The wall retains two recorder commands for the global responses compared here. The host reported foreground activity during the frame and pile benchmark batch. These are observed workstation timings; the commands below let you repeat them on your hardware.

## Reproduce the comparisons

From the repository root on Linux, install the pinned reference binary and inputs, then build Strut. The commands below use one CPU thread per engine.

```sh
uv sync --locked --managed-python
uv run scripts/setup_reference_data.py install --fixtures-only
uv run scripts/setup_opensees.py install
uv run python scripts/build_mojo_solver.py
export STRUT_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell

frame=opensees_example_mrf_dynamic_concentrated
pile=opensees_example_laterally_loaded_pile_foundation
for model in "$frame" "$pile"; do
    STRUT_REFRESH_REFERENCE=1 uv run scripts/run_case.py "tests/validation/$model/direct_tcl_case.json"
done
uv run scripts/example_gallery/wall.py --warmup 1 --repeat 3
uv run scripts/plot_engine_examples.py
uv run scripts/run_benchmarks.py --engine both --e2e --cases "$frame" --cases "$pile" \
    --warmup 1 --repeat 3 --output-root build/gallery-times
```

The parity runner checks the frame and pile recorder histories before returning. The wall runner verifies completion and row counts and writes the two full-resolution displacement and shear histories under `build/example-gallery/rw2`. The plotting script prints the peak magnitudes and maximum pointwise differences used above. [Plot generation](../scripts/plot_engine_examples.py) · [Benchmark methodology](../benchmark/README.md)
