# Engine comparisons

Each example runs one input on OpenSees 3.8.0 and on Strut's CPU solver and compares the recorder output. In the plots, OpenSees is the wide pale band and Strut is the thin line drawn inside it. The tables use every recorded value.

| Example | Model | Covers |
| --- | --- | --- |
| [Steel moment frame](#steel-moment-frame) | 2D frame, 35 s earthquake record | Concentrated plastic hinges, transient analysis |
| [Pile in sand](#pile-in-sand) | Beam on nonlinear springs | p-y, t-z and q-z soil springs, static load ramp |
| [RW2 concrete wall](#rw2-concrete-wall) | MVLEM wall, 16 load cycles | Cyclic concrete and steel fibers, displacement control |
| [3D RC frame](#3d-rc-frame) | 5 × 5 bays, 8 stories | 3D fiber beam-columns, 1,728 DOFs |
| [Consolidation](#one-dimensional-consolidation) | Saturated clay column | u-p elements, pore pressure, multi-yield soil |
| [Shell strip](#shell-strip-rolled-into-a-ring) | Cantilever strip under end moment | Corotational shells, large rotation |
| [Mega-tall building](#mega-tall-building) | 162,624 DOFs | Published timings only |

Runtimes are in [Runtime](#runtime).

## Steel moment frame

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/examples/frame-dark.png">
  <img alt="Two-story steel frame with a leaning column, first-story drift over 35 seconds, and moment against rotation at the left end of the lower beam. Strut's line runs inside the OpenSees band." src="images/examples/frame.png">
</picture>

Source: [Laura Eads's OpenSees example](https://opensees.berkeley.edu/wiki/index.php/Dynamic_Analysis_of_2-Story_Moment_Frame). Inputs: [model and record](../tests/fixtures/opensees/OpenSeesExamplesPractical/dynamic_analysis_of_2_story_moment_frame).

The frame is one 30 ft bay, two stories tall. A leaning column carries gravity load. Rotational springs at the beam and column ends hold the inelastic deformation. The input is the 1994 Northridge Canoga Park record, followed by 10 s of free vibration. The analysis step is 1 ms.

| Demand | OpenSees | Strut | Largest difference in the history |
| --- | ---: | ---: | ---: |
| Peak first-story drift | 1.39536% | 1.39536% | 1.76 × 10⁻¹² % |
| Peak second-story drift | 1.36688% | 1.36688% | 2.18 × 10⁻¹² % |
| Peak roof displacement | 4.46148 in | 4.46148 in | 5.60 × 10⁻¹² in |
| Peak base shear | 338.990 kip | 338.990 kip | 6.87 × 10⁻¹⁰ kip |
| Peak hinge moment | 930.181 kip·ft | 930.181 kip·ft | 2.07 × 10⁻⁹ kip·ft |

First-story drift peaks at 9.042 s. At the end of the record the first story keeps 0.513% residual drift and the roof is displaced 1.518 in. The lower-beam hinge reaches its yield plateau in both directions.

Both engines run the same staged fixture. It turns off the display, raises recorder precision, and selects a pivoting solver for the eigenvalue analysis used for damping. Base shear is the sum of the three horizontal support reactions. Case: [manifest](../tests/validation/opensees_example_mrf_dynamic_concentrated/direct_tcl_case.json), [fixture preparation](../scripts/direct_tcl_support.py).

## Pile in sand

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/examples/pile-dark.png">
  <img alt="Pile with soil springs and its deflected shape, head load against head displacement, and bending moment against depth at full load." src="images/examples/pile.png">
</picture>

Source: [University of Washington example](https://opensees.berkeley.edu/wiki/index.php?title=Laterally-Loaded_Pile_Foundation). Inputs: [model and soil parameters](../tests/fixtures/opensees/OpenSeesExamplesPractical/laterally_loaded_pile_foundation).

The pile is 1 m in diameter, with 20 m embedded and 1 m above grade. It has 84 beam elements on nonlinear soil springs. The head load rises to 3.5 MN. Both engines record 21 states along the ramp.

| Demand | OpenSees | Strut | Largest difference over the recorded states |
| --- | ---: | ---: | ---: |
| Head displacement at full load | 468.616 mm | 468.616 mm | 9.44 × 10⁻¹³ mm |
| Largest bending moment | 15.9540 MN·m | 15.9540 MN·m | 1.07 × 10⁻¹¹ MN·m |
| Depth of that moment | 5.25 m | 5.25 m | — |

The secant stiffness of the head falls from 67.5 MN/m at the first recorded load to 7.47 MN/m at full load. The moment profile uses the moment about global y at each element's lower end. Case: [manifest](../tests/validation/opensees_example_laterally_loaded_pile_foundation/direct_tcl_case.json).

## RW2 concrete wall

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/examples/wall-dark.png">
  <img alt="RW2 wall elevation with its fiber strips, base shear against top drift for 16 cycles, and Strut minus OpenSees base shear at every recorder row." src="images/examples/wall.png">
</picture>

Source: [MVLEM model of the RW2 specimen](https://opensees.ist.berkeley.edu/wiki/index.php?title=MVLEM_-_Multiple-Vertical-Line-Element-Model_for_RC_Walls), tested by Thomsen and Wallace. Inputs: [published Tcl](../tests/fixtures/opensees/OpenSeesWallExamples/MVLEM_RW2).

The wall is 48 in wide, 4 in thick and 144 in tall, split into 16 MVLEM elements. It carries 85 kip of axial load. The top is then pushed through two cycles at each of eight drift levels, up to ±2.830 in (±1.9653% drift). The curves are model predictions, not test data.

| Quantity over the full protocol | OpenSees | Strut |
| --- | ---: | ---: |
| Largest positive base shear | 34.3132 kip | 34.3121 kip |
| Largest negative base shear | −34.2377 kip | −34.2331 kip |
| Lateral work | 594.734 kip·in | 594.729 kip·in |
| Recorder rows, gravity included | 70,258 | 70,258 |

This is the only example where the engines differ by more than rounding. The largest difference at a single step is 0.0599 kip, 0.174% of the OpenSees peak, at row 59,699 and +0.528% drift. Before row 34,000 the difference stays below 0.0031 kip. Lateral work is the trapezoidal integral of base shear over top displacement along the whole path.

The run uses the published convergence tolerance, skips the driver's zero-length steps, and records top displacement and global element forces at 17 digits on both engines. The short validation case checks the first drift level at a tighter tolerance. At that tolerance across all eight levels, OpenSees ran out of retries at −0.030 in and Strut stopped on nonconvergence. Runner: [wall.py](../scripts/docs/example_gallery/wall.py). Case: [short validation manifest](../tests/validation/opensees_wall_mvlem_rw2/direct_tcl_case.json).

## 3D RC frame

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/examples/frame3d-dark.png">
  <img alt="Wireframe of a 5 by 5 bay, 8-story frame with the recorded corner column highlighted, roof displacement at that corner over 4 seconds, and peak story drift by story." src="images/examples/frame3d.png">
</picture>

Source: the synthetic `rc_frame3d` family from [gen_synthetic_case.py](../scripts/gen_synthetic_case.py), the same generator as the `rc_frame3d_force_5x5x8` [benchmark](../benchmark/README.md). Runner: [frame3d.py](../scripts/docs/example_gallery/frame3d.py).

The frame has 5 × 5 bays at 24 ft and 8 stories at 12 ft: 324 nodes, 768 `forceBeamColumn3d` elements and 1,728 free DOFs. Every member has a reinforced-concrete fiber section with `Concrete02` and `Steel02`. Gravity is applied in 10 static steps. A synthetic ground motion then shakes the frame along x for 400 steps of 0.01 s. The motion sums 1.1 Hz and 3.7 Hz sine waves under a smooth envelope, with a 0.4 g amplitude factor. The generator fits the motion to the step count, so the 40-step benchmark case shakes for 0.4 s and this run shakes for 4 s. The case is converted to Tcl once and both engines run that Tcl.

| Response | OpenSees | Strut | Largest difference in the history |
| --- | ---: | ---: | ---: |
| Peak corner roof displacement | 1.80316 in | 1.80316 in | 1.81 × 10⁻⁷ in |
| Peak base shear | 1,582.64 kip | 1,582.64 kip | 9.61 × 10⁻⁴ kip |

The corner roof displacement peaks at 2.08 s. The largest story drift at the corner column line is 0.232%, in the third story.

## One-dimensional consolidation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/examples/consolidation-dark.png">
  <img alt="Saturated soil column under a surface load, pore pressure against depth at 1, 20, 50 and 200 seconds, and surface settlement against time on a log scale." src="images/examples/consolidation.png">
</picture>

Source: [One-dimensional Consolidation](https://opensees.berkeley.edu/wiki/index.php/One-dimensional_Consolidation), Christopher McGann and Pedro Arduino. Inputs: [model](../tests/fixtures/opensees/OpenSeesExamplesPractical/one_dimensional_consolidation).

A 10 m column of saturated clay is modeled with ten 1 m `9_4_QuadUP` elements, which carry displacement and pore pressure. The soil is `PressureIndependMultiYield`. Water drains only at the surface. After gravity, a 1,000 kN load is applied to the 1 m wide surface and held for 200 s in 800 transient steps.

| Response | OpenSees | Strut | Largest difference in the history |
| --- | ---: | ---: | ---: |
| Peak pore pressure | 613.964 kPa | 613.964 kPa | 1.21 × 10⁻⁴ kPa |
| Final surface settlement | 16.6851 mm | 16.6851 mm | 2.65 × 10⁻⁷ mm |

Excess pore pressure at the base peaks at 516 kPa at 0.5 s and falls to 0.25 kPa by 200 s. The surface settles 9.80 mm in the first second, 12.3 mm by 10 s and 15.8 mm by 50 s. The plotted pore pressure includes the hydrostatic part. Case: [manifest](../tests/validation/opensees_example_one_dimensional_consolidation/direct_tcl_case.json).

## Shell strip rolled into a ring

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/examples/shell-dark.png">
  <img alt="A flat shell strip curling into a closed ring under increasing end moment, and the free-end displacement against moment compared with the closed-form solution." src="images/examples/shell.png">
</picture>

Source: [STAIRlab gallery ShellCircle](https://github.com/peer-open-source/opensees-gallery/blob/fd3958fde8a3d0a350321b3fbdd3f415ee16e2a2/content/en/examples/ShellCircle/circle.tcl). Runner: [shell.py](../scripts/docs/example_gallery/shell.py).

A cantilever strip, 20 long, 1 wide and 1 thick, is meshed with 20 corotational `ASDShellQ4` elements. A moment at the free end grows in 40 load steps. The moment M = 2πEI/L bends the strip into a closed ring. The script applies twice that, so the strip wraps around twice. The published script has no recorders. The runner adds one that records every node at every step, in both engines.

| Response | OpenSees | Strut | Largest difference in the history |
| --- | ---: | ---: | ---: |
| Free-end rotation at full load | 12.5664 rad | 12.5664 rad | 6.24 × 10⁻¹¹ rad |
| Largest nodal displacement | 24.3335 | 24.3335 | 2.78 × 10⁻¹⁰ |

The end rotation reaches 4π. At M and at 2M the free end returns to the clamped edge, as the closed-form solution predicts. The dashed curves in the right panel are that solution, u/L = sin θ/θ − 1 and w/L = (1 − cos θ)/θ with θ = ML/EI.

## Mega-tall building

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/examples/megatall-dark.png">
  <img alt="Wireframe of the 606 m tower and a comparison of 40-step wall times for OpenSees and Strut on one and eight CPU threads, and Strut Hybrid (8 cores + GPU, experimental). The linked report gives the values." src="images/examples/megatall.png">
</picture>

Source: Model 1 of the [OpenSees mega-tall building benchmark](https://opensees.berkeley.edu/wiki/index.php/Mega-Tall_Building_Benchmark_Models). Strut rebuilds it locally with the [mega-tall model generator](../scripts/megatall_recon/README.md). The model has 27,220 nodes, 50,350 elements and 162,624 free DOFs.

The [benchmark report](benchmark-opensees-examples.md#megatall_model1_40steps) gives median wall times over three runs of 10 gravity steps and 30 earthquake steps. We tuned the original input for OpenSees, using UmfPack and Plain on one core and [patched OpenSeesSP with Mumps and RCM](../benchmark/README.md#openseessp-on-megatall) on eight MPI ranks. Strut kept the original solver and numbering. SP timing includes reconstruction of story displacements and drifts from grouped node output. The experimental hybrid run used eight CPU workers for both assembly and factorization, plus a Radeon RX 9070 XT. In a separate [30-step agreement check](../benchmark/README.md#do-the-large-models-match-opensees) at a tight tolerance, the worst story-displacement, drift and reaction difference is 4 × 10⁻⁶ of the peak.

## Runtime

Each time is the median of three runs after one warmup, with the range in brackets. The clock covers process launch, Tcl interpretation, analysis and recorder output. Each engine uses one CPU thread. Fixture preparation, compilation and plotting are not timed. The runs used OpenSees 3.8.0 and Strut at `b3938d62` on a Ryzen 7 9800X3D under Linux.

| Model | OpenSees (s) | Strut (s) |
| --- | ---: | ---: |
| Steel frame, full record | 2.422 [2.408–2.455] | 0.872 [0.869–0.875] |
| Pile, full load ramp | 0.298 [0.298–0.300] | 0.215 [0.213–0.216] |
| RW2 wall, full cyclic protocol | 14.264 [14.208–14.278] | 19.580 [19.576–19.631] |
| 3D RC frame, 400 steps | 42.672 [42.645–42.743] | 4.843 [4.792–4.851] |
| Consolidation, 800 steps | 0.638 [0.636–0.639] | 0.239 [0.239–0.240] |
| Shell strip, 40 steps | 0.145 [0.144–0.145] | 0.060 [0.060–0.060] |

Strut was faster on five models. OpenSees was faster on the RW2 wall, by 5.3 s. The frame, pile and consolidation keep their fixture recorders and were timed with the wall-time mode of `run_benchmarks.py`. The wall, 3D frame and shell record only the responses plotted here and were timed by their runners.

## Reproduce

From the repository root on Linux:

```sh
uv sync --locked --managed-python
uv run scripts/setup_reference_data.py install --fixtures-only
uv run scripts/setup_opensees.py install
uv run python scripts/build_mojo_solver.py
export STRUT_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell

frame=opensees_example_mrf_dynamic_concentrated
pile=opensees_example_laterally_loaded_pile_foundation
soil=opensees_example_one_dimensional_consolidation
for model in "$frame" "$pile" "$soil"; do
    STRUT_REFRESH_REFERENCE=1 uv run scripts/run_case.py "tests/validation/$model/direct_tcl_case.json"
done
for runner in wall frame3d shell; do
    uv run "scripts/docs/example_gallery/$runner.py" --warmup 1 --repeat 3
done
uv run scripts/docs/plot_engine_examples.py
uv run scripts/run_benchmarks.py --engine both --cases "$frame" --cases "$pile" \
    --cases "$soil" --warmup 1 --repeat 3 --output-root build/gallery-times
```

`run_case.py` checks the frame, pile and consolidation histories against tolerance. The runners in `scripts/docs/example_gallery/` check completion and row counts, time both engines, and save the histories under `build/example-gallery/`. The plotting script writes every figure in light and dark versions, plus the README teasers, and prints the statistics quoted above. The first plot also builds the mega-tall geometry, which needs the compiled solver.
