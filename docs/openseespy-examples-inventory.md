# OpenSeesPy documentation examples

This inventory covers all 55 Python files under `pyExamples/` at OpenSeesPyDoc
commit `ce0d8f1ded3c722119c44d5b3a2073c9dce47828`. Reference setup pins the
archive SHA-256 to `d5f05d59f675dc7fe5d6969975e77059c4c64ba5de90760c4f27d267bb8b9f04`.
The oracle uses OpenSeesPy 3.8.0.0, engine 3.8.0.
Wheel behavior that the cases reproduce is recorded in
[openseespy-bugs.md](openseespy-bugs.md).
[Upstream example directory](https://github.com/zhuminjie/OpenSeesPyDoc/tree/ce0d8f1ded3c722119c44d5b3a2073c9dce47828/pyExamples)

The default suite has 16 passing examples and 13 strict expected failures.
Eleven scripts cannot exercise their intended analysis on the pinned serial
backend as published. Ten cases are opt-in, and five files are imported helpers
or constants. The separate 27-case Strut corpus has 26 passing cases and one
strict expected failure.

## Running the examples

```sh
uv run scripts/setup_reference_data.py install --fixtures-only
STRUT_MOJO_ASSERT=safe uv run python scripts/build_mojo_solver.py --python
STRUT_MOJO_ASSERT=safe uv run pytest -q -rxXs tests/validation/test_openseespy_parity.py
STRUT_MOJO_ASSERT=safe STRUT_RUN_ALL_CASES=1 uv run pytest -q -rxXs \
    tests/validation/test_openseespy_parity.py -k doc_nonlinear_mdof
```

`run_tests.py --all` sets the same `STRUT_RUN_ALL_CASES` switch as the Tcl
suite. Opt-in cases record a fresh OpenSeesPy reference in a temporary
directory, with a 180-second limit for the native run. By default, the suite
compares the applicable 29 cases against committed traces and outputs.

## Harness adaptations

- The harness copies the script's directory into a temporary workspace, runs
  the original script bytes as `__main__`, and redirects both OpenSees import
  forms to the recording proxy. Imported sibling scripts use the same proxy.
  The recorder comparison collects new or rewritten files and preserves their
  relative paths. Relative paths beginning with `./` resolve to the same file.
- The Example2b–4 drivers and two gravity scripts contain the author's
  absolute Windows directory. The harness redirects that directory to the
  workspace and creates the corresponding relative recorder directories.
  For Example4a it copies the published `H-E12140.AT2` to the lowercase
  extension requested by the script. The other earthquake drivers, the RC
  frame, and other transient scripts use their published sibling inputs.
- Matplotlib uses the Agg backend. Saving and displaying figures are
  suppressed. The nonlinear MDOF example's separate graph module is stubbed
  after the script loads the numerical results. The old Get_Rendering and
  ops_vis display and animation calls are stubbed, including the rendering-only
  ODB and diagram title extrema. The quad example uses opsvis 0.94.9 to
  compute stress and interpolation data with rendering disabled.
- The free-field script uses the retired `np.int` and `np.float` aliases.
  The harness extracts scalar or single-entry arrays before applying Python's
  integer and float conversions. The SDOF script finds the published local
  ground motion and never reaches its network fallback.
- The RotD probe stages both the original motion files and the paths computed
  by its Windows-style filenames. It supplies the unused IPython import and
  the retired Matplotlib warning-class alias. The stock script still fails
  inside the OpenSees `filter` command. No scalar conversion is applied to
  the list returned by `eigen(1)` in the older earthquake scripts.

## Examples

Paths are relative to `pyExamples/`. A strict xfail identifies the first
confirmed Strut discrepancy. The opt-in cases can also hit the pinned
wheel's time limit before Strut parity can be evaluated.

| Published file | Case | Status |
| --- | --- | --- |
| `3DFrame_Rendering.py` | `doc_3dframe_rendering` | Passing. |
| `beamThermal.py` | `doc_beamthermal` | Strict xfail. First heated displacement differs, 0.0005634 versus 0.000560568844. |
| `Canti2DEQ.py` | `doc_canti2deq` | Passing. |
| `CantileverSensitivity2D_v1.py` | `doc_cantileversensitivity2d_v1` | Strict xfail. The W-section fiber discretization is rejected. The sensitivity commands are also missing. |
| `dambreak-bg.py` | `doc_dambreak_bg` | Opt-in. PFEM remeshing and VTK output exceeded the 60-second default limit. Strut xfail. BgPVD recorder, PFEM analysis, mesh, and remesh are unsupported. |
| `dambreak.py` | `doc_dambreak` | Opt-in. PFEM remeshing and VTK output exceeded the 60-second default limit. Strut xfail. PVD recorder, PFEM analysis, mesh, and remesh are unsupported. |
| `dambreak3D.py` | `doc_dambreak3d` | Opt-in. 3D PFEM remeshing and VTK output exceeded the 60-second default limit. Strut xfail. BgPVD recorder, PFEM analysis, mesh, and remesh are unsupported. |
| `demo_cantilever_3el_3d.py` | `doc_demo_cantilever_3el_3d` | Passing. |
| `demo_plot_fiber_section.py` | `doc_demo_plot_fiber_section` | Passing. |
| `demo_portal_frame.py` | `doc_demo_portal_frame` | Strict xfail. printModel is unsupported. |
| `demo_portal_frame_time_history_anim.py` | `doc_demo_portal_frame_time_history_anim` | Passing. |
| `demo_quads_4x4.py` | `doc_demo_quads_4x4` | Strict xfail. eleResponse('stress') returns an empty list and the quad postprocessor cannot construct nodal stresses. |
| `EarthquakeExamples/Example1b/Example1b.py` | `doc_example1b` | Strict xfail. A free-node horizontal displacement rounds to 0.00115310 in OpenSeesPy and 0.00115311 in Strut at step 735. |
| `EarthquakeExamples/Example2a/Example2a.py` | `doc_example2a` | Passing. |
| `EarthquakeExamples/Example2b/Example2b.py` | `doc_example2b` | Skipped. math.pow() receives the list returned by eigen(1). |
| `EarthquakeExamples/Example2c/Example2c.py` | `doc_example2c` | Skipped. math.pow() receives the list returned by eigen(1). |
| `EarthquakeExamples/Example3/Example3.py` | `doc_example3` | Skipped. math.pow() receives the list returned by eigen(1). |
| `EarthquakeExamples/Example3/Example3b.py` | `doc_example3b` | Strict xfail. The KrylovNewton retry after the first pushover failure also fails in Strut. |
| `EarthquakeExamples/Example3/InelasticFiberSection.py` | `doc_inelasticfibersection` | Passing. |
| `EarthquakeExamples/Example4/Example4a.py` | `doc_example4a` | Skipped. math.pow() receives the list returned by eigen(1). |
| `EarthquakeExamples/Example4/Example4b.py` | `doc_example4b` | Skipped. math.pow() receives the list returned by eigen(1). |
| `EarthquakeExamples/Example4/Example4c.py` | `doc_example4c` | Skipped. math.pow() receives the list returned by eigen(1). |
| `EarthquakeExamples/Example4/Example4d.py` | `doc_example4d` | Skipped. math.pow() receives the list returned by eigen(1). |
| `EarthquakeExamples/Example4/InelasticFiberSectionPortal2Dframe.py` | `doc_inelasticfibersectionportal2dframe` | Passing. |
| `EarthquakeExamples/Example4/ReadRecord.py` | — | Helper or constants module. |
| `EarthquakeExamples/ExampleFRP.py` | `doc_examplefrp` | Skipped. The 3.8.0 binary rejects the withdrawn FRPConfinedConcrete material. |
| `eigenvalue_mass_units_bridge_example.py` | `doc_eigenvalue_mass_units_bridge_example` | Passing. |
| `ElasticObstacle.py` | `doc_elasticobstacle` | Opt-in. PFEM remeshing and VTK output exceeded the 60-second default limit. Strut xfail. PVD recorder, PFEM analysis, mesh, and remesh are unsupported. |
| `ElasticTruss.py` | `doc_elastictruss` | Passing. |
| `example_name_spaced_nonlinear_sdof.py` | `doc_example_name_spaced_nonlinear_sdof` | Opt-in. 749,000 calls over its parameter sweep. Strut xfail. A velocity in the SDOF sweep diverges by 4.55e-7 at call 61,179. |
| `example_RotD_Spectra_Generation.py` | `doc_example_rotd_spectra_generation` | Skipped. The wildcard ops import shadows Python filter; ReadGMFile invokes the OpenSees reliability command with two arguments. |
| `freeFieldEffective.py` | `doc_freefieldeffective` | Opt-in. Effective-stress site response exceeded the 60-second default limit. Strut xfail. Element material recorders reject a quoted integration point such as '1'. |
| `hello.py` | `doc_hello` | Passing. |
| `hello2.py` | `doc_hello2` | Strict xfail. barrier and Bcast are unsupported. |
| `MomentCurvature.py` | `doc_momentcurvature` | Passing. |
| `nonlinear_mdof.py` | `doc_nonlinear_mdof` | Opt-in. 35,001 steps and over 5 MB of recorder histories. Strut xfail. The 35,001-step transient solve returns -3; OpenSeesPy completes. |
| `NonlinearTruss.py` | `doc_nonlineartruss` | Passing. |
| `obstacle-bg.py` | `doc_obstacle_bg` | Opt-in. PFEM remeshing and VTK output exceeded the 60-second default limit. Strut xfail. BgPVD recorder, PFEM analysis, mesh, and remesh are unsupported. |
| `opensees_constants.py` | — | Helper or constants module. |
| `paralleltri31.py` | `doc_paralleltri31` | Strict xfail. start, stop, setStartNodeTag, mesh, and numberer ParallelPlain are unsupported. |
| `paralleltruss.py` | `doc_paralleltruss` | Skipped. Exits before model construction without two MPI ranks. The pinned Tcl launcher is incompatible with the wheel's PMI1 client. |
| `paralleltruss2.py` | `doc_paralleltruss2` | Skipped. Exits before model construction without two MPI ranks. The pinned Tcl launcher is incompatible with the wheel's PMI1 client. |
| `pile.py` | `doc_pile` | Strict xfail. A near-zero node reaction differs by 2.04e-9, outside the existing tolerance. |
| `plot_nonlinear_mdof_graphs.py` | — | Helper or constants module. |
| `PM4Sand_Cyc_Cal.py` | `doc_pm4sand_cyc_cal` | Opt-in. 188,000 calls plus over 10 MB of recorder data. Strut xfail. Plain patterns with -factor or -fact are unsupported. |
| `PortalFrame2d.py` | `doc_portalframe2d` | Passing. |
| `RCFrameEarthquake.py` | `doc_rcframeearthquake` | Strict xfail. mass is rejected after the gravity stage opens the session. |
| `RCFrameGravity.py` | `doc_rcframegravity` | Passing. |
| `RCFramePushOver.py` | `doc_rcframepushover` | Passing. |
| `RCshearwall.py` | `doc_rcshearwall` | Opt-in. The native fiber wall analysis exceeded the 60-second default limit. Strut xfail. The PlaneStressUserMaterial factory is unsupported. |
| `ReadGMFile.py` | — | Helper or constants module. |
| `ReadRecord.py` | — | Helper or constants module. |
| `responseSpectrumAnalysisExample.py` | `doc_responsespectrumanalysisexample` | Strict xfail. modalProperties and responseSpectrumAnalysis are unsupported. |
| `SteelFrame2D.py` | `doc_steelframe2d` | Strict xfail. The pushover switches constraint handlers after the gravity solve. |
| `SteelFrameSensitivity2D_v1.py` | `doc_steelframesensitivity2d_v1` | Strict xfail. The element section parameter form and sensitivity commands are unsupported. |

## Missing commands and argument forms

Counts cover runnable examples with an observed blocker or a documented
later call to the same unsupported group. A case can appear in more than
one row. The counts give the number of examples each group would move forward.

| Examples | OpenSeesPy gap | Cases |
| ---: | --- | --- |
| 6 | `mesh` | The five PFEM examples and `paralleltri31` |
| 5 | PFEM analysis, `remesh`, and PVD/BgPVD recorders | `dambreak`, `dambreak-bg`, `dambreak3D`, `ElasticObstacle`, `obstacle-bg` |
| 2 | Sensitivity `parameter` forms, `addToParameter`, and `sensitivityAlgorithm`, plus `sensNodeDisp` or `sensLambda` | Both frame sensitivity examples. The cantilever also needs its wide-flange section discretization. |
| 2 | Post-analysis configuration, including `mass` and switching `constraints` | `RCFrameEarthquake`, `SteelFrame2D` |
| 1 | Parallel `barrier` and `Bcast` | `hello2` |
| 1 | `start`, `stop`, `setStartNodeTag`, and `numberer('ParallelPlain')` | `paralleltri31` |
| 1 | `printModel` | `demo_portal_frame` |
| 1 | Quad `eleResponse('stress')` and `eleResponse('stressAtNodes')` | `demo_quads_4x4` |
| 1 | `modalProperties` and `responseSpectrumAnalysis` | `responseSpectrumAnalysisExample` |
| 1 | `nDMaterial('PlaneStressUserMaterial', ...)` | `RCshearwall` |
| 1 | `pattern('Plain', ..., '-factor'/'-fact', ...)` form | `PM4Sand_Cyc_Cal` |
| 1 | Quoted integration point in `recorder('Element', ..., 'material', ...)` | `freeFieldEffective` |

## Tcl verification

The compatibility changes live in the Python frontend. The release Tcl
executable has the same SHA-256 as the executable from `ca78e204`. Running
both binaries over the enabled Tcl corpus produced matching typed-input
SHA-256s for all 515 batch cases and matching solver output bytes and
successful exits for all 109 interactive or replay cases. The file comparison
omits runtime measurements and progress metadata.
