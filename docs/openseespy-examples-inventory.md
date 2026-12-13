# OpenSeesPy documentation examples

This inventory covers all 55 Python files under `pyExamples/` at OpenSeesPyDoc
commit `ce0d8f1ded3c722119c44d5b3a2073c9dce47828`. Reference setup pins the
archive SHA-256 to `d5f05d59f675dc7fe5d6969975e77059c4c64ba5de90760c4f27d267bb8b9f04`.
The oracle uses OpenSeesPy 3.8.0.0, engine 3.8.0.
Wheel behavior that the cases reproduce is recorded in
[openseespy-bugs.md](openseespy-bugs.md).
[Upstream example directory](https://github.com/zhuminjie/OpenSeesPyDoc/tree/ce0d8f1ded3c722119c44d5b3a2073c9dce47828/pyExamples)

The default suite includes 30 examples expected to pass and nine strict expected failures.
Two additional scripts require two MPI ranks. Two more check specific
errors from the pinned reference. Seven cases are opt-in and five files are imported helpers
or constants. The separate Strut corpus checks all 78 cases without expected failures.

## Running the examples

```sh
uv run scripts/setup_reference_data.py install --fixtures-only
STRUT_MOJO_ASSERT=safe uv run python scripts/build_mojo_solver.py --python
STRUT_MOJO_ASSERT=safe uv run pytest -q -rxXs tests/validation/test_openseespy_parity.py
STRUT_MOJO_ASSERT=safe uv run pytest -q -rxXs \
    tests/validation/test_openseespy_parity.py -k doc_nonlinear_mdof
uv run --group mpi-test --extra mpi bash .github/scripts/test_mpi_parity.sh
```

`run_tests.py --all` sets the same `STRUT_RUN_ALL_CASES` switch as the Tcl
suite. Opt-in cases record a fresh OpenSeesPy reference in a temporary
directory, with a 180-second limit for the native run. The default run
compares 32 examples against stored references and captures seven directly from the pinned wheel. The four Example4 drivers
each make over 27,000 calls. The nonlinear MDOF driver records 35,001 steps. The SDOF sweep makes about 749,000 calls.

## Harness adaptations

- The harness copies the script's directory into a temporary workspace, runs
  the staged script as `__main__`, and redirects both OpenSees import
  forms to the recording proxy. Imported sibling scripts use the same proxy.
  The recorder comparison collects new or rewritten files and preserves their
  relative paths. Relative paths beginning with `./` resolve to the same file.
- The Example2b–4 drivers and two gravity scripts contain the author's
  absolute Windows directory. The harness redirects that directory to the
  workspace and creates the corresponding relative recorder directories.
  For Example4a it copies the published `H-E12140.AT2` to the lowercase
  extension requested by the script. The other earthquake drivers, the RC
  frame, and other transient scripts use their published sibling inputs.
  Example2b, Example2c, Example3 and Example4a–4d pass the single-entry
  list from `eigen` to `math.pow`. In both engines, the staged script
  uses `Lambda[0]` in that expression, as Example2a already does. The
  pinned source files and the list returned by `eigen` stay unchanged.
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
  inside the OpenSees `filter` command.

## Examples

Paths are relative to `pyExamples/`. A strict xfail identifies the first
confirmed Strut discrepancy. In the latest opt-in run, the pinned wheel
exceeded 180 seconds for all five PFEM drivers and the RC shear wall.
Only the effective-stress column reached comparison. It reproduced the
known gravity mismatch at step 11.

| Published file | Case | Status |
| --- | --- | --- |
| `3DFrame_Rendering.py` | `doc_3dframe_rendering` | Passing. |
| `beamThermal.py` | `doc_beamthermal` | Passing. The first LoadControl correction uses the committed fiber tangent and the change in thermal elongation. |
| `Canti2DEQ.py` | `doc_canti2deq` | Passing. |
| `CantileverSensitivity2D_v1.py` | `doc_cantileversensitivity2d_v1` | Passing. All six sensitivity histories agree over 500 steps for the corotational dispBeamColumn with Hardening fibers. |
| `dambreak-bg.py` | `doc_dambreak_bg` | Opt-in. PFEM remeshing and VTK output exceeded the 60-second default limit. Strut xfail. BgPVD recorder, PFEM analysis, mesh, and remesh are unsupported. |
| `dambreak.py` | `doc_dambreak` | Opt-in. PFEM remeshing and VTK output exceeded the 60-second default limit. Strut xfail. PVD recorder, PFEM analysis, mesh, and remesh are unsupported. |
| `dambreak3D.py` | `doc_dambreak3d` | Opt-in. 3D PFEM remeshing and VTK output exceeded the 60-second default limit. Strut xfail. BgPVD recorder, PFEM analysis, mesh, and remesh are unsupported. |
| `demo_cantilever_3el_3d.py` | `doc_demo_cantilever_3el_3d` | Passing. |
| `demo_plot_fiber_section.py` | `doc_demo_plot_fiber_section` | Passing. |
| `demo_portal_frame.py` | `doc_demo_portal_frame` | Passing. |
| `demo_portal_frame_time_history_anim.py` | `doc_demo_portal_frame_time_history_anim` | Passing. |
| `demo_quads_4x4.py` | `doc_demo_quads_4x4` | Passing. |
| `EarthquakeExamples/Example1b/Example1b.py` | `doc_example1b` | Passing. |
| `EarthquakeExamples/Example2a/Example2a.py` | `doc_example2a` | Passing. |
| `EarthquakeExamples/Example2b/Example2b.py` | `doc_example2b` | Passing. |
| `EarthquakeExamples/Example2c/Example2c.py` | `doc_example2c` | Passing. |
| `EarthquakeExamples/Example3/Example3.py` | `doc_example3` | Strict xfail. Column force differs at step 191. |
| `EarthquakeExamples/Example3/Example3b.py` | `doc_example3b` | Strict xfail. The KrylovNewton retry succeeds, but column forces diverge at step 36 and displacement and base reactions at step 51. |
| `EarthquakeExamples/Example3/InelasticFiberSection.py` | `doc_inelasticfibersection` | Passing. |
| `EarthquakeExamples/Example4/Example4a.py` | `doc_example4a` | Strict xfail. Displacement differs at call 14457. |
| `EarthquakeExamples/Example4/Example4b.py` | `doc_example4b` | Strict xfail. Displacement differs at call 19775 with imposed support accelerations. |
| `EarthquakeExamples/Example4/Example4c.py` | `doc_example4c` | Strict xfail. Displacement differs at call 6188 with imposed support displacements. |
| `EarthquakeExamples/Example4/Example4d.py` | `doc_example4d` | Strict xfail. Column force differs on the first transient step. |
| `EarthquakeExamples/Example4/InelasticFiberSectionPortal2Dframe.py` | `doc_inelasticfibersectionportal2dframe` | Passing. |
| `EarthquakeExamples/Example4/ReadRecord.py` | — | Helper or constants module. |
| `EarthquakeExamples/ExampleFRP.py` | `doc_examplefrp` | Reference rejection. The 3.8.0 binary rejects the withdrawn FRPConfinedConcrete material. |
| `eigenvalue_mass_units_bridge_example.py` | `doc_eigenvalue_mass_units_bridge_example` | Passing. |
| `ElasticObstacle.py` | `doc_elasticobstacle` | Opt-in. PFEM remeshing and VTK output exceeded the 60-second default limit. Strut xfail. PVD recorder, PFEM analysis, mesh, and remesh are unsupported. |
| `ElasticTruss.py` | `doc_elastictruss` | Passing. |
| `example_name_spaced_nonlinear_sdof.py` | `doc_example_name_spaced_nonlinear_sdof` | Passing. Live comparison of the full parameter sweep. |
| `example_RotD_Spectra_Generation.py` | `doc_example_rotd_spectra_generation` | Reference rejection. The wildcard import shadows Python filter and the wheel rejects the Rayleigh array. After those fixes, the published loop would trace over 171 million calls. |
| `freeFieldEffective.py` | `doc_freefieldeffective` | Opt-in. Effective-stress site response exceeded the 60-second default limit. Strict xfail. Both engines finish the analysis. Gravity displacement, strain and stress first differ at step 11. |
| `hello.py` | `doc_hello` | Passing. |
| `hello2.py` | `doc_hello2` | Passing in a single process. |
| `MomentCurvature.py` | `doc_momentcurvature` | Passing. |
| `nonlinear_mdof.py` | `doc_nonlinear_mdof` | Passing. Live comparison of 35,001 steps. |
| `NonlinearTruss.py` | `doc_nonlineartruss` | Passing. |
| `obstacle-bg.py` | `doc_obstacle_bg` | Opt-in. PFEM remeshing and VTK output exceeded the 60-second default limit. Strut xfail. BgPVD recorder, PFEM analysis, mesh, and remesh are unsupported. |
| `opensees_constants.py` | — | Helper or constants module. |
| `paralleltri31.py` | `doc_paralleltri31` | Passing in a single process. |
| `paralleltruss.py` | `doc_paralleltruss` | Passing on two MPI ranks. The first ten steps use load control. The second ten use parallel displacement control on the shared node. |
| `paralleltruss2.py` | `doc_paralleltruss2` | Passing on two MPI ranks. Independent UmfPack models use different elastic moduli and return different displacements. |
| `pile.py` | `doc_pile` | Strict xfail. The bending reaction at node 261 differs by 1.63e-9, outside the existing tolerance. |
| `plot_nonlinear_mdof_graphs.py` | — | Helper or constants module. |
| `PM4Sand_Cyc_Cal.py` | `doc_pm4sand_cyc_cal` | Strict xfail. The live reference captures 188,000 calls and over 10 MB of recorder data. Vertical SP constraints are added after gravity loading opens the session. |
| `PortalFrame2d.py` | `doc_portalframe2d` | Passing. |
| `RCFrameEarthquake.py` | `doc_rcframeearthquake` | Passing through gravity loading, modal analysis, and the earthquake history. |
| `RCFrameGravity.py` | `doc_rcframegravity` | Passing. |
| `RCFramePushOver.py` | `doc_rcframepushover` | Passing. |
| `RCshearwall.py` | `doc_rcshearwall` | Opt-in. The native fiber wall analysis exceeded the 60-second default limit. Strut xfail. The PlaneStressUserMaterial factory is unsupported. |
| `ReadGMFile.py` | — | Helper or constants module. |
| `ReadRecord.py` | — | Helper or constants module. |
| `responseSpectrumAnalysisExample.py` | `doc_responsespectrumanalysisexample` | Passing with direct and Path response spectra. |
| `SteelFrame2D.py` | `doc_steelframe2d` | Passing. The pushover reinstates `Plain` with `equalDOF` constraints after `wipeAnalysis`. |
| `SteelFrameSensitivity2D_v1.py` | `doc_steelframesensitivity2d_v1` | Strict xfail. The example requires parameter targets and sensitivity history for Steel01 fiber copies across forceBeamColumn elements. |

## Missing commands and argument forms

Counts cover runnable examples with an observed blocker or a documented
later call to the same unsupported group. A case can appear in more than
one row. The counts give the number of examples each group would move forward.

| Examples | OpenSeesPy gap | Cases |
| ---: | --- | --- |
| 5 | PFEM forms of `mesh` | `dambreak`, `dambreak-bg`, `dambreak3D`, `ElasticObstacle`, `obstacle-bg` |
| 5 | PFEM analysis, `remesh`, and PVD/BgPVD recorders | `dambreak`, `dambreak-bg`, `dambreak3D`, `ElasticObstacle`, `obstacle-bg` |
| 1 | Steel01 fiber parameter propagation and sensitivity histories for forceBeamColumn | `SteelFrameSensitivity2D_v1` |
| 1 | `nDMaterial('PlaneStressUserMaterial', ...)` | `RCshearwall` |
| 1 | New SP constraints after gravity | `PM4Sand_Cyc_Cal` |

## Historical Tcl verification

For the earlier Python-only compatibility changes, the release Tcl
executable has the same SHA-256 as the executable from `ca78e204`. Running
both binaries over the enabled Tcl corpus produced matching typed-input
SHA-256s for all 515 batch cases and matching solver output bytes and
successful exits for all 109 interactive or replay cases. The file comparison
omits runtime measurements and progress metadata.
