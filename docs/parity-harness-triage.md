# OpenSees parity harness triage

Possible OpenSees bugs found during triage are tracked in [opensees-bugs.md](opensees-bugs.md).

## OpenSees 3.8.0 follow-up on the disabled cases

These results supersede older measurements below where a case changed.
The reference was the pinned Tcl 3.8.0 binary with the Haswell OpenBLAS
kernel. Run a disabled case explicitly with
`STRUT_MOJO_ASSERT=safe uv run run_tests.py --case NAME`. The failures below
are retained at the original tolerances.

The full Tcl and JSON selection includes 1,050 passing numerical cases, 19
known numerical mismatches and 45 reference rejection checks. Of the
1,050 cases, 9 use response metrics and 1,041 use step comparisons.
Static output now defaults to checking every recorded step. Response
cases also check each sample after the strict prefix against the same
normalized limit as peaks and reversal points.
Another nine inputs are outside the default selection,
including the benchmark-only tower and a separate generator fixture.
PRs defer 26 more cases to the full run.

The Ex3 cantilever earthquake, thermal gallery
example 3, RW-A15 wall, ten Ex5/Ex6 dynamic and cyclic frame examples,
centrifuge, effective-stress column and slope, excavation, sloping ground
and viscous damper run as strict expected failures. Each manifest pins
the first diagnostic line after `PARITY FAILED`. A passing comparison,
a different first mismatch or an error before comparison fails CI. The
reporter lists recorders in file order. For Ex3 and thermal Example 3, the manifests also check
later diagnostics that describe earlier time steps. To inspect a case
with the built solver, replace NAME with its case ID.

```sh
STRUT_FORCE_CASE=1 uv run scripts/run_case.py tests/validation/NAME/direct_tcl_case.json
```

### Interpreting the full run

The reference rejection checks cover inputs that the pinned distribution
cannot run. The two Python reference rejections are ordinary assertions
and count among the passes. The nine remaining Python documentation
discrepancies are separate from the Tcl numerical failures.

The largest cluster of numerical failures is the Ex5/Ex6 frame family.
The effective-stress column also provides a shared Tcl and Python
reproduction for the transition from gravity to shaking.

### Results that changed

- Staged DisplacementControl with Newton now returns a failed step
  without switching algorithms or trying a smaller increment. All six ElasticPP aggregator cantilevers stop
  at the same 33 or 66 committed steps as OpenSees, at base moment 990.
  The plane-block thread test also checks all nine rows when live Tcl
  continues into transient analysis after a failed ModifiedNewton reversal.
- The loose PDMY02 column checks ten elastic and 40 plastic gravity steps
  with the original KrylovNewton test and time step reduction. The solver
  assembles each nine-node element's effective tangent and resisting force
  before scattering, then applies the penalty constraints in reference order.
- Ex6 cyclic now records all 780 rows. The 2D force beam retains section forces
  and flexibility from the accepted iteration across compatibility retries.
  Base displacement still differs at step 22 and free displacement at step 24.
  OpenSees makes one additional analysis call.
- The published steel-frame driver, ShadowTruss launcher and thermal
  Example 4 now check the specific reference diagnostics for missing inputs.
  The steel-frame variant with the bundled helper still checks the FORM report.

- Both OpenSeesPyDoc truss scripts pass unchanged with the MPICH launcher
  from the two-rank job. The partitioned static model gives the same node 4
  displacement on both ranks before and after the change to displacement
  control. The independent UmfPack models give half the displacement on
  the rank with double the elastic modulus.
- The ASDShellQ4 XML gallery matches the single eigenvalue
  (0.00673940137478909). It calls `wipe` before taking any recorder samples.
  A separate two-step model compares the XML metadata, 24 global forces,
  eight section resultants and five fiber stresses in all three Tcl modes.
- Corotational displacement beams now apply the temperature profile to
  their fibers. Gallery Example 5 matches all 1,081 rows and the failed
  next heating step in live Tcl replay. A 34-step angled cantilever
  checks the gravity preload, heating and cooling independently.
- The two-panel SFI wall follows the pinned Newton iteration counts
  both with explicit initialization (8, 18, 24, 27, 30) and without it
  (2, 11, 20, 25, 28). The cyclic wall passes all 105 rows.
- The five-story wall matches the failed second gravity step, the first
  three eigenvalues and the full 2,202-row history through 88.04 seconds.
  Newmark requests separate wall tangents for the residual, stiffness
  and current-stiffness damping. With Rayleigh damping disabled on the
  zero-length hinges, ModIMKPeakOriented contributes its trial stiffness
  to the damping matrix without adding a velocity force to the residual.

- The Ex7 and Ex8 pushover and cyclic histories pass step comparison
  with their published Lagrange constraints. The pushover runs have 110
  and 3,370 rows and the cycles have 780 and 7,800. The old Tcl wrapper
  substituted Penalty coefficients of 1e10 on the reference side, and
  Strut made the same substitution. OpenSees 3.8.0 accepts the original
  scripts. Strut now assembles multiplier equations for the static stages
  and deactivates them when the script switches to Transformation. A
  reduced regression checks the change from 51 to 9 equations, the
  gravity preload, the first eigenvalue and four transient steps. The
  pushovers pass in batch and live execution. Both cycles use live Tcl
  because the batch run still differs after load reversals.

- Moving from final values to full static histories added intermediate
  checks in 1,221 files across 81 cases. The only new failure was the
  deep-foundation reaction at node 501, step 19. The 3D linear elastic
  displacement beam used a closed-form stiffness regardless of the integration
  rule. It now integrates the section response with the specified points
  and weights, using the tabulated OpenSees Legendre rule through order 10.
  Both engines now record -6.5950143502815074e-10 at that step. A two-point
  Lobatto regression catches the original 20% displacement error without
  depending on near-zero residuals.
- Using rounded Legendre tables across all beam types changed thermal
  Example 2 at steps 719 and 720 despite agreement at the final step.
  The new 3D elastic displacement path uses the tables. Other beam paths
  still compute their quadrature. Before extending the change, trace the
  thermal fiber tangent and corresponding force update at step 719.
- The megatall smoke test exposed a drift sign error. OpenSees
  `DriftRecorder.cpp:599` uses the absolute perpendicular length. Strut's
  indexed recorder now does the same when node J is below node I.
- The ASDShellQ4 corotational case now retains the stiffness captured when
  committed-stiffness damping starts. All 96 rows agree. The two Ex1a
  `DCol.out` recorders now compare all 1,010 timestamps each. See the
  [OpenSees behavior notes](opensees-bugs.md).
- Ex6 earthquake multiple support passed all 1,010 rows on both the baseline
  and the updated solver. Ex6 bidirectional earthquake also has 1,010 rows on
  both engines, but node 44 still differs at step 75.
- Both unconfined Ex9c variants stop with 24 matching rows. The benchmark
  wrapper now times the same retry sequence on both engines. This checks
  agreement through the reference convergence failure.
- In a loaded 2D force beam, a second compatibility update at unchanged
  displacement can change a section force. The new modal regression uses
  a single fixed iteration to expose this. The old solver changed the force
  on an eigen query. OpenSees and the updated solver preserve it. Strut previously ignored
  explicit `-iter` settings on this path. Both solvers now give a section
  moment of 322.257 with the default tolerance and 322.196 with `-iter 10 1e-3`.
  The regression checks both results before and after the query.
- The Python corpus compares direct eigenvector queries with one sign per
  mode per solve. Reversing just one component still fails. The thermal
  beam and SteelFrame2D documentation examples now pass. The former needs
  the committed fiber tangent on the first thermal correction. The latter
  reuses the same Plain constraints after `wipeAnalysis`.
- The default OpenSeesPy nonlinear MDOF example now passes all 35,001
  steps. Newmark adds each velocity and acceleration correction for
  zero-length elements. Reconstructing them from the total displacement
  lost small corrections at yield.
- The default nonlinear SDOF sweep passes all 749,000 calls. During unloading,
  the Steel01 spring leaves its plastic plateau and regains its elastic
  tangent. The updated residual now includes the resulting current-stiffness
  Rayleigh force. In the eight-step regression both solvers take two
  corrections and report acceleration 50.6484315524. Reusing the zero
  tangent gave 51 after a single correction.
- Both 3D SFI walls now pass all 91 rows at the default step tolerances.
  Under axial preload, FSAM computes transverse strain by adding the mean
  and deviatoric terms. The sum rounds to exactly zero in the first five
  steel samples. Using the transverse strain directly instead left tiny
  nonzero values that changed the SteelMPF reversal history. The cyclic
  case retains the separate 85-step element replay.
- A loaded 3D force beam now retains the section forces and flexibilities
  from its accepted compatibility iteration. The section recorder previously
  interpolated the basic forces after the final correction. In the four-fiber
  compression regression, both engines record an axial section force of
  -6.91247676856547. Interpolation gives -6.91250076190682.
- Thermal Example 5 now accepts the explicit zero start coordinate of its
  uniform loads. The pinned Tcl run finished with 1,081 rows. Strut wrote
  1,100. The first displacement and reaction differences occur at row 137.
- The six-step Newmark restart regression checks a loaded 3D force beam
  with frozen distributed gravity loads and alternating time steps. Reading
  the accepted tangent at startup removes a difference at the second step.
- Both PDMY02 holds now pass strict global and material replay checks.
  SSPbrickUP uses analytical shape gradients and the reference integration
  order for all 18 rows. The 108-row stdBrick case also needs the reference
  Jacobian, force and stiffness accumulation order. When tied degrees of
  freedom share an equation, BandGeneral adds entries column by column.
  The [reversal test](opensees-bugs.md) remains sensitive to roundoff.
  Moving the SSPbrickUP load of -25 one representable value toward zero
  changes four reference surface IDs from 12, 12, 12, 12 to 12, 0, 0, 0.
- The gallery DruckerPrager triaxial test now matches all 962 accepted
  steps and the `-3` return at committed time 96.2. The published test
  allows only one Newton iteration. At the start of a LoadControl step,
  `Brick::formResidAndTangent` reads the stress and tangent from the last
  update. Reintegrating at unchanged strain could select the elastic branch
  at a yielded point and let Strut accept an extra step.
- The quadUP pore-pressure tie now checks the failed step and the recovery.
  The pinned release and Strut both return `-3` on the first 500-second
  step with 1e14 penalties. Live Tcl checks that time, top displacement
  and base pore pressure return to zero. The retry compares five 0.01-second
  steps with the same constraints, material and convergence test. The
  separate 1e8 control still checks five 500-second steps.

### RockingBC dependencies

The short case differed at element query row 1,948 on Fedora 44 with
system UMFPACK and no ARPACK. The full case took 44 extra steps. The
unmodified solver at `a4831ea2` and the updated solver gave the same
short-case discrepancy. Loading Ubuntu 24.04 baseline AMD and UMFPACK
alone left it unchanged. Adding `libarpack2t64` restored the short case
on both binaries. ARPACK alone with Fedora's UMFPACK also passed the
short case. With the three Ubuntu libraries, the full run matched all
1,131,689 recorder rows. Check the
[numerical libraries](../README.md#optional-numerical-libraries) before
diagnosing contact derivatives. The native eigensolver fallback
can give a different adaptive history.

### Where strict agreement still breaks

- **Frames.** Reusing the accepted tangent changes the Ex5 uniform sine
  response slightly, but the first reported node 41 mismatch remains at
  step 66. Ex3 still has a free-end section moment mismatch at step 98.
  Compare section flexibility and the work residual at the last accepted
  iteration before investigating the time integrator. The cyclic Ex5 base
  displacement first differs at step 22. Ex6 cyclic has the same base displacement mismatch at step 22.
  All nine Ex7 and Ex8 dynamic cases still have strict differences.
  The four Ex7 cases use a 2e-5 response limit and the five Ex8 cases
  use 1e-4. In the uniform earthquake scripts, the free displacement
  first differs at rows 224 and 22. The first 250 transient steps take
  the same number of Newton iterations. Nodal accelerations begin to
  differ on the second transient step, by 4.32e-8 and 1.15e-7.
  Removing committed-stiffness Rayleigh damping in both solvers still
  leaves a displacement mismatch. Check the first committed force-beam
  state and residual before that second solve.
- **Soil.** The effective-stress column now passes gravity. Its vertical acceleration
  differs at shaking sample 2 and vertical displacement at sample 83.
  Scalar PDMY02 power and sequential shear additions match the reference
  arithmetic but moved two other first mismatches earlier. The slope now
  differs at step 21 (previously 23) and excavation at step 9 (previously 17).
  The remaining cases include
  sloping ground at step 41 and centrifuge at step 1. The dependent
  total-stress column differs at step 737 and fails its separate envelope
  comparison. Those two cases each write about 8 GiB of outputs across
  both engines and remain outside the default selection.
- **Shells and walls.** J2 thermal free forces differ
  by 9.11e-8 at step 25. OpenSees changes the same class of
  residual by 5.95e-8 when only its equation numberer changes. The force-only
  absolute tolerance is now 2e-7. The 2D RW-A15 specimen now records 31 rows in
  both engines, including the same failed retries. Displacements first
  differ at row 26. Both engines accumulate the
  [2D wall tangent](opensees-bugs.md#sfi_mvlem-accumulates-the-current-tangent-across-calls)
  across current-stiffness requests. The one-panel Newmark regression
  uses Newton for gravity loading. With KrylovNewton and a NormUnbalance
  tolerance of 1e-8, the first gravity step took six iterations in Strut
  and three in OpenSees. That changes the accumulated tangent before
  Newmark starts.
- **Other solvers.** The planar partial eigensolve now factors the full
  free stiffness and solves for the mass-weighted flexibility. The viscous
  damper period is 0.7000001804328131 and both engines use an alphaM of
  0.35903906786393491. All 40,960 displacements pass with a maximum
  difference of 2.1924e-11. With the baseline UMFPACK library, RCM and DGELS
  for KrylovNewton, acceleration first differs at step 3,518 and the
  maximum difference is 2.7223e-4.
  Thermal gallery Example 3 records 941 rows in both engines.
  Reactions first differ at row 647 and midspan displacement at row 652.
- **SCBF.** Live replay opens the 3D beam XML recorders after gravity and
  enters the rigid-hinge transient analysis. The full case exceeded 300
  seconds during that first variant. The previous gravity convergence
  discrepancy remains open. The model requests `-iter 10 1e-8`, while
  Strut's 3D fiber beam compatibility solver uses 10 and 1e-12 internally.
  A separate 30-step test compares displacement, velocity and acceleration
  for two yielding beams with committed-stiffness damping on only one.
  The XML tests compare forces, basic deformations, section forces and
  deformations, and indexed fiber stress and strain in all three Tcl modes.
- **Unstable references.** ConcreteSakaiKawashima happened to pass with
  the default allocator. Repeating the pinned script with
  `MALLOC_PERTURB_=1`, `85`, `165` and `254` produced three distinct
  stress files. Keep the deterministic material regression and leave
  live parity disabled. The reliability steel frame reaches FORM if
  the bundled DiscretizeMember helper is resolved, then fails on the
  missing gradient for random variable 801.
- **Unavailable inputs and commands.** Twelve gallery scripts now check
  specific reference failures. These tests do not measure solver parity.
  ShellTwist exits before analysis. Thermal example 4 lacks the temperature
  files and the reference process crashed.
  The external ShadowTruss executables and PeerDatabase records remain
  unavailable. The full TripleFrictionPendulumX transient remains outside
  the default run because of reference instability.
- **Python.** The cantilever now matches the six 500-step sensitivity
  histories. The steel frame still needs Steel01 parameter propagation
  to force-based fiber beams under displacement control. Examples 4b and
  4c now apply support motion after gravity. Their first displacement
  differences occur at calls 19775 and 6188, respectively. Example3b completes the KrylovNewton retry after accelerating
  the linear system correction before projecting it onto the displacement
  constraint. Column forces first differ at step 36. In a reduced probe, switching
  to KrylovNewton after 25 accepted steps takes 66 iterations in OpenSeesPy.
  Requesting 50 steps and retrying after failure at step 26 takes 63.
  Strut previously took 52 in both runs. Reapplying the committed
  element loads and updating the force beams after rollback changes
  the failed-step retry to 34 iterations. Check the separate trial
  and committed basic forces through the next attempt.
  The PM4Sand calibration completes 187,723 calls. Displacements, pore
  pressures and strains match. The first stress mismatch is at step 22,357.
  The pile's first mismatch is the bending reaction at node 261,
  call 1047, with an absolute difference of 1.63e-9. OpenSees's
  `DispBeamColumn3d::getResistingForce` and `LinearCrdTransf3d`
  arithmetic reproduces all 83 interior bending reactions exactly from
  each solver's own displacements. At node 261 the opposing end moments
  are about 15,920 in magnitude. Differences near 1e-16 in the adjacent
  displacements change their sum by 1.63e-9. The current run has 17
  out-of-tolerance components, down from 21. Its maximum reaction difference
  rose from 5.39e-8 to 7.99e-8.
  Matching the reference equation order alone leaves 18 components
  outside tolerance. After reindexing, the first lateral and rotational
  tangent entries match exactly. OpenSees uses pivoted SuperLU and Strut
  uses sparse LDLᵀ for this symmetric matrix. On OpenSeesPy 3.8.0,
  changing only the SuperLU column ordering changes a lateral reaction
  at node 254 by 3.20e-9. Switching to UmfPack changes a lateral reaction
  at node 280 by 1.06e-7.
  See the [Python example inventory](openseespy-examples-inventory.md) for
  opt-in workloads and scripts that cannot run as published.

## Original audit

The baseline is `eac19873fc92e0a5ea507eab4c7087a92296d297` with OpenSees 3.8.0. This report covers the 63 cases that failed the baseline audit. Eleven now pass and 52 are disabled with per-case evidence in their manifests. Nine of the disabled cases previously compared no recorder output. The other 43 have outstanding solver or response support differences.

The full suite passed 702 unit and schema checks and 226 parity tests, including 219 enabled cases and seven mega-tall slices. It used one OpenBLAS and one OpenMP thread per process.

## Recorder precision and small responses

The audit already ran the ordinary OpenSees `-file` recorder path at 17 digits. The common Tcl wrapper now applies that minimum on both Tcl runtimes, including arguments supplied via Tcl substitution. Explicit higher precisions survive. No audited case passed solely because of the precision change.

The near-zero floor is `1e-8` of the full reference-history peak for the component or a group with matching units in the same output. Both values and their absolute difference must fit inside that floor. The original absolute-plus-relative check remains the acceptance test for resolved responses. The floor preserves the separation of translational and rotational responses, and of force and moment. It leaves a peak-relative one-part-per-million error at least 100 times larger than the floor. Recorder row and column validation precedes the numerical check.

All 208 baseline-passing manifest cases also passed on the regenerated outputs with the floor set to zero. The manifests retain their existing numerical tolerances.

For the standalone Ex7 and Ex8 frame builds, the archived scripts suggest `Transformation`. Applying it on both engines removes finite-penalty displacement at the nominally fixed nodes. Both W-section builds pass. The RC builds still show small section-moment differences and remain disabled.

## Step-count evidence

- `record` calls every active OpenSees recorder at its current domain state. The elastic frame makes an explicit terminal `record` after its second analysis step. Replay now captures the second element-force row and all five eigenmodes, then flushes the files at the script's explicit `exit`.
- OpenSees `StaticAnalysis::initialize` calls the integrator's `commit`, which records the initial state. The regression example's three reference rows start at load factors 0, 0.1 and 0.2. Live replay now captures all three displacement rows.
- Live Tcl runs each `analyze` and exposes its actual result to the source script. Ex3, Ex5 and Ex6 static pushovers regain one committed row each, with totals of 62, 1,011 and 111. Their convergence paths still differ. The Ex2b push initially fails in OpenSees with `-2` and remains at its ten gravity rows. Strut completes 50 lateral steps.
- The Ex4–Ex8 cyclic scripts generate exactly zero `DisplacementControl` increments at duplicate peak waypoints. OpenSees forms a tangent, can correct equilibrium at the same controlled displacement, then commits another recorder row. The converter skips these increments because the Mojo static solver rejects `du=0`. Ex7 and Ex8 have identical `analyze` result sequences in live replay but differ by exactly ten rows. Ex4, Ex5 and Ex6 also diverge in their convergence/retry statuses. Reconstructing their response histories requires solving the zero-increment steps.
- The 2D and 3D Ex9 helper printed `$fmt1` before defining it on a failed retry. The mirrored helper now prints a valid diagnostic and retains the source's `return -1`. It also records the restrained-node moment reaction, since the load factor in the original recorder is the moment. Live replay produces the published retry paths. Ex9c and Ex9d still converge through different curvature ranges. Ex9e and Ex9f pass curvature and moment at every committed step. Ex9g matches the curvature and row count, with a resolved difference in the moment.
- The step-count differences above persist with the optional recorder time column removed. The mismatches are different commits or missing explicit samples. Ex9 captures the physical moment through a reaction recorder in addition to curvature.

## Solver handoff

The per-case rows below give the first comparison failure or the live `analyze` evidence. OpenSees computes `(disp_j - disp_i) / abs(coord_j - coord_i)` for drift, as verified in `SRC/recorder/DriftRecorder.cpp:305` and `:599`. Strut uses signed spacing in `src/mojo/solver/run_case/helpers.mojo:3813`. Ex5's reversed `i41-j11` drift changes sign. Zero-increment displacement control terminates at `src/mojo/solver/run_case/analysis/static_nonlinear.mojo:3027`. Both changes belong in the solver.

A full-precision mismatch in Ex4 static push also extends beyond its first near-zero rotation. Node 2's third component and element 2's end moment differ by about `9.299e-6`. The Ex7 and Ex8 3D lateral cases retain the existing constraint compatibility path. A trial of shared Transformation for the full static pushovers could not advance the Ex7 lateral analysis in OpenSees. The standalone gravity change avoids changing the disabled lateral fixtures' analysis setup.

## Solver follow-up

- Zero-increment DisplacementControl commits a predictor and an equilibrium correction at the same controlled displacement. The Ex4 cycle now passes with all 618 rows. The Ex7 and Ex8 cycles match all analyze statuses and commit counts (780 and 7,800), with published recorder coverage still outstanding. The Ex5 and Ex6 cycles both have 780 rows, with the first status differences at calls 55 and 32. Their pushovers have 1,011 and 111 rows on both engines and first diverge at calls 59 and 12. Within OpenSees, changing Ex6 cycle's numberer from RCM to Plain changes the status at call 455 and its displacement history by up to `8.000e-3`.
- Ex2b now matches all six analyze results and all ten gravity commits. OpenSees rejects the oversized lateral nodal load at application (`SRC/domain/node/Node.cpp:937`), leaving zero reference displacement (`SRC/analysis/integrator/DisplacementControl.cpp:239`). The mirrored Ex2b recorder now measures the cantilever's actual element (tag 1). Ex3 static push matches the 30 analyze results and 62 commits, with an invalid FCol element tag and a remaining section 5 moment difference of `6.718e-3` at row 11.
- The Ex7 and Ex8 3D static pushovers now use the same finite Penalty constraints for gravity and displacement control. Their batch histories match at 110 and 3,370 commits. Live Ex8 also matches both analyze statuses. In live Ex7, OpenSees finishes its second analyze call (100 steps), while Strut returns `-3` after 21 lateral commits and records 114 rows with cutbacks. Local end torque and some displacement comparisons still fail, with final torque discrepancies of `3.325e-3` and `1.646e-3`.
- Computing the live Tcl nodal DisplacementControl reference from the unbalance at committed time plus one (`SRC/analysis/integrator/DisplacementControl.cpp:514`) aligns the Ex9g retry history and its 106 commits. Ex9c and Ex9d first differed on the `Newton -initial` retries at calls 19 and 40. OpenSees passed in 173 and 804 iterations. Using the zero-length fiber sections' initial material tangents (`SRC/element/zeroLength/ZeroLengthSection.cpp:356`) aligns both the 2D and 3D histories at 24 and 118 commits. Ex9c–Ex9g and regression example 3.1 pass strict comparison.
- The viscous damper uses RCM and UmfPack in both engines. OpenSees configures SuiteSparse UMFPACK with symmetric ordering and pivot tolerance 1. Strut can use its own symmetric LDLᵀ path before pivoted sparse LU. Switching the transient solver to BandGeneral changes OpenSees node 4 history by only `8.44e-14`. Switching only the upstream eigen solver from ARPACK to FullGenLapack changes the period from `0.7000001804328131` to `0.7000004008766083` and the displacement history by `7.85e-7`. With identical `alphaM`, the Strut–OpenSees displacement error falls from `1.232e-6` to `2.193e-11`. The final unscaled tangent condition number with FullGeneral is about `1.09e14`. Reducing both stiffness multipliers from `1e12` to `1e7` reduces it to `1.09e9`.
- Ex8 uniform excitation's initial eigenvalues agree to `7e-12`. The post-gravity modes 1 and 3 are `99.38343746` and `1917.22303273` in OpenSees, versus `99.41080093` and `1918.27903628` in Strut. Changing the OpenSees numberer, rebuilding its analysis after gravity, or perturbing its gravity increment by one part in `1e12` did not explain that eigenvalue difference. Sharing the two Rayleigh coefficients and tightening both convergence tests by `1e-4` reduces the peak DOF 1 history error from `2.503e-5` to `1.883e-9`.
- For Ex2c push, tightening the OpenSees test by `1e-4` changes the final free-end section moment from `-5.683e-4` to `-1.171e-3`. The tighter run still has 20 commits and its axial displacement history differs by up to `5.044e-9`. Switching to FullGeneral changes the axial displacement history by only `1.735e-16`. This establishes convergence-test sensitivity, with the element-level residual difference unresolved.
- AISC25 CBDI calls 37–40 still return `-3` in Strut with either ProfileSPD or BandGeneral, and with Plain or RCM numbering. OpenSees converges in 5, 5, 5 and 6 iterations on all three tested configurations. Raising the Strut cap from six to seven in a diagnostic copy permits all 64 commits. The original six-iteration fixture remains disabled.

## Dynamics follow-up

Ex8 uses Linear transforms and puts mass on the floor nodes' X and Z translations. Before gravity, the two engines agree on the first three modes within `7e-12`. After gravity, OpenSees reads the current assembled tangent in `SRC/analysis/analysis/StaticAnalysis.cpp:272` and `DirectIntegrationAnalysis.cpp:325`. For each force beam, `SRC/element/forceBeamColumn/ForceBeamColumn3d.cpp:759` transforms its stored basic tangent. Strut's dense modal assembly used the trial compatibility solver, which ran another update at the same displacement because the element still carried its frozen distributed load. The extra update changed the basic tangent. Modal assembly now reads the stored tangent for initialized Linear and PDelta 3D fiber force beams. A loaded 3D cantilever reproduces the difference without a diaphragm.

Default `eigen 3` and explicit `-genBandArpack` both select ArpackSOE in `SRC/tcl/commands.cpp:5673` and `:5693`. They returned the same three eigenvalues for Ex8. The six-mode ARPACK probe could not build an Arnoldi factorization, so the table includes FullGenLapack for all six finite modes. Changing the OpenSees gravity constraints from the harness's Penalty compatibility path to Transformation changed the first three post-gravity eigenvalues by at most `3.7e-8`. Rebuilding the dynamic analysis with `wipeAnalysis` reproduced the original values. The modes used for Rayleigh damping are 1 and 3.

| Mode | OpenSees default | OpenSees FullGenLapack | Strut before | Strut after |
| --- | ---: | ---: | ---: | ---: |
| 1 | 99.383437461419945 | 99.383437460094868 | 99.410800926557002 | 99.383437461651511 |
| 2 | 113.60177998745098 | 113.60177998624501 | 113.62871786940481 | 113.60177998772708 |
| 3 | 1917.2230327251511 | 1917.2230327328066 | 1918.2790362818505 | 1917.2230327280815 |
| 4 | | 2229.8989960392082 | 2231.3209802892006 | 2229.8989960488375 |
| 5 | | 3056.0030180476206 | 3056.1892440158222 | 3056.0030180480862 |
| 6 | | 21743.050183458694 | 21746.311794462694 | 21743.050183464271 |

The nine frame histories still fail strict parity at the original convergence tolerances. Both engines produce the same row count in each case. Ex8 uniform's peak DOF 1 top-node error falls from `2.503e-5` to `8.109e-7` with the eigen fix alone.

| Dynamic variant | Ex7 peak top-node DOF 1 error | Ex8 peak top-node DOF 1 error |
| --- | ---: | ---: |
| Bidirectional earthquake | `1.780e-7` | `1.818e-7` |
| Multiple-support earthquake | `1.025e-7` | `6.195e-8` |
| Uniform earthquake | `1.857e-7` | `8.109e-7` |
| Multiple-support sine | `9.768e-9` | `5.946e-8` |
| Uniform sine | | `2.319e-7` |

Ex2c's free-tip section recorder has a peak reference moment of `0.013020292572264225`, giving a near-zero floor of `1.302e-10`. Its final moment difference is `5.422e-4`. Both engines read the accepted section resultants. OpenSees delegates to the section response in `SRC/element/forceBeamColumn/ForceBeamColumn2d.cpp:3126` and accepts the last compatibility iteration by work at `:1541`. The tip's applied moment is zero. OpenSees and Strut have final free-equation residual norms of `7.378e-5` and `1.585e-5`, with tip-moment residuals of `-7.337e-5` and `+1.445e-5`. Subtracting each element's tip end moment from the corresponding section moment leaves section equilibrium residuals of `-4.949e-4` and `-4.058e-5`. The difference in the nodal moments contributes `8.782e-5` to the final gap and the difference in the section residuals contributes `4.543e-4`. Tightening only OpenSees' element compatibility tolerance from `1e-12` to `1e-16` changes its final section moment to `1.187e-5` and reduces its final section residual to `2.86e-12`. Superseded: the Concrete02 trial-state fix in the static follow-up below resolves this difference, and the case is enabled.

For the viscous damper, OpenSees default ARPACK and explicit `-genBandArpack` first return `80.568157657877038` and `alphaM=0.35903906786393491`. A fifth identical call in the same domain returns `80.568157657877023` and `alphaM=0.35903906786393486`. ARPACK requests its starting vector with `info=0` and uses the analysis linear solver for shift-invert in `SRC/system_of_eqn/eigenSOE/ArpackSolver.cpp:205` and `:248`. Selecting BandGeneral before the first eigen call yields `80.568120933073857`. FullGenLapack yields `80.568106912912782` and changes OpenSees' displacement history by `7.849e-7`. The corresponding flags in Strut's Tcl frontend all use its independent massless-DOF condensation and symmetric eigensolver. They return `80.5682373046875` and cannot select OpenSees' arithmetic. With the stock OpenSees coefficient injected into Strut for diagnosis, the peak displacement difference is `2.193e-11` and the acceleration history still differs by up to `2.468e-4`. The case remains disabled.

## Static analysis follow-up

Static assembly now reuses the force-beam trial state when the integrator has
already evaluated the displacement. OpenSees applies the next load without
updating the elements in `SRC/analysis/integrator/LoadControl.cpp:130`.
`LoadControl.cpp:148` updates them after a displacement correction. The
DisplacementControl predictor forms its tangent before updating the domain
(`SRC/analysis/integrator/DisplacementControl.cpp:226` and `:288`).
Newton updates the domain and forms the unbalance before testing convergence
(`SRC/analysis/algorithm/equiSolnAlgo/NewtonRaphson.cpp:193`). Strut was
recomputing the loaded force-beam trial state before the first correction and
again on subsequent tangent and commit assemblies. The condensed 3D
Transformation gravity path retains its existing assembly sequence.

- Ex5 and Ex6 previously took three iterations at the final gravity step
  while OpenSees took four. With the updated sequence, Ex5 Push matches all
  818 analyze statuses and Ex6 Push matches all 102. Their iteration counts
  at call boundaries and all available recorder histories match. Ex5 Push
  call 59 converges in one iteration with an energy of `8.8285153e-9` in Strut
  and `8.8285152e-9` in OpenSees. Ex6 Push call 12 converges in four iterations
  with final energies of `7.0980636e-12` and `7.0980644e-12`, respectively.
  Both published pushover fixtures require the fiber stress-strain recorder.
- Ex5 Cycle now matches all 786 statuses. OpenSees exits call 443 when
  element 111 runs out of compatibility subdivisions
  (`SRC/element/forceBeamColumn/ForceBeamColumn2d.cpp:1606`). Strut now checks
  for that failure during DisplacementControl updates. The following
  initial-tangent retry took 548 iterations on both engines in the instrumented
  run. The base reaction and other recorder rows still exceed strict tolerances.
- Ex6 Cycle now matches the gravity iteration count and converges at call 32.
  The Strut and OpenSees energy norms at iteration three are `4.825e-8` and
  `8.374e-9`, respectively. Strut needs a fourth iteration. With only its
  numberer changed, OpenSees itself changes its iteration count at call 33,
  its status at call 455, and its transverse displacement history by up to
  `8.000e-3`. Using FullGeneral with RCM changes that history by up to
  `6.779e-2`. The retained trial stress fix also affects this cyclic path.
  The final branch first differs in status at call 456 and issues 781 calls
  to OpenSees' 780. Both engines still commit 780 steps.
- Ex7's live and history runs both failed lateral step 22 when Strut's automatic
  cutbacks were off. Batch and history runs could subdivide the displacement
  within a recorder step. With trial-state reuse, live Ex7 completes all 100
  lateral steps. The sixth energy norm at step 22 is `2.269e-12` in Strut
  and `3.007e-13` in OpenSees with a limit of `1e-8`. Ex8 completes all
  3,360 lateral steps and both cycles retain matching analyze statuses and
  commit counts. Changing only OpenSees' Ex7 system to FullGeneral moves the
  final section 1 torque from `-3.325e-3` to `5.799e-3`. Changing only its Ex8
  numberer to Plain moves the corresponding torque from `-2.005e-3` to
  `-4.847e-3`. Both runs retain the original statuses.
- Ex2c and Ex3 now record global forces from their existing element 1 and
  pass strict comparison. Their free-end section moments differed because
  Concrete02 replaced the last trial stress and tangent with committed values
  when the trial strain returned to the committed strain. OpenSees retains
  both trial values and resets the other history variables
  (`SRC/material/uniaxial/Concrete02.cpp:179`). A material probe applies
  `-0.001` and then zero strain before committing. OpenSees retains stress
  `-3` and tangent `2,000` at zero strain. The scalar and fiber paths now
  apply the same rule. Ex3 retains all 62 recorded rows and 30 analyze statuses.
- AISC25 now passes the original six-iteration test and all 64 analyzes. The
  2D CBDI kernel uses the preceding trial basic force and tangent for its
  force predictor and local corrections, then publishes the new tangent
  (`SRC/element/forceBeamColumn/ForceBeamColumnCBDI2d.cpp:853`, `:1162`,
  and `:1184`). It uses the element work tolerance and iteration limit. The
  active OpenSees loop has no subdivision. Strut stores the force, displacement,
  and tangent together so a rejected global step restores the same state
  (`ForceBeamColumnCBDI2d.cpp:485`). At call 37 the fifth correction norm
  is `1.292e-16` in Strut and `7.708e-20` in OpenSees, below the published
  `1e-12` limit. Calls 37–40 take 5, 5, 5, and 6 iterations.

## Audited cases

| Case | Category | Outcome and evidence |
| --- | --- | --- |
| `opensees_example_eigen_two_storey_one_bay_frame` | Missing coverage | Fixed. Live Tcl compares eigenvalues and both full mode shapes sampled by the script's static step. |
| `opensees_example_eigen_two_story_shear_frame` | Missing coverage | Fixed. Live Tcl compares eigenvalues and both full mode shapes sampled by the explicit `record`. |
| `opensees_example_elastic_frame` | Terminal `record` | Fixed. Live Tcl compares both element-force rows, five eigenvalues, and all five mode shapes. Replay flushes at the source's explicit `exit`. |
| `opensees_example_ex2b_canti2d_inelasticsection_push` | Committed steps | Disabled. Solver handoff. OpenSees stopped after 10 gravity rows. The first lateral analyze call returned -2 and all four retries failed. Strut returned 0 and committed 50 lateral steps (60 total rows). |
| `opensees_example_ex2c_canti2d_inelastic_fiber` | Numerical response | Disabled. Solver handoff. Full-precision node 2 mismatch at step 22, component 1. OpenSees 5.757610e-06, Strut 5.758719e-06, absolute error 1.109e-09, relative error 1.926e-04. |
| `opensees_example_ex2c_canti2d_inelasticfibersection_push` | Numerical response | Disabled. Solver handoff. Full-precision section_force element 1 section 5 mismatch, component 2. OpenSees -5.682891e-04, Strut -1.698757e-10, absolute error 5.683e-04, relative error 1.000e+00. |
| `opensees_example_ex3_canti2d_analyze_dynamic_eq_uniform` | Numerical response | Disabled. Solver handoff. Full-precision node 2 mismatch at step 22, component 1. OpenSees 5.736218e-06, Strut 5.737233e-06, absolute error 1.015e-09, relative error 1.769e-04. |
| `opensees_example_ex3_canti2d_analyze_static_push` | Committed steps | Disabled. Solver handoff. Live replay restores 62 rows on both sides. At analyze call 8, OpenSees returns 0 and Strut returns -3. OpenSees also records a nonzero base reaction moment under gravity (2.2 at row 1 versus 0). |
| `opensees_example_ex4_portal2d_analyze_dynamic_eq_bidirect` | Missing coverage | Fixed. Live Tcl passes strict parity with two simultaneous 2D UniformExcitation patterns. |
| `opensees_example_ex4_portal2d_analyze_dynamic_eq_multiplesupport` | Missing coverage | Fixed. Live Tcl passes strict parity for 2D MultipleSupport excitation with Transformation constraints. |
| `opensees_example_ex4_portal2d_analyze_dynamic_eq_uniform` | Numerical response | Disabled. Solver handoff. Full-precision node 3 mismatch at step 12, component 1. OpenSees 8.796641e-04, Strut 8.796664e-04, absolute error 2.267e-09, relative error 2.577e-06. |
| `opensees_example_ex4_portal2d_analyze_dynamic_sine_multiplesupport` | Missing coverage | Fixed. Live Tcl passes strict parity for 2D MultipleSupport excitation with Transformation constraints. |
| `opensees_example_ex4_portal2d_analyze_dynamic_sine_uniform` | Numerical response | Disabled. Solver handoff. Full-precision node 3 mismatch at step 11, component 1. OpenSees -2.024766e-04, Strut -2.024935e-04, absolute error 1.694e-08, relative error 8.367e-05. |
| `opensees_example_ex4_portal2d_analyze_static_cycle` | Committed steps | Disabled. Solver handoff. OpenSees emits 618 displacement rows and Strut emits 610. At analyze call 97 OpenSees returns -3 and Strut returns 0. Strut also skips exact-zero DisplacementControl increments that OpenSees commits. |
| `opensees_example_ex4_portal2d_analyze_static_push` | Numerical response | Disabled. Solver handoff. Full-precision node 1 mismatch, component 3. OpenSees 4.427936e-09, Strut 3.004348e-11, absolute error 4.398e-09, relative error 9.932e-01. Node 2 rotation and element 2 end moment differ by 9.299e-6, beyond the near-zero floor. |
| `opensees_example_ex5_frame2d_analyze_dynamic_eq_bidirect` | Numerical response | Disabled. Solver handoff. Full-precision node 41 mismatch at step 88, DOF 2. OpenSees -1.157858e-02, Strut -1.157855e-02, absolute error 3.087e-08, relative error 2.666e-06. |
| `opensees_example_ex5_frame2d_analyze_dynamic_eq_multiplesupport` | Numerical response | Disabled. Solver handoff. Full-precision node 11 mismatch at step 346, DOF 1. OpenSees -3.475299e-03, Strut -3.475304e-03, absolute error 5.149e-09, relative error 1.482e-06. |
| `opensees_example_ex5_frame2d_analyze_dynamic_sine_multiplesupport` | Numerical response | Disabled. Solver handoff. Full-precision node 12 mismatch at step 12, DOF 3. OpenSees 3.179506e+00, Strut 3.179510e+00, absolute error 4.474e-06, relative error 1.407e-06. |
| `opensees_example_ex5_frame2d_analyze_dynamic_sine_uniform` | Numerical response | Disabled. Solver handoff. Full-precision node 41 mismatch at step 12, component 2. OpenSees -8.959890e-03, Strut -8.959902e-03, absolute error 1.139e-08, relative error 1.271e-06. |
| `opensees_example_ex5_frame2d_analyze_static_cycle` | Committed steps | Disabled. Solver handoff. OpenSees emits 780 displacement rows and Strut emits 770. At analyze call 55 OpenSees returns -3 and Strut returns 0. Strut also skips exact-zero DisplacementControl increments that OpenSees commits. |
| `opensees_example_ex5_frame2d_analyze_static_push` | Committed steps | Disabled. Solver handoff. Live replay restores 1,011 rows on both sides. At analyze call 62 OpenSees returns 0 and Strut returns -3. The published SSEle1sec1.out section-fiber stress/strain recorder also lacks Strut support. |
| `opensees_example_ex5_frame2d_build_elasticsection` | Drift convention | Disabled. Solver handoff. Reversed-node drift i41-j11 is -9.300896e-6 in OpenSees and +9.300896e-6 in Strut. The Mojo recorder uses signed perpendicular spacing where OpenSees uses its absolute value. |
| `opensees_example_ex5_frame2d_build_inelasticsection` | Numerical response | Disabled. Solver handoff. Full-precision element_local_force element 111 mismatch, component 1. OpenSees 7.184127e+01, Strut 7.104327e+01, absolute error 7.980e-01, relative error 1.111e-02. |
| `opensees_example_ex5_frame2d_eq_uniform_rc_fiber` | Numerical response | Disabled. Solver handoff. Full-precision node 41 mismatch at step 11, component 2. OpenSees -8.959048e-03, Strut -8.959059e-03, absolute error 1.066e-08, relative error 1.190e-06. |
| `opensees_example_ex6_genericframe2d_analyze_dynamic_eq_bidirect` | Committed steps | Disabled. Solver handoff. Recorder step counts differ. OpenSees records 1,011 rows and Strut records 1,010 for node displacements at nodes 44, 11, 12, 13, and 14. The same row count difference appears in the reaction, drift, element, and section recorders. |
| `opensees_example_ex6_genericframe2d_analyze_dynamic_eq_multiplesupport` | Numerical response | Disabled. Solver handoff. Full-precision node 11 mismatch at step 418, DOF 1. OpenSees -7.887858e-03, Strut -7.887847e-03, absolute error 1.128e-08, relative error 1.430e-06. |
| `opensees_example_ex6_genericframe2d_analyze_dynamic_eq_uniform` | Numerical response | Disabled. Solver handoff. Full-precision node 44 mismatch at step 12, component 1. OpenSees -7.623786e-04, Strut -7.623818e-04, absolute error 3.229e-09, relative error 4.236e-06. |
| `opensees_example_ex6_genericframe2d_analyze_dynamic_sine_multiplesupport` | Numerical response | Disabled. Solver handoff. Full-precision node 12 mismatch at step 23, DOF 1. OpenSees -6.017502e-02, Strut -6.017429e-02, absolute error 7.375e-07, relative error 1.226e-05. |
| `opensees_example_ex6_genericframe2d_analyze_static_cycle` | Committed steps | Disabled. Solver handoff. OpenSees emits 780 displacement rows and Strut emits 770. At analyze call 55 OpenSees returns 0 and Strut returns -3. Strut also skips exact-zero DisplacementControl increments that OpenSees commits. |
| `opensees_example_ex6_genericframe2d_analyze_static_push` | Committed steps | Disabled. Solver handoff. Live replay restores 111 rows on both sides. At analyze call 10 OpenSees returns 0 and Strut returns -3. The published SSEle1sec1.out section-fiber stress/strain recorder also lacks Strut support. |
| `opensees_example_ex6_genericframe2d_build_elasticsection` | Numerical response | Disabled. Solver handoff. Full-precision element_local_force element 111 mismatch, component 1. OpenSees 7.184127e+01, Strut 7.104327e+01, absolute error 7.980e-01, relative error 1.111e-02. |
| `opensees_example_ex6_genericframe2d_build_inelasticsection` | Numerical response | Disabled. Solver handoff. Full-precision element_local_force element 111 mismatch, component 1. OpenSees 7.184127e+01, Strut 7.104327e+01, absolute error 7.980e-01, relative error 1.111e-02. |
| `opensees_example_ex7_frame3d_analyze_dynamic_eq_bidirect` | Numerical response | Disabled. Solver handoff. Full-precision node 141 mismatch at step 9, component 2. OpenSees -3.586954e-03, Strut -3.586949e-03, absolute error 4.671e-09, relative error 1.302e-06. |
| `opensees_example_ex7_frame3d_analyze_dynamic_eq_multiplesupport` | Numerical response | Disabled. Solver handoff. Full-precision node 141 mismatch at step 9, component 2. OpenSees -3.586954e-03, Strut -3.586949e-03, absolute error 4.671e-09, relative error 1.302e-06. |
| `opensees_example_ex7_frame3d_analyze_dynamic_eq_uniform` | Numerical response | Disabled. Solver handoff. Full-precision node 141 mismatch at step 9, component 2. OpenSees -3.586954e-03, Strut -3.586949e-03, absolute error 4.671e-09, relative error 1.302e-06. |
| `opensees_example_ex7_frame3d_analyze_dynamic_sine_multiplesupport` | Numerical response | Disabled. Solver handoff. Full-precision node 141 mismatch at step 9, component 2. OpenSees -3.586954e-03, Strut -3.586949e-03, absolute error 4.671e-09, relative error 1.302e-06. |
| `opensees_example_ex7_frame3d_analyze_static_cycle` | Committed steps | Disabled. Solver handoff. OpenSees commits the ten exact-zero DisplacementControl increments at duplicate cycle waypoints (780 rows versus 770). Strut omits these stages because its solver rejects du=0. The published section/fiber recorder set also has unsupported responses. |
| `opensees_example_ex7_frame3d_analyze_static_push` | Constraint and numerical response | Disabled. Solver handoff. Full-precision static pushover differs after gravity. OpenSees has finite-penalty support displacements while Strut enforces the supports exactly. The script also has dependent-diaphragm pushover controls that the same Transformation handler cannot advance in OpenSees. First original mismatch is node 141 DOF 3 (-2.454813e-9 versus 3.835488e-16). |
| `opensees_example_ex7_frame3d_build_rcsec` | Numerical response | Disabled. Solver handoff. Full-precision section_force element 1111 section 1 mismatch, component 2. OpenSees -1.101453e-08, Strut 4.388912e-14, absolute error 1.101e-08, relative error 1.000e+00. |
| `opensees_example_ex7_frame3d_build_wsec` | Constraint compatibility | Fixed. Both engines enforce the diaphragm and supports with Transformation. |
| `opensees_example_ex8_genericframe3d_analyze_dynamic_eq_bidirect` | Numerical response | Disabled. Solver handoff. Full-precision node 30303 mismatch at step 14, component 1. OpenSees -2.662376e-04, Strut -2.662354e-04, absolute error 2.155e-09, relative error 8.093e-06. |
| `opensees_example_ex8_genericframe3d_analyze_dynamic_eq_multiplesupport` | Numerical response | Disabled. Solver handoff. Full-precision node 30303 mismatch at step 15, component 2. OpenSees -3.977047e-03, Strut -3.977041e-03, absolute error 6.443e-09, relative error 1.620e-06. |
| `opensees_example_ex8_genericframe3d_analyze_dynamic_eq_uniform` | Numerical response | Disabled. Solver handoff. Full-precision node 30303 mismatch at step 13, component 2. OpenSees -3.976799e-03, Strut -3.976808e-03, absolute error 9.001e-09, relative error 2.263e-06. |
| `opensees_example_ex8_genericframe3d_analyze_dynamic_sine_multiplesupport` | Numerical response | Disabled. Solver handoff. Full-precision node 30303 mismatch at step 15, component 1. OpenSees -6.697657e-05, Strut -6.698104e-05, absolute error 4.471e-09, relative error 6.675e-05. |
| `opensees_example_ex8_genericframe3d_analyze_dynamic_sine_uniform` | Numerical response | Disabled. Solver handoff. Full-precision node 30303 mismatch at step 64, component 2. OpenSees 1.549850e-02, Strut 1.549848e-02, absolute error 2.237e-08, relative error 1.443e-06. |
| `opensees_example_ex8_genericframe3d_analyze_static_cycle` | Committed steps | Disabled. Solver handoff. OpenSees commits the ten exact-zero DisplacementControl increments at duplicate cycle waypoints (7,800 rows versus 7,790). Strut omits these stages because its solver rejects du=0. Published fiber stress/strain recorders are also unsupported. |
| `opensees_example_ex8_genericframe3d_analyze_static_push` | Constraint and numerical response | Disabled. Solver handoff. Full-precision static pushover differs after gravity. OpenSees has finite-penalty support displacements while Strut enforces the supports exactly. The script also has dependent-diaphragm pushover controls that the same Transformation handler cannot advance in OpenSees. First original mismatch is node 10101 DOF 1 (7.258868e-9 versus zero). |
| `opensees_example_ex8_genericframe3d_build_rcsec` | Numerical response | Disabled. Solver handoff. Full-precision section_force element 20100 section 1 mismatch, component 2. OpenSees -1.062148e-08, Strut -1.490698e-15, absolute error 1.062e-08, relative error 1.000e+00. |
| `opensees_example_ex8_genericframe3d_build_wsec` | Constraint compatibility | Fixed. Both engines enforce the diaphragm and supports with Transformation. |
| `opensees_example_ex9c_build_rcsection_rectunconfinedsymm2d` | Convergence and Tcl error | Disabled. Solver handoff. After repairing the Tcl retry diagnostic, OpenSees commits 24 rows through curvature 0.00125. Strut commits 106 rows through 0.0102. The first differing analyze status is call 12 (OpenSees -3, Strut 0). |
| `opensees_example_ex9c_build_rcsection_rectunconfinedsymm3d` | Convergence and Tcl error | Disabled. Solver handoff. After repairing the Tcl retry diagnostic, OpenSees commits 24 rows through curvature 0.00125. Strut commits 106 rows through 0.0102. The first differing analyze status is call 12 (OpenSees -3, Strut 0). |
| `opensees_example_ex9d_build_rcsection_rectconfinedsymm2d` | Convergence and Tcl error | Disabled. Solver handoff. After repairing the Tcl retry diagnostic, OpenSees commits 118 rows through curvature 0.0102. Strut commits 34 rows through 0.002925. The first differing analyze status is call 10 (OpenSees -3, Strut 0). |
| `opensees_example_ex9d_build_rcsection_rectconfinedsymm3d` | Convergence and Tcl error | Disabled. Solver handoff. After repairing the Tcl retry diagnostic, OpenSees commits 118 rows through curvature 0.0102. Strut commits 34 rows through 0.002925. The first differing analyze status is call 10 (OpenSees -3, Strut 0). |
| `opensees_example_ex9e_build_rcsection_rect2d` | Tcl cutbacks | Fixed. Live Tcl follows the published retry loop. Both engines record all 106 commits and pass curvature and moment checks. |
| `opensees_example_ex9e_build_rcsection_rect3d` | Tcl cutbacks | Fixed. Live Tcl follows the published retry loop. Both engines record all 106 commits and pass curvature and moment checks. |
| `opensees_example_ex9f_build_rcsection_circ2d` | Tcl cutbacks | Fixed. Live Tcl follows the published retry loop. Both engines record all 106 commits and pass curvature and moment checks. |
| `opensees_example_ex9f_build_rcsection_circ3d` | Tcl cutbacks | Fixed. Live Tcl follows the published retry loop. Both engines record all 106 commits and pass curvature and moment checks. |
| `opensees_example_ex9g_build_hollowsection3d` | Tcl cutbacks and moment | Disabled. Solver handoff. Live replay restores all 106 rows. The section moment at row 3 is -1.458152e6 in OpenSees and -1.458155e6 in Strut, a 2.212 absolute error. |
| `opensees_example_rc_frame_gravity` | Missing coverage | Fixed. Both engines record the requested DOFs of nodes 3 and 4 through all ten gravity steps. |
| `opensees_example_shear_frame_viscous_damper` | Numerical response | Disabled. Both engines use alphaM=0.35903906786393491 and pass every displacement (40,960 rows, peak absolute difference 2.193e-11). Node 4 absolute acceleration first fails at step 3,932 (OpenSees 3.131222e+00, Strut 3.131139e+00). The acceleration error alternates sign and peaks at 1.584e-4. In a 5,000-step pinned OpenSees probe, either BandGeneral or Plain numbering changed acceleration by up to 6.29e-5 with identical EnergyIncr iteration counts and less than 1e-13 change in displacement. |
| `opensees_example_simply_supported_beam_solid` | Numerical response | Disabled. Solver handoff. Full-precision node 9 mismatch at step 11, component 1. OpenSees -3.845525e-01, Strut -3.822109e-01, absolute error 2.342e-03, relative error 6.089e-03. |
| `opensees_source_regression_example_3_1` | Initialization | Fixed. Static `initialize` contributes the zero-displacement row before the two load steps. |
| `strut_shell_element_shellnldkgq` | Numerical response | Disabled. Solver handoff. Full-precision node 2 mismatch at step 3, component 1. OpenSees 3.507551e-04, Strut 3.507534e-04, absolute error 1.727e-09, relative error 4.922e-06. |
