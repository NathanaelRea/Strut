# Possible OpenSeesPy bugs

`strut.opensees` matches the pinned OpenSeesPy 3.8.0.0 wheel, including behavior that looks wrong. This file records behavior that only the Python interpreter or wheel shows. Bugs that also affect OpenSees Tcl belong in [opensees-bugs.md](opensees-bugs.md). Line numbers refer to the source in `docs/agent-reference/OpenSees/SRC/`.

Each entry gives the source location, the effect, what Strut does, and where it shows up in tests. The [OpenSeesPy harness](harness.md#openseespy-drop-in-parity) describes how the cases run.

## The Drift recorder misparses its node and direction flags

- **Source:** `recorder/DriftRecorder.cpp:102–152`. The factory tests the node flags with `strcmp(...) < 0` and the DOF and perpendicular-direction flags with nonzero comparisons. The `-jNode` branch indexes its list using the size of the i-node list. The Tcl parser in `recorder/TclRecorderCommands.cpp:1580–1632` recognizes the flags by equality.
- **Effect:** The wheel rejects valid Tcl-form recorder arguments with `WARNING: failed to get dof`. A model with vertical separation along z can fail to initialize the recorder, which leaves no drift file, even when both nodes and the requested DOF are valid.
- **Strut:** The native Tcl and Python Drift commands keep their own recorder implementation. The JSON-to-Python generator records both nodal displacements at 17 significant digits and applies the formula from `DriftRecorder::record` after flushing recorders.
- **Tests:** The OpenSeesPy ports of Examples 5–8 omit the Drift file. The generated megatall smoke case and both 40-step variants exercise drift in the third coordinate direction. See also the [benchmark notes](../benchmark/README.md).

## Nine block2D geometry points halve the element grid

- **Source** `interpreter/OpenSeesElementCommands.cpp:1124–1136`. The element loop uses the number of supplied geometry points to decide whether to halve both subdivision counts.
- **Effect** A 2-by-2 block of four-node quads with nine supplied geometry points generates nine nodes and just one element. The pinned wheel still uses the four-node connectivity for that element.
- **Strut** The Python block command uses the full grid for nodes and halves the element loop when it reads nine geometry points.
- **Test** `test_block2d_with_nine_geometry_points_limits_quad_elements`. The published Python Examples 6.1 and 7.1 exercise four and seven geometry points, respectively.

## wipe retains the last model dimensions

- **Source:** `interpreter/OpenSeesCommands.cpp:970–1010` clears the domain and analysis but leaves `ndm` and `ndf` on `OpenSeesCommands`. The dimension queries use those fields at `interpreter/OpenSeesOutputCommands.cpp:2008–2082`. `domain/node/Node.cpp:66–80` uses the same fields when creating a node.
- **Effect:** A fresh process reports `[0]` for both dimensions and rejects `node()` before `model()`. After `wipe()`, the dimensions from the last model are still visible, and `node()` can use them to create a node in the newly empty domain. Domain time resets to zero.
- **Strut:** The Python front end restores the previous dimensions after clearing the domain.
- **Tests:** `query_helpers` captures creation after a wipe. `malformed_calls` captures the fresh-process error.
- **Builder test** `test_python_wipe_keeps_model_dimensions`.

## Whitespace trimming can return a dangling pointer

- **Source:** `interpreter/PythonModule.cpp:108–128` takes the UTF-8 pointer from a temporary Unicode substring and decrements its reference count before returning the pointer.
- **Effect:** A command with surrounding whitespace can read freed storage while matching the trimmed name or option.
- **Strut:** The Python front end copies strings into owned values and trims the copies when the command reads them.
- **Tests:** `test_path_series_arguments` accepts a whitespace-padded `Path` time-series type. The parity corpus uses unpadded type names.
- **Builder test** `test_typed_argument_words_trim_owned_strings` checks trimming of owned strings.

## The integer reader admits floats at its type check

- **Source:** `interpreter/PythonModule.cpp:137–155` calls `PyLong_AsLong` on objects that pass a type check for integers, floats, or booleans, then stores the result in a C `int`.
- **Effect:** A Python float fails the conversion even when it represents an integer. A Python integer that fits in C `long` is narrowed to C `int` without a separate range check.
- **Strut:** `ValueArgs.integer` rejects floats and narrows boxed integers through `Int32` on the supported target.
- **Builder test** `test_typed_argument_integer_conversion` checks float rejection and integer narrowing.

## eleForce accepts a component one past the end of the force vector

- **Source:** `interpreter/OpenSeesOutputCommands.cpp:1170–1183` compares the zero-based component to the vector size using a strict inequality.
- **Effect:** Asking for the one-based component `size + 1` can read past the vector.
- **Strut:** The session rejects components greater than the vector size.
- **Tests:** `test_node_and_element_query_types` checks the rejection. The `elastic_truss` parity case queries the full vector.

## The elastic 2D beam `deformations` recorder writes time alone

- **Source:** `element/elasticBeamColumn/ElasticBeam2d.cpp:1504–1531`, in `ElasticBeam2d::setResponse`, checks `deformatons` (missing the second "i") beside the valid `basicDeformations` and `basicDeformation` aliases.
- **Effect:** The published elastic portal and cantilever earthquake examples request `deformations`. With `-time`, the recorder writes time alone.
- **Strut:** The Python front end suppresses those elastic 2D beam response columns and keeps the time column.
- **Tests:** `doc_example1b` and `doc_example2a` capture the time-only files.
- **Builder test** `test_python_elastic_beam_deformations_recorder_keeps_time_only`.

## KrylovNewton silently ignores a standalone `-initial`

- **Source:** `interpreter/OpenSeesCommands.cpp:2563–2605`, in `OPS_KrylovNewton`, consumes unknown option tokens without a diagnostic.
- **Effect:** `algorithm('KrylovNewton', '-initial')` keeps the default current tangents. The recognized options are `-iterate initial` and `-increment initial`.
- **Strut:** The Python front end ignores the standalone `-initial` token and keeps the other arguments.
- **Tests:** `doc_example3b` exercises the standalone flag on its pushover retry.
- **Builder test** `test_python_krylov_newton_ignores_bare_initial_flag`.

## KrylovNewton needs a convergence test when it is selected

- **Source** `interpreter/OpenSeesCommands.cpp:1886–1923, 2606–2614`.
- **Effect** If the analysis has no convergence test, the KrylovNewton factory prints an error and returns no algorithm. The Python command still returns success and retains the current algorithm.
- **Strut** Preserves the current algorithm and reports the same diagnostic. A test installed by a preceding analysis also satisfies the factory.
- **Cases** Example4a–4d select KrylovNewton after `wipeAnalysis()` and issue their first `test` afterward. The pinned setup runs Newton.

## NewtonLineSearch dereferences a null option for a bare number

- **Source:** The pinned Tcl parser in `tcl/commands.cpp:4154–4224` skips an unrecognized word, including a positional tolerance, and keeps the default line-search tolerance of 0.8. The wheel's `OPS_NewtonLineSearch` in `interpreter/OpenSeesCommands.cpp:2864–2935` calls `strcmp` on the result of `OPS_GetString` without checking for null. The Python argument reader in `interpreter/PythonModule.cpp:233–252` returns null for a numeric object.
- **Effect:** A bare numeric tolerance passes a null pointer to `strcmp` in the wheel, while Tcl ignores the word.
- **Strut:** The JSON-to-Python generator omits the bare number to keep the Tcl parser's effective tolerance. The Tcl generator keeps the original argument.
- **Tests:** The 40-step megatall transient chain contains positional tolerances of 0.75 and 0.8.

## A transient integrator set during static analysis is dropped

- **Source:** `interpreter/OpenSeesCommands.cpp:511–519` deletes a transient integrator requested while a static analysis is active. `setHandler` at lines 430–439 also refuses to replace the handler while an analysis exists.
- **Effect:** A later `analysis('Transient')` can supply Newmark's default 0.5 and 0.25, losing the configured coefficients.
- **Strut:** Generated Python scripts call `wipeAnalysis` between stages that set up independent analyses. Domain state and frozen loads persist. Stages marked to resume the integrator keep it.
- **Tests:** The megatall smoke case exposes the warning. Both 40-step variants request Newmark 0.55 and 0.2765625 after gravity.

## RCTBeamSectionUniMat2d uses different geometry integration from the Tcl alias

- **Source** `interpreter/OpenSeesSectionCommands.cpp:286` registers `OPS_RCTBeamSectionUniMat2d`. The factory in `material/section/integration/RCTBeamSectionIntegration.cpp:223–249` creates a uniaxial FiberSection2d.
- **Effect** OpenSeesPy accepts uniaxial concrete and uses a shared centroid for all fibers in this variant. Its section force has axial and moment components. The Tcl alias requires nD concrete, centers steel separately, and adds shear.
- **Strut** Mirrors the OpenSeesPy dispatch and section response.
- **Tests** `test_python_rct_beam_section` compares both Python factory variants against the pinned wheel through loading and reversal.

## Typed copies of the elastic plane-stress materials can crash

- **Source** `material/nD/ElasticPlaneStress.cpp:145–152` and `material/nD/ElasticOrthotropicPlaneStress.cpp:160–167` implement only the untyped `getCopy()`. In `material/nD/NDMaterial.cpp:127–135`, the base-class typed copy of a plane-stress material dereferences the result of requesting a 3D copy.
- **Effect** Both factories construct successfully in OpenSeesPy 3.8.0. Using either with a plane-stress `quad`, `SSPquad`, or `PlateFromPlaneStress` hits the null copy. The IGA Kirchhoff–Love shell uses the untyped copy and runs.
- **Strut** Uses the material laws directly in a native plane-stress continuum. The orthotropic law preserves its independently supplied Poisson ratios and the resulting nonsymmetric tangent when the ratios are nonreciprocal.
- **Tests** `test_native_tcl_elastic_plane_stress.py` checks uniform membrane extension and the two normal stresses. Equivalent pinned IGA membrane runs give right-edge extensions of 0.096 and 0.0954.

## nD MinMax limits in-plane strain and forwards material recorder responses

- Source: `SRC/material/nD/MinMaxNDMaterial.cpp:153` computes two principal strains using only components xx, yy and xy for three-dimensional materials. At line 233 a failed wrapper returns zero stress, and at line 489 recorder requests go directly to its constituent.
- Effect: a three-dimensional load can exceed a prescribed limit along z without failure. After failure, equilibrium uses zero stress and a reduced tangent while material stress and strain recorders still report the constituent's last state.
- Strut: uses the same in-plane criterion, retains the constituent trial response when failure occurs, and reports the same material recorder values.
- Parity test: `test_minmax_nd_cyclic`.

## multipleNormalSpring builds its initial tangent before assigning the spring height

- **Source** `SRC/element/HUelements/MultipleNormalSpring.cpp:431–450` divides the initial tangent by `hgt`. The element first assigns `hgt` in `setUp` at `:998–1004`.
- **Effect** The pinned OpenSeesPy binary produces a nonfinite initial tangent. A direct probe with `Newton -initial` returns `-3` with a NaN norm, while current-tangent Newton converges for the same model.
- **Strut** Preserves the nonfinite initial stiffness and uses the element length for trial strain and the current tangent. In batch Tcl, BandGeneral reports a singular-matrix abort for the initial-tangent probe.
- **Tests** The `multiple_normal_spring` parity case compares the finite cyclic response under current-tangent Newton.

The same constructor accepts the `square` shape keyword in the factory and then terminates the process at `:425–428`. Strut reports a command error for this unsupported shape. The parity case uses the working round shape.

## multipleNormalSpring commits only the first nDivide spring states

- **Source** `SRC/element/HUelements/MultipleNormalSpring.cpp:578–618` iterates over `nDivide` materials when committing and reverting. The trial loop at `:652–675` evaluates `nDivide * nDivide` materials.
- **Effect** The remaining springs keep their initial committed states throughout the load history. Inelastic unloading can diverge from a model that commits the entire mesh.
- **Strut** Creates a trial state for every spring and commits or reverts only the first `nDivide`.
- **Tests** The `multiple_normal_spring` parity case uses nine nonlinear spring states and reverses the load twice after the springs yield.

## CapPlasticity ignores the optional shape parameters

- **Source** `SRC/material/nD/CapPlasticity.cpp:44–116` uses an optional-read condition of ten total arguments. At that point five arguments remain, and the parser tries to read ten. The independent Tcl parser at `SRC/runtime/commands/modeling/material/nDMaterial.cpp:822–920` reads the complete optional group.
- **Effect** OpenSeesPy ignores the full ten-value group, while five extra values produce an error. The pinned Tcl executable accepts and applies all ten values. An incomplete group can crash the Tcl executable.
- **Strut** Uses the corresponding argument handling in each frontend and reports an incomplete Tcl group as a command error.

## BeamContact3Dp reports the second primary moment in its secondary force response

- **Source** `SRC/element/UWelements/BeamContact3Dp.cpp:1763–1766` reads three components beginning at `BC3Dp_NUM_DOF - 6`. The element has 15 DOFs, and the secondary translation block begins at index 12.
- **Effect** The `force` and `forces` recorder aliases read entries 9–11, which are the second primary node's moments.
- **Strut** Preserves the recorded slice. The global resisting force includes the actual secondary forces.
- **Tests** The `beam_contact_3dp` parity case checks the force and primary reaction aliases while the primary beam rotates.

## BeamContact3Dp clears the gap while open and lags pressure until the next step

- **Source** `SRC/element/UWelements/BeamContact3Dp.cpp:503–520` clears the gap when open, and computes the multiplier only when the previous step was in contact. `:397–401` tests the stored gap to set the next contact flag.
- **Effect** The penalty contact flags and normal pressure depend on when a step opens or re-closes. The pressure can remain zero during the first closing trial after an open step.
- **Strut** Applies the same gap and previous-step rules.
- **Tests** The `beam_contact_3dp` parity case opens and re-closes the contact and compares all three scalar material forces through the cycle.

## VonPapaDamage requires an untyped-copy adapter for ordinary elements

- **Source** `SRC/material/nD/VonPapaDamage.cpp:302–319`, `SRC/material/nD/NDMaterial.cpp:127–150`, and `SRC/material/nD/InitStressNDMaterial.cpp:145–173,302–322`.
- **Effect** OpenSeesPy registers VonPapaDamage. The material implements only the untyped copy method. Direct quad, plate and layered membrane construction can dereference a missing typed copy. The scalar InitStressND adapter accepts an untyped copy and its initializer ignores the scalar stress for orthotropic plane stress.
- **Strut** Uses the same adapter for quads and for PlateFromPlaneStress layers. It accepts the scalar stress in the constructor and preserves the adapter's zero initial strain.
- **Tests** The wrapped quad and ShellMITC4 PlateFiber cases use a nonzero scalar stress argument and compare cyclic response after fatigue updates.

## VonPapaDamage exposes different stresses for equilibrium and fatigue

- **Source** `SRC/material/nD/VonPapaDamage.cpp:405–409,466–487,1037–1135,1169–1188`.
- **Effect** The equilibrium stress uses total strain. The fatigue update subtracts permanent strain while collecting stress extrema. The parameter path truncates the floating-point `calculateNJUMP` argument to an integer, then keeps the calculated damage derivatives for the next cycle jump. Resetting extrema leaves those derivatives and accumulated damage intact.
- **Strut** Preserves the two stress computations, the parameter conversion, and the update order.
- **Tests** The wrapped quad and PlateFiber cases compare stresses or section forces through repeated `calculateNJUMP`, `advanceDamageState`, and `resetMaxStress` updates.

The constructor at `VonPapaDamage.cpp:285–289` declares local damage derivatives that shadow its member variables. Strut initializes its member derivatives to zero so an advance before the first calculation leaves the response intact.

## ShearPanel reuses gammaK1 for all damage parameters

`OPS_ShearPanelMaterial()` in
`SRC/material/uniaxial/ShearPanelMaterial.cpp:118–139` reads the 15 damage
parameters and passes the first value as every coefficient, exponent and
limit. The Tcl dispatcher passes each value separately. Strut uses this
repeated value on the OpenSeesPy-compatible frontend.
`test_shear_panel_tester.py` compares the pinned Python response for
different damage inputs with the same gammaK1 and covers both constructor
sizes.

## Spatial dispBeamColumnNL local force uses the planar output layout

- **Source** `element/dispBeamColumn/DispBeamColumnNL3d.cpp:1756–1776`.
- **Effect** The local force response overwrites only entries zero through five of the shared twelve-entry force vector with the planar local layout. The last six entries retain the previous global response. In a multi-element model, querying local force before that element's global force can expose entries from another element.
- **Strut** Reproduces the overwritten layout and corresponding global tail for the queried element.
- **Tests** `disp_beam_nl_3d` calls each global force response before its local force response.

### The Python `genericCopy` factory loses the source switch

- Source `SRC/element/generic/GenericCopy.cpp` in `OPS_GenericCopy`. The parser consumes consecutive integer node tags and expects to read `-src` immediately after the integer scan fails.
- OpenSeesPy 3.8.0 has a factory registration, but the documented `genericCopy tag -node … -src tag` form fails with `WARNING expecting -src srcTag`. The pinned Tcl build accepts that same form through its Tcl parser.
- Strut implements the Tcl command and JSON input. The `strut_parity_elem_generic_copy` and `strut_parity_elem_generic_copy_mass` cases use the working Tcl factory.

### Joint3D rejects the valid constructor in OpenSeesPy

- Source `SRC/element/joint/Joint3D.cpp`, `OPS_Joint3D`. After consuming the constructor fields, the parser checks that twelve arguments remain to select the undamaged case.
- The valid form therefore reaches the unimplemented damage error in pinned OpenSeesPy. The Tcl factory accepts the form and creates the nine-DOF center node. Strut implements the Tcl constructor and JSON input.

## Equation constraints depend on the constraint handler

- **Source** `domain/constraints/EQ_Constraint.cpp:49–114`, `analysis/handler/PlainHandler.cpp:196–228`, and `analysis/handler/TransformationConstraintHandler.cpp`.
- **Effect** The pinned Python release registers `equationConstraint`. Transformation leaves equation constraints inactive. Plain ignores weighted or multi-term equations and treats a one-term unit equation as a fixed constrained DOF without transferring its load to the retained DOF. Penalty and Lagrange enforce the equation.
- **Strut** Preserves the handler-dependent behavior and uses the existing penalty assembly or exact elimination for the corresponding constrained solves.
- **Parity** `test_equation_constraint` exercises a weighted two-term equation under each handler.

## Unbound random variables have no initialized parameter index

`ReliabilityDomain::getParameterIndexFromRandomVariableIndex` in
`SRC/reliability/domain/components/ReliabilityDomain.cpp` allocates an
uninitialized index array and assigns only slots with linked parameters.
After a structural `wipe`, `getRVParamTag` can pass an indeterminate index
to `Domain::getParameterFromIndex` even though the random variable still
exists. Strut deterministically raises an error for unbound random
variables. `test_random_variable_parameter_linkage` covers this state
without assuming the index reported by the pinned release.

## Process timer and diagnostic precision

`SRC/interpreter/OpenSeesCommands.cpp` constructs a Timer eagerly. The pinned
OpenSeesPy build takes the `TIMER_USE_MPIWTIME` branch in
`SRC/utility/Timer.cpp`, which leaves the initial wall timestamp unspecified.
The first `stop` can print an elapsed value before any `start`. Strut also
prints a wall-clock report then, using its monotonic clock's initial origin.
After `start`, each `stop` measures from that same start until another
`start` resets it, including across `wipe`.

The Python diagnostic stream in `SRC/interpreter/PythonStream.cpp` formats
the value passed to `err_out` independently of `StandardStream::setPrecision`.
Strut accepts `setPrecision` and retains the timer's six significant digits.
Covered by `tests/unit/test_process_timer.py::test_python_process_timer`.

## Line mesh subdivision and mesh removal

`LineMeshGenerator::meshLine` in `SRC/element/PFEMElement/LineMeshGenerator.cpp`
rounds the ratio of segment length to requested size to the nearest integer.
A segment shorter than half the requested size contributes no element. Its
endpoints still belong to the mesh. The input positions include trial nodal
displacements, including uncommitted edits.

The `remove` fallback in `SRC/interpreter/OpenSeesMiscCommands.cpp` prints a
warning for `remove('mesh', tag)` and leaves the mesh and generated objects
in the domain. Strut follows those behaviors. `wipe` clears mesh memberships
and retains the preferred start node tag, which lives in a static field in
`SRC/element/PFEMElement/Mesh.cpp`. See `tests/unit/test_line_mesh.py`.

## Single-rank parallel equation numbering

`ParallelNumberer::numberDOF` in `SRC/analysis/numberer/ParallelNumberer.cpp`
inserts sorted graph vertex tags into a zero-filled ID using a membership
test. Vertex tag zero already compares present. On the pinned single-rank
`ParallelPlain` path, the first DOF group therefore moves to the last slot.
Strut preserves that order. `ParallelRCM` runs the reverse Cuthill-McKee
graph traversal on the local model. See `tests/unit/test_single_rank.py`.

- **dispBeamColumn3dID dispatch recurses.** The wrapper in `SRC/interpreter/OpenSeesElementCommands.cpp` calls itself when the model is three-dimensional. A two-node spatial model with six DOFs per node, a linear transformation and a Lobatto-integrated elastic section never returns from the valid Python factory call. The pinned Tcl executable does not register it. The factory audit excludes this name. No numerical parity case can construct the reference element.

## NDTest pressure-independent soil trial state

`PressureIndependMultiYield::setTrialStrain` in
`SRC/material/nD/soil/PressureIndependMultiYield.cpp` stores an increment.
`getStress` integrates it, `getStrain` reports committed strain, and
`commitState` commits the current trial stress even if a new strain increment
has not been evaluated. `NDTest GetResponse stress` reads the seven-component
committed response, including the stress ratio. Strut preserves these
distinctions in `tests/unit/test_python_ndtest.py`.

## printModel file options and metadata

`OPS_printModel` in `SRC/interpreter/OpenSeesCommands.cpp` resolves JSON and
file options as it reads them. A filename consumes a second token, and JSON
must appear before the filename to produce a complete export. In
`SRC/interpreter/OpenSeesOutputCommands.cpp`, the node and element selectors
reset the parser to an absolute argument index when no explicit `-flag` was
given. Direct selected tags work on stderr. Selection with a file path needs
an explicit flag. Strut follows these forms.

The JSON writer in `SRC/utility/SimulationInformation.cpp` emits repeated
`type` keys for repeated metadata flags and writes strings without escaping.
Strut preserves the emitted order and persistence of metadata and units across
`wipe`. See `tests/unit/test_python_print_model.py`.

## sensSectionForce uses the section order when exporting a selected component

- **Source** `SRC/interpreter/OpenSeesOutputCommands.cpp`, `OPS_sensSectionForce`, passes the address of the requested component and the full vector width to `OPS_SetDoubleOutput`.
- **Effect** OpenSeesPy returns a vector for a supported response. A component after the first leaves the last entries outside the reference vector. Tcl returns the selected scalar.
- **Strut** Returns the in-range entries beginning at the requested component and fills the rest of the list with zeros.
- **Tests** The pinned planar displacement beam probe returns two entries for component 1 and returns the moment derivative as the first entry for component 2.

The parallel-beam probe also observed a bending sensitivity that differed by
`7/12` when `DispBeamColumn2d::getResponseSensitivity` ran in a shared OpenSeesPy
test process. In a fresh process the pinned reference returned the analytic
derivative, which Strut computes directly. `test_parallel_beams_section_force_sensitivity`
runs the reference in a subprocess and compares both section force components.

## Planar remesh retains old elements when every triangle is rejected

`TriMesh::remesh` in `SRC/element/PFEMElement/TriMesh.cpp` only clears old
elements of a mesh with at least one newly assigned triangle. When an alpha
value rejects every triangle, the old mesh remains, and any missing pressure
nodes still get created for participating nodes. Strut preserves both effects.
The planar remesh parity test covers a rejected mesh between two successful
remeshes.

## IGA surface patch metadata

`OPS_IGASurfacePatch` in `SRC/domain/IGA/IGASurfacePatch.cpp` accepts
`-elementStartTag`, but `IGASurfacePatch::setDomain` tags each generated
shell with the patch tag plus its one-based span index. The patch also has
class tag 1 through its Subdomain base class. Its `IGAWeight` response is
empty in OpenSeesPy 3.8.0 even when non-unit control-point weights affect
the shell geometry. Strut follows these behaviors in
`tests/unit/test_python_iga.py`.

`IGAKLShell::formResidAndTangent` in `SRC/element/IGA/IGAKLShell.cpp`
uses the last committed nodal displacements to update the tangent geometry
even in linear geometry mode. As a result, a force query after a successful
step uses the updated stiffness rather than the stiffness that balanced
the applied loads during that step. Strut refreshes the element stiffness
at commit and preserves this output in the loaded plate test.

## IGA linear shell residual can reuse nonlinear shell forces

`IGAKLShell::formResidAndTangent` in `SRC/element/IGA/IGAKLShell.cpp`
stores `fiem` and `fieb` in static vectors. It fills them only in nonlinear
geometry mode, then adds them to the residual in both modes. If a nonlinear
shell has the same DOF count, its last integration-point force can enter a
later linear shell, even after `wipe`. Strut keeps element residuals local.
The cases in `tests/unit/test_python_iga.py` run the pinned linear models
before the pinned nonlinear models to keep the reference runs independent.

## PolakHe cleanup in OpenSeesPy

In `SRC/interpreter/OpenSeesReliabilityCommands.cpp:1856–1885,2043–2054`, the search direction and merit checker both reference the same PolakHe object. Cleanup deletes both pointers at lines 177–185. Calling `wipeReliability()` after a completed FORM analysis terminated the pinned Python process with a segmentation fault. Strut stores the search configuration by value. The PolakHe numerical comparison in `test_form_sorm_reliability.py` reads the pinned design point in a separate process.

### Equation constraints survive wipe

OpenSeesPy 3.8.0 leaves equation constraints in the domain during `wipe()`.
`SRC/domain/domain/Domain.cpp::Domain::clearAll` clears the SP and MP stores
and omits the EQ store. The next model can add an identical equation on
reused node tags. The Lagrange handler then creates one multiplier for
each copy in `SRC/analysis/handler/LagrangeConstraintHandler.cpp::handle`.
The duplicate saddle-point rows make the second static solve singular
(`analyze(1)` returns `-3`). Strut clears equation constraints on `wipe()`.
The reference comparisons in `test_mixed_equation_constraints.py` use
a fresh OpenSeesPy process per model.
When a retained node no longer exists, the constructor in
`SRC/analysis/fe_ele/penalty/PenaltyEQ_FE.cpp:86–94` exits the pinned
process with status 255.

## NDTest strength updates reapply confinement scaling during plastic initialization

`material/nD/soil/PressureIndependMultiYield.cpp:652–671` rebuilds the
committed surfaces and scales the current moduli immediately when friction
or cohesion changes. If plasticity has yet to initialize, `elast2Plast`
at lines 293–322 scales the moduli again on the first plastic material
response. The response immediately after a strength update still uses the
old trial surfaces until the next stress evaluation, while the committed
stress ratio uses the rebuilt surfaces.

Strut preserves this order. `test_ndtest_pimy_updates_strength_surfaces`
compares committed stress ratios, trial stresses, and tangents before and
after strength changes in both elastic and plastic stages.


## Beam integration weights at the right endpoint

`SRC/element/forceBeamColumn/SimpsonBeamIntegration.cpp::getSectionWeights`
sets the right endpoint weight, then overwrites it when the number of points is even.
For four points on a four-unit beam, the last weight is 16/9.
`RegularizedHingeIntegration.cpp::getSectionWeights` similarly reads the
already-modified left residual as the right endpoint weight for a two-point
base rule. Strut preserves both behaviors. The loaded beam cases in
`test_python_loaded_integration_rule` compare section locations, weights,
tags and displacements at two lengths.

## MPIDiagonal keeps the first system's dimensions across domains

`SRC/system_of_eqn/linearSOE/diagonal/MPIDiagonalSolver.cpp:88` caches the system
size and shared-DOF count in function-local static variables. A subsequent
domain with a different equation count can read or write beyond its vectors,
even after `wipe()`. The pinned wheel can terminate the Python process in this
case. Strut uses the current domain's equation count. The pinned solves in
`tests/unit/test_diagonal_soe.py` run in separate processes to retain the static,
transient, residual, and pivot comparisons.

## Spatial frame earthquake histories depend on equation ordering

The pinned Ex7 and Ex8 frame runs produce different stepwise section and
reaction outputs when the numberer changes between RCM and Plain. The direct
Tcl manifests for these earthquake cases document the reference comparisons and
use response parity after the first 10 gravity rows. The exact OpenSeesPy ports
use those same recorder classifications, strict gravity prefix, response
metrics, and tolerances. Python call arguments, return values, and recorder
history lengths remain checked.

Against the pinned Python traces, the first strict output mismatch in each port
is at row 11, the first transient step. The largest normalized response errors
with Strut are:

| Python port | Recorder and metric | Normalized error |
| --- | --- | ---: |
| Ex7 bidirectional earthquake | Section 5 force running minimum | 1.046e-6 |
| Ex7 uniform earthquake | Section 5 deformation running maximum | 3.408e-6 |
| Ex8 uniform earthquake | Node 10201 reaction running minimum | 3.063e-5 |

## A 3D truss can leave Z forces in a subsequent 2D truss recorder

- **Source** `SRC/element/truss/Truss.cpp::setDomain` assigns the class-wide `trussV6` force vector to both 3D trusses with three DOFs per node and 2D trusses with three DOFs per node. `Truss::getResistingForce` writes only the translational components for the element's spatial dimension.
- **Effect** A 3D axial-force query can populate both Z entries. A subsequent six-DOF 2D truss can report those stale entries as end moments, including after `wipe`. The pinned 3.8.0 wheel reproduced the stale values in mixed beam/truss XML recorders.
- **Strut** The 2D truss force response reports zero end moments.
- **Tests** `test_python_xml_recorders_match_pinned_metadata_and_rows` runs its pinned model in a fresh process and checks every response column and metadata group.

## All-section stiffness and flexibility queries can crash

OpenSeesPy 3.8.0 exits with SIGSEGV for `eleResponse(tag, "section",
"stiffness")` and `eleResponse(tag, "section", "flexibility")` on
the planar and spatial force- and displacement-based beam-columns in
`scripts/check_element_responses.py`. The all-section branches of
the 2D and 3D `ForceBeamColumn` and `DispBeamColumn` response handlers
add each section's matrix response to a composite.
`SRC/recorder/response/CompositeResponse.cpp`,
`CompositeResponse::addResponse`, stores those responses without
initializing the composite's output for matrix data. Strut returns an
empty list for these probes. The numbered section forms
return their individual matrices.

The beam section inventory also isolates invalid `fiberIndex` probes.
The wheel and Tcl both crash on those probes. See
[Out-of-range planar fiberIndex can crash](opensees-bugs.md#out-of-range-planar-fiberindex-can-crash).

## zeroLengthND can ignore an optional uniaxial tag

- **Source** `element/zeroLength/ZeroLengthND.cpp` calls `OPS_GetIntInput` for the optional scalar material tag with the count still set to four from the preceding integer list.
- **Effect** In OpenSeesPy 3.8.0, an optional tag followed by `-orient` can be consumed without installing the uniaxial material. The element then rejects material responses such as `energy` and `TempElong` that would have reached that material.
- **Strut** Retains the explicit optional spring supported by the Tcl input path and forwards the uniaxial response when the nD material declines it.
- **Case** A planar `zeroLengthND` with an ElasticIsotropic material and a Steel01 tag before `-orient`.

### N4BiaxialTruss can crash when both materials reject a response

In OpenSeesPy 3.8.0, `N4BiaxialTruss::setResponse` in
`SRC/element/truss/N4BiaxialTruss.cpp` returns a composite response even
when both materials return null. The empty composite has no result vector.
Queries with `strainAndStress`, `stresses`, and `strains` on its Steel01
materials terminate the wheel with SIGSEGV. The isolated response harness
covers both 2D and 3D and the `material`, `material 1`, and `-material`
forms. Strut returns an empty list for these requests and retains the time
column in a recorder with `-time`.

## zeroLengthImpact3D can report different contact forces for query aliases

- **Source** `SRC/domain/domain/Domain.cpp::getElementResponse` handles `forces` directly and sends `force` through `ZeroLengthImpact3D::setResponse` and `getResponse`. Both paths reach `getResistingForce` and recompute the contact residual.
- **Effect** In the isolated `zeroLengthImpact3D` inventory case, OpenSeesPy 3.8.0 has returned a normal component of `-23.604394703182194` for `force` and `-23.760183713877264` for `forces`. The pinned Tcl executable returns the latter for both. The cause of the wheel's inconsistent result was not isolated.
- **Strut** Both frontends use the same committed response for the two names, matching the pinned Tcl result.
- **Case** `scripts/check_element_responses.py --tcl-session --element zeroLengthImpact3D`.

## The Python TripleFrictionPendulumX example can crash during transient analysis

The pinned wheel can terminate or hang in the original
`EXAMPLES/ExamplePython/TripleFrictionPendulumX.py`. One parity-runner
trace failed in `analyze(1, dt)` at line 185 after differentiating the
imposed displacement history. The trace identified the transient
analysis call without isolating the failing C++ operation.
`SRC/element/frictionBearing/TripleFrictionPendulumX.cpp:1706–1735` also
contains the initial history read described in the Tcl bearing notes.

Strut initializes its bearing history explicitly. Its Python frontend
rejects the full example's transient builder state. The default
`source_triplefrictionpendulumx` case starts at time 0.01 before
constructing the bearing and compares the nodal displacement and element
force after ten gravity steps. The unchanged full script remains available
for opt-in reference diagnostics.

```sh
uv run tests/validation/openseespy_oracle.py source_triplefrictionpendulumx_transient --backend openseespy.opensees
```

## The Python reliability evaluator retains stale nodal response parameters

- **Source** `SRC/reliability/domain/functionEvaluator/PythonEvaluator.cpp::runAnalysis` refreshes the Python parameter dictionary after analysis. Its loop that would first update implicit response parameters is commented out. `TclEvaluator.cpp::runAnalysis` runs that loop.
- **Effect** The published Python portal-frame evaluation uses the initial zero displacement in its limit-state parameter after analysis. It reports a starting limit-state value of 0.15. Tcl refreshes the displacement and reports 0.053118.
- **Strut** Python retains the stored parameter value when it refreshes the evaluator namespace. Tcl samples the new displacement.
- **Case** `source_reliability_portalframe`.
