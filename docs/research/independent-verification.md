# Independent mathematical verification for Strut and OpenSees

The [runnable suite](../verification.md) now includes tangent and trial-state checks, analytical structural tests, randomized material histories and a manufactured solution. See [measured results and current limits](../verification-mechanics.md) for the implementation status. The roadmap below preserves the original research proposal.

**Recommendation.** Start with a CPU-only runner that asks three questions of each engine separately. Does the reported tangent differentiate the response actually returned? Does the result depend on a trial that was never accepted? Does an independent equation or physical constraint predict the same response? All three checks belong in the first release.

The [reproducible experiments](verification-probes.md) show why. In both engines the JankowskiImpact tangent has the opposite sign to the derivative, a superseded Hardening trial changes a later stress, and grouping parallel springs changes their stiffness by 50% even though both assembled tangents match their force slopes. An initial surface-mass eigenvalue check favors Strut. At first yield a stable centered slope is meaningless as a classical derivative. These small counterexamples cover different failure modes before investing in a general framework.

Keep [3.8.0 parity](../harness.md) authoritative for **compatibility**. Leave the solver, parity tolerances, references, and suspected-bug behavior unchanged. The original proposal includes a [review of established V&V methods and package practice](mechanics-verification-sources.md). It makes no experimental validation claims.

## Decide exactly what failed

Write down the quantity, equation, approximation, admissible domain and evidence needed to reject a claim **before** running a case. An engine can pass one row and fail another.

| Question | Decisive evidence for this case | Limit on interpretation |
| --- | --- | --- |
| Did the implementation return the specified operator? | A smooth branch, reproducible slope, verified coordinates and an explicit derivative contract, or a violated exact identity | A derivative failure alone does not say the stress is wrong. |
| Is the discretization or approximation adequate? | Separately check the declared secant, frozen, continuum, stabilized or algorithmic formula. Refine the increment, mesh or local tolerance and measure output and convergence cost. | A deliberate approximation can match its specification and slow Newton. Unknown intent stays open. |
| Is the mathematical model sound for its stated assumptions? | Independently derive the equations from energy, balance, yield/flow and limiting cases. Exhibit an inadmissible result even with accurate integration. | A rate-dependent overstress law may legitimately exceed a static yield surface. A deficient model may be implemented perfectly. |
| Is this particular numerical solution resolved? | Estimate mesh, time, quadrature and iteration errors in the specified quantity of interest, with uncertainty. | One converged Newton solve or one matching mesh cannot answer this. |
| Does the model predict the experiment? | Compare predeclared outputs on held-out tests with measured boundary conditions, instrument uncertainty, parameter uncertainty and numerical error. | A mismatch can come from inputs, test setup, calibration or model form. Diagnose those separately. |

This separation follows [ASME V&V 10](https://www.asme.org/codes-standards/find-codes-standards/standard-for-verification-and-validation-in-computational-solid-mechanics/2019) and [BISON's verification practice](https://mooseframework.inl.gov/bison/assessment/verification.html). Combine three sources of evidence. Finite differences establish internal consistency. Metamorphic relations and invariants test necessary consequences with few assumptions. Independently derived values or convergence orders test specified equations. Even an exact reference only answers its stated question.

Store **one verdict per engine, case, claim and branch**, plus a separate parity link. Use `pass`, `contradicted`, `inconclusive`, `inapplicable`, `unsupported` and `execution_error`. Attach reasons such as kink, budget exhausted, inconsistent reads, singular local solve or unspecified operator. Record an observed discrepancy even when interpretation remains open.

- If both contradict the same independent prediction, report both observations and the common violated claim. Shared source ancestry makes them correlated evidence.
- If only one contradicts it, identify the engine and supported alternative, with the same controls and uncertainty for both. The rule works in either direction.
- If both pass but differ elsewhere, narrow the claim or investigate definition and tolerance differences. Agreement alone earns no verdict. If one interface cannot expose trial state, the other engine's result cannot stand in for it.

## Repository audit

Audited at `50ed6f95e76d906661cf62692baf78d0ecc676ed`. After reference setup and sequential CLI and Python builds, I ran `uv run scripts/command_coverage.py --json /tmp/strut-vv-inventory.json`. [The probe](../../scripts/command_coverage.py) found 465 registered families and 462 eligible families, matching the [command inventory](../supported-commands.md). That is 160 uniaxial, 81 nD, 43 section and 178 element families. Recognition of one spelling says little about supported options or measurable quantities. Exclude the three release exclusions and retain Python-only flags, aliases and unavailable forms.

There were 1,072 `tests/validation/*/direct_tcl_case.json` manifests, 1,022 explicitly enabled, 47 disabled and three without an explicit flag. The [parity index](../parity-coverage.md) describes a differently scoped set of 708 entries and 182 converter families. Neither count measures mathematical coverage. Some [upstream examples](../../tests/validation/opensees_source_verification_planar_truss_elastic/direct_tcl_case.json) cite 3.7.1 scripts. Record input provenance separately from the binary that executes them.

| Reuse | What it provides | Boundary to respect |
| --- | --- | --- |
| [Case comparison](../../scripts/compare_case.py), [history metrics](../../scripts/response_parity.py), [Python oracle](../../tests/validation/openseespy_oracle.py) | Manifests, recorder mapping, reversal detection, signed work, isolated processes, typed traces and digests | Reuse transport and inputs. Keep reference files, parity scaling, comparison thresholds and expected outputs outside the verifier. Signed loop work between engines does not establish energy balance. |
| [Scalar tester](../../src/mojo/materials/uniaxial/tester.mojo), [hinge paths](../../tests/unit/test_run_material_compare.py), [commit dispatch](../../tests/mojo/test_uniaxial_commit_dispatch.mojo) | Trial sequences, varying commit cadence, state comparisons, rate and damping access | [Material path](../../src/mojo/material_path.mojo) accepts rate and dt but commits each row and writes only strain and stress. Generic versus optimized code can share an error. |
| [Python NDTest](../../src/mojo/frontends/python/nd_test.mojo), [tests](../../tests/unit/test_python_ndtest.py) | Six inputs, explicit commit, staged parameters and full matrix | Strut currently limits this route to ElasticIsotropic3D and 3D PressureIndependMultiYield. The [pinned implementation](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/interpreter/OpenSeesNDTestCommands.cpp#L262-L295) reads 6×6 entries. Avoid it for reduced orders. |
| [Section tester](../../src/mojo/sections/tester.mojo), [native tests](../../tests/unit/test_native_tcl_sections.py), [yield surfaces](../../tests/unit/test_orbison_yield_section.py) | Section response codes, resultants, ordered matrices, changing trial and commit schedules | The direct tester covers a subset. For other sections use an appropriate carrier and label the measured projection. [Fiber path](../../src/mojo/section_path.mojo) commits per point and reports selected entries. |
| [FiberSection3d difference test](../../tests/unit/test_fiber_section.py#L662), [MVLEM](../../tests/mojo/mvlem_response.mojo#L34) | Existing elastic column checks with a forward step of 1e−7 | Extend to fresh nonlinear histories, centered sweeps and full nonsymmetric matrices. The [bearing](../../tests/mojo/kikuchi_bearing_tangent.mojo) and [contact](../../tests/mojo/beam_contact3d_tangent.mojo) checks use OpenSeesPy matrix values. |
| [Element replay](../../scripts/element_replay.py), [isolated probes](../../scripts/check_element_responses.py), [GimmeMCK](../../tests/unit/test_gimmemck.py), [system queries](../../tests/unit/test_soe_inspection.py) | Kinematic histories, small models, matrix extraction and achieved-displacement checks | Replay uses a 1e24 penalty and handles limited constraints. Never compare that system matrix directly with a bare element derivative. A stored solve matrix can be stale or factored. |
| [Synthetic cases](../../scripts/gen_synthetic_case.py), [section geometry checks](../../tests/unit/test_zero_length_section.py), [tri31 patch](../../tests/validation/opensees_source_patchtri31p/direct_tcl_case.json), [shell mesh series](../../tests/validation/opensees_source_verification_pinched_cylinder_mitc4_16/direct_tcl_case.json) | Parameterized geometry, exact reference ideas, meshes and physical load paths | Independently recompute expectations and verify which field, norm and shell theory each case exercises. Preserve disabled reasons. |

### Interface traps that change the experiment

- The pinned [Tcl uniaxial](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/modelbuilder/tcl/TclUniaxialMaterialTester.cpp#L184-L235) and [section](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/modelbuilder/tcl/TclSectionTester.cpp#L178-L232) testers commit every Nth assignment **before** a later response query. They format results with `%.10e`. The optional scalar input is temperature. The section input uses a static vector sized on first use. Use separate processes for different orders.
- The [Python uniaxial implementation](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/interpreter/OpenSeesUniaxialMaterialCommands.cpp#L808-L842) takes optional rate and commits immediately. Replaying a prefix then using it measures an after-commit map. Only promote that result to trial evidence after proving equivalence for the model. Never pad histories with repeated strains to fake a commit schedule.
- In 3D PressureIndependMultiYield, `GetStress` drives integration in Strut, while strain and recorder responses can reflect committed fields. The [tests](../../tests/unit/test_python_ndtest.py#L60) demonstrate why the exact order of setting, evaluating, reading and committing belongs in every case. Copy returned arrays immediately. Shared workspaces and lazy updates make even apparently harmless reads significant.

## A common experiment for materials, sections and elements

Let H be the entire ordered prefix, including accepted increments, stage changes, temperatures, rates, time, local controls, queries and rejected trials when those are under test. Let F(x | H) be the response after one trial. The target is the derivative of the **discrete** map at fixed H. It includes evolution of internal variables during that trial. Freezing them usually tests a different modulus. See [Simo and Taylor](https://escholarship.org/uc/item/9cp19009) and [Miehe's numerical tangent approach](https://www.sciencedirect.com/science/article/pii/0045782596010195).

| Layer | Input → output | Operator and independent cross-check |
| --- | --- | --- |
| Material | Strain → stress | At fixed rate, dt, temperature and fields. Probe rate separately for the damping tangent. Encode component order, engineering shear versus tensor shear, stress measure and frame. For plane stress enforce zero out-of-plane stress and compare against the condensed 3D modulus where valid. |
| Section | Generalized deformation → work-conjugate resultant | Read response codes and map signs explicitly. With fixed fiber geometry and strain Bᵢx, derive Σ Aᵢ Bᵢᵀσᵢ and Σ Aᵢ BᵢᵀDᵢBᵢ independently. Test centroid shift, off-diagonal coupling, integration weights and fiber splitting. |
| Element | All nodal trial DOFs → resisting force | Hold other DOFs fixed. Include rotation of local axes, offsets, geometric stiffness and locally solved variables. Compare in one frame. An equilibrated free substructure gives a condensed derivative. For linear constraints u = Tq + c compare TᵀF and TᵀKT. |
| System | Independent unknowns → residual | Declare sign. For internal minus external subtract displacement-dependent load derivatives. For displacement Newmark with constant M and C, add γC/(βΔt) + M/(βΔt²) to static K. Include other state dependencies when present. Separate initial, current, committed, modified-Newton and effective matrices. |

**Evaluation protocol**

1. Build the declared case in isolation, replay H exactly, verify accepted endpoints and solver status, apply x once, evaluate F, copy it, then read the specified K. Do not commit x in a trial test. Independently repeat the baseline. Run separate controls for reordered reads, repeated reads, trial replacement and explicit revert. Compare a later continuation as well as the immediate result.
2. For every sign, direction and step, start again from the identical prefix. Revert, clone, restart and cached snapshots are optimizations only after they reproduce fresh replay including future continuations. Keep the same call sequence, seeds, time, loads and convergence tolerances. A mismatch under fresh replay goes to state or determinism triage first.
3. Prefer a direct point driver. For opaque nD or element cases, prescribe displacements in a minimal cell and verify achieved motion, stresses and reactions. A constant-strain triangle or affine brick probes the accessible projection BᵀDB. Use rotations and distinct perturbations to expose unobserved terms. A projection that passes cannot certify the entire local D. Build test-only native drivers against pinned source where public APIs lack trial access. Label rebuilt binaries separately and corroborate public outputs against the release.
4. Use initial elastic and known nonlinear controls to verify units, output order, transpose, sign and extraction time. Include a deliberately nonsymmetric synthetic matrix. Symmetric elasticity cannot detect a transposed adapter. Run the same mathematical tests on any exposed Strut scalar, optimized fiber and assembly paths separately.

### Differentiate without choosing a convenient step

Scale inputs by a diagonal S of characteristic strains, curvatures, translations and rotations, outputs by corresponding nonzero force or stress scales R. Set these from dimensions, material or geometry data before looking at the reported tangent. For dimensionless unit direction v use

```text
F±       = F(x ± h S v | H)
d(h)     = R⁻¹(F+ − F−)/(2h)
d±(h)    = ±R⁻¹(F± − F0)/h
k        = R⁻¹ K S v
T(h)     = ‖R⁻¹(F+ − F0) − h k‖
```

Start with coordinate columns for small matrices. For large ones screen translations, rotations, coupled modes and seeded random signs, then localize failures by columns. Use the actual representable increments. Drop collapsed points and use unequal-step formulas or reject appreciably distorted directions. A smooth central estimate trades O(h²) truncation against O(noise/h). The [usual binary64 starting scale](https://fncbook.com/python/fd-converge/) is ε^(1/3) ≈ 6×10⁻⁶ after normalization. Tcl rounding, force cancellation and local solves can dominate that scale.

**Proposed decision rule to calibrate on controls.** Screen three neighboring sizes. Expand ambiguous or failing cases from about 10⁻² down to 10⁻⁸ with halving, extending either way where justified. Require at least three usable adjacent sizes. Select a stable window from F alone, without minimizing the error against K.

- Track active sets, yield margin, load direction, substeps, gaps and local convergence when available. Check that one-sided slopes approach each other and that the force is continuous. Split a crossing stencil and probe smooth interiors on both sides. At an actual corner report directional limits and test only a specified branch or generalized derivative. At a jump, singular cusp or changing iteration path with no stable limit, retain the trace and withhold a classical derivative verdict.
- For each scaled component estimate uncertainty U from window spread, endpoint output resolution divided by h, repeat scatter, input rounding and the effect of tightening local solves. On a smooth second-order sequence, |d(h) − d(2h)|/3 estimates the finer truncation error. Compare against the larger observed uncertainty. These are empirical diagnostics, not rigorous bounds.
- Predeclare component tolerances b = atol + rtol max(|k|, |d|) per operator and precision. For error e = |k − d|, pass when e + U ≤ b, flag when e − U > b reproducibly across the window, otherwise report inconclusive. Do not allow a large axial term to hide a missing shear entry. Report the worst entry and a scaled norm. Require tighter-solve or independent corroboration before attributing a discrepancy to a formula.
- Use a [Taylor remainder test](https://www.dolfin-adjoint.org/en/release/documentation/verification.html) as a second diagnostic. On a smooth nonlinear branch halving h should roughly quarter T until noise dominates. A wrong directional derivative often leaves a first-order residual. Exactly linear or accidentally cancelling directions can reach the noise floor immediately. A smooth full-Newton convergence history is supporting evidence only.

Separate consistency from intent. Verify initial stiffness at the defined initial state, secants using their defined origin and measures, continuum tangents against flow theory, and frozen derivatives with the stated quantities fixed. For intentional approximations quantify the gap to the discrete slope, convergence penalty and sensitivity to step refinement. Source behavior alone does not establish author intent.

### Escalate disputed cases to independent equations

Use hand or symbolic derivatives for compact energies, coordinate transforms and closed-form branches. Verify the independent energy gradient against force before comparing its Hessian to stiffness. Derive from a cited specification with explicit shear and sign conventions. Keep the reference implementation separate from solver imports, generated production expressions, quadrature tables and parity outputs. Test it on limiting cases and at higher precision.

For an implicit update g(z,x,H) = 0 with internal variables z and output f(z,x,H), solve g_z w = −g_x S v, then use f_x S v + f_z w. This requires a converged, locally unique solution and nonsingular g_z on the selected branch. Differentiate every accepted substep including the inherited state. Compare a fixed substep schedule separately from adaptive logic. Forward automatic differentiation (AD) is practical for a few inputs or directional products. Reverse mode is attractive for many inputs and a few scalar outputs. AD through a finite Newton loop differentiates the executed iteration trace, which may differ from the converged implicit map. AD on a copied update still shares its assumptions. Use an independent residual and solver when possible, as in the [BWBN bisection](verification-probes.md#smooth-slopes-and-a-false-alarm-at-yield).

Reserve [complex-step differentiation](https://mdolab.engin.umich.edu/wiki/guide-complex-step-derivative-approximation.html) for analytic, complex-safe reference kernels. Real Tcl bindings, absolute values, clipping and branch selection are obstacles. [deal.II](https://dealii.org/developer/doxygen/deal.II/step_71.html) illustrates independent symbolic and AD checks. [Argonne's NEML](https://github.com/Argonne-National-Laboratory/neml/blob/main/doc/sphinx/about.rst) illustrates assembling an implicit tangent from component derivatives and reusing loading drivers. Neither requires us to port both production engines to AD.

## Proposed implementation

Use a small Python package under `tests/verification/` with a separate `scripts/run_verification.py` entry point, explicit pytest selection and an independent artifact directory. These names are proposed. Do not add execution to the parity harness or import verification code from the solver. Keep actual test logic outside documentation-only directories.

1. **Inventory and recipes.** Join command-coverage JSON to declarations in accepted fixtures, Python call traces and manually reviewed seed decks. Resolve names by namespace. Key recipes by family, dimension, options, integration scheme, wrapper, section/element context and execution path. A recipe declares valid parameter constraints, units, scales, generator, state transitions, response basis, tangent kind, prerequisites, applicable properties and source. Inherit from shared templates, with small overrides for exceptional branches. A recognized command without a working recipe is an explicit gap.
2. **Execution adapters.** Compile a neutral event list to either engine. Publish capabilities for trial, replacement, commit, revert, stage, rate, time, query precision, full matrix or projection. Return raw inputs, actual achieved inputs, tagged output arrays, solver status, diagnostics and query order. Never silently substitute a post-commit read. Begin with subprocess isolation, then batch only demonstrably independent cases. Avoid reusing a process for stateful global registries.
3. **Independent checks.** Pure functions consume observations and a contract, with no knowledge of which engine is expected to win. Share finite differences, branch diagnostics, property relations, implicit derivatives, exact problems and convergence analysis across adapters. Add new engines by implementing capabilities and running the control cases.
4. **Reduction and evidence.** Keep immutable inputs, raw outputs, independent prediction and uncertainty, per-engine verdict and interpretation separate. Re-evaluate stored raw traces when the decision rule changes. Rerun engines when inputs or required observables change.

A minimal proposed input for the signed-slope example is

```json
{
  "schema": 1,
  "recipe": "uniaxial/JankowskiImpact",
  "parameters": [1000, 0.1, 1, -0.01, 1.5],
  "units": {"deformation": "m", "force": "N", "time": "s"},
  "prefix": [],
  "trial": {"x": [-0.05], "rate": [0]},
  "observe": ["stress", "tangent"],
  "contract": "trial_stress_derivative_at_fixed_rate",
  "input_scale": [0.04],
  "output_scale": [8],
  "directions": [[1]],
  "h": [0.025, 0.0025, 0.00025, 0.000025]
}
```

Here h is dimensionless, so the first signed perturbation has magnitude 0.001 m. For histories, store literal ordered events such as `trial → stress → tangent → commit → stage → trial → revert`, including time and parameter arguments, with the trial under audit separate from the prefix. Validate units including fractional exponents.

### Search and reduction

Draw parameters in valid physical groups. Use positive log-scaled moduli, admissible Poisson ratios, ordered backbone points, dimensionless hardening ratios, positive areas, well-oriented cells and admissible initial stresses. Begin with a fixture and change one feature, then explore pairwise combinations. Give boundary cases their own stratum. Separate invalid-input tests from mechanics claims.

Generate programs with [Hypothesis state machines](https://hypothesis.readthedocs.io/en/latest/stateful.html) or an equivalent typed generator. Draw strain peaks as multiples of yield strain, then unload, hold, reverse, reload, change direction or stage, and interleave abandoned trials. Mix proportional and rotating principal strains, hydrostatic and deviatoric paths, opening and sliding, variable dt, rate and temperature where supported. Aim at uncovered branches using instrumented flags or observable proxies such as residual strain and stiffness changes. Label inferred regimes. Reserve a fixed fraction for unguided valid draws to find mistakes outside known examples.

[Metamorphic testing](https://pmc.ncbi.nlm.nih.gov/articles/PMC7252536/) supplies inexpensive expectations between related inputs. Regroup parallel springs, split one fiber into coincident fibers with equal total area, rotate axes and transform outputs, change consistent units, permute independent tags or insert a redundant query. Preserve all dimensional parameters and tolerances. Require homogeneity only for linear laws and path subdivision invariance only where exact. A smaller increment for plasticity primarily tests convergence. Repeating zero strain over nonzero time can legitimately cause creep.

For a failure, fix the engine, claim, affected component, sign or relation, regime, convergence status and margin outside uncertainty. Preserve both arms of a metamorphic test. Export the exact case before shrinking. Use [Hypothesis shrinking and durable examples](https://hypothesis.readthedocs.io/en/latest/tutorial/replaying-failures.html) and [delta debugging](https://www.cs.purdue.edu/homes/xyzhang/fall07/Papers/delta-debugging.pdf) in this order.

1. Cut the tail after the first witness. Delete cycles and blocks of events, then individual events. Recheck legal dependencies, time, commit cadence and the same failure predicate after every change.
2. Remove other members, wrappers, fibers, load components and optional parameters. Reduce geometry and directions, then simplify numbers toward small ratios without crossing out of the failing regime. Localize to one matrix entry where possible.
3. Rerun the full step sweep and controls in fresh processes, including the other engine. Reject reductions that merely crash, change the failing branch or become noisy. Preserve nondeterministic cases separately with hit counts and environment. Report deletion-minimal only for the tested moves, never global minimality.

### Coverage and reproducibility

Track, per engine and formulation, the progression from eligible family through executable recipe, observable operator, reached regime, decisive check and independently justified response. Report blocked reasons, counts of distinct regimes and unique failure mechanisms, and inconclusive rates. Keep other commands in a linked register. For example, test numberers by permutation, constraints by work and reaction balance, linear solvers by scaled residual, integrators by time order, and recorders by consistency with direct queries. An external hybrid device without a deterministic test double can remain unverified.

For each retained result save a content hash of the canonical input, generator version and seed, original and reduced event lists, standalone Tcl or Python reproducer, reference equation and provenance, engine and adapter versions, binary hashes, compiler and floating-point settings, CPU, BLAS and thread environment. Include all signs and step sizes, baseline repeats, achieved motions, raw printed values, iteration and substep counts where exposed, warnings, return codes, branch evidence, scale choices, tolerance version and decision trace. Distinguish unavailable metadata from zeros. Keep the smallest reviewed cases and derivations in version control, with larger runs in content-addressed artifacts. Link to the [Tcl](../opensees-bugs.md) or [Python-only](../openseespy-bugs.md) log and relevant parity cases. A known discrepancy remains visible as a contradiction with a tracking ID.

## Next experiments by diagnostic value

These are hypotheses from the upstream log. The [pilot](verification-probes.md) covers a separate set of measured findings.

| Target | Falsifiable experiment and control | What could change the conclusion |
| --- | --- | --- |
| [Skew plane-stress rebar](../opensees-bugs.md#skew-angle-plane-stress-rebar-returns-misplaced-tangent-terms) | With engineering shear, a = (cos²θ, sin²θ, sinθ cosθ). For elastic reinforcement at 30° compare stress E a(aᵀε) and every entry of E aaᵀ. Repeat at 0° and 90°. | Rule out shear ordering and recorder projection with independent virtual work. A 6-component tester is unsuitable. |
| [J2 cyclic bounding surface](../opensees-bugs.md#j2cyclicboundingsurface-uses-integer-division-in-the-tangent) | Apply a hydrostatic increment in a 3D point driver. Check that the deviatoric projector annihilates identity and the bulk response matches the specified bulk modulus. | Separate volumetric terms, stage and viscosity. Stress and tangent may share the same algebra error. |
| [Attalla section](../opensees-bugs.md#a-radial-return-can-leave-an-attalla-section-outside-its-yield-surface) | Replay the existing reversal path with commit interval three. Evaluate cap and branch yield functions in normalized evolving coordinates after each accepted return. | Verify the surface definition, hardening transformation, admissibility tolerance and commit timing before judging overshoot. |
| [SFI_MVLEM](../opensees-bugs.md#sfi_mvlem-accumulates-the-current-tangent-across-calls) | Repeat the same stiffness read at fixed displacement, and compare with a fresh reconstruction for each read. | Ensure the extraction procedure itself does not advance state. Compare force-only and matrix-forming paths. |
| [Corotational offsets](../opensees-bugs.md#corotational2d-uses-inconsistent-entries-when-applying-rigid-offsets-to-its-tangent) | Use an elastic member, unequal offsets and mixed translation/rotation. Compare global force slopes and virtual work with zero offsets and swapped ends as controls. | Include force-dependent geometric terms and the actual rotational parametrization. |
| [Partial P–Delta](../opensees-bugs.md#twonodelinksection-uses-a-partial-pdelta-tangent), [ASD plastic integration](../opensees-bugs.md#asdplasticmaterial3d-forward-euler-exits-before-computing-the-selected-plastic-tangent) | Compare frozen versus varying axial force. Separately vary integration and tangent selections with plastic loading and shrinking increments. | Distinguish a specified approximation from an ignored selection. A difference from full Newton alone settles neither. |
| [Force beam jumps](../opensees-bugs.md#forcebeamcolumn2d-section-forces-can-jump-under-roundoff-sized-perturbations) | Sweep local tolerance and subdivisions, record section equilibrium and compatibility separately from work. | If the derivative plateau moves with solver tolerance, classify the original check as unresolved. |

## Rollout and cost

The priorities below are engineering estimates. Rigor refers to what the method can establish when its assumptions hold. Measure rate of confirmed distinct findings per CPU-hour, time to reproduce, false alarms on controls and uncovered regimes before expanding budgets.

| Phase | Deliverable and exit test | Discovery potential | Rigor | Effort / runtime |
| --- | --- | --- | --- | --- |
| 0 | Independent CLI, artifact schema and adapters for the pilot. Reproduce its outcomes separately and detect injected sign, transpose, stale-state and wrong-scale faults in synthetic controls. | High | Exact controls | Low / low |
| 1 | Uniaxial, two direct nD paths, section tests and one-DOF assemblies. Add trial replacement, branch detection, random generation and shrinking. Require deterministic replay, smooth positive controls and no kink false alarms. | Very high | Local derivative and exact properties | Medium / low to medium |
| 2 | Carrier templates and native trial drivers. Verify full versus projected checks on elastic cells, then run rebar, Attalla, wall and offset tests. Produce a gap report across all families. | Very high | Local to assembled, conditional on observability | High / medium |
| 3 | Independent symbolic, AD and high-precision references for recurring laws, starting with J2, fiber and coordinate transforms. Reconcile residuals, tangents and history on nonproportional paths. | High | Strong equation-level evidence | Medium to high / medium |
| 4 | Patch, modal, balance, analytical and manufactured problems. Demonstrate expected refinement behavior and detect an intentionally omitted term in a test double. | High for shared errors | Strong within problem scope | Medium to high / high |
| 5 | Curated experimental studies after solution verification. Publish prediction intervals, held-out histories and applicability limits. | Model deficiencies | Application specific | High / high |

A full centered sweep costs 1 + 2md evaluations per engine for m sizes and d directions, plus controls. With six sizes a 24-DOF element takes 289 evaluations, or 37 for three screening directions. Each cold evaluation also replays the prefix. Cache immutable inputs and successful prefixes only after equivalence checks. Use small deterministic controls on change, rotating seeded strata nightly and larger reductions and refinement runs on demand. Start report-only. Later gate the verifier's own controls and unexpected changes in reviewed cases separately from compatibility. Never make passing a documented upstream contradiction a requirement for parity.

### Beyond derivatives

- **Local invariants.** For associative rate-independent plasticity check admissibility, nonnegative multiplier, complementarity, flow direction and dissipation against the chosen discrete law. Check stress symmetry where required and major tangent symmetry only for appropriate potentials. Softening need not have positive stiffness. Use rigid motions and objectivity only within the supported kinematics.
- **Balance and exact benchmarks.** Test distorted patches with an interior node, constant strain, integration-point stress, reactions and rigid modes. Then check truss equilibrium, beam deflection under the correct shear theory, eigenpair residuals and modal orthogonality in the mass metric for symmetric systems. Track external work against changes in kinetic and stored energy, physical dissipation and declared algorithmic damping. For free systems test momentum where the scheme promises it.
- **Convergence and manufactured solutions.** Start on the unit square in isotropic plane strain with u = (sin(πx) sin(πy), sin(2πx) sin(πy)). Derive b = −μ∇²u − (λ + μ)∇div u, impose exact displacements, and test a mixed boundary variant with traction σn. Independently integrate equivalent loads if needed, disclosing bypassed load paths. Never generate a load by applying the tested stiffness to the target nodal solution. For conforming linear triangles on quasi-uniform meshes with adequate quadrature and smooth primal and dual solutions, target first order in the energy norm and second in displacement L². Check the [regularity and approximation assumptions](https://finite-element.github.io/L5_convergence.html) again when changing boundary conditions. Use four or more meshes, show errors and log(error ratio)/log(refinement ratio). Refine time separately on a smooth oscillator. For application outputs without exact answers, extrapolate only in a stable asymptotic range. Localized softening can lack a mesh-independent limit. For path dependence start with homogeneous prescribed histories and independent local integration. A manufactured plastic path must also satisfy the evolution law, initial conditions and active set.
- **Physical validation.** Start with material coupon histories, then a section or wall with documented boundary conditions. The [model sources](opensees-model-sources.md) are leads for datasets. Require raw observations and provenance, reserve validation data before fitting, and record any filtering. Compare quantities such as peak strength, unloading stiffness, dissipated work and residual drift with uncertainty. An example script or another solver's output is insufficient.

The first useful milestone is a single reviewed evidence bundle that someone can rerun on either engine without installing the other. The pilot above supplies the observations and counterexamples for that milestone.
