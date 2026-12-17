# Independent mathematical verification

Use [run_verification.py](../scripts/run_verification.py) to ask whether a response satisfies a mathematical claim. Each engine is evaluated from its own observations. No saved OpenSees output, parity threshold or expected bug value enters a verdict. The [compatibility suite](harness.md) still targets released OpenSees 3.8.0 behavior.

The [original mechanics run](verification-mechanics.md) covered 40 fixed cases, generated mechanics experiments and a seeded material sweep. The [original pilot results](verification-results.md) give the detailed tangent measurements and two reduced Hardening failures.

The [solver council pilot](solver-council.md) compares two loading histories in five engines. Run `uv run scripts/run_verification.py --case hardening-two-bars` for the Strut and OpenSees check.

See the [verification roadmap](verification-roadmap.md) for the next investigations and the evidence needed to distinguish an implementation error from a model limitation.

## Run the pilot

From the repository root on Linux x86-64, prepare the engines you want to test. For Strut, build the CPU CLI and then the Python extension. For OpenSees, install the [locked Tcl binary](setup.md). The uv development environment supplies OpenSeesPy 3.8.0.0.

```sh
uv run python scripts/build_mojo_solver.py
uv run python scripts/build_mojo_solver.py --python
uv run scripts/setup_opensees.py
uv run scripts/run_verification.py
```

The runner uses the built binaries as they stand. Rebuild after source changes. It ignores local binary overrides. The three pilot nD cases and the material cycle experiments use Python. The other fixed cases use Tcl. To run only the verifier's own controls, use `uv run pytest -q tests/verification`. These controls require neither engine.

```sh
uv run scripts/run_verification.py --list
uv run scripts/run_verification.py --suite pilot
uv run scripts/run_verification.py --suite statics --suite continuum
uv run scripts/run_verification.py --random 4 --seed 42 --suite dynamics
uv run scripts/run_verification.py --engine strut --case impact --case yield
uv run scripts/run_verification.py --engine opensees --case bidirectional
uv run scripts/run_verification.py --samples 6 --seed 42 --output build/history-investigation
```

The default runs all 41 fixed cases against Strut and OpenSees. Repeat `--suite` or `--case` to select a subset. Use `--suite pilot` for the original 13 cases. With `--random N`, each selected mechanics suite draws N cases. With no suite selection, all 11 mechanics generators run. The pilot has its own `--samples N` history generator. The optional `--catalogue` draws one history per eligible material family. Generated runs omit the fixed cases unless you use `--with-fixed`, name cases explicitly, or request a fixed suite without `--random`. An evidence directory must be new or empty. The default is a timestamped directory under `build/verification`.

The default exit status is 0 even with mathematical contradictions. Use `--strict` to return 1 on any contradiction, including a documented one. Execution failures return 2 in either mode. An unresolved slope, unexpected warning or unavailable operation must never count as a successful verification.

## Read a result

Open the run's `summary.md` for a per-claim table and links to reduced inputs. Open `coverage.md` for the family-by-property matrix. A property can have both passing and contradicted observations. Cross-engine agreement has no role in assigning a verdict. A **pass** applies only to the stated quantity and loading history. **Contradicted** means the measurement conflicts with the claim under its assumptions. **Inconclusive** covers corners, insufficient resolution, nonrepeatability and diagnostic operators without a discrete derivative contract. **Unsupported** identifies a missing capability. **Execution error** means the experiment failed, for example through a failed solve or malformed output. Totals count top-level claims per engine. Several contradictions can describe one defect.

| Fixed cases | Question |
| --- | --- |
| `elastic`, `yield` | Can the verifier distinguish a linear slope from an ElasticPP corner with two different one-sided slopes? |
| `impact`, `bwbn` | Does the reported stiffness differentiate signed stress? Compare with a closed-form power law or a separately solved and implicitly differentiated residual. |
| `hardening-clean`, `hardening-replaced` | Can a trial superseded before commit leave plastic strain in an otherwise elastic path? |
| `bidirectional` | Do the full coupled plastic section matrix and force agree with a radial return? |
| `parallel-flat`, `parallel-nested` | Do the four springs add to 600 under either grouping? A slope of 900 can match the measured force and still violate additivity. |
| `elastic-3d`, `pimy-elastic`, `pimy` | Check all 36 entries, including engineering shear. Check elastic responses against Hooke's law. After plastic loading the active-surface tangent is diagnostic. The raw slope comparison is retained separately. |
| `surface-mass` | Does a free vertical DOF see its share of triangular surface mass before any force read? The additional pre-analysis read is only available in OpenSees Tcl. |

The [pilot derivations](research/verification-probes.md) explain the expected values and [upstream log](opensees-bugs.md) records compatibility decisions. When the derivative and independent force checks disagree, investigate the exact contract before drawing a conclusion about the mathematical model. These checks do not validate predictions against experiments.

### Mechanics suites

Each [experiment](../tests/verification/properties.py) specifies its primary factory, numerical parameters and the exact list of applicable claims. The [registry](../tests/verification/suites.py) uses the same drivers for fixed cases and seeded variations. The analytical target is computed independently of the measured result. For a transformation test, the comparison arm uses the same engine under a different input. Several tests combine both strategies because two wrong solutions can obey the same symmetry.

| Suite | Experiments and contract |
| --- | --- |
| [statics](../tests/verification/statics.py) | Resolve the two bar forces by joint equilibrium, then integrate their extensions to obtain displacement. Check the free triangle stiffness and nullspace, cross-work, force and moment balance, superposition, kinematics, virtual work, equivalent constraints, units and coordinate changes. |
| [beams](../tests/verification/beams.py) | Compare uniform loading, consistent nodal loads, rotation and connectivity reversal against Euler–Bernoulli cantilever theory. Distinguish consistent and lumped axial mass by a single free eigenvalue. |
| [offsets](../tests/verification/offsets.py) | Compare a projected analytical flexibility calculation, two cold central differences with extrapolation and the reported unloaded tangent of a component beam with and without rigid offsets. |
| [sections](../tests/verification/sections.py) | Integrate mixed elastic fibers about their area centroid. Check virtual work, splitting and permutation. Use one-coordinate quadrilateral probes for rebar projection and the constrained elastic J2 modulus. |
| [materials](../tests/verification/materials.py) | Use paths with exact corners for elastic work, unloading, yield, step subdivision, rate changes, state closure, signed dissipation and the zero-hardening Steel01 limit. |
| [plastic](../tests/verification/plastic.py) | Prescribe two affine histories on a brick. Recover average stresses from nodal forces. Verify the J2 radial return, pressure independence and isochoric plastic flow. |
| [dynamics](../tests/verification/dynamics.py) | Use an analytical mass and stiffness pencil, free momentum and center of mass, oscillator energy, phase, time convergence and Rayleigh damping work. |
| [rotation](../tests/verification/rotation.py) | Check a rotating point mass against the central force, discrete angular momentum identity and time refinement of the physical invariant. |
| [state](../tests/verification/state.py) | Check Hardening in two bars in series with and without an extra unloading step. Rebuild an analysis around a committed plastic domain. Compare ramp ground acceleration with explicit inertial loading and the discrete analytical trajectory. |
| [contact](../tests/verification/contact.py) | Compare open, sticking and sliding contact with an auxiliary spring and Coulomb limit. Account for penalty penetration before testing complementarity. Check the committed force read separately. |
| [continuum](../tests/verification/continuum.py) | Solve a distorted traction patch and a manufactured plane-stress field on three grids. Integrate displacement and energy-norm errors inside the cells. |

The [mechanics results](verification-mechanics.md) give the tested contracts, equations, refinement thresholds, scope of the restart and known readback restriction. These checks cover implementation and solution verification. No experiment here compares a model with laboratory measurements.

### Evidence and replay

Keep `report.json` and `decks/` together. The JSON contains the solver hashes, verifier source hashes, environment settings, inputs, query results, output streams, step sweeps and verdicts. Under `engines.<engine>.cases[]`, inspect `case`, `claims` and the ordered `observations`. Each observation references a standalone file named by the SHA-256 of its contents. Two identical baseline decks still execute in separate processes. The final trial in an interval-two Tcl material sequence remains uncommitted. Every two prefix assignments represent a superseded trial followed by an accepted strain. In PIMY the prefix instead lists committed shear strains, with the stage change after the first one.

To examine an individual deck, replace the example path with an observation's file. Match the environment recorded for the engine. A single deck reproduces one endpoint. Rerun the named case or seeded sample set for the complete comparison.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell
build/strut/strut --interactive-tcl path/to/probe.tcl --replay-mode live --output build/probe
"$(uv run scripts/setup_opensees.py path)" path/to/probe.tcl
uv run python -I path/to/probe.py strut.opensees
uv run python -I path/to/probe.py openseespy.opensees
```

The [classifier](../tests/verification/tangents.py) rebuilds the same history for every coordinate perturbation. It uses six dimensionless step sizes, accounts for unequal representable steps and output precision, and compares adjacent three-step windows selected using the forces alone. It extrapolates the difference between one-sided slopes to detect persistent corners. The uncertainty estimate combines window spread, rounding and one-sided disagreement. It is an empirical diagnostic. A smooth comparison must resolve its tolerance after including that uncertainty.

For entry (i,j), the reported and estimated slopes in `columns[j].components[i]` are scaled by `input_scale[j] / output_scale[i]`. Raw endpoint forces and the baseline matrix retain original units. The [summary](../tests/verification/summary.py) converts the estimate back to the original units. If a comparison appears sensitive to steps, local tolerances or branch selection, retain the full sweep and corroborate with a separate derivation.

### Generated histories and coverage

The [seeded generator](../tests/verification/search.py) cycles through Hardening, Steel01 and ElasticPP, varying stiffness, yield strain, hardening, reversals and discarded trials. Its comparison arm preserves every accepted strain and substitutes the previous accepted strain for the discarded trial. It checks reproducibility of both arms and runs a tangent sweep. On a repeatable replacement failure it deletes whole trial/commit pairs while preserving the affected components, discrepancy signs and observed elastic or plastic branches. The reduced pair is rerun and saved under `claims.trial_replacement.reduced`. Reduction targets this property and these deletion moves only. A history is minimal under single-pair deletion for that signature. It may have a shorter witness under other changes. A short witness can expose a history error even when the tangent is consistent.

For a gap report, prepare [reference sources](setup.md) and both engines, then run sequentially

```sh
uv run scripts/setup_reference_data.py
uv run scripts/command_coverage.py --json /tmp/strut-families.json
uv run scripts/run_verification.py --inventory /tmp/strut-families.json
uv run scripts/run_verification.py --catalogue --inventory /tmp/strut-families.json --seed 42
```

The [catalogue generator](../tests/verification/catalogue.py) joins literal numeric material declarations in existing fixtures with registered aliases and a curated deformation scale. It excludes dependent wrappers and declarations requiring interpreter evaluation. Each family has its own deterministic random stream. The first trial and commit are fixed at zero, including during reduction. The reducer preserves the signed discrepancy of stress and tangent. The bilinear branch heuristic applies only to `--samples`. The catalogue checks trial replacement without making a derivative claim for an unknown operator.

The coverage section groups aliases within each namespace and excludes withdrawn registrations. It counts a primary family as probed when its case produced a measurement, including inconclusive or contradicted results. It does not certify every option, embedded material or execution path.

To extend the mechanics suite, add a module with `CASES`, `generate(rng, index)` and `audit(case, runner)` to the registry. Declare the assumptions and check each property on exact and corrupted observations without a solver. If a measurement cannot distinguish numerical noise, a nonsmooth point or an option with a different contract, record an inconclusive claim. The verifier controls run in the unit job. Live experiments are run explicitly and never gate the OpenSees compatibility comparison.

To add a tangent case, inspect the pinned source and release registration, then add a [Tcl recipe](../tests/verification/recipes.py) or [nD recipe](../tests/verification/nd.py) with physical scales, a loading path, an observable response and an explicit tangent contract. Add a control for the independent prediction. Keep approximations separate from derivative claims. See the [roadmap](research/independent-verification.md) for extension to more elements, patch and refinement problems, and experimental studies.
