# Independent mathematical verification

Use [run_verification.py](../scripts/run_verification.py) to ask whether a response satisfies a mathematical claim. Each engine is evaluated from its own observations. No saved OpenSees output, parity threshold or expected bug value enters a verdict. The [compatibility suite](harness.md) still targets released OpenSees 3.8.0 behavior.

The [pilot results](verification-results.md) summarize 13 fixed cases and 12 seeded histories on both engines, including the measured slopes and two reduced Hardening failures.

## Run the pilot

From the repository root on Linux x86-64, prepare the engines you want to test. For Strut, build the CPU CLI and then the Python extension. For OpenSees, install the [locked Tcl binary](setup.md). The uv development environment supplies OpenSeesPy 3.8.0.0.

```sh
uv run python scripts/build_mojo_solver.py
uv run python scripts/build_mojo_solver.py --python
uv run scripts/setup_opensees.py
uv run scripts/run_verification.py
```

The runner uses the built binaries as they stand. Rebuild after source changes. It ignores local binary overrides. The three nD cases use Python, all other cases use Tcl. To run only the verifier's own controls, use `uv run pytest -q tests/verification`. These controls require neither engine.

```sh
uv run scripts/run_verification.py --list
uv run scripts/run_verification.py --engine strut --case impact --case yield
uv run scripts/run_verification.py --engine opensees --case bidirectional
uv run scripts/run_verification.py --samples 6 --seed 42 --output build/history-investigation
```

The default runs all 13 fixed cases against both engines. Repeat `--case` to select a subset. With `--samples N`, only generated cases and any explicitly named cases run. An evidence directory must be new or empty. The default is a timestamped directory under `build/verification`.

The default exit status is 0 even with mathematical contradictions. Use `--strict` to return 1 on any contradiction, including a documented one. Execution failures return 2 in either mode. An unresolved slope, unexpected warning or unavailable operation must never count as a successful verification.

## Read a result

Open the run's `summary.md` for a per-claim table and links to any reduced input pairs. A **pass** applies only to the stated quantity and loading history. **Contradicted** means the measurement conflicts with the claim under its assumptions. **Inconclusive** covers corners, insufficient resolution, nonrepeatability and diagnostic operators without a discrete derivative contract. **Unsupported** identifies a missing capability. **Execution error** means the experiment failed, for example through a failed solve or malformed output. Totals count top-level claims per engine. Several contradictions can describe one defect.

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

### Evidence and replay

Keep `report.json` and `decks/` together. The JSON contains the solver hashes, verifier source hashes, environment settings, inputs, query results, output streams, step sweeps and verdicts. Under `engines.<engine>.cases[]`, inspect `case`, `claims` and the ordered `observations`. Each observation references a standalone file named by the SHA-256 of its contents. Two identical baseline decks still execute in separate processes. The final trial in a Tcl material sequence remains uncommitted. Every two prefix assignments represent a superseded trial followed by an accepted strain. In PIMY the prefix instead lists committed shear strains, with the stage change after the first one.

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

The [seeded generator](../tests/verification/search.py) cycles through Hardening, Steel01 and ElasticPP, varying stiffness, yield strain, hardening, reversals and discarded trials. Its comparison arm preserves every accepted strain and substitutes the previous accepted strain for the discarded trial. It checks reproducibility of both arms and runs a tangent sweep. On a repeatable replacement failure it deletes whole trial/commit pairs while preserving the affected components, discrepancy signs and observed elastic or plastic branches. The reduced pair is rerun and saved under `claims.trial_replacement.reduced`. Reduction currently targets this property and these deletion moves only. A short witness can expose a history error even when the tangent is consistent.

For a gap report, prepare [reference sources](setup.md) and both engines, then run sequentially

```sh
uv run scripts/setup_reference_data.py
uv run scripts/command_coverage.py --json /tmp/strut-families.json
uv run scripts/run_verification.py --inventory /tmp/strut-families.json
```

The coverage section groups aliases within each namespace and excludes withdrawn registrations. It counts a primary family as probed when its case produced a measurement, including inconclusive or contradicted results. It does not certify every option, embedded material or execution path.

To add a case, inspect the pinned source and release registration, then add a [Tcl recipe](../tests/verification/recipes.py) or [nD recipe](../tests/verification/nd.py) with physical scales, a loading path, an observable response and an explicit tangent contract. Add a control for the independent prediction. Keep approximations separate from derivative claims. See the [roadmap](research/independent-verification.md) for extension to more elements, patch and refinement problems, and experimental studies.
