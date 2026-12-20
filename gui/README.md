# Strut GUI

The TypeScript workspace opens Tcl and OpenSeesPy scripts, previews their models,
configures recording, and displays live and saved analysis results. The local
Python service talks to the Strut CLI and the selected Python interpreter.

[Install Strut](../README.md#install) and run `strut gui model.tcl`
or `strut gui model.py`. Open the local URL printed in the terminal. To browse
a directory first, use `strut gui --root DIR`. Stop the server with Ctrl+C.

The [GUI source](LICENSE) is MIT licensed. The [engine](../COPYRIGHT.md)
and [bundled libraries and fonts](../THIRD_PARTY_NOTICES.md) retain their own terms.

**Open only trusted scripts.** Model inspection and analysis execute the script
with your local account's permissions. The mock API uses synthetic models and
runs entirely in the browser.

Browse the [screenshot index](../docs/images/gui/README.md) for model, analysis and results workflows.

## Inspecting and comparing runs

In the Model browser, use **Tree** to find nodes and elements. Select a
material, section or transformation to preview its definition below the tree.
Drag the divider to resize the preview, or focus it and use the arrow keys.
Clearing the preview leaves the tree in place. Double-click a definition or
press Enter to jump to its line in **Script**. If a helper file defines it,
the editor opens that file and keeps the entry script active for analysis.
Dynamically evaluated code may have no source location.

Open **Overview** for model details or **Health** for preflight checks.
Click a finding to locate
the affected nodes and elements. The report uses available model metadata.
A clean report cannot establish that an analysis is stable or complete.

Open **Monitor** in the console to inspect convergence, failed calls and retries.
The [analysis trace](../docs/analysis-trace.md) records committed steps
without breaking up a native `analyze` call. Committed steps stream during the call. The step picker keeps the latest 50,000 steps per call and reports
any omitted steps. The peak displacement chart updates as frames arrive,
even during a long call. Older engines may supply only the last convergence test. Ground acceleration is available by axis, with UniformExcitation patterns on each axis summed. Inspect a failed call to see its last committed state. A failed call
without an accepted step cannot have a deformed shape of its own.

After `wipe`, **History** lists earlier domains as read-only entries. Switch
to one to inspect its geometry and recorded frames. Save, export or remove
the parent run to manage all its domains together. Frame numbers remain
absolute across the run. Each run stores the unit labels in use at launch.
Changing labels does not convert any numbers.

In **Plots**, pin a baseline before switching runs. Compare displacements,
histories, governing envelopes or the two script revisions. The baseline
is cleared on page reload. Displacement frames are sampled evenly when
they would exceed 48 MiB. Check the frame match and the units before interpreting
differences. In **Spectra**, choose recorded input acceleration or a plotted
history for Fourier analysis. For elastic response spectra, use an acceleration
series and verify the sample spacing. Uneven time steps are resampled.

## Batch studies and portable projects

Use **Batch runs** to queue scripts or to vary named numeric tokens in a
template. For example, use `set E {{modulus}}` in Tcl or `E = {{modulus}}`
in Python. Enter a list such as `20000, 25000, 30000` or a range such as
`20000:30000:5000`. Combine multiple lists as a Cartesian product or pair
them by position. The queue runs one job at a time while this page is open.
The template needs write access to its directory for a temporary sibling
script. Each variation uses that sibling for inspection and execution.
Scripts that rely on their own filename may need adjustment. User-defined
output files may still overwrite each other between runs.

Open **Study results** to compare peak and final displacement, inspect
the governing frame and time, and export the cases to CSV. To measure
sensitivity, select a parameter and hold the others fixed. The reported
slope uses the two outermost completed values in that slice. Failed runs
stay in the table and export.

**Download project** exports a finished run to ZIP. It includes the run
manifest, captured results, outputs, engine identity, capture choices, unit
labels, study parameters and a copy of the executed script. The
`__gui_inputs` directory also contains known catalog dependencies,
the model sidecar and recognized literal `-filePath` inputs within the script
directory. The manifest records SHA-256 hashes and known omitted paths.
Dynamic inputs and external packages may need to be supplied separately.
Review the archive for private paths, scripts and logs before sharing.

To replay a trusted export, stop the service and extract the directory named
after the run ID into an empty saved-runs directory. Start the GUI with
`--saved-runs` pointing at that directory. To rerun the script, open the
copy in `__gui_inputs` with the required solver and dependencies installed.

## Finding and checking results

Select a node or element in **Inspector** to see available fields, plot a
component or configure missing recordings for the next run. In **Monitor**,
choose an input axis or overlay the axis totals. The committed-step picker
shows convergence during a long call and separates the failed attempt from
its committed steps. See the [analysis trace](../docs/analysis-trace.md)
for sampling and retry semantics.

The transient balance in **Model Health** compares final-frame nodal loads
and support reactions with nodal mass times recorded acceleration. Even a
zero residual is a partial check. Damping, element inertia and unrecorded
loads can contribute to the full balance.

## Adaptive workspaces

Choose **Workspace** in the toolbar or search for **Manage panels** with
Ctrl+K. Automatic uses the resolved geometry, element types, levels, mass and
available results. It can recommend tools from multiple disciplines. The label
falls back to General when the evidence is mixed or inconclusive. You can also
choose General, Building, Bridge, Geotechnical or Component explicitly.

- On screens wider than 1100 pixels, Inspector opens by default. You can
  switch to Modes while working on a model. To start in Modes every time,
  save a named workspace with that tab selected.
- Right-click a dock tab to move, reorder, maximise, hide or pin it. Show and
  hide choices belong to a preset. Pins keep a panel available across presets.
  Opening a hidden tool through a command brings it back.
- In **Manage panels**, keep an arrangement for just the current script or
  save a named workspace to reuse the arrangement, dock sizes and active tabs.
  The local service saves workspaces in SQLite. **Reset panels** keeps named workspaces.
- The viewport **View** menu saves display presets separately. These include
  overlays, colours, scales and the camera when supported. On a different
  model the 3D camera refits. The 2D fallback skips saved camera positions.
- With multiple stages, the playback picker jumps to the first frame of an
  analysis call or to the modal results. Static steps and transient time use
  the existing run metadata. **Plots → Suggested** offers relevant histories.
- In **Tables → Nodes**, filter the rows and use the displacement profile
  button at the playhead. The chart freezes that frame and plots minimum and
  maximum values at each distinct coordinate. Geotechnical starts along the
  vertical axis. Coordinates are model coordinates, with no inferred ground
  surface or bridge alignment.
- **Configure run** links to missing histories supported by the recorder plan.
  Review scope and cost there. Changing workspace never changes recording or units.

## Opening repository examples

Run `uv run scripts/setup_reference_data.py` from the repository root in each
new checkout to install companion inputs. Use **Parity examples** in Quick
Open or Scripts to find Tcl entries covered by enabled parity cases without a
test prelude. The GUI uses your recording settings and local files, so these
runs can still differ from the test.

**Console → Failed opens** keeps the last 20 distinct script paths in this
browser, including errors and repeat counts. Retry, copy a report, or clear
entries there. A successful open marks an entry resolved. Clearing this
shortlist leaves the service's diagnostic history intact.

## Local history and settings

Open **Diagnostics** from Welcome or **Console → Diagnostics** to search
opens, inspections and analyses across restarts. Filter by status, search
a file name, error message, run ID or Git revision, then select a row to
inspect the model summary, solver environment, recording options and stages.
**Show run** is available while the results are retained. **Open model**
loads the current file on disk.

- **Regression** marks a failure with a previous success for the same
  operation and model. **Resolved** marks a failure with a later success.
  A row can have both flags. Compare the script hash, solver and options
  before attributing the change to a particular commit.
- Repository fixtures match across checkouts by repository-relative path.
  Other scripts match by absolute path. Modal computations have their own
  history within inspections. Planning a run can itself inspect the model.
- In Scripts, bookmark a model and add a note from its context menu.
  Units and significant digits set with a model open belong to that script.
  Selection groups belong to a specific model snapshot.

The Python CLI reads this same database without starting a solver. From a
checkout, use the following commands. With an installed wheel, omit `uv run`.

```bash
uv run strut diagnostics --summary
uv run strut diagnostics --kind run --status regression
uv run strut diagnostics CallingMatlab --json
```

`--summary` groups the latest matching outcome per model and operation
and lists common errors. Filters apply before grouping. Use `--limit` and
`--offset` to page through history. The CLI reads events recorded by the GUI
service. Running a Tcl script directly from the terminal does not add events.

The database defaults to `$XDG_DATA_HOME/strut-gui/strut.db`, normally
`~/.local/share/strut-gui/strut.db`. Use `--database PATH` on both
`serve.py` and `strut diagnostics` to choose another file. The fake service
uses a temporary database by default. Mock mode keeps its own browser state.

The database contains local paths, log excerpts, model dependencies,
bookmarks, preferences, named workspaces and viewport presets. Run diagnostics
retain up to 160 log entries, prioritizing errors and warnings, with up to
4,096 characters per message. Review details before sharing a report.
History stays local and has no automatic expiry. Deleting results releases
their files and keeps the event history. Full saved-run manifests and arrays
remain in the saved-runs directory. The inspection cache stays separate.

### Migrations

On startup the GUI service reads SQLite's `user_version` under a write lock
and applies pending migrations in order in one transaction. Failure rolls
back the upgrade. Older clients refuse to write a newer schema. The CLI
opens the database read-only. Start the matching GUI service to upgrade it.
To add a migration, append SQL statements to `_MIGRATIONS` in
`src/python/strut/_database.py` and test an upgrade from an earlier schema.

The service imports saved-run manifests on startup and reads legacy model
settings on first use. On first connection from an existing browser profile,
the page imports its old preferences, display presets and failed-open
shortlist. Existing database settings take precedence. Use the same browser
profile, hostname and port to access old browser storage. Legacy files stay
in place. Unsaved logs from a service that has already exited cannot be recovered.

## Run from source

Use Node.js 22.12 or newer and pnpm 12.21.0. For frontend development, run
these commands from the repository root.

```bash
pnpm --dir gui/web install --frozen-lockfile
pnpm --dir gui/web dev
```

Open the loopback URL Vite prints. It uses the in-browser mock by default.
Append `?demo=1` for a populated workspace or open `/kit.html` for the UI kit.
Vite picks up TypeScript, CSS and HTML edits automatically. No solver build
or Python service is needed.

To exercise the HTTP adapter, build the static app and start the fake service.
Repeat the build after frontend edits when using the Python server.

```bash
pnpm --dir gui/web build
uv run --no-project gui/serve.py --engine fake
```

Open the printed address. To run your own models, start the real engine instead.

```bash
uv run python scripts/build_mojo_solver.py
uv run strut gui model.tcl
```

The real engine is `$STRUT_BIN`, else this checkout's `build/strut/strut`, else
`strut` on `PATH`. The launcher prints which one it picked. Pass a script path or
`--root DIR` to add your own scripts to the catalog. The default roots include
`tests/fixtures/openseespy` when present.

With the [GPU extra](../docs/gpu.md), launch the installed GUI with
`STRUT_BACKEND=gpu strut gui model.tcl`. The run log shows compilation and
calibration as they start on a cache miss. Opening a model, finding a Python
interpreter and previewing materials use the CPU. To prepare before a run,
set the same `STRUT_THREADS` as the job and run `strut --check-gpu`.

During calibration the run log shows the
[base worker count and initial GPU budget](../docs/gpu.md#worker-and-partition-calibration).
Clear **Solver threads** under **Configure run** to restore automatic worker
selection. With two or more workers, Strut can still compare GPU partitions at a fixed count.

For OpenSeesPy scripts, set `--python PATH` or `STRUT_PYTHON` to an interpreter
that imports `strut.opensees`. Otherwise the launcher checks its current
interpreter, then the interpreter associated with the `strut` launcher on
`PATH`. If neither works, `uv tool install strut-fea` installs one, or
`uv run python scripts/build_mojo_solver.py --python` builds one for the checkout.
Install script dependencies into the selected interpreter.

Open the printed URL. Add `?api=mock` to run the page with no backend at all,
`?debug=1` to show the store state, and `?renderer=canvas2d` to force the
fallback renderer.

## Running an analysis

Click **Run** or press Ctrl+Enter (Cmd+Enter on macOS). The arrow beside Run
sets the default recording preset for future launches. **Auto** uses the
recommended preset when a script has no previous settings. **Last** reuses
that script's saved recording settings. Choose Quick, Standard or Full to
override this behavior across scripts. The browser remembers your choice.

Choose **Configure run…** from the same menu for a one-off configuration,
the expected step count, recording scope and solver threads. Estimates load
in the background. You can start while an estimate is pending. The service
checks the actual request against available storage and asks for
confirmation before removing a stored run.

Follow live displays completed frames while the solver advances. When a
transfer takes longer than a step, the viewer skips ahead to the newest
available step after the transfer finishes. Recorded intermediate frames are
still available for scrubbing. Pause playback to keep the current frame
selected while the analysis continues.

**Cancel** ends the analysis and keeps recorded results. Storeys shows
the min–max band over retained frames and labels the governing peaks with
their frame numbers. Choose **Show step** to read the current frame.

In the viewport, the mouse Back and Forward buttons navigate selection
history. Right-drag still pans the camera.

### Inspecting results

**Solid model** draws members using their section patches and local axes,
and walls using their thickness. Adjust **Solid opacity** from 0 to 100%
to see inside. Edges and the selection stay visible. Models with over 10,000 elements start in
the lighter line and surface view. Elements without a known outline or
thickness stay in that view. Choose **Colour by** to distinguish material
or section assignments. Press **F** to fit the selected member and **I** to
isolate it. **Alt+H** restores hidden elements. Member diagrams and element
contours temporarily switch to the line and surface view. The Canvas 2D
fallback shows solid geometry up to 60,000 visible triangles. Use WebGL 2 for larger models.

For plane elements with a declared thickness, choose **Isometric** to see
the depth. **Front** returns to the XY plane. Higher-order elements use
their midside nodes to draw the surface and its perimeter.

Very slender planar meshes (aspect ratio 24:1 or greater) open with the
narrow axis magnified. The viewport shows the factor, for example **X ×32**,
and includes it in PNG exports. Choose **Reset to 1:1** for true proportions.
This display setting leaves coordinates and recorded results unchanged.

Use the previous and next selection arrows in the header to revisit a member
or a whole selection. **Backspace** goes back and **Shift+Backspace** goes
forward outside text fields. A new selection starts a new branch.

Expand **Materials** or **Sections** in the model tree to preview a definition.
The preview leaves the selected member and its assignments unchanged.
**Select linked elements** highlights known assignments in the model.
Open **Raw definition** for the full parameter list and cyclic samples.
In Inspector, **Enlarge** expands the section drawing. Hover over a fibre
to read the local coordinates.

Select a member to inspect forces along its local axis. The diagram identifies
which stations are recorded and when the interior can be inferred from loading.
Open **Member** for larger diagrams and **Numbers** for the station table.
Select a shell to view a component on its face. Section and material buttons
open the fibre drawing, layer stack or material properties. Inspector remembers
the recorded fibre for each material and element within the current run domain.
When the Strut CLI is available, Tcl and Python models can show separate
cyclic tests for Steel01, Steel02, Concrete01, Concrete02 and Hysteretic.
Hysteretic cycles alternate through the specified positive and negative
backbone points and return to zero strain. Steel cycles reach
one, two and four times nominal yield strain. Concrete unloads to zero strain
after half the peak strain, peak strain and ultimate strain. These paths are
references. Only recorded stress and strain describe the element's actual
loading history. Other supported materials can show an idealized curve.

For four-point shells, **Cells** shows recorded
integration-point values by quadrant and **Smooth** estimates the field
between them. **Envelope** shows bounds across steps. Individual extrema
can occur at different times.

During playback the sample label identifies the result being displayed.
Pause at a specific step to check if it was recorded.

Plots support more than eight series. Line patterns distinguish repeated
colours. The Modes panel shows elapsed time and, after a successful solve,
the last duration for that model and mode count.

### Reopening large models

The service keeps up to eight compressed inspection snapshots under
`$XDG_CACHE_HOME/strut-gui/model-inspection-v1` (normally
`~/.cache/strut-gui/model-inspection-v1`). Eligible Tcl models use literal
declarations and traceable source files before the first analysis. On a
reopen, the service verifies source, sidecar and engine file signatures.
Changes or an unreadable snapshot trigger a fresh inspection. Dynamic Tcl
and Python use live inspection. Launching always runs the solver.

## Development and tests

Vite bundles the app and UI kit into `web/dist/`. The Python service serves
static files from that directory. The wheel includes the app, local fonts and
licenses. End users do not need Node.js.

```bash
cd gui/web
pnpm exec playwright install chromium
pnpm verify
```

`pnpm verify` checks formatting, import boundaries and TypeScript, runs the
Python service unit tests, builds the app and runs Playwright. It works without
Strut or OpenSees installed. Use `pnpm check` for type checking alone. Vite
transpiles TypeScript during `pnpm build` and leaves type checking to that
separate command.

`pnpm test:integration` runs only tests marked `@requires_solver`. These need
the Strut CLI, the local Python extension, the pinned OpenSees binary and
reference fixtures. Missing prerequisites fail this suite. CI runs it separately
from the browser checks and exercises the staged wheel against both engines.

Changes confined to `gui/web/` run the solver-free checks and validate the
staged frontend with `uv run --no-project python -m scripts.release.check_gui --assets-only`
from the repository root. Changes to the Python service, solver or packaging
also run native integration. See the [CI path rules](../.github/scripts/changed_jobs.py)
for shared inputs and other job selections.

The browser tests start a fake service on loopback port 18875. They exercise
the mock and HTTP adapters, Canvas 2D, and WebGL via software rendering.
Set `CHROMIUM_PATH` to use an existing compatible Chromium executable.
Run `pnpm format` to format TypeScript and build scripts.

### WebGL shaders

Edit the GLSL files in [shaders](web/src/viewport/shaders/). Vite bundles them
through [glsl.ts](web/src/viewport/glsl.ts), which assembles shared includes,
defines and vertex/fragment pairs. Run `pnpm format:shaders` with clang-format
and `pnpm check:shaders` with glslangValidator from `gui/web`. On Ubuntu,
the validator is in `glslang-tools`. CI compiles and links the assembled pairs,
including solid picking and both flat and smooth contours, before browser tests.

## Seams

```
 browser                                    python (stdlib only)
┌───────────────────────────────┐          ┌───────────────────────────────────┐
│ shell/      features/<name>/  │          │ http_api.py   transport only      │
│    │ ui/ kit    │ viewport/   │          │      │                            │
│ state/   slices, frame cache, │          │ workspace.py  runs, events, frames│
│    │     commands             │   HTTP   │      │ Engine protocol            │
│ api/http.ts │ api/mock.ts     │ ◄──────► │ engine/ adapters and probe reader │
└───────────────────────────────┘          │      │ domain.py (plain data)     │
                                           └──────┼────────────────────────────┘
                                                  ▼
                            Tcl CLI or Python interpreter + language probe
```

| Seam | Interface | Adapters | Replace it to |
| --- | --- | --- | --- |
| Engine | `strut_gui/engine/__init__.py` `Engine` | `strut_cli`, `strut_py`, `fake` | drive `--session`, in-process `strut.opensees`, or OpenSees itself for overlays |
| Transport | the HTTP contract below | `http_api.py` | move to a desktop shell or websockets |
| Api (browser) | `web/src/contract.ts` `Api` | `api/http.ts`, `api/mock.ts` | change transport without touching views |
| Renderer | `web/src/viewport/renderer.ts` | `webgl2` (default), `canvas2d` (fallback) | WebGPU, or a native shell |
| Feature | `web/src/features/registry.ts` | one folder per feature | add, drop or rewrite a panel alone |

Import rules, enforced by `check_seams.py`:

Python (`strut_gui/`):

- `tuning.py` holds policy thresholds (recording warnings, polling, time limits) as plain constants. It imports
  nothing from the package, and every module may import it.
- `domain.py` imports only `tuning` from the package and does no I/O.
- Engine modules may import each other and `domain`.
- `workspace.py` uses `domain`, `telemetry`, `projects`, `section_plane` and the `Engine` protocol. It never imports a
  concrete adapter, `subprocess` or `http`.
- `http_api.py` imports `workspace` and `domain`. It never imports `engine`.
- Only `serve.py` names concrete adapters.

Browser (`web/src/`):

| Folder | Holds | May import |
| --- | --- | --- |
| `main.ts` | composition root; the only file that names Api adapters and the feature list | anything |
| `contract.ts` | types for the HTTP contract and the `Api` interface | nothing |
| `tuning.ts` | rendering and interaction thresholds, polling intervals and delays, as plain constants | nothing; every module may import it |
| `api/` | `http.ts`, `mock.ts` | `contract.ts` |
| `state/` | app state, actions, frame cache, command registry. No DOM, no `fetch`; the `Api` is injected | `contract.ts` |
| `ui/` | component kit: DOM only, no app state | `ui/` |
| `viewport/` | renderers. Data in through methods, picks out through callbacks | `viewport/` |
| `shell/` | window layout, docks, toolbar, status bar, command palette | `ui/`, `state/`, `shell/` |
| `features/<name>/` | one feature: panels and commands | `ui/`, `state/`, its own folder; `viewport/renderer.ts` for the viewport feature only |

Feature modules communicate through state. The rules above cover runtime
imports. Type-only imports also allow shared data types from `contract.ts`
in features and the UI kit, `panels.ts` in features and the shell, and
`features/registry.ts` in feature modules. Relative imports keep the `.js`
extension. TypeScript and Vite resolve them to the corresponding `.ts` sources.
Each feature owns `features/<name>/` and `styles/features/<name>.css`.

## How the engine adapter sees a model

The adapter needs no solver changes. It runs a generated Tcl file that sets
execution traces and then sources the user's script:

- `trace add execution analyze enter`: on the first `analyze` of a domain, write
  `print -JSON -file <abs path>` for geometry and add
  `recorder Node -file __gui_disp_<domain>.pipe -time -node {*}[getNodeTags] -dof … disp`.
- `trace add execution analyze leave`: print one `@@gui {json}` line per call.
- `trace add execution wipe leave`: start a new domain.
- Inspect mode calls `exit 0` in the enter trace after writing geometry, so
  opening a model costs the model build only (45 ms for 1,656 nodes).

Measured with `strut 0.1.2`:

- `tests/fixtures/multi_batch/frame_grid.tcl` gives 14 recorder rows of
  1 + 3 × 1,656 columns, and the script's own recorder files are unchanged.
- Inspect succeeds on 583 of the 858 catalog scripts, with a median of 35 ms.
  Of the 275 failures, 120 build no model on their own (library files), 60 hit
  an undefined variable or proc (fragments of a larger script), 44 hit a form
  Strut reports as unsupported, 25 miss a sourced file, and 26 fail otherwise.

Known limits:

- `rename analyze` plus a wrapper proc crashes staged runs with SIGILL in
  `strut 0.1.2` (it works with `--interactive-tcl`). The probe uses traces instead.
- `print -JSON` resolves relative paths against the working directory, not `--output`.
- A script's own `open file w` can write next to the script. Inspect runs the
  script up to its first `analyze`, so opening a model can leave files in its
  directory. Sweeping inspect over the catalog left nine in `tests/fixtures`.
- `--emit-case-json` rejects `forceBeamColumn3d`, so it is not a geometry source.
- JSON cases would need another adapter. In Strut 0.1.3 interactive Tcl,
  `file isfile`, `file isdirectory` and `file readable` report unsupported
  subcommands before and after analysis. The source trace filters paths in the
  catalog reader, and the FIFO handshake uses `file exists`.

### OpenSeesPy probe

The launcher dispatches by suffix. A child interpreter runs the original Python
script with its directory as both the working directory and the first import
path. The bootstrap exposes `strut.opensees` as `openseespy.opensees` for
qualified, aliased and star imports. It sets `MPLBACKEND=Agg` for noninteractive
Matplotlib and disables bytecode writes. Arbitrary script file I/O still uses
the script working directory. Relative native recorder output goes into the run
directory and can be read by the script via Python's file-opening functions.

The probe observes `analyze`, `eigen`, `wipe` and model definitions, exports
`printModel -JSON` geometry and uses the same metadata files, FIFO handshake,
recorder layouts, progress events and normalized frame reader as Tcl. Both
probes request 17 significant digits for GUI recorders before converting values
to float32. Inspect stops at the first analysis or an eigen snapshot in Python.
Run errors include Python traceback locations, including project modules called
by the entry script. Import errors name the failed module and interpreter.

For modes, both probes query `modalProperties` after `eigen`. Strut 0.1.3 exposes
the ratios and cumulative ratios in the Tcl report and Python's
`modalProperties("-return")` dictionary. A one-mode truss returned 100% in
both of its MX columns through each interface. If a solver cannot produce a
report, the mode responses omit the participation fields.

### Script discovery

Tcl static hints recognize literal `source` commands relative to the sourcing
file, trying exact spelling first and unique case-insensitive path components
second. Python hints recognize local module imports, including from and relative
imports, and literal targets in `exec(open(...))`, `runpy` and `importlib` forms.
Python model hints recognize `ops.model`, known shim aliases and imports of
`model` or `*` from the shim. Both scans cache per-file hints and observed
edges by mtime and size under the backend state directory.

The default picker shows model entry points. An unreferenced script qualifies
when it and its dependencies collectively declare a model and create geometry
with `node`, `block2D`, `block3D` or `mesh`. A file with incoming edges is
`included`. Other files without both hints are classified as `fragment`.
The catalog does not execute scripts to check these hints.

Turn on **Show all files** in Quick Open or Scripts to include dependencies,
fragments and scripts that failed inspection this session. Quick Open keeps
your search when you change this setting. You can open a fragment for editing
without executing it, or retry a model after fixing it. A successful inspection
clears the failure flag. Dynamically generated commands may evade the static
scan. The interactive Strut 0.1.3 binary can reject a differently cased Tcl source path
that the static scan can resolve. A dependency cycle with no incoming route
from an entry can contain only included files. The `roots` list includes an
entry itself and lists all entries that reach a dependency.

A successful open replaces the root script's guessed edges with the executed
ones up to its inspect boundary. A successful full run supplies the later
edges and takes precedence over an inspect. Failed runs can add observations
alongside previously known edges. Tcl uses the executed `source` arguments,
and Python observes loaded modules and executed files. Reload the catalog and
tree after inspect or run to pick up this information. Catalog reads are
independent of whether the user filters the view to entries.

### Backend verification with Strut 0.1.3

A sweep from temporary copies of the four default roots measured 0.40 s for
the cold catalog and 0.08 s from cached hints. The catalog included a 5.2 MiB
Tcl source file in the mega-tall fixture. The roles below are static
classifications before execution learned any edges.

| Language | Entries opened / total | Included opened / total | Fragments opened / total |
| --- | ---: | ---: | ---: |
| Tcl | 578 / 678 | 6 / 143 | 0 / 57 |
| Python | 85 / 121 | 1 / 9 | 0 / 7 |

The seven non-entry successes included `RCFrameGravity.tcl`,
`RCFrameGravity.py`, `MVLEM_RW2.tcl` and `gravity.tcl`. A Tcl entry with
`source $target.tcl` gained the resolved dependency at line 3 after one open.

In the dedicated OpenSeesPy root, 76 of 80 scripts opened as checked out.
One lacked NumPy in the selected interpreter and one needed a relative
accelerogram staged from its fixture data directory. The other two were helpers,
one with no standalone model and one with a package-relative import.
The staged transient case ran 16 frames and its recorded element forces
matched the script's own 16 rows within 1.94e-8 absolute error. The fibre case
ran six frames and the shell case ran 96, including 96 rotation samples.
The recorder lifecycle case ran seven frames across domain rebuilds. A missing
module produced a failed run with both the calling script and imported helper
in its traceback. The singular case exited zero after failed analysis calls
and reported `completed-with-failures`.

With the inspect cache warm, three successive `frame_grid.tcl` runs each
completed with 14 frames. The generated Tcl and committed Python versions of
`rc_frame3d_force_5x5x8` produced 50 byte-identical displacement frames and
equal times. A separate equal truss model matched byte-for-byte in four frames.
The committed Ex5 pushover port diverged after its shared gravity stage on
this binary, with 10 frames in Tcl and 1,011 in Python after recovery attempts.

### Capture probe and adapter (v2)

`Engine.layouts(model, capture)` resolves normalized capture options against an
inspected model. `Engine.run(..., threads, capture)` emits the existing model,
frame and analysis records plus `CaptureLayouts` after each model,
`CaptureRow(field, step, time, values)` for each recorder row, and
`CaptureMetadata` when the set of executed definitions changes. Each field
carries a fixed-width little-endian float32 row and a zero-based domain step.
The fake adapter supplies synthetic displacement, reaction and member fields.

The Tcl trace announces the domain, waits for the adapter to create the
FIFOs and sources the generated recorder commands. Analysis boundaries use
an acknowledgement between Tcl and Python. Python drains the dedicated
recorders before acknowledging the end of a call, then checks their row
counts against the displacement stream. A recorder with a different row
width or count stops publishing with a `capture-stopped` event. The frame
stream still reports accepted steps during a call. Python reads only pipe
chunks and one assembled text row per recorder, then writes binary history
and updates min/max arrays. Section and fibre histories do not accumulate
in Python objects per step.

The model export supplies tags, connectivity, section identities and
transform properties. Tcl traces supplement the export with spring material
directions, fibre recipes, aggregator base sections, patterns, time series
and region selection. Only definitions executed up to the snapshot or
latest analysis call appear. The run metadata includes definitions from
later analysis calls, while the inspected model describes the initial
domain. A region uses `region-<tag>` and a null name. Its membership is
resolved from the traced command and domain membership at creation.

Recorder observations below come from the bounds-checked Strut development
binary at `build/strut/strut` from the `perf/recorder-node-range` branch.
Widths exclude the time column. A range or alternatives in a cell depend
on dimension, section type or number of material directions.

| Response | Element or node | Values per entity | Notes |
| --- | --- | ---: | --- |
| `forces`, `globalForce` | Disp/force beam-column, elastic beam-column | 6 / 12 | Node i then node j. 2D uses Fx, Fy, Mz. 3D uses Fx, Fy, Fz, Mx, My, Mz. |
| `forces`, `globalForce` | Truss, corotTruss, twoNodeLink | 2 × dimension for trusses, 2 × NDF for links | Global nodal forces. |
| `forces` | zeroLength | 2 × NDF | `globalForce` produced a time-only row in the test. |
| `forces`, `globalForce` | ShellMITC4, stdBrick | 24 / 24 | Four shell nodes × 6, eight solid nodes × 3. Both layered and elastic shell sections tested. |
| `forces`, `globalForce` | quad | — | Failed in the bounds-checked solver during the quad-stack test. |
| `localForce` | Disp/force beam-column, elastic beam-column | 6 / 12 | Beam end vectors in local axes. Captured directly. |
| `basicForce`, `basicDeformation` | Spatial disp/force beam-column | 6 / 6 | Planar integrated beams returned 0 / 3 in recorder rows. The planar `basicForce` Tcl query is a separate supported command. |
| `basicForce`, `basicDeformation` | Elastic beam-column | 3 / 6 for supported basic force variants | The tested 3D elastic corotational element did not emit basic deformation. The GUI uses the local end-force response. |
| `section i force`, `section i deformation` | Disp/force beam-column | 2 for planar fibres, 4 for spatial fibres | Native axial and bending components and spatial torsion. The elastic cantilever section probe returned 2 in 2D. Aggregate section resultants are excluded from the GUI layout because the observed response omitted added shear components. |
| `integrationPoints` | Disp/force beam-column | Number of integration points | Positions are distances from node i. Elastic beam-column rejected this request. |
| `xaxis`, `yaxis`, `zaxis` | Disp/force/elastic beam, twoNodeLink, zeroLength | 3 per axis | Native recorders supply axes. The GUI stores the beam responses with the frame. |
| `section i fiberData`, `fiberData2` | Fibre disp/force beam-column | 5 / 6 per fibre | y, z, area, optional material id, stress, strain. A fibre-backed spatial aggregator also returned its base fibre state. A tested non-fibre section rejected both. |
| `section i fiber y z stressStrain` | Fibre disp/force beam-column | 2 | Selected fibre stress and strain. `section i fiber index stress` and `strain` separately returned one. |
| `axialForce`, `deformation` | Truss, corotTruss | 1 each | Axial force and elongation. The tower truss deformation recorder failed with a bounds check in a 3D model with six DOFs per node. The GUI disables elongation when the model has more DOFs than dimensions. |
| `material stress`, `material strain`, `material 1 stressStrain` | Truss, corotTruss | 1, 1, 2 | Stress and strain from the material response. |
| `basicForce`, `deformation` | zeroLength, twoNodeLink | 1 per material direction | The tested `material 1 stressStrain` returned 2. `force` gave the global nodal force vector. |
| `stresses`, `strains` | ShellMITC4 with elastic or layered section | 32 each | Four integration points × eight shell resultants or generalized strains. `section i force/deformation` returned eight at a single point. |
| `stresses`, `strains` | quad | 12 each | Four integration points × three plane components. stdBrick rejected these plural responses. |
| `vel`, `accel`, `reaction` | Node | 1 per DOF requested | Dynamic velocity and acceleration verified with the Bathe fixture. Some static or mixed probes crashed or emitted no rows. The GUI enables kinematics for domains whose first analysis is transient. It supplies translational components for those fields and all DOFs for support reactions. |
| `EnvelopeElement … forces`, `EnvelopeNode … disp` | Supported elements and nodes | Three rows of usual width | Min, max and absolute max. The GUI computes min/max and the first matching frame from the float32 stream, which retains frame indices through time resets. |

The probes also rejected beam `material stress/strain`, shell axes and
`integrationPoints`, and the tested shell layer fibre forms
`material 1 fiber 1 stress` and `section 1 fiber 1 stress/strain`.
Some aliases accepted a command and emitted time-only rows. Availability in
the plan uses the combinations that have defined layouts. Response vectors
are never synthesized for unavailable element families.

## HTTP contract (v1)

Connect using `127.0.0.1` or `localhost` and the port printed by the launcher.
The service validates the Host header and rejects any supplied Origin that
does not match the local HTTP origin. All POST and PUT requests require
`Content-Type: application/json`, including cancel and delete.

Bodies are JSON unless marked binary. Errors are `{"error": str, "log"?: str}`
with a 4xx or 5xx status. Inspect failures can also carry `file`, `line`, and
`trace`. Python failures can also carry `frames: [{file, line, name}]`. Binary bodies are little-endian float32.

Rows marked † are served by the mock first. Until the backend has them the
route answers 404 and the Api adapter rejects with `unsupported: true`, which
the UI shows as "not available".

| Method and path | Request | Response |
| --- | --- | --- |
| `GET /api/meta` | | `Meta` |
| `GET /api/scripts` | | `{scripts: [Script]}` |
| `GET /api/scripts/tree?path=` | | `{path, files: [{path, parent: string \| null, line: number \| null}]}` in depth-first order, each file once |
| `POST /api/scripts/open` † | `{path}` | `{script: Script}`; adds the file's folder to the catalog |
| `GET /api/scripts/source?path=` | | `{path, text, mtime?}` |
| `PUT /api/scripts/source` † | `{path, text}` | `{path, mtime}` |
| `POST /api/models/inspect` | `{path}` | `{geometry: Geometry, modelId?: str, summary?: ModelSummary}` |
| `GET /api/models/{modelId}/nodes/{tag}` † | | `NodeDetail` |
| `GET /api/models/{modelId}/elements/{id}` † | | `ElementDetail` |
| `GET /api/models/{modelId}/properties` † | | `{materials: [Property], sections: [Property], transforms: [Property]}` without fibers |
| `GET /api/models/{modelId}/sections/{tag}` † | | `Property` with `fibers: [{y, z, area, material}]` |
| `GET /api/models/{modelId}/checks` † | | `{checks: [Check]}` |
| `POST /api/models/modes` † | `{path, count}` | `{modelId, modes: [Mode]}` |
| `GET /api/models/{modelId}/modes/{index}` † | | binary, 3N: the mode shape in `nodeIds` order, using the 1-based `Mode.index` |
| `POST /api/runs` | `{path, threads?, capture?, steps?, confirmEvict?, units?, parameters?}` | `{runId}` or a 409 when a specific eviction needs confirmation |
| `GET /api/diagnostics?q=&kind=&status=&limit=&offset=` | | `{items, total}`, newest first |
| `GET /api/settings` | | Browser settings keyed by `strut.gui.*` |
| `PUT /api/settings` | `{values?, failures?}` | Merge JSON-encoded settings or import legacy failed opens |
| `GET /api/runs?expectedBytes=N` | | `{runs: [RunInfo], retention}`, newest first |
| `GET /api/runs/{id}/project` | | ZIP containing a finished parent run and its known inputs |
| `GET /api/runs/{id}/events?since=N` | | `{status: RunStatus, events: [RunEvent], next: int}` |
| `GET /api/runs/{id}/geometry` | | `{geometry: Geometry, modelId?: str}` |
| `GET /api/runs/{id}/frames/meta?since=K` | | `FramesMeta` |
| `GET /api/runs/{id}/frames/relative-peaks?frame=R&from=F&count=N` | Subtract reference frame R over N frames starting at F | Absolute X, Y, Z and magnitude peaks |
| `GET /api/runs/{id}/frames/data?from=K&count=M` | | binary, up to M frames of 3N; headers `X-Frames-From`, `X-Frames-Count`, `X-Frames-Width` |
| `GET /api/runs/{id}/nodes/{tag}/history` | | `{times: [number], ux: [number], uy: [number], uz: [number]}` for the current domain |
| `GET /api/runs/{id}/nodes/{tag}/envelope` | | `{node, firstFrame, min, max, minFrame, maxFrame, peakAbs, peakAbsFrame, peakMagnitude, peakMagnitudeFrame}` |
| `GET /api/runs/{id}/envelope` | | binary, 4N: per node max of abs ux, uy, uz and of the magnitude so far; header `X-Frames-Count` |
| `GET /api/runs/{id}/reactions` † | | `{nodes: [int], times: [number], fx: [number], fy: [number], fz: [number]}`, summed over the fixed nodes |
| `GET /api/runs/{id}/outputs` | | `{outputs: [Output]}` |
| `GET /api/runs/{id}/outputs/{name}?cols=0,3&maxRows=5000` | | `{name, cols: [int], rows: [[number]], totalRows, stride}` |
| `POST /api/runs/{id}/cancel` | `{}` | `{}` |

`events` and `frames/meta` may hold the request for up to one second when
nothing is new. `since` and `next` are cursors: pass the last `next` back.
`frames/data` may return fewer frames than asked; read the headers.
An output read keeps every `stride`-th row so that at most `maxRows` come back.
A Tcl error event carries the innermost source-file location Tcl reports and
the full Tcl trace. The engine's stderr still arrives as log events.

```ts
type Meta     = { entry?: string, engine: { name: string, version: string, binary?: string }, roots: string[],
                  threads?: { default: number, max: number },
                  engines?: Record<".tcl" | ".py", { name: string, version: string,
                                                    binary: string | null, available: boolean }>,
                  pythonInterpreter?: string | null }
type Script   = { path: string, name: string, group: string,   // path is the id
                  language?: "tcl" | "python", role?: "entry" | "included" | "fragment",
                  includes?: string[], includedBy?: string[], roots?: string[] }
type Geometry = {
  ndm: 1 | 2 | 3,
  nodeIds: number[],            // N tags
  coords: number[],             // 3N, zero-padded for ndm < 3
  elements: { id: number, type: string, nodes: number[] }[],   // nodes are tags
  fixed: { node: number, dofs: number[] }[],                   // may be empty
  masses?: { nodes: number[], values: number[] },              // † 3 translational values per node
  constraints?: { type: string, retained: number, constrained: number[] }[],  // † rigidDiaphragm, equalDOF, rigidLink
}
type ModelSummary = { ndf: number, elementTypes: Record<string, number>, materials: number,
                      sections: number, transforms: number, totalMass: number[], bbox: number[] }  // bbox is min xyz, max xyz
type NodeDetail    = { tag: number, ndf: number, coords: number[], fixed: number[], mass: number[],
                       loads: { pattern: number, values: number[] }[] }
type ElementDetail = { id: number, type: string, nodes: number[], length?: number,
                       props: Record<string, unknown> }          // the engine's own fields for this element
type Property = { tag: string, type: string, kind?: string, fiberCount?: number, [field: string]: unknown }
type Check    = { level: "info" | "warn" | "error", code: string, message: string,
                  nodes?: number[], elements?: number[] }
type Mode     = { index: number, eigenvalue: number, period: number, frequency: number,
                  participationMassRatios?: Record<string, number>,
                  cumulativeParticipationMassRatios?: Record<string, number> } // index is 1-based
type RunStatus = "running" | "completed" | "failed" | "cancelled"
type RunInfo  = { runId: string, path: string, status: RunStatus, startedAt: number, wallMs?: number, frames: number,
                  threads?: number, calls?: number, error?: string,
                  outcome?: RunStatus | "completed-with-failures", scriptMtime?: number }
type Monitor = { algorithm?: string, test?: string, tolerance?: number,
                 iterations?: number, norms?: number[],
                 steps?: {step: number, time: number, iterations: number | null, norms: (number | null)[], rc: number}[],
                 motions?: {axis: number, times: number[], values: number[]}[],
                 patternMotions?: {tag: number, axis: number, times: number[], values: number[]}[],
                 motion?: {axis: number, times: number[], values: number[]} }
type RunEvent =
  | { seq: number, ms: number, kind: "log", stream: "stdout" | "stderr", text: string }
  | { seq: number, ms: number, kind: "error", message: string, file?: string, line?: number, trace: string,
      frames?: { file: string, line: number, name: string }[] }
  | { seq: number, ms: number, kind: "model", nodes: number, elements: number, firstFrame: number }
  | { seq: number, ms: number, kind: "analyze-start", call: number, command: string, steps?: number }
  | { seq: number, ms: number, kind: "progress", call: number, step: number, steps?: number, time: number, frames: number, stepsPerSec: number, monitor?: Monitor }
  | { seq: number, ms: number, kind: "analyze", call: number, command: string, rc: number, time: number, frames: number, monitor?: Monitor }
  | { seq: number, ms: number, kind: "status", status: RunStatus, exitCode?: number, wallMs?: number }
type FramesMeta = { firstFrame: number, count: number, next: number,
                    times: number[], peaks: number[] }   // entries for frames max(since, firstFrame) .. count - 1
type Output   = { name: string, bytes: number, cols: number, rows?: number }
```

Frames:

- A frame is 3N float32 displacements in `nodeIds` order. Frame `i` has time
  `times[i]` and peak magnitude `peaks[i]`.
- Frames arrive while an `analyze` call is still running. `progress` events come
  at most four times a second during a call.
- The browser keeps frame metadata for the whole run and frame data in a bounded
  cache, and asks for data around the playhead.
- A `model` event starts a domain. After a `wipe`, geometry and frames describe
  the last domain that ran an analysis. Frame indices keep counting across
  domains, and frames below the latest `firstFrame` belong to an earlier domain.
  Earlier domains have their own read-only run IDs with a zero-based
  `domainIndex` and a `parentRunId`. Progress and analyze events carry run-wide counts.
- Tcl `remove recorders` stops user recorders. The probe restores its recorders
  before the next analysis in the same domain without resetting frame indices.
- Invalid displacement vectors fail the run before the affected frame is
  published. Mode shapes follow the same finite float32 range checks.
  Reading a non-finite recorder sample reports the output, row and column.
- The node envelope route returns signed minima, maxima and absolute peaks in
  XYZ order, plus the maximum vector magnitude in the current domain. Its frame indices are
  absolute run indices, with the first occurrence used for ties. It returns 404
  before the node has any frames. The v1 4N binary envelope stays readable.
- `RunInfo.outcome` is `completed-with-failures` when a process exits zero after
  any nonzero `analyze` result. Polling events still reports its legacy
  `completed` status. `scriptMtime` uses Unix seconds, like source `mtime`.
- Modal participation keys are the directions supplied by the solver
  (`MX`, `MY`, `MZ`, `RMX`, `RMY`, `RMZ` as applicable). Values are percentages.
- In the script tree, `parent` is the first route from the requested file and
  `line` is a 1-based location in that parent when available. Both are null for
  the requested file.


## HTTP contract (v2 additions)

All v1 routes keep their response shapes. New routes use the same error
object and binary content type. The engine fills the v2 fields independently
of the mandatory v1 displacement stream.

### Plan a run

`POST /api/runs/plan {path, threads?, capture?, steps?, modelId?}` estimates
recording from the displayed inspection snapshot when its ID matches the
script. Otherwise it inspects the model up to the first `analyze`. The launch
endpoint independently validates the current inputs. The estimate returns
the following object.

```ts
type CaptureOption = {
  history?: boolean, envelope?: boolean, interval?: number,
  groups?: string[], elements?: [number, number][]
}
type Capture = {
  preset?: "quick" | "standard" | "full" | "none",
  quantities?: Record<string, false | CaptureOption>
}
type Plan = {
  capture: Capture, threads: number | null,
  recommended: {preset: "quick" | "standard", reason: string},
  quantities: {
    id: string, label: string, available: boolean, availableEntities: number,
    availabilityReason: string | null, warning?: string,
    entities: number, values: number, recorderValuesPerStep: number,
    option: Required<CaptureOption> | null, bytesPerStep: number,
    envelopeBytes: number, totalBytes: number | null,
    solverOverheadNsPerValue: number | null, solverOverheadRangeMs: [number, number] | null
  }[],
  stepCount: number | null, stepSource: "history" | "literals" | "synthetic" | "unknown" | "user",
  legacyFrameBytes: number | null, totalBytes: number | null,
  freeBytes: number, reserveBytes: number, fits: boolean | null,
  time: {
    source: "history" | "cost-model" | "unknown", rangeMs: [number, number] | null,
    includesCapture: boolean, baselineRangeMs: [number, number] | null,
    extraSource: "history" | "calibration" | "none" | "unknown",
    extraRangeMs: [number, number] | null, knownRecorderRangeMs: [number, number] | null,
    unknownRecorderQuantities: string[]
  }
}
```

| Preset | History | Envelopes |
| --- | --- | --- |
| `quick` | `nodeDisplacement`, `supportReaction` | None in v2. The v1 displacement magnitude envelope is always present. |
| `standard` | Quick, `nodeRotation`, `elementForce`, `memberForce`, `memberAxes` | Every available result quantity except axes and integration-point locations. |
| `full` | Every available quantity | Same as standard. |
| `none` | The mandatory v1 displacement stream only | The mandatory v1 displacement magnitude envelope only. |

A plan request without capture settings tries Full, then Standard, then
Quick. Full and Standard qualify when they fit, use at most 128 MiB and
add at most 20 seconds of recorder time at the top of the estimated range.
When costs are unknown, the same preference applies up to 5,000 elements
if the known costs fit. You can explicitly choose a larger recording. These limits leave room above the
4,320-element frame-grid's 10.8 MB and 1.2 seconds of added wall time and
keep capture opt-in on the tower, where the measured known recorder
contribution alone exceeded 20 seconds. An explicitly supplied capture
object with no preset starts with standard. Each override inherits the preset settings and can
change `history`, `envelope` and `interval`, or disable the quantity with
`false`. Whole model is the default scope. Element groups and inclusive
element tag ranges form a union. Node quantities use whole-model scope,
with reactions limited to nodes having a fixed DOF. Interval is an integer
greater than zero. Full history keeps steps 0, N, 2N and so on within each
domain. Envelopes use every emitted step regardless of interval. All native
recorder writes still occur at every step. Integration-point locations are
included automatically when section-force history is enabled, unless
explicitly overridden. `nodeRotation` uses the standard field routes and can
be toggled independently. It contains `rz` in planar three-DOF models and
`rx, ry, rz` in spatial six-DOF models, for nodes with those DOFs. The
translation stream retains its 3N layout.

Fibre recording has no fixed width limit. The planner warns if the estimated
recorder work reaches 50 ms per step, exceeds 60 seconds in total, or storage
exceeds 128 MiB. With an unknown step count it estimates history storage per
100 steps. You can start the run with the original scope, or narrow it to
reduce overhead. Warnings apply to envelope-only requests too. Each fibre at
each integration point emits six native values, of which the GUI retains
stress and strain. The native recorder previously stalled on a tower at
27.36 million values per step. Try a short run first for very wide recordings.

`POST /api/runs {path, threads?, capture?, steps?}` accepts the same capture. A launch without a capture uses the last explicit
capture for the script, then the recommendation. Its
response remains `{runId}`. `GET /api/runs/capture?path=` returns
`{capture: Capture | null}`. Last configuration and timing samples live
under `$XDG_STATE_HOME/strut-gui` or `~/.local/state/strut-gui`. The plan
reports the most recent compatible completed run's committed frame count
when present. Otherwise simple top-level `analyze` counts estimate the nominal
analysis path. The Tcl scanner also understands literal `set` constants. Retry branches,
sourced analysis, changed topology and nonliteral counts can make the
estimate incomplete. `null` indicates unknown. In either request, pass a
positive safe integer `steps` to override the estimate. The plan reports
`stepSource: "user"` and uses that count for size, disk fit, recorder warnings
and timing. Historical timings scale by the ratio of requested to observed
steps. The script still executes its own analysis commands.

`bytesPerStep` is the cost on a sampled step including the binary index.
For envelope-only quantities it is zero. `totalBytes` includes final
envelope storage and the v1 float32 displacement file. Tcl script outputs,
logs and inspection files are outside this estimate. `availableEntities`
counts supported entities before scope, `entities` counts distinct selected
tags, and `values` counts the actual scalar columns across fields. A request
may select zero supported entities even when the quantity is available for
the model. `recorderValuesPerStep` includes the raw fibre coordinates and
material metadata that Strut writes but the adapter strips.

The run emits `{kind: "capture-stopped", field, reason, historyOnly, seq, ms}` for
missing or invalid recorder data and when the disk guard drops history.
It sacrifices the largest remaining optional history by bytes per step
when free space drops below the configured reserve (128 MiB by default).
Set `STRUT_GUI_RESERVE_BYTES` before starting the service to adjust the reserve
for planning and recording. The expected step count only informs
the estimate. Existing rows remain readable
and envelopes continue if requested. The Tcl session cannot remove a
single recorder after analysis starts. The adapter drains its FIFO and drops
new history, so disk use falls while solver-side recorder work continues.

### Model metadata and results

All run-relative paths below are prefixed with `/api/runs/{runId}`. The
same metadata shape is available at `/api/models/{modelId}/metadata`.

| Method and path | Request | Response |
| --- | --- | --- |
| `GET /model-metadata` | | `{title?, units?, groups, levels, levelSource, verticalAxis, patterns, timeSeries}` |
| `GET /fields` | | `{firstFrame, status, fields: Field[]}` |
| `GET /fields/{field}/layout?from=&count=` | | `{id, from, next, total, entities: Entity[]}` with up to 1,000 entities |
| `GET /fields/{field}/data?from=&count=` | | Binary field rows |
| `GET /fields/{field}/index?from=&count=` | | Binary row index, 12 bytes per sample |
| `GET /fields/{field}/entities/{tag}?from=&count=` | | Binary rows for a single node or element |
| `GET /fields/{field}/envelope` | | Binary min, max, min-frame and max-frame arrays |
| `GET /elements/{tag}/diagram?frame=` | | `{source, components, stations, values, recordedComponents, frame, axes}` |
| `GET /elements/{tag}/diagram?envelope=1` | | `{source, components, stations, min, max, minFrames, maxFrames, recordedComponents, axes}` |
| `GET /elements/{tag}/pairs` | | `{pairs: Pair[]}` |
| `GET /elements/{tag}/pairs/{index}?from=&count=` | | Pair fields plus `{frames, times, x, y, next}` |
| `POST /section-cut` | `{elements, nodes, about?, from?, count?}` or `{axis?, coordinate, group?, tolerance?, about?, from?, count?}` | `{about, terms, rows: [{frame, time, force, moment}], next}` |
| `GET /storey-profile?frame=&group=` | Optional group id | `{frame, about, rows: [{level, z, force?, moment?, terms?, error?}]}` |

```ts
type Field = {
  id: string, quantity: string, width: number, entityCount: number,
  option: Required<CaptureOption>, count: number, samples: number,
  historyStopped: string | null, error: string | null,
  historyBytes: number, envelopeBytes: number, parseMs: number, storeMs: number
}
type Entity = {
  id: number, offset: number, width: number, components: string[],
  point?: number, fibers?: [number, number][], nodes?: number[]
}
type Pair = {
  tag: number, xField: string, yField: string, xComponent: number, yComponent: number,
  xLabel: string, yLabel: string, fiber?: [number, number]
}
```

`from` and `count` on the field data, index and entity routes refer to
sample ordinals within that field and default to 0 and 1. These routes use
`X-Frames-From`, `X-Frames-Count` and `X-Frames-Width`; width counts
float32 columns except on the row index route, where it is 12 bytes. Read
each index record as a little-endian uint32 domain step at byte 0 and a
little-endian float64 analysis time at byte 4. The global frame is domain
step plus `firstFrame`. Time can repeat or reverse. Index and data rows
match by ordinal. `count` in the field manifest counts retained history
rows, while `samples` counts ingested rows including envelope-only and
discarded history. Endpoints can return fewer rows than requested.

Each envelope array has `X-Frames-Width` entries. The first and second
arrays contain float32 minima and maxima. The third and fourth arrays
contain uint32 global frame indices. Ties keep the first frame. The
`X-Frames-Count` header is the total number of samples accumulated. An
envelope with zero samples returns 404. Use run status and the per-field
error and history stop reason to distinguish a live result from a partial
one. V2 fields, like v1 geometry, address the latest domain.

| Field or quantity | Entity layout |
| --- | --- |
| `nodeDisplacement` | ux, uy, uz with zero padding in 2D. |
| `nodeRotation` | Rotational displacements in native global DOF order. |
| `nodeVelocity`, `nodeAcceleration` | Translational DOFs in global axes. |
| `supportReaction` | Global nodal forces and moments. Labels are the native DOF order. This is the per-node result for the v1 reaction sums. |
| `elementForce` | Global nodal vectors in connectivity order. Components are `<zero-based-index>:Fx`, etc. Resolve the index against `Entity.nodes`. Missing physical components are omitted. |
| `memberForce` | i then j, each ordered N, Vy, Mz in 2D or N, Vy, Vz, T, My, Mz in 3D. Component labels include `i:` or `j:`. |
| `memberAxes.1`, `.2`, `.3` | Local x, y or z axis in global xyz coordinates. |
| `integrationPoints` | Distance from node i in model length units, in integration-point order. |
| `sectionForce.{i}`, `sectionDeformation.{i}` | Native section components at one-based point i, with explicit force and conjugate strain labels. |
| `fiberStressStrain.{i}` | Pairs of stress, strain at one-based point i, in the order of the `Entity.fibers` coordinate pairs. |
| `axialForce`, `axialDeformation`, `materialStressStrain` | One axial force, one elongation or one stress/strain pair. |
| `springForce`, `springDeformation` | Material-direction order. Component labels give the Tcl direction numbers. |
| `shellStress`, `shellStrain`, `quadStress`, `quadStrain` | Integration-point-major. Each component label is prefixed with the one-based point and a colon. |

A member diagram uses positive-face values from the recorded local ends.
The i-end value is negated. `interior` identifies directly sampled section stations
(`recorded`), equilibrium reconstruction (`equilibrium`), or a fallback limited
to end forces (`interpolated`). `memberLoads` is true for a member with known
element loads, false for a member without element loads, and null when the
loads or their factors are unknown. Probes trace `eleLoad` commands by load
pattern and collect pattern factors by analyze call. Reconstruction covers full
uniform and point member loads with Linear or Constant factors, including frozen
patterns. Point loads provide both sides of the discontinuity at the same
station and list its position in `discontinuities`. An envelope evaluates the
same stations at retained frames. `recordedComponents` identifies recorded
components at each station. `axes` is three xyz unit vectors or null. Frame
arguments are global frame indices. A missing requested sample returns 404. If the recorded ends fail the
load-equilibrium check, the diagram returns only the ends and an
`interiorReason`.

Pair indices are zero-based in the list returned for the current run and
element. Pair histories align x and y by global frame, page from a global
frame cursor and return up to 10,000 matched samples. Stress/strain uses
x=strain and y=stress. Moment/curvature uses x=curvature and y=moment.
Truss and spring histories use x=deformation and y=force. A pair requires
both histories. The browser should refresh the list after capture becomes
available or the domain changes.

A cut sums the selected elements' recorded nodal resisting forces at the
selected nodes. Its moment is the sum of each recorded nodal moment plus
`(nodePosition - about) × force` in the original geometry. The default
reference point for a saved browser cut is the centroid of the unique cut nodes.
The request and response carry `reference: {mode, point}` with modes
`centroid`, `origin` and `point`. Existing clients can pass `about` directly or
omit it to use the global origin. The plane form selects an upper free
body along axis 0, 1 or 2. It requires the plane to pass through an element
face defined by the nodes at that elevation. Elements lying in the plane
are excluded. Axis cuts reject interior intersections. For an arbitrary
plane, send `plane: {normal: [nx, ny, nz], point: [x, y, z]}`. The normal
points toward the retained side. Optional `plane.elements` restricts the
cut to selected element tags. Static and transient member cuts balance
recorded global resisting forces on the undeformed chord. Full-span uniform
and point beam loads require resolvable Constant or Linear factors. This basis
excludes distributed inertia and Rayleigh damping. Unsupported loads, joint
offsets and inconsistent end forces produce errors.

**Estimate shell and solid interior cuts** sets `plane.continuum` to `"mean"`.
This uses the first moments of self-equilibrated nodal forces and couples
to estimate average traction and bending across a planar convex shell or
quad, affine eight-node brick or tetrahedron. It cannot recover stress
gradients. The response identifies estimated elements in `meanStressElements`.
Use a mesh-edge cut for recorded nodal resultants. For folded or disconnected
walls, **Wall panels** creates separate cuts with local axes and centroids.
The combined cut reports global forces and moments.


A missing required force is an error. Storey profiles apply this rule at all recorded levels,
report unavailable levels individually, and use one datum for the profile.
The default is the global origin. A profile centroid uses all model nodes.
The profile and envelope routes accept a JSON-encoded `reference` query
parameter and return the resolved point in `reference.point` and `about`.
`GET /api/runs/:id/storey-envelope` accepts the same optional group and
reference as the profile. It returns `{ready, done, total, rows}`. Poll until
ready before using extrema. The server scans retained force frames once per
run domain, group, datum and history length. Each row carries min and max
vectors and their global frames. Displacement and drift use every retained
displacement frame, including in Quick runs. Shear and overturning moment use
retained global force frames. The `availability` map uses the same status,
reason and fix shape as `fieldAvailability` for `shear` and
`overturningMoment`. Drift is the difference of adjacent level means divided
by their height difference. Cut `from` is a field sample ordinal, `count` defaults
to 10,000, and `next` advances by the returned samples.

Sidecar groups, levels and units follow the
[generator schema](../scripts/megatall_gui/README.md). With no sidecar,
levels are distinct node elevations rounded to six decimal places, using Z in
3D and Y in 2D. `levelSource` is `sidecar` or `derived` in the real adapter.
`verticalAxis` is the zero-based index. Patterns have `{id, type, timeSeries}`
and time series have `{id, type}`. The series link is supplied for a tagged
Plain series or the recorded UniformExcitation acceleration series.
Existing `analyze-start` and `analyze` events define stages.

### Browser result contract

- CSV downloads start with one row of column names followed directly by data.
  They omit the run metadata produced by `exportHeader()`.
- `exportHeader(extra)` produces plain `# key: value` provenance lines for
  the displayed run, including script revision, engine version, result mode,
  units and field capture status. Pass `extra.fields` to select the involved
  field IDs. `exportColumns(index)` returns `frame, call, kind, step,
  loadFactor, time`. Frame and step numbers in CSVs are one-based. Static
  samples have an empty time cell and transient samples an empty load-factor
  cell. `exportStem(suffix)` carries the displayed run number.
- `cutResultant(id)` exposes the shared history, exact-frame lookup and
  component extrema at the saved datum. `setCutReference` replaces the
  datum and reloads the history. `storeyDatum` and `setStoreyDatum` select
  the profile datum. Profiles and envelopes carry physical moment axes in
  `momentSeries`, as `{axis, response}` pairs.
- Field manifests include `lastFrame`, the capture plan used by the run and
  supported tag ranges keyed by quantity. `fieldAvailability(quantity, tag?)`
  reports capture, scope, engine support, refusal, partial history or a missing
  frame, with a focused capture when possible. `requestCapture(fix)` publishes
  its quantities, scope and sequence in `state.capture.request`.
- `requestPlan()` saves root edits and invokes the editor's include-save
  command before planning. Edits invalidate the current plan through
  `state.capture.planStale`. Versions without timing calibration use a labelled
  model-size estimate with a wider range. Unknown step counts return
  `per100StepsBytes` and `time.per100StepsRangeMs`.
- `nodeRotation(tag)` returns named rotation components at the playhead or
  signed governing components in envelope mode. `nodeEnvelope(tag)` includes
  those components in `rotation` when available. Modes flag inconsistent
  cumulative participation with `participationSuspect`.

### Run retention

Unpinned runs and recorder files live in the session cache. Pinned runs are
saved in the directory exposed by `/api/meta.savedRunsDirectory`
(`savedRunsDisplay` is the same path shortened for display: relative to the
server's working directory when inside it, else with `~` for the home directory).
By default, retention has no fixed quota. The service checks free disk space
and the results drive reserve. Set `STRUT_GUI_RETENTION_BYTES` to impose a
separate quota across runs. `/api/meta.retention.budgetBytes` is null when
no quota is set. `GET /api/runs` keeps its
`runs` array and adds `retention: {budgetBytes, usedBytes, wouldEvict, lastEvicted}`.
Each run has `pinned`, `saved` and `bytes`. A plan reports the oldest eligible
`wouldEvict` before launch. The list can account for projected bytes using
`expectedBytes`. A launch that requires eviction must pass the current
candidate's `confirmEvict` ID to `app.run()` and `POST /api/runs`.
Without a matching confirmation, the endpoint returns HTTP 409 with
`{error, needsDecision: "would-evict", run: RunInfo}` and leaves all runs
and their files in place. The state action rejects with the same decision
and candidate. Changes in the candidate require another review.
A confirmed launch records `lastEvicted: {run, at, byRunId}`. Here, `at`
is Unix epoch milliseconds. Manual deletion leaves this record untouched.
`app.dismissEviction()` clears the notice for the current browser session.
When measured output exceeds the remaining budget, the run ends with a
retention error and its result files are released. The retained event log
carries the reason. `POST /api/runs/:id/pin` takes `{pinned: boolean}`.
`POST /api/runs/:id/delete` removes a finished run and its files.

### Recorder calibration and checks

Timings below use the development binary named above, local storage and four
solver threads. Calibration used five rounds with shuffled control and
treatment order. Each treatment added one quantity's native text recorders
to the same script and wrote to temporary files. Differences include the
solver's recorder setup, calculation, text formatting and file writes.
They exclude FIFO backpressure and Python ingest. Frame-grid supplied
beam, node and fibre rows. Separate 400-element shell, quad, truss, spring
and transient models supplied the other quantities. Values below are
nanoseconds per scalar written by the solver, with the time column excluded.

| Quantity | Median | Minimum to maximum |
| --- | ---: | ---: |
| Displacement | 126.4 | −1,440.0 to 1,413.6 |
| Support reaction | 15,157.2 | −30,768.1 to 67,506.0 |
| Velocity | 62.2 | 53.7 to 65.6 |
| Acceleration | 59.1 | 46.1 to 63.6 |
| Global element force | 560.1 | 428.2 to 927.8 |
| Local member force | 614.9 | 475.0 to 661.1 |
| Member axes | 160.2 | −70.6 to 564.7 |
| Integration points | 2,066.4 | −411.4 to 9,681.6 |
| Section force | 156.1 | −2,530.7 to 1,621.8 |
| Section deformation | 339.1 | −1,909.5 to 4,601.1 |
| Fibre data, including raw metadata | 117.3 | 96.3 to 207.9 |
| Truss axial force | 310.0 | 300.8 to 346.8 |
| Truss elongation | 197.6 | 192.9 to 231.0 |
| Truss material stress and strain | 251.5 | 240.3 to 260.1 |
| Spring force | 358.3 | 338.6 to 375.0 |
| Spring deformation | 270.6 | 245.6 to 301.2 |
| Shell stress resultants | 203.1 | 199.4 to 239.2 |
| Shell generalized strains | 201.6 | 198.0 to 205.7 |
| Quad stress | 83.8 | 82.0 to 90.9 |
| Quad strain | 88.8 | 86.0 to 93.1 |

Where the spread crosses zero, the plan uses zero added overhead as the lower bound. Displacement
shares the v1 recorder. Its v2 history still has a storage cost. Fibre
estimates above the calibrated width of 72,576 native values per step
extrapolate from the smaller frame-grid trial. They can substantially
underestimate large-model costs. `knownRecorderRangeMs` is the sum of measured contributions
and may materially underestimate end-to-end overhead. `extraRangeMs`
is null if a contribution is unknown. Matched recorded run and baseline
timings take precedence when both exist.

For a fresh 3D script in the tested size range and four-thread configuration,
the displacement-only cost model uses 6–35 microseconds per element-step.
The two reference observations were 0.816 s for 4,320 elements × 14 steps
and 14.649 s for 50,350 × 30. Their estimated ranges were 0.363–2.117 s
and 9.063–52.868 s. The midpoints overshot by 52% and 111%. Both observations
informed the range. There was no held-out model validation. A matching
entry in run history gives a wall-time range widened by 20% below the
fastest sample and 25% above the slowest. Check `includesCapture` before
presenting the range as the time for the selected configuration.

Independent recorder files checked 5,172 sampled values over 17 small runs,
with a relative tolerance of 3 × 10⁻⁷ and an absolute tolerance of 10⁻⁸
in model units. The cases covered 2D and 3D dispBeamColumn, forceBeamColumn,
and elasticBeamColumn, truss, corotTruss, zeroLength, twoNodeLink,
ShellMITC4 with elastic and layered sections, quad, stdBrick and the Bathe
transient fixture. Tests compared first, middle and last samples and the
values and reported frames of extrema. On a two-storey cantilever with
a horizontal tip load of 10, the lower member diagram returned a shear of
−10 and local moments of −60, −45 and −30 at distances 0, 1.5 and 3.
The upper free-body cut and base reaction each returned global Fx = −10.
The fibre force-beam displacement cycle repeated the measured loop
turning points (curvature, moment) of (−0.0713333, −30.6172848) and
(0.0713333, 30.6172848) over two cycles.

Frame-grid standard retained 14 frames across four calls and used exactly
10,778,712 bytes including indices, envelopes and the v1 frame data.
The two standard runs took 2.029 and 2.012 s. The second plan used history
for both its 14 steps and 1.623–2.536 s wall range. The displacement-only
run took 0.816 s.

The generated 20-step tower added 10 gravity steps, giving 30 frames when
the run completed. Values in the next table are bytes per saved step,
including index records. The last column is the standard envelope budget.

| Quantity | Standard history | Full with fibre scope set to coupling-beams | Standard envelope |
| --- | ---: | ---: | ---: |
| v1 displacement frames | 326,640 | 326,640 | 0 |
| Node displacement | 326,652 | 326,652 | 1,306,560 |
| Support reaction | 2,796 | 2,796 | 11,136 |
| Element nodal force | 3,128,748 | 3,128,748 | 12,514,944 |
| Local end force | 1,447,980 | 1,447,980 | 5,791,872 |
| Member axes | 1,086,012 | 1,086,012 | 0 |
| Integration points | 0 | 354,612 | 0 |
| Fibre stress/strain | 0 | 0 | 145,927,680 |
| Truss axial force | 0 | 14,284 | 57,088 |
| Truss material stress/strain | 0 | 28,556 | 114,176 |
| Shell resultants | 0 | 2,126,860 | 8,507,392 |
| Shell generalized strains | 0 | 2,126,860 | 8,507,392 |

Standard estimated 372,303,080 bytes with 420.98 GB free. The plan had a
displacement-only history range of 11.719–18.311 s and unknown total
recorder overhead. The first unmodified standard trial was cancelled
after 194.311 s with zero displacement frames published and 72,626,048
bytes from partial fields. It completed the first integration-point fibre
row and stalled while serving the remaining fibre output for the first
step. The native process had written about 200 MB and continued using
one CPU core with no increase in bytes written during a later sample.
The first fibre row took 800 ms to parse and 7 ms to accumulate on the
server. The tower produces 9,120,480 normalized fibre scalars per step,
and the native text response writes 27,361,440 scalars with the repeated
coordinates, areas and tags. The recorder path inside the native solver
dominated the stalled run. The GUI keeps the standard plan explicit
and offers `quantities: {fiberStressStrain: false}` to omit that field.
The current adapter parses fibre rows in pipe chunks to bound its memory.

Standard with fibre explicitly disabled completed in 102.689 s, 88.040 s
above the 14.649 s displacement-only run. It used exactly the planned
226,375,400 bytes and peaked at 699,552 KiB RSS on a separate server with
small-model checks already resident. Its local profile, diagram and
30-frame core cut reads took 131.61, 0.68 and 15.45 ms. The per-step parse
and store averages in milliseconds were 0/4.29 for displacements,
0.11/0.06 for reactions, 124.02/37.74 for global forces, 57.80/17.25 for
local forces, 18.70/0.22 for axes, 0.50/0.17 for axial force, 1.07/0.34 for
truss material, 83.27/25.60 for shell resultants and 90.46/27.11 for shell
strains. Every selected field delivered all 30 samples. The known
calibrated recorder contribution was 21.629–36.140 s and underestimated the
observed end-to-end overhead. The overall estimate remained unknown.

Full with fibre history scoped to coupling-beams completed in 103.047 s
and stored exactly 365,910,560 result bytes. The group contains 1,840 shell
elements and 3,568 trusses, and the plan reported zero selected beam
fibres. Shell layer histories are unavailable through the tested recorder
forms. The run therefore contains shell resultants and truss material
history. It has no coupling-beam fibre histories. A separate run scoped to
tower beam element 1 completed all 30 frames in 13.749 s and captured
144 fibre pairs across three integration points. The displacement-only
trial used 9,799,200 bytes and took 14.649 s. The shared server's peak RSS
across the cancelled standard and completed full trials was 1,986,484 KiB.

In the completed full trial, server parse/store milliseconds per step
averaged 0/4.20 for displacement, 0.12/0.05 for reactions, 129.33/37.91 for
global forces, 59.65/17.13 for local forces, 20.18/0.18 for the three axis
fields combined, 11.24/0.06 for integration points, 0.53/0.20 for axial
force, 1.16/0.36 for truss material, 86.68/25.66 for shell resultants and
95.46/28.25 for shell generalized strains. The server consumed all 30 rows
for every selected field. The recorded parse/store time was below the
observed step wall time. These timings exclude wait and FIFO transport.

On that run one HTTP read of the 128-level profile at frame 19 took
123.57 ms. Element 1's diagram at frame 19 used the two recorded end
vectors over 11.1896 length units and took 0.71 ms. The L001 core-wall cut
at elevation 6 took 15.28 ms for all 30 frames. Its first frame's global
forces were approximately (−13.206, −146.079, 314,305,613) in sidecar units.
The reads were local and measured singly.

An engine-side writer would need committed step ids and times, fixed
entity offsets and component tags, group selection before response
evaluation, binary scalar rows and in-engine envelope updates. For the
tower it would also need batched section state access so removing text
formatting does not preserve the serial per-element fibre response cost.

### Round 3 additions

- `app.memberDiagramField(component)` returns null until end data is available, or
  `{ ends, curved, interior, peak, coverage }`. `ends` uses the existing
  `memberEndForces()` shape. `curved` contains an `Int32Array` of member tags
  and `samples` equally spaced `Float32Array` values per tag, contiguous in tag
  order. `interior[tag]` gives equilibrium, recorded, or interpolated, with
  interpolated as the default for omitted tags (`interiorFor(tag)` resolves it).
  `peak` is null or the signed largest absolute value, for example
  `{ member: 1, station: 2, value: 8, frame: 4 }`. Station is distance from
  the i node in model length units, value is in the selected component's units,
  and frame is absolute and zero-based. `memberDetail().maxima` identifies
  each component's positive maximum as `{ component, station, value, frame }`.
  Equilibrium step diagrams include exact zero-shear stations, and envelope
  diagrams also expose analytic extrema when they lie between display stations.
- With an active mode shape, `screenField().suspendedBy` and
  `app.resultSuspension()` return `"mode"`. Run selectors such as
  `memberDiagramField()` and `cutResultant(id)` return null. Overlay settings
  remain selected for returning to the run. A modal `exportHeader()` includes
  the script revision, model ID, mode number, eigenvalue and engine normalisation.
- Coverage is `{ frames, total, interval }`, for example
  `{ frames: 4, total: 14, interval: 4 }`. Field manifests expose history
  `coverage` and `envelopeCoverage`. Typed binary field responses, section cuts
  and storey results expose `coverage` for their force source. Storey results
  carry `displacementCoverage` separately. Per-value field envelopes ingest each
  recorder row before applying the history interval. Custom cut and storey force
  results based on retained frames report that count. `exportHeader()` marks
  thinned histories and reports their coverage by field. `fieldAvailability()`
  reports `status: "thinned"` when the history is thinned and the queried sample
  is available, or `"frame-missing"` when the sample is absent.
- `frameAddress(i)` and `exportColumns(i)` expose `pseudoTime`,
  `patternFactors` and `loadFactor`. Pseudo-time is the static domain
  coordinate. Actual dimensionless factors are keyed by pattern tag when observed,
  for example `{ pseudoTime: 1, patternFactors: { 1: 2 }, loadFactor: 2 }`.
  The scalar `loadFactor` and legacy `lambda` are null unless a single pattern
  factor is known. Engineering CSV address columns are frame, call, kind,
  step, t* (static), Load factor, Time, and Pattern factors by tag (JSON).
  Consumers that use the raw address keys receive `pseudoTime`, `loadFactor`,
  `time`, `patternFactors`, and the legacy `lambda` alias. The final committed frame
  of a successful static analyze call can carry observed factors. Transient
  addresses use domain time and null static coordinates.
- `app.runFieldsReady()` reports whether the displayed run's manifest and
  rotation layout are resolved, including its rotation envelope in Envelope
  view when captured. It is false during a run switch and in mode view.
- `app.aggregateWatermark()` is the zero-based absolute frame covered by the
  displayed displacement aggregates, or null before an envelope arrives.
  For example a 31-row envelope starting at frame zero covers frame 30.
  `nodeAggregateHistory(tag)` returns the history through that frame once
  available. `nodeEnvelope(tag).frame` carries the same watermark.
- Storey step rows retain `drift` and expose the same vector as `meanDrift`,
  the drift of mean displacement. `localDrift` is the signed governing local
  drift by global component and `localDriftNodes` carries its lower and upper
  node tags per component. For example `localDrift: [0.008, 0, 0]` and
  `localDriftNodes: [[1, 3], [1, 3], null]` can coexist with zero mean drift.
  Drift is dimensionless. No vertical pair yields null. Envelope rows retain
  extrema and frame vectors for both definitions and carry
  `localDriftMinNodes` and `localDriftMaxNodes`.
- Captured section-force and section-deformation pairs use the existing
  `responsePairs` shape and integration-point IDs, for example
  `sectionForce.1` and `sectionDeformation.1` when the model snapshot provides
  the section and integration-point layout. The tested ElasticForceBeamColumn3d
  snapshot omits that layout. Its script's native section files are linked below.
- `RunInfo.saved` is true once the run is committed to durable storage.
  Pinning a completed run saves it immediately. Pinning an active run requests
  saving after it finishes. `/api/meta.savedRunsDirectory` gives the location
  (default `$XDG_DATA_HOME/strut-gui/runs`, with `~/.local/share` as the data
  home fallback). Use `serve.py --saved-runs DIR --engine fake` to open a saved
  results directory without a solver. Each run directory contains a versioned
  `__gui_run.json` with the geometry, fields, events and script revision, and
  the captured field data and native recorder files it references.
  `GET /api/runs/ID/source` returns the captured path, text, modification
  time and sidecar. A new run that cannot fit in retention returns an error
  naming the estimated bytes needed, saved bytes, and budget.
  When automatic capture does not cover an element, `fieldAvailability(id, tag)`
  includes `nativeRecorders` (empty if none match). Each entry has `name`,
  the exact Outputs name, `response`, the declared section response,
  `elements`, and `columns: { from, to, time }` for the queried element.
  Column indices are zero-based, `to` is exclusive, and `time` is null when
  the recorder omits the time column. If a multi-element recorder's spans
  cannot be resolved, `from` and `to` are null. For example
  `{ name: "section_force.out", response: "section 1 force", elements: [1], columns: { from: 0, to: 6, time: null } }`.
- In envelope mode `memberDiagramField().curved.min` and `.max` hold both
  bounds in the same members-by-samples layout as `.values`. Signed end
  bounds are available through the existing `ends.envelope` vectors using
  the i-end sign convention. Known unloaded members report equilibrium with
  two endpoints. The sparse curved arrays omit straight lines.
- `app.alignOutput(name, null)` returns `{ frames: Int32Array, times: null }`
  when recorder declaration and row count establish the mapping, or
  `{ frames: null, times: null, reason }`. For example, a recorder that begins
  at F1 and is read at stride 2 can return `[1, 3, 5]`. The output response
  supplies the proven absolute `frameStart` and exclusive `frameStop`.
  Plot series with `timeColumn: null` keep `x` and `y` as vectors and add
  `xKind: "frame" | "row"` and an optional alignment reason. Row indices are
  one-based and respect the read stride. No recorder value column is consumed
  as time.
- A thinned element-force capture on a model with at most 8,192 captured
  elements retains an auxiliary stream of incoming recorder rows for cuts and
  storey resultants, capped at 16 MiB and subject to the disk reserve. Resultants
  can then use every committed row, including custom cuts and datums defined
  after the run. They report interval 1. If the bound is exceeded, they use
  the retained force history and report its actual coverage. This does not
  change the user-facing element-force field's history interval.
- Cut responses and `app.cutResultant(cutId)` expose actual field
  `dependencies`, currently `["elementForce"]` for global nodal resultants.
  `app.exportHeader({ cut: cutId })` uses those dependencies for capture status
  and includes the cut coverage.
- `app.exportHeader({ context: "mode" })` supplies modal provenance once a
  mode list is available, including engine, script revision, model ID, count
  of modes and normalisation. Mode number and eigenvalue appear when selected.
  The default whole-model, origin-datum storey extrema are also accumulated
  during ingestion when level count multiplied by captured element count is
  at most 150,000. Other resultants use the bounded auxiliary stream because
  cuts, groups and datums can be defined after the solve.
