# Strut GUI: product brief

Who it is for: a structural engineer or researcher who runs nonlinear analyses
for a living. They know SAP2000, ETABS, Abaqus Viewer, STKO or GiD. They have an
OpenSees Tcl or OpenSeesPy script that already works, and they open this program to check the
model, run it, watch it, and pull numbers out. They judge it in the first minute
by whether it behaves like a tool they would trust with a deadline.

What they will not forgive: lag, a model they cannot navigate, a run that looks
frozen, numbers without units or precision, results they cannot get out, and
anything that looks like a web demo.

## Jobs, in order of importance

1. **Check the model before running.** See it, orbit it, find a node or element
   by tag, see supports, masses, constraints and sections, and be told what
   looks wrong (free nodes, missing supports, zero mass in a dynamic run).
2. **Run and trust the run.** Always know what the solver is doing: which
   `analyze` call, step k of n, analysis time, steps per second, time left,
   convergence trouble. See the structure move while it runs. Cancel at once.
3. **Read the response.** Deformed shape with a scale they control, contours by
   component, peak values and where they occur, envelope over the run, mode
   shapes and periods.
4. **Interrogate a point.** Click a node or element and get everything about it,
   plus its history, linked to the animation time.
5. **Get numbers out.** Tables, time histories, CSV, a screenshot.
6. **Fix the script and go again.** Read the script, edit it, see the Tcl error
   next to the line, rerun, compare with the last run.

## Standards every feature meets

- **Speed.** Nothing blocks the viewport. Camera and playback run at display
  rate on 50,000 elements. Any list, table or tree over 200 rows is virtualised.
  No work per frame that grows with model size outside the renderer.
- **Selection is global.** One selection (nodes and elements, multi) shared by
  viewport, browser, tables, inspector and plots. Selecting anywhere shows
  everywhere. Hover is shared the same way.
- **Time is global.** One playhead shared by the viewport, the timeline and every
  plot cursor. Show analysis time, not only frame numbers.
- **Numbers.** Engineering format with a consistent significant-digit setting,
  right-aligned in tabular figures, copyable. Unit labels come from a user
  setting (the scripts are unitless); never guess a unit.
- **Keyboard.** Everything reachable from the command palette. Standard
  shortcuts: `Space` play, arrows step, `F` fit, `Esc` clear selection, `1`…`6`
  views, `Ctrl+K` palette, `Ctrl+Enter` run, `?` shortcut sheet.
- **States.** Every panel has a designed empty, loading, error and "not
  available" state that says what to do next. Errors show the engine's own text.
- **Layout.** Resizable, collapsible docks that remember their sizes. The
  viewport never drops below half the window unless the user asks.
- **Look.** A dense desktop engineering tool: small type, tight rows, hairline
  borders, one accent colour, no cards with shadows, no gradients, no emoji.
  Light and dark. The model is the most colourful thing on screen.
- **Honesty.** Never show stale or partial results as final. Mark a live run as
  live, a cancelled run as partial, a failed step as failed.

## Features and their folders

Each feature is one folder under `web/src/features/` and one stylesheet under
`web/styles/features/`. They share state, never each other's code.

| Feature | Where | What a professional expects |
| --- | --- | --- |
| `scripts` | left dock | Open by path, recents, searchable catalog with folders, which scripts failed to open and why. Tcl scripts and OpenSeesPy scripts open the same way; a Python script runs unchanged, with its `openseespy.opensees` import served by Strut. |
| `browser` | left dock | Model tree: nodes, elements by type, sections, materials, constraints, masses, with counts; show, hide and isolate from the tree; find by tag; model checks with jump-to. |
| `viewport` | centre | Orbit about the point under the cursor, zoom to cursor, pan, perspective and orthographic, view presets and a view cube; wireframe, shaded and both; node and element labels; supports by fixity type, masses, rigid diaphragms; node, element and box selection, hover tooltips; hide, isolate, section cut; contour legend with min and max markers on the model; PNG export. |
| `transport` | under the viewport | Timeline on analysis time with one segment per `analyze` call, live edge while running, play, pause, loop, step, speed as a multiple of real time, follow-live; result component (magnitude, X, Y, Z, envelope); deformation scale (auto, true scale, typed value); `Δu` (on by default) subtracts the last saved displacement of the preceding successful static stage during transient playback, including any other static preload; legend range (auto per frame, whole run, typed). |
| `inspector` | right dock | Property grid for the selection: node (tag, coordinates, fixity, mass, loads, displacement now, peak and when), element (type, nodes, length, section, material, transformation), multi-selection summary; fibre section drawing. |
| `console` | bottom dock | Run progress with step counts, rate and time left; log with levels, filter and search; one row per `analyze` call with result code, failures marked; run history with rerun and switch. |
| `editor` | bottom dock | Script with Tcl highlighting, line numbers, find, edit, save, run; engine errors linked to lines. |
| `plots` | bottom dock | Time histories: selected nodes' displacement components, base reactions, recorder columns; several series, zoom and pan, cursor linked to the playhead, value readout, CSV and PNG export; peak displacement up the height of a building. |
| `tables` | bottom dock | Nodes, elements, and results at the current frame or envelope; sort, filter, select rows to select in the model, CSV export. |
| `modes` | right dock | Compute modes without editing the script: periods, frequencies, animated mode shapes. |
| `debug` | hidden unless `?debug=1` | State inspector. |

The shell (`web/src/shell/`) owns the window: title and toolbar, docks, status
bar (engine, run state, renderer, selection count, cursor coordinates, units),
command palette, shortcut sheet, preferences and theme.

## Engineering results

The first version showed displacements only. An engineer reads forces. This
section is the second half of the product, drawn from the owner's list and
from `docs/research/analysis-program-results-ux.md`, which describes how ETABS,
SAP2000, Perform3D, STKO, SeismoStruct, MIDAS, RFEM, GSA and DIANA present each
item, with sources. Read the matching part of that note before building a view.

One constraint shapes all of it: the engine records only what was asked for
before the run. So the program records a default set for the whole model, and
the user sees and controls that set when they press Run.

| Capability | What the engineer does | How the leaders present it |
| --- | --- | --- |
| Capture plan | Before a run, tick what to record (displacements, reactions, element forces, section responses, fibres), for the whole model or for groups, every step or every Nth, with envelopes. See the size, the free disk space, and an analysis-time range that moves as boxes are ticked. | No reference program does this well; it is ours to get right. Presets: quick, standard, full. |
| Member force diagrams | Axial, shear, moment and torsion along members, drawn on the model with a scale, and a one-member detail view with the value at any station and the maximum marked. At the playhead or as an envelope. | ETABS "Member Force Diagram", MIDAS "Beam Detail Analysis", STKO "Beam Diagram Plot". State the sign convention and local axes. |
| Response of a picked element | Plot one result against another: moment against curvature at a section, stress against strain at a fibre picked on the section drawing, force against deformation of a spring or truss, base shear against roof displacement. The playhead rides along the loop. | Perform3D "Hysteresis Loops", SAP2000 hinge results, MIDAS fibre section window. |
| Storey results | Shear, overturning moment, drift and displacement up the height, each with minimum, maximum and the current step, beside the input motion with a time marker. | ETABS "Combined Story Response". |
| Section cuts | Cut through a group at a level or along a drawn line; read the six resultants on the cut over time; save the cut. Sum the forces of a selection without defining a cut. | ETABS "Draw Section Cuts", GSA assemblies, SeismoStruct cumulative option. |
| Envelopes with where and when | Every view and table switches between the current step and the envelope, and each extreme says the step and place it occurred, with a jump to it. Keep the current frame when paused and finish Follow live on the last step. | GSA enveloping, DIANA "Find extremes", opstool `absMax`. |
| Reactions | Arrows with values at each support, and totals, at the playhead or as an envelope. | ETABS arrows or tabulated, SeismoStruct per support or total. |
| Groups and storeys | Named groups (core walls, outriggers, a storey) from the model's sidecar file or made from a selection. They drive display, colour, isolation, cuts, table filters and the capture scope. | CSI groups, GSA assemblies, RFEM "Building Stories". |
| Shell and wall results | Stress-resultant contours with a stated averaging choice; a wall read as one member with N, V and M. | ETABS, RFEM, DIANA, STKO; GSA assemblies. |
| Element result tables | End forces and envelopes for elements, filtered by selection and group, with the step of each extreme, exported. | ETABS tables, RFEM result table manager. |
| Run monitor | Convergence per step and a live response curve while the solver runs; a failed step shown as a place on the model. | SeismoStruct processor, STKO analysis monitor. |
| Colour by | Colour the model by group, element type, section or material as well as by a result. | STKO, for scripts the program did not create. |

Not building, with the note's reasons: load combination editors (superposition
is invalid for nonlinear analysis), design code checks, report builders,
capacity-spectrum overlays, and a modal form per result type.

New feature folders, in addition to the table above:

| Feature | Where | Holds |
| --- | --- | --- |
| capture sheet | dialog opened by Run options → Configure run…, in `web/src/shell/` | The capture plan with its size, disk and time estimates. It lives in the shell because a feature must own a panel. |
| `member` | bottom dock | Member force diagrams for the selected member: detail view, stations, envelope. |
| `response` | bottom dock | One result against another for the picked element; fibre picking on the section drawing. |
| `storeys` | bottom dock | Storey profiles, section cuts and their histories. |

The existing features grow: `viewport` draws force diagrams, reaction arrows and
colour-by-group; `browser` lists groups and levels; `tables` gains element
results; `console` gains the convergence monitor; `inspector` shows a picked
element's forces; `transport` gains the step-or-envelope switch that every
results view obeys.
