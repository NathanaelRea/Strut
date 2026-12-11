# What structural analysis programs let an engineer see and do with results

Research for the GUI prototype in [`prototypes/gui/`](../../prototypes/gui/UX.md), to decide what it should show beyond displacements. Done 2026-12-10.

Every claim about a program is cited to the vendor's own manual, help site or source. Versions are listed in [Sources](#6-sources-and-what-could-not-be-verified). A dash in a table means "not found in the pages read", not "the program lacks it". Part 4 maps each capability to the OpenSees recorders and queries that Strut implements.

## 1. Short answer

The GUI today shows displacements: deformed shape, contours, node histories, summed base reactions and mode shapes. In every reference program displacements are one result family out of about ten. These are the ten the GUI lacks, ranked by how much a practising engineer would miss them.

1. **Member force diagrams.** Axial force, shear, bending moment and torsion drawn along each frame member on the model, and a detail view of one member with the value at any point and the maximum marked. ETABS draws them from a "Member Force Diagram" form and opens the detail on right-click ([ETABS][etabs-mf]); MIDAS has "Beam Diagrams" and "Beam Detail Analysis" ([MIDAS][mg-beam], [MIDAS][mg-beamdetail]); STKO has a "Beam Diagram Plot" ([STKO manual][stko-man]).
2. **One result plotted against another, for a picked element.** This gives the pushover curve (base shear against roof displacement, from a static analysis that pushes the building sideways until it yields), hysteresis loops (force against deformation under cyclic loading), moment against curvature at a section, and stress against strain in one fibre of a fibre section. SAP2000 lets any plot function be the horizontal axis ([SAP2000][sap-plotfn]); Perform3D has a "Hysteresis Loops" task where the user clicks an element and picks a component ([Perform3D][p3d], ch. 26); MIDAS has a fibre-section window with selectable cells ([MIDAS][mg-fiber]).
3. **Storey results and section cuts.** A section cut is a surface through a set of elements on which the program sums the internal forces into three forces and three moments. Cut under each floor, it gives storey shear and overturning moment up the height. ETABS plots displacement, drift, shear and overturning side by side with minimum, maximum and current-step lines ([ETABS][etabs-cstory]); GSA cuts at mid-storey height ([GSA][gsa-storey]); Perform3D calls cuts "structure sections" ([Perform3D][p3d], ch. 9).
4. **Envelopes, with where and when.** An envelope is the minimum and maximum of a result over time steps or over load cases. Every program offers "step, or envelope" on every result view and in every table ([SAP2000][sap-frames], [ETABS][etabs-table-opt]). The better ones also report which step or case produced the extreme ([GSA][gsa-env], [DIANA][di-env]).
5. **Hinge state and demand/capacity colouring.** A hinge is a point in a member where inelastic rotation is concentrated; a performance level (IO immediate occupancy, LS life safety, CP collapse prevention) is a limit on its deformation. Programs colour each hinge or element by state or by the ratio of demand to capacity. Perform3D colours by "usage ratio" ([Perform3D][p3d], ch. 24); SAP2000 reports hinge state A to E and status IO, LS, CP ([SAP2000][sap-hinge]); MIDAS colours by "Hinge Status" ([MIDAS][mg-pohinge]).
6. **Reactions at each support.** Arrows with values at every restrained node, and totals. ETABS offers "Arrows" or "Tabulated" ([ETABS][etabs-reactions]); SeismoStruct offers per-support or total in a direction ([SeismoStruct][ss-global]).
7. **Groups and storeys as objects.** Named sets of elements ("core", "outriggers", "storey 12") that drive display, section cuts, table filters and colouring. CSI groups carry a list of uses and a colour ([SAP2000][sap-groups]); GSA "assemblies" turn a group into a stick with results along it ([GSA][gsa-asm]).
8. **Element results on shells and solids.** Contours of stress resultants (force and moment per unit length in a shell) and stresses, with control over nodal averaging, and for concrete the crack state. ([ETABS][etabs-shell-form], [RFEM][rf-smooth], [DIANA][di-crack], [STKO manual][stko-man])
9. **Result tables for elements, with envelope and selection filters, and export.** ETABS has over 500 tables filtered by selection, case and group, shown as envelopes, step by step or last step, and exported to Excel ([ETABS][etabs-table-opt], [ETABS][etabs-export]).
10. **Run monitor with convergence and a live response curve.** SeismoStruct shows the log, the convergence norms and a live pushover or displacement curve, and can pause ([SeismoStruct][ss-proc]); STKO has an "Analysis Monitor with Real-Time Plot" ([STKO manual][stko-man]); ANSYS plots force convergence live ([ANSYS][ans-solinfo]).

Model checking before analysis (area 12) is not in the list because the GUI brief already includes it. The reference programs add geometric checks (duplicate nodes, overlapping or unconnected members) that the brief does not name; see [3.12](#312-model-checking-before-analysis).

One constraint shapes all ten: OpenSees records only what a recorder asked for before the analysis ran. CSI programs keep everything and let the user ask afterwards. SeismoStruct and ANSYS have the same limit as OpenSees and make the user choose outputs first ([SeismoStruct][ss-output], [ANSYS][ans-tracker]). See [Part 4](#4-what-strut-can-supply).

### Terms

| Term | Meaning |
| --- | --- |
| Load pattern | A set of loads with one time variation. In OpenSees, `pattern`. |
| Load case | One analysis: a set of loads and an analysis type. Results are stored per case. |
| Load combination | A sum or envelope of the results of several cases, with factors. |
| Stage | One part of a sequential analysis, for example gravity, then pushover. |
| Step | One converged increment of load or time inside a case. |
| Output station | A point along a member where the program reports internal forces. |
| Local axes | The member's own axes: one along its length, two across the section. Forces are reported in these. |
| Pier | A vertical strip of wall between openings, treated as one member for forces. |
| Spandrel | A horizontal strip of wall above or below an opening (a coupling beam). |
| Diaphragm | A floor treated as rigid, or nearly so, in its plane. |
| Storey drift | Horizontal displacement of one floor relative to the floor below, usually divided by storey height. |
| Base shear | The sum of horizontal support reactions. |
| Overturning moment | The moment of the lateral forces about a horizontal axis at a level. |
| Backbone | The force-deformation curve that bounds a hinge's hysteresis loops. |
| Integration point (Gauss point) | A point inside an element where stresses or section forces are evaluated. |
| Fibre | One small area of a cross-section with its own material stress and strain. |
| Demand/capacity ratio (D/C, usage ratio) | Computed response divided by the allowed value. Above 1.0 fails. |

## 2. Comparison tables

Cells name the feature as the program names it. Rows follow the thirteen capability areas.

### Building and seismic programs

| Area | ETABS / SAP2000 | Perform3D | MIDAS Gen | SeismoStruct | RFEM 6 | Oasys GSA |
| --- | --- | --- | --- | --- | --- | --- |
| 1 Cases, combinations, stages | Case drop-down on every display form; combinations Linear Add, Envelope, Absolute Add, SRSS, Range Add; multi-step cases pick a step or "Envelope" | "Analysis series" and "load case" lists on the toolbar; combinations of up to 50 cases for usage ratios | Case, combination or envelope selector plus "Step"; types Add, Envelope, ABS, SRSS; stage toolbar | Results by analysis step ("output identifier") | Load cases, solved "load combinations", superposed "result combinations", design situations | Analysis cases, inferred "combination cases", enveloping with `or`, analysis stages |
| 2 Member forces | Diagrams on model, filled or with values; right-click detail; P, V2, V3, T, M2, M3 at output stations | "Moment and Shear Diagrams" task: single element, line of elements, section group | "Beam Diagrams" (two components at once), "Exact" or "5 Points"; "Beam Detail Analysis" | "Action Effects Diagrams" in the 3D plot; end forces at A and B in tables | Navigator "Members"; "Result Diagrams" dialog; table linked to model | Diagrams on 1D elements from "Diagram settings" |
| 3 Section cuts | By group or by quadrilateral plane; "Draw Section Cuts" by dragging a line | "Structure sections" cut at element ends; "section groups" | "Local Direction Force Sum" by line or polygon; "Plate Cutting Line Diagram" | "Cumulative" sum of chosen elements' forces | "Result sections"; shear-wall "result members" | "Assemblies"; storey forces from a mid-storey cut |
| 4 Reactions | "Arrows" or "Tabulated"; base force as a plot function | Base shear from a structure section | Arrows and values; "Search Reaction"; table | Per support or total in a direction | — | Reactions as diagrams |
| 5 Hysteresis, material | "Hinge Results" (plastic rotation against moment, state A to E, IO/LS/CP); function against function | "Hysteresis Loops" task with component list along the element | "Inelastic Hinge Status"; "Analysis Result of Fiber Section" | Frame, link and truss hysteretic curves; "Stress Points"; peak strain with its location | "Local Plastic Deformation Ratios" table; "chained calculation diagram" | — |
| 6 Over time | "Plot Functions"; step arrows; animation; video export | "Time History" task: node, element, drift, structure section | "Time History Graph" and "Text"; "Stage/Step History Graph" | Every module is per step | "Calculation diagrams" against load increment | — |
| 7 Envelopes | "Envelope" as a step choice; tables as Envelopes, Step-by-Step or Last Step | Moment and shear envelopes; usage-ratio envelopes over combinations | Envelope combinations (CBmax, CBmin, CBall); "Max/Min Diagram" | Maximum, minimum, absolute maximum marked on graphs; IDA envelope | Envelope result combinations; extreme values in tables | Envelope with the permutation that produced it and coexistent values |
| 8 Groups, storeys | Groups with uses and colour; "Story Response Plots" | Element groups, frames, section groups, limit state groups | Structure groups filled by drag and drop; storey result tables | Node groups for output selection | Object selections and groups of them; "Building Stories" add-on | Lists, assemblies, storeys |
| 9 Shells, walls | F11 to V23 contours; averaging None, By Objects, By Selected Groups; pier and spandrel forces | Wall moment, shear and D/C diagrams over height | Plate forces; cutting-line diagram; "Wall Diagrams" | — | Surface results; five smoothing types; forces in shear walls and spandrels | 2D element results; averaged or unaveraged stresses for storey forces |
| 10 Tables, export | Over 500 tables; Excel and Access; reports | "Save to file" as text per plot | Result tables with a "Records Activation" filter; "Text Output" | Copy to spreadsheet; "Step Output" text; `.out` file | "Result Table Manager" with saved table sets; Excel; printout report | Output views; summary of worst values; custom output views |
| 11 Run feedback | Analysis window with monitor options; "Last Analysis Run Log" | Progress window; ECHO text file | — | Progress bar, live log, convergence norms, live curve, pause | Progress window with convergence diagram | — |
| 12 Model check | "Check Model" with tolerance | — | Duplicate elements, free edges and faces, local axis check | "Zero diagonal terms" warning at start | "Plausibility Check"; "Model Check" | — |
| 13 Other | Pushover curve with FEMA 440 overlays; response spectrum from a time history; energy plot function | Usage-ratio graph against time; energy balance by element group; target displacement | Pushover curve with performance point | Performance criteria with notification during the run | Result points; saved diagram sets | .NET, COM and Grasshopper access |

Sources per column: ETABS and SAP2000 [1][etabs-mf] [2][etabs-combo] [3][sap-frames] [4][etabs-seccut-data] [5][etabs-seccut-draw] [6][etabs-reactions] [7][etabs-plotfn] [8][sap-hinge] [9][sap-plotfn] [10][etabs-deformed] [11][sap-video] [12][etabs-table-opt] [13][sap-groups] [14][etabs-story] [15][etabs-shell-form] [16][etabs-pier-conv] [17][etabs-export] [18][etabs-runcases] [19][etabs-runlog] [20][etabs-check] [21][etabs-pushover] [22][etabs-rs]; Perform3D [guide][p3d] ch. 9, 10, 20, 23 to 31; MIDAS [1][mg-beam] [2][mg-beamdetail] [3][mg-combo] [4][mg-forcesum] [5][mg-cutline] [6][mg-react] [7][mg-hinge] [8][mg-fiber] [9][mg-thgraph] [10][mg-stage] [11][mg-group] [12][mg-wall] [13][mg-hingetab] [14][mg-pocurve] [15][mg-index]; SeismoStruct [1][ss-post] [2][ss-global] [3][ss-elem] [4][ss-stress] [5][ss-diag] [6][ss-step] [7][ss-ida] [8][ss-output] [9][ss-proc] [10][ss-perfdef]; RFEM [1][rf-co] [2][rf-rc] [3][rf-member] [4][rf-diag] [5][rf-section] [6][rf-walls] [7][rf-calcdiag] [8][rf-gos] [9][rf-stories] [10][rf-smooth] [11][rf-bystory] [12][rf-filter] [13][rf-calc] [14][rf-check] [15][rf-plaus] [16][rf-points]; GSA [1][gsa-comb] [2][gsa-env] [3][gsa-diag] [4][gsa-asm] [5][gsa-storey] [6][gsa-outsum] [7][gsa-custom] [8][gsa-stages] [9][gsa-sitemap].

### OpenSees tools and general finite element post-processors

| Area | STKO | opstool, opsvis, vfo | GiD+OpenSees, OpenSees Navigator | DIANA | Abaqus/CAE | LS-PrePost | ANSYS Mechanical |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 Cases, stages | One or several MPCO databases; "model stage" and step ids | One output database per run; vfo has "load case" subfolders | Navigator: "analysis case" selector | Analyses, steps, "result cases" | Steps and frames, activated or deactivated | States | "Solution Combination" of "base cases": Multiple or Envelope |
| 2 Member forces | "Beam Diagram Plot" of `localForce`, `section.force`, `section.deformation`; components N, My, Mz, T | opstool `plot_frame_responses`; opsvis `section_force_diagram_2d/3d` | GiD+OpenSees: "MQN for Beam-Column elements"; Navigator: "plot element forces" | Forces and moments as element output | — | — | "Beam Probe": axial, torque, shear and moment at I and J |
| 3 Section cuts | — | — | — | — | "Free body cut"; resultant on a "view cut" | "SPlane": cut, force, plot | Force reaction probe on a construction "Surface" |
| 4 Reactions | — | opsvis `plot_reactions`; opstool nodal `reaction`, `reactionIncInertia` | GiD+OpenSees: base shear in results | Reaction forces as nodal output | — | — | "Force Reaction" and "Moment Reaction" probes |
| 5 Hysteresis, material | Chart data from nodes, Gauss points or fibres; "Fiber Section Plot" | opstool fibre stresses, strains, section force against deformation; vfo `plot_fiberResponse2D` | Navigator: response histories by recorder | Crack status, crack strain and width per integration point | X–Y data from field output; through shell thickness | "History" at element or integration point; "XyPlot" cross plot | — |
| 6 Over time | Chart data over steps; animation with video recording | opstool "slides" through steps; animation functions | Navigator: "animate response" | Steps as result cases | X–Y from history or field output | "History", "ASCII", "BinOut" | "Result Tracker" during the solve |
| 7 Envelopes | — | opstool `step="absMax"`, the step where the response peaks | — | "Derived Results - Envelope" with "Find extremes" | — | Range "Static" over all states | "Envelope" solution combination |
| 8 Groups | Custom colour by property or element type | Element tag lists | — | Sets as a "model filter" | Display groups | Parts; active parts only | Named selections |
| 9 Shells, solids | "Surface", "Volume" and "Gauss Point" plots; shell fibre plot; invariants computed | opstool shell section forces and layer stresses; Gauss-to-node "copy", "average", "extrapolate" | GiD+OpenSees: results on individual `LayeredShell` layers; cracking output | Crack status and width; damage parameters | Through-thickness X–Y | Fringe component; shell surface position | — |
| 10 Tables, export | Chart export to PDF, SVG or image; HDF5 database | xarray datasets saved as files | Navigator: output menu | Tabulated output | — | Write section-cut data to file | — |
| 11 Run feedback | "Analysis Monitor with Real-Time Plot" | opstool "Smart Analysis" | GiD+OpenSees: bar shows model state | Convergence norm ratios as output; logging of dissipated energy | — | — | "Solution Information": solver output, force convergence, residuals; restart points |
| 12 Model check | — | opstool `find_void_nodes` | — | — | — | — | — |
| 13 Other | Python scripting; plots saved in the post-processor file | Plotly and PyVista backends | Navigator: response spectra, design toolboxes | "Derived Results - Expression" | "Operate on X–Y data" | External CSV curves for comparison | Post-processing while the solve runs |

Sources per column: STKO [features][stko-feat] [manual][stko-man] [MPCO][mpco]; opstool [1][opstool] [2][opstool-frame] [3][opstool-fiber] [4][opstool-shell] [5][opstool-node] [6][opstool-plotframe]; opsvis [1][opsvis] [2][opsvis-sfd] [3][opsvis-react]; vfo [1][vfo] [2][vfo-odb] [3][vfo-fiber]; GiD+OpenSees [README][gidos]; Navigator [slides][osn-slides]; DIANA [1][di-env] [2][di-expr] [3][di-crack] [4][di-tscrack] [5][di-strain] [6][di-log] [7][di-conv]; Abaqus [1][abq-fbd] [2][abq-cut] [3][abq-xy]; LS-PrePost [1][lspp-post] [2][lspp-splane] [3][lspp-ascii]; ANSYS [1][ans-react] [2][ans-beam] [3][ans-solinfo] [4][ans-tracker] [5][ans-postsolve] [6][ans-restart] [7][ans-comb].

## 3. Capability areas in detail

### 3.1 Load cases, combinations and stages

**What the programs do.** Results are stored per load case, and one control chooses which case every view shows.

- In ETABS each display form starts with a "Load Case, Load Combination, Modal Case" drop-down. For a time-history case the form adds a time box, and for a nonlinear static case a step box ([ETABS][etabs-mf]). If the typed time is not an output time, the nearest step is shown ([ETABS][etabs-reactions]). Arrow buttons on the status bar step through cases or time steps ([ETABS][etabs-deformed]).
- SAP2000 offers, for multi-step cases, "the step number, time step, or frequency step", or "Envelope" for maximum and minimum over all steps ([SAP2000][sap-frames]).
- ETABS combinations have five types. "Linear Add" sums. "Envelope" takes the maximum of the maxima and the minimum of the minima. "Absolute Add" and "SRSS" produce a positive value and its negative. "Range Add" sums positive maxima and negative minima separately ([ETABS][etabs-combo]). Every combination therefore has a maximum and a minimum, and displays show whichever is larger in magnitude ([ETABS][etabs-reactions]).
- MIDAS has the same selector with a "Step" field and a stage toolbar for construction stages ([MIDAS][mg-beam]). Its combination types are Add, Envelope, ABS and SRSS. An envelope yields three results: CBmax, CBmin and CBall (maximum of absolute values) ([MIDAS][mg-combo]).
- RFEM separates "load combinations", which combine loads and are solved, from "result combinations", which superpose results. Its manual says result combinations "are not suitable for nonlinear calculations" because nonlinear effects differ between cases ([RFEM][rf-co], [RFEM][rf-rc]). GSA says the same: combinations "are only valid for linear solutions" ([GSA][gsa-comb]).
- ETABS shows a "Load Case Tree" of the defined cases, and a list of cases with status (run or not run), a per-case run toggle and "Delete Results for Case" ([ETABS][etabs-runcases]).
- Perform3D groups analyses into an "analysis series". Each analysis names its "preceding analysis", usually gravity ([Perform3D][p3d], ch. 20).
- STKO opens one or several MPCO result databases in a tree and stamps the model stage, step and time on animations ([STKO features][stko-feat], [STKO manual][stko-man]). vfo stores each run in a named "load case" subfolder of an output database ([vfo][vfo-odb]).

**Common to all.** One global case selector; a step or time selector that appears only for multi-step cases; "envelope" offered beside the steps.

**Distinctive.** RFEM's split between combining loads and combining results. ETABS's load case tree. Perform3D's combination methods for suites of earthquakes: within a group Maximum, SRSS or Sum, and across groups "Max-Max", "Mean-Max", "Max-Mean" or "Max-(Mean+NSigma)" ([Perform3D][p3d], ch. 31).

**For the GUI.** OpenSees has no cases or combinations. A script has load patterns and a sequence of `analyze` calls, which the timeline already shows as segments. Treat each segment as a stage and each run as a case. The useful combination for nonlinear work is the envelope across runs (seven ground motions), which is what Perform3D built.

### 3.2 Member forces

**What the programs do.**

- **On the model.** ETABS: Display menu, "Force/Stress Diagrams", "Frame/Pier/Spandrel/Link Forces". The user picks one component at a time. Scaling is "Auto" or "User Defined". "Fill Diagram" and "Show Values at Controlling Stations on Diagram" exclude each other; with neither, the outline is drawn. "Include" boxes choose frames, piers, spandrels and links ([ETABS][etabs-mf]). The form links to a "Moment Diagrams on Tension Side" setting ([ETABS][etabs-mf]).
- **Stations.** Forces are exact at output stations and joined by straight lines ([ETABS][etabs-mf]). MIDAS offers "Exact" (a detail analysis along the length, linear static only) or "5 Points" (ends and quarter points) ([MIDAS][mg-beam]). opsvis evaluates 17 points per member by default ([opsvis][opsvis-sfd]).
- **Detail view.** In ETABS, right-clicking a member opens a window that shows the value at the mouse position ([ETABS][etabs-mf]). SAP2000's "Diagrams for Frame Object" window has drop-downs for case, step or envelope type, result type and component ([SAP2000][sap-frames]). ETABS's "Design Diagrams" form, reached from interactive beam design, stacks applied loads, shear, moment and deflection for one beam, with "Show Max" and "Scroll for Values" ([ETABS][etabs-design-diag]). MIDAS "Beam Detail Analysis" shows deflected shape, shear and moment in both axes with the maximum and its position ([MIDAS][mg-beamdetail]). MIDAS "Element Detail Results" has tabs "Information", "Force" and "Stress", with forces in local axes, global axes or per unit width ([MIDAS][mg-elemdetail]). Perform3D draws the member horizontal, shows the sign convention in the form and toggles between the 1-2 and 1-3 planes ([Perform3D][p3d], ch. 27).
- **Components and names.** CSI: P, V2, V3, T, M2, M3 in local axes 1, 2, 3 ([ETABS][etabs-frame-conv]). MIDAS: Fx, Fy, Fz, Mx, My, Mz, plus "Fyz" and "Myz" to draw two at once ([MIDAS][mg-beam]). STKO renamed its components from S1, S2, S3 to N, My, Mz, T "to make them more easily identifiable" ([STKO manual][stko-man]). opsvis uses N, V, M ([opsvis][opsvis-sfd]).
- **Sign convention.** CSI defines positive and negative faces of a cut. A positive force on the positive 1 face points along the positive local axis. Positive M3 compresses the positive 2 face ([ETABS][etabs-frame-conv]). STKO notes that element end forces have opposite signs at the two ends and flips them internally so the diagram reads correctly, while section forces at Gauss points "always have the correct sign" ([STKO manual][stko-man]).
- **Values.** opstool's `show_values` takes "MaxMin" (model extremes), "eleMaxMin" (per element), "eleMax", "eleMin" or "all" ([opstool][opstool-plotframe]). opsvis's `end_max_values` shows values at the ends and the extreme between them ([opsvis][opsvis-sfd]). RFEM's diagram window toggles "extreme values only" or "end values only" ([RFEM][rf-diag]). SkyCiv lets the user drag value labels and highlights evaluation points on hover ([SkyCiv][sky-diag]).
- **Table link.** In RFEM, clicking a member jumps the table to its rows, and clicking a row selects the member and puts an arrow at location x ([RFEM][rf-member]).
- **Walls as members.** ETABS reports pier and spandrel forces with the same six components, only at the ends of the pier or spandrel ([ETABS][etabs-pier-conv], [ETABS][etabs-spandrel-conv]). MIDAS has "Wall Diagrams" ([MIDAS][mg-wall]).

**Common to all.** Diagrams on the model, one component at a time, auto scale with override, fill or values, and a detail window for one member.

**Distinctive.** MIDAS draws two components at once. STKO builds the diagram from section forces at integration points, which suits force-based elements. Perform3D plots a line of elements or a whole wall as one diagram.

**For the GUI.** Panel "Member forces" in the inspector for the selected element: a stacked chart of N, V, M and T along the length, cursor readout, maximum and minimum marked, and local axes drawn on the model. Viewport mode "Diagram" beside "Contour" with a component selector and scale. State the sign convention in the panel, as Perform3D does.

### 3.3 Section cuts

**What the programs do.**

- **CSI, by group.** A section cut is defined by a named group of objects. The result is the six components F1, F2, F3, M1, M2, M3 at one point, as forces acting on the objects in the group ([ETABS][etabs-seccut-out]). The reporting point defaults to the average of the group's point coordinates, or the user types X, Y, Z ([ETABS][etabs-seccut-data]). Axes default to global and can be rotated. A "Design" result type orients axes for a "Wall", "Spandrel" or "Slab" ([ETABS][etabs-seccut-data]).
- **CSI, by plane.** One or more quadrilaterals given by four corners, with a "Check for Legal Quadrilateral" button. Results cover elements fully cut by the quadrilateral that are also in the chosen group ([ETABS][etabs-seccut-data]).
- **CSI, drawn.** With results displayed, the user drags a line across the model. A form shows start and end points, which can be edited, "Objects to Include" check boxes (columns, floors, beams, walls, braces, links), the resultant location and angle, and the integrated forces on the left and right sides. "Save Right Side Cut" and "Save Left Side Cut" keep it as a named cut ([ETABS][etabs-seccut-draw]).
- **Over time.** A saved section cut is a plot function type, with component F1 to M3 ([SAP2000][sap-seccut-plotfn]).
- **Perform3D.** A "structure section" is a list of elements each cut at one end. Section forces are the resultants of the element end forces. "Section groups" stack sections over a wall's height to plot moment, shear and shear D/C diagrams, as envelopes or animated histories ([Perform3D][p3d], ch. 9).
- **MIDAS.** "Local Direction Force Sum" sums nodal forces on a plane picked by "Line Select" or "Polygon Select" and gives the resultant and its acting point at the plane's centre ([MIDAS][mg-forcesum]). "Plate Cutting Line Diagram" graphs plate forces along a user line ([MIDAS][mg-cutline]).
- **GSA.** An "assembly" is a list of elements with a centreline. At each result position a cutting plane normal to the centreline finds the elements it cuts and sums them into six forces about the centreline. Positions can be evenly spaced, at a spacing, "By storey" or explicit ([GSA][gsa-asm-ref]). Storey forces come from a cut at mid-storey height, optionally restricted to listed elements such as a single core ([GSA][gsa-storey]).
- **RFEM.** The Building Model add-on creates a "result member" for each shear wall that integrates the surface forces into member forces, one segment per storey ([RFEM][rf-walls]).
- **General FEA.** Abaqus draws the resultant on a free body cut as a force vector (single arrowhead, red by default) and a moment vector (double arrowhead, blue) about a chosen "summation point". It can show a series of resultants at regular intervals through the model ([Abaqus][abq-fbd], [Abaqus][abq-cut]). LS-PrePost: define a plane, "Cut", "Force", choose a component, "Plot" ([LS-PrePost][lspp-splane]). ANSYS scopes a force reaction probe to a construction surface ([ANSYS][ans-react]).
- **SeismoStruct** has no cut. It offers a "cumulative" option that sums the forces of chosen elements, for example the shear of all columns at a level ([SeismoStruct][ss-elem]).

**Common to all.** Six resultants at a stated point in stated axes, the choice of which side of the cut, and the cut usable as a time-history quantity.

**Distinctive.** ETABS's drag-a-line cut with immediate numbers. GSA's assembly, which makes a core read like a beam. Abaqus's resultant vectors drawn at intervals.

**For the GUI.** A cut is a named object: a set of elements, the side, a reporting point and axes. Offer two ways to make one: from a group (CSI), or a horizontal plane at a height (GSA storey cut). Show the six numbers, draw the resultant vector at its point of application, and make every cut available to the plots panel.

### 3.4 Base and support reactions

**What the programs do.**

- ETABS "Support/Spring Reactions": "Plot Type" is "Arrows" or "Tabulated", with check boxes for components. Arrows show the force from the support onto the structure ([ETABS][etabs-reactions]). MIDAS shows FX, FY, FZ, MX, MY, MZ, or all three at once as "FXYZ", in global or node-local axes, and has "Search Reaction" ([MIDAS][mg-react]).
- SeismoStruct gives forces and moments at every restrained node, or the total in a direction, used for base shear. It notes that the total moment is the sum of support moments and does not include overturning ([SeismoStruct][ss-global]).
- ETABS plot functions include joint reaction and "base force" ([ETABS][etabs-plotfn]).
- For response spectrum cases ETABS warns that reactions are maxima per component and do not occur together ([ETABS][etabs-reactions]).
- SkyCiv lets reaction labels be dragged clear of each other ([SkyCiv][sky-react]).
- GiD+OpenSees takes base shear at z = 0 in 3D or y = 0 in 2D ([GiD+OpenSees][gidos]).

**Common to all.** Arrows with values at supports, a table, and a total.

**Distinctive.** None of the pages read shows the point of application of the total reaction as a feature. Programs that compute it do so through a section cut at the base, where the resultant location is explicit ([ETABS][etabs-seccut-draw], [MIDAS][mg-forcesum]).

**For the GUI.** Reaction arrows per support in the viewport, a reactions table for the current step and the envelope, and a totals row with the resultant's location computed from the support forces and moments.

### 3.5 Hysteresis and material response

**What the programs do.**

- **Picking.** Perform3D: choose the element group, click the element (it turns red), then choose the component from a list in order along the element ([Perform3D][p3d], ch. 26). SAP2000: "Select Hinge" drop-down, filtered to the selected frame; the form shows the frame object, the hinge's relative distance along it and its behaviour ([SAP2000][sap-hinge]). MIDAS: type the element number, then pick "Section" or "Fiber" and one of five positions along the member including both ends ([MIDAS][mg-fiber]). STKO: a "Chart Data Extraction Wizard" asks for the result type (on nodes, on element Gauss points, on fibres), the result, and the locations picked on the model ([STKO manual][stko-man]). SeismoStruct: "Stress Points" (material, section coordinates, integration section) are defined before the run ([SeismoStruct][ss-stress]).
- **What is plotted.** SAP2000 and ETABS: plastic rotation against moment, plastic deformation against shear or axial force ([ETABS][etabs-hinge]). MIDAS: quick buttons for six axis pairs, among them "Ry-My" (curvature against moment), "My-Mz" and "Dx-Fx"; for a fibre, time, strain "SN" and stress "SS" ([MIDAS][mg-fiber]). SeismoStruct: frame chord rotation against moment, link deformation against force, fibre stress against strain ([SeismoStruct][ss-elem], [SeismoStruct][ss-stress]).
- **State.** SAP2000 draws the hinge response with its backbone. Scroll buttons choose the step, and a slide bar moves a pointer along the plot. Two boxes give, at the pointer, "Hinge State" (position relative to backbone points A, B, C, D, E) and "Hinge Status" (relative to acceptance criteria IO, LS, CP). "Display Tables" exports the hinge data to Excel or Access ([SAP2000][sap-hinge]). MIDAS shows status by element colour for distributed hinges and by a circle for lumped hinges, with FEMA levels Linear, IO, LS, CP, Collapse ([MIDAS][mg-hinge], [MIDAS][mg-pohinge]). RFEM tabulates "Local Plastic Deformation Ratios" with acceptance criteria ([RFEM][rf-member]).
- **Fibre sections.** STKO colours the fibres of beam and shell sections and filters by material (steel, cover, core) ([STKO manual][stko-man]). MIDAS draws the section with numbered cells the user can select ([MIDAS][mg-fiber]). SeismoStruct reports the peak strain and stress in an element with the section coordinates where they occurred ([SeismoStruct][ss-stress]). vfo plots stress or strain across a 2D fibre section at a time step ([vfo][vfo-fiber]). opstool warns against saving every element's fibre response in a large model ([opstool][opstool-fiber]).
- **Orientation.** Perform3D shows a "thumbnail" of the structure's response (reference drift against time) beside every element plot ([Perform3D][p3d], ch. 26).

**Common to all.** Pick an element, then a location along it, then a quantity pair. The backbone or limits are drawn with the loop.

**Distinctive.** SAP2000's pointer with state read-outs. Perform3D's thumbnail. SeismoStruct's peak-strain locator.

**For the GUI.** Inspector tab "Response" for a selected element. A location strip shows integration points along the member. Choosing one offers pairs (moment against curvature, axial force against axial strain) and a section drawing with fibres coloured by strain. Clicking a fibre plots its stress against strain. The playhead marks the current point on every loop.

### 3.6 Results over time

**What the programs do.**

- **Plot functions.** ETABS's "Time History Plot" lists function types: joint displacement, velocity, acceleration and reaction; forces for beams, columns, braces, piers, spandrels, links and stories; base force; energy; input load ([ETABS][etabs-plotfn]). SAP2000 moves functions into a "Vertical Functions" list, picks a "Horizontal Plot Function" (time by default), and sets a time range and line style. A legend shows the maximum and minimum of each trace ([SAP2000][sap-plotfn]). A frame force function names the element, the component and "Output Station Nearest" a distance ([SAP2000][sap-frame-plotfn]). MIDAS has the same structure: a function list, vertical axis, and horizontal axis "Time" or "Function" ([MIDAS][mg-thgraph]).
- **Stepping.** ETABS steps with status-bar arrows and animates ([ETABS][etabs-deformed]). SAP2000 exports a multi-step animation as video ([SAP2000][sap-video]). STKO records video with an optional overlay of stage, step and time ([STKO manual][stko-man]). opstool has "slides", a slider through steps ([opstool][opstool-plotframe]).
- **Resolution.** LS-PrePost notes that histories taken from the animation states are only as fine as the saved states, and that finer histories need separate history files ([LS-PrePost][lspp-post]).
- **Cross plots.** LS-PrePost "XyPlot" cross-plots two curves and interpolates when their points differ; it also loads external CSV curves ([LS-PrePost][lspp-post]). Abaqus derives curves with "Operate on X–Y data" ([Abaqus][abq-xy]).
- **Storey profiles in time.** ETABS "Combined Story Response" shows four profiles with a "Load Step" spinner, an "Animate" box with a speed slider, and the input acceleration with a red dot at the current step ([ETABS][etabs-cstory]).
- **Saving.** Perform3D saves any plotted history to a text file and saves histories for multiple nodes or elements at once ([Perform3D][p3d], ch. 25).

**Common to all.** Named, reusable plot definitions; several traces on one chart; any trace usable as the horizontal axis; maximum and minimum in the legend.

**For the GUI.** The plots dock already has series and a linked cursor. It needs more quantity types (element force at a station, section cut component, reaction, storey quantity) and a horizontal-axis choice.

### 3.7 Minimum, maximum and envelopes

**What the programs do.**

- **Over steps.** "Envelope" is a choice beside the step number ([SAP2000][sap-frames]). ETABS tables have "Multi-Step Output" options: "Envelopes", "Step-by-Step" or "Last Step" ([ETABS][etabs-table-opt]). MIDAS activates "Max/Min Diagram" when an envelope is selected ([MIDAS][mg-beam]). Perform3D plots moment and shear envelopes per element ([Perform3D][p3d], ch. 27).
- **Where and when.** GSA reports each envelope maximum and minimum "coupled with the permutation number" that produced it. Output is either all components enveloped separately, or one "subject component" with coexistent values of the others ([GSA][gsa-env]). DIANA's "Find extremes" reports the extreme value, the node or element, and the analysis and step, without computing the field; "Show case" then opens that step ([DIANA][di-env]). opstool's default step for a force diagram is "absMax", the step at which the response peaks ([opstool][opstool-plotframe]).
- **Extreme types.** DIANA: "Min", "Max", "Min and max", "Abs max" (largest magnitude with its own sign) ([DIANA][di-env]). MIDAS hinge results: "Positive", "Negative", "Abs Max" ([MIDAS][mg-hinge]).
- **Over a group.** DIANA's "Model filter" limits the search to ticked sets ([DIANA][di-env]). ETABS tables filter by group ([ETABS][etabs-table-opt]). GSA summarises every table with the maximum and minimum in bold and can list several worst values ([GSA][gsa-outsum]). RFEM marks the extreme of each internal force per member and the overall extremes ([RFEM][rf-filter]).
- **Over cases.** Envelope combinations ([ETABS][etabs-combo], [MIDAS][mg-combo]). ANSYS "Solution Combination" has an "Envelope" type ([ANSYS][ans-comb]). Perform3D envelopes usage ratios over earthquakes ([Perform3D][p3d], ch. 31).
- **Contour range over time.** LS-PrePost range modes are "Dynamic" (per state), "Static" (over all states) and "User" ([LS-PrePost][lspp-post]). The GUI's legend range already has these three.
- **Coexistence warning.** ETABS notes that enveloped components may not occur at the same time ([ETABS][etabs-reactions]).

**Common to all.** Envelope as a pseudo-step; maximum and minimum both kept; tables with an extremes summary.

**Distinctive.** GSA's coexistent values. DIANA's find-then-jump.

**For the GUI.** Every envelope value carries its step. Clicking a maximum moves the playhead there. Tables get a pinned extremes row. For element forces, offer "coexistent" columns: the other components at the step where the chosen one peaks.

### 3.8 Groups and storeys

**What the programs do.**

- **Groups.** SAP2000: a group is a named collection; an object can be in many; all are in the built-in group "ALL". Each group has "Group Uses" check boxes (selection, section cut definition, design groups and others) and a display colour. Objects join by select, then "Assign to Groups" ([SAP2000][sap-groups]). MIDAS "structure groups" are filled by drag and drop onto the tree; its manual gives "core walls from 24th to 27th fl." as an example ([MIDAS][mg-group]). RFEM has "object selections" and "groups of object selections" used in visibilities ([RFEM][rf-gos]). Perform3D assigns every element to an element group and uses groups in limit states and energy plots ([Perform3D][p3d], ch. 10, 23).
- **Uses.** Section cuts ([ETABS][etabs-seccut-data]). Table filtering ([ETABS][etabs-table-opt]). Stress averaging "By Selected Groups" ([ETABS][etabs-shell-form]). Envelope search filter ([DIANA][di-env]). Output selection to limit file size ([SeismoStruct][ss-output]). Colouring: STKO's "custom color scheme" colours by property assignment or element type, which its manual notes is useful when a model was only loaded for post-processing ([STKO manual][stko-man]).
- **Storeys.** RFEM's Building Model has a storey list with a "Story Generator" that creates storeys from the geometry, each with top and bottom elevation ([RFEM][rf-stories]). GSA can restrict assembly result positions "By storey" ([GSA][gsa-asm-ref]).
- **Storey results.** ETABS "Combined Story Response": displacement or absolute acceleration, drift, shear and overturning, each with a minimum line, a maximum line and a current-step line, storeys on the vertical axis ([ETABS][etabs-cstory]). MIDAS storey tables include drift, displacement, shear, eccentricity, stiffness ratio, overturning moment and irregularity checks ([MIDAS][mg-index]). MIDAS offers six drift definitions, among them maximum drift, drift at the centre of mass and average drift of vertical elements, and prints values over the limit in red ([MIDAS][mg-drift]). GSA and RFEM compute storey drift from the average displacement of the storey's nodes ([GSA][gsa-storey], [RFEM][rf-bystory]). RFEM tabulates "Story Actions", "Interstory Drifts", "Centers of Mass and Rigidity", "Forces in Shear Walls" and "Forces in Spandrels" ([RFEM][rf-bystory]). MIDAS graphs storey shear or overturning moment per time step ([MIDAS][mg-storystep]).

**Common to all.** Named groups made from a selection; groups used as filters everywhere; storeys with a drift, shear and overturning profile.

**Distinctive.** CSI's "uses" flags, which keep the group list short in each context. RFEM's storey generator. MIDAS's choice of drift definition.

**For the GUI.** A "Groups" section in the browser. Create from the selection, from a tree node (element type, section, material), from a script `region`, or by elevation band. Each group has a colour and can be shown, hidden, isolated, cut, tabulated and enveloped. A storey is a group plus an elevation, generated from node levels and rigid diaphragms. State which drift definition is used.

### 3.9 Shell and wall results

**What the programs do.**

- **Components.** ETABS shell forces per unit length: F11, F22, F12, M11, M22, M12, V13, V23, with principal Fmax, Fmin and Vmax, reported at element corner nodes and interpolated linearly for plotting ([ETABS][etabs-shell-conv]). opstool names shell section forces FXX, FYY, FXY, MXX, MYY, MXY, VXZ, VYZ at Gauss points, and stresses per Gauss point and fibre point ([opstool][opstool-shell]).
- **Averaging.** ETABS: "None", "By Objects", "By Selected Groups". A point's value is the average over connected elements that are visible in the active window ([ETABS][etabs-shell-form]). SAP2000: "None", "at All Joints", "over Objects & Groups". Its help advises checking the mesh with "None" first, and using the group option where planes meet at an angle ([SAP2000][sap-shells]). RFEM has five smoothing types from "Constant on Mesh Elements" to "Continuous Within All Surfaces" ([RFEM][rf-smooth]). opstool projects Gauss values to nodes by "copy", "average" or "extrapolate" ([opstool][opstool-shell]).
- **Contour range.** ETABS minimum and maximum of zero means automatic; intermediate values are equally spaced ([ETABS][etabs-shell-form]). MIDAS offers 6, 12, 18 or 24 colours and custom ranges ([MIDAS][mg-beam]).
- **Through thickness.** Abaqus reads X–Y data "through the thickness of a shell" ([Abaqus][abq-xy]). LS-PrePost has a shell "Surface" position selector ([LS-PrePost][lspp-post]). GiD+OpenSees post-processes individual `LayeredShell` layers and cracking output ([GiD+OpenSees][gidos]). STKO has a shell fibre colour map ([STKO manual][stko-man]).
- **Integration-point display.** STKO's "Gauss Point Plot" draws each point as a particle with a shrink factor to stop overlap ([STKO manual][stko-man]). STKO computes Tresca, von Mises and other invariants itself because OpenSees elements do not output them ([STKO manual][stko-man]).
- **Wall members.** Pier and spandrel forces in ETABS ([ETABS][etabs-pier-conv]); shear wall result members in RFEM ([RFEM][rf-walls]); wall D/C over height in Perform3D ([Perform3D][p3d], ch. 9).
- **Cracks.** DIANA reports crack status per integration point: no crack, open, closed, active, inactive, partial, and whether a crack arises, closes or re-opens in the current step ([DIANA][di-crack]). Crack width is the summed crack strain times the crack bandwidth, plotted at integration points ([DIANA][di-strain]).
- **Cuts through shells.** MIDAS "Plate Cutting Line Diagram" ([MIDAS][mg-cutline]). SkyCiv "Cut" along a line or "Strip" integrated over a width ([SkyCiv][sky-cuts]). RFEM result sections ([RFEM][rf-section]).

**Common to all.** Force resultants and stresses as contours with an explicit averaging choice.

**Distinctive.** ETABS averages only over visible elements, so hiding a wall changes the contour at the junction on purpose. DIANA's crack status vocabulary.

**For the GUI.** Contour component list per element family. An averaging switch with "None" as an option and the method stated in the legend. A layer selector for layered shells. Integration-point glyphs as an alternative to smoothed contours. Wall forces come from section cuts (3.3), not from a separate feature.

### 3.10 Result tables and export

**What the programs do.**

- ETABS has over 500 tables of model, analysis and design data, chosen in a "Choose Tables" form. "Table Options" include "Show Selection Only", lists of load patterns, cases, combinations and groups to include, the multi-step choice, a mode range and "Show Numbers Unformatted" ([ETABS][etabs-table-opt], [ETABS][etabs-tables]). Export goes to Excel or Access, and a column can be exported to Excel by right-click ([ETABS][etabs-export], [ETABS][etabs-choose-tables]). Tables print through reports ([ETABS][etabs-tables]).
- MIDAS result tables open with a "Records Activation Dialog" that selects nodes or elements, load cases and modes first ([MIDAS][mg-hingetab]). There are dedicated tables for inelastic hinges, including "Event Time" ([MIDAS][mg-index]).
- RFEM's "Result Table Manager" saves named "table sets" of chosen tables, rows and columns, which also drive the printed report ([RFEM][rf-filter], [RFEM][rf-results]).
- GSA output views report by case, by property or by group, with a summary of worst values, and "custom output views" where the user picks columns ([GSA][gsa-outsum], [GSA][gsa-custom]).
- SeismoStruct "Step Output" dumps every result at a step as text, exports a range of steps, and can write a `.out` file of the whole analysis for users with their own post-processing ([SeismoStruct][ss-step]).
- STKO exports charts as PDF, SVG or image; its results are an HDF5 file other tools can read ([STKO manual][stko-man], [OpenSees][mpco]). opstool returns xarray datasets with named dimensions (time, eleTags, secPoints, secDofs) ([opstool][opstool-frame]).
- Perform3D saves each plot's data, and usage ratios, to text files ([Perform3D][p3d], ch. 24, 25).

**Common to all.** Tables per object type; filter by selection, case and group; step, envelope or last step; copy or export to a spreadsheet.

**For the GUI.** Add element tables (end forces, section forces, hinge or section deformation) and a reactions table to the existing node tables, with the same three step modes. Keep "selection only" as the default filter, as it is the first option in ETABS.

### 3.11 Nonlinear run feedback

**What the programs do.**

- SeismoStruct shows a progress bar, the analysis log in real time (loading control and convergence per load increment), the convergence norms at the end of each increment, and a live plot of the capacity curve or a displacement history at a node chosen beforehand. The run can be paused to inspect results and continued. The log is saved with date and time. Live plotting and the log can be switched off for speed ([SeismoStruct][ss-proc]).
- When a run diverges, SeismoStruct marks the elements or locations responsible in the 3D view and shows the norm values and limits ([SeismoStruct][ss-conv]).
- STKO's "Analysis Monitor with Real-Time Plot" plots user-chosen variables during the run, can superimpose plots and has a "Data" tab ([STKO manual][stko-man]).
- ANSYS "Solution Information" shows in real time either the solver's text output, which auto-scrolls until the user scrolls away, or convergence plots (force, displacement, moment). It can return Newton-Raphson residual forces to show where equilibrium fails, and "Identify Element Violations" creates named selections of offending elements ([ANSYS][ans-solinfo]). "Result Trackers" graph a displacement during the solve but must be defined before it ([ANSYS][ans-tracker]). Results can be viewed while a background solve runs ([ANSYS][ans-postsolve]). Restart points allow stopping, fixing settings and continuing ([ANSYS][ans-restart]).
- RFEM displays a diagram of the maximum displacement during the calculation, and user-defined "calculation diagrams" afterwards ([RFEM][rf-calcdiag]).
- ETABS's analysis window can be set to "Always Show", "Never Show" or "Show After n seconds"; a "Show Details" button sits in the status bar. Afterwards "Last Analysis Run Log" lists times, solver, counts, number of equations and warnings ([ETABS][etabs-runcases], [ETABS][etabs-runlog]).
- DIANA can output convergence norm ratios as results and logs dissipated energy per element group ([DIANA][di-conv], [DIANA][di-log]).

**Common to all.** A text log and a progress indicator.

**Distinctive.** SeismoStruct's pause-inspect-continue and on-model divergence markers. ANSYS's residual plots.

**For the GUI.** The console already shows progress per `analyze` call. Add a convergence strip (iterations and norm per step), a pinned live curve chosen before the run (base shear against roof displacement by default for static runs), and on failure a jump to the last converged step with the worst unbalanced nodes highlighted.

### 3.12 Model checking before analysis

**What the programs do.**

- ETABS "Check Model": a "Length Tolerance for Checks"; joint checks (joints near joints, frames or shells within tolerance); frame overlaps and intersections; shell overlaps; meshing; loading per storey. The result is a message listing locations ([ETABS][etabs-check]).
- RFEM "Plausibility Check" covers input errors ([RFEM][rf-plaus]). "Model Check" finds identical nodes with a tolerance, crossing or unconnected members and overlapping members. Selecting a finding marks it in the window with an arrow, and each has a fix action ([RFEM][rf-check]).
- MIDAS: "Check/Remove Duplicate Elements", "Display Free Edge", "Display Free Face", "Check Element Local Axis" ([MIDAS][mg-index]).
- SkyCiv "Repair Model" grades each issue "Critical", "Warning" or "Suggestion", previews it on the model and lets the user choose which fixes to apply ([SkyCiv][sky-repair]).
- SeismoStruct warns at the start of a run of "Zero diagonal terms", meaning an unrestrained degree of freedom ([SeismoStruct][ss-proc]).

**Common to all.** Geometric duplicates and disconnections, each finding linked to a location.

**For the GUI.** The planned checks (free nodes, missing supports, zero mass) are mechanical checks the geometric tools do not make. Add the geometric ones: coincident nodes, zero-length or duplicate elements, elements connected to nothing else. Grade them as SkyCiv does. Checks report only; the script is the model, so there is no fix action.

### 3.13 Other ways of reading results

- **Demand/capacity over time.** Perform3D's "usage ratio graph" plots the maximum usage ratio of a group of limit states against time or drift, with one line per limit state available on click. Above 1.0 fails ([Perform3D][p3d], ch. 30). Its deflected shape colours elements by usage ratio, using one of five colour groups with preset ranges that the user can change, or colours "Components": moment hinges as circles, shear and axial hinges as rectangles, fibre segments as thick lines ([Perform3D][p3d], ch. 24).
- **User-defined criteria.** SeismoStruct "performance criteria" are thresholds on material strain, curvature, chord rotation or shear, monitored during the run, each with a colour and a "damage visual effect". Its help suggests strain values for cracking, cover spalling, core crushing, steel yield and fracture. Results show per step for all elements or only those that reached the criterion, and as a history per element ([SeismoStruct][ss-perfdef], [SeismoStruct][ss-perf], [SeismoStruct][ss-deformed]).
- **Pushover assessment.** ETABS plots base shear against monitored displacement and can overlay demand in FEMA 440 forms or spectral coordinates ([ETABS][etabs-pushover]). MIDAS finds the "performance point" where capacity and demand spectra cross ([MIDAS][mg-pocurve]). Perform3D has a target displacement plot ([Perform3D][p3d], ch. 28, 29).
- **Energy.** Perform3D plots the energy balance for the whole structure and the share of inelastic energy in each element group, with an energy error ([Perform3D][p3d], ch. 23). ETABS has energy as a plot function ([ETABS][etabs-plotfn]). SeismoStruct outputs total inertia and damping forces ([SeismoStruct][ss-global]).
- **Response spectra from a time history.** ETABS plots a response spectrum from a time-history case for a list of damping ratios ([ETABS][etabs-rs]). OpenSees Navigator lists the same ([Navigator][osn-slides]).
- **Relative display.** SeismoStruct "Fix selected node" shows the deformed shape relative to a node, so ground motion does not hide the deformation ([SeismoStruct][ss-deformed]).
- **Derived results.** DIANA evaluates a user expression over stored results and adds it to the results browser, for example a utilisation ratio ([DIANA][di-expr]).
- **Comparison.** Perform3D overlays one section's results for several load cases to compare pushover curves, and says that comparing across analysis series needs exported text files ([Perform3D][p3d], ch. 25). LS-PrePost loads external curves beside its own ([LS-PrePost][lspp-post]). No program read has a side-by-side comparison of two models.
- **Saved views.** STKO keeps plot groups and charts in the post-processor file and can link a chart to the database so it refreshes on reload ([STKO manual][stko-man], [STKO features][stko-feat]). RFEM saves "result diagram sets" ([RFEM][rf-diag]). SAP2000 saves plot settings as a "Named Set" ([SAP2000][sap-plotfn]).
- **Scripting.** STKO has a Python interface to plots and charts ([STKO Python][stko-py]). GSA's documentation has .NET, COM and Grasshopper sections ([GSA][gsa-sitemap]).
- **One-click summary.** SkyCiv loops over all results and combinations and reports pass or fail ratios with the governing combination and member, highlights failing members in red and can isolate them ([SkyCiv][sky-sum]).

**Browser-based tools.** SkyCiv Structural 3D was the one read. Its documentation lists linear static, P-delta, buckling, frequency and response spectrum analysis ([SkyCiv][sky-post]). It adds nothing for nonlinear time-history results. Its interface ideas worth noting are the summary above, draggable value labels, and the graded repair preview.

## 4. What Strut can supply

The GUI gets data from OpenSees Tcl commands. Strut's recorder command accepts five families: `Node`, `EnvelopeNode`, `Element`, `EnvelopeElement` and `Drift` (`src/mojo/frontends/opensees/commands/recorders.mojo`). It does not have the `mpco` recorder that STKO reads. Query commands are registered for interactive use (`nodeReaction`, `reactions`, `eleResponse`, `eleForce`, `basicForce`, `basicDeformation`, `sectionForce`, `sectionDeformation`, `sectionLocation`, `localForce`, `testNorm`, `numIter` and others, in `src/mojo/frontends/`).

Four facts shape what follows.

- **Record first.** A recorder must exist before the step it records ([OpenSees][os-ele]). Clicking an element after a run cannot produce its history unless it was recorded. The probe in `prototypes/gui/README.md` already injects a displacement recorder for all nodes at the first `analyze`; element results need the same treatment, or a rerun.
- **The element decides.** Response names are passed to the element, and "if an element does not provide the response requested, nothing is recorded for that element" ([OpenSees][os-ele]). Column layout differs per element type.
- **Queries need the interactive path.** `docs/engine-api.md` says batch Tcl hides `eleResponse`, and interactive Tcl registers live element queries. A query returns the current committed state only.
- **Unconfirmed in Strut.** Response names below come from the OpenSees 3.8.0 source in `docs/agent-reference/OpenSees/` and from keyword lists in Strut's parsers. Whether Strut returns each response for each element type was not run. `docs/opensees-examples-inventory.md` records one known difference: `recorder EnvelopeElement` writes 1 row where OpenSees writes 6 in the RC frame pushover case.

| Capability | OpenSees recorder or query | Granularity | Gaps and awkward parts |
| --- | --- | --- | --- |
| 1 Cases, patterns, combinations, stages | `getPatterns`, `getLoadFactor`, `getTime`; the probe's `analyze` traces; `loadConst` in the script marks the end of a stage | Per `analyze` call | No load cases or combinations exist in OpenSees. A stage is a run of `analyze` calls. A case is a whole run. Envelopes across cases must be computed by the GUI across runs. Superposition is not valid for nonlinear results ([RFEM][rf-rc], [GSA][gsa-comb]). |
| 2 Member forces, ends | `recorder Element … localForce` (or `globalForce`, `basicForce`) | Per element, both ends: 6 values in 2D, 12 in 3D | End forces act on the element, so the sign at end I is opposite to the internal-force convention; STKO flips it ([STKO manual][stko-man]). Between the ends the diagram is a straight line unless element loads are added by the GUI (`getEleLoadData`). |
| 2 Member forces, along the length | `recorder Element … section $i force`; positions from `integrationPoints` or `sectionLocation` | Per integration point of `forceBeamColumn`, `dispBeamColumn` and similar ([OpenSees][os-fbc]) | Elastic beams have no sections. Section force order depends on the section type; the section `code` response (in `SectionForceDeformation.cpp`) gives it. For displacement-based elements, section forces satisfy equilibrium only on average, so a diagram from section forces can disagree with one from end forces (general finite element behaviour, not from a source read here). |
| 2 Local axes | `eleResponse $tag xaxis` (`yaxis`, `zaxis`); Strut's parser maps these and `xlocal`, `ylocal`, `zlocal` for beams | Per element | Unconfirmed in batch runs. The alternative is to rebuild axes from the `geomTransf` vector in `print -JSON`. |
| 3 Section cuts | Sum `globalForce` (frames, trusses, links) and `forces` (shells, quads, bricks) of the elements on one side, at the nodes on the cut; moment arms from node coordinates | Per element node | No cut command exists. The CSI group method (sum over the group's elements at the group's nodes) maps directly onto element nodal forces ([ETABS][etabs-seccut-out]). A plane through element interiors is not available; cuts must follow node lines. Perform3D has the same rule: elements are cut only at their ends ([Perform3D][p3d], ch. 9). Element loads between the cut and the node are missed. |
| 3 Storey shear and overturning | Section cut below each level | Per storey | Storeys are not in the script. Infer levels from node elevations and `rigidDiaphragm` constraints in the geometry. |
| 4 Support reactions | `recorder Node -node {*}[getFixedNodes] -dof … reaction`; `reactions` then `nodeReaction` ([OpenSeesPy][py-reactions], [OpenSeesPy][py-nodeReaction]) | Per restrained node and DOF | The node recorder also accepts `reactionIncInertia` and `rayleighForces` (`SRC/recorder/NodeRecorder.cpp`); which one equals base shear in a transient run needs a decision and a check. Point of application is not reported; compute it from forces and moments. Springs to ground appear as reactions at their fixed node. |
| 5 Moment–curvature at a section | `section $i deformation` with `section $i force`, or `section $i forceAndDeformation` | Per integration point | Location is an integration point index, not a distance; convert with `integrationPoints`. |
| 5 Moment–rotation | `basicDeformation` or `chordRotation` with `basicForce`; `plasticDeformation` | Per element end | For concentrated-hinge models the rotation is in a `zeroLength` spring instead: `deformation` and `force` ([OpenSees][os-zl]). |
| 5 Fibre stress–strain | `section $i fiber $y $z [$matTag] stressStrain` ([OpenSees][os-ele]) | One fibre per recorder, nearest to (y, z), optionally of one material | Each fibre needs its own recorder, chosen before the run. |
| 5 Whole-section fibre state | `section $i fiberData` (y, z, area, stress, strain per fibre) or `fiberData2` (adds material) in `FiberSection3d.cpp` | All fibres at one integration point | Large output; opstool advises recording only critical elements ([opstool][opstool-fiber]). `docs/fiber-section.md` notes Strut merges fibres, so the map to input fibres is not one to one. |
| 5 Hinge state, performance levels | None | — | OpenSees has no acceptance criteria. Follow SeismoStruct: user thresholds on recorded strain, curvature or rotation ([SeismoStruct][ss-perfdef]). |
| 5 Spring force–deformation | `zeroLength`: `force`, `deformation`, `material $i stressStrain`; `twoNodeLink` and `truss` have equivalents ([OpenSees][os-zl], [OpenSees][os-truss]) | Per element, per material direction | — |
| 6 Over time | Every `Node` and `Element` recorder row is one committed step; `-time`, `-dT` to thin ([OpenSees][os-node]) | Per step | File size grows with elements × steps. Strut publishes rows to open Tcl channels between `analyze` calls ("Live Tcl recorders" in `docs/supported-commands.md`), which the probe could use for live plots. |
| 7 Envelope over time | `recorder EnvelopeNode`, `recorder EnvelopeElement`: minimum, maximum, absolute maximum; with `-time` each value is preceded by its time ([OpenSees][os-envele]) | Same as the underlying response | The file is empty until the recorder closes ([OpenSees][os-envele]), so no live envelope. Components are enveloped separately with no coexistent values. Computing envelopes in the GUI from step data gives both; the GUI does this for displacement already. |
| 7 Envelope over cases or a group | None | — | GUI computes it. |
| 8 Groups | `region $tag -ele … -node …`; recorders take `-region` ([OpenSees][os-region]) | Lists or tag ranges | Present only if the script defines regions, and regions have no names. GUI groups can be expanded into `-ele` lists. Element type, section and material come from `print -JSON`. |
| 8 Storey drift | `recorder Drift -iNode … -jNode … -dof … -perpDirn …` ([OpenSees][os-drift]) | Per node pair | Needs explicit node pairs. Simpler to compute from the all-node displacement frames the GUI already has. |
| 9 Shell stress resultants | `recorder Element … stresses` on `ShellMITC4`: 8 values (p11, p22, p12, m11, m22, m12, q1, q2) at each of 4 Gauss points, 32 per element (`SRC/element/shell/ShellMITC4.cpp`) | Per Gauss point | No nodal averaging; the GUI must choose and state a method. Values are in the element's local axes. |
| 9 Layer results | `material $gp fiber $layer stress` (or `strain`) through `LayeredShellFiberSection` | Per Gauss point and layer | Path read from source (`ShellMITC4.cpp`, `LayeredShellFiberSection.cpp`); unconfirmed in Strut. One recorder per point and layer. |
| 9 Quads and bricks | `stresses`, `strains`; quads also `stressesAtNodes` ([OpenSees][os-quad], [OpenSees][os-brick]) | Per Gauss point | Invariants (von Mises, principal) must be computed by the GUI, as STKO does ([STKO manual][stko-man]). |
| 9 Pier and spandrel forces | Section cut through the wall's elements | Per cut | Same as area 3. |
| 9 Crack patterns | Material-specific responses; Strut's recorder parser lists `crackPattern`, `crackStrain`, `crackWidth`, `damage` | Per Gauss point | Which materials provide which was not checked. |
| 10 Tables and export | Recorder files as text, `-xml`, `-binary` or `-fileCSV` ([OpenSees][os-node]); `print -JSON` for the model | Per recorder | Columns are unlabelled except in XML. The GUI must keep the layout for each recorder it injects. |
| 11 Run feedback | `numIter`, `testIter`, `testNorm`, `nodeUnbalance` after an `analyze` call; return code of `analyze` | Per `analyze` call | Norms can be queried only between `analyze` calls, so a script that calls `analyze 1000` once exposes none of its steps to these queries. Pause is not available. Restart: `save`, `restore` and `database` are registered in Strut but were not checked. |
| 12 Model checks | `print -JSON`, `getFixedNodes`, `nodeMass`, `eleNodes`; `eigen` and `modalProperties` for mass participation | Whole model | All checks are GUI logic over this data. |
| 13 Modes | `eigen`, `nodeEigenvector`, `modalProperties` | Per mode | Already in the GUI. |
| 13 Energy | Element `energy` response on some elements (`ForceBeamColumn3d.cpp`, `Truss.cpp`) and uniaxial materials | Per element | No whole-model energy balance. Coverage across elements not checked. |
| 13 Response spectrum from a history | `recorder Node … accel` with `-timeSeries` for absolute acceleration; Strut registers `sdfResponse` | Per node | The spectrum is computed by the GUI. |
| 13 Comparing runs | None | — | GUI keeps run history; overlay plots and difference contours are GUI logic. |

**What follows for the probe.** A default recording set that covers most of the list at modest cost: `localForce` for all line elements, `reaction` at fixed nodes, `section force` and `deformation` at all integration points of nonlinear beam-columns, and `stresses` for shells. Fibre and layer results stay on a watch list that the user fills before a run, as SeismoStruct's stress points and ANSYS's result trackers do.

## 5. What to copy and what to leave

### Worth copying, found in one program

| Feature | Program | Why |
| --- | --- | --- |
| Usage ratio against time, one line per limit state | Perform3D ([guide][p3d], ch. 30) | Answers "does it pass, and when did it stop passing" in one chart. |
| Hinges drawn as symbols along the member, coloured by demand/capacity | Perform3D (ch. 24) | Shows which end governs; element colouring hides that. |
| Thumbnail of global response beside every element plot | Perform3D (ch. 26, 27) | Keeps the user oriented in time. The GUI's shared playhead is the same idea. |
| Four storey profiles with minimum, maximum and current step, and the input motion with a marker | ETABS ([Combined Story Response][etabs-cstory]) | The standard reading of a building's seismic response on one screen. |
| Drag a line to cut, see resultants on both sides, save it | ETABS ([Draw Section Cuts][etabs-seccut-draw]) | Fastest path from a question to a number. |
| A group of elements read as a stick with results along it | GSA ([assemblies][gsa-asm-ref]) | A core wall or outrigger of many shells becomes one member with N, V, M. |
| Envelope values with the case that produced them and coexistent values | GSA ([enveloping][gsa-env]) | Enveloped components that never coexist mislead; ETABS warns of this ([ETABS][etabs-reactions]). |
| "Find extremes" then "Show case" | DIANA ([envelope dialog][di-env]) | Finds where and when without building a field, then goes there. |
| Default view at the step where the response peaks | opstool ([`step="absMax"`][opstool-plotframe]) | A better default than the last step. |
| Sum the forces of the selected elements | SeismoStruct ([cumulative option][ss-elem]) | A storey shear without defining a cut. |
| Peak strain in a member with its section coordinates | SeismoStruct ([stress and strain][ss-stress]) | Finds the critical fibre for the user. |
| Divergence shown on the model with norms and limits | SeismoStruct ([convergence problems][ss-conv]) | Turns a failed run into a location. |
| Display relative to a chosen node | SeismoStruct ([deformed shape viewer][ss-deformed]) | Needed whenever the base moves. |
| Hinge response with backbone, a step selector, and state read-outs at a pointer | SAP2000 ([hinge results][sap-hinge]) | One hinge's whole story in one form. |
| Section drawing with selectable fibres and preset axis pairs | MIDAS ([fibre section results][mg-fiber]) | Removes the need to know fibre indices. |
| Sign flip of end forces stated in the manual | STKO ([beam diagram plot][stko-man]) | The same trap exists for any OpenSees post-processor. |
| Colour the model by property or element type when only post-processing | STKO ([deformed shape plot][stko-man]) | The GUI opens scripts it did not create. |
| Two-way link between table row and position on the member | RFEM ([results by member][rf-member]) | Extends the GUI's global selection to stations. |
| Findings graded critical, warning, suggestion, each previewed | SkyCiv ([repair model][sky-repair]) | Clear triage for model checks. |

### Common, but not worth copying

| Feature | Where | Why not |
| --- | --- | --- |
| Load combination editors with code-generated combinations | ETABS, MIDAS, RFEM, GSA | They superpose results, which the vendors themselves say is invalid for nonlinear analysis ([RFEM][rf-rc], [GSA][gsa-comb]). OpenSees has no cases to combine. Envelopes across runs cover the nonlinear need. |
| A modal form per result type with Apply and OK | ETABS, SAP2000, MIDAS | Each form repeats the case and step choice. The GUI's single selection and single playhead replace them. |
| Hundreds of fixed database tables | ETABS ([Show Tables][etabs-tables]) | Most are model-definition and design tables. A script-driven tool needs a few result tables with good filters. |
| Printout report builders | RFEM, ETABS, SkyCiv | Export of tables and images serves the same purpose at a fraction of the work. |
| Design code checks and design diagrams | ETABS, MIDAS, RFEM, SeismoStruct | Outside an analysis engine's scope. User-defined thresholds (3.13) give the colouring without the codes. |
| Capacity-spectrum overlays (FEMA 440, performance point) | ETABS, MIDAS, Perform3D | Needs a code spectrum library. The pushover curve itself is the part to build. |
| Plot definitions typed by element number in a dialog | SAP2000 ([frame plot function][sap-frame-plotfn]) | Selection in the viewport should define the plot. |
| Deformed shape for response-spectrum cases | ETABS | Its own help says the shape "has little meaning" ([ETABS][etabs-deformed]). |

## 6. Sources and what could not be verified

### Primary sources

| Program | Version the pages refer to | Pages used |
| --- | --- | --- |
| CSI ETABS and SAP2000 | Online help, no version shown | 34 help pages under `docs.csiamerica.com/help-files/etabs/` and `/sap/`, linked below |
| CSI Perform3D | User Guide, Version 5, June 2011 | 1 PDF, chapters 9, 10, 20, 23 to 31 |
| STKO | Manual has no version on the cover; text refers to 1.1.5 and 2.0.2 | 5 sources: features page, documentation index, user manual PDF, Python API index, MPCO recorder page |
| opstool | 1.0.26 | 6 pages |
| opsvis | 1.3.6 | 3 pages |
| vfo | 0.0.9 pages; site states current is 0.0.11 | 3 pages |
| GiD+OpenSees | README release notes on the default branch | 1 page |
| OpenSees Navigator | Slides, OpenSees Days 2013 | Home page and 1 slide deck |
| SeismoStruct | 2025 | 13 help pages |
| MIDAS Gen | Online manual build 900 | 18 pages and the contents tree at the entry page |
| Dlubal RFEM | RFEM 6 online manual and Building Model add-on manual | 17 pages |
| Oasys GSA | 10.3.4 | 9 pages and the sitemap |
| DIANA FEA | 11.2 | 7 pages |
| Abaqus/CAE | 2016 | 3 pages, from a copy hosted by the University of Colorado |
| LS-PrePost | Ansys 2026 R1 user guide; undated pages on lsdyna.ansys.com | 3 pages |
| ANSYS Mechanical | 2026 R1 | 7 pages |
| SkyCiv Structural 3D | Current documentation site | 6 pages |
| OpenSees | Online documentation; OpenSeesPy documentation; source at the 3.8.0 pin in `docs/agent-reference/OpenSees/` | 11 documentation pages, 2 OpenSeesPy pages, source files named in Part 4 |

### Could not verify

- **Abaqus.** Dassault's help site requires a login. A 2016 copy hosted by a university was read instead; current behaviour may differ. Two details seen only in search results (free body cuts need nodal force output and follow mesh boundaries) came from a 2017 copy that now returns an error, and are left out.
- **CSI.** The knowledge-base wiki loads its text with JavaScript and was not read. The help pages carry no version. Hinge colouring on the deformed shape in ETABS and SAP2000 was not found in the pages read, so the text cites only the hinge results form. The ETABS API was seen in search listings only.
- **Perform3D.** The public guide is Version 5 from 2011. Later versions were not checked.
- **STKO.** Section cuts, envelopes, reactions and storey results do not appear in the manual. That does not prove the program lacks them. Tutorial videos were not used.
- **GiD+OpenSees.** Only release notes were read. GiD's own post-processor was not studied.
- **OpenSees Navigator.** Its site says a manual "will be added"; the only documentation is slides. Whether it is still in active use is unknown.
- **BuildingTcl** and other OpenSees front ends were not researched.
- **OpenSees wiki** (`opensees.berkeley.edu/wiki`) refused automated requests. The newer documentation site, the OpenSeesPy pages and the pinned source were used instead.
- **RFEM.** Whether a result section reports integrated resultants was not confirmed from the page read. Results by Node (support forces) was not read.
- **MIDAS.** "Member Diagrams", "Story Shear(max)" and "Time History Text" were listed but not read. Run-time feedback was not researched.
- **GSA.** Time-history result views, model checks and run feedback were not read.
- **Not covered:** ATENA, SOFiSTiK, Strand7, STAAD.Pro, Robot, LARSA 4D, SCIA Engineer.
- **Strut.** No solver runs were made. Response names per element are from the OpenSees source and Strut's parser keyword lists. Marked "unconfirmed" in Part 4 where it matters.

### Links

CSI ETABS and SAP2000:

[etabs-mf]: https://docs.csiamerica.com/help-files/etabs/Menus/Display/Show_Member_Force_and_Stress_Diagrams/Member_Force_Diagram_for_Frames_Piers_Spandrels_Link_Form.htm
[etabs-frame-conv]: https://docs.csiamerica.com/help-files/etabs/Output_Conventions/Frame_Element_Internal_Forces.htm
[etabs-pier-conv]: https://docs.csiamerica.com/help-files/etabs/Output_Conventions/Pier_Element_Internal_Forces.htm
[etabs-spandrel-conv]: https://docs.csiamerica.com/help-files/etabs/Output_Conventions/Spandrel_Element_Internal_Forces.htm
[etabs-shell-conv]: https://docs.csiamerica.com/help-files/etabs/Output_Conventions/Shell_Element_Internal_Forces.htm
[etabs-shell-form]: https://docs.csiamerica.com/help-files/etabs/Menus/Display/Show_Member_Force_and_Stress_Diagrams/Shell_Forces_Stresses_Form.htm
[sap-shells]: https://docs.csiamerica.com/help-files/sap/Menus/Display/Show_Forces_Stresses/Show_Forces_Stresses_Shells.htm
[sap-frames]: https://docs.csiamerica.com/help-files/sap/Menus/Display/Show_Forces_Stresses/Show_Forces_Stresses_Frames_Cables_Tendons.htm
[etabs-reactions]: https://docs.csiamerica.com/help-files/etabs/Menus/Display/Show_Member_Force_and_Stress_Diagrams/Reactions_Form.htm
[etabs-seccut-data]: https://docs.csiamerica.com/help-files/etabs/Menus/Define/Section_Cut_Data_Form.htm
[etabs-seccut-draw]: https://docs.csiamerica.com/help-files/etabs/Menus/Draw/Draw_Section_Cuts.htm
[etabs-seccut-out]: https://docs.csiamerica.com/help-files/etabs/Output_Conventions/Section_Cuts_Output.htm
[sap-groups]: https://docs.csiamerica.com/help-files/sap/Menus/Define/Groups.htm
[etabs-combo]: https://docs.csiamerica.com/help-files/etabs/Menus/Define/Load_Combinations/Load_Combination_Data_Form.htm
[etabs-table-opt]: https://docs.csiamerica.com/help-files/etabs/Keyboard_Commands_and_Special_Features/Table_Options_form.htm
[etabs-tables]: https://docs.csiamerica.com/help-files/etabs/Menus/Display/Show_Tables.htm
[etabs-choose-tables]: https://docs.csiamerica.com/help-files/etabs/Keyboard_Commands_and_Special_Features/Choose_Tables_form.htm
[etabs-export]: https://docs.csiamerica.com/help-files/etabs/Menus/File/Export/Export.htm
[etabs-plotfn]: https://docs.csiamerica.com/help-files/etabs/Menus/Display/Plot_Functions.htm
[sap-plotfn]: https://docs.csiamerica.com/help-files/sap/Menus/Display/Show_Plot_Function/Plot_Functions.htm
[sap-frame-plotfn]: https://docs.csiamerica.com/help-files/sap/Menus/Display/Show_Plot_Function/Frame_Plot_Functions_Form.htm
[sap-seccut-plotfn]: https://docs.csiamerica.com/help-files/sap/Menus/Display/Show_Plot_Function/Section_Cut_Plot_Function.htm
[etabs-hinge]: https://docs.csiamerica.com/help-files/etabs/Menus/Display/Hinge_Results.htm
[sap-hinge]: https://docs.csiamerica.com/help-files/sap/Menus/Display/Show_Hinge_Results.htm
[etabs-story]: https://docs.csiamerica.com/help-files/etabs/Menus/Display/Story_Response_Plots.htm
[etabs-cstory]: https://docs.csiamerica.com/help-files/etabs/Menus/Display/Combined_Story_Response.htm
[etabs-pushover]: https://docs.csiamerica.com/help-files/etabs/Menus/Display/Static_Pushover_Curve.htm
[etabs-rs]: https://docs.csiamerica.com/help-files/etabs/Menus/Display/Response_Spectrum_Curves.htm
[etabs-deformed]: https://docs.csiamerica.com/help-files/etabs/Menus/Display/Deformed_Shape.htm
[etabs-check]: https://docs.csiamerica.com/help-files/etabs/Menus/Analyze/Check_Model.htm
[etabs-runlog]: https://docs.csiamerica.com/help-files/etabs/Menus/Analyze/Last_Analysis_Run_Log.htm
[etabs-runcases]: https://docs.csiamerica.com/help-files/etabs/Menus/Analyze/Set_Load_Cases_to_Run.htm
[sap-video]: https://docs.csiamerica.com/help-files/sap/Menus/File/Create_Video/Create_Multi_Step_Animation_Video.htm
[etabs-design-diag]: https://docs.csiamerica.com/help-files/etabs/Menus/Design/Design_Diagrams.htm

CSI Perform3D:

[p3d]: https://docs.csiamerica.com/manuals/perform-3d/Perform3D%20User%20Guide.pdf

STKO and the OpenSees tools:

[stko-feat]: https://asdea.eu/software/stko-features/
[stko-man]: https://drive.google.com/file/d/1nRIznbvyS6UNXVxENOCuNe0lahhcr6BC/view
[stko-py]: https://asdeasoft.github.io/STKO-PythonAPI-Documentation/
[mpco]: https://opensees.github.io/OpenSeesDocumentation/user/manual/output/MPCORecorder.html
[opstool]: https://opstool.readthedocs.io/en/latest/
[opstool-frame]: https://opstool.readthedocs.io/en/latest/src/post/frame_resp.html
[opstool-fiber]: https://opstool.readthedocs.io/en/latest/src/post/fiber_sec_resp.html
[opstool-shell]: https://opstool.readthedocs.io/en/latest/src/post/shell_resp.html
[opstool-node]: https://opstool.readthedocs.io/en/latest/src/post/nodal_resp.html
[opstool-plotframe]: https://opstool.readthedocs.io/en/latest/src/api/_autosummary/opstool.vis.pyvista.plot_frame_responses.html
[opsvis]: https://opsvis.readthedocs.io/en/latest/
[opsvis-sfd]: https://opsvis.readthedocs.io/en/latest/section_force_diagram_2d.html
[opsvis-react]: https://opsvis.readthedocs.io/en/latest/plot_reactions.html
[vfo]: https://vfo.readthedocs.io/en/latest/
[vfo-odb]: https://vfo.readthedocs.io/en/latest/createODB.html
[vfo-fiber]: https://vfo.readthedocs.io/en/latest/plot_fiberResponse2D.html
[gidos]: https://github.com/rclab-auth/gidopensees
[osn-slides]: https://openseesnavigator.berkeley.edu/wp-content/uploads/2015/02/OpenSees-Days-Berkeley-13-OSN.pdf

The STKO user manual link is the one on the vendor's [documentation page](https://asdea.eu/software/stko-documentation/). The OpenSees Navigator [home page](https://openseesnavigator.berkeley.edu/) states that a manual is pending.

SeismoStruct:

[ss-post]: https://help.seismosoft.com/seismostruct/2025/en/processor_and_post-processor/post-processor/index.htm
[ss-global]: https://help.seismosoft.com/seismostruct/2025/en/processor_and_post-processor/post-processor/global_response_parameters.htm
[ss-elem]: https://help.seismosoft.com/seismostruct/2025/en/processor_and_post-processor/post-processor/element_action_effects.htm
[ss-stress]: https://help.seismosoft.com/seismostruct/2025/en/processor_and_post-processor/post-processor/stress_and_strain_output.htm
[ss-diag]: https://help.seismosoft.com/seismostruct/2025/en/processor_and_post-processor/post-processor/action_effects_diagrams.htm
[ss-deformed]: https://help.seismosoft.com/seismostruct/2025/en/processor_and_post-processor/post-processor/deformed_shape_viewer.htm
[ss-perf]: https://help.seismosoft.com/seismostruct/2025/en/processor_and_post-processor/post-processor/performance_criteria_checks.htm
[ss-perfdef]: https://help.seismosoft.com/seismostruct/2025/en/other_features/performance_criteria.htm
[ss-conv]: https://help.seismosoft.com/seismostruct/2025/en/processor_and_post-processor/post-processor/convergence_problems.htm
[ss-step]: https://help.seismosoft.com/seismostruct/2025/en/processor_and_post-processor/post-processor/step_output.htm
[ss-ida]: https://help.seismosoft.com/seismostruct/2025/en/processor_and_post-processor/post-processor/ida_envelope.htm
[ss-output]: https://help.seismosoft.com/seismostruct/2025/en/other_features/analysis_ouput.htm
[ss-proc]: https://help.seismosoft.com/seismostruct/2025/en/processor_and_post-processor/processor/index.htm

MIDAS Gen:

[mg-index]: https://manual.midasuser.com/EN_Common/Gen/900/index.htm
[mg-beam]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/03_Forces/Beam_Diagrams.htm
[mg-beamdetail]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/Beam_Detail_Analysis.htm
[mg-elemdetail]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/Element_Detail_Results.htm
[mg-forcesum]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/Local_Direction_Force_Sum.htm
[mg-cutline]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/03_Forces/Plate_Cutting_Line_Diagram.htm
[mg-wall]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/03_Forces/Wall_Diagrams.htm
[mg-react]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/01_Reactions/Reaction_Forces,Moments.htm
[mg-combo]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/Combinations.htm
[mg-thgraph]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/07_Time_History_Results/Time_History_Graph.htm
[mg-hinge]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/07_Time_History_Results/Inelastic_Hinge_Status.htm
[mg-fiber]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/07_Time_History_Results/Analysis_Result_of_Fiber_Section.htm
[mg-storystep]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/07_Time_History_Results/Story_Graph/Story_Shear__Overturning_Moment(by_Step).htm
[mg-drift]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/11_Result_Tables/09_Story/Story_Drift.htm
[mg-stage]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/Stage_Step_History_Graph.htm
[mg-hingetab]: https://manual.midasuser.com/EN_Common/Gen/900/Start/07_Results/11_Result_Tables/Inelastic_Hinges/Beam_Summary.htm
[mg-group]: https://manual.midasuser.com/EN_Common/Gen/900/Start/04_Model/10_Group/Define_Structure_Group.htm
[mg-pohinge]: https://manual.midasuser.com/EN_Common/Gen/900/Start/08_Design/07_Pushover_Analysis/10_Pushover_Hinge_Status_Results.htm
[mg-pocurve]: https://manual.midasuser.com/EN_Common/Gen/900/Start/08_Design/07_Pushover_Analysis/11_Pushover_Curve.htm

`mg-index` is the manual's entry page. Its contents tree lists the Results, storey table, inelastic hinge table and Check Structure pages named in the text.

Dlubal RFEM 6:

[rf-results]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/000364
[rf-co]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/000254
[rf-rc]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/000261
[rf-member]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/000481
[rf-diag]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/000484
[rf-section]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/000084
[rf-points]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/004116
[rf-smooth]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/001104
[rf-calc]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/000435
[rf-calcdiag]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/003793
[rf-plaus]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/000436
[rf-check]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/000437
[rf-filter]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/004065
[rf-gos]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6/006038
[rf-stories]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6-building-model/005742
[rf-walls]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6-building-model/005744
[rf-bystory]: https://www.dlubal.com/en/downloads-and-information/documents/online-manuals/rfem-6-building-model/003132

Oasys GSA:

[gsa-asm]: https://docs.oasys-software.com/structural/gsa/explanations/assemblies/
[gsa-asm-ref]: https://docs.oasys-software.com/structural/gsa/references/assemblies2/
[gsa-storey]: https://docs.oasys-software.com/structural/gsa/references/hidd-storey-force/
[gsa-comb]: https://docs.oasys-software.com/structural/gsa/explanations/combining-cases/
[gsa-env]: https://docs.oasys-software.com/structural/gsa/references/envelopingingsa/
[gsa-diag]: https://docs.oasys-software.com/structural/gsa/references/diagrams/
[gsa-outsum]: https://docs.oasys-software.com/structural/gsa/references/outputsummary/
[gsa-custom]: https://docs.oasys-software.com/structural/gsa/how-to-guides/custom-output-views/
[gsa-stages]: https://docs.oasys-software.com/structural/gsa/explanations/analysis-stages/
[gsa-sitemap]: https://docs.oasys-software.com/structural/gsa/sitemap.xml

DIANA FEA:

[di-env]: https://manuals.dianafea.com/d112/en/1285950-1580778-derived-results---envelope.html
[di-expr]: https://manuals.dianafea.com/d112/en/1285950-1580779-derived-results---expression.html
[di-crack]: https://manuals.dianafea.com/d112/en/1286352-1287028-crack-status.html
[di-tscrack]: https://manuals.dianafea.com/d112/en/1286352-1287039-total-strain-crack-model-status.html
[di-strain]: https://manuals.dianafea.com/d112/en/1286352-1287001-element-strains.html
[di-log]: https://manuals.dianafea.com/d112/en/1286352-1286912-logging.html
[di-conv]: https://manuals.dianafea.com/d112/en/1286352-1366703-relative-convergence-norm-status.html

Abaqus/CAE, LS-PrePost, ANSYS Mechanical:

[abq-fbd]: https://ceae-server.colorado.edu/v2016/books/usi/pt06ch67s01.html
[abq-cut]: https://ceae-server.colorado.edu/v2016/books/usi/pt07ch80s02hlb08.html
[abq-xy]: https://ceae-server.colorado.edu/v2016/books/usi/pt05ch47s01s02.html
[lspp-post]: https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/lsdyna_prepost/lspp_ug-fem-post.html
[lspp-splane]: https://lsdyna.ansys.com/splane/
[lspp-ascii]: https://lsdyna.ansys.com/ascii/
[ans-react]: https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/wb_sim/ds_Reactions.html
[ans-beam]: https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/wb_sim/ds_Beam_Results.html
[ans-solinfo]: https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/wb_sim/ds_Nonlinear.html
[ans-tracker]: https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/wb_sim/ds_result_tracker.html
[ans-postsolve]: https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/wb_sim/ds_post_solve.html
[ans-restart]: https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/wb_sim/ds_solution_restarts.html
[ans-comb]: https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/wb_sim/ds_solution_combinations.html

SkyCiv:

[sky-post]: https://skyciv.com/docs/structural-3d/post-processing/
[sky-sum]: https://skyciv.com/docs/structural-3d/post-processing/result-summary-and-limit-checks/
[sky-diag]: https://skyciv.com/docs/structural-3d/post-processing/shear-moment-axial-torsion/
[sky-cuts]: https://skyciv.com/docs/structural-3d/post-processing/plate-section-cuts/
[sky-react]: https://skyciv.com/docs/structural-3d/post-processing/reactions/
[sky-repair]: https://skyciv.com/docs/structural-3d/solving/repair-model/

OpenSees and OpenSeesPy:

[os-node]: https://opensees.github.io/OpenSeesDocumentation/user/manual/output/NodeRecorder.html
[os-ele]: https://opensees.github.io/OpenSeesDocumentation/user/manual/output/ElementRecorder.html
[os-drift]: https://opensees.github.io/OpenSeesDocumentation/user/manual/output/DriftRecorder.html
[os-envele]: https://opensees.github.io/OpenSeesDocumentation/user/manual/output/EnvelopeElementRecorder.html
[os-region]: https://opensees.github.io/OpenSeesDocumentation/user/manual/model/region.html
[os-fbc]: https://opensees.github.io/OpenSeesDocumentation/user/manual/model/elements/forceBeamColumn.html
[os-zl]: https://opensees.github.io/OpenSeesDocumentation/user/manual/model/elements/zeroLength.html
[os-truss]: https://opensees.github.io/OpenSeesDocumentation/user/manual/model/elements/Truss.html
[os-quad]: https://opensees.github.io/OpenSeesDocumentation/user/manual/model/elements/Quad.html
[os-brick]: https://opensees.github.io/OpenSeesDocumentation/user/manual/model/elements/stdBrick.html
[py-reactions]: https://openseespydoc.readthedocs.io/en/latest/src/reactions.html
[py-nodeReaction]: https://openseespydoc.readthedocs.io/en/latest/src/nodeReaction.html
