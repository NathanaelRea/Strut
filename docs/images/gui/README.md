# Strut GUI screenshot gallery

The repository includes the [megatall close-up](tower-systems.png), [storey response](tower-storeys.png) and [column fibre section](fibre-section.png). Generate the rest of the gallery locally.

Follow the [capture setup](../../../scripts/docs/gui_shots/README.md), then run the following from the repository root. Append `--only` and a scene ID from the tables to refresh one image.

```sh
uv run scripts/docs/gui_shots/capture.py --motion
```

## Follow the twelve-storey frame

| Scene | What to look for |
| --- | --- |
| `mode-shape` | The second sway mode next to periods, frequencies and participation for 18 modes. |
| `tower-storeys` | The frame above four linked profiles of shear, overturning moment, local drift and translation. |
| `tower-cut` | The structure above the 14.4 m cut, with section resultants, extrema and force history. |

The [illustrative frame](../../../scripts/docs/gui_shots/modal_frame.tcl) has twelve storeys and a fixed base. The modal loop exaggerates a normalized eigenvector at the viewer’s playback speed. Its period in the participation table is the calculated physical period. The two static replays follow 70 load steps under reversed lateral loading.

## Explore a model

| Scene | What to look for |
| --- | --- |
| `tower-systems` | Solid beams, slabs and braces coloured by structural group at an outrigger level. |
| `tower-lateral` | The isolated core, outriggers and belt trusses. |
| `tower-section` | A horizontal cut at 128 m isolates the core, coupling beams, mega-columns, outriggers and belt trusses. |
| `fibre-section` | A selected column in the 3D frame, with the model navigator and an inspector showing its 582 fibres by core concrete, cover concrete and steel. |
| `wall-macro-fibres` | An MVLEM wall with distinct boundary and web materials, plus the Run preset menu. |
| `python-frame` | An eight-storey OpenSeesPy frame with displacement contours and its source. |

## Plan and review an analysis

| Scene | What to look for |
| --- | --- |
| `tower-capture` | Recording presets, expected steps, solver time and disk estimate. |
| `tower-recording` | The expanded quantity table with recording scope and intervals. |
| `tower-earthquake` | Signed X displacement at peak displacement magnitude, with three synchronized histories. |
| `tcl-error` | The editor points to a deliberate invalid command in a scratch copy of the shell example. |

The mega-tall benchmark uses 10 gravity steps followed by 120 transient steps with synthetic ground motion. The time histories use Quick recording. The two planning views use a separate copy of the model to show the estimate before its first run.

## Trace forces and deformation

| Scene | What to look for |
| --- | --- |
| `frame-moments` | Distributed-load bending moments on the frame and the selected span. |
| `member-detail` | Shear, bending moment and station values from the i end to the j end. |
| `member-envelope` | Positive and negative bending envelopes with governing values in the inspector. |
| `frame-cut` | A base cut with support reactions and equilibrium results. |
| `frame-storeys` | Storey shear, overturning, translation and drift by elevation. |
| `shell-resultants` | Wall resultants and the selected shell’s integration-point heat map. |
| `plane-block-stress` | FourNodeQuad and SSPquad regions with thickness and a selected quad’s in-plane stress field. The staged example ends after the four-step static push. |

## Beyond building frames

| Scene | What to look for |
| --- | --- |
| `geo-slope` | Material layers and mesh transitions in the OpenSees effective-stress slope example. This geometry view stops before the gravity and dynamic stages. |
| `shell-ring` | A corotational shell strip curled by end moments, shown at true scale halfway through the loading sequence. |

## Inspect cyclic response

| Scene | What to look for |
| --- | --- |
| `material-response` | Recorded Steel02 stress and strain at integration point 5 of column 111. |
| `fiber-hysteresis` | The deformed frame alongside the selected reinforcing fibre’s load reversals. |
| `response-detail` | Section moment versus curvature through the same loading cycles. |

The three-storey concrete frame uses OpenSees Example 5 with its gravity stage and distributed loads. [The cyclic continuation](../../../scripts/docs/gui_shots/rc_cycles.tcl) reverses roof displacement under a lateral load pattern. The run records section and fibre histories for column 111. The frame uses kip, inch and second units.
