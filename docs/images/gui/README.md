# Strut GUI screenshot gallery

Watch the [mode shape](mode-shape.mp4), [storey response](tower-storeys.mp4) and [fourth-floor section cut](tower-cut.mp4) in motion. Each scene below also links to a full-resolution PNG.

The images are generated locally and ignored by Git. Follow the [capture setup](../../../scripts/docs/gui_shots/README.md), then run the following from the repository root. Append `--only` and a scene ID from the tables to refresh one image.

```sh
uv run scripts/docs/gui_shots/capture.py --motion
```

## Follow the twelve-storey frame

| Scene | What to look for |
| --- | --- |
| [mode-shape](mode-shape.png) | The second sway mode next to periods, frequencies and participation for 18 modes. |
| [tower-storeys](tower-storeys.png) | The frame above four linked profiles of shear, overturning moment, local drift and translation. |
| [tower-cut](tower-cut.png) | The structure above the 14.4 m cut, with section resultants, extrema and force history. |

The [illustrative frame](../../../scripts/docs/gui_shots/modal_frame.tcl) has twelve storeys and a fixed base. The modal loop exaggerates a normalized eigenvector at the viewer’s playback speed. Its period in the participation table is the calculated physical period. The two static replays follow 70 load steps under reversed lateral loading.

## Explore a model

| Scene | What to look for |
| --- | --- |
| [tower-systems](tower-systems.png) | Solid beams, slabs and braces coloured by structural group at an outrigger level. |
| [tower-lateral](tower-lateral.png) | The isolated core, outriggers and belt trusses. |
| [tower-section](tower-section.png) | A horizontal cut at 128 m isolates the core, coupling beams, mega-columns, outriggers and belt trusses. |
| [fibre-section](fibre-section.png) | A 3D column and its 582 fibres, keyed by core concrete, cover concrete and steel. |
| [wall-macro-fibres](wall-macro-fibres.png) | An MVLEM wall with distinct boundary and web materials, plus the Run preset menu. |
| [python-frame](python-frame.png) | An eight-storey OpenSeesPy frame with displacement contours and its source. |

## Plan and review an analysis

| Scene | What to look for |
| --- | --- |
| [tower-capture](tower-capture.png) | Recording presets, expected steps, solver time and disk estimate. |
| [tower-recording](tower-recording.png) | The expanded quantity table with recording scope and intervals. |
| [tower-earthquake](tower-earthquake.png) | Signed X displacement at peak displacement magnitude, with three synchronized histories. |
| [tcl-error](tcl-error.png) | The editor points to a deliberate invalid command in a scratch copy of the shell example. |

The mega-tall benchmark uses 10 gravity steps followed by 120 transient steps with synthetic ground motion. The time histories use Quick recording. The two planning views use a separate copy of the model to show the estimate before its first run.

## Trace forces and deformation

| Scene | What to look for |
| --- | --- |
| [frame-moments](frame-moments.png) | Distributed-load bending moments on the frame and the selected span. |
| [member-detail](member-detail.png) | Shear, bending moment and station values from the i end to the j end. |
| [member-envelope](member-envelope.png) | Positive and negative bending envelopes with governing values in the inspector. |
| [frame-cut](frame-cut.png) | A base cut with support reactions and equilibrium results. |
| [frame-storeys](frame-storeys.png) | Storey shear, overturning, translation and drift by elevation. |
| [shell-resultants](shell-resultants.png) | Wall resultants and the selected shell’s integration-point heat map. |
| [plane-block-stress](plane-block-stress.png) | FourNodeQuad and SSPquad regions with thickness and a selected quad’s in-plane stress field. The staged example ends after the four-step static push. |

## Beyond building frames

| Scene | What to look for |
| --- | --- |
| [geo-slope](geo-slope.png) | Material layers and mesh transitions in the OpenSees effective-stress slope example. This geometry view stops before the gravity and dynamic stages. |
| [shell-ring](shell-ring.png) | A corotational shell strip curled by end moments, shown at true scale halfway through the loading sequence. |

## Inspect cyclic response

| Scene | What to look for |
| --- | --- |
| [material-response](material-response.png) | Recorded Steel02 stress and strain at integration point 5 of column 111. |
| [fiber-hysteresis](fiber-hysteresis.png) | The deformed frame alongside the selected reinforcing fibre’s load reversals. |
| [response-detail](response-detail.png) | Section moment versus curvature through the same loading cycles. |

The three-storey concrete frame uses OpenSees Example 5 with its gravity stage and distributed loads. [The cyclic continuation](../../../scripts/docs/gui_shots/rc_cycles.tcl) reverses roof displacement under a lateral load pattern. The run records section and fibre histories for column 111. The frame uses kip, inch and second units.
