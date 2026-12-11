# Strut GUI screenshot gallery

Regenerate the gallery with `uv run scripts/docs/gui_shots/capture.py` from the repository root. Append the flag in each row to regenerate a single image. See the [capture tool](../../../scripts/docs/gui_shots/README.md) for setup.

| Image | Model and engine | Capture | Add to the command |
| --- | --- | --- | --- |
| [Inside the mega-tall tower’s outrigger zone](tower-systems.png) | Model1 mega-tall tower, Strut Tcl 0.1.3 | Full window | `--only tower-systems` |
| [Core walls, outriggers and belt trusses](tower-lateral.png) | Model1 mega-tall tower, Strut Tcl 0.1.3 | Detail | `--only tower-lateral` |
| [Planning the tower’s analysis capture](tower-capture.png) | Model1 mega-tall tower, Strut Tcl 0.1.3 | Detail | `--only tower-capture` |
| [Tower earthquake response and upper-storey displacement](tower-earthquake.png) | Model1 mega-tall tower, Strut Tcl 0.1.3 | Full window | `--only tower-earthquake` |
| [Distributed-load bending moments in a three-storey concrete frame](frame-moments.png) | OpenSees Example 5 reinforced concrete frame with the gallery’s cyclic continuation, Strut Tcl 0.1.3 | Full window | `--only frame-moments` |
| [Parabolic span moment and station forces](member-detail.png) | OpenSees Example 5 reinforced concrete frame with the gallery’s cyclic continuation, Strut Tcl 0.1.3 | Detail | `--only member-detail` |
| [Concrete frame base cut and reaction equilibrium](frame-cut.png) | OpenSees Example 5 reinforced concrete frame with the gallery’s cyclic continuation, Strut Tcl 0.1.3 | Full window | `--only frame-cut` |
| [Storey shear, overturning and drift profiles](frame-storeys.png) | OpenSees Example 5 reinforced concrete frame with the gallery’s cyclic continuation, Strut Tcl 0.1.3 | Detail | `--only frame-storeys` |
| [Reinforced concrete frame under reversed lateral loading](fiber-hysteresis.png) | OpenSees Example 5 reinforced concrete frame with the gallery’s cyclic continuation, Strut Tcl 0.1.3 | Full window | `--only fiber-hysteresis` |
| [Moment–curvature through successive load reversals](response-detail.png) | OpenSees Example 5 reinforced concrete frame with the gallery’s cyclic continuation, Strut Tcl 0.1.3 | Detail | `--only response-detail` |
| [Shell stress resultants across a loaded wall](shell-resultants.png) | `shell_wall.tcl`, Strut Tcl 0.1.3 | Laptop | `--only shell-resultants` |
| [Mode shape and modal participation](mode-shape.png) | `analysis_modal_eigen_3d.tcl`, Strut Tcl 0.1.3 | Full window | `--only mode-shape` |
| [Tracing a Tcl run failure to the source line](tcl-error.png) | `shell_wall.tcl` scratch copy with one deliberate Tcl error, Strut Tcl 0.1.3 | Full window | `--only tcl-error` |
| [OpenSeesPy reinforced concrete frame and source](python-frame.png) | `rc_frame3d_force_5x5x8.py`, Strut OpenSeesPy 0.1.3 | Full window | `--only python-frame` |

The tower’s 10 gravity steps and 120 transient steps use Quick capture and the generator’s synthetic ground motion. The earthquake scene shows the signed X-displacement contour and horizontal histories at three elevations. The playhead is on the frame of peak displacement magnitude.

The concrete frame uses the original gravity stage and distributed loads. [rc_cycles.tcl](../../../scripts/docs/gui_shots/rc_cycles.tcl) then applies reversed roof displacement with a lateral load pattern. The captured sections and fibres are scoped to column 111. Moment diagrams elsewhere use equilibrium with the recorded member loads. Example 5 uses kip, inch and second units.

On the verification machine, all 14 PNGs matched between the clean and saved-run captures.

The modal parity fixture does not declare physical units. Its table uses model time.
