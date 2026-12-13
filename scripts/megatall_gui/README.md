# Mega-tall tower for the Strut GUI

This generator packages the OpenSees Model1 core-and-outrigger tower for the
Strut GUI. It uses the [benchmark reconstruction](../megatall_recon/)
to generate the model and synthetic ground motion. It lives separately because
the reconstruction's nine-file fixture feeds benchmarks and parity tests.

Run from the repository root.

```sh
uv run python -m scripts.megatall_gui
uv run python -m scripts.megatall_gui --out-dir /tmp/megatall-demo --steps 5
uv run python -m scripts.megatall_gui --steps 50 --gravity-steps 10
uv run strut gui .local_data/gui/megatall/megatall_gui.tcl
```

The default output directory is `.local_data/gui/megatall/`. Open the URL
printed by the launcher. The GUI opens `megatall_gui.tcl` and loads its
group and level definitions from the sidecar. Click **Run** to start the analysis.

The entry script uses the CPU benchmark's solver configuration and recorders
for reactions, storey displacements and drifts. It drops the three whole-model
displacement recorders because the GUI supplies its own. The transient stage
defaults to 250 steps at 0.02 s, and the fallback end time matches the
requested duration. Gravity defaults to 10 steps. If you override
`--gravity-steps`, the benchmark's 0.1 load increment still applies.

## Sidecar schema 1

`megatall_gui.strut.json` and the entry script share a directory. This example
uses shortened membership lists.

```json
{
  "schema": 1,
  "title": "Mega-tall building benchmark (Model1)",
  "source": "scripts/megatall_gui",
  "units": {"length": "m", "force": "N", "time": "s", "mass": "kg"},
  "groups": [
    {"id": "core-walls", "name": "Core walls", "parent": null, "kind": "system",
     "elements": [[101, 105]], "nodes": [[201, 210]]},
    {"id": "core-walls-zone-01", "name": "Zone 1", "parent": "core-walls", "kind": "zone",
     "elements": [[101, 102]], "nodes": [[201, 206]]}
  ],
  "levels": [
    {"id": "L001", "name": "Level 1", "z": 6.0, "nodes": [[211, 218]]}
  ]
}
```

A tag range is inclusive at both ends. Ranges are sorted and adjacent ranges
are merged. Group nodes are the union of the elements' connectivity. Node
membership can overlap between groups. Every element belongs to exactly one
top-level system. Units follow the original entry script's `N, m, Pa` comment
and the ground-motion time step in seconds, giving kilograms by derivation.

## Grouping rules

| System | Reconstruction rule |
| --- | --- |
| Core walls | The `W_*` shell families from `properties._shell_family` |
| Coupling beams | The `CB_*` shell families and the longitudinal rebar `truss` family documented in `properties.Geometry` |
| Mega-columns | The `opensees.tcl` beam family from `bundle.MEGACOL` |
| Outrigger trusses | The outrigger section indices documented in `transf._HBEAM_SECTION_ORDER` |
| Belt trusses | The belt-truss section indices in the same table, including chords, diagonals, radial members and posts |
| Perimeter and crown columns | The perimeter and crown gravity/transfer column section indices in the same table |
| Floor beams | The typical floor W-beam sections in the same table, including perimeter members that share those sections |
| Embedded core columns | The corner, outer-core and inner-core column section indices in the same table |
| Transition and transfer beams | The transition and transfer beam section indices in the same table |
| Rigid links | The `elasticBeamColumn` family from `bundle.EBC`, documented as rigid links in `transf.py` |

The Hbeam section roles come from reconstruction comments. The emitted Hbeam
section assignments supply membership. The reconstruction gives typical floor
beams a common section family, so the sidecar keeps those beams together.
The `truss` command in this model describes coupling-beam reinforcement.
The modeled outrigger and belt systems use `dispBeamColumn`.

Each system's children use the eight zone tops in `transf.MEGACOL_ZONE_TOPS`
and a crown band above the final top. The midpoint of an element's vertical
extent assigns it to one band, with the upper boundary included. For systems
with multiple Tcl element types, the children divide each band by type.

The 128 diaphragm master elevations define the levels and are checked against
`geometry.floor_elevations`. Each level includes all nodes on its floor
plane, including nodes outside the diaphragm constraints. The base support
plane and the intermediate wall-head planes are outside the floor list.
