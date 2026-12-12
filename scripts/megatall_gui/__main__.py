"""Generate the mega-tall tower demonstration for the Strut GUI prototype."""

import argparse
import json
import re
import shlex
import sys
from bisect import bisect_left
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from scripts.megatall_recon import bundle, geometry, properties, transf

DEFAULT_DIR = bundle.REPO_ROOT / ".local_data/gui/megatall"

# Section indices (not element tags), with roles from transf._HBEAM_SECTION_ORDER.
HBEAM_ROLES = {
    "floor-beams": (35, 87, 36, 37, 39, 32, 33, 34),
    "belt-trusses": (
        88, 89, 113, 51, 53, 55, 94, 95, 57, 59, 58, 61, 60, 63, 62, 64,
        68, 66, 67, 71, 72, 69, 70, 73, 24, 23, 22, 29, 28, 27, 26, 17,
        9, 11, 10, 13, 12, 15, 14, 8, 105, 106, 107, 108, 109, 110, 111, 104,
        123, 122, 121, 120, 119, 118, 117, 116,
    ),
    "perimeter-columns": (125, 142, 102, 84, 54, 93),
    "outrigger-trusses": (
        101, 100, 99, 98, 97, 103, 50, 48, 49, 46, 47, 52,
        137, 134, 133, 136, 135, 140, 45, 41, 42, 43, 44, 40,
        16, 21, 20, 19, 18, 25, 1, 4, 5, 2, 3, 6, 90, 92, 91, 56, 115, 96,
    ),
    "core-columns": (
        139, 82, 138, 141, 79, 80, 143, 81, 75, 38, 76, 30, 77, 74, 78, 7,
        112, 86, 124, 127, 85, 126, 129, 83, 128, 144, 131, 114, 130, 31, 132, 65,
    ),
    "transfer-beams": (146, 147, 145, 148),
}  # fmt: skip

SYSTEM_NAMES = {
    "core-walls": "Core walls",
    "coupling-beams": "Coupling beams",
    "mega-columns": "Mega-columns",
    "outrigger-trusses": "Outrigger trusses",
    "belt-trusses": "Belt trusses",
    "perimeter-columns": "Perimeter and crown columns",
    "floor-beams": "Floor beams",
    "core-columns": "Embedded core columns",
    "transfer-beams": "Transition and transfer beams",
    "rigid-links": "Rigid links",
}

TYPE_NAMES = {
    "ShellMITC4": ("shells", "Shells"),
    "truss": ("rebar-trusses", "Rebar trusses"),
}


def tag_ranges(tags):
    """Encode sorted, inclusive ranges, with adjacent tags merged."""
    ranges = []
    for tag in sorted(set(tags)):
        if ranges and tag == ranges[-1][1] + 1:
            ranges[-1][1] = tag
        else:
            ranges.append([tag, tag])
    return ranges


def classify_systems(mesh, hbeams):
    systems = defaultdict(list)
    section_roles = {
        section: system
        for system, sections in HBEAM_ROLES.items()
        for section in sections
    }
    assert sorted(
        section for sections in HBEAM_ROLES.values() for section in sections
    ) == sorted(section for section in transf._HBEAM_SECTION_ORDER if section > 0), (
        "Hbeam section roles must cover each reconstructed section once"
    )

    for element, _, _, _, section_tag, _, _ in hbeams:
        systems[section_roles[section_tag // 10_000]].append(element)

    for element in mesh.element_order[bundle.SHELL]:
        _, nodes = mesh.elements[element]
        family = properties._shell_family([mesh.nodes[node] for node in nodes])
        system = "coupling-beams" if family.startswith("CB_") else "core-walls"
        systems[system].append(element)

    systems["coupling-beams"].extend(mesh.element_order[bundle.TRUSS])
    systems["mega-columns"].extend(mesh.element_order[bundle.MEGACOL])
    systems["rigid-links"].extend(mesh.element_order[bundle.EBC])

    assigned = [element for elements in systems.values() for element in elements]
    assert set(systems) == SYSTEM_NAMES.keys()
    assert len(assigned) == len(set(assigned)) == len(mesh.elements) == 50_350
    assert set(assigned) == mesh.elements.keys(), "Systems must partition the model"
    return systems


def group_records(mesh, systems):
    def record(group_id, name, parent, kind, elements):
        return {
            "id": group_id,
            "name": name,
            "parent": parent,
            "kind": kind,
            "elements": tag_ranges(elements),
            "nodes": tag_ranges(
                node for element in elements for node in mesh.elements[element][1]
            ),
        }

    groups = []
    for system, name in SYSTEM_NAMES.items():
        elements = systems[system]
        groups.append(record(system, name, None, "system", elements))
        mixed_types = len({mesh.elements[element][0] for element in elements}) > 1
        children = defaultdict(list)
        for element in elements:
            element_type, nodes = mesh.elements[element]
            elevations = [mesh.nodes[node][2] for node in nodes]
            mid_height = (min(elevations) + max(elevations)) / 2
            zone = bisect_left(transf.MEGACOL_ZONE_TOPS, mid_height)
            children[zone, element_type if mixed_types else ""].append(element)

        for (zone, element_type), members in sorted(children.items()):
            if zone == len(transf.MEGACOL_ZONE_TOPS):
                suffix, label = "crown", "Crown"
            else:
                suffix, label = f"zone-{zone + 1:02}", f"Zone {zone + 1}"
            if mixed_types:
                type_id, type_name = TYPE_NAMES[element_type]
                suffix += f"-{type_id}"
                label += f" {type_name.lower()}"
            groups.append(record(f"{system}-{suffix}", label, system, "zone", members))
    return groups


def level_records(mesh):
    nodes_by_z = defaultdict(list)
    for node, (_, _, z) in mesh.nodes.items():
        nodes_by_z[z].append(node)
    elevations = sorted(mesh.nodes[master][2] for master in mesh.diaphragms)
    params = json.loads(geometry.PARAMS.read_text())
    assert (
        len(elevations) == 128 and elevations == geometry.floor_elevations(params)[1:]
    )
    return [
        {
            "id": f"L{index:03}",
            "name": f"Level {index}",
            "z": z,
            "nodes": tag_ranges(nodes_by_z[z]),
        }
        for index, z in enumerate(elevations, start=1)
    ]


def entry_script(original, steps, gravity_steps, settings):
    script, removed = re.subn(
        r"^recorder Node -file disp[xyz]\.txt -time -nodeRange 1 27220 -dof [123] disp;\n",
        "",
        original,
        flags=re.MULTILINE,
    )
    assert removed == 3, "Expected three whole-model displacement recorders"
    transient = settings["transient"]
    dt = Decimal(str(transient["DtAnalysis"]))
    end_time = format(steps * dt, "f")
    gravity_default = settings["gravity"]["steps"]
    for before, after in (
        (f"analyze {gravity_default}", f"analyze {gravity_steps}"),
        (f"set Nsteps {transient['Nsteps']}", f"set Nsteps {steps}"),
        (
            f"set TmaxAnalysis {transient['TmaxAnalysis']}",
            f"set TmaxAnalysis {end_time}",
        ),
    ):
        assert script.splitlines().count(before) == 1, (
            f"Missing benchmark line: {before}"
        )
        script = script.replace(f"\n{before}\n", f"\n{after}\n", 1)

    comments = [
        "# Strut GUI demonstration derived from dynamiccpu.tcl.",
        "# The GUI records displacements. The three whole-model displacement recorders are omitted.",
        f"# Transient analysis uses {steps} steps at dt = {dt} s.",
        f"# The transient fallback end time is {end_time} s.",
    ]
    if gravity_steps != gravity_default:
        comments.append(
            f"# Gravity uses {gravity_steps} steps with the benchmark load increment."
        )
    return "\n".join(comments) + "\n\n" + script


def generate(out_dir, steps, gravity_steps, command):
    mesh = geometry.generate()
    props = properties.load_props()
    geom = bundle.to_property_geometry(mesh, transf.generate_transf(mesh, props))
    generated = properties.generate_all(geom, props)
    files = properties.format_tcl_files(geom, generated)
    original = files.pop("dynamiccpu.tcl")
    assert "#unit: N, m, Pa" in original.splitlines()
    files["GMX.txt"] = bundle.ground_motion_text()
    files["megatall_gui.tcl"] = entry_script(
        original, steps, gravity_steps, props["dynamiccpu"]
    )
    systems = classify_systems(mesh, generated["hbeam"]["elems"])
    sidecar = {
        "schema": 1,
        "title": "Mega-tall building benchmark (Model1)",
        "source": "scripts/megatall_gui",
        "units": {"length": "m", "force": "N", "time": "s", "mass": "kg"},
        "groups": group_records(mesh, systems),
        "levels": level_records(mesh),
    }
    files["megatall_gui.strut.json"] = json.dumps(sidecar, separators=(",", ":")) + "\n"
    files["README.txt"] = (
        "Mega-tall building benchmark (Model1) for the Strut GUI\n\n"
        f"Generated from the repository root with:\n  {command}\n\n"
        "megatall_gui.tcl is the analysis entry script. The other six Tcl files hold\n"
        "the model and its loads. GMX.txt holds the synthetic ground motion.\n"
        "megatall_gui.strut.json records the structural groups, levels and units.\n\n"
        "From the repository root, start the GUI with:\n"
        f"  uv run prototypes/gui/serve.py {shlex.quote(str((out_dir / 'megatall_gui.tcl').resolve()))}\n"
        "Open the URL printed by the launcher and select megatall_gui.tcl.\n"
        "The prototype can open and run the model. Sidecar support is planned.\n"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = out_dir / name
        path.write_text(content, encoding="utf-8", newline="")
        print(f"Wrote {path} ({path.stat().st_size:,} bytes)")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--steps", type=positive_int, default=250)
    parser.add_argument("--gravity-steps", type=positive_int, default=10)
    args = parser.parse_args()
    command = shlex.join(
        ["uv", "run", "python", "-m", "scripts.megatall_gui", *sys.argv[1:]]
    )
    generate(args.out_dir, args.steps, args.gravity_steps, command)


if __name__ == "__main__":
    main()
