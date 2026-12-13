"""A live portal-frame demo using the same engine interface."""

from math import dist, exp, sin, sqrt
from struct import pack
from time import monotonic

from ..domain import (
    Analyze,
    AnalyzeStart,
    CaptureLayouts,
    CaptureRow,
    Element,
    FieldLayout,
    Fixity,
    Frame,
    Geometry,
    Log,
    Model,
    ModelDetails,
    Progress,
    RunControl,
)


class Fake:
    name = "fake"
    memoize_inspection = True
    binary = None

    def version(self):
        return "0.1"

    def estimate_steps(self, script):
        return 600

    def inspect(self, script, count=0, cancel=None):
        if count:
            raise FileNotFoundError(
                "Mode computation is unavailable with the fake engine"
            )
        coords = [
            (4 * x, 4 * y, 3 * z) for z in range(3) for y in range(2) for x in range(3)
        ]
        pairs = []
        for i, (x, y, z) in enumerate(coords, 1):
            if z:
                pairs.append((i - 6, i))
                if x:
                    pairs.append((i - 1, i))
                if y:
                    pairs.append((i - 3, i))
        geometry = Geometry(
            3,
            list(range(1, len(coords) + 1)),
            [value for point in coords for value in point],
            [
                Element(i, "ElasticBeam3d", list(pair))
                for i, pair in enumerate(pairs, 1)
            ],
            [Fixity(i, [1, 2, 3, 4, 5, 6]) for i in range(1, 7)],
        )

        nodes = {
            tag: {
                "tag": tag,
                "ndf": 6,
                "coords": list(point),
                "fixed": [1, 2, 3, 4, 5, 6] if tag <= 6 else [],
                "mass": [0] * 6,
                "loads": [],
            }
            for tag, point in enumerate(coords, 1)
        }
        elements = {
            element.id: {
                "id": element.id,
                "type": element.type,
                "nodes": element.nodes,
                "length": dist(*(nodes[node]["coords"] for node in element.nodes)),
                "props": {},
            }
            for element in geometry.elements
        }
        return ModelDetails(
            geometry,
            {
                "ndf": 6,
                "elementTypes": {"ElasticBeam3d": len(elements)},
                "materials": 0,
                "sections": 0,
                "transforms": 0,
                "totalMass": [0] * 3,
                "bbox": [0, 0, 0, 8, 4, 6],
            },
            nodes,
            elements,
            {"materials": [], "sections": [], "transforms": []},
            {},
            metadata={
                "title": "Synthetic portal frame",
                "groups": [],
                "patterns": [],
                "timeSeries": [],
                "verticalAxis": 2,
                "levelSource": "synthetic",
                "levels": [
                    {
                        "id": f"L{z}",
                        "name": f"Level {z}",
                        "z": 3 * z,
                        "nodes": [[6 * z + 1, 6 * (z + 1)]],
                    }
                    for z in range(3)
                ],
            },
        )

    def layouts(self, model, capture):
        layouts = []
        beam_quantities = {
            "sectionForce": ["P", "Mz", "My", "T"],
            "sectionDeformation": ["axialStrain", "curvatureZ", "curvatureY", "twist"],
            "fiberStressStrain": ["stress", "strain"],
        }
        for key, option in capture.items():
            points = range(1, 4) if key in {"memberAxes", *beam_quantities} else [None]
            for point in points:
                if key == "nodeDisplacement":
                    tags = [(tag, ["ux", "uy", "uz"]) for tag in model.geometry.nodeIds]
                elif key in ("nodeVelocity", "nodeAcceleration"):
                    tags = [
                        (tag, [key[4].lower() + axis for axis in "xyz"])
                        for tag in model.geometry.nodeIds
                    ]
                elif key == "supportReaction":
                    tags = [
                        (fix.node, ["Fx", "Fy", "Fz", "Mx", "My", "Mz"])
                        for fix in model.geometry.fixed
                    ]
                elif key == "elementForce":
                    tags = [
                        (
                            ele.id,
                            [
                                f"{node}:{name}"
                                for node in range(len(ele.nodes))
                                for name in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
                            ],
                        )
                        for ele in model.geometry.elements
                    ]
                elif key == "memberForce":
                    tags = [
                        (
                            ele.id,
                            [
                                f"{end}:{name}"
                                for end in ("i", "j")
                                for name in ("N", "Vy", "Vz", "T", "My", "Mz")
                            ],
                        )
                        for ele in model.geometry.elements
                    ]
                elif key == "memberAxes":
                    tags = [(ele.id, list("xyz")) for ele in model.geometry.elements]
                elif key == "integrationPoints":
                    tags = [
                        (ele.id, ["1", "2", "3"]) for ele in model.geometry.elements
                    ]
                elif key in beam_quantities:
                    tags = [
                        (ele.id, beam_quantities[key])
                        for ele in model.geometry.elements
                    ]
                else:
                    continue
                entities = []
                width = 0
                for tag, components in tags:
                    if option.elements and not any(
                        low <= tag <= high for low, high in option.elements
                    ):
                        continue
                    entity = {
                        "id": tag,
                        "offset": width,
                        "width": len(components),
                        "components": components,
                    }
                    if key == "elementForce":
                        entity["nodes"] = model.elements[tag]["nodes"]
                    if point is not None:
                        entity["point"] = point
                    if key == "fiberStressStrain":
                        entity["fibers"] = [[-0.1, 0], [0.1, 0]]
                        entity["width"] *= 2
                    entities.append(entity)
                    width += entity["width"]
                if width:
                    layouts.append(
                        FieldLayout(
                            key if point is None else f"{key}.{point}",
                            key,
                            width,
                            entities,
                            option,
                        )
                    )
        return layouts

    def run(self, script, workdir, emit, cancel, threads, capture):
        checkpoint = (
            cancel.checkpoint if isinstance(cancel, RunControl) else cancel.is_set
        )
        if checkpoint():
            return -1
        details = self.inspect(script)
        geometry = details.geometry
        emit(Log("stdout", f"Building portal frame for {script.name}"))
        emit(Model(geometry, details=details))
        layouts = self.layouts(details, capture)
        emit(CaptureLayouts(layouts))
        emit(Log("stdout", "Starting sway analysis"))
        steps = 600
        command = f"analyze {steps} 0.05"
        emit(AnalyzeStart(1, command, steps))
        started = last_report = monotonic()
        time = 0.0
        with (workdir / "sway.out").open("w") as output:
            for index in range(steps):
                if cancel.wait(1 / 30) or checkpoint():
                    return -1
                time = (index + 1) * 0.05
                amplitude = 0.1 * exp(-time) * sin(10 * time)
                disp = [
                    value
                    for z in geometry.coords[2::3]
                    for value in (amplitude * z / 6, amplitude * z / 12, 0.0)
                ]
                output.write(f"{time:.6g} {amplitude:.6g}\n")
                output.flush()
                emit(
                    Frame(time, pack(f"<{len(disp)}f", *disp), (-100 * amplitude, 0, 0))
                )
                for layout in layouts:
                    if layout.id == "nodeDisplacement":
                        values = disp
                    elif layout.quantity == "memberAxes":
                        axis = int(layout.id[-1]) - 1
                        values = [
                            value
                            for entity in layout.entities
                            for value in member_axes(details, entity["id"])[axis]
                        ]
                    elif layout.quantity == "integrationPoints":
                        values = [
                            ratio * details.elements[entity["id"]]["length"]
                            for entity in layout.entities
                            for ratio in (0, 0.5, 1)
                        ]
                    else:
                        values = [
                            amplitude * (component + 1) * entity["id"]
                            for entity in layout.entities
                            for component in range(entity["width"])
                        ]
                    emit(
                        CaptureRow(
                            layout.id, index, time, pack(f"<{len(values)}f", *values)
                        )
                    )
                now = monotonic()
                if now - last_report >= 0.25:
                    emit(
                        Progress(
                            1,
                            index + 1,
                            steps,
                            time,
                            index + 1,
                            (index + 1) / (now - started),
                        )
                    )
                    last_report = now
        emit(Analyze(1, command, 0, time, steps))
        emit(Log("stdout", "Analysis complete"))
        return 0


def member_axes(model, tag):
    element = model.elements[tag]
    a, b = (model.nodes[node]["coords"] for node in element["nodes"])
    x = [(end - start) / element["length"] for start, end in zip(a, b, strict=True)]
    y = [-x[1], x[0], 0] if abs(x[2]) < 0.9 else [0, 1, 0]
    scale = sqrt(sum(value * value for value in y))
    y = [value / scale for value in y]
    z = [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ]
    return x, y, z
