from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from _opensees_subprocess import run_pinned_solve


def _snapshot(path):
    root = ElementTree.parse(path).getroot()
    assert root.tag == "OpenSees"
    assert root.attrib == {
        "{http://www.w3.org/2001/XMLSchema-instance}noNamespaceSchemaLocation": "http://OpenSees.berkeley.edu/xml-schema/xmlns/OpenSees.xsd"
    }
    columns = [
        (
            group.tag,
            group.attrib,
            [value.text for value in group.findall("ResponseType")],
        )
        for group in root
        if group.tag != "Data"
    ]
    data = root.find("Data")
    assert data is not None and data.text is not None
    rows = [
        list(map(float, line.split()))
        for line in data.text.splitlines()
        if line.strip()
    ]
    return columns, rows


def _record(ops, directory):
    directory = Path(directory)
    directory.mkdir()
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0, 0)
        ops.node(23, 2.3456789, 0.3456789)
        ops.fix(1, 1, 1, 1)
        ops.fix(23, 0, 1, 1)
        ops.uniaxialMaterial("Elastic", 1, 80)
        ops.element("truss", 47, 1, 23, 2, 1)
        ops.geomTransf("Linear", 1)
        ops.element("elasticBeamColumn", 51, 1, 23, 2, 90, 0.3, 1)
        specs = {
            "node & displacement": (
                "Node",
                "-time",
                "-node",
                23,
                1,
                "-dof",
                2,
                1,
                "disp",
            ),
            "reaction": ("Node", "-node", 1, "-dof", 1, "reaction"),
            "velocity": ("Node", "-node", 23, "-dof", 1, "vel"),
            "acceleration": ("Node", "-node", 23, "-dof", 1, "accel"),
            "elements": ("Element", "-time", "-ele", 51, 47, "force"),
            "local-force": ("Element", "-ele", 51, "localForce"),
            "basic-force": ("Element", "-ele", 51, "basicForce"),
            "beam-deformation": ("Element", "-ele", 51, "basicDeformation"),
            "truss-force": ("Element", "-ele", 47, "axialForce"),
            "truss-deformation": ("Element", "-ele", 47, "deformation"),
        }
        paths = {}
        for name, spec in specs.items():
            path = directory / (name + ".xml")
            paths[name] = path
            ops.recorder(spec[0], "-xml", str(path), "-precision", 10, *spec[1:])
            assert not path.exists()

        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(23, 1, 0, 0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1e-12, 20)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 0.5)
        ops.analysis("Static")
        assert ops.analyze(2) == 0
        assert all(path.read_bytes() == b"" for path in paths.values())
        ops.remove("recorders")
    finally:
        ops.wipe()


def test_python_xml_recorders_match_pinned_metadata_and_rows(tmp_path):
    import strut.opensees as strut

    pinned_dir = tmp_path / "pinned"
    native_dir = tmp_path / "strut"
    # The pinned wheel shares a force buffer between 3D and six-DOF 2D
    # trusses. Wipe does not clear the preceding model's Z force entries.
    run_pinned_solve(__file__, "_record", str(pinned_dir))
    _record(strut, native_dir)
    reference = {path.stem: _snapshot(path) for path in pinned_dir.glob("*.xml")}
    actual = {path.stem: _snapshot(path) for path in native_dir.glob("*.xml")}
    assert reference["node & displacement"][0][1] == (
        "NodeOutput",
        {"nodeTag": "23", "coord1": "2.3456789", "coord2": "0.3456789", "coord3": "0"},
        ["D2", "D1"],
    )
    assert [group[1]["eleType"] for group in reference["elements"][0][1:]] == [
        "ElasticBeam2d",
        "Truss",
    ]
    assert [row[0] for row in reference["elements"][1]] == [0.5, 1.0]
    assert [(row[-4], row[-1]) for row in reference["elements"][1]] == [(0.0, 0.0)] * 2
    assert actual.keys() == reference.keys()
    for name, (columns, rows) in reference.items():
        assert actual[name][0] == columns
        np.testing.assert_allclose(actual[name][1], rows, rtol=1e-9, atol=1e-12)


def test_python_xml_recorders_finalize_on_wipe(tmp_path):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def record(ops, path):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0, 0)
        ops.node(2, 1, 0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Elastic", 1, 100)
        ops.element("truss", 1, 1, 2, 1, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 10, 0)
        ops.recorder("Node", "-xml", str(path), "-time", "-node", 2, "-dof", 1, "disp")
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.algorithm("Linear")
        ops.integrator("LoadControl", 1)
        ops.analysis("Static")
        assert ops.analyze(1) == 0
        ops.wipe()
        return _snapshot(path)

    reference = record(pinned, tmp_path / "pinned.xml")
    actual = record(strut, tmp_path / "strut.xml")
    assert actual[0] == reference[0]
    np.testing.assert_allclose(actual[1], reference[1], rtol=1e-10, atol=1e-12)
