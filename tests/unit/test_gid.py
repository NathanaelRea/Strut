import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def _model(ops):
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    ops.node(8, -1.2345678e-7, 0)
    ops.node(3, 1.23456789, 0)
    ops.node(4, 1, 1)
    ops.uniaxialMaterial("Elastic", 1, 10)
    ops.element("truss", 3, 8, 3, 1, 1)
    ops.nDMaterial("ElasticIsotropic", 1, 100, 0.2)
    ops.element("tri31", 2, 3, 4, 8, 1, "PlaneStress", 1)


def test_python_gid(tmp_path):
    import openseespy.opensees as pinned
    import strut.opensees as actual

    def export(ops):
        path = tmp_path / "model.msh"
        _model(ops)
        try:
            ops.printGID(str(path), "-eleRange", 2, 2)
            ops.printGID(str(path), "-append")
            return path.read_bytes()
        finally:
            ops.wipe()

    expected = export(pinned)
    assert expected.count(b'MESH "2NMESH"') == 2
    assert expected.count(b"3\t\t8\t3\t\n") == 1
    assert export(actual) == expected


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_gid(tmp_path, mode):
    mesh = tmp_path / "geometry.msh"
    script = tmp_path / "gid.tcl"
    script.write_text(f"""wipe
model BasicBuilder -ndm 2 -ndf 2
node 4 2.345678 0
node 1 0 0
uniaxialMaterial Elastic 1 100
element truss 9 1 4 1 1
printGID {{{mesh}}}
printGID {{{mesh}}} -append -eleRange 1 8
""")
    subprocess.run([opensees_executable(), script], check=True)
    expected = mesh.read_bytes()
    assert expected.count(b"End elements") == 2
    mesh.unlink()
    subprocess.run(
        [find_solver(ROOT), mode, script, "--output", tmp_path / "native"], check=True
    )
    assert mesh.read_bytes() == expected


@pytest.mark.parametrize("nd_first", [False, True])
def test_shared_material_tag_namespaces(tmp_path, nd_first):
    import json

    import openseespy.opensees as pinned
    import strut.opensees as actual

    def run(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            for tag, x, y in [
                (1, 0, 0),
                (2, 1, 0),
                (3, 3, 0),
                (4, 4, 0),
                (5, 4, 1),
                (6, 3, 1),
            ]:
                ops.node(tag, x, y)
            if nd_first:
                ops.nDMaterial("ElasticIsotropic", 1, 100, 0.2)
                ops.uniaxialMaterial("Elastic", 1, 10)
            else:
                ops.uniaxialMaterial("Elastic", 1, 10)
                ops.nDMaterial("ElasticIsotropic", 1, 100, 0.2)
            path = tmp_path / "material-tags.json"
            ops.printModel("-JSON", "-file", str(path))
            model = json.loads(path.read_text())["StructuralAnalysisModel"]
            properties = model["properties"]
            elastic = [
                next(entry for entry in properties[kind] if entry["name"] == "1")
                for kind in ("uniaxialMaterials", "ndMaterials")
            ]
            ops.uniaxialMaterial("Parallel", 2, 1, "-factors", 2.0)
            ops.nDMaterial("PlaneStrain", 2, 1)
            ops.element("truss", 1, 1, 2, 1, 2)
            ops.element("SSPquad", 2, 3, 4, 5, 6, 2, "PlaneStrain", 1)
            ops.fix(1, 1, 1)
            ops.fix(2, 0, 1)
            ops.fix(3, 1, 1)
            ops.fix(4, 0, 1)
            ops.fix(5, 0, 1)
            ops.fix(6, 1, 1)
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            for tag in (2, 4, 5):
                ops.load(tag, 2.0, 0.0)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 1)
            ops.analysis("Static")
            assert ops.analyze(1) == 0
            return [ops.nodeDisp(node, 1) for node in (2, 4, 5)], elastic
        finally:
            ops.wipe()

    expected_displacements, expected_materials = run(pinned)
    assert expected_displacements == pytest.approx([0.1, 0.036, 0.036])
    assert [entry.get("E", entry.get("Epos")) for entry in expected_materials] == [
        10,
        100,
    ]
    displacements, materials = run(actual)
    assert displacements == pytest.approx(expected_displacements)
    assert materials == expected_materials
