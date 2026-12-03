import json

import pytest

from strut import opensees as ops


def test_print_model_json_metadata_and_native_geometry(tmp_path):
    pinned = pytest.importorskip("openseespy.opensees")

    def run(module, basename):
        module.wipe()
        module.model("basic", "-ndm", 2, "-ndf", 3)
        module.node(7, 0.0, 0.0)
        module.node(2, 4.0, 0.0, "-mass", 2.0, 0.0, 1.0)
        module.node(5, 5.0, 1.0)
        module.uniaxialMaterial("Elastic", 9, 1000.0, 4.0, 999.0)
        module.uniaxialMaterial("Steel01", 6, 40.0, 30000.0, 0.01)
        module.uniaxialMaterial("Concrete01", 4, -5.0, -0.002, -1.0, -0.005)
        module.uniaxialMaterial("Steel02", 8, 40.0, 30000.0, 0.01)
        module.uniaxialMaterial("ElasticPP", 10, 300.0, 0.01, -0.02, 0.002)
        module.uniaxialMaterial(
            "Concrete02", 12, -5.0, -0.002, -1.0, -0.005, 0.1, 1.0, 400
        )
        module.nDMaterial("ElasticIsotropic3D", 13, 400.0, 0.25, 2.1)
        module.section("Elastic", 11, 1000.0, 2.0, 3.0)
        module.geomTransf("Linear", 18)
        module.geomTransf("PDelta", 19, "-jntOffset", 0.1, 0.2, 0.3, 0.4)
        module.element("truss", 20, 7, 2, 3.0, 9, "-rho", 1.25, "-cMass", 1)
        module.element("elasticBeamColumn", 4, 2, 5, 2.0, 1000.0, 3.0, 18, "-mass", 2.0)
        module.defaultUnits("-force", "kN", "-length", "m", "-time", "sec")
        assert (
            module.metaData(
                "-Title",
                "Beam",
                "-contact",
                "Engineering",
                "-DESCRIPTION",
                "instrumented beam",
                "-modelType",
                "frame",
                "-loadingType",
                "gravity",
                "-loadingType",
                "cyclic",
            )
            is None
        )
        path = tmp_path / basename
        path.write_text("obsolete\n")
        assert module.printModel("-JSON", "-file", str(path)) is None
        raw = path.read_text()
        assert raw.index('"type": "gravity"') < raw.index('"type": "cyclic"')
        active = json.loads(raw)["StructuralAnalysisModel"]
        module.remove("element", 20)
        module.remove("node", 7)
        module.printModel("JSON", "file", str(path))
        reduced = json.loads(path.read_text())["StructuralAnalysisModel"]
        module.wipe()
        module.printModel("-JSON", "-file", str(path))
        empty = json.loads(path.read_text())["StructuralAnalysisModel"]
        return active, reduced, empty

    expected = run(pinned, "pinned.json")
    assert expected[0]["geometry"]["nodes"][0]["mass"] == [2, 0, 1]
    assert expected[0]["geometry"]["elements"][0]["crdTransformation"] == "18"
    assert expected[0]["properties"]["uniaxialMaterials"][1]["E"] == 30000
    assert len(expected[1]["geometry"]["elements"]) == 1
    assert expected[2]["description"] == "instrumented beam"
    assert expected[2]["units"]["temperature"] == "N/A"
    assert expected[2]["geometry"] == {"nodes": [], "elements": []}
    assert run(ops, "native.json") == expected


def test_print_model_text_selection_and_append(tmp_path, capsys):
    pinned = pytest.importorskip("openseespy.opensees")

    def run(module, name):
        module.wipe()
        module.model("basic", "-ndm", 2, "-ndf", 2)
        module.node(7, 0.0, 0.0)
        module.node(2, 4.0, 0.0)
        module.fix(7, 1, 1)
        module.fix(2, 0, 1)
        module.uniaxialMaterial("Elastic", 9, 1000.0)
        module.element("truss", 20, 7, 2, 3.0, 9, "-rho", 1.25, "-cMass", 1)
        module.timeSeries("Linear", 1)
        module.pattern("Plain", 1, 1)
        module.load(2, 6.0, 0.0)
        module.constraints("Plain")
        module.numberer("Plain")
        module.system("BandGeneral")
        module.algorithm("Newton")
        module.integrator("LoadControl", 0.5)
        module.analysis("Static")
        assert module.analyze(1) == 0
        path = tmp_path / name
        path.write_text("append marker\n")
        assert module.printModel("-file", str(path), "node", "-flag", 0, 2) is None
        assert module.printModel("-file", str(path), "ele", "-flag", 1, 20) is None
        text = path.read_text()
        assert text.startswith("append marker\n")
        assert "Node: 7" not in text
        assert "Node: 2" in text
        assert "Disps: 0.004 0" in text
        assert "unbalanced Load: 3 0" in text
        assert "20  0.001  3" in text
        assert module.printModel() is None
        assert "Current Time: 0.5" in capsys.readouterr().err
        assert module.printModel("-JSON") is None
        assert not capsys.readouterr().err
        assert module.printModel(str(tmp_path / "ignored.txt")) is None
        assert not (tmp_path / "ignored.txt").exists()
        with pytest.raises(Exception):
            module.printModel("-file", str(tmp_path / "filtered.txt"), "node", 2)
        module.wipe()

    run(pinned, "pinned.txt")
    run(ops, "native.txt")
