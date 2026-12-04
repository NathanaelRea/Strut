import numpy as np


def test_python_csbdi_section_response():
    import openseespy.opensees as reference
    import strut.opensees as actual

    def history(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0, 0)
        ops.node(2, 180, 0)
        ops.fix(1, 1, 1, 1)
        ops.section("Elastic", 1, 29000, 12, 400, 600, 0.8)
        ops.geomTransf("Linear", 1)
        ops.beamIntegration("Lobatto", 1, 1, 5)
        ops.element("forceBeamColumnCSBDI", 1, 1, 2, 1, 1, "-iter", 20, 1e-13)
        assert ops.getEleClassTags(1) == [77]
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, -480, 2, 0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormUnbalance", 1e-8, 50)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 0.2)
        ops.analysis("Static")
        rows = []
        for _ in range(5):
            assert ops.analyze(1) == 0
            rows.append(
                [
                    *ops.nodeDisp(2),
                    *ops.eleResponse(1, "section", 3, "force"),
                    *ops.eleResponse(1, "section", 3, "deformation"),
                ]
            )
        ops.wipe()
        return rows

    np.testing.assert_allclose(
        history(actual), history(reference), rtol=1e-7, atol=1e-10
    )
