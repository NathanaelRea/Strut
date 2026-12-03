"""Elastic section derivatives of planar and spatial displacement-based beams."""

if "ops" not in globals():
    import openseespy.opensees as ops

for ndm, ndf, tip, orientation in (
    (2, 3, (4.0, 3.0), ()),
    (3, 6, (4.0, 3.0, 2.0), (0.0, 0.0, 1.0)),
):
    ops.wipe()
    ops.model("basic", "-ndm", ndm, "-ndf", ndf)
    ops.node(1, *([0.0] * ndm))
    ops.node(2, *tip)
    ops.fix(1, *([1] * ndf))
    ops.geomTransf("Linear", 1, *orientation)
    ops.section(
        "Elastic", 41, 200.0, 1.9, 0.9, *((1.2, 70.0, 0.65) if ndm == 3 else ())
    )
    ops.beamIntegration("Lobatto", 1, 41, 3)
    ops.element("dispBeamColumnWithSensitivity", 7, 1, 2, 1, 1, "-mass", 2.0, "-cMass")
    ops.getEleClassTags(7)
    ops.eleType(7)
    ops.parameter(1, "element", 7, "section", 41, "E")
    ops.parameter(2, "element", 7, "A")
    ops.parameter(3, "element", 7, "section", 41, "I" if ndm == 2 else "Iz")
    # The legacy command matches a section tag, so section identifier 1 selects nothing.
    ops.parameter(4, "element", 7, "section", 1, "E")
    ops.parameter(5, "element", 7, "rho")
    if ndm == 3:
        ops.parameter(6, "element", 7, "section", 41, "Iy")
        ops.parameter(7, "element", 7, "G")
        ops.parameter(8, "element", 7, "section", 41, "J")
    ops.timeSeries("Trig", 1, 0.0, 4.0, 1.0)
    ops.pattern("Plain", 1, 1)
    ops.load(2, *((2.0, 3.0, 0.7) if ndm == 2 else (2.0, 3.0, 4.0, 0.5, 0.6, 0.7)))
    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-12, 15)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.125)
    ops.analysis("Static")
    ops.sensitivityAlgorithm("-computeAtEachStep")
    for step in range(12):
        if step == 5:
            ops.updateParameter(1, 260.0)
        if step == 9:
            ops.sensitivityAlgorithm("-computeByCommand")
        if ops.analyze(1) != 0:
            raise RuntimeError("sensitivity beam failed to converge")
        if step >= 9:
            ops.computeGradients()
        ops.nodeDisp(2)
        for parameter in range(1, 6 if ndm == 2 else 9):
            for dof in range(1, ndf + 1):
                ops.sensNodeDisp(2, dof, parameter)

ops.wipe()
