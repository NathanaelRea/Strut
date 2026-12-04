if "ops" not in globals():
    import openseespy.opensees as ops


MATERIALS = {
    "Steel01": (50.0, 29000.0, 0.02),
    "Steel02": (50.0, 29000.0, 0.02),
    "ElasticPP": (29000.0, 0.0017),
    "Elastic": (29000.0,),
    "Concrete01": (-50.0, -0.002, -10.0, -0.008),
}

for kind in ("truss", "zeroLength"):
    for name, parameters in MATERIALS.items():
        ops.wipe()
        ndf = 2 if kind == "truss" else 3
        ops.model("basic", "-ndm", 2, "-ndf", ndf)
        ops.node(1, 0.0, 0.0)
        ops.node(2, 10.0 if kind == "truss" else 0.0, 0.0)
        ops.fix(1, *([1] * ndf))
        ops.fix(2, 0, *([1] * (ndf - 1)))
        ops.uniaxialMaterial(name, 11, *parameters)
        if kind == "truss":
            ops.element(kind, 1, 1, 2, 2.0, 11)
            ops.uniaxialMaterial("Elastic", 22, 1000.0)
            ops.element(kind, 2, 1, 2, 2.0, 22)
            responses = [("energy",)]
            selectors = [("material",), ("material", 1)]
        else:
            ops.uniaxialMaterial("Elastic", 22, 1000.0)
            ops.uniaxialMaterial("Elastic", 33, 2000.0)
            ops.element(
                kind,
                1,
                1,
                2,
                "-mat",
                11,
                22,
                33,
                "-dir",
                1,
                2,
                3,
                "-orient",
                4,
                3,
                0,
                -3,
                4,
                0,
            )
            responses = [
                (axis,)
                for axis in ("xaxis", "yaxis", "zaxis", "directions", "materials")
            ]
            selectors = [("material", 1), ("material", 2)]
        responses.extend(
            (*selector, quantity)
            for selector in selectors
            for quantity in ("energy", "Energy", "TempElong", "tempANDelong")
        )
        for index, response in enumerate(responses):
            ops.recorder(
                "Element", "-file", f"{kind}-{name}-{index}.out", "-ele", 1, *response
            )
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, -1.0, *([0.0] * (ndf - 1)))
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1e-10, 20)
        ops.algorithm("Newton")
        scale = 10.0 if kind == "truss" else 1.25
        ops.integrator("DisplacementControl", 2, 1, -0.0012 * scale)
        ops.analysis("Static")
        ops.analyze(3)
        for response in responses:
            ops.eleResponse(1, *response)
        ops.reset()
        ops.eleResponse(1, "material", 1, "energy")
        if kind == "truss":
            ops.eleResponse(1, "energy")

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
ops.node(1, 0.0, 0.0)
ops.node(2, 0.0, 0.0)
ops.fix(1, 1, 1)
ops.fix(2, 0, 1)
ops.mass(2, 1.0, 0.0)
ops.uniaxialMaterial("Elastic", 1, 200.0)
ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1, "-doRayleigh", 1)
ops.rayleigh(0.0, 0.01, 0.02, 0.03)
for name in ("rayleighForces", "dampingForces"):
    ops.recorder("Element", "-file", f"{name}.out", "-ele", 1, name)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, 100.0, 0.0)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-10, 20)
ops.algorithm("Newton")
ops.integrator("Newmark", 0.5, 0.25)
ops.analysis("Transient")
ops.analyze(3, 0.02)
ops.eleResponse(1, "rayleighForces")
ops.eleResponse(1, "dampingForces")
ops.wipe()
