import pytest

import openseespy.opensees as reference
import strut.opensees as native


def cantilever(ops, name, dimension):
    ops.wipe()
    feap = name == "fTruss"
    ndf = 2 if feap else (3 if dimension == 2 else 6)
    ops.model("basic", "-ndm", dimension, "-ndf", ndf)
    ops.node(1, *([0] * dimension))
    ops.node(2, *([3, 4] if dimension == 2 else [3, 4, 0]))
    # The free DOF at the first node also exercises FEAP's force-side projection.
    ops.fix(1, 1, 0, *([1] * (ndf - 2)))
    ops.fix(2, *([1] * ndf))
    if feap:
        ops.element(name, 11, 1, 2, 2, 500)
        ops.uniaxialMaterial("Elastic", 1, 800)
    elif dimension == 2:
        ops.geomTransf("Linear", 1)
        ops.element(name, 11, 1, 2, 2, 500, 0.2, 4, 4, 2, 1)
    else:
        ops.geomTransf("Linear", 1, 0, 0, 1)
        ops.element(name, 11, 1, 2, 2, 500, 200, 0.2, 0.2, 0.2, 4, 4, 2, 4, 4, 2, 1)
    identity = (ops.eleType(11), ops.getEleClassTags(11))
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(1, 0, 1, *([0] * (ndf - 2)))
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.integrator("LoadControl", 1)
    ops.test("NormUnbalance", 1e-10, 10)
    ops.algorithm("Newton")
    ops.analysis("Static")
    steps = []
    for _ in range(3):
        assert ops.analyze(1) == 0
        steps.append([ops.nodeDisp(1, 2), *ops.eleForce(11)])
    if feap:
        assert ops.eleResponse(11, "axialForce") == []
    return identity, steps


@pytest.mark.parametrize(
    "name,dimension", [("fTruss", 2), ("ModElasticBeam", 2), ("modElasticBeam", 3)]
)
def test_python_only_element_load_histories(name, dimension):
    expected_identity, expected = cantilever(reference, name, dimension)
    identity, actual = cantilever(native, name, dimension)
    assert identity == expected_identity
    assert expected[-1][0] > expected[0][0] > 0.0
    for row, target in zip(actual, expected, strict=True):
        assert row == pytest.approx(target, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize(
    ("kind", "fixture", "original"),
    [
        ("PML2DVISCOUS", "strut_parity_geo/pml2d_viscous_pimy_cyclic", "PMLVISCOUS"),
        ("PML3DVISCOUS", "strut_parity_geo/pml3d_drucker_prager_cyclic", "PML"),
        ("E_SFI_MVLEM", "strut_parity/elem_esfi_mvlem_3d_eave", "E_SFI_MVLEM_3D"),
    ],
)
def test_python_element_alias_constructs_released_class(kind, fixture, original):
    from pathlib import Path

    def value(word):
        try:
            return int(word)
        except ValueError:
            try:
                return float(word)
            except ValueError:
                return word

    def construct(ops):
        ops.wipe()
        path = Path(__file__).resolve().parents[1] / "fixtures" / (fixture + ".tcl")
        # The construction prefixes of these parity models consist of literals.
        for line in path.read_text().splitlines():
            words = line.split()
            if not words:
                continue
            command, *args = words
            if command in ("model", "node", "uniaxialMaterial", "nDMaterial"):
                getattr(ops, command)(*(value(word) for word in args))
            elif command == "element" and args[0] == original:
                ops.element(kind, *(value(word) for word in args[1:]))
                tag = int(args[1])
                return ops.eleType(tag), ops.getEleClassTags(tag), ops.eleNodes(tag)
        pytest.fail(f"missing {original} construction in {fixture}")

    assert construct(native) == construct(reference)
