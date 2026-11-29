from pathlib import Path

import pytest

from test_tcl_to_strut import tcl_to_strut

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "strut_parity"


def test_plasticity_bearing_materials_and_options(tmp_path):
    source = (FIXTURES / "elem_elastomeric_plasticity_2d.tcl").read_text()
    path = tmp_path / "plasticity.tcl"
    path.write_text(
        source.replace("-shearDist 0.32", "-shearDist 0.32 -mass 2 -doRayleigh")
    )
    bearing = tcl_to_strut.convert_tcl_to_case(path, REPO_ROOT)["elements"][0]
    assert bearing["materials"] == [1, 2]
    assert bearing["orient"] == {"x": [0.0, 1.0, 0.0], "y": [-1.0, 0.0, 0.0]}
    assert bearing["shearDist"] == [0.32]
    assert bearing["mass"] == 2.0
    assert bearing["doRayleigh"] is True

    path.write_text(source.replace("-shearDist 0.32", "-iter 25 1e-12"))
    with pytest.raises(
        tcl_to_strut.TclToStrutError,
        match="unsupported elastomericBearingPlasticity option",
    ):
        tcl_to_strut.convert_tcl_to_case(path, REPO_ROOT)


def test_bearing_transient_friction_model_definitions():
    case = tcl_to_strut.convert_tcl_to_case(
        FIXTURES / "elem_flat_slider_2d_uniform.tcl", REPO_ROOT
    )
    models = case["friction_models"]
    assert [model["type"] for model in models] == [
        "Coulomb",
        "VelDependent",
        "VelPressureDep",
        "VelNormalFrcDep",
        "VelDepMultiLinear",
    ]
    assert models[2] == {
        "id": 3,
        "type": "VelPressureDep",
        "muSlow": 0.035,
        "muFast0": 0.12,
        "A": 0.07,
        "deltaMu": 0.045,
        "alpha": 0.0002,
        "transRate": 8.0,
    }
    assert models[4]["velocities"] == [0.0, 0.08, 0.3, 1.5]
    assert models[4]["coefficients"] == [0.025, 0.07, 0.08, 0.095]
    assert [element["friction_model"] for element in case["elements"][:5]] == list(
        range(1, 6)
    )
    assert case["elements"][0]["mass"] == 0.2
    assert case["elements"][0]["doRayleigh"] is True
    assert any(
        recorder["type"] == "element_deformation" for recorder in case["recorders"]
    )


def test_single_fp_bearing_material_and_orientation_order():
    case = tcl_to_strut.convert_tcl_to_case(
        FIXTURES / "elem_single_fp_3d.tcl", REPO_ROOT
    )
    bearing = case["elements"][0]
    assert bearing["materials"] == [1, 3, 4, 2]
    assert bearing["orient"] == {"x": [0.0, 0.0, 1.0], "y": [0.8, 0.6, 0.0]}
    assert bearing["shearDist"] == [0.32]
    assert bearing["Reff"] == 2.6
    assert bearing["inclVertDisp"] is True
    assert bearing["maxIter"] == 40
    assert bearing["tol"] == 2.0e-13


def test_planar_single_fp_bearing_reports_unsupported_shear_distance(tmp_path):
    source = (FIXTURES / "elem_single_fp_2d.tcl").read_text()
    path = tmp_path / "planar_single_fp.tcl"
    path.write_text(source.replace("-iter 40", "-shearDist 0.32 -iter 40"))
    with pytest.raises(
        tcl_to_strut.TclToStrutError,
        match="unsupported 2D singleFPBearing option `-shearDist`",
    ):
        tcl_to_strut.convert_tcl_to_case(path, REPO_ROOT)


@pytest.mark.parametrize(
    ("ndm", "materials"), [(2, [1, 6, 2]), (3, [1, 6, 7, 3, 4, 2])]
)
def test_rj_watson_bearing_shear_materials(ndm, materials, tmp_path):
    source = FIXTURES / f"elem_rj_watson_{ndm}d.tcl"
    bearing = tcl_to_strut.convert_tcl_to_case(source, REPO_ROOT)["elements"][0]
    assert bearing["materials"] == materials
    assert bearing["friction_model"] == 1
    assert bearing["kFactUplift"] == 1.0e-10

    invalid = tmp_path / "rj_watson.tcl"
    invalid.write_text(source.read_text().replace("-Vy 6", "-bad 6"))
    with pytest.raises(
        tcl_to_strut.TclToStrutError, match="unsupported RJWatsonEqsBearing option"
    ):
        tcl_to_strut.convert_tcl_to_case(invalid, REPO_ROOT)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "-iter 40 2.0e-13",
            "-iter 40",
            "singleFPBearing -iter expects maxIter and tol",
        ),
        ("-inclVertDisp", "-unexpected", "unsupported singleFPBearing option"),
        ("-P 1 -T 3", "-P 1 -My 3", "duplicate singleFPBearing option"),
        ("1 2 1 2.6", "1 2 8 2.6", "frictionModel 8 not found"),
        ("-My 4", "-My 99", "material 99 not found"),
        ("0.8 0.6 0.0", "0.8", "invalid singleFPBearing -orient vector count"),
    ],
)
def test_bearing_reports_unsupported_arguments(tmp_path, old, new, message):
    source = (FIXTURES / "elem_single_fp_3d.tcl").read_text()
    assert old in source
    path = tmp_path / "invalid_bearing.tcl"
    path.write_text(source.replace(old, new, 1))
    with pytest.raises(tcl_to_strut.TclToStrutError, match=message):
        tcl_to_strut.convert_tcl_to_case(path, REPO_ROOT)


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("VelDepMultiLinear 6 -vel 0 0 -frn .03 .04", "strictly increasing"),
        ("VelDepMultiLinear 6 -vel 0 1 -frn .03", "2 to 64 pairs"),
        ("Coulomb 6 -0.04", "positive coefficients"),
        ("Coulomb 1 0.05", "duplicate frictionModel tag 1"),
        ("VelDependent 6 .04 .06 -2", "invalid VelDependent"),
        ("VelNormalFrcDep 6 .04 1.1 .06 0.9 1 0 0 2", "invalid VelNormalFrcDep"),
    ],
)
def test_friction_model_reports_invalid_arguments(tmp_path, command, message):
    source = (FIXTURES / "elem_flat_slider_2d_uniform.tcl").read_text()
    source = source.replace(
        "frictionModel VelDependent",
        f"frictionModel {command}\nfrictionModel VelDependent",
        1,
    )
    path = tmp_path / "invalid_friction_model.tcl"
    path.write_text(source)
    with pytest.raises(tcl_to_strut.TclToStrutError, match=message):
        tcl_to_strut.convert_tcl_to_case(path, REPO_ROOT)


def test_triple_friction_pendulum_positional_order():
    source = (
        REPO_ROOT
        / "tests/fixtures/strut_parity/elem_triple_friction_pendulum_cyclic.tcl"
    )
    bearing = tcl_to_strut.convert_tcl_to_case(source, REPO_ROOT)["elements"][0]
    assert bearing["materials"] == [1, 2, 2, 2]
    assert bearing["friction_models"] == [1, 2, 3]
    assert bearing["effective_lengths"] == [0.35, 1.55, 2.6]
    assert bearing["displacement_limits"] == [0.02, 0.065, 0.12]
    assert bearing["weight"] == 300
    assert bearing["uy"] == 0.001
    assert bearing["kvt"] == 0.01
    assert bearing["minFv"] == 0.03
    assert bearing["tol"] == 1e-9


@pytest.mark.parametrize(
    "old,new,message",
    [
        ("0.001 0.01", "-uy 0.001 0.01", "expects tag iNode"),
        ("1 2 3 1 2 2 2", "1 2 30 1 2 2 2", "frictionModel 30 not found"),
    ],
)
def test_triple_friction_pendulum_invalid_arguments(tmp_path, old, new, message):
    source = (
        REPO_ROOT
        / "tests/fixtures/strut_parity/elem_triple_friction_pendulum_cyclic.tcl"
    )
    path = tmp_path / "invalid_triple_pendulum.tcl"
    path.write_text(source.read_text().replace(old, new))
    with pytest.raises(tcl_to_strut.TclToStrutError, match=message):
        tcl_to_strut.convert_tcl_to_case(path, REPO_ROOT)


@pytest.mark.parametrize(
    "kind,fixture",
    [
        ("ElastomericX", "elem_elastomeric_x_cyclic.tcl"),
        ("LeadRubberX", "elem_lead_rubber_x_uniform.tcl"),
        ("HDR", "elem_hdr_cyclic.tcl"),
    ],
)
def test_rubber_bearing_factory_order(kind, fixture):
    element = tcl_to_strut.convert_tcl_to_case(FIXTURES / fixture, REPO_ROOT)[
        "elements"
    ][0]
    assert element["type"] == kind
    assert element["orient"] == {"x": [0.0, 0.0, 1.0], "y": [-0.9, -0.4, 0.0]}
    assert [element[key] for key in ("D1", "D2", "ts", "tr", "n", "tc")] == [
        0.075,
        0.56,
        0.0027,
        0.008,
        15.0,
        0.015,
    ]
    assert element["shearDist"] == [0.4]
    if kind == "HDR":
        assert [element[key] for key in ("a1", "b2", "c4")] == [800.0, 160.0, 0.35]
    else:
        for flag in (
            "cavitation",
            "buckling",
            "shear_stiffness_variation",
            "vertical_stiffness_variation",
        ):
            assert element[flag] is True
    if kind == "LeadRubberX":
        assert element["lead_heating"] is True
        assert element["lead_density"] == 11200.0
        assert element["steel_diffusivity"] == 1.41e-5


def test_rubber_bearing_rejects_partial_orientation(tmp_path):
    path = tmp_path / "partial_orientation.tcl"
    path.write_text(
        "model basic -ndm 3 -ndf 6\n"
        "node 1 0 0 0\nnode 2 0 0 0.3\n"
        "element ElastomericX 1 1 2 70 0.125 600 1600000 0.075 0.56 0.0027 0.008 15 0 0 1\n"
    )
    with pytest.raises(
        tcl_to_strut.TclToStrutError, match="six orientation components"
    ):
        tcl_to_strut.convert_tcl_to_case(path, REPO_ROOT)


def test_multi_fp_2d_factory_forms():
    elements = tcl_to_strut.convert_tcl_to_case(
        FIXTURES / "elem_multi_fp_2d_cyclic.tcl", REPO_ROOT
    )["elements"]
    triple, materials = elements
    assert triple["type"] == materials["type"] == "MultiFP2d"
    assert triple["radii"] == [1, 2, 3]
    assert triple["friction_coefficients"] == [0.02, 0.04, 0.06]
    assert triple["vertical_stiffness"] == 20000
    assert materials["materials"] == [1, 2]
    assert triple["weight"] == materials["weight"] == 300


def test_multi_fp_2d_rejects_unknown_material(tmp_path):
    path = tmp_path / "invalid_multi_fp.tcl"
    path.write_text(
        "model basic -ndm 2 -ndf 2\n"
        "node 1 0 0\nnode 2 0 0.4\n"
        "uniaxialMaterial ENT 1 25000\n"
        "element MultiFP2d 1 1 2 -material 2 1 300\n"
    )
    with pytest.raises(
        tcl_to_strut.TclToStrutError, match="MultiFP2d material 2 not found"
    ):
        tcl_to_strut.convert_tcl_to_case(path, REPO_ROOT)
