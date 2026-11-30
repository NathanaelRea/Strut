"""Compare element forms against the Python Tcl converter."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from report_native_tcl import (
    ROOT,
    assert_case_input_matches,
    assert_interactive_matches,
    staged_case,
)
from solver_runner import find_solver


@pytest.mark.parametrize(
    ("dimension", "element"),
    [
        (2, "forceBeamColumn 2 1 2 3 1 1"),
        (2, "dispBeamColumnThermal 2 1 2 1 {Legendre 1 3}"),
        (2, "nonlinearBeamColumn 2 1 2 3 1 1"),
        (2, "dispBeamColumn 2 1 2 3 1 1 5 -cMass -lMass"),
        (2, "forceBeamColumn 2 1 2 1 {Lobatto 1 4} -mass 0.7"),
        (2, "dispBeamColumn 2 1 2 1 Radau 1 3 -cMass"),
        (2, "forceBeamColumnCBDI 2 1 2 3 1 1 -iter 14 1e-9"),
        (2, "forceBeamColumnCBDI 2 1 2 3 1 1"),
        (2, "elasticBeamColumn 2 1 2 2 10000 0.5 1 -iter 12 1e-10"),
        (3, "elasticBeamColumn 2 1 2 1 1 -mass 2 -cMass"),
        (3, "forceBeamColumn 2 1 2 1 {Legendre 1 3}"),
        (3, "dispBeamColumn 2 1 2 3 1 1"),
        (3, "forceBeamColumnCBDI 2 1 2 3 1 1 -iter 14 1e-9"),
    ],
)
def test_native_beam_input(tmp_path, dimension, element):
    extra_coordinate = " 0" if dimension == 3 else ""
    extra_dofs = " 0 0 0" if dimension == 3 else ""
    orientation = " 0 0 1" if dimension == 3 else ""
    properties = "2 10000 4000 0.5 0.3 0.5" if dimension == 3 else "2 10000 0.5"
    entry = tmp_path / "model.tcl"
    entry.write_text(
        f"""
model basic -ndm {dimension}
node 1 0 0{extra_coordinate}
node 2 1 0{extra_coordinate}
fix 1 1 1 1{" 1 1 1" if dimension == 3 else ""}
geomTransf Linear 1{orientation}
element elasticBeamColumn 1 1 2 {properties} 1
element {element}
timeSeries Linear 1
pattern Plain 1 1 {{load 2 0 1 0{extra_dofs}}}
integrator LoadControl 1
analysis Static
analyze 1
"""
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize(
    "commands",
    [
        "element Truss 2 1 2 2 1",
        "element CorotTruss 2 1 2 2 1",
        "element truss 2 1 2 1",
        "element corotTruss 2 1 2 1",
        "element zeroLength 2 1 2 -mat 1 -dir 1",
        "element zeroLength 2 1 2 -mat 1 1 -dof 1 2 -orient 1 0 0 -doRayleigh 1",
        "element zeroLength 2 1 2 -mat 1 -dir 1 -orient 1 0 0 0 2 0 -doRayleigh",
        "element zeroLength 2 1 2 -mat 1 -dir 1 -dampMats 1",
        "element zeroLength 2 1 2 -mat 1 -dir 1 -damp 3 -doRayleigh 0",
        "element zeroLengthSection 2 1 2 1",
        "element zeroLengthSection 2 1 2 1 -orient .8 .6 0 -.6 .8 0 -doRayleigh 1",
        "element CoupledZeroLength 2 1 2 1 2 1",
        "element CoupledZeroLength 2 1 2 1 2 1 1",
        "element twoNodeLink 2 1 2 -mat 1 -dir 1",
        "element twoNodeLink 2 1 2 -mat 1 1 -dof 1 2 -orient 1 0 0 -pDelta .1 .2 -shearDist .3 -doRayleigh -mass .4",
        "element twoNodeLink 2 1 2 -mat 1 -dir 1 -orient 1 0 0 0 1 0",
        "frictionModel Coulomb 1 .2",
        "frictionModel Constant 1 .2",
        "frictionModel VelDependent 1 .1 .2 3",
        "frictionModel VDependent 1 .1 .2 3",
        "frictionModel VelPressureDep 1 .1 .2 3 .01 .02 4",
        "frictionModel VPDependent 1 .1 .2 3 .01 .02 4",
        "frictionModel VelNormalFrcDep 1 .1 1 .2 .9 1 2 3 4",
        "frictionModel VNDependent 1 .1 1 .2 .9 1 2 3 4",
        "frictionModel VelDepMultiLinear 1 -vel 0 1 2 -frn .1 .2 .3",
        "frictionModel VDependentMultiLinear 1 -vel 0 1 -frn .1 .2",
    ],
)
def test_native_planar_element_input(tmp_path, commands):
    compare_input(
        tmp_path,
        f"""
model basic -ndm 2
node 1 0 0
node 2 1 0
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 2 10000 .5 1
{commands}
timeSeries Linear 1
pattern Plain 1 1 {{load 2 0 1 0}}
integrator LoadControl 1
analysis Static
analyze 1
""",
    )


def compare_input(tmp_path, script):
    entry = tmp_path / "model.tcl"
    entry.write_text(script)
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize(
    ("dimension", "options"),
    [
        (2, "flatSliderBearing 2 1 2 1 100 -P 1 -Mz 1"),
        (
            2,
            "MultiFP2d 2 1 2 -triple 1 2 3 .1 .15 .2 .3 .4 .5 .1 .1 .1 .02 .04 .06 20000 300",
        ),
        (2, "MultiFPB2d 2 1 2 -material 1 1 300"),
        (
            3,
            "TripleFrictionPendulum 2 1 2 1 1 1 1 1 1 1 .35 1.55 2.6 .02 .065 .12 300 .001 .01 .03 1e-9",
        ),
        (3, "ElastomericX 2 1 2 70 .125 600 1600000 .075 .56 .0027 .008 15"),
        (
            3,
            "ElastomericX 2 1 2 70 .125 600 1600000 .075 .56 .0027 .008 15 0 0 1 -.9 -.4 0 10 .5 1 .4 .2 .3 .015 1 1 1 1",
        ),
        (3, "LeadRubberX 2 1 2 70000 .125 600000 1600000000 .075 .56 .0027 .008 15"),
        (
            3,
            "LeadRubberX 2 1 2 70000 .125 600000 1600000000 .075 .56 .0027 .008 15 0 0 1 -.9 -.4 0 10 .5 1 .4 200 300 .015 11200 130 50 1.41e-5 1 1 1 1 1",
        ),
        (
            3,
            "HDR 2 1 2 600 1600000 .075 .56 .0027 .008 15 800 600 400 62 160 50 .33 .18 .86 .35",
        ),
        (
            3,
            "HDR 2 1 2 600 1600000 .075 .56 .0027 .008 15 800 600 400 62 160 50 .33 .18 .86 .35 0 0 1 -.9 -.4 0 10 .5 1 .4 .2 .015",
        ),
        (
            3,
            "twoNodeLink 2 1 2 -mat 1 -dir 1 -orient 0 1 0 -pDelta .1 .2 .3 .4 -shearDist .1 .2",
        ),
        (3, "zeroLength 2 1 2 -mat 1 -dir 1 -orient 1 0 0 0 1 0"),
        (
            2,
            "flatSliderBearing 2 1 2 1 100 -P 1 -Mz 1 -orient 1 0 0 0 1 0 -shearDist .3 -mass .4 -iter 20 1e-10 -doRayleigh",
        ),
        (2, "singleFPBearing 2 1 2 1 5 100 -P 1 -Mz 1 -kFactUplift .01 -inclVertDisp"),
        (2, "RJWatsonEqsBearing 2 1 2 1 100 -P 1 -Vy 1 -Mz 1"),
        (2, "elastomericBearingPlasticity 2 1 2 100 2 .1 .2 2 -P 1 -Mz 1"),
        (
            2,
            "elastomericBearingBoucWen 2 1 2 100 2 .1 .2 2 1 .4 .6 -P 1 -Mz 1 -iter 20 1e-10",
        ),
        (3, "flatSliderBearing 2 1 2 1 100 -P 1 -T 1 -My 1 -Mz 1 -orient 0 1 0"),
        (3, "singleFPBearing 2 1 2 1 5 100 -P 1 -T 1 -My 1 -Mz 1 -shearDist .3"),
        (
            3,
            "RJWatsonEqsBearing 2 1 2 1 100 -P 1 -Vy 1 -Vz 1 -T 1 -My 1 -Mz 1 -kFactUplift .001",
        ),
        (3, "elastomericBearingPlasticity 2 1 2 100 2 .1 .2 2 -P 1 -T 1 -My 1 -Mz 1"),
        (
            3,
            "elastomericBearingBoucWen 2 1 2 100 2 .1 .2 2 1 .4 .6 -P 1 -T 1 -My 1 -Mz 1",
        ),
    ],
)
def test_native_bearing_input(tmp_path, dimension, options):
    coord = " 0" if dimension == 3 else ""
    dofs = " 0 0 0" if dimension == 3 else ""
    fix = " 1 1 1" if dimension == 3 else ""
    compare_input(
        tmp_path,
        f"""
model basic -ndm {dimension}
node 1 0 0{coord}
node 2 1 0{coord}
fix 1 1 1 1{fix}
uniaxialMaterial Elastic 1 100
frictionModel VDependent 1 .1 .2 3
element {options}
timeSeries Linear 1
pattern Plain 1 1 {{load 2 0 1 0{dofs}}}
integrator LoadControl 1
analysis Static
analyze 1
""",
    )


@pytest.mark.parametrize(
    ("dimension", "dofs", "count", "kind", "options"),
    [
        (2, 2, 3, "tri31", ".3 PlaneStress2D 1"),
        (2, 2, 4, "quad", ".3 PlaneStress 1"),
        (2, 2, 4, "stdQuad", ".3 PlaneStrain2D 1 1 2 3 4"),
        (2, 2, 4, "enhancedQuad", ".3 PlaneStress 1"),
        (2, 2, 4, "bbarQuad", "1"),
        (2, 2, 4, "bbarQuad", ".3 1"),
        (2, 2, 4, "SSPquad", "1 PlaneStrain .3"),
        (2, 2, 4, "SSPquad", "1 PlaneStrain .3 1 2"),
        (2, 2, 8, "quad8n", ".3 PlaneStress 1 1 2 3 4"),
        (2, 2, 9, "quad9n", ".3 PlaneStress 1"),
        (3, 3, 4, "quad3d", ".3 PlaneStress 1"),
        (3, 3, 8, "stdBrick", "1"),
        (3, 3, 8, "bbarBrick", "1 2 3 4"),
        (3, 3, 8, "SSPbrick", "1 2 3 4"),
        (2, 3, 4, "quadUP", ".3 1 100 2 .1 .2"),
        (2, 3, 4, "quadUP", ".3 1 100 2 .1 .2 3 4 5"),
        (2, 3, 9, "9_4_QuadUP", ".3 1 100 2 .1 .2 3 4"),
        (2, 3, 4, "SSPquadUP", "1 .3 100 2 .1 .2 .8 .001"),
        (2, 3, 4, "SSPquadUP", "1 .3 100 2 .1 .2 .8 .001 ignored"),
        (2, 3, 4, "SSPQuadUP", "1 .3 100 2 .1 .2 .8 .001 3 4"),
        (2, 3, 4, "SSPquadUP", "1 .3 100 2 .1 .2 .8 .001 3 4 5 6 7 8"),
        (2, 2, 2, "zeroLengthContactASDimplex", "1000 500 .3"),
        (3, 3, 2, "zeroLengthContactASDimplex", "1000 500 .3 -orient 0 1 0 -intType 1"),
        (2, 2, 4, "ASDEmbeddedNodeElement", "-K 1000"),
        (3, 4, 5, "ASDEmbeddedNodeElement", "-p -K 1000 -KP 2000"),
        (2, 2, 2, "zeroLengthND", "2"),
        (3, 3, 2, "zeroLengthND", "2 1 -orient 0 1 0 0 0 1"),
        (2, 3, 4, "beamColumnJoint", "1 1 1 1 1 1 1 1 1 1 1 1 1"),
        (3, 6, 4, "beamColumnJoint", "1 1 1 1 1 1 1 1 1 1 1 1 1 .9 .8"),
        (3, 4, 8, "SSPbrickUP", "1 100 2 .1 .2 .3 .8 .001"),
        (3, 4, 8, "SSPbrickUP", "1 100 2 .1 .2 .3 .8 .001 3 4 5"),
        (3, 3, 2, "CatenaryCable", "1 100 2 3 .1 5 6 1e-10 10 0"),
    ],
)
def test_native_element_connectivity_input(
    tmp_path, dimension, dofs, count, kind, options
):
    # The dump path verifies typed connectivity and properties before the
    # solver assembles the elements and checks constitutive compatibility.
    nodes = "\n".join(
        f"node {tag} {tag - 1} 0" + (" 0" if dimension == 3 else "")
        for tag in range(1, count + 1)
    )
    connectivity = " ".join(map(str, range(1, count + 1)))
    compare_input(
        tmp_path,
        f"""
model basic -ndm {dimension} -ndf {dofs}
{nodes}
fix 1{" 1" * dofs}
uniaxialMaterial Elastic 1 100
nDMaterial ElasticIsotropic 2 100 .25
element {kind} 1 {connectivity} {options}
timeSeries Linear 1
pattern Plain 1 1 {{load 2 1{" 0" * (dofs - 1)}}}
integrator LoadControl 1
analysis Static
analyze 1
""",
    )


@pytest.mark.parametrize(
    "command",
    [
        "ShellMITC4 2 1 2 3 4 1",
        "shellMITC4 2 1 2 3 4 1",
        "shell 2 1 2 3 4 1",
        "ShellDKGT 2 1 2 3 1",
        "ShellDKGQ 2 1 2 3 4 1",
        "ShellNLDKGQ 2 1 2 3 4 1",
        "ShellNLDKGT 2 1 2 3 1",
        "ShellMITC9 2 1 2 3 4 5 6 7 8 9 1",
        "ASDShellT3 2 1 2 3 1 -corotational -reducedIntegration -drillingNL -local 1 0 0 -damp 3",
        "ASDShellQ4 2 1 2 3 4 1",
        "ASDShellQ4 2 1 2 3 4 1 -Corotational -noeas -drillingStab 2",
    ],
)
def test_native_shell_input(tmp_path, command):
    compare_input(
        tmp_path,
        f"""
model basic -ndm 3
node 1 0 0 0
node 2 1 0 0
node 3 1 1 0
node 4 0 1 0
node 5 .5 0 0
node 6 1 .5 0
node 7 .5 1 0
node 8 0 .5 0
node 9 .5 .5 0
fix 1 1 1 1 1 1 1
geomTransf Linear 1 0 0 1
element elasticBeamColumn 1 1 2 2 10000 4000 0.5 0.3 0.5 1
timeSeries Constant 4 -factor .5
damping SecStiff 3 .01 -ActivateTime .1 -deactivateTime 2 -factor 4
element {command}
{"recorder Element -file shell_strain.out -ele 2 strains" if not command.startswith("ShellMITC9") else ""}
recorder Element -file shell_force.out -ele 2 section 1 force
recorder Element -file shell_fiber.out -ele 2 material 1 fiber 1 stress
timeSeries Linear 1
pattern Plain 1 1 {{load 2 0 1 0 0 0 0}}
integrator LoadControl 1
analysis Static
analyze 1
""",
    )


def test_unsupported_element_option_requests_fallback(tmp_path):
    entry = tmp_path / "unsupported.tcl"
    entry.write_text(
        """
model basic -ndm 2
node 1 0 0
node 2 1 0
element twoNodeLink 1 1 2 -mat 1 -dir 1 -unsupported
"""
    )
    result = subprocess.run(
        [
            find_solver(ROOT),
            "--input-tcl",
            entry,
            "--dump-case-input",
            tmp_path / "case",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 78
    assert (
        result.stderr
        == "native Tcl fallback: element: unsupported twoNodeLink option -unsupported\n"
    )


@pytest.mark.parametrize(
    "command",
    [
        "MVLEM 2 .1 1 2 2 .4 -thick .25 .3 -width .6 .7 -rho .1 .2 -matConcrete 1 1 -matSteel 1 1 -matShear 1",
        "SFI_MVLEM 2 1 2 2 .4 -mat 1 1 -width .6 .7 -thick .25 .3",
        "BeamContact2D 2 1 2 3 4 1 .5 1e-6 1e-7",
        "BeamContact2D 2 1 2 3 4 1 .5 1e-6 1e-7 1",
        "beamWithHinges 2 1 2 1 .2 1 .3 10000 2 .5 1",
        "beamWithHinges 2 1 2 1 .2 1 .3 10000 2 .5 1 -mass .5 -iter 20 1e-9",
    ],
)
def test_native_wall_contact_and_hinge_input(tmp_path, command):
    compare_input(
        tmp_path,
        f"""
model basic -ndm 2
node 1 0 0
node 2 1 0
node 3 1 .5
node 4 1 .5 -ndf 2
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 2 10000 .5 1
element {command}
timeSeries Linear 1
pattern Plain 1 1 {{load 2 0 1 0}}
integrator LoadControl 1
analysis Static
analyze 1
""",
    )


@pytest.mark.parametrize(
    "command",
    [
        "block2D 3 2 1 1 quad .5 PlaneStress 1",
        "block2D 3 2 1 1 stdQuad {.5 PlaneStress 1 1 2 3 4}",
        "block2D 3 2 1 1 mixedQuad 1",
        "block2D 2 2 1 1 quad8n {.5 PlaneStress 1} -numEleNodes 8",
        "block2D 2 2 1 1 quad9n .5 PlaneStrain 1",
    ],
)
def test_native_block2d_input(tmp_path, command):
    compare_input(
        tmp_path,
        f"""
model basic -ndm 2 -ndf 2
uniaxialMaterial Elastic 1 100
{command} {{
    1 0 0
    2 2 0
    3 2 1
    4 .1 1
    5 1.1 -.2
    9 .99 .53
}}
fix 1 1 1
timeSeries Linear 1
pattern Plain 1 1 {{load 2 0 1}}
integrator LoadControl 1
analysis Static
analyze 1
""",
    )


@pytest.mark.parametrize(
    "command",
    [
        "block3D 3 2 1 1 1 stdBrick {1 2 3 4}",
        "block3D 1 2 1 1 1 bbarBrick 1 2 3 4",
        "block3D 2 2 2 1 1 SSPbrick 1",
    ],
)
def test_native_block3d_input(tmp_path, command):
    compare_input(
        tmp_path,
        f"""
model basic -ndm 3 -ndf 3
uniaxialMaterial Elastic 1 100
{command} {{
    3 2 1 0
    1 0 0 0
    2 2 0 0
    4 .1 1 0
    5 0 0 1
    6 2 0 1
    7 2 1 1
    8 0 1 1
    13 1 -.2 0
}}
fix 1 1 1 1
timeSeries Linear 1
pattern Plain 1 1 {{load 2 0 1 0}}
integrator LoadControl 1
analysis Static
analyze 1
""",
    )


@pytest.mark.parametrize(
    ("definition", "element_type", "options"),
    [
        ("Lobatto 1 1 3", "forceBeamColumn", ""),
        ("Legendre 1 3 1 2 1", "mixedBeamColumn", "-geomNonlinear -doRayleigh 0"),
        ("NewtoCotes 1 1 4", "mixedBeamColumn", "-mass .1"),
        ("Trapezoidal 1 1 3", "mixedBeamColumn", ""),
        ("CompositeSimpson 1 1 5", "mixedBeamColumn", ""),
        ("Radau 1 1 3", "elasticForceBeamColumn", ""),
        ("UserDefined 1 2 1 2 .1 .9 .5 .5", "mixedBeamColumn", ""),
        ("MidDistance 1 3 1 2 1 .1 .4 .9", "mixedBeamColumn", ""),
        ("MidDistance 1 1 1 .5", "mixedBeamColumn", ""),
    ],
)
def test_tagged_beam_integration(tmp_path, definition, element_type, options):
    compare_input(
        tmp_path,
        f"""
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
fix 1 1 1 1
section Elastic 1 1000 2 3
section Elastic 2 2000 2 3
geomTransf Linear 1
beamIntegration {definition}
element {element_type} 1 1 2 1 1 {options}
timeSeries Linear 1
pattern Plain 1 1 {{load 2 0 1 0}}
integrator LoadControl 1
analysis Static
analyze 1
""",
    )


def test_tagged_beam_integration_reports_fallback(tmp_path):
    entry = tmp_path / "unsupported.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
section Elastic 1 1000 1 1
geomTransf Linear 1
beamIntegration UserDefined 1 2 1 1 .1 .9 .5 .5
element forceBeamColumn 1 1 2 1 1
"""
    )
    result = subprocess.run(
        [
            find_solver(ROOT),
            "--input-tcl",
            entry,
            "--dump-case-input",
            tmp_path / "case",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 78
    assert (
        result.stderr
        == "native Tcl fallback: element: unsupported forceBeamColumn custom integration\n"
    )


@pytest.mark.parametrize(
    "form",
    [
        "panel",
        "springs",
        "short_damage",
        "recorders",
        "large_displacement_1",
        "large_displacement_2",
        "hysteretic_energy",
        "park_ang",
        "mehanny",
    ],
)
def test_native_joint2d_input(tmp_path, form):
    source = ROOT / "tests" / "fixtures" / "strut_parity" / f"elem_joint2d_{form}.tcl"
    compare_input(tmp_path, source.read_text())


@pytest.mark.parametrize(
    "form",
    [
        "hinge_radau",
        "hinge_radau_two",
        "hinge_midpoint",
        "hinge_endpoint",
        "user_hinge",
        "fixed_location",
        "low_order",
        "concentrated_curvature",
        "concentrated_plasticity",
    ],
)
def test_native_hinge_integration(tmp_path, form):
    fixtures = ROOT / "tests" / "fixtures" / "strut_parity"
    entry = (fixtures / f"elem_mixed_beam_column_{form}.tcl").read_text()
    common = (fixtures / "elem_mixed_beam_column_quadrature_common.tcl").read_text()
    compare_input(
        tmp_path,
        entry.replace("source elem_mixed_beam_column_quadrature_common.tcl", common),
    )


@pytest.mark.parametrize(
    "case",
    [
        "elem_beam_with_hinges_3d",
        "section_generic1d_cyclic",
        "elem_elastic_timoshenko_2d",
        "elem_elastic_timoshenko_3d",
        "elem_elastic_timoshenko_mass_2d",
        "elem_elastic_timoshenko_consistent_mass",
        "elem_pile_toe_3d",
        "elem_four_node_tetrahedron_cyclic",
        "elem_ten_node_tetrahedron_cyclic",
        "elem_tri6n_cyclic",
        "elem_mixed_quad_cyclic",
        "elem_zero_length_contact_2d",
        "elem_zero_length_contact_3d_plane",
        "elem_zero_length_contact_3d_radial",
        "elem_zero_length_contact_nts2d_long",
        "elem_zero_length_contact_nts2d_short",
        "elem_zero_length_interface_2d_mixed",
        "elem_zero_length_interface_2d_two_sided",
        "geo_bbarbrickup_drucker_prager_cyclic",
        "geo_bbarbrickup_lumped_cyclic",
        "geo_bbarquadup_elastic_cyclic",
        "geo_bbarquadup_pimy_cyclic",
        "geo_brick20up_pimy_cyclic",
        "geo_brickup_drucker_prager_cyclic",
        "geo_brickup_lumped_cyclic",
    ],
)
def test_native_additional_element_forms(tmp_path, case):
    compare_fixture_input(tmp_path, case)


def compare_fixture_input(tmp_path, case):
    manifest = (
        ROOT / "tests" / "validation" / f"strut_parity_{case}" / "direct_tcl_case.json"
    )
    entry = staged_case(manifest, tmp_path / "bundle")
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize(
    "case",
    [
        "elem_mvlem_3d_cyclic",
        "elem_sfi_mvlem_3d_cyclic",
        "elem_sfi_mvlem_3d_cracking",
        "geo_asd_boundary_2d_free_field_cyclic",
        "geo_asd_boundary_2d_pimy_cyclic",
        "geo_asd_boundary_3d_corner_cyclic",
        "geo_asd_boundary_3d_drucker_prager_cyclic",
        "geo_lysmertriangle_drucker_prager_cyclic",
        "geo_pml2d_12_pimy_cyclic",
        "geo_pml2d_3_pimy_cyclic",
        "geo_pml2d_5_pimy_cyclic",
        "geo_pml2d_pimy_cyclic",
        "geo_pml2d_viscous_pimy_cyclic",
        "geo_pml3d_drucker_prager_cyclic",
    ],
)
def test_native_absorbing_elements_and_walls(tmp_path, case):
    compare_fixture_input(tmp_path, case)


@pytest.mark.parametrize("dimension", [2, 3])
def test_native_beam_fiber_response(tmp_path, dimension):
    ndf = 3 if dimension == 2 else 6
    extra_coordinate = " 0" if dimension == 3 else ""
    extra_dofs = " 0 0 0" if dimension == 3 else ""
    orientation = " 0 0 1" if dimension == 3 else ""
    torsion = " -GJ 1000" if dimension == 3 else ""
    compare_input(
        tmp_path,
        f"""
model basic -ndm {dimension} -ndf {ndf}
node 1 0 0{extra_coordinate}
node 2 1 0{extra_coordinate}
fix 1 {" ".join(["1"] * ndf)}
uniaxialMaterial Elastic 1 1000
section Fiber 1{torsion} {{ fiber 0 0 1 1 }}
geomTransf Linear 1{orientation}
element forceBeamColumn 1 1 2 3 1 1
recorder Element -file fiber.out -ele 1 section 1 fiber 0 0 1 stressStrain
timeSeries Linear 1
pattern Plain 1 1 {{ load 2 1 0 0{extra_dofs} }}
integrator LoadControl 1
analysis Static
analyze 1
""",
    )


def test_native_live_beam_fiber_response(tmp_path):
    case = "opensees_example_ex5_frame2d_analyze_static_push"
    manifest = ROOT / "tests" / "validation" / case / "direct_tcl_case.json"
    entry = staged_case(manifest, tmp_path / "bundle")
    solver = find_solver(ROOT)
    output = tmp_path / "native"
    subprocess.run(
        [
            solver,
            "--interactive-tcl",
            entry,
            "--output",
            output,
            "--replay-mode",
            "live",
        ],
        check=True,
    )
    assert_interactive_matches(solver, entry, output, "live")
