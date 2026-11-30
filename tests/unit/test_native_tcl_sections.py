"""Compare native section and nD material inputs with the Python converter."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from report_native_tcl import (
    ROOT,
)
from native_tcl_goldens import assert_case_input_matches
from native_tcl_goldens import assert_interactive_matches
from solver_runner import find_solver


@pytest.mark.parametrize(
    ("dimension", "commands"),
    [
        (
            2,
            """
nDMaterial ElasticIsotropic 10 30000 0.25
nDMaterial ElasticIsotropic3D 11 30000 0.25 2.4
nDMaterial ContactMaterial2D 14 .3 1000 0 0
nDMaterial DruckerPrager 15 10000 8000 10 .1 .2 1 2 3 4 5 .9
nDMaterial DruckerPrager 16 10000 8000 10 .1 .2 1 2 3 4 5 .9 2
nDMaterial DruckerPrager 17 10000 8000 10 .1 .2 1 2 3 4 5 .9 2 100
nDMaterial ConcreteS 18 30000 .2 -30 3 200000
nDMaterial FSAM 19 2.4 1 1 18 .01 .02 .3 .02
nDMaterial PlateFiber 22 10
nDMaterial PlateFromPlaneStress 23 18 12000
nDMaterial PlateFromPlaneStressMaterial 24 18 12000
nDMaterial PlateRebar 25 1 0
nDMaterial PlateRebarMaterial 26 1 90
""",
        ),
        (
            3,
            """
nDMaterial J2Plasticity 10 10000 8000 10 20 .1 2
nDMaterial J2 11 10000 8000 10 20 .1 2 .01
nDMaterial PlasticDamageConcrete 12 30000 .2 3 30
nDMaterial PlasticDamageConcretePlaneStress 13 30000 .2 3 30 .7 .6 3 .8
nDMaterial ElasticOrthotropic 14 100 200 300 .1 .2 .3 40 50 60
nDMaterial ElasticOrthotropic3D 15 100 200 300 .1 .2 .3 40 50 60 2
nDMaterial PressureDependentElastic3D 16 30000 .25 2
nDMaterial PressureDependentElastic3D 17 30000 .25 2 .7 90 .4
nDMaterial ASDConcrete3D 18 30000 .2 -fc 30 -ft 3 -autoRegularization 1 -rho 2
nDMaterial ASDConcrete3D 19 30000 .2 -Te {0 .0001 .001} -Ts {0 3 .2} -Ce 0 .001 .005 -Cs 0 30 10 -implex -implexControl .04 .01 -crackPlanes 2 2 45
nDMaterial PressureIndependMultiYield 20 3 2 10000 20000 10 .1
nDMaterial FluidSolidPorous 22 3 20 10000
nDMaterial FluidSolidPorous 21 3 20 20000 95
nDMaterial BeamFiber 23 10
nDMaterial PlaneStress 24 10
section NDFiber 25 -GJ 100 {patch rect 23 2 2 -.2 -.1 .2 .1}
""",
        ),
        (
            2,
            """
nDMaterial ElasticIsotropic 10 30000 .2
nDMaterial BeamFiber2d 11 10
section WFSection2d 12 1 2 .1 1 .2 3 2
section WSection2d 13 11 2 .1 1 .2 3 2 2 2 -nd .8
section RCSection2d 14 1 1 1 2 1 .1 .01 .01 .005 4 2 3
section Elliptical2 15 200 300 20 30 1 2 3
section Elliptical 16 200 300 20 30 1 2 3 P Mz
section Iso2spring 17 1e-10 1000 10 50 2000 2 100
section Iso2spring 18 1e-10 1000 10 50 2000 2 100 4
section NDFiber 19 -noCentroid {patch rect 11 2 1 -.2 -.1 .2 .1}
section Fiber 9 {patch rect 1 2 1 -.2 -.1 .2 .1}
""",
        ),
        (
            2,
            """
nDMaterial PressureIndependMultiYield 10 2 2 10000 20000 10 .1
nDMaterial PressureIndependMultiYield 11 2 2 10000 20000 10 .1 10 100 .25 -2 .001 .9 .01 .5
nDMaterial PressureDependMultiYield 12 2 2 10000 20000 30 .1 100 .5 25 .1 .2 .3 0 0 0
nDMaterial PressureDependMultiYield 13 2 2 10000 20000 30 .1 100 .5 25 .1 .2 .3 0 0 0 -2 .001 .9 .01 .5 .6 .9 .02 .7 101 .3 0 1
nDMaterial PressureDependMultiYield02 14 2 2 10000 20000 30 .1 100 .5 25 .1 .2 .3 .4
nDMaterial PressureDependMultiYield02 15 2 2 10000 20000 30 .1 100 .5 25 .1 .2 .3 .4 20 5 3 1 0 .6 .9 .02 .7 101 .1 0 1
nDMaterial PressureIndependMultiYield 9 2 2 11000 21000 10 .1
nDMaterial PressureDependMultiYield02 8 2 2 11000 21000 30 .1 100 .5 25 .1 .2 .3 .4
nDMaterial InitialStateAnalysisWrapper 16 10 2
nDMaterial InitialStateAnalysisWrapper 17 14 2
""",
        ),
        (
            2,
            """
section Elastic 10 30000 2 1
section Elastic 11 30000 2 1 12000 .8
section Uniaxial 12 1 P
section Generic1D 13 1 Mz
section Generic1d 14 1 Vy
section Aggregator 15 1 P 1 Mz 1 My 1 T 1 Vy 1 Vz -section 10
section Fiber 16 {
    patch rect 1 2 3 -1 -2 1 2
    patch quad 1 2 3 -1 -2 1 -2 1 2 -1 2
    patch quadr 1 2 3 -1 -2 1 -2 1 2 -1 2
    patch circ 1 8 2 0 0 .5 1
    patch circ 1 8 2 0 0 .5 1 20 180
    layer straight 1 3 .1 -1 -2 1 2
    layer circ 1 8 .1 0 0 .5
    layer circ 1 8 .1 0 0 .5 20 180
    fiber 1 2 .125 1
}
proc makeSection {tag material} {
    section fiberSec $tag -GJ 25 { fiber 0 0 1 $material }
}
makeSection 17 1
section FiberThermal 18 { fiber 0 0 1 1 }
section Fiber 9 { patch rect 1 1 1 -1 -1 1 1 }
set section_result [section Fiber 8 {
    fiber 0 0 1 1
    set body_result nonempty
}]
if {$section_result ne ""} { error "section returned its body result" }
""",
        ),
        (
            3,
            """
section Elastic 10 30000 2 1 3 12000 .5
section Elastic 11 30000 2 1 3 12000 .5 .8 .7
section Fiber 12 -GJ 1000 { fiber 1 2 .125 1 }
section Fiber 13 -torsion 1 { fiber 1 2 .125 1 }
section Fiber 14 { fiber 1 2 .125 1 }
section Aggregator 15 1 T -section 10
section Aggregator 16 1 Vy 1 Vz -section 12
section Aggregator 17 1 Vy 1 T -section 13
section Aggregator 18 1 T -section 14
""",
        ),
        (
            3,
            """
nDMaterial ElasticIsotropic 10 30000 .25
nDMaterial PlateFiber 11 10
section PlateFiber 12 11 .25
section PlateFiber 13 11 .25 Lobatto
section PlateFiber 14 11 .25 Gauss
section PlateFiber 15 11 .25 Legendre
section ElasticMembranePlateSection 16 30000 .2 .25
section ElasticMembranePlateSection 17 30000 .2 .25 2.4
section ElasticMembranePlateSection 18 30000 .2 .25 2.4 1.2
section LayeredShell 19 3 11 .6
section LayeredShell 20 3 11 .1 11 .2 11 .3
section LayeredShell 9 3 11 .75
""",
        ),
        pytest.param(2, "nDMaterial PM4Sand 100 0.55 500.0 0.5 1.8", id="PM4Sand"),
        pytest.param(
            2, "nDMaterial PM4Sand 121 0.55 500.0 0.5 1.8 100 2", id="PM4Sand-options"
        ),
        pytest.param(2, "nDMaterial PM4Silt 101 35.0 0.25 500.0 0.5 1.8", id="PM4Silt"),
        pytest.param(
            2,
            "nDMaterial ManzariDafalias 102 125 0.05 0.8 1.25 0.712 0.019 0.934 0.7 100 0.01 7.05 0.968 1.1 0.704 3.5 4 600 1.8",
            id="ManzariDafalias",
        ),
        pytest.param(
            2,
            "nDMaterial SAniSandMS 103 125 0.05 0.8 1.25 0.712 0.019 0.934 0.7 100 0.01 7.05 0.968 1.1 0.704 3.5 0.0005 1.0 1.0 1.8",
            id="SAniSandMS",
        ),
        pytest.param(
            2,
            "nDMaterial SAniSandMS 120 125 0.05 0.8 1.25 0.712 0.019 0.934 0.7 100 0.01 7.05 0.968 1.1 0.704 3.5 0.0005 1.0 1.0 1.8 3 2 1 5e-6 1e-4",
            id="SAniSandMS-tolerances",
        ),
        pytest.param(
            2,
            "nDMaterial StressDensity 104 1.8 0.8 250.0 0.6 0.1 0.58 0.023 230.0 65.0 79.0 16.0 4.0 0.22 0.0 0.0055 0.607 98.1",
            id="StressDensity",
        ),
        pytest.param(
            2,
            "nDMaterial CycLiqCP 105 125 0.02 0.5 1.2 0.1 0.8 1 0.01 5 0.1 0.7 1.8",
            id="CycLiqCP",
        ),
        pytest.param(
            2,
            "nDMaterial CycLiqCPSP 106 125 0.02 0.5 1.2 0.1 1 0.01 5 0.1 0.02 0.7 0.9 1.0 1.0 0.7",
            id="CycLiqCPSP",
        ),
        pytest.param(
            2,
            "nDMaterial BoundingCamClay 107 1.8 1.2 120000 2 3000 0 0.2 10 1",
            id="BoundingCamClay",
        ),
        pytest.param(
            2,
            "nDMaterial J2CyclicBoundingSurface 108 40000 120000 35 1.8 20000 1 0 0 0.5",
            id="J2CyclicBoundingSurface",
        ),
        pytest.param(
            2,
            "nDMaterial MultiYieldSurfaceClay 109 2 1.8 40000.0 120000.0 35.0 0.1 0.0 100.0 0.0 20",
            id="MultiYieldSurfaceClay",
        ),
        pytest.param(
            2,
            "nDMaterial PressureDependMultiYield03 110 2 1.8 90000 220000 32 0.1 101 0.5 26 1 0.067 5 0.23 2 0.5 0.06 3 0.27 20 1 0 101 1.73",
            id="PressureDependMultiYield03",
        ),
        pytest.param(
            2,
            "nDMaterial PressureDependMultiYield03 111 2 1.8 90000 220000 16 0.1 101 0.5 26 1 0.067 5 0.23 2 0.5 0.06 3 0.27 -7 0.0001 1 0.0003 0.8 0.001 0.5 0.002 0.3 0.004 0.19 0.006 0.14 0.007 0.13 1 0 101 1.73",
            id="PressureDependMultiYield03-curve",
        ),
    ],
)
def test_section_and_nd_material_inputs(tmp_path, dimension, commands):
    entry = tmp_path / "model.tcl"
    coordinates = " 0" * (dimension - 1)
    dofs = " 0" * (dimension - 1)
    fixity = " 1" * dimension
    entry.write_text(
        f"""
model basic -ndm {dimension} -ndf {dimension}
node 1 0{coordinates}
node 2 1{coordinates}
fix 1{fixity}
uniaxialMaterial Elastic 1 1000
{commands}
element truss 1 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {{ load 2 1{dofs} }}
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
    assert_case_input_matches(dump)


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("nDMaterial Unknown 1 100", "nDMaterial: unsupported nDMaterial Unknown"),
        ("section Unknown 1 100", "section: unsupported section type Unknown"),
        (
            "section Fiber 1 -noCentroid {}",
            "section: unsupported Fiber section option -noCentroid",
        ),
        (
            "section Fiber 1 { patch Unknown }",
            "patch: unsupported patch type Unknown",
        ),
    ],
)
def test_section_family_fallback(tmp_path, command, message):
    entry = tmp_path / "unsupported.tcl"
    entry.write_text(f"model basic -ndm 2\ncatch {{ {command} }}\n")
    solver = find_solver(ROOT)
    proc = subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", tmp_path / "native.txt"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 78
    assert proc.stderr.strip() == f"native Tcl fallback: {message}"


@pytest.mark.parametrize(
    "fixture",
    [
        "cyc_liq_cp_brick",
        "cyc_liq_cpsp_quadup",
        "j2_cyclic_bounding_surface_quad",
        "liq_springs_porous",
        "pdmy03_single_curve",
        "pm4sand_single_quad",
        "stress_density_single_quad",
        "bounding_cam_clay_quad",
        "cyc_liq_cpsp_brick",
        "fluid_solid_porous_quadup",
        "liq_springs_sspquadup_wrapper_higher_order",
        "manzari_single_implicit",
        "multi_yield_surface_clay_quad",
        "pdmy03_single_quad",
        "pm4silt_single_quad",
        "sanisand_ms_single_quad",
        "stress_density_single_quad9up",
    ],
)
def test_native_material_stage_inputs(tmp_path, fixture):
    source = ROOT / "tests/fixtures/strut_parity_geo" / f"{fixture}.tcl"
    entry = tmp_path / "stage.tcl"
    entry.write_text(source.read_text())
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(dump)


def test_native_interactive_material_stage(tmp_path):
    fixture = ROOT / "tests/fixtures/strut_parity_geo/pdmy03_single_curve.tcl"
    source = tmp_path / "script"
    source.mkdir()
    entry = source / "case.tcl"
    entry.write_text(fixture.read_text().split("# Stage 3:")[0] + "wipe\n")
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
            "domains",
        ],
        check=True,
    )
    assert_interactive_matches(output, "domains")
