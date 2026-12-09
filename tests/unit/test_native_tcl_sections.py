"""Native Tcl section forms that must report errors."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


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
def test_section_family_error(tmp_path, command, message):
    entry = tmp_path / "unsupported.tcl"
    entry.write_text(f"model basic -ndm 2\ncatch {{ {command} }}\n")
    solver = find_solver(ROOT)
    proc = subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", tmp_path / "native.txt"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert proc.stderr.strip() == f"native Tcl error: {message}"


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
@pytest.mark.parametrize(
    ("section", "strain", "expected", "codes"),
    [
        (
            "ElasticPlateSection 8 25000 .23 .4",
            ".003 -.002 .001 .001 .004",
            "-.35758279661 .18442262345 -.054200542005 3.3875338753 13.550135501",
            "14 15 16 17 18",
        ),
        (
            "ElasticWarpingShear 8 3000 12 4 1200 .8 .4 .6 .9",
            ".001 .002 .003 .004 -.005",
            "36 24 37.44 6.48 -6",
            "2 1 3 7 8",
        ),
    ],
)
def test_section_tester(tmp_path, mode, section, strain, expected, codes):
    entry = tmp_path / "tester.tcl"
    entry.write_text(
        f"""model sectionTest 1
section {section}
sectionTest 8
strainSectionTest {strain}
set forces [stressSectionTest]
if {{[llength $forces] != 5 || [llength [tangSectionTest]] != 25}} {{error "section order"}}
foreach value $forces want {{{expected}}} {{
    if {{abs($value-$want) > 1e-9}} {{error "stress $value should equal $want"}}
}}
foreach value [responseSectionTest code] want {{{codes}}} {{
    if {{$value != $want}} {{error "response code"}}
}}
set k [tangSectionTest]
set f [responseSectionTest flexibility]
for {{set i 0}} {{$i < 5}} {{incr i}} {{
    for {{set j 0}} {{$j < 5}} {{incr j}} {{
        set sum 0.
        for {{set h 0}} {{$h < 5}} {{incr h}} {{
            set sum [expr {{$sum + [lindex $k [expr {{5*$i+$h}}]] * [lindex $f [expr {{5*$h+$j}}]]}}]
        }}
        if {{abs($sum-($i==$j)) > 1e-8}} {{error "inverted section tangent"}}
    }}
}}
wipe
"""
    )
    subprocess.run(
        [find_solver(ROOT), mode, entry, "--output", tmp_path / "out"],
        check=True,
        capture_output=True,
        text=True,
    )


def test_fiber_asym_section_tester(tmp_path):
    entry = tmp_path / "asymmetric.tcl"
    entry.write_text(
        """model sectionTest 1
uniaxialMaterial Steel01 71 6 1400 .025
uniaxialMaterial Elastic 72 1300
section FiberAsym 6 .15 -.25 -GJ 120 {
    patch rect 71 3 2 -.45 -.12 .03 .33
    fiber .22 -.14 .11 72
    layer straight 72 3 .019 -.24 -.16 .34 .18
}
sectionTest 6
puts [responseSectionTest code]
foreach e {.002 .014 -.003 -.009} {
    strainSectionTest $e .003 -.002 .008 -.003
    puts [stressSectionTest]
}
"""
    )
    result = subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", tmp_path / "out"],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = [
        [float(x) for x in row.split()]
        for row in result.stdout.splitlines()
        if row.strip()
    ]
    assert rows[0] == [2, 1, 4, 10, 6]
    expected = [
        [1.5934904869, 0.13263205973, 0.056477434029, 0.32407873345, -0.36],
        [4.4418444589, -0.39437089315, -0.21503533090, 0.52344540120, -0.36],
        [-1.9045755411, -0.050865134402, -0.036066176326, -0.33528633364, -0.36],
        [-3.2525355411, 0.21504090424, 0.10247292446, -0.42511966708, -0.36],
    ]
    for actual, reference in zip(rows[1:], expected, strict=True):
        assert actual == pytest.approx(reference, rel=1e-9, abs=1e-11)


# The second form gives the same values through expressions, which the tester's Tcl
# interpreter evaluates at every commit. The `[` expression runs in an interpreter of its own.
HINGE_PROPERTIES = [
    ("600", "420", ".047", ".072", ".18", ".15"),
    (
        "{600+0*__N__}",
        "{420+0*abs(__M__)}",
        "{.047+0*__Vy__}",
        "{.072+0*__My__}",
        "{[expr {.18}]+0*__Mz__}",
        "{.15+0*__V__}",
    ),
]


@pytest.mark.parametrize("properties", HINGE_PROPERTIES, ids=["numbers", "expressions"])
@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_coupled_hinge_point_domain(tmp_path, mode, properties):
    stiffness_y, stiffness_z, cap_y, cap_z, postcap_y, postcap_z = properties
    entry = tmp_path / "hinge.tcl"
    entry.write_text(
        "model sectionTest\n"
        "section ASDCoupledHinge3D 28 800 900 1000 11000"
        f" -initialFlexuralStiffness {stiffness_y} {stiffness_z}"
        " -strengthDomainByPoints 3 4 {-90 -90 -90 -90 -8 -8 -8 -8 82 82 82 82}"
        " {0 0 0 0 13 0 -13 0 0 0 0 0} {0 0 0 0 0 8 0 -8 0 0 0 0}"
        f" -thetaP {cap_y} {cap_z} -thetaPC {postcap_y} {postcap_z}\n"
        """sectionTest 28
foreach deformation {{.0003 .012 -.021 .003 -.005 .011} {.0004 .042 -.051 .002 -.009 .017} {-.001 -.059 .027 -.002 .007 -.006}} {
    strainSectionTest {*}$deformation
    puts [stressSectionTest]
    set k [tangSectionTest]
    puts "[lindex $k 7] [lindex $k 14]"
}
"""
    )
    result = subprocess.run(
        [find_solver(ROOT), mode, entry, "--output", tmp_path / "out"],
        capture_output=True,
        text=True,
        check=True,
    )
    expected = [
        [3.3, 5.1094924227, -3.8521184525, 2.7, -5, 8.8],
        [599.99999902, 0.13338485871],
        [4.4, 6.0629713933, -3.1711619866, 1.8, -9, 13.6],
        [0.10870504497, 0.053492765772],
        [-11, -9.494455315, 1.8705251689, -1.8, 7, -4.8],
        [-41.045352006, 0.044017678391],
    ]
    for row, reference in zip(result.stdout.splitlines(), expected, strict=True):
        assert [float(v) for v in row.split()] == pytest.approx(reference)


def test_coupled_hinge_expressions_in_live_session(tmp_path):
    # A live session commits on its worker thread, which keeps one interpreter for the
    # hinge expressions through all three analyze commands. Batch and live runs differ
    # only by round-off in the load factor.
    script = ROOT / "tests" / "fixtures" / "strut_parity_geo" / "asd_coupled_hinge.tcl"
    rows = {}
    for mode in ("--input-tcl", "--interactive-tcl"):
        output = tmp_path / mode.strip("-")
        subprocess.run(
            [find_solver(ROOT), mode, script, "--output", output],
            capture_output=True,
            text=True,
            check=True,
        )
        rows[mode] = [
            [float(v) for v in line.split()]
            for line in (output / "force.out").read_text().splitlines()
        ]
    batch = rows["--input-tcl"]
    live = rows["--interactive-tcl"]
    assert len(batch) == len(live) == 80
    for live_row, batch_row in zip(live, batch, strict=True):
        assert live_row == pytest.approx(batch_row, rel=1e-12, abs=1e-12)
