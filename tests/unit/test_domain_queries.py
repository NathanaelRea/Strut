import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from solver_runner import find_solver


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_domain_queries(tmp_path, mode):
    script = tmp_path / "query.tcl"
    script.write_text("""model basic -ndm 2 -ndf 3
foreach t {36 12 9} {node $t $t 0}
fix 36 1 1 1
equalDOF 36 12 2 1
equalDOF 36 9 3
geomTransf Linear 17
geomTransf Linear 5
element elasticBeamColumn 91 36 12 1 100 1 17
element elasticBeamColumn 6 12 9 1 100 1 5
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 20
algorithm Newton
integrator LoadControl 1
analysis Static
for {set i 0} {$i<2} {incr i} {
    foreach {cmd expected} {{getEleTags} {6 91 } {getNumElements} {2 } {eleNodes 91} {36 12 } {getCrdTransfTags} {5 17 } {getFixedNodes} {36 } {getFixedDOFs 36} {1 2 3 } {getFixedDOFs 99} {} {getConstrainedNodes} {9 12 } {getConstrainedDOFs 12} {1 2 } {getRetainedNodes} {36 } {getRetainedDOFs 36} {1 2 3 } {getRetainedDOFs 36 12 1} {1 }} {
        set result [{*}$cmd]
        if {$result ne $expected} {error "$cmd returned <$result>, expected <$expected>"}
    }
    if {$i==0 && [analyze 1]} {error "failed static analysis"}
}
""")
    subprocess.run(
        [find_solver(ROOT), mode, script, "--output", tmp_path / "out"], check=True
    )


def test_python_domain_queries():
    import openseespy.opensees as reference
    import strut.opensees as actual

    def query(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        for tag in [36, 12, 9]:
            ops.node(tag, tag, 0)
        ops.fix(36, 1, 0, 1)
        ops.equalDOF(36, 12, 2, 1)
        ops.equalDOF(36, 9, 3)
        ops.geomTransf("Linear", 17)
        ops.geomTransf("Linear", 5)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 27, 1)
        ops.sp(9, 2, 0.1)
        ops.pattern("Plain", 3, 1)
        result = [
            ops.getFixedNodes(),
            ops.getFixedDOFs(36),
            ops.getFixedDOFs(9),
            ops.getConstrainedNodes(),
            ops.getConstrainedDOFs(12),
            ops.getRetainedDOFs(36),
            ops.getCrdTransfTags(),
            ops.getPatterns(),
        ]
        ops.wipe()
        return result

    assert query(actual) == query(reference)


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
@pytest.mark.parametrize("bounds", ["", " 0", " 0 1"])
def test_load_and_parameter_queries(tmp_path, mode, bounds):
    script = tmp_path / "parameters-and-loads.tcl"
    script.write_text(
        """model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 2 10 3 1
model basic -ndm 2 -ndf 2
node 3 3 1
fix 3 1 1
timeSeries Linear 1
pattern Plain 8 1 {
    load 2 1 0 3
    load 2 0 0 0
    eleLoad -ele 1 -type -beamPoint 7 0.2 8
    eleLoad -ele 1 -type -beamUniform 2 3
}
pattern Plain 3 1 {load 3 11 12}
parameter 8
parameter 3 7.25
parameter 3 10
foreach {cmd expected} {{getNDF} 2 {getNDF 2} 3 {getNDM 3} 2 {getParamTags} {3 8 } {getNodeLoadTags} {3 2 2 } {getNodeLoadTags 8} {2 2 } {getEleLoadTags} {1 1 } {getEleLoadClassTags 8} {4 3 }} {
    if {[{*}$cmd] ne $expected} {error "incorrect $cmd"}
}
if {[getParamValue 3] ne [format %35.20f 7.25]} {error "incorrect parameter value"}
set expected {}
foreach v {11 12 1 0 3 0 0 0} {append expected [format {%35.20f } $v]}
if {[getNodeLoadData] ne $expected} {error "incorrect nodal loads"}
set expected {}
foreach v {7 8 0.2 2 3} {append expected [format {%35.20f } $v]}
if {[getEleLoadData] ne $expected || [getEleLoadData 8] ne $expected || [getEleLoadData 3] ne ""} {
    error "incorrect elemental loads"
}
if {![catch {getEleLoadData 99}] || ![catch {getEleLoadData 3 8}]} {
    error "invalid elemental load query unexpectedly succeeded"
}
updateParameter 3 -4.5
if {[getParamValue 3] != -4.5} {error "update"}
remove parameter 8
if {[getParamTags] ne "3 "} {error "removed parameter"}
remove loadPattern 8
pattern Plain 8 1 {load 2 0 2 0}
if {[getNodeLoadTags 8] ne "2 " || [getEleLoadTags 8] ne "" || [getEleLoadData 8] ne ""} {error "redefined pattern"}
constraints Plain
numberer Plain
system BandGeneral
integrator LoadControl 1
algorithm Linear
analysis Static
analyze 1
if {[getNDF 2] != 3 || [getParamValue 3] != -4.5} {error "post-analysis query"}
""".replace("-beamUniform 2 3", "-beamUniform 2 3" + bounds)
    )
    subprocess.run(
        [find_solver(ROOT), mode, script, "--output", tmp_path / "out"], check=True
    )


def test_python_load_and_parameter_queries():
    import openseespy.opensees as reference
    import strut.opensees as actual

    def query(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0, 0)
        ops.node(2, 2, 0)
        ops.geomTransf("Linear", 1)
        ops.element("elasticBeamColumn", 1, 1, 2, 2, 10, 3, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 8, 1)
        ops.load(2, 1, 0, 3)
        ops.load(2, 0, 0, 0)
        ops.eleLoad("-ele", 1, "-type", "-beamPoint", 7, 0.2, 8)
        ops.pattern("Plain", 3, 1)
        ops.load(1, 11, 12, 0)
        ops.parameter(8)
        ops.parameter(3, 7.25)
        data = [ops.getParamTags(), ops.getParamValue(8), ops.getParamValue(3)]
        data.extend(
            (ops.getNodeLoadTags(), ops.getNodeLoadData(), ops.getNodeLoadData(3))
        )
        data.extend(
            (
                ops.getEleLoadTags(),
                ops.getEleLoadClassTags(8),
                ops.getEleLoadData(),
                ops.getEleLoadData(8),
                ops.getEleLoadData(3),
            )
        )
        data.extend((ops.updateParameter(3, -4.5), ops.getParamValue(3)))
        ops.remove("parameter", 8)
        data.append(ops.getParamTags())
        ops.wipe()
        return data

    assert query(actual) == query(reference)


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_nodal_geometry_and_mass_queries(tmp_path, mode):
    script = tmp_path / "nodal-properties.tcl"
    script.write_text("""model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2.5 0 -mass 4 5 6
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 2 10 3 1
mass 2 0 7 3
foreach cmd {{mass 2 1} {mass 2 1 2 3 4} {mass 42 1 2 3} {nodeCoord 2 Z} {nodeMass 2 0}} {
    if {![catch $cmd]} {error "unexpected success for $cmd"}
}
constraints Plain
numberer Plain
system BandGeneral
algorithm Linear
integrator LoadControl 1
analysis Static
for {set i 0} {$i < 2} {incr i} {
    if {[nodeCoord 2] ne [format "%35.20f%35.20f" 2.5 0.0]} {error "coordinate vector"}
    if {[nodeCoord 2 X] ne [format %35.20f 2.5]} {error "X coordinate"}
    if {[nodeMass 2] ne [format "%35.20f%35.20f%35.20f" 0 7 3]} {error "mass vector"}
    if {[nodeMass 2 1 2] ne [nodeMass 2 -1]} {error "full diagonal"}
    if {[nodeMass 2 2] ne [format %35.20f 7]} {error "mass component"}
    if {$i == 0 && [analyze 1]} {error "analysis"}
}
""")
    subprocess.run(
        [find_solver(ROOT), mode, script, "--output", tmp_path / "out"], check=True
    )


def test_python_replacement_nodal_mass_and_eigenvalue():
    import openseespy.opensees as ref
    import strut.opensees as actual

    def query(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0, 0)
        ops.node(2, 2, 0, "-mass", 4, 7)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Elastic", 1, 120)
        ops.element("truss", 1, 1, 2, 1, 1)
        ops.mass(2, 3)
        result = [ops.nodeMass(2), ops.nodeCoord(2, 0), ops.nodeCoord(2, "X")]
        result.extend(ops.eigen("-fullGenLapack", 1))
        ops.wipe()
        return result

    assert query(actual) == query(ref)


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_element_class_queries(tmp_path, mode):
    script = tmp_path / "classes.tcl"
    script.write_text("""model basic -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
uniaxialMaterial Elastic 1 100
section Aggregator 2 1 P
geomTransf Linear 1
element trussSection 40 1 2 2
element elasticBeamColumn 11 1 2 1 100 2 1
element truss 3 1 2 1 1
element truss 21 1 2 2
foreach {cmd expected} {
    {getEleClassTags} {12 3 13 13 }
    {getEleClassTags 11} {3 }
    {eleType 3} Truss
    {eleType 11} ElasticBeam2d
    {eleType 21} TrussSection
    {eleType 40} TrussSection
} {
    set actual [{*}$cmd]
    if {$actual ne $expected} {error "$cmd returned <$actual>, expected <$expected>"}
}
if {![catch {eleType 99}]} {error "missing element accepted"}
remove element 11
if {[getEleTags] ne "3 21 40 " || [getNumElements] != 3 || ![catch {eleNodes 11}]} {
    error "removed element appeared in domain queries"
}
node 8 3 0
remove node 8
if {[getNodeTags] ne "1 2 "} {error "removed node appeared in domain queries"}
""")
    subprocess.run(
        [find_solver(ROOT), mode, script, "--output", tmp_path / "out"], check=True
    )


def test_python_element_class_queries():
    import openseespy.opensees as reference
    import strut.opensees as actual

    def query(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0, 0)
        ops.node(2, 1, 0)
        ops.uniaxialMaterial("Elastic", 1, 30)
        ops.geomTransf("Linear", 1)
        ops.element("truss", 5, 1, 2, 2, 1)
        ops.element("ElasticTimoshenkoBeam", 3, 1, 2, 30, 10, 2, 4, 1, 1)
        result = ops.eleType(3), ops.getEleClassTags(3), ops.getEleClassTags()
        ops.wipe()
        return result

    assert query(actual) == query(reference)


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_thermal_element_load_data(tmp_path, mode):
    script = tmp_path / "heat-query.tcl"
    script.write_text("""model basic -ndm 2 -ndf 3
node 1 0 0
node 2 1200 0
fix 1 1 1 1
fix 2 1 1 0
uniaxialMaterial Steel01Thermal 1 250 210000 0.001
section FiberThermal 1 -GJ 1 {
    patch rect 1 6 2 -100 -50 100 50
}
geomTransf Linear 1
element dispBeamColumnThermal 1 1 2 4 1 1
timeSeries Linear 1 -factor 2
pattern Plain 7 1 {
    eleLoad -ele 1 -type -beamThermal 16 -100 32 -50 48 0 64 50 80 100
}
proc checkLoad {factor} {
    set expected {}
    for {set i 0} {$i < 9} {incr i} {
        append expected [format {%35.20f %35.20f } [expr {$factor * (16 + 8*$i)}] [expr {-100 + 25*$i}]]
    }
    if {[getEleLoadData 7] ne $expected} {error "incorrect thermal load at factor $factor"}
}
checkLoad 0
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 50
algorithm Newton
integrator LoadControl 0.125
analysis Static
if {[analyze 1] != 0} {error "thermal analysis failed"}
checkLoad 0.25
setTime 0.5
checkLoad 0.25
loadConst -time 0
checkLoad 0.25
timeSeries Linear 2
pattern Plain 9 2 {load 2 0 0 1}
if {[analyze 1] != 0} {error "analysis after loadConst failed"}
checkLoad 0.25
""")
    subprocess.run(
        [find_solver(ROOT), mode, script, "--output", tmp_path / "out"], check=True
    )


def test_python_3d_element_load_data():
    import openseespy.opensees as reference
    import strut.opensees as actual

    def query(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        ops.node(1, 0, 0, 0)
        ops.node(2, 2, 0, 0)
        ops.node(3, 4, 0, 0)
        ops.geomTransf("Linear", 1, 0, 0, 1)
        ops.element("elasticBeamColumn", 2, 1, 2, 1, 100, 40, 1, 1, 1, 1)
        ops.element("elasticBeamColumn", 4, 2, 3, 1, 100, 40, 1, 1, 1, 1)
        ops.timeSeries("Constant", 1, "-factor", 3)
        ops.pattern("Plain", 8, 1)
        ops.eleLoad("-ele", 4, 2, "-type", "-beamPoint", -4, -6, 0.75, 5)
        ops.eleLoad("-ele", 2, "-type", "-selfWeight", 10, 20, 30)
        ops.pattern("Plain", 3, 1)
        ops.eleLoad("-ele", 2, "-type", "-beamUniform", 2, 3, 4)
        data = [ops.getEleLoadData(), ops.getEleLoadData(3), ops.getEleLoadData(8)]
        ops.loadConst("-time", 0)
        data.append(ops.getEleLoadData())
        ops.wipe()
        return data

    assert query(actual) == query(reference)


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_shell_thermal_file_load_data(tmp_path, mode):
    fixtures = ROOT / "tests" / "fixtures" / "strut_parity_geo"
    original = (fixtures / "shell_mitc4_thermal_file.tcl").read_text()
    (tmp_path / "shell_mitc4_thermal_file.dat").write_bytes(
        (fixtures / "shell_mitc4_thermal_file.dat").read_bytes()
    )
    original = original.replace(
        "constraints Plain",
        """if {[llength [getEleLoadData 1]] != 18 || [lindex [getEleLoadData 1] 0] != 0} {
    error "shell thermal data before analysis"
}
constraints Plain""",
    )
    original = original.replace(
        "analyze 9",
        """if {[analyze 1] != 0} {error "shell thermal analysis failed"}
set data [getEleLoadData 1]
if {[lindex $data 0] != 4 || abs([lindex $data 16] - 49.6) > 1.0e-12} {
    error "incorrect temperatures at the applied pattern factor"
}
loadConst -time 0
if {[getEleLoadData 1] ne $data} {error "shell thermal data changed during loadConst"}""",
    )
    script = tmp_path / "shell.tcl"
    script.write_text(original)
    subprocess.run(
        [find_solver(ROOT), mode, script, "--output", tmp_path / "out"], check=True
    )


def test_python_nodal_temperature():
    import openseespy.opensees as reference
    import strut.opensees as actual

    def temperatures(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0, 0, "-Temp", 17.25, "-Mass", 1, 2, 3)
        ops.node(2, 1, 0)
        initial = ops.getNodeTemperature(1), ops.getNodeTemperature(2)
        ops.setNodeTemperature(2, -5.25)
        result = initial, ops.getNodeTemperature(2), ops.nodeMass(1)
        ops.wipe()
        return result

    assert temperatures(actual) == temperatures(reference)


def test_python_commit_tag_and_version():
    import openseespy.opensees as pinned
    import strut.opensees as native

    def run(ops):
        ops.wipe()
        saved = ops.domainCommitTag()
        try:
            ops.model("basic", "-ndm", 1, "-ndf", 1)
            ops.node(1, 0)
            ops.node(2, 1)
            ops.fix(1, 1)
            ops.uniaxialMaterial("Elastic", 1, 20)
            ops.element("truss", 1, 1, 2, 1, 1)
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 1)
            ops.constraints("Plain")
            ops.system("BandGeneral")
            ops.numberer("Plain")
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 1)
            ops.analysis("Static")
            initial = ops.domainCommitTag(-5, 4)
            assert ops.analyze(3) == 0
            after = ops.domainCommitTag()
            ops.wipe()
            return initial, after, ops.domainCommitTag(), ops.pyversion(1), ops.build()
        finally:
            ops.wipe()
            ops.domainCommitTag(saved)

    assert run(native) == run(pinned) == (-5, -2, -2, "3.8.0.0", None)


def test_python_thread_count_controls_solver(monkeypatch):
    import strut.opensees as ops

    monkeypatch.setenv("STRUT_THREADS", "2")
    assert ops.getNumThreads() == 2
    assert ops.setNumThreads(3) is None
    assert ops.getNumThreads() == 3
    ops.setNumThreads(0)
    assert ops.getNumThreads() == 1
    with pytest.raises(ops.OpenSeesError):
        ops.setNumThreads("3")


def test_linear_3d_displacement_beam_bending_tangent():
    import openseespy.opensees as reference
    import strut.opensees as actual

    def coupling(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 3, "-ndf", 6)
            ops.node(1, 0, 0, 0)
            ops.node(2, 0, 0, 0.0185)
            ops.fix(1, 1, 1, 1, 1, 1, 1)
            ops.section("Elastic", 1, 25_000_000, 0.785, 0.049, 0.049, 9_615_385, 0.098)
            ops.geomTransf("Linear", 1, 0, -1, 0)
            ops.beamIntegration("Legendre", 1, 1, 3)
            ops.element("dispBeamColumn", 1, 1, 2, 1, 1)
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 1, 0, 0, 0, 0, 0)
            ops.system("FullGeneral")
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.integrator("LoadControl", 1)
            ops.algorithm("Newton")
            ops.analysis("Static")
            assert ops.analyze(1) == 0
            tangent = ops.printA("-ret")
            return tangent[4], tangent[9]
        finally:
            ops.wipe()

    # Summing the basic moments after scaling by 1/L changes these couplings
    # by one ULP on this beam.
    assert coupling(actual) == coupling(reference)
