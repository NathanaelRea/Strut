wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 0
node 3 0 1
fix 1 1 1 1
fix 2 0 0 1
fix 3 1 1 1
mass 2 1 1 0
uniaxialMaterial Elastic 1 100
uniaxialMaterial Elastic 2 70
uniaxialMaterial Steel01 3 4 180 0.15
element ZeroLengthVG_HG 1 1 2 3 -mat 1 3 -dir 2 1 -tol 1.0e-12 -doRayleigh 1
element zeroLength 2 1 2 -mat 2 2 -dir 1 2
rayleigh 0 0.001 0.002 0.003

set responses {
    force forces globalForces globalforces
    basicForce basicForces localForce localForces
    defo deformation deformations basicDeformation
    basicStiffness defoANDforce deformationANDforces deformationsANDforces
    dampingForces rayleighForces
    {material 1 stress} {material 2 stressStrainTangent} {material 2 plasticStrain}
    {material 2 energy} {material 2 Energy} {material 2 TempElong} {material 2 tempANDelong}
}
if {![info exists env(STRUT_GATE_QUERY)]} {
    # The general Tcl fixture comparator requires at least one response column.
    # Compare the time-only recorders separately in the response harness.
    if {[info exists env(STRUT_GATE_REJECTED_RECORDERS)]} {
        set responses {globalForce basicDeformations dampingForce {material 3 stress}}
    }
    foreach response $responses {
        set filename [join $response _]
        recorder Element -time -precision 12 -file $filename.out -ele 1 {*}$response
    }
}

timeSeries Linear 1
pattern Plain 1 1 {load 2 120 -35 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 10 0.02] != 0} {error "VG/HG transient failed"}
if {[info exists env(STRUT_GATE_QUERY)]} {
    set response [eleResponse 1 {*}$env(STRUT_GATE_QUERY)]
    puts "GATE_RESPONSE $response"
}
wipe
