wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0.0 0.0 0.0
node 2 3.0 1.0 0.5
fix 1 1 1 1 1 1 1
geomTransf PDelta 1 0 0 1
uniaxialMaterial Steel01 1 46 30000 0.07
uniaxialMaterial Steel02 2 51 28000 0.05 18 0.92 0.13
section Fiber 1 -GJ 110 {
    fiber -0.21 -0.15 0.07 1
    fiber -0.21 0.17 0.06 2
    fiber 0.23 -0.15 0.10 2
    fiber 0.23 0.17 0.09 1
}
section Fiber 2 -GJ 120 {
    fiber -0.24 -0.13 0.06 2
    fiber -0.20 0.16 0.08 1
    fiber 0.20 -0.13 0.11 1
    fiber 0.23 0.16 0.08 2
}
section Elastic 3 22000 0.32 0.014 0.018 5000 0.020 0.4 0.5
beamIntegration HingeRadauTwo 9 1 0.34 3 0.38 2
element elasticForceBeamColumn 1 1 2 1 9
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 4 5 6 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file local_force.out -ele 1 localForce
recorder Element -precision 16 -file section_force.out -ele 1 section 1 force
recorder Element -precision 16 -file section_defo.out -ele 1 section 1 deformation
recorder Element -precision 16 -file end_section_force.out -ele 1 section 5 force
recorder Element -precision 16 -file end_section_defo.out -ele 1 section 5 deformation
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 -5.0 -1.6 -0.8 0.0 0.0 0.0
    eleLoad -ele 1 -type -beamUniform 0.05 -0.04 0.03
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40 0
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "preload failed"}
loadConst -time 0.0
timeSeries Linear 2
pattern Plain 2 2 {load 2 0.25 1.00 0.64 0.12 -0.09 0.07}
foreach {du steps} {0.010 8 -0.010 16 0.010 12} {
    integrator DisplacementControl 2 2 $du
    if {[analyze $steps] != 0} {error "cycle failed"}
}
