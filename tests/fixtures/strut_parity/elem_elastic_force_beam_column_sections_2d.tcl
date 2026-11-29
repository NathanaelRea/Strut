wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0.0 0.0
node 2 3.0 1.0
fix 1 1 1 1
geomTransf PDelta 1
uniaxialMaterial Steel01 1 46 30000 0.07
uniaxialMaterial Steel02 2 51 28000 0.05 18 0.92 0.13
section Fiber 1 {
    fiber -0.21 0 0.09 1
    fiber 0 0 0.06 2
    fiber 0.23 0 0.11 2
}
section Fiber 2 {
    fiber -0.27 0 0.08 2
    fiber 0.19 0 0.16 1
}
section Elastic 3 22000 0.32 0.015 4200 0.36
beamIntegration Trapezoidal 9 5 1 2 3 2 3
element elasticForceBeamColumn 1 1 2 1 9
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file local_force.out -ele 1 localForce
recorder Element -precision 16 -file section_force.out -ele 1 section 1 force
recorder Element -precision 16 -file section_defo.out -ele 1 section 1 deformation
recorder Element -precision 16 -file end_section_force.out -ele 1 section 5 force
recorder Element -precision 16 -file end_section_defo.out -ele 1 section 5 deformation
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 -5.0 -1.6 0.0
    eleLoad -ele 1 -type -beamUniform 0.05 0.04
    eleLoad -ele 1 -type -beamPoint 0.08 0.4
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
pattern Plain 2 2 {load 2 0.25 1.00 0.12}
foreach {du steps} {0.010 8 -0.010 16 0.010 12} {
    integrator DisplacementControl 2 2 $du
    if {[analyze $steps] != 0} {error "cycle failed"}
}
