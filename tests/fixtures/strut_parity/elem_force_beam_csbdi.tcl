wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 180
fix 1 1 1 1
section Elastic 1 29000 12 400 600 0.8
geomTransf Corotational 1
element forceBeamColumnCSBDI 1 1 2 5 1 1
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 2 3 reaction
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file sec1_force.out -ele 1 section 1 force
recorder Element -precision 16 -file sec1_def.out -ele 1 section 1 deformation
recorder Element -precision 16 -file sec3_force.out -ele 1 section 3 force
recorder Element -precision 16 -file sec3_def.out -ele 1 section 3 deformation
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1.0e-9 50 0
algorithm Newton
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.5 -480.0 0
    eleLoad -ele 1 -type -beamUniform 0.02
}
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "CSBDI axial preload failed"}
loadConst -time 0.0
timeSeries Linear 2
pattern Plain 2 2 {load 2 1.0 0 0}
foreach {du count} {0.20 30 -0.20 70 0.20 80 -0.20 90 0.20 50} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $count] != 0} {error "CSBDI cyclic step failed"}
}
wipe
