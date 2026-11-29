# LeadRubberX with applied axial load and biaxial shear.
wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 0.3 -mass 25000 25000 2000 0 0 0
node 3 0 0 0.3
fix 1 1 1 1 1 1 1
fix 2 0 0 0 1 1 0
fix 3 1 1 1 1 1 1
uniaxialMaterial Elastic 1 200000
element LeadRubberX 1 1 2 70000 0.125 600000 1600000000 0.075 0.56 0.0027 0.008 15 0 0 1 -0.9 -0.4 0 10 0.5 1 0.4 200 300 0.015 11200 130 50 1.41e-5 1 1 1 1 0
element zeroLength 2 3 2 -mat 1 1 -dir 1 2

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file localForce.out -ele 1 localForce
recorder Element -precision 16 -file basicForce.out -ele 1 basicForce
recorder Element -precision 16 -file basicDisplacement.out -ele 1 basicDisplacement

timeSeries Linear 1
pattern Plain 1 1 {load 2 0 0 -500000 0 0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 100 0
algorithm Newton
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "bearing preload failed"}
loadConst -time 0

timeSeries Linear 2
pattern Plain 2 2 {load 2 1 0.4 0 0 0 0}
foreach {du steps} {0.011 12 -0.011 24 0.011 26 -0.011 14} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $steps] != 0} {error "bearing cyclic shear failed"}
}
loadConst -time 0
timeSeries Path 3 -dt 1 -values {0 0.0037 -0.0009 0.0032 -0.0007}
pattern Plain 3 3 {
    sp 2 1 0
    sp 2 2 0
    sp 2 3 1
}
wipeAnalysis
constraints Penalty 1e11 1e11
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 100 0
algorithm Newton
integrator LoadControl 0.02
analysis Static
if {[analyze 200] != 0} {error "bearing cavitation or recovery failed"}
