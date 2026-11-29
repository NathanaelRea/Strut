# LeadRubberX with applied axial load and biaxial shear.
wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 0.3 -mass 25000 25000 2000 0 0 0
node 3 0 0 0.3
fix 1 1 1 1 1 1 1
fix 2 0 0 0 1 1 1
fix 3 1 1 1 1 1 1
uniaxialMaterial Elastic 1 200000
element LeadRubberX 1 1 2 70000 0.125 600000 1600000000 0.075 0.56 0.0027 0.008 15 0 0 1 -0.9 -0.4 0 10 0.5 1 0.4 200 300 0.015 11200 130 50 1.41e-5 1 1 1 1 1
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

wipeAnalysis
recorder Node -precision 16 -file vel.out -node 2 -dof 1 2 3 vel
timeSeries Path 2 -dt 0.08 -values {0 4 9 11 7 0 -7 -11 -9 -2 4 9 11 6 0 -7 -10 -6 -2 0 0}
timeSeries Path 3 -dt 0.08 -values {0 0 1 3 4 3 0 -3 -5 -4 -1 2 5 4 1 -3 -5 -3 0 0 0}
pattern UniformExcitation 2 1 -accel 2
pattern UniformExcitation 3 2 -accel 3
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 100 0
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 80 0.02] != 0} {error "bearing transient failed"}
