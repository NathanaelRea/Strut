wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 -0.8
node 2 0.5 0
node 3 0 0.8
node 4 -0.5 0
uniaxialMaterial Steel01 1 2.5 200 0.48
uniaxialMaterial Steel01 2 0.7 40 0.49
element Joint2D 1 1 2 3 4 90 0 0 2 0 1 0
timeSeries Path 1 -dt 1 -values {0 1 2 3 4 5 6 7 8 7 6 5 4 3 2 1 0 -1 -2 -3 -4 -5 -6 -7 -8 -7 -6 -5 -4 -3 -2 -1 0 1 2 3 4 5 4 3 2 1 0}
pattern Plain 1 1 {load 3 1 0 0.6}
fix 90 1 1 0 1
recorder Node -precision 16 -file disp.out -node 90 -dof 3 disp
recorder Element -precision 16 -file moment.out -ele 1 moment
recorder Element -precision 16 -file deformation.out -ele 1 deformation
recorder Element -precision 16 -file spring.out -ele 1 spring 3 stressStrain
recorder Node -precision 16 -file rotation.out -node 3 -dof 3 disp
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 50
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 40] != 0} {error "Joint2D cycle failed"}
