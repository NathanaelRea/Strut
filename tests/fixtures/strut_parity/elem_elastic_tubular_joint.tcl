wipe
model BasicBuilder -ndm 2 -ndf 3
node 11 0 0
node 29 3.6 2.4
fix 11 1 1 1
element elasticTubularJoint 6 11 29 0.26 55 210e9 0.6 0.02 90
timeSeries Path 9 -dt 1 -values {0 1 -0.5 0.8 -1 0.4 0}
pattern Plain 1 9 {load 29 8200 3100 -600}
recorder Node -precision 16 -file deformation.out -node 29 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 6 force
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.e-11 12
algorithm Newton
integrator LoadControl 0.2
analysis Static
analyze 30
