wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 0
fix 1 1 1 1
section ElasticBD 1 30000 .37 .61 12000 .79
element zeroLengthSection 1 1 2 1
recorder Node -file deformation.out -precision 16 -time -node 2 -dof 1 2 3 disp
recorder Element -file force.out -precision 16 -time -ele 1 force
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 2 3}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 15
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
