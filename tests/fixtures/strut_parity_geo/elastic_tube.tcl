wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 0
fix 1 1 1 1 1 1 1
section ElasticTube 1 30000 .25 .56 .07
element zeroLengthSection 1 1 2 1
recorder Node -file deformation.out -precision 16 -time -node 2 -dof 1 2 3 4 5 6 disp
recorder Element -file force.out -precision 16 -time -ele 1 force
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 2 3 4 5 6}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 15
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
