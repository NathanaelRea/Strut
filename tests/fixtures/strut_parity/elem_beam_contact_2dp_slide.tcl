wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
fix 1 1 1 1
fix 2 1 1 1
model basic -ndm 2 -ndf 2
node 3 1 0.1
node 4 1 0.1
fix 4 1 1
uniaxialMaterial Elastic 2 200
element zeroLength 2 4 3 -mat 2 -dir 1
nDMaterial ContactMaterial2D 1 0.3 200 1 0.0
element BeamContact2Dp 1 1 2 3 1 0.2 10000 1
timeSeries Linear 1
pattern Plain 1 1 {load 3 30 -20}
recorder Node -precision 16 -file disp.out -time -node 3 -dof 1 2 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file scalar.out -time -ele 1 forcescalar
recorder Element -precision 16 -file friction.out -time -ele 1 frictionforce
recorder Element -precision 16 -file primary.out -time -ele 1 primaryforce
recorder Element -precision 16 -file gap.out -time -ele 1 gap
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 30
algorithm Newton
integrator LoadControl 0.2
analysis Static
analyze 5
