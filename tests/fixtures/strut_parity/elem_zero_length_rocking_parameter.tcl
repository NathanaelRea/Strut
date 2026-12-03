wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 0 0
fix 1 1 1 1
uniaxialMaterial Elastic 10 500
element zeroLength 10 1 2 -mat 10 10 10 -dir 1 2 3
element zeroLengthRocking 7 1 2 20 0.35 0.17 1600 -orient 0 1 0 -1 0 0 -xi 0.002 -dTol 0.0005 -vTol 0.002
timeSeries Path 1 -dt 10 -values {0 1 -1 0.6 0 0 0 0}
pattern Plain 1 1 { load 2 3 0.5 7 }
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 7 force
recorder Element -precision 16 -file rotation.out -ele 7 deformation
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 90
algorithm Newton
integrator LoadControl 1
analysis Static
parameter 1 element 7 kappa
analyze 12
updateParameter 1 2500
analyze 11
setParameter -value 40 -ele 7 kr
analyze 12
