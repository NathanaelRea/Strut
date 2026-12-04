wipe
model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
uniaxialMaterial Steel01 1 0.12 2.0 0.13
element zeroLength 1 1 2 -mat 1 -dir 1
timeSeries Path 1 -time {0 1 2 3 4} -values {0 .24 -.17 0 0}
pattern Plain 1 1 {load 2 1}
recorder Node -file disp.out -time -precision 16 -node 2 -dof 1 disp
recorder Element -file force.out -time -precision 16 -ele 1 force
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1.0e-10 50
algorithm BFGS -secant -count 5
integrator LoadControl .025
analysis Static
if {[analyze 120] != 0} {error "BFGS analysis"}
wipe
