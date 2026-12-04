wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 3 0
fix 1 1 1 1 1 1 1
section Elastic 1 1000 2 0.6 0.5 400 0.2 0.8 0.7
element twoNodeLinkSection 1 1 2 1 -shearDist 0.3 0.8 -pDelta 0.2 0.3 0.1 0.4
timeSeries Linear 1
pattern Plain 1 1 {load 2 4 12 -5 2 3 -4}
recorder Node -precision 16 -file disp.out -time -node 2 -dof 1 2 3 4 5 6 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file basic.out -time -ele 1 defoANDforce
recorder Element -precision 16 -file local.out -time -ele 1 localForce
recorder Element -precision 16 -file xaxis.out -time -ele 1 xaxis
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-13 30
algorithm Newton
integrator LoadControl 0.2
analysis Static
analyze 5
