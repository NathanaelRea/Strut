wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
fix 1 1 1 1
section Elastic 1 1000 2 0.5 400 0.8
element twoNodeLinkSection 1 1 2 1 -shearDist 0.3 -pDelta 0.2 0.4 -mass 2 -doRayleigh
timeSeries Linear 1
pattern Plain 1 1 {load 2 12 4 3}
recorder Node -precision 16 -file disp.out -time -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file basic.out -time -ele 1 defoANDforce
recorder Element -precision 16 -file section.out -time -ele 1 section force
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-13 20
algorithm Newton
integrator LoadControl 0.2
analysis Static
analyze 5
