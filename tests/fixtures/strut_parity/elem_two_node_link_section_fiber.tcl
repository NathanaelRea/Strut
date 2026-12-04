wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 3 4
fix 1 1 1 1
fix 2 0 1 0
uniaxialMaterial Steel01 1 5 1000 0.05
section Fiber 1 {
    fiber -1 0 1 1
    fiber 1 0 2 1
}
element twoNodeLinkSection 1 1 2 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 8 0 3}
recorder Node -precision 16 -file disp.out -time -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file basic.out -time -ele 1 defoANDforce
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-13 20
algorithm Newton
integrator LoadControl 0.2
analysis Static
analyze 5
