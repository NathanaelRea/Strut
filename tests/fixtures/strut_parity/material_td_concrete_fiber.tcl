wipe
model basic -ndm 2 -ndf 3

node 1 0 0
node 2 0 0
fix 1 1 1 1
fix 2 0 1 1

uniaxialMaterial TDConcreteMC10NL 1 -35 -7 -0.006 3 30000 31000 0.4 7 -0.0001 1 -0.0004 50 0.2 1 1.5 25 0 0.5
uniaxialMaterial Elastic 2 30000
section Fiber 1 {
    fiber 0.5 0 1 1
    fiber -0.5 0 1 1
    fiber 0 0 1 2
}
element zeroLengthSection 1 1 2 1

recorder Node -time -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force

timeSeries Constant 1
pattern Plain 1 1 {
    load 2 -25 0 0
}

constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 20
algorithm Newton
integrator LoadControl 1
analysis Static

setTime 27
setCreep 0
analyze 1
setCreep 1
integrator LoadControl 7
analyze 5
