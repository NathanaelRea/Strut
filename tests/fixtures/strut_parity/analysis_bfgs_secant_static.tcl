wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 0.0 0.0
fix 1 1 1
uniaxialMaterial Steel02 1 0.4 9.0 0.18 12.0 0.925 0.15
uniaxialMaterial Steel02 2 0.25 7.0 0.3 10.0 0.925 0.15
uniaxialMaterial Steel02 3 0.6 11.0 0.22 12.0 0.925 0.15
uniaxialMaterial Steel02 4 0.35 8.0 0.32 10.0 0.925 0.15
element zeroLength 1 1 2 -mat 1 2 -dir 1 2
element zeroLength 2 1 2 -mat 3 4 -dir 1 2

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.4
}
recorder Node -precision 16 -file disp.out -time -node 2 -dof 1 2 disp
recorder Element -precision 16 -file force.out -time -ele 1 2 force
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 35 0
algorithm BFGS -secant -count 4
integrator DisplacementControl 2 1 0.025
analysis Static
if {[analyze 10] != 0} {
    error "BFGS -secant first displacement stage failed"
}
integrator DisplacementControl 2 1 -0.025
if {[analyze 20] != 0} {
    error "BFGS -secant reversal failed"
}
