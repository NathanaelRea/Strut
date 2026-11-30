wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 0.0 0.0
fix 1 1 1

uniaxialMaterial Elastic 10 180.0
element zeroLength 10 1 2 -mat 10 10 -dir 1 2
element zeroLengthContactASDimplex 1 1 2 10000.0 4000.0 0.35 -orient 0.0 1.0 0.0 -intType 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 disp
recorder Element -precision 16 -file contact.out -ele 1 force
recorder Element -precision 16 -file local.out -ele 1 localForce
recorder Element -precision 16 -file predictor.out -ele 1 localForceImplex
recorder Element -precision 16 -file slip.out -ele 1 slip
recorder Element -precision 16 -file cres.out -ele 1 cres

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 -1.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30 0
algorithm Newton
integrator DisplacementControl 2 2 -0.001
analysis Static
analyze 5
loadConst -time 0.0

timeSeries Linear 2
pattern Plain 2 2 {
    load 2 1.0 0.0
}
foreach {du steps} {0.002 9 -0.002 18 0.002 14 -0.002 10} {
    integrator DisplacementControl 2 1 $du
    analyze $steps
}
