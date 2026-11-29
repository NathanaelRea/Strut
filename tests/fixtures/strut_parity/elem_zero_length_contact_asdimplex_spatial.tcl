wipe
model BasicBuilder -ndm 3 -ndf 3
node 1 0.0 0.0 0.0
node 2 0.0 0.0 0.0
fix 1 1 1 1

uniaxialMaterial Elastic 10 180.0
element zeroLength 10 1 2 -mat 10 10 10 -dir 1 2 3
element zeroLengthContactASDimplex 1 1 2 10000.0 4000.0 0.35 -orient 0.0 0.0 1.0

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file contact.out -ele 1 force

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 0.0 -1.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30 0
algorithm Newton
integrator DisplacementControl 2 3 -0.001
analysis Static
analyze 5
loadConst -time 0.0

timeSeries Linear 2
pattern Plain 2 2 {
    load 2 1.0 0.45 0.0
}
foreach {du steps} {0.002 9 -0.002 18 0.002 14 -0.002 10} {
    integrator DisplacementControl 2 1 $du
    analyze $steps
}
