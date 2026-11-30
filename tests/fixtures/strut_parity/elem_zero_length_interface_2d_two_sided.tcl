wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0.6 0.0
node 2 0.6 0.0
node 3 -0.2 0.0
equalDOF 2 3 1 2
model BasicBuilder -ndm 2 -ndf 3
node 11 -0.5 0.0
node 12 0.5 0.0
fix 1 1 1
fix 11 1 1 1
fix 12 1 1 1

uniaxialMaterial Elastic 10 180.0
element zeroLength 10 1 2 -mat 10 10 -dir 1 2
element zeroLengthInterface2D 1 -sNdNum 2 -pNdNum 2 -dof 2 3 -Nodes 2 3 11 12 10000.0 4000.0 20.0

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 disp
recorder Element -precision 16 -file contact.out -ele 1 force
recorder Element -precision 16 -file pressure.out -ele 1 pressure
recorder Element -precision 16 -file gap.out -ele 1 gap
recorder Element -precision 16 -file stiffness.out -ele 1 stiffness


timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 1.0
}
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30 0
algorithm Newton
integrator DisplacementControl 2 2 0.001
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
