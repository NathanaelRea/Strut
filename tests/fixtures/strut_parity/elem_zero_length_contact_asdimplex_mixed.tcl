wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0.0 0.0
fix 1 1 1 1
model BasicBuilder -ndm 2 -ndf 2
node 2 0.0 0.001
node 3 0.0 0.001
fix 3 1 1
uniaxialMaterial Elastic 10 180.0
element zeroLength 10 3 2 -mat 10 10 -dir 1 2
element zeroLengthContactASDimplex 1 1 2 10000.0 4000.0 0.35 -orient 0.0 1.0 0.0
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 disp
recorder Element -precision 16 -file contact.out -ele 1 force
recorder Element -precision 16 -file gap.out -ele 1 localDisplacement
recorder Element -precision 16 -file normal.out -ele 1 normalContactForce
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 -1.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30 0
algorithm Newton
integrator DisplacementControl 2 2 -0.0007
analysis Static
foreach {du steps} {-0.0007 7 0.0007 10 -0.0007 7} {
    integrator DisplacementControl 2 2 $du
    if {[analyze $steps] != 0} {error "mixed ASD contact failed"}
}
