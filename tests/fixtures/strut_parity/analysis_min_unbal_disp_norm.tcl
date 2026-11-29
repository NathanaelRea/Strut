# The corotational truss changes the tangent determinant at its first limit point.
# The horizontal apex stiffness keeps the first ProfileSPD pivot positive.
wipe
model basic -ndm 2 -ndf 2
node 1 -1.0 0.0
node 2  1.0 0.0
node 3  0.0 0.1
fix 1 1 1
fix 2 1 1
uniaxialMaterial Elastic 1 1000.0
element corotTruss 1 1 3 1.0 1
element corotTruss 2 2 3 1.0 1
timeSeries Linear 1
pattern Plain 1 1 { load 3 0.0 -1.0 }

recorder Node -precision 16 -time -file displacement.out -node 3 -dof 2 disp
recorder Element -precision 16 -file force.out -ele 1 2 force
constraints Plain
numberer Plain
system $linearSOE
test NormDispIncr 1.0e-12 10
algorithm Newton
integrator MinUnbalDispNorm 0.13 2 0.07 0.23 {*}$signArgs
analysis Static
for {set i 0} {$i < 10} {incr i} {
    if {$i == 3} { algorithm ModifiedNewton }
    if {$i == 5} { algorithm NewtonLineSearch }
    if {[analyze 1] != 0} { error "MinUnbalDispNorm step $i failed" }
    getTime
}
