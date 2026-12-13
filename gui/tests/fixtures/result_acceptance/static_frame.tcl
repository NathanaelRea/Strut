wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 4 0
node 3 0 3
node 4 4 3
node 5 0 5.5
node 6 4 5.5
fix 1 1 1 1
fix 2 1 1 1
geomTransf Linear 1
element elasticBeamColumn 11 1 3 0.12 200000 0.008 1
element elasticBeamColumn 12 2 4 0.10 200000 0.005 1
element elasticBeamColumn 13 3 5 0.12 200000 0.006 1
element elasticBeamColumn 14 4 6 0.10 200000 0.004 1
element elasticBeamColumn 21 3 4 0.09 200000 0.003 1
element elasticBeamColumn 22 5 6 0.09 200000 0.003 1
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 5 -2 0
    load 6 12 -8 1
    eleLoad -ele 22 -type -beamUniform -3 0.5
}
recorder Node -file disp.out -precision 17 -time -node 1 2 3 4 5 6 -dof 1 2 disp
recorder Node -file reaction.out -precision 17 -time -node 1 2 -dof 1 2 reaction
recorder Element -file unloaded_member.out -precision 17 -time -ele 13 localForce
recorder Element -file member.out -precision 17 -time -ele 22 localForce
recorder Element -file columns.out -precision 17 -time -ele 11 12 13 14 globalForce
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "Static analysis failed"}
