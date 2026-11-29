# Independently ramp a tip load and a distributed beam load, then freeze both.
wipe
model basic -ndm 2 -ndf 3
node 1 0.0 0.0
node 2 4.0 0.0
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 1.0 1000.0 2.0 1

timeSeries Linear 1 -factor 2.0
timeSeries Trig 2 0.0 1.0 1.0 -factor 3.0
pattern Plain 1 1 {
    load 2 1.0 -3.0 0.0
}
pattern Plain 2 2 {
    load 2 -2.0 0.0 0.0
    eleLoad -ele 1 -type -beamUniform -4.0 0.0
}

recorder Node -file disp.out -node 2 -dof 1 2 3 disp
recorder Node -file reaction.out -node 1 -dof 1 2 3 reaction
recorder Element -file force.out -ele 1 force
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 10 0
algorithm Newton
integrator LoadControl 0.05
analysis Static
analyze 7
loadConst -time 0.0

pattern Plain 3 1 {
    load 2 0.0 0.0 1.0
}
analyze 4
