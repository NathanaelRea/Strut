# Both Plain patterns act at each Newmark step, until one is removed.
wipe
model basic -ndm 2 -ndf 3
node 1 0.0 0.0
node 2 4.0 0.0 -mass 1.0 2.0 1.0
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 1.0 1000.0 2.0 1

timeSeries Linear 1 -factor 2.0
timeSeries Trig 2 0.0 1.0 0.8 -factor 3.0
pattern Plain 1 1 {
    load 2 1.0 -3.0 0.0
    eleLoad -ele 1 -type -beamUniform 0.0 2.0
}
pattern Plain 2 2 {
    load 2 -2.0 0.0 0.0
    eleLoad -ele 1 -type -beamUniform -4.0 0.0
}

recorder Node -file disp.out -time -node 2 -dof 1 2 3 disp
recorder Element -file force.out -ele 1 force
constraints Plain
numberer Plain
system BandGeneral
algorithm Linear
integrator Newmark 0.5 0.25
analysis Transient
analyze 35 0.01
remove loadPattern 2
analyze 25 0.01
