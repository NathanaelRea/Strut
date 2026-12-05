wipe
model basic -ndm 2 -ndf 3

node 1 0.0 0.0
node 2 4.0 0.0
fix 1 1 1 1

geomTransf Corotational 1
element elasticBeamColumn 1 1 2 2.0 10000.0 0.5 1

recorder Element -file global_force.out -ele 1 globalForces
recorder Element -file local_force.out -ele 1 localForces

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 100.0 0.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 20 0
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
