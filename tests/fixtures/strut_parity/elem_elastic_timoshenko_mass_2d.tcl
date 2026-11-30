wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0.0 0.0
node 2 2.4 1.0
fix 1 1 1 1
geomTransf PDelta 1
section Elastic 1 30000 0.38 0.021 4500 0.316
element ElasticTimoshenkoBeam 1 1 2 1 1 -mass 2.1 -cMass
timeSeries Trig 1 0.0 3.0 0.53 -factor 5.0
pattern UniformExcitation 1 2 -accel 1
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Node -precision 16 -file accel.out -node 2 -dof 1 2 3 accel
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file localForce.out -ele 1 localForce
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 60 0.01] != 0} {error "consistent mass transient failed"}
