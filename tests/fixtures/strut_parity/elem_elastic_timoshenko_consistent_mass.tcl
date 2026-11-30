wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0.0 0.0 0.0
node 2 2.4 1.0 0.5
fix 1 1 1 1 1 1 1
geomTransf Linear 1 0 0 1
section Elastic 1 30000 0.38 0.021 0.014 4500 0.011 0.316 0.421
element ElasticTimoshenkoBeam 1 1 2 1 1 -mass 2.1 -cMass
timeSeries Trig 1 0.0 3.0 0.53 -factor 5.0
timeSeries Trig 2 0.0 3.0 0.71 -factor 2.0
pattern UniformExcitation 1 2 -accel 1
pattern UniformExcitation 2 3 -accel 2
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 4 5 6 disp
recorder Node -precision 16 -file accel.out -node 2 -dof 1 2 3 4 5 6 accel
recorder Element -precision 16 -file force.out -ele 1 force
constraints Plain
numberer Plain
system UmfPack
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 60 0.01] != 0} {error "consistent mass transient failed"}
