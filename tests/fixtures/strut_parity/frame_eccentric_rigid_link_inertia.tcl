wipe
model basic -ndm 2 -ndf 3

node 1 0.0 0.0
node 2 0.0 2.0
node 3 0.2 2.1
fix 1 1 1 1
rigidLink beam 2 3
mass 2 1.0 1.0 0.2
mass 3 2.0 3.0 0.4

geomTransf Linear 1
element elasticBeamColumn 1 1 2 1.0 200.0 0.5 1
uniaxialMaterial ViscousDamper 2 120.0 8.0 0.55 0.0 1 1e-6 1e-10 15
element twoNodeLink 2 1 2 -mat 2 -dir 2
rayleigh 0.4 0.0 0.0 0.0

recorder Node -precision 16 -file disp.out -node 2 3 -dof 1 2 3 disp
recorder Node -precision 16 -file vel.out -node 2 3 -dof 1 2 3 vel
recorder Node -precision 16 -file accel.out -node 2 3 -dof 1 2 3 accel
recorder Element -precision 16 -file damper_force.out -ele 2 basicForce

timeSeries Path 1 -dt 0.05 -values {0 4 7 3 -8 -7 -4 0 6 7 3 -8 -7 -4 0 0}
pattern Plain 1 1 {load 2 1.0 0.3 0.0}
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 100
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 15 0.05
