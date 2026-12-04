wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1
mass 2 1.0 0.0

uniaxialMaterial Elastic 1 200
uniaxialMaterial ElasticPowerFunc 2 0.8 -coefficients 50 400 -exponents 1 1.5
element truss 1 1 2 1.0 1
element twoNodeLink 2 1 2 -mat 2 -dir 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Node -precision 16 -file vel.out -node 2 -dof 1 vel
recorder Element -precision 16 -file damper_force.out -ele 2 basicForce

timeSeries Path 1 -dt 0.05 -values {0 4 7 3 -8 -7 -4 0 6 7 3 -8 -7 -4 0 0}
pattern Plain 1 1 {load 2 1.0 0.0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 100
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 15 0.05
