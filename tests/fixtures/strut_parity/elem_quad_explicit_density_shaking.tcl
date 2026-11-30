wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 0.5
node 4 0 0.5
fix 1 1 1
fix 2 1 1
equalDOF 4 3 1 2
nDMaterial ElasticIsotropic 1 34000 0.24 1.9
element quad 1 3 4 1 2 0.7 PlaneStrain 1 0.0 1.3 0.0 0.0
recorder Node -file disp.out -time -node 4 -dof 1 2 disp
timeSeries Constant 1
pattern UniformExcitation 1 1 -accel 1
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 10
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 3 0.01
wipe
