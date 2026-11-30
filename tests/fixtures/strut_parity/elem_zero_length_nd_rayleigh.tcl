wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 0 0
fix 1 1 1 1
fix 2 0 0 1
mass 2 0.61 0.43 0
nDMaterial ElasticIsotropic 1 6000 0.25
element zeroLengthND 1 1 2 1 -orient 0.8 0.6 0 -0.6 0.8 0
rayleigh 0.15 0.02 0.01 0.03
timeSeries Trig 1 0.0 3.0 0.53 -factor 5.0
pattern UniformExcitation 1 1 -accel 1
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 disp
recorder Node -precision 16 -file accel.out -node 2 -dof 1 2 accel
recorder Element -precision 16 -file force.out -ele 1 force
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 60 0.01] != 0} {error "zeroLengthND transient failed"}
