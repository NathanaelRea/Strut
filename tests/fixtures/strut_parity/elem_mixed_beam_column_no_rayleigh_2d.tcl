wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0.0 0.0
node 2 2.4 1.0
fix 1 1 1 1
mass 2 0.4 0.7 0.05
geomTransf Linear 1
section Elastic 1 30000 0.38 0.021
beamIntegration Lobatto 9 1 4
element mixedBeamColumn 1 1 2 1 9 -mass 2.1 -doRayleigh 0
rayleigh 0.45 0.015 0.018 0.021
timeSeries Trig 1 0.0 3.0 0.53 -factor 5.0
pattern UniformExcitation 1 2 -accel 1
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Node -precision 16 -file accel.out -node 2 -dof 1 2 3 accel
recorder Element -precision 16 -file force.out -ele 1 force
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 60 0.01] != 0} {error "mixed beam Rayleigh transient failed"}
