wipe
model basic -ndm 3 -ndf 3
node 1 0 0 0
node 2 2 0 0
fix 1 1 1 1
fix 2 0 1 1
mass 2 2.5 0 0
uniaxialMaterial Elastic 1 300
element truss 1 1 2 0.5 1
rayleigh 0.2 0 0 0
timeSeries Path 1 -dt 0.05 -values {0 1 0.7 -0.5 -1 0.3 0 0 0}
pattern Plain 1 1 {load 2 10 0 0}
recorder Node -file disp.out -precision 17 -time -node 2 -dof 1 2 3 disp
recorder Node -file vel.out -precision 17 -time -node 2 -dof 1 2 3 vel
recorder Node -file accel.out -precision 17 -time -node 2 -dof 1 2 3 accel
recorder Node -file reaction.out -precision 17 -time -node 1 2 -dof 1 2 3 reaction
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 24 0.025] != 0} {error "Transient analysis failed"}
