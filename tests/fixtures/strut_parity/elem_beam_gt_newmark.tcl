wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 3 0
fix 1 1 1 1
mass 2 8 8 1.7
uniaxialMaterial Steel01 1 3 900 0.05
uniaxialMaterial Steel01 2 4 600 0.08
uniaxialMaterial Elastic 3 500
element BeamGT 1 1 2 1 2 3 0.25 0.35 0.3 1
recorder Node -file node_disp.out -precision 16 -node 2 -dof 1 2 3 disp
recorder Node -file node_vel.out -precision 16 -node 2 -dof 1 2 3 vel
recorder Element -file ele_defo_force.out -precision 16 -ele 1 defoANDforce
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 60
algorithm Newton
timeSeries Path 1 -time {0 .45 .93 1.56 2.5} -values {0 1 -0.6 0.3 0}
pattern Plain 1 1 {load 2 -0.7 0.05 0.025}
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 120 0.02] != 0} {error analysis}
wipe
