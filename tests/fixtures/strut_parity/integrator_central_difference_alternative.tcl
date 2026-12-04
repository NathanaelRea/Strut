wipe
model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
mass 2 2
uniaxialMaterial Elastic 1 30
element zeroLength 1 1 2 -mat 1 -dir 1
rayleigh 0.4 0 0 0
timeSeries Trig 1 0 2.4 0.83 -factor 1.3
pattern Plain 1 1 {load 2 3}
recorder Node -file disp.out -time -precision 16 -node 2 -dof 1 disp
recorder Node -file vel.out -time -precision 16 -node 2 -dof 1 vel
recorder Node -file acc.out -time -precision 16 -node 2 -dof 1 accel
recorder Element -file force.out -time -precision 16 -ele 1 force
constraints Plain
numberer Plain
system BandGeneral
algorithm Linear
integrator CentralDifferenceAlternative
analysis Transient
if {[analyze 120 0.02] != 0} {error "central difference analysis"}
wipe
