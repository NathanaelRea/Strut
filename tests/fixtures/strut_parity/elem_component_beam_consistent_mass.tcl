wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 5 0
fix 1 1 1 1
fix 2 0 0 1
geomTransf Linear 1
uniaxialMaterial Steel01 11 2 90 0.08
uniaxialMaterial Steel01 12 3 120 0.12
element componentElement2d 1 1 2 2 250 0.6 1 -k 90 120 -rho 3 -cMass
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Node -precision 16 -file reaction.out -node 1 -dof 1 2 3 reaction
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file basic.out -ele 1 basicForce
recorder Element -precision 16 -file deformation.out -ele 1 basicDeformation
recorder Element -precision 16 -file mechanism.out -ele 1 hingeDefoAndForce
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 1 0}
constraints Plain
numberer RCM
system BandGeneral
test NormUnbalance 1e-11 60
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 20 0.01] != 0} {error "consistent mass dynamics failed"}
wipe
