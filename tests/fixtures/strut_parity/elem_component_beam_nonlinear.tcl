wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 4 3
fix 1 1 1 1
geomTransf Linear 1
uniaxialMaterial Steel02 11 2.5 350 0.08 20 0.925 0.15
uniaxialMaterial Steel01 12 0.75 940 0.12
element componentElement2d 1 1 2 3 1000 2 1 11 12
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Node -precision 16 -file reaction.out -node 1 -dof 1 2 3 reaction
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file local.out -ele 1 localForce
recorder Element -precision 16 -file basic.out -ele 1 basicForce
recorder Element -precision 16 -file deformation.out -ele 1 basicDeformation
recorder Element -precision 16 -file mechanism.out -ele 1 hingeDefoAndForce
recorder Element -precision 16 -file hinge_tangent.out -ele 1 hingeTangent
recorder Element -precision 16 -file basic_stiff.out -ele 1 basicStiffness
timeSeries Linear 1
pattern Plain 1 1 {load 2 0.6 -0.8 -2.5}
constraints Plain
numberer RCM
system BandGeneral
test NormUnbalance 1e-11 40
algorithm Newton
integrator DisplacementControl 2 2 -0.004
analysis Static
if {[analyze 20] != 0} { error "component beam forward failed" }
integrator DisplacementControl 2 2 0.004
if {[analyze 40] != 0} { error "component beam reverse failed" }
integrator DisplacementControl 2 2 -0.004
if {[analyze 31] != 0} { error "component beam reload failed" }
wipe
