wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 1.3
fix 1 1 1 1
element RockingBC 1 2 1 9 500000 0 -4000 0.7 1 0.03 -convlim 1.0e-13 -maxtries 100
node 3 0 1.3
fix 3 1 1 1
uniaxialMaterial Elastic 9 1500
element zeroLength 2 3 2 -mat 9 -dir 1
recorder Node -file node_disp.out -precision 16 -node 2 -dof 1 2 3 disp
recorder Element -file ele_basic_force.out -precision 16 -ele 1 basicForce
recorder Element -file ele_global_force.out -precision 16 -ele 1 force
recorder Element -file ele_slip.out -precision 16 -ele 1 sL
recorder Element -file ele_local_force.out -precision 16 -ele 1 localForce
recorder Element -file ele_local_disp.out -precision 16 -ele 1 localDisplacements
constraints Transformation
numberer Plain
system BandGeneral
test NormUnbalance 1.0e-8 120
algorithm NewtonLineSearch
timeSeries Linear 1
pattern Plain 1 1 {load 2 0 -30 0}
integrator LoadControl 0.1
analysis Static
if {[analyze 10] != 0} {error "RockingBC compression"}
loadConst -time 0
timeSeries Linear 2
pattern Plain 2 2 {load 2 1 0 0}
integrator DisplacementControl 2 1 0.0001
if {[analyze 30] != 0} {error "RockingBC advance"}
integrator DisplacementControl 2 1 -0.0001
if {[analyze 60] != 0} {error "RockingBC reverse"}
integrator DisplacementControl 2 1 0.0001
if {[analyze 30] != 0} {error "RockingBC return"}
wipe
