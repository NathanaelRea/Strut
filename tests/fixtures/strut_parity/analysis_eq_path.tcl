# An asymmetric load follows the two-bar truss through a turning point.
wipe
model basic -ndm 2 -ndf 2
node 1 -1.0 0.0
node 2  1.0 0.0
node 3  0.0 0.1
fix 1 1 1
fix 2 1 1
uniaxialMaterial Elastic 1 1000.0
element corotTruss 1 1 3 1.0 1
element corotTruss 2 2 3 1.0 1
timeSeries Linear 1
pattern Plain 1 1 { load 3 5.0 -1.0 }

recorder Node -precision 16 -time -file displacement.out -node 3 -dof 1 2 disp
recorder Element -precision 16 -file force.out -ele 1 2 force
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 80
algorithm Newton
integrator EQPath 0.004 $pathMethod
analysis Static
for {set i 0} {$i < $pathSteps} {incr i} {
    if {$i == 4} { algorithm ModifiedNewton }
    if {[analyze 1] != 0} { error "equilibrium path step $i failed" }
    getTime
}
