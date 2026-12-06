wipe
model basic -ndm 1 -ndf 1
node 1 0.0
fix 1 1
uniaxialMaterial Elastic 1 12.0
set nodes {}
for {set id 2} {$id <= 122} {incr id} {
    node $id 1.0
    element truss $id 1 $id 1.0 1
    lappend nodes $id
}
timeSeries Linear 1
pattern Plain 1 1 {
    foreach id $nodes {
        load $id 1.0
    }
}
recorder Node -file disp.out -node {*}$nodes -dof 1 disp
recorder Element -file forces.out -ele {*}$nodes axialForce
constraints Plain
numberer Plain
system BandGeneral
algorithm Linear
integrator LoadControl 0.005
analysis Static
for {set step 0} {$step < 200} {incr step} {
    if {[analyze 1] != 0} {
        error "analysis failed at step $step"
    }
}
wipe
