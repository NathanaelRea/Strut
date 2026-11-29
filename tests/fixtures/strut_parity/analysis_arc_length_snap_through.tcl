# A two-bar corotational truss traverses the first load maximum.
# The large asymmetric variant invokes actual NewtonLineSearch probes.
if {[info exists nonlinearSearchProbe]} {
    set horizontalLoad 100.0
    set arcSize 0.04
    set arcAlpha 0.005
    set steps 12
} else {
    set horizontalLoad 0.0
    set arcSize 0.006
    set arcAlpha 0.03
    set steps 24
}
wipe
model basic -ndm 2 -ndf 2
node 1 -1.0 0.0
node 2  1.0 0.0
node 3  0.0 0.1
fix 1 1 1
fix 2 1 1
if {$horizontalLoad == 0.0} { fix 3 1 0 }
uniaxialMaterial Elastic 1 1000.0
element corotTruss 1 1 3 1.0 1
element corotTruss 2 2 3 1.0 1
timeSeries Linear 1
pattern Plain 1 1 { load 3 $horizontalLoad -1.0 }

recorder Node -precision 16 -time -file displacement.out -node 3 -dof 2 disp
recorder Element -precision 16 -file force.out -ele 1 2 force
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 80
algorithm $solutionAlgorithm
integrator $arcIntegrator $arcSize $arcAlpha
analysis Static
set maximumLoad 0.0
for {set i 0} {$i < $steps} {incr i} {
    if {[analyze 1] != 0} { error "arc-length step $i failed" }
    set lambda [getTime]
    if {$lambda > $maximumLoad} { set maximumLoad $lambda }
}
if {$horizontalLoad == 0.0 && ($maximumLoad < 0.3 || $maximumLoad - $lambda < 0.1 || [nodeDisp 3 2] > -0.08)} {
    error "the truss did not traverse the first load maximum"
}
