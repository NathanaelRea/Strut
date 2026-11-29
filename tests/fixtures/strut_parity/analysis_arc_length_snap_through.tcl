# Two-bar corotational truss. The apex travels past the first load maximum.
wipe
model basic -ndm 2 -ndf 2
node 1 -1.0 0.0
node 2  1.0 0.0
node 3  0.0 0.1
fix 1 1 1
fix 2 1 1
fix 3 1 0
uniaxialMaterial Elastic 1 1000.0
element corotTruss 1 1 3 1.0 1
element corotTruss 2 2 3 1.0 1
timeSeries Linear 1
pattern Plain 1 1 { load 3 0.0 -1.0 }

recorder Node -precision 16 -time -file displacement.out -node 3 -dof 2 disp
recorder Element -precision 16 -file force.out -ele 1 2 force
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 80
algorithm $solutionAlgorithm
integrator $arcIntegrator 0.006 0.03
analysis Static
set maximumLoad 0.0
for {set i 0} {$i < 24} {incr i} {
    if {[analyze 1] != 0} { error "arc-length step $i failed" }
    set lambda [getTime]
    if {$lambda > $maximumLoad} { set maximumLoad $lambda }
}
if {$maximumLoad < 0.3 || $maximumLoad - $lambda < 0.1 || [nodeDisp 3 2] > -0.08} {
    error "the truss did not traverse the first load maximum"
}
