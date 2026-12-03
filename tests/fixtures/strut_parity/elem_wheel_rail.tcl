wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
node 3 2 0
node 4 3 0
node 5 4 0
node 99 0.2 0.5
fix 1 1 1 1
fix 2 1 0 0
fix 3 1 0 0
fix 4 1 0 0
fix 5 1 1 1
fix 99 1 0 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 0.04 2e6 0.007 1
element elasticBeamColumn 2 2 3 0.04 2e6 0.007 1
element elasticBeamColumn 3 3 4 0.04 2e6 0.007 1
element elasticBeamColumn 4 4 5 0.04 2e6 0.007 1
element WheelRail 11 0.05 0.55 0.2 99 0.5 0.007 2e6 0.04 1 4 -NodeList {1 2 3 4 5} -DeltaYList {0.000025 -0.00001 0.00004 0.00002 0.000025} -LocationList {0 1 2 3 4}
if {[lindex [getEleClassTags 11] 0] != 205} {error "WheelRail class"}
recorder Node -file disp.out -precision 16 -node 2 3 4 99 -dof 2 disp
recorder Element -file active.out -precision 16 -ele 11 activeData
recorder Element -file contact.out -precision 16 -ele 11 contactData
recorder Element -file local.out -precision 16 -ele 11 localForce
constraints Transformation
numberer Plain
system BandGeneral
test NormUnbalance 1e-9 35
algorithm Newton
timeSeries Path 1 -time {0 1 2 3 4 5 6 7} -values {0 -1 0.8 -0.7 0.9 -0.8 -1 0}
pattern Plain 1 1 {sp 99 2 0.00017}
integrator LoadControl 0.05
analysis Static
if {[analyze 120] != 0} {error "WheelRail analysis"}
wipe
