wipe
model basic -ndm 3 -ndf 6
node 1 1 0 0
node 2 -1 0 0
node 3 0 1 0
node 4 0 -1 0
node 5 0 0 1
node 6 0 0 -1
uniaxialMaterial Steel01 1 2.13 100 0.2
uniaxialMaterial Steel01 2 3 110 0.25
uniaxialMaterial Steel01 3 4 120 0.3
element Joint3D 1 1 2 3 4 5 6 10 1 2 3 2
if {[lindex [getEleClassTags 1] 0] != 83} {error "Joint3D class"}
fix 10 1 1 1 1 1 1 0 0 0
timeSeries Path 1 -time {0 1 2 3 4} -values {0 1 -1 1 1}
pattern Plain 1 1 {load 10 0 0 0 0 0 0 5 9 -11}
recorder Node -precision 16 -file exterior.out -node 1 2 3 4 5 6 -dof 1 2 3 4 5 6 disp
recorder Node -precision 16 -file center.out -node 10 -dof 7 8 9 disp
recorder Element -precision 16 -file joint.out -ele 1 deformationANDforce
recorder Element -precision 16 -file size.out -ele 1 jointSize
recorder Element -precision 16 -file plastic.out -ele 1 plasticRotation
constraints Transformation
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 12
algorithm Newton
integrator LoadControl 0.025
analysis Static
if {[analyze 120] != 0} {error Joint3D}
wipe
