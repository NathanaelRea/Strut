wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
fix 1 1 1 1 1 1 1
uniaxialMaterial Steel01 71 6 1400 .025
uniaxialMaterial Elastic 72 1300
section FiberAsym 6 .15 -.25 -GJ 120 {
    patch rect 71 3 2 -.45 -.12 .03 .33
    fiber .22 -.14 .11 72
    layer straight 72 3 .019 -.24 -.16 .34 .18
}
geomTransf Linear 1 0 0 1
element mixedBeamColumnAsym 1 1 2 5 6 1 -integration Lobatto -shearCenter 0.15 -0.25
if {[lindex [getEleClassTags 1] 0] != 30767} {error "class mismatch"}
recorder Node -precision 16 -time -file disp.out -node 2 -dof 1 2 3 4 5 6 disp
recorder Element -precision 16 -time -file force.out -ele 1 force
recorder Element -precision 16 -time -file stress.out -ele 1 section 3 force
recorder Element -precision 16 -time -file strain.out -ele 1 section 3 deformation
timeSeries Linear 1
pattern Plain 1 1 {load 2 .4 .15 .08 .05 0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 90
algorithm Newton
integrator LoadControl .2
analysis Static
if {[analyze 7] != 0} {error "positive asymmetric beam history failed"}
integrator LoadControl -.2
if {[analyze 11] != 0} {error "asymmetric beam reversal failed"}
wipe
