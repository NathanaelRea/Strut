wipe
model BasicBuilder -ndm 2 -ndf 4
node 1 0 0
node 2 2 0
fix 1 1 1 1 1
nDMaterial J2BeamFiber 2 30000 0.25 45 500 650 2.5
section NDFiberWarping 1 {
    patch rect 2 4 1 -0.25 -0.15 0.25 0.15
}
geomTransf Corotational 1
beamIntegration Lobatto 1 1 5
element forceBeamColumnWarping 1 1 2 1 1
if {[lindex [getEleClassTags 1] 0] != 731} {error "class mismatch"}
recorder Node -precision 16 -time -file disp.out -node 2 -dof 1 2 3 4 disp
recorder Element -precision 16 -time -file force.out -ele 1 force
recorder Element -precision 16 -time -file sec_force.out -ele 1 section 1 force
recorder Element -precision 16 -time -file sec_deformation.out -ele 1 section 1 deformation
timeSeries Linear 1
pattern Plain 1 1 {load 2 0.2 1 0 0.1}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-11 60
algorithm Newton
integrator DisplacementControl 2 2 0.004
analysis Static
if {[analyze 30] != 0} {error "positive warping path failed"}
integrator DisplacementControl 2 2 -0.004
if {[analyze 60] != 0} {error "negative warping path failed"}
wipe
