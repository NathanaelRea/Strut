wipe
model BasicBuilder -ndm 2 -ndf 4
node 1 0 0
node 2 3 0
fix 1 1 1 1 1
section ElasticWarpingShear 1 20000 2 0.15 700 0.4 0.02 0.1 0.5
geomTransf Corotational 1
beamIntegration Lobatto 1 1 5
element forceBeamColumnWarping 1 1 2 1 1
if {[lindex [getEleClassTags 1] 0] != 731} {error "wrong force warping element class"}
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 4 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file basic_def.out -ele 1 basicDeformation
recorder Element -precision 16 -file sec_force.out -ele 1 section 2 force
recorder Element -precision 16 -file sec_deformation.out -ele 1 section 2 deformation
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 -15 0.4 2.5}
constraints Plain
numberer RCM
system BandGeneral
test NormUnbalance 1e-10 45
algorithm Newton
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "warping load analysis failed"}
integrator LoadControl -0.2
if {[analyze 7] != 0} {error "warping load reversal failed"}
if {[llength [eleForce 1]] != 8} {error "wrong force warping force width"}
wipe
