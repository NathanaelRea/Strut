wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 2 3 0 0
fix 1 1 1 1 1 1 1
section Elastic 1 20000 2.0 1.0 0.8 700 1.5
uniaxialMaterial Elastic 2 490
uniaxialMaterial Elastic 3 360
section Aggregator 2 2 Vy 3 Vz -section 1
geomTransf Linear 1 0 0 1
beamIntegration Lobatto 1 2 3
element dispBeamColumnNL 1 1 2 1 1
if {[lindex [getEleClassTags 1] 0] != 74} {error "wrong spatial Tcl element class"}
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 4 5 6 disp
recorder Element -precision 16 -file force.out -ele 1 forces
recorder Element -precision 16 -file local.out -ele 1 localForce
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1 -3 2 0.4 -0.7 0.5
    eleLoad -ele 1 -type -beamUniform -0.6 0.4 0.2
    eleLoad -ele 1 -type -beamPoint 0.3 -0.15 0.35 0.1
}
constraints Plain
numberer RCM
system BandGeneral
test NormUnbalance 1e-10 30
algorithm Newton
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "spatial Tcl fallback load analysis failed"}
wipe
