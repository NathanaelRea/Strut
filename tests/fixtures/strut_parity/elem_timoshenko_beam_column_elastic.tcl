wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 3 0
fix 1 1 1 1
section Elastic 1 20000 2.0 1.0 700 0.35
geomTransf Linear 1
beamIntegration Lobatto 1 1 3
element timoshenkoBeamColumn 1 1 2 1 1
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file local.out -ele 1 localForce
recorder Element -precision 16 -file deformation.out -ele 1 section 2 deformation
recorder Element -precision 16 -file section_force.out -ele 1 section 2 force
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1 -3 0.5
    eleLoad -ele 1 -type -beamUniform -0.6 0.2
    eleLoad -ele 1 -type -beamPoint 0.3 0.35 0.1
}
constraints Plain
numberer RCM
system BandGeneral
algorithm Linear
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "Timoshenko elastic load analysis failed"}
wipe
