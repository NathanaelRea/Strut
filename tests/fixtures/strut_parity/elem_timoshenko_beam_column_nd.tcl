wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
fix 1 1 1 1
nDMaterial J2BeamFiber 2 30000 0.25 45 500 650 2.5
section NDFiber 1 {
    patch rect 2 4 1 -0.25 -0.15 0.25 0.15
}
geomTransf Linear 1
beamIntegration Lobatto 1 1 5
element timoshenkoBeamColumn 1 1 2 1 1
recorder Element -precision 16 -file section_force.out -ele 1 section 1 force
recorder Element -precision 16 -file section_deformation.out -ele 1 section 1 deformation
recorder Element -precision 16 -file force.out -ele 1 forces
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 1 0}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 50
algorithm Newton
integrator DisplacementControl 2 2 0.001
analysis Static
if {[analyze 30] != 0} {error "Timoshenko shear loading failed"}
integrator DisplacementControl 2 2 -0.001
if {[analyze 60] != 0} {error "Timoshenko shear reversal failed"}
wipe
