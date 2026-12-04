# Direct 3D J2 beam fibers under coupled axial strain and biaxial shear.
wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
fix 1 1 1 1 1 1 1
nDMaterial J2BeamFiber 2 30000 0.25 45 500 650 2.5
section NDFiber 1 -GJ 9951 {
    patch rect 2 4 3 -0.25 -0.15 0.25 0.15
}
geomTransf Linear 1 0 0 1
element timoshenkoBeamColumn 1 1 2 1 Lobatto 1 5
recorder Element -precision 16 -file section-3d.out -ele 1 section 1 force
recorder Element -precision 16 -file deformation-3d.out -ele 1 section 1 deformation
recorder Node -precision 16 -file disp-3d.out -node 2 -dof 1 2 3 4 5 6 disp
recorder Element -precision 16 -file force.out -ele 1 forces
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 1 0.4 0.2 0 0}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
integrator DisplacementControl 2 2 0.001
analysis Static
if {[analyze 30] != 0} {error "spatial Timoshenko loading failed"}
integrator DisplacementControl 2 2 -0.001
if {[analyze 60] != 0} {error "spatial Timoshenko reversal failed"}
wipe
