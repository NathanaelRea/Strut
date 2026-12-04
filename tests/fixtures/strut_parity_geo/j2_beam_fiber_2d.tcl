# Direct 2D J2 beam fibers with isotropic and kinematic hardening under reversal.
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
element forceBeamColumn 1 1 2 1 Lobatto 1 5
recorder Element -file section-2d.out -time -ele 1 section 1 force
recorder Element -file deformation-2d.out -time -ele 1 section 1 deformation
recorder Node -file disp-2d.out -time -node 2 -dof 1 2 3 disp
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 1 0}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
integrator DisplacementControl 2 2 0.001
analysis Static
analyze 30
integrator DisplacementControl 2 2 -0.001
analyze 60
wipe
