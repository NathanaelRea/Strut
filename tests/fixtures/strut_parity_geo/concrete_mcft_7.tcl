wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
fix 1 1 1 1
nDMaterial ConcreteMcftNonlinear7 2 -30 -0.002 30000 3 200000 400 0.01 0.02
section NDFiber 1 {
    patch rect 2 4 1 -0.25 -0.15 0.25 0.15
}
geomTransf Linear 1
element forceBeamColumn 1 1 2 1 Lobatto 1 5
recorder Element -precision 16 -file section-2d.out -time -ele 1 section 1 force
recorder Element -precision 16 -file deformation-2d.out -time -ele 1 section 1 deformation
recorder Node -precision 16 -file disp-2d.out -time -node 2 -dof 1 2 3 disp
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 1 0}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
integrator DisplacementControl 2 2 0.001
analysis Static
if {[analyze 30] != 0} {error "loading failed"}
integrator DisplacementControl 2 2 -0.001
if {[analyze 60] != 0} {error "reversal failed"}
wipe
