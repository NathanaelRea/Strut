wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
fix 1 1 1 1
uniaxialMaterial Steel02 1 60 30000 0.025 20 0.925 0.15
section Tube 1 1 0.5 0.07 12 3
geomTransf Linear 1
element forceBeamColumn 1 1 2 1 Lobatto 1 5
recorder Node -file tip.out -time -node 2 -dof 1 2 3 disp
recorder Element -file section.out -time -ele 1 section 1 force
recorder Element -file curvature.out -time -ele 1 section 1 deformation
timeSeries Linear 1
pattern Plain 1 1 {load 2 -0.2 1 0}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
integrator DisplacementControl 2 2 0.0005
analysis Static
analyze 30
integrator DisplacementControl 2 2 -0.0005
analyze 60
wipe
