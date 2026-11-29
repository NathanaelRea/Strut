wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 0 0
fix 1 1 1 1
fix 2 0 0 1
section Elliptical2 1 1000 860 13 9 0.018 26 19 P Vy
element zeroLengthSection 1 1 2 1 -orient 0.8 0.6 0 -0.6 0.8 0
recorder Node -file disp.out -time -node 2 -dof 1 2 disp
recorder Element -file section-force.out -time -ele 1 section 1 force
recorder Element -file section-deformation.out -time -ele 1 section 1 deformation
recorder Element -file force.out -time -ele 1 force
timeSeries Linear 1
pattern Plain 1 1 {load 2 -4 0 0}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 50
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0
timeSeries Linear 2
pattern Plain 2 2 {load 2 0.35 1 0}
integrator DisplacementControl 2 2 0.002
analyze 30
integrator DisplacementControl 2 2 -0.002
analyze 60
wipe
