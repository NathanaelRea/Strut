# Elastic hinge and interior sections with unequal lengths and biaxial load.
wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0.0 0.0 0.0
node 2 2.5 0.5 0.75
fix 1 1 1 1 1 1 1
section Elastic 1 29000 8.0 24.0 15.0 11000 6.0
geomTransf Linear 1 0 0 1
element beamWithHinges 1 1 2 1 0.12 1 0.22 29000 8.0 24.0 15.0 11000 6.0 1 -iter 20 1.0e-13

recorder Node -precision 16 -file disp.out -time -node 2 -dof 1 2 3 4 5 6 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file section_force.out -time -ele 1 section 1 force
recorder Element -precision 16 -file section_deformation.out -time -ele 1 section 1 deformation
recorder Element -precision 16 -file interior_force.out -time -ele 1 section 3 force
recorder Element -precision 16 -file interior_deformation.out -time -ele 1 section 3 deformation
recorder Element -precision 16 -file end_force.out -time -ele 1 section 6 force
recorder Element -precision 16 -file end_deformation.out -time -ele 1 section 6 deformation

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 -8.0 11.0 -15.0 3.0 2.5 -3.5
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 25
algorithm Newton
integrator LoadControl 0.125
analysis Static
foreach {increment steps} {0.125 8 -0.125 16 0.125 16} {
    integrator LoadControl $increment
    analyze $steps
}
