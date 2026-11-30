# A single Generic1D axial component through yield and reversal.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Steel02 1 25.0 10000.0 0.03 18.0 0.925 0.15
section Generic1D 1 1 P
element truss 1 1 2 1

recorder Node -precision 16 -file displacement.out -time -node 2 -dof 1 disp
recorder Element -precision 16 -file section_force.out -time -ele 1 axialForce
recorder Element -precision 16 -file deformation.out -time -ele 1 deformation

timeSeries Linear 1
pattern Plain 1 1 {load 2 1 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 20
algorithm Newton
integrator DisplacementControl 2 1 0.001
analysis Static
foreach {increment steps} {0.001 12 -0.001 24 0.001 26} {
    integrator DisplacementControl 2 1 $increment
    analyze $steps
}
