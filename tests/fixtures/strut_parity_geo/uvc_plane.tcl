# Plane-stress UVC under reversing axial and shear displacement.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
fix 1 1 1
fix 2 1 1
equalDOF 3 4 1 2
nDMaterial UVCplanestress 1 210000 0.29 250 32 12 13 3 2 3500 35 750 8
element quad 1 1 2 3 4 1 PlaneStress 1
recorder Node -file disp.out -precision 16 -time -node 3 -dof 1 2 disp
recorder Element -file stress_gp1.out -precision 16 -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -precision 16 -time -ele 1 material 1 strain
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 1 0.25
}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 30
algorithm Newton
integrator LoadControl 0.1
analysis Static
analyze 1
integrator DisplacementControl 3 1 0.00035
analyze 20
integrator DisplacementControl 3 1 -0.00035
analyze 40
integrator DisplacementControl 3 1 0.00035
analyze 40
wipe
