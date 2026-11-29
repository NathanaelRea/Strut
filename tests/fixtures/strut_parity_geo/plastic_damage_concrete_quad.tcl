# Plastic-damage concrete plane stress under axial reversals with mixed shear.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
fix 1 1 1
fix 2 1 1
equalDOF 3 4 1 2
nDMaterial PlasticDamageConcretePlaneStress 1 30000 0.19 3 30
element quad 1 1 2 3 4 1 PlaneStress 1
recorder Node -file disp.out -time -node 3 -dof 1 2 disp
recorder Element -file stress.out -time -ele 1 material 1 stress
recorder Element -file strain.out -time -ele 1 material 1 strain
timeSeries Linear 1
pattern Plain 1 1 {load 3 0.06 1}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-11 50
algorithm Newton
integrator DisplacementControl 3 2 -0.0001
analysis Static
analyze 25
integrator DisplacementControl 3 2 0.0001
analyze 35
integrator DisplacementControl 3 2 -0.0001
analyze 35
wipe
