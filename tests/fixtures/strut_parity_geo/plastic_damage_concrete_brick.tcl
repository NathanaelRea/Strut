# Plastic-damage concrete in reversing axial strain under lateral restraint.
wipe
model BasicBuilder -ndm 3 -ndf 3

node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
node 3 1.0 1.0 0.0
node 4 0.0 1.0 0.0
node 5 0.0 0.0 1.0
node 6 1.0 0.0 1.0
node 7 1.0 1.0 1.0
node 8 0.0 1.0 1.0

fix 1 1 1 1
fix 2 1 1 1
fix 3 1 1 1
fix 4 1 1 1
fix 5 1 1 0
fix 6 1 1 0
fix 7 1 1 0
fix 8 1 1 0
equalDOF 5 6 3
equalDOF 5 7 3
equalDOF 5 8 3

nDMaterial PlasticDamageConcrete3d 1 30000 0.12 3 30
element stdBrick 1 1 2 3 4 5 6 7 8 1 0.0 0.0 0.0

recorder Node -file disp.out -time -node 5 -dof 1 2 3 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

timeSeries Linear 1
pattern Plain 1 1 {load 5 0 0 1}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 50
algorithm Newton
integrator DisplacementControl 5 3 -0.00015
analysis Static
analyze 25
integrator DisplacementControl 5 3 0.00015
analyze 50
integrator DisplacementControl 5 3 -0.00015
analyze 50
wipe
