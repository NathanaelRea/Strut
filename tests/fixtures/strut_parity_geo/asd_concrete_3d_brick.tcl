# ASDConcrete3D with generated tensile and compressive envelopes under axial reversals.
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

nDMaterial ASDConcrete3D 1 30000 0.12 -fc 30 -cdf 0.3 -Kc 0.72 -autoRegularization 0.8 -crackPlanes 2 2 40
element stdBrick 1 1 2 3 4 5 6 7 8 1 0.0 0.0 0.0

recorder Node -precision 17 -file disp.out -time -node 5 -dof 1 2 3 disp
recorder Element -precision 17 -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -precision 17 -file strain_gp1.out -time -ele 1 material 1 strain
recorder Element -precision 17 -file damage_gp1.out -time -ele 1 material 1 damage -avg
recorder Element -precision 17 -file history_gp1.out -time -ele 1 material 1 equivalentTotalStrain
recorder Element -precision 17 -file pattern_gp1.out -time -ele 1 material 1 crackPattern
recorder Element -precision 17 -file crack_gp1.out -time -ele 1 material 1 crackStrain -lchRef 0.8
recorder Element -precision 17 -file normal_gp1.out -time -ele 1 material 1 crushInfo 0 0 1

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
