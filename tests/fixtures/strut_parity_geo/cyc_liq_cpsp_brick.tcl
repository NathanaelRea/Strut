# CycLiqCPSP constant-volume brick with elastic initialization and cyclic shear.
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
foreach node {5 6 7 8} {
    fix $node 0 1 1
}
equalDOF 5 6 1
equalDOF 5 7 1
equalDOF 5 8 1

nDMaterial CycLiqCPSP 1 125 0.02 0.5 1.2 0.1 1 0.01 5 0.1 0.02 0.7 0.9 1.0 1.0 0.7 1.8
element stdBrick 1 1 2 3 4 5 6 7 8 1 0.0 0.0 0.0

recorder Node -file disp.out -time -node 5 -dof 1 2 3 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 100
algorithm Newton
integrator LoadControl 1
analysis Static
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 1.0 0.0 0.0
}

integrator DisplacementControl 5 1 1e-05
# Seed the stress ratio in the elastic stage before enabling plasticity.
analyze 1
updateMaterialStage -material 1 -stage 2
analyze 1
# OpenSees reads zero from the integer slot of the double-valued update.
setParameter -value 1 -ele 1 updateMaterialStage 1
analyze 1
updateMaterialStage -material 1 -stage 1
analyze 6
integrator DisplacementControl 5 1 -1e-05
analyze 12
integrator DisplacementControl 5 1 1e-05
analyze 12
wipe
