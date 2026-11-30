# Drained quadUP with a staged FluidSolidPorous mechanical material.
wipe
model BasicBuilder -ndm 2 -ndf 3

node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1

fix 1 1 1 1
fix 2 1 1 1
fix 3 0 0 1
fix 4 0 0 1
equalDOF 3 4 1 2

nDMaterial PressureIndependMultiYield 1 2 1.8 40000 120000 35 0.1 0 100 0 20
nDMaterial FluidSolidPorous 2 2 1 40000 101
element quadUP 1 1 2 3 4 1 2 2.2e6 1 1 1

recorder Node -file disp.out -time -node 3 4 -dof 1 2 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 30
algorithm Newton
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0 -50 0
    load 4 0 -50 0
}
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0

updateMaterialStage -material 2 -stage 1
setParameter -value 60000 -ele 1 combinedBulkModulus 2
recorder Element -file pressure_gp1.out -time -ele 1 material 1 pressure
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1 -0.3 0
}

integrator DisplacementControl 3 1 0.0001
analyze 8
integrator DisplacementControl 3 1 -0.0001
analyze 16
integrator DisplacementControl 3 1 0.0001
analyze 16
wipe
