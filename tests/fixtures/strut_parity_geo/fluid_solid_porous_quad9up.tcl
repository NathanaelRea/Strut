# Drained 9_4_QuadUP with FluidSolidPorous under reversed surface traction.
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

model BasicBuilder -ndm 2 -ndf 2
node 5 0.5 0
node 6 1 0.5
node 7 0.5 1
node 8 0 0.5
node 9 0.5 0.5
fix 5 1 1
equalDOF 3 7 1 2
equalDOF 8 6 1 2

nDMaterial PressureIndependMultiYield 1 2 1.8 40000 120000 35 0.1 0 100 0 20
nDMaterial FluidSolidPorous 2 2 1 40000 101
element 9_4_QuadUP 1 1 2 3 4 5 6 7 8 9 1 2 2.2e6 1 1 1

recorder Node -file disp.out -time -node 3 4 -dof 1 2 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-14 75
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
timeSeries Path 2 -dt 1 -values {0 8 16 8 0 -8 -16 -8 0} -useLast
pattern Plain 2 2 {
    load 3 1 -0.3 0
}
integrator LoadControl 1
analyze 8
wipe
