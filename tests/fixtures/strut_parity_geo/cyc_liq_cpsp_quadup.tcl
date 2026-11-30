# Drained quadUP with CycLiqCPSP confinement and plastic shear reversals.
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

nDMaterial CycLiqCPSP 1 125 0.02 0.5 1.2 0.1 1 0.01 5 0.1 0.02 0.7 0.9 1.0 1.0 0.7
element quadUP 1 1 2 3 4 1 1 2.2e6 1 1 1

recorder Node -file disp.out -time -node 3 4 -dof 1 2 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-9 300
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

updateMaterialStage -material 1 -stage 1
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1 0.0 0
}

integrator DisplacementControl 3 1 0.00001
analyze 8
integrator DisplacementControl 3 1 -0.00001
analyze 16
integrator DisplacementControl 3 1 0.00001
analyze 16
wipe
