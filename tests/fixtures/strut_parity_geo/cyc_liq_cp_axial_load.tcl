# CycLiqCP reversal with a free axial DOF under constant compressive load.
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
foreach n {5 6 7 8} { fix $n 0 1 0 }
equalDOF 5 6 1 3
equalDOF 5 7 1 3
equalDOF 5 8 1 3

nDMaterial CycLiqCP 1 125 0.02 0.5 1.2 0.1 0.8 1 0.01 5 0.1 0.7 1.8
element stdBrick 1 1 2 3 4 5 6 7 8 1 0.0 0.0 -18.0

recorder Node -file disp.out -time -node 5 -dof 1 2 3 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

# Stage 1: Elastic confinement
timeSeries Linear 1
pattern Plain 1 1 {
    load 5 0.0 0.0 -25.0
    load 6 0.0 0.0 -25.0
    load 7 0.0 0.0 -25.0
    load 8 0.0 0.0 -25.0
}

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1e-8 500
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

# Hold the elastic confinement.
analyze 4

updateMaterialStage -material 1 -stage 1
# Stage 3: Cyclic shear in X under displacement control
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 1.0 0.0 0.0
}

integrator DisplacementControl 5 1 1e-05
analyze 6
integrator DisplacementControl 5 1 -1e-05
analyze 12
integrator DisplacementControl 5 1 1e-05
analyze 12
wipe
