# Single 3D stdBrick with PressureDependMultiYield02 (nd=3):
# elastic confinement -> plastic gravity stage -> cyclic horizontal shear.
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
equalDOF 5 6 1 2 3
equalDOF 5 7 1 2 3
equalDOF 5 8 1 2 3

nDMaterial PressureDependMultiYield02 1 3 1.8 90000.0 220000.0 32.0 0.1 101.0 0.5 26.0 0.067 0.23 0.06 0.27 20 5.0 3.0 1.0 0.0 0.77 0.9 0.02 0.7 101.0
element stdBrick 1 1 2 3 4 5 6 7 8 1 0.0 0.0 -18.0

recorder Node -file disp.out -time -node 5 -dof 1 2 3 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

# Stage 1: Elastic confinement
updateMaterialStage -material 1 -stage 0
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
test NormDispIncr 1.0e-10 30
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

# Stage 2: Plastic gravity stage
updateMaterialStage -material 1 -stage 1
if {![info exists skipPlasticHold]} {
    analyze 4
}

# Stage 3: Cyclic shear in X under displacement control
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 1.0 0.0 0.0
}

integrator DisplacementControl 5 1 0.0005
analyze 20
integrator DisplacementControl 5 1 -0.0005
analyze 40
integrator DisplacementControl 5 1 0.0005
analyze 40
wipe
