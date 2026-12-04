# Confined ManzariDafaliasRO brick with staged cyclic shear and reversals.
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
fix 5 0 1 0
fix 6 0 1 0
fix 7 0 1 0
fix 8 0 1 0
equalDOF 5 6 1 3
equalDOF 5 7 1 3
equalDOF 5 8 1 3

nDMaterial ManzariDafaliasRO 1 125 0.05 220 0.8 0.001 0.8 1.25 0.712 0.019 0.934 0.7 100 0.01 7.05 0.968 1.1 0.704 3.5 4 600 1.8 2 1 2 1
element stdBrick 1 1 2 3 4 5 6 7 8 1 0.0 0.0 -18.0

recorder Node -precision 16 -file disp.out -time -node 5 -dof 1 2 3 disp
recorder Element -precision 16 -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -precision 16 -file strain_gp1.out -time -ele 1 material 1 strain
recorder Element -precision 16 -file state_gp1.out -time -ele 1 material 1 state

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
test NormDispIncr 1.0e-10 120
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "analysis failed"}
loadConst -time 0.0

# Stage 2: Plastic gravity stage
updateMaterialStage -material 1 -stage 1

# Stage 3: Cyclic shear in X under displacement control
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 1.0 0.0 0.0
}

integrator DisplacementControl 5 1 0.000025
if {[analyze 6] != 0} {error "analysis failed"}
integrator DisplacementControl 5 1 -0.000025
if {[analyze 12] != 0} {error "analysis failed"}
integrator DisplacementControl 5 1 0.000025
if {[analyze 12] != 0} {error "analysis failed"}
wipe
