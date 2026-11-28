# Single PlaneStrain quad with PressureDependMultiYield02:
# elastic confinement -> updateMaterialStage plastic confinement -> cyclic horizontal shear.
wipe
model BasicBuilder -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
node 3 1.0 1.0
node 4 0.0 1.0

fix 1 1 1
fix 2 1 1
equalDOF 3 4 1 2

# PDMY02 sand (parameters matching UW site response sand layer)
nDMaterial PressureDependMultiYield02 1 2 1.8 90000.0 220000.0 32.0 0.1 101.0 0.5 26.0 0.067 0.23 0.06 0.27 20 5.0 3.0 1.0 0.0 0.77 0.9 0.02 0.7 101.0
element quad 1 1 2 3 4 1.0 PlaneStrain 1 0.0 0.0 0.0 -18.0

recorder Node -file disp.out -time -node 3 4 -dof 1 2 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

# Stage 1: Elastic gravity + 80% overburden confinement
updateMaterialStage -material 1 -stage 0
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 -40.0
    load 4 0.0 -40.0
}

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 100
algorithm KrylovNewton
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

# Stage 2: Switch to plastic stage and apply remaining 20% confinement
updateMaterialStage -material 1 -stage 1
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 0.0 -10.0
    load 4 0.0 -10.0
}
analyze 4
loadConst -time 0.0

# Stage 3: Cyclic horizontal shear under displacement control
timeSeries Linear 3
pattern Plain 3 3 {
    load 3 1.0 0.0
}

integrator DisplacementControl 3 1 0.0005
analyze 20
integrator DisplacementControl 3 1 -0.0005
analyze 40
integrator DisplacementControl 3 1 0.0005
analyze 40
wipe
