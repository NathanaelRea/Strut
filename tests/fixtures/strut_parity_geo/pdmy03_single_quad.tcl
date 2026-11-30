# PressureDependMultiYield03 confined cyclic quad with parameter updates.
wipe
model BasicBuilder -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
node 3 1.0 1.0
node 4 0.0 1.0

fix 1 1 1
fix 2 1 1
equalDOF 3 4 1 2

nDMaterial PressureDependMultiYield03 1 2 1.8 90000 220000 32 0.1 101 0.5 26 1 0.067 5 0.23 2 0.5 0.06 3 0.27 20 1 0 101 1.73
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
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "analysis failed"}
loadConst -time 0.0

# Stage 2: Update the reference moduli and strength before plastic loading.
setParameter -value 86000 -ele 1 shearModulus 1
setParameter -value 215000 -ele 1 bulkModulus 1
setParameter -value 33 -ele 1 frictionAngle 1
setParameter -value 2.0 -ele 1 cohesion 1
updateMaterialStage -material 1 -stage 1
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 0.0 -10.0
    load 4 0.0 -10.0
}
if {[analyze 4] != 0} {error "analysis failed"}
loadConst -time 0.0

# Stage 3: Cyclic horizontal shear under displacement control
timeSeries Linear 3
pattern Plain 3 3 {
    load 3 1.0 0.0
}

integrator DisplacementControl 3 1 0.00025
if {[analyze 6] != 0} {error "analysis failed"}
integrator DisplacementControl 3 1 -0.00025
if {[analyze 12] != 0} {error "analysis failed"}
integrator DisplacementControl 3 1 0.00025
if {[analyze 12] != 0} {error "analysis failed"}
wipe
