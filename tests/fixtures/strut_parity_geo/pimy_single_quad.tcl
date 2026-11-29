# Single PlaneStrain quad with PressureIndependMultiYield:
# elastic confinement -> plastic gravity stage -> cyclic horizontal shear.
wipe
model BasicBuilder -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
node 3 1.0 1.0
node 4 0.0 1.0

fix 1 1 1
fix 2 1 1
equalDOF 3 4 1 2

# PIMY clay: nd=2 rho=1.8 G=40000 K=120000 cohesion=35 peakShearStrain=0.1
nDMaterial PressureIndependMultiYield 1 2 1.8 40000.0 120000.0 35.0 0.1 0.0 100.0 0.0 20
element quad 1 1 2 3 4 1.0 PlaneStrain 1 0.0 0.0 0.0 -18.0

recorder Node -file disp.out -time -node 3 4 -dof 1 2 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

# Stage 1: Elastic gravity + overburden confinement
updateMaterialStage -material 1 -stage 0
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 -50.0
    load 4 0.0 -50.0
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

# Stage 2: Switch to plastic stage under held confinement
updateMaterialStage -material 1 -stage 1
analyze 4

# Stage 3: Cyclic horizontal shear under displacement control
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1.0 0.0
}

integrator DisplacementControl 3 1 0.0005
analyze 20
integrator DisplacementControl 3 1 -0.0005
analyze 40
integrator DisplacementControl 3 1 0.0005
analyze 40
wipe
