# Single PlaneStrain quad with PressureDependMultiYield:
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

# PDMY medium sand: nd=2 rho=1.9 G=75000 K=200000 phi=33 peakStrain=0.1 refP=100 d=0.5 PT=27 c1=0.07 d1=0.4 d2=2.0 liq1=10 liq2=0.01 liq3=1.0 nSurf=20
nDMaterial PressureDependMultiYield 1 2 1.9 75000.0 200000.0 33.0 0.1 100.0 0.5 27.0 0.07 0.4 2.0 10.0 0.01 1.0 20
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
