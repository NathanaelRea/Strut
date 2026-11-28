# Single 3D SSPbrickUP element with PressureDependMultiYield02 (nd=3):
# elastic vertical confinement -> updateMaterialStage plastic -> cyclic horizontal shear.
wipe
model BasicBuilder -ndm 3 -ndf 4

node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
node 3 1.0 1.0 0.0
node 4 0.0 1.0 0.0
node 5 0.0 0.0 1.0
node 6 1.0 0.0 1.0
node 7 1.0 1.0 1.0
node 8 0.0 1.0 1.0

# Fixed base, drained top & base (p = 0) to isolate 3D soil constitutive path
foreach n {1 2 3 4} {
    fix $n 1 1 1 1
}
foreach n {5 6 7 8} {
    fix $n 0 1 0 1
}

# Tie top face horizontal and vertical displacements (uniform simple shear + compression)
equalDOF 5 6 1 3
equalDOF 5 7 1 3
equalDOF 5 8 1 3

# 3D PressureDependMultiYield02 (medium-dense sand)
nDMaterial PressureDependMultiYield02 1 3 1.8 90000.0 220000.0 32.0 0.1 101.0 0.5 26.0 0.067 0.23 0.06 0.27 20 5.0 3.0 1.0 0.0 0.77 0.9 0.02 0.7 101.0

element SSPbrickUP 1 1 2 3 4 5 6 7 8 1 2.2e6 1.0 1.0 1.0 1.0 0.6 1.0e-5 0.0 0.0 0.0

recorder Node -file disp.out -time -node 5 -dof 1 3 disp
recorder Element -file stress.out -time -ele 1 stress
recorder Element -file strain.out -time -ele 1 strain

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 30
algorithm Newton

# Stage 1: Elastic vertical confinement (sigma_zz = -100 kPa)
updateMaterialStage -material 1 -stage 0
timeSeries Linear 1
pattern Plain 1 1 {
    load 5 0.0 0.0 -25.0 0.0
    load 6 0.0 0.0 -25.0 0.0
    load 7 0.0 0.0 -25.0 0.0
    load 8 0.0 0.0 -25.0 0.0
}
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

# Stage 2: Switch to plastic stage and immediately apply cyclic simple shear
updateMaterialStage -material 1 -stage 1
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 1.0 0.0 0.0 0.0
}
integrator DisplacementControl 5 1 0.0005
analyze 20
integrator DisplacementControl 5 1 -0.0005
analyze 40
integrator DisplacementControl 5 1 0.0005
analyze 40
wipe
