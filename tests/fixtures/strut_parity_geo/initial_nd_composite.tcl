# Parallel3D with a six-component initial strain wrapper and an updated yz preload.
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

nDMaterial J2Plasticity 2 18000 7000 12 27 15 1000
nDMaterial ElasticIsotropic 3 9800 0.18
nDMaterial Parallel3D 4 2 3 -weights 0.75 1.7
nDMaterial InitStrain 1 4 0.0001 0.00002 -0.00004 0.000002 0.00007 -0.000006
element stdBrick 1 1 2 3 4 5 6 7 8 1 0.0 0.0 0.0

recorder Node -file disp.out -time -node 5 -dof 1 2 3 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

# Stage 1: Vertical overburden confinement
timeSeries Linear 1
pattern Plain 1 1 {
    load 5 0.0 0.0 -0.08
    load 6 0.0 0.0 -0.08
    load 7 0.0 0.0 -0.08
    load 8 0.0 0.0 -0.08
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
setParameter -val 0.00029 -ele 1 eps0_23

# Stage 2: Cyclic shear in X under displacement control
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 1.0 -0.35 0.0
}

integrator DisplacementControl 5 1 0.00035
analyze 20
integrator DisplacementControl 5 1 -0.00035
analyze 40
integrator DisplacementControl 5 1 0.00035
analyze 40
wipe
