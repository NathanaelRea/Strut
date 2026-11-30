# Drained SSPbrickUP with a FluidSolidPorous mechanical material.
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

# Elastic clay skeleton with a separately staged fluid response.
nDMaterial PressureIndependMultiYield 1 3 1.8 40000 120000 35 0.1 0 100 0 20
nDMaterial FluidSolidPorous 2 3 1 40000 101

element SSPbrickUP 1 1 2 3 4 5 6 7 8 2 2.2e6 1.0 1.0 1.0 1.0 0.6 1.0e-5 0.0 0.0 0.0

recorder Node -file disp.out -time -node 5 -dof 1 3 disp
recorder Element -file stress.out -time -ele 1 stress
recorder Element -file strain.out -time -ele 1 strain

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 30
algorithm Newton

# Stage 1: Elastic vertical confinement (sigma_zz = -100 kPa)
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

# Enable the excess pressure response and then change its combined bulk modulus.
updateMaterialStage -material 2 -stage 1
setParameter -value 60000 -ele 1 combinedBulkModulus 2
recorder Element -file pressure.out -time -ele 1 pressure
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 1.0 0.0 -0.3 0.0
}
integrator DisplacementControl 5 1 0.0001
analyze 8
integrator DisplacementControl 5 1 -0.0001
analyze 16
integrator DisplacementControl 5 1 0.0001
analyze 16
wipe
