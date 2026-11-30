# ASDConcrete3D with explicit hardening curves under reversing shell bending.
wipe
model BasicBuilder -ndm 3 -ndf 6

# Wall in X-Z plane: width = 1.5 m, height = 2.0 m (two 1.5 m x 1.0 m panels)
node 1 0.0 0.0 0.0
node 2 1.5 0.0 0.0
node 3 0.0 0.0 1.0
node 4 1.5 0.0 1.0
node 5 0.0 0.0 2.0
node 6 1.5 0.0 2.0

fix 1 1 1 1 1 1 1
fix 2 1 1 1 1 1 1
# Restrain in-plane translations and drilling rotation.
fix 3 1 0 1 0 1 0
fix 4 1 0 1 0 1 0
fix 5 1 0 1 0 1 0
fix 6 1 0 1 0 1 0
# Tie the out-of-plane displacement along the free edge.
equalDOF 5 6 2

nDMaterial ASDConcrete3D 1 30000 0.17 \
    -Te {0 0.0001 0.0002 0.001 0.005} -Ts {0 3 3.1 0.6 0.06} -Td {0 0 0.05 0.8 0.985} \
    -Ce 0 0.0006 0.0016 0.0028 0.01 -Cs 0 18 31 29 5 -Cd 0 0 0.08 0.15 0.65 \
    -cdf 0.12 -tangent
nDMaterial PlateFiber 2 1
section PlateFiber 1 2 0.20 Lobatto
nDMaterial PlaneStress 5 1
nDMaterial PlateFromPlaneStress 6 5 12820.51282051282
section LayeredShell 2 3 6 0.04 6 0.12 6 0.04

element ShellMITC4 1 1 2 4 3 1
element ShellMITC4 2 3 4 6 5 2

recorder Node -precision 17 -file disp.out -time -node 3 4 5 6 -dof 2 4 6 disp
recorder Node -precision 17 -file reaction.out -time -node 1 2 -dof 2 4 6 reaction
recorder Element -precision 17 -file forces.out -time -ele 1 2 globalForces
recorder Element -precision 17 -file stresses.out -time -ele 1 2 stresses
recorder Element -precision 17 -file strains.out -time -ele 1 2 strains

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 50
algorithm Newton

# Stage 1: Establish a transverse preload.
timeSeries Linear 1
pattern Plain 1 1 {
    load 5 0.0 -0.04 0.0 0.0 0.0 0.0
    load 6 0.0 -0.04 0.0 0.0 0.0 0.0
}
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

# Stage 2: Reverse the out-of-plane bending and shear.
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 0.0 1.0 0.0 0.0 0.0 0.0
}
integrator DisplacementControl 5 2 0.0006
analyze 15
integrator DisplacementControl 5 2 -0.0006
analyze 30
integrator DisplacementControl 5 2 0.0006
analyze 30
wipe
