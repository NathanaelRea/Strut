# 2-panel ShellMITC4 RC wall with LayeredShell + PlateFromPlaneStress(ConcreteS) + orthogonal PlateRebar(Steel02):
# axial compression followed by cyclic in-plane lateral displacement control.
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
# Restrain out-of-plane DOFs (uy, rx, rz)
fix 3 0 1 0 1 0 1
fix 4 0 1 0 1 0 1
fix 5 0 1 0 1 0 1
fix 6 0 1 0 1 0 1
# Tie top horizontal displacement so displacement control drives the top uniformly
equalDOF 5 6 1

# Materials (units: N, m, Pa)
nDMaterial ConcreteS 1 34.0e9 0.20 36.0e6 2.8e6 3.4e9
nDMaterial PlateFromPlaneStress 2 1 14.2e9
uniaxialMaterial Steel02 3 400.0e6 200.0e9 0.01 18.5 0.925 0.15
nDMaterial PlateRebar 4 3 0.0
nDMaterial PlateRebar 5 3 90.0

# 8-layer RC wall section (total thickness = 0.20 m)
section LayeredShell 1 8 \
    2 0.025 \
    4 0.002 \
    5 0.003 \
    2 0.070 \
    2 0.070 \
    5 0.003 \
    4 0.002 \
    2 0.025

element ShellMITC4 1 1 2 4 3 1
element ShellMITC4 2 3 4 6 5 1

recorder Node -file disp.out -time -node 3 4 5 6 -dof 1 3 disp
recorder Node -file reaction.out -time -node 1 2 -dof 1 3 reaction
recorder Element -file forces.out -time -ele 1 2 globalForces
recorder Element -file stresses.out -time -ele 1 2 stresses

constraints Transformation
numberer RCM
system BandGeneral
test NormUnbalance 1.0e-6 100
algorithm KrylovNewton

# Stage 1: Axial gravity compression
timeSeries Linear 1
pattern Plain 1 1 {
    load 5 0.0 0.0 -3.0e5 0.0 0.0 0.0
    load 6 0.0 0.0 -3.0e5 0.0 0.0 0.0
}
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

# Stage 2: Cyclic in-plane lateral displacement control
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 1.0 0.0 0.0 0.0 0.0 0.0
}
integrator DisplacementControl 5 1 0.0001
analyze 15
integrator DisplacementControl 5 1 -0.0001
analyze 30
integrator DisplacementControl 5 1 0.0001
analyze 30
wipe
