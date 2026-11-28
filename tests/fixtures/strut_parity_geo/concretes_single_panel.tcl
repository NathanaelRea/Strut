# Single ShellMITC4 panel with LayeredShell + PlateFromPlaneStress(ConcreteS):
# Axial compression + cyclic in-plane lateral displacement to exercise ConcreteS cracking and crushing.
wipe
model BasicBuilder -ndm 3 -ndf 6

node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
node 3 1.0 0.0 1.0
node 4 0.0 0.0 1.0

# Planar X-Z motion (fix Y disp and out-of-plane rotations rx, rz)
fix 1 1 1 1 1 1 1
fix 2 1 1 1 1 1 1
fix 3 0 1 0 1 0 1
fix 4 0 1 0 1 0 1
equalDOF 3 4 1 3 5

# ConcreteS: tag E nu fc ft Es (units: N, m, Pa)
nDMaterial ConcreteS 1 32.0e9 0.20 35.0e6 2.8e6 3.2e9
nDMaterial PlateFromPlaneStress 2 1 13.3e9
# Light stabilizing elastic-plastic rebar layers so post-cracking response stays well-conditioned
uniaxialMaterial Steel02 3 420.0e6 200.0e9 0.01 18.5 0.925 0.15
nDMaterial PlateRebar 4 3 0.0
nDMaterial PlateRebar 5 3 90.0

# 5-layer ConcreteS-dominated LayeredShell (total thickness = 0.16 m)
section LayeredShell 1 5 2 0.075 4 0.002 5 0.002 2 0.006 2 0.075
element ShellMITC4 1 1 2 3 4 1

recorder Node -file disp.out -time -node 3 4 -dof 1 3 disp
recorder Node -file reaction.out -time -node 1 2 -dof 1 3 reaction

constraints Transformation
numberer RCM
system BandGeneral
test NormUnbalance 1.0e-6 100
algorithm Newton

# Stage 1: Axial compression
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 0.0 -2.0e5 0.0 0.0 0.0
    load 4 0.0 0.0 -2.0e5 0.0 0.0 0.0
}
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

# Stage 2: Cyclic in-plane shear displacement
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1.0 0.0 0.0 0.0 0.0 0.0
}
integrator DisplacementControl 3 1 0.0001
analyze 15
integrator DisplacementControl 3 1 -0.0001
analyze 30
integrator DisplacementControl 3 1 0.0001
analyze 30
wipe
