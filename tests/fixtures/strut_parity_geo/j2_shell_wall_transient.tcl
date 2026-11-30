# Two-panel wall under a reversing transient load after axial preload.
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

nDMaterial J2Plasticity 1 30000 12000 45 75 12 500
nDMaterial PlateFiber 2 1
nDMaterial PlaneStress 3 1
nDMaterial PlateFromPlaneStress 4 3 12000
section LayeredShell 1 4 1 0.05 2 0.05 4 0.05 1 0.05

mass 3 1.0 0.0 1.0 0.0 0.0 0.0
mass 5 1.0 0.0 1.0 0.0 0.0 0.0

element ShellMITC4 1 1 2 4 3 1
element ShellMITC4 2 3 4 6 5 1

recorder Node -file disp.out -time -node 3 4 5 6 -dof 1 3 disp
recorder Node -file reaction.out -time -node 1 2 -dof 1 3 reaction
recorder Element -file forces.out -time -ele 1 2 globalForces
recorder Element -file stresses.out -time -ele 1 2 stresses
recorder Element -file strains.out -time -ele 1 2 strains

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 50
algorithm Newton

# Stage 1: Axial gravity compression
timeSeries Linear 1
pattern Plain 1 1 {
    load 5 0.0 0.0 -2.5 0.0 0.0 0.0
    load 6 0.0 0.0 -2.5 0.0 0.0 0.0
}
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

# Drive both panels through a short reversing lateral pulse.
wipeAnalysis
timeSeries Trig 2 0.0 0.4 0.2
pattern Plain 2 2 {
    load 5 25.0 0.0 0.0 0.0 0.0 0.0
}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 50
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 20 0.02] != 0} {error "wall transient failed"}
wipe
