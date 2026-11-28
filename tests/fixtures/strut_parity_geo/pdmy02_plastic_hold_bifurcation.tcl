# Minimal 1-element (1-GP) 3D SSPbrickUP + PDMY02 reproducer of the zero-strain-increment
# isLoadReversal bifurcation during a zero-load plastic hold (stage 0 -> stage 1, analyze 4 -> shear).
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

foreach n {1 2 3 4} {
    fix $n 1 1 1 1
}
foreach n {5 6 7 8} {
    fix $n 0 1 0 1
}
equalDOF 5 6 1 3
equalDOF 5 7 1 3
equalDOF 5 8 1 3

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

# Stage 1: Elastic confinement (sigma_zz = -100 kPa)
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

# Stage 2: Zero-load plastic hold (triggers isLoadReversal sign bifurcation on O(1e-16) rounding)
updateMaterialStage -material 1 -stage 1
integrator LoadControl 0.25
analyze 4

# Stage 3: Shear after plastic hold (exposes divergent activeSurfaceNum/history branch)
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 1.0 0.0 0.0 0.0
}
integrator DisplacementControl 5 1 0.0005
analyze 10
wipe
