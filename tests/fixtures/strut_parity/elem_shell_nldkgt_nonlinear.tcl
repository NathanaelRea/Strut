# Nonlinear cyclic + transient parity test for ShellNLDKGT with LayeredShell (PlateFromPlaneStress + nonlinear Steel02 PlateRebar)
wipe
model basic -ndm 3 -ndf 6

# 2x1 cantilever plate in XY plane (L=40, W=20), meshed with 4 ShellNLDKGT triangles
node 1  0.0  0.0 0.0
node 2 20.0  0.0 0.0
node 3 40.0  0.0 0.0
node 4  0.0 20.0 0.0
node 5 20.0 20.0 0.0
node 6 40.0 20.0 0.0

fix 1 1 1 1 1 1 1
fix 4 1 1 1 1 1 1

# Lumped nodal masses for transient phase
mass 2 0.05 0.05 0.05 0.0 0.0 0.0
mass 3 0.05 0.05 0.05 0.0 0.0 0.0
mass 5 0.05 0.05 0.05 0.0 0.0 0.0
mass 6 0.05 0.05 0.05 0.0 0.0 0.0

# LayeredShell: elastic matrix (PlateFromPlaneStress over ElasticIsotropic) + top/bottom nonlinear Steel02 PlateRebar
nDMaterial ElasticIsotropic 1 2000.0 0.2 0.0002
nDMaterial PlateFromPlaneStress 2 1 833.333333
uniaxialMaterial Steel02 3 20.0 29000.0 0.02 18.0 0.925 0.15
nDMaterial PlateRebar 4 3 0.0
nDMaterial PlateRebar 5 3 90.0

# 7 layers: outer matrix, top rebar (0 & 90), core matrix, bottom rebar (90 & 0), outer matrix
section LayeredShell 1 7 \
    2 0.20 \
    4 0.15 \
    5 0.08 \
    2 1.20 \
    5 0.08 \
    4 0.15 \
    2 0.20

element ShellNLDKGT 1 1 2 5 1
element ShellNLDKGT 2 1 5 4 1
element ShellNLDKGT 3 2 3 6 1
element ShellNLDKGT 4 2 6 5 1

recorder Node -precision 16 -file disp.out -node 2 3 5 6 -dof 1 2 3 4 5 6 disp
recorder Node -precision 16 -file react.out -node 1 4 -dof 1 2 3 4 5 6 reaction
recorder Element -precision 16 -file element_force.out -ele 1 globalForce
recorder Element -precision 16 -file section_force.out -ele 1 section 1 forces
recorder Element -precision 16 -file section_deformation.out -ele 1 section 1 deformations
recorder Element -precision 16 -file fiber_stress.out -ele 1 section 1 fiber 2 stress
recorder Element -precision 16 -file fiber_strain.out -ele 1 section 1 fiber 2 strain

# Stage 1: cyclic static nonlinear bending (rebar yields deeply in both +Z and -Z bending)
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.4 0.0 1.0 0.0 0.0 0.0
    load 6 0.4 0.0 1.0 0.0 0.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 40 0
algorithm Newton
analysis Static

foreach {du nsteps} {
     0.10 14
    -0.10 28
     0.10 28
    -0.10 14
} {
    integrator DisplacementControl 3 3 $du
    analyze $nsteps
}

# Stage 2: transient dynamic Newmark response from yielded state under reversing pulse
loadConst -time 0.0
wipeAnalysis
timeSeries Trig 2 0.0 0.40 0.16
pattern Plain 2 2 {
    load 3 0.0 0.0 8.0 0.0 0.0 0.0
    load 6 0.0 0.0 8.0 0.0 0.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 40 0
algorithm Newton
rayleigh 0.05 0.0 0.0 0.001
integrator Newmark 0.5 0.25
analysis Transient
analyze 40 0.01
