# Nonlinear cyclic static + transient parity test for ShellNLDKGQ with LayeredShell (geometric + material nonlinearity)
wipe
model basic -ndm 3 -ndf 6

# 3x1 cantilever strip in XY plane (L=30.0, W=10.0), meshed with 3 ShellNLDKGQ elements
node 1  0.0  0.0 0.0
node 2 10.0  0.0 0.0
node 3 20.0  0.0 0.0
node 4 30.0  0.0 0.0
node 5  0.0 10.0 0.0
node 6 10.0 10.0 0.0
node 7 20.0 10.0 0.0
node 8 30.0 10.0 0.0

fix 1 1 1 1 1 1 1
fix 5 1 1 1 1 1 1

foreach nid {2 3 4 6 7 8} {
    mass $nid 0.04 0.04 0.04 0.0 0.0 0.0
}

# LayeredShell: elastic matrix (PlateFromPlaneStress) + top/bottom nonlinear Steel02 PlateRebar
nDMaterial ElasticIsotropic 1 2000.0 0.2 0.0002
nDMaterial PlateFromPlaneStress 2 1 833.333333
uniaxialMaterial Steel02 3 20.0 29000.0 0.02 18.0 0.925 0.15
nDMaterial PlateRebar 4 3 0.0
nDMaterial PlateRebar 5 3 90.0

section LayeredShell 1 7 \
    2 0.15 \
    4 0.12 \
    5 0.06 \
    2 0.90 \
    5 0.06 \
    4 0.12 \
    2 0.15

element ShellNLDKGQ 1 1 2 6 5 1
element ShellNLDKGQ 2 2 3 7 6 1
element ShellNLDKGQ 3 3 4 8 7 1

recorder Node -precision 16 -file disp.out -node 2 3 4 6 7 8 -dof 1 2 3 4 5 6 disp
recorder Node -precision 16 -file react.out -node 1 5 -dof 1 2 3 4 5 6 reaction
recorder Element -precision 16 -file element_force.out -ele 1 globalForce
recorder Element -precision 16 -file section_force.out -ele 1 section 1 forces
recorder Element -precision 16 -file section_deformation.out -ele 1 section 1 deformations
recorder Element -precision 16 -file fiber_stress.out -ele 1 section 1 fiber 2 stress
recorder Element -precision 16 -file fiber_strain.out -ele 1 section 1 fiber 2 strain

# Stage 1: cyclic large-deflection + inelastic bending reversals (+Z to +3.0, -Z to -3.0, back to +3.0)
timeSeries Linear 1
pattern Plain 1 1 {
    load 4 0.3 0.0 1.0 0.0 0.0 0.0
    load 8 0.3 0.0 1.0 0.0 0.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 40 0
algorithm Newton
analysis Static

foreach {du nsteps} {
     0.25 12
    -0.25 24
     0.25 24
    -0.25 12
} {
    integrator DisplacementControl 4 3 $du
    analyze $nsteps
}

# Stage 2: nonlinear transient Newmark oscillation from yielded state
loadConst -time 0.0
wipeAnalysis
timeSeries Trig 2 0.0 0.50 0.20
pattern Plain 2 2 {
    load 4 0.0 0.0 6.0 0.0 0.0 0.0
    load 8 0.0 0.0 6.0 0.0 0.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 40 0
algorithm Newton
rayleigh 0.05 0.0 0.001 0.0
integrator Newmark 0.5 0.25
analysis Transient
analyze 40 0.015
