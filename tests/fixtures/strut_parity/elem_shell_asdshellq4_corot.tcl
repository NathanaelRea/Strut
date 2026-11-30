# Large-deflection cyclic static + transient parity test for ASDShellQ4 -corotational
wipe
model basic -ndm 3 -ndf 6

# 4x1 cantilever strip in XY plane (L=10.0, W=2.0), meshed with 4 ASDShellQ4 -corotational elements
node  1  0.0 0.0 0.0
node  2  2.5 0.0 0.0
node  3  5.0 0.0 0.0
node  4  7.5 0.0 0.0
node  5 10.0 0.0 0.0
node  6  0.0 2.0 0.0
node  7  2.5 2.0 0.0
node  8  5.0 2.0 0.0
node  9  7.5 2.0 0.0
node 10 10.0 2.0 0.0

fix 1 1 1 1 1 1 1
fix 6 1 1 1 1 1 1

# Lumped nodal masses for transient nonlinear corotational dynamics
foreach nid {2 3 4 5 7 8 9 10} {
    mass $nid 0.02 0.02 0.02 0.001 0.001 0.001
}

nDMaterial ElasticIsotropic 1 10000.0 0.25 0.0005
nDMaterial PlateFiber 2 1
section PlateFiber 1 2 0.25 Gauss

element ASDShellQ4 1 1 2 7 6 1 -corotational
element ASDShellQ4 2 2 3 8 7 1 -corotational
element ASDShellQ4 3 3 4 9 8 1 -corotational
element ASDShellQ4 4 4 5 10 9 1 -corotational

recorder Node -precision 16 -file disp.out -node 3 5 8 10 -dof 1 2 3 4 5 6 disp
recorder Node -precision 16 -file react.out -node 1 6 -dof 1 2 3 4 5 6 reaction
recorder Element -precision 16 -file element_force.out -ele 1 globalForce
recorder Element -precision 16 -file section_force.out -ele 1 section 1 forces
recorder Element -precision 16 -file section_deformation.out -ele 1 section 1 deformations
recorder Element -precision 16 -file fiber_stress.out -ele 1 section 1 fiber 1 stress
recorder Element -precision 16 -file fiber_strain.out -ele 1 section 1 fiber 1 strain

# Stage 1: cyclic large-rotation bending reversals (+Z to +3.5, reverse to -3.5, back to 0)
# with oblique in-plane + out-of-plane tip load to trigger strong geometric nonlinearity
timeSeries Linear 1
pattern Plain 1 1 {
    load 5  0.15 0.05 1.0 0.0 0.0 0.0
    load 10 0.15 -0.05 1.0 0.0 0.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 40 0
algorithm Newton
analysis Static

foreach {du nsteps} {
     0.25 14
    -0.25 28
     0.25 14
} {
    integrator DisplacementControl 5 3 $du
    analyze $nsteps
}

# Stage 2: large-amplitude nonlinear transient Newmark oscillation with -corotational
loadConst -time 0.0
wipeAnalysis
timeSeries Trig 2 0.0 0.60 0.20
pattern Plain 2 2 {
    load 5  0.0 0.0 6.0 0.0 0.0 0.0
    load 10 0.0 0.0 6.0 0.0 0.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 40 0
algorithm Newton
if {![info exists rayleighCoefficients]} {
    set rayleighCoefficients {0.05 0.0 0.0 0.0}
}
eval rayleigh $rayleighCoefficients
integrator Newmark 0.5 0.25
analysis Transient
analyze 40 0.015
