# Nonlinear cyclic static + transient parity test for a LayeredShell section whose PlateRebar
# layers are all Steel02 or Elastic, which Strut keeps as compact rebar points, including a
# 45-degree layer, on ShellMITC4 and ShellMITC9. The model has no other uniaxial material and
# the transient stage has no committed-stiffness damping, so only the rebar asks for the
# material state to be updated at the accepted displacement before commit. The loose transient
# tolerance leaves a last correction large enough to show if that update is skipped.
wipe
model basic -ndm 3 -ndf 6

# 3x1 ShellMITC4 cantilever strip in the XY plane (L=30.0, W=10.0)
node 1  0.0  0.0 0.0
node 2 10.0  0.0 0.0
node 3 20.0  0.0 0.0
node 4 30.0  0.0 0.0
node 5  0.0 10.0 0.0
node 6 10.0 10.0 0.0
node 7 20.0 10.0 0.0
node 8 30.0 10.0 0.0

# One ShellMITC9 cantilever beside it (L=20.0, W=10.0)
node 11  0.0 20.0 0.0
node 12 20.0 20.0 0.0
node 13 20.0 30.0 0.0
node 14  0.0 30.0 0.0
node 15 10.0 20.0 0.0
node 16 20.0 25.0 0.0
node 17 10.0 30.0 0.0
node 18  0.0 25.0 0.0
node 19 10.0 25.0 0.0

fix 1 1 1 1 1 1 1
fix 5 1 1 1 1 1 1
fix 11 1 1 1 1 1 1
fix 14 1 1 1 1 1 1
fix 18 1 1 1 1 1 1

foreach nid {2 3 4 6 7 8 12 13 15 16 17 19} {
    mass $nid 0.04 0.04 0.04 0.0 0.0 0.0
}

nDMaterial ElasticIsotropic 1 2000.0 0.2 0.0002
nDMaterial PlateFromPlaneStress 2 1 833.333333
uniaxialMaterial Steel02 3 20.0 29000.0 0.02 18.0 0.925 0.15
uniaxialMaterial Elastic 4 29000.0
nDMaterial PlateRebar 6 3 0.0
nDMaterial PlateRebar 7 4 90.0
nDMaterial PlateRebar 9 3 45.0

# Layers: matrix, Steel02 0, Elastic 90, Steel02 45, core, Elastic 90, Steel02 0, matrix
section LayeredShell 1 8 \
    2 0.15 \
    6 0.12 \
    7 0.06 \
    9 0.04 \
    2 0.96 \
    7 0.06 \
    6 0.12 \
    2 0.15

element ShellMITC4 1 1 2 6 5 1
element ShellMITC4 2 2 3 7 6 1
element ShellMITC4 3 3 4 8 7 1
element ShellMITC9 4 11 12 13 14 15 16 17 18 19 1

recorder Node -precision 16 -file disp.out -node 2 3 4 6 7 8 12 13 15 16 17 19 -dof 1 2 3 4 5 6 disp
recorder Node -precision 16 -file react.out -node 1 5 11 14 18 -dof 1 2 3 4 5 6 reaction
recorder Element -precision 16 -file element_force.out -ele 1 globalForce
recorder Element -precision 16 -file element_force_mitc9.out -ele 4 globalForce
recorder Element -precision 16 -file section_force.out -ele 1 section 1 forces
recorder Element -precision 16 -file steel02_stress.out -ele 1 section 1 fiber 2 stress
recorder Element -precision 16 -file steel02_strain.out -ele 1 section 1 fiber 2 strain
recorder Element -precision 16 -file elastic_stress.out -ele 1 section 1 fiber 3 stress
recorder Element -precision 16 -file angled_stress.out -ele 1 section 1 fiber 4 stress
recorder Element -precision 16 -file elastic_strain.out -ele 1 section 1 fiber 3 strain
recorder Element -precision 16 -file mitc9_angled_stress.out -ele 4 section 1 fiber 4 stress
recorder Element -precision 16 -file mitc9_steel02_stress.out -ele 4 section 1 fiber 7 stress

# Stage 1: cyclic static bending with rebar yielding in both directions
timeSeries Linear 1
pattern Plain 1 1 {
    load 4 0.3 0.0 1.0 0.0 0.0 0.0
    load 8 0.3 0.0 1.0 0.0 0.0 0.0
    load 12 0.2 0.0 0.5 0.0 0.0 0.0
    load 13 0.2 0.0 0.5 0.0 0.0 0.0
    load 16 0.4 0.0 1.0 0.0 0.0 0.0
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

# Stage 2: nonlinear transient Newmark oscillation from the yielded state
loadConst -time 0.0
wipeAnalysis
timeSeries Trig 2 0.0 0.50 0.20
pattern Plain 2 2 {
    load 4 0.0 0.0 6.0 0.0 0.0 0.0
    load 8 0.0 0.0 6.0 0.0 0.0 0.0
    load 12 0.0 0.0 3.0 0.0 0.0 0.0
    load 13 0.0 0.0 3.0 0.0 0.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-4 40 0
algorithm Newton
rayleigh 0.05 0.0 0.001 0.0
integrator Newmark 0.5 0.25
analysis Transient
analyze 40 0.015
