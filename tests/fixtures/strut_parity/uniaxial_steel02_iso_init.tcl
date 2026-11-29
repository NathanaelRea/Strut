# Cyclic uniaxial Steel02 parity test with isotropic hardening (a1..a4) and initial stress (sigInit)
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

# Steel02: tag Fy E0 b R0 cR1 cR2 a1 a2 a3 a4 sigInit
uniaxialMaterial Steel02 1 400.0 200000.0 0.02 18.0 0.925 0.15 0.05 1.0 0.04 1.0 80.0

element zeroLength 1 1 2 -mat 1 -dir 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 reaction
recorder Element -precision 16 -file ele1_force.out -ele 1 force
recorder Element -precision 16 -file ele1_def.out -ele 1 deformation

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 40 0
algorithm Newton
integrator DisplacementControl 2 1 0.001
analysis Static

foreach {du nsteps} {
     0.001 12
    -0.001 24
     0.001 32
    -0.001 40
     0.001 36
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
