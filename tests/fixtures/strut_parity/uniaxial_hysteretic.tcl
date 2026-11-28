# Cyclic uniaxial Hysteretic parity test (3-point asymmetric backbones, pinching, damage, degraded unloading)
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

# Hysteretic: tag s1p e1p s2p e2p s3p e3p s1n e1n s2n e2n s3n e3n pinchX pinchY damage1 damage2 beta
uniaxialMaterial Hysteretic 1 \
    100.0 0.005 140.0 0.020 60.0 0.050 \
   -90.0 -0.004 -125.0 -0.018 -50.0 -0.045 \
    0.6 0.4 0.02 0.01 0.3

uniaxialMaterial Elastic 2 500.0

element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 2 -mat 2 -dir 1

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

# Drive through all 3 backbone segments in both positive and negative directions with reversals
foreach {du nsteps} {
     0.001 12
    -0.001 24
     0.001 38
    -0.001 60
     0.001 88
    -0.001 105
     0.001 80
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
