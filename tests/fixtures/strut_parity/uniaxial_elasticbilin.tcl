# Cyclic uniaxial asymmetric ElasticBilin parity test
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

# Asymmetric positive/negative bilinear elastic (E1P E2P eps2P E1N E2N eps2N)
uniaxialMaterial ElasticBilin 1 2000.0 300.0 0.005 1500.0 150.0 -0.003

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
test NormUnbalance 1.0e-10 30 0
algorithm Newton
analysis Static

foreach {du nsteps} {
     0.001 12
    -0.001 22
     0.001 28
    -0.001 32
     0.001 18
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
