# Cyclic uniaxial HystereticAsym parity test (positive and negative gamma, asymmetric beta1/beta2)
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

uniaxialMaterial HystereticAsym 1 100.0 10.0 0.8 1.6 0.7 0.35
uniaxialMaterial HystereticAsym 2 100.0 10.0 5.0 0.9 1.5 -0.25 -alpha

element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 2 -mat 2 -dir 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 reaction
recorder Element -precision 16 -file ele1_force.out -ele 1 force
recorder Element -precision 16 -file ele2_force.out -ele 2 force
recorder Element -precision 16 -file ele1_def.out -ele 1 deformation
recorder Element -precision 16 -file ele2_def.out -ele 2 deformation

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1.0e-10 40 0
algorithm Newton
analysis Static

foreach {du nsteps} {
     0.01 15
    -0.01 30
     0.01 45
    -0.01 60
     0.01 45
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
