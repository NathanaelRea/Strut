# Cyclic uniaxial HystereticSmooth parity test (standard fbar and -alpha option)
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

uniaxialMaterial HystereticSmooth 1 120.0 12.0 0.9 1.2
uniaxialMaterial HystereticSmooth 2 120.0 12.0 6.0 0.8 -alpha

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

# Multi-amplitude cyclic protocol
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
