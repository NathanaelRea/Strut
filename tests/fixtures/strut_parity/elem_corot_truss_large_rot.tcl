# Cyclic large-rotation corotTruss parity test (2-bar shallow von Mises toggle truss snapping through and back)
wipe
model basic -ndm 2 -ndf 2

# Asymmetric 2-bar toggle truss (initial rise 3.0 over spans 6.0 and 8.0 => ~26 deg and ~20 deg)
node 1 0.0 0.0
node 2 6.0 3.0
node 3 14.0 0.0

fix 1 1 1
fix 3 1 1

# Nonlinear steel yields during snap-through and reversal
uniaxialMaterial Steel02 1 250.0 20000.0 0.03 18.0 0.925 0.15

element corotTruss 1 1 2 1.2 1
element corotTruss 2 2 3 1.0 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 disp
recorder Node -precision 16 -file react.out -node 1 3 -dof 1 2 reaction
recorder Element -precision 16 -file ele1_force.out -ele 1 force
recorder Element -precision 16 -file ele2_force.out -ele 2 force
recorder Element -precision 16 -file ele1_axial.out -ele 1 axialForce
recorder Element -precision 16 -file ele2_stress.out -ele 2 material stress

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 -1.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 40 0
algorithm Newton
integrator DisplacementControl 2 2 -0.15
analysis Static

# Drive apex from y=+3.0 through y=0.0 (snap-through) to y=-4.5 (>50 deg total rotation), then reverse back
foreach {du nsteps} {
    -0.15 50
     0.15 56
    -0.15 44
} {
    integrator DisplacementControl 2 2 $du
    analyze $nsteps
}
