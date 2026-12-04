wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial ConcreteD 2 -30 -.002 3.2 .00018 30000 2.5 1.5
uniaxialMaterial ConcreteD 3 -23 -.0018 2.5 .00016 26000 2.2 1.2 .19 1.03
uniaxialMaterial Elastic 4 6000
uniaxialMaterial Parallel 1 2 3 4
element truss 1 1 2 1.0 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file stress.out -ele 1 material stress

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40 0
algorithm Newton
integrator DisplacementControl 2 1 0.00023
analysis Static

foreach {du nsteps} {
     0.00023 14
    -0.00023 30
     0.00023 26
    -0.00023 19
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
