wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial AxialSpHD 1 1200 120 -100 .8 .07 .28 .12 -35 1.55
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
integrator DisplacementControl 2 1 0.018
analysis Static

foreach {du nsteps} {
     0.018 14
    -0.018 30
     0.018 26
    -0.018 19
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
