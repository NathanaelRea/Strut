wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial Pinching4 1 10 0.007 14 0.02 13 0.04 7 0.08 -8 -0.006 -12 -0.022 -9 -0.045 -5 -0.085 \
    0.45 0.35 0.1 0.5 0.3 0.12 \
    0.15 0.13 1 1.1 0.5 0.08 0.10 1 0.9 0.3 0.1 0.25 1.1 1 0.45 10 cycle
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
integrator DisplacementControl 2 1 0.003
analysis Static

foreach {du nsteps} {
     0.003 14
    -0.003 30
     0.003 26
    -0.003 19
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
