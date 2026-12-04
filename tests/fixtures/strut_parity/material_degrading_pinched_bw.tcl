wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial DegradingPinchedBW 1 1 2000 0.9 0.03 24000 1.6 0.1 0.5 0.03 0.07 0.12 0.15 0.2 0.2 2 150 0.45 1e-10 100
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
integrator DisplacementControl 2 1 0.025
analysis Static

foreach {du nsteps} {
     0.025 14
    -0.025 30
     0.025 26
    -0.025 19
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
