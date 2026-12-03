wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial IMKPeakOriented 1 1000 0.012 0.04 0.13 10 1.25 0.27 -0.013 -0.035 -0.112 -8.5 1.18 0.22 0.95 0.75 1.05 1.15 1 1 1 1 1 0.8
uniaxialMaterial Elastic 2 5000
element truss 2 1 2 1.0 2
element truss 1 1 2 1.0 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file stress.out -ele 1 material stress
recorder Element -precision 16 -file tangent.out -ele 1 material tangent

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
     0.003 14
    -0.003 23
    -0.003 19
     0.003 30
     0.003 55
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
