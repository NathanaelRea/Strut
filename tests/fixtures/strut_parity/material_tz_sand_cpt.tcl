wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial TzSandCPT 1 10000 100 1.0 0.04 1.6 0.5 0.0357 101
uniaxialMaterial Elastic 2 150.0
element zeroLength 2 1 2 -mat 2 -dir 1
element zeroLength 1 1 2 -mat 1 -dir 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force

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
     0.0005 4
     0.012 12
    -0.012 17
     0.012 10
    -0.012 10
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
