wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial Elastic 2 65.0
uniaxialMaterial GNG 3 1200 13 0.011 0.08
uniaxialMaterial GNG 4 1500 12 0.014
element truss 1 1 2 1.0 3
element truss 2 1 2 1.0 4
element truss 3 1 2 1.0 2

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file stress.out -ele 1 material stress
recorder Element -precision 16 -file demand.out -ele 1 2 material demand
recorder Element -precision 16 -file ratchet.out -ele 1 2 material 1 ratchetCount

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
