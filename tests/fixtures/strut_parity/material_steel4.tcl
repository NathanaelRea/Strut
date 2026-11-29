wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial Elastic 2 1500
uniaxialMaterial Steel4 3 60 29000 -asym -kin 0.021 21 0.17 0.13 0.028 17 0.2 0.16 -iso 0.015 0.6 0.007 22 1.2 0.011 0.7 0.004 18 -ult 95 15 76 13 -mem 8 -init 7
uniaxialMaterial Parallel 1 2 3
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
