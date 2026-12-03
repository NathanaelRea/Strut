wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial ResilienceMaterialHR 1 .01 10 .04 20 1000 50 .5
uniaxialMaterial Elastic 2 5000
element truss 1 1 2 1.0 1
element truss 2 1 2 1.0 2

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
integrator DisplacementControl 2 1 0.002
analysis Static

foreach {du nsteps} {
     0.002 12
    -0.002 5
     0.002 29
    -0.002 32
    -0.002 23
     0.002 9
    -0.002 15
     0.002 24
     0.002 14
    -0.002 33
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
