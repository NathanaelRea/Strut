wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial SteelFractureDI 1 325 360 200000 .015 18 .925 .15 .02 1 .03 1 450 .4 140 .16
uniaxialMaterial Elastic 2 5000
element truss 1 1 2 1.0 1
element truss 2 1 2 1.0 2

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file stress.out -ele 1 material stress
recorder Element -precision 16 -file damage.out -ele 1 material damage
recorder Element -precision 16 -file failure.out -ele 1 material failure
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
integrator DisplacementControl 2 1 0.0028
analysis Static

foreach {du nsteps} {
     0.0028 14
    -0.0028 30
     0.0028 26
    -0.0028 19
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
