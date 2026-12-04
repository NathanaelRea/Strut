wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial Trilinwp 2 60 .01 100 .035 120 .08 -55 -.012 -90 -.04 -110 -.09 .4 .6 .04 .015 .3 100 -180 0
uniaxialMaterial Trilinwp2 3 60 .01 100 .035 120 .08 .4 .6 .04 .015 .3 100 -180 -250 130 2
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
integrator DisplacementControl 2 1 0.008
analysis Static

foreach {du nsteps} {
     0.008 14
    -0.008 30
     0.008 26
    -0.008 19
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
