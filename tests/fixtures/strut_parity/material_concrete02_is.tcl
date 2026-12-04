wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial Elastic 2 20000.0
uniaxialMaterial Concrete02IS 3 28500 -45 -0.002 -8 -0.007 0.1 3 800
uniaxialMaterial Concrete02IS 4 17000 37 0.002 9 0.008
uniaxialMaterial Parallel 1 2 3 4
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
integrator DisplacementControl 2 1 0.0005
analysis Static

foreach {du nsteps} {
     0.0005 14
    -0.0005 30
     0.0005 26
    -0.0005 19
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
