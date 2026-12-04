wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial ECC01 1 3.5 .0002 5.2 .015 .03 -31.0 -.0024 -.007 1.4 1.8 1.4 1.7 .45 .4
uniaxialMaterial Elastic 2 50000
uniaxialMaterial ECC01 3 3.5 .0002 5.2 .015 .03 31.0 .0024 .007 1.4 1.8 1.4 1.7 .45 .4
element truss 1 1 2 1.0 1
element truss 2 1 2 1.0 2
element truss 3 1 2 1.0 3

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file stress.out -ele 1 material stress
recorder Element -precision 16 -file tangent.out -ele 1 material tangent
recorder Element -precision 16 -file positive_data_stress.out -ele 3 material stress
recorder Element -precision 16 -file positive_data_tangent.out -ele 3 material tangent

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
     0.0002 31
    -0.0002 13
     0.0002 8
    -0.0005 34
     0.0003 8
    -0.0003 7
     0.001 32
    -0.0005 21
     0.0006 41
    -0.001 49
     0.001 29
} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $nsteps] != 0} {
        error "ECC01 cycling failed"
    }
}
