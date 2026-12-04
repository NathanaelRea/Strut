wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial FRCC 1 30000 .00012 3.6 .006 5 .02 2 .01 1.2 1.2 1.2 1.2 1.2 1.2 -.002 -32 -.015 1.2 1.2 1.2 1.2 1.2 1.2 3
uniaxialMaterial Elastic 2 50000
uniaxialMaterial FRCC 3 31000 .00013 3.9 .0065 5.8 .022 2 .02 1.25 1.45 1.25 1.2 1.2 1.25 -.0021 -34 -.017 1.2 1.15 1.2 1.2 1.3 1.2 3
element truss 1 1 2 1.0 1
element truss 2 1 2 1.0 2
element truss 3 1 2 1.0 3

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file stress.out -ele 1 material stress
recorder Element -precision 16 -file tangent.out -ele 1 material tangent
recorder Element -precision 16 -file alias_stress.out -ele 3 material stress
recorder Element -precision 16 -file alias_tangent.out -ele 3 material tangent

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
     0.0001 8
    -0.0001 4
     0.00015 24
    -0.0003 47
     0.00015 17
    -0.00015 9
     0.0003 72
    -0.000225 89
     0.0002 27
} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $nsteps] != 0} {
        error "frcc cycling failed"
    }
}
