wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial SmoothPSConcrete 1 35 8 30000
uniaxialMaterial SmoothPSConcrete 2 30 7 28000 .0022 .006 .27
uniaxialMaterial Elastic 3 100000
element truss 1 1 2 1.0 1
element truss 2 1 2 1.0 2
element truss 3 1 2 1.0 3

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file stress.out -ele 1 material stress
recorder Element -precision 16 -file tangent.out -ele 1 material tangent
recorder Element -precision 16 -file custom_stress.out -ele 2 material stress
recorder Element -precision 16 -file custom_tangent.out -ele 2 material tangent

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30 0
algorithm Newton
integrator DisplacementControl 2 1 0.00001
analysis Static

foreach {du nsteps} {
     0.00001 3
    -0.0000103 14
     0.0000107 22
    -0.00009 25
     0.00003 13
    -0.00004 18
     0.00012 28
    -0.00021 49
     0.00019 44
    -0.00017 17
} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $nsteps] != 0} {
        error "SmoothPSConcrete cycling failed"
    }
}
