wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial SPSW02 1 200000 .02 -params 300 90 .10 0.2 1.1 .03 -R 35 -Damage 3 -.005 25 1 .01
uniaxialMaterial Elastic 2 50000
uniaxialMaterial SPSW02 3 200000 .02 -geom 300 4 2000 3000 -R 35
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
     0.0004 8
    -0.0004 4
     0.0006 24
    -0.0012 47
     0.0006 17
    -0.0006 9
     0.0012 72
    -0.0009 89
     0.0008 27
} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $nsteps] != 0} {
        error "spsw02 cycling failed"
    }
}
