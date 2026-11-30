wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial Elastic 2 360
if {![info exists concreteTension]} {set concreteTension {0.55 0.004 0.15}}
uniaxialMaterial Concrete04 3 5.0 0.002 0.006 4200 {*}$concreteTension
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
