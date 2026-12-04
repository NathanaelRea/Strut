wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial SAWS 1 40 2 0.12 1000 0.05 -0.1 0.6 0.01 0.5 1.15
uniaxialMaterial SAWSMaterial 2 40 2 0.12 1000 0.05 -0.1 0.6 0.01 0.5 1.15
uniaxialMaterial Elastic 3 10000
element truss 1 1 2 1.0 1
element truss 2 1 2 1.0 2
element truss 3 1 2 1.0 3

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file stress.out -ele 1 material stress
recorder Element -precision 16 -file tangent.out -ele 1 material tangent
recorder Element -precision 16 -file alias_stress.out -ele 2 material stress
recorder Element -precision 16 -file alias_tangent.out -ele 2 material tangent

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30 0
algorithm Newton
integrator DisplacementControl 2 1 0.001
analysis Static

foreach {du nsteps} {
    0.001 130
   -0.002 130
    0.001 195
   -0.001 107
    0.003 172
   -0.003 188
} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $nsteps] != 0} {
        error "SAWS cycling failed"
    }
}
