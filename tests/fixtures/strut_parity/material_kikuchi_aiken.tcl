wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial KikuchiAikenHDR 1 X0.6 0.25 0.20 -coGHU 1.05 0.97 1.08 -coMSS 1.06 0.94
uniaxialMaterial Elastic 2 5000000
uniaxialMaterial KikuchiAikenLRB 3 1 0.25 0.20 450000 0.01 9000000 1000000 8 -coKQ 0.97 1.05 -coMSS 1.06 0.94 -T 23
element truss 1 1 2 1.0 1
element truss 2 1 2 1.0 2
element truss 3 1 2 1.0 3

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file stress.out -ele 1 material stress
recorder Element -precision 16 -file tangent.out -ele 1 material tangent
recorder Element -precision 16 -file lrb_stress.out -ele 3 material stress
recorder Element -precision 16 -file lrb_tangent.out -ele 3 material tangent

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
     0.004 8
    -0.004 4
     0.006 24
    -0.012 47
     0.006 17
    -0.006 9
     0.012 72
    -0.009 89
     0.008 27
} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $nsteps] != 0} {
        error "bearing cycling failed"
    }
}
