wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial Cast 1 4 150 50 345 200000 500 .02 20 .925 .15 .02 1 .03 1
uniaxialMaterial Elastic 2 50000
uniaxialMaterial CastFuse 3 3 175 55 320 205000 475 .035 19 .9 .17 .015 .95 .045 1.2
element truss 1 1 2 1.0 1
element truss 2 1 2 1.0 2
element truss 3 1 2 1.0 3

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file stress.out -ele 1 material stress
recorder Element -precision 16 -file tangent.out -ele 1 material tangent
recorder Element -precision 16 -file fuse_stress.out -ele 3 material stress
recorder Element -precision 16 -file fuse_tangent.out -ele 3 material tangent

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
      1.0 33
     -1.0 25
     -2.0 23
      1.5 24
     -1.0 13
      2.0 32
     -2.0 57
      1.0 39
} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $nsteps] != 0} {
        error "cast fuse cycling failed"
    }
}
