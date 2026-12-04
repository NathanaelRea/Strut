wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial DoddRestr 1 29000 60 .012 .045 75 .15 95 -1 .35
uniaxialMaterial DoddRestr 2 29000 60 .012 .045 75 .15 95 .28 .31
uniaxialMaterial DoddRestr 3 29000 60 .012 .045 75 .15 95 -.5 .35 .20 1.1 .002
uniaxialMaterial Elastic 4 250000
foreach tag {1 2 3 4} {
    element truss $tag 1 2 1.0 $tag
}
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
foreach tag {1 2 3} {
    recorder Element -precision 16 -file force_$tag.out -ele $tag force
    recorder Element -precision 16 -file stress_$tag.out -ele $tag material stress
    recorder Element -precision 16 -file tangent_$tag.out -ele $tag material tangent
}

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1000.0 0.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 45 0
algorithm Newton
integrator DisplacementControl 2 1 0.001
analysis Static

foreach {du nsteps} {
     .0011 54
    -.0004 27
     .0002 17
    -.0013 77
     .0003 23
    -.0002 18
     .0012 76
    -.001 47
     .0008 52
} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $nsteps] != 0} {
        error "DoddRestr cycling failed"
    }
}
