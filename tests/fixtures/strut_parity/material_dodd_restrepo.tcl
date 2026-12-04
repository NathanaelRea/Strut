wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial Dodd_Restrepo 1 60 95 .012 .15 29000 .045 75
uniaxialMaterial DoddRestrepo 2 60 95 .012 .15 29000 .045 75 0.2
uniaxialMaterial Restrepo 3 60 95 .012 .15 29000 .045 75 1.8 1.3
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
    load 2 1.0 0.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 45 0
algorithm Newton
integrator DisplacementControl 2 1 0.001
analysis Static

foreach {du nsteps} {
     .0011 42
    -.0004 17
     .0002 13
    -.0013 64
     .0003 23
    -.0002 18
     .0012 52
    -.001 37
     .0008 52
} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $nsteps] != 0} {
        error "Dodd_Restrepo cycling failed"
    }
}
