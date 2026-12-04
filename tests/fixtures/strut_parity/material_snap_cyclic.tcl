wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

damageModel NormalizedPeak 1 .25 -.25 deformation
damageModel ParkAng 2 .4 .02 60
damageModel NormalizedPeak 3 .18 -.22 plasticDefo
damageModel HystereticEnergy 4 125 .8
uniaxialMaterial Clough 1 1000 10 -9 .04 .2 -.14 .035 -.032 80 100 130 90 1 1 .9 1.15
uniaxialMaterial CloughHenry 2 1000 10 -9 .04 .2 -.14 .035 -.032 80 100 130 90 1 1 .9 1.15
uniaxialMaterial CloughDamage 3 1000 10 -9 .04 .2 -.14 .035 -.032 1 2 3 4
uniaxialMaterial Pinching 4 1000 10 -9 .04 .2 -.14 .035 -.032 .45 .65 .5 80 100 130 90 1 1 .9 1.15
uniaxialMaterial PinchingDamage 5 1000 10 -9 .04 .2 -.14 .035 -.032 .45 .65 .5 1 2 3 4
uniaxialMaterial Elastic 6 250000
foreach tag {1 2 3 4 5 6} {
    element truss $tag 1 2 1.0 $tag
}
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
foreach tag {1 2 3 4 5} {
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
        error "SNAP cyclic material cycling failed"
    }
}
