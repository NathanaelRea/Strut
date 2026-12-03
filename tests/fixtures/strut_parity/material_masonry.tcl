wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial Masonry 1 -8 .32 -.0025 -.014 -.00012 4200 1.4 .9 .6 -.002 -.008 .20 .18 .12 .25 1.35 .18 .25 1.17 .65 1
uniaxialMaterial Masonryt 2 -8 .32 -.0025 -.014 -.00012 4200 1.4 .9 .6 -.002 -.008 .20 .18 .12 .25 1.35 .18 .25 1.17 .65 1
uniaxialMaterial Masonry 3 -7 .28 -.0023 -.012 -.0001 4100 1.0 .8 .65 -.0017 -.006 .22 .19 .13 .28 1.4 .17 .28 1.13 .69 2
uniaxialMaterial Masonryt 4 -7 .28 -.0023 -.012 -.0001 4100 1.0 .8 .65 -.0017 -.006 .22 .19 .13 .28 1.4 .17 .28 1.13 .69 2
uniaxialMaterial Elastic 5 250000
foreach tag {1 2 3 4 5} {
    element truss $tag 1 2 1.0 $tag
}
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
foreach tag {1 2 3 4} {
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
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator DisplacementControl 2 1 0.00001
analysis Static

set current 0.0
foreach {target count} {
    .000091 11 .000028 7 -.00123 27 -.00048 15 -.00187 25 -.00095 19
    -.00372 28 -.00217 17 -.00453 34 -.0040 11 -.00428 8 -.00252 32
    .000143 40 -.00721 45 -.00313 26 -.00917 33 -.00517 25
    -.01391 38 -.00927 27 -.02119 59 -.00331 38 .00051 30
} {
    set increment [expr {($target - $current) / $count}]
    integrator DisplacementControl 2 1 $increment
    if {[analyze $count] != 0} {
        error "Masonry failed to reach target displacement $target"
    }
    set current $target
}
