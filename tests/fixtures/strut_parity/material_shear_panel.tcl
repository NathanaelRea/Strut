wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial ShearPanel 1 10 .003 19 .010 28 .028 19 .07 .45 .38 .12 .24 .09 1.3 1.5 .8 .17 .20 1.1 1.4 .46 .19 .21 1.7 2 .5 6.5 23
uniaxialMaterial ShearPanel 2 12 .004 20 .015 33 .032 21 .063 -9 -.0035 -18 -.013 -25 -.027 -16 -.068 .37 .40 .12 .48 .61 .08 .31 .15 1.4 1.6 .76 .17 .22 1.4 1.5 .44 .20 .18 1.6 1.9 .59 7 26
uniaxialMaterial ShearPanel 3 10 .003 19 .010 28 .028 19 .07 .45 .38 .12 .24 .24 .24 .24 .24 .24 .24 .24 .24 .24 .24 .24 .24 .24 .24 6.5 23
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
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator DisplacementControl 2 1 0.001
analysis Static

set current 0.0
foreach {target count} {
    .0253 25  .0121 13  .0199 10  -.0348 50  -.0178 17  -.0247 7
    -.0109 13  .0532 55  .0242 25  .0419 18  -.0792 70  .0763 80
    .0271 40  -.0479 50  .0351 50
} {
    set increment [expr {($target - $current) / $count}]
    integrator DisplacementControl 2 1 $increment
    if {[analyze $count] != 0} {
        error "ShearPanel failed to reach target displacement $target"
    }
    set current $target
}
