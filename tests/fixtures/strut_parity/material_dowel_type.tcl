wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial DowelType 1 1.3 4.5 .76 .75 .9 1.15 .05 .035 .25 .18 .15 -exponential 240 .10 12 .14 75 .34
uniaxialMaterial DowelType 2 1.5 3.5 .72 1.2 .86 1.12 .02 .032 -.21 -.18 -.10 -bezier .023 5.5 .086 14 .14 16 70 .35
uniaxialMaterial DowelType 3 1.2 5 .80 .62 .84 1.1 .03 .028 .19 .15 .1 -piecewise .035 7 .105 14 .15 15 .27 6 .35 .2
uniaxialMaterial DowelType 4 1.1 4.1 .76 .8 .9 1.15 .04 .036 .25 .18 .15 -exponential 260 .11 13 .15 77 225 .095 -10 -.13 66
uniaxialMaterial DowelType 5 1.4 4.8 .77 1.4 .85 1.1 .04 .031 -.2 .2 -.12 -bezier .025 6 .091 15 .16 17 73 .39 -.023 -5.5 -.086 -13.7 -.143 -16 67 -.37
uniaxialMaterial DowelType 6 1.15 4.5 .76 .67 .84 1.15 .05 .035 .25 .18 .15 -piecewise .035 7 .105 14 -.03 -6 -.095 -13 .15 15 -.145 -14 .27 6 -.28 -6 .37 .3 -.36 -.3
uniaxialMaterial Elastic 7 250000
foreach tag {1 2 3 4 5 6 7} {
    element truss $tag 1 2 1.0 $tag
}
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
foreach tag {1 2 3 4 5 6} {
    recorder Element -precision 16 -file force_$tag.out -ele $tag force
    recorder Element -precision 16 -file stress_$tag.out -ele $tag material stress
    recorder Element -precision 16 -file tangent_$tag.out -ele $tag material tangent
}

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 100000.0 0.0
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
    .0917 43  .0043 41  -.0942 47  -.0197 33  .1628 72  .0469 46
    -.1724 80  -.0803 40  .1246 62  .3658 70  .2513 45
} {
    set increment [expr {($target - $current) / $count}]
    integrator DisplacementControl 2 1 $increment
    if {[analyze $count] != 0} {
        error "DowelType failed to reach target displacement $target"
    }
    set current $target
}
