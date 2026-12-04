wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial SLModel 1 45 200000 355 6500 45 110 7 475 .052 -5300 -450 210 .025 .032 .35 1.12
uniaxialMaterial SLModel 2 38 195000 400 4000 26 105 5 495 .042 -6800 -540 180 .018 .025 .20 1
uniaxialMaterial SLModel 3 40 205000 355 6400 44 110 7 470 .053 5200 450 200 .025 .032 .35 1.12
uniaxialMaterial Elastic 4 2000000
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
    load 2 1000000.0 0.0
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
    .0153 31 -.0137 57 -.0677 52 -.0205 45 .0467 61
    -.1042 90 -.0524 48 .0765 77 -.1197 103 -.0432 71
    -.2628 106 -.5488 120 -.2531 110 .0358 87
} {
    set increment [expr {($target - $current) / $count}]
    integrator DisplacementControl 2 1 $increment
    if {[analyze $count] != 0} {
        error "SLModel failed to reach target displacement $target"
    }
    set current $target
}
