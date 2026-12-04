wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial FRPConfinedConcrete02 1 -30 30000 -.002 3 2000 1
uniaxialMaterial FRPConfinedConcrete02 2 -32 31000 -.0022 -Ultimate -44 -.01215 3.2 1800 1
uniaxialMaterial FRPConfinedConcrete02 3 -4.5 4400 -.002 -JacketC .02 23000 .015 6 .5 400 0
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
integrator DisplacementControl 2 1 0.0001
analysis Static

set current 0.0
foreach {target count} {
    .00016 16  .00005 11  -.0013 27  -.00055 15  -.00118 14  -.00011 22
    .0003 16  -.0027 30  -.0025 8  -.0029 9  -.0017 20  -.0033 20
    -.005 22  -.0025 25  -.006 35  -.004 20  -.013 45  -.009 20
    -.021 48  -.018 30  -.029 44  -.01 38
} {
    set increment [expr {($target - $current) / $count}]
    integrator DisplacementControl 2 1 $increment
    if {[analyze $count] != 0} {
        error "FRPConfinedConcrete02 failed to reach target displacement $target"
    }
    set current $target
}
