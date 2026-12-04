wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.6 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial ASDConcrete1D 1 32000 -fc 32
uniaxialMaterial ASDConcrete1D 2 31000 -Te {0 .00008 .00014 .00028 .00065 .0013} -Ts {0 2.48 3.3 2.35 .8 1.2} -Td {0 0 .05 .25 .65 .91} -Ce {0 .00035 .00083 .0019 .004 .009} -Cs {0 10.85 19.5 31 18 20} -Cd {0 0 .015 .08 .30 .78} -tangent
uniaxialMaterial ASDConcrete1D 3 30000 -fc 30 -ft 2.7 -implex -implexAlpha .85
uniaxialMaterial ASDConcrete1D 4 32000 -fc 32 -ft 2.8 -eta .015 -autoRegularization 1.85
uniaxialMaterial Elastic 5 250000
foreach tag {1 2 3 4 5} {
    element truss $tag 1 2 1.0 $tag
}
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
foreach tag {1 2 3 4} {
    recorder Element -precision 16 -file force_$tag.out -ele $tag force
    recorder Element -precision 16 -file stress_$tag.out -ele $tag material stress
    recorder Element -precision 16 -file tangent_$tag.out -ele $tag material tangent
    recorder Element -precision 16 -file damage_$tag.out -ele $tag material damage
    recorder Element -precision 16 -file eqstrain_$tag.out -ele $tag material equivalentTotalStrain
    recorder Element -precision 16 -file time_$tag.out -ele $tag material time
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
    .00049 23 .00012 15 .00092 31 .00031 21 -.00181 31 -.00067 20
    -.00261 29 -.00156 17 .00076 33 .00148 25 -.00312 46 -.00513 34
    -.00871 41 -.00217 42 .00177 42 -.00637 48 .00049 50
} {
    set increment [expr {($target - $current) * 1.6 / $count}]
    integrator DisplacementControl 2 1 $increment
    if {[analyze $count] != 0} {
        error "ASDConcrete1D failed to reach target displacement $target"
    }
    set current $target
}
