wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial SteelDRC 1 200000 450 .12 620 .015
uniaxialMaterial SteelDRC 2 200000 450 .12 620 .015 -Psh 2.5 -bausch 0 -omegaFactor .94 -stiffOutput 1 -Dfu 1.2
uniaxialMaterial SteelDRC 3 200000 450 .12 620 .015 -shPoint .055 578 -bausch 2 -fractStrain .18
uniaxialMaterial SteelDRC 4 200000 450 .12 620 .015 -stiffOutput 2 -ViscousDamper 12 .8
uniaxialMaterial Elastic 5 2000000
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
    .012 12  .005 7  .024 19  .08 28   .073 7  .040 16
    .060 10  .02 20  -.06 40  -.04 10  .093 50  .2 40
    .15 25   -.04 50  .033 35
} {
    set increment [expr {($target - $current) / $count}]
    integrator DisplacementControl 2 1 $increment
    if {[analyze $count] != 0} {
        error "SteelDRC failed to reach target displacement $target"
    }
    set current $target
}
