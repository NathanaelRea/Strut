wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

hystereticBackbone Bilinear 11 .01 10 .05 16
hystereticBackbone Trilinear 12 .012 9 .035 15 .065 11
unloadingRule Constant 21 .98 .98
stiffnessDegradation Constant 31 1.04 1.03
strengthDegradation Constant 41 .97 .98
uniaxialMaterial OOHysteretic 1 11 21 31 41 .3 .6
uniaxialMaterial OOHysteretic 2 11 21 31 41 12 21 31 41 .4 .65
unloadingRule Takeda 22 .95 .42
unloadingRule Energy 23 24 2
unloadingRule Ductility 24 .97 .35
stiffnessDegradation Ductility 32 .04 1.4
stiffnessDegradation Pincheira 33 1.15 .035 .025 .9
stiffnessDegradation Energy 34 27 2
strengthDegradation Ductility 42 .075 1.15
strengthDegradation Energy 43 32 2
strengthDegradation ACI 44 1.2 1.2 .40 4.5
strengthDegradation Petrangeli 45 1.0 .55 5.5
uniaxialMaterial OOHysteretic 3 11 22 32 42 .35 .52
uniaxialMaterial OOHysteretic 4 12 23 33 43 11 24 34 42 .41 .46
uniaxialMaterial OOHysteretic 5 11 22 32 44 12 24 32 45 .24 .63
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
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator DisplacementControl 2 1 0.001
analysis Static

set current 0.0
foreach {target count} {
    .0401 41  .0202 22  .0361 17  -.0472 85 -.0301 18 -.0411 12
    .0563 98 .0257 32 -.0752 103 -.0296 47 .0843 115 .0227 62
    -.0448 67 .0338 79
} {
    set increment [expr {($target - $current) / $count}]
    integrator DisplacementControl 2 1 $increment
    if {[analyze $count] != 0} {
        error "OOHysteretic failed to reach target displacement $target"
    }
    set current $target
}
