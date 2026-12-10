# Shell wall with more shells than two assembly batches of 512, so the shell
# sweep pipelines its scatter. Layered ConcreteS shells alternate with elastic
# ones, so every batch holds shells with material state.
wipe
model BasicBuilder -ndm 3 -ndf 6
set nx 33
set nz 32
set width 6.6
set height 6.4
for {set j 0} {$j <= $nz} {incr j} {
    for {set i 0} {$i <= $nx} {incr i} {
        node [expr {$j * ($nx + 1) + $i + 1}] [expr {$width * $i / $nx}] 0.0 [expr {$height * $j / $nz}]
    }
}
for {set i 0} {$i <= $nx} {incr i} {
    fix [expr {$i + 1}] 1 1 1 1 1 1
}
for {set j 1} {$j <= $nz} {incr j} {
    for {set i 0} {$i <= $nx} {incr i} {
        fix [expr {$j * ($nx + 1) + $i + 1}] 0 1 0 1 0 1
    }
}
nDMaterial ConcreteS 1 32.0e9 0.20 35.0e6 2.8e6 3.2e9
nDMaterial PlateFromPlaneStress 2 1 13.3e9
uniaxialMaterial Steel02 3 420.0e6 200.0e9 0.01 18.5 0.925 0.15
nDMaterial PlateRebar 4 3 0.0
nDMaterial PlateRebar 5 3 90.0
section LayeredShell 1 4 2 0.078 4 0.002 5 0.002 2 0.078
section ElasticMembranePlateSection 2 30.0e9 0.2 0.16 0.0
for {set j 0} {$j < $nz} {incr j} {
    for {set i 0} {$i < $nx} {incr i} {
        set n1 [expr {$j * ($nx + 1) + $i + 1}]
        set tag [expr {$j * $nx + $i + 1}]
        element ShellMITC4 $tag $n1 [expr {$n1 + 1}] [expr {$n1 + $nx + 2}] [expr {$n1 + $nx + 1}] [expr {1 + $tag % 2}]
    }
}
set top [expr {$nz * ($nx + 1) + 1}]
set topRight [expr {$top + $nx}]
recorder Node -file disp.out -time -nodeRange $top $topRight -dof 1 3 disp
recorder Node -file reaction.out -time -nodeRange 1 [expr {$nx + 1}] -dof 1 3 reaction
recorder Element -file forces.out -time -eleRange 1 66 forces
constraints Plain
numberer RCM
system UmfPack
test NormDispIncr 1.0e-8 50
algorithm Newton
timeSeries Linear 1
pattern Plain 1 1 {
    for {set i 0} {$i <= $nx} {incr i} {
        load [expr {$top + $i}] 0.0 0.0 -1.0e5 0.0 0.0 0.0
    }
}
integrator LoadControl 1.0
analysis Static
analyze 1
loadConst -time 0.0
timeSeries Linear 2
pattern Plain 2 2 {
    for {set i 0} {$i <= $nx} {incr i} {
        load [expr {$top + $i}] 1.0 0.0 0.0 0.0 0.0 0.0
    }
}
integrator DisplacementControl $topRight 1 0.0006
analyze 3
# Force-only sweeps between tangent updates.
algorithm ModifiedNewton
integrator DisplacementControl $topRight 1 -0.0006
analyze 2
