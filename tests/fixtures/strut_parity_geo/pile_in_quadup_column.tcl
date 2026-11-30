# Three-segment beam pile with nonlinear lateral and axial soil springs.
wipe
model BasicBuilder -ndm 2 -ndf 3
for {set row 0} {$row <= 3} {incr row} {
    set left [expr {2*$row+1}]
    set right [expr {$left+1}]
    node $left 0 $row
    node $right 1 $row
    if {$row == 0} {
        fix $left 1 1 0
        fix $right 1 1 0
    } else {
        equalDOF $left $right 1 2
        if {$row == 3} {
            fix $left 0 0 1
            fix $right 0 0 1
        }
    }
}
nDMaterial PressureDependMultiYield02 1 2 1.8 6.0e4 1.60e5 31.0 0.1 101.0 0.5 26.0 0.087 0.0 0.06 0.27 20 5.0 3.0 1.0 0.0 0.85 0.9 0.02 0.7 101.0
for {set e 1} {$e <= 3} {incr e} {
    set n [expr {2*$e-1}]
    element quadUP $e $n [expr {$n+1}] [expr {$n+3}] [expr {$n+2}] 1.0 1 2.0e5 1.0 0.1 0.1 0 -9.81
}

geomTransf Linear 1
uniaxialMaterial PySimple1 2 2 100.0 0.02 0.1
uniaxialMaterial TzSimple1 3 2 90.0 0.02
uniaxialMaterial QzSimple1 4 2 180.0 0.025
for {set row 0} {$row <= 3} {incr row} {
    set pile [expr {11+$row}]
    set soil [expr {2*$row+1}]
    node $pile 0 $row
    if {$row > 0} {
        element elasticBeamColumn [expr {10+$row}] [expr {$pile-1}] $pile 0.15 2.5e7 0.0018 1 -mass 0.35
        element zeroLength [expr {20+$row}] $soil $pile -mat 2 3 -dir 1 2
    } else {
        element zeroLength 20 $soil $pile -mat 2 4 -dir 1 2
    }
}

recorder Node -precision 16 -file pile.out -time -node 11 14 -dof 1 2 3 disp
recorder Node -precision 16 -file pore.out -time -node 1 3 5 -dof 3 vel
recorder Element -precision 16 -file spring.out -time -ele 20 21 22 23 force
recorder Element -precision 16 -file soil.out -time -ele 1 2 3 material 1 stress

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 80
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
updateMaterialStage -material 1 -stage 0
if {[analyze 8 0.5] != 0} {error "consolidation failed"}
updateMaterialStage -material 1 -stage 1
timeSeries Path 1 -dt 0.06 -startTime 4.0 -values {0 1 -1 0.75 -0.9 0.4 0}
pattern Plain 1 1 {
    load 14 35.0 -20.0 0.0
}
if {[analyze 36 0.01] != 0} {error "pile loading failed"}
wipe
