# Twelve-cell PM4Sand column with a drained surface and compliant base.
wipe
model BasicBuilder -ndm 2 -ndf 3
for {set level 0} {$level <= 12} {incr level} {
    set left [expr {2*$level+1}]
    set right [expr {$left+1}]
    set y [expr {0.75*$level}]
    node $left 0 $y
    node $right 1 $y
    if {$level == 0} {
        fix $left 0 1 0
        fix $right 0 1 0
        equalDOF $left $right 1 3
    } elseif {$level == 12} {
        fix $left 0 0 1
        fix $right 0 0 1
        equalDOF $left $right 1 2
    } else {
        equalDOF $left $right 1 2 3
    }
}

nDMaterial PM4Sand 1 0.55 500.0 0.5 1.8
for {set e 1} {$e <= 12} {incr e} {
    set ll [expr {2*$e-1}]
    element quadUP $e $ll [expr {$ll+1}] [expr {$ll+3}] [expr {$ll+2}] 1.0 1 2.0e5 1.0 1.0e-3 1.0e-3 0.0 -9.81
}

# Lysmer horizontal dashpot with C = rho * Vs * width * thickness.
node 101 0 0
fix 101 1 1 1
uniaxialMaterial Viscous 2 360.0 1.0
element zeroLength 101 101 1 -mat 2 -dir 1

recorder Node -precision 16 -file disp.out -time -node 1 7 13 19 25 -dof 1 2 disp
recorder Node -precision 16 -file pore.out -time -node 1 7 13 19 -dof 3 vel
recorder Element -precision 16 -file stress.out -time -ele 1 4 7 10 12 material 1 stress
recorder Element -precision 16 -file dashpot.out -time -ele 101 force

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 80
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
updateMaterialStage -material 1 -stage 0
if {[analyze 10 25.0] != 0} {error "elastic gravity failed"}
updateMaterialStage -material 1 -stage 1
setParameter -value 0 -eleRange 1 12 FirstCall 1
if {[analyze 8 0.05] != 0} {error "plastic gravity failed"}

setTime 0.0
timeSeries Path 1 -dt 0.02 -values {0.0 0.15 0.3 0.15 0 -0.15 -0.3 -0.15 0}
pattern UniformExcitation 1 1 -accel 1
if {[analyze 16 0.01] != 0} {error "base shaking failed"}
wipe
