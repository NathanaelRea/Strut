# Moment frame with more 3D beam-columns than two assembly batches of 2048,
# so the frame sweep pipelines its scatter. Columns and beams meet at every
# joint, so each joint sums several elements and depends on their order.
# Every seventh story has fiber columns, so every batch holds elements with
# material state.
wipe
model BasicBuilder -ndm 3 -ndf 6
set bays 5
set stories 45
set bay 2.0
set story 1.0
set side [expr {$bays + 1}]
set per_level [expr {$side * $side}]
for {set level 0} {$level <= $stories} {incr level} {
    for {set j 0} {$j < $side} {incr j} {
        for {set i 0} {$i < $side} {incr i} {
            node [expr {$level * $per_level + $j * $side + $i + 1}] [expr {$bay * $i}] [expr {$bay * $j}] [expr {$story * $level}]
        }
    }
}
for {set n 1} {$n <= $per_level} {incr n} {
    fix $n 1 1 1 1 1 1
}
uniaxialMaterial Steel02 1 120.0e6 200.0e9 0.01 18.5 0.925 0.15
section Fiber 1 -GJ 1.0e7 {
    patch rect 1 4 4 -0.15 -0.15 0.15 0.15
}
geomTransf PDelta 1 1.0 0.0 0.0
geomTransf Linear 2 0.0 0.0 1.0
set E 200.0e9
set G 77.0e9
set tag 0
for {set s 1} {$s <= $stories} {incr s} {
    set below [expr {($s - 1) * $per_level}]
    set above [expr {$s * $per_level}]
    for {set n 1} {$n <= $per_level} {incr n} {
        incr tag
        if {$s % 7 == 1} {
            if {$s % 14 == 1} {
                element forceBeamColumn $tag [expr {$below + $n}] [expr {$above + $n}] 3 1 1
            } else {
                element dispBeamColumn $tag [expr {$below + $n}] [expr {$above + $n}] 3 1 1
            }
        } else {
            element elasticBeamColumn $tag [expr {$below + $n}] [expr {$above + $n}] 0.09 $E $G 1.1e-3 6.75e-4 6.75e-4 1
        }
    }
    for {set j 0} {$j < $side} {incr j} {
        for {set i 0} {$i < $bays} {incr i} {
            incr tag
            set a [expr {$above + $j * $side + $i + 1}]
            element elasticBeamColumn $tag $a [expr {$a + 1}] 0.08 $E $G 1.0e-3 2.0e-3 8.0e-4 2
            incr tag
            set b [expr {$above + $i * $side + $j + 1}]
            element elasticBeamColumn $tag $b [expr {$b + $side}] 0.08 $E $G 1.0e-3 2.0e-3 8.0e-4 2
        }
    }
}
set roof [expr {$stories * $per_level + 1}]
for {set n $roof} {$n < $roof + $per_level} {incr n} {
    mass $n 4000.0 4000.0 4000.0 0.0 0.0 0.0
}
recorder Node -file disp.out -time -node $roof [expr {$roof + $per_level - 1}] [expr {20 * $per_level + 8}] -dof 1 2 3 disp
recorder Node -file reaction.out -time -node 1 8 $per_level -dof 1 2 3 5 reaction
recorder Element -file base_forces.out -time -ele 1 8 $per_level globalForce
constraints Plain
numberer RCM
system UmfPack
test NormDispIncr 1.0e-9 50
algorithm Newton
timeSeries Linear 1
pattern Plain 1 1 {
    for {set n $roof} {$n < $roof + $per_level} {incr n} {
        load $n 0.0 0.0 -2.0e5 0.0 0.0 0.0
    }
}
integrator LoadControl 0.5
analysis Static
analyze 2
loadConst -time 0.0
timeSeries Linear 2
pattern Plain 2 2 {
    for {set n $roof} {$n < $roof + $per_level} {incr n} {
        load $n 1.0 0.4 0.0 0.0 0.0 0.0
    }
}
integrator DisplacementControl $roof 1 0.02
analyze 4
# Force-only sweeps between tangent updates.
algorithm ModifiedNewton
integrator DisplacementControl $roof 1 -0.02
analyze 3
# Eigen assembles the frames from their cached tangents.
set eigen_file [open eigen.out w]
puts $eigen_file [eigen 3]
close $eigen_file
loadConst -time 0.0
wipeAnalysis
timeSeries Sine 3 0.0 10.0 0.5 -factor 0.5
pattern UniformExcitation 3 1 -accel 3
rayleigh 0.0 0.0 0.0 0.002
constraints Plain
numberer RCM
system UmfPack
test NormDispIncr 1.0e-9 50
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 5 0.01
