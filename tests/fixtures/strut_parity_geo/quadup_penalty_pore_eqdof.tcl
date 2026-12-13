# Elastic quadUP column with Penalty constraints and an equalDOF tie on pore-pressure DOF 3.
wipe
model BasicBuilder -ndm 2 -ndf 3

for {set i 0} {$i <= 4} {incr i} {
    set y [expr $i * 1.0]
    node [expr 2*$i + 1] 0.0 $y
    node [expr 2*$i + 2] 1.0 $y
}

fix 1 1 1 0
fix 2 1 1 0
fix 9 0 0 1
fix 10 0 0 1

for {set i 1} {$i <= 4} {incr i} {
    equalDOF [expr 2*$i + 1] [expr 2*$i + 2] 1 2 3
}

nDMaterial PressureDependMultiYield02 1 2 1.8 90000.0 220000.0 32.0 0.1 101.0 0.5 26.0 0.067 0.23 0.06 0.27 20 5.0 3.0 1.0 0.0 0.77 0.9 0.02 0.7 101.0
set kw [expr 2.2e6 / 0.4]

for {set i 0} {$i < 4} {incr i} {
    set n1 [expr 2*$i + 1]
    set n2 [expr 2*$i + 2]
    set n3 [expr 2*($i + 1) + 2]
    set n4 [expr 2*($i + 1) + 1]
    element quadUP [expr $i + 1] $n1 $n2 $n3 $n4 1.0 1 $kw 1.0 1.0e-4 1.0e-4 0.0 -9.81
}

recorder Node -file disp.out -time -node 3 5 7 9 -dof 1 2 disp
recorder Node -file pore.out -time -node 1 3 5 7 -dof 3 vel

updateMaterialStage -material 1 -stage 0
if {![info exists penaltyFactor]} {
    set penaltyFactor 1.0e14
}
constraints Penalty $penaltyFactor $penaltyFactor
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-8 30
algorithm Newton
integrator Newmark 1.5 1.0
analysis Transient
set status [analyze 5 500.0]
if {$penaltyFactor == 1.0e14} {
    # The original step fails in the pinned release. Check rollback before
    # retrying with the same penalty, material and convergence settings.
    if {$status != -3 || [getTime] != 0.0} {error "expected first-step rollback"}
    if {[nodeDisp 9 2] != 0.0 || [nodeVel 1 3] != 0.0} {error "trial response survived rollback"}
    if {[analyze 5 0.01] != 0} {error "small-step retry failed"}
} elseif {$status != 0} {
    error "gravity analysis failed"
}
wipe
