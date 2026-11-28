# 3D asymmetric 3-story moment frame modal eigen (18 modes) + modalDamping transient parity test
wipe
model basic -ndm 3 -ndf 6

# Unequal bay dimensions (Lx=200, Lz=150) and unequal story heights (120, 110, 100)
# to ensure all 18 3D translational, torsional, vertical, and coupled modes are distinct
set ys {0.0 120.0 230.0 330.0}
set corners {{0.0 0.0} {200.0 0.0} {200.0 150.0} {0.0 150.0}}

for {set s 0} {$s <= 3} {incr s} {
    set y [lindex $ys $s]
    for {set c 1} {$c <= 4} {incr c} {
        set xz [lindex $corners [expr {$c - 1}]]
        set nid [expr {10*$s + $c}]
        node $nid [lindex $xz 0] $y [lindex $xz 1]
    }
}

# Fixed base
for {set c 1} {$c <= 4} {incr c} {
    fix $c 1 1 1 1 1 1
}

# Asymmetric lumped translational and rotational masses on all 12 floor nodes
# (eccentric mass distribution couples translation and torsion across all 3 stories)
set storyMassScale {1.0 0.85 0.70}
set cornerMass {1.0 1.25 1.15 0.90}
for {set s 1} {$s <= 3} {incr s} {
    set sm [lindex $storyMassScale [expr {$s - 1}]]
    for {set c 1} {$c <= 4} {incr c} {
        set cm [lindex $cornerMass [expr {$c - 1}]]
        set m  [expr {0.35 * $sm * $cm}]
        set mv [expr {0.20 * $sm * $cm}]
        set mr [expr {25.0 * $sm * $cm}]
        set nid [expr {10*$s + $c}]
        mass $nid $m $mv $m $mr [expr {1.5*$mr}] $mr
    }
}

# 3D geometric transformations
geomTransf Linear 1 0.0 0.0 1.0
geomTransf Linear 2 0.0 1.0 0.0

set E 29000.0
set G 11200.0
set eleTag 1

# Columns (asymmetric stiffness on corners 1 & 2 vs 3 & 4 for torsion coupling)
for {set s 0} {$s < 3} {incr s} {
    set stScale [expr {1.0 - 0.15*$s}]
    for {set c 1} {$c <= 4} {incr c} {
        set nI [expr {10*$s + $c}]
        set nJ [expr {10*($s+1) + $c}]
        set cf [expr {$c <= 2 ? 1.15 : 0.90}]
        set A  [expr {16.0 * $stScale * $cf}]
        set J  [expr {85.0 * $stScale * $cf}]
        set Iz [expr {480.0 * $stScale * $cf}]
        set Iy [expr {320.0 * $stScale * $cf}]
        element elasticBeamColumn $eleTag $nI $nJ $A $E $G $J $Iy $Iz 1
        incr eleTag
    }
}

# X-direction and Z-direction beams on all 3 stories
for {set s 1} {$s <= 3} {incr s} {
    set stScale [expr {1.0 - 0.10*($s - 1)}]
    set n1 [expr {10*$s + 1}]
    set n2 [expr {10*$s + 2}]
    set n3 [expr {10*$s + 3}]
    set n4 [expr {10*$s + 4}]

    element elasticBeamColumn $eleTag $n1 $n2 [expr {14.0*$stScale}] $E $G [expr {60.0*$stScale}] [expr {240.0*$stScale}] [expr {520.0*$stScale}] 2
    incr eleTag
    element elasticBeamColumn $eleTag $n4 $n3 [expr {12.5*$stScale}] $E $G [expr {55.0*$stScale}] [expr {210.0*$stScale}] [expr {450.0*$stScale}] 2
    incr eleTag
    element elasticBeamColumn $eleTag $n1 $n4 [expr {13.0*$stScale}] $E $G [expr {50.0*$stScale}] [expr {190.0*$stScale}] [expr {390.0*$stScale}] 2
    incr eleTag
    element elasticBeamColumn $eleTag $n2 $n3 [expr {11.5*$stScale}] $E $G [expr {45.0*$stScale}] [expr {175.0*$stScale}] [expr {350.0*$stScale}] 2
    incr eleTag
}

# Compute 18 3D modes (exercising both default generalized solver and -fullGenLapack)
set lambdas_gen [eigen 18]
set lambdas_lapack [eigen -fullGenLapack 18]

# Verify 18 modes (eigenvalues + sign-invariant eigenvectors) via modalDamping 3D dynamic response
modalDamping 0.05 0.045 0.042 0.04 0.038 0.036 0.035 0.034 0.032 0.030 0.028 0.026 0.025 0.024 0.023 0.022 0.021 0.020

recorder Node -precision 16 -file disp.out -node 11 23 31 33 -dof 1 2 3 4 5 6 disp
recorder Node -precision 16 -file react.out -node 1 3 -dof 1 2 3 4 5 6 reaction

timeSeries Trig 1 0.0 0.50 0.25
pattern Plain 1 1 {
    load 31 15.0 -4.0 10.0 0.0 120.0 0.0
    load 33 -5.0  3.0 12.0 0.0 -80.0 0.0
    load 22 10.0  0.0 -8.0 0.0   0.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 20 0
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 30 0.02
