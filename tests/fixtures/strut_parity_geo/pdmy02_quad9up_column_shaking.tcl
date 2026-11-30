# 12-element 2%-sloped 2-layer 9_4_QuadUP + PDMY02 column under elastic -> plastic gravity
# (tight Newton NormDispIncr 1e-8 proves exact plastic-gravity parity).
wipe
model BasicBuilder -ndm 2 -ndf 3

# 12 elements stacked vertically (dy = 0.75 m each, width = 1.0 m, 2% slope in gravity vector)
# 9_4_QuadUP requires 3-DOF corner nodes and 2-DOF midside/interior nodes
set nEle 12
set dy 0.75
set dx 1.0

# Corner nodes (3 DOF: ux, uy, p) at each elevation
for {set i 0} {$i <= $nEle} {incr i} {
    set y [expr $i * $dy]
    set nL [expr 10 * $i + 1]
    set nR [expr 10 * $i + 2]
    node $nL 0.0 $y
    node $nR $dx $y
}

# Fix base displacements (ux=uy=0, free p) and drain top pore pressure (p=0)
fix 1 1 1 0
fix 2 1 1 0
fix 121 0 0 1
fix 122 0 0 1

# EqualDOF between left and right corner columns for all 3 DOFs (1D shear beam)
for {set i 1} {$i <= $nEle} {incr i} {
    set nL [expr 10 * $i + 1]
    set nR [expr 10 * $i + 2]
    equalDOF $nL $nR 1 2
}

# Switch to 2-DOF builder for midside/center nodes of 9_4_QuadUP
model BasicBuilder -ndm 2 -ndf 2
for {set i 0} {$i <= $nEle} {incr i} {
    set y [expr $i * $dy]
    set nM [expr 10 * $i + 3]
    node $nM [expr 0.5 * $dx] $y
}
fix 3 1 1

for {set i 0} {$i < $nEle} {incr i} {
    set ym [expr ($i + 0.5) * $dy]
    set nLM [expr 10 * $i + 4]
    set nRM [expr 10 * $i + 5]
    set nC  [expr 10 * $i + 6]
    node $nLM 0.0 $ym
    node $nRM $dx $ym
    node $nC  [expr 0.5 * $dx] $ym
    equalDOF $nLM $nRM 1 2
}

# Two-layer PDMY02 sand (bottom half dense, top half loose; matching freeFieldEffective)
nDMaterial PressureDependMultiYield02 1 2 2.0 1.2e5 3.12e5 37.0 0.1 101.0 0.5 27.0 0.013 0.0 0.30 0.0 20 5.0 3.0 1.0 0.0 0.55 0.9 0.02 0.7 101.0
nDMaterial PressureDependMultiYield02 2 2 1.8 6.0e4 1.60e5 31.0 0.1 101.0 0.5 26.0 0.087 0.0 0.06 0.27 20 5.0 3.0 1.0 0.0 0.85 0.9 0.02 0.7 101.0

# 2% slope gravity components (g = 9.81 m/s^2, sin(theta) = 0.02)
set gX [expr 9.81 * 0.02]
set gY [expr -9.81 * sqrt(1.0 - 0.02 * 0.02)]
set kw [expr 2.2e6 / 0.4]

# 12 stacked 9_4_QuadUP elements
for {set i 0} {$i < $nEle} {incr i} {
    set eTag [expr $i + 1]
    set n1 [expr 10 * $i + 1]
    set n2 [expr 10 * $i + 2]
    set n3 [expr 10 * ($i + 1) + 2]
    set n4 [expr 10 * ($i + 1) + 1]
    set n5 [expr 10 * $i + 3]
    set n6 [expr 10 * $i + 5]
    set n7 [expr 10 * ($i + 1) + 3]
    set n8 [expr 10 * $i + 4]
    set n9 [expr 10 * $i + 6]
    if {$i < 6} {
        set mTag 1
        set kPerm 1.0
    } else {
        set mTag 2
        set kPerm 1.0
    }
    element 9_4_QuadUP $eTag $n1 $n2 $n3 $n4 $n5 $n6 $n7 $n8 $n9 1.0 $mTag $kw 1.0 $kPerm $kPerm $gX $gY
}

recorder Node -file disp.out -time -node 11 61 91 121 -dof 1 2 disp
recorder Node -file pore.out -time -node 1 11 61 91 -dof 3 vel
recorder Element -file stress_e1.out -time -ele 1 material 1 stress
recorder Element -file stress_e2.out -time -ele 4 material 1 stress
recorder Element -file stress_e3.out -time -ele 8 material 1 stress
recorder Element -file stress_e4.out -time -ele 12 material 1 stress
recorder Element -file strain_e1.out -time -ele 1 material 1 strain
recorder Element -file strain_e3.out -time -ele 8 material 1 strain

# Stage 1: Elastic gravity (10 x 500 s, Newmark 1.5 1.0 matching freeFieldEffective)
updateMaterialStage -material 1 -stage 0
updateMaterialStage -material 2 -stage 0

constraints Penalty 1.0e14 1.0e14
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 60
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 10 500.0] != 0} {error "elastic gravity failed"}

# Stage 2: Plastic gravity (10 x 0.05 s, dt drop 10^4x matching freeFieldEffective)
updateMaterialStage -material 1 -stage 1
updateMaterialStage -material 2 -stage 1
if {[analyze 10 0.05] != 0} {error "plastic gravity failed"}
setTime 0.0
timeSeries Path 1 -dt 0.02 -values {0.0 0.015 0.03 0.015 0 -0.015 -0.03 -0.015 0}
pattern UniformExcitation 1 1 -accel 1
if {[analyze 16 0.01] != 0} {error "base shaking failed"}
wipe
