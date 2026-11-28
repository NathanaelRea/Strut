# 3-element 9_4_QuadUP consolidation column + short horizontal shaking.
wipe

# Corner (pore-pressure) nodes: ndf = 3
model BasicBuilder -ndm 2 -ndf 3
# 3 elements vertically -> 7 node rows (y = 0, 0.5, ..., 3.0), 3 nodes/row
# Corner rows: row index r = 0, 2, 4, 6 -> node IDs = 3*r + 1 (x=0) and 3*r + 3 (x=1)
foreach r {0 2 4 6} {
    set y [expr 0.5*$r]
    node [expr 3*$r + 1] 0.0 $y
    node [expr 3*$r + 3] 1.0 $y
}

# Fixed impermeable base corners, drained top corners (p = 0)
fix 1 1 1 0
fix 3 1 1 0
fix 19 0 0 1
fix 21 0 0 1

# Periodic corner sides (translational DOFs 1 2)
equalDOF 7 9 1 2
equalDOF 13 15 1 2
equalDOF 19 21 1 2

# Midside and center (displacement-only) nodes: ndf = 2
model BasicBuilder -ndm 2 -ndf 2
foreach r {0 2 4 6} {
    set y [expr 0.5*$r]
    node [expr 3*$r + 2] 0.5 $y
}
foreach r {1 3 5} {
    set y [expr 0.5*$r]
    node [expr 3*$r + 1] 0.0 $y
    node [expr 3*$r + 2] 0.5 $y
    node [expr 3*$r + 3] 1.0 $y
}

# Fixed base midside node
fix 2 1 1

# Periodic midside lateral boundaries
equalDOF 4 6 1 2
equalDOF 10 12 1 2
equalDOF 16 18 1 2

nDMaterial ElasticIsotropic 1 20000.0 0.25 1.9

for {set e 1} {$e <= 3} {incr e} {
    set nI [expr 6*($e-1) + 1]
    set nJ [expr $nI + 2]
    set nK [expr $nI + 8]
    set nL [expr $nI + 6]
    set nM [expr $nI + 1]
    set nN [expr $nI + 5]
    set nP [expr $nI + 7]
    set nQ [expr $nI + 3]
    set nR [expr $nI + 4]
    element 9_4_QuadUP $e $nI $nJ $nK $nL $nM $nN $nP $nQ $nR 1.0 1 2.0e5 1.0 1.0e-3 1.0e-3 0.0 -9.81
}

recorder Node -file disp.out -time -node 7 19 -dof 1 2 disp
recorder Node -file pore.out -time -node 1 7 13 -dof 3 vel
recorder Element -file stress_e1.out -time -ele 1 material 1 stress

constraints Penalty 1.0e14 1.0e14
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 20
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient

# Stage 1: Gravity consolidation
analyze 5 1.0

# Stage 2: Lower permeability and apply surface surcharge consolidation
for {set e 1} {$e <= 3} {incr e} {
    parameter [expr 100 + $e] element $e vPerm
    updateParameter [expr 100 + $e] 1.0e-4
}
timeSeries Constant 1
pattern Plain 1 1 {
    load 19 0.0 -5.0 0.0
    load 20 0.0 -20.0
    load 21 0.0 -5.0 0.0
}
analyze 10 0.25

# Stage 3: Short horizontal shaking
timeSeries Trig 2 0.0 2.0 0.5 -factor 1.5
pattern UniformExcitation 2 1 -accel 2
analyze 20 0.02
wipe
