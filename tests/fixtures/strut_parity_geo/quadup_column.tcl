# 4-element quadUP consolidation column + short horizontal shaking.
wipe
model BasicBuilder -ndm 2 -ndf 3

# 5 rows of nodes (y = 0, 1, 2, 3, 4), width = 1 m
for {set r 0} {$r <= 4} {incr r} {
    set nL [expr 2*$r + 1]
    set nR [expr 2*$r + 2]
    node $nL 0.0 [expr 1.0*$r]
    node $nR 1.0 [expr 1.0*$r]
}

# Fixed impermeable base, drained top (p = 0)
fix 1 1 1 0
fix 2 1 1 0
fix 9 0 0 1
fix 10 0 0 1

# Periodic lateral boundary (1D shear-beam column)
equalDOF 3 4 1 2 3
equalDOF 5 6 1 2 3
equalDOF 7 8 1 2 3
equalDOF 9 10 1 2

nDMaterial ElasticIsotropic 1 20000.0 0.25 1.9

for {set e 1} {$e <= 4} {incr e} {
    set n1 [expr 2*($e-1) + 1]
    set n2 [expr $n1 + 1]
    set n3 [expr $n1 + 3]
    set n4 [expr $n1 + 2]
    element quadUP $e $n1 $n2 $n3 $n4 1.0 1 2.0e5 1.0 1.0e-3 1.0e-3 0.0 -9.81
}

recorder Node -file disp.out -time -node 5 9 -dof 1 2 disp
recorder Node -file pore.out -time -node 1 5 -dof 3 vel
recorder Element -file stress_e1.out -time -ele 1 material 1 stress

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 20
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient

# Stage 1: Gravity consolidation
analyze 5 1.0

# Stage 2: Lower permeability and apply surface surcharge consolidation
for {set e 1} {$e <= 4} {incr e} {
    parameter [expr 100 + $e] element $e vPerm
    updateParameter [expr 100 + $e] 1.0e-4
}
timeSeries Constant 1
pattern Plain 1 1 {
    load 9 0.0 -15.0 0.0
    load 10 0.0 -15.0 0.0
}
analyze 10 0.25

# Stage 3: Short horizontal shaking
timeSeries Trig 2 0.0 2.0 0.5 -factor 1.5
pattern UniformExcitation 2 1 -accel 2
analyze 20 0.02
wipe
