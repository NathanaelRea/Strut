# 3-element SSPbrickUP 3D consolidation column + short horizontal shaking.
wipe
model BasicBuilder -ndm 3 -ndf 4

# 4 z-levels (z = 0, 1, 2, 3), 1m x 1m plan
for {set k 0} {$k <= 3} {incr k} {
    set b [expr 4*$k]
    set z [expr 1.0*$k]
    node [expr $b + 1] 0.0 0.0 $z
    node [expr $b + 2] 1.0 0.0 $z
    node [expr $b + 3] 1.0 1.0 $z
    node [expr $b + 4] 0.0 1.0 $z
}

# Fixed impermeable base, drained top (p = 0)
foreach n {1 2 3 4} {
    fix $n 1 1 1 0
}
foreach n {13 14 15 16} {
    fix $n 0 0 0 1
}

# Periodic horizontal column tying at each elevation above base
foreach k {1 2} {
    set b [expr 4*$k]
    equalDOF [expr $b + 1] [expr $b + 2] 1 2 3 4
    equalDOF [expr $b + 1] [expr $b + 3] 1 2 3 4
    equalDOF [expr $b + 1] [expr $b + 4] 1 2 3 4
}
equalDOF 13 14 1 2 3
equalDOF 13 15 1 2 3
equalDOF 13 16 1 2 3

nDMaterial ElasticIsotropic 1 20000.0 0.25 1.9

for {set e 1} {$e <= 3} {incr e} {
    set b [expr 4*($e-1)]
    element SSPbrickUP $e \
        [expr $b+1] [expr $b+2] [expr $b+3] [expr $b+4] \
        [expr $b+5] [expr $b+6] [expr $b+7] [expr $b+8] \
        1 2.0e5 1.0 1.0e-3 1.0e-3 1.0e-3 0.6 1.0e-6 0.0 0.0 -9.81
}

recorder Node -file disp.out -time -node 5 13 -dof 1 2 3 disp
recorder Node -file pore.out -time -node 1 5 9 -dof 4 vel
recorder Element -file stress_e1.out -time -ele 1 stress

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 20
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient

# Stage 1: Gravity consolidation
analyze 5 1.0

# Stage 2: Lower vertical permeability and apply top surcharge
setParameter -value 1.0e-4 -eleRange 1 3 zPerm
timeSeries Constant 1
pattern Plain 1 1 {
    load 13 0.0 0.0 -7.5 0.0
    load 14 0.0 0.0 -7.5 0.0
    load 15 0.0 0.0 -7.5 0.0
    load 16 0.0 0.0 -7.5 0.0
}
analyze 10 0.25

# Stage 3: Short horizontal X shaking
timeSeries Trig 2 0.0 2.0 0.5 -factor 1.5
pattern UniformExcitation 2 1 -accel 2
analyze 20 0.02
wipe
