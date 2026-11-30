# Three drained SSPbrickUP cells with staged confinement and cyclic shear.
wipe
model BasicBuilder -ndm 3 -ndf 4
for {set level 0} {$level <= 3} {incr level} {
    set tag [expr {4*$level+1}]
    set z [expr {0.5*$level}]
    node $tag 0 0 $z
    node [expr {$tag+1}] 1 0 $z
    node [expr {$tag+2}] 1 1 $z
    node [expr {$tag+3}] 0 1 $z
    for {set offset 0} {$offset < 4} {incr offset} {
        set n [expr {$tag+$offset}]
        if {$level == 0} {
            fix $n 1 1 1 1
        } else {
            fix $n 0 1 0 1
            if {$offset > 0} {
                equalDOF $tag $n 1 3
            }
        }
    }
}

nDMaterial PressureDependMultiYield02 1 3 1.8 90000.0 220000.0 32.0 0.1 101.0 0.5 26.0 0.067 0.23 0.06 0.27 20 5.0 3.0 1.0 0.0 0.77 0.9 0.02 0.7 101.0
for {set e 1} {$e <= 3} {incr e} {
    set n [expr {4*$e-3}]
    element SSPbrickUP $e $n [expr {$n+1}] [expr {$n+2}] [expr {$n+3}] [expr {$n+4}] [expr {$n+5}] [expr {$n+6}] [expr {$n+7}] 1 2.2e6 1.0 1.0 1.0 1.0 0.6 1.0e-5 0.0 0.0 0.0
}
recorder Node -precision 16 -file disp.out -time -node 5 9 13 -dof 1 3 disp
recorder Element -precision 16 -file stress.out -time -ele 1 2 3 stress
recorder Element -precision 16 -file strain.out -time -ele 1 2 3 strain

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 120
algorithm Newton

# Stage 1: Elastic vertical confinement (sigma_zz = -100 kPa)
updateMaterialStage -material 1 -stage 0
timeSeries Linear 1
pattern Plain 1 1 {
    load 13 0.0 0.0 -25.0 0.0
    load 14 0.0 0.0 -25.0 0.0
    load 15 0.0 0.0 -25.0 0.0
    load 16 0.0 0.0 -25.0 0.0
}
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "analysis failed"}
loadConst -time 0.0

# Stage 2: Switch to plastic stage and immediately apply cyclic simple shear
updateMaterialStage -material 1 -stage 1
timeSeries Linear 2
pattern Plain 2 2 {
    load 13 1.0 0.0 0.0 0.0
}
integrator DisplacementControl 13 1 0.00025
if {[analyze 6] != 0} {error "analysis failed"}
integrator DisplacementControl 13 1 -0.00025
if {[analyze 12] != 0} {error "analysis failed"}
integrator DisplacementControl 13 1 0.00025
if {[analyze 12] != 0} {error "analysis failed"}
# Stage 3: Retain confinement and apply a reversing horizontal base pulse.
loadConst -time 0.0
wipeAnalysis
timeSeries Path 3 -dt 0.02 -values {0.0 0.05 0.1 0.05 0.0 -0.05 -0.1 -0.05 0.0}
pattern UniformExcitation 3 1 -accel 3
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 120
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 16 0.01] != 0} {error "base shaking failed"}
wipe
