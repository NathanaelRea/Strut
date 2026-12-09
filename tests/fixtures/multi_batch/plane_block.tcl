# Plane-strain block: more quads than two quad batches of 256 under more
# SSPquads than two continuum batches of 512, so both sweeps pipeline their
# scatter. The SSPquads use J2 plasticity, so every continuum batch holds
# elements with material state.
wipe
model BasicBuilder -ndm 2 -ndf 2
set nx 40
set quad_rows 15
set ssp_rows 28
set rows [expr {$quad_rows + $ssp_rows}]
for {set j 0} {$j <= $rows} {incr j} {
    for {set i 0} {$i <= $nx} {incr i} {
        node [expr {$j * ($nx + 1) + $i + 1}] [expr {0.1 * $i}] [expr {0.1 * $j}]
    }
}
for {set i 0} {$i <= $nx} {incr i} {
    fix [expr {$i + 1}] 1 1
}
nDMaterial ElasticIsotropic 1 1.5e5 0.25
nDMaterial J2Plasticity 2 3.0e5 6.0e4 90.0 100.0 5.0 2000.0
for {set j 0} {$j < $rows} {incr j} {
    for {set i 0} {$i < $nx} {incr i} {
        set n1 [expr {$j * ($nx + 1) + $i + 1}]
        set nodes "$n1 [expr {$n1 + 1}] [expr {$n1 + $nx + 2}] [expr {$n1 + $nx + 1}]"
        set tag [expr {$j * $nx + $i + 1}]
        if {$j < $quad_rows} {
            eval element quad $tag $nodes 1.0 PlaneStrain 1
        } else {
            eval element SSPquad $tag $nodes 2 PlaneStrain 1.0
        }
    }
}
set top [expr {$rows * ($nx + 1) + 1}]
for {set i 0} {$i <= $nx} {incr i} {
    mass [expr {$top + $i}] 0.5 0.5
}
recorder Node -file disp.out -time -node $top [expr {$top + $nx / 2}] [expr {$top + $nx}] -dof 1 2 disp
recorder Node -file reaction.out -time -nodeRange 1 [expr {$nx + 1}] -dof 1 2 reaction
recorder Element -file quad_stress.out -time -ele 1 [expr {$nx * $quad_rows}] material 1 stress
recorder Element -file ssp_stress.out -time -ele [expr {$nx * $quad_rows + 1}] [expr {$nx * $rows}] stress
timeSeries Linear 1
pattern Plain 1 1 {
    for {set i 0} {$i <= $nx} {incr i} {
        load [expr {$top + $i}] 1.0 0.0
    }
}
constraints Plain
numberer RCM
system ProfileSPD
test NormDispIncr 1.0e-8 30
algorithm Newton
integrator DisplacementControl $top 1 0.002
analysis Static
analyze 4
# Force-only sweeps between tangent updates.
algorithm ModifiedNewton
integrator DisplacementControl $top 1 -0.002
analyze 2
loadConst -time 0.0
wipeAnalysis
timeSeries Sine 2 0.0 10.0 0.25 -factor 0.5
pattern UniformExcitation 2 1 -accel 2
constraints Plain
numberer RCM
system UmfPack
test NormDispIncr 1.0e-8 30
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 5 0.01
