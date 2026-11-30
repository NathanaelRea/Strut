# Two independent J2 material copies in a stdBrick/SSPbrick stack.
wipe
model BasicBuilder -ndm 3 -ndf 3
foreach {z start} {0 1 0.8 5 1.7 9} {
    node $start 0 0 $z
    node [expr {$start+1}] 1 0 $z
    node [expr {$start+2}] 1 0.9 $z
    node [expr {$start+3}] 0 0.9 $z
}
foreach id {1 2 3 4} {fix $id 1 1 1}
foreach {retained constrained} {5 {6 7 8} 9 {10 11 12}} {
    foreach id $constrained {equalDOF $retained $id 1 2 3}
}
mass 5 0.45 0.45 0.45
mass 9 0.65 0.65 0.65

nDMaterial J2Plasticity 1 30000 12000 100 120 5 500
element stdBrick 1 1 2 3 4 5 6 7 8 1
element SSPbrick 2 5 6 7 8 9 10 11 12 1
recorder Node -precision 16 -file disp.out -time -node 5 9 -dof 1 2 3 disp
recorder Element -precision 16 -file stress_brick.out -time -ele 1 material 1 stress
recorder Element -precision 16 -file strain_brick.out -time -ele 1 material 1 strain
recorder Element -precision 16 -file stress_ssp.out -time -ele 2 stress
recorder Element -precision 16 -file strain_ssp.out -time -ele 2 strain

timeSeries Linear 1
pattern Plain 1 1 {load 9 1.0 0.0 0.0}
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator DisplacementControl 9 1 0.001
analysis Static
foreach {increment steps} {0.001 14 -0.001 28 0.001 28 -0.001 14} {
    integrator DisplacementControl 9 1 $increment
    analyze $steps
}
loadConst -time 0.0
wipeAnalysis

timeSeries Path 2 -dt 0.01 -values {0 20 45 25 0 -20 -60 -40 -10 30 50 22 -8 0 0}
pattern UniformExcitation 2 1 -accel 2
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 18 0.01
