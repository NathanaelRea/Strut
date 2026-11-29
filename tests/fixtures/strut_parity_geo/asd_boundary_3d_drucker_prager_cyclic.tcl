# 3D gravity and cyclic input through bottom, edge, and free-field elements.
wipe
model BasicBuilder -ndm 3 -ndf 3
node 1 -1 0 -1
node 2 -1 0 0
node 3 -1 0 1
node 4 -1 1 -1
node 5 -1 1 0
node 6 -1 1 1
node 7 0 0 -1
node 8 0 0 0
node 9 0 0 1
node 10 0 1 -1
node 11 0 1 0
node 12 0 1 1
node 13 1 0 -1
node 14 1 0 0
node 15 1 0 1
node 16 1 1 -1
node 17 1 1 0
node 18 1 1 1
foreach n {1 4 7 10 13 16} { fix $n 1 1 1 }
fix 9 0 1 0
nDMaterial DruckerPrager 1 30000.0 12000.0 5.0 0.35 0.20 10.0 2.0 5.0 0.0 500.0 0.5 1.8 101.0
element stdBrick 1 8 14 17 11 9 15 18 12 1
timeSeries Path 2 -dt 0.12 -values {0 0.02 0.06 0.08 0 -0.08 -0.06 0 0.08 0 -0.08 0}
timeSeries Path 3 -dt 0.12 -values {0 0.004 0.008 0.01 0 -0.01 -0.008 0 0.01 0 -0.01 0}
element ASDAbsorbingBoundary3D 2 7 13 16 10 8 14 17 11 12000.0 0.3235294117647059 1.8 B -fx 2 -fz 3
element ASDAbsorbingBoundary3D 3 2 8 11 5 3 9 12 6 12000.0 0.3235294117647059 1.8 L
element ASDAbsorbingBoundary3D 4 1 7 10 4 2 8 11 5 12000.0 0.3235294117647059 1.8 BL -fx 2 -fz 3
timeSeries Linear 1
pattern Plain 1 1 {
    foreach n {9 12 15 18} { load $n 0.0 0.0 -2.5 }
}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 60
algorithm Newton
integrator LoadControl 1.0
analysis Static
analyze 1
loadConst -time 0.0
setParameter -value 1 -ele 2 3 4 stage
wipeAnalysis
recorder Node -file disp.out -time -node 8 9 3 -dof 1 2 3 disp
recorder Node -file vel.out -time -node 9 -dof 1 3 vel
recorder Element -file state.out -time -ele 1 material 1 state
recorder Element -file stress.out -time -ele 1 material 4 stress
recorder Element -file bottom.out -time -ele 2 force
recorder Element -file side.out -time -ele 3 force
recorder Element -file edge.out -time -ele 4 force
recorder Element -file parameters.out -time -ele 2 stage
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 60
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 40 0.03
wipe
