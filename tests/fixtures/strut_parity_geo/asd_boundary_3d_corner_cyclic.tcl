# 3D gravity and cyclic input through faces, edges, and a corner.
wipe
model BasicBuilder -ndm 3 -ndf 3
node 1 -1 -1 -1
node 2 -1 -1 0
node 3 -1 -1 1
node 4 -1 0 -1
node 5 -1 0 0
node 6 -1 0 1
node 7 -1 1 -1
node 8 -1 1 0
node 9 -1 1 1
node 10 0 -1 -1
node 11 0 -1 0
node 12 0 -1 1
node 13 0 0 -1
node 14 0 0 0
node 15 0 0 1
node 16 0 1 -1
node 17 0 1 0
node 18 0 1 1
node 19 1 -1 -1
node 20 1 -1 0
node 21 1 -1 1
node 22 1 0 -1
node 23 1 0 0
node 24 1 0 1
node 25 1 1 -1
node 26 1 1 0
node 27 1 1 1
foreach n {1 4 7 10 13 16 19 22 25} { fix $n 1 1 1 }
nDMaterial DruckerPrager 1 30000.0 12000.0 5.0 0.35 0.20 10.0 2.0 5.0 0.0 500.0 0.5 1.8 101.0
element stdBrick 1 14 23 26 17 15 24 27 18 1
timeSeries Path 2 -dt 0.12 -values {0 0.02 0.06 0.08 0 -0.08 -0.06 0 0.08 0 -0.08 0}
timeSeries Path 3 -dt 0.12 -values {0 0.004 0.008 0.01 0 -0.01 -0.008 0 0.01 0 -0.01 0}
element ASDAbsorbingBoundary3D 2 13 22 25 16 14 23 26 17 12000.0 0.3235294117647059 1.8 B -fx 2 -fz 3
element ASDAbsorbingBoundary3D 3 5 14 17 8 6 15 18 9 12000.0 0.3235294117647059 1.8 L
element ASDAbsorbingBoundary3D 4 4 13 16 7 5 14 17 8 12000.0 0.3235294117647059 1.8 BL -fx 2 -fz 3
element ASDAbsorbingBoundary3D 5 11 20 23 14 12 21 24 15 12000.0 0.3235294117647059 1.8 F
element ASDAbsorbingBoundary3D 6 2 11 14 5 3 12 15 6 12000.0 0.3235294117647059 1.8 LF
element ASDAbsorbingBoundary3D 7 10 19 22 13 11 20 23 14 12000.0 0.3235294117647059 1.8 BF -fx 2 -fz 3
element ASDAbsorbingBoundary3D 8 1 10 13 4 2 11 14 5 12000.0 0.3235294117647059 1.8 BLF -fx 2 -fz 3
timeSeries Linear 1
pattern Plain 1 1 {
    foreach n {15 18 24 27} { load $n 0.0 0.0 -2.5 }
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
setParameter -value 1 -eleRange 2 8 stage
wipeAnalysis
recorder Node -file disp.out -time -node 14 15 3 -dof 1 2 3 disp
recorder Node -file vel.out -time -node 15 -dof 1 3 vel
recorder Element -file state.out -time -ele 1 material 1 state
recorder Element -file stress.out -time -ele 1 material 4 stress
recorder Element -file bottom.out -time -ele 2 force
recorder Element -file side.out -time -ele 3 force
recorder Element -file edge.out -time -ele 6 force
recorder Element -file corner.out -time -ele 8 force
recorder Element -file modulus.out -time -ele 8 material 1 E
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 60
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 40 0.03
wipe
