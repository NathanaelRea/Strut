# A 3D soil layer driven at its Lysmer boundary.
wipe
model BasicBuilder -ndm 3 -ndf 3
node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
node 3 1.0 1.0 0.0
node 4 0.0 1.0 0.0
node 5 0.0 0.0 1.0
node 6 1.0 0.0 1.0
node 7 1.0 1.0 1.0
node 8 0.0 1.0 1.0
foreach n {1 2 3 4} { fix $n 1 1 1 }
foreach n {5 6 7 8} { fix $n 0 1 1 }
foreach n {6 7 8} { equalDOF 5 $n 1 }

nDMaterial DruckerPrager 1 30000.0 12000.0 5.0 0.35 0.20 10.0 2.0 5.0 0.0 500.0 0.5 1.8 101.0
element stdBrick 1 1 2 3 4 5 6 7 8 1
element LysmerTriangle 2 5 6 7 0.2 40.0 20.0 1.0 2

timeSeries Path 1 -dt 0.1 -values {0 2 4 6 8 4 0 -4 -8 -4 0 4 8 0}
pattern Plain 1 1 {
    load 5 1.0 0.0 0.0
    load 6 1.0 0.0 0.0
    load 7 1.0 0.0 0.0
    load 8 1.0 0.0 0.0
    eleLoad -ele 2 -type -LysmerVelocityLoader 1
}
recorder Node -file disp.out -time -node 5 -dof 1 disp
recorder Node -file vel.out -time -node 5 -dof 1 vel
recorder Element -file state.out -time -ele 1 material 1 state
recorder Element -file stress.out -time -ele 1 material 1 stress
recorder Element -file boundary.out -time -ele 2 force
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 50
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 20 0.03
parameter 1 element 2 stage
updateParameter 1 3
analyze 20 0.03
wipe
