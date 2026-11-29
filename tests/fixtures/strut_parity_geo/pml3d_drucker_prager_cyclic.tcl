# Transient cyclic shear loading over a three-direction viscous PML brick.
wipe
model BasicBuilder -ndm 3 -ndf 3
node 1 0 0 -1
node 2 1 0 -1
node 3 1 1 -1
node 4 0 1 -1
node 5 0 0 0
node 6 1 0 0
node 7 1 1 0
node 8 0 1 0
node 11 0 0 -2 -ndf 9
node 12 1 0 -2 -ndf 9
node 13 1 1 -2 -ndf 9
node 14 0 1 -2 -ndf 9
node 15 0 0 -1 -ndf 9
node 16 1 0 -1 -ndf 9
node 17 1 1 -1 -ndf 9
node 18 0 1 -1 -ndf 9
foreach n {11 12 13 14} {fix $n 1 1 1 0 0 0 0 0 0}
foreach n {1 2 3 4 5 6 7 8} {fix $n 0 1 1}
foreach n {15 16 17 18} {fix $n 0 1 1 0 0 0 0 0 0}
foreach n {2 3 4} {equalDOF 1 $n 1}
foreach n {6 7 8} {equalDOF 5 $n 1}
equalDOF 1 15 1
equalDOF 1 16 1
equalDOF 1 17 1
equalDOF 1 18 1
nDMaterial DruckerPrager 1 30000.0 12000.0 5.0 0.35 0.20 10.0 2.0 5.0 0.0 500.0 0.5 1.8 101.0
nDMaterial ElasticIsotropic 2 31764.70588235294 0.3235294117647059 1.8
element stdBrick 1 1 2 3 4 5 6 7 8 1
element PML 2 11 12 13 14 15 16 17 18 2 1.0 General 0 0 -1 1 1 -1 -alphabeta 0.5 6.0
rayleigh 0.1 0.0 0.0 0.0
timeSeries Path 1 -dt 0.06 -values {0 2 4 6 8 4 0 -4 -8 -4 0 4 8 0}
pattern Plain 1 1 {
    foreach n {5 6 7 8} {load $n 0.1 0.0 0.0}
}
recorder Node -file disp.out -time -node 1 5 -dof 1 2 3 disp
recorder Node -file aux.out -time -node 15 -dof 4 5 6 7 8 9 disp
recorder Element -file stress.out -time -ele 1 material 1 stress
recorder Element -file state.out -time -ele 1 material 1 state
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 250
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 40 0.02
wipe
