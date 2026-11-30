# Mixed 20-node displacement and eight-node pressure interpolation.
wipe
model BasicBuilder -ndm 3 -ndf 4
node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
node 3 1.0 1.0 0.0
node 4 0.0 1.0 0.0
node 5 0.0 0.0 1.0
node 6 1.0 0.0 1.0
node 7 1.0 1.0 1.0
node 8 0.0 1.0 1.0

model BasicBuilder -ndm 3 -ndf 3
node 9 0.5 0.0 0.0
node 10 1.0 0.5 0.0
node 11 0.5 1.0 0.0
node 12 0.0 0.5 0.0
node 13 0.5 0.0 1.0
node 14 1.0 0.5 1.04
node 15 0.5 1.0 1.0
node 16 0.0 0.5 1.0
node 17 0.0 0.0 0.5
node 18 1.05 0.0 0.5
node 19 1.0 1.0 0.5
node 20 0.0 1.0 0.5
model BasicBuilder -ndm 3 -ndf 4

fix 1 1 1 1 1
foreach n {2 3 4} { fix $n 1 1 1 0 }
fix 5 0 1 1 1
foreach n {6 7 8} { fix $n 1 1 1 1 }
foreach n {9 10 11 12} { fix $n 1 1 1 }
fix 18 0 1 1
foreach n {13 14 15 16 17 19 20} { fix $n 1 1 1 }

nDMaterial PressureIndependMultiYield 1 3 1.8 40000.0 120000.0 7.0 0.1 0.0 100.0 0.0 20
element 20_8_BrickUP 1 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 1 2.0e5 1.0 0.001 0.002 0.003 0.0 0.0 -9.81
updateMaterialStage -material 1 -stage 1

timeSeries Path 1 -dt 0.1 -values {0 1 2 2.5 3 1.5 0 -1.5 -3 -1.5 0 1.5 3 0}
pattern Plain 1 1 {
    load 5 1.0 0.0 0.0 0.0
    load 6 1.0 0.0 0.0 0.0
    load 7 1.0 0.0 0.0 0.0
    load 8 1.0 0.0 0.0 0.0
}
recorder Node -file disp.out -time -node 5 18 -dof 1 disp
recorder Node -file pore.out -time -node 2 3 -dof 4 vel
recorder Element -file stress.out -time -ele 1 material 1 stress
recorder Element -file strain.out -time -ele 1 material 27 strain
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 60
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 20 0.03
parameter 1 element 1 vPerm
updateParameter 1 0.005
analyze 20 0.03
wipe
