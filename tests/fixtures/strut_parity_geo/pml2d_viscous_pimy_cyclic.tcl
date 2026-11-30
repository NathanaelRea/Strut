# A mixed-DOF PML connected to a plane-strain cyclic soil layer.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 -0.5 -1
node 2 0.5 -1
node 3 0.5 0
node 4 -0.5 0
nDMaterial PressureIndependMultiYield 1 2 1.8 40000.0 120000.0 12.0 0.1 0.0 100.0 0.0 20
element quad 1 1 2 3 4 1.0 PlaneStrain 1
updateMaterialStage -material 1 -stage 1
node 5 -0.5 -2 -ndf 5
node 6 0.5 -2 -ndf 5
node 7 0.5 -1 -ndf 5
node 8 -0.5 -1 -ndf 5
fix 5 1 1 0 0 0
fix 6 1 1 0 0 0
equalDOF 1 8 1 2
equalDOF 2 7 1 2
element PMLVISCOUS 2 5 6 7 8 0.08333333333333333 0.25 0.5 100000.0 0.25 1.8 0.0 1.0 2.0 0.001 0.3 1.0 0.2 0.0001
timeSeries Path 1 -dt 0.06 -values {0 5 10 18 25 10 0 -10 -25 -10 0 10 25 0}
pattern Plain 1 1 {
    load 3 1.0 0.0
    load 4 1.0 0.0
}
recorder Node -file disp.out -time -node 1 3 -dof 1 2 disp
recorder Node -file aux.out -time -node 7 -dof 3 4 5 disp
recorder Element -file stress.out -time -ele 1 material 1 stress
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 250
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 40 0.02
wipe
