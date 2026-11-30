# Gravity preload followed by transient input with a free-field side column.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
node 3 1.0 1.0
node 4 0.0 1.0
node 5 0.0 -1.0
node 6 1.0 -1.0
node 7 -1.0 -1.0
node 8 -1.0 0.0
node 9 -1.0 1.0
fix 7 1 0
fix 5 1 0
fix 6 1 0
equalDOF 1 2 1
equalDOF 4 3 1
nDMaterial PressureIndependMultiYield 1 2 1.8 40000.0 120000.0 35.0 0.1 0.0 100.0 0.0 20
element quad 1 1 2 3 4 1.0 PlaneStrain 1
timeSeries Path 2 -dt 0.12 -values {0 0.05 0.12 0.18 0.0 -0.18 -0.12 0.0 0.18 0.0 -0.18 0.0}
element ASDAbsorbingBoundary2D 2 6 2 1 5 40000.0 0.3 1.8 1.0 B -fx 2
element ASDAbsorbingBoundary2D 3 8 1 4 9 40000.0 0.3 1.8 1.0 L
element ASDAbsorbingBoundary2D 4 7 5 1 8 40000.0 0.3 1.8 1.0 BL -fx 2
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 -10.0
    load 4 0.0 -10.0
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
updateMaterialStage -material 1 -stage 1
wipeAnalysis
recorder Node -file disp.out -time -node 1 4 8 9 -dof 1 2 disp
recorder Node -file vel.out -time -node 1 4 -dof 1 vel
recorder Element -file stress.out -time -ele 1 material 1 stress
recorder Element -file strain.out -time -ele 1 material 1 strain
recorder Element -file boundary.out -time -ele 2 force
recorder Element -file side.out -time -ele 3 force
rayleigh 0.2 0.0002 0.0005 0.0008
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 60
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 40 0.03
wipe
