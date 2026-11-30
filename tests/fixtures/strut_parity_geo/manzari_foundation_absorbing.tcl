# Four-cell sand foundation with an absorbing base and left free-field edge.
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
node 10 2.0 0.0
node 11 2.0 1.0
node 12 0.0 2.0
node 13 1.0 2.0
node 14 2.0 2.0
node 15 2.0 -1.0
node 16 -1.0 2.0
fix 15 1 0
fix 7 1 0
fix 5 1 0
fix 6 1 0
nDMaterial ManzariDafalias 1 125 0.05 0.8 1.25 0.712 0.019 0.934 0.7 100 0.01 7.05 0.968 1.1 0.704 3.5 4 600 1.8
element quad 1 1 2 3 4 1.0 PlaneStrain 1
element quad 5 2 10 11 3 1.0 PlaneStrain 1
element quad 6 4 3 13 12 1.0 PlaneStrain 1
element quad 7 3 11 14 13 1.0 PlaneStrain 1
timeSeries Path 2 -dt 0.12 -values {0 0.001 0.003 0.004 0.0 -0.004 -0.003 0.0 0.004 0.0 -0.004 0.0}
element ASDAbsorbingBoundary2D 2 6 2 1 5 40000.0 0.3 1.8 1.0 B -fx 2
element ASDAbsorbingBoundary2D 3 8 1 4 9 40000.0 0.3 1.8 1.0 L
element ASDAbsorbingBoundary2D 4 7 5 1 8 40000.0 0.3 1.8 1.0 BL -fx 2
element ASDAbsorbingBoundary2D 8 15 10 2 6 40000.0 0.3 1.8 1.0 B -fx 2
element ASDAbsorbingBoundary2D 9 9 4 12 16 40000.0 0.3 1.8 1.0 L
updateMaterialStage -material 1 -stage 0
timeSeries Linear 1
pattern Plain 1 1 {
    load 12 0.0 -10.0
    load 13 0.0 -20.0
    load 14 0.0 -10.0
}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 200
algorithm Newton
integrator LoadControl 1.0
analysis Static
if {[analyze 1] != 0} {error "foundation preload failed"}
loadConst -time 0.0
setParameter -value 1 -ele 2 3 4 8 9 stage
updateMaterialStage -material 1 -stage 1
wipeAnalysis
recorder Node -file disp.out -time -node 1 4 12 13 14 -dof 1 2 disp
recorder Node -file vel.out -time -node 1 4 -dof 1 vel
recorder Element -file stress.out -time -ele 1 5 6 7 material 1 stress
recorder Element -file strain.out -time -ele 1 5 6 7 material 1 strain
recorder Element -file boundary.out -time -ele 2 force
recorder Element -file side.out -time -ele 3 force
rayleigh 0.2 0.0002 0.0005 0.0008
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 200
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 40 0.003] != 0} {error "foundation transient failed"}
wipe
