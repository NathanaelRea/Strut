# Distorted mixed u-p quadrilateral under cyclic horizontal loading.
wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
node 3 1.1 1.0
node 4 0 1
fix 1 1 1 0
fix 2 1 1 0
fix 3 0 0 1
fix 4 0 0 1
if {[info exists elasticProbe]} {
    nDMaterial ElasticIsotropic 1 100000.0 0.25 1.8
} else {
    nDMaterial PressureIndependMultiYield 1 2 1.8 40000.0 120000.0 35.0 0.1 0.0 100.0 0.0 20
}
element bbarQuadUP 1 1 2 3 4 1.0 1 2.0e5 1.0 1.0e-3 1.0e-3 0.0 -9.81 0.25
if {![info exists elasticProbe]} { updateMaterialStage -material 1 -stage 1 }
timeSeries Path 1 -dt 0.1 -values {0 3 6 10 12 6 0 -6 -12 -6 0 6 12 0}
pattern Plain 1 1 {
    load 3 1.0 0.0 0.0
    load 4 1.0 0.0 0.0
}
recorder Node -file disp.out -time -node 3 4 -dof 1 2 disp
recorder Node -file pore.out -time -node 1 2 -dof 3 vel
recorder Element -file stress.out -time -ele 1 material 1 stress
recorder Element -file strain.out -time -ele 1 material 4 strain
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 100
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 20 0.03
parameter 1 element 1 vPerm
updateParameter 1 0.0005
parameter 2 element 1 pressure
updateParameter 2 0.15
parameter 3 element 1 rho
updateParameter 3 1.1
analyze 20 0.03
wipe
