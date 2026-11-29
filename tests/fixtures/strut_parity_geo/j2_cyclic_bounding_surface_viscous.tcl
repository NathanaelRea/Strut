# J2CyclicBoundingSurface viscous response under a cyclic Newmark load.
wipe
model BasicBuilder -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
node 3 1.0 1.0
node 4 0.0 1.0

fix 1 1 1
fix 2 1 1
equalDOF 3 4 1

nDMaterial J2CyclicBoundingSurface 1 40000 120000 35 1.8 20000 1 0 0.02 0.5
element quad 1 1 2 3 4 1.0 PlaneStrain 1 0.0 0.0 0.0 0.0

recorder Node -file disp.out -time -node 3 4 -dof 1 2 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

fix 3 0 1
fix 4 0 1
updateMaterialStage -material 1 -stage 2
timeSeries Path 2 -dt 0.01 -values {0 10 20 15 10 5 0 -10 -20 -15 -10 -5 0} -useLast
pattern Plain 2 2 {
    load 3 1.0 0.0
}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 30
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 12 0.01
wipe
