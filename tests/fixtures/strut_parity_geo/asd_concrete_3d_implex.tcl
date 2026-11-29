# Reversing shear in a rate-sensitive ASDConcrete3D brick with IMPL-EX integration.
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

fix 1 1 1 1
fix 2 1 1 1
fix 3 1 1 1
fix 4 1 1 1
mass 5 0.2 0.2 0.2
equalDOF 5 6 1 2 3
equalDOF 5 7 1 2 3
equalDOF 5 8 1 2 3

nDMaterial ASDConcrete3D 1 30000 0.18 -fc 30 -ft 3.3 -eta 0.05 -implex -implexAlpha 0.6 -implexControl 0.7 0.01 -crackPlanes 2 1 40
element stdBrick 1 1 2 3 4 5 6 7 8 1 0.0 0.0 0.0

recorder Node -precision 17 -file disp.out -time -node 5 -dof 1 2 3 disp
recorder Element -precision 17 -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -precision 17 -file strain_gp1.out -time -ele 1 material 1 strain
recorder Element -precision 17 -file time_gp1.out -time -ele 1 material 1 time
recorder Element -precision 17 -file implex_gp1.out -time -ele 1 material 1 implexError

timeSeries Path 1 -time {0 0.25 0.75 1.25 1.75 2.25} -values {0 1 -1 1 -1 0} -useLast
pattern Plain 1 1 {
    load 5 14 0 -7
}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 50
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 90 0.025
wipe
