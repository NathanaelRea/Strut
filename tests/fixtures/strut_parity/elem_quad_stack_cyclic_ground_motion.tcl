# Elastic and J2 plane-strain panels through cyclic shear and uniform excitation.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 0 0.75
node 4 1 0.75
node 5 0 1.6
node 6 1 1.6
fix 1 1 1
fix 2 1 1
equalDOF 3 4 1 2
equalDOF 5 6 1 2
mass 3 0.45 0.45
mass 5 0.65 0.65

nDMaterial ElasticIsotropic 1 34000 0.24
nDMaterial J2Plasticity 2 30000 12000 100 120 5 500
element quad 1 1 2 4 3 0.7 PlaneStrain 1
element SSPquad 2 3 4 6 5 2 PlaneStrain 0.7
recorder Node -precision 16 -file disp.out -time -node 3 5 -dof 1 2 disp
recorder Element -precision 16 -file stress_quad.out -time -ele 1 material 2 stress
recorder Element -precision 16 -file strain_quad.out -time -ele 1 material 2 strain
recorder Element -precision 16 -file stress_ssp.out -time -ele 2 stress
recorder Element -precision 16 -file strain_ssp.out -time -ele 2 strain

timeSeries Linear 1
pattern Plain 1 1 {load 5 1.0 0.0}
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator DisplacementControl 5 1 0.001
analysis Static
foreach {increment steps} {0.001 14 -0.001 28 0.001 28 -0.001 14} {
    integrator DisplacementControl 5 1 $increment
    analyze $steps
}
loadConst -time 0.0
wipeAnalysis

timeSeries Path 2 -dt 0.01 -values {0 20 45 25 0 -20 -60 -40 -10 30 50 22 -8 0 0}
pattern UniformExcitation 2 1 -accel 2
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 18 0.01
