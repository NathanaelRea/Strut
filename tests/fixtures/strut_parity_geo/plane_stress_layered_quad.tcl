# A nested plane-stress material applies its unnormalized layer factors at both levels.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 2 0
node 3 2 1
node 4 0 1
fix 1 1 1
fix 4 1 1
nDMaterial ElasticIsotropic 1 30000 0.2 2
nDMaterial ElasticIsotropic 2 6000 0.25 3
nDMaterial PlaneStressLayeredMaterial 3 2 1 0.2 2 0.7
nDMaterial PlaneStressLayeredMaterial 4 2 3 0.4 2 0.9
element quad 1 1 2 3 4 0.2 PlaneStress 4
recorder Node -file disp.out -precision 16 -node 3 -dof 1 2 disp
recorder Element -file stress.out -precision 16 -ele 1 material 1 stress
recorder Element -file strain.out -precision 16 -ele 1 material 1 strain
timeSeries Linear 1
pattern Plain 1 1 {load 2 4 1; load 3 7 -2}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-12 20
algorithm Newton
integrator LoadControl 0.3
analysis Static
analyze 4
integrator LoadControl -0.3
analyze 8
wipe
