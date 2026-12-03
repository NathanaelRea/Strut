# One quad uses the rebar law directly and one embeds it in a plane-stress material.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
node 5 2 0
node 6 3 0
node 7 3 1
node 8 2 1
fix 1 1 1
fix 2 0 1
fix 3 0 1
fix 4 1 1
fix 5 1 1
fix 8 1 1
uniaxialMaterial Steel02 1 1.3 4500 0.04 18 0.925 0.15
nDMaterial PlaneStressRebarMaterial 2 1 17
nDMaterial ElasticIsotropic 3 1800 0.23 2
nDMaterial PlaneStressLayeredMaterial 4 2 2 0.35 3 0.65
element quad 1 1 2 3 4 0.2 PlaneStress 2
element quad 2 5 6 7 8 0.2 PlaneStress 4
recorder Node -file disp_1.out -precision 16 -node 3 -dof 1 disp
recorder Node -file disp_2.out -precision 16 -node 7 -dof 1 2 disp
recorder Element -file stress_1.out -precision 16 -ele 1 material 1 stress
recorder Element -file stress_2.out -precision 16 -ele 2 material 1 stress
timeSeries Linear 1
pattern Plain 1 1 {load 2 0.6 0; load 3 0.6 0; load 6 0.02 0.03; load 7 0.04 -0.01}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 1500
algorithm Newton
integrator LoadControl 0.05
analysis Static
analyze 4
integrator LoadControl -0.05
analyze 8
wipe
