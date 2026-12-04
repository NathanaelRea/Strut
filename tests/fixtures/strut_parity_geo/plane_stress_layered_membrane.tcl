model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
node 3 2 3
node 4 0 3
fix 1 1 1 1
fix 2 1 1 1
uniaxialMaterial Concrete02 4 -8.0 -0.004 -1.2 -0.035 0.1 0.5 180.0
uniaxialMaterial Steel02 3 12.0 4000.0 0.015 18.0 0.925 0.15
nDMaterial OrthotropicRAConcrete 1 4 0.0002 -0.004 2.0 -damageCte1 .22 -damageCte2 .65
nDMaterial SmearedSteelDoubleLayer 2 3 3 .055 .07 .23
nDMaterial PlaneStressLayeredMaterial 5 2 1 0.2666666666666667 2 0.7333333333333333
section LMS 1 .3 1 -thick .3 -mat 5 -Eout 2210
nDMaterial PlaneStressLayeredMaterial 6 2 2 .6 1 .4
section LayeredMembraneSection 2 .5 1 -mat 6 -thick .5
element MEFI 1 1 2 3 4 4 -width 0.3 0.6 0.7 0.4 -sec 1 2 1 2
recorder Node -precision 16 -file disp.out -node 3 -dof 1 2 3 disp
recorder Element -precision 16 -file stress.out -ele 1 stresses
recorder Element -precision 16 -file strain.out -ele 1 strains
timeSeries Linear 1
pattern Plain 1 1 {load 3 0.3 -0.4 0.02; load 4 0.15 -0.2 -0.015}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-9 100
algorithm Newton
integrator LoadControl 0.1
analysis Static
analyze 3
integrator LoadControl -0.1
analyze 4
wipe
