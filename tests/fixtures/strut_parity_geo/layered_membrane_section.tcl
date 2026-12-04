model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
node 3 2 3
node 4 0 3
fix 1 1 1 1
fix 2 1 1 1
nDMaterial ElasticIsotropic 1 3000 0.21 2
nDMaterial J2Plasticity 2 2000 900 5.0 11.0 20.0 80.0
section LMS 1 .3 2 -thick .08 .22 -mat 1 2 -Eout 2210
section LayeredMembraneSection 2 .5 2 -mat 2 1 -thick .3 .2
element MEFI 1 1 2 3 4 4 -width 0.3 0.6 0.7 0.4 -sec 1 2 1 2
recorder Node -precision 16 -file disp.out -node 3 -dof 1 2 3 disp
recorder Element -precision 16 -file stress.out -ele 1 stresses
recorder Element -precision 16 -file strain.out -ele 1 strains
timeSeries Linear 1
pattern Plain 1 1 {load 3 3 4 2; load 4 1 2 -1}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-9 100
algorithm Newton
integrator LoadControl 0.1
analysis Static
analyze 3
integrator LoadControl -0.1
analyze 8
wipe
