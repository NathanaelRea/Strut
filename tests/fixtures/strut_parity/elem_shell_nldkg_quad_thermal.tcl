wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
node 3 2 1 0
node 4 0 1 0
fix 1 1 1 1 1 1 1
fix 4 1 1 1 1 1 1
nDMaterial ElasticIsotropicThermal 1 210000 0.3 0.1 1.2e-5 -SteelSoft
nDMaterial PlateFiberMaterialThermal 2 1
section PlateFiberThermal 1 2 0.1
element ShellNLDKGQThermal 1 1 2 3 4 1
recorder Node -precision 16 -file node.out -node 3 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 forces
recorder Element -precision 16 -file stresses.out -ele 1 stresses
recorder Element -precision 16 -file strains.out -ele 1 strains
recorder Element -precision 16 -file sec_force.out -ele 1 material 2 force
recorder Element -precision 16 -file sec_deformation.out -ele 1 material 2 deformation
recorder Element -precision 16 -file fiber_stress.out -ele 1 material 2 fiber 3 stress
recorder Element -precision 16 -file fiber_strain.out -ele 1 material 2 fiber 3 strain
timeSeries Path 1 -dt 1 -values {0 1.0 0.4 0.8 0}
pattern Plain 1 1 {eleLoad -ele 1 -type -shellThermal 60 -0.05 470 0.05}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
integrator LoadControl 0.1
analysis Static
analyze 40
