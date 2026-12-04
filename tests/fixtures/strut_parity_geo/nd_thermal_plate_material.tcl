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
nDMaterial ElasticIsotropic3DThermal 3 210000 0.3 ignored
nDMaterial PlateFiberThermal 4 3 surplus
section PlateFiber 1 2 0.1
element ShellMITC4 1 1 2 3 4 1
recorder Node -precision 16 -file node.out -node 3 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 forces
timeSeries Linear 1
pattern Plain 1 1 {load 3 1 0 -0.01 0 0 0}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
integrator LoadControl 0.1
analysis Static
analyze 5
