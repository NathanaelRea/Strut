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
element ShellMITC4Thermal 1 1 2 3 4 1
recorder Node -precision 16 -file node.out -node 3 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 forces
timeSeries Linear 1 -factor 2.0
set sourceFile [file join [file dirname [info script]] shell_mitc4_thermal_file.dat]
pattern Plain 1 1 {eleLoad -ele 1 -type -shellThermal -source $sourceFile -0.05 0.05}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
integrator LoadControl 0.12
analysis Static
analyze 9
