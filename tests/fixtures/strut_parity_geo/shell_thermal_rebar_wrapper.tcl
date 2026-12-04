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
nDMaterial ElasticIsotropicThermal 3 170000 0.26 0.12 8e-6 -ConcreteSoft
nDMaterial PlateFiberMaterialThermal 4 3
uniaxialMaterial Steel01Thermal 6 350 200000 0.01
nDMaterial PlateRebarThermal 5 6 30
section LayeredShellThermal 1 4 2 0.019 5 0.027 4 0.025 2 0.029
element ShellMITC4Thermal 1 1 2 3 4 1
recorder Node -precision 16 -file node.out -node 3 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 forces
timeSeries Linear 1
pattern Plain 1 1 {eleLoad -ele 1 -type -shellThermal 60 -0.05 80 -0.0375 100 -0.025 130 -0.0125 190 0 240 0.0125 300 0.025 380 0.0375 470 0.05}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
integrator LoadControl 0.08
analysis Static
analyze 12
integrator LoadControl -0.08
analyze 6
integrator LoadControl 0.04
analyze 6
wipe
