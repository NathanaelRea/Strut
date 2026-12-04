wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
node 3 2 1 0
node 4 0 1 0
fix 1 1 1 1 1 1 1
fix 4 1 1 1 1 1 1
nDMaterial J2PlasticityThermal 1 1.75e11 8.076923076923e10 6e7 8e7 12 1e9 1e8
nDMaterial PlateFiberMaterialThermal 2 1
nDMaterial ElasticIsotropicThermal 3 1.7e11 0.26 0.12 8e-6 -ConcreteSoft
nDMaterial PlateFiberMaterialThermal 4 3
section LayeredShellThermal 1 4 2 0.019 4 0.027 4 0.025 2 0.029
element ShellMITC4Thermal 1 1 2 3 4 1
recorder Node -precision 16 -file node.out -node 3 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 forces
recorder Element -precision 16 -file fiberstress.out -ele 1 material 1 fiber 4 stress
recorder Element -precision 16 -file fiberstrain.out -ele 1 material 1 fiber 4 strain
timeSeries Linear 1
pattern Plain 1 1 {
    eleLoad -ele 1 -type -shellThermal 60 -0.05 80 -0.0375 100 -0.025 130 -0.0125 190 0 240 0.0125 300 0.025 380 0.0375 470 0.05
    load 3 0 0 -125 0 0 0
}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 120
algorithm Newton
integrator LoadControl 0.04
analysis Static
if {[analyze 24] != 0} {error "heating analysis failed"}
# Cool through the temperature breakpoints and back to ambient.
integrator LoadControl -0.04
if {[analyze 24] != 0} {error "cooling analysis failed"}
