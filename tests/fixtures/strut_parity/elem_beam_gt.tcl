wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 3 0
fix 1 1 1 1
uniaxialMaterial Steel01 1 3 900 0.05
uniaxialMaterial Steel01 2 4 600 0.08
uniaxialMaterial Elastic 3 500
element BeamGT 1 1 2 1 2 3 0.25 0.35 0.3 1
recorder Node -file node_disp.out -precision 16 -node 2 -dof 1 2 3 disp
recorder Element -file ele_local_force.out -precision 16 -ele 1 localForce
recorder Element -file ele_deformation.out -precision 16 -ele 1 deformation
recorder Element -file ele_deformation_force.out -precision 16 -ele 1 defoANDforce
recorder Element -file ele_shear_material.out -precision 16 -ele 1 material 1 stressStrain
recorder Element -file ele_basic_stiffness.out -precision 16 -ele 1 basicStiffness
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 60
algorithm Newton
timeSeries Path 1 -time {0 1 2 3} -values {0 1 -1 0} -useLast
pattern Plain 1 1 {load 2 -0.7 2 1}
integrator LoadControl 0.025
analysis Static
if {[analyze 120] != 0} {error analysis}
wipe
