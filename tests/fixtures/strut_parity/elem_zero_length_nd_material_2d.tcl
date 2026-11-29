wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 0 0
fix 1 1 1 1
fix 2 0 0 1
nDMaterial ElasticIsotropic 1 6000 0.25
uniaxialMaterial ElasticPP 2 1800 0.001 -0.0013 0.0
element zeroLengthND 1 1 2 1 2 -orient 0.8 0 0.6 0 1 0
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file material_stress.out -ele 1 material stress
recorder Element -precision 16 -file material_strain.out -ele 1 material strain
recorder Element -precision 16 -file material_tangent.out -ele 1 material tangent
recorder Element -precision 16 -file parallel_response.out -ele 1 material stressStrain
recorder Element -precision 16 -file parallel_energy.out -ele 1 material energy
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 0.31 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 40
algorithm Newton
integrator DisplacementControl 2 1 0.001
analysis Static
foreach {du steps} {0.001 8 -0.001 16 0.001 12} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $steps] != 0} {error "zeroLengthND cycle failed"}
}
