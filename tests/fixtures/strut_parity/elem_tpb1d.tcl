model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 0
fix 1 1 1 1
fix 2 1 0 1
element TPB1D 12 1 2 2 0.012 0.035 0.048 0.65 2.5 3.4 0.05 0.09 0.12 0.4 0.9 1.1 0.1 0.12 0.14 1000
timeSeries Linear 1
pattern Plain 1 1 {load 2 0 1 0}
recorder Node -precision 16 -file disp.out -time -node 2 -dof 2 disp
recorder Element -precision 16 -file force.out -time -ele 12 force
recorder Element -precision 16 -file spring.out -time -ele 12 material stressStrain
recorder Element -precision 16 -file tangent.out -time -ele 12 material tangent
recorder Element -precision 16 -file component.out -time -ele 12 material component 3 stressStrainTangent
recorder Element -precision 16 -file stresses.out -time -ele 12 material stresses
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
integrator DisplacementControl 2 2 0.025
analysis Static
analyze 48
integrator DisplacementControl 2 2 -0.025
analyze 96
integrator DisplacementControl 2 2 0.025
analyze 55
