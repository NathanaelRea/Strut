# ShellMITC4 with membrane, bending and shear from a mixed tip load.
wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0.0 0.0 0.0
node 2 2.0 0.0 0.0
node 3 2.0 1.0 0.0
node 4 0.0 1.0 0.0
fix 1 1 1 1 1 1 1
fix 4 1 1 1 1 1 1
section ElasticMembranePlateSection 1 30000.0 0.23 0.12 0.0
element ShellMITC4 1 1 2 3 4 1

recorder Node -file disp.out -time -node 2 3 -dof 1 2 3 4 5 6 disp
recorder Element -file global.out -time -ele 1 globalForce
recorder Element -file forces.out -time -ele 1 forces
recorder Element -file stresses.out -time -ele 1 stresses
recorder Element -file strains.out -time -ele 1 strains
recorder Element -file section_force.out -time -ele 1 section 3 forces
recorder Element -file section_deformation.out -time -ele 1 Material 2 deformation

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 3.0 -1.0 2.0 0.02 0.0 0.0
    load 3 1.0 2.0 1.0 0.0 0.03 0.0
}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 15
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
wipe
