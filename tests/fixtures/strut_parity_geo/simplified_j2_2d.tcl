# Plane-stress Simplified J2 cycles through yield under coupled shear and normal stress.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
fix 1 1 1
fix 2 1 1
equalDOF 3 4 1 2
nDMaterial PlaneStressSimplifiedJ2 1 12000 30000 100 750 500
element SSPquad 1 1 2 3 4 1 PlaneStress 1
recorder Node -file disp.out -time -node 3 -dof 1 2 disp
recorder Element -file plane_stress.out -time -ele 1 stress
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 1 0.25
}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 30
algorithm Newton
integrator DisplacementControl 3 1 0.0005
analysis Static
analyze 20
integrator DisplacementControl 3 1 -0.0005
analyze 40
integrator DisplacementControl 3 1 0.0005
analyze 40
wipe
