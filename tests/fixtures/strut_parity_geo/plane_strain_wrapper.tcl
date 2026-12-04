# Compare a PlaneStrain wrapper with the base material’s native plane-strain formulation.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
node 5 2 0
node 6 3 0
node 7 3 1
node 8 2 1
fix 1 1 1
fix 2 1 1
fix 5 1 1
fix 6 1 1
equalDOF 3 4 1 2
equalDOF 3 7 1 2
equalDOF 3 8 1 2
nDMaterial J2Plasticity 1 30000 12000 100 120 5 500
nDMaterial PlaneStrain 2 1
element SSPquad 1 1 2 3 4 2 PlaneStrain 1
element SSPquad 2 5 6 7 8 1 PlaneStrain 1
recorder Node -file disp.out -time -node 3 -dof 1 2 disp
recorder Element -file wrapped.out -time -ele 1 stress
recorder Element -file plane_strain.out -time -ele 2 stress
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
