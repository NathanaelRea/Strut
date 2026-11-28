# Cyclic uniaxial Ratchet parity test (RatType 1 and RatType 2 with nonzero freeTravelInitial)
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

# Ratchet: tag E freeTravel freeTravelInitial RatType
uniaxialMaterial Ratchet 1 50000.0 0.004 0.002 1
uniaxialMaterial Ratchet 2 50000.0 0.004 0.001 2
uniaxialMaterial Elastic 3 25.0

element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 2 -mat 2 -dir 1
element zeroLength 3 1 2 -mat 3 -dir 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 reaction
recorder Element -precision 16 -file ele1_force.out -ele 1 force
recorder Element -precision 16 -file ele2_force.out -ele 2 force
recorder Element -precision 16 -file ele1_def.out -ele 1 deformation
recorder Element -precision 16 -file ele2_def.out -ele 2 deformation

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 40 0
algorithm ModifiedNewton
analysis Static

foreach {du nsteps} {
     0.001 12
    -0.001 24
     0.001 24
    -0.001 24
     0.001 18
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
