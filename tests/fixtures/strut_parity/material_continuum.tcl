wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
nDMaterial J2Plasticity 31 160000 80000 250 320 12 1200
nDMaterial Simplified3DJ2 32 80000 160000 250 1700 1200
uniaxialMaterial Continuum 11 31
uniaxialMaterial Continuum 12 32
element truss 1 1 2 1 11
element truss 2 1 2 1 12
recorder Element -precision 16 -file force_1.out -ele 1 axialForce
recorder Element -precision 16 -file force_2.out -ele 2 axialForce
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 50
algorithm Newton
integrator DisplacementControl 2 1 0.00025
analysis Static
foreach {step count} {0.00025 24 -0.00025 48 0.00025 36 -0.00025 24} {
    integrator DisplacementControl 2 1 $step
    if {[analyze $count] != 0} {error "Continuum failed cyclic displacement control"}
}
wipe
