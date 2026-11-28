# Cyclic uniaxial asymmetric ElasticPP parity test (epsyN and nonzero eps0)
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

# Asymmetric yield strains and nonzero initial strain eps0
uniaxialMaterial ElasticPP 1 2500.0 0.004 -0.0025 0.001
# Small elastic stabilizer so global stiffness stays nonsingular on yield plateau
uniaxialMaterial Elastic 2 10.0

element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 2 -mat 2 -dir 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 reaction
recorder Element -precision 16 -file ele1_force.out -ele 1 force
recorder Element -precision 16 -file ele1_def.out -ele 1 deformation

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30 0
algorithm Newton
integrator DisplacementControl 2 1 0.0005
analysis Static

foreach {du nsteps} {
     0.0005 20
    -0.0005 40
     0.0005 45
    -0.0005 40
     0.0005 20
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
