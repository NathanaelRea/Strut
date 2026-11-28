# Cyclic uniaxial ENT parity test (standard no-tension and smooth-tension a,b)
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

# Standard ENT (zero tension stiffness) and smooth-tension ENT (a, b)
uniaxialMaterial ENT 1 2000.0
uniaxialMaterial ENT 2 2000.0 0.002 150.0
# Small elastic stabilizer so global stiffness stays nonsingular in tension
uniaxialMaterial Elastic 3 10.0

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
test NormUnbalance 1.0e-10 30 0
algorithm Newton
analysis Static

# Cyclic protocol: compression -> tension -> deeper compression -> tension -> compression
foreach {du nsteps} {
    -0.001 10
     0.001 25
    -0.001 35
     0.001 30
    -0.001 20
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
