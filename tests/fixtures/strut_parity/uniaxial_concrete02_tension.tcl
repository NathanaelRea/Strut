# Cyclic uniaxial Concrete02 parity test with tension cracking/softening and compression crushing/reloading
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

# Concrete02: tag fpc epsc0 fpcu epscu lambda ft Ets
uniaxialMaterial Concrete02 1 -35.0 -0.002 -7.0 -0.006 0.15 3.5 1500.0
# Small elastic stabilizer so global stiffness stays nonsingular on softening/cracked plateau
uniaxialMaterial Elastic 2 300.0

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
test NormDispIncr 1.0e-11 40 0
algorithm Newton
integrator DisplacementControl 2 1 0.0001
analysis Static

# Tension cracking -> tension softening -> compression past peak -> unloading to tension -> deeper compression
foreach {du nsteps} {
     0.0001 10
    -0.0002 22
     0.0002 24
    -0.0002 42
     0.0002 35
    -0.0002 35
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
