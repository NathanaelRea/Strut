# Cyclic uniaxial MinMax parity test (triggers both -max tension and -min compression failure)
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

uniaxialMaterial Steel02 10 400.0 200000.0 0.02 18.0 0.925 0.15
# Element 1 fails on tension bound -max 0.014; element 2 fails on compression bound -min -0.011
uniaxialMaterial MinMax 1 10 -min -0.050 -max 0.014
uniaxialMaterial MinMax 2 10 -min -0.011 -max 0.050
# Small elastic stabilizer so global stiffness stays nonsingular after both fail
uniaxialMaterial Elastic 3 50.0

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
test NormUnbalance 1.0e-9 40 0
algorithm Newton
analysis Static

# Cycle 1: +-0.008 (both survive, nonlinear yielding)
# Cycle 2: +0.018 (fails ele 1) -> -0.015 (fails ele 2) -> +0.010 (both stay failed)
foreach {du nsteps} {
     0.001 8
    -0.001 16
     0.001 26
    -0.001 33
     0.001 25
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
