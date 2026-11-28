# Cyclic uniaxial Parallel parity test (nonlinear child materials with -factors)
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

uniaxialMaterial Steel02 10 400.0 200000.0 0.02 18.0 0.925 0.15
uniaxialMaterial Concrete02 11 -35.0 -0.002 -7.0 -0.006 0.15 3.0 1500.0
uniaxialMaterial ElasticPP 12 10000.0 0.003 -0.002 0.0
uniaxialMaterial Parallel 1 10 11 12 -factors 0.5 2.0 0.8

element zeroLength 1 1 2 -mat 1 -dir 1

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
test NormUnbalance 1.0e-9 40 0
algorithm Newton
integrator DisplacementControl 2 1 0.0005
analysis Static

foreach {du nsteps} {
     0.0005 14
    -0.0005 28
     0.0005 34
    -0.0005 38
     0.0005 28
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
