wipe
model basic -ndm 2 -ndf 3

node 1 0.0 0.0
node 2 0.0 0.0
fix 1 1 1 1
fix 2 0 1 1

uniaxialMaterial Elastic 2 20000.0
uniaxialMaterial Concrete01WithSITC 3 -39 -0.002 -8 -0.007 0.004
uniaxialMaterial Concrete01WithSITC 4 37 0.002 9 0.008
section Fiber 1 {
    fiber 0.0 0.0 1.0 2
    fiber -0.2 0.0 1.0 3
    fiber 0.2 0.0 1.0 4
}
element zeroLengthSection 1 1 2 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40 0
algorithm Newton
integrator DisplacementControl 2 1 0.0005
analysis Static

foreach {du nsteps} {
     0.0005 14
    -0.0005 30
     0.0005 26
    -0.0005 19
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
