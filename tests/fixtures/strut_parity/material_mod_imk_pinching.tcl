# Cyclic legacy IMK pinching with strength, reload, and unloading deterioration.
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

uniaxialMaterial ModIMKPinching 1 12000 0.03 0.04 120 -100 0.35 0.45 0.4 2.5 2.5 2.5 2.5 1 1 1 1 0.020 0.018 0.035 0.030 0.25 0.20 0.12 0.12 1 1 1.0

uniaxialMaterial Elastic 2 200.0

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
integrator DisplacementControl 2 1 0.002
analysis Static

foreach {du nsteps} {
     0.002 10
    -0.002 20
     0.002 30
    -0.002 45
     0.002 65
    -0.002 85
     0.002 70
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
