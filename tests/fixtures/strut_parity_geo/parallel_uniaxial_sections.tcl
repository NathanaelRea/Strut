wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

section Elastic 12 130.0 0.5 1.0
uniaxialMaterial HookGap 3 1800.0 0.007 0.005
uniaxialMaterial HookGap 4 1500.0 0.010
section Uniaxial 13 3 P
section Uniaxial 14 4 P
section Parallel 21 13 14
section Parallel 1 21 12
element trussSection 1 1 2 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40 0
algorithm Newton
integrator DisplacementControl 2 1 0.003
analysis Static

foreach {du nsteps} {
     0.003 14
    -0.003 30
     0.003 26
    -0.003 19
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
