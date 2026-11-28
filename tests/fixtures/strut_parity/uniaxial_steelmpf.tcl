# Cyclic uniaxial SteelMPF parity test (asymmetric fyp/fyn, bp/bn, isotropic hardening a1..a4)
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

# SteelMPF: tag fyp fyn E0 bp bn R0 cR1 cR2 a1 a2 a3 a4
uniaxialMaterial SteelMPF 1 420.0 380.0 200000.0 0.015 0.025 20.0 0.925 0.15 0.02 1.0 0.015 1.0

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
analysis Static

# Multi-amplitude cyclic protocol into nonlinear hardening & Bauschinger unloading
foreach {du nsteps} {
     0.001 10
    -0.001 20
     0.001 30
    -0.001 40
     0.001 45
    -0.001 35
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
