# DRAIN hardening with elastic, yielded and reversing strains.
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

uniaxialMaterial Hardening02 1 200000.0 300.0 4000.0 2000.0

element zeroLength 1 1 2 -mat 1 -dir 1
recorder Element -precision 16 -file material.out -ele 1 material 1 stressStrain
recorder Element -precision 16 -file tangent.out -ele 1 material 1 tangent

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
test NormUnbalance 1.0e-9 30 0
algorithm Newton
integrator DisplacementControl 2 1 0.0005
analysis Static

# Cyclic reversals so isotropic yield surface expansion (Hiso) diverges from pure kinematic hardening
foreach {du nsteps} {
     0.0005 16
    -0.0005 32
     0.0005 40
    -0.0005 48
     0.0005 40
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
