# Cyclic uniaxial ConcreteCM parity test (-GapClose 1 and -GapClose 0)
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

# ConcreteCM: tag fpcc epcc Ec rc xcrn ft et rt xcrp -GapClose flag
uniaxialMaterial ConcreteCM 1 -35.0 -0.0022 28000.0 4.5 1.05 3.2 0.00012 1.5 10000.0 -GapClose 1
uniaxialMaterial ConcreteCM 2 -35.0 -0.0022 28000.0 4.5 1.05 3.2 0.00012 1.5 10000.0 -GapClose 0
# Small elastic stabilizer so global stiffness stays nonsingular on softening/cracked branches
uniaxialMaterial Elastic 3 500.0

element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 2 -mat 2 -dir 1
element zeroLength 3 1 2 -mat 3 -dir 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 reaction
recorder Element -precision 16 -file ele1_force.out -ele 1 force
recorder Element -precision 16 -file ele2_force.out -ele 2 force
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

# Cyclic protocol: compression past peak -> tension cracking -> deeper compression -> tension -> compression
foreach {du nsteps} {
    -0.0002 15
     0.0002 25
    -0.0002 40
     0.0002 35
    -0.0002 30
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
