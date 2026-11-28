# Cyclic uniaxial ModIMKPeakOriented parity test (yielding, capping, post-capping softening, residual, deterioration)
wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0

fix 1 1 1
fix 2 0 1

# ModIMKPeakOriented:
# tag K0 as_Plus as_Neg My_Plus My_Neg Lambda_S Lambda_C Lambda_A Lambda_K c_S c_C c_A c_K
# theta_p_Plus theta_p_Neg theta_pc_Plus theta_pc_Neg Res_Pos Res_Neg theta_u_Plus theta_u_Neg D_Plus D_Neg
uniaxialMaterial ModIMKPeakOriented 1 \
    10000.0 0.04 0.03 100.0 -90.0 \
    0.8 0.8 1.0 0.8 1.0 1.0 1.0 1.0 \
    0.025 0.020 0.040 0.035 0.25 0.20 0.12 0.12 1.0 1.0

# Small elastic stabilizer so global stiffness stays nonsingular on post-capping/residual plateau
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

# Drive through yield (0.01), capping (~0.035), post-capping softening (~0.075), and residual (>0.08) both signs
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
