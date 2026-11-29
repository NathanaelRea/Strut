# Single-panel FSAM test via a 1-panel (m=1) SFI_MVLEM element under axial compression + cyclic shear.
# Uses ConcreteCM + elastic steel to isolate FSAM cracking (1st & 2nd crack), softening, interlock, and dowel action.
wipe
model BasicBuilder -ndm 2 -ndf 3

node 1 0.0 0.0
node 2 0.0 24.0

fix 1 1 1 1
# Fix top rotation so the single centered FSAM panel has no rotational mechanism
fix 2 0 0 1

# Elastic X and Y reinforcement (SteelMPF + FSAM is covered in sfi_mvlem_cyclic)
uniaxialMaterial Elastic 1 29000.0
uniaxialMaterial Elastic 2 29000.0

# ConcreteCM (unconfined concrete, ksi/in)
uniaxialMaterial ConcreteCM 3 -6.0 -0.0022 4500.0 8.0 1.03 0.22 0.00010 0.5 10000.0 -GapClose 0

# FSAM: tag rho sX sY conc rhoX rhoY nu alfadow
nDMaterial FSAM 4 0.0 1 2 3 0.025 0.025 0.2 0.012

# Single-panel SFI_MVLEM (m=1, c=0.4)
element SFI_MVLEM 1 1 2 1 0.4 -thick 6.0 -width 24.0 -mat 4

recorder Node -file disp.out -time -node 2 -dof 1 2 disp
recorder Element -file force_before_reaction.out -time -ele 1 globalForce
recorder Node -file reaction.out -time -node 1 -dof 1 2 3 reaction
recorder Element -file force.out -time -ele 1 globalForce

recorder Element -file shear.out -time -ele 1 ShearDef
recorder Element -file panel_stress.out -time -ele 1 RCPanel 1 panel_stress
recorder Element -file panel_strain.out -time -ele 1 RCPanel 1 panel_strain
recorder Element -file panel_concrete.out -time -ele 1 RCPanel 1 panel_stress_concrete
recorder Element -file panel_steel.out -time -ele 1 RCPanel 1 panel_stress_steel
recorder Element -file steel_x.out -time -ele 1 RCPanel 1 strain_stress_steelX
recorder Element -file steel_y.out -time -ele 1 RCPanel 1 strain_stress_steelY
recorder Element -file concrete_1.out -time -ele 1 RCPanel 1 strain_stress_concrete1
recorder Element -file concrete_2.out -time -ele 1 RCPanel 1 strain_stress_concrete2
recorder Element -file interlock_1.out -time -ele 1 RCPanel 1 strain_stress_interlock1
recorder Element -file interlock_2.out -time -ele 1 RCPanel 1 strain_stress_interlock2
recorder Element -file crack_angles.out -time -ele 1 RCPanel 1 cracking_angles

constraints Transformation
numberer RCM
system BandGeneral
test NormUnbalance 1.0e-8 200
algorithm KrylovNewton

# Stage 1: Axial compression
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 -20.0 0.0
}
integrator LoadControl 0.2
analysis Static
analyze 5
loadConst -time 0.0

# Stage 2: Cyclic pure-shear lateral displacement (1st crack, reversal, 2nd crack, re-loading)
timeSeries Linear 2
pattern Plain 2 2 {
    load 2 1.0 0.0 0.0
}
integrator DisplacementControl 2 1 0.001
analyze 8
integrator DisplacementControl 2 1 -0.001
analyze 13
integrator DisplacementControl 2 1 0.001
analyze 13
wipe
