# Efficient four-node shear-flexure interaction wall with reversing in-plane drift.
wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0.0 0.0 0.0
node 2 40.0 0.0 0.0
node 3 0.0 0.0 36.0
node 4 40.0 0.0 36.0
fix 1 1 1 1 1 1 1
fix 2 1 1 1 1 1 1
fix 3 0 0 0 1 1 1
fix 4 0 0 0 1 1 1
# The concentrated mass also stabilizes the reference inertia residual, which
# uses a different acceleration projection from the element mass matrix.
mass 3 100.0 100.0 100.0 0.0 0.0 0.0
mass 4 100.0 100.0 100.0 0.0 0.0 0.0

# Low yield stresses make the vertical steel cycle inelastically at small drift.
# SteelMPF: horizontal (X), vertical web (Yw), vertical boundary (Yb).
uniaxialMaterial SteelMPF 1 1.0 1.0 29000.0 0.010 0.010 20.0 0.925 0.15
uniaxialMaterial SteelMPF 2 1.0 1.0 29000.0 0.010 0.010 20.0 0.925 0.15
uniaxialMaterial SteelMPF 3 1.25 1.25 29000.0 0.005 0.005 20.0 0.925 0.15

# ConcreteCM: unconfined web (4) and confined boundary (5)
uniaxialMaterial ConcreteCM 4 -8.0 -0.0024 5400.0 15.0 1.022 0.34 0.00008 1.2 10000.0 -GapClose 0
uniaxialMaterial ConcreteCM 5 -10.5 -0.0059 5950.0 12.0 1.023 0.34 0.00008 1.2 10000.0 -GapClose 0

# FSAM panels: web (6) and boundary (7)
nDMaterial FSAM 6 0.0 1 2 4 0.0074 0.0074 0.2 0.012
nDMaterial FSAM 7 0.0 1 3 5 0.0082 0.0587 0.2 0.012

element E_SFI_MVLEM_3D 1 1 2 4 3 4 -thick 6.0 6.0 6.0 6.0 -width 8.0 12.0 12.0 8.0 -mat 7 6 6 7 -CoR 0.37 -ThickMod 0.63 -Poisson 0.2 -Density 0.005 -Eave 6000

recorder Node -precision 16 -file disp.out -node 3 4 -dof 1 2 3 disp
recorder Element -precision 16 -file force_inertia.out -ele 1 globalForce
recorder Node -precision 16 -file reaction.out -node 1 2 -dof 1 2 3 4 5 6 reaction
recorder Element -precision 16 -file force.out -ele 1 globalForce
recorder Element -precision 16 -file curvature.out -ele 1 curvature
recorder Element -precision 16 -file shear.out -ele 1 sheardef
recorder Element -precision 16 -file strain.out -ele 1 RCPanel 2 panel_strain
recorder Element -precision 16 -file stress.out -ele 1 RCPanel 2 panel_stress
recorder Element -precision 16 -file steelx.out -ele 1 RCPanel 2 strain_stress_steelX
recorder Element -precision 16 -file steely.out -ele 1 RCPanel 2 strain_stress_steelY

constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1.0e-9 250
algorithm KrylovNewton

timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 0.0 -40.0 0.0 0.0 0.0
    load 4 0.0 0.0 -40.0 0.0 0.0 0.0
}
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "E_SFI_MVLEM_3D preload failed"}
loadConst -time 0.0
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1.0 0.01 0.0 0.0 0.0 0.0
    load 4 1.0 0.01 0.0 0.0 0.0 0.0
}
foreach {du nsteps} {0.0002 16 -0.0002 32 0.0002 32} {
    integrator DisplacementControl 3 1 $du
    if {[analyze $nsteps] != 0} {error "E_SFI_MVLEM_3D cyclic loading failed"}
}
loadConst -time 0.0
wipeAnalysis
rayleigh 0.02 0.00001 0.00001 0.00002
timeSeries Trig 3 0.0 0.012 0.012
pattern Plain 3 3 {
    load 3 0.1 0.02 0.0 0.0 0.0 0.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1.0e-8 300
algorithm NewtonLineSearch
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 6 0.002] != 0} {error "E_SFI_MVLEM_3D transient failed"}
