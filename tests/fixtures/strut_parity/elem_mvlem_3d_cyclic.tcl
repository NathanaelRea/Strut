# Four-node MVLEM wall with reversing in-plane drift and out-of-plane loading.
wipe
model basic -ndm 3 -ndf 6
node 1 0.0 0.0 0.0
node 2 48.0 0.0 0.0
node 3 0.0 0.0 48.0
node 4 48.0 0.0 48.0
fix 1 1 1 1 1 1 1
fix 2 1 1 1 1 1 1
fix 3 0 0 0 1 1 1
fix 4 0 0 0 1 1 1

# Unconfined web concrete (1) and confined boundary concrete (2)
uniaxialMaterial ConcreteCM 1 -5.0 -0.0020 4000.0 5.0 1.04 0.42 0.00012 1.5 10000.0 -GapClose 1
uniaxialMaterial ConcreteCM 2 -6.5 -0.0032 4200.0 3.2 1.04 0.45 0.00012 1.5 10000.0 -GapClose 1
# Boundary (3) and web (4) reinforcing steel
uniaxialMaterial SteelMPF 3 65.0 65.0 29000.0 0.015 0.015 20.0 0.925 0.15 0.0 1.0 0.0 1.0
uniaxialMaterial SteelMPF 4 62.0 62.0 29000.0 0.018 0.018 20.0 0.925 0.15 0.0 1.0 0.0 1.0
# Nonlinear shear spring (Hysteretic)
uniaxialMaterial Hysteretic 5 \
    60.0 0.0004 110.0 0.004 95.0 0.015 \
   -60.0 -0.0004 -110.0 -0.004 -95.0 -0.015 \
    0.6 0.4 0.0 0.0 0.2

# 6 macro-fibers across 48 in wall length (boundary + 4 web + boundary)
element MVLEM_3D 1 1 2 4 3 6 \
    -width 6.0 9.0 9.0 9.0 9.0 6.0 \
    -thick 6.0 6.0 6.0 6.0 6.0 6.0 \
    -rho   0.025 0.004 0.004 0.004 0.004 0.025 \
    -matConcrete 2 1 1 1 1 2 \
    -matSteel    3 4 4 4 4 3 \
    -matShear    5 -CoR 0.39 -ThickMod 0.61 -Poisson 0.22 -Density 0.005

recorder Node -precision 16 -file disp.out -node 3 4 -dof 1 2 3 disp
recorder Node -precision 16 -file react.out -node 1 2 -dof 1 2 3 4 5 6 reaction
recorder Element -precision 16 -file wall.out -ele 1 forceG
recorder Element -precision 16 -file curvature.out -ele 1 curvature
recorder Element -precision 16 -file fibers.out -ele 1 fiber_strain
recorder Element -precision 16 -file concrete.out -ele 1 fiber_stress_concrete
recorder Element -precision 16 -file steel.out -ele 1 fiber_stress_steel
recorder Element -precision 16 -file shear.out -ele 1 shear_force_deformation

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 80
algorithm Newton
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 0.0 -20.0 0.0 0.0 0.0
    load 4 0.0 0.0 -20.0 0.0 0.0 0.0
}
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "MVLEM_3D preload failed"}
loadConst -time 0.0
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1.0 0.01 0.0 0.0 0.0 0.0
    load 4 1.0 0.01 0.0 0.0 0.0 0.0
}
foreach {du nsteps} {
    0.00075 16
   -0.00075 32
    0.00075 32
} {
    integrator DisplacementControl 3 1 $du
    if {[analyze $nsteps] != 0} {error "MVLEM_3D cyclic loading failed"}
}

loadConst -time 0.0
wipeAnalysis
rayleigh 0.03 0.00004 0.00002 0.00001
# The reference wall drops the uniform-excitation load but retains its inertia.
timeSeries Trig 3 0.0 0.012 0.012 -factor 40.0
pattern UniformExcitation 3 1 -accel 3
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 80
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 6 0.002] != 0} {error "MVLEM_3D transient analysis failed"}
