# Cyclic 2-element stacked MVLEM RC shear wall parity test (ConcreteCM + SteelMPF + Hysteretic shear)
wipe
model basic -ndm 2 -ndf 3

# 2-element RC shear wall: total height 96 in, length 48 in, thickness 6 in
node 1 0.0  0.0
node 2 0.0 48.0
node 3 0.0 96.0

fix 1 1 1 1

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
element MVLEM 1 0.0 1 2 6 0.4 \
    -width 6.0 9.0 9.0 9.0 9.0 6.0 \
    -thick 6.0 6.0 6.0 6.0 6.0 6.0 \
    -rho   0.025 0.004 0.004 0.004 0.004 0.025 \
    -matConcrete 2 1 1 1 1 2 \
    -matSteel    3 4 4 4 4 3 \
    -matShear    5

element MVLEM 2 0.0 2 3 6 0.4 \
    -width 6.0 9.0 9.0 9.0 9.0 6.0 \
    -thick 6.0 6.0 6.0 6.0 6.0 6.0 \
    -rho   0.025 0.004 0.004 0.004 0.004 0.025 \
    -matConcrete 2 1 1 1 1 2 \
    -matSteel    3 4 4 4 4 3 \
    -matShear    5

recorder Node -precision 16 -file disp.out -node 2 3 -dof 1 2 3 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 2 3 reaction
recorder Element -precision 16 -file ele1_force.out -ele 1 force
recorder Element -precision 16 -file ele2_force.out -ele 2 force

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 50 0
algorithm Newton

# Stage 1: constant gravity axial compression (~10% Ag*f'c)
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 -144.0 0.0
}
integrator LoadControl 0.2
analysis Static
analyze 5
loadConst -time 0.0

# Stage 2: multi-amplitude cyclic lateral drift reversals well into cracking & steel yielding (up to ~1.2% drift)
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1.0 0.0 0.0
}

foreach {du nsteps} {
     0.02 20
    -0.02 40
     0.02 60
    -0.02 80
     0.02 95
    -0.02 110
     0.02 55
} {
    integrator DisplacementControl 3 1 $du
    analyze $nsteps
}
