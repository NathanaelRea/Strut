# 2-element, 4-fiber MVLEM RC wall with ConcreteCM + SteelMPF + elastic shear:
# axial gravity followed by cyclic lateral displacement control past cracking and yielding.
wipe
model BasicBuilder -ndm 2 -ndf 3

node 1 0.0 0.0
node 2 0.0 36.0
node 3 0.0 72.0

fix 1 1 1 1

# SteelMPF: boundary (1) and web (2)
uniaxialMaterial SteelMPF 1 65.0 65.0 29000.0 0.015 0.015 20.0 0.925 0.15
uniaxialMaterial SteelMPF 2 60.0 60.0 29000.0 0.010 0.010 20.0 0.925 0.15

# ConcreteCM: confined boundary (3) and unconfined web (4)
uniaxialMaterial ConcreteCM 3 -7.0 -0.0040 4800.0 9.0 1.03 0.32 0.00008 1.2 10000.0 -GapClose 0
uniaxialMaterial ConcreteCM 4 -5.5 -0.0022 4400.0 7.0 1.03 0.30 0.00008 1.2 10000.0 -GapClose 0

# Elastic shear spring (5): GA = 0.4 * Ec * Aw
uniaxialMaterial Elastic 5 180000.0

# 2 stacked MVLEM elements, 4 macro-fibers each
element MVLEM 1 0.0 1 2 4 0.4 \
    -thick 6.0 6.0 6.0 6.0 \
    -width 8.0 12.0 12.0 8.0 \
    -rho 0.030 0.005 0.005 0.030 \
    -matConcrete 3 4 4 3 \
    -matSteel 1 2 2 1 \
    -matShear 5

element MVLEM 2 0.0 2 3 4 0.4 \
    -thick 6.0 6.0 6.0 6.0 \
    -width 8.0 12.0 12.0 8.0 \
    -rho 0.030 0.005 0.005 0.030 \
    -matConcrete 3 4 4 3 \
    -matSteel 1 2 2 1 \
    -matShear 5

recorder Node -file disp.out -time -node 2 3 -dof 1 2 3 disp
recorder Node -file reaction.out -time -node 1 -dof 1 2 3 reaction
recorder Element -file force_e1.out -time -ele 1 globalForce
recorder Element -file force_e2.out -time -ele 2 globalForce

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 40
algorithm Newton

# Stage 1: Axial gravity compression
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 -120.0 0.0
}
integrator LoadControl 0.2
analysis Static
analyze 5
loadConst -time 0.0

# Stage 2: Cyclic lateral displacement control (cracking, steel yielding, full reversal)
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1.0 0.0 0.0
}
integrator DisplacementControl 3 1 0.015
analyze 25
integrator DisplacementControl 3 1 -0.015
analyze 50
integrator DisplacementControl 3 1 0.015
analyze 50
wipe
