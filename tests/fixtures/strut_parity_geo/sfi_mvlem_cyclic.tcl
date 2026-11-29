# 2-element, 4-panel SFI_MVLEM RC shear wall with FSAM (ConcreteCM + SteelMPF):
# axial compression + cyclic lateral displacement control.
wipe
model BasicBuilder -ndm 2 -ndf 3

node 1 0.0 0.0
node 2 0.0 36.0
node 3 0.0 72.0

fix 1 1 1 1

# SteelMPF: horizontal (X), vertical web (Yw), vertical boundary (Yb)
uniaxialMaterial SteelMPF 1 58.4 58.4 29000.0 0.010 0.010 20.0 0.925 0.15
uniaxialMaterial SteelMPF 2 58.4 58.4 29000.0 0.010 0.010 20.0 0.925 0.15
uniaxialMaterial SteelMPF 3 69.0 69.0 29000.0 0.005 0.005 20.0 0.925 0.15

# ConcreteCM: unconfined web (4) and confined boundary (5)
uniaxialMaterial ConcreteCM 4 -8.0 -0.0024 5400.0 15.0 1.022 0.34 0.00008 1.2 10000.0 -GapClose 0
uniaxialMaterial ConcreteCM 5 -10.5 -0.0059 5950.0 12.0 1.023 0.34 0.00008 1.2 10000.0 -GapClose 0

# FSAM panels: web (6) and boundary (7)
nDMaterial FSAM 6 0.0 1 2 4 0.0074 0.0074 0.2 0.012
nDMaterial FSAM 7 0.0 1 3 5 0.0082 0.0587 0.2 0.012

# 2 stacked SFI_MVLEM elements, 4 panels each (total width = 40 in, thick = 6 in)
element SFI_MVLEM 1 1 2 4 0.4 -thick 6.0 6.0 6.0 6.0 -width 8.0 12.0 12.0 8.0 -mat 7 6 6 7
element SFI_MVLEM 2 2 3 4 0.4 -thick 6.0 6.0 6.0 6.0 -width 8.0 12.0 12.0 8.0 -mat 7 6 6 7

recorder Node -file disp.out -time -node 2 3 -dof 1 2 3 disp
recorder Element -file curvature.out -time -ele 1 2 Curvature
recorder Element -file force_e1.out -time -ele 1 globalForce
recorder Element -file force_e2.out -time -ele 2 globalForce

constraints Transformation
numberer RCM
system BandGeneral
test NormUnbalance 1.0e-8 200
algorithm KrylovNewton

# Stage 1: Axial gravity compression
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 -150.0 0.0
}
integrator LoadControl 0.2
analysis Static
analyze 5
loadConst -time 0.0

# Stage 2: Cyclic lateral displacement control (cracking + inelastic cyclic reversal)
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1.0 0.0 0.0
}
integrator DisplacementControl 3 1 0.005
analyze 20
integrator DisplacementControl 3 1 -0.005
analyze 40
integrator DisplacementControl 3 1 0.005
analyze 40
wipe
