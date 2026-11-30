# Cyclic 3D zeroLengthSection parity test (3D nonlinear Fiber section + Aggregator elastic torsion, axial + biaxial bending + torsion)
wipe
model basic -ndm 3 -ndf 6

node 1 0.0 0.0 0.0
node 2 0.0 0.0 0.0

fix 1 1 1 1 1 1 1
# Restrain transverse shear DOFs (2, 3) since Fiber+T Aggregator has P, Mz, My, T
fix 2 0 1 1 0 0 0

uniaxialMaterial Concrete02 1 -4.5 -0.002 -0.9 -0.006 0.15 0.45 200.0
uniaxialMaterial Steel02 2 60.0 29000.0 0.02 18.0 0.925 0.15
uniaxialMaterial Elastic 3 1.2e6

# Base 3D RC Fiber section aggregated with elastic torsion T
section Fiber 10 {
    patch rect 1 6 6 -8.0 -6.0 8.0 6.0
    layer straight 2 3 0.5  6.5 -4.5  6.5 4.5
    layer straight 2 3 0.5 -6.5 -4.5 -6.5 4.5
}
section Aggregator 1 3 T -section 10

element zeroLengthSection 1 1 2 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 4 5 6 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 4 5 6 reaction
recorder Element -precision 16 -file force.out -ele 1 force

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 40 0
algorithm Newton

# Stage 1: constant axial compression
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 -150.0 0.0 0.0 0.0 0.0 0.0
}
integrator LoadControl 0.2
analysis Static
analyze 5
loadConst -time 0.0

# Stage 2: cyclic biaxial bending (My, Mz) + torsion (Mx) reversals in both signs
timeSeries Linear 2
pattern Plain 2 2 {
    load 2 0.0 0.0 0.0 0.35 0.55 1.0
}

foreach {du nsteps} {
     0.0001 10
    -0.0001 20
     0.0001 26
    -0.0001 32
     0.0001 24
} {
    integrator DisplacementControl 2 6 $du
    analyze $nsteps
}
