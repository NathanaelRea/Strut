# Arc-length limit-point & post-capping softening parity test for integrator HSConstraint
# P-Delta cantilever with softening ModIMKPeakOriented base hinge traversing peak load and
# descending through zero load into negative load factor (collapse branch)
wipe
model basic -ndm 2 -ndf 3

node 1 0.0   0.0
node 2 0.0   0.0
node 3 0.0 100.0

fix 1 1 1 1
fix 2 1 1 0

uniaxialMaterial ModIMKPeakOriented 1 \
    120000.0 0.03 0.03 2400.0 -2400.0 \
    5.0 5.0 5.0 5.0 1.0 1.0 1.0 1.0 \
    0.02 0.02 0.08 0.08 0.2 0.2 0.25 0.25 1.0 1.0

element zeroLength 1 1 2 -mat 1 -dir 6

geomTransf PDelta 1
element elasticBeamColumn 2 2 3 10.0 29000.0 500.0 1

recorder Node -precision 16 -file disp.out -node 2 3 -dof 1 2 3 disp
recorder Node -precision 16 -file react.out -node 1 2 -dof 1 2 3 reaction
recorder Element -precision 16 -file hinge_force.out -ele 1 force
recorder Element -precision 16 -file col_force.out -ele 2 force

constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1.0e-10 40 0
algorithm Newton

# Stage 1: constant axial load inducing P-Delta destabilization
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 -150.0 0.0
}
integrator LoadControl 0.5
analysis Static
analyze 2
loadConst -time 0.0

# Stage 2: HSConstraint arc-length continuation past capping peak and through zero load
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 10.0 0.0 0.0
}
integrator HSConstraint 0.25 1.0 0.02 1.0
analyze 45
