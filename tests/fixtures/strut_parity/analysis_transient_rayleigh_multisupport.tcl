# Nonlinear transient parity test with Rayleigh damping and MultipleSupport differential excitation
# 2D RC portal frame subjected to gravity followed by out-of-phase support ground motions
wipe
model basic -ndm 2 -ndf 3

node 1   0.0   0.0
node 2 180.0   0.0
node 3   0.0 120.0
node 4 180.0 120.0

fix 1 1 1 1
fix 2 1 1 1

# Lumped masses at top of columns
mass 3 0.25 0.25 1.0
mass 4 0.25 0.25 1.0

# RC column section: Concrete02 + Steel02
uniaxialMaterial Concrete02 1 -5.0 -0.002 -2.0 -0.012 0.1 0.45 250.0
uniaxialMaterial Steel02    2 60.0 29000.0 0.02 18.0 0.925 0.15

section Fiber 1 {
    patch rect 1 10 2 -7.0 -7.0 7.0 7.0
    layer straight 2 3 0.60  5.5 -5.0  5.5 5.0
    layer straight 2 3 0.60 -5.5 -5.0 -5.5 5.0
}

geomTransf PDelta 1
geomTransf Linear 2

element dispBeamColumn 1 1 3 5 1 1
element dispBeamColumn 2 2 4 5 1 1
element elasticBeamColumn 3 3 4 18.0 29000.0 900.0 2

recorder Node -precision 16 -file disp.out -node 1 2 3 4 -dof 1 2 3 disp
recorder Node -precision 16 -file vel.out -node 3 4 -dof 1 2 3 vel
recorder Node -precision 16 -file accel.out -node 3 4 -dof 1 2 3 accel
recorder Node -precision 16 -file react.out -node 1 2 -dof 1 2 3 reaction
recorder Element -precision 16 -file col1_force.out -ele 1 force
recorder Element -precision 16 -file col2_force.out -ele 2 force
recorder Element -precision 16 -file beam_force.out -ele 3 force
recorder Element -precision 16 -file sec1_force.out -ele 1 section 1 force
recorder Element -precision 16 -file sec1_def.out -ele 1 section 1 deformation

# Stage 1: constant gravity loads
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 -80.0 0.0
    load 4 0.0 -80.0 0.0
}
constraints Penalty 1.0e12 1.0e12
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 40 0
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

# Stage 2: transient Newmark with Rayleigh damping and differential MultipleSupport excitation
wipeAnalysis
timeSeries Trig 2 0.0 1.5 0.35 -factor 4.0
timeSeries Trig 3 0.0 1.5 0.42 -shift 0.08 -factor 3.0

pattern MultipleSupport 2 {
    groundMotion 1 Plain -disp 2
    groundMotion 2 Plain -disp 3
    imposedSupportMotion 1 1 1
    imposedSupportMotion 2 1 2
}

constraints Penalty 1.0e12 1.0e12
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 40 0
algorithm Newton
rayleigh 0.15 0.0 0.0 0.002
integrator Newmark 0.5 0.25
analysis Transient
analyze 120 0.01
