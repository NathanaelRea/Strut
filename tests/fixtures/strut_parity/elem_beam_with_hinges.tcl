# Cyclic 2D beamWithHinges parity test (nonlinear Aggregator hinges at both ends, PDelta, axial + lateral reversals)
wipe
model basic -ndm 2 -ndf 3

node 1 0.0   0.0
node 2 0.0 120.0

fix 1 1 1 1
fix 2 0 0 1

# Nonlinear flexural hinge materials (Steel02 bottom, Hysteretic top) and axial stiffness
uniaxialMaterial Elastic 1 400000.0
uniaxialMaterial Steel02 2 2800.0 900000.0 0.03 18.0 0.925 0.15
uniaxialMaterial Hysteretic 3 \
    2600.0 0.0032 3200.0 0.015 1800.0 0.045 \
   -2400.0 -0.0030 -3000.0 -0.014 -1600.0 -0.042 \
    0.7 0.5 0.01 0.01 0.2

# Aggregator end sections (independent P and nonlinear Mz)
section Aggregator 1 1 P 2 Mz
section Aggregator 2 1 P 3 Mz

geomTransf PDelta 1
# beamWithHinges: tag i j secI lpI secJ lpJ E A I transf
element beamWithHinges 1 1 2 1 18.0 2 18.0 3600.0 192.0 4096.0 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 disp
recorder Node -precision 16 -file react.out -node 1 2 -dof 1 2 3 reaction
recorder Element -precision 16 -file ele_force.out -ele 1 force
recorder Element -precision 16 -file sec1_force.out -ele 1 section 1 force
recorder Element -precision 16 -file sec1_def.out -ele 1 section 1 deformation
recorder Element -precision 16 -file sec6_force.out -ele 1 section 6 force
recorder Element -precision 16 -file sec6_def.out -ele 1 section 6 deformation

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 40 0
algorithm Newton

# Stage 1: constant gravity axial compression
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 -120.0 0.0
}
integrator LoadControl 0.2
analysis Static
analyze 5
loadConst -time 0.0

# Stage 2: cyclic lateral displacement reversals driving both end hinges into nonlinear hysteresis
timeSeries Linear 2
pattern Plain 2 2 {
    load 2 1.0 0.0 0.0
}

foreach {du nsteps} {
     0.12 15
    -0.12 30
     0.12 35
    -0.12 40
     0.12 30
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
