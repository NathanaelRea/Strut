# Cyclic Fatigue parity test: 3D fiber cantilever where extreme steel fibers fail under low-cycle fatigue
wipe
model basic -ndm 3 -ndf 6

node 1 0.0 0.0 0.0
node 2 0.0 100.0 0.0

fix 1 1 1 1 1 1 1
fix 2 0 0 1 1 1 0

# Base steel and low-cycle Fatigue wrapper tuned so outer fibers reach Dmax = 1.0 during cyclic loading
uniaxialMaterial Steel02 1 60.0 29000.0 0.02 18.0 0.925 0.15
uniaxialMaterial Fatigue 2 1 -E0 0.025 -m -0.5 -min -0.10 -max 0.10
# Elastic web keeps section nonsingular after outer flange fibers fracture
uniaxialMaterial Elastic 3 4000.0

section Fiber 1 -GJ 1.0e6 {
    patch rect 3 8 1 -4.0 -0.5 4.0 0.5
    # Outer flange fibers with Fatigue wrapper (high strain)
    layer straight 2 3 0.5  5.5 -1.0  5.5 1.0
    layer straight 2 3 0.5 -5.5 -1.0 -5.5 1.0
    # Inner steel bars with non-fatigued Steel02
    layer straight 1 2 0.4  2.5 -0.8  2.5 0.8
    layer straight 1 2 0.4 -2.5 -0.8 -2.5 0.8
}

geomTransf Linear 1 0.0 0.0 1.0
element forceBeamColumn 1 1 2 5 1 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 6 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 2 6 reaction
recorder Element -precision 16 -file ele_force.out -ele 1 force
recorder Element -precision 16 -file sec1_force.out -ele 1 section 1 force
recorder Element -precision 16 -file sec1_def.out -ele 1 section 1 deformation

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0 0.0 0.0 0.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 40 0
algorithm Newton
integrator DisplacementControl 2 1 0.25
analysis Static

# Repeated large cycles so outer fibers at y=+-5.5 exceed low-cycle fatigue life (Dmax=1.0)
foreach {du nsteps} {
     0.25 16
    -0.25 32
     0.25 32
    -0.25 32
     0.25 32
    -0.25 32
     0.25 16
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
