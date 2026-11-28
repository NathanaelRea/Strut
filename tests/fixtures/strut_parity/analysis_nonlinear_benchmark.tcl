# Shared nonlinear 2-element RC cantilever column benchmark for comparing algorithms and convergence tests
# Expects tcl_prelude to define: algoCmd and testCmd (defaults provided for standalone runs)
wipe
model basic -ndm 2 -ndf 3

if {![info exists algoCmd]} {
    set algoCmd {algorithm Newton}
}
if {![info exists testCmd]} {
    set testCmd {test NormDispIncr 1.0e-10 60 0}
}

node 1 0.0   0.0
node 2 0.0  72.0
node 3 0.0 144.0

fix 1 1 1 1

# RC column section: Concrete02 (with tension) + Steel02 reinforcement
uniaxialMaterial Concrete02 1 -5.0 -0.002 -2.0 -0.012 0.1 0.45 250.0
uniaxialMaterial Steel02    2 60.0 29000.0 0.02 18.0 0.925 0.15

section Fiber 1 {
    patch rect 1 10 2 -8.0 -8.0 8.0 8.0
    layer straight 2 3 0.79  6.5 -6.0  6.5 6.0
    layer straight 2 3 0.79 -6.5 -6.0 -6.5 6.0
}

geomTransf PDelta 1
element dispBeamColumn 1 1 2 5 1 1
element dispBeamColumn 2 2 3 5 1 1

recorder Node -precision 16 -file disp.out -node 2 3 -dof 1 2 3 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 2 3 reaction
recorder Element -precision 16 -file ele1_force.out -ele 1 force
recorder Element -precision 16 -file sec1_force.out -ele 1 section 1 force
recorder Element -precision 16 -file sec1_def.out -ele 1 section 1 deformation

constraints Plain
numberer Plain
system BandGeneral
eval $testCmd
eval $algoCmd

# Stage 1: constant axial compression
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 -140.0 0.0
}
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

# Stage 2: cyclic lateral displacement reversals into concrete cracking/crushing + steel yielding
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1.0 0.0 0.0
}

foreach {du nsteps} {
     0.15 16
    -0.15 34
     0.15 36
    -0.15 20
} {
    integrator DisplacementControl 3 1 $du
    analyze $nsteps
}
